// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "group_state.hpp"

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <functional>
#include <limits>
#include <sstream>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/core/log_util.hpp"
#include "openvino/util/math_util.hpp"
#include "mp_l0_shared_context.hpp"

namespace cldnn {
namespace ze {
namespace mp {

const std::shared_ptr<ov::ZeroApi>& ze_api() {
    static const std::shared_ptr<ov::ZeroApi> api = ov::ZeroApi::get_instance();
    return api;
}

uint64_t alloc_id_of(ze_context_handle_t context, void* ptr) {
    ze_memory_allocation_properties_t props{ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
                                            nullptr,
                                            ZE_MEMORY_TYPE_UNKNOWN,
                                            0,
                                            0};
    ze_device_handle_t device = nullptr;
    if (ze_api()->zeMemGetAllocProperties(context, ptr, &props, &device) != ZE_RESULT_SUCCESS) {
        return std::numeric_limits<uint64_t>::max();
    }
    return props.id;
}

namespace {

void select_compute_ordinal(ze_device_handle_t dev, uint32_t& ordinal) {
    uint32_t qg_count = 0;
    OV_ZE_EXPECT(ov::zeDeviceGetCommandQueueGroupProperties(dev, &qg_count, nullptr));
    std::vector<ze_command_queue_group_properties_t> qgp(qg_count,
                                                         {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, nullptr});
    OV_ZE_EXPECT(ov::zeDeviceGetCommandQueueGroupProperties(dev, &qg_count, qgp.data()));
    ordinal = 0;
    for (uint32_t g = 0; g < qg_count; ++g) {
        if (qgp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
            ordinal = g;
            return;
        }
    }
    OPENVINO_THROW("[GPU][MP] no compute-capable queue group found");
}

enum class WaitOutcome { ready, timed_out, aborted };

/// Blocks until `ready()` holds, the group is aborted, or the timeout expires.
/// A zero timeout means "wait forever".
template <class Ready>
WaitOutcome wait_for_condition(std::unique_lock<std::mutex>& lk,
                               std::condition_variable& cv,
                               std::chrono::milliseconds timeout,
                               const std::atomic<bool>& aborted,
                               Ready ready) {
    const auto pred = [&] {
        return ready() || aborted.load(std::memory_order_acquire);
    };
    if (timeout.count() == 0) {
        cv.wait(lk, pred);
    } else if (!cv.wait_for(lk, timeout, pred)) {
        return WaitOutcome::timed_out;
    }
    // A rank that reached its goal may finish even if another rank aborted meanwhile.
    return ready() ? WaitOutcome::ready : WaitOutcome::aborted;
}

uint64_t elapsed_ns(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

/// Holds `held` until the process ends, without ever releasing it.
void keep_forever(std::shared_ptr<void> held) {
    static std::mutex mutex;
    static auto* const kept = new std::vector<std::shared_ptr<void>>();
    std::lock_guard<std::mutex> lock(mutex);
    kept->push_back(std::move(held));
}

}  // namespace

CollectiveStats::CollectiveStats(uint32_t world_size) {
    const std::size_t n = world_size;
    for (auto* c : {&ph1_ns,           &ph2_ns,           &late_ns,          &last_count,     &seg_ns,
                    &seg_max_ns,       &seg_count,        &p2_gate_ns,       &p2_rec_ns,      &p2_wait_ns,
                    &p2_reset_ns,      &p2_append_ns,     &p2_rec_count,     &p2_wait_count,  &p2_block_count,
                    &p2_dev_ns,        &p2_dev_max_ns,    &p2_dev_count,     &p2_dev_max_cid, &dev_gap_ns,
                    &dev_gap_count,    &dev_bytes,        &n_pair,           &n_ring,         &n_halving,
                    &gather_barrier_ns, &gather_append_ns, &gather_calls,    &gather_spliced, &gather_records,
                    &gather_dev_ns,    &gather_dev_max_ns, &gather_dev_count, &gather_bytes,  &ahead_now,
                    &ahead_sum,        &ahead_max,        &ahead_count}) {
        c->assign(n, Counter{});
    }
    p2_dev_hist.assign(n * kDevBuckets, Counter{});
    dev_last_end_ticks.assign(n, 0);
    dev_has_last.assign(n, 0);
    // The only running minimum, so it cannot start at zero.
    seg_min_ns.assign(n, Counter{~uint64_t{0}});
    last_exit.assign(n, std::chrono::steady_clock::time_point{});
    ar_calls.assign(n, Counter{});
}

void CollectiveStats::start_window() {
    // ahead_now is a live gauge, last_exit / dev_last_* carry over to the next collective.
    for (auto* c : {&ph1_ns,            &ph2_ns,            &late_ns,          &last_count,     &seg_ns,
                    &seg_max_ns,        &seg_count,         &p2_gate_ns,       &p2_rec_ns,      &p2_wait_ns,
                    &p2_reset_ns,       &p2_append_ns,      &p2_rec_count,     &p2_wait_count,  &p2_block_count,
                    &p2_dev_ns,         &p2_dev_max_ns,     &p2_dev_count,     &p2_dev_max_cid, &dev_gap_ns,
                    &dev_gap_count,     &dev_bytes,         &n_pair,           &n_ring,         &n_halving,
                    &gather_barrier_ns, &gather_append_ns,  &gather_calls,     &gather_spliced, &gather_records,
                    &gather_dev_ns,     &gather_dev_max_ns, &gather_dev_count, &gather_bytes,   &ahead_sum,
                    &ahead_max,         &ahead_count,       &p2_dev_hist,      &ar_calls}) {
        for (auto& counter : *c) {
            counter.v.store(0, std::memory_order_relaxed);
        }
    }
    for (auto& counter : seg_min_ns) {
        counter.v.store(~uint64_t{0}, std::memory_order_relaxed);
    }
    for (auto* c : {&record_ns, &splice_ns, &tail_ns, &rebuilds, &records, &chunked_calls, &chunks,
                    &max_chunks, &rec_drain_ns, &rec_reset_ns, &rec_build_ns, &rec_close_ns, &gather_close_ns,
                    &staging_stall_ns, &ar_bytes, &dev_call_max}) {
        c->v.store(0, std::memory_order_relaxed);
    }
    dev_call_min.v.store(~uint64_t{0}, std::memory_order_relaxed);
}

GroupState::GroupState(MPL0SharedContextPtr shared,
                       uint32_t world_size,
                       std::size_t num_collectives,
                       std::chrono::milliseconds collective_timeout,
                       const CollectiveOptions& options,
                       std::size_t fixed_staging_bytes)
    : m_shared(std::move(shared)),
      m_world_size(world_size),
      m_num_collectives(num_collectives),
      m_collective_timeout(collective_timeout),
      m_options(options),
      m_fixed_staging_bytes(fixed_staging_bytes),
      m_stats(world_size),
      m_dump_period(options.dump_period) {
    OPENVINO_ASSERT(m_shared && m_shared->context && m_shared->devices.size() == world_size,
                    "[GPU][MP] the group requires a valid shared L0 context with ",
                    world_size,
                    " devices");
    OPENVINO_ASSERT(world_size >= 2, "[GPU][MP] the group requires at least 2 ranks");
    OPENVINO_ASSERT(m_collective_timeout.count() >= 0, "[GPU][MP] collective timeout must not be negative");
    OPENVINO_ASSERT(fixed_staging_bytes % 512 == 0,
                    "[GPU][MP] the fixed staging size must be a multiple of 512, got ",
                    fixed_staging_bytes);

    m_ranks.resize(world_size);
    for (uint32_t r = 0; r < world_size; ++r) {
        m_ranks[r].device = m_shared->devices[r];
    }
    m_staging.assign(world_size, Staging{});
    m_memory_accounts.assign(world_size, {});
    m_seq.assign(world_size, 0);
    m_allreduce_seq.assign(world_size, 0);
    m_gather_seq.assign(world_size, 0);
    m_last_splice.assign(world_size, nullptr);
    m_last_late_ns.assign(world_size, 0);
    if (!m_options.profiling_csv_dir.empty()) {
        static std::atomic<uint32_t> groups{0};
        std::filesystem::create_directories(m_options.profiling_csv_dir);
        const auto file = std::filesystem::path(m_options.profiling_csv_dir) /
                          ("mp_collectives_" + std::to_string(world_size) + "ranks_" + std::to_string(groups++) + ".csv");
        m_csv.open(file);
        OPENVINO_ASSERT(m_csv, "[GPU][MP] Cannot write the profiling CSV to ", file.string());
        // host: the call's host phases; device: the queue time of a splice, read when its recording is reused.
        m_csv << "kind,rank,collective,name,call,schedule,bytes,"
                 "late_us,rendezvous_us,handover_us,device_us,model_gap_us\n";
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP] Writing the collectives' profiling data to " << file.string() << std::endl;
    }
    m_mailbox.slots[0].assign(world_size, MailboxSlot{});
    m_mailbox.slots[1].assign(world_size, MailboxSlot{});
    m_started = std::make_unique<std::atomic<uint64_t>[]>(world_size);
    for (uint32_t r = 0; r < world_size; ++r) {
        m_started[r].store(0, std::memory_order_relaxed);
    }

    try {
        for (auto& rs : m_ranks) {
            init_rank(rs);
        }
        create_event_sets();
        m_made_ahead.resize(world_size);
        for (uint32_t r = 0; r < world_size; ++r) {
            for (std::size_t i = 0; i < num_collectives; ++i) {
                m_made_ahead[r].push_back(create_recording_resources(r));
            }
        }
    } catch (...) {
        for (auto& rank_res : m_made_ahead) {
            for (auto& res : rank_res) {
                destroy_recording_resources(res);
            }
        }
        destroy_event_sets();
        for (auto& rs : m_ranks) {
            destroy_rank(rs);
        }
        throw;
    }

    m_ready = true;
    GPU_DEBUG_THREAD_SAFE_INFO << "[GPU][MP] group ready: " << world_size << " ranks, " << num_collectives << " collectives, "
                   << (run_spliced() ? "spliced into the model queues" : "on the synchronous fallback") << std::endl;
}

GroupState::~GroupState() {
    if (m_options.validate_allreduce_output) {
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][CHECK] AllReduce outputs compared across " << m_world_size << " ranks: " << m_checked
                       << " calls, " << m_mismatches << " differ" << std::endl;
    }
    // Before anything it watches goes away. Every recording holds the group,
    // so none is left to use the staging or the events below.
    stop_watchdog();
    for (auto& rank_res : m_made_ahead) {
        for (auto& res : rank_res) {
            destroy_recording_resources(res);
        }
    }
    if (keeps_device_state()) {
        // Not a debug message: the leak lasts as long as the process.
        ov::util::log_message("[GPU][MP] a device did not finish a collective's command lists; the group's "
                              "events, staging and queues are kept until the process ends");
        keep_forever(m_shared);
        for (const auto& s : m_staging) {
            if (s.fixed) {
                keep_forever(s.fixed);
            }
        }
        return;
    }
    destroy_staging();
    destroy_event_sets();
    for (auto& rs : m_ranks) {
        destroy_rank(rs);
    }
}

void GroupState::write_csv_row(const std::string& row) {
    std::lock_guard<std::mutex> lock(m_csv_mutex);
    m_csv << row << '\n';
}

void GroupState::check_output(uint32_t rank, uint64_t collective_id, uint64_t checksum, const std::string& name) {
    // A mismatch flood (every call of a broken collective) would bury the first ones.
    constexpr uint64_t kMaxReports = 20;
    std::lock_guard<std::mutex> lock(m_check_mutex);
    if (m_check_calls.empty()) {
        m_check_calls.resize(m_world_size);
    }
    const auto call = m_check_calls[rank][collective_id]++;
    auto& check = m_checks[{collective_id, call}];
    if (check.checksums.empty()) {
        check.checksums.assign(m_world_size, 0);
    }
    check.checksums[rank] = checksum;
    if (++check.arrived < m_world_size) {
        return;
    }

    ++m_checked;
    const auto& sums = check.checksums;
    if (std::adjacent_find(sums.begin(), sums.end(), std::not_equal_to<>()) != sums.end()) {
        if (++m_mismatches <= kMaxReports) {
            std::ostringstream message;
            message << "[GPU][MP][CHECK] AllReduce output differs across ranks: " << name << " (collective "
                    << collective_id << ", call " << call << "):";
            for (uint32_t r = 0; r < m_world_size; ++r) {
                message << " r" << r << "=0x" << std::hex << sums[r] << std::dec;
            }
            if (m_mismatches == kMaxReports) {
                message << "; further differences are only counted";
            }
            GPU_DEBUG_THREAD_SAFE_COUT << message.str() << std::endl;
        }
    }
    m_checks.erase({collective_id, call});
}

ze_context_handle_t GroupState::context() const {
    return m_shared->context;
}

bool GroupState::splice_supported() const {
    return ze_api()->zeCommandListImmediateAppendCommandListsExp != nullptr;
}

GroupState::StagingStats GroupState::get_staging_stats() const {
    std::lock_guard<std::mutex> lock(m_staging_mutex);
    StagingStats stats;
    stats.payload_capacity_bytes = std::numeric_limits<std::size_t>::max();
    for (const auto& s : m_staging) {
        stats.payload_capacity_bytes = std::min(stats.payload_capacity_bytes, s.payload_capacity);
        stats.total_allocated_bytes += s.bytes;
        stats.allocated_bytes_per_rank.push_back(s.bytes);
        stats.growth_count = std::max(stats.growth_count, s.growth_count);
        stats.allocation_count += s.growth_count;
    }
    return stats;
}

void GroupState::init_rank(RankState& rs) {
    select_compute_ordinal(rs.device, rs.compute_ordinal);

    // Kernel-timestamp -> ns conversion. On Intel GPUs timerResolution is ns/tick.
    ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, nullptr};
    OV_ZE_EXPECT(ov::zeDeviceGetProperties(rs.device, &dp));
    rs.timer_ns_per_tick = dp.timerResolution > 0 ? dp.timerResolution : 1;
    const uint32_t bits = dp.kernelTimestampValidBits;
    rs.timestamp_mask = (bits == 0 || bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1);

    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr};
    qd.ordinal = rs.compute_ordinal;
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    OV_ZE_EXPECT(ov::zeCommandQueueCreate(m_shared->context, rs.device, &qd, &rs.compute_queue));
}

void GroupState::destroy_rank(RankState& rs) {
    if (rs.compute_queue) {
        ov::zeCommandQueueDestroy(rs.compute_queue);
        rs.compute_queue = nullptr;
    }
}

GroupState::RecordingResources GroupState::create_recording_resources(uint32_t rank) const {
    RecordingResources res;
    try {
        // Host-visible: the rank asks before splicing the same list again, the
        // watchdog asks to tell a device that is behind from one that is stuck.
        ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr};
        epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        if (m_options.profiling_device) {
            epd.flags |= ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
        }
        epd.count = 2;
        std::vector<ze_device_handle_t> devs(m_shared->devices.begin(), m_shared->devices.end());
        OV_ZE_EXPECT(ov::zeEventPoolCreate(m_shared->context, &epd, m_world_size, devs.data(), &res.pool));
        for (uint32_t p = 0; p < 2; ++p) {
            ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr};
            ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
            ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
            ed.index = p;
            OV_ZE_EXPECT(ov::zeEventCreate(res.pool, &ed, &res.done[p]));

            ze_command_list_desc_t ld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr};
            ld.commandQueueGroupOrdinal = compute_ordinal(rank);
            OV_ZE_EXPECT(ov::zeCommandListCreate(m_shared->context, device(rank), &ld, &res.lists[p]));
        }
    } catch (...) {
        destroy_recording_resources(res);
        throw;
    }
    return res;
}

GroupState::RecordingResources GroupState::take_recording_resources(uint32_t rank) {
    OPENVINO_ASSERT(rank < m_world_size, "[GPU][MP] no recording resources for rank ", rank);
    {
        std::lock_guard<std::mutex> lock(m_made_ahead_mutex);
        auto& made = m_made_ahead[rank];
        if (!made.empty()) {
            const auto res = made.back();
            made.pop_back();
            return res;
        }
    }
    return create_recording_resources(rank);
}

void GroupState::destroy_recording_resources(RecordingResources& res) {
    for (uint32_t p = 0; p < 2; ++p) {
        if (res.done[p]) {
            ov::zeEventDestroy(res.done[p]);
        }
        if (res.lists[p]) {
            ov::zeCommandListDestroy(res.lists[p]);
        }
    }
    if (res.pool) {
        ov::zeEventPoolDestroy(res.pool);
    }
    res = RecordingResources{};
}

void GroupState::create_event_sets() {
    auto* ctx = m_shared->context;
    const uint32_t N = m_world_size;
    std::vector<ze_device_handle_t> devs(m_shared->devices.begin(), m_shared->devices.end());
    auto make = [&](ze_event_pool_handle_t pool, uint32_t index) {
        ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr};
        ed.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
        ed.wait = ZE_EVENT_SCOPE_FLAG_DEVICE;
        ed.index = index;
        ze_event_handle_t ev = nullptr;
        OV_ZE_EXPECT(ov::zeEventCreate(pool, &ed, &ev));
        return ev;
    };

    for (auto& set : m_events) {
        ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr};
        if (N == 2) {
            // Kept on the pair pool unconditionally: some Intel L0 drivers route
            // cross-device waits differently for timestamp pools, and this is the
            // validated configuration.
            epd.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
            epd.count = 2;
        } else {
            // One event per (step, rank) over 2*(N-1) ring steps, plus one
            // "reduce-scatter finished" per rank. Halving's 2*log2(N) steps fit.
            epd.flags = m_options.profiling_device ? ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP : 0;
            epd.count = (2 * (N - 1) + 1) * N;
        }
        OV_ZE_EXPECT(ov::zeEventPoolCreate(ctx, &epd, N, devs.data(), &set.pool));
        auto& events = (N == 2) ? set.recv : set.step;
        for (uint32_t i = 0; i < epd.count; ++i) {
            events.push_back(make(set.pool, i));
        }
    }

    for (auto& set : m_gather_events) {
        ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr};
        epd.count = 2 * N;
        OV_ZE_EXPECT(ov::zeEventPoolCreate(ctx, &epd, N, devs.data(), &set.pool));
        for (uint32_t i = 0; i < N; ++i) {
            set.ev.push_back(make(set.pool, i));
            set.ready.push_back(make(set.pool, N + i));
        }
    }
}

void GroupState::destroy_event_sets() {
    auto destroy = [](std::vector<ze_event_handle_t>& events) {
        for (auto* e : events) {
            if (e) {
                ov::zeEventDestroy(e);
            }
        }
        events.clear();
    };
    for (auto& set : m_events) {
        destroy(set.recv);
        destroy(set.step);
        if (set.pool) {
            ov::zeEventPoolDestroy(set.pool);
        }
        set.pool = nullptr;
    }
    for (auto& set : m_gather_events) {
        destroy(set.ev);
        destroy(set.ready);
        if (set.pool) {
            ov::zeEventPoolDestroy(set.pool);
        }
        set.pool = nullptr;
    }
}

void GroupState::ensure_staging(Staging& s,
                                uint32_t rank,
                                std::size_t payload_bytes,
                                std::size_t half_bytes,
                                uint64_t collective_id) {
    std::size_t need = 0;
    OPENVINO_ASSERT(!ov::util::mul_overflow(half_bytes, std::size_t{2}, need),
                    "[GPU][MP] staging byte count overflow: twice ", half_bytes);
    if (m_fixed_staging_bytes != 0) {
        OPENVINO_ASSERT(s.fixed != nullptr, "[GPU][MP] rank ", rank, " has not been given its fixed staging");
        OPENVINO_ASSERT(need <= s.bytes,
                        "[GPU][MP] collective ",
                        collective_id,
                        " needs ",
                        need,
                        " bytes of staging, the fixed staging has ",
                        s.bytes);
    } else if (need > s.bytes) {
        OV_ITT_SCOPED_TASK_BASE(ov::intel_gpu::itt::domains::mp_collective, "mp_staging_grow");
        ScopedTime stall(m_options.profiling_host, m_stats.staging_stall_ns);
        if (Splice* last = m_last_splice[rank]) {
            if (wait_splice(*last, rank, collective_id)) {
                release_splice(*last, rank);
            }
        }
        drain(rank, "draining the rank's own queue to grow its staging");

        ze_device_mem_alloc_desc_t mad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr};
        void* fresh = nullptr;
        const auto result = ov::zeMemAllocDevice(m_shared->context, &mad, need, 256, device(rank), &fresh);
        OPENVINO_ASSERT(result == ZE_RESULT_SUCCESS,
                        "[GPU][MP] rank ",
                        rank,
                        " cannot grow its staging buffer to ",
                        need,
                        " bytes for a payload of ",
                        payload_bytes,
                        " bytes: Level Zero error 0x",
                        std::hex,
                        static_cast<uint32_t>(result),
                        ". A fixed ",
                        ov::mp::internal::communication_buffer_size.name(),
                        " splits large payloads instead");
        {
            std::lock_guard<std::mutex> lock(m_staging_mutex);
            if (s.base) {
                ov::zeMemFree(m_shared->context, s.base);
                account_staging(rank, s.bytes, false);
            }
            s.base = fresh;
            s.bytes = need;
            s.id = alloc_id_of(m_shared->context, fresh);
            ++s.growth_count;
            account_staging(rank, need, true);
        }
        if (rank == 0 && m_options.profiling_host) {
            m_stats.rebuilds.bump();
        }
        GPU_DEBUG_THREAD_SAFE_LOG << "[GPU][MP][MEM] staging grow rank=" << rank << " payload=" << payload_bytes << " bytes=" << need
                      << " growths=" << s.growth_count << std::endl;
    }
    if (payload_bytes > s.payload_capacity) {
        std::lock_guard<std::mutex> lock(m_staging_mutex);
        s.payload_capacity = payload_bytes;
    }
}

std::shared_ptr<void> GroupState::allocate_staging(const MPL0SharedContextPtr& shared,
                                                   uint32_t rank,
                                                   std::size_t bytes) {
    OPENVINO_ASSERT(shared && rank < shared->devices.size() && bytes > 0,
                    "[GPU][MP] invalid fixed staging request: rank ",
                    rank,
                    ", ",
                    bytes,
                    " bytes");
    ze_device_mem_alloc_desc_t mad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr};
    void* base = nullptr;
    const auto result = ov::zeMemAllocDevice(shared->context, &mad, bytes, 256, shared->devices[rank], &base);
    OPENVINO_ASSERT(result == ZE_RESULT_SUCCESS,
                    "[GPU][MP] rank ",
                    rank,
                    " cannot allocate its staging buffer of ",
                    bytes,
                    " bytes (",
                    ov::mp::internal::communication_buffer_size.name(),
                    "): Level Zero error 0x",
                    std::hex,
                    static_cast<uint32_t>(result));
    // The deleter holds the context, which must outlive the allocation.
    return std::shared_ptr<void>(base, [shared](void* p) {
        ov::zeMemFree(shared->context, p);
    });
}

void GroupState::adopt_staging(uint32_t rank, std::shared_ptr<void> buffer) {
    OPENVINO_ASSERT(m_fixed_staging_bytes != 0, "[GPU][MP] the group has no fixed staging");
    OPENVINO_ASSERT(rank < m_world_size && buffer != nullptr,
                    "[GPU][MP] invalid fixed staging for rank ",
                    rank);
    std::lock_guard<std::mutex> lock(m_staging_mutex);
    auto& s = m_staging[rank];
    if (s.fixed == buffer) {
        return;
    }
    OPENVINO_ASSERT(s.fixed == nullptr && s.base == nullptr, "[GPU][MP] rank ", rank, " already has its staging");
    s.base = buffer.get();
    s.bytes = m_fixed_staging_bytes;
    s.id = alloc_id_of(m_shared->context, s.base);
    s.fixed = std::move(buffer);
    account_staging(rank, s.bytes, true);
    GPU_DEBUG_THREAD_SAFE_LOG << "[GPU][MP][MEM] fixed staging rank=" << rank << " bytes=" << s.bytes << std::endl;
}

void GroupState::destroy_staging() {
    std::lock_guard<std::mutex> lock(m_staging_mutex);
    for (uint32_t r = 0; r < m_staging.size(); ++r) {
        auto& s = m_staging[r];
        if (s.base) {
            account_staging(r, s.bytes, false);
        }
        if (s.base && !s.fixed && m_shared && m_shared->context) {
            ov::zeMemFree(m_shared->context, s.base);
        }
        s = Staging{};
    }
}

void GroupState::set_memory_account(uint32_t rank, std::weak_ptr<cldnn::engine> engine) {
    OPENVINO_ASSERT(rank < m_world_size, "[GPU][MP] invalid rank ", rank);
    std::lock_guard<std::mutex> lock(m_staging_mutex);
    m_memory_accounts[rank] = std::move(engine);
}

// Under m_staging_mutex. A rank whose engine is gone has nothing left to count in.
void GroupState::account_staging(uint32_t rank, std::size_t bytes, bool allocated) {
    const auto engine = m_memory_accounts[rank].lock();
    if (!engine) {
        return;
    }
    if (allocated) {
        engine->add_memory_used(bytes, cldnn::allocation_type::usm_device);
    } else {
        engine->subtract_memory_used(bytes, cldnn::allocation_type::usm_device);
    }
}

void GroupState::call_rendezvous(uint32_t rank, const MailboxSlot& mine, std::vector<MailboxSlot>& all) {
    using clk = std::chrono::steady_clock;
    const bool skew = m_options.profiling_host && mine.allreduce;
    const auto p = static_cast<uint32_t>(mine.seq & 1U);
    auto& mb = m_mailbox;
    auto& st = m_stats;
    {
        std::unique_lock<std::mutex> lk(mb.mtx);
        mb.slots[p][rank] = mine;
        if (skew) {
            const auto t_arrive = clk::now();
            if (mb.arrived[p] == 0) {
                mb.first_arrival[p] = t_arrive;
            }
            st.late_ns[rank].add(elapsed_ns(mb.first_arrival[p], t_arrive));
            m_last_late_ns[rank] = elapsed_ns(mb.first_arrival[p], t_arrive);
            if (mb.arrived[p] + 1 == m_world_size) {
                st.spread_ns += elapsed_ns(mb.first_arrival[p], t_arrive);
                st.last_count[rank].bump();
            }
            // This rank's own model work since it left the previous collective.
            if (st.last_exit[rank] != clk::time_point{}) {
                const uint64_t seg = elapsed_ns(st.last_exit[rank], t_arrive);
                st.seg_ns[rank].add(seg);
                st.seg_min_ns[rank].keep_min(seg);
                st.seg_max_ns[rank].keep_max(seg);
                st.seg_count[rank].bump();
            }
        }
        if (++mb.arrived[p] == m_world_size) {
            mb.arrived[p] = 0;
            mb.released[p] = mine.seq;
            mb.cv.notify_all();
        } else {
            const auto outcome = wait_for_condition(lk, mb.cv, m_collective_timeout, m_aborted, [&] {
                return mb.released[p] == mine.seq;
            });
            if (outcome != WaitOutcome::ready) {
                lk.unlock();
                fail_collective(outcome == WaitOutcome::timed_out, mine.collective_id, rank, "call rendezvous");
            }
        }
        all = mb.slots[p];
    }

    for (uint32_t q = 0; q < m_world_size; ++q) {
        const auto& s = all[q];
        if (s.seq != mine.seq || s.allreduce != mine.allreduce || s.collective_id != mine.collective_id ||
            s.n != mine.n || s.rows != mine.rows || s.dtype != mine.dtype) {
            std::ostringstream oss;
            oss << "[GPU][MP] ranks disagree on call " << mine.seq << ": rank " << rank << " is at collective "
                << mine.collective_id << " (n=" << mine.n << ", rows=" << mine.rows << ", " << mine.dtype
                << "), rank " << q << " at collective " << s.collective_id << " (call " << s.seq << ", n=" << s.n
                << ", rows=" << s.rows << ", " << s.dtype << ")";
            abort_all(oss.str());
            throw_if_aborted();
        }
    }
}

void GroupState::begin_allreduce(uint32_t rank,
                                 uint64_t collective_id,
                                 std::size_t n,
                                 ov::element::Type dtype,
                                 std::size_t half_bytes,
                                 std::size_t chunks,
                                 AllreduceCall& call) {
    OPENVINO_ASSERT(chunks > 0, "[GPU][MP] an AllReduce call has at least one chunk");
    const Stopwatch staging_time(m_options.profiling_host);
    auto& seq = m_allreduce_seq[rank];
    call.parity = static_cast<uint32_t>(seq & 1U);
    seq += chunks;
    std::size_t payload_bytes = 0;
    OPENVINO_ASSERT(!ov::util::mul_overflow(n, dtype.size(), payload_bytes),
                    "[GPU][MP] collective payload byte count overflow: ", n, " ", dtype, " elements");
    auto& staging = m_staging[rank];
    try {
        ensure_staging(staging, rank, payload_bytes, half_bytes, collective_id);
    } catch (const std::exception& e) {
        // The peers may already wait at the rendezvous this rank will not reach.
        abort_all("[GPU][MP] rank " + std::to_string(rank) + " failed before the call rendezvous of collective " +
                  std::to_string(collective_id) + ": " + e.what());
        throw;
    }
    if (m_options.profiling_host) {
        m_stats.p2_gate_ns[rank].add(staging_time.elapsed().ns());
    }

    MailboxSlot mine;
    mine.seq = ++m_seq[rank];
    mine.allreduce = true;
    mine.collective_id = collective_id;
    mine.n = n;
    mine.rows = chunks;
    mine.dtype = dtype;
    mine.staging = staging.base;
    // Halves split the allocation, not the payload: calls of different sizes
    // must not let one parity's half run into the other's.
    mine.staging_half = staging.bytes / 2;
    mine.staging_id = staging.id;
    std::vector<MailboxSlot> all;
    call_rendezvous(rank, mine, all);

    for (uint32_t p = 0; p < 2; ++p) {
        call.staging[p].resize(all.size());
        for (std::size_t q = 0; q < all.size(); ++q) {
            call.staging[p][q] = static_cast<uint8_t*>(all[q].staging) + p * all[q].staging_half;
        }
        call.recv[p] = &m_events[p].recv;
        call.step[p] = &m_events[p].step;
    }
    call.staging_ids.resize(all.size());
    for (std::size_t q = 0; q < all.size(); ++q) {
        call.staging_ids[q] = all[q].staging_id;
    }
}

void GroupState::begin_gather(uint32_t rank,
                              uint64_t collective_id,
                              std::size_t rows,
                              std::size_t slice_elems,
                              ov::element::Type dtype,
                              void* out,
                              GatherCall& call) {
    call.parity = static_cast<uint32_t>(m_gather_seq[rank]++ & 1U);

    MailboxSlot mine;
    mine.seq = ++m_seq[rank];
    mine.allreduce = false;
    mine.collective_id = collective_id;
    mine.n = slice_elems;
    mine.rows = rows;
    mine.dtype = dtype;
    if (rank == 0) {
        mine.staging = out;
        mine.staging_id = alloc_id_of(m_shared->context, out);
    }
    std::vector<MailboxSlot> all;
    call_rendezvous(rank, mine, all);

    OPENVINO_ASSERT(all[0].staging != nullptr, "[GPU][MP] Gather ", collective_id, " has no destination on the root");
    call.root_out = all[0].staging;
    call.root_out_id = all[0].staging_id;
    call.events = &m_gather_events[call.parity].ev;
    call.ready = &m_gather_events[call.parity].ready;
}

void GroupState::track(Splice* splice) {
    std::lock_guard<std::mutex> lock(m_tracked_mutex);
    m_tracked.push_back(splice);
}

void GroupState::untrack(uint32_t rank, Splice* splice) {
    {
        std::lock_guard<std::mutex> lock(m_tracked_mutex);
        m_tracked.erase(std::remove(m_tracked.begin(), m_tracked.end(), splice), m_tracked.end());
    }
    auto& last = m_last_splice[rank];
    if (last == splice) {
        last = nullptr;
    }
}

bool GroupState::wait_splice(Splice& splice, uint32_t rank, uint64_t collective_id, bool* blocked) {
    if (!splice.in_flight.load(std::memory_order_acquire)) {
        return false;
    }
    // Query before waiting: a memory read, where zeEventHostSynchronize costs
    // microseconds even with nothing to wait for.
    ze_result_t r = ze_api()->zeEventQueryStatus(splice.done);
    if (blocked != nullptr) {
        *blocked = r == ZE_RESULT_NOT_READY;
    }
    // In slices, so that an abort ends the wait: it does not finish the splice, whose list may still run.
    constexpr uint64_t slice_ns = 10'000'000;
    const uint64_t deadline_ns = timeout_ns();
    const auto start = std::chrono::steady_clock::now();
    while (r == ZE_RESULT_NOT_READY) {
        throw_if_aborted();
        const auto waited_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        if (waited_ns >= deadline_ns) {
            fail_collective(true, collective_id, rank, "previous splice of this recording");
        }
        r = ze_api()->zeEventHostSynchronize(splice.done, std::min(slice_ns, deadline_ns - waited_ns));
    }
    OV_ZE_EXPECT(r);
    return true;
}

void GroupState::release_splice(Splice& splice, uint32_t rank) {
    OV_ZE_EXPECT(ze_api()->zeEventHostReset(splice.done));
    splice.in_flight.store(0, std::memory_order_release);
    if (m_options.profiling_host && splice.allreduce) {
        m_stats.ahead_now[rank].v.fetch_sub(1, std::memory_order_relaxed);
    }
}

void GroupState::handed_over(uint32_t rank, Splice* splice) {
    m_last_splice[rank] = splice;
    note_collective_started(rank);
}

void GroupState::execute_and_wait(uint32_t rank, ze_command_list_handle_t list, const char* what) {
    // After an abort it keeps releasing what the list may wait for.
    std::call_once(m_watchdog_once, [this] {
        start_watchdog();
    });
    // A peer that failed after the rendezvous will not run its part of the list.
    throw_if_aborted();
    auto& rs = m_ranks[rank];
    OV_ZE_EXPECT(ze_api()->zeCommandQueueExecuteCommandLists(rs.compute_queue, 1, &list, nullptr));
    sync_queue(rs.compute_queue, what);
    // A list the abort released ran without its peers' data.
    throw_if_aborted();
}

void GroupState::drain(uint32_t rank, const char* what) {
    auto& rs = m_ranks[rank];
    if (rs.compute_queue) {
        sync_queue(rs.compute_queue, what);
    }
}

bool GroupState::wait_queue(uint32_t rank) const {
    auto* const queue = m_ranks[rank].compute_queue;
    return queue == nullptr || ze_api()->zeCommandQueueSynchronize(queue, timeout_ns()) == ZE_RESULT_SUCCESS;
}

uint64_t GroupState::timeout_ns() const {
    if (m_collective_timeout.count() == 0) {
        return UINT64_MAX;
    }
    return static_cast<uint64_t>(m_collective_timeout.count()) * 1'000'000ULL;
}

void GroupState::sync_queue(ze_command_queue_handle_t queue, const char* what) const {
    const ze_result_t r = ze_api()->zeCommandQueueSynchronize(queue, timeout_ns());
    if (r == ZE_RESULT_NOT_READY) {
        OPENVINO_THROW("[GPU][MP] ", what, " did not complete within ", m_collective_timeout.count(), " ms");
    }
    OV_ZE_EXPECT(r);
}

void GroupState::abort_all(const std::string& reason) {
    {
        std::lock_guard<std::mutex> lock(m_abort_mutex);
        if (m_abort_reason.empty()) {
            m_abort_reason = reason;
        }
    }
    m_aborted.store(true, std::memory_order_release);

    // Under the mailbox lock: a rank that has just evaluated its predicate and
    // is about to sleep would otherwise miss the wakeup.
    {
        std::lock_guard<std::mutex> lock(m_mailbox.mtx);
        m_mailbox.cv.notify_all();
    }
    // A peer's queue may wait for what this rank will never hand over.
    release_all_waits();
    std::lock_guard<std::mutex> lock(m_watchdog_mutex);
    m_watchdog_cv.notify_all();
}

void GroupState::throw_if_aborted() const {
    if (!m_aborted.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(m_abort_mutex);
    OPENVINO_THROW("[GPU][MP] collective group is no longer usable: ", m_abort_reason);
}

void GroupState::fail_collective(bool timed_out, uint64_t collective_id, uint32_t rank, const char* stage) {
    if (timed_out) {
        std::ostringstream oss;
        oss << "[GPU][MP] rank " << rank << " timed out after " << m_collective_timeout.count() << " ms at the "
            << stage << " of collective " << collective_id
            << "; the group is aborted. Either another rank never reached this collective or its "
               "device work never completed.";
        abort_all(oss.str());
    }
    throw_if_aborted();

    OPENVINO_THROW("[GPU][MP] collective ", collective_id, " failed on rank ", rank, " at the ", stage);
}

void GroupState::note_collective_started(uint32_t rank) {
    std::call_once(m_watchdog_once, [this] {
        start_watchdog();
    });
    m_started[rank].fetch_add(1, std::memory_order_release);
}

void GroupState::start_watchdog() {
    // Also without a deadline: after an abort it keeps releasing what the devices wait for.
    m_watchdog = std::thread([this] {
        watchdog_loop();
    });
}

void GroupState::stop_watchdog() {
    if (!m_watchdog.joinable()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m_watchdog_mutex);
        m_watchdog_stop = true;
    }
    m_watchdog_cv.notify_all();
    m_watchdog.join();
}

void GroupState::watchdog_loop() {
    const bool deadline = m_collective_timeout.count() > 0;
    // Several polls within the deadline, or the reported timeout drifts well past it.
    const auto tick = std::max(std::chrono::milliseconds(50), m_collective_timeout / 4);
    // Once aborted, the releases repeat this often.
    constexpr auto release_tick = std::chrono::milliseconds(10);

    // Progress is asked of the devices, not of the bookkeeping: the host runs
    // ahead on purpose, and a large prefill hands over every collective of a
    // pass before one is accounted for. A group that is merely behind keeps
    // turning completion events green; a stuck one stops, and so do the hosts.
    uint64_t seen = 0;
    auto since = std::chrono::steady_clock::now();
    bool releasing = false;

    for (;;) {
        {
            std::unique_lock<std::mutex> lock(m_watchdog_mutex);
            const auto woken = [&] {
                return m_watchdog_stop || (!releasing && m_aborted.load(std::memory_order_acquire));
            };
            if (releasing) {
                m_watchdog_cv.wait_for(lock, release_tick, woken);
            } else if (deadline) {
                m_watchdog_cv.wait_for(lock, tick, woken);
            } else {
                m_watchdog_cv.wait(lock, woken);
            }
            if (m_watchdog_stop) {
                return;
            }
        }
        if (m_aborted.load(std::memory_order_acquire)) {
            // Repeated: a peer may hand over late, and a recording resets the events it waited on.
            release_all_waits();
            releasing = true;
            continue;
        }
        if (!deadline) {
            continue;
        }

        uint64_t signature = 0;
        uint64_t pending = 0;
        for (uint32_t r = 0; r < m_world_size; ++r) {
            signature += m_started[r].load(std::memory_order_acquire);
        }
        {
            std::lock_guard<std::mutex> lock(m_tracked_mutex);
            for (const auto* splice : m_tracked) {
                if (!splice->in_flight.load(std::memory_order_acquire)) {
                    continue;
                }
                // A finished splice stays in flight until its recording runs again: an idle group is not stuck.
                if (ze_api()->zeEventQueryStatus(splice->done) == ZE_RESULT_SUCCESS) {
                    ++signature;
                } else {
                    ++pending;
                }
            }
        }

        const auto now = std::chrono::steady_clock::now();
        // Idle, or something moved since the last tick. A signature that goes
        // down counts too: a rank consumed an event and spliced again.
        if (pending == 0 || signature != seen) {
            seen = signature;
            since = now;
            continue;
        }
        if (now - since < m_collective_timeout) {
            continue;
        }

        std::ostringstream oss;
        oss << "[GPU][MP] no collective has completed on any device for " << m_collective_timeout.count()
            << " ms while " << pending
            << " are outstanding. A rank's queue is waiting on a peer that never signalled.";
        abort_all(oss.str());
    }
}

void GroupState::release_all_waits() {
    const auto& api = ze_api();
    auto signal = [&](ze_event_handle_t ev) {
        if (ev != nullptr) {
            api->zeEventHostSignal(ev);
        }
    };
    for (const auto& set : m_events) {
        for (auto* ev : set.recv) {
            signal(ev);
        }
        for (auto* ev : set.step) {
            signal(ev);
        }
    }
    for (const auto& set : m_gather_events) {
        for (auto* ev : set.ev) {
            signal(ev);
        }
        for (auto* ev : set.ready) {
            signal(ev);
        }
    }
}

void GroupState::note_collective_done(uint32_t rank) {
    if ((!m_options.profiling_host && !m_options.profiling_device) || rank != 0) {
        return;
    }
    // An inference runs every collective of the model once.
    if (++m_rank0_collectives % m_num_collectives != 0) {
        return;
    }
    if (!m_dump_period.due()) {
        return;
    }
    emit_report();
}

void GroupState::emit_report() {
    const uint64_t first = m_reported_inferences + 1;
    m_reported_inferences = m_dump_period.calls();
    const auto& st = m_stats;
    const uint64_t calls = st.ar_calls[0].get();
    GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][REPORT] inferences " << first << ".." << m_reported_inferences << ": " << calls
              << " AllReduce calls on rank 0, payload mean "
              << (calls ? static_cast<double>(st.ar_bytes.get()) / 1024.0 / static_cast<double>(calls) : 0.0)
              << " KiB" << std::endl;
    if (m_options.profiling_host) {
        report_host_ranks();
        report_host_totals();
    }
    if (m_options.profiling_device) {
        report_device();
    }
    // Each report covers its own inferences only, so a prefill and a decode step are told apart.
    m_stats.start_window();
    std::lock_guard<std::mutex> lock(m_mailbox.mtx);
    m_stats.spread_ns = 0;
}

void GroupState::report_host_ranks() {
    const auto& st = m_stats;
    const uint64_t calls = std::max<uint64_t>(1, st.ar_calls[0].get());
    const double c = static_cast<double>(calls);
    auto us = [c](uint64_t v) {
        return static_cast<double>(v) / 1.0e3 / c;
    };

    GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|host] calls=" << calls << " arrival spread=" << us(st.spread_ns) << "us/call"
              << std::endl;
    for (uint32_t r = 0; r < m_world_size; ++r) {
        const double last_share = 100.0 * static_cast<double>(st.last_count[r].get()) / c;
        const uint64_t segments = st.seg_count[r].get();
        std::ostringstream segment;
        if (segments == 0) {
            segment << "segment: none yet";
        } else {
            segment << "segment mean=" << (static_cast<double>(st.seg_ns[r].get()) / 1.0e3 / static_cast<double>(segments))
                    << "us min=" << (static_cast<double>(st.seg_min_ns[r].get()) / 1.0e3)
                    << "us max=" << (static_cast<double>(st.seg_max_ns[r].get()) / 1.0e3) << "us";
        }
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|host]   rank " << r << ": late=" << us(st.late_ns[r].get()) << "us"
                  << " arrived_last=" << last_share << "%"
                  << "  ph1=" << us(st.ph1_ns[r].get()) << "us"
                  << " ph2=" << us(st.ph2_ns[r].get()) << "us  " << segment.str() << std::endl;
        const uint64_t p2_known =
            st.p2_rec_ns[r].get() + st.p2_wait_ns[r].get() + st.p2_reset_ns[r].get() + st.p2_append_ns[r].get();
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|host]     ph1 staging check=" << us(st.p2_gate_ns[r].get()) << "us"
                  << "  ph2 split: record=" << us(st.p2_rec_ns[r].get()) << "us"
                  << "(" << st.p2_rec_count[r].get() << "x)"
                  << " evt_wait=" << us(st.p2_wait_ns[r].get()) << "us"
                  << " evt_reset=" << us(st.p2_reset_ns[r].get()) << "us"
                  << "(" << st.p2_wait_count[r].get() << "x, blocked " << st.p2_block_count[r].get() << "x)"
                  << " append=" << us(st.p2_append_ns[r].get()) << "us"
                  << " rest=" << us(st.ph2_ns[r].get() - std::min(p2_known, st.ph2_ns[r].get())) << "us"
                  << std::endl;
        const uint64_t ahead_n = st.ahead_count[r].get();
        if (ahead_n > 0) {
            GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|host]     run-ahead: mean="
                      << static_cast<double>(st.ahead_sum[r].get()) / static_cast<double>(ahead_n)
                      << " splices max=" << st.ahead_max[r].get() << std::endl;
        }
    }
}

void GroupState::report_host_totals() {
    const auto& st = m_stats;
    const uint64_t calls = std::max<uint64_t>(1, st.ar_calls[0].get());
    const double c = static_cast<double>(calls);
    auto tms = [](uint64_t ns) {
        return static_cast<double>(ns) / 1.0e6;
    };
    GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][TOTAL|host] r0 calls=" << calls << " rebuilds=" << st.rebuilds.get()
              << " records=" << st.records.get() << "  totals: ph1=" << tms(st.ph1_ns[0].get()) << "ms"
              << " ph2=" << tms(st.ph2_ns[0].get()) << "ms"
              << " (record=" << tms(st.record_ns.get()) << "ms"
              << ", splice=" << tms(st.splice_ns.get()) << "ms)"
              << "  per-call: ph1=" << tms(st.ph1_ns[0].get()) / c << "ms"
              << " splice=" << tms(st.splice_ns.get()) / c << "ms"
              << " tail=" << tms(st.tail_ns.get()) / c << "ms" << std::endl;
    uint64_t pair = 0, ring = 0, halving = 0;
    for (uint32_t r = 0; r < m_world_size; ++r) {
        pair += st.n_pair[r].get();
        ring += st.n_ring[r].get();
        halving += st.n_halving[r].get();
    }
    GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][TOTAL|host]   schedule of " << (pair + ring + halving) << " recordings: pair=" << pair
              << " ring=" << ring << " halving=" << halving << std::endl;
    if (st.chunked_calls.get() != 0) {
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][TOTAL|host]   chunked: calls=" << st.chunked_calls.get()
                  << " chunks/call=" << static_cast<double>(st.chunks.get()) / static_cast<double>(st.chunked_calls.get())
                  << " max=" << st.max_chunks.get() << std::endl;
    }
    // Divided by recordings, not calls: recording is rare but lands in time to first token.
    const double rc = std::max<double>(1.0, static_cast<double>(st.records.get()));
    auto rec_ms = [](const Counter& v) {
        return static_cast<double>(v.get()) / 1.0e6;
    };
    GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][TOTAL|host]   record breakdown: records=" << st.records.get()
              << " per-record=" << tms(st.record_ns.get()) / rc << "ms"
              << " (drain=" << rec_ms(st.rec_drain_ns) / rc << "ms"
              << " reset=" << rec_ms(st.rec_reset_ns) / rc << "ms"
              << " append=" << (rec_ms(st.rec_build_ns) - rec_ms(st.rec_close_ns)) / rc << "ms"
              << " close=" << rec_ms(st.rec_close_ns) / rc << "ms)" << std::endl;
    const auto staging = get_staging_stats();
    GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][TOTAL|host]   staging: payload_capacity=" << (staging.payload_capacity_bytes / (1024.0 * 1024.0))
              << "MB"
              << " total=" << (staging.total_allocated_bytes / (1024.0 * 1024.0)) << "MB"
              << " grows=" << staging.growth_count
              << " allocations=" << staging.allocation_count
              << " stall=" << (static_cast<double>(st.staging_stall_ns.get()) / 1.0e6) << "ms"
              << " fixed=" << (m_fixed_staging_bytes / (1024.0 * 1024.0)) << "MB" << std::endl;
    for (uint32_t r = 0; r < m_world_size; ++r) {
        const uint64_t gc_calls = st.gather_calls[r].get();
        if (gc_calls == 0) {
            continue;
        }
        const auto gus = [gc_calls](uint64_t v) {
            return static_cast<double>(v) / 1.0e3 / static_cast<double>(gc_calls);
        };
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][TOTAL|host]   gather rank " << r << ": calls=" << gc_calls
                  << " spliced=" << st.gather_spliced[r].get() << " records=" << st.gather_records[r].get()
                  << " barrier=" << gus(st.gather_barrier_ns[r].get()) << "us"
                  << " append=" << gus(st.gather_append_ns[r].get()) << "us"
                  << " close=" << (static_cast<double>(st.gather_close_ns.get()) / 1.0e6) << "ms total"
                  << std::endl;
    }
}

void GroupState::report_device() {
    const auto& st = m_stats;
    uint64_t total_samples = 0;
    for (uint32_t r = 0; r < m_world_size; ++r) {
        total_samples += st.p2_dev_count[r].get();
    }
    if (total_samples == 0) {
        // A completion event is read when the same list is spliced again: the first numbers appear one or two
        // inferences later.
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|dev] no samples yet -- a collective's device time is read when it runs again"
                  << std::endl;
        return;
    }
    const double c = static_cast<double>(total_samples) / static_cast<double>(m_world_size);

    GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|dev] of the calls handed over in inferences " << st.dev_call_min.get() + 1 << ".."
              << st.dev_call_max.get() + 1 << " schedule=" << (m_world_size > 2 ? "ring/halving" : "pair")
              << " world=" << m_world_size << std::endl;
    uint64_t all_bytes = 0;
    uint64_t all_ns = 0;
    for (uint32_t r = 0; r < m_world_size; ++r) {
        const uint64_t samples = st.p2_dev_count[r].get();
        if (samples == 0) {
            continue;
        }
        const uint64_t ns = st.p2_dev_ns[r].get();
        const uint64_t bytes = st.dev_bytes[r].get();
        all_bytes += bytes;
        all_ns += ns;
        const double busy_us = static_cast<double>(ns) / 1.0e3 / static_cast<double>(samples);
        const double mb = static_cast<double>(bytes) / (1024.0 * 1024.0) / static_cast<double>(samples);
        // Bytes over queue occupancy: the rate the model sees, kernel and peer waits included.
        const double gbs =
            ns > 0 ? (static_cast<double>(bytes) / 1.0e9) / (static_cast<double>(ns) / 1.0e9) : 0.0;
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|dev]   rank " << r << ": queue busy mean=" << busy_us << "us"
                  << " max=" << (static_cast<double>(st.p2_dev_max_ns[r].get()) / 1.0e3) << "us(cid "
                  << st.p2_dev_max_cid[r].get() << ")"
                  << "  sent=" << mb << "MB/call"
                  << " effective=" << gbs << " GB/s"
                  << " (" << samples << " samples)" << std::endl;

        // Percentiles off the histogram, as bucket upper bounds.
        auto pct_us = [&](double frac) -> uint64_t {
            const auto want = static_cast<uint64_t>(static_cast<double>(samples) * frac);
            uint64_t seen = 0;
            for (uint32_t b = 0; b < CollectiveStats::kDevBuckets; ++b) {
                seen += st.p2_dev_hist[std::size_t{r} * CollectiveStats::kDevBuckets + b].get();
                if (seen >= want) {
                    return uint64_t{1} << (b + 1);
                }
            }
            return uint64_t{1} << CollectiveStats::kDevBuckets;
        };
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|dev]     queue busy under: p50=" << pct_us(0.50) << "us"
                  << " p90=" << pct_us(0.90) << "us"
                  << " p99=" << pct_us(0.99) << "us" << std::endl;

        const uint64_t gaps = st.dev_gap_count[r].get();
        if (gaps > 0) {
            const double gap_us = static_cast<double>(st.dev_gap_ns[r].get()) / 1.0e3 / static_cast<double>(gaps);
            const double duty = 100.0 * busy_us / (busy_us + gap_us);
            GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|dev]     between collectives: model=" << gap_us << "us"
                      << " -> collectives own " << duty << "% of device time"
                      << " (" << gaps << " gaps)" << std::endl;
        }
    }
    if (all_ns > 0) {
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][TOTAL|dev] across " << m_world_size
                  << " ranks: sent=" << (static_cast<double>(all_bytes) / (1024.0 * 1024.0) / c) << "MB/call"
                  << " aggregate="
                  << ((static_cast<double>(all_bytes) / 1.0e9) / (static_cast<double>(all_ns) / 1.0e9 / m_world_size))
                  << " GB/s"
                  << "  (time is queue occupancy, kernel and peer waits included)" << std::endl;
    }
    for (uint32_t r = 0; r < m_world_size; ++r) {
        const uint64_t gd = st.gather_dev_count[r].get();
        if (gd == 0) {
            continue;
        }
        const double busy_us = static_cast<double>(st.gather_dev_ns[r].get()) / 1.0e3 / static_cast<double>(gd);
        const double mb = static_cast<double>(st.gather_bytes[r].get()) / (1024.0 * 1024.0) / static_cast<double>(gd);
        GPU_DEBUG_THREAD_SAFE_COUT << "[GPU][MP][RANK|dev]   gather rank " << r << ": queue busy mean=" << busy_us << "us"
                  << " max=" << (static_cast<double>(st.gather_dev_max_ns[r].get()) / 1.0e3)
                  << "us  sent=" << mb << "MB/call"
                  << " (" << gd << " samples)" << std::endl;
    }
}

}  // namespace mp
}  // namespace ze
}  // namespace cldnn
