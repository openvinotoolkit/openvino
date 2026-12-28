// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Tests for the TP collectives: cldnn::ze::mp::GroupState and the recorders of
// the tp_allreduce and tp_gather impls (impls/ocl_v2/tp/).
//
// Goal: validate the L0 device-side AllReduce in isolation -- without the
// graph rewriter, the GPU graph, or the MP plugin's
// rendezvous of compile_model().  Catches problems with:
//   * cross-device USM visibility in a shared multi-device L0 context
//   * native-binary load into a different L0 context on the same device
//   * event signal/wait across devices
//   * rendezvous protocol reset between iterations
//   * plan rebuild on (ptr, n, dtype) change
//   * teardown order / leaks
//
// These need two discrete Intel GPUs under one L0 driver; without them the
// whole suite skips.

#ifdef OV_GPU_WITH_ZE_RT

// First: ze_common.hpp keeps the Level Zero symbol list it needs, which a
// plain include of openvino/zero_api.hpp before it would drop.
#include "impls/ocl_v2/tp/tp_allreduce_recorder.hpp"
#include "impls/ocl_v2/tp/tp_gather_recorder.hpp"
#include "ze/mp/mp_l0_shared_context.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <random>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "impls/ocl_v2/utils/jitter.hpp"
#include "impls/ocl_v2/utils/kernels_db.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/tp_allreduce.hpp"
#include "intel_gpu/primitives/tp_gather.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "primitive_inst.h"
#include "test_utils.h"
#include "ze/ze_device.hpp"

using cldnn::ze::mp::Channel;
using cldnn::ze::mp::CollectiveOptions;
using cldnn::ze::mp::GroupState;
using cldnn::ze::mp::MPL0SharedContext;
using cldnn::ze::mp::MPL0SharedContextPtr;
using ov::intel_gpu::ocl::TPAllReduceRecorder;
using ov::intel_gpu::ocl::TPGatherRecorder;

namespace {

/// A group with one channel per rank and, per collective and rank, the
/// recorder a primitive instance would hold -- driven the way the impls drive
/// them, one thread per rank.
class Collectives {
public:
    Collectives(MPL0SharedContextPtr shared,
                uint32_t world_size,
                size_t num_collectives,
                std::chrono::milliseconds timeout = std::chrono::milliseconds{5000},
                const CollectiveOptions& options = CollectiveOptions{},
                size_t fixed_staging_bytes = 0)
        : m_group(std::make_shared<GroupState>(shared, world_size, num_collectives, timeout, options,
                                               fixed_staging_bytes)),
          m_world_size(world_size) {
        for (uint32_t r = 0; r < world_size; ++r) {
            m_channels.push_back(std::make_shared<Channel>(m_group, r));
            if (fixed_staging_bytes != 0) {
                m_group->adopt_staging(r, GroupState::allocate_staging(shared, r, fixed_staging_bytes));
            }
        }
        for (size_t i = 0; i < num_collectives; ++i) {
            // Sparse and descending: the group may assume neither order nor density.
            m_ids.push_back(1000 - 7 * i);
            m_names.push_back("collective " + std::to_string(i));
        }
        for (size_t i = 0; i < num_collectives * world_size; ++i) {
            m_allreduce.push_back(std::make_unique<TPAllReduceRecorder>());
            m_gather.push_back(std::make_unique<TPGatherRecorder>());
        }
    }

    void allreduce(size_t collective,
                   uint32_t rank,
                   void* in,
                   void* out,
                   size_t n,
                   ov::element::Type dtype,
                   ze_kernel_handle_t kernel,
                   ze_command_list_handle_t model_queue = nullptr) {
        m_allreduce[slot(collective, rank)]->run(*m_channels[rank], m_ids.at(collective), m_names.at(collective), in,
                                                 out, n, dtype, kernel, model_queue);
    }

    void gather_to_root(size_t collective,
                        uint32_t rank,
                        void* in,
                        void* out,
                        size_t rows,
                        size_t slice_elems,
                        ov::element::Type dtype,
                        ze_command_list_handle_t model_queue = nullptr) {
        m_gather[slot(collective, rank)]->run(*m_channels[rank], m_ids.at(collective), m_names.at(collective), in, out,
                                              rows, slice_elems, dtype, model_queue);
    }

    const MPL0SharedContextPtr& shared_context() const {
        return m_group->shared_context();
    }
    bool is_ready() const {
        return m_group->is_ready();
    }
    bool is_aborted() const {
        return m_group->is_aborted();
    }
    bool run_spliced() const {
        return m_group->run_spliced();
    }
    void abort_all(const std::string& reason) {
        m_group->abort_all(reason);
    }
    void note_collective_started(uint32_t rank) {
        m_group->note_collective_started(rank);
    }
    GroupState::StagingStats get_staging_stats() const {
        return m_group->get_staging_stats();
    }

private:
    size_t slot(size_t collective, uint32_t rank) const {
        return collective * m_world_size + rank;
    }

    // Recorders last: they go first and hold the group until they have.
    std::shared_ptr<GroupState> m_group;
    uint32_t m_world_size;
    std::vector<uint64_t> m_ids;       // [collective]: what the orchestrator assigned
    std::vector<std::string> m_names;  // [collective]: what the impls pass as the primitive id
    std::vector<std::shared_ptr<Channel>> m_channels;
    std::vector<std::unique_ptr<TPAllReduceRecorder>> m_allreduce;
    std::vector<std::unique_ptr<TPGatherRecorder>> m_gather;
};

/// Non-fatal so it also works in helpers that return a value; the failing
/// expression is reported verbatim.
#define EXPECT_ZE(expr) EXPECT_EQ(ZE_RESULT_SUCCESS, (expr)) << #expr

// ---------------------------------------------------------------------------
// Pick the first `min_gpus` GPUs on the first L0 driver and build a shared
// context.  Returns nullptr when no driver has enough discrete GPUs, which the
// fixture treats as "skip".
// ---------------------------------------------------------------------------
MPL0SharedContextPtr make_shared_ctx(uint32_t min_gpus) {
    EXPECT_ZE(ov::zeInit(0));

    uint32_t dcount = 0;
    EXPECT_ZE(ov::zeDriverGet(&dcount, nullptr));
    if (dcount == 0)
        return nullptr;
    std::vector<ze_driver_handle_t> drivers(dcount);
    EXPECT_ZE(ov::zeDriverGet(&dcount, drivers.data()));

    for (auto drv : drivers) {
        uint32_t cnt = 0;
        ov::zeDeviceGet(drv, &cnt, nullptr);
        std::vector<ze_device_handle_t> all(cnt);
        ov::zeDeviceGet(drv, &cnt, all.data());

        std::vector<ze_device_handle_t> gpus;
        for (auto dh : all) {
            ze_device_properties_t p{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, nullptr};
            ov::zeDeviceGetProperties(dh, &p);
            // Prefer discrete GPUs; an integrated GPU shares system memory and
            // device USM allocations behave differently (the P2P paths the
            // collectives exercise do not apply meaningfully).
            const bool is_dgpu =
                (p.type == ZE_DEVICE_TYPE_GPU) && (p.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) == 0;
            if (is_dgpu)
                gpus.push_back(dh);
        }
        if (gpus.size() >= min_gpus) {
            if (ov::zeContextCreateEx == nullptr)
                return nullptr;
            ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
            ze_context_handle_t ctx = nullptr;
            EXPECT_ZE(ov::zeContextCreateEx(drv, &cd, min_gpus, gpus.data(), &ctx));

            auto shared = std::make_shared<MPL0SharedContext>();
            shared->driver = drv;
            shared->devices.assign(gpus.begin(), gpus.begin() + min_gpus);
            shared->context = ctx;
            return shared;
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Per-rank queue and list a test allocates and primes its device USM buffers with.
// (The group has queues of its own; these are independent.) What a test
// does not free itself, because it stopped early, goes with the object.
// ---------------------------------------------------------------------------
struct RankResources {
    ze_context_handle_t ctx{nullptr};
    ze_device_handle_t dev{nullptr};
    uint32_t ord{0};
    ze_command_queue_handle_t queue{nullptr};
    ze_command_list_handle_t list{nullptr};

    RankResources() = default;
    RankResources(const RankResources&) = delete;
    RankResources& operator=(const RankResources&) = delete;
    ~RankResources() {
        destroy();
    }

    static uint32_t pick_compute_ordinal(ze_device_handle_t d) {
        uint32_t qg = 0;
        ov::zeDeviceGetCommandQueueGroupProperties(d, &qg, nullptr);
        std::vector<ze_command_queue_group_properties_t> qgp(
            qg,
            {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, nullptr});
        ov::zeDeviceGetCommandQueueGroupProperties(d, &qg, qgp.data());
        for (uint32_t g = 0; g < qg; ++g) {
            if (qgp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)
                return g;
        }
        return 0;
    }

    void init(ze_context_handle_t c, ze_device_handle_t d) {
        ctx = c;
        dev = d;
        ord = pick_compute_ordinal(d);
        ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr};
        qd.ordinal = ord;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        EXPECT_ZE(ov::zeCommandQueueCreate(ctx, dev, &qd, &queue));
        ze_command_list_desc_t ld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr};
        ld.commandQueueGroupOrdinal = ord;
        EXPECT_ZE(ov::zeCommandListCreate(ctx, dev, &ld, &list));
    }

    void* alloc(size_t bytes) {
        ze_device_mem_alloc_desc_t mad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr};
        void* p = nullptr;
        EXPECT_ZE(ov::zeMemAllocDevice(ctx, &mad, bytes, 64, dev, &p));
        if (p != nullptr)
            allocations.push_back(p);
        return p;
    }

    /// Frees an allocation of this rank now.
    void release(void* p) {
        allocations.erase(std::remove(allocations.begin(), allocations.end(), p), allocations.end());
        ov::zeMemFree(ctx, p);
    }

    void copy_from_host(void* dev_ptr, const void* host, size_t bytes) {
        EXPECT_ZE(ov::zeCommandListReset(list));
        EXPECT_ZE(ov::zeCommandListAppendMemoryCopy(list, dev_ptr, host, bytes, nullptr, 0, nullptr));
        EXPECT_ZE(ov::zeCommandListClose(list));
        EXPECT_ZE(ov::zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr));
        EXPECT_ZE(ov::zeCommandQueueSynchronize(queue, UINT64_MAX));
    }

    void copy_to_host(void* host, const void* dev_ptr, size_t bytes) {
        EXPECT_ZE(ov::zeCommandListReset(list));
        EXPECT_ZE(ov::zeCommandListAppendMemoryCopy(list, host, dev_ptr, bytes, nullptr, 0, nullptr));
        EXPECT_ZE(ov::zeCommandListClose(list));
        EXPECT_ZE(ov::zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr));
        EXPECT_ZE(ov::zeCommandQueueSynchronize(queue, UINT64_MAX));
    }

    void destroy() {
        if (!allocations.empty() && !idle()) {
            // Left by a test that stopped early while the device may still use them: leaked, not freed under it.
            allocations.clear();
            immediate = nullptr;
            list = nullptr;
            queue = nullptr;
            return;
        }
        for (void* p : allocations)
            ov::zeMemFree(ctx, p);
        allocations.clear();
        if (immediate)
            ov::zeCommandListDestroy(immediate);
        if (list)
            ov::zeCommandListDestroy(list);
        if (queue)
            ov::zeCommandQueueDestroy(queue);
        immediate = nullptr;
        list = nullptr;
        queue = nullptr;
    }

    /// The in-order immediate list intel_gpu runs a model on, which is what
    /// the collectives are spliced into in production.  Created on demand:
    /// most cases take the synchronous fallback and do not need one.
    ze_command_list_handle_t model_queue() {
        if (immediate == nullptr) {
            ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr};
            qd.ordinal = ord;
            qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
            qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
            EXPECT_ZE(ov::zeCommandListCreateImmediate(ctx, dev, &qd, &immediate));
        }
        return immediate;
    }

    void wait_for_model_queue() {
        if (immediate != nullptr) {
            EXPECT_ZE(ov::zeCommandListHostSynchronize(immediate, UINT64_MAX));
        }
    }

    ze_command_list_handle_t immediate{nullptr};
    std::vector<void*> allocations;  // not released yet

private:
    bool idle() const {
        constexpr uint64_t timeout_ns = 5'000'000'000;
        return (queue == nullptr || ov::zeCommandQueueSynchronize(queue, timeout_ns) == ZE_RESULT_SUCCESS) &&
               (immediate == nullptr || ov::zeCommandListHostSynchronize(immediate, timeout_ns) == ZE_RESULT_SUCCESS);
    }
};

/// The model's reduction kernel (ocl_v2/tp_allreduce.cl), specialized the way
/// the GPU plugin specializes it and built in the shared context for each rank.
///
/// A context's kernels live until release_all(), which also keeps the context
/// itself alive until then: recordings name the kernels, so they have to
/// outlive every group of the test.
class ReduceKernels {
public:
    static ze_kernel_handle_t get(const MPL0SharedContextPtr& shared, uint32_t rank, ov::element::Type dtype) {
        std::lock_guard<std::mutex> lock(mutex());
        auto& built = registry()[shared.get()];
        built.shared = shared;
        auto& entry = built.kernels[{rank, dtype}];
        if (entry.kernel == nullptr) {
            entry = build(shared->context, shared->devices[rank], dtype);
        }
        return entry.kernel;
    }

    static void release_all() {
        std::lock_guard<std::mutex> lock(mutex());
        for (auto& [ctx, built] : registry()) {
            for (auto& [key, entry] : built.kernels) {
                if (entry.kernel)
                    ov::zeKernelDestroy(entry.kernel);
                if (entry.module)
                    ov::zeModuleDestroy(entry.module);
            }
        }
        registry().clear();
    }

private:
    struct Entry {
        ze_module_handle_t module{nullptr};
        ze_kernel_handle_t kernel{nullptr};
    };
    struct Built {
        MPL0SharedContextPtr shared;
        std::map<std::pair<uint32_t, ov::element::Type_t>, Entry> kernels;
    };

    static std::mutex& mutex() {
        static std::mutex m;
        return m;
    }
    static std::map<const MPL0SharedContext*, Built>& registry() {
        static std::map<const MPL0SharedContext*, Built> r;
        return r;
    }

    /// Inlines the batch headers the template includes, as the kernels cache does.
    static std::string inline_headers(const std::string& code, std::set<std::string>& seen) {
        static const std::regex include(R"(#include\s+\"([^\"]+)\")");
        std::string out;
        auto begin = code.cbegin();
        std::smatch m;
        while (std::regex_search(begin, code.cend(), m, include)) {
            out.append(begin, m[0].first);
            std::string name = m[1].str();
            name = name.substr(name.find_last_of('/') + 1);
            name = name.substr(0, name.find_last_of('.'));
            if (seen.insert(name).second) {
                out += inline_headers(std::string(ov::intel_gpu::ocl::SourcesDB::get_kernel_header(name)), seen) + "\n";
            }
            begin = m[0].second;
        }
        out.append(begin, code.cend());
        return out;
    }

    static Entry build(ze_context_handle_t ctx, ze_device_handle_t dev, ov::element::Type dtype) {
        std::string source = "#define KERNEL(name) __kernel void name\n";
        for (const auto* tensor : {"INPUT0", "OUTPUT"}) {
            for (const auto& jit : ov::intel_gpu::ocl::make_type_jit_constants(tensor, dtype))
                source += "#define " + jit.name + " " + jit.value + "\n";
        }
        std::set<std::string> seen;
        source += inline_headers(std::string(ov::intel_gpu::ocl::SourcesDB::get_kernel_template("tp_allreduce")), seen);

        ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC, nullptr};
        md.format = cldnn::ze::ze_module_format_oclc;
        md.inputSize = source.size() + 1;
        md.pInputModule = reinterpret_cast<const uint8_t*>(source.c_str());
        md.pBuildFlags = "-cl-mad-enable -cl-std=CL2.0";

        Entry entry;
        ze_module_build_log_handle_t log = nullptr;
        const ze_result_t built = ov::zeModuleCreate(ctx, dev, &md, &entry.module, &log);
        if (built != ZE_RESULT_SUCCESS) {
            size_t size = 0;
            ov::zeModuleBuildLogGetString(log, &size, nullptr);
            std::string text(size, ' ');
            ov::zeModuleBuildLogGetString(log, &size, text.data());
            ov::zeModuleBuildLogDestroy(log);
            ADD_FAILURE() << "building tp_allreduce.cl for " << dtype << " failed: " << text;
            return {};
        }
        ov::zeModuleBuildLogDestroy(log);

        ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr};
        kd.pKernelName = "tp_allreduce";
        EXPECT_ZE(ov::zeKernelCreate(entry.module, &kd, &entry.kernel));
        return entry;
    }
};

ze_kernel_handle_t reduce_kernel(const Collectives& coord, uint32_t rank, ov::element::Type dtype) {
    return ReduceKernels::get(coord.shared_context(), rank, dtype);
}

/// A stalled rendezvous would hang the runner forever, so give every test a
/// deadline.  gtest has already printed the test name by the time this fires.
struct Watchdog {
    std::atomic<bool> done{false};
    std::thread thread;

    explicit Watchdog(int seconds) {
        thread = std::thread([this, seconds] {
            for (int i = 0; i < seconds * 10; ++i) {
                if (done.load())
                    return;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            GTEST_LOG_(FATAL) << "watchdog: test did not finish in " << seconds << " s — hung";
        });
    }
    ~Watchdog() {
        done.store(true);
        if (thread.joinable())
            thread.join();
    }
};

/// Drive the collectives from one thread per rank, the way the plugin's
/// per-rank infer requests do.
///
/// `queues` is empty for the synchronous fallback and holds one immediate command
/// list per rank for the spliced path.
void run_collective(Collectives& coord,
                    size_t collective,
                    const std::vector<void*>& ins,
                    const std::vector<void*>& outs,
                    size_t n,
                    ov::element::Type dtype,
                    const std::vector<ze_command_list_handle_t>& queues = {}) {
    const auto ranks = static_cast<uint32_t>(ins.size());
    std::vector<std::thread> threads;
    threads.reserve(ranks);
    for (uint32_t r = 0; r < ranks; ++r) {
        threads.emplace_back([&, r] {
            auto* queue = queues.empty() ? nullptr : queues[r];
            EXPECT_NO_THROW(coord.allreduce(collective, r, ins[r], outs[r], n, dtype,
                                            reduce_kernel(coord, r, dtype), queue))
                << "rank " << r;
        });
    }
    for (auto& t : threads)
        t.join();
}

/// Same, for the Gather.  Only the root's buffer is written, so the other
/// ranks pass their own (ignored) destination.
void run_gather(Collectives& coord,
                size_t collective,
                const std::vector<void*>& ins,
                const std::vector<void*>& outs,
                size_t rows,
                size_t slice_elems,
                ov::element::Type dtype,
                const std::vector<ze_command_list_handle_t>& queues = {}) {
    const auto ranks = static_cast<uint32_t>(ins.size());
    std::vector<std::thread> threads;
    threads.reserve(ranks);
    for (uint32_t r = 0; r < ranks; ++r) {
        threads.emplace_back([&, r] {
            auto* queue = queues.empty() ? nullptr : queues[r];
            EXPECT_NO_THROW(
                coord.gather_to_root(collective, r, ins[r], outs[r], rows, slice_elems, dtype, queue))
                << "rank " << r;
        });
    }
    for (auto& t : threads)
        t.join();
}

/// Number of elements differing from `expected` by more than `tolerance`.
template <typename T>
size_t count_mismatches(const std::vector<T>& values, float expected, float tolerance) {
    return static_cast<size_t>(std::count_if(values.begin(), values.end(), [&](const T& value) {
        return std::fabs(static_cast<float>(value) - expected) > tolerance;
    }));
}

/// Device buffers for one collective, kept alive for as long as the caller
/// needs them.
///
/// Holding them matters: a plan is identified by the addresses it was recorded
/// from, so freeing a buffer and allocating another that lands on the same
/// address makes the recording look current while its residency list points at
/// an allocation the driver has destroyed.  Anything reusing one collective
/// across calls has to keep its buffers, which is also what the GPU plugin's
/// memory pool does in a real model.
struct CollectiveBuffers {
    std::vector<RankResources> rs;
    std::vector<void*> ins, outs;

    CollectiveBuffers(const MPL0SharedContextPtr& shared, uint32_t ranks, size_t bytes)
        : CollectiveBuffers(shared, ranks, bytes, bytes) {}

    /// A Gather's output holds every rank's slice, so it is sized apart.
    CollectiveBuffers(const MPL0SharedContextPtr& shared, uint32_t ranks, size_t in_bytes, size_t out_bytes)
        : rs(ranks),
          ins(ranks),
          outs(ranks) {
        for (uint32_t r = 0; r < ranks; ++r) {
            rs[r].init(shared->context, shared->devices[r]);
            ins[r] = rs[r].alloc(in_bytes);
            outs[r] = rs[r].alloc(out_bytes);
        }
    }
};

/// One AllReduce of `n` elements with rank r contributing (r + 1), checked on
/// every rank against the expected sum.  Values stay small so f16 counts them
/// exactly and a mismatch means misplacement, not rounding.
template <typename T>
void expect_allreduce_sum(Collectives& coord,
                          CollectiveBuffers& buffers,
                          size_t collective,
                          size_t n,
                          ov::element::Type dtype,
                          float tolerance) {
    const auto ranks = static_cast<uint32_t>(buffers.rs.size());
    const size_t bytes = n * sizeof(T);
    float expected = 0.0f;
    for (uint32_t r = 0; r < ranks; ++r) {
        const float value = static_cast<float>(r + 1);
        expected += value;
        std::vector<T> host(n, static_cast<T>(value));
        buffers.rs[r].copy_from_host(buffers.ins[r], host.data(), bytes);
    }

    run_collective(coord, collective, buffers.ins, buffers.outs, n, dtype);

    for (uint32_t r = 0; r < ranks; ++r) {
        std::vector<T> host(n);
        buffers.rs[r].copy_to_host(host.data(), buffers.outs[r], bytes);
        EXPECT_EQ(count_mismatches(host, expected, tolerance), 0u)
            << "n=" << n << " ranks=" << ranks << " rank " << r;
    }
}

// ---------------------------------------------------------------------------
// Fixture: probe the hardware once and skip the suite when it is not there.
// ---------------------------------------------------------------------------
class TPCollectivesTest : public ::testing::Test {
protected:
    /// Payload size for the cases that do not vary it themselves.
    static constexpr size_t elements = 64 * 1024;
    static constexpr float f16_tolerance = 1e-3f;
    static constexpr float f32_tolerance = 1e-5f;

    static constexpr const char* no_splicing = "driver has no immediate-append extension";
    static constexpr const char* no_halving = "halving needs a power-of-two world larger than a pair";

    static void SetUpTestSuite() {
        // Hold the ZeroApi singleton alive for the whole run, otherwise the
        // weak_ptr gets dropped and ze_loader is reloaded between every call,
        // wiping the driver list initialized by zeInit.
        zero_api = ov::ZeroApi::get_instance();
        if (ov::zeInit(0) != ZE_RESULT_SUCCESS)
            return;
        // Probe upwards so the wider cases know whether they can run.
        for (uint32_t n = 2; n <= 8; ++n) {
            if (make_shared_ctx(n) == nullptr)
                break;
            available_gpus = n;
        }
    }

    static void TearDownTestSuite() {
        zero_api.reset();
    }

    void SetUp() override {
        if (available_gpus < 2)
            GTEST_SKIP() << "need >= 2 discrete Intel GPUs under one L0 driver";
    }

    void TearDown() override {
        ReduceKernels::release_all();
    }

    static std::shared_ptr<ov::ZeroApi> zero_api;
    static uint32_t available_gpus;
};

std::shared_ptr<ov::ZeroApi> TPCollectivesTest::zero_api;
uint32_t TPCollectivesTest::available_gpus = 0;

/// The cases that run on every world size: the parameter is the number of ranks.
class TPCollectivesWorldTest : public TPCollectivesTest, public ::testing::WithParamInterface<uint32_t> {
protected:
    void SetUp() override {
        TPCollectivesTest::SetUp();
        if (!IsSkipped() && available_gpus < GetParam())
            GTEST_SKIP() << "needs " << GetParam() << " GPUs, found " << available_gpus;
    }
};

INSTANTIATE_TEST_SUITE_P(TP, TPCollectivesWorldTest, ::testing::Values(2u, 3u, 4u), [](const ::testing::TestParamInfo<uint32_t>& info) {
    return "world" + std::to_string(info.param);
});

TEST_F(TPCollectivesTest, InitTeardownIsStable) {
    Watchdog watchdog(30);

    for (int attempt = 0; attempt < 3; ++attempt) {
        auto shared = make_shared_ctx(2);
        auto coord = std::make_shared<Collectives>(shared, 2, /*collectives=*/4);
        EXPECT_TRUE(coord->is_ready()) << "attempt " << attempt;
        coord.reset();
        shared.reset();
    }
}

// The Gather writes a strided band of the root's buffer, one band per rank.
// The failure it is meant to catch is a wrong pitch or origin, which shows up
// as a band landing at the wrong column rather than as garbage, so the check
// is per element against the exact value that column should hold.
TEST_F(TPCollectivesTest, GatherToRootPlacesEveryRankSlice) {
    Watchdog watchdog(30);
    const uint32_t ranks = std::min(available_gpus, 4u);
    if (ranks < 2) {
        GTEST_SKIP() << "needs at least 2 GPUs";
    }

    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);

    // Deliberately not a round number of rows, and a slice that is not a
    // multiple of anything convenient.  The value at each position is unique
    // and stays below 2048, where f16 still counts integers exactly -- above
    // that its spacing is 2 and the comparison would flag rounding, not
    // misplacement.
    constexpr size_t rows = 5;
    constexpr size_t slice = 48;
    const size_t full = slice * ranks;

    CollectiveBuffers buffers(shared, ranks, rows * slice * sizeof(ov::float16), rows * full * sizeof(ov::float16));
    auto& rs = buffers.rs;

    // Rank r, row y, column x carries a value unique to that position, so a
    // band landing at the wrong column or row is visible as such.
    auto expected_at = [](uint32_t r, size_t y, size_t x) {
        return static_cast<float>(r * 256 + y * 48 + x);
    };
    for (uint32_t r = 0; r < ranks; ++r) {
        std::vector<ov::float16> host(rows * slice);
        for (size_t y = 0; y < rows; ++y) {
            for (size_t x = 0; x < slice; ++x) {
                host[y * slice + x] = ov::float16(expected_at(r, y, x));
            }
        }
        rs[r].copy_from_host(buffers.ins[r], host.data(), host.size() * sizeof(ov::float16));
    }

    std::vector<ov::float16> poison(rows * full, ov::float16(-1.0f));
    rs[0].copy_from_host(buffers.outs[0], poison.data(), poison.size() * sizeof(ov::float16));

    run_gather(*coord, 0, buffers.ins, buffers.outs, rows, slice, ov::element::f16);

    std::vector<ov::float16> got(rows * full);
    rs[0].copy_to_host(got.data(), buffers.outs[0], got.size() * sizeof(ov::float16));

    size_t wrong = 0;
    for (uint32_t r = 0; r < ranks; ++r) {
        for (size_t y = 0; y < rows; ++y) {
            for (size_t x = 0; x < slice; ++x) {
                const float want = expected_at(r, y, x);
                const float have = static_cast<float>(got[y * full + r * slice + x]);
                if (std::fabs(have - want) > 0.5f) {
                    ++wrong;
                }
            }
        }
    }
    EXPECT_EQ(wrong, 0u) << "gathered matrix differs in " << wrong << " of " << (rows * full)
                         << " elements";
}

TEST_F(TPCollectivesTest, AllReduceF16) {
    Watchdog watchdog(30);
    auto shared = make_shared_ctx(2);
    auto coord = std::make_shared<Collectives>(shared, 2, 1);
    CollectiveBuffers buffers(shared, 2, elements * sizeof(ov::float16));
    expect_allreduce_sum<ov::float16>(*coord, buffers, 0, elements, ov::element::f16, f16_tolerance);
}

TEST_F(TPCollectivesTest, AllReduceF32) {
    Watchdog watchdog(30);
    auto shared = make_shared_ctx(2);
    auto coord = std::make_shared<Collectives>(shared, 2, 1);

    const size_t bytes = elements * sizeof(float);
    CollectiveBuffers buffers(shared, 2, bytes);
    auto& rs = buffers.rs;

    std::vector<float> h0(elements, 1.5f), h1(elements, 2.25f);
    rs[0].copy_from_host(buffers.ins[0], h0.data(), bytes);
    rs[1].copy_from_host(buffers.ins[1], h1.data(), bytes);

    run_collective(*coord, 0, buffers.ins, buffers.outs, elements, ov::element::f32);

    std::vector<float> r0(elements), r1(elements);
    rs[0].copy_to_host(r0.data(), buffers.outs[0], bytes);
    rs[1].copy_to_host(r1.data(), buffers.outs[1], bytes);

    EXPECT_EQ(count_mismatches(r0, 3.75f, f32_tolerance), 0u) << "rank 0";
    EXPECT_EQ(count_mismatches(r1, 3.75f, f32_tolerance), 0u) << "rank 1";
}

// Pointers stay stable across iterations, so the plan is built once and reused.
// A stale plan or a rendezvous that does not reset would surface as the
// previous iteration's values.
//   iteration k:  rank0 = k+1, rank1 = k+2  ->  expected = 2k+3
TEST_F(TPCollectivesTest, ReusesPlanAcrossIterations) {
    Watchdog watchdog(60);
    auto shared = make_shared_ctx(2);
    auto coord = std::make_shared<Collectives>(shared, 2, 1);

    const size_t bytes = elements * sizeof(ov::float16);
    CollectiveBuffers buffers(shared, 2, bytes);
    auto& rs = buffers.rs;

    std::vector<ov::float16> h0(elements), h1(elements), r0(elements), r1(elements);
    for (int k = 0; k < 5; ++k) {
        std::fill(h0.begin(), h0.end(), ov::float16(static_cast<float>(k + 1)));
        std::fill(h1.begin(), h1.end(), ov::float16(static_cast<float>(k + 2)));
        rs[0].copy_from_host(buffers.ins[0], h0.data(), bytes);
        rs[1].copy_from_host(buffers.ins[1], h1.data(), bytes);

        run_collective(*coord, 0, buffers.ins, buffers.outs, elements, ov::element::f16);

        rs[0].copy_to_host(r0.data(), buffers.outs[0], bytes);
        rs[1].copy_to_host(r1.data(), buffers.outs[1], bytes);

        const float expected = static_cast<float>(2 * k + 3);
        EXPECT_EQ(count_mismatches(r0, expected, f16_tolerance), 0u) << "iteration " << k << " rank 0";
        EXPECT_EQ(count_mismatches(r1, expected, f16_tolerance), 0u) << "iteration " << k << " rank 1";
    }
}

// The staging grows to the largest payload seen and never shrinks, so the
// trailing smaller size must not trigger a fourth reallocation.
TEST_F(TPCollectivesTest, GrowsStagingOnSizeChange) {
    Watchdog watchdog(60);
    auto shared = make_shared_ctx(2);
    auto coord = std::make_shared<Collectives>(shared, 2, 1);

    for (size_t n : {size_t{1024}, size_t{2048}, size_t{4096}, size_t{1024}}) {
        const size_t bytes = n * sizeof(ov::float16);
        CollectiveBuffers buffers(shared, 2, bytes);
        auto& rs = buffers.rs;
        std::vector<ov::float16> h0(n, ov::float16(5.0f));
        std::vector<ov::float16> h1(n, ov::float16(7.0f));
        rs[0].copy_from_host(buffers.ins[0], h0.data(), bytes);
        rs[1].copy_from_host(buffers.ins[1], h1.data(), bytes);

        run_collective(*coord, 0, buffers.ins, buffers.outs, n, ov::element::f16);

        std::vector<ov::float16> r0(n), r1(n);
        rs[0].copy_to_host(r0.data(), buffers.outs[0], bytes);
        rs[1].copy_to_host(r1.data(), buffers.outs[1], bytes);
        EXPECT_EQ(count_mismatches(r0, 12.0f, f16_tolerance), 0u) << "n=" << n << " rank 0";
        EXPECT_EQ(count_mismatches(r1, 12.0f, f16_tolerance), 0u) << "n=" << n << " rank 1";
    }

    const auto stats = coord->get_staging_stats();
    const size_t expected_capacity = 4096 * sizeof(ov::float16);
    EXPECT_EQ(stats.payload_capacity_bytes, expected_capacity);
    // Per rank, and per set of staging: two ranks holding two sets each.
    EXPECT_EQ(stats.total_allocated_bytes, 2 * 2 * expected_capacity)
        << "the staging should hold one max-sized allocation per rank and buffer";
    EXPECT_EQ(stats.growth_count, 3u) << "the staging must grow only for 1024, 2048 and 4096";
    EXPECT_EQ(stats.allocation_count, 6u) << "two ranks must allocate two buffers per growth";
}

// Collective slots are used one after another -- the way per-layer AllReduce
// ops appear in a transformer forward pass -- each with its own recording, all
// sharing one bounded staging per rank.
TEST_F(TPCollectivesTest, ReusesCollectiveSlotsSequentially) {
    Watchdog watchdog(60);
    auto shared = make_shared_ctx(2);
    auto coord = std::make_shared<Collectives>(shared, 2, 2);

    const size_t bytes = elements * sizeof(ov::float16);
    CollectiveBuffers slots[2] = {{shared, 2, bytes}, {shared, 2, bytes}};

    // Change the values every repetition and check immediately.  This catches
    // executing a stale command list left behind by the other slot.
    for (int rep = 0; rep < 3; ++rep) {
        const float operands[2][2] = {{static_cast<float>(rep + 1), static_cast<float>(rep + 2)},
                                      {static_cast<float>(rep + 4), static_cast<float>(rep + 5)}};
        for (int s = 0; s < 2; ++s) {
            for (uint32_t r = 0; r < 2; ++r) {
                std::vector<ov::float16> host(elements, ov::float16(operands[s][r]));
                slots[s].rs[r].copy_from_host(slots[s].ins[r], host.data(), bytes);
            }
        }

        for (int s = 0; s < 2; ++s) {
            run_collective(*coord, s, slots[s].ins, slots[s].outs, elements, ov::element::f16);

            const float expected = operands[s][0] + operands[s][1];
            for (uint32_t r = 0; r < 2; ++r) {
                std::vector<ov::float16> host(elements);
                slots[s].rs[r].copy_to_host(host.data(), slots[s].outs[r], bytes);
                EXPECT_EQ(count_mismatches(host, expected, f16_tolerance), 0u)
                    << "repetition " << rep << " slot " << s << " rank " << r;
            }
        }
    }

    const auto stats = coord->get_staging_stats();
    EXPECT_EQ(stats.payload_capacity_bytes, bytes) << "capacity must equal the largest collective payload";
    // Two ranks, and two sets of staging per rank so that consecutive
    // instances of a collective never share bytes.  What must not appear in
    // this figure is the number of collective slots.
    EXPECT_EQ(stats.total_allocated_bytes, 2 * 2 * bytes) << "the staging size must not depend on the slot count";
    EXPECT_EQ(stats.growth_count, 1u) << "equal-size slots must share the first allocation";
    EXPECT_EQ(stats.allocation_count, 2u) << "two ranks must own one allocation per rank";
}

// Input and output may alias: a row-parallel MatMul output is reduced in place
// rather than through a second buffer.
TEST_F(TPCollectivesTest, SupportsInPlaceAllReduce) {
    Watchdog watchdog(30);
    auto shared = make_shared_ctx(2);
    auto coord = std::make_shared<Collectives>(shared, 2, 1);

    const size_t bytes = elements * sizeof(ov::float16);
    CollectiveBuffers buffers(shared, 2, bytes);
    auto& rs = buffers.rs;

    std::vector<ov::float16> h0(elements, ov::float16(1.0f));
    std::vector<ov::float16> h1(elements, ov::float16(2.0f));
    rs[0].copy_from_host(buffers.ins[0], h0.data(), bytes);
    rs[1].copy_from_host(buffers.ins[1], h1.data(), bytes);

    run_collective(*coord, 0, buffers.ins, buffers.ins, elements, ov::element::f16);

    std::vector<ov::float16> r0(elements), r1(elements);
    rs[0].copy_to_host(r0.data(), buffers.ins[0], bytes);
    rs[1].copy_to_host(r1.data(), buffers.ins[1], bytes);
    EXPECT_EQ(count_mismatches(r0, 3.0f, f16_tolerance), 0u) << "rank 0";
    EXPECT_EQ(count_mismatches(r1, 3.0f, f16_tolerance), 0u) << "rank 1";
}

// Every other case runs two ranks.  The reduction tree and the rendezvous both
// depend on the world size, so exercise wider worlds as well.
TEST_P(TPCollectivesWorldTest, AllReduceRepeatsOnOneSlot) {
    Watchdog watchdog(120);
    const uint32_t ranks = GetParam();

    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);

    const size_t bytes = elements * sizeof(ov::float16);
    CollectiveBuffers buffers(shared, ranks, bytes);
    auto& rs = buffers.rs;

    // Several iterations on the same collective slot: the recordings clear
    // their own events from the recorded command lists, and a reset that
    // lands in the wrong list only shows up from the second call on, when
    // a stale signal lets a wait through early.
    for (uint32_t k = 0; k < 5; ++k) {
        SCOPED_TRACE("iteration " + std::to_string(k));
        float expected = 0.0f;
        for (uint32_t r = 0; r < ranks; ++r) {
            // A distinct value per rank, so a rank missing from the sum is
            // visible in the total rather than hidden by equal operands.
            const float value = static_cast<float>(r + 1 + k);
            expected += value;
            std::vector<ov::float16> host(elements, ov::float16(value));
            rs[r].copy_from_host(buffers.ins[r], host.data(), bytes);
        }

        run_collective(*coord, 0, buffers.ins, buffers.outs, elements, ov::element::f16);

        for (uint32_t r = 0; r < ranks; ++r) {
            std::vector<ov::float16> host(elements);
            rs[r].copy_to_host(host.data(), buffers.outs[r], bytes);
            EXPECT_EQ(count_mismatches(host, expected, f16_tolerance), 0u) << "rank " << r;
        }
    }
}

// A collective only completes if every rank shows up.  These cases cover
// what happens when that does not hold: the group must fail loudly instead of
// parking the calling threads forever.

/// The failure cases: a pair and four ranks, since nothing of the failure handling depends on a power of two.
class TPCollectivesFailureTest : public TPCollectivesWorldTest {};

INSTANTIATE_TEST_SUITE_P(TP, TPCollectivesFailureTest, ::testing::Values(2u, 4u), [](const ::testing::TestParamInfo<uint32_t>& info) {
    return "world" + std::to_string(info.param);
});

TEST_P(TPCollectivesFailureTest, MissingRankTimesOut) {
    Watchdog watchdog(30);
    const uint32_t ranks = GetParam();
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{300});

    // The last rank never calls, so the enter barrier can never be satisfied.  The
    // buffers are real but never read: execution is not reached.
    CollectiveBuffers buffers(shared, ranks, elements * sizeof(float));
    std::vector<ze_kernel_handle_t> kernels;
    for (uint32_t r = 0; r < ranks; ++r)
        kernels.push_back(reduce_kernel(*coord, r, ov::element::f32));

    std::vector<std::thread> threads;
    for (uint32_t r = 0; r + 1 < ranks; ++r) {
        threads.emplace_back([&, r] {
            EXPECT_THROW(coord->allreduce(0, r, buffers.ins[r], buffers.outs[r], elements, ov::element::f32, kernels[r]), ov::Exception) << "rank " << r;
        });
    }
    for (auto& t : threads)
        t.join();
    EXPECT_TRUE(coord->is_aborted());

    // The device queues are left in an unknown state, so the group stays
    // failed and rejects further work immediately rather than after a timeout.
    const auto before = std::chrono::steady_clock::now();
    EXPECT_THROW(coord->allreduce(0, 0, buffers.ins[0], buffers.outs[0], elements, ov::element::f32, kernels[0]), ov::Exception);
    EXPECT_LT(std::chrono::steady_clock::now() - before, std::chrono::milliseconds{300});
}

TEST_P(TPCollectivesFailureTest, AbortReleasesWaitingRank) {
    Watchdog watchdog(30);
    const uint32_t ranks = GetParam();
    auto shared = make_shared_ctx(ranks);
    // No timeout: the only thing that can release the waiters is the abort.
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{0});
    // Valid calls: invalid arguments fail before the rendezvous.
    CollectiveBuffers buffers(shared, ranks, elements * sizeof(float));
    std::vector<ze_kernel_handle_t> kernels;
    for (uint32_t r = 0; r < ranks; ++r)
        kernels.push_back(reduce_kernel(*coord, r, ov::element::f32));

    std::atomic<uint32_t> returned{0};
    std::vector<std::string> errors(ranks);
    std::vector<std::thread> waiters;
    for (uint32_t r = 1; r < ranks; ++r) {
        waiters.emplace_back([&, r] {
            try {
                coord->allreduce(0, r, buffers.ins[r], buffers.outs[r], elements, ov::element::f32, kernels[r]);
            } catch (const ov::Exception& e) {
                errors[r] = e.what();
            }
            ++returned;
        });
    }

    // Rank 0 never calls, so the waiters park at the call rendezvous.
    std::this_thread::sleep_for(std::chrono::milliseconds{200});
    EXPECT_EQ(returned.load(), 0u) << "a waiter left before the abort";
    coord->abort_all("test-initiated abort");

    for (auto& t : waiters)
        t.join();
    for (uint32_t r = 1; r < ranks; ++r)
        EXPECT_NE(errors[r].find("test-initiated abort"), std::string::npos) << "rank " << r << ": " << errors[r];
    EXPECT_TRUE(coord->is_aborted());
}

// Ranks that reach different collectives at the same call must fail it rather
// than reduce unrelated tensors together.
TEST_P(TPCollectivesFailureTest, RanksAtDifferentCollectivesFailTheCall) {
    Watchdog watchdog(30);
    const uint32_t ranks = GetParam();
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 2);

    CollectiveBuffers buffers(shared, ranks, elements * sizeof(ov::float16));
    std::vector<ze_kernel_handle_t> kernels;
    for (uint32_t r = 0; r < ranks; ++r)
        kernels.push_back(reduce_kernel(*coord, r, ov::element::f16));

    // Same size and type, so only the collective's id tells the calls apart; rank 0 alone is at the other one.
    std::vector<std::string> errors(ranks);
    std::vector<std::thread> threads;
    for (uint32_t r = 0; r < ranks; ++r) {
        threads.emplace_back([&, r] {
            try {
                coord->allreduce(/*collective=*/r == 0 ? 1 : 0, r, buffers.ins[r], buffers.outs[r], elements, ov::element::f16, kernels[r]);
            } catch (const ov::Exception& e) {
                errors[r] = e.what();
            }
        });
    }
    for (auto& t : threads)
        t.join();

    EXPECT_TRUE(coord->is_aborted());
    for (uint32_t r = 0; r < ranks; ++r)
        EXPECT_NE(errors[r].find("ranks disagree on call"), std::string::npos) << "rank " << r << ": " << errors[r];
}

// Once a collective is spliced into the model queue there is no host-side wait left
// to time out: a rank that never signals leaves its peers waiting on the
// device, where Level Zero has no deadline.  The watchdog is what notices, and
// what it must not do is mistake a host that is deliberately running ahead for
// a group that has died -- a 32k prefill hands over every collective of a pass
// before a single one is accounted for.

TEST_P(TPCollectivesFailureTest, WatchdogLeavesAGroupWithNothingOutstandingAlone) {
    Watchdog watchdog(30);
    const uint32_t ranks = GetParam();
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{200});

    // Collectives handed over and none of them reported back, for several
    // times the deadline.  Nothing was actually spliced, so nothing is
    // outstanding on any device and the group is idle, not stuck.
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds{800};
    while (std::chrono::steady_clock::now() < until) {
        for (uint32_t r = 0; r < ranks; ++r)
            coord->note_collective_started(r);
        std::this_thread::sleep_for(std::chrono::milliseconds{30});
    }
    EXPECT_FALSE(coord->is_aborted());
}

/// How the ranks exchange their data: the AllReduce as a pair, on the ring or by halving, or the Gather.
struct Exchange {
    std::string name;
    uint32_t world;
    bool gather;
    bool enable_halving;
};

void PrintTo(const Exchange& exchange, std::ostream* os) {
    *os << exchange.name;
}

/// The cases where what a peer waits for on its device depends on the exchange.
class TPCollectivesExchangeTest : public TPCollectivesTest, public ::testing::WithParamInterface<Exchange> {
protected:
    static constexpr size_t gather_rows = 4;
    static constexpr size_t gather_slice = 1024;
    // Under the default halving ceiling, so four ranks take halving unless it is disabled.
    static constexpr size_t exchange_elements = gather_rows * gather_slice;

    void SetUp() override {
        TPCollectivesTest::SetUp();
        if (!IsSkipped() && available_gpus < GetParam().world)
            GTEST_SKIP() << "needs " << GetParam().world << " GPUs, found " << available_gpus;
    }

    std::shared_ptr<Collectives> make_collectives(const MPL0SharedContextPtr& shared, size_t calls, std::chrono::milliseconds timeout) const {
        CollectiveOptions options;
        options.enable_halving = GetParam().enable_halving;
        return std::make_shared<Collectives>(shared, GetParam().world, calls, timeout, options);
    }

    /// One rank's input, and room for every rank's slice on the root.
    CollectiveBuffers make_buffers(const MPL0SharedContextPtr& shared) const {
        const size_t bytes = exchange_elements * sizeof(ov::float16);
        return CollectiveBuffers(shared, GetParam().world, bytes, bytes * GetParam().world);
    }

    void run(Collectives& coord, size_t collective, CollectiveBuffers& buffers, const std::vector<ze_command_list_handle_t>& queues = {}) const {
        if (GetParam().gather)
            run_gather(coord, collective, buffers.ins, buffers.outs, gather_rows, gather_slice, ov::element::f16, queues);
        else
            run_collective(coord, collective, buffers.ins, buffers.outs, exchange_elements, ov::element::f16, queues);
    }

    /// Rank `rank`'s part of collective 0 alone.
    void call(Collectives& coord, uint32_t rank, CollectiveBuffers& buffers) const {
        if (GetParam().gather)
            coord.gather_to_root(0, rank, buffers.ins[rank], buffers.outs[rank], gather_rows, gather_slice, ov::element::f16);
        else
            coord.allreduce(0, rank, buffers.ins[rank], buffers.outs[rank], exchange_elements, ov::element::f16, reduce_kernel(coord, rank, ov::element::f16));
    }

    /// One call with rank r giving r + 1: the sum on every rank, or every rank's band on the root.
    void expect_call(Collectives& coord, CollectiveBuffers& buffers, bool spliced) const {
        const uint32_t ranks = GetParam().world;
        const size_t bytes = exchange_elements * sizeof(ov::float16);
        std::vector<ze_command_list_handle_t> queues;
        for (uint32_t r = 0; r < ranks; ++r) {
            std::vector<ov::float16> host(exchange_elements, ov::float16(static_cast<float>(r + 1)));
            buffers.rs[r].copy_from_host(buffers.ins[r], host.data(), bytes);
            if (spliced)
                queues.push_back(buffers.rs[r].model_queue());
        }
        run(coord, 0, buffers, queues);
        for (uint32_t r = 0; r < ranks; ++r)
            buffers.rs[r].wait_for_model_queue();

        if (GetParam().gather) {
            std::vector<ov::float16> root(exchange_elements * ranks);
            buffers.rs[0].copy_to_host(root.data(), buffers.outs[0], root.size() * sizeof(ov::float16));
            size_t wrong = 0;
            for (size_t i = 0; i < root.size(); ++i)
                wrong += static_cast<float>(root[i]) != static_cast<float>(i % (gather_slice * ranks) / gather_slice + 1);
            EXPECT_EQ(wrong, 0u) << "on the root";
            return;
        }
        const auto expected = static_cast<float>(ranks * (ranks + 1) / 2);
        for (uint32_t r = 0; r < ranks; ++r) {
            std::vector<ov::float16> host(exchange_elements);
            buffers.rs[r].copy_to_host(host.data(), buffers.outs[r], bytes);
            EXPECT_EQ(count_mismatches(host, expected, f16_tolerance), 0u) << "rank " << r;
        }
    }
};

INSTANTIATE_TEST_SUITE_P(TP,
                         TPCollectivesExchangeTest,
                         ::testing::Values(Exchange{"world2_pair", 2, false, true},
                                           Exchange{"world4_halving", 4, false, true},
                                           Exchange{"world4_ring", 4, false, false},
                                           Exchange{"world2_gather", 2, true, true},
                                           Exchange{"world4_gather", 4, true, true}),
                         [](const ::testing::TestParamInfo<Exchange>& info) {
                             return info.param.name;
                         });

TEST_P(TPCollectivesExchangeTest, WatchdogLeavesARunningGroupAlone) {
    Watchdog watchdog(30);
    auto shared = make_shared_ctx(GetParam().world);
    auto coord = make_collectives(shared, 1, std::chrono::milliseconds{200});
    auto buffers = make_buffers(shared);

    // Real collectives, run for several times the deadline.  The watchdog
    // polls the devices while this happens and must find them progressing.
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds{800};
    while (std::chrono::steady_clock::now() < until) {
        run(*coord, 0, buffers);
    }
    EXPECT_FALSE(coord->is_aborted());
}

// ---------------------------------------------------------------------------
// Payload shapes.
//
// Every case above reduces 64K elements, which is a whole number of the
// 128-element alignment unit the schedules split by.  The branches that handle
// what is left over -- a chunk that comes out empty, a range shorter than one
// unit -- are never reached by that size, and they are exactly the ones a
// misplaced offset hides in.
// ---------------------------------------------------------------------------

// A payload shorter than the alignment unit leaves every chunk but the first
// empty, and one shorter than the world size leaves whole ranks with nothing to
// send.  Both have to signal their step anyway or a peer waits forever.
class TPCollectivesPayloadTest : public TPCollectivesTest, public ::testing::WithParamInterface<size_t> {};

TEST_P(TPCollectivesPayloadTest, AllReduceHandlesPayloadsBelowTheAlignmentUnit) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    const size_t n = GetParam();
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);
    CollectiveBuffers buffers(shared, ranks, n * sizeof(ov::float16));
    expect_allreduce_sum<ov::float16>(*coord, buffers, 0, n, ov::element::f16, f16_tolerance);
    EXPECT_FALSE(coord->is_aborted());
}

INSTANTIATE_TEST_SUITE_P(TP,
                         TPCollectivesPayloadTest,
                         ::testing::Values(size_t{1}, size_t{2}, size_t{63}, size_t{127}, size_t{128}, size_t{129}),
                         [](const ::testing::TestParamInfo<size_t>& info) {
                             return "n" + std::to_string(info.param);
                         });

/// The number of ranks, whether halving is allowed and the payload in elements.
using WorldPayload = std::tuple<uint32_t, bool, size_t>;

class TPCollectivesWorldPayloadTest : public TPCollectivesTest, public ::testing::WithParamInterface<WorldPayload> {};

// Sizes chosen so that neither the world size nor the alignment divides them:
// the last populated chunk is clipped to the payload and the tail must not run
// past it.
TEST_P(TPCollectivesWorldPayloadTest, AllReduceHandlesPayloadsThatDoNotDivide) {
    Watchdog watchdog(120);
    const auto [ranks, halving, n] = GetParam();
    if (available_gpus < ranks)
        GTEST_SKIP() << "needs " << ranks << " GPUs, found " << available_gpus;
    auto shared = make_shared_ctx(ranks);
    CollectiveOptions config;
    config.enable_halving = halving;
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{5000}, config);
    CollectiveBuffers buffers(shared, ranks, n * sizeof(float));
    expect_allreduce_sum<float>(*coord, buffers, 0, n, ov::element::f32, f32_tolerance);
    EXPECT_FALSE(coord->is_aborted());
}

INSTANTIATE_TEST_SUITE_P(TP,
                         TPCollectivesWorldPayloadTest,
                         ::testing::Combine(::testing::Values(2u, 3u, 4u), ::testing::Bool(), ::testing::Values(size_t{1021}, size_t{4099})),
                         [](const ::testing::TestParamInfo<WorldPayload>& info) {
                             return "world" + std::to_string(std::get<0>(info.param)) + (std::get<1>(info.param) ? "_halving_allowed" : "_ring_only") + "_n" +
                                    std::to_string(std::get<2>(info.param));
                         });

// ---------------------------------------------------------------------------
// Schedule selection.
//
// record_rank picks halving over the ring when the world is a power of two and
// the payload fits under halving_max_bytes.  Both arms have to produce the same
// numbers, and the existing cases only ever take one of them for a given world.
// ---------------------------------------------------------------------------

// The parameter allows halving or leaves the ring only.
class TPCollectivesScheduleTest : public TPCollectivesTest, public ::testing::WithParamInterface<bool> {};

TEST_P(TPCollectivesScheduleTest, RingAndHalvingAgree) {
    Watchdog watchdog(120);
    if (available_gpus < 4)
        GTEST_SKIP() << no_halving;

    auto shared = make_shared_ctx(4);
    constexpr size_t n = 8 * 1024;
    CollectiveOptions config;
    config.enable_halving = GetParam();
    auto coord = std::make_shared<Collectives>(shared, 4, 1, std::chrono::milliseconds{5000}, config);
    CollectiveBuffers buffers(shared, 4, n * sizeof(float));
    expect_allreduce_sum<float>(*coord, buffers, 0, n, ov::element::f32, f32_tolerance);
    EXPECT_FALSE(coord->is_aborted());
}

INSTANTIATE_TEST_SUITE_P(TP, TPCollectivesScheduleTest, ::testing::Bool(), [](const ::testing::TestParamInfo<bool>& info) {
    return info.param ? "halving" : "ring";
});

// The ceiling is a per-collective decision, so one recorder can record
// halving for a small payload and the ring for a large one.  Lowering the
// ceiling puts the flip within reach of a test-sized payload.
TEST_F(TPCollectivesTest, ScheduleFlipsAtTheHalvingCeiling) {
    Watchdog watchdog(120);
    if (available_gpus < 4)
        GTEST_SKIP() << no_halving;

    auto shared = make_shared_ctx(4);
    constexpr size_t ceiling_elems = 2048;  // f32 -> 8 KB
    CollectiveOptions config;
    config.halving_max_bytes = ceiling_elems * sizeof(float);
    auto coord =
        std::make_shared<Collectives>(shared, 4, 1, std::chrono::milliseconds{5000}, config);

    // Under, exactly at, and over the ceiling, on the same collective slot and
    // the same buffers: the last call has to re-record from halving to the ring
    // in place.
    CollectiveBuffers buffers(shared, 4, ceiling_elems * 2 * sizeof(float));
    for (size_t n : {ceiling_elems / 2, ceiling_elems, ceiling_elems * 2}) {
        SCOPED_TRACE("n=" + std::to_string(n));
        expect_allreduce_sum<float>(*coord, buffers, 0, n, ov::element::f32, f32_tolerance);
    }
    EXPECT_FALSE(coord->is_aborted());
}

// ---------------------------------------------------------------------------
// Re-recording in place.
// ---------------------------------------------------------------------------

// Prefill and decode alternate between a large and a tiny payload on the very
// same collective, which re-records the command lists each time and grows the
// staging on the first large one only.
TEST_F(TPCollectivesTest, AlternatesPayloadSizesInOneSlot) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);

    constexpr size_t large = 16 * 1024;
    constexpr size_t tiny = 64;
    CollectiveBuffers buffers(shared, ranks, large * sizeof(ov::float16));

    for (int cycle = 0; cycle < 5; ++cycle) {
        SCOPED_TRACE("cycle " + std::to_string(cycle));
        expect_allreduce_sum<ov::float16>(*coord, buffers, 0, large, ov::element::f16, f16_tolerance);
        expect_allreduce_sum<ov::float16>(*coord, buffers, 0, tiny, ov::element::f16, f16_tolerance);
    }

    // The staging is sized by the largest payload ever seen and never shrinks, so
    // the small half of every cycle must not reallocate.
    EXPECT_EQ(coord->get_staging_stats().growth_count, 1u)
        << "only the first large payload should have grown the staging";
    EXPECT_FALSE(coord->is_aborted());
}

// The element type is part of the recorded signature -- it picks the kernel and
// the byte stride -- so switching it has to re-record rather than reinterpret
// the buffer.
TEST_F(TPCollectivesTest, SwitchesDtypeInOneSlot) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);

    constexpr size_t n = 4096;
    CollectiveBuffers buffers(shared, ranks, n * sizeof(float));
    expect_allreduce_sum<ov::float16>(*coord, buffers, 0, n, ov::element::f16, f16_tolerance);
    expect_allreduce_sum<float>(*coord, buffers, 0, n, ov::element::f32, f32_tolerance);
    expect_allreduce_sum<ov::bfloat16>(*coord, buffers, 0, n, ov::element::bf16, f16_tolerance);
    expect_allreduce_sum<ov::float16>(*coord, buffers, 0, n, ov::element::f16, f16_tolerance);
    EXPECT_FALSE(coord->is_aborted());
}

// ---------------------------------------------------------------------------
// Op contract: the sum is accumulated in f32 and rounded once per reduction
// step, and every rank ends up with the same bits.
// ---------------------------------------------------------------------------

/// f32 -> bf16 bits, round to nearest even; the inputs here are finite.
uint16_t bf16_bits_rte(float value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t bits_of(ov::float16 v) {
    return v.to_bits();
}
uint16_t bits_of(ov::bfloat16 v) {
    return v.to_bits();
}
uint32_t bits_of(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

/// Random operands in [0.5, 4): normal in every type, and their sums too, so
/// each step is one ordinary rounding.
template <typename T>
std::vector<T> random_operands(size_t n, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(0.5f, 4.0f);
    std::vector<T> v(n);
    for (auto& x : v)
        x = static_cast<T>(dist(gen));
    return v;
}

/// Two ranks reduce in one step, so the result has to be exactly the f32 sum
/// of the operands rounded once to nearest even.
template <typename T>
void expect_single_rounding(Collectives& coord, CollectiveBuffers& buffers, ov::element::Type dtype) {
    constexpr size_t n = 4099;  // a scalar tail, and an odd byte offset for the second staging set
    const size_t bytes = n * sizeof(T);
    const auto a = random_operands<T>(n, 1);
    const auto b = random_operands<T>(n, 2);
    buffers.rs[0].copy_from_host(buffers.ins[0], a.data(), bytes);
    buffers.rs[1].copy_from_host(buffers.ins[1], b.data(), bytes);

    run_collective(coord, 0, buffers.ins, buffers.outs, n, dtype);

    for (uint32_t r = 0; r < 2; ++r) {
        std::vector<T> got(n);
        buffers.rs[r].copy_to_host(got.data(), buffers.outs[r], bytes);
        size_t wrong = 0;
        for (size_t i = 0; i < n; ++i) {
            const float sum = static_cast<float>(a[i]) + static_cast<float>(b[i]);
            T want;
            if constexpr (std::is_same_v<T, ov::bfloat16>) {
                want = ov::bfloat16::from_bits(bf16_bits_rte(sum));
            } else {
                want = static_cast<T>(sum);
            }
            wrong += bits_of(got[i]) != bits_of(want);
        }
        EXPECT_EQ(wrong, 0u) << dtype << " rank " << r;
    }
}

TEST_F(TPCollectivesTest, ReductionRoundsOnceToNearestEven) {
    Watchdog watchdog(60);
    auto shared = make_shared_ctx(2);
    auto coord = std::make_shared<Collectives>(shared, 2, 1);
    CollectiveBuffers buffers(shared, 2, 4099 * sizeof(float));

    expect_single_rounding<ov::float16>(*coord, buffers, ov::element::f16);
    expect_single_rounding<ov::bfloat16>(*coord, buffers, ov::element::bf16);
    expect_single_rounding<float>(*coord, buffers, ov::element::f32);
    EXPECT_FALSE(coord->is_aborted());
}

/// Every rank's output carries exactly the same bits, whatever the schedule.
template <typename T>
void expect_ranks_agree(Collectives& coord, CollectiveBuffers& buffers, size_t n, ov::element::Type dtype) {
    const auto ranks = static_cast<uint32_t>(buffers.rs.size());
    const size_t bytes = n * sizeof(T);
    for (uint32_t r = 0; r < ranks; ++r) {
        const auto host = random_operands<T>(n, 10 + r);
        buffers.rs[r].copy_from_host(buffers.ins[r], host.data(), bytes);
    }

    run_collective(coord, 0, buffers.ins, buffers.outs, n, dtype);

    std::vector<T> reference(n);
    buffers.rs[0].copy_to_host(reference.data(), buffers.outs[0], bytes);
    for (uint32_t r = 1; r < ranks; ++r) {
        std::vector<T> got(n);
        buffers.rs[r].copy_to_host(got.data(), buffers.outs[r], bytes);
        EXPECT_EQ(std::memcmp(got.data(), reference.data(), bytes), 0)
            << dtype << " n=" << n << " rank " << r << " differs from rank 0";
    }
}

/// The number of ranks and whether halving is allowed.
using WorldSchedule = std::tuple<uint32_t, bool>;

class TPCollectivesWorldScheduleTest : public TPCollectivesTest, public ::testing::WithParamInterface<WorldSchedule> {};

TEST_P(TPCollectivesWorldScheduleTest, RanksAgreeBitwise) {
    Watchdog watchdog(180);
    const auto [ranks, halving] = GetParam();
    if (available_gpus < ranks)
        GTEST_SKIP() << "needs " << ranks << " GPUs, found " << available_gpus;
    auto shared = make_shared_ctx(ranks);
    CollectiveOptions config;
    config.enable_halving = halving;
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{5000}, config);
    constexpr size_t n = 8 * 1024 + 5;
    CollectiveBuffers buffers(shared, ranks, n * sizeof(float));
    expect_ranks_agree<ov::float16>(*coord, buffers, n, ov::element::f16);
    expect_ranks_agree<ov::bfloat16>(*coord, buffers, n, ov::element::bf16);
    expect_ranks_agree<float>(*coord, buffers, n, ov::element::f32);
    EXPECT_FALSE(coord->is_aborted());
}

INSTANTIATE_TEST_SUITE_P(TP,
                         TPCollectivesWorldScheduleTest,
                         ::testing::Combine(::testing::Values(2u, 3u, 4u), ::testing::Bool()),
                         [](const ::testing::TestParamInfo<WorldSchedule>& info) {
                             return "world" + std::to_string(std::get<0>(info.param)) + (std::get<1>(info.param) ? "_halving_allowed" : "_ring_only");
                         });

// ---------------------------------------------------------------------------
// Stale recordings.
//
// A plan is identified by the addresses it was recorded from and nothing else.
// intel_gpu frees and reallocates network buffers between inferences, so an
// allocation can land on an address a recording still refers to: matches()
// reports a hit, the recording is reused, and its residency list points at a
// GraphicsAllocation the driver has destroyed.  The next submit walks that
// list.
//
// In a model this needs the allocator to hand back the same address, which is
// why it shows up as roughly one crash in fifty runs.  Here it is forced.
// ---------------------------------------------------------------------------

TEST_F(TPCollectivesTest, SurvivesABufferAddressBeingReused) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);

    constexpr size_t n = 4096;
    const size_t bytes = n * sizeof(ov::float16);

    // Same size and same collective every round, so whatever the allocator
    // returns after the free has a good chance of being the address the
    // previous recording was built from.
    std::vector<void*> seen;
    for (int round = 0; round < 16; ++round) {
        SCOPED_TRACE("round " + std::to_string(round));
        auto buffers = std::make_unique<CollectiveBuffers>(shared, ranks, bytes);
        seen.push_back(buffers->ins[0]);
        expect_allreduce_sum<ov::float16>(*coord, *buffers, 0, n, ov::element::f16, f16_tolerance);
        buffers.reset();  // frees the device USM the recording still names
    }

    // Report whether the reuse actually happened: without it the case proves
    // nothing, and that is worth knowing when it passes.
    std::vector<void*> distinct = seen;
    std::sort(distinct.begin(), distinct.end());
    const bool reused = std::unique(distinct.begin(), distinct.end()) != distinct.end();
    EXPECT_TRUE(reused) << "the allocator never returned a previous address; "
                           "this run did not exercise the stale-recording path";
    EXPECT_FALSE(coord->is_aborted());
}

// The same hazard as above, driven the way a model drives it: several
// collectives per step, a large prefill followed by short decodes, and the
// buffers reallocated whenever the prompt length changes.  That last part is
// what makes the crash rare in practice -- the allocator has to hand an old
// address back while a recording still names it -- so the loop runs long
// enough to give it many chances.  TP_STRESS_ROUNDS raises the count for
// hunting, the default keeps the case affordable in CI.
TEST_F(TPCollectivesTest, SurvivesAModelShapedAllocationChurn) {
    const int rounds = [] {
        const char* env = std::getenv("TP_STRESS_ROUNDS");
        return env ? std::max(1, std::atoi(env)) : 40;
    }();
    Watchdog watchdog(60 + rounds * 8);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);

    // More than one collective, because a plan holds its own command lists
    // and a stale one only hurts when something else ran in between.
    constexpr int collectives = 8;
    auto coord = std::make_shared<Collectives>(shared, ranks, collectives);

    // Stand-ins for the prompt lengths the crash was seen with.
    const std::vector<size_t> prompt_elems{32, 128, 1024, 8192, 32768};
    constexpr size_t decode_elems = 128;

    for (int round = 0; round < rounds; ++round) {
        SCOPED_TRACE("round " + std::to_string(round));
        const size_t prefill = prompt_elems[static_cast<size_t>(round) % prompt_elems.size()];

        // Prefill: one pass over every collective at the prompt size.
        {
            auto buffers = std::make_unique<CollectiveBuffers>(shared, ranks,
                                                               prefill * sizeof(ov::float16));
            for (int cid = 0; cid < collectives; ++cid) {
                expect_allreduce_sum<ov::float16>(*coord, *buffers, cid, prefill,
                                                  ov::element::f16, f16_tolerance);
            }
        }

        // Decode: a different size on the same slots, with the buffers
        // reallocated each step so addresses keep being recycled.
        for (int step = 0; step < 4; ++step) {
            auto buffers = std::make_unique<CollectiveBuffers>(shared, ranks,
                                                               decode_elems * sizeof(ov::float16));
            for (int cid = 0; cid < collectives; ++cid) {
                expect_allreduce_sum<ov::float16>(*coord, *buffers, cid, decode_elems,
                                                  ov::element::f16, f16_tolerance);
            }
        }

        ASSERT_FALSE(coord->is_aborted()) << "group aborted in round " << round;
    }
}

// ---------------------------------------------------------------------------
// Gather shapes.
// ---------------------------------------------------------------------------

// A single row makes the region copy degenerate to one contiguous run, and a
// slice that is not a multiple of anything keeps the destination pitch from
// accidentally lining up.
TEST_F(TPCollectivesTest, GatherHandlesASingleRow) {
    Watchdog watchdog(60);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);

    constexpr size_t rows = 1;
    constexpr size_t slice = 7;
    const size_t full = slice * ranks;

    CollectiveBuffers buffers(shared, ranks, rows * slice * sizeof(ov::float16), rows * full * sizeof(ov::float16));
    auto& rs = buffers.rs;
    for (uint32_t r = 0; r < ranks; ++r) {
        std::vector<ov::float16> host(rows * slice);
        for (size_t x = 0; x < slice; ++x)
            host[x] = ov::float16(static_cast<float>(r * 16 + x));
        rs[r].copy_from_host(buffers.ins[r], host.data(), host.size() * sizeof(ov::float16));
    }

    std::vector<ov::float16> poison(rows * full, ov::float16(-1.0f));
    rs[0].copy_from_host(buffers.outs[0], poison.data(), poison.size() * sizeof(ov::float16));

    run_gather(*coord, 0, buffers.ins, buffers.outs, rows, slice, ov::element::f16);

    std::vector<ov::float16> got(rows * full);
    rs[0].copy_to_host(got.data(), buffers.outs[0], got.size() * sizeof(ov::float16));
    for (uint32_t r = 0; r < ranks; ++r) {
        for (size_t x = 0; x < slice; ++x) {
            EXPECT_NEAR(static_cast<float>(got[r * slice + x]), static_cast<float>(r * 16 + x), 0.5f)
                << "rank " << r << " column " << x;
        }
    }
}

// Gathers spliced back to back, with the root's device held back and its
// output still being written by earlier work when the peers get there: the
// peers depend on nothing of the root, so only the root's ready signal keeps
// their bands from landing before that earlier write and being overwritten by
// it. Every instance has its own buffers and values, and all are checked once
// the queues drain.
TEST_F(TPCollectivesTest, SplicedGathersInARowKeepEveryBand) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    constexpr size_t instances = 8;
    constexpr size_t rows = 3;
    constexpr size_t slice = 1000;
    const size_t full = slice * ranks;
    // Unique per instance, rank and position, and exact in f32.
    auto value_at = [](size_t k, uint32_t r, size_t i) {
        return static_cast<float>(k * 100000 + r * 10000 + i);
    };

    std::vector<std::unique_ptr<CollectiveBuffers>> buffers;
    for (size_t k = 0; k < instances; ++k) {
        buffers.push_back(std::make_unique<CollectiveBuffers>(shared,
                                                              ranks,
                                                              rows * slice * sizeof(float),
                                                              rows * full * sizeof(float)));
        for (uint32_t r = 0; r < ranks; ++r) {
            std::vector<float> host(rows * slice);
            for (size_t i = 0; i < host.size(); ++i)
                host[i] = value_at(k, r, i);
            buffers[k]->rs[r].copy_from_host(buffers[k]->ins[r], host.data(), host.size() * sizeof(float));
        }
    }
    // One queue per rank for every instance, as a model has.
    auto& rs = buffers[0]->rs;
    std::vector<ze_command_list_handle_t> queues(ranks);
    for (uint32_t r = 0; r < ranks; ++r)
        queues[r] = rs[r].model_queue();

    // Busy work in front of every Gather on the root only, so its device
    // falls behind while the peers' devices run ahead into the next instances.
    constexpr size_t busy_bytes = size_t{256} << 20;
    void* busy_src = rs[0].alloc(busy_bytes);
    void* busy_dst = rs[0].alloc(busy_bytes);
    // What the previous user of the output's memory leaves there.
    std::vector<float> poison_host(rows * full, -1.0f);
    void* poison = rs[0].alloc(poison_host.size() * sizeof(float));
    rs[0].copy_from_host(poison, poison_host.data(), poison_host.size() * sizeof(float));
    for (size_t k = 0; k < instances; ++k) {
        EXPECT_ZE(ov::zeCommandListAppendMemoryCopy(queues[0], busy_dst, busy_src, busy_bytes, nullptr, 0, nullptr));
        EXPECT_ZE(ov::zeCommandListAppendMemoryCopy(queues[0], buffers[k]->outs[0], poison,
                                                    poison_host.size() * sizeof(float), nullptr, 0, nullptr));
        run_gather(*coord, 0, buffers[k]->ins, buffers[k]->outs, rows, slice, ov::element::f32, queues);
    }
    for (uint32_t r = 0; r < ranks; ++r)
        rs[r].wait_for_model_queue();
    rs[0].release(busy_src);
    rs[0].release(busy_dst);
    rs[0].release(poison);
    for (size_t k = 0; k < instances; ++k) {
        std::vector<float> got(rows * full);
        rs[0].copy_to_host(got.data(), buffers[k]->outs[0], got.size() * sizeof(float));
        size_t wrong = 0;
        for (size_t y = 0; y < rows; ++y)
            for (uint32_t r = 0; r < ranks; ++r)
                for (size_t x = 0; x < slice; ++x)
                    wrong += got[y * full + r * slice + x] != value_at(k, r, y * slice + x);
        EXPECT_EQ(wrong, 0u) << "instance " << k;
    }
    EXPECT_FALSE(coord->is_aborted());

    coord.reset();
}

// ---------------------------------------------------------------------------
// Execution paths.
//
// Everything above hands the collective to the rank's own queue and waits for
// it.  That is the synchronous fallback.  What a model actually runs is the
// spliced path: the recording goes into the in-order list intel_gpu is already
// dispatching on, and the call returns without waiting.  Until now nothing
// below the plugin exercised it.
// ---------------------------------------------------------------------------

/// Same contributions and checks as expect_allreduce_sum, but the collectives
/// are spliced into the per-rank model queues and the host waits for those instead.
template <typename T>
void expect_spliced_allreduce_sum(Collectives& coord,
                                  CollectiveBuffers& buffers,
                                  size_t collective,
                                  size_t n,
                                  ov::element::Type dtype,
                                  float tolerance) {
    const auto ranks = static_cast<uint32_t>(buffers.rs.size());
    const size_t bytes = n * sizeof(T);
    std::vector<ze_command_list_handle_t> queues(ranks);
    float expected = 0.0f;
    for (uint32_t r = 0; r < ranks; ++r) {
        const float value = static_cast<float>(r + 1);
        expected += value;
        std::vector<T> host(n, static_cast<T>(value));
        buffers.rs[r].copy_from_host(buffers.ins[r], host.data(), bytes);
        queues[r] = buffers.rs[r].model_queue();
    }

    run_collective(coord, collective, buffers.ins, buffers.outs, n, dtype, queues);

    // The call returned before the devices were done, which is the point of
    // splicing; the results are only there once the model queues drain.
    for (uint32_t r = 0; r < ranks; ++r)
        buffers.rs[r].wait_for_model_queue();

    for (uint32_t r = 0; r < ranks; ++r) {
        std::vector<T> host(n);
        buffers.rs[r].copy_to_host(host.data(), buffers.outs[r], bytes);
        EXPECT_EQ(count_mismatches(host, expected, tolerance), 0u)
            << "spliced n=" << n << " rank " << r;
    }
}

TEST_F(TPCollectivesTest, SplicedAllReduceMatchesTheBlockingPath) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1);
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    constexpr size_t n = 8 * 1024;
    CollectiveBuffers buffers(shared, ranks, n * sizeof(ov::float16));

    // Several instances of the same collective in a row: the recording is
    // handed over while the previous one may still be in flight, and the
    // completion event of that previous splice has to be consumed before the
    // list can be appended again.  One call would not reach that path.
    for (int k = 0; k < 6; ++k) {
        SCOPED_TRACE("instance " + std::to_string(k));
        expect_spliced_allreduce_sum<ov::float16>(*coord, buffers, 0, n, ov::element::f16, f16_tolerance);
    }
    EXPECT_FALSE(coord->is_aborted());
}

// force_sync_collective exists so a suspected splice problem can be ruled out
// without rebuilding.  It has to be an equivalence, not merely a slower path.
TEST_F(TPCollectivesTest, ForcingTheSyncPathKeepsTheSameResult) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);

    CollectiveOptions config;
    config.force_sync_collective = true;
    auto coord =
        std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{5000}, config);
    EXPECT_FALSE(coord->run_spliced()) << "the option must win over the driver's capability";

    constexpr size_t n = 8 * 1024;
    CollectiveBuffers buffers(shared, ranks, n * sizeof(ov::float16));

    // A model queue is passed anyway.  The recorder is what decides whether
    // to use it, and with the option set it must not -- otherwise a caller
    // that ignored run_spliced() would silently keep splicing.
    std::vector<ze_command_list_handle_t> queues(ranks);
    for (uint32_t r = 0; r < ranks; ++r)
        queues[r] = buffers.rs[r].model_queue();

    float expected = 0.0f;
    for (uint32_t r = 0; r < ranks; ++r) {
        const float value = static_cast<float>(r + 1);
        expected += value;
        std::vector<ov::float16> host(n, ov::float16(value));
        buffers.rs[r].copy_from_host(buffers.ins[r], host.data(), n * sizeof(ov::float16));
    }

    run_collective(*coord, 0, buffers.ins, buffers.outs, n, ov::element::f16, queues);

    // No wait on the model queues: the synchronous fallback must have finished the
    // work before it returned.
    for (uint32_t r = 0; r < ranks; ++r) {
        std::vector<ov::float16> host(n);
        buffers.rs[r].copy_to_host(host.data(), buffers.outs[r], n * sizeof(ov::float16));
        EXPECT_EQ(count_mismatches(host, expected, f16_tolerance), 0u) << "rank " << r;
    }
    EXPECT_FALSE(coord->is_aborted());
}

// ---------------------------------------------------------------------------
// Fixed staging.
//
// With a fixed staging a payload that does not fit is split into chunks, each
// a complete AllReduce on the staging half and event set of its own call
// number. 64 KiB of staging takes about 15K f16 elements per chunk on two,
// three or four ranks.
// ---------------------------------------------------------------------------

constexpr size_t fixed_staging = 64 * 1024;

TEST_P(TPCollectivesWorldTest, ChunksPayloadsLargerThanTheFixedStaging) {
    Watchdog watchdog(180);
    const uint32_t ranks = GetParam();
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{5000}, CollectiveOptions{}, fixed_staging);
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    // One chunk, two, three (an odd count shifts the next call's parity) and seven.
    constexpr size_t largest = 100003;
    CollectiveBuffers buffers(shared, ranks, largest * sizeof(ov::float16));
    for (size_t n : {size_t{1000}, size_t{20000}, size_t{33000}, largest}) {
        SCOPED_TRACE("n=" + std::to_string(n));
        for (int k = 0; k < 3; ++k) {
            expect_spliced_allreduce_sum<ov::float16>(*coord, buffers, 0, n, ov::element::f16, f16_tolerance);
        }
        expect_allreduce_sum<ov::float16>(*coord, buffers, 0, n, ov::element::f16, f16_tolerance);
    }
    EXPECT_EQ(coord->get_staging_stats().growth_count, 0u) << "a fixed staging never grows";
    EXPECT_FALSE(coord->is_aborted());
}

// Chunked calls spliced back to back with nothing in between: a chunk reuses
// the staging half and events of the chunk two calls before it, possibly in
// the previous instance, while the peers may still be behind. Every instance
// has its own buffers and values, and all are checked once the queues drain.
TEST_F(TPCollectivesTest, SplicedChunkedAllReducesInARowStayCorrect) {
    Watchdog watchdog(120);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{5000},
                                               CollectiveOptions{}, fixed_staging);
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    constexpr int instances = 6;
    constexpr size_t n = 33000;  // three chunks
    constexpr size_t bytes = n * sizeof(ov::float16);
    std::vector<std::unique_ptr<CollectiveBuffers>> buffers;
    std::vector<ze_command_list_handle_t> queues(ranks);
    for (int k = 0; k < instances; ++k) {
        buffers.push_back(std::make_unique<CollectiveBuffers>(shared, ranks, bytes));
        for (uint32_t r = 0; r < ranks; ++r) {
            std::vector<ov::float16> host(n, ov::float16(static_cast<float>((r + 1) * (k + 1))));
            buffers[k]->rs[r].copy_from_host(buffers[k]->ins[r], host.data(), bytes);
        }
    }
    // One queue per rank for every instance, as a model has.
    for (uint32_t r = 0; r < ranks; ++r)
        queues[r] = buffers[0]->rs[r].model_queue();

    for (int k = 0; k < instances; ++k)
        run_collective(*coord, 0, buffers[k]->ins, buffers[k]->outs, n, ov::element::f16, queues);
    for (uint32_t r = 0; r < ranks; ++r)
        buffers[0]->rs[r].wait_for_model_queue();

    const float rank_sum = static_cast<float>(ranks * (ranks + 1) / 2);
    for (int k = 0; k < instances; ++k) {
        for (uint32_t r = 0; r < ranks; ++r) {
            std::vector<ov::float16> host(n);
            buffers[k]->rs[r].copy_to_host(host.data(), buffers[k]->outs[r], bytes);
            EXPECT_EQ(count_mismatches(host, rank_sum * static_cast<float>(k + 1), f16_tolerance), 0u)
                << "instance " << k << " rank " << r;
        }
    }
    EXPECT_FALSE(coord->is_aborted());
}

// Two ranks reduce in one step, so splitting the payload must not change a bit.
TEST_F(TPCollectivesTest, ChunkingKeepsTheSingleRounding) {
    Watchdog watchdog(60);
    auto shared = make_shared_ctx(2);
    // 4 KiB halves: 4099 elements are three f16 chunks and five f32 ones.
    auto coord = std::make_shared<Collectives>(shared, 2, 1, std::chrono::milliseconds{5000}, CollectiveOptions{},
                                               size_t{8192});
    CollectiveBuffers buffers(shared, 2, 4099 * sizeof(float));

    expect_single_rounding<ov::float16>(*coord, buffers, ov::element::f16);
    expect_single_rounding<ov::bfloat16>(*coord, buffers, ov::element::bf16);
    expect_single_rounding<float>(*coord, buffers, ov::element::f32);
    EXPECT_FALSE(coord->is_aborted());
}

// A staging too small for the smallest chunk fails the call before any rank
// waits for another.
TEST_F(TPCollectivesTest, RejectsAFixedStagingTooSmallForAChunk) {
    Watchdog watchdog(60);
    const uint32_t ranks = std::min(available_gpus, 4u);
    auto shared = make_shared_ctx(ranks);
    auto coord = std::make_shared<Collectives>(shared, ranks, 1, std::chrono::milliseconds{5000},
                                               CollectiveOptions{}, size_t{512});
    constexpr size_t n = 4096;
    CollectiveBuffers buffers(shared, ranks, n * sizeof(float));
    try {
        coord->allreduce(0, 0, buffers.ins[0], buffers.outs[0], n, ov::element::f32,
                         reduce_kernel(*coord, 0, ov::element::f32));
        ADD_FAILURE() << "a 512-byte staging cannot hold a chunk";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("cannot hold a chunk"), std::string::npos) << e.what();
    }
    EXPECT_FALSE(coord->is_aborted());
}

// A group that fails while work is still outstanding on the devices must still
// surface as an exception on every later call rather than as a hang.
TEST_P(TPCollectivesExchangeTest, AbortAfterSplicingFailsSubsequentCalls) {
    Watchdog watchdog(60);
    auto shared = make_shared_ctx(GetParam().world);
    auto coord = make_collectives(shared, 1, std::chrono::milliseconds{5000});
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    auto buffers = make_buffers(shared);
    expect_call(*coord, buffers, true);

    coord->abort_all("test-initiated abort after a splice");
    EXPECT_TRUE(coord->is_aborted());

    // Immediately, not after the timeout: the group is single-use once
    // it has failed.
    const auto before = std::chrono::steady_clock::now();
    EXPECT_THROW(call(*coord, 0, buffers), ov::Exception);
    EXPECT_LT(std::chrono::steady_clock::now() - before, std::chrono::seconds{1});
}

// A rank whose device never reaches its part of a collective leaves the peers'
// devices waiting with no deadline of their own. The watchdog has to turn that
// into an aborted group and release the waiting queues, so the hosts get an
// error instead of a hang. Rank 0 stalls: every peer of the Gather waits for the root.
TEST_P(TPCollectivesExchangeTest, WatchdogReleasesAPeerThatNeverSignals) {
    Watchdog watchdog(60);
    const uint32_t ranks = GetParam().world;
    auto shared = make_shared_ctx(ranks);
    constexpr auto timeout = std::chrono::milliseconds{300};
    auto coord = make_collectives(shared, 1, timeout);
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    auto buffers = make_buffers(shared);
    std::vector<ze_command_list_handle_t> queues;
    for (uint32_t r = 0; r < ranks; ++r)
        queues.push_back(buffers.rs[r].model_queue());

    // Rank 0's queue stalls in front of the collective until the test lets it go.
    ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
    ze_event_pool_handle_t pool = nullptr;
    ze_device_handle_t dev0 = shared->devices[0];
    ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventPoolCreate(shared->context, &epd, 1, &dev0, &pool));
    ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
    ze_event_handle_t blocker = nullptr;
    ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventCreate(pool, &ed, &blocker));
    EXPECT_ZE(ov::zeCommandListAppendWaitOnEvents(queues[0], 1, &blocker));

    run(*coord, 0, buffers, queues);

    const auto start = std::chrono::steady_clock::now();
    while (!coord->is_aborted() && std::chrono::steady_clock::now() - start < 10 * timeout)
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
    EXPECT_TRUE(coord->is_aborted()) << "the watchdog did not notice a device that never progressed";

    // The peers were only waiting on rank 0, directly or through each other, which the abort released.
    for (uint32_t r = 1; r < ranks; ++r)
        EXPECT_ZE(ov::zeCommandListHostSynchronize(queues[r], 5'000'000'000ull)) << "rank " << r;

    // Let rank 0 run through as well before anything is torn down.
    EXPECT_ZE(ov::zeEventHostSignal(blocker));
    EXPECT_ZE(ov::zeCommandListHostSynchronize(queues[0], 5'000'000'000ull));

    EXPECT_THROW(call(*coord, 0, buffers), ov::Exception);

    coord.reset();
    ov::zeEventDestroy(blocker);
    ov::zeEventPoolDestroy(pool);
}

// An abort releases the peers' queues waiting for a part that never comes, also with no deadline.
TEST_P(TPCollectivesExchangeTest, AbortReleasesAPeerWaitingOnTheDevice) {
    Watchdog watchdog(60);
    const uint32_t ranks = GetParam().world;
    constexpr size_t calls = 3;  // the third reuses the events the first one resets
    auto shared = make_shared_ctx(ranks);
    auto coord = make_collectives(shared, calls, std::chrono::milliseconds{0});
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    auto buffers = make_buffers(shared);
    std::vector<ze_command_list_handle_t> queues;
    for (uint32_t r = 0; r < ranks; ++r)
        queues.push_back(buffers.rs[r].model_queue());

    // Rank 0's part never runs until the test lets it.
    ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
    ze_event_pool_handle_t pool = nullptr;
    ze_device_handle_t dev0 = shared->devices[0];
    ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventPoolCreate(shared->context, &epd, 1, &dev0, &pool));
    ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
    ze_event_handle_t blocker = nullptr;
    ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventCreate(pool, &ed, &blocker));
    EXPECT_ZE(ov::zeCommandListAppendWaitOnEvents(queues[0], 1, &blocker));

    for (size_t collective = 0; collective < calls; ++collective)
        run(*coord, collective, buffers, queues);

    // The peers do wait for rank 0, or there would be nothing for the abort to release.
    for (uint32_t r = 1; r < ranks; ++r)
        EXPECT_EQ(ov::zeCommandListHostSynchronize(queues[r], 200'000'000ull), ZE_RESULT_NOT_READY) << "rank " << r;
    coord->abort_all("test: rank 0 failed after the call rendezvous");
    for (uint32_t r = 1; r < ranks; ++r)
        EXPECT_ZE(ov::zeCommandListHostSynchronize(queues[r], 5'000'000'000ull)) << "rank " << r;

    // Let rank 0 run through as well before anything is torn down.
    EXPECT_ZE(ov::zeEventHostSignal(blocker));
    EXPECT_ZE(ov::zeCommandListHostSynchronize(queues[0], 5'000'000'000ull));

    coord.reset();
    ov::zeEventDestroy(blocker);
    ov::zeEventPoolDestroy(pool);
}

// An abort releases what the devices wait for, never a splice's completion event: the event has to keep
// meaning that the device is done with the list, since reusing or destroying the list relies on it. A host
// waiting for one still gets out, with an exception.
TEST_F(TPCollectivesTest, AbortEndsASpliceWaitWithoutFinishingTheSplice) {
    Watchdog watchdog(30);
    auto shared = make_shared_ctx(2);
    // No timeout: only the abort can end the wait.
    auto group = std::make_shared<GroupState>(shared, 2, 1, std::chrono::milliseconds{0});

    ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
    ze_event_pool_handle_t pool = nullptr;
    ze_device_handle_t dev0 = shared->devices[0];
    ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventPoolCreate(shared->context, &epd, 1, &dev0, &pool));
    ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
    cldnn::ze::mp::Splice splice;
    ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventCreate(pool, &ed, &splice.done));
    splice.in_flight.store(1);
    group->track(&splice);

    std::thread waiter([&] {
        EXPECT_THROW(group->wait_splice(splice, 0, 0), ov::Exception);
    });
    // Give the waiter time to block on the event before aborting.
    std::this_thread::sleep_for(std::chrono::milliseconds{200});
    group->abort_all("test-initiated abort");
    waiter.join();

    EXPECT_EQ(ZE_RESULT_NOT_READY, ov::zeEventQueryStatus(splice.done));

    group->untrack(0, &splice);
    group.reset();
    ov::zeEventDestroy(splice.done);
    ov::zeEventPoolDestroy(pool);
}

// A host timeout does not stop the device: a synchronous collective that timed out may still be queued. Its
// recording must not destroy its lists under the queue, and the group keeps the events and staging they use.
TEST_P(TPCollectivesFailureTest, TimedOutSynchronousCollectiveKeepsWhatItsQueueStillRuns) {
    Watchdog watchdog(30);
    const uint32_t ranks = GetParam();
    auto shared = make_shared_ctx(ranks);
    auto group = std::make_shared<GroupState>(shared, ranks, 1, std::chrono::milliseconds{300});

    constexpr size_t n = 1024;
    CollectiveBuffers buffers(shared, ranks, n * sizeof(float));
    ze_event_pool_handle_t pool = nullptr;
    ze_event_handle_t blocker = nullptr;
    ze_command_list_handle_t stall = nullptr;
    std::vector<std::string> errors(ranks);
    {
        std::vector<std::unique_ptr<Channel>> channels;
        for (uint32_t r = 0; r < ranks; ++r)
            channels.push_back(std::make_unique<Channel>(group, r));
        std::vector<TPAllReduceRecorder> recorders(ranks);
        auto call = [&] {
            std::vector<std::thread> threads;
            for (uint32_t r = 0; r < ranks; ++r) {
                threads.emplace_back([&, r] {
                    try {
                        recorders[r].run(*channels[r],
                                         7,
                                         "collective",
                                         buffers.ins[r],
                                         buffers.outs[r],
                                         n,
                                         ov::element::f32,
                                         ReduceKernels::get(shared, r, ov::element::f32),
                                         nullptr);
                    } catch (const ov::Exception& e) {
                        errors[r] = e.what();
                    }
                });
            }
            for (auto& t : threads)
                t.join();
        };
        // Both parities recorded and the staging sized: neither drains the queue again.
        call();
        call();
        for (uint32_t r = 0; r < ranks; ++r)
            ASSERT_TRUE(errors[r].empty()) << "rank " << r << ": " << errors[r];

        // Rank 0's own queue stalls in front of the collective until the test lets it go.
        ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
        ze_device_handle_t dev0 = shared->devices[0];
        ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventPoolCreate(shared->context, &epd, 1, &dev0, &pool));
        ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
        ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeEventCreate(pool, &ed, &blocker));
        ze_command_list_desc_t ld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr};
        ld.commandQueueGroupOrdinal = group->compute_ordinal(0);
        ASSERT_EQ(ZE_RESULT_SUCCESS, ov::zeCommandListCreate(shared->context, dev0, &ld, &stall));
        EXPECT_ZE(ov::zeCommandListAppendWaitOnEvents(stall, 1, &blocker));
        EXPECT_ZE(ov::zeCommandListClose(stall));
        EXPECT_ZE(ov::zeCommandQueueExecuteCommandLists(group->queue(0), 1, &stall, nullptr));

        call();
        EXPECT_NE(errors[0].find("did not complete within"), std::string::npos) << errors[0];
        for (uint32_t r = 1; r < ranks; ++r)
            EXPECT_FALSE(errors[r].empty()) << "rank " << r;
        EXPECT_TRUE(group->is_aborted());
    }  // the recordings go while rank 0's list is still queued
    EXPECT_TRUE(group->keeps_device_state());

    // The kept list still runs once its queue moves on.
    EXPECT_ZE(ov::zeEventHostSignal(blocker));
    EXPECT_ZE(ov::zeCommandQueueSynchronize(group->queue(0), 5'000'000'000ull));

    group.reset();
    ov::zeCommandListDestroy(stall);
    ov::zeEventDestroy(blocker);
    ov::zeEventPoolDestroy(pool);
}

// A finished collective stays handed over until its recording runs again, so a
// group idling between inferences has splices out that are all done. That is
// an idle group, not a stuck one.
TEST_P(TPCollectivesExchangeTest, WatchdogLeavesAnIdleGroupAlone) {
    Watchdog watchdog(30);
    auto shared = make_shared_ctx(GetParam().world);
    auto coord = make_collectives(shared, 1, std::chrono::milliseconds{200});
    if (!coord->run_spliced())
        GTEST_SKIP() << no_splicing;

    auto buffers = make_buffers(shared);
    expect_call(*coord, buffers, true);

    std::this_thread::sleep_for(std::chrono::milliseconds{1000});
    EXPECT_FALSE(coord->is_aborted());
    expect_call(*coord, buffers, true);
}

// A rank that fails on its way to the call rendezvous -- here the last one was never
// given its fixed staging -- must not leave its peers waiting there until the
// timeout.
TEST_P(TPCollectivesFailureTest, RankFailingBeforeTheRendezvousReleasesItsPeer) {
    Watchdog watchdog(60);
    const uint32_t ranks = GetParam();
    auto shared = make_shared_ctx(ranks);
    constexpr size_t staging = 64 * 1024;
    constexpr auto timeout = std::chrono::milliseconds{30000};
    auto group = std::make_shared<GroupState>(shared, ranks, 1, timeout, CollectiveOptions{}, staging);
    for (uint32_t r = 0; r + 1 < ranks; ++r)
        group->adopt_staging(r, GroupState::allocate_staging(shared, r, staging));

    constexpr size_t n = 1024;
    CollectiveBuffers buffers(shared, ranks, n * sizeof(ov::float16));
    std::vector<std::string> errors(ranks);
    {
        std::vector<std::unique_ptr<Channel>> channels;
        for (uint32_t r = 0; r < ranks; ++r)
            channels.push_back(std::make_unique<Channel>(group, r));
        std::vector<TPAllReduceRecorder> recorders(ranks);
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::thread> threads;
        for (uint32_t r = 0; r < ranks; ++r) {
            threads.emplace_back([&, r] {
                try {
                    recorders[r].run(*channels[r],
                                     7,
                                     "collective",
                                     buffers.ins[r],
                                     buffers.outs[r],
                                     n,
                                     ov::element::f16,
                                     ReduceKernels::get(shared, r, ov::element::f16),
                                     nullptr);
                } catch (const ov::Exception& e) {
                    errors[r] = e.what();
                }
            });
        }
        for (auto& t : threads)
            t.join();
        EXPECT_LT(std::chrono::steady_clock::now() - start, timeout / 3);
    }
    EXPECT_NE(errors[ranks - 1].find("has not been given its fixed staging"), std::string::npos) << errors[ranks - 1];
    for (uint32_t r = 0; r + 1 < ranks; ++r)
        EXPECT_NE(errors[r].find("no longer usable"), std::string::npos) << "rank " << r << ": " << errors[r];
    EXPECT_TRUE(group->is_aborted());
}

/// A rank's engine as the GPU plugin makes it for an MP context: on the group's Level Zero context.
std::shared_ptr<cldnn::engine> rank_engine(const MPL0SharedContextPtr& shared, uint32_t rank) {
    auto device = std::make_shared<cldnn::ze::ze_device>(cldnn::ze::ze_driver_resource(shared->driver, true),
                                                         cldnn::ze::ze_device_resource(shared->devices[rank], true),
                                                         cldnn::ze::ze_context_resource(shared->context, true),
                                                         false);
    device->initialize();
    return cldnn::engine::create(cldnn::engine_types::ze, cldnn::runtime_types::ze, device);
}

// A CPU consumer waits on the host for the collective, which runs spliced into the model queue.
TEST_F(TPCollectivesTest, CPUConsumerReadsTheReducedOutput) {
    Watchdog watchdog(60);
    auto shared = make_shared_ctx(2);
    auto group = std::make_shared<GroupState>(shared, 2, 1);
    if (!group->run_spliced())
        GTEST_SKIP() << no_splicing;

    constexpr size_t n = 64 * 1024;
    const cldnn::layout layout{ov::PartialShape{1, static_cast<int64_t>(n)}, cldnn::data_types::f32, cldnn::format::bfyx};
    std::vector<std::shared_ptr<cldnn::engine>> engines;
    std::vector<cldnn::network::ptr> networks;
    std::vector<cldnn::memory::ptr> inputs;
    for (uint32_t r = 0; r < 2; ++r) {
        engines.push_back(rank_engine(shared, r));
        auto config = tests::get_test_default_config(*engines[r]);
        config.set_property(ov::intel_gpu::queue_type(cldnn::QueueTypes::in_order));
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"relu", {cldnn::format::bfyx, "", cldnn::impl_types::cpu}}}));
        cldnn::topology topology(cldnn::input_layout("input", layout),
                                 cldnn::tp_allreduce("allreduce", cldnn::input_info("input"), 7, r, 2),
                                 cldnn::activation("relu", cldnn::input_info("allreduce"), cldnn::activation_func::relu));
        networks.push_back(cldnn::network::build_network(*engines[r], topology, config));
        networks[r]->set_mp_channel(std::make_shared<Channel>(group, r));
        inputs.push_back(engines[r]->allocate_memory(layout));
        networks[r]->set_input_data("input", inputs[r]);
    }

    // New values every iteration: a read that comes too early sees the previous sum.
    for (int iteration = 1; iteration <= 3; ++iteration) {
        SCOPED_TRACE("iteration " + std::to_string(iteration));
        for (uint32_t r = 0; r < 2; ++r)
            tests::set_values(inputs[r], std::vector<float>(n, static_cast<float>(iteration * (r + 1))));

        std::vector<std::vector<float>> outputs(2);
        std::vector<std::string> errors(2);
        std::vector<std::thread> threads;
        for (uint32_t r = 0; r < 2; ++r) {
            threads.emplace_back([&, r] {
                try {
                    auto& network = *networks[r];
                    auto memory = network.execute().at("relu").get_memory();
                    cldnn::mem_lock<float, cldnn::mem_lock_type::read> lock(memory, network.get_stream());
                    outputs[r].assign(lock.begin(), lock.end());
                } catch (const std::exception& e) {
                    errors[r] = e.what();
                }
            });
        }
        for (auto& t : threads)
            t.join();

        for (uint32_t r = 0; r < 2; ++r) {
            ASSERT_EQ(errors[r], "") << "rank " << r;
            ASSERT_EQ(outputs[r].size(), n) << "rank " << r;
            const auto expected = static_cast<float>(3 * iteration);
            const auto wrong = std::count_if(outputs[r].begin(), outputs[r].end(), [&](float v) {
                return v != expected;
            });
            EXPECT_EQ(wrong, 0) << "rank " << r << " read " << outputs[r].front() << " for " << expected;
        }
    }
}

/// A collective primitive reading "relu".
struct CollectivePrimitive {
    std::string name;
    std::function<std::shared_ptr<cldnn::primitive>()> make;
};

void PrintTo(const CollectivePrimitive& collective, std::ostream* os) {
    *os << collective.name;
}

class TPPrimitivesTest : public ::testing::TestWithParam<CollectivePrimitive> {};

// The host side of every call is what makes a collective work, and a replay would skip it.
TEST_P(TPPrimitivesTest, RuleOutRecordAndReplay) {
    auto& engine = tests::get_test_engine();
    if (engine.type() != cldnn::engine_types::ze)
        GTEST_SKIP() << "record and replay requires a Level Zero engine";

    auto config = tests::get_test_default_config(engine);
    config.set_property(ov::intel_gpu::queue_type(cldnn::QueueTypes::in_order));
    config.set_property(ov::intel_gpu::record_replay(true));
    const cldnn::layout layout{ov::PartialShape{1, 64}, cldnn::data_types::f16, cldnn::format::bfyx};
    const cldnn::topology without(cldnn::input_layout("input", layout), cldnn::activation("relu", cldnn::input_info("input"), cldnn::activation_func::relu));
    OV_ASSERT_NO_THROW(cldnn::network::build_network(engine, without, config));

    auto with = without;
    with.add_primitive(GetParam().make());
    OV_EXPECT_THROW(cldnn::network::build_network(engine, with, config),
                    ov::Exception,
                    ::testing::HasSubstr("Record and replay is not supported on the provided model"));
}

// A Concat that takes the collective's input as well must not make that input a padded view of its own output.
TEST_P(TPPrimitivesTest, ReadAnInputThatAConcatTakesAsWell) {
    auto& engine = tests::get_test_engine();
    if (engine.type() != cldnn::engine_types::ze)
        GTEST_SKIP() << "the collectives require a Level Zero engine";

    auto config = tests::get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    const cldnn::layout layout{ov::PartialShape{1, 64}, cldnn::data_types::f16, cldnn::format::bfyx};
    cldnn::topology topology(cldnn::input_layout("input", layout),
                             cldnn::activation("relu", cldnn::input_info("input"), cldnn::activation_func::relu),
                             cldnn::activation("abs", cldnn::input_info("input"), cldnn::activation_func::abs),
                             cldnn::concatenation("concat", {cldnn::input_info("relu"), cldnn::input_info("abs")}, 1),
                             cldnn::activation("output", cldnn::input_info("concat"), cldnn::activation_func::negative));

    topology.add_primitive(GetParam().make());
    cldnn::network::ptr network;
    OV_ASSERT_NO_THROW(network = cldnn::network::build_network(engine, topology, config));
    EXPECT_FALSE(static_cast<bool>(network->get_primitive("relu")->get_output_layout().data_padding));
}

INSTANTIATE_TEST_SUITE_P(
    TP,
    TPPrimitivesTest,
    ::testing::Values(CollectivePrimitive{"tp_allreduce",
                                          [] {
                                              return std::make_shared<cldnn::tp_allreduce>("collective", cldnn::input_info("relu"), 7, 0, 2);
                                          }},
                      CollectivePrimitive{"tp_gather",
                                          [] {
                                              return std::make_shared<cldnn::tp_gather>("collective", cldnn::input_info("relu"), 7, 0, 2, 1);
                                          }}),
    [](const ::testing::TestParamInfo<CollectivePrimitive>& info) {
        return info.param.name;
    });

}  // namespace

#endif  // OV_GPU_WITH_ZE_RT
