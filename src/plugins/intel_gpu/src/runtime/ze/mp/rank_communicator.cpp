// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rank_communicator.hpp"

#include "intel_gpu/runtime/itt.hpp"
#include "ze/ze_device.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>

#ifdef _WIN32
#    include <process.h>
#else
#    include <unistd.h>
#endif

namespace cldnn {
namespace ze {
namespace mp {

namespace {

constexpr uint32_t payload_version = 2;

/// What every rank publishes after the common header. Only meaningful inside
/// one process: the ranks find their shared state by the rank-0 id.
struct PayloadBody {
    uint64_t pid = 0;
    uint64_t communicator_id = 0;
    uint32_t rank = 0;
    uint32_t world_size = 0;
    uint64_t staging_bytes = 0;
};

uint64_t current_pid() {
#ifdef _WIN32
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

uint64_t next_communicator_id() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

ov::mp::Payload make_payload(const std::string& backend, const PayloadBody& body) {
    ov::mp::PayloadHeader header;
    // The header comes zeroed: the name keeps a terminating zero.
    std::copy_n(backend.begin(), std::min(backend.size(), header.backend.size() - 1), header.backend.begin());
    header.version = payload_version;

    ov::mp::Payload payload(sizeof(header) + sizeof(body));
    std::memcpy(payload.data(), &header, sizeof(header));
    std::memcpy(payload.data() + sizeof(header), &body, sizeof(body));
    return payload;
}

PayloadBody parse_payload(const ov::mp::Payload& payload, uint32_t from_rank, const std::string& own_backend) {
    OPENVINO_ASSERT(payload.size() == sizeof(ov::mp::PayloadHeader) + sizeof(PayloadBody),
                    "[GPU][MP] rank ", from_rank, " published a setup payload of ", payload.size(), " bytes, expected ",
                    sizeof(ov::mp::PayloadHeader) + sizeof(PayloadBody));

    ov::mp::PayloadHeader header;
    std::memcpy(&header, payload.data(), sizeof(header));
    const ov::mp::PayloadHeader expected;
    OPENVINO_ASSERT(header.magic == expected.magic, "[GPU][MP] rank ", from_rank, " published a foreign setup payload");
    const std::string backend(header.backend.begin(), std::find(header.backend.begin(), header.backend.end(), '\0'));
    OPENVINO_ASSERT(backend == own_backend,
                    "[GPU][MP] rank ", from_rank, " resolved communication backend \"", backend, "\", this rank \"",
                    own_backend, "\"");
    OPENVINO_ASSERT(header.version == payload_version,
                    "[GPU][MP] rank ", from_rank, " published setup payload version ", header.version, ", this rank ",
                    payload_version);

    PayloadBody body;
    std::memcpy(&body, payload.data() + sizeof(header), sizeof(body));
    return body;
}

/// The group states of this process, by the id of their rank-0 communicator.
/// An id rather than an address: a communicator's address can be reused while
/// the state of its group is still held by the other ranks.
std::mutex registry_mutex;
std::map<uint64_t, std::weak_ptr<GroupState>> registry;

}  // namespace

RankCommunicator::RankCommunicator(std::shared_ptr<ov::mp::IExchange> exchange,
                                   const std::string& backend,
                                   MPL0SharedContextPtr shared,
                                   std::chrono::milliseconds timeout,
                                   const CollectiveOptions& options,
                                   uint64_t communication_buffer_size)
    : m_exchange(std::move(exchange)),
      m_backend(backend),
      m_shared(std::move(shared)),
      m_timeout(timeout),
      m_options(options),
      m_rank(0),
      m_world_size(0),
      m_id(next_communicator_id()),
      // Two halves, each a multiple of 256 bytes.
      m_staging_bytes(communication_buffer_size / 512 * 512) {
    OPENVINO_ASSERT(m_exchange != nullptr, "[GPU][MP] the collective group has no exchange endpoint");
    OPENVINO_ASSERT(m_shared != nullptr, "[GPU][MP] the communicator needs the device-group context");
    m_rank = m_exchange->rank();
    m_world_size = m_exchange->world_size();
    OPENVINO_ASSERT(m_world_size >= 2 && m_rank < m_world_size,
                    "[GPU][MP] invalid rank ", m_rank, " of ", m_world_size);
    OPENVINO_ASSERT(m_shared->devices.size() == m_world_size,
                    "[GPU][MP] the device group has ", m_shared->devices.size(), " devices for ", m_world_size,
                    " ranks");
    OPENVINO_ASSERT(m_backend == l0_p2p_backend,
                    "[GPU][MP] the communicator runs communication backend ", l0_p2p_backend, ", got \"", m_backend,
                    "\"");
    // Every rank sits on the group's one Level Zero context, which is what lets it copy into a peer's memory.
    m_device = std::make_shared<ze_device>(ze_driver_resource(m_shared->driver, /*is_borrowed=*/true),
                                           ze_device_resource(m_shared->devices[m_rank], /*is_borrowed=*/true),
                                           ze_context_resource(m_shared->context, /*is_borrowed=*/true),
                                           /*initialize_device=*/false);
    OPENVINO_ASSERT(communication_buffer_size == 0 || m_staging_bytes != 0,
                    "[GPU][MP] ", ov::mp::internal::communication_buffer_size.name(), " of ", communication_buffer_size,
                    " bytes is too small");
    if (m_staging_bytes != 0) {
        m_staging = GroupState::allocate_staging(m_shared, m_rank, m_staging_bytes);
    }

    PayloadBody body;
    body.pid = current_pid();
    body.communicator_id = m_id;
    body.rank = m_rank;
    body.world_size = m_world_size;
    body.staging_bytes = m_staging_bytes;
    m_exchange->publish(make_payload(m_backend, body));
}

void RankCommunicator::connect(std::size_t num_collectives) {
    OV_ITT_SCOPED_TASK_BASE(ov::intel_gpu::itt::domains::mp_collective, "mp_communicator_connect");
    const auto payloads = m_exchange->collect();
    OPENVINO_ASSERT(payloads.size() == m_world_size,
                    "[GPU][MP] collected ", payloads.size(), " setup payloads for ", m_world_size, " ranks");

    const auto pid = current_pid();
    std::vector<PayloadBody> bodies;
    for (uint32_t r = 0; r < m_world_size; ++r) {
        const auto body = parse_payload(payloads[r], r, m_backend);
        OPENVINO_ASSERT(body.rank == r && body.world_size == m_world_size,
                        "[GPU][MP] setup payload ", r, " claims rank ", body.rank, " of ", body.world_size);
        OPENVINO_ASSERT(body.pid == pid,
                        "[GPU][MP] rank ", r, " runs in another process; ranks of one group must share a process");
        // Chunk sizes follow from the staging size, and the ranks must agree on them.
        OPENVINO_ASSERT(body.staging_bytes == m_staging_bytes,
                        "[GPU][MP] rank ", r, " has ", body.staging_bytes, " bytes of fixed staging, rank ", m_rank,
                        " ", m_staging_bytes, "; ", ov::mp::internal::communication_buffer_size.name(),
                        " must be the same on every rank");
        bodies.push_back(body);
    }
    OPENVINO_ASSERT(bodies[m_rank].communicator_id == m_id,
                    "[GPU][MP] the setup payload at this rank's index belongs to another communicator");

    std::lock_guard<std::mutex> lock(registry_mutex);
    const auto key = bodies.front().communicator_id;
    auto group = registry[key].lock();
    if (!group) {
        group = std::make_shared<GroupState>(m_shared, m_world_size, num_collectives, m_timeout, m_options,
                                             m_staging_bytes);
        for (auto it = registry.begin(); it != registry.end();) {
            it = it->second.expired() ? registry.erase(it) : std::next(it);
        }
        registry[key] = group;
    }
    OPENVINO_ASSERT(group->shared_context() == m_shared,
                    "[GPU][MP] the ranks of one group were created over different device groups");
    OPENVINO_ASSERT(group->num_collectives() == num_collectives,
                    "[GPU][MP] rank ", m_rank, " has ", num_collectives, " collectives, the group was set up for ",
                    group->num_collectives());
    m_group = std::move(group);
}

std::shared_ptr<cldnn::mp::Channel> RankCommunicator::bind(const std::vector<cldnn::mp::CollectiveUse>& collectives, uint32_t channel) {
    if (collectives.empty()) {
        return nullptr;
    }
    OPENVINO_ASSERT(channel == 0,
                    "[GPU][MP] the MP context has one channel, stream ", channel,
                    " cannot be bound; compile the rank model with a single stream");

    std::map<uint64_t, const std::string*> by_id;
    for (const auto& use : collectives) {
        OPENVINO_ASSERT(use.rank == m_rank && use.world_size == m_world_size,
                        "[GPU][MP] collective ", use.name, " is for rank ", use.rank, " of ", use.world_size,
                        ", the context is rank ", m_rank, " of ", m_world_size);
        const auto [it, inserted] = by_id.emplace(use.collective_id, &use.name);
        OPENVINO_ASSERT(inserted,
                        "[GPU][MP] collectives ", *it->second, " and ", use.name, " share the id ", use.collective_id,
                        "; a model's collectives need unique ids");
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    OPENVINO_ASSERT(m_channel.expired(), "[GPU][MP] channel ", channel, " of the MP context is already bound to a model");
    const auto count = collectives.size();
    if (!m_group) {
        connect(count);
        m_group->set_memory_account(m_rank, m_memory_account);
        if (m_staging) {
            m_group->adopt_staging(m_rank, m_staging);
        }
    }
    OPENVINO_ASSERT(m_group->num_collectives() == count,
                    "[GPU][MP] the model has ", count, " collectives, the context's group was set up for ",
                    m_group->num_collectives());
    // A failed group is terminal: the ranks' call counters may differ.
    m_group->throw_if_aborted();

    auto bound = std::make_shared<Channel>(m_group, m_rank);
    m_channel = bound;
    return bound;
}

}  // namespace mp
}  // namespace ze
}  // namespace cldnn
