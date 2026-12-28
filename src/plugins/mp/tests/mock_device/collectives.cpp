// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "collectives.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>

#include "openvino/core/except.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/collective_all_reduce.hpp"
#include "openvino/op/collective_gather.hpp"
#include "openvino/reference/collective_all_reduce.hpp"
#include "openvino/reference/concat.hpp"
#include "openvino/util/math_util.hpp"

namespace ov::test::mp_mock {
namespace {

constexpr uint32_t payload_version = 1;

/// What a rank publishes after the common header.
struct PayloadBody {
    uint64_t key = 0;  // the rank's communicator; rank 0's names the group
    uint32_t rank = 0;
    uint32_t world_size = 0;
    uint32_t channels = 0;
    uint32_t reserved = 0;
    uint64_t staging_bytes = 0;
    int64_t timeout_ms = 0;
};

ov::mp::Payload make_payload(const PayloadBody& body) {
    ov::mp::PayloadHeader header;
    std::copy_n(host_backend, std::strlen(host_backend), header.backend.begin());
    header.version = payload_version;
    ov::mp::Payload payload(sizeof(header) + sizeof(body));
    std::memcpy(payload.data(), &header, sizeof(header));
    std::memcpy(payload.data() + sizeof(header), &body, sizeof(body));
    return payload;
}

PayloadBody parse_payload(const ov::mp::Payload& payload, uint32_t rank) {
    ov::mp::PayloadHeader header;
    PayloadBody body;
    OPENVINO_ASSERT(payload.size() == sizeof(header) + sizeof(body),
                    "[MOCK] the setup payload of rank ",
                    rank,
                    " has ",
                    payload.size(),
                    " bytes");
    std::memcpy(&header, payload.data(), sizeof(header));
    const std::string backend(header.backend.begin(), std::find(header.backend.begin(), header.backend.end(), '\0'));
    OPENVINO_ASSERT(
        header.magic == ov::mp::PayloadHeader{}.magic && backend == host_backend && header.version == payload_version,
        "[MOCK] rank ",
        rank,
        " set up with ",
        backend,
        " version ",
        header.version,
        ", not with ",
        host_backend,
        " version ",
        payload_version);
    std::memcpy(&body, payload.data() + sizeof(header), sizeof(body));
    return body;
}

template <class T>
void sum(const ov::TensorVector& ranks, ov::Tensor& output) {
    std::vector<const T*> inputs;
    for (const auto& input : ranks)
        inputs.push_back(input.data<const T>());
    ov::reference::collective_all_reduce_sum(inputs, output.data<T>(), output.get_size());
}

}  // namespace

Group::Group(uint32_t world_size, uint32_t channels, std::chrono::milliseconds timeout)
    : m_world_size(world_size),
      m_timeout(timeout),
      m_calls(channels) {
    for (auto& call : m_calls) {
        call.inputs.resize(world_size);
        call.ids.resize(world_size);
        call.kinds.resize(world_size);
    }
}

void Group::meet(uint32_t rank,
                 uint32_t channel,
                 uint64_t collective_id,
                 const char* kind,
                 const ov::Tensor& input,
                 const Compute& compute) {
    std::unique_lock<std::mutex> lock(m_mutex);
    OPENVINO_ASSERT(m_failure.empty(), "[MOCK] the collective group failed: ", m_failure);
    auto& call = m_calls.at(channel);
    const auto generation = call.generation;
    const auto deadline = std::chrono::steady_clock::now() + m_timeout;
    // Waits until `done` or a failure of the group; running out of time fails the group.
    const auto wait = [&](const std::function<bool()>& done, const std::string& what) {
        const auto stop = [&] {
            return !m_failure.empty() || done();
        };
        if (m_timeout.count() == 0) {
            m_changed.wait(lock, stop);
        } else if (!m_changed.wait_until(lock, deadline, stop)) {
            fail("rank " + std::to_string(rank) + " waited " + std::to_string(m_timeout.count()) + " ms " + what +
                 " at collective " + std::to_string(collective_id) + ", call " + std::to_string(generation) +
                 " of channel " + std::to_string(channel));
        }
        OPENVINO_ASSERT(m_failure.empty(), "[MOCK] the collective group failed: ", m_failure);
    };

    call.inputs[rank] = input;
    call.ids[rank] = collective_id;
    call.kinds[rank] = kind;
    if (++call.arrived == m_world_size)
        m_changed.notify_all();
    wait(
        [&] {
            return call.arrived == m_world_size;
        },
        "for the other ranks");
    for (uint32_t other = 0; other < m_world_size; ++other) {
        if (call.ids[other] != collective_id) {
            fail("rank " + std::to_string(other) + " is at collective " + std::to_string(call.ids[other]) + ", rank " +
                 std::to_string(rank) + " at collective " + std::to_string(collective_id));
            OPENVINO_THROW("[MOCK] the collective group failed: ", m_failure);
        }
        if (std::strcmp(call.kinds[other], kind) != 0) {
            fail("rank " + std::to_string(other) + " calls a " + call.kinds[other] + " at collective " +
                 std::to_string(collective_id) + ", rank " + std::to_string(rank) + " a " + kind);
            OPENVINO_THROW("[MOCK] the collective group failed: ", m_failure);
        }
    }
    try {
        compute(call.inputs);
    } catch (const std::exception& e) {
        fail(e.what());
        throw;
    }
    if (++call.departed == m_world_size) {
        call.arrived = 0;
        call.departed = 0;
        ++call.generation;
        std::fill(call.inputs.begin(), call.inputs.end(), ov::Tensor{});
        m_changed.notify_all();
    } else {
        // The other ranks still read this rank's input; each of them computes or fails the group, so no timeout.
        m_changed.wait(lock, [&] {
            return !m_failure.empty() || call.generation != generation;
        });
        OPENVINO_ASSERT(m_failure.empty(), "[MOCK] the collective group failed: ", m_failure);
    }
}

void Group::abort(const std::string& reason) {
    std::lock_guard<std::mutex> lock(m_mutex);
    fail(reason);
}

void Group::throw_if_failed() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    OPENVINO_ASSERT(m_failure.empty(), "[MOCK] the collective group failed: ", m_failure);
}

void Group::fail(const std::string& reason) {
    if (m_failure.empty())
        m_failure = reason;
    m_changed.notify_all();
}

Communicator::Communicator(std::shared_ptr<ov::mp::IExchange> exchange,
                           Device& device,
                           uint32_t channels,
                           std::chrono::milliseconds timeout,
                           uint64_t staging_bytes)
    : m_exchange(std::move(exchange)),
      m_channels(channels),
      m_timeout(timeout),
      m_staging_bytes(staging_bytes) {
    static std::atomic<uint64_t> next_key{1};
    m_key = next_key++;
    OPENVINO_ASSERT(m_exchange != nullptr, "[MOCK] the collective group has no exchange endpoint");
    m_rank = m_exchange->rank();
    m_world_size = m_exchange->world_size();
    OPENVINO_ASSERT(m_world_size >= 2 && m_rank < m_world_size, "[MOCK] invalid rank ", m_rank, " of ", m_world_size);
    OPENVINO_ASSERT(m_channels >= 1, "[MOCK] ", ov::mp::internal::channels.name(), " must be at least 1");
    // Like the staging of a device, taken with the context, before any model.
    if (m_staging_bytes != 0) {
        uint64_t bytes = 0;
        OPENVINO_ASSERT(!ov::util::mul_overflow(m_staging_bytes, uint64_t{m_channels}, bytes),
                        "[MOCK] the staging of ",
                        m_channels,
                        " channels of ",
                        m_staging_bytes,
                        " bytes is too large");
        m_staging = device.allocate(bytes, "the staging of the MP context");
    }

    PayloadBody body;
    body.key = m_key;
    body.rank = m_rank;
    body.world_size = m_world_size;
    body.channels = m_channels;
    body.staging_bytes = m_staging_bytes;
    body.timeout_ms = m_timeout.count();
    m_exchange->publish(make_payload(body));
}

std::shared_ptr<Group> Communicator::bind(const ov::Model& model, uint32_t channel) {
    std::map<uint64_t, std::string> names;
    for (const auto& op : model.get_ordered_ops()) {
        const auto collective = ov::as_type_ptr<ov::op::util::MPCollectiveBase>(op);
        if (!collective)
            continue;
        const auto& name = collective->get_friendly_name();
        OPENVINO_ASSERT(collective->get_group_rank() == m_rank && collective->get_group_size() == m_world_size,
                        "[MOCK] collective ",
                        name,
                        " is for rank ",
                        collective->get_group_rank(),
                        " of ",
                        collective->get_group_size(),
                        ", the context is rank ",
                        m_rank,
                        " of ",
                        m_world_size);
        OPENVINO_ASSERT(collective->get_group_id() == 0,
                        "[MOCK] collective ",
                        name,
                        " is in group ",
                        collective->get_group_id(),
                        ", the context has group 0 only");
        const auto [it, inserted] = names.emplace(collective->get_collective_id(), name);
        OPENVINO_ASSERT(inserted,
                        "[MOCK] collectives ",
                        it->second,
                        " and ",
                        name,
                        " share the id ",
                        collective->get_collective_id());
        const auto reason = unsupported(*collective);
        OPENVINO_ASSERT(reason.empty(), "[MOCK] collective ", name, " ", reason);
    }
    if (names.empty())
        return nullptr;
    OPENVINO_ASSERT(channel < m_channels,
                    "[MOCK] the MP context has ",
                    m_channels,
                    " channel(s); channel ",
                    channel,
                    " cannot be bound");

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_group)
        connect();
    m_group->throw_if_failed();
    return m_group;
}

void Communicator::connect() {
    const auto payloads = m_exchange->collect();
    OPENVINO_ASSERT(payloads.size() == m_world_size,
                    "[MOCK] collected ",
                    payloads.size(),
                    " setup payloads for ",
                    m_world_size,
                    " ranks");
    std::vector<PayloadBody> bodies;
    for (uint32_t rank = 0; rank < m_world_size; ++rank) {
        const auto body = parse_payload(payloads[rank], rank);
        OPENVINO_ASSERT(body.rank == rank && body.world_size == m_world_size,
                        "[MOCK] the setup payload of rank ",
                        rank,
                        " claims rank ",
                        body.rank,
                        " of ",
                        body.world_size);
        OPENVINO_ASSERT(body.channels == m_channels && body.staging_bytes == m_staging_bytes,
                        "[MOCK] rank ",
                        rank,
                        " has ",
                        body.channels,
                        " channel(s) and ",
                        body.staging_bytes,
                        " bytes of staging, rank ",
                        m_rank,
                        " ",
                        m_channels,
                        " and ",
                        m_staging_bytes);
        bodies.push_back(body);
    }
    OPENVINO_ASSERT(bodies[m_rank].key == m_key,
                    "[MOCK] the setup payload at the index of rank ",
                    m_rank,
                    " belongs to another context");

    static std::mutex registry_mutex;
    static std::map<uint64_t, std::weak_ptr<Group>> registry;
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (auto it = registry.begin(); it != registry.end();)
        it = it->second.expired() ? registry.erase(it) : std::next(it);
    auto& entry = registry[bodies.front().key];
    m_group = entry.lock();
    if (!m_group) {
        m_group =
            std::make_shared<Group>(m_world_size, m_channels, std::chrono::milliseconds{bodies.front().timeout_ms});
        entry = m_group;
    }
}

std::string unsupported(const ov::op::util::MPCollectiveBase& collective) {
    const auto& type = collective.get_input_element_type(0);
    if (const auto all_reduce = ov::as_type<const ov::op::internal::CollectiveAllReduce>(&collective)) {
        if (all_reduce->get_reduce_op() != ov::op::internal::ReduceOp::SUM)
            return "reduces with another operation than SUM, which the mock does not implement";
        if (type != ov::element::bf16 && type != ov::element::f16 && type != ov::element::f32 &&
            type != ov::element::f64)
            return "of " + type.to_string() + " has no reference to run on";
        return {};
    }
    if (ov::is_type<const ov::op::internal::CollectiveGather>(&collective)) {
        // Sub-byte slices of a rank may start inside a byte.
        if (type.is_dynamic() || type == ov::element::string || type.bitwidth() < 8)
            return "of " + type.to_string() + " has no reference to run on";
        return {};
    }
    return std::string("is a ") + collective.get_type_name() + ", which the mock does not implement";
}

void bind_collectives(ov::Model& model, const std::shared_ptr<Group>& group, uint32_t channel) {
    for (const auto& op : model.get_ordered_ops()) {
        const auto collective = ov::as_type_ptr<ov::op::util::MPCollectiveBase>(op);
        if (!collective)
            continue;
        Binding binding;
        binding.rank = collective->get_group_rank();
        binding.world_size = collective->get_group_size();
        binding.collective_id = collective->get_collective_id();
        binding.group = group;
        binding.channel = channel;
        if (const auto gather = ov::as_type_ptr<ov::op::internal::CollectiveGather>(collective)) {
            binding.kind = Binding::Kind::GATHER;
            binding.axis = gather->get_axis();
        }
        auto bound = std::make_shared<CollectiveOp>(collective->input_value(0), std::move(binding));
        bound->set_friendly_name(collective->get_friendly_name());
        ov::copy_runtime_info(collective, bound);
        collective->output(0).replace(bound->output(0));
    }
}

CollectiveOp::CollectiveOp(const ov::Output<ov::Node>& input, Binding binding)
    : ov::op::Op({input}),
      m_binding(std::move(binding)) {
    constructor_validate_and_infer_types();
}

void CollectiveOp::validate_and_infer_types() {
    auto shape = get_input_partial_shape(0);
    if (m_binding.kind == Binding::Kind::GATHER && m_binding.rank == 0 && shape.rank().is_static()) {
        const auto rank = static_cast<int64_t>(shape.size());
        auto& dim = shape[m_binding.axis < 0 ? m_binding.axis + rank : m_binding.axis];
        dim = dim * static_cast<int64_t>(m_binding.world_size);
    }
    set_output_type(0, get_input_element_type(0), shape);
}

std::shared_ptr<ov::Node> CollectiveOp::clone_with_new_inputs(const ov::OutputVector& inputs) const {
    check_new_args_count(this, inputs);
    return std::make_shared<CollectiveOp>(inputs.at(0), m_binding);
}

bool CollectiveOp::has_evaluate() const {
    return true;
}

bool CollectiveOp::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    const auto& input = inputs.at(0);
    auto& output = outputs.at(0);
    m_binding.group->meet(m_binding.rank,
                          m_binding.channel,
                          m_binding.collective_id,
                          m_binding.kind == Binding::Kind::ALL_REDUCE ? "AllReduce" : "Gather",
                          input,
                          [&](const ov::TensorVector& ranks) {
                              compute(ranks, input, output);
                          });
    return true;
}

void CollectiveOp::compute(const ov::TensorVector& ranks, const ov::Tensor& input, ov::Tensor& output) const {
    for (size_t rank = 0; rank < ranks.size(); ++rank) {
        const auto& other = ranks[rank];
        OPENVINO_ASSERT(other.get_element_type() == input.get_element_type() && other.get_shape() == input.get_shape(),
                        "[MOCK] rank ",
                        rank,
                        " has an input of ",
                        other.get_element_type(),
                        other.get_shape(),
                        ", rank ",
                        m_binding.rank,
                        " one of ",
                        input.get_element_type(),
                        input.get_shape());
    }
    if (m_binding.kind == Binding::Kind::ALL_REDUCE) {
        output.set_shape(input.get_shape());
        switch (input.get_element_type()) {
        case ov::element::bf16:
            return sum<ov::bfloat16>(ranks, output);
        case ov::element::f16:
            return sum<ov::float16>(ranks, output);
        case ov::element::f32:
            return sum<float>(ranks, output);
        case ov::element::f64:
            return sum<double>(ranks, output);
        default:
            OPENVINO_THROW("[MOCK] no AllReduce of ", input.get_element_type());
        }
    }
    if (m_binding.rank != 0) {
        output.set_shape(input.get_shape());
        input.copy_to(output);
        return;
    }
    const auto& shape = input.get_shape();
    const auto rank = static_cast<int64_t>(shape.size());
    const auto axis = static_cast<size_t>(m_binding.axis < 0 ? m_binding.axis + rank : m_binding.axis);
    auto gathered = shape;
    gathered[axis] *= ranks.size();
    output.set_shape(gathered);
    std::vector<const char*> data;
    for (const auto& other : ranks)
        data.push_back(static_cast<const char*>(other.data()));
    ov::reference::concat(data,
                          static_cast<char*>(output.data()),
                          std::vector<ov::Shape>(ranks.size(), shape),
                          gathered,
                          axis,
                          input.get_element_type().bitwidth());
}

}  // namespace ov::test::mp_mock
