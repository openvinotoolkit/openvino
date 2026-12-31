// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "device.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/util/mp_collective_base.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::test::mp_mock {

/// The only communication backend of the mock: the ranks are threads of one process and meet in host memory.
inline constexpr const char* host_backend = "MOCK_HOST";

/// The ranks of one collective group. A call runs once every rank has reached it on the channel. A call that fails
/// (a timeout, ranks at different collectives, a rank that failed) fails the group for good.
class Group {
public:
    using Compute = std::function<void(const ov::TensorVector& inputs)>;

    Group(uint32_t world_size, uint32_t channels, std::chrono::milliseconds timeout);

    /// Calls `compute` with the inputs of all ranks once every rank has reached `collective_id` of `kind` on
    /// `channel`; returns when every rank has computed.
    void meet(uint32_t rank,
              uint32_t channel,
              uint64_t collective_id,
              const char* kind,
              const ov::Tensor& input,
              const Compute& compute);
    /// Fails the waiting and every later call.
    void abort(const std::string& reason);
    void throw_if_failed() const;

private:
    struct Call {
        uint64_t generation = 0;
        uint32_t arrived = 0;
        uint32_t departed = 0;
        ov::TensorVector inputs;
        std::vector<uint64_t> ids;
        std::vector<const char*> kinds;
    };

    /// Requires m_mutex.
    void fail(const std::string& reason);

    const uint32_t m_world_size;
    const std::chrono::milliseconds m_timeout;
    mutable std::mutex m_mutex;
    std::condition_variable m_changed;
    std::vector<Call> m_calls;  // one per channel
    std::string m_failure;
};

/// One rank's side of its collective group, created with the rank's MP context: publishes the rank's setup payload
/// at once and joins the group when the first model with collectives is bound.
class Communicator {
public:
    Communicator(std::shared_ptr<ov::mp::IExchange> exchange,
                 Device& device,
                 uint32_t channels,
                 std::chrono::milliseconds timeout,
                 uint64_t staging_bytes);

    uint32_t channels() const {
        return m_channels;
    }

    /// Checks the collectives of `model` against this rank and binds them to `channel`; null for a model without
    /// collectives.
    std::shared_ptr<Group> bind(const ov::Model& model, uint32_t channel);

private:
    void connect();

    std::shared_ptr<ov::mp::IExchange> m_exchange;
    uint32_t m_rank = 0;
    uint32_t m_world_size = 0;
    uint32_t m_channels = 0;
    std::chrono::milliseconds m_timeout;
    uint64_t m_staging_bytes = 0;
    uint64_t m_key = 0;
    std::unique_ptr<Allocation> m_staging;
    std::mutex m_mutex;
    std::shared_ptr<Group> m_group;
};

/// What a collective of a rank model is bound to: its attributes, and the channel of the group it meets on.
struct Binding {
    enum class Kind { ALL_REDUCE, GATHER };

    Kind kind = Kind::ALL_REDUCE;
    uint32_t rank = 0;
    uint32_t world_size = 1;
    uint64_t collective_id = 0;
    int64_t axis = 0;  // of a Gather
    std::shared_ptr<Group> group;
    uint32_t channel = 0;
};

/// Why the mock cannot run `collective`; empty if it can.
std::string unsupported(const ov::op::util::MPCollectiveBase& collective);

/// Replaces the collectives of `model` with CollectiveOp on `channel` of `group`.
void bind_collectives(ov::Model& model, const std::shared_ptr<Group>& group, uint32_t channel);

/// A collective of a rank model bound to its group: an evaluation meets the other ranks and computes with the core
/// reference.
class CollectiveOp : public ov::op::Op {
public:
    OPENVINO_OP("CollectiveOp", "mp_mock");

    CollectiveOp() = default;
    CollectiveOp(const ov::Output<ov::Node>& input, Binding binding);

    void validate_and_infer_types() override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override;
    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;

private:
    void compute(const ov::TensorVector& ranks, const ov::Tensor& input, ov::Tensor& output) const;

    Binding m_binding;
};

}  // namespace ov::test::mp_mock
