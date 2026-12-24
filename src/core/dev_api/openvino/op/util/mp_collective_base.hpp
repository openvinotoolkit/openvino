// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <functional>

#include "openvino/op/op.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::op::util {

class MPCollectiveBase;

/// \brief Where the collectives of the rank models meet when the models are evaluated on the host, a rank per thread.
/// Whoever evaluates a rank model puts one into the EvaluationContext under `context_key`, as a
/// std::shared_ptr<CollectiveRendezvous>.
class OPENVINO_API CollectiveRendezvous {
public:
    static constexpr const char* context_key = "CollectiveRendezvous";
    using Compute = std::function<void(const TensorVector& inputs)>;

    virtual ~CollectiveRendezvous();

    /// \brief Waits until every rank of the group has called `collective`, calls `compute` with the inputs of all
    /// ranks in rank order and returns when no rank reads `input` anymore. Throws if the ranks do not meet.
    virtual void meet(const MPCollectiveBase& collective, const Tensor& input, const Compute& compute) = 0;
};

/// \brief Base of the model-parallel collectives: a call that every rank of a collective group makes from its
/// own model. The device plugin compiling the op provides the communication; on the host, a CollectiveRendezvous.
///
/// A new collective names this class as the parent in OPENVINO_OP and calls its visit_attributes() and
/// validate_and_infer_types(); passes and plugins recognize collectives by is_type<MPCollectiveBase>. See
/// "Adding a New Collective Op" in src/plugins/mp/docs/DEVELOPER_GUIDE.md.
///
/// The constructors take every attribute: they identify the call across the ranks, and a default that is
/// wrong for one rank would show only where the ranks meet.
class OPENVINO_API MPCollectiveBase : public Op {
public:
    // Own RTTI, so that is_type<MPCollectiveBase> matches the collectives only.
    OPENVINO_OP("MPCollectiveBase", "util");

    MPCollectiveBase() = default;

    /// \brief Index of this rank in the group, 0 .. group_size - 1; rank 0 is the root of a rooted collective.
    uint32_t get_group_rank() const {
        return m_group_rank;
    }
    void set_group_rank(uint32_t group_rank) {
        m_group_rank = group_rank;
    }

    /// \brief Number of ranks in the group.
    uint32_t get_group_size() const {
        return m_group_size;
    }
    void set_group_size(uint32_t group_size) {
        m_group_size = group_size;
    }

    /// \brief The group: a key of the groups configured on the context the model is compiled with.
    uint32_t get_group_id() const {
        return m_group_id;
    }

    /// \brief The call: unique within the model, the same on every rank and stable for the same model. Device
    /// plugins compare it across the ranks and may not assume the ids are dense or ordered.
    uint64_t get_collective_id() const {
        return m_collective_id;
    }

    bool visit_attributes(AttributeVisitor& visitor) override;

    /// \brief Validates the attributes of the group.
    void validate_and_infer_types() override;

protected:
    MPCollectiveBase(const OutputVector& arguments,
                     uint32_t group_rank,
                     uint32_t group_size,
                     uint32_t group_id,
                     uint64_t collective_id);

    /// \brief Meets the other ranks through the CollectiveRendezvous of `context` and runs `compute` on the inputs of
    /// all ranks, which have the type and shape of `input`.
    void evaluate_collective(const Tensor& input,
                             const EvaluationContext& context,
                             const CollectiveRendezvous::Compute& compute) const;

    uint32_t m_group_rank = 0;
    uint32_t m_group_size = 1;
    uint32_t m_group_id = 0;
    uint64_t m_collective_id = 0;
};

}  // namespace ov::op::util
