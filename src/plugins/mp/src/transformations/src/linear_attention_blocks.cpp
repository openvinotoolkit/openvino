// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <queue>
#include <unordered_set>
#include <vector>

#include "block_utils.hpp"
#include "itt.hpp"
#include "mp_transformations/analyzer.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/rms_norm.hpp"
#include "openvino/op/selective_ssm.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "transformations/utils/utils.hpp"

namespace ov {
namespace mp {
namespace tp {

namespace {

using namespace blocks;

constexpr const char* kBlockName = "TPReplicatedLinearAttentionBlock";

bool claimed(const std::shared_ptr<ov::Node>& node) {
    return get_role(*node) != nullptr;
}

bool is_constant_biased_add(const ov::Node* node) {
    return ov::is_type<ov::op::v1::Add>(node) &&
           (ov::op::util::is_on_path<ov::op::v0::Constant>(node->input_value(0)) ||
            ov::op::util::is_on_path<ov::op::v0::Constant>(node->input_value(1)));
}

bool traces_back_to_read_value(const ov::Output<ov::Node>& output) {
    std::queue<ov::Node*> q;
    std::unordered_set<ov::Node*> visited;
    q.push(output.get_node());
    visited.insert(output.get_node());
    while (!q.empty()) {
        ov::Node* n = q.front();
        q.pop();
        if (ov::is_type<ov::op::util::ReadValueBase>(n))
            return true;
        if (ov::is_type_any_of<ov::op::util::GatherBase,
                               ov::op::v1::Reshape,
                               ov::op::v1::Transpose,
                               ov::op::v0::Convert,
                               ov::op::v8::Slice,
                               ov::op::v1::StridedSlice>(n)) {
            auto* src = n->input_value(0).get_node();
            if (src && visited.insert(src).second)
                q.push(src);
        }
    }
    return false;
}

bool traces_forward_to_assign(const ov::Output<const ov::Node>& output) {
    std::queue<const ov::Node*> q;
    std::unordered_set<const ov::Node*> visited;
    for (const auto& t : output.get_target_inputs()) {
        if (visited.insert(t.get_node()).second)
            q.push(t.get_node());
    }
    while (!q.empty()) {
        const ov::Node* n = q.front();
        q.pop();
        if (ov::is_type<ov::op::util::AssignBase>(n))
            return true;
        if (ov::is_type_any_of<ov::op::v1::Reshape,
                               ov::op::v1::Transpose,
                               ov::op::v0::Convert,
                               ov::op::v8::Slice,
                               ov::op::v1::StridedSlice>(n)) {
            for (const auto& out : n->outputs()) {
                for (const auto& t : out.get_target_inputs()) {
                    if (visited.insert(t.get_node()).second)
                        q.push(t.get_node());
                }
            }
        }
    }
    return false;
}

bool is_stateful_causal_conv1d(const ov::Node* node) {
    if (!ov::is_type<ov::op::v1::GroupConvolution>(node))
        return false;
    const auto* concat = ov::as_type<ov::op::v0::Concat>(node->get_input_node_ptr(0));
    if (!concat)
        return false;
    for (size_t i = 0; i < concat->get_input_size(); ++i) {
        if (traces_back_to_read_value(concat->input_value(i)))
            return true;
    }
    return false;
}

bool is_stateful_recurrent_loop(const ov::Node* node) {
    if (!ov::is_type<ov::op::v5::Loop>(node))
        return false;
    for (size_t i = 0; i < node->get_input_size(); ++i) {
        if (traces_back_to_read_value(node->input_value(i)))
            return true;
    }
    for (size_t i = 0; i < node->get_output_size(); ++i) {
        if (traces_forward_to_assign(node->output(i)))
            return true;
    }
    return false;
}

bool is_linear_attention_seed(const ov::Node* node) {
    return ov::is_type_any_of<ov::op::internal::PagedGatedDeltaNet,
                              ov::op::internal::PagedCausalConv1D,
                              ov::op::internal::PagedSelectiveSSM,
                              ov::op::internal::GatedDeltaNet,
                              ov::op::internal::SelectiveSSM>(node) ||
           is_stateful_causal_conv1d(node) || is_stateful_recurrent_loop(node);
}

/// Ops internal to a linear-attention layer between its input projections and its output projection.
/// Stops at residual Adds (where neither operand is constant-derived) so traversal never leaks across layers.
bool is_la_transparent(const ov::Node* node) {
    if (ov::is_type<ov::op::v1::Add>(node))
        return is_constant_biased_add(node);
    if (is_transparent(node))
        return true;
    return ov::is_type_any_of<ov::op::v4::SoftPlus,
                              ov::op::v0::Clamp,
                              ov::op::v0::Gelu,
                              ov::op::v7::Gelu,
                              ov::op::v1::Pad,
                              ov::op::v12::Pad,
                              ov::op::v0::MVN,
                              ov::op::v6::MVN,
                              ov::op::v0::NormalizeL2,
                              ov::op::v1::ReduceMean,
                              ov::op::v1::ReduceSum,
                              ov::op::internal::RMSNorm,
                              ov::op::internal::PagedCausalConv1D,
                              ov::op::internal::PagedGatedDeltaNet,
                              ov::op::internal::PagedSelectiveSSM,
                              ov::op::internal::GatedDeltaNet,
                              ov::op::internal::SelectiveSSM,
                              ov::op::v1::GroupConvolution,
                              ov::op::v5::Loop>(node);
}

void collect_backward_projections(const ov::Output<ov::Node>& start,
                                  std::vector<std::shared_ptr<ov::Node>>& found) {
    std::queue<ov::Node*> queue;
    std::unordered_set<ov::Node*> visited;
    auto enqueue = [&](const ov::Output<ov::Node>& out) {
        auto* n = out.get_node();
        if (!n || !out.get_element_type().is_real())
            return;
        if (ov::is_type_any_of<ov::op::v0::Constant,
                               ov::op::v0::Parameter,
                               ov::op::util::ReadValueBase,
                               ov::op::v0::ShapeOf,
                               ov::op::v3::ShapeOf>(n)) {
            return;
        }
        if (ov::op::util::is_on_path<ov::op::v0::Constant>(out))
            return;
        if (visited.insert(n).second)
            queue.push(n);
    };

    enqueue(start);
    while (!queue.empty()) {
        ov::Node* node = queue.front();
        queue.pop();

        if (ov::is_type<ov::op::v0::MatMul>(node)) {
            auto mm = node->shared_from_this();
            if (is_linear_layer(node) && !claimed(mm))
                found.push_back(std::move(mm));
            continue;
        }
        if (!is_la_transparent(node))
            continue;
        for (size_t i = 0; i < node->get_input_size(); ++i)
            enqueue(node->input_value(i));
    }
}

std::vector<std::shared_ptr<ov::Node>> collect_forward_out_projections(const std::shared_ptr<ov::Node>& seed) {
    std::vector<std::shared_ptr<ov::Node>> found;
    std::queue<ov::Node*> queue;
    std::unordered_set<ov::Node*> visited;
    visited.insert(seed.get());

    auto enqueue_outputs = [&](ov::Node* n) {
        for (size_t i = 0; i < n->get_output_size(); ++i) {
            const auto out = n->output(i);
            // Do not prune on traces_forward_to_assign: stateful Loop outputs may pack (output, next_state)
            // through a shared Concat before splitting to Assign and out_proj; AssignBase is skipped below.
            if (!out.get_element_type().is_real())
                continue;
            for (const auto& target : out.get_target_inputs()) {
                auto* dst = target.get_node();
                if (!dst || ov::is_type_any_of<ov::op::v0::ShapeOf,
                                               ov::op::v3::ShapeOf,
                                               ov::op::v0::Result,
                                               ov::op::util::AssignBase>(dst)) {
                    continue;
                }
                if (visited.insert(dst).second)
                    queue.push(dst);
            }
        }
    };

    enqueue_outputs(seed.get());
    while (!queue.empty()) {
        ov::Node* node = queue.front();
        queue.pop();

        if (ov::is_type<ov::op::v0::MatMul>(node)) {
            auto mm = node->shared_from_this();
            if (is_linear_layer(node) && !claimed(mm))
                found.push_back(std::move(mm));
            continue;
        }
        if (!is_la_transparent(node))
            continue;
        enqueue_outputs(node);
    }
    return found;
}

}  // namespace

bool TPReplicatedLinearAttentionBlock::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(TPReplicatedLinearAttentionBlock);

    bool annotated = false;
    std::vector<std::shared_ptr<ov::Node>> to_tag;
    std::unordered_set<ov::Node*> seen;
    auto record = [&](const std::shared_ptr<ov::Node>& node) {
        if (node && !claimed(node) && seen.insert(node.get()).second)
            to_tag.push_back(node);
    };

    for (const auto& node : model->get_ordered_ops()) {
        if (!is_linear_attention_seed(node.get()))
            continue;

        // Backward from all float data inputs of the linear-attention op (in_proj_qkv, in_proj_a, in_proj_b, ...).
        for (size_t i = 0; i < node->get_input_size(); ++i) {
            std::vector<std::shared_ptr<ov::Node>> in_projs;
            collect_backward_projections(node->input_value(i), in_projs);
            for (const auto& p : in_projs)
                record(p);
        }

        // Forward to out_proj, then backward from out_proj's activation to capture output-gate projections (in_proj_z).
        const auto out_projs = collect_forward_out_projections(node);
        for (const auto& out_proj : out_projs) {
            record(out_proj);
            std::vector<std::shared_ptr<ov::Node>> gate_projs;
            collect_backward_projections(out_proj->input_value(0), gate_projs);
            for (const auto& p : gate_projs)
                record(p);
        }
    }

    for (const auto& proj : to_tag) {
        if (claimed(proj))
            continue;
        set_role(proj, ProjectionRole(ShardStrategy::REPLICATED, Collective::NONE, 0, kBlockName));
        annotated = true;
    }
    return annotated;
}

}  // namespace tp
}  // namespace mp
}  // namespace ov
