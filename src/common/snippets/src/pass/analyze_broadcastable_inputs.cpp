// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/pass/analyze_broadcastable_inputs.hpp"

#include <cstddef>
#include <memory>
#include <set>
#include <stack>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/transpose.hpp"
#include "snippets/itt.hpp"
#include "snippets/op/rank_normalization.hpp"
#include "snippets/utils/utils.hpp"

namespace ov::snippets::pass {

AnalyzeBroadcastableInputs::AnalyzeBroadcastableInputs(BroadcastableInputs& inputs) : m_broadcastable_inputs(inputs) {}

bool pass::AnalyzeBroadcastableInputs::run_on_model(const std::shared_ptr<ov::Model>& body) {
    RUN_ON_MODEL_SCOPE(AnalyzeBroadcastableInputs);
    OV_ITT_SCOPED_TASK(ov::pass::itt::domains::SnippetsTransform, "Snippets::AnalyzeBroadcastableInputs")
    // The generated code depends on whether the last dimension processed by an op is equal to 1:
    // - Binary Elementwise ops (+ Select) need an explicit Broadcast op on inputs if the last dimension is broadcasted
    //   (`InsertBroadcastMove`).
    // - Loads and Stores become scalar (`SetLoadStoreScalar`). They can be around any op, for example Softmax or Unary
    //   Elementwise ops. MatMul and Transpose have no such Loads and Stores, but Converts which have them can be
    //   inserted on their inputs and output later.
    // These ops are start points of DFS - need to go to Parameters and update `m_broadcastable_inputs`.
    // Some ops change the index of the processed dimension on the way to Parameters:
    // - Transpose has order.
    // - RankNormalization can append a dimension.
    // - MatMul's first input doesn't affect the last dimension of the output - skip this branch.
    //   Also MatMul has `transpose_b`.
    m_broadcastable_inputs.clear();

    // [Op, index of the processed dimension of the op output from the end]
    using OpDim = std::pair<std::shared_ptr<ov::Node>, size_t>;
    std::set<OpDim> visited;
    for (const auto& op : body->get_ordered_ops()) {
        if (ov::is_type_any_of<ov::op::v0::Parameter, ov::op::v0::Constant, ov::op::v0::Result, op::RankNormalization>(
                op)) {
            continue;
        }

        std::stack<OpDim> to_visit;
        to_visit.emplace(op, 0);
        if (const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(op)) {
            // Convert on the first input processes the last dimension of this input
            to_visit.emplace(matmul->get_input_node_shared_ptr(0), 0);
        }
        while (!to_visit.empty()) {
            const auto current = to_visit.top();
            to_visit.pop();
            // The same op can be reached with different dimensions
            if (!visited.insert(current).second) {
                continue;
            }

            const auto& [node, dim_idx] = current;
            if (const auto param = ov::as_type_ptr<ov::op::v0::Parameter>(node)) {
                m_broadcastable_inputs.emplace(static_cast<size_t>(body->get_parameter_index(param)), dim_idx);
            } else if (const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(node)) {
                to_visit.emplace(matmul->get_input_node_shared_ptr(1), static_cast<size_t>(matmul->get_transpose_b()));
            } else if (const auto rank_norm = ov::as_type_ptr<op::RankNormalization>(node)) {
                // Dimensions added by RankNormalization are always equal to 1
                const auto num_append = rank_norm->get_num_append();
                const auto input_rank = rank_norm->get_input_partial_shape(0).size();
                if (dim_idx >= num_append && dim_idx - num_append < input_rank) {
                    to_visit.emplace(rank_norm->get_input_node_shared_ptr(0), dim_idx - num_append);
                }
            } else if (const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(node)) {
                const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(transpose->get_input_node_shared_ptr(1));
                OPENVINO_ASSERT(constant, "Unsupported order node of Transpose");
                auto order = constant->cast_vector<size_t>();
                if (order.empty()) {
                    order = utils::get_planar_layout(transpose->get_output_partial_shape(0).size());
                }
                to_visit.emplace(transpose->get_input_node_shared_ptr(0),
                                 order.size() - 1 - utils::get_input_dim_idx(order, dim_idx));
            } else {
                for (const auto& input : node->input_values()) {
                    to_visit.emplace(input.get_node_shared_ptr(), dim_idx);
                }
            }
        }
    }

    return true;
}

}  // namespace ov::snippets::pass
