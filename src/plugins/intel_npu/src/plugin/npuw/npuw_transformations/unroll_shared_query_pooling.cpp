// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "unroll_shared_query_pooling.hpp"

#include <unordered_set>
#include <vector>

#include "../logging.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/transpose.hpp"

namespace {

// The query count is small, as the weighted sum is unrolled over it
constexpr int64_t MAX_QUERIES = 8;

std::shared_ptr<ov::op::v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

ov::Output<ov::Node> skip_converts(ov::Output<ov::Node> output) {
    while (ov::is_type<ov::op::v0::Convert>(output.get_node())) {
        output = output.get_node()->input_value(0);
    }
    return output;
}

bool is_computed_from_constants(const ov::Output<ov::Node>& output) {
    std::vector<ov::Node*> stack{output.get_node()};
    std::unordered_set<ov::Node*> visited;
    while (!stack.empty()) {
        ov::Node* node = stack.back();
        stack.pop_back();
        if (!visited.insert(node).second || ov::is_type<ov::op::v0::Constant>(node)) {
            continue;
        }
        // Parameters and variable reads are the sources which have no inputs
        if (node->get_input_size() == 0u) {
            return false;
        }
        for (std::size_t i = 0u; i < node->get_input_size(); ++i) {
            stack.push_back(node->input_value(i).get_node());
        }
    }
    return true;
}

struct Pooling {
    std::shared_ptr<ov::op::v0::MatMul> scores;
    std::shared_ptr<ov::op::v0::MatMul> pooled;
    int64_t num_queries = 0;
    int64_t hidden = 0;
};

// Returns the MatMul producing the scores which are normalized into the given weights
std::shared_ptr<ov::op::v0::MatMul> find_scores(const ov::Output<ov::Node>& weights) {
    const auto softmax = ov::as_type_ptr<ov::op::v8::Softmax>(skip_converts(weights).get_node_shared_ptr());
    if (!softmax) {
        return nullptr;
    }
    auto value = skip_converts(softmax->input_value(0));
    // Optional scaling of the scores, e.g. by a learned temperature
    if (const auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(value.get_node_shared_ptr())) {
        for (std::size_t i = 0u; i < 2u; ++i) {
            const auto candidate = skip_converts(mul->input_value(i));
            if (ov::is_type<ov::op::v0::MatMul>(candidate.get_node())) {
                value = candidate;
                break;
            }
        }
    }
    return ov::as_type_ptr<ov::op::v0::MatMul>(value.get_node_shared_ptr());
}

bool match(const std::shared_ptr<ov::Node>& node, Pooling& pooling) {
    const auto pooled = ov::as_type_ptr<ov::op::v0::MatMul>(node);
    if (!pooled || pooled->get_transpose_a() || pooled->get_transpose_b()) {
        return false;
    }
    const auto scores = find_scores(pooled->input_value(0));
    if (!scores || scores->get_transpose_a() || !scores->get_transpose_b() ||
        scores->input_value(1) != pooled->input_value(1)) {
        return false;
    }

    const auto q_shape = scores->get_input_partial_shape(0);
    const auto k_shape = scores->get_input_partial_shape(1);
    if (q_shape.rank() != 4 || k_shape.rank() != 4 || !q_shape.is_static() || k_shape[2].is_dynamic() ||
        k_shape[3].is_dynamic() || q_shape[0] != 1 || q_shape[1] != 1 || q_shape[3] != k_shape[3] ||
        q_shape[2].get_length() > MAX_QUERIES) {
        return false;
    }
    if (!is_computed_from_constants(scores->input_value(0))) {
        return false;
    }

    // The weights must keep one row per query, i.e. the scaling of the scores didn't broadcast them
    const auto weights_shape = pooled->get_input_partial_shape(0);
    if (weights_shape.rank() != 4 || weights_shape[2] != q_shape[2]) {
        return false;
    }

    pooling = Pooling{scores, pooled, q_shape[2].get_length(), k_shape[3].get_length()};
    return true;
}

void replace(const std::shared_ptr<ov::Node>& node, const std::shared_ptr<ov::Node>& replacement) {
    replacement->set_friendly_name(node->get_friendly_name());
    ov::copy_runtime_info(node, replacement);
    node->output(0).replace(replacement->output(0));
}

// [B, S, M, N] = MatMul([B * S * N, H], [M, H], transpose_b), reshaped and transposed
void unroll_scores(const Pooling& pooling) {
    const auto query = pooling.scores->input_value(0);
    const auto keys = pooling.scores->input_value(1);

    const auto flat_keys = std::make_shared<ov::op::v1::Reshape>(keys, i64_const({-1, pooling.hidden}), false);
    const auto flat_query =
        std::make_shared<ov::op::v1::Reshape>(query, i64_const({pooling.num_queries, pooling.hidden}), false);
    const auto matmul = std::make_shared<ov::op::v0::MatMul>(flat_keys, flat_query, false, true);

    const auto keys_shape = std::make_shared<ov::op::v3::ShapeOf>(keys);
    const auto batch_dims = std::make_shared<ov::op::v8::Gather>(keys_shape, i64_const({0, 1, 2}), i64_const({0}));
    const auto out_shape =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch_dims, i64_const({pooling.num_queries})}, 0);
    const auto reshaped = std::make_shared<ov::op::v1::Reshape>(matmul, out_shape, false);
    replace(pooling.scores, std::make_shared<ov::op::v1::Transpose>(reshaped, i64_const({0, 1, 3, 2})));
}

// pooled[B, S, m, H] = ReduceSum(weights[B, S, N, 1] * K[B, S, N, H], axis=2) for every query row m
void unroll_weighted_sum(const Pooling& pooling) {
    const auto weights = pooling.pooled->input_value(0);
    const auto keys = pooling.pooled->input_value(1);

    ov::OutputVector rows;
    for (int64_t m = 0; m < pooling.num_queries; ++m) {
        ov::Output<ov::Node> row = weights;
        if (pooling.num_queries > 1) {
            row = std::make_shared<ov::op::v8::Gather>(weights, i64_const({m}), i64_const({2}));
        }
        const auto column = std::make_shared<ov::op::v1::Transpose>(row, i64_const({0, 1, 3, 2}));
        const auto scaled = std::make_shared<ov::op::v1::Multiply>(column, keys);
        rows.push_back(std::make_shared<ov::op::v1::ReduceSum>(scaled, i64_const({2}), true));
    }

    std::shared_ptr<ov::Node> result = rows.front().get_node_shared_ptr();
    if (rows.size() > 1u) {
        result = std::make_shared<ov::op::v0::Concat>(rows, 2);
    }
    replace(pooling.pooled, result);
}

}  // anonymous namespace

bool ov::npuw::UnrollSharedQueryPooling::run_on_model(const std::shared_ptr<ov::Model>& model) {
    m_rewritten = 0u;
    for (const auto& node : model->get_ordered_ops()) {
        Pooling pooling;
        if (!match(node, pooling)) {
            continue;
        }
        unroll_scores(pooling);
        unroll_weighted_sum(pooling);
        ++m_rewritten;
    }
    if (m_rewritten == 0u) {
        return false;
    }
    model->validate_nodes_and_infer_types();
    LOG_INFO("UnrollSharedQueryPooling: rewrote " << m_rewritten << " shared query poolings");
    return true;
}
