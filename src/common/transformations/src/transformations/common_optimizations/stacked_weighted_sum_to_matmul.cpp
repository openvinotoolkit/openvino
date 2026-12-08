// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/stacked_weighted_sum_to_matmul.hpp"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/node_registry.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
using ov::pass::pattern::op::Predicate;

namespace {

struct WeightedSum {
    std::shared_ptr<ov::Node> mul;
    std::shared_ptr<v1::ReduceSum> reduce;
    ov::Output<ov::Node> weights;
};

// [n, 1, ..., 1]: one value per stacked part, of the stack rank
ov::PartialShape per_part_shape(const ov::op::v0::Concat& stack) {
    ov::Shape shape(stack.get_output_partial_shape(0).size(), 1);
    shape[0] = stack.get_input_size();
    return shape;
}

}  // namespace

namespace ov::pass {

bool StackedWeightedSumToMatMul::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(StackedWeightedSumToMatMul);
    using namespace ov::pass::pattern;

    // Every input of the stack is a part unsqueezed on axis 0
    const auto part_matcher =
        std::make_shared<Matcher>(wrap_type<v0::Unsqueeze>({any_input(), wrap_type<v0::Constant>(value_matches("0"))}));
    const auto unsqueezed_parts = [part_matcher](const Output<Node>& out) {
        const auto& parts = out.get_node()->input_values();
        return parts.size() > 1 && std::all_of(parts.begin(), parts.end(), [&](const Output<Node>& part) {
                   return part_matcher->match(part);
               });
    };
    const auto on_constant_path = [](const Output<Node>& out) {
        return ov::op::util::is_on_path<v0::Constant>(out);
    };
    auto stack_m = wrap_type<v0::Concat>(type_matches_any({element::f32, element::f16, element::bf16}) &&
                                             has_static_rank() && Predicate(unsqueezed_parts, "unsqueezed_parts"),
                                         {{"axis", 0}});
    auto weights_m = any_input(has_static_shape() && Predicate(on_constant_path, "on_constant_path"));
    auto mul_m = wrap_type<v1::Multiply>({stack_m, weights_m}, consumers_count(1));
    auto reduce_m = wrap_type<v1::ReduceSum>({mul_m, wrap_type<v0::Constant>(value_matches("0"))});
    const auto matcher = std::make_shared<Matcher>(reduce_m, "StackedWeightedSumToMatMul");

    // Weighted sums grouped by stack, in topological order
    std::vector<std::pair<std::shared_ptr<v0::Concat>, std::vector<WeightedSum>>> stacks;
    std::unordered_map<const ov::Node*, size_t> stack_index;
    for (const auto& op : model->get_ordered_ops()) {
        if (!ov::is_type<v1::ReduceSum>(op) || !matcher->match(op->output(0)) || transformation_callback(op)) {
            continue;
        }
        const auto& pattern_map = matcher->get_pattern_value_map();
        const auto reduce = ov::as_type_ptr<v1::ReduceSum>(op);
        OPENVINO_ASSERT(reduce, "StackedWeightedSumToMatMul: matched sum is expected to be v1::ReduceSum");
        const auto concat = ov::as_type_ptr<v0::Concat>(pattern_map.at(stack_m).get_node_shared_ptr());
        OPENVINO_ASSERT(concat, "StackedWeightedSumToMatMul: matched stack is expected to be v0::Concat");

        // The weights must broadcast to [n, 1, ..., 1] of the stack rank. This depends on the matched stack (the
        // Multiply inputs come in either order), so it is checked here rather than in a predicate.
        const auto& weights = pattern_map.at(weights_m);
        auto broadcast_shape = per_part_shape(*concat);
        if (!ov::PartialShape::broadcast_merge_into(broadcast_shape,
                                                    weights.get_partial_shape(),
                                                    ov::op::AutoBroadcastType::NUMPY) ||
            broadcast_shape != per_part_shape(*concat)) {
            continue;
        }
        const auto [it, inserted] = stack_index.emplace(concat.get(), stacks.size());
        if (inserted) {
            stacks.emplace_back(concat, std::vector<WeightedSum>{});
        }
        stacks[it->second].second.push_back({pattern_map.at(mul_m).get_node_shared_ptr(), reduce, weights});
    }

    for (const auto& [concat, sums] : stacks) {
        const auto parts = static_cast<int64_t>(concat->get_input_size());
        const auto per_part = per_part_shape(*concat).to_shape();
        ov::pass::NodeRegistry rg;
        // Rows of W: the weights broadcast to [n, 1, ..., 1] and flattened to [1, n]. Folded when the value can be
        // computed, otherwise the weight subgraph is kept.
        ov::OutputVector rows;
        for (const auto& sum : sums) {
            ov::Output<ov::Node> row = sum.weights;
            if (row.get_shape() != per_part) {
                row = rg.add(ov::op::util::make_try_fold<v3::Broadcast>(
                    row,
                    rg.make<v0::Constant>(element::i64, Shape{per_part.size()}, per_part)));
            }
            row = rg.add(ov::op::util::make_try_fold<v1::Reshape>(
                row,
                rg.make<v0::Constant>(element::i64, Shape{2}, std::vector<int64_t>{1, parts}),
                false));
            if (const auto folded = ov::util::get_constant_from_source(row)) {
                row = rg.add(folded);
            }
            rows.push_back(row);
        }
        const auto weights =
            rows.size() == 1 ? rows[0] : rg.add(ov::op::util::make_try_fold<v0::Concat>(rows, 0))->output(0);
        const auto flat =
            rg.make<v1::Reshape>(concat,
                                 rg.make<v0::Constant>(element::i64, Shape{2}, std::vector<int64_t>{parts, -1}),
                                 false);
        const auto matmul = rg.make<v0::MatMul>(weights, flat);
        ov::OutputVector outputs{matmul};
        if (sums.size() > 1) {
            outputs = rg.make<v1::Split>(matmul,
                                         rg.make<v0::Constant>(element::i64, Shape{}, std::vector<int64_t>{0}),
                                         sums.size())
                          ->outputs();
        }
        // All parts have the same shape. A sum has the shape of the first part: [d...] before it was unsqueezed, or
        // [1, d...] after it with keep_dims = true.
        std::shared_ptr<ov::Node> sum_shapes[2];  // indexed by keep_dims
        const auto sum_shape = [&](bool keep_dims) {
            auto& shape = sum_shapes[keep_dims];
            if (!shape) {
                const auto unsqueezed_part = concat->input_value(0);
                const auto part = keep_dims ? unsqueezed_part : unsqueezed_part.get_node()->input_value(0);
                shape = rg.add(ov::op::util::make_try_fold<v3::ShapeOf>(part, element::i64));
            }
            return shape;
        };

        ov::NodeVector sources;
        for (size_t k = 0; k < sums.size(); ++k) {
            const auto result = rg.make<v1::Reshape>(outputs[k], sum_shape(sums[k].reduce->get_keep_dims()), false);
            result->set_friendly_name(sums[k].reduce->get_friendly_name());
            sources.insert(sources.end(), {sums[k].mul, sums[k].reduce});
            ov::replace_node(sums[k].reduce, result);
        }
        ov::copy_runtime_info(sources, rg.get());
    }
    return !stacks.empty();
}

}  // namespace ov::pass
