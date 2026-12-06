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
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
using ov::pass::pattern::op::Predicate;

namespace {

// A single constant axis that is 0 for the given rank
bool is_axis_0(const ov::Output<ov::Node>& axes, int64_t rank) {
    const auto axes_const = ov::util::get_constant_from_source(axes);
    if (!axes_const || ov::shape_size(axes_const->get_shape()) != 1) {
        return false;
    }
    return ov::util::normalize(axes_const->cast_vector<int64_t>()[0], rank) == 0;
}

// Concat on axis 0 of tensors unsqueezed on axis 0: the stack is a contiguous [n, D] matrix
Predicate stacks_on_axis_0() {
    return Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto* const concat = ov::as_type<const v0::Concat>(out.get_node());
            const auto rank = out.get_partial_shape().rank();
            if (!concat || rank.is_dynamic() || concat->get_input_size() < 2 ||
                ov::util::normalize(concat->get_axis(), rank.get_length()) != 0) {
                return false;
            }
            for (const auto& part : concat->input_values()) {
                const auto* const unsqueeze = ov::as_type<const v0::Unsqueeze>(part.get_node());
                if (!unsqueeze || !is_axis_0(unsqueeze->input_value(1), rank.get_length())) {
                    return false;
                }
            }
            return true;
        },
        "stacks_on_axis_0");
}

// Multiply by weights with one value per stacked part: they broadcast to [n, 1, ..., 1] and keep the stack shape
Predicate scales_each_part() {
    return Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto* const mul = out.get_node();
            const auto& stack_shape = out.get_partial_shape();
            if (stack_shape.rank().is_dynamic()) {
                return false;
            }
            for (size_t i = 0; i < 2; ++i) {
                if (!ov::is_type<v0::Concat>(mul->get_input_node_ptr(i))) {
                    continue;
                }
                const auto& weights_shape = mul->get_input_partial_shape(1 - i);
                if (weights_shape.is_dynamic() || weights_shape.size() > stack_shape.size()) {
                    return false;
                }
                const auto offset = stack_shape.size() - weights_shape.size();
                for (size_t d = 0; d < weights_shape.size(); ++d) {
                    const auto dim = weights_shape[d].get_length();
                    if (dim != 1 && (d + offset != 0 || stack_shape[0] != dim)) {
                        return false;
                    }
                }
                return true;
            }
            return false;
        },
        "scales_each_part");
}

Predicate reduces_axis_0() {
    return Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto rank = out.get_node()->get_input_partial_shape(0).rank();
            return rank.is_static() && is_axis_0(out.get_node()->input_value(1), rank.get_length());
        },
        "reduces_axis_0");
}

struct WeightedSum {
    std::shared_ptr<ov::Node> mul;
    std::shared_ptr<ov::Node> reduce;
    ov::Output<ov::Node> weights_row;  // [1, n]
};

}  // namespace

namespace ov::pass {

bool StackedWeightedSumToMatMul::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(StackedWeightedSumToMatMul);
    using namespace ov::pass::pattern;

    auto stack_m =
        wrap_type<v0::Concat>(stacks_on_axis_0() && type_matches_any({element::f32, element::f16, element::bf16}));
    auto weights_m = any_input(has_static_shape());
    auto mul_m = wrap_type<v1::Multiply>({stack_m, weights_m}, consumers_count(1) && scales_each_part());
    auto reduce_m = wrap_type<v1::ReduceSum>({mul_m, wrap_const()}, reduces_axis_0(), {{"keep_dims", false}});
    const auto matcher = std::make_shared<Matcher>(reduce_m, "StackedWeightedSumToMatMul");

    // Weighted sums grouped by stack, in topological order
    std::vector<std::pair<std::shared_ptr<v0::Concat>, std::vector<WeightedSum>>> stacks;
    std::unordered_map<const ov::Node*, size_t> stack_index;
    for (const auto& op : model->get_ordered_ops()) {
        if (!ov::is_type<v1::ReduceSum>(op) || !matcher->match(op->output(0)) || transformation_callback(op)) {
            continue;
        }
        const auto& pattern_map = matcher->get_pattern_value_map();
        const auto concat = ov::as_type_ptr<v0::Concat>(pattern_map.at(stack_m).get_node_shared_ptr());
        OPENVINO_ASSERT(concat, "StackedWeightedSumToMatMul: matched stack is expected to be v0::Concat");

        // Row of W: weights broadcast to [n, 1, ..., 1] and flattened to [1, n]; folding fails for non-constant weights
        const auto parts = concat->get_input_size();
        ov::Shape per_part(concat->get_output_partial_shape(0).size(), 1);
        per_part[0] = parts;
        const auto broadcast =
            ov::op::util::make_try_fold<v3::Broadcast>(pattern_map.at(weights_m),
                                                       v0::Constant::create(element::i64, {per_part.size()}, per_part));
        const auto row = ov::util::get_constant_from_source(ov::op::util::make_try_fold<v1::Reshape>(
            broadcast,
            v0::Constant::create(element::i64, {2}, std::vector<int64_t>{1, static_cast<int64_t>(parts)}),
            false));
        if (!row) {
            continue;
        }
        const auto [it, inserted] = stack_index.emplace(concat.get(), stacks.size());
        if (inserted) {
            stacks.emplace_back(concat, std::vector<WeightedSum>{});
        }
        stacks[it->second].second.push_back({pattern_map.at(mul_m).get_node_shared_ptr(), op, row});
    }

    for (auto& [concat, sums] : stacks) {
        // Rows in the order the weighted sums were created, independent of the topological sort
        std::sort(sums.begin(), sums.end(), [](const WeightedSum& a, const WeightedSum& b) {
            return a.reduce->get_instance_id() < b.reduce->get_instance_id();
        });
        const auto parts = static_cast<int64_t>(concat->get_input_size());
        ov::pass::NodeRegistry rg;
        ov::OutputVector rows;
        for (const auto& sum : sums) {
            rows.push_back(sum.weights_row);
        }
        const auto weights =
            rg.add(rows.size() == 1 ? rows[0].get_node_shared_ptr() : ov::op::util::make_try_fold<v0::Concat>(rows, 0));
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
        // All parts have the same shape: the one of the first part before it was unsqueezed
        const auto part_shape =
            rg.add(ov::op::util::make_try_fold<v3::ShapeOf>(concat->get_input_node_shared_ptr(0)->input_value(0),
                                                            element::i64));

        ov::NodeVector sources;
        for (size_t k = 0; k < sums.size(); ++k) {
            const auto result = rg.make<v1::Reshape>(outputs[k], part_shape, false);
            result->set_friendly_name(sums[k].reduce->get_friendly_name());
            sources.insert(sources.end(), {sums[k].mul, sums[k].reduce});
            ov::replace_node(sums[k].reduce, result);
        }
        ov::copy_runtime_info(sources, rg.get());
    }
    return !stacks.empty();
}

}  // namespace ov::pass
