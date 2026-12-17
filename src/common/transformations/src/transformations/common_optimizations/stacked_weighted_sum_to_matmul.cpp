// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/stacked_weighted_sum_to_matmul.hpp"

#include <limits>
#include <map>
#include <memory>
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
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/pass/node_registry.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
using ov::pass::pattern::op::Predicate;

namespace {

struct WeightedSum {
    std::shared_ptr<ov::Node> mul;
    std::shared_ptr<v1::ReduceSum> reduce;
    ov::Output<ov::Node> weights;
};

}  // namespace

namespace ov::pass {

bool StackedWeightedSumToMatMul::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(StackedWeightedSumToMatMul);
    using namespace ov::pass::pattern;

    const auto on_constant_path = [](const Output<Node>& out) {
        return ov::op::util::is_on_path<v0::Constant>(out);
    };
    // Floating-point only: an integer MatMul may accumulate and saturate differently from Multiply + ReduceSum
    auto stack_m = any_input(type_matches_any({element::f32, element::f16, element::bf16}) && has_static_dim(0));
    // Constant path of W_k: W is folded at compile time
    auto weights_m = any_input(has_static_shape() && Predicate(on_constant_path, "on_constant_path"));
    // One consumer: otherwise the broadcast product is still computed
    auto mul_m = wrap_type<v1::Multiply>({stack_m, weights_m}, consumers_count(1));
    auto reduce_m = wrap_type<v1::ReduceSum>({mul_m, wrap_type<v0::Constant>(value_matches("0"))});
    const auto matcher = std::make_shared<Matcher>(reduce_m, "StackedWeightedSumToMatMul");

    // Each stack becomes one MatMul: the sums (matches in topological order) are bucketed by the stack output they
    // read. Sums of one stack are rows of one W, sums of different stacks differ in n and D and can't share a MatMul.
    // A vector keeps the buckets in the order of their first sum, so the row order of W doesn't depend on hashing.
    std::vector<std::pair<Output<Node>, std::vector<WeightedSum>>> stacks;
    std::map<Output<Node>, size_t> stack_index;
    for (const auto& op : model->get_ordered_ops()) {
        if (!ov::is_type<v1::ReduceSum>(op) || !matcher->match(op->output(0)) || transformation_callback(op)) {
            continue;
        }
        const auto& pattern_map = matcher->get_pattern_value_map();
        const auto reduce = ov::as_type_ptr<v1::ReduceSum>(op);
        OPENVINO_ASSERT(reduce, "StackedWeightedSumToMatMul: matched sum is expected to be v1::ReduceSum");
        const auto& stack = pattern_map.at(stack_m);

        // W_k has one value per part: it may differ from 1 only along the stacking axis, where it has n values. This
        // depends on the matched stack (the Multiply inputs come in either order), so it is checked here rather than in
        // a predicate. W_k with another size there would broadcast the stack instead.
        const auto& weights = pattern_map.at(weights_m);
        const auto& weights_shape = weights.get_shape();
        const auto stack_rank = stack.get_partial_shape().size();
        const auto n = static_cast<size_t>(stack.get_partial_shape()[0].get_length());
        const bool per_part = weights_shape.size() == stack_rank && weights_shape[0] == n;
        if (n == 0 || weights_shape.size() > stack_rank ||
            ov::shape_size(weights_shape) != (per_part ? n : size_t{1})) {
            continue;
        }
        const auto [it, inserted] = stack_index.emplace(stack, stacks.size());
        if (inserted) {
            stacks.emplace_back(stack, std::vector<WeightedSum>{});
        }
        stacks[it->second].second.push_back({pattern_map.at(mul_m).get_node_shared_ptr(), reduce, weights});
    }

    // One MatMul per stack (n parts of D elements, K sums):
    //   W = Concat of the rows W_k [1, n]                    -> [K, n]
    //   MatMul(W, Reshape(stack, [n, D])) -> Split(0)        -> K x [1, D]
    //   Reshape each output to the shape of its sum and replace the ReduceSum with it
    // Rewrite in reverse topological order: a stack can be a sum of an earlier bucket, so rewriting the downstream
    // bucket first ensures the earlier bucket's replace_node rewires its new Reshape / ShapeOf too.
    for (auto it = stacks.rbegin(); it != stacks.rend(); ++it) {
        const auto& [stack, sums] = *it;
        const auto parts = stack.get_partial_shape()[0].get_length();
        ov::pass::NodeRegistry rg;
        // Row W_k [1, n]: one value per part, or a single value broadcast to all parts.
        // TODO: support decompression subgraphs (keep the weights compressed). A decompression subgraph of W_k is
        // folded into a dense constant here, which is fine while W is as small as [K, n], but would cost memory and
        // performance for large MatMuls.
        ov::OutputVector rows;
        for (const auto& sum : sums) {
            ov::Output<ov::Node> row = rg.add(ov::op::util::make_try_fold<v1::Reshape>(
                sum.weights,
                rg.make<v0::Constant>(element::i64, Shape{2}, std::vector<int64_t>{1, -1}),
                false));
            row = rg.add(ov::op::util::make_try_fold<v3::Broadcast>(
                row,
                rg.make<v0::Constant>(element::i64, Shape{2}, std::vector<int64_t>{1, parts})));
            if (const auto folded = ov::util::get_constant_from_source(row)) {
                row = rg.add(folded);
            }
            rows.push_back(row);
        }
        const auto weights =
            rows.size() == 1 ? rows[0] : rg.add(ov::op::util::make_try_fold<v0::Concat>(rows, 0))->output(0);
        const auto flat =
            rg.make<v1::Reshape>(stack,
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
        // A sum has the shape of the stack without its first dimension, [d...], or [1, d...] with keep_dims = true
        const auto stack_shape = rg.add(ov::op::util::make_try_fold<v3::ShapeOf>(stack, element::i64));
        const auto part_shape = rg.add(ov::op::util::make_try_fold<v8::Slice>(
            stack_shape,
            rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{1}),
            rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{std::numeric_limits<int64_t>::max()}),
            rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{1}),
            rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{0})));
        std::shared_ptr<ov::Node> keep_dims_shape;

        ov::NodeVector sources;
        for (size_t k = 0; k < sums.size(); ++k) {
            std::shared_ptr<ov::Node> sum_shape = part_shape;
            if (sums[k].reduce->get_keep_dims()) {
                if (!keep_dims_shape) {
                    keep_dims_shape = rg.add(ov::op::util::make_try_fold<v0::Concat>(
                        ov::OutputVector{rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{1}),
                                         part_shape},
                        0));
                }
                sum_shape = keep_dims_shape;
            }
            const auto result = rg.make<v1::Reshape>(outputs[k], sum_shape, false);
            result->set_friendly_name(sums[k].reduce->get_friendly_name());
            sources.insert(sources.end(), {sums[k].mul, sums[k].reduce});
            ov::replace_node(sums[k].reduce, result);
        }
        ov::copy_runtime_info(sources, rg.get());
    }
    return !stacks.empty();
}

}  // namespace ov::pass