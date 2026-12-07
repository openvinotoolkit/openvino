// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"

#include <unordered_map>
#include <unordered_set>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/depth_to_space.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shuffle_channels.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/pad_base.hpp"
#include "openvino/op/util/precision_sensitive_attribute.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/common_optimizations/mark_precision_sensitive_shapeof_subgraphs.hpp"
#include "transformations/fp16_compression/mark_floatpoint_range.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

using namespace std;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v8 = ov::op::v8;
namespace v15 = ov::op::v15;

namespace ov::pass {

namespace {

void mark_reduceop_path(const std::shared_ptr<Node>& node) {
    node->get_rt_info().emplace("reduceop_path", true);
}
bool is_reduceop_path(const std::shared_ptr<const Node>& node) {
    return node->get_rt_info().count("reduceop_path");
}

void erase_reduceop_path(const std::shared_ptr<Node>& node) {
    auto& rt_info = node->get_rt_info();
    rt_info.erase("reduceop_path");
}

void mark_fq_path(const std::shared_ptr<Node>& node) {
    node->get_rt_info().emplace("fq_path", true);
}
bool is_fq_path(const std::shared_ptr<const Node>& node) {
    return node->get_rt_info().count("fq_path");
}

void erase_fq_path(const std::shared_ptr<Node>& node) {
    auto& rt_info = node->get_rt_info();
    rt_info.erase("fq_path");
}

// Marking continues to propagate through these ops.
const std::shared_ptr<Node> propagate_through_ops =
    pattern::wrap_type<v0::Squeeze,
                       v0::Unsqueeze,
                       v1::Reshape,
                       op::util::BroadcastBase,
                       op::util::BinaryElementwiseArithmetic,
                       op::util::UnaryElementwiseArithmetic,
                       ov::op::v6::MVN,
                       v0::MVN,
                       v0::NormalizeL2,
                       v0::Sqrt,
                       v1::StridedSlice,
                       v1::ReduceSum,
                       v1::ReduceMean,
                       v8::Slice,
                       v1::VariadicSplit,
                       v1::Split,
                       v0::Concat,
                       v0::Convert,  // through Convert can go only to Constants
                       v0::Constant,
                       v0::Tile>();

}  // namespace

/* After PropagateDownMark we need to go also once up to include side branches of ops with several args:
 * Elementwise, Concat and so. E.g. if one of the argument of Concat was marked
 * during PropagateDownMark we need also mark its other inputs and this is done in this PropagateUpMark pass.
 * Propagation stops when we face ops not listed in propagate_through_ops: e.g. if we face Conv or MatMul.
 */
class PropagateUpMarkToKeepInMixedPrecision : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateUpMarkToKeepInMixedPrecision");
    PropagateUpMarkToKeepInMixedPrecision() {
        MATCHER_SCOPE(PropagateUpMarkToKeepInMixedPrecision);

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& node = m.get_match_root();
            bool has_marked_output = false;
            for (const auto& output : node->outputs()) {
                for (const auto& out_inputs : output.get_target_inputs()) {
                    if (out_inputs.get_element_type().is_real() &&
                        is_conversion_disabled(out_inputs.get_node()->shared_from_this(), element::f16)) {
                        has_marked_output = true;
                    }
                }
            }

            if (!has_marked_output)
                return false;

            auto convert_node = as_type_ptr<v0::Convert>(node);
            if (convert_node) {
                // if during propagating up there is a Convert it must go to Const,
                // otherwise interrupt propagation
                auto const_node = as_type_ptr<v0::Constant>(node->input_value(0).get_node_shared_ptr());
                if (!const_node)
                    return false;
            }

            disable_conversion(node, element::f16);
            return true;
        };

        auto m = make_shared<pattern::Matcher>(propagate_through_ops, matcher_name);
        register_matcher(m, callback);
    }
};

/* Starting from the marked precision sensitive nodes we need to propagate down to include neighboring
 * ops like Slice, ReduceSum, Reshape, Elementwise, et al. to be kept in f32 as well.
 * Propagation stops when ops not listed in propagate_through_ops are faced: e.g. if we face Conv or MatMul.
 */
class PropagateDownMarkToKeepInMixedPrecision : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateDownMarkToKeepInMixedPrecision");
    PropagateDownMarkToKeepInMixedPrecision() {
        MATCHER_SCOPE(PropagateDownMarkToKeepInMixedPrecision);

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& node = m.get_match_root();
            if (!node)
                return false;

            // on convert down propagation should be interrupted
            auto convert_node = as_type_ptr<v0::Convert>(node);
            if (convert_node)
                return false;

            bool is_changed = false;
            for (const auto& in_node : node->input_values()) {
                if (!in_node.get_element_type().is_real())
                    continue;
                if (is_fq_path(in_node.get_node_shared_ptr())) {
                    enable_conversion(node, element::f16);
                    return true;
                }

                if (is_conversion_disabled(in_node.get_node_shared_ptr(), element::f16)) {
                    disable_conversion(node, element::f16);
                    is_changed = true;
                    break;
                }
            }
            return is_changed;
        };
        auto m = make_shared<pattern::Matcher>(propagate_through_ops, matcher_name);
        register_matcher(m, callback);
    }
};

class InitMarkReduceOpPath : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("InitMarkReduceOpPath");
    InitMarkReduceOpPath() {
        MATCHER_SCOPE(InitMarkReduceOpPath);

        auto reduce_ops = pattern::wrap_type<v1::ReduceSum, v1::ReduceMean>();

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& node = m.get_match_root();
            if (!node)
                return false;
            mark_reduceop_path(node);
            return true;
        };
        auto m = make_shared<pattern::Matcher>(reduce_ops, matcher_name);
        register_matcher(m, callback);
    }
};

class PropagateMarkUpReduceOpPath : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateMarkUpReduceOpPath");
    PropagateMarkUpReduceOpPath() {
        MATCHER_SCOPE(PropagateMarkUpReduceOpPath);

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& node = m.get_match_root();
            if (!node)
                return false;

            for (const auto& output : node->outputs()) {
                for (const auto& out_inputs : output.get_target_inputs()) {
                    if (out_inputs.get_element_type().is_real() &&
                        is_reduceop_path(out_inputs.get_node()->shared_from_this())) {
                        mark_reduceop_path(node);
                        return false;
                    }
                }
            }
            return false;
        };
        auto m = make_shared<pattern::Matcher>(propagate_through_ops, matcher_name);
        register_matcher(m, callback);
    }
};

class MarkExp : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkExp");
    // only exponent that go into ReduceOp should be marked as precision sensitive and kept in f32
    MarkExp() {
        MATCHER_SCOPE(MarkExp);
        auto exp_pattern = pattern::wrap_type<v0::Exp>();

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& node = m.get_match_root();
            if (!node)
                return false;

            if (!is_reduceop_path(node))
                return false;

            disable_conversion(node, element::f16);
            return true;
        };
        auto m = make_shared<pattern::Matcher>(exp_pattern, matcher_name);
        register_matcher(m, callback);
    }
};

class MarkRandomUniform : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkRandomUniform");

    MarkRandomUniform() {
        MATCHER_SCOPE(MarkRandomUniform);
        auto random_uniform_pattern = pattern::wrap_type<v8::RandomUniform>();

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& node = m.get_match_root();
            if (!node)
                return false;

            disable_conversion(node, element::f16);
            for (const auto& output : node->outputs()) {
                auto target_inputs = output.get_target_inputs();
                for (const auto& input : target_inputs) {
                    auto consumer_node = input.get_node();
                    for (auto input : consumer_node->inputs()) {
                        mark_as_precision_sensitive(input);
                    }
                }
            }
            return false;
        };
        auto m = make_shared<pattern::Matcher>(random_uniform_pattern, matcher_name);
        register_matcher(m, callback);
    }
};

/* MarkExpInReduceOpPath marks path that goes into ReduceSum and ReduceMean.
 * Values that go from Exp to ReduceSum/ReduceMean are precision
 * sensitive and should be kept in f32 precision for mixed inference.
 */
class MarkExpInReduceOpPath : public BackwardGraphRewrite {
public:
    OPENVINO_RTTI("MarkExpInReduceOpPath", "0", BackwardGraphRewrite);
    MarkExpInReduceOpPath() {
        // marking of ReduceOp path is needed to mark only Exponents that go into ReduceSum/ReduceMean
        ADD_MATCHER_FOR_THIS(InitMarkReduceOpPath);
        ADD_MATCHER_FOR_THIS(PropagateMarkUpReduceOpPath);
        ADD_MATCHER_FOR_THIS(MarkExp);
    }
};

/* MarkDivWithEps martk pattern that matches the patterns input_1/Maximum(input_2, eps); input_1/Add(input_2, eps);
 * and input_1*Pow(Maximum[Add](input_2, eps), -z) and marks subgraph root to be kept in fp32.
 *
 * If both input_1 and input_2 simultaneously happen to be zero to prevent from NaNs and not to loose accuracy,
 * we should calculate such patterns always in fp32 precision even if ov::Model is compressed to fp16.
 */
class MarkDivWithEps : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkDivWithEps");
    MarkDivWithEps() {
        MATCHER_SCOPE(MarkDivWithEps);

        // to detect the following patterns where eps is used to prevent division by zero:
        // input_1 / Maximum(input_2, eps)
        // input_1 / Add(input_2, eps)
        // input_1 / Sqrt(Maximum(input_2, eps))
        // input_1 / Sqrt(Add(input_2, eps))
        // input_1 * Pow(Maximum(input_2, eps), -z)
        // input_1 * Pow(Add(input_2, eps), -z)

        auto input_1 = pattern::any_input();
        auto input_2 = pattern::any_input();

        auto eps_const_pattern = pattern::wrap_type<v0::Constant>();
        auto optional_eps_convert = pattern::optional<v0::Convert>(eps_const_pattern);

        auto max_or_add = pattern::wrap_type<v1::Maximum, v1::Add>(OutputVector{input_2, optional_eps_convert});

        auto optional_sqrt = pattern::optional<v0::Sqrt>(max_or_add);
        // whether is divided directly or after sqrt (e.g. in L2Norm after sqrt, in MVN is divided directly)
        auto divide = std::make_shared<v1::Divide>(input_1, optional_sqrt);

        auto pow_exp = pattern::wrap_type<v0::Constant>();
        auto optional_pow_convert = pattern::optional<v0::Convert>(pow_exp);

        auto pow_pattern = std::make_shared<v1::Power>(max_or_add, optional_pow_convert);
        auto mul_pattern = std::make_shared<v1::Multiply>(input_1, pow_pattern);
        auto div_or_mul_to_negative_pow = std::make_shared<pattern::op::Or>(OutputVector{divide, mul_pattern});

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& pattern_to_output = m.get_pattern_map();
            if (!m.get_match_root())
                return false;

            const auto mul = as_type_ptr<v1::Multiply>(m.get_match_root());
            // if pattern input_1*Pow(Maximum(input_2, eps), z) or input_1*Pow(Add(input_2, eps), z) is matched
            // need to check that power is negative
            if (mul) {
                const auto pow_const = as_type_ptr<v0::Constant>(pattern_to_output.at(pow_exp));
                if (pow_const) {
                    // continue only if exponent is negative (z < 0)
                    if (pow_const->get_element_type() == element::f16) {
                        for (auto val : pow_const->get_vector<float16>())
                            if (val >= 0.0f)
                                return false;
                    } else if (pow_const->get_element_type() == element::f32) {
                        for (auto val : pow_const->get_vector<float>())
                            if (val >= 0.0f)
                                return false;
                    }
                }
            }

            const auto eps_const = as_type_ptr<v0::Constant>(pattern_to_output.at(eps_const_pattern));
            if (!eps_const)
                return false;
            if (eps_const->get_element_type() == element::f32) {
                for (const auto& val : eps_const->get_vector<float>())
                    if (val > static_cast<float>(float16_min_normalized))
                        return false;
            } else if (eps_const->get_element_type() == element::f16) {
                for (const auto& val : eps_const->get_vector<float16>())
                    if (val > float16_min_normalized)
                        return false;
            }
            disable_conversion(m.get_match_root(), element::f16);
            return true;
        };

        auto m = make_shared<pattern::Matcher>(div_or_mul_to_negative_pow, matcher_name);
        register_matcher(m, callback);
    }
};

/**
 * @brief MarkSumDivCount keeps a sum divided by a tensor, or by a static length, in fp32.
 *
 * Mean pooling without eps, as in HF ModernBERT and wav2vec2 heads, or a hand-written x.sum(1) / x.shape[1]. The sum
 * grows with the length of the reduced axes and can exceed the fp16 range although the mean does not; a count above
 * 2048 may not be exact in fp16. Any divisor is accepted: the overflow is in the sum, whatever it is divided by. The
 * eps-clamped form (sentence-transformers) is also handled by MarkDivWithEps.
 *
 * Pattern (nodes marked with * are kept in fp32):
 *
 *        X        Weights                Divisor
 *        │           │                      │
 *     ┌──┴───────────┴──┐       ┌───────────┴──────────────┐
 *     │ Multiply*       │       │ chain of ReduceSum*,     │
 *     │ (optional)      │       │ Convert*, Reshape*,      │
 *     └────────┬────────┘       │ Unsqueeze*, Squeeze*,    │
 *   ┌──────────┴───────────┐    │ Transpose*, Maximum*,    │
 *   │ chain of Convert*,   │    │ Minimum*, Clamp*         │
 *   │ Reshape*, Unsqueeze*,│    │ (optional)               │
 *   │ Squeeze*, Transpose* │    └───────────┬──────────────┘
 *   │ (optional)           │                │
 *   └──────────┬───────────┘                │
 *        ┌─────┴─────┐                      │
 *        │ ReduceSum*│                      │
 *        └─────┬─────┘                      │
 *   ┌──────────┴───────────┐                │
 *   │ chain of Convert*,   │                │
 *   │ Reshape*, Unsqueeze*,│                │
 *   │ Squeeze*, Transpose* │                │
 *   │ (optional)           │                │
 *   └──────────┬───────────┘                │
 *              └──────────┬─────────────────┘
 *                    ┌────┴──────────────────────────┐
 *                    │ Divide* | Multiply*(1 / L)    │
 *                    └───────────────────────────────┘
 *
 * The division by a static length L is a Multiply by the Constant 1 / L after ConvertDivideWithConstant (MOC), or by
 * its decompression Convert in an fp16-compressed model: a Multiply is matched when all the values of its Constant are
 * in (0, 1] and at least one is below 1 (the inverses of lengths or counts of at least 1, e.g. [1 / 4096, 1] for
 * per-row lengths 4096 and 1 folded into a Constant); a sum scaled by another factor (e.g. negated, or 1 everywhere)
 * or by a tensor is not a mean. A sum used as the divisor (e.g. x / x.sum(), as in a softmax) is not matched. The
 * Convert and shape operations between the product and its sum are kept with them when the product is a Multiply.
 * The divisor chain goes through Convert, the shape operations and Clamp by their data input, through Maximum and
 * Minimum by their non-Constant inputs, and stops at a ReduceSum or at any other operation (e.g. the Gather of a length
 * read from ShapeOf), which is not marked: the integer shape path keeps its type.
 *
 * The weight W read by both the product and a divisor sum through copies (Convert, shape operations, Broadcast, Tile;
 * e.g. w in sum(x * w) / sum(w), or the a * b of Transpose(a * b)) is kept as well, with these copies, when the mark
 * propagation goes through it (not a Parameter or a MatMul) and no other pattern keeps it, and so are the operations
 * computing W up to the first one that also feeds unmarked nodes, which is kept too (they read it through a Convert:
 * the same fp16 values for +, -, *, / and sqrt of fp16 inputs and for copies, the fp16 rounding of an fp32 result
 * otherwise): in fp16 a computed weight can overflow
 * (w = a * b) or round (integer positions above 2048 are not exact in fp16) before both sums. The paths are compared by
 * output, so two outputs of one Split are not a shared weight. In a mean the pooled tensor X does not reach the
 * divisor.
 *
 * The floating-point Constants read by the marked nodes (1 / L, a static divisor, clamp bounds, constant weights), and
 * their decompression Convert, are kept by MarkSumDivCountTopLevel, which applies this pass after the mark propagation
 * of a model, to the nodes of that model only. These marks are not spread by the generic propagation: the producers of
 * the pooled tensor (e.g. the residual stream of an encoder) and the consumers of the mean keep fp16, and the other
 * patterns propagate their marks as they would without this pass. Marks on integer nodes change nothing.
 */
class MarkSumDivCount : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkSumDivCount");
    MarkSumDivCount() {
        MATCHER_SCOPE(MarkSumDivCount);

        // operations that only move or convert the values of their data input (port 0)
        const auto is_shape_or_convert = [](const shared_ptr<Node>& node) {
            return is_type_any_of<v0::Convert, v1::Reshape, v0::Unsqueeze, v0::Squeeze, v15::Squeeze, v1::Transpose>(
                node);
        };
        // the same, plus Broadcast and Tile, which repeat the values (e.g. torch expand)
        const auto is_copy = [is_shape_or_convert](const shared_ptr<Node>& node) {
            return is_shape_or_convert(node) || is_type_any_of<op::util::BroadcastBase, v0::Tile>(node);
        };
        auto root = pattern::wrap_type<v1::Divide, v1::Multiply>();

        matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
            const auto root_node = m.get_match_root();
            if (transformation_callback(root_node))
                return false;
            // the sum, reached from an input of the root through Convert and shape operations
            NodeVector marked{root_node};
            const auto find_sum = [&](size_t port) -> shared_ptr<Node> {
                auto node = root_node->get_input_node_shared_ptr(port);
                while (is_shape_or_convert(node)) {
                    marked.push_back(node);
                    node = node->get_input_node_shared_ptr(0);
                }
                return is_type<v1::ReduceSum>(node) ? node : nullptr;
            };
            // 1 / L: a Constant, or its decompression Convert in an fp16-compressed model, whose values are the
            // inverses of lengths or counts of at least 1, all in (0, 1], at least one below 1 (a factor of 1
            // everywhere keeps the sum, and a negative one negates it)
            const auto is_inverse_length = [&](size_t port) {
                auto node = root_node->get_input_node_shared_ptr(port);
                const auto decompression = as_type_ptr<v0::Convert>(node);
                if (decompression) {
                    node = decompression->get_input_node_shared_ptr(0);
                }
                const auto constant = as_type_ptr<v0::Constant>(node);
                if (!constant || !constant->get_element_type().is_real())
                    return false;
                const auto values = constant->cast_vector<float>();
                if (!all_of(values.begin(),
                            values.end(),
                            [](float v) {
                                return v > 0.0f && v <= 1.0f;
                            }) ||
                    none_of(values.begin(), values.end(), [](float v) {
                        return v < 1.0f;
                    }))
                    return false;
                return true;
            };
            // Divide(sum, divisor), or Multiply(sum, 1 / L) in either order; the Constant is read only once a sum is
            // found
            shared_ptr<Node> sum;
            if (is_type<v1::Divide>(root_node)) {
                sum = find_sum(0);
            } else {
                for (size_t port : {0, 1}) {
                    marked.resize(1);
                    sum = find_sum(port);
                    if (sum && is_inverse_length(1 - port))
                        break;
                    sum = nullptr;
                }
            }
            if (!sum)
                return false;
            marked.push_back(sum);
            // a product summed here (e.g. hidden * mask), possibly through shape operations, is kept in fp32 too: float
            // weights can make it exceed the fp16 range, and its other consumers read the same values (a product of
            // fp16 values is exact in fp32)
            NodeVector product_chain;
            auto product = sum->get_input_node_shared_ptr(0);
            while (is_shape_or_convert(product)) {
                product_chain.push_back(product);
                product = product->get_input_node_shared_ptr(0);
            }
            if (is_type<v1::Multiply>(product)) {
                marked.insert(marked.end(), product_chain.begin(), product_chain.end());
                marked.push_back(product);
            } else {
                product = nullptr;
            }
            // the divisor chain: a sum of float weights can exceed the fp16 range, and a count above 2048 may not be
            // exact in fp16; Constants and their decompression Convert are left to MarkSumDivCountTopLevel
            NodeVector divisor_sums;
            if (is_type<v1::Divide>(root_node)) {
                std::vector<shared_ptr<Node>> to_visit{root_node->get_input_node_shared_ptr(1)};
                std::unordered_set<Node*> visited;
                while (!to_visit.empty()) {
                    const auto node = to_visit.back();
                    to_visit.pop_back();
                    if (!visited.insert(node.get()).second || is_constant_source(node))
                        continue;
                    if (is_type<v1::ReduceSum>(node)) {
                        marked.push_back(node);
                        divisor_sums.push_back(node);
                    } else if (is_shape_or_convert(node) || is_type<v0::Clamp>(node)) {
                        marked.push_back(node);
                        to_visit.push_back(node->get_input_node_shared_ptr(0));
                    } else if (is_type_any_of<v1::Maximum, v1::Minimum>(node)) {
                        marked.push_back(node);
                        for (const auto& input : node->input_values()) {
                            to_visit.push_back(input.get_node_shared_ptr());
                        }
                    }
                }
            }
            for (const auto& node : marked) {
                disable_conversion(node, element::f16);
            }
            // the weights read by both the summed product and a divisor sum (e.g. w in sum(x * w) / sum(w)): in fp16, a
            // computed weight can already overflow (w = a * b) or round (integer positions above 2048) before both sums
            if (product) {
                mark_weight_paths(product, divisor_sums, is_copy, marked, m_weights);
            }
            // the floating-point Constants read by these nodes (e.g. 1 / L, a static divisor, clamp bounds, constant
            // weights), with their decompression Convert in an fp16-compressed model: they are kept in f32 too, as the
            // mark propagation, which ran before this pass, would have kept them (in f16, 1 / L is subnormal from
            // L = 16385 and a divisor above 65504 is clamped to 65504); MarkSumDivCountTopLevel decides once per
            // Constant, after all the means
            collect_constant_inputs(marked, m_constant_inputs);
            // only rt_info is updated here
            return false;
        };

        auto m = make_shared<pattern::Matcher>(root, matcher_name);
        register_matcher(m, callback);
    }

    /// The inputs of the marked nodes that read a floating-point Constant or its decompression Convert.
    std::vector<Input<Node>> m_constant_inputs;
    /// The weights W kept in fp32, from which MarkSumDivCountTopLevel keeps the operations computing them.
    NodeVector m_weights;

    /// A floating-point Constant, or a Convert to a floating-point type of a Constant (e.g. its decompression Convert).
    static bool is_constant_source(const shared_ptr<Node>& node) {
        if (!node->get_output_element_type(0).is_real())
            return false;
        if (is_type<v0::Convert>(node))
            return is_type<v0::Constant>(node->get_input_node_ptr(0));
        return is_type<v0::Constant>(node);
    }

    static void collect_constant_inputs(const NodeVector& nodes, std::vector<Input<Node>>& constant_inputs) {
        for (const auto& node : nodes) {
            for (const auto& input : node->inputs()) {
                if (is_constant_source(input.get_source_output().get_node_shared_ptr())) {
                    constant_inputs.push_back(input);
                }
            }
        }
    }

    // Keeps the operations computing the weights in fp32: the operations the mark propagation goes through that feed a
    // weight or a kept operation that feeds kept nodes only. An operation that also feeds unmarked nodes is kept, but
    // not the operations computing it, so the marks do not spread to the rest of the network; its unmarked consumers
    // read it through a Convert. On fp16 inputs this gives the fp16 values for +, -, *, /, sqrt (a result rounded to
    // fp32 then to fp16 is its fp16 rounding, as 24 >= 2 * 11 + 2 bits) and for copies, Concat, Split, Slice,
    // Maximum, Minimum; otherwise the fp16 rounding of an fp32 result (e.g. a ReduceSum accumulated in fp32). One
    // pass in reverse topological order, once all the means are marked: every consumer of a node is decided before
    // it. Returns the nodes marked.
    static NodeVector mark_above_weights(const NodeVector& ordered_ops, const NodeVector& weights) {
        NodeVector marked;
        // the nodes whose producers are considered: the weights, and the kept nodes that feed kept nodes only
        std::unordered_set<Node*> expanded;
        for (const auto& weight : weights) {
            expanded.insert(weight.get());
        }
        for (auto it = ordered_ops.rbegin(); it != ordered_ops.rend(); ++it) {
            const auto& node = *it;
            if (expanded.count(node.get()) || !can_keep_with_weights(node))
                continue;
            bool feeds_expanded = false;
            bool feeds_kept_only = true;
            for (const auto& output : node->outputs()) {
                for (const auto& consumer : output.get_target_inputs()) {
                    if (!consumer.get_element_type().is_real())
                        continue;
                    feeds_expanded = feeds_expanded || expanded.count(consumer.get_node());
                    feeds_kept_only = feeds_kept_only &&
                                      is_conversion_disabled(consumer.get_node()->shared_from_this(), element::f16);
                }
            }
            // a node kept by another pattern is left as is
            if (!feeds_expanded || is_conversion_disabled(node, element::f16))
                continue;
            disable_conversion(node, element::f16);
            marked.push_back(node);
            if (feeds_kept_only) {
                expanded.insert(node.get());
            }
        }
        return marked;
    }

private:
    // Marks the copies from the summed product and from a divisor sum to the weight W they both read, and W itself
    // when the mark propagation goes through it (not a MatMul or a Parameter) and no other pattern keeps it;
    // such W are added to weights. W is the producer at the end of the copies the two paths share (e.g. a * b in
    // Transpose(a * b)); the paths are compared by output (node and port): two outputs of a Split are two tensors. In
    // a mean the pooled tensor does not reach a divisor sum.
    template <typename IsCopy>
    static void mark_weight_paths(const shared_ptr<Node>& product,
                                  const NodeVector& divisor_sums,
                                  const IsCopy& is_copy,
                                  NodeVector& marked,
                                  NodeVector& weights) {
        // the outputs reached from an input through copies, the input itself first
        const auto copies_from = [&](const Output<Node>& start) {
            std::vector<Output<Node>> path{start};
            while (is_copy(path.back().get_node_shared_ptr())) {
                path.push_back(path.back().get_node()->input_value(0));
            }
            return path;
        };
        // Constants are left to MarkSumDivCountTopLevel, which decides once per Constant; a mark on an integer node
        // changes nothing
        const auto mark = [&](const shared_ptr<Node>& node) {
            if (!is_constant_source(node) && node->get_output_element_type(0).is_real() &&
                !is_conversion_disabled(node, element::f16)) {
                disable_conversion(node, element::f16);
                marked.push_back(node);
            }
        };
        for (const auto& sum : divisor_sums) {
            const auto divisor_path = copies_from(sum->input_value(0));
            for (const auto& factor : product->input_values()) {
                const auto product_path = copies_from(factor);
                // the copies follow their data input, so the paths share an output exactly when they end at the same
                if (product_path.back() != divisor_path.back())
                    continue;
                for (const auto& path : {product_path, divisor_path}) {
                    for (size_t i = 0; i + 1 < path.size(); ++i) {
                        mark(path[i].get_node_shared_ptr());
                    }
                }
                const auto weight = product_path.back().get_node_shared_ptr();
                // a weight kept by another pattern is left as is
                if (can_keep_with_weights(weight) && !is_conversion_disabled(weight, element::f16)) {
                    mark(weight);
                    weights.push_back(weight);
                }
            }
        }
    }

    // the operations the mark propagation goes through (propagate_through_ops), Constants and Converts aside (a
    // Convert only goes to a Constant there, and MarkSumDivCountTopLevel keeps the Constants)
    static bool can_keep_with_weights(const shared_ptr<Node>& node) {
        if (is_type_any_of<v0::Constant, v0::Convert>(node))
            return false;
        const auto& types = as_type_ptr<pattern::op::WrapType>(propagate_through_ops)->get_wrapped_types();
        return any_of(types.begin(), types.end(), [&](const NodeTypeInfo& type) {
            return node->get_type_info().is_castable(type);
        });
    }
};

/**
 * @brief MarkSumDivCountTopLevel applies MarkSumDivCount to the nodes of the model only, not to the bodies of its
 * If/Loop/TensorIterator nodes as a GraphRewrite would. ConvertPrecision runs MarkSugraphsToKeepInMixedPrecision on
 * each body after the parent model: the propagation of that run would spread masked-mean marks set in the body by the
 * parent run, and the body run marks its masked means itself, after its own propagation.
 *
 * Then it keeps in fp32 the operations computing the weights of the means (mark_above_weights, once all the means
 * are marked) and the floating-point Constants all these nodes read. A Constant read by unmarked nodes too is cloned
 * for the means: ConvertPrecision clamps a Constant it compresses to the fp16 range, while the runtime Convert that
 * AlignMixedFP32FP16Types would put on the unmarked edges of a kept Constant does not (e.g. 1e5 becomes inf, and
 * 0 * 1e5 NaN). The clone shares the data of the Constant.
 */
class MarkSumDivCountTopLevel : public ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MarkSumDivCountTopLevel");
    bool run_on_model(const shared_ptr<ov::Model>& m) override {
        RUN_ON_MODEL_SCOPE(MarkSumDivCountTopLevel);
        MarkSumDivCount mark_sum_div_count;
        mark_sum_div_count.set_pass_config(get_pass_config());
        const auto ordered_ops = m->get_ordered_ops();
        for (const auto& node : ordered_ops) {
            if (is_type_any_of<v1::Divide, v1::Multiply>(node)) {
                mark_sum_div_count.apply(node);
            }
        }
        // the operations computing the weights, once all the means are marked
        MarkSumDivCount::collect_constant_inputs(
            MarkSumDivCount::mark_above_weights(ordered_ops, mark_sum_div_count.m_weights),
            mark_sum_div_count.m_constant_inputs);
        // the inputs of the means for each Constant or decompression Convert, in matching order (an input listed
        // twice is rewired twice to the same copy)
        NodeVector sources;
        std::unordered_map<Node*, std::vector<Input<Node>>> mean_inputs;
        for (const auto& input : mark_sum_div_count.m_constant_inputs) {
            const auto source = input.get_source_output().get_node_shared_ptr();
            auto& inputs = mean_inputs[source.get()];
            if (inputs.empty())
                sources.push_back(source);
            inputs.push_back(input);
        }
        bool cloned = false;
        for (const auto& source : sources) {
            cloned = keep_for_means(source, mean_inputs[source.get()]) || cloned;
        }
        return cloned;
    }

private:
    // A source already kept in fp32 is left as is. Otherwise keeps the Constant or decompression Convert read by the
    // inputs of the means in fp32, or a copy of it if unmarked nodes read it too, and the Constant of a decompression
    // Convert the same way. Returns true if a copy was made.
    static bool keep_for_means(const shared_ptr<Node>& source, const std::vector<Input<Node>>& inputs) {
        if (is_conversion_disabled(source, element::f16))
            return false;
        bool read_by_unmarked = false;
        for (const auto& consumer : source->output(0).get_target_inputs()) {
            read_by_unmarked =
                read_by_unmarked || !is_conversion_disabled(consumer.get_node()->shared_from_this(), element::f16);
        }
        auto kept = source;
        if (read_by_unmarked) {
            kept = source->clone_with_new_inputs(source->input_values());
            kept->set_friendly_name(source->get_friendly_name() + "/fp32");
            copy_runtime_info(source, kept);
            copy_weightless_cache_attr(source, kept);
            for (auto input : inputs) {
                input.replace_source_output(kept);
            }
        }
        disable_conversion(kept, element::f16);
        if (is_type<v0::Convert>(kept)) {
            const bool constant_copied = keep_for_means(kept->get_input_node_shared_ptr(0), {kept->input(0)});
            return read_by_unmarked || constant_copied;
        }
        return read_by_unmarked;
    }
};

class PropagateDownDisableSensitivityForQuantized : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateDownDisableSensitivityForQuantized");
    PropagateDownDisableSensitivityForQuantized() {
        MATCHER_SCOPE(PropagateDownDisableSensitivityForQuantized);

        // through this nodes
        const std::shared_ptr<Node> quantization_propagating_nodes = pattern::wrap_type<v0::Squeeze,
                                                                                        v0::Unsqueeze,
                                                                                        v0::FakeQuantize,
                                                                                        v1::Reshape,
                                                                                        op::util::BroadcastBase,
                                                                                        v0::DepthToSpace,
                                                                                        v0::Interpolate,
                                                                                        ov::op::v4::Interpolate,
                                                                                        ov::op::v11::Interpolate,
                                                                                        v1::MaxPool,
                                                                                        v8::MaxPool,
                                                                                        op::util::PadBase,
                                                                                        v1::ReduceMax,
                                                                                        v1::ReduceMin,
                                                                                        v0::Relu,
                                                                                        v1::Transpose,
                                                                                        v0::ShuffleChannels,
                                                                                        v1::StridedSlice,
                                                                                        v8::Slice,
                                                                                        v1::VariadicSplit,
                                                                                        v1::Split,
                                                                                        v0::Concat,
                                                                                        v0::Tile>();

        matcher_pass_callback callback = [=](pattern::Matcher& m) {
            const auto& node = m.get_match_root();
            if (!node)
                return false;

            auto is_quantize = as_type_ptr<v0::FakeQuantize>(node);
            if (is_quantize) {
                mark_fq_path(node);
                return true;
            }

            bool is_changed = false;

            for (const auto& in_node_output : node->input_values()) {
                auto input_node = in_node_output.get_node_shared_ptr();
                auto is_quantize = as_type_ptr<v0::FakeQuantize>(input_node);
                if (is_quantize || is_fq_path(input_node)) {
                    mark_fq_path(node);
                    enable_conversion(node, element::f16);
                    is_changed = true;
                }
            }

            return is_changed;
        };
        auto m = make_shared<pattern::Matcher>(quantization_propagating_nodes, matcher_name);
        register_matcher(m, callback);
    }
};

bool MarkSugraphsToKeepInMixedPrecision::run_on_model(const shared_ptr<ov::Model>& m) {
    RUN_ON_MODEL_SCOPE(MarkSugraphsToKeepInMixedPrecision);
    // The parent's matchers also mark the bodies, so the temporary markers are erased in every body, parent first
    auto erase_temporary_markers_recursively = [&]() {
        for (auto& node : m->get_ops()) {
            erase_reduceop_path(node);
            erase_fq_path(node);
            erase_range_path(node);
        }
        for (const auto& node : m->get_ordered_ops()) {
            op::util::process_subgraph(*this, node);
        }
    };

    // Nothing to mark without f32: ConvertPrecision(f32 -> f16) doesn't change such a model
    if (!op::util::has_element_type(m, element::f32)) {
        erase_temporary_markers_recursively();
        return false;
    }

    Manager manager(get_pass_config(), "MarkSugraphsToKeepInMixedPrecision");
    manager.set_per_pass_validation(false);
    // Mark root of Division with eps pattern to keep in FP32
    REGISTER_PASS(manager, MarkFloatingPointRange)
    REGISTER_PASS(manager, MarkDivWithEps)
    REGISTER_PASS(manager, MarkExpInReduceOpPath)
    REGISTER_PASS(manager, MarkRandomUniform)
    REGISTER_PASS(manager, PropagateDownDisableSensitivityForQuantized)

    // both Up and Down propagations are needed.
    // Why both of them are needed is explained in comments in passes declarations.
    REGISTER_PASS(manager, PropagateDownMarkToKeepInMixedPrecision)

    auto propagate_up = manager.register_pass<BackwardGraphRewrite>();
    ADD_MATCHER(propagate_up, PropagateUpMarkToKeepInMixedPrecision)

    // Mark the masked means after the propagation, so that their marks spread neither to the producers of the pooled
    // tensor nor to the consumers of the mean, and only in this model: the bodies of its subgraph nodes are marked by
    // their own run in ConvertPrecision
    REGISTER_PASS(manager, MarkSumDivCountTopLevel)

    // Mark nodes in ShapeOf subgraphs to keep in FP32
    REGISTER_PASS(manager, MarkPrecisionSensitiveShapeOfSubgraphs)
    manager.run_passes(m);

    erase_temporary_markers_recursively();

    return false;  // no need to revalidate
}

}  // namespace ov::pass
