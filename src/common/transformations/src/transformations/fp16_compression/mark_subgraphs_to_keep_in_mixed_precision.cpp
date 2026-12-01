// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"

#include <unordered_set>

#include "itt.hpp"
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
 *        ┌─────┴─────┐          │ Maximum*, Minimum*,      │
 *        │ ReduceSum*│          │ Clamp* (optional)        │
 *        └─────┬─────┘          └───────────┬──────────────┘
 *   ┌──────────┴───────────────┐            │
 *   │ chain of Convert*,       │            │
 *   │ Reshape*, Unsqueeze*,    │            │
 *   │ Squeeze* (optional)      │            │
 *   └──────────┬───────────────┘            │
 *              └──────────┬─────────────────┘
 *                    ┌────┴──────────────────────────┐
 *                    │ Divide* | Multiply*(1 / L)    │
 *                    └───────────────────────────────┘
 *
 * The division by a static length L is a Multiply by the Constant 1 / L after ConvertDivideWithConstant (MOC), or by
 * its decompression Convert in an fp16-compressed model: a Multiply is matched when all the values of its Constant are
 * in (0, 1); a sum scaled by another factor (e.g. negated) or by a tensor is not a mean. A sum used as the divisor
 * (e.g. x / x.sum(), as in a softmax) is not matched. The divisor chain goes through Convert, the shape operations and
 * Clamp by their data input, through Maximum and Minimum by their non-Constant inputs, and stops at a ReduceSum or at
 * any other operation (e.g. the Gather of a length read from ShapeOf), which is not marked: the integer shape path
 * keeps its type. The floating-point Constants read by the marked nodes (1 / L, a static divisor, clamp bounds) are
 * marked as well.
 *
 * Only rt_info is updated. The pass is applied after the mark propagation of a model, to the nodes of that model only
 * (MarkSumDivCountTopLevel), so these marks are not propagated: the producers of the pooled tensor (e.g. the residual
 * stream of an encoder) and the consumers of the mean keep fp16, and the other patterns propagate their marks as they
 * would without this pass. Marks on integer nodes change nothing.
 */
class MarkSumDivCount : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkSumDivCount");
    MarkSumDivCount() {
        MATCHER_SCOPE(MarkSumDivCount);

        const auto is_shape_or_convert = [](const shared_ptr<Node>& node) {
            return is_type_any_of<v0::Convert, v1::Reshape, v0::Unsqueeze, v0::Squeeze, v15::Squeeze>(node);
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
            // 1 / L: a Constant, or its decompression Convert in an fp16-compressed model, whose values are all in
            // (0, 1); the Convert is marked with the mean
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
                if (values.empty() || !all_of(values.begin(), values.end(), [](float v) {
                        return v > 0.0f && v < 1.0f;
                    }))
                    return false;
                if (decompression) {
                    marked.push_back(decompression);
                }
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
            // a product summed here (e.g. hidden * mask) is kept in fp32 too: float weights can make it exceed the
            // fp16 range, and its other consumers read the same values (a product of fp16 values is exact in fp32)
            const auto product = sum->get_input_node_shared_ptr(0);
            if (is_type<v1::Multiply>(product)) {
                marked.push_back(product);
            }
            // the divisor chain: a sum of float weights can exceed the fp16 range, and a count above 2048 may not be
            // exact in fp16
            if (is_type<v1::Divide>(root_node)) {
                std::vector<shared_ptr<Node>> to_visit{root_node->get_input_node_shared_ptr(1)};
                std::unordered_set<Node*> visited;
                while (!to_visit.empty()) {
                    const auto node = to_visit.back();
                    to_visit.pop_back();
                    if (!visited.insert(node.get()).second)
                        continue;
                    if (is_type<v1::ReduceSum>(node)) {
                        marked.push_back(node);
                    } else if (is_shape_or_convert(node) || is_type<v0::Clamp>(node)) {
                        marked.push_back(node);
                        to_visit.push_back(node->get_input_node_shared_ptr(0));
                    } else if (is_type_any_of<v1::Maximum, v1::Minimum>(node)) {
                        marked.push_back(node);
                        for (const auto& input : node->input_values()) {
                            if (!is_type<v0::Constant>(input.get_node()))
                                to_visit.push_back(input.get_node_shared_ptr());
                        }
                    }
                }
            }
            // the floating-point Constants read by these nodes (e.g. 1 / L, a static divisor, clamp bounds): they are
            // kept in f32 too, as the mark propagation, which ran before this pass, would have kept them (in f16, 1 / L
            // is subnormal from L = 16385 and a divisor above 65504 is clamped to 65504)
            const auto marked_ops = marked;
            for (const auto& node : marked_ops) {
                for (const auto& input : node->input_values()) {
                    if (is_type<v0::Constant>(input.get_node()) && input.get_element_type().is_real()) {
                        marked.push_back(input.get_node_shared_ptr());
                    }
                }
            }
            for (const auto& node : marked) {
                disable_conversion(node, element::f16);
            }
            // only rt_info is updated
            return false;
        };

        auto m = make_shared<pattern::Matcher>(root, matcher_name);
        register_matcher(m, callback);
    }
};

/**
 * @brief MarkSumDivCountTopLevel applies MarkSumDivCount to the nodes of the model only, not to the bodies of its
 * If/Loop/TensorIterator nodes as a GraphRewrite would. ConvertPrecision runs MarkSugraphsToKeepInMixedPrecision on
 * each body after the parent model: the propagation of that run would spread masked-mean marks set in the body by the
 * parent run, and the body run marks its masked means itself, after its own propagation.
 */
class MarkSumDivCountTopLevel : public ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MarkSumDivCountTopLevel");
    bool run_on_model(const shared_ptr<ov::Model>& m) override {
        RUN_ON_MODEL_SCOPE(MarkSumDivCountTopLevel);
        MarkSumDivCount mark_sum_div_count;
        mark_sum_div_count.set_pass_config(get_pass_config());
        for (const auto& node : m->get_ordered_ops()) {
            if (is_type_any_of<v1::Divide, v1::Multiply>(node)) {
                mark_sum_div_count.apply(node);
            }
        }
        // only rt_info is updated
        return false;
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

    // Mark the masked means after the propagation, so that their marks spread neither to their producers nor to their
    // consumers, and only in this model: the bodies of its subgraph nodes are marked by their own run in
    // ConvertPrecision
    REGISTER_PASS(manager, MarkSumDivCountTopLevel)

    // Mark nodes in ShapeOf subgraphs to keep in FP32
    REGISTER_PASS(manager, MarkPrecisionSensitiveShapeOfSubgraphs)
    manager.run_passes(m);

    erase_temporary_markers_recursively();

    return false;  // no need to revalidate
}

}  // namespace ov::pass
