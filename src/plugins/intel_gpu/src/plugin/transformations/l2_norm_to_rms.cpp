// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "l2_norm_to_rms.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/reduction_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v6 = ov::op::v6;
namespace v8 = ov::op::v8;
using ov::pass::pattern::op::Predicate;

// The types the GPU RMS kernels read and write with every implementation.
const ov::element::TypeVector rms_types{ov::element::f16, ov::element::bf16, ov::element::f32};
// 2^-14, the f16 min normal (numeric_limits<ov::float16>::min() returns a subnormal value).
constexpr float f16_min_normal = 0x1p-14F;

std::optional<double> max_finite(const ov::element::Type& type) {
    if (type == ov::element::f16) {
        return static_cast<double>(static_cast<float>(std::numeric_limits<ov::float16>::max()));
    }
    if (type == ov::element::bf16) {
        return static_cast<double>(static_cast<float>(std::numeric_limits<ov::bfloat16>::max()));
    }
    if (type == ov::element::f32) {
        return static_cast<double>(std::numeric_limits<float>::max());
    }
    return std::nullopt;
}

std::optional<double> denorm_min(const ov::element::Type& type) {
    if (type == ov::element::f16) {
        return std::ldexp(1.0, -24);
    }
    if (type == ov::element::bf16) {
        return std::ldexp(1.0, -133);
    }
    if (type == ov::element::f32) {
        return static_cast<double>(std::numeric_limits<float>::denorm_min());
    }
    return std::nullopt;
}

std::optional<double> max_negligible_eps(const ov::element::Type& type) {
    const auto value = denorm_min(type);
    return value ? std::optional<double>(*value / 1024.0) : std::nullopt;
}

std::optional<double> scalar_value(const ov::Output<ov::Node>& out) {
    const ov::Node* node = out.get_node();
    if (ov::is_type<v0::Convert>(node)) {
        node = node->get_input_node_ptr(0);
    }
    const auto* const constant = ov::as_type<const v0::Constant>(node);
    if (!constant || ov::shape_size(constant->get_shape()) != 1) {
        return std::nullopt;
    }
    return constant->cast_vector<double>()[0];
}

// The custom predicates below check constant values against bounds or relate the shapes of an op's inputs; the
// built-in ones (value_matches, shape_matches, ...) compare against fixed literals only.

Predicate reduces_single_axis(int64_t axis) {
    return Predicate(
        [axis](const ov::Output<ov::Node>& out) {
            const auto* const reduce = ov::as_type<const ov::op::util::ReductionBase>(out.get_node());
            if (!reduce) {
                return false;
            }
            const auto rank = reduce->get_input_partial_shape(0).rank();
            if (rank.is_dynamic()) {
                return false;
            }
            const int64_t expected = axis < 0 ? rank.get_length() + axis : axis;
            return expected >= 0 && reduce->get_reduction_axes() == ov::AxisSet{static_cast<size_t>(expected)};
        },
        "reduces_single_axis(" + std::to_string(axis) + ")");
}

bool is_negligible_eps(double eps, const ov::element::Type& type) {
    const auto limit = max_negligible_eps(type);
    return limit && eps >= 0.0 && eps <= *limit;
}

// The type that eps and clip are checked against: the inference precision if given, otherwise the node's type.
ov::element::Type checked_type(const ov::Output<ov::Node>& out, const ov::element::Type& inference_precision) {
    return inference_precision.is_dynamic() ? out.get_element_type() : inference_precision;
}

// value rounded to type, as ConvertPrecision rounds an f32 Constant to f16 (e.g. 1e-8 to 0, 65500 to 65504). Values that
// are not finite or out of the f32 range are returned as is.
double rounded_to(double value, const ov::element::Type& type) {
    if (!std::isfinite(value) || std::abs(value) > static_cast<double>(std::numeric_limits<float>::max())) {
        return value;
    }
    const auto f32 = static_cast<float>(value);
    if (type == ov::element::f16) {
        return static_cast<double>(static_cast<float>(ov::float16(f32)));
    }
    if (type == ov::element::bf16) {
        return static_cast<double>(static_cast<float>(ov::bfloat16(f32)));
    }
    return type == ov::element::f32 ? static_cast<double>(f32) : value;
}

Predicate is_negligible_eps_max(const ov::element::Type& inference_precision) {
    return Predicate(
        [inference_precision](const ov::Output<ov::Node>& out) {
            const auto value = scalar_value(out.get_node()->input_value(1));
            const auto type = checked_type(out, inference_precision);
            return value && is_negligible_eps(rounded_to(*value, type), type);
        },
        "is_negligible_eps_max");
}

Predicate is_no_op_clip(const ov::element::Type& inference_precision) {
    return Predicate(
        [inference_precision](const ov::Output<ov::Node>& out) {
            const auto value = scalar_value(out);
            const auto type = checked_type(out, inference_precision);
            const auto limit = max_finite(type);
            return value && limit && rounded_to(*value, type) >= *limit;
        },
        "is_no_op_clip");
}

Predicate is_eps_clamp(const ov::element::Type& inference_precision) {
    return Predicate(
        [inference_precision](const ov::Output<ov::Node>& out) {
            const auto* const clamp = ov::as_type<const v0::Clamp>(out.get_node());
            const auto type = checked_type(out, inference_precision);
            const auto limit = max_finite(type);
            return clamp != nullptr && limit && is_negligible_eps(clamp->get_min(), type) && clamp->get_max() >= *limit;
        },
        "is_eps_clamp");
}

// Constant whose elements are all equal; with `zero`, all equal to 0. value_matches("0") matches one element only,
// while a per-channel zero bias has C of them. Values outside the finite f32 range (e.g. inf) do not match, the same
// check the LastAxis callback asserts on.
Predicate is_uniform_constant(bool zero) {
    return Predicate(
        [zero](const ov::Output<ov::Node>& out) {
            float value = 0.F;
            const auto constant = ov::as_type_ptr<v0::Constant>(out.get_node_shared_ptr());
            return constant && ov::op::util::get_single_value(constant, value) && (!zero || value == 0.F);
        },
        zero ? "is_all_zero" : "is_uniform_constant");
}

// A static shape that, numpy-broadcast against a rank-`rank` tensor with `channels` channels on axis 1, is either a
// scalar or a vector along axis 1 (e.g. {C, 1, 1} or {1, C, 1, 1} for rank 4).
bool is_per_channel(const ov::PartialShape& pshape, size_t rank, size_t channels) {
    if (pshape.is_dynamic()) {
        return false;
    }
    const auto shape = pshape.to_shape();
    if (shape.size() > rank) {
        return false;
    }
    if (ov::shape_size(shape) == 1) {
        return true;
    }
    if (shape.size() + 1 < rank) {
        return false;
    }
    const size_t offset = rank - shape.size();
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] != (i + offset == 1 ? channels : 1)) {
            return false;
        }
    }
    return true;
}

// Binary eltwise op on a rank-4/5 tensor that applies a scalar or per-channel operand without changing the shape of
// the other operand.
Predicate applies_per_channel() {
    return Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto& shape = out.get_partial_shape();
            if (shape.rank().is_dynamic() || (shape.size() != 4 && shape.size() != 5) || shape[1].is_dynamic()) {
                return false;
            }
            const auto* node = out.get_node();
            const auto channels = static_cast<size_t>(shape[1].get_length());
            for (size_t i = 0; i < 2; ++i) {
                if (node->get_input_partial_shape(i) == shape && is_per_channel(node->get_input_partial_shape(1 - i), shape.size(), channels)) {
                    return true;
                }
            }
            return false;
        },
        "applies_per_channel");
}

// Whether node is already marked to stay in FP32, also only for its own source type (disable_conversion(node, f32, f16)).
bool is_kept_in_fp32(const ov::Node* node) {
    return ov::is_conversion_disabled(node->shared_from_this(), node->get_output_element_type(0), ov::element::f16);
}

Predicate not_kept_in_fp32() {
    return Predicate(
        [](const ov::Output<ov::Node>& out) {
            return !is_kept_in_fp32(out.get_node());
        },
        "not_kept_in_fp32");
}

// The input of a q/k norm: a MatMul output, optionally split, viewed as heads, transposed and with one part selected.
// Every node must satisfy pred.
std::shared_ptr<ov::Node> projection_output(const Predicate& pred) {
    using namespace ov::pass::pattern;
    auto matmul_m = wrap_type<v0::MatMul>(pred);
    auto split_m = optional<v1::VariadicSplit>({matmul_m, any_input(), any_input()}, pred);
    auto view_m = optional<v1::Reshape, v0::Squeeze, v0::Unsqueeze>({split_m, any_input()}, pred);
    auto transpose_m = optional<v1::Transpose>({view_m, any_input()}, pred);
    auto select_m = optional<ov::op::util::GatherBase>({transpose_m, any_input(), any_input()}, pred);
    // A Label binds the matched output of the whole chain, whichever optional node it ends with.
    return std::make_shared<ov::pass::pattern::op::Label>(ov::element::dynamic, ov::PartialShape::dynamic(), nullptr, ov::OutputVector{select_m});
}

// Whether the ops that the decomposed norm's FP32 mark would reach (propagate_through_ops, down to e.g. a MatMul) are
// safe in f16 without it: they only move elements or multiply by a constant with every |c| <= 1 that is 0 or an f16
// normal number, and reach no model output and no node kept in FP32.
bool feeds_only_f16_safe_ops(const ov::Output<ov::Node>& out) {
    const auto is_scale_up_to_one = [](const ov::Node* node, size_t input_index) {
        const auto scale = ov::is_type<v1::Multiply>(node) ? ov::util::get_constant_from_source(node->input_value(1 - input_index)) : nullptr;
        if (!scale) {
            return false;
        }
        const auto values = scale->cast_vector<float>();
        return std::all_of(values.begin(), values.end(), [](float c) {
            const float magnitude = std::abs(c);
            return magnitude <= 1.F && (magnitude == 0.F || magnitude >= f16_min_normal);
        });
    };
    std::vector<ov::Output<ov::Node>> outputs{out};
    std::unordered_set<const ov::Node*> visited;
    while (!outputs.empty()) {
        const auto output = outputs.back();
        outputs.pop_back();
        for (const auto& input : output.get_target_inputs()) {
            auto* const node = input.get_node();
            if (!visited.insert(node).second) {
                continue;
            }
            if (ov::is_type<v0::Result>(node) || is_kept_in_fp32(node)) {
                return false;
            }
            const bool moves_data = ov::is_type_any_of<v0::Squeeze,
                                                       v0::Unsqueeze,
                                                       v1::Reshape,
                                                       ov::op::util::BroadcastBase,
                                                       v1::StridedSlice,
                                                       v8::Slice,
                                                       v1::VariadicSplit,
                                                       v1::Split,
                                                       v0::Concat,
                                                       v0::Tile>(node);
            if (moves_data || is_scale_up_to_one(node, input.get_index())) {
                const auto node_outputs = node->outputs();
                outputs.insert(outputs.end(), node_outputs.begin(), node_outputs.end());
            } else if (ov::is_type_any_of<ov::op::util::BinaryElementwiseArithmetic,
                                          ov::op::util::UnaryElementwiseArithmetic,
                                          v0::MVN,
                                          v6::MVN,
                                          v0::NormalizeL2,
                                          v1::ReduceSum,
                                          v1::ReduceMean>(node)) {
                return false;
            }
        }
    }
    return true;
}

// gamma / sqrt(N), N = the last dimension of gamma, folded in f32 (as L2NormToRMSChannelAxis does), so it is rounded once.
std::shared_ptr<v0::Constant> scale_gamma_f32(const std::shared_ptr<v0::Constant>& gamma) {
    const auto n = static_cast<double>(gamma->get_shape().back());
    const auto gamma_f32 = ov::op::util::make_try_fold<v0::Convert>(gamma, ov::element::f32);
    const auto inv_sqrt = v0::Constant::create(ov::element::f32, {}, {1.0 / std::sqrt(n)});
    return ov::as_type_ptr<v0::Constant>(ov::op::util::make_try_fold<v1::Multiply>(gamma_f32, inv_sqrt));
}

// gamma is known at compile time and fits an f16 RMS: every |gamma_i| <= f16 max / 2 (for eps >= 0, |output_i| <=
// |gamma_i|) and every non-zero gamma_i / sqrt(N) is an f16 normal number, so it keeps its precision. NaN and inf fail.
bool fits_f16_rms(const ov::Output<ov::Node>& gamma) {
    const auto value = ov::util::get_constant_from_source(gamma);
    const auto scaled = value ? scale_gamma_f32(value) : nullptr;
    if (!scaled) {
        return false;
    }
    const auto max_value = static_cast<float>(std::numeric_limits<ov::float16>::max()) / 2;
    const auto gamma_values = value->cast_vector<float>();
    const auto scaled_values = scaled->cast_vector<float>();
    for (size_t i = 0; i < gamma_values.size(); ++i) {
        if (!(std::abs(gamma_values[i]) <= max_value) || (gamma_values[i] != 0.F && !(std::abs(scaled_values[i]) >= f16_min_normal))) {
            return false;
        }
    }
    return true;
}

// The pattern of L2NormToRMSLastAxis with an extra predicate on Power(x, 2); removed lists the fused nodes.
struct LastAxisPattern {
    std::shared_ptr<ov::Node> x;
    std::shared_ptr<ov::Node> eps;
    std::shared_ptr<ov::Node> div;
    std::shared_ptr<ov::Node> gamma;
    std::shared_ptr<ov::Node> mul;
    std::shared_ptr<ov::Node> root;
    std::vector<std::shared_ptr<ov::Node>> removed;
};

// Whether gamma scales the normalized x without broadcasting it to a larger shape. Checked after matching: Multiply is
// commutative, so either of its inputs may be the matched Divide.
bool keeps_x_shape(ov::pass::pattern::Matcher& m, const LastAxisPattern& norm) {
    const auto& pm = m.get_pattern_value_map();
    return pm.at(norm.mul).get_partial_shape() == pm.at(norm.div).get_partial_shape();
}

LastAxisPattern last_axis_pattern(size_t max_work_group_size, const Predicate& power_pred) {
    using namespace ov::pass::pattern;

    // The GPU RMS kernel has bfyx and bfzyx implementations only, so rank <= 5; N goes into the rewritten gamma and eps,
    // so it must be static; and one work group handles a row (the limit RMSFusion applies on GPU, 8 elements per item).
    const auto fits_rms_kernel = Predicate(
        [max_work_group_size](const ov::Output<ov::Node>& out) {
            const auto& shape = out.get_node()->get_input_partial_shape(0);
            if (shape.rank().is_dynamic() || shape.size() == 0 || shape.size() > 5 || shape[shape.size() - 1].is_dynamic()) {
                return false;
            }
            const size_t vec_size = 8;
            return static_cast<size_t>(shape[shape.size() - 1].get_length()) / vec_size <= max_work_group_size;
        },
        "fits_rms_kernel");
    // gamma {..., 1, N}: N elements along the normalized axis. A gamma with N elements along another axis, e.g. {N, 1},
    // broadcasts per row instead.
    const auto is_last_axis_vector = Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto& shape = out.get_shape();
            return ov::shape_size(shape) == shape.back();
        },
        "is_last_axis_vector");
    // A trailing Convert is taken in only if it is the sole consumer of the Multiply, so RMS writes the converted type
    // directly; otherwise the Multiply itself is the root and keeps its type.
    const auto converts_sole_consumer = Predicate(
        [](const ov::Output<ov::Node>& out) {
            return out.get_node()->get_input_source_output(0).get_target_inputs().size() == 1;
        },
        "converts_sole_consumer");
    // Only Converts between rms_types are taken in: a Convert to an integer type truncates, and not every RMS kernel
    // writes f8.
    const auto converts_from_rms_type = Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto type = out.get_node()->get_input_element_type(0);
            return std::find(rms_types.begin(), rms_types.end(), type) != rms_types.end();
        },
        "converts_from_rms_type");
    const auto converts_between_rms_types = type_matches_any(rms_types) && converts_from_rms_type;

    LastAxisPattern norm;
    norm.x = any_input();
    auto x_convert_m = optional<v0::Convert>({norm.x}, converts_between_rms_types);
    const Attributes numpy{{"auto_broadcast", "numpy"}};
    // "N" binds the normalized dimension, so gamma can be matched against it.
    auto power_m = wrap_type<v1::Power>({x_convert_m, wrap_type<v0::Constant>(value_matches("2"))}, shape_matches("..., N") && power_pred, numpy);
    auto sum_m =
        wrap_type<v1::ReduceSum>({power_m, wrap_type<v0::Constant>()}, consumers_count(1) && reduces_single_axis(-1) && fits_rms_kernel, {{"keep_dims", true}});
    norm.eps = wrap_type<v0::Constant>(is_uniform_constant(false));
    auto add_eps_m = wrap_type<v1::Add>({sum_m, norm.eps}, consumers_count(1), numpy);
    auto sqrt_m = wrap_type<v0::Sqrt>({add_eps_m}, consumers_count(1));
    norm.div = wrap_type<v1::Divide>({x_convert_m, sqrt_m}, consumers_count(1), numpy);
    norm.gamma = any_input(has_static_shape() && shape_matches("..., N") && is_last_axis_vector);
    norm.mul = wrap_type<v1::Multiply>({norm.div, norm.gamma}, numpy);
    norm.root = optional<v0::Convert>({norm.mul}, converts_sole_consumer && converts_between_rms_types);
    norm.removed = {x_convert_m, power_m, sum_m, add_eps_m, sqrt_m, norm.div, norm.mul, norm.root};
    return norm;
}

// 1 / sqrt(N) for the norm matched by last_axis_pattern.
std::shared_ptr<v0::Constant> inv_sqrt_n(ov::pass::pattern::Matcher& m, const ov::element::Type& type) {
    const auto n = static_cast<double>(m.get_symbols().at("N").i());
    return v0::Constant::create(type, {}, {1.0 / std::sqrt(n)});
}

// Replaces the norm matched by last_axis_pattern with RMS(x, scaled_gamma, eps / N), scaled_gamma = gamma / sqrt(N):
// x / sqrt(sum + eps) * gamma == x / sqrt(mean + eps / N) * (gamma / sqrt(N)).
std::shared_ptr<ov::Node> fuse_last_axis(ov::pass::pattern::Matcher& m, const LastAxisPattern& norm, const ov::Output<ov::Node>& scaled_gamma) {
    const auto& pm = m.get_pattern_value_map();
    const auto root = m.get_match_root();
    float eps = 0.F;
    OPENVINO_ASSERT(ov::op::util::get_single_value(ov::as_type_ptr<v0::Constant>(pm.at(norm.eps).get_node_shared_ptr()), eps),
                    "L2NormToRMSLastAxis: eps is expected to be a uniform Constant");
    const auto n = static_cast<float>(m.get_symbols().at("N").i());
    auto rms = std::make_shared<ov::op::internal::RMS>(pm.at(norm.x), scaled_gamma, eps / n, root->get_output_element_type(0));

    rms->set_friendly_name(root->get_friendly_name());
    ov::copy_runtime_info(m.get_matched_nodes(), {scaled_gamma.get_node_shared_ptr(), rms});
    ov::replace_node(root, rms);
    return rms;
}

// fuse_last_axis with a compile-time gamma: gamma / sqrt(N) is folded in f32 and converted back to gamma's type.
std::shared_ptr<ov::Node> fuse_last_axis_constant_gamma(ov::pass::pattern::Matcher& m, const LastAxisPattern& norm) {
    const auto gamma = ov::util::get_constant_from_source(m.get_pattern_value_map().at(norm.gamma));
    const auto scaled = gamma ? scale_gamma_f32(gamma) : nullptr;
    OPENVINO_ASSERT(scaled, "L2NormToRMS: gamma is expected to be known at compile time");
    return fuse_last_axis(m, norm, ov::op::util::make_try_fold<v0::Convert>(scaled, gamma->get_element_type()));
}

// rt_info key set by L2NormToRMSLastAxis, read and erased by DisableFP16CompForL2NormRMS.
constexpr const char* fused_l2_norm_key = "fused_l2_norm_f16_candidate";

bool is_projection_output(const ov::Output<ov::Node>& x) {
    ov::pass::pattern::Matcher m(projection_output(not_kept_in_fp32()), "projection_output");
    return m.match(x);
}

}  // namespace

L2NormToRMSLastAxis::L2NormToRMSLastAxis(size_t max_work_group_size, const ov::element::Type& inference_precision) {
    // With f16 inference an f32 -> f16 ConvertPrecision follows. Then another consumer of x^2 would keep Power alive,
    // and no FP32 mark on the RMS could reach it.
    const bool f16_inference = inference_precision == ov::element::f16;
    const auto norm = last_axis_pattern(max_work_group_size, f16_inference ? ov::pass::pattern::consumers_count(1) : Predicate());

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        if (transformation_callback(m.get_match_root()) || !keeps_x_shape(m, norm)) {
            return false;
        }
        const auto& pm = m.get_pattern_value_map();
        if (!f16_inference) {
            // gamma / sqrt(N) in the type ConvertPrecision gives the norm (e.g. f32 for an f16 model with f32 inference),
            // so a small f16 gamma is not rounded to 0 before the conversion.
            auto gamma = pm.at(norm.gamma);
            const auto type = checked_type(gamma, inference_precision);
            if (gamma.get_element_type() != type) {
                gamma = ov::op::util::make_try_fold<v0::Convert>(gamma, type);
            }
            fuse_last_axis(m, norm, ov::op::util::make_try_fold<v1::Multiply>(gamma, inv_sqrt_n(m, type)));
            return true;
        }
        const bool removes_kept_node = std::any_of(norm.removed.begin(), norm.removed.end(), [&pm](const std::shared_ptr<ov::Node>& node) {
            const auto it = pm.find(node);
            return it != pm.end() && is_kept_in_fp32(it->second.get_node());
        });
        // fits_f16_rms is false for a gamma computed at run time, so that RMS stays in FP32.
        const auto& gamma = pm.at(norm.gamma);
        const bool f16_candidate = !removes_kept_node && fits_f16_rms(gamma);
        const auto rms = ov::util::get_constant_from_source(gamma)
                             ? fuse_last_axis_constant_gamma(m, norm)
                             : fuse_last_axis(m, norm, std::make_shared<v1::Multiply>(gamma, inv_sqrt_n(m, gamma.get_element_type())));
        rms->get_rt_info()[fused_l2_norm_key] = f16_candidate;
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(norm.root, "L2NormToRMSLastAxis");
    register_matcher(m, callback);
}

DisableFP16CompForL2NormRMS::DisableFP16CompForL2NormRMS() {
    using namespace ov::pass::pattern;
    const auto is_fused_l2_norm = Predicate(
        [](const ov::Output<ov::Node>& out) {
            return out.get_node()->get_rt_info().count(fused_l2_norm_key) != 0;
        },
        "is_fused_l2_norm");
    auto rms_m = wrap_type<ov::op::internal::RMS>({any_input(), any_input()}, is_fused_l2_norm);

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto rms = ov::as_type_ptr<ov::op::internal::RMS>(m.get_match_root());
        auto& rt_info = rms->get_rt_info();
        const bool f16_candidate = rt_info.at(fused_l2_norm_key).as<bool>();
        rt_info.erase(fused_l2_norm_key);
        if (transformation_callback(rms)) {
            return false;
        }
        const bool runs_in_f16 =
            f16_candidate && rms->get_epsilon() >= 0 && is_projection_output(rms->input_value(0)) && feeds_only_f16_safe_ops(rms->output(0));
        if (!runs_in_f16) {
            ov::disable_conversion(rms, ov::element::f16);
        }
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(rms_m, "DisableFP16CompForL2NormRMS");
    register_matcher(m, callback);
}

L2NormToRMSChannelAxis::L2NormToRMSChannelAxis(const ov::element::Type& inference_precision) {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;

    auto x_m = any_input((rank_equals(4) || rank_equals(5)) && has_static_dim(1) && type_matches_any(rms_types));
    auto reduce_m = wrap_type<v4::ReduceL2>({x_m, wrap_type<v0::Constant>()}, consumers_count(1) && reduces_single_axis(1), {{"keep_dims", true}});
    const Attributes numpy{{"auto_broadcast", "numpy"}};

    auto clamp_m = wrap_type<v0::Clamp>({reduce_m}, consumers_count(1) && is_eps_clamp(inference_precision));
    auto eps_const_m = wrap_type<v0::Constant>();
    auto max_m = wrap_type<v1::Maximum>({reduce_m, optional<v0::Convert>({eps_const_m})}, consumers_count(1) && is_negligible_eps_max(inference_precision), numpy);
    auto clip_m = optional<v0::Convert>({wrap_type<v0::Constant>(is_no_op_clip(inference_precision))}, is_no_op_clip(inference_precision));
    auto min_m = optional<v1::Minimum>({max_m, clip_m}, consumers_count(1), numpy);
    auto floor_m = clamp_m | min_m;

    auto target_m = wrap_type<v0::ShapeOf, v3::ShapeOf>({x_m}) | wrap_type<v0::Constant>();
    auto bcast_m = wrap_type<v3::Broadcast>({floor_m, target_m}) | wrap_type<v1::Broadcast, v3::Broadcast>({floor_m, target_m, any_input()});
    auto norm_m = bcast_m | floor_m;

    // x / norm, or x * norm^-1 as ConvertDivide leaves it.
    auto div_m = wrap_type<v1::Divide>({x_m, norm_m}, numpy);
    auto inv_norm_m = wrap_type<v1::Power>({norm_m, optional<v0::Convert>({wrap_type<v0::Constant>(value_matches("-1"))})}, consumers_count(1), numpy);
    auto mul_inv_m = wrap_type<v1::Multiply>({x_m, inv_norm_m}, numpy);
    auto normalized_m = div_m | mul_inv_m;

    // Trailing affine chain folded into gamma: [* s] [* gamma] [+ 0], scalar or per-channel factors.
    auto scale_m = any_input();
    auto scaled_m = optional<v1::Multiply>({normalized_m, scale_m}, applies_per_channel(), numpy);
    auto gamma_m = any_input();
    auto weighted_m = optional<v1::Multiply>({scaled_m, gamma_m}, applies_per_channel(), numpy);
    auto zero_m = optional<v0::Convert>({wrap_type<v0::Constant>(is_uniform_constant(true))});
    auto root_m = optional<v1::Add>({weighted_m, zero_m}, applies_per_channel(), numpy);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto root = m.get_match_root();
        if (transformation_callback(root)) {
            return false;
        }
        const auto& x = pm.at(x_m);
        if (root->get_output_partial_shape(0) != x.get_partial_shape()) {
            return false;
        }
        // MarkDivWithEps keeps a bare Maximum floor in FP32 in an f32 -> f16 conversion, and the norm then stays
        // decomposed (a larger eps is not negligible in f16), so it is left alone. An f16 Maximum is not converted.
        if (inference_precision == ov::element::f16 && pm.count(max_m) && !pm.count(min_m) && pm.at(max_m).get_element_type() != ov::element::f16) {
            return false;
        }
        // Every matched node but the root must feed the chain only, or it would stay alive next to RMS. Any of the
        // tail ops can be the root, which may have any consumers, so this is checked here rather than in the pattern.
        ov::NodeVector matched;
        for (const auto& label : {reduce_m, clamp_m, max_m, min_m, bcast_m, div_m, inv_norm_m, mul_inv_m, scaled_m, weighted_m, root_m}) {
            if (pm.count(label)) {
                matched.push_back(pm.at(label).get_node_shared_ptr());
                if (matched.back() != root && matched.back()->get_output_target_inputs(0).size() != 1) {
                    return false;
                }
            }
        }
        // With f16 inference, ConvertPrecision would keep the chain in FP32 if a matched node or the direct producer of
        // one of its inputs (x, eps, clip, scale, gamma) is already marked, e.g. so that eps is not rounded to f16. The
        // RMS could not keep such a mark, so the norm is left decomposed.
        if (inference_precision == ov::element::f16) {
            for (const auto& node : matched) {
                if (is_kept_in_fp32(node.get())) {
                    return false;
                }
                for (const auto& input : node->input_values()) {
                    if (is_kept_in_fp32(input.get_node())) {
                        return false;
                    }
                }
            }
        }
        const auto channels = static_cast<size_t>(x.get_partial_shape()[1].get_length());

        double eps = 0.0;
        if (pm.count(clamp_m)) {
            eps = ov::as_type_ptr<v0::Clamp>(pm.at(clamp_m).get_node_shared_ptr())->get_min();
        } else {
            const auto value = scalar_value(pm.at(eps_const_m));
            OPENVINO_ASSERT(value, "L2NormToRMSChannelAxis: eps is expected to be a scalar Constant");
            eps = rounded_to(*value, checked_type(pm.at(max_m), inference_precision));
        }

        // x / max(||x||, eps) * s * gamma == x * rsqrt(max(mean(x^2), eps^2 / C)) * (s * gamma / sqrt(C))
        //                                ~= RMS(x, s * gamma / sqrt(C), eps^2 / C)
        // gamma' is built with OV ops and folded when s and gamma are constant; it is computed in f32 and converted
        // once, so a f16 model does not round every factor separately.
        ov::NodeVector new_nodes;
        auto add_node = [&new_nodes](const std::shared_ptr<ov::Node>& node) {
            new_nodes.push_back(node);
            return node;
        };
        ov::Output<ov::Node> fused_gamma = add_node(v0::Constant::create(ov::element::f32, {}, {1.0 / std::sqrt(static_cast<double>(channels))}));
        for (const auto& label : {scale_m, gamma_m}) {
            if (!pm.count(label)) {
                continue;
            }
            ov::Output<ov::Node> factor = pm.at(label);
            if (const auto constant = ov::util::get_constant_from_source(factor)) {
                factor = constant;  // looks through decompression Converts
            }
            if (factor.get_element_type() != ov::element::f32) {
                factor = add_node(ov::op::util::make_try_fold<v0::Convert>(factor, ov::element::f32));
            }
            fused_gamma = add_node(ov::op::util::make_try_fold<v1::Multiply>(fused_gamma, factor));
        }
        const auto channels_dim = static_cast<int64_t>(channels);
        fused_gamma = add_node(ov::op::util::make_try_fold<v1::Reshape>(fused_gamma, v0::Constant::create(ov::element::i64, {1}, {-1}), false));
        if (fused_gamma.get_partial_shape() != ov::PartialShape{channels_dim}) {  // scalar s * gamma, or neither
            fused_gamma = add_node(ov::op::util::make_try_fold<v3::Broadcast>(fused_gamma, v0::Constant::create(ov::element::i64, {1}, {channels_dim})));
        }
        if (x.get_element_type() != ov::element::f32) {
            fused_gamma = add_node(ov::op::util::make_try_fold<v0::Convert>(fused_gamma, x.get_element_type()));
        }

        auto rms = std::make_shared<ov::op::internal::RMS>(x, fused_gamma, eps * eps / static_cast<double>(channels), root->get_output_element_type(0), 1);
        new_nodes.push_back(rms);

        rms->set_friendly_name(root->get_friendly_name());
        ov::copy_runtime_info(matched, new_nodes);
        ov::replace_node(root, rms);
        return true;
    };

    auto m = std::make_shared<Matcher>(root_m, "L2NormToRMSChannelAxis");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
