// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_l2_norm_rms.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

#include "l2_norm_to_rms.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_gpu {

namespace {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v6 = ov::op::v6;
namespace v8 = ov::op::v8;
using ov::pass::pattern::op::Predicate;

// 2^-14, the f16 min normal (numeric_limits<ov::float16>::min() returns a subnormal value).
constexpr float f16_min_normal = 0x1p-14F;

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

bool is_projection_output(const ov::Output<ov::Node>& x) {
    ov::pass::pattern::Matcher m(projection_output(not_kept_in_fp32()), "projection_output");
    return m.match(x);
}

// The scaled gamma of the RMS (gamma / sqrt(N)) is known at compile time and fits an f16 RMS: every
// |gamma_i| <= f16 max / 2 (for eps >= 0, |output_i| <= |gamma_i|) and every non-zero gamma_i / sqrt(N) is an f16
// normal number, so it keeps its precision. NaN and inf fail.
bool fits_f16_rms(const ov::op::internal::RMS& rms) {
    const auto scaled = ov::util::get_constant_from_source(rms.input_value(1));
    if (!scaled) {
        return false;
    }
    const auto n = static_cast<float>(rms.get_input_partial_shape(0).rbegin()->get_length());
    const auto max_value = static_cast<float>(std::numeric_limits<ov::float16>::max()) / 2;
    const auto values = scaled->cast_vector<float>();
    return std::all_of(values.begin(), values.end(), [&](float value) {
        return std::abs(value) * std::sqrt(n) <= max_value && (value == 0.F || std::abs(value) >= f16_min_normal);
    });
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

}  // namespace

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
        rms->get_rt_info().erase(fused_l2_norm_key);
        if (transformation_callback(rms)) {
            return false;
        }
        const bool runs_in_f16 =
            fits_f16_rms(*rms) && rms->get_epsilon() >= 0 && is_projection_output(rms->input_value(0)) && feeds_only_f16_safe_ops(rms->output(0));
        if (!runs_in_f16) {
            ov::disable_conversion(rms, ov::element::f16);
        }
        // Only rt_info changed, not the graph.
        return false;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(rms_m, "DisableFP16CompForL2NormRMS");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
