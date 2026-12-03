// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fallback_unsupported_lp_conv.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "conv_mul_add_fq_block.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "ov_ops/type_relaxed.hpp"

using namespace ov::pass;

namespace {
std::pair<ov::Output<ov::Node>, std::shared_ptr<ov::Node>> ensure_precision(
    const ov::Output<ov::Node>& input,
    const ov::element::Type& precision,
    const std::string& convert_name,
    const std::shared_ptr<ov::Node>& rt_source) {
    if (input.get_element_type() == precision) {
        return {input, nullptr};
    }

    auto convert = std::make_shared<ov::op::v0::Convert>(input, precision);
    convert->set_friendly_name(convert_name);
    ov::copy_runtime_info(rt_source, convert);
    return {convert->output(0), convert};
}

}  // namespace

ov::intel_cpu::FallbackUnsupportedLPConv::FallbackUnsupportedLPConv(ov::element::Type fallback_precision,
                                                                    bool keep_i8_with_activation) {
    auto conv_mul_add_fq = std::make_shared<ov::intel_cpu::ConvMulAddFQBlock>(false);

    ov::matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto conv_out = conv_mul_add_fq->get_anchor("gemm", pattern_map);
        const auto mul_out = conv_mul_add_fq->get_anchor("multiply", pattern_map);
        const auto add_out = conv_mul_add_fq->get_anchor("add", pattern_map);
        const auto fq_out = conv_mul_add_fq->get_anchor("fake_quantize", pattern_map);
        if (!conv_out || !mul_out || !add_out || !fq_out) {
            return false;
        }

        const auto conv = ov::as_type_ptr<ov::op::v1::Convolution>(conv_out->get_node_shared_ptr());
        const auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(mul_out->get_node_shared_ptr());
        const auto add = ov::as_type_ptr<ov::op::v1::Add>(add_out->get_node_shared_ptr());
        const auto fake_quantize = ov::as_type_ptr<ov::op::v0::FakeQuantize>(fq_out->get_node_shared_ptr());
        if (!conv || !mul || !add || !fake_quantize) {
            return false;
        }

        const auto u8_subtract_out = conv_mul_add_fq->get_anchor("u8_subtract", pattern_map);
        const auto i8_subtract_out = conv_mul_add_fq->get_anchor("i8_subtract", pattern_map);
        const bool has_subtract = u8_subtract_out.has_value() || i8_subtract_out.has_value();

        if (has_subtract) {
            const auto u8_zero_point_out = conv_mul_add_fq->get_anchor("u8_zero_point", pattern_map);
            const auto i8_zero_point_out = conv_mul_add_fq->get_anchor("i8_zero_point", pattern_map);
            const auto zero_point_out = u8_zero_point_out ? u8_zero_point_out : i8_zero_point_out;
            if (const auto zp_constant = ov::as_type_ptr<ov::op::v0::Constant>(zero_point_out->get_node_shared_ptr())) {
                const auto zp = zp_constant->cast_vector<float>();
                OPENVINO_ASSERT(!zp.empty(), "zero point constant is unexpectedly empty in convolution fallback");
                const auto activation_out = conv_mul_add_fq->get_anchor("activation", pattern_map);
                const bool uniform = is_uniform_zero_point(zp_constant);
                const bool is_4d = conv->get_input_partial_shape(0).rank() == 4;
                const auto fq_type = fake_quantize->get_output_element_type(0);
                // keep int8 (defer to FuseConvolutionAndZeroPoints) only in the cases it fuses: a uniform zero point
                // of the activation type, the same tail type and a 4D conv (ACL limit). Others use the fallback.
                // u8: no activation before the tail
                // TODO: relax the tail check when u8-src f32-output LP conv is supported (see graph_optimizer.cpp)
                if (u8_subtract_out && zp_constant->get_element_type() == element::u8 && !activation_out && uniform &&
                    fq_type == element::u8 && is_4d) {
                    return false;
                }
                // i8: the same as u8. An activation before the tail is allowed only with keep_i8_with_activation,
                // because the i8-src f32-output LP conv is supported, but it is not faster than FP16 on every CPU.
                if (i8_subtract_out && zp_constant->get_element_type() == element::i8 &&
                    (!activation_out || keep_i8_with_activation) && uniform && fq_type == element::i8 && is_4d) {
                    return false;
                }
            }
        } else if (fake_quantize->get_output_element_type(0) == conv->get_input_element_type(0)) {
            return false;
        }

        constexpr size_t scales_port = 1;
        const auto rank_value = conv->get_input_shape(1).size();
        const std::string convert_suffix = fallback_precision == ov::element::f16 ? "ToFP16" : "ToFP32";
        auto [activation, activation_convert] =
            ensure_precision(conv->input_value(0),
                             fallback_precision,
                             conv->get_friendly_name() + "/Activation" + convert_suffix,
                             conv);
        auto [weights, weights_convert] = ensure_precision(conv->input_value(1),
                                                           fallback_precision,
                                                           conv->get_friendly_name() + "/Weights" + convert_suffix,
                                                           conv);
        auto [scales, scales_convert] = ensure_precision(mul->input_value(scales_port),
                                                         fallback_precision,
                                                         mul->get_friendly_name() + "/Scales" + convert_suffix,
                                                         mul);

        std::vector<int64_t> reshape_pattern(static_cast<size_t>(rank_value), 1);
        reshape_pattern[0] = -1;
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i64, {reshape_pattern.size()}, reshape_pattern);
        auto scales_reshape = std::make_shared<ov::op::v1::Reshape>(scales, reshape_const, true);
        scales_reshape->set_friendly_name(mul->get_friendly_name() + "/ScalesToWeightsShape");

        auto scales_to_weights = std::make_shared<ov::op::v1::Multiply>(weights, scales_reshape);
        scales_to_weights->set_friendly_name(mul->get_friendly_name() + "/WeightsScaled");
        auto conv_scaled = conv->clone_with_new_inputs({activation, scales_to_weights->output(0)});
        ov::NodeVector rt_info_sources{conv, mul};
        if (activation_convert) {
            rt_info_sources.push_back(activation_convert);
        }
        if (weights_convert) {
            rt_info_sources.push_back(weights_convert);
        }
        if (scales_convert) {
            rt_info_sources.push_back(scales_convert);
        }
        ov::copy_runtime_info(rt_info_sources, {reshape_const, scales_reshape, scales_to_weights, conv_scaled});

        ov::replace_node(mul, conv_scaled);

        // Keep the convolution output in the fallback precision when it matches the Add.
        if (add->get_output_element_type(0) == fallback_precision) {
            if (auto type_relaxed = std::dynamic_pointer_cast<ov::op::TypeRelaxedBase>(conv_scaled)) {
                type_relaxed->set_overridden_output_type(fallback_precision, 0);
                conv_scaled->validate_and_infer_types();
            }
        }

        return true;
    };

    auto matcher = std::make_shared<pattern::Matcher>(conv_mul_add_fq, "FallbackUnsupportedLPConv");
    register_matcher(matcher, callback);
}
