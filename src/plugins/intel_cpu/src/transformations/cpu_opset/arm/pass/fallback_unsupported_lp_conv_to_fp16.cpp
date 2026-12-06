// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fallback_unsupported_lp_conv_to_fp16.hpp"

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
#if defined(OPENVINO_ARCH_ARM64)
#    include "nodes/executors/jit/u8_oc16_dot_convolution.hpp"
#    if defined(OV_CPU_WITH_ACL)
#        include "nodes/executors/jit/sparse_i8mm_convolution.hpp"
#    endif
#endif

using namespace ov::pass;

namespace {
std::pair<ov::Output<ov::Node>, std::shared_ptr<ov::Node>> ensure_fp16(const ov::Output<ov::Node>& input,
                                                                       const std::string& convert_name,
                                                                       const std::shared_ptr<ov::Node>& rt_source) {
    if (input.get_element_type() == ov::element::f16) {
        return {input, nullptr};
    }

    auto convert = std::make_shared<ov::op::v0::Convert>(input, ov::element::f16);
    convert->set_friendly_name(convert_name);
    ov::copy_runtime_info(rt_source, convert);
    return {convert->output(0), convert};
}

}  // namespace

ov::intel_cpu::FallbackUnsupportedLPConvToFP16::FallbackUnsupportedLPConvToFP16() {
    auto conv_mul_add_fq = std::make_shared<ov::intel_cpu::ConvMulAddFQBlock>(false);

    ov::matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto conv_out = conv_mul_add_fq->get_anchor("gemm", pattern_map);
        const auto mul_out = conv_mul_add_fq->get_anchor("multiply", pattern_map);
        const auto add_out = conv_mul_add_fq->get_anchor("add", pattern_map);
        const auto fq_out = conv_mul_add_fq->get_anchor("fake_quantize", pattern_map);
        const auto prelu_out = conv_mul_add_fq->get_anchor("prelu", pattern_map);
        if (!conv_out || !mul_out || (!fq_out && !prelu_out)) {
            return false;
        }

        const auto conv = ov::as_type_ptr<ov::op::v1::Convolution>(conv_out->get_node_shared_ptr());
        const auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(mul_out->get_node_shared_ptr());
        const auto add = add_out ? ov::as_type_ptr<ov::op::v1::Add>(add_out->get_node_shared_ptr()) : nullptr;
        const auto fake_quantize =
            fq_out ? ov::as_type_ptr<ov::op::v0::FakeQuantize>(fq_out->get_node_shared_ptr()) : nullptr;
        if (!conv || !mul || (add_out && !add) || (fq_out && !fake_quantize)) {
            return false;
        }

        const auto u8_subtract_out = conv_mul_add_fq->get_anchor("u8_subtract", pattern_map);
        const auto i8_subtract_out = conv_mul_add_fq->get_anchor("i8_subtract", pattern_map);
        const bool has_subtract = u8_subtract_out.has_value() || i8_subtract_out.has_value();
        const auto activation_out = conv_mul_add_fq->get_anchor("activation", pattern_map);
        const bool has_prelu = prelu_out.has_value();
        const bool has_swish = activation_out.has_value();
        const bool is_f16_chain = add ? (add->get_output_element_type(0) == ov::element::f16)
                                      : (fake_quantize && fake_quantize->get_input_element_type(1) == ov::element::f16);
        if (!add && !is_f16_chain) {
            return false;
        }

        const auto has_uniform_u8_subtract = [&]() {
            if (!u8_subtract_out) {
                return false;
            }
            const auto u8_zero_point_out = conv_mul_add_fq->get_anchor("u8_zero_point", pattern_map);
            if (!u8_zero_point_out) {
                return false;
            }
            const auto zp_constant = ov::as_type_ptr<ov::op::v0::Constant>(u8_zero_point_out->get_node_shared_ptr());
            if (!zp_constant) {
                return false;
            }
            const auto zp = zp_constant->cast_vector<float>();
            OPENVINO_ASSERT(!zp.empty(), "zero point constant is unexpectedly empty in fp16 fallback");
            return zp_constant->get_element_type() == element::u8 && is_uniform_zero_point(zp_constant);
        };

        const auto has_per_tensor_scales = [&]() {
            const auto& scale_shape = mul->get_input_partial_shape(1);
            return scale_shape.is_static() && ov::shape_size(scale_shape.to_shape()) == 1;
        };

        const auto is_dense_3x3_s1_d1_p1 = [&]() {
            return !conv->is_dynamic() && conv->get_input_partial_shape(0).rank() == 4 &&
                   conv->get_input_element_type(1) == ov::element::i8 &&
                   ov::is_type<ov::op::v0::Constant>(conv->get_input_node_shared_ptr(1)) &&
                   conv->get_strides() == ov::Strides{1, 1} && conv->get_dilations() == ov::Strides{1, 1} &&
                   conv->get_pads_begin() == ov::CoordinateDiff{1, 1} &&
                   conv->get_pads_end() == ov::CoordinateDiff{1, 1};
        };

        const auto is_fp16_winograd_favorable_3x3 = [&]() {
            if (!is_dense_3x3_s1_d1_p1()) {
                return false;
            }
            const auto& w_shape = conv->get_input_shape(1);
            return w_shape.size() == 4 && w_shape[2] == 3 && w_shape[3] == 3 && w_shape[0] >= 64 && w_shape[1] >= 64 &&
                   (w_shape[0] < 512 || w_shape[1] < 512);
        };

#if defined(OPENVINO_ARCH_ARM64)
        const auto supports_u8_oc16_dot = [&]() {
            return !has_subtract && conv->get_input_element_type(0) == ov::element::u8 && is_dense_3x3_s1_d1_p1() &&
                   aarch64::U8Oc16DotConvolution::supportsGeometry(conv->get_input_shape(0),
                                                                   conv->get_input_shape(1),
                                                                   conv->get_output_shape(0));
        };
#endif
#if defined(OPENVINO_ARCH_ARM64) && defined(OV_CPU_WITH_ACL)
        const auto supports_sparse_i8mm_u8 = [&]() {
            const bool valid_src =
                (!has_subtract && conv->get_input_element_type(0) == ov::element::u8) || has_uniform_u8_subtract();
            return valid_src && fake_quantize && fake_quantize->get_output_element_type(0) == ov::element::u8 &&
                   is_dense_3x3_s1_d1_p1() &&
                   aarch64::SparseI8mmConvolution::supportsGeometry(conv->get_input_shape(0),
                                                                    conv->get_input_shape(1),
                                                                    conv->get_output_shape(0));
        };
        const auto supports_sparse_i8mm_f32 = [&]() {
            const bool valid_src =
                (!has_subtract && conv->get_input_element_type(0) == ov::element::u8) || has_uniform_u8_subtract();
            return valid_src && is_dense_3x3_s1_d1_p1() &&
                   aarch64::SparseI8mmConvolution::supportsF32Geometry(conv->get_input_shape(0),
                                                                       conv->get_input_shape(1),
                                                                       conv->get_output_shape(0));
        };
#endif

        if (has_prelu) {
            const bool acl_i8_f32 = !has_subtract && conv->get_input_element_type(0) == element::i8 &&
                                    conv->get_input_element_type(1) == element::i8 &&
                                    conv->get_input_partial_shape(0).rank() == 4 && has_per_tensor_scales() &&
                                    (!is_f16_chain || !is_fp16_winograd_favorable_3x3());
#if defined(OPENVINO_ARCH_ARM64)
            bool supported_by_jit = supports_u8_oc16_dot();
#    if defined(OV_CPU_WITH_ACL)
            supported_by_jit = supported_by_jit || supports_sparse_i8mm_f32();
#    endif
            if (acl_i8_f32 || supported_by_jit) {
                return false;
            }
#else
            if (acl_i8_f32) {
                return false;
            }
#endif
            if (!is_f16_chain) {
                return false;
            }
        } else if (has_subtract) {
            // Keep int8 (defer to FuseConvolutionAndZeroPoints) only in the case it fuses: uniform u8 zero point,
            // u8 activation, u8 tail and 4D conv (ACL / SparseI8mm limit). Others fall back to fp16.
            if (has_uniform_u8_subtract() && !has_swish && fake_quantize &&
                fake_quantize->get_output_element_type(0) == element::u8 &&
                conv->get_input_partial_shape(0).rank() == 4) {
                if (is_f16_chain && is_fp16_winograd_favorable_3x3()) {
#if defined(OPENVINO_ARCH_ARM64) && defined(OV_CPU_WITH_ACL)
                    if (supports_sparse_i8mm_u8()) {
                        return false;
                    }
#endif
                } else {
                    return false;
                }
            }
        } else if (has_swish) {
            const bool acl_i8_f32 = conv->get_input_element_type(0) == element::i8 &&
                                    conv->get_input_element_type(1) == element::i8 &&
                                    conv->get_input_partial_shape(0).rank() == 4 && has_per_tensor_scales();
            if (acl_i8_f32 || (!is_f16_chain && fake_quantize &&
                               fake_quantize->get_output_element_type(0) == conv->get_input_element_type(0))) {
                return false;
            }
        } else if (fake_quantize && fake_quantize->get_output_element_type(0) == conv->get_input_element_type(0)) {
            if (is_f16_chain && is_fp16_winograd_favorable_3x3()) {
#if defined(OPENVINO_ARCH_ARM64) && defined(OV_CPU_WITH_ACL)
                if (supports_sparse_i8mm_u8()) {
                    return false;
                }
#endif
            } else {
                return false;
            }
        }

        constexpr size_t scales_port = 1;
        const auto rank_value = conv->get_input_shape(1).size();
        auto [activation_f16, activation_convert] =
            ensure_fp16(conv->input_value(0), conv->get_friendly_name() + "/ActivationToFP16", conv);

        auto [weights_f16, weights_convert] =
            ensure_fp16(conv->input_value(1), conv->get_friendly_name() + "/WeightsToFP16", conv);
        auto [scales_f16, scales_convert] =
            ensure_fp16(mul->input_value(scales_port), mul->get_friendly_name() + "/ScalesToFP16", mul);

        std::vector<int64_t> reshape_pattern(static_cast<size_t>(rank_value), 1);
        reshape_pattern[0] = -1;
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i64, {reshape_pattern.size()}, reshape_pattern);
        auto scales_reshape = std::make_shared<ov::op::v1::Reshape>(scales_f16, reshape_const, true);
        scales_reshape->set_friendly_name(mul->get_friendly_name() + "/ScalesToWeightsShape");

        auto scales_to_weights = std::make_shared<ov::op::v1::Multiply>(weights_f16, scales_reshape);
        scales_to_weights->set_friendly_name(mul->get_friendly_name() + "/WeightsScaled");
        auto conv_scaled = conv->clone_with_new_inputs({activation_f16, scales_to_weights->output(0)});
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

        // Keep this matched Conv->Mul->[Add]->FQ pattern in FP16 end-to-end for CPU plugin selection.
        if (is_f16_chain) {
            if (auto type_relaxed = std::dynamic_pointer_cast<ov::op::TypeRelaxedBase>(conv_scaled)) {
                type_relaxed->set_overridden_output_type(ov::element::f16, 0);
                conv_scaled->validate_and_infer_types();
            }
        }

        return true;
    };

    auto matcher = std::make_shared<pattern::Matcher>(conv_mul_add_fq, "FallbackUnsupportedLPConvToFP16");
    register_matcher(matcher, callback);
}
