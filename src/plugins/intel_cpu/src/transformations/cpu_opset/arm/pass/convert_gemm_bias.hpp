// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "low_precision/network_helper.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/round.hpp"
#include "openvino/opsets/opset1.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/block.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/rt_info/dequantization_node.hpp"

#if defined(OPENVINO_ARCH_ARM64)
#    include "nodes/executors/aarch64/sparse_i8mm_convolution_executor.hpp"
#endif

/*
 * Description:
 *     Shared implementation for the ARM int8 bias-reorder passes
 *     Each pass (ConvertConvolutionBias, ConvertFullyConnectedBias) is a thin ConvertGemmBias<Block> subclass
 *     They match a GEMM-like op (Convolution / MatMul) followed by
 *         GEMM -> Multiply -> Add(bias) -> [Relu] -> FakeQuantize
 *     and rewrite the tail into
 *         GEMM -> Add(Round(bias) -> Convert i32) -> Multiply -> [Relu] -> FakeQuantize
 *     Optional activation eligibility is constrained by the pattern block itself.
 */

namespace ov::intel_cpu {

inline bool can_reorder_bias_through_relu([[maybe_unused]] const std::shared_ptr<ov::Node>& gemm,
                                          [[maybe_unused]] const std::shared_ptr<ov::Node>& mul,
                                          [[maybe_unused]] const ov::Node& add,
                                          [[maybe_unused]] const std::shared_ptr<ov::op::v0::FakeQuantize>& fq,
                                          [[maybe_unused]] ov::element::Type activation_type) {
#if defined(OPENVINO_ARCH_ARM64)
    if (activation_type != ov::element::u8) {
        return false;
    }
    const auto get_scalar = [&fq](size_t port) {
        const auto bound = ov::as_type_ptr<ov::op::v0::Constant>(fq->get_input_node_shared_ptr(port));
        OPENVINO_ASSERT(bound, "Expected a matched FakeQuantize bound");
        return bound->cast_vector<float>().front();
    };
    const size_t scale_port = mul->get_input_node_ptr(0) == gemm.get() ? 1 : 0;
    const auto dq_const = ov::as_type_ptr<ov::op::v0::Constant>(mul->get_input_node_shared_ptr(scale_port));
    const size_t out_channels = gemm->get_output_shape(0)[1];
    const auto bias_port = add.get_input_node_ptr(0) == mul.get() ? 1 : 0;
    const auto bias_const = ov::as_type_ptr<ov::op::v0::Constant>(add.get_input_node_shared_ptr(bias_port));
    OPENVINO_ASSERT(dq_const && bias_const, "Expected matched constant scale and bias");
    const auto& bias_shape = bias_const->get_shape();
    const auto& scale_shape = dq_const->get_shape();
    const auto is_channel_shape = [out_channels](const ov::Shape& shape) {
        return shape == ov::Shape{1, out_channels, 1, 1} || shape == ov::Shape{out_channels, 1, 1};
    };
    const auto is_scalar_shape = [](const ov::Shape& shape) {
        return shape.size() <= 4 && ov::shape_size(shape) == 1;
    };
    const bool channel_bias = is_channel_shape(bias_shape);
    const bool channel_scale = is_channel_shape(scale_shape);
    if ((!channel_bias && !channel_scale) || (!channel_bias && !is_scalar_shape(bias_shape)) ||
        (!channel_scale && !is_scalar_shape(scale_shape))) {
        return false;
    }
    const auto scales = dq_const->cast_vector<float>();
    if (!aarch64::SparseI8mmConvolutionExecutor::supportsU8Requantization(get_scalar(1), get_scalar(2), scales)) {
        return false;
    }
    const auto biases = bias_const->cast_vector<float>();
    const auto divided =
        std::make_shared<ov::op::v1::Divide>(std::make_shared<ov::op::v0::Convert>(bias_const, ov::element::f32),
                                             std::make_shared<ov::op::v0::Convert>(dq_const, ov::element::f32));
    const auto stored = ov::util::get_constant_from_source(
        std::make_shared<ov::op::v0::Convert>(divided, dq_const->get_element_type()));
    OPENVINO_ASSERT(stored && ov::shape_size(stored->get_shape()) == out_channels,
                    "Expected a folded per-channel accumulator bias");
    const auto accumulator_biases = stored->cast_vector<float>();
    for (size_t channel = 0; channel < out_channels; ++channel) {
        const double value = accumulator_biases[channel];
        const double scale = scales[scales.size() == 1 ? 0 : channel];
        const double bias = biases[biases.size() == 1 ? 0 : channel];
        if (!std::isfinite(value) || value != std::trunc(value) || value < std::numeric_limits<int32_t>::min() ||
            value > std::numeric_limits<int32_t>::max() || value * scale != bias) {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

inline ov::matcher_pass_callback make_int8_bias_reorder_callback(
    const std::shared_ptr<ov::pass::pattern::op::Block>& block) {
    return [block](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto activation = block->get_anchor("activation", pattern_map);
        const auto gemm_out = block->get_anchor("gemm", pattern_map);
        const auto mul_out = block->get_anchor(activation ? "relu_multiply" : "multiply", pattern_map);
        const auto add_out = block->get_anchor(activation ? "relu_add" : "add", pattern_map);
        const auto fq_out = block->get_anchor(activation ? "relu_fake_quantize" : "fake_quantize", pattern_map);
        if (!gemm_out || !mul_out || !add_out || !fq_out) {
            return false;
        }

        auto fakeQuantize = ov::as_type_ptr<ov::op::v0::FakeQuantize>(fq_out->get_node_shared_ptr());
        auto mul = mul_out->get_node_shared_ptr();
        auto gemm = gemm_out->get_node_shared_ptr();
        auto add = add_out->get_node_shared_ptr();
        if (!fakeQuantize || !mul || !gemm || !add) {
            return false;
        }

        // Subtract could be optional
        auto subtract_out = block->get_anchor("u8_subtract", pattern_map);
        if (!subtract_out) {
            subtract_out = block->get_anchor("i8_subtract", pattern_map);
        }
        const auto& activation_type =
            subtract_out ? subtract_out->get_node()->get_input_element_type(0) : gemm->get_input_element_type(0);
        if (fakeQuantize->get_output_element_type(0) != activation_type) {
            return false;
        }

        if (activation) {
            if (!can_reorder_bias_through_relu(gemm, mul, *add, fakeQuantize, activation_type)) {
                return false;
            }
        }

        auto add_op = ov::as_type_ptr<ov::opset1::Add>(add);
        OPENVINO_ASSERT(add_op, "Matched bias must be an Add");

        const bool mul_is_in0 = add_op->get_input_node_ptr(0) == mul.get();
        OPENVINO_ASSERT(mul_is_in0 || add_op->get_input_node_ptr(1) == mul.get(),
                        "Matched Multiply must be an input of matched Add");
        const int multiply_branch = mul_is_in0 ? 0 : 1;

        auto new_mul = ov::as_type_ptr<ov::opset1::Multiply>(
            ov::pass::low_precision::NetworkHelper::swapMultiplyAndAdd(add_op, multiply_branch));
        if (!new_mul) {
            return false;
        }
        // mark Multiply as dequantization node to avoid its conversion to PowerStatic
        ov::mark_as_dequantization_node(new_mul);

        add = ov::as_type_ptr<ov::opset1::Add>(new_mul->get_input_node_shared_ptr(0));
        if (!add) {
            return false;
        }
        auto bias_const = ov::as_type_ptr<ov::op::v0::Constant>(add->get_input_node_shared_ptr(1));
        if (!bias_const) {
            return false;
        }
        auto round = std::make_shared<ov::op::v5::Round>(bias_const, ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
        auto convert_to_i32 = std::make_shared<ov::op::v0::Convert>(round, ov::element::i32);

        auto new_add = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Add>>(
            ov::element::TypeVector{ov::element::f32, ov::element::f32},
            ov::element::TypeVector{ov::element::f32},
            ov::op::TemporaryReplaceOutputType(add->input_value(0), ov::element::f32).get(),
            ov::op::TemporaryReplaceOutputType(convert_to_i32->output(0), ov::element::f32).get());
        new_add->set_friendly_name(add->get_friendly_name());
        ov::copy_runtime_info({add, bias_const}, {round, convert_to_i32, new_add});
        ov::replace_node(add, new_add);

        return true;
    };
}

// Common base for the int8 bias-reorder passes. GemmBlock is the pattern block (ConvMulAddFQBlock /
// FCMulAddFQBlock) which must register a "gemm" anchor plus "multiply"/"add"/"fake_quantize"
template <class GemmBlock>
class ConvertGemmBias : public ov::pass::MatcherPass {
protected:
    template <class... BlockArgs>
    explicit ConvertGemmBias(const char* pass_name, BlockArgs... block_args) {
        // swapMultiplyAndAdd constructs the replacement Add with NUMPY broadcasting.
        auto block = std::make_shared<GemmBlock>(true,
                                                 ov::pass::pattern::attrs_match({{"auto_broadcast", "numpy"}}),
                                                 block_args...);
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(block, pass_name),
                         make_int8_bias_reorder_callback(block));
    }
};

}  // namespace ov::intel_cpu
