// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "low_precision/network_helper.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/round.hpp"
#include "openvino/opsets/opset1.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/block.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/rt_info/dequantization_node.hpp"

/*
 * Description:
 *     Shared implementation for the ARM int8 bias-reorder passes
 *     Each pass (ConvertConvolutionBias, ConvertFullyConnectedBias) is a thin ConvertGemmBias<Block> subclass
 *     They match a GEMM-like op (Convolution / MatMul) followed by
 *         GEMM -> Multiply -> Add(bias) -> FakeQuantize
 *     and rewrite the tail into
 *         GEMM -> Add(Round(bias) -> Convert i32) -> Multiply -> FakeQuantize
 */

namespace ov::intel_cpu {

inline ov::matcher_pass_callback make_int8_bias_reorder_callback(
    const std::shared_ptr<ov::pass::pattern::op::Block>& block) {
    return [block](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto gemm_out = block->get_anchor("gemm", pattern_map);
        const auto mul_out = block->get_anchor("multiply", pattern_map);
        const auto add_out = block->get_anchor("add", pattern_map);
        const auto activation_out = block->get_anchor("activation", pattern_map);
        const auto fq_out = block->get_anchor("fake_quantize", pattern_map);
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

        if (activation_out && !ov::is_type<ov::op::v0::Relu>(activation_out->get_node_shared_ptr())) {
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
