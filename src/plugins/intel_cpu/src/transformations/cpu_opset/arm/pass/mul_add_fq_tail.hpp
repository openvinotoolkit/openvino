// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <optional>

#include "low_precision/network_helper.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/pattern/op/block.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

#if defined(OPENVINO_ARCH_ARM64)
#    include "nodes/executors/aarch64/sparse_i8mm_convolution_executor.hpp"
#endif

/*
 * Description:
 *     Shared tail of the ARM int8 requantization pattern blocks ConvMulAddFQBlock and FCMulAddFQBlock.
 *     Both blocks share the identical GEMM -> Multiply -> Add(non-i32 constant bias) -> [Relu|Swish] -> FakeQuantize
 */

namespace ov::intel_cpu {

enum class MulAddFQOptionalActivation : std::uint8_t { None, Relu, SwishOrRelu };

inline ov::Output<ov::Node> append_mul_add_fq_tail(
    ov::pass::pattern::op::Block* block,
    const ov::Output<ov::Node>& gemm,
    bool require_int_fq_output,
    const ov::pass::pattern::op::Predicate& bias_predicate,
    MulAddFQOptionalActivation optional_activation = MulAddFQOptionalActivation::None) {
    using namespace ov::pass::pattern;

    auto multiply = wrap_type<ov::op::v1::Multiply>({gemm, any_input()});
    auto bias_const = wrap_type<ov::op::v0::Constant>([](const ov::Output<ov::Node>& output) {
        return !type_matches(ov::element::i32)(output);
    });
    auto add = wrap_type<ov::op::v1::Add>({multiply, bias_const}, bias_predicate);
    ov::Output<ov::Node> fq_parent = add;
    ov::Output<ov::Node> relu_fq;
    switch (optional_activation) {
    case MulAddFQOptionalActivation::None:
        break;
    case MulAddFQOptionalActivation::Relu: {
#if defined(OPENVINO_ARCH_ARM64)
        const auto single_consumer = consumers_count(1);
        const auto sparse_geometry = [](const ov::Output<ov::Node>& out) {
            const auto conv = ov::as_type_ptr<ov::op::v1::Convolution>(out.get_node_shared_ptr());
            if (!conv || conv->is_dynamic()) {
                return false;
            }
            const auto input = conv->input_value(0);
            if (const auto subtract = ov::as_type_ptr<ov::op::v1::Subtract>(input.get_node_shared_ptr())) {
                if (input.get_target_inputs().size() != 1 ||
                    subtract->get_input_partial_shape(0) != input.get_partial_shape()) {
                    return false;
                }
            } else if (input.get_element_type() != ov::element::u8) {
                return false;
            }
            return conv->get_input_element_type(1) == ov::element::i8 &&
                   ov::pass::low_precision::NetworkHelper::isConstantPath(conv->get_input_node_shared_ptr(1)) &&
                   conv->get_strides() == ov::Strides{1, 1} && conv->get_dilations() == ov::Strides{1, 1} &&
                   conv->get_pads_begin() == ov::CoordinateDiff{1, 1} &&
                   conv->get_pads_end() == ov::CoordinateDiff{1, 1} &&
                   aarch64::SparseI8mmConvolutionExecutor::supportsU8Geometry(conv->get_input_shape(0),
                                                                              conv->get_input_shape(1),
                                                                              conv->get_output_shape(0));
        };
        const auto relu_gemm = std::make_shared<ov::pass::pattern::op::Label>(gemm,
                                                                                                                                                            single_consumer && sparse_geometry,
                                                                                                                                                            ov::OutputVector{gemm});
        const auto relu_multiply =
            wrap_type<ov::op::v1::Multiply>({relu_gemm, wrap_type<ov::op::v0::Constant>()}, single_consumer);
        const auto relu_add =
            wrap_type<ov::op::v1::Add>({relu_multiply, bias_const}, bias_predicate && single_consumer);
        const auto relu = wrap_type<ov::op::v0::Relu>({relu_add}, single_consumer);
        const auto scalar_constant = [](std::optional<float> value = std::nullopt) {
            return wrap_type<ov::op::v0::Constant>([value](const ov::Output<ov::Node>& out) {
                if (ov::shape_size(out.get_shape()) != 1) {
                    return false;
                }
                return !value ||
                       ov::as_type_ptr<ov::op::v0::Constant>(out.get_node_shared_ptr())->cast_vector<float>().front() ==
                           *value;
            });
        };
        relu_fq = wrap_type<ov::op::v0::FakeQuantize>(
            {relu, scalar_constant(), scalar_constant(), scalar_constant(0.F), scalar_constant(255.F)},
            type_matches(ov::element::u8) && [](const ov::Output<ov::Node>& out) {
                return ov::as_type_ptr<ov::op::v0::FakeQuantize>(out.get_node_shared_ptr())->get_levels() == 256;
            });
        block->register_anchor("relu_multiply", relu_multiply);
        block->register_anchor("relu_add", relu_add);
        block->register_anchor("activation", relu);
        block->register_anchor("relu_fake_quantize", relu_fq);
#endif
        break;
    }
    case MulAddFQOptionalActivation::SwishOrRelu:
        fq_parent = optional<ov::op::v4::Swish, ov::op::v0::Relu>({add});
        break;
    }

    ov::pass::pattern::op::Predicate predicate = require_int_fq_output
                                                     ? type_matches_any({ov::element::i8, ov::element::u8})
                                                     : ov::pass::pattern::op::Predicate();
    auto fake_quantize =
        wrap_type<ov::op::v0::FakeQuantize>({fq_parent, any_input(), any_input(), any_input(), any_input()}, predicate);

    block->register_anchor("multiply", multiply);
    block->register_anchor("add", add);
    block->register_anchor("fake_quantize", fake_quantize);
    if (optional_activation == MulAddFQOptionalActivation::SwishOrRelu) {
        block->register_anchor("activation", fq_parent);
    }

    return relu_fq.get_node() ? ov::pass::operator|(relu_fq, fake_quantize) : fake_quantize;
}

}  // namespace ov::intel_cpu
