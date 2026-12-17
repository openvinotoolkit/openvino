// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/pattern/op/block.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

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
    switch (optional_activation) {
    case MulAddFQOptionalActivation::None:
        break;
    case MulAddFQOptionalActivation::Relu:
        fq_parent = optional<ov::op::v0::Relu>({add});
        break;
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
    if (optional_activation != MulAddFQOptionalActivation::None) {
        block->register_anchor("activation", fq_parent);
    }

    return fake_quantize;
}

}  // namespace ov::intel_cpu
