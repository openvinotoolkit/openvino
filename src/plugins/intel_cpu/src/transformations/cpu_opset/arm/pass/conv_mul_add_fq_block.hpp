// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "mul_add_fq_tail.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/pass/pattern/op/block.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"

/*
 * Description:
 *     ConvMulAddFQBlock is a reusable pattern block that matches:
 *         (optional) Convert -> (optional) Subtract -> Convolution -> Multiply -> Add -> [Relu|Swish] -> FakeQuantize
 *
 *     The Convolution activation input may be:
 *       - i8 (with i8 weights)
 *       - u8 (with i8 or u8 weights)
 *       - optional Convert and Subtract (zero-point dequantization)
 *       - If require_fusable_zero_point is set, the Subtract must be fusable: its zero point must be
 *         a Constant with all-equal values and its output must be 4D (ACL limit)
 */

namespace ov::intel_cpu {

class ConvMulAddFQBlock : public ov::pass::pattern::op::Block {
public:
    explicit ConvMulAddFQBlock(
        bool require_int_fq_output,
        const ov::pass::pattern::op::Predicate& bias_predicate = {},
        bool require_fusable_zero_point = false,
        MulAddFQOptionalActivation optional_activation = MulAddFQOptionalActivation::SwishOrRelu);
};

bool is_uniform_zero_point(const std::shared_ptr<ov::op::v0::Constant>& zp_constant);

}  // namespace ov::intel_cpu
