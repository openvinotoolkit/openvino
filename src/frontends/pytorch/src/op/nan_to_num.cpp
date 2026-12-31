// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>

#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/frontend/complex_type_mark.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/select.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
double max_finite_value(const element::Type& type) {
    switch (type) {
    case element::bf16:
        return static_cast<float>(std::numeric_limits<bfloat16>::max());
    case element::f16:
        return static_cast<float>(std::numeric_limits<float16>::max());
    case element::f32:
        return std::numeric_limits<float>::max();
    case element::f64:
        return std::numeric_limits<double>::max();
    default:
        FRONT_END_GENERAL_CHECK(false, "Unsupported floating-point element type for nan_to_num: ", type);
    }
}
}  // namespace

OutputVector translate_nan_to_num(const NodeContext& context) {
    num_inputs_check(context, 1, 4, true);
    auto input = context.get_input(0);
    const auto complex = as_type_ptr<ComplexTypeMark>(input.get_node_shared_ptr());
    if (complex) {
        input = complex->get_data();
    }

    const auto type = input.get_element_type();
    PYTORCH_OP_CONVERSION_CHECK(type.is_static(), "nan_to_num requires a known input element type.");
    if (!type.is_real()) {
        return {input};
    }

    const auto replacement = [&](size_t index, const char* name, double default_value) -> Output<Node> {
        if (type == element::f64) {
            const auto scalar = context.get_attribute_as_any(name);
            if (scalar.is<double>()) {
                return context.mark_node(v0::Constant::create(type, Shape{}, {scalar.as<double>()}));
            }
        }
        if (!context.input_is_none(index)) {
            return context.mark_node(std::make_shared<v1::ConvertLike>(context.get_input(index), input));
        }
        return context.mark_node(v0::Constant::create(type, Shape{}, {default_value}));
    };

    // Classify the original input so that replacements that are themselves nonfinite are preserved.
    const auto is_nan = context.mark_node(std::make_shared<v10::IsNaN>(input));
    const auto is_posinf = context.mark_node(std::make_shared<v10::IsInf>(input, v10::IsInf::Attributes{false, true}));
    const auto is_neginf = context.mark_node(std::make_shared<v10::IsInf>(input, v10::IsInf::Attributes{true, false}));
    const auto max_finite = max_finite_value(type);
    auto result = context.mark_node(std::make_shared<v1::Select>(is_nan, replacement(1, "nan", 0.0), input));
    result = context.mark_node(std::make_shared<v1::Select>(is_posinf, replacement(2, "posinf", max_finite), result));
    result = context.mark_node(std::make_shared<v1::Select>(is_neginf, replacement(3, "neginf", -max_finite), result));
    if (complex) {
        return {context.mark_node(std::make_shared<ComplexTypeMark>(result, type))};
    }
    return {result};
}

}  // namespace ov::frontend::pytorch::op
