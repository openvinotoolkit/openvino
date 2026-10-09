// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <memory>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/tile.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

namespace {

// Fold silu(x) / x to sigmoid(x), including at x == 0.
bool is_silu_div_pattern(const ov::Output<ov::Node>& numerator, const ov::Output<ov::Node>& denominator) {
    if (auto swish = ov::as_type_ptr<ov::op::v4::Swish>(numerator.get_node_shared_ptr())) {
        return swish->get_input_size() == 1 && swish->input_value(0) == denominator;
    }
    auto mul = std::dynamic_pointer_cast<ov::op::v1::Multiply>(numerator.get_node_shared_ptr());
    if (!mul) {
        return false;
    }
    const auto denom_node = denominator.get_node_shared_ptr();
    const auto in0 = mul->input_value(0).get_node_shared_ptr();
    const auto in1 = mul->input_value(1).get_node_shared_ptr();

    auto sigmoid = std::dynamic_pointer_cast<ov::op::v0::Sigmoid>(in1);
    if (in0 == denom_node && sigmoid && sigmoid->input_value(0).get_node_shared_ptr() == denom_node) {
        return true;
    }
    sigmoid = std::dynamic_pointer_cast<ov::op::v0::Sigmoid>(in0);
    return in1 == denom_node && sigmoid && sigmoid->input_value(0).get_node_shared_ptr() == denom_node;
}

// ggml broadcasts by integer repetition (a [.,n] tensor over a [.,k*n] tensor). OV's NUMPY divide
// broadcast can't express that, so Tile the smaller input up to the target shape first.
ov::Output<ov::Node> repeat_input_to_match(const ov::Output<ov::Node>& input,
                                           const ov::Output<ov::Node>& target) {
    const auto input_shape = input.get_partial_shape();
    const auto target_shape = target.get_partial_shape();

    // Integer repetition pairs equal-rank operands; a lower-rank operand (e.g. a scalar
    // numerator) uses ordinary NumPy broadcasting.
    if (input_shape == target_shape || (input_shape.rank().is_static() && target_shape.rank().is_static() &&
                                        input_shape.rank() != target_shape.rank())) {
        return input;
    }

    if (input_shape.rank().is_static() && target_shape.rank().is_static()) {
        const auto rank = static_cast<size_t>(input_shape.rank().get_length());
        std::vector<int64_t> repeats(rank, 1);
        bool needs_repeat = false;

        for (size_t axis = 0; axis < rank; ++axis) {
            if (input_shape[axis].is_dynamic() || target_shape[axis].is_dynamic()) {
                // Only the token axis is dynamic, and ggml never tiles it: both operands carry the
                // same runtime count.
                repeats[axis] = 1;
                continue;
            }

            const int64_t input_dim = input_shape[axis].get_length();
            const int64_t target_dim = target_shape[axis].get_length();

            // An empty axis needs no repetition: repeating 0 elements any number of times still
            // yields 0. This is a real case, not a malformed graph -- an ubatch whose active token
            // count is 0 (the trailing chunk of a chunked prefill) reaches DIV as [.., 0, ..]
            // against a [.., 0, ..] target, where the divisibility test below would reject it.
            if (input_dim == 0 && target_dim == 0) {
                repeats[axis] = 1;
                continue;
            }

            FRONT_END_OP_CONVERSION_CHECK(input_dim > 0 && target_dim > 0 && target_dim % input_dim == 0,
                                          "DIV input shape ",
                                          input_shape,
                                          " cannot repeat to match ",
                                          target_shape);

            repeats[axis] = target_dim / input_dim;
            needs_repeat = needs_repeat || repeats[axis] != 1;
        }

        if (!needs_repeat) {
            return input;
        }

        auto repeats_node = ov::op::v0::Constant::create(ov::element::i64, {repeats.size()}, repeats);
        return std::make_shared<ov::op::v0::Tile>(input, repeats_node);
    }

    auto input_shape_node = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
    auto target_shape_node = std::make_shared<ov::op::v3::ShapeOf>(target, ov::element::i64);
    auto repeats_node = std::make_shared<ov::op::v1::Divide>(target_shape_node, input_shape_node);
    return std::make_shared<ov::op::v0::Tile>(input, repeats_node);
}

}  // namespace

OutputVector translate_div(const NodeContext& context) {
    num_inputs_check(context, 2, 2);

    auto input_0 = context.get_input(0);
    auto input_1 = context.get_input(1);

    const auto output_type = input_0.get_element_type();

    if (is_silu_div_pattern(input_0, input_1)) {
        ov::Output<ov::Node> res = std::make_shared<ov::op::v0::Sigmoid>(input_1);
        if (res.get_element_type() != output_type) {
            res = std::make_shared<ov::op::v0::Convert>(res, output_type);
        }
        return rename_outputs_with_suffix({std::move(res)}, context.get_name());
    }

    input_1 = repeat_input_to_match(input_1, input_0);

    const bool use_f32_compute = input_0.get_element_type() != ov::element::f32 ||
                                 input_1.get_element_type() != ov::element::f32 || output_type != ov::element::f32;

    if (use_f32_compute) {
        input_0 = std::make_shared<ov::op::v0::Convert>(input_0, ov::element::f32);
        input_1 = std::make_shared<ov::op::v0::Convert>(input_1, ov::element::f32);
    }

    ov::Output<ov::Node> res = std::make_shared<ov::op::v1::Divide>(input_0, input_1);
    // Keep the divide in FP32: the GPU plugin would otherwise compress it back to FP16 and overflow
    // on small gate values (e.g. silu(x) / x in qwen2moe). Precision-sensitive inputs would instead
    // mark the whole producing subgraph as a shape computation and keep it in FP32. A builder whose
    // denominator is bounded away from zero sets "allow_f16" to keep the producing chain in F16.
    if (!context.get_attribute<bool>("allow_f16", false)) {
        ov::disable_conversion(res.get_node_shared_ptr(), ov::element::f16);
    }
    if (res.get_element_type() != output_type) {
        res = std::make_shared<ov::op::v0::Convert>(res, output_type);
    }
    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
