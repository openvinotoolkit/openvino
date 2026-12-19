// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <memory>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/shape_of.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

// GGML_OP_FILL sets every element of a tensor to a constant. The scalar is provided by the decoder
// as the "fill_value" attribute (ggml stores it as a float in op_params[0]). The output has the same
// shape as the input; broadcasting to ShapeOf(input) keeps the input live and works for dynamic shapes.
// With inputs 1-2 (range start and length) only that block along the "axis" attribute is filled: llama.cpp
// clears recurrent-state slots on a sequence reset with an in-place FILL of the cache.
OutputVector translate_fill(const NodeContext& context) {
    num_inputs_check(context, 1, 3);
    FRONT_END_OP_CONVERSION_CHECK(context.get_input_size() != 2, "FILL requires both range start and length");

    auto x = context.get_input(0);
    float fill_value = context.get_attribute<float>("fill_value");

    // ggml FILL keeps the tensor's own type (f32 or f16), so do not hardcode f32 here.
    auto val = ov::op::v0::Constant::create(x.get_element_type(), ov::Shape{}, {fill_value});
    const auto fill = [&](const ov::Output<ov::Node>& target) {
        auto target_shape = std::make_shared<ov::op::v3::ShapeOf>(target, ov::element::i64);
        return std::make_shared<ov::op::v3::Broadcast>(val, target_shape)->output(0);
    };
    auto res = context.get_input_size() == 3 ? update_axis_range(x,
                                                                 context.get_input(1),
                                                                 context.get_input(2),
                                                                 context.get_attribute<int64_t>("axis"),
                                                                 fill)
                                             : fill(x);

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
