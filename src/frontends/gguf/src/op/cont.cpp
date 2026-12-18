// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <memory>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

OutputVector translate_cont(const NodeContext& context) {
    num_inputs_check(context, 1, 1);

    int op_case = context.get_attribute<int>("op_case", 0);
    FRONT_END_CHECK_IMPLEMENTED(op_case == 1 || op_case == 2 || op_case == 3, "Unsupported CONT case");

    ov::Output<Node> res;

    if (op_case == 1 || op_case == 2) {
        // PERMUTE/TRANSPOSE is already materialized as an OV Transpose, but ggml CONT may also
        // collapse dimensions (attention heads are commonly flattened before the output
        // projection). Preserve that logical output shape instead of returning the transposed
        // tensor with an extra head axis.
        auto input = context.get_input(0);
        auto tgt = context.get_attribute<std::vector<int64_t>>("cont_reshape", {});
        const auto output_shape = context.get_output_shape();
        // Without output metadata or a target, CONT preserves the input shape.
        if ((output_shape.rank().is_static() && input.get_partial_shape().same_scheme(output_shape)) ||
            (output_shape.rank().is_dynamic() && tgt.empty())) {
            return {input};
        }
        FRONT_END_OP_CONVERSION_CHECK(!tgt.empty(),
                                      "CONT from a transpose requires a \"cont_reshape\" target: input ",
                                      input.get_partial_shape(),
                                      " != output ",
                                      context.get_output_shape());
        res = std::make_shared<ov::op::v1::Reshape>(input,
                                                    ov::op::v0::Constant::create(ov::element::i64, {tgt.size()}, tgt),
                                                    false);
    } else {
        // The input comes from a VIEW. Resolve the view, then reshape to the CONT's own output layout
        // (ggml_cont can merge/split dims, e.g. qwen3-next's a/b: [tok,8,2,1] -> [8*tok,2,1,1]). The
        // decoder supplies the reshape target as "cont_reshape" -- the output dims (OV order) with -1 on
        // the inferred dynamic (token) axis -- so the token count stays dynamic and a 0-token decode step
        // reshapes correctly. When the output is fully static "cont_reshape" carries no -1 (plain reshape).
        // The CONT's input is an already-resolved VIEW node (translate_view emitted its Slice/Reshape),
        // so the view offset/window is already applied -- do NOT re-slice via process_view_input, which
        // would apply the offset a second time (qwen3-next a/b: offset 2 slices axis3 [2,4) -> clamped
        // to length 0). Just reshape the resolved input to the CONT's own layout.
        auto input = context.get_input(0);
        auto tgt = context.get_attribute<std::vector<int64_t>>("cont_reshape", {});
        // No target means pass-through, which is only valid if the shape is already the CONT's own.
        FRONT_END_OP_CONVERSION_CHECK(!tgt.empty() || context.get_output_shape().rank().is_dynamic() ||
                                          input.get_partial_shape().same_scheme(context.get_output_shape()),
                                      "CONT from a VIEW requires a \"cont_reshape\" target: input ",
                                      input.get_partial_shape(),
                                      " != output ",
                                      context.get_output_shape());
        if (!tgt.empty()) {
            auto tgt_node = ov::op::v0::Constant::create(ov::element::i64, {tgt.size()}, tgt);
            res = std::make_shared<ov::op::v1::Reshape>(input, tgt_node, false);
            res.get_node_shared_ptr()->set_friendly_name("cont_reshape_" + context.get_name());
        }
        if (!res.get_node_shared_ptr()) {
            // A pass-through CONT must not rename the shared input producer.
            return {input};
        }
    }

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

// GGML_OP_DUP: a plain copy (same shape and type) is the identity on the materialized tensor.
OutputVector translate_dup(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    auto input = context.get_input(0);
    const auto output_shape = context.get_output_shape();
    FRONT_END_OP_CONVERSION_CHECK(
        output_shape.rank().is_dynamic() || input.get_partial_shape().compatible(output_shape),
        "DUP supports only a same-shape copy: input ",
        input.get_partial_shape(),
        " != output ",
        output_shape);
    return {input};
}

}  // namespace ov::frontend::gguf::op
