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
#include "openvino/op/select.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

// GGML_OP_TRI zeroes out elements outside a triangular region of a square matrix. The region is
// selected by the decoder-provided "tri_type" attribute (ggml_tri_type, mapped to a plain int):
//   0 = UPPER_DIAG : keep where col >= row
//   1 = UPPER      : keep where col >  row
//   2 = LOWER_DIAG : keep where col <= row
//   3 = LOWER      : keep where col <  row
//
// In OV layout (ggml [ne0, ne1, ne2, ne3] -> OV [ne3, ne2, ne1, ne0]): ggml dim 0 (ne0, cols) is
// OV axis 3 and ggml dim 1 (ne1, rows) is OV axis 2. The matrix is square so ne0 == ne1.
//
// tri_type and n are both known at conversion time, so the [1,1,n,n] keep-mask is a boolean constant.
// Select rather than multiply: discarded elements must be zero even when they are not finite.
OutputVector translate_tri(const NodeContext& context) {
    num_inputs_check(context, 1, 1);

    auto x = context.get_input(0);  // OV shape: [ne3, ne2, ne1, ne0]

    auto tri_type = context.get_attribute<int>("tri_type");

    FRONT_END_OP_CONVERSION_CHECK(x.get_partial_shape().is_static(), "TRI requires a static logical operand shape");
    auto shape = x.get_shape();
    size_t n = shape[3];  // ne0 == ne1
    FRONT_END_GENERAL_CHECK(shape[2] == n, "translate_tri: expected a square matrix, got ", shape);

    std::vector<char> mask(n * n, 0);
    for (size_t row = 0; row < n; ++row) {
        for (size_t col = 0; col < n; ++col) {
            bool keep = false;
            switch (tri_type) {
            case 0:
                keep = col >= row;
                break;  // UPPER_DIAG
            case 1:
                keep = col > row;
                break;  // UPPER
            case 2:
                keep = col <= row;
                break;  // LOWER_DIAG
            case 3:
                keep = col < row;
                break;  // LOWER
            default:
                FRONT_END_GENERAL_CHECK(false, "translate_tri: invalid tri_type ", tri_type);
            }
            mask[row * n + col] = keep ? 1 : 0;
        }
    }
    auto keep_mask = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1, 1, n, n}, mask);
    auto zero = ov::op::v0::Constant::create(x.get_element_type(), ov::Shape{}, {0});

    auto res = std::make_shared<ov::op::v1::Select>(keep_mask, x, zero);

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
