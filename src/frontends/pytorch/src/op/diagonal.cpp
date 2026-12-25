// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/complex_type_mark.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_diagonal(const NodeContext& context) {
    // aten::diagonal(Tensor(a) self, int offset=0, int dim1=0, int dim2=1) -> Tensor(a)
    // Move dim1, dim2 to the end, flatten them, and gather flat positions:
    // (i + row_start) * dim2_size + (i + col_start).
    constexpr size_t SELF_INPUT = 0;
    constexpr size_t OFFSET_INPUT = 1;
    constexpr size_t DIM1_INPUT = 2;
    constexpr size_t DIM2_INPUT = 3;
    constexpr size_t MIN_INPUTS = 1;
    constexpr size_t MAX_INPUTS = 4;
    constexpr int64_t DEFAULT_OFFSET = 0;
    constexpr int64_t DEFAULT_DIM1 = 0;
    constexpr int64_t DEFAULT_DIM2 = 1;
    constexpr int64_t COMPLEX_PART_COUNT = 2;
    constexpr int64_t FLAT_MATRIX_AXIS = -1;
    constexpr int64_t COMPLEX_FLAT_MATRIX_AXIS = -2;

    num_inputs_check(context, MIN_INPUTS, MAX_INPUTS, true);
    auto data = context.get_input(static_cast<int>(SELF_INPUT));
    auto complex = as_type_ptr<ComplexTypeMark>(data.get_node_shared_ptr());
    if (complex) {
        data = complex->get_data();
    }

    auto get_scalar_input = [&](size_t input_index, int64_t default_value) -> Output<Node> {
        if (context.input_is_none(input_index)) {
            return context.mark_node(v0::Constant::create(element::i64, Shape{}, {default_value}));
        }
        return context.mark_node(
            std::make_shared<v0::Convert>(context.get_input(static_cast<int>(input_index)), element::i64));
    };

    auto offset = get_scalar_input(OFFSET_INPUT, DEFAULT_OFFSET);
    auto dim1 = get_scalar_input(DIM1_INPUT, DEFAULT_DIM1);
    auto dim2 = get_scalar_input(DIM2_INPUT, DEFAULT_DIM2);

    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto batch_axes_shape = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));

    Output<Node> shape, rank;
    std::tie(shape, rank) = get_shape_rank(context, data, true, element::i64);
    if (complex) {
        // Complex data keeps real/imaginary parts in a trailing axis that is not a tensor dim.
        rank = context.mark_node(std::make_shared<v1::Subtract>(rank, one));
    }
    dim1 = normalize_axis(context, dim1, rank);
    dim2 = normalize_axis(context, dim2, rank);

    // Permutation: remaining dims in original order, then dim1, dim2.
    auto axes = context.mark_node(std::make_shared<v4::Range>(zero, rank, one, element::i64));
    auto not_dim1 = context.mark_node(std::make_shared<v1::NotEqual>(axes, dim1));
    auto not_dim2 = context.mark_node(std::make_shared<v1::NotEqual>(axes, dim2));
    auto keep = context.mark_node(std::make_shared<v1::LogicalAnd>(not_dim1, not_dim2));
    Output<Node> batch_axes = context.mark_node(std::make_shared<v3::NonZero>(keep, element::i64));
    batch_axes = context.mark_node(std::make_shared<v1::Reshape>(batch_axes, batch_axes_shape, false));
    auto dim1_1d = context.mark_node(std::make_shared<v0::Unsqueeze>(dim1, zero));
    auto dim2_1d = context.mark_node(std::make_shared<v0::Unsqueeze>(dim2, zero));
    OutputVector perm_parts{batch_axes, dim1_1d, dim2_1d};
    if (complex) {
        perm_parts.push_back(context.mark_node(std::make_shared<v0::Unsqueeze>(rank, zero)));
    }
    auto perm = context.mark_node(std::make_shared<v0::Concat>(perm_parts, 0));
    auto transposed = context.mark_node(std::make_shared<v1::Transpose>(data, perm));

    // Explicit target shape (no -1), so zero-sized dims stay valid.
    auto batch_shape = context.mark_node(std::make_shared<v8::Gather>(shape, batch_axes, zero));
    auto dim1_size = context.mark_node(std::make_shared<v8::Gather>(shape, dim1, zero));
    auto dim2_size = context.mark_node(std::make_shared<v8::Gather>(shape, dim2, zero));
    auto matrix_size = context.mark_node(std::make_shared<v1::Multiply>(dim1_size, dim2_size));
    auto matrix_size_1d = context.mark_node(std::make_shared<v0::Unsqueeze>(matrix_size, zero));
    OutputVector flat_shape_parts{batch_shape, matrix_size_1d};
    if (complex) {
        auto complex_part_count = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {COMPLEX_PART_COUNT}));
        flat_shape_parts.push_back(complex_part_count);
    }
    auto flat_shape = context.mark_node(std::make_shared<v0::Concat>(flat_shape_parts, 0));
    auto flat_tensor = context.mark_node(std::make_shared<v1::Reshape>(transposed, flat_shape, false));

    // Bound offset to [-dim1_size, dim2_size] in i64 so runtime i64 offsets are not
    // truncated to i32 before clamping. Out-of-range offsets give an empty diagonal.
    auto neg_dim1_size = context.mark_node(std::make_shared<v0::Negative>(dim1_size));
    auto offset_clamped_low = context.mark_node(std::make_shared<v1::Maximum>(offset, neg_dim1_size));
    offset = context.mark_node(std::make_shared<v1::Minimum>(offset_clamped_low, dim2_size));
    ov::disable_conversion(neg_dim1_size, element::i64, element::i32);
    ov::disable_conversion(offset_clamped_low, element::i64, element::i32);
    ov::disable_conversion(offset.get_node_shared_ptr(), element::i64, element::i32);

    // offset >= 0: start at (0, offset); offset < 0: start at (-offset, 0).
    auto neg_offset = context.mark_node(std::make_shared<v0::Negative>(offset));
    auto row_start = context.mark_node(std::make_shared<v1::Maximum>(neg_offset, zero));
    auto col_start = context.mark_node(std::make_shared<v1::Maximum>(offset, zero));
    auto rows_left = context.mark_node(std::make_shared<v1::Subtract>(dim1_size, row_start));
    auto cols_left = context.mark_node(std::make_shared<v1::Subtract>(dim2_size, col_start));
    auto diag_len = context.mark_node(std::make_shared<v1::Minimum>(rows_left, cols_left));

    auto steps = context.mark_node(std::make_shared<v4::Range>(zero, diag_len, one, element::i64));
    auto stride = context.mark_node(std::make_shared<v1::Add>(dim2_size, one));
    auto start = context.mark_node(std::make_shared<v1::Multiply>(row_start, dim2_size));
    start = context.mark_node(std::make_shared<v1::Add>(start, col_start));
    auto indices = context.mark_node(std::make_shared<v1::Multiply>(steps, stride));
    indices = context.mark_node(std::make_shared<v1::Add>(indices, start));

    // Complex data keeps a trailing part axis, so its flattened matrix axis is one position earlier.
    auto diag_axis = context.mark_node(
        v0::Constant::create(element::i64, Shape{}, {complex ? COMPLEX_FLAT_MATRIX_AXIS : FLAT_MATRIX_AXIS}));
    auto diag = context.mark_node(std::make_shared<v8::Gather>(flat_tensor, indices, diag_axis));

    return {wrap_complex(context, diag, complex)};
}

}  // namespace ov::frontend::pytorch::op
