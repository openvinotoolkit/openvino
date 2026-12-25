// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/validation_util.hpp"
#include "openvino/util/math_util.hpp"
#include "openvino/op/variadic_split.hpp"
#include "utils.hpp"

#include <utility>

namespace ov {
namespace op {
namespace variadic_split {
template <typename T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const Node* op,
                                 const std::vector<T>& input_shapes,
                                 const ITensorAccessor& ta = make_tensor_accessor()) {
    constexpr bool is_dynamic_shape = std::is_base_of<ov::PartialShape, T>::value;

    NODE_VALIDATION_CHECK(op, (input_shapes.size() == 3));

    auto output_shapes = std::vector<TRShape>();

    auto axis_pshape = input_shapes[1];
    auto split_lengths_pshape = input_shapes[2];

    NODE_VALIDATION_CHECK(op,
                          axis_pshape.rank().compatible(0) || axis_pshape.compatible(TRShape{1}),
                          "Axis should be a scalar or of shape [1]. Got ",
                          axis_pshape,
                          " instead.");

    if (split_lengths_pshape.is_static()) {
        NODE_VALIDATION_CHECK(op,
                              split_lengths_pshape.size() == 1,
                              "Split lengths should be a 1-D tensor. Got ",
                              split_lengths_pshape.size(),
                              " instead.");

        const auto num_outputs = split_lengths_pshape[0].get_length();
        const auto& data_shape = input_shapes[0];

        auto axis_values = get_input_const_data_as<TRShape, int64_t>(op, 1, ta);
        if (data_shape.rank().is_static() && axis_values) {
            NODE_VALIDATION_CHECK(op,
                                  axis_values->size() == 1,
                                  "a scalar axis value is expected. Got: ",
                                  axis_values->size(),
                                  " axes");
            // Adjust split axis in case of negatives
            const auto axis = ov::util::try_normalize_axis((*axis_values)[0], data_shape.rank(), *op);

            if (auto split_lengths = get_input_const_data_as<TRShape, int64_t>(op, 2, ta)) {
                // Adjust split lengths in case of negatives
                int64_t sum_of_splits = 0;
                int64_t negative_one_idx = -1;
                for (size_t i = 0; i < split_lengths->size(); i++) {
                    NODE_VALIDATION_CHECK(op,
                                          (*split_lengths)[i] >= -1,
                                          "Invalid value ",
                                          (*split_lengths)[i],
                                          " in split lengths input. Should be >= -1.");

                    if ((*split_lengths)[i] == -1) {
                        NODE_VALIDATION_CHECK(op,
                                              negative_one_idx == -1,
                                              "Cannot infer split with multiple -1 values at ",
                                              negative_one_idx,
                                              " and ",
                                              i);
                        negative_one_idx = i;
                    } else {
                        int64_t new_sum = 0;
                        NODE_SHAPE_INFER_CHECK(op,
                                              input_shapes,
                                              !ov::util::add_overflow(sum_of_splits, (*split_lengths)[i], new_sum),
                                              "Sum of split lengths overflows int64_t.");
                        sum_of_splits = new_sum;
                    }
                }
                const auto& dimension_at_axis = data_shape[axis];

                if (negative_one_idx >= 0 && dimension_at_axis.is_static()) {
                    const auto axis_length = dimension_at_axis.get_length();
                    NODE_SHAPE_INFER_CHECK(op,
                                          input_shapes,
                                          std::cmp_less_equal(sum_of_splits, axis_length),
                                          "Sum of split lengths exceeds the chosen axis length.");
                    (*split_lengths)[negative_one_idx] = axis_length - sum_of_splits;
                    sum_of_splits = axis_length;
                }
                if (data_shape[axis].is_static()) {
                    NODE_VALIDATION_CHECK(op,
                                          sum_of_splits == static_cast<int64_t>(data_shape[axis].get_length()),
                                          "Total length of splits: ",
                                          sum_of_splits,
                                          " must match the length of the chosen axis: ",
                                          data_shape[axis]);
                }

                for (uint64_t output = 0; output < static_cast<uint64_t>(num_outputs); ++output) {
                    auto& out_shape = output_shapes.emplace_back(data_shape);
                    if (split_lengths->at(output) == -1) {
                        out_shape[axis] = Dimension::dynamic();
                    } else {
                        out_shape[axis] = split_lengths->at(output);
                    }
                }
            } else {
                // we know num_outputs & axis but split_lengths, pass other dimensions besides axis in dynamic shape
                // case
                NODE_VALIDATION_CHECK(op, is_dynamic_shape, "Cannot infer static shape due to lack of split_lengths.");

                TRShape out_shape = data_shape;
                out_shape[axis] = Dimension::dynamic();
                output_shapes.resize(num_outputs, out_shape);
            }
        } else {
            // we only know num_outputs, only predict the rank
            auto out_shape = ov::PartialShape::dynamic(data_shape.rank());
            output_shapes.resize(num_outputs, out_shape);
        }
    } else {
        // we don't even known the number of outputs in this case.
        // just leave output_shapes as empty.
    }
    return output_shapes;
}
}  // namespace variadic_split

namespace v1 {
template <typename T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const VariadicSplit* op,
                                 const std::vector<T>& input_shapes,
                                 const ITensorAccessor& ta = make_tensor_accessor()) {
    return op::variadic_split::shape_infer(op, input_shapes, ta);
}

}  // namespace v1
}  // namespace op
}  // namespace ov
