// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>

#include "op_translation_utils.hpp"
#include "openvino/frontend/tensorflow_lite/decoder.hpp"
#include "openvino/frontend/tensorflow_lite/quantization_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/util/math_util.hpp"
#include "utils.hpp"

using namespace std;

namespace ov::frontend::tensorflow_lite::op {

namespace {
bool is_quantized(const std::shared_ptr<QuantizationInfo>& info) {
    return info && !info->is_disabled();
}

bool same_quantization(const QuantizationInfo& a, const QuantizationInfo& b) {
    // The axis only matters for per-channel parameters.
    const bool per_channel = std::max(a.get_scale().size(), a.get_zero_point().size()) > 1;
    return a.get_scale() == b.get_scale() && a.get_zero_point() == b.get_zero_point() &&
           (!per_channel || a.get_axis() == b.get_axis());
}

// The TFLite kernel copies the encoded values of the operand and the update into the output, whatever their
// quantization parameters. A quantized input arrives dequantized with its own parameters (DEQUANTIZE_INPUTS), an
// input without quantization parameters holds the codes themselves. The input is re-expressed in the representation
// of the output, so that it keeps its encoded values:
//   quantized output:   x' = (q - zp_out) * s_out, with q = x / s_in + zp_in for a quantized input;
//   unquantized output: x' = round(x / s_in + zp_in) in the output element type.
ov::Output<ov::Node> keep_encoded_values(const ov::Output<ov::Node>& input,
                                         const std::shared_ptr<QuantizationInfo>& in_info,
                                         const std::shared_ptr<QuantizationInfo>& out_info,
                                         const ov::element::Type& out_type) {
    const bool in_quantized = is_quantized(in_info);
    const bool out_quantized = is_quantized(out_info);
    if (!in_quantized && !out_quantized) {
        return input;
    }
    if (in_quantized && out_quantized && same_quantization(*in_info, *out_info)) {
        return input;
    }
    const auto per_tensor = [](const std::shared_ptr<QuantizationInfo>& info) {
        return !is_quantized(info) || (info->get_scale().size() == 1 && info->get_zero_point().size() <= 1);
    };
    FRONT_END_OP_CONVERSION_CHECK(per_tensor(in_info) && per_tensor(out_info),
                                  "DYNAMIC_UPDATE_SLICE: inputs and output with different per-channel quantization "
                                  "parameters are not supported");
    const auto zero_point = [](const std::shared_ptr<QuantizationInfo>& info) {
        return (!is_quantized(info) || info->get_zero_point().empty()) ? int64_t{0} : info->get_zero_point()[0];
    };
    // Codes of the input (shifted by zp_in below), in floating point.
    ov::Output<ov::Node> codes;
    if (in_quantized) {
        codes = make_shared<ov::op::v1::Divide>(
            input,
            ov::op::v0::Constant::create(input.get_element_type(), Shape{}, {in_info->get_scale()[0]}));
    } else {
        codes = make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    }
    const auto type = codes.get_element_type();
    const auto shift = static_cast<double>(zero_point(in_info) - zero_point(out_info));
    const auto shifted = make_shared<ov::op::v1::Add>(codes, ov::op::v0::Constant::create(type, Shape{}, {shift}));
    if (out_quantized) {
        return make_shared<ov::op::v1::Multiply>(
            shifted,
            ov::op::v0::Constant::create(type, Shape{}, {out_info->get_scale()[0]}));
    }
    FRONT_END_OP_CONVERSION_CHECK(out_type.is_integral_number(),
                                  "DYNAMIC_UPDATE_SLICE: a quantized input needs an integer output, got ",
                                  out_type);
    return make_shared<ov::op::v0::Convert>(
        make_shared<ov::op::v5::Round>(shifted, ov::op::v5::Round::RoundMode::HALF_TO_EVEN),
        out_type);
}
}  // namespace

/// \brief Translate DYNAMIC_UPDATE_SLICE: writes `update` into `operand` at `start_indices`.
/// Lowered to ScatterNDUpdate. Trailing axes that the update spans completely use the slice form of
/// ScatterNDUpdate, which keeps the index tensor small: e.g. a [1,8,1,128] update into a [1,8,S,128]
/// operand needs indices of shape [1,8,1,3].
OutputVector dynamic_update_slice(const ov::frontend::tensorflow_lite::NodeContext& node) {
    FRONT_END_GENERAL_CHECK(node.get_input_size() == 3,
                            "DYNAMIC_UPDATE_SLICE expects 3 inputs, got ",
                            node.get_input_size());
    auto data = node.get_input(0);
    auto update = node.get_input(1);
    if (const auto decoder = std::dynamic_pointer_cast<DecoderBaseOperation>(node.get_decoder())) {
        const auto out_info = decoder->get_output_tensor_info(0).m_quantization_info;
        const auto out_type = decoder->get_output_tensor_type(0);
        data = keep_encoded_values(data, decoder->get_input_tensor_info(0).m_quantization_info, out_info, out_type);
        update = keep_encoded_values(update, decoder->get_input_tensor_info(1).m_quantization_info, out_info, out_type);
    }
    const auto& data_pshape = data.get_partial_shape();
    const auto& update_pshape = update.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(data_pshape.rank().is_static(),
                                  "DYNAMIC_UPDATE_SLICE requires an operand of static rank, got ",
                                  data_pshape);
    const auto rank = data_pshape.rank().get_length();
    FRONT_END_OP_CONVERSION_CHECK(update_pshape.rank().compatible(rank),
                                  "DYNAMIC_UPDATE_SLICE: the update rank must match the operand rank, got operand ",
                                  data_pshape,
                                  " and update ",
                                  update_pshape);
    const auto& start_pshape = node.get_input(2).get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(start_pshape.compatible(PartialShape{rank}),
                                  "DYNAMIC_UPDATE_SLICE: start_indices must have shape [",
                                  rank,
                                  "], got ",
                                  start_pshape);
    for (int64_t i = 0; update_pshape.rank().is_static() && i < rank; ++i) {
        FRONT_END_OP_CONVERSION_CHECK(data_pshape[i].is_dynamic() || update_pshape[i].is_dynamic() ||
                                          update_pshape[i].get_length() <= data_pshape[i].get_length(),
                                      "DYNAMIC_UPDATE_SLICE: the update is larger than the operand in dimension ",
                                      i,
                                      ": operand ",
                                      data_pshape,
                                      ", update ",
                                      update_pshape);
    }

    if (rank == 0) {
        // A scalar update replaces the scalar operand (start_indices is empty). A new node keeps the update tensor
        // name intact.
        auto res =
            make_shared<ov::op::v1::Reshape>(update, ov::op::v0::Constant::create(element::i64, Shape{0}, {}), false);
        res->set_friendly_name(node.get_name());
        return res->outputs();
    }

    // Number of leading axes that need explicit indices: trailing axes where the update covers the whole (static)
    // operand dimension need none. At least one axis is indexed so that the result is always a new node.
    int64_t index_depth = rank;
    while (index_depth > 1 && update_pshape.rank().is_static() && data_pshape[index_depth - 1].is_static() &&
           update_pshape[index_depth - 1].is_static() &&
           data_pshape[index_depth - 1] == update_pshape[index_depth - 1]) {
        --index_depth;
    }

    // Clamp in the type of start_indices (i32 or i64) before narrowing to i32, so out-of-range i64 values are
    // clamped rather than wrapped. The clamped values are bounded by the operand dimensions.
    ov::Output<ov::Node> start = node.get_input(2);
    auto start_type = start.get_element_type();
    if (start_type != element::i32 && start_type != element::i64) {
        start_type = element::i64;
        start = make_shared<ov::op::v0::Convert>(start, start_type);
    }
    auto max_start = make_shared<ov::op::v1::Subtract>(make_shared<ov::op::v3::ShapeOf>(data, start_type),
                                                       make_shared<ov::op::v3::ShapeOf>(update, start_type));
    auto clamped_start = make_shared<ov::op::v0::Convert>(
        make_shared<ov::op::v1::Minimum>(
            make_shared<ov::op::v1::Maximum>(start, ov::op::v0::Constant::create(start_type, Shape{}, {0})),
            max_start),
        element::i32);

    // Index tuples are clamped_start[:index_depth] plus the relative position inside the update window.
    ov::Output<ov::Node> start_prefix = clamped_start;
    if (index_depth < rank) {
        start_prefix =
            make_shared<ov::op::v8::Slice>(clamped_start,
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {0}),
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {index_depth}),
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {1}));
    }

    bool static_window = update_pshape.rank().is_static();
    for (int64_t i = 0; static_window && i < index_depth; ++i) {
        static_window = update_pshape[i].is_static();
    }
    ov::Output<ov::Node> relative;
    if (static_window) {
        // Relative positions as a constant of shape [u_0, ..., u_{k-1}, k], k = index_depth.
        // The grid holds i32 positions and is built at conversion time: its size must not overflow.
        const size_t depth = static_cast<size_t>(index_depth);
        Shape window(depth);
        size_t count = 1;
        size_t grid_size = depth;
        for (size_t i = 0; i < depth; ++i) {
            const auto dim = update_pshape[i].get_length();
            FRONT_END_OP_CONVERSION_CHECK(dim <= std::numeric_limits<int32_t>::max(),
                                          "DYNAMIC_UPDATE_SLICE: update dimension ",
                                          i,
                                          " is too large: ",
                                          dim);
            window[i] = static_cast<size_t>(dim);
            FRONT_END_OP_CONVERSION_CHECK(
                !ov::util::mul_overflow(count, window[i], count) && !ov::util::mul_overflow(count, depth, grid_size),
                "DYNAMIC_UPDATE_SLICE: the update window ",
                update_pshape,
                " is too large");
        }
        std::vector<int32_t> grid(grid_size);
        std::vector<size_t> pos(depth, 0);
        for (size_t n = 0; n < count; ++n) {
            for (size_t i = 0; i < depth; ++i) {
                grid[n * depth + i] = static_cast<int32_t>(pos[i]);
            }
            for (size_t i = depth; i-- > 0;) {
                if (++pos[i] < window[i]) {
                    break;
                }
                pos[i] = 0;
            }
        }
        Shape grid_shape = window;
        grid_shape.push_back(depth);
        relative = ov::op::v0::Constant::create(element::i32, grid_shape, grid);
    } else {
        // Dynamic window: build the same grid from update_shape[:index_depth] at runtime.
        auto update_shape = make_shared<ov::op::v3::ShapeOf>(update, element::i32);
        auto zero = ov::op::v0::Constant::create(element::i32, Shape{}, {0});
        auto one = ov::op::v0::Constant::create(element::i32, Shape{}, {1});
        auto window_shape =
            make_shared<ov::op::v8::Slice>(update_shape,
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {0}),
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {index_depth}),
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {1}));
        OutputVector coords;
        for (int64_t i = 0; i < index_depth; ++i) {
            auto axis_i = ov::op::v0::Constant::create(element::i32, Shape{}, {i});
            auto dim_i = make_shared<ov::op::v8::Gather>(update_shape, axis_i, zero);
            auto range_i = make_shared<ov::op::v4::Range>(zero, dim_i, one, element::i32);
            std::vector<int32_t> axis_shape(static_cast<size_t>(index_depth), 1);
            axis_shape[static_cast<size_t>(i)] = -1;
            auto reshaped = make_shared<ov::op::v1::Reshape>(
                range_i,
                ov::op::v0::Constant::create(element::i32, Shape{axis_shape.size()}, axis_shape),
                false);
            auto broadcasted = make_shared<ov::op::v3::Broadcast>(reshaped, window_shape);
            coords.push_back(
                make_shared<ov::op::v0::Unsqueeze>(broadcasted,
                                                   ov::op::v0::Constant::create(element::i32, Shape{1}, {-1})));
        }
        relative = make_shared<ov::op::v0::Concat>(coords, -1);
    }
    auto indices = make_shared<ov::op::v1::Add>(relative, start_prefix);

    auto res = make_shared<ov::op::v3::ScatterNDUpdate>(data, indices, update);
    res->set_friendly_name(node.get_name());
    return res->outputs();
}

}  // namespace ov::frontend::tensorflow_lite::op
