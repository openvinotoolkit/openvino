// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "op_table.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

namespace {
std::shared_ptr<ov::op::v0::Constant> i64_const(std::vector<int64_t> v) {
    return ov::op::v0::Constant::create(ov::element::i64, {v.size()}, v);
}
// ggml discards out-of-bounds taps and renormalizes the remaining triangle weights.
// Interpolate's edge extension differs when downsampling, so use separable filters.
ov::Output<ov::Node> antialiased_bilinear(const ov::Output<ov::Node>& input,
                                          const ov::Output<ov::Node>& sizes,
                                          bool align_corners) {
    using namespace ov::op;
    const auto zero = v0::Constant::create(ov::element::f32, {}, {0});
    const auto one = v0::Constant::create(ov::element::f32, {}, {1});
    const auto offset = v0::Constant::create(ov::element::f32, {}, {align_corners ? 0.f : .5f});
    const auto shape = std::make_shared<v3::ShapeOf>(input);
    const auto dimension = [&](const ov::Output<ov::Node>& value, int64_t axis) {
        return std::make_shared<v0::Convert>(
            std::make_shared<v8::Gather>(value, v0::Constant::create(ov::element::i64, {}, {axis}), i64_const({0})),
            ov::element::f32);
    };
    const auto filter = [&](int64_t axis) -> ov::Output<ov::Node> {
        const auto in_size = dimension(shape, axis);
        const auto out_size = dimension(sizes, axis - 2);
        ov::Output<ov::Node> scale = std::make_shared<v1::Divide>(out_size, in_size);
        if (align_corners) {
            auto valid = std::make_shared<v1::LogicalAnd>(std::make_shared<v1::Greater>(in_size, one),
                                                          std::make_shared<v1::Greater>(out_size, one));
            auto corners = std::make_shared<v1::Divide>(
                std::make_shared<v1::Subtract>(out_size, one),
                std::make_shared<v1::Maximum>(std::make_shared<v1::Subtract>(in_size, one), one));
            scale = std::make_shared<v1::Select>(valid, corners, scale);
        }
        auto support = std::make_shared<v1::Maximum>(one, std::make_shared<v1::Divide>(one, scale));
        auto src = std::make_shared<v4::Range>(zero, in_size, one, ov::element::f32);
        auto dst = std::make_shared<v4::Range>(zero, out_size, one, ov::element::f32);
        auto center = std::make_shared<v1::Divide>(std::make_shared<v1::Add>(dst, offset), scale);
        auto distance = std::make_shared<v1::Subtract>(
            std::make_shared<v0::Unsqueeze>(std::make_shared<v1::Add>(src, offset), i64_const({0})),
            std::make_shared<v0::Unsqueeze>(center, i64_const({1})));
        auto weights = std::make_shared<v1::Maximum>(
            zero,
            std::make_shared<v1::Subtract>(one,
                                           std::make_shared<v1::Divide>(std::make_shared<v0::Abs>(distance), support)));
        // ggml truncates the exclusive upper bound to an integer, including with
        // align_corners (zero pixel offset), where the omitted tap can be nonzero.
        auto end = std::make_shared<v0::Convert>(
            std::make_shared<v0::Convert>(std::make_shared<v1::Add>(std::make_shared<v1::Add>(center, support), offset),
                                          ov::element::i64),
            ov::element::f32);
        auto valid_taps = std::make_shared<v1::Less>(std::make_shared<v0::Unsqueeze>(src, i64_const({0})),
                                                     std::make_shared<v0::Unsqueeze>(end, i64_const({1})));
        auto clipped = std::make_shared<v1::Select>(valid_taps, weights, zero);
        return std::make_shared<v1::Divide>(clipped, std::make_shared<v1::ReduceSum>(clipped, i64_const({1}), true));
    };
    auto width = std::make_shared<v0::MatMul>(input, filter(3), false, true);
    auto transposed = std::make_shared<v1::Transpose>(width, i64_const({0, 1, 3, 2}));
    auto height = std::make_shared<v0::MatMul>(transposed, filter(2), false, true);
    return std::make_shared<v1::Transpose>(height, i64_const({0, 1, 3, 2}));
}
}  // namespace

OutputVector translate_unary_step(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    const auto input = context.get_input(0);
    auto zero = ov::op::v0::Constant::create(input.get_element_type(), {}, {0});
    auto result = std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v1::Greater>(input, zero),
                                                        input.get_element_type());
    return rename_outputs_with_suffix({result}, context.get_name());
}

// GGML_OP_CONV_TRANSPOSE_1D: "stride" with [IC, OC, K] weights and a [B, IC, T] input, or ggml's
// "conv_params" {s0, p0, d0} with kernel [.., IC, OC, K] and input [.., B, IC, T] -> [1, B, OC, OL].
OutputVector translate_conv_transpose_1d(const NodeContext& context) {
    num_inputs_check(context, 2, 2);
    const auto params = context.get_attribute<std::vector<int64_t>>("conv_params", {});
    FRONT_END_OP_CONVERSION_CHECK(params.empty() || params.size() == 3, "CONV_TRANSPOSE_1D requires 3 conv_params");
    const int64_t stride = params.empty() ? context.get_attribute<int64_t>("stride") : params[0];
    const int64_t padding = params.empty() ? 0 : params[1];
    const int64_t dilation = params.empty() ? 1 : params[2];
    FRONT_END_OP_CONVERSION_CHECK(stride > 0 && padding >= 0 && dilation > 0, "Invalid CONV_TRANSPOSE_1D parameters");
    auto w = context.get_input(0), x = context.get_input(1);
    if (!params.empty()) {
        // ggml accumulates in f32; regroup the operands from their static inner extents.
        const auto inner = [](const ov::Output<ov::Node>& value, int64_t from_end) {
            const auto& shape = value.get_partial_shape();
            FRONT_END_OP_CONVERSION_CHECK(shape.rank().is_static() && shape.rank().get_length() >= from_end &&
                                              shape[shape.rank().get_length() - from_end].is_static(),
                                          "CONV_TRANSPOSE_1D requires static operand extents");
            return shape[shape.rank().get_length() - from_end].get_length();
        };
        const int64_t K = inner(w, 1), OC = inner(w, 2), IC = inner(w, 3), T = inner(x, 1);
        const auto as_f32 = [](const ov::Output<ov::Node>& value) -> ov::Output<ov::Node> {
            return value.get_element_type() == ov::element::f32
                       ? value
                       : std::make_shared<ov::op::v0::Convert>(value, ov::element::f32)->output(0);
        };
        w = std::make_shared<ov::op::v1::Reshape>(as_f32(w), i64_const({IC, OC, K}), false);
        x = std::make_shared<ov::op::v1::Reshape>(as_f32(x), i64_const({-1, IC, T}), false);
    }
    // llama.cpp graphs carry rank-4 [1,IC,OC,K] weights and [1,1,IC,T] input (ggml asserts a matrix input).
    const bool rank4 = params.empty() && x.get_partial_shape().rank() == 4;
    const auto lead = i64_const({0});
    if (params.empty() && w.get_partial_shape().rank() == 4)
        w = std::make_shared<ov::op::v0::Squeeze>(w, lead);
    if (rank4)
        x = std::make_shared<ov::op::v0::Squeeze>(x, lead);
    FRONT_END_OP_CONVERSION_CHECK(w.get_partial_shape().rank() == 3 && x.get_partial_shape().rank() == 3,
                                  "CONV_TRANSPOSE_1D expects [IC,OC,K] weights and [B,IC,T] input");
    if (w.get_element_type() != x.get_element_type())
        w = std::make_shared<ov::op::v1::ConvertLike>(w, x);
    // The ARM CPU 1D decomposition loses kernel reversal; see openvinotoolkit/openvino#39000.
    const auto axis = i64_const({2});
    auto convolution =
        std::make_shared<ov::op::v1::ConvolutionBackpropData>(std::make_shared<ov::op::v0::Unsqueeze>(x, axis),
                                                              std::make_shared<ov::op::v0::Unsqueeze>(w, axis),
                                                              ov::Strides{1, size_t(stride)},
                                                              ov::CoordinateDiff{0, padding},
                                                              ov::CoordinateDiff{0, padding},
                                                              ov::Strides{1, size_t(dilation)});
    ov::Output<ov::Node> result = std::make_shared<ov::op::v0::Squeeze>(convolution, axis);
    if (!params.empty() || rank4) {
        // [B, OC, OL] -> ggml's [OL, OC, B, 1], i.e. OV [1, B, OC, OL].
        result = std::make_shared<ov::op::v0::Unsqueeze>(result, lead);
    }
    return rename_outputs_with_suffix({result}, context.get_name());
}

// GGML_OP_UPSCALE. The target spatial size is a second operand (its values, or with "resize_like" its shape),
// or the "upscale_sizes" attribute {H, W} when the operation has a fixed size.
OutputVector translate_upscale(const NodeContext& context) {
    num_inputs_check(context, 1, 2);
    const int flags = context.get_attribute<int>("interpolation_mode", 1);
    FRONT_END_OP_CONVERSION_CHECK((flags & ~0x303) == 0 && (flags & 0xff) <= 2, "Unsupported interpolation mode");
    using Interpolate = ov::op::v4::Interpolate;
    Interpolate::InterpolateAttrs attrs;
    attrs.mode = (flags & 0xff) == 0   ? Interpolate::InterpolateMode::NEAREST
                 : (flags & 0xff) == 1 ? Interpolate::InterpolateMode::LINEAR
                                       : Interpolate::InterpolateMode::CUBIC;
    attrs.shape_calculation_mode = Interpolate::ShapeCalcMode::SIZES;
    attrs.coordinate_transformation_mode = (flags & 0x100)       ? Interpolate::CoordinateTransformMode::ALIGN_CORNERS
                                           : (flags & 0xff) == 0 ? Interpolate::CoordinateTransformMode::ASYMMETRIC
                                                                 : Interpolate::CoordinateTransformMode::HALF_PIXEL;
    attrs.nearest_mode = Interpolate::NearestMode::FLOOR;
    attrs.antialias = (flags & 0x200) != 0;
    attrs.pads_begin = attrs.pads_end = {0, 0, 0, 0};
    const std::vector<int> axes{2, 3};
    ov::Output<ov::Node> sizes;
    if (context.get_input_size() == 2) {
        sizes = context.get_attribute<bool>("resize_like", false) ? get_dimensions(context.get_input(1), axes)->output(0)
                                                                   : context.get_input(1);
    } else {
        const auto target = context.get_attribute<std::vector<int64_t>>("upscale_sizes");
        FRONT_END_OP_CONVERSION_CHECK(target.size() == axes.size(), "UPSCALE requires upscale_sizes {H, W}");
        sizes = ov::op::v0::Constant::create(ov::element::i64, {target.size()}, target);
    }
    // ggml resamples ne[3] and ne[2] (OV axes 0 and 1) by nearest index, i_in = i_out * in / out, in every mode.
    ov::Output<ov::Node> data = context.get_input(0);
    const auto in_shape = data.get_partial_shape();
    const auto out_shape = context.get_output_shape();
    if (in_shape.rank().is_static() && in_shape.size() == 4 && out_shape.rank().is_static() && out_shape.size() == 4) {
        for (size_t axis = 0; axis < 2; ++axis) {
            if (in_shape[axis].is_dynamic() || out_shape[axis].is_dynamic() ||
                in_shape[axis].get_length() == out_shape[axis].get_length()) {
                continue;
            }
            const int64_t in_dim = in_shape[axis].get_length();
            const int64_t out_dim = out_shape[axis].get_length();
            std::vector<int64_t> indices(static_cast<size_t>(out_dim));
            for (int64_t i = 0; i < out_dim; ++i) {
                indices[static_cast<size_t>(i)] = i * in_dim / out_dim;
            }
            data = std::make_shared<ov::op::v8::Gather>(
                data,
                ov::op::v0::Constant::create(ov::element::i64, {indices.size()}, indices),
                ov::op::v0::Constant::create(ov::element::i64, {}, {static_cast<int64_t>(axis)}));
        }
    }
    if ((flags & 0xff) == 1 && attrs.antialias) {
        return rename_outputs_with_suffix({antialiased_bilinear(data, sizes, (flags & 0x100) != 0)},
                                          context.get_name());
    }
    auto result = std::make_shared<Interpolate>(
        data,
        sizes,
        ov::op::v0::Constant::create(ov::element::f32, {axes.size()}, std::vector<float>(axes.size(), 1.f)),
        ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes),
        attrs);
    return rename_outputs_with_suffix({result}, context.get_name());
}

namespace {

OutputVector conv_2d(const NodeContext& context, bool depthwise) {
    num_inputs_check(context, 2, 2);
    const auto p = context.get_attribute<std::vector<int64_t>>("conv_params");
    FRONT_END_OP_CONVERSION_CHECK(p.size() == 6, "CONV_2D requires sx,sy,px,py,dx,dy");
    FRONT_END_OP_CONVERSION_CHECK(p[0] > 0 && p[1] > 0 && p[2] >= 0 && p[3] >= 0 && p[4] > 0 && p[5] > 0,
                                  "Invalid CONV_2D parameters");
    auto w = context.get_input(0), x = context.get_input(1);
    if (w.get_element_type() != ov::element::f32)
        w = std::make_shared<ov::op::v0::Convert>(w, ov::element::f32);
    if (x.get_element_type() != ov::element::f32)
        x = std::make_shared<ov::op::v0::Convert>(x, ov::element::f32);
    const auto strides = ov::Strides{size_t(p[1]), size_t(p[0])};
    const auto pads = ov::CoordinateDiff{std::ptrdiff_t(p[3]), std::ptrdiff_t(p[2])};
    const auto dilation = ov::Strides{size_t(p[5]), size_t(p[4])};
    const auto auto_pad =
        context.get_attribute<bool>("same_padding", false) ? ov::op::PadType::SAME_UPPER : ov::op::PadType::EXPLICIT;
    if (depthwise) {
        const auto shape = w.get_partial_shape();
        FRONT_END_OP_CONVERSION_CHECK(shape.rank() == 4 && shape[1] == 1,
                                      "Depthwise CONV_2D expects [channels, 1, height, width] weights");
        w = std::make_shared<ov::op::v0::Unsqueeze>(w, i64_const({2}));
        return rename_outputs_with_suffix(
            {std::make_shared<ov::op::v1::GroupConvolution>(x, w, strides, pads, pads, dilation, auto_pad)},
            context.get_name());
    }
    const auto weight_type = context.get_input(0).get_element_type();
    if (context.get_attribute<bool>("im2col_precision_f16", false) &&
        (weight_type == ov::element::f32 || weight_type == ov::element::f16)) {
        const auto round_operand = [](const ov::Output<ov::Node>& operand) {
            auto narrow = std::make_shared<ov::op::v0::Convert>(operand, ov::element::f16);
            // ggml's F16 im2col rounds both operands before the F32 dot product.
            ov::disable_conversion(narrow, ov::element::f16, ov::element::f32);
            return std::make_shared<ov::op::v0::Convert>(narrow, ov::element::f32);
        };
        x = round_operand(x);
        w = round_operand(w);
    }
    return rename_outputs_with_suffix(
        {std::make_shared<ov::op::v1::Convolution>(x, w, strides, pads, pads, dilation, auto_pad)},
        context.get_name());
}

}  // namespace

OutputVector translate_conv_2d(const NodeContext& context) {
    return conv_2d(context, context.get_attribute<bool>("depthwise", false));
}

// GGML_OP_CONV_2D_DW (conv_2d_dw_direct): [C, 1, KH, KW] weights, same "conv_params" as CONV_2D.
OutputVector translate_conv_2d_dw(const NodeContext& context) {
    return conv_2d(context, true);
}

OutputVector translate_win_part(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    using namespace ov::op;
    auto x = context.get_input(0);
    const auto window = context.get_attribute<int64_t>("window");
    FRONT_END_OP_CONVERSION_CHECK(window > 0 && x.get_partial_shape().rank() == 4, "Invalid window partition");
    const auto& c = i64_const;
    const auto x_shape = std::make_shared<v3::ShapeOf>(x, ov::element::i64);
    auto spatial = gather_dims(x_shape, {1, 2});
    auto padding = std::make_shared<v1::FloorMod>(std::make_shared<v1::Subtract>(c({window, window}), spatial),
                                                  c({window, window}));
    auto padded = std::make_shared<v1::Pad>(x,
                                            c({0, 0, 0, 0}),
                                            std::make_shared<v0::Concat>(OutputVector{c({0}), padding, c({0})}, 0),
                                            PadMode::CONSTANT);
    auto size = std::make_shared<v1::Divide>(get_dimensions(padded, {1, 2}), c({window, window}), true);
    auto split = gather_dims(size, {0});
    auto split_w = gather_dims(size, {1});
    auto pattern = std::make_shared<v0::Concat>(
        OutputVector{gather_dims(x_shape, {0}), split, c({window}), split_w, c({window}), gather_dims(x_shape, {3})},
        0);
    auto reshaped = std::make_shared<v1::Reshape>(padded, pattern, false);
    auto ordered = std::make_shared<v1::Transpose>(reshaped, c({0, 1, 3, 2, 4, 5}));
    auto output = std::make_shared<v1::Reshape>(
        ordered,
        std::make_shared<v0::Concat>(OutputVector{c({-1, window, window}), gather_dims(x_shape, {3})}, 0),
        false);
    return rename_outputs_with_suffix({output}, context.get_name());
}

OutputVector translate_win_unpart(const NodeContext& context) {
    num_inputs_check(context, 2, 2);
    using namespace ov::op;
    auto x = context.get_input(0), reference = context.get_input(1);
    const auto window = context.get_attribute<int64_t>("window");
    FRONT_END_OP_CONVERSION_CHECK(window > 0, "Invalid window unpartition");
    const auto& c = i64_const;
    const auto x_shape = std::make_shared<v3::ShapeOf>(x, ov::element::i64);
    const auto reference_shape = std::make_shared<v3::ShapeOf>(reference, ov::element::i64);
    auto spatial = gather_dims(reference_shape, {1, 2});
    auto blocks = std::make_shared<v1::Divide>(std::make_shared<v1::Add>(spatial, c({window - 1, window - 1})),
                                               c({window, window}),
                                               true);
    auto h = gather_dims(blocks, {0});
    auto w = gather_dims(blocks, {1});
    auto pattern = std::make_shared<v0::Concat>(
        OutputVector{gather_dims(reference_shape, {0}), h, w, c({window, window}), gather_dims(x_shape, {3})},
        0);
    auto ordered =
        std::make_shared<v1::Transpose>(std::make_shared<v1::Reshape>(x, pattern, false), c({0, 1, 3, 2, 4, 5}));
    auto padded_shape =
        std::make_shared<v0::Concat>(OutputVector{gather_dims(reference_shape, {0}),
                                                  std::make_shared<v1::Multiply>(blocks, c({window, window})),
                                                  gather_dims(x_shape, {3})},
                                     0);
    auto padded = std::make_shared<v1::Reshape>(ordered, padded_shape, false);
    return rename_outputs_with_suffix({std::make_shared<v8::Slice>(padded, c({0, 0}), spatial, c({1, 1}), c({1, 2}))},
                                      context.get_name());
}

OutputVector translate_get_rel_pos(const NodeContext& context) {
    // The two-input form gathers a decomposed relative-position table by explicit query/key indices.
    num_inputs_check(context, 2, 2);
    using namespace ov::op;
    if (context.has_attribute("relative_extent")) {
        // Per-query distance table [B, H, T, extent + 1] gathered by query-key distance [B, 1, T, K]:
        // distances outside [0, extent) select the fallback column `extent`.
        const auto table = context.get_input(0);
        auto distance = context.get_input(1);
        if (distance.get_element_type() != ov::element::i64)
            distance = std::make_shared<v0::Convert>(distance, ov::element::i64);
        const auto& table_shape = table.get_partial_shape();
        FRONT_END_OP_CONVERSION_CHECK(table_shape.rank() == 4 && table_shape[1].is_static(),
                                      "Relative distance gather requires a rank-4 table with static heads");
        const auto extent = i64_const({context.get_attribute<int64_t>("relative_extent")});
        auto valid = std::make_shared<v1::LogicalAnd>(std::make_shared<v1::GreaterEqual>(distance, i64_const({0})),
                                                      std::make_shared<v1::Less>(distance, extent));
        auto indices = std::make_shared<v1::Select>(valid, distance, extent);
        auto distance_shape = std::make_shared<v3::ShapeOf>(distance);
        auto shape = std::make_shared<v0::Concat>(
            OutputVector{std::make_shared<v8::Gather>(distance_shape, i64_const({0}), i64_const({0})),
                         i64_const({table_shape[1].get_length()}),
                         std::make_shared<v8::Gather>(distance_shape, i64_const({2, 3}), i64_const({0}))},
            0);
        return rename_outputs_with_suffix(
            {std::make_shared<v6::GatherElements>(table, std::make_shared<v3::Broadcast>(indices, shape), 3)},
            context.get_name());
    }
    auto table = context.get_input(0), indices = context.get_input(1);
    const auto& c = i64_const;
    // The table is a weight, so its width is known at conversion time.
    const auto& table_shape = table.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(table_shape.rank() == 2 && table_shape[1].is_static(),
                                  "Relative position table must have a static width");
    const auto table_width = c({table_shape[1].get_length()});
    // SAM decomposed relative positions: resize the distance table before gathering.
    auto length =
        std::make_shared<v1::Subtract>(std::make_shared<v1::Multiply>(get_dimensions(indices, {2}), c({2})), c({1}));
    auto data =
        std::make_shared<v1::Reshape>(std::make_shared<v1::Transpose>(table, c({1, 0})),
                                      std::make_shared<v0::Concat>(OutputVector{c({1}), table_width, c({1, -1})}, 0),
                                      false);
    v4::Interpolate::InterpolateAttrs attrs;
    attrs.mode = v4::Interpolate::InterpolateMode::LINEAR;
    attrs.shape_calculation_mode = v4::Interpolate::ShapeCalcMode::SIZES;
    attrs.coordinate_transformation_mode = v4::Interpolate::CoordinateTransformMode::HALF_PIXEL;
    auto resized = std::make_shared<v4::Interpolate>(data,
                                                     length,
                                                     v0::Constant::create(ov::element::f32, {1}, {1}),
                                                     c({3}),
                                                     attrs);
    auto rows = std::make_shared<v1::Reshape>(std::make_shared<v1::Transpose>(resized, c({0, 2, 3, 1})),
                                              std::make_shared<v0::Concat>(OutputVector{c({-1}), table_width}, 0),
                                              false);
    auto ids = std::make_shared<v0::Squeeze>(indices, c({0}));
    return rename_outputs_with_suffix({std::make_shared<v8::Gather>(rows, ids, c({0}))}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
