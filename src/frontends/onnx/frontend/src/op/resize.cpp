// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <numeric>
#include <optional>

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "utils/common.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx {
namespace {
static const std::unordered_set<std::string> supported_modes = {"nearest", "linear", "cubic"};

static const std::unordered_set<std::string> supported_transforms =
    {"half_pixel", "pytorch_half_pixel", "align_corners", "asymmetric", "tf_half_pixel_for_nn", "half_pixel_symmetric"};

using InterpolateMode = v11::Interpolate::InterpolateMode;
static const std::map<std::string, int> interp_mode_map = {{"nearest", static_cast<int>(InterpolateMode::NEAREST)},
                                                           {"linear", static_cast<int>(InterpolateMode::LINEAR_ONNX)},
                                                           {"cubic", static_cast<int>(InterpolateMode::CUBIC)}};

using InterpolateTransformMode = v11::Interpolate::CoordinateTransformMode;
enum class Transform_mode {
    HALF_PIXEL = static_cast<int>(InterpolateTransformMode::HALF_PIXEL),
    PYTORCH_HALF_PIXEL = static_cast<int>(InterpolateTransformMode::PYTORCH_HALF_PIXEL),
    ALIGN_CORNERS = static_cast<int>(InterpolateTransformMode::ALIGN_CORNERS),
    ASYMMETRIC = static_cast<int>(InterpolateTransformMode::ASYMMETRIC),
    TF_HALF_PIXEL_FOR_NN = static_cast<int>(InterpolateTransformMode::TF_HALF_PIXEL_FOR_NN),
    // Frontend-only mode; negative values are outside the core transform enum's range.
    HALF_PIXEL_SYMMETRIC = -1
};
static const std::map<std::string, int> transform_mode_map = {
    {"half_pixel", static_cast<int>(Transform_mode::HALF_PIXEL)},
    {"pytorch_half_pixel", static_cast<int>(Transform_mode::PYTORCH_HALF_PIXEL)},
    {"align_corners", static_cast<int>(Transform_mode::ALIGN_CORNERS)},
    {"asymmetric", static_cast<int>(Transform_mode::ASYMMETRIC)},
    {"tf_half_pixel_for_nn", static_cast<int>(Transform_mode::TF_HALF_PIXEL_FOR_NN)},
    {"half_pixel_symmetric", static_cast<int>(Transform_mode::HALF_PIXEL_SYMMETRIC)}};

using Nearest_mode = v11::Interpolate::NearestMode;
static const std::map<std::string, int> nearest_mode_map = {
    {"round_prefer_floor", static_cast<int>(Nearest_mode::ROUND_PREFER_FLOOR)},
    {"round_prefer_ceil", static_cast<int>(Nearest_mode::ROUND_PREFER_CEIL)},
    {"floor", static_cast<int>(Nearest_mode::FLOOR)},
    {"ceil", static_cast<int>(Nearest_mode::CEIL)}};

static bool is_supported_str_value(const std::unordered_set<std::string>& modes, const std::string& checked_mode) {
    return std::find(modes.begin(), modes.end(), checked_mode) != modes.end();
}

static int mode_as_int(const std::map<std::string, int>& converting_map, const std::string& mode) {
    int result = 0;
    auto it = converting_map.find(mode);
    if (it != converting_map.end()) {
        result = it->second;
    }
    return result;
}

using InterpolateAttrs = v11::Interpolate::InterpolateAttrs;

ov::element::Type get_work_float_type(ov::element::Type orig_type) {
    if (orig_type == ov::element::f64 || (orig_type.is_integral() && orig_type.bitwidth() > 16)) {
        return ov::element::f64;
    }
    return ov::element::f32;
}

ov::Output<ov::Node> make_scalar_float(ov::element::Type type, double value) {
    if (type == ov::element::f64) {
        return v0::Constant::create(ov::element::f64, ov::Shape{}, std::vector<double>{value});
    }
    return v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{static_cast<float>(value)});
}

bool can_use_interpolate_for_exclude_outside(ov::element::Type orig_type,
                                             const InterpolateAttrs& attrs,
                                             Transform_mode transform_mode) {
    // For f32/f16/bf16 linear interpolation without antialiasing, these coordinate modes keep at least
    // one tap inside [0, in_dim - 1], so zeroing and renormalizing out-of-bounds taps equals
    // edge clamping in v11::Interpolate. TF_HALF_PIXEL_FOR_NN stays decomposed because
    // v11::Interpolate's reference implementation returns the input unchanged at scale=1.0
    // instead of sampling at index + 0.5.
    if (attrs.mode == InterpolateMode::LINEAR_ONNX && !attrs.antialias &&
        (orig_type == ov::element::f32 || orig_type == ov::element::f16 || orig_type == ov::element::bf16)) {
        return transform_mode == Transform_mode::HALF_PIXEL || transform_mode == Transform_mode::PYTORCH_HALF_PIXEL ||
               transform_mode == Transform_mode::ALIGN_CORNERS || transform_mode == Transform_mode::ASYMMETRIC;
    }
    if (attrs.mode == InterpolateMode::NEAREST) {
        if (transform_mode == Transform_mode::ALIGN_CORNERS) {
            return true;
        }
        if ((transform_mode == Transform_mode::HALF_PIXEL || transform_mode == Transform_mode::PYTORCH_HALF_PIXEL) &&
            attrs.nearest_mode == Nearest_mode::ROUND_PREFER_FLOOR) {
            return true;
        }
        if (transform_mode == Transform_mode::ASYMMETRIC && attrs.nearest_mode == Nearest_mode::FLOOR) {
            return true;
        }
    }
    return false;
}

InterpolateAttrs get_resize_attrs(const ov::frontend::onnx::Node& node) {
    auto get_str_attr = [&node](const std::string& name, const std::string& default_value) {
        return node.get_attribute_value<std::string>(name, default_value);
    };

    const auto mode = get_str_attr("mode", "nearest");
    const auto transform_mode = get_str_attr("coordinate_transformation_mode", "half_pixel");
    const auto nearest_mode = get_str_attr("nearest_mode", "round_prefer_floor");

    if (!is_supported_str_value(supported_modes, mode)) {
        std::string supported_modes_str = "";
        for (const auto& mode_name : supported_modes) {
            supported_modes_str += (mode_name + ", ");
        }
        supported_modes_str.pop_back();
        supported_modes_str.pop_back();
        CHECK_VALID_NODE(node,
                         false,
                         mode,
                         " - this type of interpolation mode is not supported."
                         " Choose one of the following modes: ",
                         supported_modes_str);
    }

    if (!is_supported_str_value(supported_transforms, transform_mode)) {
        std::string supported_modes_str = "";
        for (const auto& mode_name : supported_transforms) {
            supported_modes_str += (mode_name + ", ");
        }
        supported_modes_str.pop_back();
        supported_modes_str.pop_back();
        CHECK_VALID_NODE(node,
                         false,
                         transform_mode,
                         " - this type of coordinate transformation mode is not "
                         "supported. Choose one of the following modes: ",
                         supported_modes_str);
    }

    InterpolateAttrs attrs;
    attrs.mode = static_cast<InterpolateMode>(mode_as_int(interp_mode_map, mode));
    const auto parsed_transform_mode = mode_as_int(transform_mode_map, transform_mode);
    // Core Interpolate has no HALF_PIXEL_SYMMETRIC enum; its frontend decomposition handles this mode.
    attrs.coordinate_transformation_mode =
        parsed_transform_mode == static_cast<int>(Transform_mode::HALF_PIXEL_SYMMETRIC)
            ? InterpolateTransformMode::HALF_PIXEL
            : static_cast<InterpolateTransformMode>(parsed_transform_mode);
    attrs.nearest_mode = static_cast<Nearest_mode>(mode_as_int(nearest_mode_map, nearest_mode));
    attrs.antialias = (node.get_attribute_value<int64_t>("antialias", 0) == 1);
    attrs.cube_coeff = node.get_attribute_value<float>("cubic_coeff_a", -0.75);
    attrs.pads_begin = {0};
    attrs.pads_end = {0};

    return attrs;
}

ov::Output<ov::Node> compute_source_coords(const ov::Output<ov::Node>& out_indices_f,
                                           const ov::Output<ov::Node>& in_dim_f,
                                           const ov::Output<ov::Node>& out_dim_f,
                                           const ov::Output<ov::Node>& scale_f,
                                           ov::element::Type coord_type,
                                           Transform_mode transform_mode) {
    const auto zero_f = make_scalar_float(coord_type, 0.0);
    const auto half_f = make_scalar_float(coord_type, 0.5);
    const auto one_f = make_scalar_float(coord_type, 1.0);

    switch (transform_mode) {
    case Transform_mode::HALF_PIXEL_SYMMETRIC: {
        const auto two_f = make_scalar_float(coord_type, 2.0);
        auto adjustment = std::make_shared<v1::Divide>(out_dim_f, std::make_shared<v1::Multiply>(in_dim_f, scale_f));
        auto offset = std::make_shared<v1::Multiply>(std::make_shared<v1::Divide>(in_dim_f, two_f),
                                                     std::make_shared<v1::Subtract>(one_f, adjustment));
        auto shifted = std::make_shared<v1::Add>(out_indices_f, half_f);
        auto scaled = std::make_shared<v1::Divide>(shifted, scale_f);
        return std::make_shared<v1::Add>(offset, std::make_shared<v1::Subtract>(scaled, half_f));
    }
    case Transform_mode::HALF_PIXEL: {
        auto shifted = std::make_shared<v1::Add>(out_indices_f, half_f);
        auto scaled = std::make_shared<v1::Divide>(shifted, scale_f);
        return std::make_shared<v1::Subtract>(scaled, half_f);
    }
    case Transform_mode::PYTORCH_HALF_PIXEL: {
        auto shifted = std::make_shared<v1::Add>(out_indices_f, half_f);
        auto scaled = std::make_shared<v1::Divide>(shifted, scale_f);
        auto half_pixel_res = std::make_shared<v1::Subtract>(scaled, half_f);
        auto is_one = std::make_shared<v1::Equal>(out_dim_f, one_f);
        return std::make_shared<v1::Select>(is_one, zero_f, half_pixel_res);
    }
    case Transform_mode::ALIGN_CORNERS: {
        auto out_minus_1 = std::make_shared<v1::Subtract>(out_dim_f, one_f);
        auto in_minus_1 = std::make_shared<v1::Subtract>(in_dim_f, one_f);
        auto is_one = std::make_shared<v1::Equal>(out_dim_f, one_f);
        auto safe_denom = std::make_shared<v1::Select>(is_one, one_f, out_minus_1);
        auto ratio = std::make_shared<v1::Divide>(in_minus_1, safe_denom);
        auto res = std::make_shared<v1::Multiply>(out_indices_f, ratio);
        return std::make_shared<v1::Select>(is_one, zero_f, res);
    }
    case Transform_mode::TF_HALF_PIXEL_FOR_NN: {
        auto shifted = std::make_shared<v1::Add>(out_indices_f, half_f);
        return std::make_shared<v1::Divide>(shifted, scale_f);
    }
    case Transform_mode::ASYMMETRIC:
    default: {
        return std::make_shared<v1::Divide>(out_indices_f, scale_f);
    }
    }
}

ov::Output<ov::Node> compute_cubic_weight(const ov::Output<ov::Node>& dist, double a, ov::element::Type coord_type) {
    const auto zero_f = make_scalar_float(coord_type, 0.0);
    const auto one_f = make_scalar_float(coord_type, 1.0);
    const auto two_f = make_scalar_float(coord_type, 2.0);
    const auto a_plus_2 = make_scalar_float(coord_type, a + 2.0);
    const auto a_plus_3 = make_scalar_float(coord_type, a + 3.0);
    const auto a_const = make_scalar_float(coord_type, a);
    const auto five_a = make_scalar_float(coord_type, 5.0 * a);
    const auto eight_a = make_scalar_float(coord_type, 8.0 * a);
    const auto four_a = make_scalar_float(coord_type, 4.0 * a);

    auto d2 = std::make_shared<v1::Multiply>(dist, dist);
    auto d3 = std::make_shared<v1::Multiply>(d2, dist);

    auto term1 = std::make_shared<v1::Subtract>(std::make_shared<v1::Multiply>(a_plus_2, dist), a_plus_3);
    auto w_le_1 = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(term1, d2), one_f);

    auto t3 = std::make_shared<v1::Multiply>(a_const, d3);
    auto t2 = std::make_shared<v1::Multiply>(five_a, d2);
    auto t1 = std::make_shared<v1::Multiply>(eight_a, dist);
    auto w_lt_2 =
        std::make_shared<v1::Subtract>(std::make_shared<v1::Add>(std::make_shared<v1::Subtract>(t3, t2), t1), four_a);

    auto le_1 = std::make_shared<v1::LessEqual>(dist, one_f);
    auto lt_2 = std::make_shared<v1::Less>(dist, two_f);
    auto inner = std::make_shared<v1::Select>(le_1, w_le_1, w_lt_2);
    return std::make_shared<v1::Select>(lt_2, inner, zero_f);
}

ov::Output<ov::Node> resize_1d_exclude_outside(const ov::Output<ov::Node>& data,
                                               const ov::Output<ov::Node>& axis_scalar,
                                               const ov::Output<ov::Node>& rank_1d,
                                               const ov::Output<ov::Node>& in_dim_i64,
                                               const ov::Output<ov::Node>& out_dim_i64,
                                               const ov::Output<ov::Node>& scale_f,
                                               ov::element::Type coord_type,
                                               const InterpolateAttrs& attrs,
                                               Transform_mode transform_mode) {
    const auto zero_i64 = v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
    const auto one_i64 = v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{1});
    const auto one_i64_1d = v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
    const auto zero_f = make_scalar_float(coord_type, 0.0);
    const auto one_f = make_scalar_float(coord_type, 1.0);

    auto out_indices_i64 = std::make_shared<v4::Range>(zero_i64, out_dim_i64, one_i64, ov::element::i64);
    auto out_indices_f = std::make_shared<v0::Convert>(out_indices_i64, coord_type);
    auto in_dim_f = std::make_shared<v0::Convert>(in_dim_i64, coord_type);
    auto out_dim_f = std::make_shared<v0::Convert>(out_dim_i64, coord_type);

    auto x = compute_source_coords(out_indices_f, in_dim_f, out_dim_f, scale_f, coord_type, transform_mode);

    // Always derive the broadcast shape from runtime rank so reshape() to another valid rank stays valid.
    auto ones_shape = std::make_shared<v3::Broadcast>(one_i64_1d, rank_1d);
    auto axis_1d = std::make_shared<v1::Reshape>(axis_scalar, one_i64_1d, false);
    auto out_dim_1d = std::make_shared<v1::Reshape>(out_dim_i64, one_i64_1d, false);
    ov::Output<ov::Node> weight_target_shape =
        std::make_shared<v3::ScatterUpdate>(ones_shape, axis_1d, out_dim_1d, zero_i64);

    auto max_valid_idx = std::make_shared<v1::Subtract>(in_dim_i64, one_i64);

    if (attrs.mode == InterpolateMode::NEAREST) {
        ov::Output<ov::Node> nearest_f;
        const auto half_f = make_scalar_float(coord_type, 0.5);
        switch (attrs.nearest_mode) {
        case Nearest_mode::FLOOR:
            nearest_f = std::make_shared<v0::Floor>(x);
            break;
        case Nearest_mode::CEIL: {
            auto neg_x = std::make_shared<v1::Subtract>(zero_f, x);
            nearest_f = std::make_shared<v1::Subtract>(zero_f, std::make_shared<v0::Floor>(neg_x));
            break;
        }
        case Nearest_mode::ROUND_PREFER_CEIL: {
            auto base = std::make_shared<v0::Floor>(x);
            auto frac = std::make_shared<v1::Subtract>(x, base);
            auto round_up = std::make_shared<v1::GreaterEqual>(frac, half_f);
            nearest_f = std::make_shared<v1::Select>(round_up, std::make_shared<v1::Add>(base, one_f), base);
            break;
        }
        case Nearest_mode::ROUND_PREFER_FLOOR:
        default: {
            auto base = std::make_shared<v0::Floor>(x);
            auto frac = std::make_shared<v1::Subtract>(x, base);
            auto round_up = std::make_shared<v1::Greater>(frac, half_f);
            nearest_f = std::make_shared<v1::Select>(round_up, std::make_shared<v1::Add>(base, one_f), base);
            break;
        }
        }
        auto nearest_idx = std::make_shared<v0::Convert>(nearest_f, ov::element::i64);
        auto ge_zero = std::make_shared<v1::GreaterEqual>(nearest_idx, zero_i64);
        auto lt_in_dim = std::make_shared<v1::Less>(nearest_idx, in_dim_i64);
        auto in_bounds = std::make_shared<v1::LogicalAnd>(ge_zero, lt_in_dim);
        auto in_bounds_broadcast = std::make_shared<v1::Reshape>(in_bounds, weight_target_shape, false);

        auto clamped_idx =
            std::make_shared<v1::Minimum>(std::make_shared<v1::Maximum>(nearest_idx, zero_i64), max_valid_idx);
        // Gather directly in the input element type so wide integers (e.g. i64) are not narrowed to float.
        auto gathered = std::make_shared<v8::Gather>(data, clamped_idx, axis_scalar);

        auto zero_orig = std::make_shared<v1::ConvertLike>(zero_i64, data);
        return std::make_shared<v1::Select>(in_bounds_broadcast, gathered, zero_orig);
    }

    std::vector<ov::Output<ov::Node>> tap_indices_i64;
    std::vector<ov::Output<ov::Node>> tap_weights_f;

    if (attrs.mode == InterpolateMode::CUBIC) {
        auto x0_f = std::make_shared<v0::Floor>(x);
        auto x0_i64 = std::make_shared<v0::Convert>(x0_f, ov::element::i64);
        auto s = std::make_shared<v1::Subtract>(x, x0_f);

        for (int64_t k = -1; k <= 2; ++k) {
            auto k_i64 = v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{k});
            auto k_f = make_scalar_float(coord_type, static_cast<double>(k));
            auto tap_idx = std::make_shared<v1::Add>(x0_i64, k_i64);
            auto dist = std::make_shared<v0::Abs>(std::make_shared<v1::Subtract>(s, k_f));
            auto w = compute_cubic_weight(dist, static_cast<double>(attrs.cube_coeff), coord_type);
            tap_indices_i64.push_back(tap_idx);
            tap_weights_f.push_back(w);
        }
    } else {
        auto x0_f = std::make_shared<v0::Floor>(x);
        auto x0_i64 = std::make_shared<v0::Convert>(x0_f, ov::element::i64);
        auto s = std::make_shared<v1::Subtract>(x, x0_f);

        tap_indices_i64.push_back(x0_i64);
        tap_indices_i64.push_back(std::make_shared<v1::Add>(x0_i64, one_i64));
        tap_weights_f.push_back(std::make_shared<v1::Subtract>(one_f, s));
        tap_weights_f.push_back(s);
    }

    const size_t num_taps = tap_indices_i64.size();
    std::vector<ov::Output<ov::Node>> masked_weights;
    masked_weights.reserve(num_taps);

    ov::Output<ov::Node> weight_sum = zero_f;
    for (size_t i = 0; i < num_taps; ++i) {
        auto ge_zero = std::make_shared<v1::GreaterEqual>(tap_indices_i64[i], zero_i64);
        auto lt_in_dim = std::make_shared<v1::Less>(tap_indices_i64[i], in_dim_i64);
        auto in_bounds = std::make_shared<v1::LogicalAnd>(ge_zero, lt_in_dim);
        auto masked_w = std::make_shared<v1::Select>(in_bounds, tap_weights_f[i], zero_f);
        masked_weights.push_back(masked_w);
        weight_sum = std::make_shared<v1::Add>(weight_sum, masked_w);
    }

    auto sum_is_zero = std::make_shared<v1::Equal>(weight_sum, zero_f);
    auto safe_sum = std::make_shared<v1::Select>(sum_is_zero, one_f, weight_sum);

    ov::Output<ov::Node> accum;
    for (size_t i = 0; i < num_taps; ++i) {
        auto norm_w = std::make_shared<v1::Select>(sum_is_zero,
                                                   zero_f,
                                                   std::make_shared<v1::Divide>(masked_weights[i], safe_sum));
        auto w_broadcast = std::make_shared<v1::Reshape>(norm_w, weight_target_shape, false);

        auto clamped_idx =
            std::make_shared<v1::Minimum>(std::make_shared<v1::Maximum>(tap_indices_i64[i], zero_i64), max_valid_idx);
        auto gathered = std::make_shared<v8::Gather>(data, clamped_idx, axis_scalar);
        auto weighted = std::make_shared<v1::Multiply>(gathered, w_broadcast);

        if (i == 0) {
            accum = weighted;
        } else {
            accum = std::make_shared<v1::Add>(accum, weighted);
        }
    }

    return accum;
}

ov::OutputVector resize_with_exclude_outside(const ov::frontend::onnx::Node& node,
                                             const ov::Output<ov::Node>& data,
                                             const ov::Output<ov::Node>& scale_or_sizes,
                                             const std::vector<int64_t>& axes_attr,
                                             const InterpolateAttrs& attrs,
                                             Transform_mode transform_mode) {
    const auto data_pshape = data.get_partial_shape();
    const bool rank_is_static = data_pshape.rank().is_static();

    std::optional<size_t> known_rank;
    if (rank_is_static) {
        known_rank = static_cast<size_t>(data_pshape.rank().get_length());
    } else if (axes_attr.empty()) {
        const auto sos_pshape = scale_or_sizes.get_partial_shape();
        if (sos_pshape.rank().is_static() && sos_pshape.rank().get_length() == 1 && sos_pshape[0].is_static()) {
            known_rank = static_cast<size_t>(sos_pshape[0].get_length());
        } else if (const auto const_node = ov::as_type_ptr<v0::Constant>(scale_or_sizes.get_node_shared_ptr())) {
            known_rank = ov::shape_size(const_node->get_shape());
        }
    }

    std::vector<int64_t> target_axes;
    if (axes_attr.empty()) {
        CHECK_VALID_NODE(node,
                         known_rank.has_value(),
                         "Resize with exclude_outside=1 requires static input rank or statically sized "
                         "scales/sizes when axes is not provided.");
        target_axes.resize(*known_rank);
        std::iota(target_axes.begin(), target_axes.end(), 0);
    } else {
        target_axes = axes_attr;
        if (known_rank.has_value()) {
            // Validate axes against known rank without replacing negative axes so reshape() to another rank stays
            // valid.
            for (const auto& axis : target_axes) {
                (void)common::normalize_axis(node.get_description(), axis, ov::Rank(static_cast<int64_t>(*known_rank)));
            }
        }
    }

    const auto orig_type = data.get_element_type();
    const bool is_nearest = (attrs.mode == InterpolateMode::NEAREST);
    const auto coord_type =
        is_nearest ? (scale_or_sizes.get_element_type() == ov::element::f64 ? ov::element::f64 : ov::element::f32)
                   : get_work_float_type(orig_type);

    auto data_shape = std::make_shared<v3::ShapeOf>(data, ov::element::i64);
    auto rank_1d = std::make_shared<v3::ShapeOf>(data_shape, ov::element::i64);
    const auto zero_i64 = v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
    const auto one_i64 = v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{1});

    const auto const_sos = ov::as_type_ptr<v0::Constant>(scale_or_sizes.get_node_shared_ptr());
    const bool is_sizes_mode = (attrs.shape_calculation_mode == v11::Interpolate::ShapeCalcMode::SIZES);
    std::vector<int64_t> const_sizes_vec;
    std::vector<double> const_scales_vec;
    if (const_sos) {
        if (is_sizes_mode) {
            const_sizes_vec = const_sos->cast_vector<int64_t>();
        } else {
            const_scales_vec = const_sos->cast_vector<double>();
        }
    }

    // Order known shrinking axes before unchanged/unknown axes, and expanding axes last,
    // to avoid unnecessarily large intermediate tensors.
    std::vector<size_t> axis_order(target_axes.size());
    std::iota(axis_order.begin(), axis_order.end(), 0);
    if (const_sos) {
        auto get_priority = [&](size_t idx) -> int {
            if (is_sizes_mode) {
                if (rank_is_static && idx < const_sizes_vec.size()) {
                    const auto norm_axis = static_cast<size_t>(
                        common::normalize_axis(node.get_description(), target_axes[idx], data_pshape.rank()));
                    if (data_pshape[norm_axis].is_static()) {
                        const int64_t in_len = data_pshape[norm_axis].get_length();
                        if (const_sizes_vec[idx] < in_len) {
                            return 0;
                        }
                        if (const_sizes_vec[idx] > in_len) {
                            return 2;
                        }
                    }
                }
            } else if (idx < const_scales_vec.size()) {
                if (const_scales_vec[idx] < 1.0) {
                    return 0;
                }
                if (const_scales_vec[idx] > 1.0) {
                    return 2;
                }
            }
            return 1;
        };
        std::stable_sort(axis_order.begin(), axis_order.end(), [&](size_t a, size_t b) {
            return get_priority(a) < get_priority(b);
        });
    }

    ov::Output<ov::Node> current = data;
    bool did_resize = false;
    for (size_t i : axis_order) {
        const int64_t axis = target_axes[i];

        if (transform_mode != Transform_mode::TF_HALF_PIXEL_FOR_NN && !is_sizes_mode && const_sos &&
            i < const_scales_vec.size() && const_scales_vec[i] == 1.0) {
            continue;
        }

        if (!did_resize && !is_nearest) {
            // Convert unconditionally so later element-type specialization never mixes input and weight types.
            current = std::make_shared<v0::Convert>(current, coord_type);
        }
        did_resize = true;

        ov::Output<ov::Node> axis_scalar =
            v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{axis});
        if (axis < 0) {
            auto rank_scalar = std::make_shared<v8::Gather>(rank_1d, zero_i64, zero_i64);
            axis_scalar = std::make_shared<v1::Add>(axis_scalar, rank_scalar);
        }
        auto idx_scalar =
            v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{static_cast<int64_t>(i)});

        auto in_dim_i64 = std::make_shared<v8::Gather>(data_shape, axis_scalar, zero_i64);
        ov::Output<ov::Node> out_dim_i64;
        ov::Output<ov::Node> scale_f;

        if (is_sizes_mode) {
            auto size_elem = std::make_shared<v8::Gather>(scale_or_sizes, idx_scalar, zero_i64);
            out_dim_i64 = std::make_shared<v0::Convert>(size_elem, ov::element::i64);
            auto out_dim_f = std::make_shared<v0::Convert>(out_dim_i64, coord_type);
            auto in_dim_f = std::make_shared<v0::Convert>(in_dim_i64, coord_type);
            scale_f = std::make_shared<v1::Divide>(out_dim_f, in_dim_f);
        } else {
            auto scale_elem = std::make_shared<v8::Gather>(scale_or_sizes, idx_scalar, zero_i64);
            scale_f = std::make_shared<v0::Convert>(scale_elem, coord_type);
            auto in_dim_for_shape = std::make_shared<v1::ConvertLike>(in_dim_i64, scale_elem);
            auto scaled_f = std::make_shared<v0::Floor>(std::make_shared<v1::Multiply>(in_dim_for_shape, scale_elem));
            auto scaled_i64 = std::make_shared<v0::Convert>(scaled_f, ov::element::i64);
            auto one_for_shape = std::make_shared<v1::ConvertLike>(one_i64, scale_elem);
            auto is_unit_scale = std::make_shared<v1::Equal>(scale_elem, one_for_shape);
            out_dim_i64 = std::make_shared<v1::Select>(is_unit_scale, in_dim_i64, scaled_i64);
        }

        current = resize_1d_exclude_outside(current,
                                            axis_scalar,
                                            rank_1d,
                                            in_dim_i64,
                                            out_dim_i64,
                                            scale_f,
                                            coord_type,
                                            attrs,
                                            transform_mode);
    }

    if (did_resize && !is_nearest) {
        current = std::make_shared<v1::ConvertLike>(current, data);
    }

    return {current};
}
}  // namespace

namespace opset_11 {
ov::OutputVector resize(const ov::frontend::onnx::Node& node) {
    // roi input (inputs.at(2)) is ignored because it is used only
    // in "tf_crop_and_resize" which is not handled now
    const auto inputs = node.get_ov_inputs();
    const auto& data = inputs.at(0);

    auto attrs = get_resize_attrs(node);

    ov::Output<ov::Node> scale_or_sizes;
    if (inputs.size() == 4 && !ov::op::util::is_null(inputs[3])) {
        attrs.shape_calculation_mode = v11::Interpolate::ShapeCalcMode::SIZES;
        scale_or_sizes = inputs.at(3);
    } else {
        attrs.shape_calculation_mode = v11::Interpolate::ShapeCalcMode::SCALES;
        scale_or_sizes = inputs.at(2);
    }
    auto axes_attr = node.get_attribute_value<std::vector<int64_t>>("axes", {});
    const bool exclude_outside = (node.get_attribute_value<int64_t>("exclude_outside", 0) == 1);
    const auto transform_mode_str =
        node.get_attribute_value<std::string>("coordinate_transformation_mode", "half_pixel");
    const auto transform_mode = static_cast<Transform_mode>(mode_as_int(transform_mode_map, transform_mode_str));

    if (exclude_outside && !can_use_interpolate_for_exclude_outside(data.get_element_type(), attrs, transform_mode)) {
        CHECK_VALID_NODE(node,
                         !attrs.antialias || attrs.mode == InterpolateMode::NEAREST,
                         "Resize with exclude_outside=1 does not support antialias=1 for linear or cubic modes.");
        if (data.get_partial_shape().rank().is_static()) {
            for (const auto& axis : axes_attr) {
                (void)common::normalize_axis(node.get_description(), axis, data.get_partial_shape().rank());
            }
        }
        return resize_with_exclude_outside(node, data, scale_or_sizes, axes_attr, attrs, transform_mode);
    }

    for (auto& axis : axes_attr) {
        axis = common::normalize_axis(node.get_description(), axis, data.get_partial_shape().rank());
    }
    if (!exclude_outside && transform_mode == Transform_mode::HALF_PIXEL_SYMMETRIC) {
        CHECK_VALID_NODE(node,
                         false,
                         "half_pixel_symmetric",
                         " - this coordinate transformation mode is only supported with exclude_outside=1.");
    }

    if (axes_attr.empty()) {
        return {std::make_shared<v11::Interpolate>(data, scale_or_sizes, attrs)};
    }

    auto axes = std::make_shared<v0::Constant>(ov::element::i64, ov::Shape{axes_attr.size()}, axes_attr);
    return {std::make_shared<v11::Interpolate>(data, scale_or_sizes, axes, attrs)};
}
ONNX_OP("Resize", OPSET_SINCE(11), ai_onnx::opset_11::resize);
}  // namespace opset_11

namespace opset_1 {
ov::OutputVector resize(const ov::frontend::onnx::Node& node) {
    const auto inputs = node.get_ov_inputs();
    const auto& data = inputs.at(0);
    const auto& scales = inputs.at(1);

    auto attrs = get_resize_attrs(node);
    attrs.shape_calculation_mode = v11::Interpolate::ShapeCalcMode::SCALES;

    if (attrs.mode == InterpolateMode::NEAREST) {
        attrs.nearest_mode = Nearest_mode::SIMPLE;
        attrs.coordinate_transformation_mode = InterpolateTransformMode::ASYMMETRIC;
    } else if (attrs.mode == InterpolateMode::LINEAR_ONNX) {
        attrs.coordinate_transformation_mode = InterpolateTransformMode::ASYMMETRIC;
    }
    return {std::make_shared<v11::Interpolate>(data, scales, attrs)};
}

ONNX_OP("Resize", OPSET_RANGE(1, 10), ai_onnx::opset_1::resize);
}  // namespace opset_1
}  // namespace ov::frontend::onnx::ai_onnx
