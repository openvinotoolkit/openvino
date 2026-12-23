// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/interpolate.hpp"
#include "utils/common.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx {
namespace {
static const std::unordered_set<std::string> supported_modes = {"nearest", "linear", "cubic"};

static const std::unordered_set<std::string> supported_transforms = {"half_pixel",
                                                                     "pytorch_half_pixel",
                                                                     "align_corners",
                                                                     "asymmetric",
                                                                     "tf_half_pixel_for_nn"};

using InterpolateMode = v11::Interpolate::InterpolateMode;
static const std::map<std::string, int> interp_mode_map = {{"nearest", static_cast<int>(InterpolateMode::NEAREST)},
                                                           {"linear", static_cast<int>(InterpolateMode::LINEAR_ONNX)},
                                                           {"cubic", static_cast<int>(InterpolateMode::CUBIC)}};

using Transform_mode = v11::Interpolate::CoordinateTransformMode;
static const std::map<std::string, int> transform_mode_map = {
    {"half_pixel", static_cast<int>(Transform_mode::HALF_PIXEL)},
    {"pytorch_half_pixel", static_cast<int>(Transform_mode::PYTORCH_HALF_PIXEL)},
    {"align_corners", static_cast<int>(Transform_mode::ALIGN_CORNERS)},
    {"asymmetric", static_cast<int>(Transform_mode::ASYMMETRIC)},
    {"tf_half_pixel_for_nn", static_cast<int>(Transform_mode::TF_HALF_PIXEL_FOR_NN)}};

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
    attrs.coordinate_transformation_mode = static_cast<Transform_mode>(mode_as_int(transform_mode_map, transform_mode));
    attrs.nearest_mode = static_cast<Nearest_mode>(mode_as_int(nearest_mode_map, nearest_mode));
    attrs.antialias = (node.get_attribute_value<int64_t>("antialias", 0) == 1);
    attrs.cube_coeff = node.get_attribute_value<float>("cubic_coeff_a", -0.75);
    attrs.pads_begin = {0};
    attrs.pads_end = {0};

    return attrs;
}

// LINEAR_ONNX ignores antialias. BILINEAR_PILLOW applies it, and matches ONNX with these attributes.
bool is_bilinear_pillow_compatible(const ov::frontend::onnx::Node& node, const InterpolateAttrs& attrs) {
    return attrs.antialias && attrs.mode == InterpolateMode::LINEAR_ONNX &&
           attrs.coordinate_transformation_mode == Transform_mode::HALF_PIXEL &&
           attrs.shape_calculation_mode == v11::Interpolate::ShapeCalcMode::SIZES &&
           node.get_attribute_value<int64_t>("exclude_outside", 0) == 1;
}

// BILINEAR_PILLOW takes exactly two axes, so batch and channels must not be resized. Only the batch size may be
// unknown: ONNX Runtime never resizes it in a 4D linear Resize, but the second dimension can be the height (NHWC).
bool resizes_only_last_two_dims(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& sizes) {
    const auto& data_shape = data.get_partial_shape();
    ov::PartialShape target_shape;
    return data_shape.size() == 4 && ov::util::evaluate_as_partial_shape(sizes, target_shape) &&
           target_shape.size() == 4 && target_shape[0].compatible(data_shape[0]) && data_shape[1].is_static() &&
           target_shape[1] == data_shape[1];
}

// Without downscaling, antialias changes nothing and LINEAR_ONNX is faster. The sizes end with height and width whether
// or not they include the leading dimensions.
bool may_downscale(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& sizes) {
    const auto& data_shape = data.get_partial_shape();
    ov::PartialShape target_shape;
    if (!ov::util::evaluate_as_partial_shape(sizes, target_shape) || data_shape.size() < 2 || target_shape.size() < 2) {
        return true;
    }
    const auto may_shrink = [](const ov::Dimension& source, const ov::Dimension& target) {
        return source.is_dynamic() || target.get_min_length() < source.get_length();
    };
    return may_shrink(data_shape[-2], target_shape[-2]) || may_shrink(data_shape[-1], target_shape[-1]);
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
    const auto data_rank = data.get_partial_shape().rank();
    for (auto& axis : axes_attr) {
        axis = common::normalize_axis(node.get_description(), axis, data_rank);
    }

    // Pillow modes are not optimized above 4D or available for integer data on every device, so keep LINEAR_ONNX there.
    if (data_rank.is_static() && data_rank.get_length() <= 4 && data.get_element_type().is_real() &&
        is_bilinear_pillow_compatible(node, attrs) && may_downscale(data, scale_or_sizes)) {
        const auto rank = data_rank.get_length();
        const std::vector<int64_t> last_two_axes{rank - 2, rank - 1};
        if (axes_attr.empty() && resizes_only_last_two_dims(data, scale_or_sizes)) {
            const auto indices = v0::Constant::create(ov::element::i64, ov::Shape{2}, last_two_axes);
            const auto zero = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
            scale_or_sizes = std::make_shared<v8::Gather>(scale_or_sizes, indices, zero);
            axes_attr = last_two_axes;
        }
        if (axes_attr == last_two_axes) {
            attrs.mode = InterpolateMode::BILINEAR_PILLOW;
        }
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
        attrs.coordinate_transformation_mode = Transform_mode::ASYMMETRIC;
    } else if (attrs.mode == InterpolateMode::LINEAR_ONNX) {
        attrs.coordinate_transformation_mode = Transform_mode::ASYMMETRIC;
    }
    return {std::make_shared<v11::Interpolate>(data, scales, attrs)};
}

ONNX_OP("Resize", OPSET_RANGE(1, 10), ai_onnx::opset_1::resize);
}  // namespace opset_1
}  // namespace ov::frontend::onnx::ai_onnx
