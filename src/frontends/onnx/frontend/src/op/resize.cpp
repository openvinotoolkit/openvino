// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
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

// Returns how many leading sizes are copied from the shape of data, as in Concat(Shape(data, end=2), [height, width]).
int64_t count_sizes_copied_from_shape(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& sizes) {
    const auto concat = ov::as_type_ptr<v0::Concat>(sizes.get_node_shared_ptr());
    const auto slice = concat ? ov::as_type_ptr<v8::Slice>(concat->get_input_node_shared_ptr(0)) : nullptr;
    if (!slice || slice->get_output_partial_shape(0).is_dynamic() ||
        !ov::is_type<v3::ShapeOf>(slice->get_input_node_ptr(0)) ||
        slice->get_input_node_ptr(0)->input_value(0) != data) {
        return 0;
    }
    const auto start = ov::util::get_constant_from_source(slice->input_value(1));
    const auto step = ov::util::get_constant_from_source(slice->input_value(3));
    const auto copied_from_start = start && step && start->cast_vector<int64_t>() == std::vector<int64_t>{0} &&
                                   step->cast_vector<int64_t>() == std::vector<int64_t>{1};
    return copied_from_start ? slice->get_output_partial_shape(0)[0].get_length() : 0;
}

// BILINEAR_PILLOW takes exactly two axes, so the other sizes can be dropped only if they are proven to resize nothing.
bool resizes_only_last_two_dims(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& sizes) {
    const auto& data_shape = data.get_partial_shape();
    ov::PartialShape target_shape;
    if (!ov::util::evaluate_as_partial_shape(sizes, target_shape) || target_shape.size() != data_shape.size()) {
        return false;
    }
    const auto leading_dims = data_shape.rank().get_length() - 2;
    for (auto i = count_sizes_copied_from_shape(data, sizes); i < leading_dims; ++i) {
        if (data_shape[i].is_dynamic() || target_shape[i] != data_shape[i]) {
            return false;
        }
    }
    return true;
}

// Without downscaling, antialias changes nothing, so LINEAR_ONNX is kept. The sizes end with height and width whether
// or not they include the leading dimensions.
bool may_downscale(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& sizes) {
    const auto& data_shape = data.get_partial_shape();
    ov::PartialShape target_shape;
    if (!ov::util::evaluate_as_partial_shape(sizes, target_shape) || target_shape.size() < 2) {
        return true;
    }
    const auto may_shrink = [](const ov::Dimension& source, const ov::Dimension& target) {
        return source.is_dynamic() || target.get_min_length() < source.get_length();
    };
    return may_shrink(data_shape[-2], target_shape[-2]) || may_shrink(data_shape[-1], target_shape[-1]);
}

// BILINEAR_PILLOW rounds integers after each axis. ONNX rounds only the final result, with ties to even.
std::shared_ptr<ov::Node> resize_integer_in_f32(const ov::Output<ov::Node>& data,
                                                const ov::Output<ov::Node>& sizes,
                                                const ov::Output<ov::Node>& axes,
                                                const InterpolateAttrs& attrs) {
    const auto real_data = std::make_shared<v0::Convert>(data, ov::element::f32);
    const auto resized = std::make_shared<v11::Interpolate>(real_data, sizes, axes, attrs);
    const auto rounded = std::make_shared<v5::Round>(resized, v5::Round::RoundMode::HALF_TO_EVEN);
    const auto result = std::make_shared<v0::Convert>(rounded, data.get_element_type());
    // Lower precisions cannot represent all the integers that f32 can.
    for (const auto& op : ov::NodeVector{real_data, resized, rounded, result}) {
        ov::disable_conversion(op, ov::element::f16);
        ov::disable_conversion(op, ov::element::bf16);
    }
    return result;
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

    if (data_rank.is_static() && data_rank.get_length() >= 2 && is_bilinear_pillow_compatible(node, attrs) &&
        may_downscale(data, scale_or_sizes)) {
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
    const auto& data_type = data.get_element_type();
    if (attrs.mode == InterpolateMode::BILINEAR_PILLOW && data_type.is_static() && data_type.is_integral_number()) {
        return {resize_integer_in_f32(data, scale_or_sizes, axes, attrs)};
    }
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
