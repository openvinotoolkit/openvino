// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/prior_box.hpp"

#include "default_opset.hpp"
#include "openvino/frontend/paddle/node_context.hpp"

namespace ov::frontend::paddle::op {
using namespace default_opset;
using namespace element;
namespace detail {
namespace {
std::shared_ptr<StridedSlice> make_slice(const std::shared_ptr<ov::Node>& node, int64_t start, int64_t end) {
    return std::make_shared<StridedSlice>(node,
                                          Constant::create(i64, Shape{1}, std::vector<int64_t>{start}),
                                          Constant::create(i64, Shape{1}, std::vector<int64_t>{end}),
                                          std::vector<int64_t>{0},   // begin mask
                                          std::vector<int64_t>{0});  // end mask
}
}  // namespace
}  // namespace detail
NamedOutputs prior_box(const NodeContext& node) {
    auto input = node.get_input("Input");
    auto Image = node.get_input("Image");
    const auto input_shape = std::make_shared<ShapeOf>(input);
    const auto Image_shape = std::make_shared<ShapeOf>(Image);
    const auto output_shape_slice = detail::make_slice(input_shape, 2, 4);
    const auto image_shape_slice = detail::make_slice(Image_shape, 2, 4);

    PriorBox::Attributes attrs;
    attrs.min_size = node.get_attribute<std::vector<float>>("min_sizes", {});
    attrs.max_size = node.get_attribute<std::vector<float>>("max_sizes", {});
    attrs.aspect_ratio = node.get_attribute<std::vector<float>>("aspect_ratios", {1.0f});
    attrs.flip = node.get_attribute<bool>("flip", false);
    const auto clip = node.get_attribute<bool>("clip", false);
    const auto step_w = node.get_attribute<float>("step_w", 0.f);
    const auto step_h = node.get_attribute<float>("step_h", 0.f);
    const auto automatic_steps = step_w == 0.f || step_h == 0.f;
    attrs.step = automatic_steps ? 0.f : step_w;
    attrs.min_max_aspect_ratios_order = node.get_attribute<bool>("min_max_aspect_ratios_order", false);

    attrs.offset = node.get_attribute<float>("offset", 0.5f);
    const auto adjust_automatic_offset = automatic_steps && attrs.offset != 0.5f;
    attrs.clip = clip && !adjust_automatic_offset;
    attrs.variance = node.get_attribute<std::vector<float>>("variances", {0.1f, 0.1f, 0.2f, 0.2f});

    const auto ov_prior_box_node = std::make_shared<PriorBox>(output_shape_slice, image_shape_slice, attrs);

    const auto split_axis_node = Constant::create(i64, ov::Shape{}, {0});
    const auto node_prior_box_split = std::make_shared<Split>(ov_prior_box_node, split_axis_node, 2);

    const auto node_boxes_origin = node_prior_box_split->output(0);
    const auto node_variances_origin = node_prior_box_split->output(1);

    const auto box_shape_suffix = Constant::create<int64_t>(i64, {2}, {-1, 4});
    const auto out_shape = std::make_shared<Concat>(NodeVector{output_shape_slice, box_shape_suffix}, 0);

    auto node_boxes_reshape = std::make_shared<Reshape>(node_boxes_origin, out_shape, true);
    const auto node_variances_reshape = std::make_shared<Reshape>(node_variances_origin, out_shape, true);

    auto boxes = node_boxes_reshape->output(0);
    if (adjust_automatic_offset) {
        // Automatic PriorBox steps use a half-cell offset. Apply Paddle's offset before clipping.
        const auto xyxy = Constant::create(i64, ov::Shape{4}, {1, 0, 1, 0});
        const auto xyxy_size = std::make_shared<Gather>(output_shape_slice, xyxy, split_axis_node);
        const auto offset = Constant::create(f32, ov::Shape{}, {attrs.offset - 0.5f});
        const auto correction = std::make_shared<Divide>(offset, std::make_shared<Convert>(xyxy_size, f32));
        boxes = std::make_shared<Add>(boxes, correction)->output(0);
        if (clip) {
            boxes = std::make_shared<Clamp>(boxes, 0.0, 1.0)->output(0);
        }
    } else if (!automatic_steps && step_w != step_h) {
        // The Y coordinates are the same across columns, so one column is enough for the height step.
        attrs.step = step_h;
        const auto layer_height = detail::make_slice(input_shape, 2, 3);
        const auto single_column = Constant::create(i64, ov::Shape{1}, {1});
        const auto column_shape = std::make_shared<Concat>(NodeVector{layer_height, single_column}, 0);
        const auto vertical_prior_box = std::make_shared<PriorBox>(column_shape, image_shape_slice, attrs);
        const auto vertical_split = std::make_shared<Split>(vertical_prior_box, split_axis_node, 2);
        const auto vertical_shape = std::make_shared<Concat>(NodeVector{column_shape, box_shape_suffix}, 0);
        const auto vertical_boxes = std::make_shared<Reshape>(vertical_split->output(0), vertical_shape, true);
        const auto vertical_coordinates = Constant::create(boolean, ov::Shape{4}, {0, 1, 0, 1});
        boxes = std::make_shared<Select>(vertical_coordinates, vertical_boxes, boxes)->output(0);
    }

    NamedOutputs outputs;
    outputs["Boxes"] = {boxes};
    outputs["Variances"] = {node_variances_reshape};
    return outputs;
}
}  // namespace ov::frontend::paddle::op
