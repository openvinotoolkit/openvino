// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "conv2d_utils.hpp"
#include "openvino/frontend/paddle/node_context.hpp"
#include "openvino/opsets/opset6.hpp"

namespace ov::frontend::paddle::op {
namespace {
std::vector<int32_t> get_ints(const NodeContext& node, const std::string& name) {
    try {
        return node.has_attribute(name) ? node.get_attribute<std::vector<int32_t>>(name) : std::vector<int32_t>{};
    } catch (const ov::Exception&) {
        // A tensor output_size is stored as a VAR attribute, which the decoder
        // cannot read. Keep the previous behavior and use the default size.
        return {};
    }
}

std::shared_ptr<Node> make_conv_transpose(const Output<Node>& data,
                                          const Output<Node>& filters,
                                          const Output<Node>& output_shape,
                                          int32_t groups,
                                          const Strides& strides,
                                          const CoordinateDiff& pads_begin,
                                          const CoordinateDiff& pads_end,
                                          const Strides& dilations,
                                          ov::op::PadType auto_pad,
                                          const CoordinateDiff& output_padding) {
    if (groups > 1) {
        const auto reshaped_filters = get_reshaped_filter(filters, groups);
        if (output_shape.get_node())
            return std::make_shared<opset6::GroupConvolutionBackpropData>(data,
                                                                          reshaped_filters,
                                                                          output_shape,
                                                                          strides,
                                                                          pads_begin,
                                                                          pads_end,
                                                                          dilations,
                                                                          auto_pad,
                                                                          output_padding);
        return std::make_shared<opset6::GroupConvolutionBackpropData>(data,
                                                                      reshaped_filters,
                                                                      strides,
                                                                      pads_begin,
                                                                      pads_end,
                                                                      dilations,
                                                                      auto_pad,
                                                                      output_padding);
    }
    if (output_shape.get_node())
        return std::make_shared<opset6::ConvolutionBackpropData>(data,
                                                                 filters,
                                                                 output_shape,
                                                                 strides,
                                                                 pads_begin,
                                                                 pads_end,
                                                                 dilations,
                                                                 auto_pad,
                                                                 output_padding);
    return std::make_shared<opset6::ConvolutionBackpropData>(data,
                                                             filters,
                                                             strides,
                                                             pads_begin,
                                                             pads_end,
                                                             dilations,
                                                             auto_pad,
                                                             output_padding);
}
}  // namespace

NamedOutputs conv2d_transpose(const NodeContext& node) {
    const auto data = node.get_input("Input");
    const auto filters = node.get_input("Filter");

    const auto strides_attr = node.get_attribute<std::vector<int32_t>>("strides");
    const auto dilations_attr = node.get_attribute<std::vector<int32_t>>("dilations");
    const Strides strides(strides_attr.begin(), strides_attr.end());
    const Strides dilations(dilations_attr.begin(), dilations_attr.end());
    const auto auto_pad = get_auto_pad(node);
    const auto pads = get_pads(node);
    const auto groups = node.get_attribute<int32_t>("groups");
    const auto data_format = node.get_attribute<std::string>("data_format");
    // TODO Support Other data layout #55423
    PADDLE_OP_CHECK(node, data_format == "NCHW", "conv2d_transpose only supports NCHW now");

    // output_size picks the output spatial size. output_padding adds rows and
    // columns at the end. Paddle accepts at most one of them.
    const auto output_size = get_ints(node, "output_size");
    const auto output_padding_attr = get_ints(node, "output_padding");
    const auto num_spatial = strides.size();
    PADDLE_OP_CHECK(node,
                    output_size.empty() || output_size.size() == num_spatial,
                    "conv2d_transpose output_size must have one value per spatial axis");
    PADDLE_OP_CHECK(node,
                    output_padding_attr.empty() || output_padding_attr.size() == num_spatial,
                    "conv2d_transpose output_padding must have one value per spatial axis");
    CoordinateDiff output_padding(num_spatial, 0);
    if (!output_padding_attr.empty())
        output_padding.assign(output_padding_attr.begin(), output_padding_attr.end());

    Output<Node> output_shape;
    if (!output_size.empty()) {
        // Paddle places the extra rows and columns at the end, which is what
        // output_padding does, so convert output_size to output_padding when the
        // default output size is known. SAME padding depends on the output size,
        // and dynamic spatial dims leave the default unknown, so pass output_size
        // as the output_shape input in those cases.
        const bool same = auto_pad == ov::op::PadType::SAME_UPPER || auto_pad == ov::op::PadType::SAME_LOWER;
        PartialShape default_shape = PartialShape::dynamic();
        if (!same) {
            default_shape = make_conv_transpose(data,
                                                filters,
                                                {},
                                                groups,
                                                strides,
                                                pads.first,
                                                pads.second,
                                                dilations,
                                                auto_pad,
                                                output_padding)
                                ->get_output_partial_shape(0);
        }
        bool known = default_shape.rank().is_static();
        for (size_t i = 0; known && i < num_spatial; ++i)
            known = default_shape[i + 2].is_static();
        if (known) {
            for (size_t i = 0; i < num_spatial; ++i) {
                output_padding[i] = output_size[i] - default_shape[i + 2].get_length();
                PADDLE_OP_CHECK(node,
                                output_padding[i] >= 0,
                                "conv2d_transpose output_size is smaller than the computed output size");
            }
        } else {
            output_shape = opset6::Constant::create(element::i64,
                                                    Shape{num_spatial},
                                                    std::vector<int64_t>(output_size.begin(), output_size.end()));
        }
    }
    const auto conv = make_conv_transpose(data,
                                          filters,
                                          output_shape,
                                          groups,
                                          strides,
                                          pads.first,
                                          pads.second,
                                          dilations,
                                          auto_pad,
                                          output_padding);
    return node.default_single_output_mapping({conv}, {"Output"});
}

}  // namespace ov::frontend::paddle::op
