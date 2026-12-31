// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_maxpool_downgrade.hpp"

#include <cstdint>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

using ov::pass::pattern::Matcher;
using ov::pass::pattern::wrap_type;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
namespace v14 = ov::op::v14;

ov::pass::ConvertMaxPool8ToMaxPool1::ConvertMaxPool8ToMaxPool1() {
    MATCHER_SCOPE(ConvertMaxPool8ToMaxPool1);

    auto maxpool_v8_pattern = wrap_type<v8::MaxPool>();

    matcher_pass_callback callback = [=](Matcher& m) {
        auto maxpool_v8_node = ov::as_type_ptr<v8::MaxPool>(m.get_match_root());

        if (!maxpool_v8_node || maxpool_v8_node->get_output_target_inputs(1).size() != 0)
            return false;

        for (auto dilation : maxpool_v8_node->get_dilations())
            if (dilation != 1)
                return false;

        auto maxpool_v1_node = std::make_shared<v1::MaxPool>(maxpool_v8_node->input_value(0),
                                                             maxpool_v8_node->get_strides(),
                                                             maxpool_v8_node->get_pads_begin(),
                                                             maxpool_v8_node->get_pads_end(),
                                                             maxpool_v8_node->get_kernel(),
                                                             maxpool_v8_node->get_rounding_type(),
                                                             maxpool_v8_node->get_auto_pad());

        maxpool_v1_node->set_friendly_name(maxpool_v8_node->get_friendly_name());
        maxpool_v8_node->output(0).replace(maxpool_v1_node->output(0));
        ov::copy_runtime_info(maxpool_v8_node, maxpool_v1_node);
        maxpool_v8_node->clear_control_dependencies();

        return true;
    };

    auto m = std::make_shared<Matcher>(maxpool_v8_pattern, matcher_name);
    register_matcher(m, callback);
}

ov::pass::ConvertMaxPool14ToMaxPool8::ConvertMaxPool14ToMaxPool8() {
    MATCHER_SCOPE(ConvertMaxPool14ToMaxPool8);
    const auto max_pool_v14_pattern = wrap_type<v14::MaxPool>();

    const matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto max_pool_v14 = ov::as_type_ptr<v14::MaxPool>(m.get_match_root());
        if (!max_pool_v14 || transformation_callback(max_pool_v14)) {
            return false;
        }

        const auto rounding_type_v14 = max_pool_v14->get_rounding_type();
        const auto rounding_type_v8 =
            rounding_type_v14 == ov::op::RoundingType::CEIL_TORCH ? ov::op::RoundingType::CEIL : rounding_type_v14;
        const auto input = max_pool_v14->input_value(0);
        const auto auto_pad = max_pool_v14->get_auto_pad();

        NodeRegistry node_registry;
        const auto max_pool_v8 = node_registry.make<v8::MaxPool>(input,
                                                                 max_pool_v14->get_strides(),
                                                                 max_pool_v14->get_dilations(),
                                                                 max_pool_v14->get_pads_begin(),
                                                                 max_pool_v14->get_pads_end(),
                                                                 max_pool_v14->get_kernel(),
                                                                 rounding_type_v8,
                                                                 auto_pad,
                                                                 max_pool_v14->get_index_element_type(),
                                                                 max_pool_v14->get_axis());

        ov::Output<ov::Node> values_out = max_pool_v8->output(0);
        ov::Output<ov::Node> indices_out = max_pool_v8->output(1);
        bool sliced = false;

        if (rounding_type_v14 == ov::op::RoundingType::CEIL_TORCH) {
            // Unlike CEIL_TORCH, CEIL keeps a last window starting in the right padding; slice it off.
            const auto& kernel = max_pool_v14->get_kernel();
            const auto& strides = max_pool_v14->get_strides();
            const auto& dilations = max_pool_v14->get_dilations();
            const auto& pads_begin = max_pool_v14->get_pads_begin();
            const auto& pads_end = max_pool_v14->get_pads_end();
            const auto& shape_in = input.get_partial_shape();
            const auto& shape_v14 = max_pool_v14->get_output_partial_shape(0);
            const auto& shape_v8 = max_pool_v8->get_output_partial_shape(0);
            const auto spatial = kernel.size();

            std::vector<int64_t> axes, offsets, steps, stops;
            bool static_stops = true;

            for (size_t i = 0; i < spatial; ++i) {
                const auto axis = static_cast<int64_t>(2 + i);
                const bool is_static = shape_in.rank().is_static() && shape_v14.rank().is_static() &&
                                       shape_v8.rank().is_static() && shape_in[axis].is_static() &&
                                       shape_v14[axis].is_static() && shape_v8[axis].is_static();
                if (is_static) {
                    const auto out_v14 = shape_v14[axis].get_length();
                    const auto out_v8 = shape_v8[axis].get_length();
                    if (out_v14 < out_v8) {
                        stops.push_back(out_v14);
                        // Makes the runtime bound below evaluate to the exact static extent.
                        offsets.push_back(out_v14 - shape_in[axis].get_length());
                        steps.push_back(1);
                        axes.push_back(axis);
                    }
                    continue;
                }

                const auto dilation = dilations.empty() ? size_t{1} : dilations[i];
                const auto kernel_dilated = (kernel[i] - 1) * dilation + 1;
                if (auto_pad == ov::op::PadType::EXPLICIT) {
                    if (pads_end[i] >= kernel_dilated) {
                        // With pads_end >= kernel_dilated, CEIL always adds one extra window.
                        stops.push_back(-1);
                        offsets.push_back(
                            static_cast<int64_t>(pads_begin[i] + (pads_end[i] - kernel_dilated) + strides[i] - 1));
                        steps.push_back(static_cast<int64_t>(strides[i]));
                        axes.push_back(axis);
                    } else if (pads_end[i] + strides[i] > kernel_dilated) {
                        static_stops = false;
                        offsets.push_back(static_cast<int64_t>(pads_begin[i] + strides[i] - 1));
                        steps.push_back(static_cast<int64_t>(strides[i]));
                        axes.push_back(axis);
                    }
                } else if (strides[i] > kernel_dilated) {
                    // For VALID and SAME_UPPER/SAME_LOWER, CEIL_TORCH yields ceil(L / stride).
                    static_stops = false;
                    offsets.push_back(static_cast<int64_t>(strides[i] - 1));
                    steps.push_back(static_cast<int64_t>(strides[i]));
                    axes.push_back(axis);
                }
            }

            const bool values_used = !max_pool_v14->get_output_target_inputs(0).empty();
            const bool indices_used = !max_pool_v14->get_output_target_inputs(1).empty();
            if (!axes.empty() && (values_used || indices_used)) {
                const auto axes_node = node_registry.make<v0::Constant>(element::i64, Shape{axes.size()}, axes);
                ov::Output<ov::Node> stop;
                if (static_stops) {
                    stop = node_registry.make<v0::Constant>(element::i64, Shape{stops.size()}, stops);
                } else {
                    const auto shape = node_registry.make<v3::ShapeOf>(input, element::i64);
                    const auto zero = node_registry.make<v0::Constant>(element::i64, Shape{}, 0);
                    const auto lengths = node_registry.make<v8::Gather>(shape, axes_node, zero);
                    const auto offsets_node =
                        node_registry.make<v0::Constant>(element::i64, Shape{offsets.size()}, offsets);
                    const auto shifted = node_registry.make<v1::Add>(lengths, offsets_node);
                    const auto steps_node = node_registry.make<v0::Constant>(element::i64, Shape{steps.size()}, steps);
                    stop = node_registry.make<v1::Divide>(shifted, steps_node);
                }
                const auto start = node_registry.make<v0::Constant>(element::i64, Shape{axes.size()}, 0);
                const auto step = node_registry.make<v0::Constant>(element::i64, Shape{axes.size()}, 1);

                if (values_used) {
                    values_out = node_registry.make<v8::Slice>(max_pool_v8->output(0), start, stop, step, axes_node);
                }
                if (indices_used) {
                    indices_out = node_registry.make<v8::Slice>(max_pool_v8->output(1), start, stop, step, axes_node);
                }
                sliced = true;
            }
        }

        const auto& orig_name = max_pool_v14->get_friendly_name();
        if (!sliced) {
            max_pool_v8->set_friendly_name(orig_name);
        } else if (values_out.get_node() != max_pool_v8.get() && indices_out.get_node() != max_pool_v8.get()) {
            values_out.get_node()->set_friendly_name(orig_name + ".0");
            indices_out.get_node()->set_friendly_name(orig_name + ".1");
        } else if (values_out.get_node() != max_pool_v8.get()) {
            values_out.get_node()->set_friendly_name(orig_name);
        } else {
            indices_out.get_node()->set_friendly_name(orig_name);
        }

        copy_runtime_info(max_pool_v14, node_registry.get());
        replace_node(max_pool_v14, {values_out, indices_out});
        max_pool_v14->clear_control_dependencies();
        return true;
    };

    auto m = std::make_shared<Matcher>(max_pool_v14_pattern, matcher_name);
    register_matcher(m, callback);
}
