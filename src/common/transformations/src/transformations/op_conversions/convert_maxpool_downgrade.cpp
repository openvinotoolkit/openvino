// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_maxpool_downgrade.hpp"

#include <algorithm>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

using ov::pass::pattern::Matcher;
using ov::pass::pattern::wrap_type;

namespace v1 = ov::op::v1;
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
        auto rounding = max_pool_v14->get_rounding_type();
        auto auto_pad = max_pool_v14->get_auto_pad();
        auto pads_end = max_pool_v14->get_pads_end();
        const auto& strides = max_pool_v14->get_strides();
        const auto& dilations = max_pool_v14->get_dilations();
        const auto& kernel = max_pool_v14->get_kernel();

        if (rounding == op::RoundingType::CEIL_TORCH) {
            rounding = op::RoundingType::FLOOR;
            // SAME already sets the output size. For VALID and EXPLICIT, use native padding so
            // the second output still indexes the original input, even with nonzero pads_begin.
            if (auto_pad == op::PadType::VALID || auto_pad == op::PadType::EXPLICIT) {
                auto_pad = op::PadType::EXPLICIT;
                for (size_t i = 0; i < pads_end.size(); ++i) {
                    // Adding stride - 1 turns floor division into ceil division. Limiting the end pad
                    // to effective_kernel - 1 keeps the last window's start inside the input.
                    const auto dilation = dilations.empty() ? 1 : dilations[i];
                    const auto max_pad = (kernel[i] - 1) * dilation;
                    if (pads_end[i] > max_pad) {
                        // The last window always starts in padding. CEIL_TORCH drops exactly one.
                        --pads_end[i];
                    } else {
                        pads_end[i] += std::min(strides[i] - 1, max_pad - pads_end[i]);
                    }
                }
            }
        }

        const auto max_pool_v8 = std::make_shared<v8::MaxPool>(max_pool_v14->input_value(0),
                                                               strides,
                                                               dilations,
                                                               max_pool_v14->get_pads_begin(),
                                                               pads_end,
                                                               kernel,
                                                               rounding,
                                                               auto_pad,
                                                               max_pool_v14->get_index_element_type(),
                                                               max_pool_v14->get_axis());
        copy_runtime_info(max_pool_v14, max_pool_v8);
        max_pool_v8->set_friendly_name(max_pool_v14->get_friendly_name());
        replace_node(max_pool_v14, max_pool_v8);
        max_pool_v14->clear_control_dependencies();
        return true;
    };

    auto m = std::make_shared<Matcher>(max_pool_v14_pattern, matcher_name);
    register_matcher(m, callback);
}
