// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_rms.hpp"

#include "ov_ops/rms.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

#include <memory>
#include <utility>
#include <vector>

namespace ov::intel_gpu {

namespace {

std::shared_ptr<ov::pass::pattern::op::Or> make_const_or_convert_pattern() {
    using namespace ov::pass::pattern;
    return std::make_shared<ov::pass::pattern::op::Or>(ov::OutputVector{
        wrap_type<ov::op::v0::Constant>(),
        wrap_type<ov::op::v0::Convert>({wrap_type<ov::op::v0::Constant>()})
    });
}

bool is_constant_or_converted_constant(const std::shared_ptr<Node>& node) {
    if (ov::is_type<ov::op::v0::Constant>(node)) {
        return true;
    }

    const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node);
    return convert && ov::is_type<ov::op::v0::Constant>(convert->input_value(0).get_node_shared_ptr());
}

std::shared_ptr<ov::op::internal::RMS> as_fp32_rms_with_constant_scale(const ov::Output<Node>& output) {
    auto rms = ov::as_type_ptr<ov::op::internal::RMS>(output.get_node_shared_ptr());
    if (!rms || rms->get_output_element_type(0) != element::f32 || rms->get_input_size() < 2 ||
        !is_constant_or_converted_constant(rms->input_value(1).get_node_shared_ptr())) {
        return nullptr;
    }
    return rms;
}

bool is_shape_op(const std::shared_ptr<Node>& node) {
    return ov::is_type_any_of<ov::op::v1::Reshape, ov::op::v0::Squeeze, ov::op::v0::Unsqueeze>(node);
}

bool is_row_gather(const std::shared_ptr<ov::op::v8::Gather>& gather) {
    const auto axis = ov::as_type_ptr<ov::op::v0::Constant>(gather->input_value(2).get_node_shared_ptr());
    if (!axis) {
        return false;
    }

    const auto axes = axis->cast_vector<int64_t>();
    return axes.size() == 1 && axes[0] == 0 && gather->get_batch_dims() == 0;
}

ov::Output<Node> unwrap_shape_ops(ov::Output<Node> output, std::vector<std::shared_ptr<Node>>& shape_ops) {
    while (is_shape_op(output.get_node_shared_ptr())) {
        const auto node = output.get_node_shared_ptr();
        shape_ops.push_back(node);
        output = node->input_value(0);
    }
    return output;
}

void disable_fp16_conversion(const std::vector<std::shared_ptr<Node>>& nodes) {
    for (const auto& node : nodes) {
        ov::disable_conversion(node, element::f16);
    }
}

}  // namespace

DisableFP16CompForGemma3RMSPattern::DisableFP16CompForGemma3RMSPattern() {
    using namespace ov::pass::pattern;

    auto const_or_convert = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{
        wrap_type<ov::op::v0::Constant>(),
        wrap_type<ov::op::v0::Convert>({wrap_type<ov::op::v0::Constant>()})
    });
    auto add_m = wrap_type<ov::op::v1::Add>({any_input(), any_input()}, type_matches(element::f32));
    auto rms_post_m = wrap_type<ov::op::internal::RMS>({any_input(), const_or_convert}, type_matches(element::f32));
    auto add_1_m = wrap_type<ov::op::v1::Add>({add_m, rms_post_m}, type_matches(element::f32));
    auto rms_m = wrap_type<ov::op::internal::RMS>({add_1_m, const_or_convert}, type_matches(element::f32));

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto rms = ov::as_type_ptr<ov::op::internal::RMS>(pattern_map.at(rms_m).get_node_shared_ptr());
        if (!rms || transformation_callback(rms)) {
            return false;
        }

        auto rms_post = pattern_map.at(rms_post_m).get_node_shared_ptr();
        if (rms_post) {
            ov::disable_conversion(rms_post, element::f16);
        }

        ov::disable_conversion(rms, element::f16);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(rms_m, "DisableFP16CompForGemma3RMSPattern");
    this->register_matcher(m, callback);
}

DisableFP16CompForGemma3RMSGatherPattern::DisableFP16CompForGemma3RMSGatherPattern() {
    using namespace ov::pass::pattern;

    auto gather_root_scale = make_const_or_convert_pattern();
    auto final_residual_add_m = wrap_type<ov::op::v1::Add>(
        {any_input(), any_input()}, type_matches(element::f32));
    auto gather_topology_root = wrap_type<ov::op::internal::RMS>(
        {final_residual_add_m, gather_root_scale}, type_matches(element::f32));

    ov::matcher_pass_callback gather_callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto final_rms = ov::as_type_ptr<ov::op::internal::RMS>(m.get_match_root());
        if (!final_rms || transformation_callback(final_rms)) {
            return false;
        }

        const auto final_residual_add =
            ov::as_type_ptr<ov::op::v1::Add>(pattern_map.at(final_residual_add_m).get_node_shared_ptr());
        if (!final_residual_add) {
            return false;
        }

        std::shared_ptr<ov::op::v8::Gather> gather;
        std::shared_ptr<ov::op::internal::RMS> attention_post_rms;
        std::vector<std::shared_ptr<Node>> gather_output_shape_ops;
        for (size_t input_idx = 0; input_idx < final_residual_add->get_input_size(); ++input_idx) {
            std::vector<std::shared_ptr<Node>> shape_ops;
            const auto source = unwrap_shape_ops(final_residual_add->input_value(input_idx), shape_ops);
            auto source_node = source.get_node_shared_ptr();
            if (auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(source_node)) {
                if (gather) {
                    return false;
                }
                gather = gather_node;
                gather_output_shape_ops = std::move(shape_ops);
            } else if (shape_ops.empty()) {
                auto rms_node = as_fp32_rms_with_constant_scale(source);
                if (!rms_node || attention_post_rms) {
                    return false;
                }
                attention_post_rms = rms_node;
            } else {
                return false;
            }
        }

        if (!gather || !attention_post_rms || gather->get_output_element_type(0) != element::f32 ||
            gather->get_input_element_type(0) != element::f32 || !is_row_gather(gather)) {
            return false;
        }

        std::vector<std::shared_ptr<Node>> gather_data_shape_ops;
        const auto previous_residual_output = unwrap_shape_ops(gather->input_value(0), gather_data_shape_ops);
        const auto previous_residual_add =
            ov::as_type_ptr<ov::op::v1::Add>(previous_residual_output.get_node_shared_ptr());
        if (!previous_residual_add || previous_residual_add->get_output_element_type(0) != element::f32) {
            return false;
        }

        std::shared_ptr<ov::op::internal::RMS> previous_rms;
        std::shared_ptr<ov::op::v1::Add> previous_add;
        for (size_t input_idx = 0; input_idx < previous_residual_add->get_input_size(); ++input_idx) {
            const auto source = previous_residual_add->input_value(input_idx);
            auto source_node = source.get_node_shared_ptr();
            if (auto rms_node = as_fp32_rms_with_constant_scale(source)) {
                if (previous_rms) {
                    return false;
                }
                previous_rms = rms_node;
            } else if (auto add_node = ov::as_type_ptr<ov::op::v1::Add>(source_node)) {
                if (previous_add || add_node->get_output_element_type(0) != element::f32) {
                    return false;
                }
                previous_add = add_node;
            } else {
                return false;
            }
        }

        if (!previous_rms || !previous_add) {
            return false;
        }

        std::vector<std::shared_ptr<Node>> protected_nodes{
            previous_rms,
            previous_add,
            previous_residual_add,
            gather,
            attention_post_rms,
            final_residual_add,
            final_rms
        };
        protected_nodes.insert(protected_nodes.end(), gather_data_shape_ops.begin(), gather_data_shape_ops.end());
        protected_nodes.insert(protected_nodes.end(), gather_output_shape_ops.begin(), gather_output_shape_ops.end());
        for (const auto& node : protected_nodes) {
            if (node->get_output_element_type(0) != element::f32) {
                return false;
            }
        }
        disable_fp16_conversion(protected_nodes);
        return true;
    };

    auto gather_matcher = std::make_shared<ov::pass::pattern::Matcher>(
        gather_topology_root, "DisableFP16CompForGemma3RMSGatherPattern");
    this->register_matcher(gather_matcher, gather_callback);
}

}  // namespace ov::intel_gpu
