// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scale_down_rms_residual_stream.hpp"

#include <algorithm>
#include <memory>
#include <set>
#include <vector>

#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "ov_ops/rms.hpp"

namespace ov::intel_gpu {

namespace {

bool is_norm_data(const ov::Input<ov::Node>& input) {
    return input.get_index() == 0 && ov::is_type<ov::op::internal::RMS>(input.get_node());
}

bool is_f16_add(const ov::Node* node) {
    return ov::is_type<ov::op::v1::Add>(node) && node->get_output_element_type(0) == ov::element::f16;
}

}  // namespace

ScaleDownRMSResidualStream::ScaleDownRMSResidualStream(float scale_factor) : m_scale_factor(scale_factor) {}

bool ScaleDownRMSResidualStream::run_on_model(const std::shared_ptr<ov::Model>& model) {
    // Candidates: the FP16 data inputs of the RMS nodes and the outputs of the FP16 Adds downstream of them.
    std::set<ov::Output<ov::Node>> stream;
    std::vector<ov::Output<ov::Node>> pending;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::RMS>(node) && node->get_input_element_type(0) == ov::element::f16 && stream.insert(node->input_value(0)).second) {
            pending.push_back(node->input_value(0));
        }
    }
    while (!pending.empty()) {
        const auto value = pending.back();
        pending.pop_back();
        for (const auto& input : value.get_target_inputs()) {
            auto* const consumer = input.get_node();
            if (is_f16_add(consumer) && stream.insert(consumer->output(0)).second) {
                pending.push_back(consumer->output(0));
            }
        }
    }

    // A residual Add continues the stream from one of its inputs; any other stream value is a source.
    const auto is_residual = [&stream](const ov::Output<ov::Node>& value) {
        if (!is_f16_add(value.get_node())) {
            return false;
        }
        const auto inputs = value.get_node()->input_values();
        return std::any_of(inputs.begin(), inputs.end(), [&stream](const ov::Output<ov::Node>& input) {
            return stream.count(input) != 0;
        });
    };
    // Scaling leaves a value's consumers unchanged when each is an RMS (as data) or a residual Add. The other inputs of
    // a residual Add are scaled too, by a Multiply that a MatMul absorbs. A source is worth scaling only before an Add.
    const auto can_scale = [&](const ov::Output<ov::Node>& value) {
        bool feeds_add = false;
        for (const auto& input : value.get_target_inputs()) {
            auto* const consumer = input.get_node();
            if (is_f16_add(consumer) && stream.count(consumer->output(0)) != 0) {
                feeds_add = true;
            } else if (!is_norm_data(input)) {
                return false;
            }
        }
        if (!is_residual(value)) {
            return feeds_add;
        }
        const auto inputs = value.get_node()->input_values();
        return std::all_of(inputs.begin(), inputs.end(), [&stream](const ov::Output<ov::Node>& input) {
            return stream.count(input) != 0 || ov::is_type<ov::op::v0::MatMul>(input.get_node());
        });
    };
    // Dropping a value can leave the values it is computed from with a consumer outside the stream.
    for (bool changed = true; changed;) {
        changed = false;
        for (auto it = stream.begin(); it != stream.end();) {
            if (can_scale(*it)) {
                ++it;
            } else {
                it = stream.erase(it);
                changed = true;
            }
        }
    }

    // Collected before the graph changes, as the Multiplies would otherwise look like branches.
    std::vector<ov::Input<ov::Node>> branches;
    std::vector<ov::Output<ov::Node>> sources;
    std::vector<ov::op::internal::RMS*> norms;
    for (const auto& value : stream) {
        if (is_residual(value)) {
            for (const auto& input : value.get_node()->inputs()) {
                if (stream.count(input.get_source_output()) == 0) {
                    branches.push_back(input);
                }
            }
        } else {
            sources.push_back(value);
        }
        for (const auto& input : value.get_target_inputs()) {
            if (is_norm_data(input)) {
                norms.push_back(ov::as_type<ov::op::internal::RMS>(input.get_node()));
            }
        }
    }
    // A residual stream has MatMul branches. Without one, as on a second run, when they are Multiplies already, the
    // sources would be scaled again.
    if (branches.empty()) {
        return false;
    }

    const auto scaled_down = [this](const ov::Output<ov::Node>& value) {
        const auto factor = ov::op::v0::Constant::create(value.get_element_type(), ov::Shape{}, {1.F / m_scale_factor});
        const auto multiply = std::make_shared<ov::op::v1::Multiply>(value, factor);
        multiply->set_friendly_name(value.get_node()->get_friendly_name() + "_scale_down");
        ov::copy_runtime_info(value.get_node_shared_ptr(), multiply);
        return multiply;
    };
    for (auto& input : branches) {
        input.replace_source_output(scaled_down(input.get_source_output()));
    }
    for (const auto& source : sources) {
        const auto consumers = source.get_target_inputs();
        const auto multiply = scaled_down(source);
        for (auto input : consumers) {
            input.replace_source_output(multiply);
        }
    }
    // RMS(x / s) with epsilon / s^2 equals RMS(x).
    const auto epsilon_factor = static_cast<double>(m_scale_factor) * static_cast<double>(m_scale_factor);
    for (auto* const norm : norms) {
        norm->set_epsilon(norm->get_epsilon() / epsilon_factor);
    }
    return true;
}

}  // namespace ov::intel_gpu
