// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scale_down_rms_residual_stream.hpp"

#include <algorithm>
#include <iterator>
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
    // Candidates: the FP16 data inputs of the RMS nodes and the outputs of the FP16 Adds downstream of them. The set is
    // fixed from here on, so no decision below depends on the order of the walk or on the changes to the graph.
    std::set<ov::Output<ov::Node>> candidates;
    std::vector<ov::Output<ov::Node>> pending;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::RMS>(node) && node->get_input_element_type(0) == ov::element::f16 && candidates.insert(node->input_value(0)).second) {
            pending.push_back(node->input_value(0));
        }
    }
    while (!pending.empty()) {
        const auto value = pending.back();
        pending.pop_back();
        for (const auto& input : value.get_target_inputs()) {
            auto* const consumer = input.get_node();
            if (is_f16_add(consumer) && candidates.insert(consumer->output(0)).second) {
                pending.push_back(consumer->output(0));
            }
        }
    }

    // A residual Add continues a stream from one of its inputs in `values`.
    const auto is_residual = [](const ov::Output<ov::Node>& value, const std::set<ov::Output<ov::Node>>& values) {
        if (!is_f16_add(value.get_node())) {
            return false;
        }
        const auto inputs = value.get_node()->input_values();
        return std::any_of(inputs.begin(), inputs.end(), [&values](const ov::Output<ov::Node>& input) {
            return values.count(input) != 0;
        });
    };
    // A candidate is kept as it is when it has a consumer other than an RMS (as data) or an Add, which would get another
    // value, or when it is a residual Add with a branch that is not a MatMul, as only a MatMul absorbs the Multiply.
    std::set<ov::Output<ov::Node>> kept;
    const auto keep = [&](const ov::Output<ov::Node>& value) {
        if (candidates.count(value) != 0 && kept.insert(value).second) {
            pending.push_back(value);
        }
    };
    const auto is_other_consumer = [](const ov::Input<ov::Node>& input) {
        return !is_f16_add(input.get_node()) && !is_norm_data(input);
    };
    const auto is_other_branch = [&candidates](const ov::Output<ov::Node>& input) {
        return candidates.count(input) == 0 && !ov::is_type<ov::op::v0::MatMul>(input.get_node());
    };
    for (const auto& value : candidates) {
        const auto consumers = value.get_target_inputs();
        const auto inputs = value.get_node()->input_values();
        const bool other_consumer = std::any_of(consumers.begin(), consumers.end(), is_other_consumer);
        const bool other_branch = is_residual(value, candidates) && std::any_of(inputs.begin(), inputs.end(), is_other_branch);
        if (other_consumer || other_branch) {
            keep(value);
        }
    }
    // The inputs of an Add are scaled together with it: when the Add or one of its inputs is kept, all inputs are. An Add
    // that only takes kept inputs can still be scaled, as a source.
    const auto keep_inputs = [&keep](const ov::Node* add) {
        for (const auto& input : add->input_values()) {
            keep(input);
        }
    };
    while (!pending.empty()) {
        const auto value = pending.back();
        pending.pop_back();
        if (is_f16_add(value.get_node())) {
            keep_inputs(value.get_node());
        }
        for (const auto& input : value.get_target_inputs()) {
            if (is_f16_add(input.get_node())) {
                keep_inputs(input.get_node());
            }
        }
    }
    std::set<ov::Output<ov::Node>> scalable;
    std::set_difference(candidates.begin(), candidates.end(), kept.begin(), kept.end(), std::inserter(scalable, scalable.end()));

    const auto scaled_down = [this](const ov::Output<ov::Node>& value) {
        const auto factor = ov::op::v0::Constant::create(value.get_element_type(), ov::Shape{}, {1.F / m_scale_factor});
        const auto multiply = std::make_shared<ov::op::v1::Multiply>(value, factor);
        multiply->set_friendly_name(value.get_node()->get_friendly_name() + "_scale_down");
        ov::copy_runtime_info(value.get_node_shared_ptr(), multiply);
        return multiply;
    };

    // A stream is a set of scalable values linked by Adds. Their consumers are RMS nodes and Adds of the same stream, and
    // the other inputs of its residual Adds are MatMuls.
    std::set<ov::Output<ov::Node>> visited;
    bool scaled = false;
    for (const auto& first : scalable) {
        if (visited.count(first) != 0) {
            continue;
        }
        std::vector<ov::Output<ov::Node>> stream;
        const auto add_to_stream = [&](const ov::Output<ov::Node>& value) {
            if (visited.insert(value).second) {
                stream.push_back(value);
            }
        };
        add_to_stream(first);

        std::vector<ov::Input<ov::Node>> branches;
        std::vector<ov::Output<ov::Node>> sources;
        std::vector<ov::op::internal::RMS*> norms;
        // The stream grows while it is walked.
        for (size_t i = 0; i < stream.size(); ++i) {
            const auto value = stream[i];
            for (const auto& input : value.get_target_inputs()) {
                auto* const consumer = input.get_node();
                if (is_f16_add(consumer)) {
                    add_to_stream(consumer->output(0));
                } else {
                    norms.push_back(ov::as_type<ov::op::internal::RMS>(consumer));
                }
            }
            if (!is_residual(value, scalable)) {
                sources.push_back(value);
                continue;
            }
            for (const auto& input : value.get_node()->inputs()) {
                const auto operand = input.get_source_output();
                if (scalable.count(operand) != 0) {
                    add_to_stream(operand);
                } else {
                    branches.push_back(input);
                }
            }
        }
        // Without a MatMul branch there is no residual stream to keep in range. Scaled, it would also have the same form
        // again, so each run would scale it once more.
        if (branches.empty()) {
            continue;
        }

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
        scaled = true;
    }
    return scaled;
}

}  // namespace ov::intel_gpu
