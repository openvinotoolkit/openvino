// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pass/keep_activations_in_f32.hpp"

#include <string>
#include <unordered_set>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::frontend::gguf::pass {

bool KeepActivationsInF32::requested(const std::shared_ptr<ov::Model>& model) {
    const std::vector<std::string> path{"gguf_mmproj", "vision.activation_precision"};
    return model->has_rt_info(path) && model->get_rt_info<std::string>(path) == "f32";
}

void KeepActivationsInF32::mark(const std::shared_ptr<ov::Model>& model) {
    std::unordered_set<const ov::Node*> dependent;
    for (const auto& node : model->get_ordered_ops()) {
        bool depends = ov::is_type<ov::op::v0::Parameter>(node);
        for (const auto& input : node->input_values())
            depends = depends || dependent.count(input.get_node());
        if (!depends)
            continue;
        dependent.insert(node.get());
        if (ov::is_type<ov::op::v0::Parameter>(node) || ov::is_type<ov::op::v0::Result>(node))
            continue;
        for (const auto& output : node->outputs()) {
            if (output.get_element_type().is_real()) {
                ov::disable_conversion(node, ov::element::f16);
                break;
            }
        }
    }
}

bool KeepActivationsInF32::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(KeepActivationsInF32);
    if (requested(model))
        mark(model);
    return false;
}

}  // namespace ov::frontend::gguf::pass
