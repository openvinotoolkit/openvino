// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "output_new_kv_only.hpp"

#include <string>
#include <unordered_set>

#include "../bagel_utils.hpp"
#include "npuw/util.hpp"
#include "openvino/cc/pass/itt.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::npuw::bagel {

bool OutputNewKVOnly::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(OutputNewKVOnly);
    bool modified = false;
    for (const auto& result : model->get_results()) {
        auto out = result->input_value(0);
        if (!port_has_prefix(out, "present.")) {
            continue;
        }
        const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(out.get_node_shared_ptr());
        if (!concat || concat->get_input_size() != 2) {
            continue;
        }
        const auto& rank = concat->get_output_partial_shape(0).rank();
        if (rank.is_dynamic() || rank.get_length() != 4) {
            continue;
        }
        const auto axis = concat->get_axis() < 0 ? concat->get_axis() + 4 : concat->get_axis();
        if (axis != 2) {
            continue;
        }
        const auto past = concat->input_value(0);
        if (!ov::as_type_ptr<ov::op::v0::Parameter>(past.get_node_shared_ptr()) ||
            !port_has_prefix(past, "past_key_values.")) {
            continue;
        }
        auto new_kv = concat->input_value(1);
        if (port_has_prefix(new_kv, "present.")) {
            continue;
        }
        std::unordered_set<std::string> moved_names;
        std::unordered_set<std::string> kept_names;
        bool suffix_matches = true;
        for (const auto& name : out.get_names()) {
            if (ov::npuw::util::starts_with(name, "present.")) {
                if (!port_has_name(past, "past_key_values." + name.substr(8))) {
                    suffix_matches = false;
                    break;
                }
                moved_names.insert(name);
            } else {
                kept_names.insert(name);
            }
        }
        if (!suffix_matches || moved_names.empty()) {
            continue;
        }
        out.get_tensor().set_names(kept_names);
        new_kv.get_tensor().add_names(moved_names);
        result->input(0).replace_source_output(new_kv);
        result->validate_and_infer_types();
        modified = true;
    }
    return modified;
}

}  // namespace ov::npuw::bagel
