// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "remove_result_by_name.hpp"

#include <utility>

#include "openvino/cc/pass/itt.hpp"

namespace ov::npuw::bagel {

RemoveResultByName::RemoveResultByName(std::string tensor_name) : m_tensor_name(std::move(tensor_name)) {}

bool RemoveResultByName::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(RemoveResultByName);
    bool modified = false;
    const auto results = model->get_results();
    for (const auto& result : results) {
        if (result->input_value(0).get_names().count(m_tensor_name) > 0) {
            model->remove_result(result);
            modified = true;
        }
    }
    return modified;
}

}  // namespace ov::npuw::bagel
