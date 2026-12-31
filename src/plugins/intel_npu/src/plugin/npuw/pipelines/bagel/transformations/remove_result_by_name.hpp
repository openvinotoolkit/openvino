// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

#include "openvino/pass/pass.hpp"

namespace ov::npuw::bagel {

/**
 * @brief Removes model Result nodes whose input tensor carries a given name (e.g. "logits").
 */
class RemoveResultByName : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::bagel::RemoveResultByName");
    explicit RemoveResultByName(std::string tensor_name);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    std::string m_tensor_name;
};

}  // namespace ov::npuw::bagel
