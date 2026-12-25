// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"

namespace ov::npuw::bagel {

/**
 * @brief Redirects present KV Result nodes from Concat(past_kv, new_kv) to new_kv alone.
 *
 * Matches 4D axis-2 Concat ops feeding a Result whose tensor carries "present.<suffix>" names
 * where input 0 is a Parameter carrying the matching "past_key_values.<suffix>" names, and
 * moves the "present.*" tensor names onto the new KV output (input 1).
 */
class OutputNewKVOnly : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::bagel::OutputNewKVOnly");
    OutputNewKVOnly() = default;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::npuw::bagel
