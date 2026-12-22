// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/pass.hpp"

namespace ov::npuw {

constexpr const char* NPUW_HFA_HOST_MASK_RT_KEY = "npuw_hfa_host_mask";
constexpr const char* NPUW_HFA_HOST_MASK_INPUT = "npuw_hfa_host_mask";

inline std::string hfa_host_mask_input_name(const ov::element::Type& dtype, size_t rows) {
    return std::string(NPUW_HFA_HOST_MASK_INPUT) + "_" + dtype.get_type_name() + "_r" + std::to_string(rows);
}

// Accept F1 indexed causal, F2 indexed causal with window bounds, F3 padded indexed causal,
// F4a/F4b triangle plus padding (F4b has a redundant lower bound), and F5 additive triangle plus padding.
// Shapes must be static. The attention_mask row must be binary; its zeros hide their columns.
// F2 with W > C is accepted as causal, as in the existing NPUW path. Unknown forms reject.
// The replacement Parameter must be bound to HostCausalMaskTensor and consumed by HFA.
// Host fill writes -65504 for hidden columns.
// Run only with NPUW_ATTN_HFA_HOST_MASK and NPUW_LLM_OPTIMIZE_V_TENSORS on.
// Returns true when at least one mask is replaced.
class ReplaceHFAHostMask : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::ReplaceHFAHostMask");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

    // Names of the model inputs that the last run connected to SDPA masks
    const std::vector<std::string>& host_mask_inputs() const {
        return m_host_mask_inputs;
    }

private:
    std::vector<std::string> m_host_mask_inputs;
};

bool has_hfa_host_mask(const std::shared_ptr<ov::Model>& model);

}  // namespace ov::npuw

namespace ov::npuw::detail {

// Match F1 indexed causal, F2 indexed causal with window bounds, F3 padded indexed causal,
// F4a/F4b triangle plus padding (F4b has a redundant lower bound), and F5 additive triangle plus padding.
// Require static shapes and a binary row. F2 with W > C is accepted as causal,
// as in the existing NPUW path. Unknown forms reject to avoid false acceptance.
// Replacement is valid only after SDPA conversion to HFA. Host fill writes -65504.
bool match_host_mask_template(const ov::Output<ov::Node>& mask,
                              const std::shared_ptr<ov::op::v0::Parameter>& row,
                              int64_t kind,
                              const ov::PartialShape& query_shape);

}  // namespace ov::npuw::detail
