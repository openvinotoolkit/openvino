// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/pass/pass.hpp"

namespace ov::npuw {

// GPU workaround. Reshapes a PA subgraph assigned to a GPU to dynamic Q/K/V
// shapes, to maintain the internal shape inference contracts of the GPU, and
// reshapes the results back, so the ports keep their static shapes. Returns
// false for a model without such a PA op.
class GPUDynamicPATokens : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::GPUDynamicPATokens");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::npuw
