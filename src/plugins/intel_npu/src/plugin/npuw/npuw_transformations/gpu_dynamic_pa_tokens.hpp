// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/pass/pass.hpp"

namespace ov::npuw {

// GPU workaround, to go when the GPU PA op sizes its buffers at execution.
//
// A GPU builds a PagedAttention op only with a dynamic token count, as the CB
// pipeline's model has it. With a fixed one the output of the op is static, so
// the GPU allocates the internal buffers of the op while it builds the
// network, and sizes them from the value of max_context_len. That is an input:
// it has no value before the first infer, and compile_model() throws.
//
// Gives the queries, keys and values of every PA op a dynamic token count where
// they are model inputs, as in the PA blocks NPUW cuts out of a variant, and
// reshapes the results back, so the ports keep their static shapes. Returns
// false for a model without such a PA op.
class GPUDynamicPATokens : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::GPUDynamicPATokens");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::npuw
