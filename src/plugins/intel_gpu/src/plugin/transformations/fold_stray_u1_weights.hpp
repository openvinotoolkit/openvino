// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/pass/pass.hpp"

namespace ov::intel_gpu {

/// Let ConstantFolding turn binary weights without a u1 kernel into f16.
/// Only GatherMatmulCompressed reads u1 weights directly. The decompression of every other u1 consumer
/// (a dense MatMul / FullyConnected) is unmarked, also when an expert shares the same constant.
class FoldStrayU1Weights : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("FoldStrayU1Weights");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::intel_gpu
