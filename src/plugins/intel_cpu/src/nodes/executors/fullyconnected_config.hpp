// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <vector>

#include "config.h"
#include "executor_config.hpp"
#include "openvino/core/type/element_type.hpp"
#include "post_ops.hpp"

namespace ov::intel_cpu {

// @todo require explicit initialization of all the attributes?
struct FCAttrs {
    bool weightsNonTransposed = false;
    bool sparseWeights = false;
    uint64_t dynamicQuantizationGroupSize = 0;
    bool constantWeights = true;
    // Native fp8 static quantization in the FC (see Fp8ActivationQuantizationFC): q = fp8(src * scale) of type,
    // dequantized by dequantScale. Inactive when type is dynamic.
    struct Fp8StaticSrcQuantization {
        ov::element::Type type = ov::element::dynamic;
        float scale = 0.0F;
        float dequantScale = 0.0F;
    } fp8StaticSrcQuant;

    ov::intel_cpu::Config::ModelType modelType = ov::intel_cpu::Config::ModelType::Unknown;

    std::vector<float> dqScales;

    PostOps postOps;
};

using FCConfig = executor::Config<FCAttrs>;
}  // namespace ov::intel_cpu
