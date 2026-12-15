// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <vector>

#include "config.h"
#include "executor_config.hpp"
#include "post_ops.hpp"

namespace ov::intel_cpu {

// @todo require explicit initialization of all the attributes?
struct FCAttrs {
    bool weightsNonTransposed = false;
    bool sparseWeights = false;
    uint64_t dynamicQuantizationGroupSize = 0;
    bool constantWeights = true;

    ov::intel_cpu::Config::ModelType modelType = ov::intel_cpu::Config::ModelType::Unknown;

    std::vector<float> dqScales;

    PostOps postOps;
    bool isDynamic = false;
};

using FCConfig = executor::Config<FCAttrs>;
}  // namespace ov::intel_cpu
