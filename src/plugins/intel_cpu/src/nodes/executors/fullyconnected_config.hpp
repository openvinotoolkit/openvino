// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "config.h"
#include "executor_config.hpp"
#include "post_ops.hpp"

namespace ov::intel_cpu {

inline constexpr size_t fcConv1x1WeightSizeLimit = 16U << 20;
inline constexpr size_t fcConv1x1MinWidth = 2;
inline constexpr size_t fcConv1x1MaxWidth = 3136;

inline bool fcConv1x1SupportsChannels(size_t inputChannels, size_t outputChannels) {
    return inputChannels >= 96 && inputChannels <= 4096 && outputChannels >= 96 && outputChannels <= inputChannels * 4;
}

// @todo require explicit initialization of all the attributes?
struct FCAttrs {
    bool weightsNonTransposed = false;
    bool sparseWeights = false;
    uint64_t dynamicQuantizationGroupSize = 0;
    bool constantWeights = true;

    ov::intel_cpu::Config::ModelType modelType = ov::intel_cpu::Config::ModelType::Unknown;

    std::vector<float> dqScales;

    PostOps postOps;
};

using FCConfig = executor::Config<FCAttrs>;
}  // namespace ov::intel_cpu
