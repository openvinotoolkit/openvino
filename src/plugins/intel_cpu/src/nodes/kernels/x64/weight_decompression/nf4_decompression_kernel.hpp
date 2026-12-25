// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "weight_decompression_kernel.hpp"

namespace ov::intel_cpu {

std::shared_ptr<WeightDecompressionKernel> createNf4DecompressionKernel(const WeightDecompConfig& cfg);

}  // namespace ov::intel_cpu
