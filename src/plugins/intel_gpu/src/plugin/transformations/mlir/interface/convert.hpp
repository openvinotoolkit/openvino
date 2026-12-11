// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "intel_gpu/runtime/execution_config.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_gpu::mlir {

// Replaces the supported subgraphs of the model with MLIROp and starts the background compilation of
// each of them. 'config' is needed for the per-model ov::intel_gpu::mlir_patterns option and
// 'device_id' is the hardware device ID the programs are compiled for.
void transformMLIR(const std::shared_ptr<ov::Model>& model, const ExecutionConfig& config, uint32_t device_id);

// Weights types of GroupedMatMulCompressed supported by the MLIR path (ConvertGroupedMatMul)
const std::vector<ov::element::Type>& get_grouped_matmul_compressed_supported_weights_types();

}  // namespace ov::intel_gpu::mlir
