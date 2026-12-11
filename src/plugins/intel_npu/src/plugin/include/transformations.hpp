// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>
#include <optional>

#include "intel_npu/config/config.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"

namespace intel_npu {

/**
 * @brief The BlockSize of the PagedAttention caches, the only one the NPU compiler accepts. The plugin gives it to the
 * caches it converts and publishes it in the runtime model rt_info (ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE).
 */
constexpr size_t PAGED_ATTENTION_BLOCK_SIZE = 64;

/**
 * @brief Decides whether a model with at least one dynamic non-batch dimension (bounded or unbounded) in its inputs
 * should be compiled with the 'HostCompile_Interpreter' compilation mode. Only the inputs are inspected, since the
 * output shapes of some models cannot be inferred. A model with a PagedAttention node is selected whatever its
 * dynamic dimensions are. Other models whose only dynamic input dimension is the batch, and models with any
 * dynamic-rank input, are rejected. This is a pure predicate: it does not read from or mutate any Config. The
 * caller is responsible for updating the config when this returns true.
 * @param model The OpenVINO model to inspect
 * @param compilerType The resolved compiler type
 * @param compilationModeSet Whether NPU_COMPILATION_MODE was already provided
 * @param dynamicShapeToStatic Whether the dynamic-shape-to-static conversion is requested
 * @return true if 'HostCompile_Interpreter' should be selected, false otherwise
 */
bool should_use_host_compile_interpreter(const std::shared_ptr<const ov::Model>& model,
                                         ov::intel_npu::CompilerType compilerType,
                                         bool compilationModeSet,
                                         bool dynamicShapeToStatic);

/**
 * @brief Checks whether the model has a PagedAttention node
 * @param model The OpenVINO model to inspect
 * @return true if at least one op of the model is a PagedAttention node
 */
bool has_paged_attention(const std::shared_ptr<const ov::Model>& model);

/**
 * @brief Gives the untyped key and value cache Parameters of every PagedAttention node the layout the NPU compiler
 * takes: f16, BlockSize 64, the key cache [NumBlocks, NumKVHeads, BlockSize, QKHeadSize] and the value cache
 * [NumBlocks, NumKVHeads, VHeadSize, BlockSize]. The cache shapes come from ConvertPagedAttnInputs, which reads the
 * head counts and head sizes from the rt_info of the PagedAttention node. Each PagedAttention node records both dims
 * orders in its user rt_info ("key_cache_dim_order", "value_cache_dim_order"), which reaches the compiler through the
 * serialized model. ConvertPagedAttnInputs marks the cache Parameters with keep_const_precision, so precision
 * conversion leaves them f16. A cache Parameter of a static element type was typed by the caller: its type, shape and
 * dims order rt_info are kept, and the compiler checks them.
 * @param model The OpenVINO model to inspect
 * @return The model itself if it has no untyped PagedAttention cache, otherwise a converted clone
 */
std::shared_ptr<const ov::Model> convert_paged_attention_inputs(const std::shared_ptr<const ov::Model>& model);

/**
 * @brief Finds the inputs a PagedAttention node writes into: the Parameters on its key cache and value cache ports.
 * @param model The OpenVINO model to inspect
 * @return The indices of those Parameters in the model inputs, in ascending order, each listed once
 */
std::vector<uint32_t> get_paged_attention_cache_inputs(const std::shared_ptr<const ov::Model>& model);

namespace batch_helpers {

/**
 * @brief Detects if shape contains dynamic dimensions other than the batch dimension
 * Plugin-side batch handling can only be applied when batch is the sole dynamic dimension
 * @param shape The partial shape to check
 * @return true if there are dynamic dimensions other than batch, false otherwise
 */
bool hasOtherDynamicDims(const ov::PartialShape& shape);

/**
 * @brief Checks if model has dynamic dimensions other than batch in inputs or outputs
 * @param model The OpenVINO model to check
 * @return true if model has other dynamic dimensions, false otherwise
 */
bool checkModelDynamicDims(const std::shared_ptr<const ov::Model>& model);

/**
 * @brief Validates if the model is suitable for plugin-side batching
 * @param model The OpenVINO model to validate
 * @param logger Logger instance for diagnostic messages
 * @return true if model supports plugin batching, false otherwise
 */
bool validateModelBatch(const std::shared_ptr<const ov::Model>& model, Logger logger);

/**
 * @brief Attempts to debatch a model by setting batch dimension to specified value
 * @param model The model to debatch (modified in-place)
 * @param newBatch The new batch dimension value
 * @param originalBatch Output parameter to store the original batch dimension
 * @return true if debatching was successful, false otherwise
 */
bool deBatchModel(std::shared_ptr<ov::Model>& model,
                  ov::Dimension newBatch,
                  std::optional<ov::Dimension>& originalBatch);

/**
 * @brief Handles plugin-side batching logic including validation and model reshaping
 * @param model The model to process
 * @param batchMode Resolved batch mode, if supported by the active compiler
 * @param originalBatch Output parameter to store original batch dimension
 * @param logger Logger instance for diagnostic messages
 */
std::tuple<std::shared_ptr<ov::Model>, bool> handlePluginBatching(
    std::shared_ptr<const ov::Model> model,
    const std::function<void(ov::intel_npu::BatchMode)>& updateBatchMode,
    std::optional<ov::intel_npu::BatchMode> batchMode,
    std::optional<ov::Dimension>& originalBatch,
    Logger logger);

}  // namespace batch_helpers
}  // namespace intel_npu
