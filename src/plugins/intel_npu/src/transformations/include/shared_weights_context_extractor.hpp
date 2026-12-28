// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "shared_weights_types.hpp"

namespace ov {
namespace intel_npu {
namespace transformations {

/**
 * @brief Builds a weight-sharing context from a model or from newly created shared weight sources.
 */
struct SharedWeightsContextExtractor {
    /// Pointer to an OpenVINO weight-sharing context.
    using WeightSharingContextPtr = std::shared_ptr<ov::weight_sharing::Context>;

    /// Extracts the weight registry and runtime sources associated with a model.
    /// @param model Model containing the weight-sharing metadata.
    /// @return A context populated from the model's weight registry and runtime sources.
    static WeightSharingContextPtr extract_weight_sharing_context(const std::shared_ptr<ov::Model>& model);

    /// Creates a context that registers the supplied shared sources and their constants.
    /// @param collected_sources_with_constants Shared source buffers paired with their constants.
    /// @return A context populated with the supplied sources and constants.
    static WeightSharingContextPtr extract_weight_sharing_context(
        const SharedSourcesWithConstants& collected_sources_with_constants);

    /// Creates a context that registers the supplied shared sources and their constants, and the constants already
    /// page-aligned in a memory-mapped file with their mappings.
    /// The copied constants' sources go to the runtime sources, the mappings to the cache sources; every constant
    /// goes to the weight registry.
    /// @param collected_sources_with_constants Shared source buffers paired with their constants.
    /// @param already_shared_constants Constants shared without a copy, with their mappings.
    /// @return A context populated with both sets.
    static WeightSharingContextPtr extract_weight_sharing_context(
        const SharedSourcesWithConstants& collected_sources_with_constants,
        const AlreadySharedConstants& already_shared_constants);
};

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov
