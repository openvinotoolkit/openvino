// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_weights_context_extractor.hpp"

#include "openvino/core/except.hpp"
#include "openvino/core/weight_sharing_util.hpp"

namespace ov {
namespace intel_npu {
namespace transformations {

// Creates a context registering each supplied source as a runtime source, together with its constants.
static SharedWeightsContextExtractor::WeightSharingContextPtr make_context_with_runtime_sources(
    const SharedSourcesWithConstants& collected_sources_with_constants) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    for (const auto& [source, constants] : collected_sources_with_constants) {
        ov::weight_sharing::set_runtime_weight_source(*context, source);
        for (const auto& constant : constants) {
            ov::weight_sharing::set_constant(*context, *constant);
        }
    }
    return context;
}

SharedWeightsContextExtractor::WeightSharingContextPtr SharedWeightsContextExtractor::extract_weight_sharing_context(
    const std::shared_ptr<ov::Model>& model) {
    OPENVINO_ASSERT(model, "Model for extracting weight sharing context must not be null");

    auto context = std::make_shared<ov::weight_sharing::Context>();
    context->m_weight_registry = ov::weight_sharing::Extension::get_weight_registry(*model);
    context->m_runtime_sources = ov::weight_sharing::Extension::get_weight_sources(*model);
    return context;
}

SharedWeightsContextExtractor::WeightSharingContextPtr SharedWeightsContextExtractor::extract_weight_sharing_context(
    const SharedSourcesWithConstants& collected_sources_with_constants,
    const AlreadySharedConstants& already_shared_constants) {
    auto context = make_context_with_runtime_sources(collected_sources_with_constants);
    for (const auto& already_shared : already_shared_constants) {
        OPENVINO_ASSERT(already_shared.constant && already_shared.source,
                        "Already shared constant must have a constant and a source buffer");
        // Each constant of a mapping has its own instance of the mapping's source buffer: register the first one.
        if (context->m_cache_sources.count(already_shared.source_id) == 0) {
            OPENVINO_ASSERT(ov::weight_sharing::set_weight_source(*context, already_shared.source),
                            "Failed to register the mapping of an already shared constant");
        }
        OPENVINO_ASSERT(ov::weight_sharing::set_constant(*context, *already_shared.constant),
                        "Failed to register an already shared constant");
    }
    return context;
}
}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov
