// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <set>
#include <utility>

#include "openvino/core/model.hpp"
#include "openvino/pass/pass.hpp"

namespace ov::snippets::pass {

/**
 * @interface AnalyzeBroadcastableInputs
 * @brief Analyzes body parameters which affect the code generated for the last dimension: `Broadcast` op might be
 * inserted on inputs of broadcastable operations, and Loads and Stores of any operation become scalar if the last
 * dimension is equal to 1. The pass initializes special set `BroadcastableInputs`.
 * Notes:
 *          - Must be called after Canonicalization pass
 *          - Doesn't support `layouts` in PortDescriptors
 * @ingroup snippets
 */
class AnalyzeBroadcastableInputs : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("snippets::pass::AnalyzeBroadcastableInputs");
    // [Index of Parameter, index of broadcastable dimension from end]
    // Note: one Parameter may have several broadcastable dimensions
    using BroadcastableInputs = std::set<std::pair<size_t, size_t>>;
    explicit AnalyzeBroadcastableInputs(BroadcastableInputs& inputs);

    bool run_on_model(const std::shared_ptr<ov::Model>& body) override;

private:
    BroadcastableInputs& m_broadcastable_inputs;
};

}  // namespace ov::snippets::pass
