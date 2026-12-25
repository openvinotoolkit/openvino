// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::npuw::bagel {

/**
 * @brief Rewrites row-wise index_copy ScatterElementsUpdate ops into ScatterUpdate.
 *
 * PyTorch index_copy along axis 0 is exported as:
 *   ScatterElementsUpdate(data, Broadcast(index[K], target_shape, axes_mapping={0}), updates, axis=0)
 *
 * When index is 1D with one entry per update row and the trailing dimensions of data and updates
 * match statically, this pass flattens rows to 2D and replaces the element-wise scatter with a
 * row-wise ScatterUpdate:
 *   Reshape(ScatterUpdate(Reshape(data, [0, row]), index, Reshape(updates, [0, row]), 0), full_shape)
 */
class ConvertIndexCopyToScatterUpdate : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::npuw::bagel::ConvertIndexCopyToScatterUpdate");
    ConvertIndexCopyToScatterUpdate();
};

}  // namespace ov::npuw::bagel
