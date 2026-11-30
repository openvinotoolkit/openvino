// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"

namespace ov {
namespace npuw {
namespace pass {

/**
 * @brief Replace a two-step argmax router selection with one TopK(k=2).
 *
 * PhiMoE (sparsemixer) selects its two experts in two steps:
 *
 *   idx1   = TopK(logits, k=1, MAX).indices
 *   masked = ScatterElementsUpdate(logits, idx1, -inf, axis)
 *   idx2   = TopK(masked, k=1, MAX).indices
 *   sel    = Concat(idx1, idx2, axis)
 *
 * The result is the indices of the two largest logits, in descending order. This is equal to
 *
 *   sel    = TopK(logits, k=2, MAX, SORT_VALUES).indices
 *
 * The new TopK is stable, so equal logits keep the lower index first. This is the order of the two argmax
 * steps when the backend breaks ties by the lower index (the OpenVINO reference does).
 *
 * BatchedMoEPattern can attach the top-k metadata (needed by HOST_ROUTED and DEVICE_ROUTED
 * MoE) only when the expert-mask indices come from one TopK. This pass makes that true for
 * the two-step router. Only the selection is replaced: the two original TopK nodes stay when
 * other nodes (e.g. the routing-weight math) use them.
 *
 * The pass changes only a Concat with exactly this structure: the second TopK must read the
 * first TopK's input with the first index masked to -inf (or the lowest finite value). Other
 * graphs are not changed.
 */
class FuseSequentialTopKRouter : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::pass::FuseSequentialTopKRouter");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace pass
}  // namespace npuw
}  // namespace ov
