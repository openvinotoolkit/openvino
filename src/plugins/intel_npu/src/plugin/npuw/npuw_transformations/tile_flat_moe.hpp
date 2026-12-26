// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "openvino/pass/pass.hpp"

namespace ov::npuw {

// Some exports (e.g. Inkling) evaluate all MoE experts with one large MatMul per projection, the
// expert axis being folded into the feature axis:
//
//     gate, up : [T, H] x [E*I, H]^T  -> Reshape [T, E, I] -> element-wise activation
//     down     : (act * scores[T, E, 1]) -> Reshape [T, E*I] x [H, E*I]^T -> [T, H]
//
// Such a graph hides the experts from the NPUW MoE patterns. This pass rewrites it into the
// equivalent tiled batched form (Tile -> batched MatMul -> Multiply by scores -> ReduceSum), which
// BatchedMoEPattern recognizes independently of the router and activation functions.
//
// Weights are re-viewed with a leading expert axis. The down projection additionally needs the
// expert axis moved in front of the hidden axis, which copies its constants once per source.
class TileFlatMoE : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::TileFlatMoE");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

    std::size_t rewritten_layers() const {
        return m_layers;
    }

private:
    std::size_t m_layers = 0;
};

}  // namespace ov::npuw
