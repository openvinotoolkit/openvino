// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>

#include "openvino/pass/pass.hpp"

namespace ov {
namespace npuw {

/**
 * @brief Rewrites attention pooling with a learned query which is shared by all tokens.
 *
 * The pattern, e.g. the aggregation of the looped layer states in Inkling, is
 *
 *     scores[B, S, M, N] = MatMul(q[1, 1, M, H], K[B, S, N, H], transpose_b)
 *     pooled[B, S, M, H] = MatMul(Softmax(f(scores)), K)
 *
 * with q computed from constants only. Both MatMuls multiply two activations in B * S small
 * independent batches, which takes NPU compiler minutes per subgraph. They are replaced by
 *
 *  - a single 2D MatMul of K flattened to [B * S * N, H] by the query [M, H];
 *  - for every query row, an element-wise multiplication of K by the row weights followed
 *    by a ReduceSum over the N pooled states.
 *
 * The rewrite does not require a static batch or sequence length.
 */
class UnrollSharedQueryPooling : public ov::pass::ModelPass {
public:
    OPENVINO_RTTI("ov::npuw::UnrollSharedQueryPooling");

    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

    std::size_t rewritten_poolings() const {
        return m_rewritten;
    }

private:
    std::size_t m_rewritten = 0u;
};

}  // namespace npuw
}  // namespace ov
