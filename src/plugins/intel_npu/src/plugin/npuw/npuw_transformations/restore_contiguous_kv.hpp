// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "openvino/pass/pass.hpp"

namespace ov::npuw {

// For decoders (e.g. Inkling) whose graph derives the query-key distance from KV *slot* indices,
//
//     distance[i, k] = (position_ids[i] - position_ids[-1]) + (kv_length - 1 - k),
//
// which only holds for a contiguous KV cache. The static NPUW cache keeps the past left-aligned in
// slots [0, kv_length - num_tokens) and the current tokens in the last num_tokens slots, with unused
// slots in between, so the distance is rewritten to `position_ids[i] - kv_position[k]` with
//
//     kv_position[k] = k                                              for past slots,
//     kv_position[k] = position_ids[k - (kv_length - num_tokens)]     for current-token slots.
//
// Such models also trim every sliding-window present.key/value to the last (window - 1) tokens,
// which breaks the Concat -> Result layout NPUW relies on. The trim is removed when the attention
// mask of the same model already restricts attention to that window (distance < window).
//
// Run on a stateless model, before the KV cache is reshaped or redirected. Models without the
// slot-distance subgraph are left untouched.
class RestoreContiguousKV : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::RestoreContiguousKV");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

    std::size_t rewritten_distances() const {
        return m_distances;
    }
    std::size_t removed_trims() const {
        return m_trims;
    }

private:
    std::size_t m_distances = 0;
    std::size_t m_trims = 0;
};

}  // namespace ov::npuw
