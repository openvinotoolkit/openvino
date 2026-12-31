// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>
#include <unordered_map>

#include "openvino/pass/pass.hpp"

namespace ov::npuw {

// Reshapes a GQA model's dynamic KV-cache (past_key/past_value) and attention-bias/mask
// Parameters to a static capacity, as required for NPU compilation. Most layers get the
// model-wide `max_seq_len`; a sliding-window layer gets its own, smaller capacity instead,
// resolved in priority order (rt_info metadata, op attributes, seqlens-name fallback,
// application-managed window -- see the .cpp for details).
// Intended to run on a private clone of the original (still-dynamic) model, since it
// mutates the model it's given in place -- the caller keeps the original around for
// tensor-shape bookkeeping.
class ReshapeToStaticGQA : public ov::pass::ModelPass {
    size_t m_max_seq_len;
    std::optional<size_t> m_sliding_window_size;
    std::optional<size_t> m_sliding_window_headroom;
    std::optional<size_t> m_explicit_max_context_len;
    std::unordered_map<std::string, size_t> m_dynamic_kv_cache_axes;

public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::ReshapeToStaticGQA");
    // `sliding_window_size`: configured window size based on NPUW_LLM_SWA_LEN, overrides the GQA op attribute.
    // `sliding_window_headroom`: configured KV-cache capacity added on top of the window size,
    // overrides the query length.
    // `explicit_max_context_len`: set when the caller explicitly configured MAX_CONTEXT_LEN
    // (distinguishes an explicit capacity ceiling from the default on static-L MLA caches).
    explicit ReshapeToStaticGQA(size_t max_seq_len,
                                std::optional<size_t> sliding_window_size = std::nullopt,
                                std::optional<size_t> sliding_window_headroom = std::nullopt,
                                std::optional<size_t> explicit_max_context_len = std::nullopt);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

    // The dynamic-axis Parameters (KV-cache + attention-bias) discovered and reshaped by
    // the last run_on_model() call, keyed by Parameter friendly name. Empty until
    // run_on_model() has been called.
    const std::unordered_map<std::string, size_t>& dynamic_kv_cache_axes() const {
        return m_dynamic_kv_cache_axes;
    }
};

}  // namespace ov::npuw
