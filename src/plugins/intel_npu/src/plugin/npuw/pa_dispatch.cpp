// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pa_dispatch.hpp"

#include <algorithm>
#include <functional>

#include "openvino/core/except.hpp"

void ov::npuw::pa::validate_dispatch(const Dispatch& d, std::size_t block_size, std::size_t dispatch_idx) {
    const auto expect = [&](bool cond, const char* what) {
        OPENVINO_ASSERT(cond, "PA dispatch #", dispatch_idx, " violates the PA model expectations: ", what);
    };

    const auto& past = d.past_lens;
    const auto& sub = d.subsequence_begins;
    const auto n_seqs = d.sequences();
    const auto n_tokens = d.tokens();

    // Embedding models have no input_ids; M-RoPE position_ids carry the token
    // count in the last dim.
    if (d.input_ids_size >= 0) {
        expect(d.input_ids_size == n_tokens, "input_ids size != subsequence_begins token count");
    }
    expect(d.position_ids_token_count == n_tokens, "position_ids last dim != subsequence_begins token count");
    expect(static_cast<int64_t>(sub.size()) == n_seqs + 1, "subsequence_begins size != past_lens size + 1");
    expect(sub.front() == 0, "subsequence_begins does not start at 0");
    expect(std::is_sorted(sub.begin(), sub.end()) && std::adjacent_find(sub.begin(), sub.end()) == sub.end(),
           "subsequence_begins is not strictly increasing");

    // Eviction models carry per-layer block tables instead.
    if (d.has_block_table) {
        const auto& bib = d.block_indices_begins;
        expect(static_cast<int64_t>(bib.size()) == n_seqs + 1, "block_indices_begins size != past_lens size + 1");
        expect(bib.front() == 0 && bib.back() == static_cast<int64_t>(d.block_indices.size()) &&
                   std::is_sorted(bib.begin(), bib.end()),
               "block_indices_begins is not a prefix-sum over block_indices");
    }

    for (int64_t s = 0; s < n_seqs; ++s) {
        const auto ctx_after = past[s] + (sub[s + 1] - sub[s]);
        expect(past[s] >= 0, "negative past_lens entry");
        expect(d.max_context_len >= ctx_after, "max_context_len < a subsequence's context length");
        if (d.has_block_table && block_size > 0) {
            expect((d.block_indices_begins[s + 1] - d.block_indices_begins[s]) * static_cast<int64_t>(block_size) >=
                       ctx_after,
                   "block_indices do not cover a subsequence's context");
        }
    }

    // An empty selection is legal (intermediate prefill chunks).
    if (d.has_sampled_tokens) {
        for (auto idx : d.sampled_tokens_indices) {
            expect(idx >= 0 && idx < n_tokens, "sampled_tokens_indices out of token range");
        }
    }
}

std::vector<ov::npuw::pa::ChunkRun> ov::npuw::pa::plan_chunks(const Dispatch& d,
                                                              const std::vector<std::size_t>& chunk_sizes) {
    auto sizes = chunk_sizes;
    std::sort(sizes.begin(), sizes.end(), std::greater<std::size_t>());
    OPENVINO_ASSERT(!sizes.empty() && sizes.back() == 1u, "PA: no variant takes one token");

    // A subsequence goes through the largest variants that fit what is left of
    // it. A sequence that is generating is a subsequence of one token, however
    // many sequences generate. The one-token subsequences in a row are taken
    // together: four sequences generating are one run of the four-token
    // variant, not four runs of the one-token variant.
    const auto& sub = d.subsequence_begins;
    const auto n_seqs = d.sequences();
    const auto n_tokens = d.tokens();

    // Embedding models have no input_ids; M-RoPE position_ids carry the token
    // count in the last dim.
    if (d.input_ids_size >= 0) {
        expect(d.input_ids_size == n_tokens, "input_ids size != subsequence_begins token count");
    }
    expect(d.position_ids_token_count == n_tokens, "position_ids last dim != subsequence_begins token count");
    expect(static_cast<int64_t>(sub.size()) == n_seqs + 1, "subsequence_begins size != past_lens size + 1");
    expect(sub.front() == 0, "subsequence_begins does not start at 0");
    expect(std::is_sorted(sub.begin(), sub.end()) && std::adjacent_find(sub.begin(), sub.end()) == sub.end(),
           "subsequence_begins is not strictly increasing");

    // Eviction models carry per-layer block tables instead.
    if (d.has_block_table) {
        const auto& bib = d.block_indices_begins;
        expect(static_cast<int64_t>(bib.size()) == n_seqs + 1, "block_indices_begins size != past_lens size + 1");
        expect(bib.front() == 0 && bib.back() == static_cast<int64_t>(d.block_indices.size()) &&
                   std::is_sorted(bib.begin(), bib.end()),
               "block_indices_begins is not a prefix-sum over block_indices");
    }

    for (int64_t s = 0; s < n_seqs; ++s) {
        const auto ctx_after = past[s] + (sub[s + 1] - sub[s]);
        expect(past[s] >= 0, "negative past_lens entry");
        expect(d.max_context_len >= ctx_after, "max_context_len < a subsequence's context length");
        if (d.has_block_table && block_size > 0) {
            expect((d.block_indices_begins[s + 1] - d.block_indices_begins[s]) * static_cast<int64_t>(block_size) >=
                       ctx_after,
                   "block_indices do not cover a subsequence's context");
        }
    }

    // An empty selection is legal (intermediate prefill chunks).
    if (d.has_sampled_tokens) {
        for (auto idx : d.sampled_tokens_indices) {
            expect(idx >= 0 && idx < n_tokens, "sampled_tokens_indices out of token range");
        }
    }
}

std::vector<ov::npuw::pa::ChunkRun> ov::npuw::pa::plan_chunks(const Dispatch& d,
                                                              const std::vector<std::size_t>& chunk_sizes) {
    auto sizes = chunk_sizes;
    std::sort(sizes.begin(), sizes.end(), std::greater<std::size_t>());
    OPENVINO_ASSERT(!sizes.empty() && sizes.back() == 1u, "PA: no variant takes one token");

    // The dispatch is cut into ranges of tokens, and each range goes through
    // the largest variants that fit what is left of it. A subsequence is one
    // range. A sequence that is being generated comes with one token, and on
    // its own it would take a run of the one-token variant, so the one-token
    // subsequences in a row make one range: eight of them take one run of the
    // eight-token variant.
    const auto& sub = d.subsequence_begins;
    const auto has_one_token = [&](int64_t s) {
        return sub[s + 1] - sub[s] == 1;
    };
    std::vector<ChunkRun> runs;
    for (int64_t s = 0, end = 0; s < d.sequences(); s = end) {
        end = s + 1;
        while (has_one_token(s) && end < d.sequences() && has_one_token(end)) {
            ++end;
        }
        for (int64_t first = sub[s]; first < sub[end];) {
            const auto remaining = static_cast<std::size_t>(sub[end] - first);
            const auto size = *std::find_if(sizes.begin(), sizes.end(), [&](std::size_t n) {
                return n <= remaining;
            });
            runs.push_back({first, size});
            first += static_cast<int64_t>(size);
        }
    }
    return runs;
}
