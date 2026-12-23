// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ov::npuw::pa {

// Host copies of one dispatch's control tensors, so the checks below are pure
// functions.
struct Dispatch {
    std::vector<int32_t> past_lens;
    std::vector<int32_t> subsequence_begins;
    std::vector<int32_t> block_indices;           // meaningful when has_block_table
    std::vector<int32_t> block_indices_begins;    // meaningful when has_block_table
    std::vector<int64_t> sampled_tokens_indices;  // meaningful when has_sampled_tokens
    std::vector<int64_t> token_type_ids;          // one per token, empty when the model has none
    int64_t max_context_len = 0;
    int64_t input_ids_size = -1;           // -1 when the model has no input_ids input
    int64_t position_ids_token_count = 0;  // last dim of position_ids
    bool has_block_table = false;
    bool has_sampled_tokens = false;

    int64_t tokens() const {
        return subsequence_begins.empty() ? int64_t{0} : int64_t{subsequence_begins.back()};
    }
    int64_t sequences() const {
        return static_cast<int64_t>(past_lens.size());
    }
};

// Throws on the first violation of the PA model expectations. A block_size of
// 0 skips the block-table coverage check.
void validate_dispatch(const Dispatch& dispatch, std::size_t block_size, std::size_t dispatch_idx);

// One run of a variant over the tokens [first, first + size) of a dispatch.
struct ChunkRun {
    int64_t first = 0;
    std::size_t size = 0;
    bool splits_image_run = false;  // ends inside an image run no variant holds whole
};

// How the variants serve a dispatch, in token order. A subsequence, or a decode
// batch of one-token subsequences in a row, goes through the largest variants
// that fit, down to the smallest, which must take one token. An image token
// (token type 1) attends to the keys of its whole run only within one call, so
// a run that would end inside an image run ends before it instead, when a
// variant then holds the whole image run.
std::vector<ChunkRun> plan_chunks(const Dispatch& dispatch, const std::vector<std::size_t>& chunk_sizes);

}  // namespace ov::npuw::pa
