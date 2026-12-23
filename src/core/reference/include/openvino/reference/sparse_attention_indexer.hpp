// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "openvino/core/except.hpp"

namespace ov::reference {

/// Reference for v17::SparseAttentionIndexer with one selection head.
/// q [N, Hi, L, Di], keys [N, B, Di], key_length[N or 1], weights [N, L, Hi] or nullptr (unit weights).
/// Query token l of sequence n sits at position p = key_length[n] - L + l and sees the complete blocks
/// j < (p + 1) / key_block_size (and j < B). score_j = sum_h w[h] * max(0, q[h] . key_j); the best
/// min(visible, token_budget / key_block_size) blocks are written in descending score order (ties: lower
/// index first); unused slots hold -1. indices [N, 1, L, KB], count [N, 1, L].
template <typename T>
void sparse_attention_indexer(const T* q,
                              const T* keys,
                              const int64_t* key_length,
                              size_t key_length_size,
                              const T* weights,
                              int32_t* indices,
                              int32_t* count,
                              size_t N,
                              size_t Hi,
                              size_t L,
                              size_t Di,
                              size_t B,
                              size_t key_block_size,
                              size_t KB) {
    std::vector<float> score(B);
    std::vector<size_t> order(B);
    for (size_t n = 0; n < N; n++) {
        const int64_t K = key_length[key_length_size == 1 ? 0 : n];
        OPENVINO_ASSERT(K >= 0, "SparseAttentionIndexer: key_length must be non-negative. Got: ", K);
        for (size_t l = 0; l < L; l++) {
            const int64_t p = K - static_cast<int64_t>(L) + static_cast<int64_t>(l);
            const size_t visible =
                p < 0 ? 0 : std::min(B, static_cast<size_t>((p + 1) / static_cast<int64_t>(key_block_size)));
            for (size_t j = 0; j < visible; j++) {
                float s = 0.0f;
                for (size_t h = 0; h < Hi; h++) {
                    float dot = 0.0f;
                    const T* qh = q + ((n * Hi + h) * L + l) * Di;
                    const T* kj = keys + (n * B + j) * Di;
                    for (size_t d = 0; d < Di; d++)
                        dot += static_cast<float>(qh[d]) * static_cast<float>(kj[d]);
                    const float w = weights ? static_cast<float>(weights[(n * L + l) * Hi + h]) : 1.0f;
                    s += w * std::max(0.0f, dot);
                }
                score[j] = s;
            }
            std::iota(order.begin(), order.begin() + visible, size_t{0});
            std::stable_sort(order.begin(), order.begin() + visible, [&](size_t a, size_t b) {
                return score[a] > score[b];
            });
            const size_t take = std::min(visible, KB);
            int32_t* row = indices + (n * L + l) * KB;
            for (size_t k = 0; k < KB; k++)
                row[k] = k < take ? static_cast<int32_t>(order[k]) : -1;
            count[n * L + l] = static_cast<int32_t>(take);
        }
    }
}

}  // namespace ov::reference
