// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ov::reference {

struct MultiHeadLatentAttentionArgs {
    size_t batch;
    size_t seq;
    size_t past_len;     // 0 when past_kv is absent
    size_t present_len;  // rows of the present output per batch
    size_t num_heads;
    size_t head_size;
    size_t v_head_size;
    size_t v_offset;
    float scale;
};

// Accumulates in float64 to match ORT's MultiHeadLatentAttention CPU kernel. Query rows past seqlens_k + 1 are never
// read; present rows beyond the past cache and this step's writes are zeroed.
template <typename T, typename TIdx>
void multi_head_latent_attention(const T* query,
                                 const T* key,
                                 const T* past,
                                 const TIdx* seqlens_k,
                                 TIdx total,
                                 T* out,
                                 T* present,
                                 const MultiHeadLatentAttentionArgs& a) {
    const size_t N = a.num_heads, D = a.head_size, DV = a.v_head_size;
    const int64_t seq = static_cast<int64_t>(a.seq);
    const int64_t total_seq = static_cast<int64_t>(total);
    std::fill_n(present, a.batch * a.present_len * D, T{0});

    for (size_t b = 0; b < a.batch; ++b) {
        const int64_t total_rows = static_cast<int64_t>(seqlens_k[b]) + 1;
        const int64_t past_rows = seq == total_seq ? 0 : total_rows - seq;
        // The cache is updated in place: rows this step does not write keep their past content.
        const size_t kept_rows = std::min(a.past_len, a.present_len);
        if (kept_rows)
            std::copy_n(&past[b * a.past_len * D], kept_rows * D, &present[b * a.present_len * D]);
        for (size_t s = 0; s < a.seq; ++s)
            std::copy_n(&key[(b * a.seq + s) * D], D, &present[(b * a.present_len + past_rows + s) * D]);

        for (size_t s = 0; s < a.seq; ++s) {
            const int64_t limit = std::min<int64_t>(past_rows + static_cast<int64_t>(s) + 1, total_rows);
            for (size_t h = 0; h < N; ++h) {
                const T* qr = &query[((b * a.seq + s) * N + h) * D];
                std::vector<double> scores(limit);
                double max_score = -1e300;
                for (int64_t j = 0; j < limit; ++j) {
                    double acc = 0;
                    for (size_t d = 0; d < D; ++d)
                        acc += double(qr[d]) * present[(b * a.present_len + j) * D + d];
                    scores[j] = acc * a.scale;
                    max_score = std::max(max_score, scores[j]);
                }
                double sum = 0;
                for (auto& sc : scores)
                    sum += (sc = std::exp(sc - max_score));
                for (size_t d = 0; d < DV; ++d) {
                    double acc = 0;
                    for (int64_t j = 0; j < limit; ++j)
                        acc += scores[j] * present[(b * a.present_len + j) * D + a.v_offset + d];
                    out[((b * a.seq + s) * N + h) * DV + d] = static_cast<T>(acc / sum);
                }
            }
        }
    }
}

}  // namespace ov::reference
