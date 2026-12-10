// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ov {
namespace test {
namespace utils {

struct MlaReferenceParams {
    size_t batch;
    size_t seq;
    size_t past_len;  // 0: no past input
    std::vector<int32_t> seqlens_k;
    int32_t total;
    size_t num_heads;
    size_t head_size;
    size_t v_head_size;
    size_t v_offset;
    float scale;
};

// float64 oracle of ORT's MultiHeadLatentAttention CPU kernel. Query rows past seqlens_k + 1 are never read, and
// `present` is zero beyond the rows the step writes.
inline void mla_reference(const MlaReferenceParams& c,
                          const std::vector<float>& q,
                          const std::vector<float>& k,
                          const std::vector<float>& past,
                          std::vector<float>& out,
                          std::vector<float>& present,
                          size_t present_len) {
    const size_t N = c.num_heads, D = c.head_size, DV = c.v_head_size;
    present.assign(c.batch * present_len * D, 0.0f);
    out.assign(c.batch * c.seq * N * DV, 0.0f);
    for (size_t b = 0; b < c.batch; ++b) {
        const int64_t total_rows = c.seqlens_k[b] + 1;
        const int64_t past_rows = (static_cast<int64_t>(c.seq) == c.total) ? 0 : total_rows - c.seq;
        for (int64_t r = 0; r < std::min<int64_t>(past_rows, c.past_len); ++r)
            std::copy_n(&past[(b * c.past_len + r) * D], D, &present[(b * present_len + r) * D]);
        for (size_t s = 0; s < c.seq; ++s)
            std::copy_n(&k[(b * c.seq + s) * D], D, &present[(b * present_len + past_rows + s) * D]);
        for (size_t s = 0; s < c.seq; ++s) {
            const int64_t limit = std::min<int64_t>(past_rows + s + 1, total_rows);
            for (size_t h = 0; h < N; ++h) {
                const float* qr = &q[((b * c.seq + s) * N + h) * D];
                std::vector<double> scores(limit);
                double mx = -1e300;
                for (int64_t j = 0; j < limit; ++j) {
                    double acc = 0;
                    for (size_t d = 0; d < D; ++d)
                        acc += double(qr[d]) * present[(b * present_len + j) * D + d];
                    scores[j] = acc * c.scale;
                    mx = std::max(mx, scores[j]);
                }
                double sum = 0;
                for (auto& sc : scores)
                    sum += (sc = std::exp(sc - mx));
                for (size_t d = 0; d < DV; ++d) {
                    double acc = 0;
                    for (int64_t j = 0; j < limit; ++j)
                        acc += scores[j] * present[(b * present_len + j) * D + c.v_offset + d];
                    out[((b * c.seq + s) * N + h) * DV + d] = static_cast<float>(acc / sum);
                }
            }
        }
    }
}

}  // namespace utils
}  // namespace test
}  // namespace ov
