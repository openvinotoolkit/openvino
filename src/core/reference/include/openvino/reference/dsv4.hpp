// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

// Single-sequence references of the DeepSeek-V4 internal operations (DSV4Compressor, DSV4Indexer,
// DSV4Attention). Paged forms equal these per sequence. All tensors are dense row-major float.
namespace ov::reference::dsv4 {

// kv/score [T, D], carry [C, 2D] -> rows [R, D], row positions [R], carry [(C + T) % r, 2D].
inline void compress(const float* kv,
                     const float* score,
                     size_t tokens,
                     size_t width,
                     int32_t first_position,
                     const float* carry,
                     size_t carried,
                     int64_t ratio,
                     std::vector<float>& rows,
                     std::vector<int32_t>& positions,
                     std::vector<float>& carry_out) {
    const size_t r = static_cast<size_t>(ratio);
    const size_t total = carried + tokens;
    const auto kv_at = [&](size_t i, size_t d) {
        return i < carried ? carry[i * 2 * width + d] : kv[(i - carried) * width + d];
    };
    const auto score_at = [&](size_t i, size_t d) {
        return i < carried ? carry[i * 2 * width + width + d] : score[(i - carried) * width + d];
    };
    const size_t blocks = total / r;
    rows.assign(blocks * width, 0.f);
    positions.resize(blocks);
    for (size_t b = 0; b < blocks; ++b) {
        positions[b] = first_position - static_cast<int32_t>(carried) + static_cast<int32_t>(b * r);
        for (size_t d = 0; d < width; ++d) {
            float max_score = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < r; ++i)
                max_score = std::max(max_score, score_at(b * r + i, d));
            float sum = 0.f, acc = 0.f;
            for (size_t i = 0; i < r; ++i) {
                const float w = std::exp(score_at(b * r + i, d) - max_score);
                sum += w;
                acc += w * kv_at(b * r + i, d);
            }
            rows[b * width + d] = acc / sum;
        }
    }
    carry_out.clear();
    for (size_t i = blocks * r; i < total; ++i) {
        for (size_t d = 0; d < width; ++d)
            carry_out.push_back(kv_at(i, d));
        for (size_t d = 0; d < width; ++d)
            carry_out.push_back(score_at(i, d));
    }
}

inline bool row_visible(int64_t row, int64_t ratio, int64_t position) {
    return (row + 1) * ratio - 1 <= position;
}

// Indices of the k largest finite scores, largest first; -1 pads. Ties keep the lower index first.
inline std::vector<int32_t> top_k(const std::vector<float>& scores, int64_t k) {
    std::vector<int32_t> order;
    for (size_t i = 0; i < scores.size(); ++i)
        if (scores[i] > -std::numeric_limits<float>::infinity())
            order.push_back(static_cast<int32_t>(i));
    const size_t keep = std::min(order.size(), static_cast<size_t>(k));
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int32_t a, int32_t b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    });
    order.resize(keep);
    order.resize(static_cast<size_t>(k), -1);
    return order;
}

struct IndexerParams {
    int64_t key_offset = 0;
    int64_t ratio = 1;
    int64_t top_k = 1;
    int mode = 0;  // 0 none, 1 select, 2 restrict
    int64_t candidate_block = 1;
    int64_t candidate_top_k = 0;
};

// query [T, H, Di], weights [T, H], comp [C, W], positions [T], candidates_in [T, Kc] (restrict)
// -> selected [T, top_k], candidates_out [T, Kc] (select).
inline void indexer(const float* query,
                    const float* weights,
                    size_t tokens,
                    size_t heads,
                    size_t index_dim,
                    const float* comp,
                    size_t rows,
                    size_t row_width,
                    const int32_t* positions,
                    const int32_t* candidates_in,
                    const IndexerParams& p,
                    std::vector<int32_t>& selected,
                    std::vector<int32_t>& candidates_out) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    selected.clear();
    candidates_out.clear();
    for (size_t t = 0; t < tokens; ++t) {
        std::vector<float> score(rows, neg_inf);
        for (size_t c = 0; c < rows; ++c) {
            if (!row_visible(static_cast<int64_t>(c), p.ratio, positions[t]))
                continue;
            const float* key = comp + c * row_width + p.key_offset;
            float s = 0.f;
            for (size_t h = 0; h < heads; ++h) {
                const float* q = query + (t * heads + h) * index_dim;
                float dot = 0.f;
                for (size_t d = 0; d < index_dim; ++d)
                    dot += q[d] * key[d];
                s += std::max(dot, 0.f) * weights[t * heads + h];
            }
            score[c] = s;
        }
        if (p.mode == 1) {
            const size_t bs = static_cast<size_t>(p.candidate_block);
            const size_t blocks = (rows + bs - 1) / bs;
            std::vector<float> block_score(blocks, neg_inf);
            int64_t newest = -1;
            for (size_t c = 0; c < rows; ++c) {
                if (!row_visible(static_cast<int64_t>(c), p.ratio, positions[t]))
                    continue;
                block_score[c / bs] = std::max(block_score[c / bs], score[c]);
                newest = static_cast<int64_t>(c / bs);
            }
            auto picks = top_k(block_score, p.candidate_top_k);
            if (newest >= 0) {
                picks.erase(std::remove(picks.begin(), picks.end(), static_cast<int32_t>(newest)), picks.end());
                picks.insert(picks.begin(), static_cast<int32_t>(newest));
                picks.resize(static_cast<size_t>(p.candidate_top_k), -1);
            }
            candidates_out.insert(candidates_out.end(), picks.begin(), picks.end());
        } else if (p.mode == 2) {
            std::vector<bool> keep(rows, false);
            for (int64_t i = 0; i < p.candidate_top_k; ++i) {
                const int64_t block = candidates_in[t * p.candidate_top_k + i];
                for (int64_t c = block * p.candidate_block; block >= 0 && c < (block + 1) * p.candidate_block; ++c)
                    if (c < static_cast<int64_t>(rows))
                        keep[c] = true;
            }
            for (size_t c = 0; c < rows; ++c)
                if (!keep[c])
                    score[c] = neg_inf;
        }
        const auto picks = top_k(score, p.top_k);
        selected.insert(selected.end(), picks.begin(), picks.end());
    }
}

// query [T, H, D], raw [P + T, D] (slot = position), comp [C, W], selected [T, K], sinks [H],
// positions [T] -> out [T, H, D].
inline void attention(const float* query,
                      size_t tokens,
                      size_t heads,
                      size_t dim,
                      const float* raw,
                      size_t raw_len,
                      const float* comp,
                      size_t rows,
                      size_t row_width,
                      const int32_t* selected,
                      size_t k,
                      const float* sinks,
                      const int32_t* positions,
                      float scale,
                      int64_t window,
                      int64_t ratio,
                      float* out) {
    for (size_t t = 0; t < tokens; ++t) {
        const int64_t p = positions[t];
        std::vector<const float*> keys;
        for (int64_t j = std::max<int64_t>(0, p - window + 1); j <= p && j < static_cast<int64_t>(raw_len); ++j)
            keys.push_back(raw + j * dim);
        if (ratio > 0) {
            std::vector<int32_t> picks(selected + t * k, selected + (t + 1) * k);
            std::sort(picks.begin(), picks.end());
            picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
            for (const auto c : picks)
                if (c >= 0 && static_cast<size_t>(c) < rows && row_visible(c, ratio, p))
                    keys.push_back(comp + static_cast<size_t>(c) * row_width);
        }
        for (size_t h = 0; h < heads; ++h) {
            const float* q = query + (t * heads + h) * dim;
            std::vector<float> logits(keys.size());
            float max_logit = sinks[h];
            for (size_t i = 0; i < keys.size(); ++i) {
                float dot = 0.f;
                for (size_t d = 0; d < dim; ++d)
                    dot += q[d] * keys[i][d];
                logits[i] = dot * scale;
                max_logit = std::max(max_logit, logits[i]);
            }
            float sum = std::exp(sinks[h] - max_logit);
            std::vector<float> acc(dim, 0.f);
            for (size_t i = 0; i < keys.size(); ++i) {
                const float w = std::exp(logits[i] - max_logit);
                sum += w;
                for (size_t d = 0; d < dim; ++d)
                    acc[d] += w * keys[i][d];
            }
            for (size_t d = 0; d < dim; ++d)
                out[(t * heads + h) * dim + d] = acc[d] / sum;
        }
    }
}

}  // namespace ov::reference::dsv4
