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
#include <type_traits>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/shape.hpp"

namespace ov::reference {

/// Reference for v17::SparseAttention. q_shape [N, H, L, E], k_shape [N, Hkv, S, E], v_shape [N, Hkv, S, Ev],
/// indices_shape [N, Hs, Lq, KB], block_count [N, Hs, Lq]; key_length[N or 1] (nullptr: S);
/// scale (nullptr: 1/sqrt(E)); sinks [H] or nullptr. Query l of sequence n is at p = K - L + l and uses
/// selection row l / query_block_size of selection head h * Hs / H; it attends the tokens of its selected
/// blocks that are < K (and <= p when causal), plus the incomplete block [((p + 1) / R) * R, p] for causal calls.
/// Positions are logical; batches are right-aligned (left padding), so logical position c of sequence n is physical key
/// row pad + c with pad = S - K (the opset-17 "Batches with padding" rule).
template <typename T, typename TSink = T>
void sparse_attention(const T* q,
                      const T* k,
                      const T* v,
                      const int64_t* block_indices,
                      const int32_t* block_count,
                      const int64_t* key_length,
                      size_t key_length_size,
                      const T* scale,
                      const std::common_type_t<TSink>* sinks,
                      T* out,
                      const Shape& q_shape,
                      const Shape& k_shape,
                      const Shape& v_shape,
                      const Shape& indices_shape,
                      size_t key_block_size,
                      size_t query_block_size,
                      bool causal) {
    const size_t N = q_shape[0], H = q_shape[1], L = q_shape[2], E = q_shape[3];
    const size_t Hkv = k_shape[1], S = k_shape[2], Ev = v_shape[3];
    const size_t Hs = indices_shape[1], Lq = indices_shape[2], KB = indices_shape[3];
    const float sc = scale ? static_cast<float>(scale[0]) : 1.0f / std::sqrt(static_cast<float>(E));
    const size_t R = key_block_size;
    std::vector<size_t> cells;
    std::vector<float> logits;
    std::vector<char> used(S);
    for (size_t n = 0; n < N; n++) {
        const int64_t K = key_length ? key_length[key_length_size == 1 ? 0 : n] : static_cast<int64_t>(S);
        OPENVINO_ASSERT(K >= 0 && K <= static_cast<int64_t>(S), "SparseAttention: key_length must be in [0, S]");
        const size_t pad = S - static_cast<size_t>(K);
        for (size_t h = 0; h < H; h++) {
            const size_t hkv = h / (H / Hkv);
            const size_t hs = h * Hs / H;
            for (size_t l = 0; l < L; l++) {
                const int64_t p = K - static_cast<int64_t>(L) + static_cast<int64_t>(l);
                const int64_t limit = causal ? std::min<int64_t>(p, K - 1) : K - 1;
                const size_t lq = l / query_block_size;
                cells.clear();
                std::fill(used.begin(), used.end(), 0);
                auto add = [&](int64_t c) {
                    if (c >= 0 && c <= limit && c < static_cast<int64_t>(S) && !used[c]) {
                        used[c] = 1;
                        cells.push_back(static_cast<size_t>(c));
                    }
                };
                const size_t sel = (n * Hs + hs) * Lq + lq;
                OPENVINO_ASSERT(block_count[sel] >= 0 && static_cast<size_t>(block_count[sel]) <= KB,
                                "SparseAttention: block_count must be in [0, KB]");
                for (int32_t i = 0; i < block_count[sel]; i++) {
                    const int64_t b = block_indices[sel * KB + i];
                    // An id outside [0, S / R] selects no key; skipping it also keeps b * R from overflowing.
                    if (b < 0 || b > static_cast<int64_t>(S / R))
                        continue;
                    // Stop at the last visible key, so a huge key_block_size cannot cause unbounded work.
                    const int64_t first = b * static_cast<int64_t>(R);
                    if (first > limit)
                        continue;
                    const int64_t count = std::min<int64_t>(static_cast<int64_t>(R), limit - first + 1);
                    for (int64_t t = 0; t < count; t++)
                        add(first + t);
                }
                if (causal && p >= 0)
                    for (int64_t c = (p + 1) / static_cast<int64_t>(R) * static_cast<int64_t>(R); c <= p; c++)
                        add(c);
                T* o = out + ((n * H + h) * L + l) * Ev;
                const T* qv = q + ((n * H + h) * L + l) * E;
                float mx = sinks ? static_cast<float>(sinks[h]) : -std::numeric_limits<float>::infinity();
                logits.resize(cells.size());
                for (size_t i = 0; i < cells.size(); i++) {
                    const T* kv = k + ((n * Hkv + hkv) * S + pad + cells[i]) * E;
                    float dot = 0.0f;
                    for (size_t d = 0; d < E; d++)
                        dot += static_cast<float>(qv[d]) * static_cast<float>(kv[d]);
                    logits[i] = dot * sc;
                    mx = std::max(mx, logits[i]);
                }
                float den = sinks ? std::exp(static_cast<float>(sinks[h]) - mx) : 0.0f;
                for (auto& x : logits) {
                    x = std::exp(x - mx);
                    den += x;
                }
                // Normalize before multiplying by V, so the sum cannot overflow when the result is representable.
                for (auto& x : logits)
                    x = den > 0.0f ? x / den : 0.0f;
                for (size_t d = 0; d < Ev; d++) {
                    float acc = 0.0f;
                    for (size_t i = 0; i < cells.size(); i++)
                        acc += logits[i] * static_cast<float>(v[((n * Hkv + hkv) * S + pad + cells[i]) * Ev + d]);
                    o[d] = static_cast<T>(acc);
                }
            }
        }
    }
}

}  // namespace ov::reference
