// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ov::reference {

struct LinearAttentionArgs {
    size_t batch;
    size_t seq;
    size_t q_heads;
    size_t k_heads;
    size_t v_heads;
    size_t dk;
    size_t dv;
    bool gated;          // decay is read
    bool delta;          // beta is read
    bool per_key_decay;  // decay [B, T, Hv, dk], otherwise [B, T, Hv]
    bool shared_beta;    // beta [B, T, 1], otherwise [B, T, Hv]
    float scale;         // resolved readout scale
};

/// \brief Recurrent linear attention (LinearAttention-17). Every value head keeps a [dk, dv] state in f32, so the
/// recurrence does not round between tokens; inputs are read and outputs written in their own types.
///
/// \param past   [B, Hv, dk, dv] initial state, or nullptr for zeros.
/// \param decay  Log-space decay, or nullptr when not gated.
/// \param beta   Update rate, or nullptr when not delta.
/// \param out    [B, T, max(Hq, Hv), dv].
/// \param present [B, Hv, dk, dv].
/// \param states [B, T, Hv, dk, dv], or nullptr.
template <typename T, typename S>
void linear_attention(const T* query,
                      const T* key,
                      const T* value,
                      const S* past,
                      const T* decay,
                      const T* beta,
                      T* out,
                      S* present,
                      S* states,
                      const LinearAttentionArgs& a) {
    const size_t Hq = a.q_heads, Hk = a.k_heads, Hv = a.v_heads, dk = a.dk, dv = a.dv, T_ = a.seq;
    const size_t out_heads = std::max(Hq, Hv);
    const size_t state_size = dk * dv;
    std::vector<float> s(state_size);
    std::vector<float> u(dv);
    for (size_t b = 0; b < a.batch; ++b) {
        for (size_t h = 0; h < Hv; ++h) {
            if (past) {
                const S* src = past + (b * Hv + h) * state_size;
                std::transform(src, src + state_size, s.begin(), [](S x) {
                    return static_cast<float>(x);
                });
            } else {
                std::fill(s.begin(), s.end(), 0.0f);
            }
            // Adjacent value heads share a key head; query and value heads are shared in adjacent groups.
            const size_t hk = h * Hk / Hv;
            for (size_t t = 0; t < T_; ++t) {
                const size_t token = b * T_ + t;
                const T* k = key + (token * Hk + hk) * dk;
                const T* v = value + (token * Hv + h) * dv;
                if (a.gated) {
                    // A per-head decay is one scalar for the whole state, so exp() runs once per token.
                    float e = a.per_key_decay ? 0.0f : std::exp(static_cast<float>(decay[token * Hv + h]));
                    for (size_t i = 0; i < dk; ++i) {
                        if (a.per_key_decay) {
                            e = std::exp(static_cast<float>(decay[(token * Hv + h) * dk + i]));
                        }
                        for (size_t j = 0; j < dv; ++j) {
                            s[i * dv + j] *= e;
                        }
                    }
                }
                for (size_t j = 0; j < dv; ++j) {
                    u[j] = static_cast<float>(v[j]);
                }
                if (a.delta) {
                    const float bt = static_cast<float>(beta[a.shared_beta ? token : token * Hv + h]);
                    for (size_t j = 0; j < dv; ++j) {
                        float r = 0.0f;
                        for (size_t i = 0; i < dk; ++i) {
                            r += s[i * dv + j] * static_cast<float>(k[i]);
                        }
                        u[j] = bt * (u[j] - r);
                    }
                }
                for (size_t i = 0; i < dk; ++i) {
                    const float ki = static_cast<float>(k[i]);
                    for (size_t j = 0; j < dv; ++j) {
                        s[i * dv + j] += ki * u[j];
                    }
                }
                if (states) {
                    S* dst = states + (token * Hv + h) * state_size;
                    std::transform(s.begin(), s.end(), dst, [](float x) {
                        return static_cast<S>(x);
                    });
                }
                const auto read = [&](size_t hq, size_t ho) {
                    const T* q = query + (token * Hq + hq) * dk;
                    T* o = out + (token * out_heads + ho) * dv;
                    for (size_t j = 0; j < dv; ++j) {
                        float acc = 0.0f;
                        for (size_t i = 0; i < dk; ++i) {
                            acc += static_cast<float>(q[i]) * s[i * dv + j];
                        }
                        o[j] = static_cast<T>(a.scale * acc);
                    }
                };
                if (Hq >= Hv) {
                    const size_t group = Hq / Hv;
                    for (size_t g = 0; g < group; ++g) {
                        read(h * group + g, h * group + g);
                    }
                } else {
                    read(h * Hq / Hv, h);
                }
            }
            S* dst = present + (b * Hv + h) * state_size;
            std::transform(s.begin(), s.end(), dst, [](float x) {
                return static_cast<S>(x);
            });
        }
    }
}

}  // namespace ov::reference
