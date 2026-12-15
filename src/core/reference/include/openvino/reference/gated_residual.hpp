// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/op/gated_residual.hpp"

namespace ov::reference {

/// Reference for ov::op::internal::GatedResidual, kind MANIFOLD, mode READ. Per row of C branches of width D:
///   xbar   = R / sqrt(mean(R^2) + epsilon) * norm             (one RMSNorm over the C*D channels)
///   logits = fn * xbar                                        fn [(2+C)*C, C*D]
///   pre    = sigmoid(logits[0:C] * scale[0] + base[0:C]) + mix_eps
///   post   = 2 * sigmoid(logits[C:2C] * scale[1] + base[C:2C])
///   comb   = sinkhorn(logits[2C:] * scale[2] + base[2C:])   [src][dst]
///   mixed  = sum_c pre_c * R_c
/// residual [rows, C*D]; mixed [rows, D], post [rows, C], comb [rows, C, C]. Computes in float.
template <typename T>
void gated_residual_manifold_read(const T* residual,
                                  const T* norm,
                                  const T* fn,
                                  const T* scale,
                                  const T* base,
                                  T* mixed,
                                  T* post,
                                  T* comb,
                                  size_t rows,
                                  size_t c,
                                  size_t d,
                                  size_t sinkhorn_iterations,
                                  float epsilon,
                                  float mix_eps) {
    const size_t k = c * d;
    const size_t logit_count = (2 + c) * c;
    const auto sigmoid = [](float v) {
        return 1.0f / (1.0f + std::exp(-v));
    };
    const float s_pre = static_cast<float>(scale[0]);
    const float s_post = static_cast<float>(scale[1]);
    const float s_comb = static_cast<float>(scale[2]);
    std::vector<float> xbar(k), logits(logit_count), pre(c), m(c * c);
    for (size_t r = 0; r < rows; ++r) {
        const T* x = residual + r * k;
        double sum_sq = 0.0;
        for (size_t j = 0; j < k; ++j) {
            const auto v = static_cast<double>(x[j]);
            sum_sq += v * v;
        }
        const auto inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(k) + epsilon));
        for (size_t j = 0; j < k; ++j) {
            xbar[j] = static_cast<float>(x[j]) * inv_rms * static_cast<float>(norm[j]);
        }
        for (size_t o = 0; o < logit_count; ++o) {
            float acc = 0.0f;
            for (size_t j = 0; j < k; ++j) {
                acc += static_cast<float>(fn[o * k + j]) * xbar[j];
            }
            logits[o] = acc;
        }
        for (size_t i = 0; i < c; ++i) {
            pre[i] = sigmoid(logits[i] * s_pre + static_cast<float>(base[i])) + mix_eps;
            post[r * c + i] = static_cast<T>(2.0f * sigmoid(logits[c + i] * s_post + static_cast<float>(base[c + i])));
        }
        for (size_t i = 0; i < c * c; ++i) {
            m[i] = logits[2 * c + i] * s_comb + static_cast<float>(base[2 * c + i]);
        }
        // m[src * c + dst]: softmax over dst, + mix_eps
        for (size_t src = 0; src < c; ++src) {
            float* row = m.data() + src * c;
            const float row_max = *std::max_element(row, row + c);
            float sum = 0.0f;
            for (size_t dst = 0; dst < c; ++dst) {
                row[dst] = std::exp(row[dst] - row_max);
                sum += row[dst];
            }
            for (size_t dst = 0; dst < c; ++dst) {
                row[dst] = row[dst] / sum + mix_eps;
            }
        }
        const auto normalize_columns = [&]() {
            for (size_t dst = 0; dst < c; ++dst) {
                float sum = mix_eps;
                for (size_t src = 0; src < c; ++src) {
                    sum += m[src * c + dst];
                }
                for (size_t src = 0; src < c; ++src) {
                    m[src * c + dst] /= sum;
                }
            }
        };
        const auto normalize_rows = [&]() {
            for (size_t src = 0; src < c; ++src) {
                float sum = mix_eps;
                for (size_t dst = 0; dst < c; ++dst) {
                    sum += m[src * c + dst];
                }
                for (size_t dst = 0; dst < c; ++dst) {
                    m[src * c + dst] /= sum;
                }
            }
        };
        normalize_columns();
        for (size_t it = 1; it < sinkhorn_iterations; ++it) {
            normalize_rows();
            normalize_columns();
        }
        for (size_t i = 0; i < c * c; ++i) {
            comb[r * c * c + i] = static_cast<T>(m[i]);
        }
        for (size_t e = 0; e < d; ++e) {
            float acc = 0.0f;
            for (size_t i = 0; i < c; ++i) {
                acc += pre[i] * static_cast<float>(x[i * d + e]);
            }
            mixed[r * d + e] = static_cast<T>(acc);
        }
    }
}

/// Reference for ov::op::internal::GatedResidual, kind MANIFOLD, mode WRITE. Per row:
///   out[d, :] = y[:] * post[d] + sum_s comb[s][d] * residual[s, :]
/// residual / out [rows, C * D], y [rows, D], post [rows, C], comb [rows, C, C] laid out [src][dst].
template <typename T>
void gated_residual_manifold_write(const T* residual,
                                   const T* y,
                                   const T* post,
                                   const T* comb,
                                   T* out,
                                   size_t rows,
                                   size_t c,
                                   size_t d) {
    for (size_t r = 0; r < rows; ++r) {
        const T* res = residual + r * c * d;
        const T* p = post + r * c;
        const T* m = comb + r * c * c;
        for (size_t dst = 0; dst < c; ++dst) {
            for (size_t e = 0; e < d; ++e) {
                float acc = static_cast<float>(y[r * d + e]) * static_cast<float>(p[dst]);
                for (size_t src = 0; src < c; ++src) {
                    acc += static_cast<float>(m[src * c + dst]) * static_cast<float>(res[src * d + e]);
                }
                out[(r * c + dst) * d + e] = static_cast<T>(acc);
            }
        }
    }
}

/// Reference for ov::op::internal::GatedResidual, kind MANIFOLD, dispatching on the mode. inputs and outputs are in
/// the node's port order (ManifoldReadInput for READ, ManifoldWriteInput for WRITE); rows is the product of the
/// residual's leading dimensions.
template <typename T>
void gated_residual_manifold(const ov::op::internal::GatedResidual::Config& config,
                             const std::vector<const T*>& inputs,
                             const std::vector<T*>& outputs,
                             size_t rows) {
    using GatedResidual = ov::op::internal::GatedResidual;
    switch (config.mode) {
    case GatedResidual::Mode::READ: {
        using Input = GatedResidual::ManifoldReadInput;
        OPENVINO_ASSERT(inputs.size() == 5 && outputs.size() == 3,
                        "GatedResidual (MANIFOLD READ) expects 5 inputs and 3 outputs");
        gated_residual_manifold_read<T>(inputs[Input::RESIDUAL],
                                        inputs[Input::NORM_WEIGHT],
                                        inputs[Input::FN],
                                        inputs[Input::SCALE],
                                        inputs[Input::BASE],
                                        outputs[0],
                                        outputs[1],
                                        outputs[2],
                                        rows,
                                        config.hc_count,
                                        config.hidden_size,
                                        config.sinkhorn_iterations,
                                        config.epsilon,
                                        config.mix_eps);
        break;
    }
    case GatedResidual::Mode::WRITE: {
        using Input = GatedResidual::ManifoldWriteInput;
        OPENVINO_ASSERT(inputs.size() == 4 && outputs.size() == 1,
                        "GatedResidual (MANIFOLD WRITE) expects 4 inputs and 1 output");
        gated_residual_manifold_write<T>(inputs[Input::RESIDUAL],
                                         inputs[Input::SUBLAYER_Y],
                                         inputs[Input::POST],
                                         inputs[Input::COMB],
                                         outputs[0],
                                         rows,
                                         config.hc_count,
                                         config.hidden_size);
        break;
    }
    default:
        OPENVINO_THROW("GatedResidual (MANIFOLD) supports the READ and WRITE modes only, got mode ",
                       static_cast<int>(config.mode));
    }
}

}  // namespace ov::reference
