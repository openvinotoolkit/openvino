// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

namespace ov::reference {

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

}  // namespace ov::reference
