// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

#include "openvino/core/type/element_type.hpp"

namespace ov::intel_gpu::ocl {

// Compression of one expert GEMM. The zero point is dynamic for a symmetric GEMM.
struct MoeGemmCompression {
    ov::element::Type weight;
    ov::element::Type scale;
    ov::element::Type zp = ov::element::dynamic;
};

// Whether the moe_3gemm_swiglu_opt primitive takes an expert (the routed experts, or the shared expert) of these gate, up
// and down GEMMs. The primitive validates the routed and the shared experts independently with it, and the shared expert
// fusion creates only what it accepts.
inline bool is_supported_expert_compression(const std::array<MoeGemmCompression, 3>& gemms) {
    // u3 runs prefill, and decode where the u3 batched GEMV doesn't apply, on the grouped GEMM path
    static constexpr std::array supported_weights = {ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8, ov::element::u3};
    static constexpr std::array supported_zps = {ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8};
    const auto contains = [](const auto& types, ov::element::Type type) {
        return std::find(types.begin(), types.end(), type) != types.end();
    };
    const auto is_signed = [](ov::element::Type type) {
        return type == ov::element::i4 || type == ov::element::i8;
    };
    for (size_t i = 0; i < gemms.size(); ++i) {
        const auto& gemm = gemms[i];
        if (!contains(supported_weights, gemm.weight) || gemm.scale != ov::element::f16) {
            return false;
        }
        const bool has_zp = gemm.zp != ov::element::dynamic;
        // Signedness and zero points are per GEMV kernel: gate and up share one, down has its own
        if (i == 1 && (is_signed(gemm.weight) != is_signed(gemms[0].weight) || has_zp != (gemms[0].zp != ov::element::dynamic))) {
            return false;
        }
        if (has_zp) {
            // The batched GEMV reads 4-bit zero points packed and 8-bit ones unpacked, but only the 4-bit GEMV
            // takes both: 4-bit weights accept 4-bit or u8 zero points (GGUF Q4_1/Q4_K), 8-bit weights 8-bit ones.
            // u3 never runs it (the u3 GEMV or OneDNN do) and its zp is u8, so it is exempt.
            const bool zp_width_ok =
                gemm.weight == ov::element::u3 || gemm.zp.bitwidth() == gemm.weight.bitwidth() || (gemm.weight.bitwidth() == 4 && gemm.zp == ov::element::u8);
            if (!contains(supported_zps, gemm.zp) || !zp_width_ok) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace ov::intel_gpu::ocl
