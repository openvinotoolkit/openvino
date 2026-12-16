// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

#include "openvino/core/type/element_type.hpp"

namespace ov::intel_gpu::ocl {

// Weight types of the experts the moe_3gemm_swiglu_opt primitive takes. u3 runs prefill, and decode where the u3 batched
// GEMV doesn't apply, on the grouped GEMM path.
inline const ov::element::TypeVector& get_moe_compressed_weight_types() {
    static const ov::element::TypeVector types{ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8, ov::element::u3};
    return types;
}

// Zero point types of the experts the moe_3gemm_swiglu_opt primitive takes
inline const ov::element::TypeVector& get_moe_zero_point_types() {
    static const ov::element::TypeVector types{ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8};
    return types;
}

// Compression of one expert GEMM. The zero point is dynamic for a symmetric GEMM. group_size is the number of K values of
// one scale group (k for per-channel compression, a single group), 0 if it is not to be checked.
struct MoeGemmCompression {
    ov::element::Type weight;
    ov::element::Type scale;
    ov::element::Type zp = ov::element::dynamic;
    size_t group_size = 0;
    size_t k = 0;
};

// The OneDNN grouped matmul that runs the prefill, and the decode where no GEMV kernel takes the experts, takes scale groups
// of a multiple of this many K values (onednn_matmul::w_scale()); per-channel weights pass K as the group size.
constexpr size_t moe_onednn_group_size_step = 32;

// Whether the moe_3gemm_swiglu_opt primitive takes an expert (the routed experts, or the shared expert) of these gate, up
// and down GEMMs. The primitive validates the routed and the shared experts independently with it, and the shared expert
// fusion creates only what it accepts. The group sizes (if given) are those the OneDNN path takes: one for the three GEMMs,
// or a single group in each (per channel), of a multiple of moe_onednn_group_size_step.
inline bool is_supported_expert_compression(const std::array<MoeGemmCompression, 3>& gemms) {
    const auto contains = [](const ov::element::TypeVector& types, ov::element::Type type) {
        return std::find(types.begin(), types.end(), type) != types.end();
    };
    const auto is_signed = [](ov::element::Type type) {
        return type == ov::element::i4 || type == ov::element::i8;
    };
    const auto is_per_channel = [](const MoeGemmCompression& gemm) {
        return gemm.group_size == gemm.k;
    };
    for (size_t i = 0; i < gemms.size(); ++i) {
        const auto& gemm = gemms[i];
        if (!contains(get_moe_compressed_weight_types(), gemm.weight) || gemm.scale != ov::element::f16) {
            return false;
        }
        if (gemm.group_size != 0) {
            if (gemm.k % gemm.group_size != 0 || gemm.group_size % moe_onednn_group_size_step != 0) {
                return false;
            }
            for (size_t j = 0; j < i; ++j) {
                const auto& other = gemms[j];
                if (other.group_size != 0 && other.group_size != gemm.group_size && !(is_per_channel(other) && is_per_channel(gemm))) {
                    return false;
                }
            }
        }
        const bool has_zp = gemm.zp != ov::element::dynamic;
        // Weight width, signedness and zero points are per GEMV kernel: gate and up share one, down has its own. The gate_up GEMV
        // reorders the activations once, for the gate's weight width, so an up GEMM of another width would read them wrongly.
        if (i == 1 && (gemm.weight.bitwidth() != gemms[0].weight.bitwidth() || is_signed(gemm.weight) != is_signed(gemms[0].weight) ||
                       has_zp != (gemms[0].zp != ov::element::dynamic))) {
            return false;
        }
        if (has_zp) {
            // The batched GEMV reads 4-bit zero points packed and 8-bit ones unpacked, but only the 4-bit GEMV
            // takes both: 4-bit weights accept 4-bit or u8 zero points (GGUF Q4_1/Q4_K), 8-bit weights 8-bit ones.
            // u3 never runs it (the u3 GEMV or OneDNN do) and its zp is u8, so it is exempt.
            const bool zp_width_ok =
                gemm.weight == ov::element::u3 || gemm.zp.bitwidth() == gemm.weight.bitwidth() || (gemm.weight.bitwidth() == 4 && gemm.zp == ov::element::u8);
            if (!contains(get_moe_zero_point_types(), gemm.zp) || !zp_width_ok) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace ov::intel_gpu::ocl
