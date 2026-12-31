// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstddef>

#include "openvino/core/type/element_type.hpp"
#include "openvino/util/container_util.hpp"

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

// Compression of one expert GEMM. The zero point is dynamic for a symmetric GEMM; zp_scalar marks one zero point for all
// the weights. group_size is the number of K values of one scale group (k for per-channel compression, a single group), 0 if
// it is not to be checked.
struct MoeGemmCompression {
    ov::element::Type weight;
    ov::element::Type scale;
    ov::element::Type zp = ov::element::dynamic;
    size_t group_size = 0;
    size_t k = 0;
    bool zp_scalar = false;
};

// The OneDNN grouped matmul that runs the prefill, and the decode where no GEMV kernel takes the experts, takes scale groups
// of a multiple of this many K values (onednn_matmul::w_scale()); per-channel weights pass K as the group size.
constexpr size_t moe_onednn_group_size_step = 32;

// Whether the moe_3gemm_swiglu_opt primitive takes an expert (the routed experts, or the shared expert) of these gate, up
// and down GEMMs, with scales of scale_type: f16 for the primitive, and the routed experts' scale type for the shared expert
// fusion, which runs before ConvertPrecision. The primitive validates the routed and the shared experts independently with
// it, and the shared expert fusion creates only what it accepts. Each rule comes from the kernels:
// - One scale type for the three GEMMs.
// - No u3 GEMM next to a non-u3 gate: the decode path follows the gate's weight type, so the batched GEMV would read the u3
//   weights of another GEMM as bytes. A u3 gate never runs the batched GEMV, and with a down GEMM of another type neither
//   u3 kernel takes the expert, so it runs on the OneDNN grouped GEMM, which sets up each GEMM from its own weight and zero
//   point types.
// - 8-bit zero points and a single zero point for all the weights (zp_scalar) in the u3 GEMMs: only the u3 kernels take them.
//   The u3 kernels check that their GEMMs agree in zp_scalar (same_int3_layout()), the grouped GEMM takes one per GEMM.
// - Gate and up have the same signedness and zero point form (and same weight width for u3); non-u3 gate and up may
//   differ in weight width (4-bit vs 8-bit) and per-channel vs grouped group_size (e.g. NNCF ratio < 1.0). Down has a
//   GEMV of its own.
// - The batched GEMV reads 4-bit zero points packed and 8-bit ones unpacked: 4-bit weights take 4-bit or u8 zero points
//   (GGUF Q4_1/Q4_K), 8-bit weights 8-bit ones.
// - Group sizes (if given) are those the OneDNN path takes: at most one grouped group_size across the three GEMMs,
//   optionally mixed with per-channel projections (single group of K) for non-u3 experts, all multiples of
//   moe_onednn_group_size_step.
inline bool is_supported_expert_compression(const std::array<MoeGemmCompression, 3>& gemms, ov::element::Type scale_type) {
    const auto is_per_channel = [](const MoeGemmCompression& gemm) {
        return gemm.group_size == gemm.k;
    };
    const auto& gate = gemms[0];
    const bool gate_u3 = gate.weight == ov::element::u3;
    for (size_t i = 0; i < gemms.size(); ++i) {
        const auto& gemm = gemms[i];
        if (!ov::util::contains(get_moe_compressed_weight_types(), gemm.weight) || gemm.scale != scale_type || (gemm.weight == ov::element::u3 && !gate_u3)) {
            return false;
        }
        if (gemm.group_size != 0) {
            if (gemm.k % gemm.group_size != 0 || gemm.group_size % moe_onednn_group_size_step != 0) {
                return false;
            }
            for (size_t j = 0; j < i; ++j) {
                const auto& other = gemms[j];
                if (other.group_size != 0 && other.group_size != gemm.group_size) {
                    const bool ok_mixed = gate_u3 ? (is_per_channel(other) && is_per_channel(gemm)) : (is_per_channel(other) || is_per_channel(gemm));
                    if (!ok_mixed) {
                        return false;
                    }
                }
            }
        }
        const bool has_zp = gemm.zp != ov::element::dynamic;
        if (i == 1 && ((gate_u3 && gemm.weight.bitwidth() != gate.weight.bitwidth()) || gemm.weight.is_signed() != gate.weight.is_signed() ||
                       has_zp != (gate.zp != ov::element::dynamic))) {
            return false;
        }
        if (!has_zp) {
            continue;
        }
        const bool is_u3 = gemm.weight == ov::element::u3;
        const bool zp_width_ok =
            is_u3 ? (gemm.zp.bitwidth() == 8) : (gemm.zp.bitwidth() == gemm.weight.bitwidth() || (gemm.weight.bitwidth() == 4 && gemm.zp == ov::element::u8));
        if (!ov::util::contains(get_moe_zero_point_types(), gemm.zp) || !zp_width_ok || (gemm.zp_scalar && !is_u3)) {
            return false;
        }
    }
    return true;
}

}  // namespace ov::intel_gpu::ocl
