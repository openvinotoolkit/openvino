// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The host-side view of the sdpa_ocl tilings (per tuned arch and the xe_hpg SG8 ones) and of the sdpa_ocl_decode tuning,
// without kernel_impl_params. Light enough for the unit tests to include.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "intel_gpu/runtime/device_info.hpp"

namespace ov::intel_gpu::ocl {

// The arch whose tuned settings a device takes ("Tuning by arch" in docs/sdpa_ocl.md), oldest first; a newly tuned arch
// is appended. Where the tuned arch has no setting of its own, the previous one's applies. Generic xe3p has its own PA
// PREFILL/MIXED tier, while discrete xe3p (e.g. CRI) has a more specific tier that falls through to generic xe3p -> xe3 -> xe2.
enum class SDPAOclTunedArch { none, xe2, xe3, xe3p, xe3p_discrete };

inline SDPAOclTunedArch sdpa_ocl_get_tuned_arch(cldnn::gpu_arch arch,
                                                cldnn::device_type dev_type = cldnn::device_type::integrated_gpu) {
    if (arch >= cldnn::gpu_arch::xe3p && dev_type == cldnn::device_type::discrete_gpu) {
        return SDPAOclTunedArch::xe3p_discrete;
    }
    if (arch >= cldnn::gpu_arch::xe3p) {
        return SDPAOclTunedArch::xe3p;
    }
    if (arch >= cldnn::gpu_arch::xe3) {
        return SDPAOclTunedArch::xe3;
    }
    if (arch >= cldnn::gpu_arch::xe_hpc) {
        return SDPAOclTunedArch::xe2;  // xe_hpc and xe2: the same SG16 DPAS / 2D block IO / 256 GRF paths
    }
    return SDPAOclTunedArch::none;  // xe_hpg and older: their own (SG8) paths
}

inline SDPAOclTunedArch sdpa_ocl_get_tuned_arch(const cldnn::device_info& info) {
    return sdpa_ocl_get_tuned_arch(info.arch, info.dev_type);
}

// Per-thread GRF intent for sdpa_ocl / sdpa_ocl_decode compilation and per-GRF workgroup-fit bounds.
enum class SDPAOclGrfMode : int {
    grf_128 = 128,  // default compiler mode (no explicit -cl-intel-*-GRF-per-thread flag)
    grf_256 = 256,  // -cl-intel-256-GRF-per-thread
    grf_512 = 512,  // -cl-intel-512-GRF-per-thread (arch >= xe3p only)
};

inline constexpr bool sdpa_ocl_supports_grf_mode(cldnn::gpu_arch arch, SDPAOclGrfMode mode) {
    switch (mode) {
    case SDPAOclGrfMode::grf_128:
    case SDPAOclGrfMode::grf_256:
        return true;
    case SDPAOclGrfMode::grf_512:
        return arch >= cldnn::gpu_arch::xe3p;
    }
    return false;
}

// Maximum work-items per workgroup allowed by the per-thread GRF mode on `arch` (1024 at 128 GRF, 512 at 256 GRF,
// 256 at 512 GRF on arch >= xe3p, 0 where the GRF mode is unsupported).
inline constexpr size_t sdpa_ocl_max_wg_size(cldnn::gpu_arch arch, SDPAOclGrfMode mode = SDPAOclGrfMode::grf_128) {
    switch (mode) {
    case SDPAOclGrfMode::grf_128:
        return 1024;
    case SDPAOclGrfMode::grf_256:
        return 512;
    case SDPAOclGrfMode::grf_512:
        return arch >= cldnn::gpu_arch::xe3p ? 256 : 0;
    }
    return 0;
}

// Compiler build option for `mode` on `arch`: -cl-intel-512-GRF-per-thread is emitted only for arch >= xe3p.
inline const char* sdpa_ocl_grf_build_option(cldnn::gpu_arch arch, SDPAOclGrfMode mode) {
    switch (mode) {
    case SDPAOclGrfMode::grf_512:
        return arch >= cldnn::gpu_arch::xe3p ? " -cl-intel-512-GRF-per-thread" : " -cl-intel-256-GRF-per-thread";
    case SDPAOclGrfMode::grf_256:
        return " -cl-intel-256-GRF-per-thread";
    case SDPAOclGrfMode::grf_128:
    default:
        return "";
    }
}

// What a tiling costs on a device: the host-side view of the kernel's local memory, GRF intent and workgroup size.
struct SDPAOclTilingInfo {
    int subgroup_size = 0;
    int sg_per_wg = 0;
    int wg_size = 0;  // sg_per_wg * subgroup_size work-items
    int kq_sg_tile_keys = 0;
    int kq_sg_tile_queries = 0;
    int kq_sg_per_wg_keys = 0;
    int kq_sg_per_wg_queries = 0;
    int sv_sg_tile_values = 0;
    int sv_sg_tile_scores = 0;
    int sv_sg_per_wg_values = 0;
    int sv_sg_per_wg_scores = 0;
    int kq_wg_tile_keys = 0;
    int kq_wg_tile_queries = 0;
    size_t slm_bytes = 0;
    // The tiling's jit switches: large_grf, prefill_pipeline, v_prefetch, v_prefetch_l3, micro_math, mixed_prefetch_v,
    // mixed_prefetch_k, noncausal_kq_branch, plain_decode, causal_skip_off, v_i8_convert, grf512 as bits 0-11, and wide_reads.
    uint32_t flags = 0;
    int wide_reads = 0;
    size_t k_head_size = 0;
    size_t v_head_size = 0;
    size_t max_wg_size = 0;
    SDPAOclGrfMode grf_mode = SDPAOclGrfMode::grf_128;
    int grf_count = 128;
    cldnn::device_type dev_type = cldnn::device_type::integrated_gpu;
    SDPAOclTunedArch tuned_arch = SDPAOclTunedArch::none;
};

// The stage a tiling is chosen for. base: the one supported() admits head sizes with (no stage-specific tiling).
enum class SDPAOclTilingStage { base, pa_prefill, pa_mixed, plain_prefill, plain_decode };

// A tiling request without kernel_impl_params: what make_problem() derives from the op. The cache, mask and V fields
// are the plain-SDPA ones; q_len / n_keys are read only when shape_agnostic is false.
struct SDPAOclTilingRequest {
    SDPAOclTilingStage stage = SDPAOclTilingStage::base;
    size_t k_head_size = 0;
    size_t v_head_size = 0;
    bool few_heads = false;   // PA MIXED
    bool many_heads = false;  // PA MIXED
    bool shape_agnostic = true;
    int64_t q_len = 0;
    int64_t n_keys = 0;
    bool f16_qkv = true;
    bool mask_input = false;
    bool i8_per_channel_kv = false;
    bool u4_per_channel_kv = false;
    bool v_transposed = false;
    cldnn::device_type dev_type = cldnn::device_type::integrated_gpu;
    std::optional<SDPAOclGrfMode> grf_mode;
};

// sdpa_ocl_decode's overrides of its Xe2 heuristic on `arch` (get_decode_tuning()); 0 / -1 = not overridden.
struct SDPAOclDecodeTuningInfo {
    size_t sg_per_wg = 0;
    int prefetch_dist = -1;
    SDPAOclGrfMode grf_mode = SDPAOclGrfMode::grf_128;
    int grf_count = 128;
    bool grf_overridden = false;
    size_t k_head_size = 0;
    size_t v_head_size = 0;
    cldnn::device_type dev_type = cldnn::device_type::integrated_gpu;
    SDPAOclTunedArch tuned_arch = SDPAOclTunedArch::none;
};

// Whether the sdpa_ocl getenv switches are compiled into the backend (false in the default SDPA_OCL_NO_GETENV=ON build).
bool sdpa_ocl_env_switches_enabled();

// Whether a described tiling's workgroup size, GRF mode and local memory fit `arch` at `k_head_size`.
bool sdpa_ocl_tiling_fits_device(cldnn::gpu_arch arch, size_t k_head_size, const SDPAOclTilingInfo& info);

// Whether sdpa_ocl emits GATE_INACTIVE_SV_SG=1 for a tiling: discrete Xe3p (SDPAOclTunedArch::xe3p_discrete, SG16) at
// exact v_head_size == 96 when sv_sg_tile_values * sv_sg_per_wg_values > v_head_size, unless overridden by
// SDPA_OCL_D96_GATE_INACTIVE_SV=0.
bool sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch tuned_arch,
                                  size_t v_head_size,
                                  int sv_sg_tile_values,
                                  int sv_sg_per_wg_values,
                                  int subgroup_size = 16);
inline bool sdpa_ocl_gate_inactive_sv_sg(const SDPAOclTilingInfo& info) {
    return sdpa_ocl_gate_inactive_sv_sg(info.tuned_arch,
                                         info.v_head_size,
                                         info.sv_sg_tile_values,
                                         info.sv_sg_per_wg_values,
                                         info.subgroup_size);
}

// The tiling sdpa_ocl uses for these head sizes on `arch`, with the SDPA_OCL_KQ_* overrides applied like choose_config() does;
// false when there is none or it does not fit the device (local memory, workgroup size). Never throws.
bool sdpa_ocl_describe_tiling(cldnn::gpu_arch arch,
                              size_t k_head_size,
                              size_t v_head_size,
                              SDPAOclTilingInfo& info,
                              cldnn::device_type dev_type = cldnn::device_type::integrated_gpu);

// The same for one stage, as choose_config() picks it (no SDPA_OCL_KQ_* overrides): the tuned arch's tiling, the previous
// tuned arch's where it has none, else the table tiling. False when there is none or it does not fit the device.
bool sdpa_ocl_describe_tiling(cldnn::gpu_arch arch, const SDPAOclTilingRequest& request, SDPAOclTilingInfo& info);
bool sdpa_ocl_describe_tiling(const cldnn::device_info& device, const SDPAOclTilingRequest& request, SDPAOclTilingInfo& info);

// The decode overrides for a PA GENERATE shape (kv_u4: a u4 cache; heads_num / kv_heads_num give the kv group).
SDPAOclDecodeTuningInfo sdpa_ocl_describe_decode_tuning(cldnn::gpu_arch arch,
                                                        bool kv_u4,
                                                        size_t k_head_size,
                                                        size_t v_head_size,
                                                        size_t heads_num,
                                                        size_t kv_heads_num,
                                                        cldnn::device_type dev_type = cldnn::device_type::integrated_gpu);
SDPAOclDecodeTuningInfo sdpa_ocl_describe_decode_tuning(const cldnn::device_info& device,
                                                        bool kv_u4,
                                                        size_t k_head_size,
                                                        size_t v_head_size,
                                                        size_t heads_num,
                                                        size_t kv_heads_num);

}  // namespace ov::intel_gpu::ocl
