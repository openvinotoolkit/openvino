// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The host-side view of the sdpa_ocl tilings (per tuned arch and the xe_hpg SG8 ones) and of the sdpa_ocl_decode tuning,
// without kernel_impl_params. Light enough for the unit tests to include.

#pragma once

#include <cstddef>
#include <cstdint>

#include "intel_gpu/runtime/device_info.hpp"

namespace ov::intel_gpu::ocl {

// What a tiling costs on a device: the host-side view of the kernel's local memory and workgroup size.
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
};

// The stage a tiling is chosen for. base: the one supported() admits head sizes with (no stage-specific tiling).
enum class SDPAOclTilingStage { base, pa_prefill, pa_prefill_small_window, pa_mixed, plain_prefill, plain_decode };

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
};

// sdpa_ocl_decode's overrides of its Xe2 heuristic on `arch` (get_decode_tuning()); 0 / -1 = not overridden.
struct SDPAOclDecodeTuningInfo {
    size_t sg_per_wg = 0;
    int prefetch_dist = -1;
};

// The tiling sdpa_ocl uses for these head sizes on `arch`, with the SDPA_OCL_KQ_* and GRF overrides applied like choose_config()
// does; false when there is none or it does not fit the device (local memory, workgroup size). Never throws.
bool sdpa_ocl_describe_tiling(cldnn::gpu_arch arch, size_t k_head_size, size_t v_head_size, SDPAOclTilingInfo& info);

// The same for one stage, as choose_config() picks it (no SDPA_OCL_KQ_* overrides): the tuned arch's tiling, the previous
// tuned arch's where it has none, else the table tiling. False when there is none or it does not fit the device.
bool sdpa_ocl_describe_tiling(cldnn::gpu_arch arch, const SDPAOclTilingRequest& request, SDPAOclTilingInfo& info);

// make_problem()'s PA MIXED head-count rules on a device with `eus` EUs, which set SDPAOclTilingRequest::few_heads /
// many_heads.
bool sdpa_ocl_pa_mixed_few_heads(size_t heads, size_t eus);
bool sdpa_ocl_pa_mixed_many_heads(size_t heads, size_t eus);

// The decode overrides for a PA GENERATE shape (kv_u4: a u4 cache; heads_num / kv_heads_num give the kv group).
SDPAOclDecodeTuningInfo sdpa_ocl_describe_decode_tuning(cldnn::gpu_arch arch,
                                                        bool kv_u4,
                                                        size_t k_head_size,
                                                        size_t v_head_size,
                                                        size_t heads_num,
                                                        size_t kv_heads_num);

}  // namespace ov::intel_gpu::ocl
