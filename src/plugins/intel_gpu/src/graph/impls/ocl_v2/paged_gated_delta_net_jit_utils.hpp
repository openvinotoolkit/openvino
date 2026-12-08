// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "intel_gpu/runtime/device_info.hpp"

namespace ov::intel_gpu::ocl::paged_gated_delta_net_jit {

inline size_t get_subgroup_size(cldnn::gpu_arch arch) {
    switch (arch) {
    case cldnn::gpu_arch::gen9:
    case cldnn::gpu_arch::gen11:
    case cldnn::gpu_arch::xe_lp:
    case cldnn::gpu_arch::xe_hp:
    case cldnn::gpu_arch::xe_hpg:
        return 8;
    case cldnn::gpu_arch::xe_hpc:
    case cldnn::gpu_arch::xe2:
    case cldnn::gpu_arch::xe3:
    case cldnn::gpu_arch::xe3p:
    default:
        return 16;
    }
}

// The 256-register mode exists from Xe-HP on. Earlier parts run with 128.
inline bool supports_large_grf(cldnn::gpu_arch arch) {
    switch (arch) {
    case cldnn::gpu_arch::gen9:
    case cldnn::gpu_arch::gen11:
    case cldnn::gpu_arch::xe_lp:
        return false;
    default:
        return true;
    }
}

inline size_t get_grf_bytes(cldnn::gpu_arch arch) {
    switch (arch) {
    case cldnn::gpu_arch::gen9:
    case cldnn::gpu_arch::gen11:
    case cldnn::gpu_arch::xe_lp:
    case cldnn::gpu_arch::xe_hp:
    case cldnn::gpu_arch::xe_hpg:
        return 32;
    default:
        return 64;
    }
}

// Floats per lane in a thread's register file: its size divided by the subgroup width.
inline size_t get_lane_float_capacity(cldnn::gpu_arch arch, bool large_grf) {
    const size_t grf_regs = (large_grf && supports_large_grf(arch)) ? 256 : 128;
    return grf_regs * get_grf_bytes(arch) / (get_subgroup_size(arch) * sizeof(float));
}

// Keep standard 128-GRF mode whenever 4 v-rows of state plus operands fit (e.g.
// k_head_dims <= 128 on SIMD16), preserving full 8-thread/EU hardware occupancy
// across 32-Xe-core GPUs and avoiding 128/256-GRF mode switches. Enable 256-GRF
// mode only for wider k_head_dims (e.g. 256 or 512).
inline bool needs_large_grf(size_t k_head_dims, cldnn::gpu_arch arch) {
    if (!supports_large_grf(arch)) {
        return false;
    }
    const size_t lane_elems = k_head_dims / get_subgroup_size(arch);
    return (4 + 4) * lane_elems + 32 >= get_lane_float_capacity(arch, false);
}

// v rows each subgroup holds under d-on-lanes. With multi-subgroup SLM sharing of
// normalized q/k across the workgroup, v_rows = 4 balances register footprint
// (32 floats/lane at k_head_dims = 128, zero spills in 128-GRF mode) with high
// subgroup occupancy (1,024 subgroups for 32 heads x 128 v-dims).
inline size_t get_v_rows_per_thread(size_t k_head_dims, cldnn::gpu_arch arch) {
    const size_t lane_elems = k_head_dims / get_subgroup_size(arch);
    const size_t capacity = get_lane_float_capacity(arch, needs_large_grf(k_head_dims, arch));
    size_t v_rows = 4;
    while (v_rows > 1 && (v_rows + 4) * lane_elems + 32 >= capacity) {
        v_rows /= 2;
    }
    return v_rows;
}

inline size_t get_xe_core_count(const cldnn::device_info& info) {
    return static_cast<size_t>(info.num_slices) * info.num_sub_slices_per_slice;
}

// Number of v-tile subgroups packed into one workgroup so they share normalized
// q, k, exp(gate), beta and coalesced v/output accesses through SLM.
inline size_t get_subgroups_per_wg(size_t v_head_nums,
                                   size_t v_head_dims,
                                   size_t v_rows,
                                   const cldnn::device_info& info) {
    const size_t subgroup_size = get_subgroup_size(info.arch);
    const size_t max_sg_per_wg = std::max<size_t>(1, info.max_work_group_size / subgroup_size);
    const size_t v_tiles = (v_head_dims + v_rows - 1) / v_rows;
    const size_t xe_cores = get_xe_core_count(info);

    size_t sg_per_wg = 1;
    if (v_tiles >= 8) {
        sg_per_wg = 8;
    } else if (v_tiles >= 4) {
        sg_per_wg = 4;
    } else if (v_tiles >= 2) {
        sg_per_wg = 2;
    }
    sg_per_wg = std::min(sg_per_wg, max_sg_per_wg);

    // Prefer an exact divisor of v_tiles (>= 4) when v_tiles is e.g. 12 (V_HEAD_DIM = 48).
    if (sg_per_wg == 8 && (v_tiles % 8) != 0 && (v_tiles % 4) == 0) {
        sg_per_wg = 4;
    }

    // Ensure at least 2 workgroups per Xe core on single-sequence calls when head count is small.
    const size_t v_wgs_at_8 = (v_tiles + 7) / 8;
    if (xe_cores > 0 && sg_per_wg == 8 && v_head_nums * v_wgs_at_8 < xe_cores * 2 && max_sg_per_wg >= 4) {
        sg_per_wg = 4;
    }

    return sg_per_wg;
}

// Number of tokens cooperatively staged into SLM per barrier round in the general
// prefill kernel. Staging 2 tokens per subgroup (16 tokens for 8 subgroups at
// k_head_dims <= 128, ~18.1 KB SLM) puts 16 token reads in flight simultaneously
// while amortizing barriers to 1 barrier per 8 tokens.
inline size_t get_opt_tile_tokens(size_t k_head_dims,
                                  size_t v_rows,
                                  size_t sg_per_wg,
                                  const cldnn::device_info& info) {
    const size_t wg_v_rows = sg_per_wg * v_rows;
    const size_t bytes_per_token = (2 * k_head_dims + wg_v_rows + 2) * sizeof(float);
    const size_t slm_budget = std::min<size_t>(static_cast<size_t>(info.max_local_mem_size / 2), 24576);

    size_t tile_t = (k_head_dims <= 128) ? (2 * sg_per_wg) : sg_per_wg;
    while (tile_t > 1 && tile_t * bytes_per_token > slm_budget) {
        tile_t /= 2;
    }
    return tile_t;
}

}  // namespace ov::intel_gpu::ocl::paged_gated_delta_net_jit
