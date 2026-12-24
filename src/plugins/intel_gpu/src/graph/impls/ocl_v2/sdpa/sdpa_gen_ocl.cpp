// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifdef ENABLE_ONEDNN_FOR_GPU
// clang-format off
// Put this file at first to avoid incorrect header files includes order.
// For example, intel_gpu/runtime/utils.hpp will causes compiling error in hash<dnnl::impl::primitive_hashing::key_t>
#include "sdpa_gen_ocl.hpp"
#include "paged_attention_opt.hpp"

#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "ocl_v2/utils/jitter.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "paged_attention_inst.h"
#include "sdpa_base.hpp"
#include "sdpa_ocl_utils.hpp"
#include "../utils/kernel_generator.hpp"
// clang-format on
#    include <algorithm>
#    include <cmath>
#    include <iostream>
namespace ov::intel_gpu::ocl {
namespace {
using namespace sdpa_ocl_utils;

struct sdpa_ocl_config_t {
    int subgroup_size = 0;
    int kq_sg_tile_keys = 0;
    int kq_sg_tile_queries = 0;
    int kq_sg_per_wg_keys = 0;
    int kq_sg_per_wg_queries = 0;
    int sv_sg_tile_values = 0;
    int sv_sg_tile_scores = 0;
    int sv_sg_per_wg_values = 0;
    int sv_sg_per_wg_scores = 0;
    SDPAOclGrfMode grf_mode = SDPAOclGrfMode::grf_128;  // per-thread GRF intent: 128 / 256 / 512 (get_build_options(), tiling_fits_device())
    bool prefill_pipeline = false;     // PA PREFILL loop changes (add_prefill_pipeline_jit())
    bool v_prefetch = false;           // PA PREFILL V tile prefetch (add_tensor_block_io_jit())
    bool v_prefetch_l3 = false;        // PA PREFILL V tile L3 prefetch (add_tensor_block_io_jit())
    bool micro_math = true;            // PA PREFILL f16 MICRO_MATH softmax rounding (add_micro_math_jit())
    int wide_reads = 0;                // PA PREFILL wide K (1) / V (2) / Q_slm (4) reads (add_tensor_block_io_jit())
    bool mixed_prefetch_v = false;     // PA MIXED u4 V page prefetch (add_pa_page_read_jit())
    bool mixed_prefetch_k = false;     // PA MIXED u4 K page prefetch (add_pa_page_read_jit())
    bool hpg_pa_prefill = false;       // the xe_hpg PA PREFILL kernel, sdpa_ocl_hpg_pa_prefill.cl (hpg_pa_prefill_tiling())
    bool noncausal_kq_branch = false;  // plain non-causal PREFILL CAUSAL_TILE_SKIP (add_prefill_pipeline_jit())
    bool plain_decode = false;         // plain-SDPA decode tiling: the PREFILL loop flags above apply to that stage too
    bool causal_skip_off = false;      // plain d_max 512 PREFILL: no causal tile skip (add_prefill_pipeline_jit())
    bool v_i8_convert = false;         // per-channel i8 V widened by convert_half4 (V_I8_CONVERT, v_i8_dequant_ch())

    bool large_grf() const {
        return grf_mode != SDPAOclGrfMode::grf_128;
    }

    int sg_per_wg() const {
        return kq_sg_per_wg_keys * kq_sg_per_wg_queries;
    }

    int kq_wg_tile_keys() const {
        return kq_sg_tile_keys * kq_sg_per_wg_keys;
    }

    int kq_wg_tile_queries() const {
        return kq_sg_tile_queries * kq_sg_per_wg_queries;
    }
};

// The S*V split (value / score tiles and their subgroup counts) for an already fixed KQ tiling, covering
// vd_max value channels; false when none exists. The invariants are listed under "Tiling" in the docs.
// Preferring the widest value split reproduces the tuned tables below for every k_head_size == v_head_size.
bool solve_sv_split(sdpa_ocl_config_t& config, size_t vd_max) {
    constexpr int dpas_rows = 8;
    const int sg_per_wg = config.sg_per_wg();
    const int wg_queries = config.kq_wg_tile_queries();
    const int sg_size = config.subgroup_size;
    if (sg_per_wg <= 0 || wg_queries <= 0 || sg_size <= 0) {
        return false;
    }

    for (int per_wg_values = sg_per_wg; per_wg_values >= 1; per_wg_values--) {
        if (sg_per_wg % per_wg_values != 0) {
            continue;
        }
        const int per_wg_scores = sg_per_wg / per_wg_values;
        if (static_cast<int>(vd_max) % per_wg_values != 0 || wg_queries % per_wg_scores != 0) {
            continue;
        }
        const int tile_values = static_cast<int>(vd_max) / per_wg_values;
        const int tile_scores = wg_queries / per_wg_scores;
        if (tile_values % sg_size != 0 || tile_scores % dpas_rows != 0) {
            continue;
        }
        // alpha[] nesting: check it for every subgroup rather than just the tile sizes, since the two
        // stages map sg_ij to (key, query) and (score, value) differently.
        bool alpha_ok = true;
        for (int sg_ij = 0; sg_ij < sg_per_wg && alpha_ok; sg_ij++) {
            const int sg_j0_kq = (sg_ij / config.kq_sg_per_wg_keys) * config.kq_sg_tile_queries;
            const int sg_i0_sv = (sg_ij / per_wg_values) * tile_scores;
            const int rel_first = sg_i0_sv - sg_j0_kq;
            const int rel_last = rel_first + tile_scores - 1;
            alpha_ok = rel_first >= 0 && rel_last < config.kq_sg_tile_queries;
        }
        if (!alpha_ok) {
            continue;
        }
        config.sv_sg_tile_values = tile_values;
        config.sv_sg_tile_scores = tile_scores;
        config.sv_sg_per_wg_values = per_wg_values;
        config.sv_sg_per_wg_scores = per_wg_scores;
        return true;
    }
    return false;
}

// Whether the kernel takes token_type_ids: paged attention only, both multi-token stages (PREFILL is the
// past_len == 0 case). Shared by the jit and the arguments so the parameter and the argument always agree.
bool sdpa_ocl_has_token_type_ids(const kernel_impl_params& params) {
    if (!params.is_type<paged_attention>()) {
        return false;
    }
    return params.typed_desc<paged_attention>()->has_token_type_ids;
}

// Runtime element count of token_type_ids, 0 = do not read it. HAS_TOKEN_TYPE_IDS is fixed at compile time
// from a possibly dynamic shape while an empty [B_token | 0] tensor is legal, so the count gates the reads.
// A non-empty buffer shorter than B_token is a contract violation and is refused, as intel_cpu does.
int sdpa_ocl_token_type_ids_count(const kernel_impl_params& params) {
    // layout::count() throws on a dynamic layout; update_dispatch_data() runs with static ones.
    if (!params.is_type<paged_attention>() || params.is_dynamic() ||
        params.input_layouts.size() <= static_cast<size_t>(PagedAttentionInputIdx::TOKEN_TYPE_IDS)) {
        return 0;
    }

    const auto count = params.input_layouts[PagedAttentionInputIdx::TOKEN_TYPE_IDS].count();
    if (count == 0) {
        return 0;
    }

    const auto b_token = params.input_layouts[PagedAttentionInputIdx::QUERY].get_partial_shape()[0].get_length();
    OPENVINO_ASSERT(count >= static_cast<size_t>(b_token),
                    "[GPU] token_type_ids must be empty or hold one entry per query token, got ",
                    count,
                    " entries for ",
                    b_token,
                    " tokens");
    return static_cast<int>(count);
}

size_t get_subgroup_size(gpu_arch arch) {
    switch (arch) {
    case gpu_arch::gen9:
    case gpu_arch::gen11:
    case gpu_arch::xe_lp:
    case gpu_arch::xe_hp:
    case gpu_arch::xe_hpg:
        return 8;
    default:
        return 16;
    }
}

inline size_t get_d_max(size_t head_size) {
    for (size_t i = 32; i <= 1024; i *= 2) {
        if (head_size <= i) {
            return i;
        }
    }
    return head_size;
}

// Local memory the kernel declares (sdpa_ocl.cl: Q_slm, S_slm, S_sum_slm, S_max_slm; sdpa_ocl_hpg_pa_prefill.cl adds
// transpose_slm), same expressions. The Q depth tiles count DKS (d_max / DPAS_K), an upper bound of DKS_ACTIVE.
size_t slm_bytes(const sdpa_ocl_config_t& t, size_t d_max) {
    constexpr size_t q_dwords = 8;  // Q_DWORDS
    constexpr size_t dpas_k = 16;   // DPAS_K
    const auto sg = static_cast<size_t>(t.subgroup_size);
    const auto wg_queries = static_cast<size_t>(t.kq_wg_tile_queries());
    const auto q_blocks = wg_queries / sg;
    const size_t q_slm = (d_max / dpas_k) * q_blocks * q_dwords * sg;
    const size_t s_slm = static_cast<size_t>(t.kq_wg_tile_keys()) * wg_queries / 2;
    const size_t s_sum = wg_queries * static_cast<size_t>(t.kq_sg_per_wg_keys);
    const size_t s_max = wg_queries;
    const size_t transpose = t.hpg_pa_prefill ? static_cast<size_t>(t.sg_per_wg()) * sg * sg : 0;
    return (q_slm + s_slm + s_sum + s_max + transpose) * sizeof(uint32_t);
}

// Per-arch limits the tiling must respect: local memory 64 KiB on xe_hpg, 128 KiB on xe_hpc and Xe2+; work-items per
// group capped by the per-thread GRF mode (1024 at 128 GRF, 512 at 256 GRF, 256 at 512 GRF on arch >= xe3p).
size_t max_slm_bytes_for(gpu_arch arch) {
    return arch >= gpu_arch::xe_hpc ? 128 * 1024 : 64 * 1024;
}
size_t max_wg_size_for(gpu_arch arch, SDPAOclGrfMode grf_mode) {
    return sdpa_ocl_max_wg_size(arch, grf_mode);
}

// Whether the kernel's local memory, GRF mode and work-group fit the device. The one check both choose_config() (asserts)
// and supported() (returns false) go through, so an override cannot pass one and fail the other.
bool tiling_fits_device(gpu_arch arch, size_t d_max, const sdpa_ocl_config_t& t) {
    if (t.subgroup_size <= 0 || t.sg_per_wg() <= 0 || !sdpa_ocl_supports_grf_mode(arch, t.grf_mode)) {
        return false;
    }
    // 512 GRF leaves 2 threads per EU on the Xe3p iGPU (4 on the dGPU), so a workgroup takes at most 16 subgroups (8 EUs per
    // Xe-core) on every Xe3p part.
    if (t.grf_mode == SDPAOclGrfMode::grf_512 && t.sg_per_wg() > 16) {
        return false;
    }
    const auto wg_size = static_cast<size_t>(t.sg_per_wg()) * static_cast<size_t>(t.subgroup_size);
    return wg_size <= max_wg_size_for(arch, t.grf_mode) && slm_bytes(t, d_max) <= max_slm_bytes_for(arch);
}

// The table tiling per d_max for k_head_size == v_head_size: a 128-key KQ workgroup tile with 16 subgroups,
// varying only the S*V split (and the query tile for d_max <= 64). Every branch must satisfy solve_sv_split()'s
// invariants.
sdpa_ocl_config_t choose_config_kq_only(gpu_arch arch, size_t d_max) {
    // The table stops at 512. SDPAOpt::dpas_sdpa_op_supported() rejects larger heads; this guards against that
    // gate being relaxed without extending the table (the last branch would cover half the head).
    OPENVINO_ASSERT(d_max <= 512, "[GPU] sdpa_ocl: unsupported head size (d_max=", d_max, "); the tiling table covers d_max <= 512 only");

    sdpa_ocl_config_t config;
    config.subgroup_size = static_cast<int>(get_subgroup_size(arch));

    if (arch == gpu_arch::xe_hpg) {
        // xe_hpg (SG8, 256 GRF): 16 x 16 KQ subgroup tiles, 2 query subgroups and as many key subgroups as keep the S*V
        // accumulator at 64 GRF per thread; MICRO_MATH off (its second accumulator doubles that). The S*V split is derived
        // and stays zero when none exists, which solve_tiling() rejects ("xe_hpg bring-up (DG2, SG8)" in the docs).
        config.grf_mode = SDPAOclGrfMode::grf_256;
        config.kq_sg_tile_keys = 16;
        config.kq_sg_tile_queries = 16;
        if (d_max <= 128) {
            config.kq_sg_per_wg_keys = 4;
        } else if (d_max <= 256) {
            config.kq_sg_per_wg_keys = 8;
        } else {
            config.kq_sg_per_wg_keys = 16;
        }
        config.kq_sg_per_wg_queries = 2;
        config.micro_math = false;
        if (!solve_sv_split(config, d_max)) {
            // Leave the S*V split unset so solve_tiling() can try its fallback KQ layout.
            config.sv_sg_tile_values = 0;
            config.sv_sg_tile_scores = 0;
            config.sv_sg_per_wg_values = 0;
            config.sv_sg_per_wg_scores = 0;
        }
        return config;
    }

    config.kq_sg_tile_keys = 16;
    config.kq_sg_tile_queries = 16;
    config.kq_sg_per_wg_keys = 8;
    config.kq_sg_per_wg_queries = 2;
    config.sv_sg_tile_values = 16;
    config.sv_sg_tile_scores = 16;
    config.sv_sg_per_wg_values = 8;
    config.sv_sg_per_wg_scores = 2;

    if (d_max <= 32) {
        // A 32-wide head cannot be split 8 ways (tile_values >= 16), so the query tile doubles to 64.
        config.kq_sg_tile_queries = 32;
        config.sv_sg_tile_values = 16;
        config.sv_sg_tile_scores = 8;
        config.sv_sg_per_wg_values = 2;
        config.sv_sg_per_wg_scores = 8;
    } else if (d_max <= 64) {
        config.kq_sg_tile_queries = 32;
        config.kq_sg_per_wg_keys = 8;
        config.kq_sg_per_wg_queries = 2;
        config.sv_sg_tile_values = 16;
        config.sv_sg_tile_scores = 16;
        config.sv_sg_per_wg_values = 4;
        config.sv_sg_per_wg_scores = 4;
    } else if (d_max <= 128) {
        config.sv_sg_tile_values = 16;
        config.sv_sg_tile_scores = 16;
        config.sv_sg_per_wg_values = 8;
        config.sv_sg_per_wg_scores = 2;
    } else if (d_max <= 256) {
        config.sv_sg_tile_values = 32;
        config.sv_sg_tile_scores = 16;
        config.sv_sg_per_wg_values = 8;
        config.sv_sg_per_wg_scores = 2;
    } else {
        config.sv_sg_tile_values = 64;
        config.sv_sg_tile_scores = 16;
        config.sv_sg_per_wg_values = 8;
        config.sv_sg_per_wg_scores = 2;
    }

    return config;
}

// The solve_<tuned arch>_*_tiling() functions below are the tuned arches' settings. solve_tuned_tiling() picks the arch
// ("Tuning by arch" in the docs), so they do not check it. False: that arch has no setting for the request.

// Xe2 PA PREFILL at d_max 64 / 128 / 256 / 512: wider 256 GRF workgroups with the loop changes of
// add_prefill_pipeline_jit(). d_max 512 needs 32-key subgroup tiles: 16-key ones would take 1024 work-items, which a
// 256 GRF kernel cannot dispatch ("Paged-attention PREFILL tiling" in the docs).
bool solve_xe2_pa_prefill_tiling(gpu_arch arch, size_t d_max, size_t vd_max, sdpa_ocl_config_t& config) {
    sdpa_ocl_config_t wide;
    wide.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    wide.kq_sg_tile_keys = 16;
    switch (d_max) {
    case 64:
        wide.kq_sg_tile_queries = 64;
        wide.kq_sg_per_wg_keys = 8;
        wide.kq_sg_per_wg_queries = 2;
        break;
    case 128:
        wide.kq_sg_tile_queries = 64;
        wide.kq_sg_per_wg_keys = 16;
        wide.kq_sg_per_wg_queries = 2;
        break;
    case 256:
        wide.kq_sg_tile_queries = 32;
        wide.kq_sg_per_wg_keys = 8;
        wide.kq_sg_per_wg_queries = 4;
        break;
    case 512:
        wide.kq_sg_tile_keys = 32;
        wide.kq_sg_tile_queries = 16;
        wide.kq_sg_per_wg_keys = 8;
        wide.kq_sg_per_wg_queries = 4;
        break;
    default:
        return false;
    }
    wide.grf_mode = SDPAOclGrfMode::grf_256;
    wide.prefill_pipeline = true;
    // d_max 512 takes the L3-only V prefetch (one request per 256 B line) instead of the 64 B block prefetch.
    wide.v_prefetch = d_max <= 256;
    wide.v_prefetch_l3 = d_max == 512;
    // At d_max 512 MICRO_MATH's second S*V accumulator leaves no registers for loading V ahead of the DPAS.
    wide.micro_math = d_max != 512;
    // WIDE_READS mask; the result is unchanged (same data, same DPAS order). A sliding window turns d_max 64 off
    // (add_tensor_block_io_jit(); "Paged-attention PREFILL: wide reads (IGC 2.41)" in the docs).
    if (d_max == 512) {
        wide.wide_reads = 7;
    } else if (d_max == 64) {
        wide.wide_reads = 5;
    } else {
        wide.wide_reads = 1;
    }
    if (!solve_sv_split(wide, vd_max) || !tiling_fits_device(arch, d_max, wide)) {
        return false;
    }
    config = wide;
    return true;
}

// Xe2 PA MIXED at d_max 128 / 256 / 512: 16-key x 32-query subgroup tiles with 256 GRF, so each K / V cache tile a
// subgroup dequantizes serves 32 queries. 8 x 2 subgroups, or 16 x 1 at d_max 512 and at d_max 256 with few_heads
// ("Paged-attention MIXED tiling" in the docs).
bool solve_xe2_pa_mixed_tiling(gpu_arch arch, size_t d_max, size_t vd_max, bool few_heads, sdpa_ocl_config_t& config) {
    sdpa_ocl_config_t mixed;
    mixed.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    mixed.kq_sg_tile_keys = 16;
    mixed.kq_sg_tile_queries = 32;
    mixed.grf_mode = SDPAOclGrfMode::grf_256;
    bool found = true;
    if (d_max == 128 || (d_max == 256 && !few_heads)) {
        mixed.kq_sg_per_wg_keys = 8;
        mixed.kq_sg_per_wg_queries = 2;
    } else if (d_max == 256 || d_max == 512) {
        mixed.kq_sg_per_wg_keys = 16;
        mixed.kq_sg_per_wg_queries = 1;
    } else {
        found = false;
    }
    // The u4 page prefetches: V on every one of these tilings, K where two query subgroups read each K page (8 x 2).
    mixed.mixed_prefetch_v = true;
    mixed.mixed_prefetch_k = mixed.kq_sg_per_wg_queries > 1;
    if (!found || !solve_sv_split(mixed, vd_max) || !tiling_fits_device(arch, d_max, mixed)) {
        return false;
    }
    config = mixed;
    return true;
}

// The query / key counts the plain-SDPA PREFILL tiling policy may read. The dispatch re-derives the tiling
// from every runtime shape (get_dispatch_data_func()), so a stage compiled for dynamic shapes -- it has the
// SHAPE_INFO argument -- must get one tiling whatever the counts: shape_agnostic leaves them unread.
struct plain_prefill_shape {
    bool shape_agnostic = true;
    int64_t n_keys = 0;
    int64_t q_len = 0;
    bool f16_qkv = false;            // f16 Q, K and V (the tilings below take no bf16, no compressed KV)
    bool mask_input = false;         // an attention mask input (not a const scalar): the op's, so compile time and dispatch agree
    bool i8_per_channel_kv = false;  // f16 Q with a per-channel compressed i8 K / V (the plain decode and its own PREFILL tiling)
    bool u4_per_channel_kv = false;  // f16 Q with a per-channel compressed 4-bit K / V (PLAIN_KV_U4)
    bool v_transposed = false;       // V read as [value][key] (V_TRANSPOSED): the op's order, so compile time and dispatch agree
};

using tiling_stage = SDPAOclTilingStage;

// What a tiling is chosen for: exact head sizes and their d_max, device type, the stage, and what the stage's tilings read.
struct tiling_request {
    size_t k_head_size = 0;
    size_t v_head_size = 0;
    size_t d_max = 0;
    size_t vd_max = 0;
    device_type dev_type = device_type::integrated_gpu;
    tiling_stage stage = tiling_stage::base;
    bool few_heads = false;     // PA MIXED: a 256-token chunk fills one wave (make_problem())
    bool many_heads = false;    // PA MIXED: Xe3p's 128-query workgroups pay off (sdpa_ocl_pa_mixed_many_heads())
    plain_prefill_shape shape;  // plain SDPA
    std::optional<SDPAOclGrfMode> grf_override;
};

// Whether a plain-SDPA PREFILL stage takes the mirror tile: d_max 128, f16 Q / K / V, a static stage with at least one
// workgroup query tile and 2K keys. SDPA_OCL_PLAIN_MIRROR=0/1 forces either.
bool plain_mirror_requested(size_t d_max, size_t vd_max, const plain_prefill_shape& shape) {
    if (d_max != 128 || vd_max != 128 || !shape.f16_qkv) {
        return false;
    }
    const bool fixed_shape_mirror = !shape.shape_agnostic && shape.q_len >= 128 && shape.n_keys >= 2048;
    const int force = env_int("SDPA_OCL_PLAIN_MIRROR", -1);
    return force == 1 || (force < 0 && fixed_shape_mirror);
}

// Xe2 plain (non-PA) SDPA PREFILL where plain_mirror_requested(): the "mirror" workgroup of 256 keys x 128 queries
// (16 x 2 subgroups, 256 GRF) with the PA PREFILL loop changes; micro_math off (plain SDPA never emits MICRO_MATH). A
// shape-agnostic stage keeps the table tile ("Plain-SDPA PREFILL tiling (d_max 128)" in the docs).
bool solve_xe2_plain_mirror_tiling(gpu_arch arch, size_t d_max, size_t vd_max, const plain_prefill_shape& shape, sdpa_ocl_config_t& config) {
    if (!plain_mirror_requested(d_max, vd_max, shape)) {
        return false;
    }
    sdpa_ocl_config_t mirror;
    mirror.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    mirror.kq_sg_tile_keys = 16;
    mirror.kq_sg_tile_queries = 64;
    mirror.kq_sg_per_wg_keys = 16;
    mirror.kq_sg_per_wg_queries = 2;
    mirror.grf_mode = SDPAOclGrfMode::grf_256;
    mirror.prefill_pipeline = true;
    mirror.v_prefetch = true;
    mirror.v_prefetch_l3 = false;
    mirror.micro_math = false;
    mirror.wide_reads = 1;
    if (!solve_sv_split(mirror, vd_max) || !tiling_fits_device(arch, d_max, mirror)) {
        return false;
    }
    config = mirror;
    return true;
}

// Xe2 plain (non-PA) SDPA PREFILL at d_max 64 with f16 Q / K / V. Without an attention mask input:
// 32-key x 32-query subgroup tiles, 4 x 2 subgroups, 256 GRF, with the PA PREFILL loop changes and, on a non-causal
// stage, the KQ branch (add_prefill_pipeline_jit()); with one: the table tile with those loop changes. The choice reads
// the op's mask input, never a query or key count, so the compiled stage and its dispatch (shape-agnostic or not) agree
// ("Plain-SDPA PREFILL tiling (d_max 64)" in the docs). False (also with SDPA_OCL_PLAIN_D64=0): keep the bare table.
bool solve_xe2_plain_prefill_d64_tiling(gpu_arch arch, size_t d_max, size_t vd_max, const plain_prefill_shape& shape, sdpa_ocl_config_t& config) {
    if (d_max != 64 || vd_max != 64 || !shape.f16_qkv || env_int("SDPA_OCL_PLAIN_D64", 1) == 0) {
        return false;
    }
    sdpa_ocl_config_t t;
    if (shape.mask_input) {
        t = choose_config_kq_only(arch, d_max);
    } else {
        t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
        t.kq_sg_tile_keys = 32;
        t.kq_sg_tile_queries = 32;
        t.kq_sg_per_wg_keys = 4;
        t.kq_sg_per_wg_queries = 2;
        t.grf_mode = SDPAOclGrfMode::grf_256;
        t.noncausal_kq_branch = true;
    }
    t.prefill_pipeline = true;
    t.v_prefetch = true;
    t.v_prefetch_l3 = false;
    t.micro_math = false;  // plain SDPA never emits MICRO_MATH
    t.wide_reads = 1;      // the K pair
    if (!solve_sv_split(t, vd_max) || !tiling_fits_device(arch, d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

// Xe2 plain (non-PA) SDPA PREFILL at d_max 512 with f16 Q / K / V: 256 GRF with the PA PREFILL d_max 512
// loop changes (L3-only V prefetch, wide K / V / Q_slm reads), no causal tile skip. Without an attention mask input the
// table tile, with one the PA PREFILL d_max 512 workgroup. A transposed V without a mask input takes one row of 16
// subgroups (16-key x 32-query tiles, 256 keys x 32 queries) with the causal tile skip instead, so each V tile is read once
// per workgroup. The choice reads the op's mask input and V order only, so the
// compiled stage and its dispatch agree ("Plain-SDPA PREFILL tiling (d_max 512)" in the docs). False (also with
// SDPA_OCL_PLAIN_D512=0): keep the bare table.
bool solve_xe2_plain_prefill_d512_tiling(gpu_arch arch, size_t d_max, size_t vd_max, const plain_prefill_shape& shape, sdpa_ocl_config_t& config) {
    if (d_max != 512 || vd_max != 512 || !shape.f16_qkv || env_int("SDPA_OCL_PLAIN_D512", 1) == 0) {
        return false;
    }
    sdpa_ocl_config_t t;
    if (shape.mask_input) {
        t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
        t.kq_sg_tile_keys = 32;
        t.kq_sg_tile_queries = 16;
        t.kq_sg_per_wg_keys = 8;
        t.kq_sg_per_wg_queries = 4;
    } else if (shape.v_transposed) {
        t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
        t.kq_sg_tile_keys = 16;
        t.kq_sg_tile_queries = 32;
        t.kq_sg_per_wg_keys = 16;
        t.kq_sg_per_wg_queries = 1;
    } else {
        t = choose_config_kq_only(arch, d_max);
    }
    t.grf_mode = SDPAOclGrfMode::grf_256;
    t.prefill_pipeline = true;
    t.v_prefetch = false;
    t.v_prefetch_l3 = true;
    t.micro_math = false;  // plain SDPA never emits MICRO_MATH
    t.wide_reads = 7;
    t.causal_skip_off = shape.mask_input || !shape.v_transposed;
    if (!solve_sv_split(t, vd_max) || !tiling_fits_device(arch, d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

// Xe2 plain (non-PA) SDPA PREFILL at d_max 128 with f16 Q and the per-channel compressed i8 K / V of the GQA
// decomposition: 16-key x 32-query subgroup tiles, 4 x 1 subgroups (64 keys x 32 queries), 256 GRF, with the PA
// PREFILL loop changes (the 8-bit reads take neither PREFETCH_V nor WIDE_READS). Each subgroup widens its V tile once for
// 32 queries instead of the table tile's 16, by convert_half4 (v_i8_convert; slower on the decode tiling, which keeps the
// shift-based widening). The choice reads no query or key count, so the compiled stage and its
// dispatch (shape-agnostic or not) agree.
bool solve_xe2_plain_prefill_i8_tiling(gpu_arch arch, size_t d_max, size_t vd_max, const plain_prefill_shape& shape, sdpa_ocl_config_t& config) {
    if (d_max != 128 || vd_max != 128 || !shape.i8_per_channel_kv) {
        return false;
    }
    sdpa_ocl_config_t t;
    t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    t.kq_sg_tile_keys = 16;
    t.kq_sg_tile_queries = 32;
    t.kq_sg_per_wg_keys = 4;
    t.kq_sg_per_wg_queries = 1;
    t.grf_mode = SDPAOclGrfMode::grf_256;
    t.prefill_pipeline = true;
    t.noncausal_kq_branch = true;
    t.micro_math = false;  // plain SDPA never emits MICRO_MATH
    t.v_i8_convert = true;
    if (!solve_sv_split(t, vd_max) || !tiling_fits_device(arch, d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

// Xe2 plain (non-PA) SDPA at d_max 512 with f16 Q and the per-channel compressed i8 or 4-bit K / V of the
// GQA decomposition, where no other tiling took the stage (the i8 decode has its own): 256 GRF (the table tile spilled 7-11
// KB at 128 GRF), PREFILL with the PA PREFILL loop changes (the 8-bit / 4-bit reads take neither PREFETCH_V nor WIDE_READS).
// A PREFILL stage with a plain V or a 4-bit cache takes one row of 16 subgroups (16-key x 32-query tiles, 256 keys x 32
// queries), the i8 V widened by convert_half4 and prefetched into L3; a transposed i8 V and the 4-bit decode keep the table
// tile. Reads the op's V order, no query or key count.
bool solve_xe2_plain_per_channel_d512_tiling(gpu_arch arch,
                                             size_t d_max,
                                             size_t vd_max,
                                             bool prefill,
                                             const plain_prefill_shape& shape,
                                             sdpa_ocl_config_t& config) {
    if (d_max != 512 || vd_max != 512 || (!shape.i8_per_channel_kv && !shape.u4_per_channel_kv)) {
        return false;
    }
    sdpa_ocl_config_t t = choose_config_kq_only(arch, d_max);
    if (prefill && (!shape.v_transposed || shape.u4_per_channel_kv)) {
        t.kq_sg_tile_keys = 16;
        t.kq_sg_tile_queries = 32;
        t.kq_sg_per_wg_keys = 16;
        t.kq_sg_per_wg_queries = 1;
        t.v_i8_convert = shape.i8_per_channel_kv;
        t.v_prefetch_l3 = shape.i8_per_channel_kv;
        if (!solve_sv_split(t, vd_max)) {
            return false;
        }
    }
    t.grf_mode = SDPAOclGrfMode::grf_256;
    t.prefill_pipeline = prefill;
    t.micro_math = false;  // plain SDPA never emits MICRO_MATH
    if (!tiling_fits_device(arch, d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

// Xe2 plain (non-PA) SDPA decode (one query) with f16 Q / K / V, or f16 Q with the per-channel
// compressed i8 K / V of the GQA decomposition (types_ok): every subgroup takes keys, 32-key x 16-query subgroup tiles in
// one row of 16 subgroups (8 at d_max 64, whose S*V cannot split a 64-wide head over 16), 256 GRF, and the PREFILL loop
// changes except CAUSAL_TILE_SKIP (add_prefill_pipeline_jit()). The i8 cache keeps its 8-bit K / V reads, so no
// WIDE_READS, and its V prefetch is PREFETCH_V_I8. The tiling reads no query or key count, so a shape-agnostic
// stage gets the same one at compile time and dispatch ("Plain-SDPA decode tiling" in the docs).
bool solve_xe2_plain_decode_tiling(gpu_arch arch, size_t d_max, size_t vd_max, bool types_ok, sdpa_ocl_config_t& config) {
    if (!types_ok || env_int("SDPA_OCL_PLAIN_DECODE", 1) == 0) {
        return false;
    }
    sdpa_ocl_config_t dec;
    dec.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    dec.kq_sg_tile_keys = 32;
    dec.kq_sg_tile_queries = 16;
    dec.kq_sg_per_wg_queries = 1;
    switch (d_max) {
    case 64:
        dec.kq_sg_per_wg_keys = 8;
        break;
    case 128:
    case 256:
    case 512:
        dec.kq_sg_per_wg_keys = 16;
        break;
    default:
        return false;
    }
    dec.grf_mode = SDPAOclGrfMode::grf_256;
    dec.prefill_pipeline = true;
    dec.v_prefetch = true;
    dec.wide_reads = 1;
    dec.plain_decode = true;
    if (!solve_sv_split(dec, vd_max) || !tiling_fits_device(arch, d_max, dec)) {
        return false;
    }
    config = dec;
    return true;
}

// Xe3 plain (non-PA) SDPA at d_max 128, chosen by a PTL-H sweep: decode with
// 16-key (f16) or 32-key (per-channel i8) x 16-query subgroup tiles in one row of 8 subgroups, the same for both V layouts
// so a transposed V gives the plain layout's bits; f16 PREFILL with 16-key x 32-query tiles, 4 x 2 subgroups; 256 GRF and
// the PREFILL loop changes. Neither reads a query or key count. The i8 PREFILL is Xe2's.
bool solve_xe3_plain_d128_tiling(gpu_arch arch, size_t d_max, size_t vd_max, bool decode, const plain_prefill_shape& shape, sdpa_ocl_config_t& config) {
    if (d_max != 128 || vd_max != 128) {
        return false;
    }
    sdpa_ocl_config_t t;
    t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    if (decode) {
        if (!shape.f16_qkv && !shape.i8_per_channel_kv) {
            return false;
        }
        t.kq_sg_tile_keys = shape.f16_qkv ? 16 : 32;
        t.kq_sg_tile_queries = 16;
        t.kq_sg_per_wg_keys = 8;
        t.kq_sg_per_wg_queries = 1;
        t.plain_decode = true;
    } else {
        if (!shape.f16_qkv) {
            return false;
        }
        t.kq_sg_tile_keys = 16;
        t.kq_sg_tile_queries = 32;
        t.kq_sg_per_wg_keys = 4;
        t.kq_sg_per_wg_queries = 2;
        t.noncausal_kq_branch = true;
    }
    t.grf_mode = SDPAOclGrfMode::grf_256;
    t.prefill_pipeline = true;
    t.v_prefetch = true;
    t.wide_reads = 1;
    t.micro_math = false;  // plain SDPA never emits MICRO_MATH
    if (!solve_sv_split(t, vd_max) || !tiling_fits_device(arch, d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

// Xe2's settings, per stage. Within a stage, the first tiling that takes the request wins.
bool solve_xe2_tiling(gpu_arch arch, const tiling_request& r, sdpa_ocl_config_t& config) {
    const auto& shape = r.shape;
    switch (r.stage) {
    case tiling_stage::pa_prefill:
        return solve_xe2_pa_prefill_tiling(arch, r.d_max, r.vd_max, config);
    case tiling_stage::pa_mixed:
        return solve_xe2_pa_mixed_tiling(arch, r.d_max, r.vd_max, r.few_heads, config);
    case tiling_stage::plain_prefill:
        return solve_xe2_plain_mirror_tiling(arch, r.d_max, r.vd_max, shape, config) ||
               solve_xe2_plain_prefill_d64_tiling(arch, r.d_max, r.vd_max, shape, config) ||
               solve_xe2_plain_prefill_d512_tiling(arch, r.d_max, r.vd_max, shape, config) ||
               solve_xe2_plain_prefill_i8_tiling(arch, r.d_max, r.vd_max, shape, config) ||
               solve_xe2_plain_per_channel_d512_tiling(arch, r.d_max, r.vd_max, true, shape, config);
    case tiling_stage::plain_decode:
        return solve_xe2_plain_decode_tiling(arch, r.d_max, r.vd_max, shape.f16_qkv || shape.i8_per_channel_kv, config) ||
               solve_xe2_plain_per_channel_d512_tiling(arch, r.d_max, r.vd_max, false, shape, config);
    case tiling_stage::base:
        return false;
    }
    return false;
}

// Xe3's settings, per stage; the rest is Xe2's. A static plain PREFILL that the mirror tile takes keeps it.
bool solve_xe3_tiling(gpu_arch arch, const tiling_request& r, sdpa_ocl_config_t& config) {
    switch (r.stage) {
    case tiling_stage::plain_prefill:
        return !plain_mirror_requested(r.d_max, r.vd_max, r.shape) && solve_xe3_plain_d128_tiling(arch, r.d_max, r.vd_max, false, r.shape, config);
    case tiling_stage::plain_decode:
        return solve_xe3_plain_d128_tiling(arch, r.d_max, r.vd_max, true, r.shape, config);
    default:
        return false;
    }
}

// Generic Xe3p PA tilings. The exact discrete-GPU tilings in solve_xe3p_discrete_tiling() take precedence.
bool solve_xe3p_pa_prefill_tiling(gpu_arch arch, size_t d_max, size_t vd_max, sdpa_ocl_config_t& config) {
    if ((d_max != 128 && d_max != 256 && d_max != 512) || vd_max != d_max) {
        return false;
    }
    const bool d512 = d_max == 512;
    sdpa_ocl_config_t t;
    t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    t.kq_sg_tile_keys = 32;
    t.kq_sg_tile_queries = 32;
    t.kq_sg_per_wg_keys = 4;
    t.kq_sg_per_wg_queries = d512 ? 2 : 4;
    t.grf_mode = SDPAOclGrfMode::grf_512;
    t.prefill_pipeline = true;
    t.v_prefetch = !d512;
    t.micro_math = !d512;
    t.wide_reads = 1;
    if (!solve_sv_split(t, vd_max) || !tiling_fits_device(arch, d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

bool solve_xe3p_pa_mixed_tiling(gpu_arch arch, size_t d_max, size_t vd_max, bool few_heads, bool many_heads, sdpa_ocl_config_t& config) {
    if (vd_max != d_max) {
        return false;
    }
    sdpa_ocl_config_t t;
    t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    t.kq_sg_tile_keys = 16;
    if ((d_max == 64 || d_max == 128) && many_heads) {
        t.kq_sg_tile_queries = 64;
        t.kq_sg_per_wg_keys = 8;
        t.kq_sg_per_wg_queries = 2;
    } else if (d_max == 256 || d_max == 512) {
        t.kq_sg_tile_queries = few_heads ? 32 : 64;
        t.kq_sg_per_wg_keys = 16;
        t.kq_sg_per_wg_queries = 1;
    } else {
        return false;
    }
    t.grf_mode = SDPAOclGrfMode::grf_512;
    t.mixed_prefetch_v = true;
    t.mixed_prefetch_k = t.kq_sg_per_wg_queries > 1;
    if (!solve_sv_split(t, vd_max) || !tiling_fits_device(arch, d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

bool solve_xe3p_tiling(gpu_arch arch, const tiling_request& r, sdpa_ocl_config_t& config) {
    switch (r.stage) {
    case tiling_stage::pa_prefill:
        return solve_xe3p_pa_prefill_tiling(arch, r.d_max, r.vd_max, config);
    case tiling_stage::pa_mixed:
        return solve_xe3p_pa_mixed_tiling(arch, r.d_max, r.vd_max, r.few_heads, r.many_heads, config);
    default:
        return false;
    }
}

// Discrete Xe3p settings, per stage; unset requests fall through to the generic Xe3p, Xe3 and Xe2 tiers.
// PA PREFILL at exact K/V head size 64 (unless SDPA_OCL_XE3P_PA_D64=0) takes 32-key x 64-query subgroup tiles in 8 x 2
// subgroups (256 x 128 WG, 16 subgroups = 256 work-items) at 512 GRF with the stage's PA PREFILL loop and wide-read
// flags. The other head sizes take the generic Xe3p tilings, which are faster on the discrete device.
// PA MIXED at exact K/V head sizes 96 (unless SDPA_OCL_XE3P_MIXED_D96=0) and 128 (unless SDPA_OCL_XE3P_MIXED_D128=0)
// with d_max/vd_max 128 takes 16-key x 32-query subgroup tiles in 8 x 2 subgroups (128 x 64 WG, 16 subgroups = 256
// work-items) at 128 GRF with mixed_prefetch_v/k enabled and S*V solved at vd_max 128; exact K/V head size 256 (unless
// SDPA_OCL_XE3P_MIXED_D256=0) with d_max/vd_max 256 preserves the existing few_heads geometry (8 x 2 subgroups = 128 x 64
// WG with mixed_prefetch_k=true when !r.few_heads; 16 x 1 subgroups = 256 x 32 WG with mixed_prefetch_k=false when
// r.few_heads, both 16-key x 32-query subgroup tiles, mixed_prefetch_v=true and S*V solved at vd_max 256) at 128 GRF.
// Plain SDPA PREFILL takes its own tilings at exact head sizes 64, 96, unmasked 128 and 256.
bool solve_xe3p_discrete_tiling(gpu_arch arch, const tiling_request& r, sdpa_ocl_config_t& config) {
    if (r.dev_type != device_type::discrete_gpu || r.k_head_size != r.v_head_size) {
        return false;
    }
    sdpa_ocl_config_t t;
    t.subgroup_size = static_cast<int>(get_subgroup_size(arch));
    if (r.stage == tiling_stage::pa_mixed) {
        t.kq_sg_per_wg_keys = 8;
        t.kq_sg_per_wg_queries = 2;
        switch (r.k_head_size) {
        case 96:
            if (r.v_head_size != 96 || r.d_max != 128 || r.vd_max != 128 || env_int("SDPA_OCL_XE3P_MIXED_D96", 1) == 0) {
                return false;
            }
            break;
        case 128:
            if (r.v_head_size != 128 || r.d_max != 128 || r.vd_max != 128 || env_int("SDPA_OCL_XE3P_MIXED_D128", 1) == 0) {
                return false;
            }
            break;
        case 256:
            if (r.v_head_size != 256 || r.d_max != 256 || r.vd_max != 256 || env_int("SDPA_OCL_XE3P_MIXED_D256", 1) == 0) {
                return false;
            }
            if (r.few_heads) {
                t.kq_sg_per_wg_keys = 16;
                t.kq_sg_per_wg_queries = 1;
            }
            break;
        default:
            return false;
        }
        t.kq_sg_tile_keys = 16;
        t.kq_sg_tile_queries = 32;
        t.grf_mode = SDPAOclGrfMode::grf_128;
        t.prefill_pipeline = false;
        t.v_prefetch = false;
        t.v_prefetch_l3 = false;
        t.micro_math = true;
        t.wide_reads = 0;
        t.mixed_prefetch_v = true;
        t.mixed_prefetch_k = t.kq_sg_per_wg_queries > 1;
        if (!solve_sv_split(t, r.vd_max) || !tiling_fits_device(arch, r.d_max, t)) {
            return false;
        }
        config = t;
        return true;
    }
    if (r.stage == tiling_stage::plain_prefill) {
        if (!r.shape.f16_qkv || r.shape.i8_per_channel_kv || r.shape.u4_per_channel_kv) {
            return false;
        }
        switch (r.k_head_size) {
        case 64:
            if (r.d_max != 64 || r.vd_max != 64 || env_int("SDPA_OCL_XE3P_PLAIN_D64", 1) == 0) {
                return false;
            }
            t.kq_sg_tile_keys = 32;
            t.kq_sg_tile_queries = 64;
            t.kq_sg_per_wg_keys = 8;
            t.kq_sg_per_wg_queries = 2;
            t.grf_mode = SDPAOclGrfMode::grf_512;
            t.prefill_pipeline = true;
            t.v_prefetch = true;
            t.v_prefetch_l3 = false;
            t.micro_math = false;
            t.wide_reads = 1;
            t.mixed_prefetch_v = false;
            t.mixed_prefetch_k = false;
            t.noncausal_kq_branch = true;
            break;
        case 96:
            if (r.d_max != 128 || r.vd_max != 128 || env_int("SDPA_OCL_XE3P_PLAIN_D96", 1) == 0) {
                return false;
            }
            t.kq_sg_tile_keys = 32;
            t.kq_sg_tile_queries = 64;
            t.kq_sg_per_wg_keys = 8;
            t.kq_sg_per_wg_queries = 2;
            t.grf_mode = SDPAOclGrfMode::grf_512;
            t.prefill_pipeline = true;
            t.v_prefetch = true;
            t.v_prefetch_l3 = false;
            t.micro_math = false;
            t.wide_reads = 1;
            t.mixed_prefetch_v = false;
            t.mixed_prefetch_k = false;
            t.noncausal_kq_branch = true;
            break;
        case 128:
            if (r.d_max != 128 || r.vd_max != 128 || r.shape.mask_input || env_int("SDPA_OCL_XE3P_PLAIN_D128", 1) == 0) {
                return false;
            }
            t.kq_sg_tile_keys = 32;
            t.kq_sg_tile_queries = 64;
            t.kq_sg_per_wg_keys = 8;
            t.kq_sg_per_wg_queries = 2;
            t.grf_mode = SDPAOclGrfMode::grf_512;
            t.prefill_pipeline = true;
            t.v_prefetch = true;
            t.v_prefetch_l3 = false;
            t.micro_math = false;
            t.wide_reads = 1;
            t.mixed_prefetch_v = false;
            t.mixed_prefetch_k = false;
            t.noncausal_kq_branch = true;
            break;
        case 256:
            if (r.d_max != 256 || r.vd_max != 256 || env_int("SDPA_OCL_XE3P_PLAIN_D256", 1) == 0) {
                return false;
            }
            t.kq_sg_tile_keys = 32;
            t.kq_sg_tile_queries = 32;
            t.kq_sg_per_wg_keys = 8;
            t.kq_sg_per_wg_queries = 2;
            t.grf_mode = SDPAOclGrfMode::grf_512;
            t.prefill_pipeline = true;
            t.v_prefetch = true;
            t.v_prefetch_l3 = false;
            t.micro_math = false;
            t.wide_reads = 1;
            t.mixed_prefetch_v = false;
            t.mixed_prefetch_k = false;
            t.noncausal_kq_branch = true;
            break;
        default:
            return false;
        }
        if (!solve_sv_split(t, r.vd_max) || !tiling_fits_device(arch, r.d_max, t)) {
            return false;
        }
        config = t;
        return true;
    }
    if (r.stage != tiling_stage::pa_prefill) {
        return false;
    }
    switch (r.k_head_size) {
    case 64:
        if (r.d_max != 64 || r.vd_max != 64 || env_int("SDPA_OCL_XE3P_PA_D64", 1) == 0) {
            return false;
        }
        t.kq_sg_tile_keys = 32;
        t.kq_sg_tile_queries = 64;
        t.kq_sg_per_wg_keys = 8;
        t.kq_sg_per_wg_queries = 2;
        t.grf_mode = SDPAOclGrfMode::grf_512;
        t.prefill_pipeline = true;
        t.v_prefetch = true;
        t.v_prefetch_l3 = false;
        t.micro_math = true;
        t.wide_reads = 5;
        t.mixed_prefetch_v = false;
        t.mixed_prefetch_k = false;
        break;
    default:
        return false;
    }
    if (!solve_sv_split(t, r.vd_max) || !tiling_fits_device(arch, r.d_max, t)) {
        return false;
    }
    config = t;
    return true;
}

// The tuned arch's setting for the request, else the previous tuned arch's, down to Xe2 ("Tuning by arch" in the docs).
// Discrete Xe3p owns exact requests first; the generic Xe3p tier remains the next fallback.
bool solve_tuned_tiling(gpu_arch arch, const tiling_request& r, sdpa_ocl_config_t& config) {
    bool solved = false;
    switch (get_tuned_arch(arch, r.dev_type)) {
    case tuned_arch::xe3p_discrete:
        if (solve_xe3p_discrete_tiling(arch, r, config)) {
            solved = true;
            break;
        }
        [[fallthrough]];
    case tuned_arch::xe3p:
        if (solve_xe3p_tiling(arch, r, config)) {
            solved = true;
            break;
        }
        [[fallthrough]];
    case tuned_arch::xe3:
        if (solve_xe3_tiling(arch, r, config)) {
            solved = true;
            break;
        }
        [[fallthrough]];
    case tuned_arch::xe2:
        solved = solve_xe2_tiling(arch, r, config);
        break;
    case tuned_arch::none:
        return false;
    }
    if (!solved) {
        return false;
    }
    if (r.grf_override.has_value()) {
        config.grf_mode = *r.grf_override;
        return tiling_fits_device(arch, r.d_max, config);
    }
    return true;
}

// The tuned tiling for the request (solve_tuned_tiling()), else the table tiling for d_max with the S*V split re-derived
// for vd_max when they differ. Tier 2 (a 64 x 64 KQ workgroup tile) covers the pairs the tuned query tile cannot split,
// e.g. k >= 72 with v <= 32; it is unreachable for k_head_size == v_head_size, so the tuned tilings stay as they are.
// False: no tiling.
bool solve_tiling(gpu_arch arch, const tiling_request& r, sdpa_ocl_config_t& config) {
    const size_t d_max = r.d_max;
    const size_t vd_max = r.vd_max;
    if (solve_tuned_tiling(arch, r, config)) {
        return true;
    }
    config = choose_config_kq_only(arch, d_max);
    // A tuned table row has its S*V split filled in; the xe_hpg seed leaves it zero when it found none.
    const bool tuned_split = config.sv_sg_tile_values > 0;
    if (r.stage == tiling_stage::plain_prefill && r.shape.f16_qkv && d_max == 128 && get_tuned_arch(arch, r.dev_type) != tuned_arch::none &&
        env_int("SDPA_OCL_PLAIN_TABLE_FLAGS", 1) != 0) {
        // The table tile below the mirror threshold still takes the PA PREFILL loop changes; the jit gates keep
        // them off the decode / MIXED stages that share this row.
        config.prefill_pipeline = true;
        config.v_prefetch = true;
        config.wide_reads = 1;
        config.noncausal_kq_branch = true;
    }
    if (r.grf_override.has_value()) {
        config.grf_mode = *r.grf_override;
    }
    if (((vd_max == d_max && tuned_split) || solve_sv_split(config, vd_max)) && tiling_fits_device(arch, d_max, config)) {
        return true;
    }
    config.kq_sg_tile_keys = 16;
    config.kq_sg_tile_queries = 16;
    config.kq_sg_per_wg_keys = 4;
    config.kq_sg_per_wg_queries = 4;
    if (r.grf_override.has_value()) {
        config.grf_mode = *r.grf_override;
    }
    return solve_sv_split(config, vd_max) && tiling_fits_device(arch, d_max, config);
}

bool kq_override_requested() {
    return env_set("SDPA_OCL_KQ_TILE_KEYS") || env_set("SDPA_OCL_KQ_TILE_QUERIES") || env_set("SDPA_OCL_KQ_PER_WG_KEYS") ||
           env_set("SDPA_OCL_KQ_PER_WG_QUERIES");
}

void read_kq_override(sdpa_ocl_config_t& config) {
    // An override takes the 256 / 512 GRF compile and the PREFILL loop changes only from their own switches (xe_hpg
    // always runs at 256 GRF), and MICRO_MATH as the table tilings do.
    config.grf_mode = config.subgroup_size == 8 ? SDPAOclGrfMode::grf_256 : SDPAOclGrfMode::grf_128;
    config.prefill_pipeline = false;
    config.v_prefetch = false;
    config.v_prefetch_l3 = false;
    config.micro_math = true;
    config.wide_reads = 0;
    config.mixed_prefetch_v = false;
    config.mixed_prefetch_k = false;
    config.noncausal_kq_branch = false;
    config.plain_decode = false;
    config.causal_skip_off = false;
    config.v_i8_convert = false;
    config.kq_sg_tile_keys = env_int("SDPA_OCL_KQ_TILE_KEYS", config.kq_sg_tile_keys);
    config.kq_sg_tile_queries = env_int("SDPA_OCL_KQ_TILE_QUERIES", config.kq_sg_tile_queries);
    config.kq_sg_per_wg_keys = env_int("SDPA_OCL_KQ_PER_WG_KEYS", config.kq_sg_per_wg_keys);
    config.kq_sg_per_wg_queries = env_int("SDPA_OCL_KQ_PER_WG_QUERIES", config.kq_sg_per_wg_queries);
}

// Apply GRF environment overrides to the mode used for device-fit checks. A forced 512 mode is Xe3p-only.
void apply_grf_override(gpu_arch arch, sdpa_ocl_config_t& config) {
    if (env_set("SDPA_OCL_512GRF")) {
        if (env_int("SDPA_OCL_512GRF", 0) != 0) {
            config.grf_mode = arch >= gpu_arch::xe3p ? SDPAOclGrfMode::grf_512 : SDPAOclGrfMode::grf_256;
        } else if (config.grf_mode == SDPAOclGrfMode::grf_512) {
            config.grf_mode = SDPAOclGrfMode::grf_256;
        }
    }
    if (env_set("SDPA_OCL_256GRF")) {
        if (env_int("SDPA_OCL_256GRF", 0) != 0 && config.grf_mode != SDPAOclGrfMode::grf_512) {
            config.grf_mode = SDPAOclGrfMode::grf_256;
        } else if (env_int("SDPA_OCL_256GRF", 0) == 0 && config.grf_mode == SDPAOclGrfMode::grf_256) {
            config.grf_mode = SDPAOclGrfMode::grf_128;
        }
    }
}

// choose_config() without the asserts: the tiling for these head sizes with the overrides applied, and whether it exists
// and fits the device.
bool resolve_tiling(gpu_arch arch, device_type dev_type, size_t k_head_size, size_t v_head_size, sdpa_ocl_config_t& config) {
    const size_t d_max = get_d_max(k_head_size);
    const size_t vd_max = get_d_max(v_head_size);
    tiling_request r;
    r.k_head_size = k_head_size;
    r.v_head_size = v_head_size;
    r.d_max = d_max;
    r.vd_max = vd_max;
    r.dev_type = dev_type;
    if (d_max > 512 || vd_max > 512 || !solve_tiling(arch, r, config)) {
        return false;
    }
    if (kq_override_requested()) {
        read_kq_override(config);
        if (!solve_sv_split(config, vd_max)) {
            return false;
        }
    }
    apply_grf_override(arch, config);
    return tiling_fits_device(arch, d_max, config);
}

// d_max drives the KQ side (the Q/K contraction depth, hence DKS and the query tile), vd_max the S*V side.
sdpa_ocl_config_t choose_config(gpu_arch arch, const tiling_request& r) {
    const size_t d_max = r.d_max;
    const size_t vd_max = r.vd_max;
    OPENVINO_ASSERT(vd_max <= 512, "[GPU] sdpa_ocl: unsupported value head size (vd_max=", vd_max, "); the tiling table covers vd_max <= 512 only");

    sdpa_ocl_config_t config;
    const bool solved = solve_tiling(arch, r, config);
    OPENVINO_ASSERT(solved,
                    "[GPU] sdpa_ocl: no valid S*V split for d_max=",
                    d_max,
                    " vd_max=",
                    vd_max,
                    " (tier-1 kq_wg_tile_queries=",
                    choose_config_kq_only(arch, d_max).kq_wg_tile_queries(),
                    "); SDPAOclGenerator::supports_head_sizes() should have rejected this shape");

    // Tuning overrides of the KQ tiling. The S*V split is re-derived, because it must keep using exactly
    // the sg_per_wg subgroups the KQ side dispatches ("Tiling" in the docs).
    const bool kq_override = kq_override_requested();
    const bool trace_config = env_set("SDPA_OCL_TRACE_CONFIG");
    if (trace_config) {
        std::cerr << "[sdpa_ocl] choose_config d_max=" << d_max << " kq_override=" << kq_override << std::endl;
    }
    if (kq_override) {
        read_kq_override(config);

        const bool override_solved = solve_sv_split(config, vd_max);
        OPENVINO_ASSERT(override_solved,
                        "[GPU] sdpa_ocl: the SDPA_OCL_KQ_* override (tile_keys=",
                        config.kq_sg_tile_keys,
                        " tile_queries=",
                        config.kq_sg_tile_queries,
                        " per_wg_keys=",
                        config.kq_sg_per_wg_keys,
                        " per_wg_queries=",
                        config.kq_sg_per_wg_queries,
                        ") admits no valid S*V split for vd_max=",
                        vd_max);
        // Opt-in: this also runs on every dispatch.
        if (trace_config) {
            std::cout << "[new config] config.kq_sg_tile_keys=" << config.kq_sg_tile_keys << " config.kq_sg_tile_queries=" << config.kq_sg_tile_queries
                      << " config.kq_sg_per_wg_keys=" << config.kq_sg_per_wg_keys << " config.kq_sg_per_wg_queries=" << config.kq_sg_per_wg_queries
                      << " config.sv_sg_tile_values=" << config.sv_sg_tile_values << " config.sv_sg_tile_scores=" << config.sv_sg_tile_scores
                      << " config.sv_sg_per_wg_values=" << config.sv_sg_per_wg_values << " config.sv_sg_per_wg_scores=" << config.sv_sg_per_wg_scores
                      << std::endl;
        }
    }
    apply_grf_override(arch, config);
    OPENVINO_ASSERT(tiling_fits_device(arch, d_max, config),
                    "[GPU] sdpa_ocl: the SDPA_OCL_KQ_* / SDPA_OCL_512GRF overrides need ",
                    slm_bytes(config, d_max),
                    " B of local memory and ",
                    config.sg_per_wg(),
                    " subgroups of ",
                    config.subgroup_size,
                    " work-items per group (grf mode ",
                    static_cast<int>(config.grf_mode),
                    "), over the device limits");

    return config;
}

JitConstants unit_parameters(const std::string& prefix) {
    JitConstants definitions({});
    for (size_t i = 0; i < 4; i++) {
        definitions.make(prefix + "_B" + std::to_string(i), 1);
        definitions.make(prefix + "_SB" + std::to_string(i), 1);
    }

    return definitions;
}

// target_S0..3 = the source's pitches in `order`; target_D0..3 (the sizes) only for with_sizes, since the
// attention mask is the only tensor whose dims the kernel reads (MSK_D*).
JitConstants convert_strides(std::string target_prefix, std::string source_prefix, const std::vector<int64_t> order, bool with_sizes = false) {
    JitConstants definitions({});

    std::vector<std::string> target_stride_definitions = {
        target_prefix + "_S0",
        target_prefix + "_S1",
        target_prefix + "_S2",
        target_prefix + "_S3",
    };

    std::vector<std::string> source_stride_definitions = {
        source_prefix + "_BATCH_PITCH",
        source_prefix + "_FEATURE_PITCH",
        source_prefix + "_Y_PITCH",
        source_prefix + "_X_PITCH",
    };

    std::vector<std::string> target_size_definitions = {
        target_prefix + "_D0",
        target_prefix + "_D1",
        target_prefix + "_D2",
        target_prefix + "_D3",
    };

    std::vector<std::string> source_size_definitions = {
        source_prefix + "_BATCH_NUM",
        source_prefix + "_FEATURE_NUM",
        source_prefix + "_SIZE_Y",
        source_prefix + "_SIZE_X",
    };

    for (size_t i = 0; i < target_stride_definitions.size(); i++) {
        definitions.make(target_stride_definitions[i], source_stride_definitions[order[i]]);
        if (with_sizes) {
            definitions.make(target_size_definitions[i], source_size_definitions[order[i]]);
        }
    }

    return definitions;
}

// Plain SDPA on a per-channel compressed 4-bit cache (the GQA decomposition's): two channels per byte, low nibble =
// even channel, so the K/V layouts hold head_size / 2 bytes and the kernel unpacks the nibbles (PLAIN_KV_U4).
inline bool plain_kv_u4(const kernel_impl_params& params) {
    return SDPABase::has_per_channel_compressed_kv(params) && SDPABase::is_int4_kv_cache(params);
}

// Head counts, head sizes and sequence lengths of Q (0), K (1) and V (2): from the descriptor for paged
// attention, from the (transposed) layouts for plain SDPA.
inline size_t qkv_heads_num(const kernel_impl_params& params, size_t qkv_idx) {
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        switch (qkv_idx) {
        case 0:
            return desc->heads_num;
        case 1:
            return desc->kv_heads_num;
        case 2:
            return desc->kv_heads_num;
        default:
            OPENVINO_THROW("Invalid qkv index for paged attention");
        }
    } else {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        switch (qkv_idx) {
        case 0: {
            const auto num_heads = get_num_heads(params.input_layouts[0], extend_order_in_num_heads_dim(desc->input_q_transpose_order));
            return ensure_positive_dim(num_heads, "number of heads for Q");
        }
        case 1: {
            const auto num_heads = get_num_heads(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
            return ensure_positive_dim(num_heads, "number of heads for K");
        }
        case 2: {
            const auto num_heads = get_num_heads(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
            return ensure_positive_dim(num_heads, "number of heads for V");
        }
        default:
            OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
        }
    }
    OPENVINO_THROW("[GPU] Invalid qkv index in qkv_heads_num");
}

inline size_t qkv_head_size(const kernel_impl_params& params, size_t qkv_idx) {
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        switch (qkv_idx) {
        case 0:
            return desc->k_head_size;
        case 1:
            return desc->k_head_size;
        case 2:
            return desc->v_head_size;
        default:
            OPENVINO_THROW("Invalid qkv index for paged attention");
        }
    } else {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        switch (qkv_idx) {
        case 0: {
            const auto head_size = get_head_size(params.input_layouts[0], extend_order_in_num_heads_dim(desc->input_q_transpose_order));
            return ensure_positive_dim(head_size, "head size for Q");
        }
        case 1: {
            const auto head_size = get_head_size(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
            return ensure_positive_dim(head_size, "head size for K") * (plain_kv_u4(params) ? 2 : 1);
        }
        case 2: {
            const auto head_size = get_head_size(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
            return ensure_positive_dim(head_size, "head size for V") * (plain_kv_u4(params) ? 2 : 1);
        }
        default:
            OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
        }
    }
    OPENVINO_THROW("[GPU] Invalid qkv index in qkv_head_size");
}

// For paged attention: the sum of the subsequence lengths, each aligned to the block.
inline ov::Dimension aligned_seq_length(const kernel_impl_params& params, int32_t qkv_idx, int64_t target_seq_len_block_size = 16) {
    if (qkv_idx < 0 || qkv_idx > 2) {
        OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
    }
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        const auto& input_mem = params.memory_deps;
        const auto subsequence_begins_mem = input_mem.at(paged_attention::PagedAttentionInputIdx::SUBSEQUENCE_BEGINS);
        mem_lock<int32_t, mem_lock_type::read> subsequence_begins_mem_lock(subsequence_begins_mem, *params.strm);
        auto aligned_seq_len = 0;
        for (size_t i = 0; i < subsequence_begins_mem_lock.size() - 1; i++) {
            auto prompt_length = subsequence_begins_mem_lock[i + 1] - subsequence_begins_mem_lock[i];
            aligned_seq_len += align_to(prompt_length, target_seq_len_block_size);
        }
        return aligned_seq_len;
    }

    // The layouts here are the canonical 4D ones (SDPACanonicalParams); a rank-3 op's orders are extended to match.
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    switch (qkv_idx) {
    case 0:
        return get_seq_length(params.input_layouts[0], extend_order_in_num_heads_dim(desc->input_q_transpose_order));
    case 1:
        return get_seq_length(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
    case 2:
        return get_seq_length(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
    default:
        OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
    }
    return ov::Dimension();
}

// For paged attention only the fields this generator reads. is_kv_compressed describes the plain-SDPA
// scale / zero-point inputs and stays false: a compressed PA cache is described by the IS_PA_* jit.
sdpa_configuration make_sdpa_configuration(const kernel_impl_params& params) {
    sdpa_configuration config;
    if (params.is_type<scaled_dot_product_attention>()) {
        const auto& desc = params.typed_desc<scaled_dot_product_attention>();
        auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
        auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
        auto extended_input_v_transpose_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);

        config = SDPABase::get_sdpa_configuration(params, extended_input_q_transpose_order, extended_input_k_transpose_order, extended_input_v_transpose_order);
        return config;
    }
    const auto desc = params.typed_desc<paged_attention>();
    config.heads_num = desc->heads_num;
    config.kv_heads_num = desc->kv_heads_num;
    config.is_causal = true;
    config.is_paged_attention = true;
    config.paged_attention_block_size = static_cast<int64_t>(paged_attention::block_size);
    config.paged_attention_sliding_window = desc->sliding_window;
    config.has_const_scale_val = desc->scale_val.has_value();
    if (config.has_const_scale_val) {
        config.scale_val = desc->scale_val.value();
    }
    config.is_kv_compressed = false;
    config.use_asymmetric_quantization = false;

    const auto has_alibi = params.get_input_layout(PagedAttentionInputIdx::ALIBI).count() > 0;
    config.input_num = 7 + (config.has_const_scale_val ? 0 : 1) + (has_alibi ? 1 : 0);
    return config;
}

// Head sizes and tiling. The jit, the dispatch and get_query_block_size() derive them the same way, because
// the paged-attention query-block stride must be the jitted workgroup query tile.
struct sdpa_ocl_problem {
    size_t k_head_size = 0;
    size_t v_head_size = 0;
    size_t d_max = 0;   // k_head_size rounded up to a power of two
    size_t vd_max = 0;  // v_head_size rounded up to a power of two
    sdpa_ocl_config_t tiling;
};

// How the stage reads a paged-attention KV cache; all false for plain SDPA and for PA PREFILL, whose K is
// the f16 input. MIXED reads the token-major K page (paged_attention.hpp). `compressed` is keyed on the data type so
// that MIXED always compiles: on a kind without a dequant (dequant_ok false) it compiles. No such kind reaches MIXED:
// the config maps i4 to u4, and PagedAttentionOptImpl::choose_sdpa_ocl() refuses a 4-bit BY_TOKEN K.
struct pa_cache_desc {
    bool compressed = false;        // IS_PA_KV_COMPRESSED: an i8/u8 cache (u4 is stored as u8)
    bool key_by_channel = false;    // the descriptor's K quantization
    bool u4_by_channel_tm = false;  // IS_PA_K_U4
    bool by_channel_tm = false;     // IS_PA_K_BY_CHANNEL: i8 or u4 BY_CHANNEL, relayed token-major
    bool dequant_ok = false;        // i8 BY_TOKEN or token-major BY_CHANNEL
    size_t k_row_elems = 0;         // page data-row pitch in cache elements (u4: bytes)
    size_t v_row_elems = 0;
};

pa_cache_desc classify_pa_cache(const kernel_impl_params& params,
                                bool is_prefill,
                                const layout& k,
                                const ov::element::Type& precision,
                                const sdpa_ocl_problem& p);

// A token matrix the xe_hpg PA PREFILL kernel may read with dword loads: every head and token starts at a multiple of
// 4 B. A static padding is checked, a dynamic one taken on trust as in block2d_layout_fixup_ok(). The kernel rechecks Q
// at runtime (q_dword_ok), but a dynamic K / V / Kc / Vc padding 2 B off reads wrong values (feature_pad_residual).
bool dword_token_matrix_ok(const layout& l) {
    if (layout_unpadded(l) || (is_token_matrix(l) && l.data_padding.is_dynamic())) {
        return true;
    }
    int64_t first_head = 0;
    int64_t token_stride = 0;
    return token_matrix_bytes(l, first_head, token_stride) && first_head % 4 == 0 && token_stride % 4 == 0;
}

// The plain SDPA heads (k == v) the xe_hpg PREFILL kernel takes: 512, and every multiple of 8 from 32 to 256 (one that
// is not a multiple of 16 ends in a depth tile of 8, HPG_TAIL); heads 264-504 are untested. PA keeps the heads of
// hpg_pa_prefill_ok(): at the others an IGC codegen hazard corrupts PA PREFILL / MIXED ("xe_hpg follow-ups" in the docs).
bool hpg_plain_head_ok(size_t head_size) {
    return head_size == 512 || (head_size >= 32 && head_size <= 256 && head_size % 8 == 0);
}

// The xe_hpg PA PREFILL kernel (sdpa_ocl_hpg_pa_prefill.cl) at f16 heads 64 / 96 / 128 / 256 / 512 (k == v), without
// alibi or a runtime scale, on dword_token_matrix_ok() rows. PREFILL with or without a sliding window, a sink and
// token_type_ids; MIXED without token_type_ids or qq_bias, on f16 caches (every key from the token-major pages) or on the
// compressed ones classify_pa_cache().dequant_ok accepts, with the new tokens from the f16 K / V inputs (PA_CUR_KV_F16,
// dword loads, no fallback). Head 512's S*V loop is near the IGC codegen hazard of "xe_hpg follow-ups" in the docs.
// SDPA_OCL_HPG_PA_PREFILL=0, SDPA_OCL_HPG_PA_MIXED=0 or a SDPA_OCL_KQ_* override take the generic kernel.
bool hpg_pa_prefill_ok(const kernel_impl_params& params, bool is_prefill, size_t k_head_size, size_t v_head_size) {
    const bool head_ok =
        k_head_size == v_head_size && (k_head_size == 64 || k_head_size == 96 || k_head_size == 128 || k_head_size == 256 || k_head_size == 512);
    if (params.get_device_info().arch != gpu_arch::xe_hpg || !params.is_type<paged_attention>() || !head_ok) {
        return false;
    }
    if (env_int("SDPA_OCL_HPG_PA_PREFILL", 1) == 0 || kq_override_requested()) {
        return false;
    }
    const auto desc = params.typed_desc<paged_attention>();
    if (desc->has_alibi || !desc->scale_val.has_value()) {
        return false;
    }
    if (!is_prefill) {
        if (env_int("SDPA_OCL_HPG_PA_MIXED", 1) == 0 || desc->has_token_type_ids || desc->has_qq_bias) {
            return false;
        }
        const auto& kc = params.input_layouts[PagedAttentionInputIdx::KEY_CACHE];
        const auto& vc = params.input_layouts[PagedAttentionInputIdx::VALUE_CACHE];
        const auto& q = params.input_layouts[PagedAttentionInputIdx::QUERY];
        if (q.data_type != data_types::f16 || !dword_token_matrix_ok(q) || params.output_layouts[0].data_type != data_types::f16) {
            return false;
        }
        if (kc.data_type == data_types::f16 && vc.data_type == data_types::f16) {
            return true;
        }
        sdpa_ocl_problem p;
        p.k_head_size = k_head_size;
        p.v_head_size = v_head_size;
        p.tiling.subgroup_size = static_cast<int>(get_subgroup_size(gpu_arch::xe_hpg));
        const auto c = classify_pa_cache(params, false, kc, pa_kv_cache_precision(params), p);
        const auto dword_rows = [](const layout& l) {
            return l.data_type == data_types::f16 && dword_token_matrix_ok(l);
        };
        return c.compressed && c.dequant_ok && dword_rows(params.input_layouts[PagedAttentionInputIdx::KEY]) &&
               dword_rows(params.input_layouts[PagedAttentionInputIdx::VALUE]) && env_int("SDPA_OCL_PA_CUR_F16", 1) != 0;
    }
    for (const size_t idx : {PagedAttentionInputIdx::QUERY, PagedAttentionInputIdx::KEY, PagedAttentionInputIdx::VALUE}) {
        const auto& l = params.input_layouts[idx];
        if (l.data_type != data_types::f16 || !dword_token_matrix_ok(l)) {
            return false;
        }
    }
    return params.output_layouts[0].data_type == data_types::f16;
}

const layout* runtime_scale_layout(const kernel_impl_params& params);  // with the scale jit below
bool per_channel_kv_supported(const kernel_impl_params& params);       // with supported() below

// The same kernel serves plain SDPA PREFILL (q > 1) at the hpg_plain_head_ok() heads, causal (either alignment) only
// without a tensor mask, and without a runtime scalar mask, a runtime scale, a sink, a sliding window or a compressed KV
// cache but the per-channel one (HPG_PC), when Q, K, V and the output are rank-4 tensors (f16; K / V of that cache i8,
// or 4-bit in i8 / u8 bytes) whose head dimension is innermost and unpadded (every row starts at a multiple of the head
// size), or V transposed (value order {..,3,2}, transposed_v_reader_ok(): read by value rows, whose start the kernel
// checks). A tensor mask must be f16, bfyx and unpadded (8 keys of a row per load, no
// padding offset). A finite static scalar mask is left out: it adds the same value to every score of a row, which the
// softmax cancels. An indirect op is admitted: SDPAOptImpl::execute() dispatches the sdpa_ocl PREFILL only when no beam
// reorder is needed (need_indirect_load()), so no sdpa_ocl kernel reads the beam table. SDPA_OCL_HPG_PLAIN_PREFILL=0
// turns it off.
bool hpg_plain_prefill_ok(const kernel_impl_params& params, size_t k_head_size, size_t v_head_size) {
    const bool head_ok = k_head_size == v_head_size && hpg_plain_head_ok(k_head_size);
    if (params.get_device_info().arch != gpu_arch::xe_hpg || !params.is_type<scaled_dot_product_attention>() || !head_ok) {
        return false;
    }
    if (env_int("SDPA_OCL_HPG_PLAIN_PREFILL", 1) == 0 || kq_override_requested()) {
        return false;
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    // Causal with a tensor mask is not taken: the kernel's mask row is the query's key position, which the lower-right
    // alignment shifts. A const scalar mask under is_causal (the placeholder before an explicit scale) is dropped by
    // add_mask_jit(). Nor a sliding window: the plain window with that shift is not covered by the xe_hpg tests.
    // A compressed K / V only per channel (HPG_PC, per_channel_kv_supported()): i8 or 4-bit, transposed V included.
    const bool causal_with_mask = desc->is_causal && sdpa_has_runtime_attn_mask_input(params);
    const bool pc = desc->is_kv_compressed && SDPABase::has_per_channel_compressed_kv(params) && per_channel_kv_supported(params);
    if (causal_with_mask || (desc->attn_mask_val.has_value() && !std::isfinite(*desc->attn_mask_val)) || has_scalar_runtime_attn_mask_input(params) ||
        runtime_scale_layout(params) != nullptr || desc->has_sink_input || (desc->is_kv_compressed && !pc) || desc->sliding_window != 0) {
        return false;
    }
    if (sdpa_has_runtime_attn_mask_input(params)) {
        const auto& mask = params.input_layouts[ScaledDotProductAttentionInputIdx::ATTN_MASK];
        if (mask.data_type != data_types::f16 || mask.format != format::bfyx || mask.data_padding || mask.data_padding.is_dynamic()) {
            return false;
        }
    }
    const auto head_innermost = [](const std::vector<int64_t>& order) {
        return order.empty() || extend_order_in_num_heads_dim(order)[3] == 3;
    };
    const bool v_t = SDPABase::transposed_v_reader_ok(params);
    if (!head_innermost(desc->input_q_transpose_order) || !head_innermost(desc->input_k_transpose_order) ||
        (!head_innermost(desc->input_v_transpose_order) && !v_t) || !head_innermost(desc->output_transpose_order)) {
        return false;
    }
    // A transposed V's innermost axis is the keys': padding there (a cache's capacity) only moves the value row pitch.
    // The per-channel K / V rows (their storage type: i8, or i8 / u8 bytes of 4-bit) are read by dwords: head % 4, 4-bit % 8.
    const auto rows_ok = [](const layout& l, bool keys_innermost, data_types dt) {
        return l.data_type == dt && l.get_partial_shape().size() == 4 && format::is_simple_data_format(l.format) &&
               (keys_innermost || axis_unpadded(l, ChannelName::X));
    };
    const auto k_dt = pc ? params.input_layouts[1].data_type : data_types::f16;
    const auto v_dt = pc ? params.input_layouts[2].data_type : data_types::f16;
    if (pc && k_head_size % (plain_kv_u4(params) ? 8 : 4) != 0) {
        return false;
    }
    return rows_ok(params.input_layouts[0], false, data_types::f16) && rows_ok(params.input_layouts[1], false, k_dt) &&
           rows_ok(params.input_layouts[2], v_t, v_dt) && rows_ok(params.output_layouts[0], false, data_types::f16);
}

// Its tiling, by rule from the head: a key subgroup per 16 value columns (the head rounded up to 16), 32-key x 16-query
// subgroup tiles up to head 128 and 16 x 16 above, two query subgroups except at head 512. A compressed MIXED (comp_mixed)
// at heads 64 / 96 / 128 / 256 takes 16 x 32 subgroup tiles in one query subgroup (8 key subgroups at head 64), so each
// K / V element is dequantized once; SDPA_OCL_HPG_PA_COMP_Q32=0 keeps the 32 x 16 tiles. Each S*V subgroup holds the
// queries of its KQ subgroup and head / kq_sg_per_wg_keys value columns ("xe_hpg PA PREFILL kernel" in the docs).
// SDPA_OCL_HPG_PA_TILE_KEYS / _TILE_QUERIES / _PER_WG_KEYS / _PER_WG_QUERIES replace a value; a tiling the kernel is not
// written for throws, and an override is not checked for workgroups that hang the GPU (10 x 4 at head 160 did).
sdpa_ocl_config_t hpg_pa_prefill_tiling(size_t head_size, bool comp_mixed) {
    sdpa_ocl_config_t t;
    t.subgroup_size = static_cast<int>(get_subgroup_size(gpu_arch::xe_hpg));
    const bool q32 = comp_mixed && (head_size == 64 || head_size == 96 || head_size == 128 || head_size == 256) && env_int("SDPA_OCL_HPG_PA_COMP_Q32", 1) != 0;
    t.kq_sg_tile_keys = (head_size <= 128 && !q32) ? 32 : 16;
    t.kq_sg_tile_queries = q32 ? 32 : 16;
    // A key subgroup per 16 value columns (the head rounded up to 16), 8 value columns in the compressed MIXED at head 64.
    t.kq_sg_per_wg_keys = (q32 && head_size == 64) ? 8 : static_cast<int>((head_size + 15) / 16);
    t.kq_sg_per_wg_queries = (head_size == 512 || q32) ? 1 : 2;
    t.kq_sg_tile_keys = env_int("SDPA_OCL_HPG_PA_TILE_KEYS", t.kq_sg_tile_keys);
    t.kq_sg_tile_queries = env_int("SDPA_OCL_HPG_PA_TILE_QUERIES", t.kq_sg_tile_queries);
    t.kq_sg_per_wg_keys = env_int("SDPA_OCL_HPG_PA_PER_WG_KEYS", t.kq_sg_per_wg_keys);
    t.kq_sg_per_wg_queries = env_int("SDPA_OCL_HPG_PA_PER_WG_QUERIES", t.kq_sg_per_wg_queries);
    t.grf_mode = SDPAOclGrfMode::grf_256;
    t.micro_math = false;  // the kernel has one softmax rounding, sdpa_ocl's default
    t.hpg_pa_prefill = true;
    // The value columns round up to 16 (head 72: 80), a whole S*V subgroup width.
    const bool split = (t.kq_sg_tile_keys == 16 || t.kq_sg_tile_keys == 32) && solve_sv_split(t, (head_size + 15) / 16 * 16);
    OPENVINO_ASSERT(split && (t.kq_sg_tile_queries == 16 || t.kq_sg_tile_queries == 32) && t.sv_sg_tile_scores == t.kq_sg_tile_queries &&
                        t.sv_sg_per_wg_values == t.kq_sg_per_wg_keys && (t.sv_sg_tile_values == 8 || t.sv_sg_tile_values == 16 || t.sv_sg_tile_values == 32) &&
                        tiling_fits_device(gpu_arch::xe_hpg, head_size, t),
                    "[GPU] sdpa_ocl: the xe_hpg PA PREFILL tiling (",
                    t.kq_sg_tile_keys,
                    " x ",
                    t.kq_sg_tile_queries,
                    ", ",
                    t.kq_sg_per_wg_keys,
                    " x ",
                    t.kq_sg_per_wg_queries,
                    ") at head ",
                    head_size,
                    " does not derive the S*V split its kernel is written for");
    return t;
}

// is_prefill: the generator's stage (true for PA PREFILL and plain-SDPA multi-token). shape_agnostic: the stage
// was (compile time: is being) built for dynamic shapes, i.e. has the SHAPE_INFO argument; the dispatch passes
// what the compiled stage was, not what its runtime params are, so both see the same tiling.
sdpa_ocl_problem make_problem(const kernel_impl_params& params, bool is_prefill, bool shape_agnostic) {
    sdpa_ocl_problem p;
    p.k_head_size = qkv_head_size(params, 1);
    p.v_head_size = qkv_head_size(params, 2);
    p.d_max = get_d_max(p.k_head_size);
    p.vd_max = get_d_max(p.v_head_size);
    const bool is_pa = params.is_type<paged_attention>();
    const auto& info = params.get_device_info();
    const bool few_heads = is_pa && !is_prefill && sdpa_ocl_pa_mixed_few_heads(qkv_heads_num(params, 0), info.execution_units_count);
    const bool many_heads = is_pa && !is_prefill && sdpa_ocl_pa_mixed_many_heads(qkv_heads_num(params, 0), info.execution_units_count);
    // Plain-SDPA prefill: a static stage's query / key counts steer the mirror-vs-table tiling policy.
    const bool plain_prefill = !is_pa && is_prefill;

    plain_prefill_shape plain_shape;
    plain_shape.shape_agnostic = shape_agnostic;
    plain_shape.f16_qkv = params.input_layouts[0].data_type == data_types::f16 && params.input_layouts[1].data_type == data_types::f16 &&
                          params.input_layouts[2].data_type == data_types::f16;
    plain_shape.i8_per_channel_kv = !is_pa && params.typed_desc<scaled_dot_product_attention>()->is_kv_compressed &&
                                    SDPABase::has_per_channel_compressed_kv(params) && !plain_kv_u4(params) &&
                                    params.input_layouts[0].data_type == data_types::f16 && params.input_layouts[1].data_type == data_types::i8 &&
                                    params.input_layouts[2].data_type == data_types::i8;
    plain_shape.u4_per_channel_kv = !is_pa && params.typed_desc<scaled_dot_product_attention>()->is_kv_compressed && plain_kv_u4(params) &&
                                    params.input_layouts[0].data_type == data_types::f16;
    plain_shape.v_transposed = SDPABase::has_transposed_v(params);
    if (plain_prefill) {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        plain_shape.mask_input = desc->has_attn_mask_input && !desc->attn_mask_val.has_value();
    }
    if (plain_prefill && !shape_agnostic) {
        plain_shape.n_keys = aligned_seq_length(params, 1).get_length();
        plain_shape.q_len = aligned_seq_length(params, 0).get_length();
    }
    const bool hpg_fast =
        is_pa ? hpg_pa_prefill_ok(params, is_prefill, p.k_head_size, p.v_head_size) : is_prefill && hpg_plain_prefill_ok(params, p.k_head_size, p.v_head_size);
    // hpg_pa_prefill_ok() admits a MIXED on a cache that is not f16 only when the cache is compressed (HPG_COMP).
    const bool comp_mixed = is_pa && !is_prefill && params.input_layouts[PagedAttentionInputIdx::KEY_CACHE].data_type != data_types::f16;
    if (hpg_fast) {
        p.tiling = hpg_pa_prefill_tiling(p.k_head_size, comp_mixed);
        return p;
    }
    tiling_request r;
    r.k_head_size = p.k_head_size;
    r.v_head_size = p.v_head_size;
    r.d_max = p.d_max;
    r.vd_max = p.vd_max;
    r.dev_type = info.dev_type;
    if (is_pa) {
        r.stage = is_prefill ? tiling_stage::pa_prefill : tiling_stage::pa_mixed;
    } else {
        r.stage = is_prefill ? tiling_stage::plain_prefill : tiling_stage::plain_decode;
    }
    r.few_heads = few_heads;
    r.many_heads = many_heads;
    r.shape = plain_shape;
    p.tiling = choose_config(info.arch, r);
    return p;
}

// Whether a compiled stage is shape-agnostic: get_arguments_desc() gives it the SHAPE_INFO argument exactly when
// its params were dynamic, and the argument list is saved with the stage, so this also holds for a loaded blob.
bool compiled_shape_agnostic(const KernelData& kd) {
    const auto& args = kd.params.arguments;
    return std::any_of(args.begin(), args.end(), [](const ArgumentDescriptor& a) {
        return a.t == ArgumentDescriptor::Types::SHAPE_INFO;
    });
}

// GQA decode of plain SDPA on the plain decode tiling (GQA_DECODE): one workgroup per KV head and key partition, with
// the query heads of the KV group as its rows, so the group reads its K / V once; the sdpa_opt finalization stage
// combines the partitions. Decided from the descriptor and the arch, so a shape-agnostic stage gets the same at compile
// time and dispatch. Not with a sink (each partition would count it), an explicit mask (not validated with partitions),
// a 4-bit cache, or a V head or output order the finalization stage does not take (a multiple of 16; identity or
// {0, 2, 1, 3}). t: the decode stage's tiling.
bool decode_split_ok(const kernel_impl_params& params, const sdpa_ocl_config_t& t) {
    if (params.is_type<paged_attention>() || !t.plain_decode) {
        return false;
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const bool masked = !desc->is_causal && (desc->has_attn_mask_input || desc->attn_mask_val.has_value());
    const auto group = qkv_heads_num(params, 0) / qkv_heads_num(params, 1);
    const auto out_order = extend_order_in_num_heads_dim(desc->output_transpose_order);
    const bool out_order_ok = out_order == std::vector<int64_t>{0, 1, 2, 3} || out_order == std::vector<int64_t>{0, 2, 1, 3};
    return group > 1 && group <= static_cast<size_t>(t.kq_wg_tile_queries()) && !desc->has_sink_input && !masked && !SDPABase::is_int4_kv_cache(params) &&
           qkv_head_size(params, 2) % 16 == 0 && out_order_ok;
}

bool decode_split_ok(const kernel_impl_params& params) {
    return !params.is_type<paged_attention>() && decode_split_ok(params, make_problem(params, false, params.is_dynamic()).tiling);
}

struct decode_split_t {
    size_t part_keys = 0;  // a multiple of the workgroup key tile
    size_t parts = 1;
};

// The keys the one query sees, from the key tile of the first one (window_k0_begin in the kernel), split into whole
// key tiles until the workgroups (one per batch, KV head and partition) cover the Xe cores. None is empty, and
// there are at most as many as the sdpa_opt internal buffers hold (one per 256 keys, get_partitions_num()) and its
// finalization stage takes (get_max_partitions_num()).
decode_split_t decode_split(const kernel_impl_params& params, const sdpa_ocl_config_t& t) {
    constexpr size_t buffer_partition_keys = 256;
    constexpr size_t max_partitions = 128;
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const auto tile = static_cast<size_t>(t.kq_wg_tile_keys());
    auto k = static_cast<size_t>(aligned_seq_length(params, 1).get_length());
    const size_t max_parts = std::min(max_partitions, ceil_div(k, buffer_partition_keys));
    if (desc->is_causal && !desc->causal_lower_right) {
        k = std::min(k, static_cast<size_t>(t.kq_wg_tile_queries()));
    }
    const auto window = static_cast<size_t>(std::max<int64_t>(desc->sliding_window, 0));
    size_t first = 0;
    if (desc->is_causal && desc->causal_lower_right && window != 0 && k > window) {
        first = (k - window) / tile * tile;
    }
    const size_t tiles = std::max<size_t>(1, ceil_div(k - first, tile));
    const auto& info = params.get_device_info();
    const size_t cores = std::max<size_t>(1, static_cast<size_t>(info.num_slices) * info.num_sub_slices_per_slice);
    const auto batch = static_cast<size_t>(params.output_layouts[0].get_partial_shape()[0].get_length());
    const size_t wgs = batch * qkv_heads_num(params, 1);
    // Up to these key counts the finalization stage cost more than the partitions saved on Xe2 and Xe3.
    const size_t max_unsplit_keys = desc->is_kv_compressed ? 512 : 1024;
    const size_t parts = k - first <= max_unsplit_keys ? 1 : std::max<size_t>(1, std::min({tiles, max_parts, ceil_div(cores, wgs)}));
    decode_split_t s;
    s.part_keys = ceil_div(tiles, parts) * tile;
    s.parts = ceil_div(tiles * tile, s.part_keys);
    return s;
}

pa_cache_desc classify_pa_cache(const kernel_impl_params& params,
                                bool is_prefill,
                                const layout& k,
                                const ov::element::Type& precision,
                                const sdpa_ocl_problem& p) {
    pa_cache_desc c;
    c.k_row_elems = p.k_head_size;
    c.v_row_elems = p.v_head_size;
    if (!params.is_type<paged_attention>()) {
        return c;
    }
    const bool mixed = !is_prefill;
    const bool int4 = data_type_traits::is_i4_u4(precision);
    c.compressed = data_type_traits::is_i8_u8(k.data_type);
    c.key_by_channel = params.typed_desc<paged_attention>()->is_key_by_channel;
    const bool i8 = c.compressed && !int4;
    // Only MIXED reads the cache (token-major pages, paged_attention.hpp), so only MIXED has a BY_CHANNEL page to read.
    const bool tm_layout = mixed && c.compressed && c.key_by_channel;
    // u4, not i4: the u4 quantizer's nibbles are unsigned, and a signed widen is not implemented.
    c.u4_by_channel_tm = tm_layout && precision == ov::element::u4;
    c.by_channel_tm = (i8 && tm_layout) || c.u4_by_channel_tm;
    c.dequant_ok = (i8 && !c.key_by_channel) || c.by_channel_tm;
    if (c.u4_by_channel_tm) {
        c.k_row_elems = pa_u4_k_row_bytes(p.k_head_size);
        c.v_row_elems = pa_u4_v_row_bytes(p.v_head_size, pa_u4_v_row_align);
    }
    return c;
}

// Everything get_jit_constants() reads, derived once. For the PA MIXED stage K/V are the caches (inputs
// 3/4); PA PREFILL and plain SDPA read the K/V inputs.
struct jit_inputs {
    const kernel_impl_params& params;
    bool is_prefill;
    bool is_pa;
    sdpa_configuration config;
    sdpa_ocl_problem problem;
    const layout& q;
    const layout& k;
    const layout& v;
    const layout& out;
    size_t ldq;  // per-head row bytes
    size_t ldk;
    size_t ldv;
    size_t lda;
    ov::element::Type kv_cache_precision;
    pa_cache_desc cache;
};

jit_inputs make_jit_inputs(const kernel_impl_params& params, bool is_prefill) {
    auto config = make_sdpa_configuration(params);
    const bool is_pa = config.is_paged_attention;
    const auto& q = params.input_layouts[0];
    const auto& k = (is_pa && !is_prefill) ? params.input_layouts[3] : params.input_layouts[1];
    const auto& v = (is_pa && !is_prefill) ? params.input_layouts[4] : params.input_layouts[2];
    const auto& out = params.output_layouts[0];
    const auto problem = make_problem(params, is_prefill, params.is_dynamic());
    const auto precision = pa_kv_cache_precision(params);
    const auto cache = classify_pa_cache(params, is_prefill, k, precision, problem);
    // A packed 4-bit row is head_size / 2 bytes.
    const size_t kv_row_div = plain_kv_u4(params) ? 2 : 1;
    return {params,
            is_prefill,
            is_pa,
            config,
            problem,
            q,
            k,
            v,
            out,
            problem.k_head_size * ov::element::Type(q.data_type).size(),
            problem.k_head_size * ov::element::Type(k.data_type).size() / kv_row_div,
            problem.v_head_size * ov::element::Type(v.data_type).size() / kv_row_div,
            problem.v_head_size * ov::element::Type(out.data_type).size(),
            precision,
            cache};
}

// Sink, and qq_bias for MIXED only (PREFILL reads the contiguous K input, where the tree mask never
// applies), in lockstep with get_arguments_desc().
void add_sink_qq_bias_jit(JitConstants& jit, const jit_inputs& in) {
    const auto& params = in.params;
    if (!in.is_pa) {
        if (params.typed_desc<scaled_dot_product_attention>()->has_sink_input) {
            const auto& sink = params.input_layouts[ScaledDotProductAttentionInputIdx::SINK];
            add_sink_jit(jit, sink);
            // SINK_DATA_T of a bf16 sink is ushort (its bits); the kernel must widen it, not convert the integer.
            if (sink.data_type == ov::element::bf16) {
                jit.make("SINK_IS_BF16", 1);
            }
        }
        jit.make("HAS_QQ_BIAS", 0);
        return;
    }
    const auto desc = params.typed_desc<paged_attention>();
    if (desc->has_sink_input) {
        add_sink_jit(jit, params.input_layouts[PagedAttentionInputIdx::SINKS]);
    }
    if (desc->has_qq_bias && !in.is_prefill) {
        jit.make("HAS_QQ_BIAS", 1);
        jit.make("QQ_BIAS_DATA_T", to_ocl_type(params.input_layouts[PagedAttentionInputIdx::QQ_BIAS].data_type));
        jit.make("QQ_BIAS_BEGINS_DATA_T", to_ocl_type(params.input_layouts[PagedAttentionInputIdx::QQ_BIAS_BEGINS].data_type));
    } else {
        jit.make("HAS_QQ_BIAS", 0);
    }
}

// MICRO_MATH, a second softmax rounding (raw maxima subtracted before scaling, each S*V key tile accumulated from zero;
// "Kernel flow" in the docs), on PA PREFILL f16 without sink / alibi / sliding window / token_type_ids. On where the
// tiling sets micro_math; SDPA_OCL_MICRO_MATH=0/1 forces it off / on.
void add_micro_math_jit(JitConstants& jit, const jit_inputs& in) {
    if (in.problem.tiling.hpg_pa_prefill) {
        jit.make("MICRO_MATH", 0);  // the xe_hpg PA PREFILL kernel implements one rounding only
        return;
    }
    if (!in.is_pa || !in.is_prefill || in.q.data_type != data_types::f16 || in.k.data_type != data_types::f16 || in.v.data_type != data_types::f16 ||
        in.out.data_type != data_types::f16) {
        return;
    }
    const auto desc = in.params.typed_desc<paged_attention>();
    if (desc->has_sink_input || desc->has_alibi || desc->sliding_window != 0 || desc->has_token_type_ids) {
        return;
    }
    jit.make("MICRO_MATH", env_int("SDPA_OCL_MICRO_MATH", in.problem.tiling.micro_math ? 1 : 0) == 0 ? 0 : 1);
}

// PA PREFILL loop changes, on by default where the tiling sets prefill_pipeline; each switch forces its change on (1) or
// off (0) on any PREFILL ("Paged-attention PREFILL tiling" in the docs). None changes a result: the select returns what
// the ternary did, the split barrier orders the same accesses, and the last-tile mask skips only elements no mask touches,
// taking the maxima in the same order.
void add_prefill_pipeline_jit(JitConstants& jit, const jit_inputs& in) {
    // PREFILL stages, and the plain decode tilings (solve_xe2_plain_decode_tiling(), solve_xe3_plain_d128_tiling()).
    if (!in.is_prefill && !in.problem.tiling.plain_decode) {
        return;
    }
    const auto& t = in.problem.tiling;
    const int dflt = t.prefill_pipeline ? 1 : 0;
    // exp2 then select, instead of a ternary IGC branches around per (mb, qb) block.
    jit.make("SOFTMAX_BRANCHLESS", env_int("SDPA_OCL_SM_BRANCHLESS", dflt));
    // The S_max barrier split into arrive / wait around the V prefetch.
    jit.make("MAX_SPLIT_BARRIER", env_int("SDPA_OCL_MAX_SPLIT", dflt));
    // Only the last key tile (and the tiles a sliding window cuts) can hold masked keys when the workgroup query tile
    // divides the key tile and no other mask reaches back (bidirectional image groups). PA only: the kernel's #error
    // rejects lower-right causal and an attention mask.
    const bool has_token_type_ids = in.is_pa && in.params.typed_desc<paged_attention>()->has_token_type_ids;
    const bool mask_last_ok = in.is_pa && !has_token_type_ids && t.kq_wg_tile_keys() % t.kq_wg_tile_queries() == 0;
    jit.make("CAUSAL_MASK_LAST_ONLY", mask_last_ok ? env_int("SDPA_OCL_MASK_LAST", dflt) : 0);
    // Skip the KQ / S*V work the causal triangle of the diagonal tile masks out, per subgroup (not at d_max 64). Plain SDPA
    // takes it with is_causal: the kernel bounds the subgroup by the same lower-right offset as its causal predicate. A
    // non-causal plain stage without a mask takes it where the tiling sets noncausal_kq_branch, for the KQ branch alone
    // (the kernel keeps the S*V skip causal): it skips only the subgroups past the last key ("Plain-SDPA causal tile skip"
    // in the docs).
    const bool noncausal_kq_branch = !in.config.is_causal && t.noncausal_kq_branch && !in.config.has_const_attn_mask_val &&
                                     !sdpa_has_runtime_attn_mask_input(in.params) && !has_scalar_runtime_attn_mask_input(in.params);
    // Not taken by the plain decode tiling (one query: nothing to skip but the keys past the last one); the plain d_max 64
    // tiling takes the KQ branch but not the causal skip, the plain d_max 512 tilings neither (causal_skip_off).
    const bool causal_skip = in.config.is_causal && in.problem.d_max >= 128 && !t.causal_skip_off;
    const int tile_skip = ((causal_skip || noncausal_kq_branch) && t.prefill_pipeline && !t.plain_decode) ? 1 : 0;
    jit.make("CAUSAL_TILE_SKIP", env_int("SDPA_OCL_CAUSAL_SKIP", tile_skip));
}

void add_tiling_jit(JitConstants& jit, const sdpa_ocl_problem& p, bool v_transposed, tuned_arch arch_tier) {
    const auto& t = p.tiling;
    jit.make("DPAS_K", 16);  // f16 and bf16 k16 DPAS both fix KSTEP at 16
    jit.make("DPAS_ROWS", 8);
    jit.make("kq_sg_tile_keys", t.kq_sg_tile_keys);
    jit.make("kq_sg_tile_queries", t.kq_sg_tile_queries);
    jit.make("kq_sg_per_wg_keys", t.kq_sg_per_wg_keys);
    jit.make("kq_sg_per_wg_queries", t.kq_sg_per_wg_queries);
    jit.make("sv_sg_tile_scores", t.sv_sg_tile_scores);
    jit.make("sv_sg_tile_values", t.sv_sg_tile_values);
    jit.make("sv_sg_per_wg_scores", t.sv_sg_per_wg_scores);
    jit.make("sv_sg_per_wg_values", t.sv_sg_per_wg_values);
    jit.make("D_MAX", p.d_max);
    jit.make("DKS", "(D_MAX / DPAS_K)");
    jit.make("Q_DWORDS", 8);  // 16 half values per Q KSTEP packed as 8 uint dwords
    jit.make("SUBGROUP_SIZE", t.subgroup_size);
    const bool gate_inactive_sv =
        !t.hpg_pa_prefill && sdpa_ocl_gate_inactive_sv_sg(arch_tier, p.v_head_size, t.sv_sg_tile_values, t.sv_sg_per_wg_values, t.subgroup_size);
    jit.make("GATE_INACTIVE_SV_SG", gate_inactive_sv ? 1 : 0);
    // Negative controls of the SG8 kernels (SDPA_OCL_NEG_SG8=<n>): each value breaks one operand mapping, read or bound on
    // purpose and must fail the tests listed with it in "Debug and bisection switches" in the docs (4, the unaligned-K
    // fallback, must pass). Absent unless asked for, so the default jit (and every SG16 jit) is unchanged.
    if (t.subgroup_size == 8) {
        if (const int neg = env_int("SDPA_OCL_NEG_SG8", 0); neg != 0) {
            jit.make("NEG_SG8", neg);
        }
        // Unroll of the generic kernel's KQ depth loop and S*V key loop (1 = not unrolled, 0 = whole): unrolled whole, IGC
        // loads K / V of every depth tile / key block ahead and spills ("xe_hpg bring-up (DG2, SG8)" in the docs).
        if (!t.hpg_pa_prefill) {
            if (const int kq = env_int("SDPA_OCL_SG8_KQ_UNROLL", 1); kq > 0) {
                jit.make("SG8_KQ_UNROLL", kq);
            }
            if (const int sv = env_int("SDPA_OCL_SG8_SV_UNROLL", 1); sv > 0) {
                jit.make("SG8_SV_UNROLL", sv);
            }
        }
    }
    // sdpa_ocl.cl includes sdpa_ocl_hpg_pa_prefill.cl in place of its kernel. Absent otherwise, so no other jit changes.
    // HPG_PA_V_LEAD: key blocks of V loaded ahead, at most the tile's key blocks, 3 when each V row slice is 32 values
    // (twice the registers), 2 with a transposed V (its S*V is compiled twice, a longer lead spills). Head 512 takes 1:
    // other leads miscompile there (IGC codegen hazard, "xe_hpg follow-ups" in the docs). HPG_PA_KQ_UNROLL: unroll of
    // the KQ depth loop, whole up to head 128 and 2 at 256, where a whole unroll loads K of every depth tile ahead (0 =
    // whole).
    if (t.hpg_pa_prefill) {
        jit.make("HPG_PA_PREFILL", 1);
        const int v_lead = [&]() {
            if (p.k_head_size == 512) {
                return 1;
            }
            if (v_transposed) {
                return 2;
            }
            return std::min(t.sv_sg_tile_values <= 16 ? 6 : 3, t.kq_wg_tile_keys() / 16);
        }();
        jit.make("HPG_PA_V_LEAD", env_int("SDPA_OCL_HPG_PA_V_LEAD", v_lead));
        if (const int kq = env_int("SDPA_OCL_HPG_PA_KQ_UNROLL", p.d_max > 128 ? 2 : 0); kq > 0) {
            jit.make("HPG_PA_KQ_UNROLL", kq);
        }
    }
}

// The 2D block builtins (and the 1D page reads / Kc/Vc block reads built on the same subgroup shape) need a
// 16-wide subgroup; xe_hpg (SG8) has neither the builtins nor a meaningful block2d_layout_ok() answer. Every
// USE_2D_BLOCK_IO_* / USE_1D_BLOCK_IO_* / PA_CUR_KV_F16 decision goes through this, the SDPA_OCL_*_2D overrides
// included, so no override turns such a path on for SG8.
inline bool block2d_io_allowed(size_t subgroup_size) {
    return subgroup_size == 16;
}
inline int block2d_env_int(const char* name, int dflt, bool allowed) {
    return allowed ? env_int(name, dflt) : 0;
}

// 2D block IO for Q, the K/V inputs and the output ("Block2d rules" in the docs). MIXED emits the K/V flags
// too but reads the caches. The SDPA_OCL_*_2D overrides can also force a path on; the base fixup is derived
// after the override, so a forced path on an unaligned surface stays correct.
void add_tensor_block_io_jit(JitConstants& jit, const jit_inputs& in) {
    const bool allowed = block2d_io_allowed(static_cast<size_t>(in.problem.tiling.subgroup_size));
    // The transpose read's 16-row geometry needs a subgroup of 16; the head tail and the runtime base and pitch are
    // guarded in the kernel.
    const auto q_2d = decide_block2d_q(in.q, in.ldq, static_cast<size_t>(in.problem.tiling.subgroup_size));
    jit.make("USE_2D_BLOCK_IO_Q", q_2d.use_2d);
    jit.make("BLOCK2D_Q_BASE_FIXUP", q_2d.base_fixup);

    // f16 K/V only: the i8 cache takes the 8-bit paths below. A transposed V has its own reader (v_tile_t), so only K
    // decides; the V prefetches and wide V reads stay off for it (they read the [key][value] surface).
    const bool v_t = SDPABase::has_transposed_v(in.params);
    const bool kv_aligned = block2d_layout_ok(in.k, in.ldk) && (v_t || block2d_layout_ok(in.v, in.ldv));
    const bool kv_fixup_ok = block2d_layout_fixup_ok(in.k, in.ldk) && (v_t || block2d_layout_fixup_ok(in.v, in.ldv));
    const int kv_2d = block2d_env_int("SDPA_OCL_KV_2D", (!in.config.is_kv_compressed && (kv_aligned || kv_fixup_ok)) ? 1 : 0, allowed);
    jit.make("USE_2D_BLOCK_IO_KV", kv_2d);
    jit.make("BLOCK2D_KV_BASE_FIXUP", (kv_2d && !kv_aligned) ? 1 : 0);
    // L1/L3 prefetch of each key tile's V rows (PREFETCH_V), on the PREFILL stages and the plain decode tiling where the
    // tiling sets v_prefetch; SDPA_OCL_V_PREFETCH=0/1 forces it.
    const bool prefill_lane = in.is_prefill || in.problem.tiling.plain_decode;
    // The same V rows into L3 only, one request per 256 B line, replacing the block prefetch when on;
    // SDPA_OCL_V_PREFETCH_L3=0/1 forces it. PREFILL only (the kernel's #error).
    const int v_prefetch_l3 = (in.is_prefill && !v_t) ? env_int("SDPA_OCL_V_PREFETCH_L3", in.problem.tiling.v_prefetch_l3 ? 1 : 0) : 0;
    jit.make("PREFETCH_V_L3", v_prefetch_l3);
    jit.make("PREFETCH_V", (kv_2d && prefill_lane && !v_prefetch_l3 && !v_t) ? env_int("SDPA_OCL_V_PREFETCH", in.problem.tiling.v_prefetch ? 1 : 0) : 0);
    // Fewer, larger K (1) / V (2) / Q_slm (4) reads per key tile: the tiling's wide_reads mask, SDPA_OCL_WIDE_READS=<mask>
    // forces it. With a sliding window (PA or plain) d_max 64 keeps the narrow reads.
    const bool narrow_window = in.problem.d_max == 64 && (in.config.paged_attention_sliding_window != 0 || (!in.is_pa && in.config.sliding_window != 0));
    const int wide_reads = narrow_window ? 0 : in.problem.tiling.wide_reads;
    const int wide_mask = v_t ? ~2 : ~0;
    jit.make("WIDE_READS", (kv_2d && prefill_lane) ? (env_int("SDPA_OCL_WIDE_READS", wide_reads) & wide_mask) : 0);
    jit.make("V_TRANSPOSED", v_t ? 1 : 0);
    // Its 2D block read where the runtime pitch allows (the kernel checks), SG16 only.
    jit.make("V_T_2D", (v_t && allowed) ? 1 : 0);

    // The output is f16 whatever the KV precision, so KV compression must not disable it.
    jit.make("USE_2D_BLOCK_IO_A", block2d_env_int("SDPA_OCL_A_2D", block2d_layout_ok(in.out, in.lda) ? 1 : 0, allowed));
}

// Page geometry of the cache MIXED reads ("Paged-attention cache layouts" in the docs).
void add_pa_cache_jit(JitConstants& jit, const jit_inputs& in) {
    const auto& c = in.cache;
    jit.make("IS_PA_KV_COMPRESSED", c.compressed ? 1 : 0);
    jit.make("IS_PA_K_BY_CHANNEL", c.by_channel_tm ? 1 : 0);
    jit.make("IS_PA_K_U4", c.u4_by_channel_tm ? 1 : 0);
    if (c.u4_by_channel_tm) {  // the kernel defaults both to the head size
        jit.make("PA_K_ROW_ELEMS", c.k_row_elems);
        jit.make("PA_V_ROW_ELEMS", c.v_row_elems);
    }
    if (!in.is_pa) {
        return;
    }
    jit.make("PAGED_ATTENTION_BLOCK_SIZE", in.config.paged_attention_block_size);
    // An int4 K page is always per channel (4-bit BY_TOKEN keys are rejected by the execution config).
    const bool int4 = c.compressed && data_type_traits::is_i4_u4(in.kv_cache_precision);
    const size_t v_row = int4 ? pa_u4_v_row_bytes(in.problem.v_head_size, pa_u4_v_row_align) : in.problem.v_head_size;
    add_pa_adjusted_jit(jit, in.problem.k_head_size, v_row, int4, int4 || c.key_by_channel, c.compressed ? 4 : 0);
}

// Whole-page 1D read ("u4 1D page read" in the docs): a 16-byte column group per read component, a
// power-of-two column count up to 16 so no read straddles a token, and one page token per subgroup lane.
bool pa_1d_page_ok(size_t row_elems, size_t sg, size_t block_size) {
    if (row_elems == 0 || sg == 0 || row_elems % sg != 0) {
        return false;
    }
    if (block_size != sg) {
        return false;
    }
    const size_t cols = row_elems / sg;
    return cols <= 16 && (cols & (cols - 1)) == 0;
}

// MIXED page reads: f16 pages by the 16b block read, i8/u4 pages by the 8-bit VNNI-transform read, and the
// u4 pages block2d cannot reach by the whole-page 1D read, only where the block2d path is off. u4 stays on
// the strict rule so that the 1D read keeps its pages. The overrides are bisection toggles (0 = the scalar
// gather with the same dequant); the 1D paths are derived after them.
void add_pa_page_read_jit(JitConstants& jit, const jit_inputs& in) {
    const auto& c = in.cache;
    const auto& p = in.problem;
    const bool allowed = block2d_io_allowed(static_cast<size_t>(p.tiling.subgroup_size));

    int v_pa_2d = 0;
    if (in.is_pa && !in.is_prefill && !in.config.is_kv_compressed && !data_type_traits::is_i8_u8(in.v.data_type) &&
        !data_type_traits::is_i4_u4(in.v.data_type)) {
        v_pa_2d = block2d_page_ok(p.v_head_size * ov::element::Type(in.v.data_type).size()) ? 1 : 0;
    }
    jit.make("USE_2D_BLOCK_IO_V_PA", block2d_env_int("SDPA_OCL_V_PA_2D", v_pa_2d, allowed));

    int v_pa_2d_i8 = 0;
    if (c.dequant_ok && !in.is_prefill) {
        v_pa_2d_i8 = static_cast<int>(c.u4_by_channel_tm ? block2d_surface_ok(c.v_row_elems) : block2d_page_ok(c.v_row_elems));
    }
    v_pa_2d_i8 = block2d_env_int("SDPA_OCL_V_PA_I8_2D", v_pa_2d_i8, allowed);
    jit.make("USE_2D_BLOCK_IO_V_PA_I8", v_pa_2d_i8);

    int k_pa_2d = 0;
    if (in.is_pa && !in.is_prefill && !in.config.is_kv_compressed && !data_type_traits::is_i8_u8(in.k.data_type) &&
        !data_type_traits::is_i4_u4(in.k.data_type)) {
        k_pa_2d = block2d_page_ok(p.k_head_size * ov::element::Type(in.k.data_type).size()) ? 1 : 0;
    }
    jit.make("USE_2D_BLOCK_IO_K_PA", block2d_env_int("SDPA_OCL_K_PA_2D", k_pa_2d, allowed));
    // Depth tiles db and db + 1 of the token-major f16 page in one 16b_16r16x2c read per key group: half the K messages.
    // SDPA_OCL_PA_K_WIDE=0/1 forces it off/on where the page read is on.
    const bool k_pa_2d_on = block2d_env_int("SDPA_OCL_K_PA_2D", k_pa_2d, allowed) != 0;
    jit.make("PA_K_WIDE_READS", k_pa_2d_on ? env_int("SDPA_OCL_PA_K_WIDE", 1) : 0);
    // Depth tiles issued together (two per read), i.e. reads in flight per key group. SDPA_OCL_PA_K_WIDE_TILES overrides
    // (an even number of at least 2).
    const int k_wide_tiles = env_int("SDPA_OCL_PA_K_WIDE_TILES", 4);
    jit.make("PA_K_WIDE_TILES", (k_wide_tiles >= 2 && k_wide_tiles % 2 == 0) ? k_wide_tiles : 4);

    int k_pa_2d_i8 = 0;
    if (c.dequant_ok && !in.is_prefill) {
        k_pa_2d_i8 = static_cast<int>(c.u4_by_channel_tm ? block2d_surface_ok(c.k_row_elems) : block2d_page_ok(c.k_row_elems));
    }
    k_pa_2d_i8 = block2d_env_int("SDPA_OCL_K_PA_I8_2D", k_pa_2d_i8, allowed);
    jit.make("USE_2D_BLOCK_IO_K_PA_I8", k_pa_2d_i8);

    const auto sg = static_cast<size_t>(p.tiling.subgroup_size);
    const auto block = static_cast<size_t>(in.config.paged_attention_block_size);
    const int k_pa_1d = (c.u4_by_channel_tm && !k_pa_2d_i8 && pa_1d_page_ok(c.k_row_elems, sg, block)) ? 1 : 0;
    // The 1D page read also needs block_size == sg, so SG8 (block 16) already ends up 0; stated here, not relied on.
    jit.make("USE_1D_BLOCK_IO_K_PA_U4", block2d_env_int("SDPA_OCL_K_PA_1D", k_pa_1d, allowed));
    const int v_pa_1d = (c.u4_by_channel_tm && !v_pa_2d_i8 && pa_1d_page_ok(c.v_row_elems, sg, block)) ? 1 : 0;
    jit.make("USE_1D_BLOCK_IO_V_PA_U4", block2d_env_int("SDPA_OCL_V_PA_1D", v_pa_1d, allowed));

    // Prefetches of the pages the 8-bit reads above take (no value changes); SDPA_OCL_MIXED_PREFETCH_V / _K=0/1 force each
    // off / on. u4: where the MIXED tiling sets them; i8: V on every tiling, K off.
    const bool page_mixed = in.is_pa && !in.is_prefill && c.dequant_ok;
    const bool u4 = c.u4_by_channel_tm;
    const int prefetch_v = (!u4 || p.tiling.mixed_prefetch_v) ? 1 : 0;
    const int prefetch_k = (u4 && p.tiling.mixed_prefetch_k) ? 1 : 0;
    jit.make("PA_MIXED_PREFETCH_V", (page_mixed && v_pa_2d_i8) ? env_int("SDPA_OCL_MIXED_PREFETCH_V", prefetch_v) : 0);
    jit.make("PA_MIXED_PREFETCH_K", (page_mixed && k_pa_2d_i8) ? env_int("SDPA_OCL_MIXED_PREFETCH_K", prefetch_k) : 0);
}

// MIXED reads the new keys [past_len, k) from the raw K/V inputs (Kc/Vc), not from the pages they were just
// quantized into, so it is gated on inputs 1/2 rather than on the caches. The u4 Kc read tests its own
// parity at runtime and forces the base fixup ("Paged-attention MIXED: current tokens from Kc/Vc" and
// "Block2d rules" in the docs).
void add_pa_current_token_jit(JitConstants& jit, const jit_inputs& in) {
    int cur_f16 = 0;
    bool cur_aligned = false;
    const bool block2d = block2d_io_allowed(static_cast<size_t>(in.problem.tiling.subgroup_size));
    if (in.is_pa && !in.is_prefill) {
        const auto& kc = in.params.input_layouts[1];
        const auto& vc = in.params.input_layouts[2];
        // Kc/Vc are read as QRY_DATA_T.
        const bool f16_in = kc.data_type == in.q.data_type && vc.data_type == in.q.data_type && ov::element::Type(in.q.data_type).size() == 2;
        if (!block2d) {
            // SG8 reads Kc with k_tile_dword (kc_tile_u4_gather in a u4 cache's permuted depth) and Vc with vc_tile_gather,
            // which take any layout. Compressed caches only (an f16 page holds the same bits). SDPA_OCL_PA_CUR_F16=0 reads the
            // current tokens back from the cache instead.
            cur_f16 = (f16_in && in.cache.compressed) ? env_int("SDPA_OCL_PA_CUR_F16", 1) : 0;
            jit.make("PA_CUR_KV_F16", cur_f16 != 0 ? 1 : 0);
            jit.make("BLOCK2D_KV_CUR_BASE_FIXUP", 0);
            return;
        }
        const auto ldk = in.problem.k_head_size * ov::element::Type(kc.data_type).size();
        const auto ldv = in.problem.v_head_size * ov::element::Type(vc.data_type).size();
        cur_aligned = block2d_layout_ok(kc, ldk) && block2d_layout_ok(vc, ldv);
        const bool fixup_ok = block2d_layout_fixup_ok(kc, ldk) && block2d_layout_fixup_ok(vc, ldv);
        // Here only: Kc/Vc exist only in the MIXED signature. 0 reads the current tokens from the cache. Only a compressed
        // cache needs Kc/Vc (its round trip is lossy); an f16 page holds the same bits
        // ("Paged-attention MIXED: i8 and f16 caches" in the docs).
        cur_f16 = env_int("SDPA_OCL_PA_CUR_F16", (f16_in && (cur_aligned || fixup_ok) && in.cache.compressed) ? 1 : 0);
    }
    jit.make("PA_CUR_KV_F16", cur_f16);
    // The permuted-depth Kc read (u4) addresses Kc as dwords from the fixed-up origin.
    jit.make("BLOCK2D_KV_CUR_BASE_FIXUP", (cur_f16 && (!cur_aligned || in.cache.u4_by_channel_tm)) ? 1 : 0);
}

// Plain-SDPA i8 KV compression: the 8-bit VNNI-transform K and V reads (an override applied outside the gate
// can force them on, for investigation), and the separate scale / zero-point tensors that follow the data
// inputs. Always asymmetric: supported() rejects anything else.
void add_plain_compressed_jit(JitConstants& jit, const jit_inputs& in) {
    const auto& config = in.config;
    const bool allowed = block2d_io_allowed(static_cast<size_t>(in.problem.tiling.subgroup_size));
    // Per-channel scales/zp (KV_COMP_PER_CHANNEL), and a packed 4-bit cache (PLAIN_KV_U4), which takes its own 8-bit
    // transform reads of the packed rows (ldk / ldv are head_size / 2 bytes there) instead of the i8 ones.
    const bool per_channel = !in.is_pa && config.is_kv_compressed && SDPABase::has_per_channel_compressed_kv(in.params);
    const bool kv_u4 = per_channel && plain_kv_u4(in.params);
    // A transposed V (per-channel i8 or 4-bit) has its own reader, v_t_i8_read; the V block reads take the [key][value] surface.
    const bool v_t = SDPABase::has_transposed_v(in.params);
    if (kv_u4) {
        const auto qdt = in.params.typed_desc<scaled_dot_product_attention>()->quantization_attributes.quantization_dt;
        jit.make("PLAIN_KV_U4", 1);
        if (qdt == ov::element::i4) {
            jit.make("PLAIN_KV_U4_SIGNED", 1);
        }
        jit.make("USE_2D_BLOCK_IO_K_U4", (allowed && block2d_layout_ok(in.k, in.ldk)) ? 1 : 0);
        // The u4 V block read hands a subgroup a 32-column window and keeps no lane shuffle, so its value blocks must pair
        // into windows (sdpa_ocl_config.cl PLAIN_V_U4_PERMUTED); every tiling in choose_config() does.
        const auto& t = in.problem.tiling;
        const int value_blocks = t.sv_sg_tile_values / t.subgroup_size;
        const bool v_u4_window_split_ok = value_blocks % 2 == 0 || (value_blocks == 1 && t.sv_sg_per_wg_values % 2 == 0);
        jit.make("USE_2D_BLOCK_IO_V_U4", (allowed && !v_t && block2d_layout_ok(in.v, in.ldv) && v_u4_window_split_ok) ? 1 : 0);
    }
    int v_i8_2d = (config.is_kv_compressed && !kv_u4 && block2d_layout_ok(in.v, in.ldv)) ? 1 : 0;
    if (config.is_kv_compressed) {
        v_i8_2d = block2d_env_int("SDPA_OCL_V_I8_2D", v_i8_2d, allowed);
    }
    if (!allowed || kv_u4 || v_t) {
        v_i8_2d = 0;
    }
    jit.make("USE_2D_BLOCK_IO_V_I8", v_i8_2d);
    int k_i8_2d = (config.is_kv_compressed && !kv_u4 && block2d_layout_ok(in.k, in.ldk)) ? 1 : 0;
    if (config.is_kv_compressed) {
        k_i8_2d = block2d_env_int("SDPA_OCL_K_I8_2D", k_i8_2d, allowed);
    }
    if (!allowed || kv_u4) {
        k_i8_2d = 0;
    }
    jit.make("USE_2D_BLOCK_IO_K_I8", k_i8_2d);
    if (in.is_pa || !config.is_kv_compressed) {
        return;
    }

    const auto& params = in.params;
    const auto n = config.input_num;
    const auto& key_cache_comp_scale = params.input_layouts[n];
    const auto& value_cache_comp_scale = params.input_layouts[n + 1];
    jit.make("KV_COMPRESSED", 1);
    jit.make("KEY_ATTR_SCALES_DATA_T", to_ocl_type(key_cache_comp_scale.data_type));
    jit.make("VAL_ATTR_SCALES_DATA_T", to_ocl_type(value_cache_comp_scale.data_type));
    // A bf16 scale (a bf16 query's) is ushort, its bits; the kernel must widen it, not convert the integer.
    if (key_cache_comp_scale.data_type == ov::element::bf16) {
        jit.make("KEY_SCALES_IS_BF16", 1);
    }
    if (value_cache_comp_scale.data_type == ov::element::bf16) {
        jit.make("VAL_SCALES_IS_BF16", 1);
    }
    jit.add(make_layout_jit_constants("KEY_SCALE", key_cache_comp_scale, params.in_port_to_shape_info_offset.at(n)));
    jit.add(make_layout_jit_constants("VAL_SCALE", value_cache_comp_scale, params.in_port_to_shape_info_offset.at(n + 1)));

    const std::vector<int64_t> default_order = {0, 1, 2, 3};
    jit.add(convert_strides("KEY_COMP", "KEY_SCALE", default_order));
    jit.add(convert_strides("VAL_COMP", "VAL_SCALE", default_order));
    jit.add(unit_parameters("KEY_COMP"));
    jit.add(unit_parameters("VAL_COMP"));
    if (per_channel) {
        jit.make("KV_COMP_PER_CHANNEL", 1);
        jit.make("V_I8_CONVERT", in.problem.tiling.v_i8_convert ? 1 : 0);
        // The 8-bit PREFETCH_V of the V block read, where the tiling sets v_prefetch; SDPA_OCL_V_I8_PREFETCH=0/1 forces it.
        if (v_i8_2d != 0) {
            jit.make("PREFETCH_V_I8", env_int("SDPA_OCL_V_I8_PREFETCH", in.problem.tiling.v_prefetch ? 1 : 0));
        }
        // Negative controls of the per-channel reads, each must fail the per-channel tests: 1 = K scale/zp of the
        // neighbouring channel, 2 = V scale/zp of the neighbouring column, 3 = K nibbles swapped, 4 = V nibbles swapped
        // (3, 4: 4-bit only). Absent unless asked for, so the default jit is unchanged.
        if (const int neg = env_int("SDPA_OCL_NEG_X5", 0); neg != 0) {
            jit.make("NEG_X5", neg);
        }
    }

    if (config.use_asymmetric_quantization) {
        jit.make("KEY_ATTR_ZP_DATA_T", to_ocl_type(params.input_layouts[n + 2].data_type));
        jit.make("VAL_ATTR_ZP_DATA_T", to_ocl_type(params.input_layouts[n + 3].data_type));
        // Tested for presence only (sdpa_ocl_config.cl #errors without them).
        jit.make("KEY_ZERO_POINTS", 1);
        jit.make("VAL_ZERO_POINTS", 1);
    }
}

void add_shape_jit(JitConstants& jit, const jit_inputs& in) {
    // Split because Q.K contracts over k_head_size channels and the output has v_head_size of them.
    jit.make("K_HEAD_SIZE", in.problem.k_head_size);
    jit.make("V_HEAD_SIZE", in.problem.v_head_size);
    jit.make("IS_PREFILL", in.is_prefill);
    jit.make("IS_PAGED_ATTENTION", in.is_pa ? 1 : 0);
    jit.make("KV_HEADS_NUM", in.config.kv_heads_num);
    jit.make("HEADS_NUM", in.config.heads_num);
    jit.make("KV_GROUP_SIZE", qkv_heads_num(in.params, 0) / qkv_heads_num(in.params, 1));
    jit.make("QRY_DATA_T", to_ocl_type(in.q.data_type));
    jit.make("KEY_DATA_T", to_ocl_type(in.k.data_type));
    jit.make("VAL_DATA_T", to_ocl_type(in.v.data_type));
}

// Compile-time shape of a plain-SDPA tensor mask: 2 = full 2D, 1 = per key, 0 = broadcast, -1 = decide at
// runtime from MSK_D2/MSK_D3. Dynamic trailing dims are inferred from the stage; the kernel clamps a
// one-row / one-column mask, so the inference cannot read out of bounds ("Masks" in the docs).
int plain_mask_kind(const kernel_impl_params& params, const sdpa_configuration& config, bool is_prefill) {
    if (!sdpa_has_runtime_attn_mask_input(params) || config.has_const_attn_mask_val) {
        return -1;
    }
    const auto& msk_ps = params.input_layouts[ScaledDotProductAttentionInputIdx::ATTN_MASK].get_partial_shape();
    const auto r = msk_ps.size();
    if (r < 2) {
        return -1;
    }
    const auto& dq = msk_ps[r - 2];
    const auto& dk = msk_ps[r - 1];
    if (dq.is_static() && dk.is_static()) {
        const bool q_gt1 = dq.get_length() > 1;
        const bool k_gt1 = dk.get_length() > 1;
        if (q_gt1 && k_gt1) {
            return 2;
        }
        return (!q_gt1 && k_gt1) ? 1 : 0;
    }
    if (dq.is_static()) {
        return dq.get_length() > 1 ? 2 : 1;
    }
    return is_prefill ? 2 : 1;
}

// Paged attention derives the lower-right causal shift from past_len in the kernel.
void add_mask_jit(JitConstants& jit, const jit_inputs& in) {
    const auto& config = in.config;
    jit.make("IS_CAUSAL", config.is_causal);
    jit.make("CAUSAL_MASK_LOWER_RIGHT", config.is_paged_attention ? false : config.causal_lower_right);
    if (in.is_pa) {
        jit.make("WITH_ATTN_MASK", 0);
        jit.make("MASK_KIND", -1);
        jit.make("SLIDING_WINDOW_SIZE", config.paged_attention_sliding_window);
        if (sdpa_ocl_has_token_type_ids(in.params)) {
            jit.make("HAS_TOKEN_TYPE_IDS", 1);
            // Negative controls for the image-group mask and its empty-buffer gate; neither touches the
            // parameter list.
            jit.make("USE_BIDIR_MASK", env_int("SDPA_OCL_BIDIR", 1));
            jit.make("USE_BIDIR_GATE", env_int("SDPA_OCL_BIDIR_GATE", 1));
        }
        return;
    }
    // Under is_causal the spec ignores the mask (so do sdpa_opt.cl and sdpa_ref): no mask term, and get_arguments_desc()
    // binds no mask. A single-element runtime mask broadcasts like a const scalar one: bound as input 3, read as msk[0].
    if (config.is_causal) {
        jit.make("WITH_ATTN_MASK", 0);
    } else if (config.has_const_attn_mask_val) {
        jit.make("WITH_ATTN_MASK", 0);
        if (config.attn_mask_val != 0.0F) {
            jit.make("STATIC_SCALAR_ATTN_MASK_VALUE", config.attn_mask_val);
        }
    } else if (has_scalar_runtime_attn_mask_input(in.params)) {
        jit.make("WITH_ATTN_MASK", 0);
        jit.make("HAS_SCALAR_ATTN_MASK", 1);
    } else {
        jit.make("WITH_ATTN_MASK", sdpa_has_runtime_attn_mask_input(in.params) ? 1 : 0);
    }
    jit.make("MASK_KIND", config.is_causal ? -1 : plain_mask_kind(in.params, config, in.is_prefill));
    // The plain SDPA window (GroupQueryAttentionDecomposition sets it from local_window_size and drops the explicit
    // mask for causal + sliding_window_cache). Without it every SLIDING_WINDOW_SIZE block of the kernel compiles out
    // and the window is silently ignored. The kernel applies it only with IS_CAUSAL: with an explicit mask
    // (is_causal = false) the mask already holds the window, as in sdpa_opt.cl.
    jit.make("SLIDING_WINDOW_SIZE", config.sliding_window);
}

// The runtime scale input (a Parameter or computed scale; a constant one is a jit literal), or nullptr when the
// kernel has none. Same condition as WITH_SCALE and the kernel argument list.
const layout* runtime_scale_layout(const kernel_impl_params& params) {
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        return desc->scale_val.has_value() ? nullptr : &params.input_layouts[PagedAttentionInputIdx::SCALE];
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const bool has_scale_input = get_data_inputs_num(*desc) > static_cast<size_t>(ScaledDotProductAttentionInputIdx::SCALE);
    return (desc->scale_val.has_value() || !has_scale_input) ? nullptr : &params.input_layouts[ScaledDotProductAttentionInputIdx::SCALE];
}

bool is_supported_scale_type(data_types dt) {
    return dt == ov::element::f16 || dt == ov::element::bf16 || dt == ov::element::f32;
}

void add_scale_jit(JitConstants& jit, const jit_inputs& in) {
    jit.make("INVERT_SCALE", false);
    // The kernel reads a runtime scale through SCALE_DATA_T, so that must be the input's own type (f16 unless
    // the model gives a bf16 or f32 scale). bf16 travels as ushort and is widened in sdpa_ocl_config.cl.
    // A constant scale is a literal and never reads the type.
    const bool with_scale = !in.config.has_const_scale_val && in.config.input_num > static_cast<int64_t>(4);
    const auto* scale = with_scale ? runtime_scale_layout(in.params) : nullptr;
    OPENVINO_ASSERT(!with_scale || scale != nullptr, "[GPU] sdpa_ocl: WITH_SCALE without a scale input");
    const auto scale_type = scale ? scale->data_type : data_types(ov::element::f16);
    OPENVINO_ASSERT(is_supported_scale_type(scale_type), "[GPU] sdpa_ocl: unsupported scale type ", scale_type);
    if (scale_type == ov::element::bf16) {
        jit.make("SCALE_DATA_T", "ushort");
        jit.make("SCALE_IS_BF16", 1);
    } else {
        jit.make("SCALE_DATA_T", scale_type == ov::element::f32 ? "float" : "half");
    }
    if (in.config.has_const_scale_val) {
        jit.make("STATIC_SCALE_VALUE", in.config.scale_val);
        jit.make("STATIC_SCALE_VALUE_INV", 1.0F / in.config.scale_val);
    } else {
        jit.make("WITH_SCALE", with_scale);
    }
}

// Plain SDPA addresses Q/K/V/output (and a tensor mask) through the permuted strides sdpa_utils.cl reads;
// paged attention derives its 2D addressing in the kernel.
void add_strides_jit(JitConstants& jit, const jit_inputs& in) {
    if (in.is_pa) {
        return;
    }
    const auto desc = in.params.typed_desc<scaled_dot_product_attention>();
    const auto q_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
    const auto k_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
    const auto v_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);
    // With sizes: QRY/KEY/VAL_D0 are the batch sizes the kernel wraps a broadcast batch index by.
    jit.add(convert_strides("QRY", "INPUT0", q_order, true));
    jit.add(convert_strides("KEY", "INPUT1", k_order, true));
    jit.add(convert_strides("VAL", "INPUT2", v_order, true));
    jit.add(convert_strides("DST", "OUTPUT", extend_order_in_num_heads_dim(desc->output_transpose_order)));
    // The Q, K and V batches broadcast numpy-style (each is 1 or the output batch), the rule sdpa_opt follows
    // (get_broadcast_batch() also rejects static batches that cannot broadcast). An input whose batch is not
    // statically the output's, or any dynamic batch, makes the kernel wrap that input's batch index.
    const auto q_batch = get_batch_size(in.params.get_input_layout(0), q_order);
    const auto k_batch = get_batch_size(in.params.get_input_layout(1), k_order);
    const auto v_batch = get_batch_size(in.params.get_input_layout(2), v_order);
    const auto out_batch = get_broadcast_batch(q_batch, k_batch, v_batch);  // -1: dynamic
    jit.make("BROADCAST_Q_BATCH", (out_batch == -1 || q_batch != out_batch) ? 1 : 0);
    jit.make("BROADCAST_K_BATCH", (out_batch == -1 || k_batch != out_batch) ? 1 : 0);
    jit.make("BROADCAST_V_BATCH", (out_batch == -1 || v_batch != out_batch) ? 1 : 0);
    jit.add(unit_parameters("QRY"));
    jit.add(unit_parameters("KEY"));
    jit.add(unit_parameters("VAL"));
    jit.add(unit_parameters("DST"));

    if (in.config.input_num > 3 && !in.config.is_causal && sdpa_has_runtime_attn_mask_input(in.params)) {
        jit.add(convert_strides("MSK", "INPUT3", {0, 1, 2, 3}, true));
        jit.add(unit_parameters("MSK"));
    }
}

void fill_tiling_info(gpu_arch arch,
                      device_type dev_type,
                      size_t k_head_size,
                      size_t v_head_size,
                      const sdpa_ocl_config_t& config,
                      size_t d_max,
                      SDPAOclTilingInfo& info) {
    info.subgroup_size = config.subgroup_size;
    info.sg_per_wg = config.sg_per_wg();
    info.wg_size = config.sg_per_wg() * config.subgroup_size;
    info.kq_sg_tile_keys = config.kq_sg_tile_keys;
    info.kq_sg_tile_queries = config.kq_sg_tile_queries;
    info.kq_sg_per_wg_keys = config.kq_sg_per_wg_keys;
    info.kq_sg_per_wg_queries = config.kq_sg_per_wg_queries;
    info.sv_sg_tile_values = config.sv_sg_tile_values;
    info.sv_sg_tile_scores = config.sv_sg_tile_scores;
    info.sv_sg_per_wg_values = config.sv_sg_per_wg_values;
    info.sv_sg_per_wg_scores = config.sv_sg_per_wg_scores;
    info.kq_wg_tile_keys = config.kq_wg_tile_keys();
    info.kq_wg_tile_queries = config.kq_wg_tile_queries();
    info.slm_bytes = slm_bytes(config, d_max);
    const bool bits[] = {config.large_grf(),
                         config.prefill_pipeline,
                         config.v_prefetch,
                         config.v_prefetch_l3,
                         config.micro_math,
                         config.mixed_prefetch_v,
                         config.mixed_prefetch_k,
                         config.noncausal_kq_branch,
                         config.plain_decode,
                         config.causal_skip_off,
                         config.v_i8_convert,
                         config.grf_mode == SDPAOclGrfMode::grf_512};
    info.flags = 0;
    for (size_t i = 0; i < sizeof(bits) / sizeof(bits[0]); i++) {
        info.flags |= bits[i] ? (1U << i) : 0U;
    }
    info.wide_reads = config.wide_reads;
    info.k_head_size = k_head_size;
    info.v_head_size = v_head_size;
    info.max_wg_size = max_wg_size_for(arch, config.grf_mode);
    info.grf_mode = config.grf_mode;
    info.grf_count = static_cast<int>(config.grf_mode);
    info.dev_type = dev_type;
    info.tuned_arch = get_tuned_arch(arch, dev_type);
}

SDPAOclGrfMode resolve_build_grf_mode(gpu_arch arch, SDPAOclGrfMode tiling_grf) {
    // xe_hpg always takes 256 GRF: its tiles spill at 128 GRF. On SG16 arches, tilings declare 128 / 256 / 512 GRF,
    // SDPA_OCL_256GRF=0/1 and SDPA_OCL_512GRF=0/1 override that, and 512 GRF is admitted only on arch >= xe3p.
    SDPAOclGrfMode mode = arch == gpu_arch::xe_hpg ? SDPAOclGrfMode::grf_256 : tiling_grf;
    if (arch != gpu_arch::xe_hpg && env_set("SDPA_OCL_256GRF")) {
        mode = env_int("SDPA_OCL_256GRF", 0) != 0 ? SDPAOclGrfMode::grf_256 : SDPAOclGrfMode::grf_128;
    }
    if (env_set("SDPA_OCL_512GRF")) {
        if (env_int("SDPA_OCL_512GRF", 0) != 0) {
            mode = arch >= gpu_arch::xe3p ? SDPAOclGrfMode::grf_512 : SDPAOclGrfMode::grf_256;
        } else if (mode == SDPAOclGrfMode::grf_512) {
            mode = SDPAOclGrfMode::grf_256;
        }
    }
    if (!sdpa_ocl_supports_grf_mode(arch, mode)) {
        mode = SDPAOclGrfMode::grf_256;
    }
    return mode;
}

}  // namespace

std::string SDPAOclGenerator::get_build_options(const kernel_impl_params& params_in) const {
    const SDPACanonicalParams canonical(params_in);
    const auto& params = canonical.get();
    auto base_options = KernelGenerator::get_build_options(params);
    std::string extra_options = " -Dcl_intel_dot_accumulate";
    extra_options += " -Dcl_intel_global_float_atomic";
    extra_options += " -Dcl_intel_subgroup_matrix_multiply_accumulate";
    extra_options += " -Dcl_intel_subgroup_split_matrix_multiply_accumulate";
    const auto arch = params.get_device_info().arch;
    const auto grf = resolve_build_grf_mode(arch, make_problem(params, m_is_prefill, params.is_dynamic()).tiling.grf_mode);
    extra_options += sdpa_ocl_grf_build_option(arch, grf);

    return base_options + extra_options;
}

size_t SDPAOclGenerator::get_query_block_size(const kernel_impl_params& params, bool is_prefill) {
    return static_cast<size_t>(make_problem(params, is_prefill, params.is_dynamic()).tiling.kq_wg_tile_queries());
}

bool SDPAOclGenerator::supports_head_sizes(gpu_arch arch, size_t k_head_size, size_t v_head_size, device_type dev_type) {
    // choose_config() asserts on an unsupported pair, so the bounds come first and the search is replayed
    // non-fatally.
    if (k_head_size == 0 || v_head_size == 0 || k_head_size > 512 || v_head_size > 512) {
        return false;
    }
    const auto d_max = get_d_max(k_head_size);
    const auto vd_max = get_d_max(v_head_size);
    if (d_max > 512 || vd_max > 512) {
        return false;
    }
    sdpa_ocl_config_t config;
    tiling_request r;
    r.k_head_size = k_head_size;
    r.v_head_size = v_head_size;
    r.d_max = d_max;
    r.vd_max = vd_max;
    r.dev_type = dev_type;
    return solve_tiling(arch, r, config);
}

// A 256-token MIXED chunk in 256-key x 32-query workgroups of 16 subgroups is one wave of 256 GRF threads (4 per EU)
// up to this many heads.
bool sdpa_ocl_pa_mixed_few_heads(size_t heads, size_t eus) {
    return heads * (256 / 32) * 16 <= eus * 4;
}

// The same chunk in 128-query workgroups of 16 subgroups gives more than EUs * 2 threads from this many heads on: where
// sweeps on an Xe3p dGPU found them to pay off ("Tuning by arch" in the docs).
bool sdpa_ocl_pa_mixed_many_heads(size_t heads, size_t eus) {
    return heads * (256 / 128) * 16 > eus * 2;
}

bool sdpa_ocl_env_switches_enabled() {
#    ifdef SDPA_OCL_NO_GETENV
    return false;
#    else
    return true;
#    endif
}

bool sdpa_ocl_tiling_fits_device(gpu_arch arch, size_t k_head_size, const SDPAOclTilingInfo& info) {
    if (k_head_size == 0 || k_head_size > 512) {
        return false;
    }
    const size_t d_max = get_d_max(k_head_size);
    if (d_max > 512 || info.subgroup_size <= 0 || info.sg_per_wg <= 0 || !sdpa_ocl_supports_grf_mode(arch, info.grf_mode)) {
        return false;
    }
    const size_t expected_wg = static_cast<size_t>(info.sg_per_wg) * static_cast<size_t>(info.subgroup_size);
    if (info.wg_size <= 0 || static_cast<size_t>(info.wg_size) != expected_wg) {
        return false;
    }
    return expected_wg <= max_wg_size_for(arch, info.grf_mode) && info.slm_bytes <= max_slm_bytes_for(arch);
}

bool sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch tuned_arch_val, size_t v_head_size, int sv_sg_tile_values, int sv_sg_per_wg_values, int subgroup_size) {
    if (tuned_arch_val != SDPAOclTunedArch::xe3p_discrete || subgroup_size == 8 || v_head_size != 96 || sv_sg_tile_values <= 0 || sv_sg_per_wg_values <= 0) {
        return false;
    }
    const size_t sv_coverage = static_cast<size_t>(sv_sg_tile_values) * static_cast<size_t>(sv_sg_per_wg_values);
    if (sv_coverage <= v_head_size) {
        return false;
    }
    return sdpa_ocl_utils::env_int("SDPA_OCL_D96_GATE_INACTIVE_SV", 1) != 0;
}

bool sdpa_ocl_describe_tiling(gpu_arch arch, size_t k_head_size, size_t v_head_size, SDPAOclTilingInfo& info, device_type dev_type) {
    if (k_head_size == 0 || v_head_size == 0 || k_head_size > 512 || v_head_size > 512) {
        return false;
    }
    const auto d_max = get_d_max(k_head_size);
    sdpa_ocl_config_t config;
    if (!resolve_tiling(arch, dev_type, k_head_size, v_head_size, config)) {
        return false;
    }
    fill_tiling_info(arch, dev_type, k_head_size, v_head_size, config, d_max, info);
    return true;
}

bool sdpa_ocl_describe_tiling(gpu_arch arch, const SDPAOclTilingRequest& request, SDPAOclTilingInfo& info) {
    const size_t k = request.k_head_size;
    const size_t v = request.v_head_size;
    if (k == 0 || v == 0 || k > 512 || v > 512) {
        return false;
    }
    tiling_request r;
    r.k_head_size = k;
    r.v_head_size = v;
    r.d_max = get_d_max(k);
    r.vd_max = get_d_max(v);
    r.dev_type = request.dev_type;
    r.stage = request.stage;
    r.few_heads = request.few_heads;
    r.many_heads = request.many_heads;
    r.shape.shape_agnostic = request.shape_agnostic;
    r.shape.q_len = request.q_len;
    r.shape.n_keys = request.n_keys;
    r.shape.f16_qkv = request.f16_qkv;
    r.shape.mask_input = request.mask_input;
    r.shape.i8_per_channel_kv = request.i8_per_channel_kv;
    r.shape.u4_per_channel_kv = request.u4_per_channel_kv;
    r.shape.v_transposed = request.v_transposed;
    r.grf_override = request.grf_mode;
    sdpa_ocl_config_t config;
    if (!solve_tiling(arch, r, config)) {
        return false;
    }
    fill_tiling_info(arch, request.dev_type, k, v, config, r.d_max, info);
    return true;
}

bool sdpa_ocl_describe_tiling(const device_info& device, const SDPAOclTilingRequest& request, SDPAOclTilingInfo& info) {
    auto req = request;
    req.dev_type = device.dev_type;
    return sdpa_ocl_describe_tiling(device.arch, req, info);
}

namespace {
// Per-channel compressed K/V (the GQA decomposition's quantized cache): one scale, and with asymmetric quantization one
// zero point, per head-dim channel of a KV head, as planar [B or 1, KV heads or 1, 1, head size] tensors. Read on every arm
// of the lane (the callers check sdpa_ocl_selected() or xe_hpg): SG16 one channel per lane, SG8 (xe_hpg) per element,
// for f16 queries, from an i8 cache or a 4-bit one (u4 or i4 nibbles, two per i8/u8 byte).
// SDPAOpt::validate_impl() sends anything refused here to SDPARef, the only other reader.
bool per_channel_kv_supported(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const auto& qa = desc->quantization_attributes;
    if (params.input_layouts[0].data_type != ov::element::f16 || qa.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar) {
        return false;
    }
    const auto k_dt = params.input_layouts[1].data_type;
    const auto v_dt = params.input_layouts[2].data_type;
    const bool int4 = qa.quantization_dt == ov::element::u4 || qa.quantization_dt == ov::element::i4;
    if (int4 ? (!data_type_traits::is_i8_u8(k_dt) || !data_type_traits::is_i8_u8(v_dt))
             : (qa.quantization_dt != ov::element::i8 || k_dt != ov::element::i8 || v_dt != ov::element::i8)) {
        return false;
    }
    const auto k = get_head_size(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
    const auto v = get_head_size(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
    if (k <= 0 || v <= 0) {
        return false;
    }
    const int64_t packing = int4 ? 2 : 1;
    const bool asymmetric = qa.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
    const size_t n = get_data_inputs_num(*desc);
    // K scale, V scale, then (asymmetric) K zp, V zp.
    for (size_t i = 0; i < (asymmetric ? 4U : 2U); ++i) {
        const auto& l = params.input_layouts[n + i];
        const auto& ps = l.get_partial_shape();
        const int64_t channels = ((i % 2) == 0 ? k : v) * packing;
        if (ps.rank().is_dynamic() || ps.size() != 4 || !ps[2].is_static() || ps[2].get_length() != 1 || !ps[3].is_static() || ps[3].get_length() != channels ||
            !layout_unpadded(l)) {
            return false;
        }
        const bool is_scale = i < 2;
        const auto dt = l.data_type;
        if (is_scale ? (dt != ov::element::f16 && dt != ov::element::f32 && dt != ov::element::bf16)
                     : (dt != ov::element::f16 && dt != ov::element::f32 && !data_type_traits::is_i8_u8(dt))) {
            return false;
        }
    }
    return true;
}
}  // namespace

bool SDPAOclGenerator::supported(const kernel_impl_params& params_in) {
    const SDPACanonicalParams canonical(params_in);
    const auto& params = canonical.get();
    const auto is_f16 = [](data_types dt) {
        return dt == ov::element::f16 || dt == ov::element::bf16;
    };
    const auto is_compilable_kv = [](data_types dt) {
        return dt == ov::element::f16 || dt == ov::element::bf16 || data_type_traits::is_i8_u8(dt) || data_type_traits::is_i4_u4(dt);
    };

    // The lane: XMX on xe_hpc and Xe2+ (the 2D block IO kernels) or xe_hpg (the SG8 arms). Every caller already checks it.
    const auto& dev_info = params.get_device_info();
    const auto arch = dev_info.arch;
    if (!paged_attention::sdpa_ocl_selected(dev_info)) {
        return false;
    }
    // xe_hpg serves plain SDPA on an i8 KV cache only (k_tile_dword_i8 / v_tile_gather). A plain int4 cache has no nibble
    // unpack in the kernel and is never dispatched to it (sdpa_opt.cpp !is_int4_kv), and i8 data without the planar
    // scale/zp tensors has no dequant, so neither gets a kernel that compiles but reads garbage.
    if (arch == gpu_arch::xe_hpg && !params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        for (size_t i : {1, 2}) {
            const auto dt = params.input_layouts[i].data_type;
            if (data_type_traits::is_i4_u4(dt) || (data_type_traits::is_i8_u8(dt) && !desc->is_kv_compressed)) {
                return false;
            }
        }
    }
    // No tiling for these head sizes, or none that fits the device once the SDPA_OCL_KQ_* overrides are applied.
    {
        size_t k_head_size = 0;
        size_t v_head_size = 0;
        if (params.is_type<paged_attention>()) {
            k_head_size = qkv_head_size(params, 1);
            v_head_size = qkv_head_size(params, 2);
        } else {
            // qkv_head_size() throws on a dynamic head dimension; supported() must not.
            const auto desc = params.typed_desc<scaled_dot_product_attention>();
            const auto k = get_head_size(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
            const auto v = get_head_size(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
            if (k <= 0 || v <= 0) {
                return false;
            }
            const size_t packing = plain_kv_u4(params) ? 2 : 1;
            k_head_size = static_cast<size_t>(k) * packing;
            v_head_size = static_cast<size_t>(v) * packing;
        }
        SDPAOclTilingInfo tiling;
        if (!sdpa_ocl_describe_tiling(arch, k_head_size, v_head_size, tiling, dev_info.dev_type)) {
            return false;
        }
    }

    if (!is_f16(params.input_layouts[0].data_type) || !is_f16(params.output_layouts[0].data_type)) {
        return false;
    }

    // The kernel reads a runtime scale in f16, bf16 or f32 (add_scale_jit).
    if (const auto* scale = runtime_scale_layout(params); scale && !is_supported_scale_type(scale->data_type)) {
        return false;
    }

    if (params.is_type<paged_attention>()) {
        // Both stages are compiled: PREFILL reads the K/V inputs, MIXED the cache plus the inputs as
        // Kc/Vc (typed QRY_DATA_T). The cache may be i8/u4; uncompressed f32 does not compile.
        if (!is_f16(params.input_layouts[PagedAttentionInputIdx::KEY].data_type) || !is_f16(params.input_layouts[PagedAttentionInputIdx::VALUE].data_type)) {
            return false;
        }
        return is_compilable_kv(params.input_layouts[PagedAttentionInputIdx::KEY_CACHE].data_type) &&
               is_compilable_kv(params.input_layouts[PagedAttentionInputIdx::VALUE_CACHE].data_type);
    }

    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    if (desc->is_kv_compressed && SDPABase::has_per_channel_compressed_kv(params)) {
        return per_channel_kv_supported(params);
    }
    // KV-cache compression is always asymmetric with planar storage on the parts this kernel runs on
    // (kv_cache_compression.cpp), so anything else is rejected rather than implemented; sdpa_ocl_config.cl
    // #errors on it.
    if (desc->is_kv_compressed && (desc->quantization_attributes.quantization_type != ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric ||
                                   desc->quantization_attributes.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar)) {
        return false;
    }

    return is_compilable_kv(params.input_layouts[1].data_type) && is_compilable_kv(params.input_layouts[2].data_type);
}

JitConstants SDPAOclGenerator::get_jit_constants(const kernel_impl_params& params_in) const {
    const SDPACanonicalParams canonical(params_in);
    const auto& params = canonical.get();
    const auto in = make_jit_inputs(params, m_is_prefill);
    auto jit = make_base_jit_constants(params);
    if (in.is_pa) {
        // The kernel's own input order: INPUT3 is subsequence_begins. Scale and alibi need no layout.
        add_io_layouts_jit(
            jit,
            params,
            {PagedAttentionInputIdx::QUERY, PagedAttentionInputIdx::KEY, PagedAttentionInputIdx::VALUE, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});
    } else {
        jit.add(make_tensors_jit_constants(params));
    }
    add_sink_qq_bias_jit(jit, in);
    add_micro_math_jit(jit, in);
    add_prefill_pipeline_jit(jit, in);
    add_tiling_jit(jit, in.problem, SDPABase::has_transposed_v(in.params), get_tuned_arch(in.params.get_device_info()));
    add_tensor_block_io_jit(jit, in);
    add_pa_cache_jit(jit, in);
    add_pa_page_read_jit(jit, in);
    add_pa_current_token_jit(jit, in);
    add_plain_compressed_jit(jit, in);
    add_shape_jit(jit, in);
    add_mask_jit(jit, in);
    add_scale_jit(jit, in);
    add_strides_jit(jit, in);
    jit.make("GQA_DECODE", !m_is_prefill && decode_split_ok(params, in.problem.tiling) ? 1 : 0);
    return jit;
}

Arguments SDPAOclGenerator::get_arguments_desc(const kernel_impl_params& params_in) const {
    const SDPACanonicalParams canonical(params_in);
    const auto& params = canonical.get();
    Arguments args;
    const auto config = make_sdpa_configuration(params);
    if (params.is_dynamic()) {
        args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
    }

    auto data_inputs_num = config.input_num;

    if (config.is_paged_attention) {
        const auto desc = params.typed_desc<paged_attention>();
        const auto has_qq_bias = desc->has_qq_bias;
        if (m_is_prefill) {
            args.push_back({ArgumentDescriptor::Types::INPUT, 1});  // Key
            args.push_back({ArgumentDescriptor::Types::INPUT, 0});  // Q
            args.push_back({ArgumentDescriptor::Types::INPUT, 2});  // Value
        } else {
            args.push_back({ArgumentDescriptor::Types::INPUT, 3});  // Key cache
            args.push_back({ArgumentDescriptor::Types::INPUT, 0});  // Q
            args.push_back({ArgumentDescriptor::Types::INPUT, 4});  // Value cache
            args.push_back({ArgumentDescriptor::Types::INPUT, 1});  // Key
            args.push_back({ArgumentDescriptor::Types::INPUT, 2});  // Value
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});  // A

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});  // subsequence_begins
        if (!m_is_prefill) {
            args.push_back({ArgumentDescriptor::Types::INPUT, 5});  // past_lens
            args.push_back({ArgumentDescriptor::Types::INPUT, 7});  // block_indices
            args.push_back({ArgumentDescriptor::Types::INPUT, 8});  // block_indices_begins
        }
        if (!config.has_const_scale_val) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SCALE});  // scale
        }

        if (desc->has_sink_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SINKS});  // sink
        }

        if (has_qq_bias && !m_is_prefill) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QQ_BIAS});         // qq_bias
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QQ_BIAS_BEGINS});  // qq_bias_begins
        }

        if (sdpa_ocl_has_token_type_ids(params)) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::TOKEN_TYPE_IDS});  // token_type_ids
            // Its runtime count (0 = do not read it). Scalars 0..2 belong to plain SDPA, so 3 is the first free slot.
            args.push_back({ArgumentDescriptor::Types::SCALAR, 3});  // token_type_ids_count
        }

        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3});  // blocked_indexes_start_and_gws_mapping
    } else {
        args.push_back({ArgumentDescriptor::Types::INPUT, ScaledDotProductAttentionInputIdx::KEY});    // K
        args.push_back({ArgumentDescriptor::Types::INPUT, ScaledDotProductAttentionInputIdx::QUERY});  // Q
        args.push_back({ArgumentDescriptor::Types::INPUT, ScaledDotProductAttentionInputIdx::VALUE});  // V
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});                                        // A

        // No mask under is_causal, as in add_mask_jit().
        const uint32_t attn_mask_idx = ScaledDotProductAttentionInputIdx::ATTN_MASK;
        if (!config.is_causal && (sdpa_has_runtime_attn_mask_input(params) || has_scalar_runtime_attn_mask_input(params))) {
            args.push_back({ArgumentDescriptor::Types::INPUT, attn_mask_idx});  // mask
        }
        const uint32_t scale_idx = ScaledDotProductAttentionInputIdx::SCALE;
        if (config.input_num > scale_idx && !config.has_const_scale_val) {
            args.push_back({ArgumentDescriptor::Types::INPUT, scale_idx});  // Scale
        }
        const uint32_t sink_idx = ScaledDotProductAttentionInputIdx::SINK;
        if (config.input_num > sink_idx) {
            args.push_back({ArgumentDescriptor::Types::INPUT, sink_idx});  // Sink
        }

        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});  // D
        args.push_back({ArgumentDescriptor::Types::SCALAR, 1});  // K
        args.push_back({ArgumentDescriptor::Types::SCALAR, 2});  // Q
    }

    if (config.is_kv_compressed) {
        const bool is_asym_quantization = config.use_asymmetric_quantization;
        uint32_t input_idx = static_cast<uint32_t>(data_inputs_num);
        args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 0});  // K scales
        if (is_asym_quantization) {
            args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 2});  // K zp
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 1});  // V scales
        if (is_asym_quantization) {
            args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 3});  // V zp
        }
    }
    if (!m_is_prefill && decode_split_ok(params)) {
        args.push_back({ArgumentDescriptor::Types::SCALAR, 4});           // part_keys
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});  // exp_sums
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});  // max_logits
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 2});  // tmp_out
    }

    return args;
}

DispatchDataFunc SDPAOclGenerator::get_dispatch_data_func() const {
    return DispatchDataFunc{[is_prefill = m_is_prefill](const RuntimeParams& params_in, KernelData& kd, ImplRuntimeParams*) {
        const SDPACanonicalParams canonical(params_in);
        const auto& params = canonical.get();
        auto& wgs = kd.params.workGroups;
        auto& scalars = kd.params.scalars;
        scalars.clear();
        scalars.reserve(4);

        if (params.is_dynamic()) {
            return;
        }
        const auto& out_ps = params.output_layouts[0].get_partial_shape();
        const auto p = make_problem(params, is_prefill, compiled_shape_agnostic(kd));
        const auto& t = p.tiling;

        const bool is_pa = params.is_type<paged_attention>();
        const ov::Dimension n_queries = aligned_seq_length(params, 0, t.kq_wg_tile_queries());
        // Scalars 0..2 (d, k, q) are bound only by the plain-SDPA signature, so PA skips the key count.
        const int64_t n_keys = is_pa ? 0 : aligned_seq_length(params, 1, t.kq_wg_tile_keys()).get_length();

        size_t q = n_queries.get_length();

        wgs.local = {static_cast<size_t>(t.subgroup_size), static_cast<size_t>(t.sg_per_wg()), 1};
        wgs.global = wgs.local;
        wgs.global[0] = wgs.global[0] * ((q + t.kq_wg_tile_queries() - 1) / t.kq_wg_tile_queries());
        // Dim 1 is the head index (the kernel reads b0 = get_group_id(1)), so it comes from the head count,
        // not from the output shape: PA outputs are 2D, and a plain-SDPA output with a folded transpose is
        // [batch, seq, heads, head_size]. Plain SDPA adds the batch as dim 2; PA resolves its subsequences
        // in the kernel through blocked_indexes_start_and_gws_mapping.
        wgs.global[1] *= qkv_heads_num(params, 0);
        if (!is_pa) {
            wgs.global[2] *= out_ps[0].get_length();
        }
        // A GQA_DECODE stage (it binds the finalization buffers): dim 0 runs over the key partitions of the one query,
        // dim 1 over the KV heads.
        const bool split = std::any_of(kd.params.arguments.begin(), kd.params.arguments.end(), [](const ArgumentDescriptor& a) {
            return a.t == ArgumentDescriptor::Types::INTERNAL_BUFFER;
        });
        decode_split_t s;
        if (!is_pa && split) {
            OPENVINO_ASSERT(q == 1, "[GPU] sdpa_ocl decode split takes one query, got ", q);
            s = decode_split(params, t);
            wgs.global[0] = wgs.local[0] * s.parts;
            wgs.global[1] = wgs.local[1] * qkv_heads_num(params, 1);
        }

        auto to_int32 = [](size_t value) {
            if (value > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                return static_cast<int32_t>(-1);
            }
            return static_cast<int32_t>(value);
        };

        // d is the Q/K contraction depth, the KEY head size; the V/output width is jitted as V_HEAD_SIZE.
        ScalarDescriptor s_d{ScalarDescriptor::Types::INT32};
        s_d.v.s32 = to_int32(p.k_head_size);
        scalars.push_back(s_d);

        ScalarDescriptor s_k{ScalarDescriptor::Types::INT32};
        s_k.v.s32 = to_int32(static_cast<size_t>(n_keys));
        scalars.push_back(s_k);

        ScalarDescriptor s_q{ScalarDescriptor::Types::INT32};
        s_q.v.s32 = to_int32(n_queries.get_length());
        scalars.push_back(s_q);

        // Slot 3, bound only when paged attention declares token_type_ids. Always pushed so the slot index
        // is the same for every configuration; the count is 0 wherever it is unused.
        ScalarDescriptor s_token_type_ids_count{ScalarDescriptor::Types::INT32};
        s_token_type_ids_count.v.s32 = sdpa_ocl_token_type_ids_count(params);
        scalars.push_back(s_token_type_ids_count);

        // Slot 4, bound only by a GQA_DECODE stage.
        ScalarDescriptor s_part_keys{ScalarDescriptor::Types::INT32};
        s_part_keys.v.s32 = to_int32(s.part_keys);
        scalars.push_back(s_part_keys);
    }};
}

bool SDPAOclGenerator::uses_decode_split(const kernel_impl_params& params_in) {
    const SDPACanonicalParams canonical(params_in);
    return decode_split_ok(canonical.get());
}

size_t SDPAOclGenerator::decode_partitions(const kernel_impl_params& params_in) {
    const SDPACanonicalParams canonical(params_in);
    const auto& params = canonical.get();
    if (params.is_dynamic() || !decode_split_ok(params)) {
        return 1;
    }
    return decode_split(params, make_problem(params, false, false).tiling).parts;
}

}  // namespace ov::intel_gpu::ocl
#endif
