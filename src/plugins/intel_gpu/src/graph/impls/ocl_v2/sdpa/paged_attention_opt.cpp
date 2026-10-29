// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
// Put this file at first to avoid incorrect header files includes order.
// For example, intel_gpu/runtime/utils.hpp will causes compiling error in hash<dnnl::impl::primitive_hashing::key_t>
#include "sdpa_gen_ocl.hpp"
#include "sdpa_gen_micro.hpp"
// clang-format on
#include "paged_attention_opt.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <utility>

#include "../primitive_ocl_base.hpp"
#include "common_tools.h"
#include "common_utils/jitter.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "kv_cache_inst.h"
#include "openvino/core/partial_shape.hpp"
#include "paged_attention_inst.h"
#include "primitive_inst.h"
#include "sdpa_base.hpp"
#include "sdpa_gen_ocl_decode.hpp"
#include "sdpa_gen_opt.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr ov::element::Type softmax_accumulator_type = pa_softmax_accumulator_type;
constexpr size_t paged_attention_block_size = 16;
constexpr size_t seq_len_partition_size = pa_seq_len_partition_size;
constexpr size_t subgroup_size = 16;
constexpr size_t u4_elems_per_byte = 2;
// Max query tokens per subsequence in MIXED stage to treat it as speculative decoding and use the GQA kernel.
// Override with OV_GPU_PA_GQA_MULTI_TOKENS_MAX (0 disables the GQA multi-token path).
inline int32_t get_max_gqa_multi_tokens_per_subsequence() {
    static const int32_t value = [] {
        const char* env = std::getenv("OV_GPU_PA_GQA_MULTI_TOKENS_MAX");
        return env ? static_cast<int32_t>(std::strtol(env, nullptr, 10)) : 16;
    }();
    return value;
}

// Force the GQA multi-token kernel with OV_GPU_PA_GQA_MULTI_TOKENS_KERNEL (values of GQAMultiTokensKernel:
// 0 none, 1 small_q, 2 fallback). Unsupported choices fall back to automatic selection.
inline std::optional<GQAMultiTokensKernel> get_forced_gqa_multi_tokens_kernel() {
    static const auto value = []() -> std::optional<GQAMultiTokensKernel> {
        const char* env = std::getenv("OV_GPU_PA_GQA_MULTI_TOKENS_KERNEL");
        if (!env) {
            return std::nullopt;
        }
        const auto kernel = std::strtol(env, nullptr, 10);
        if (kernel < 0 || kernel > static_cast<long>(GQAMultiTokensKernel::FALLBACK)) {
            return std::nullopt;
        }
        return static_cast<GQAMultiTokensKernel>(kernel);
    }();
    return value;
}

inline bool get_kv_compressed(const RuntimeParams& params) {
    auto key_cache_layout = params.input_layouts[PagedAttentionInputIdx::KEY_CACHE];
    return data_type_traits::is_i8_u8(key_cache_layout.data_type) || data_type_traits::is_i4_u4(key_cache_layout.data_type);
}

// Whether the K cache holds the token-major i8/u4 BY_CHANNEL page, read off its PHYSICAL shape (the
// adjusted block size at dim[2]) -- transformations_pipeline.cpp decided the layout once per model.
// Only the writer, rotate, sdpa_ocl (MIXED) and sdpa_ocl_decode read that page; see
// paged_attention::by_channel_token_major_readable().
inline bool is_by_channel_tm_page(const RuntimeParams& params) {
    const auto desc = params.typed_desc<paged_attention>();
    if (desc->has_xattention || !desc->is_key_by_channel || !get_kv_compressed(params))
        return false;
    const bool int4 = data_type_traits::is_i4_u4(params.get_program().get_config().get_kv_cache_precision());
    const auto scales_zp_size = 2 * ov::element::Type(params.input_layouts[PagedAttentionInputIdx::KEY].data_type).size();
    return cldnn::paged_attention::k_by_channel_token_major_layout(
        params.input_layouts[PagedAttentionInputIdx::KEY_CACHE].get_partial_shape(),
        int4 ? paged_attention_block_size / u4_elems_per_byte + scales_zp_size : paged_attention_block_size + scales_zp_size);
}

// True when the K cache holds [block_size, k_head_size] pages (head_size innermost) rather than the
// legacy [k_head_size, block_size]. Mirrors exactly the condition the cache shape was built with in
// transformations_pipeline.cpp -- uncompressed and i8/u8 BY_TOKEN are token-major. It is always false
// for BY_CHANNEL and INT4: their token-major page is a different layout, see is_by_channel_tm_page().
//
// `consumer` names the kernel this value is being jitted for. OV_GPU_PA_K_TM_BREAK=<consumer> forces
// that ONE kernel back to the d-major read while the cache stays token-major, which is how we test
// whether a suite actually OBSERVES that kernel's output: rung 3 found a rotate kernel that silently
// corrupted the cache while 39 rotation cases still passed, so "the suite is green" is not evidence
// that a consumer is layout-correct. Diagnostic only; delete with the k_token_major() staging switch.
inline bool get_k_token_major(const RuntimeParams& params, const char* consumer = nullptr) {
    const auto& key_cache_layout = params.input_layouts[PagedAttentionInputIdx::KEY_CACHE];
    const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
    // INT4 packs into u8, so the layout dt alone cannot rule it out -- consult the config precision.
    const auto& precision = data_type_traits::is_i4_u4(kv_cache_dt) ? kv_cache_dt : ov::element::Type(key_cache_layout.data_type);
    if (!cldnn::paged_attention::k_token_major_for(precision, params.typed_desc<paged_attention>()->is_key_by_channel))
        return false;
#ifdef SDPA_OCL_NO_GETENV  // TEMP(ttft32), see sdpa_ocl_utils.hpp
    (void)consumer;
#else
    if (consumer != nullptr) {
        if (const char* brk = std::getenv("OV_GPU_PA_K_TM_BREAK"))
            return std::strcmp(brk, consumer) != 0;
    }
#endif
    return true;
}

inline bool is_v_head_aligned_for_dual_nibble(size_t v_head_size) {
    return v_head_size / u4_elems_per_byte % subgroup_size == 0;
}

inline bool can_use_dual_nibble_v(bool is_kv_compressed, ov::element::Type kv_cache_dt, size_t v_head_size) {
    return is_kv_compressed && data_type_traits::is_i4_u4(kv_cache_dt) && is_v_head_aligned_for_dual_nibble(v_head_size);
}

inline size_t get_element_size(ov::element::Type_t type) {
    return ov::element::Type(type).size();
}

size_t get_pa_sg_number_scale_factor(const device_info& info, size_t head_size, size_t kernel_type, bool is_kv_compressed = false) {
    if (is_kv_compressed) {
        const size_t optimal_scale_factor = 2;
        if (kernel_type == SDPAStage::SINGLE_TOKEN || kernel_type == SDPAStage::MULTI_TOKENS) {
            if (head_size * optimal_scale_factor < info.max_work_group_size) {
                return optimal_scale_factor;
            }
        }
    }
    return 1;
}

size_t get_heads_per_wi(const size_t kv_group_size) {
    if (kv_group_size > 1) {
        std::vector<size_t> preferable_head_nums = {4, 3, 2};
        for (const auto& heads_num : preferable_head_nums) {
            const auto leftovers = kv_group_size % heads_num;
            if (leftovers == 0 || heads_num - leftovers <= 1) {
                return heads_num;
            }
        }
    }
    return 1;
}

size_t get_num_k_head_size_partitions(bool is_key_by_channel, int64_t k_head_size) {
    size_t head_size_partition = 1;
    if (is_key_by_channel) {
        if (k_head_size % subgroup_size == 0) {
            head_size_partition = std::max(static_cast<size_t>(1), static_cast<size_t>(k_head_size / subgroup_size));
            head_size_partition = std::min(static_cast<size_t>(16), head_size_partition);
        }
    }
    return head_size_partition;
}

inline size_t get_generate_stage_block_size(size_t head_size) {
    auto preferred_block_size = {4, 2, 1};
    for (const auto& block_size : preferred_block_size) {
        if (head_size % (block_size * subgroup_size) == 0) {
            return block_size;
        }
    }
    return 1;
}

inline bool can_use_gqa_kernel(const kernel_impl_params& params, const PagedAttentionStage& stage, size_t paged_attention_max_len) {
    // Apply GQA only if there is a single subsequence in the request,
    // as multiple subsequences might have significantly different lengths
    const auto desc = params.typed_desc<paged_attention>();
    const auto max_subsequences_num = 1;
    const auto has_scores_output = desc->has_scores_output();
    const auto scores_calc_only = (stage == PagedAttentionStage::PREFILL) && has_scores_output;
    const auto multi_tokens_mode = stage == PagedAttentionStage::MIXED;
    const size_t kv_group_size = desc->heads_num / desc->kv_heads_num;
    const auto& past_lens = params.input_layouts[PagedAttentionInputIdx::PAST_LENS];
    const auto subsequences_num = past_lens.get_partial_shape()[0].get_length();
    // Apply GQA optimization starting from a certain sequence length (4K tokens) value
    const auto min_gqa_sequence_len = 16 * seq_len_partition_size;
    const auto can_use_gqa_kernel = paged_attention_max_len >= static_cast<size_t>(min_gqa_sequence_len) && subsequences_num <= max_subsequences_num &&
                                    kv_group_size > 1 && !multi_tokens_mode && !scores_calc_only;

    return can_use_gqa_kernel;
}

// pa_small_q_opt.cl: query rows (tokens x heads of one KV group) handled by one subgroup, equal to the DPAS M tile
constexpr size_t gqa_multi_tokens_rows_per_sg = 8;

inline size_t get_gqa_multi_tokens_per_sg(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<paged_attention>();
    return gqa_multi_tokens_rows_per_sg / (desc->heads_num / desc->kv_heads_num);
}

inline size_t get_max_subsequence_len(const kernel_impl_params& params) {
    const auto subsequence_begins_mem = params.memory_deps.at(PagedAttentionInputIdx::SUBSEQUENCE_BEGINS);
    mem_lock<int32_t, mem_lock_type::read> subsequence_begins_mem_lock(subsequence_begins_mem, *params.strm);
    size_t max_len = 0;
    for (size_t i = 0; i + 1 < subsequence_begins_mem_lock.size(); i++) {
        max_len = std::max(max_len, static_cast<size_t>(subsequence_begins_mem_lock[i + 1] - subsequence_begins_mem_lock[i]));
    }
    return max_len;
}

size_t get_max_context_len(const kernel_impl_params& params) {
    const auto& input_mem = params.memory_deps;
    const auto max_context_len = input_mem.at(PagedAttentionInputIdx::MAX_CONTEXT_LEN);
    mem_lock<int32_t, mem_lock_type::read> max_context_len_mem_lock(max_context_len, *params.strm);
    const auto paged_attention_max_len = max_context_len_mem_lock[0];
    return paged_attention_max_len;
}

// The fallback kernel reads the KV cache once per query token, pa_small_q_opt.cl once per partition at a higher fixed
// cost. Measured on Xe2/Xe3 for 3..16 tokens, the two cross where tokens^2 x context ~= 64K.
inline bool prefer_gqa_multi_tokens_fallback_kernel(size_t max_tokens, size_t max_context_len) {
    return max_tokens * max_tokens * max_context_len <= 64 * 1024;
}

// GQA multi-token path of paged_attention_opt.cl; the sink and scores output code there assumes one head per work-item
inline bool supports_gqa_multi_tokens_fallback_kernel(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<paged_attention>();
    const size_t kv_group_size = desc->heads_num / desc->kv_heads_num;
    return kv_group_size > 1 && !desc->has_sink_input && !desc->has_scores_output();
}

inline bool supports_gqa_multi_tokens_dpas_kernel(const kernel_impl_params& params) {
    if (!supports_gqa_multi_tokens_fallback_kernel(params)) {
        return false;
    }

    const auto& info = params.get_device_info();
    // SIMD16 DPAS
    if (!info.supports_immad || info.arch < gpu_arch::xe_hpc) {
        return false;
    }

    const auto desc = params.typed_desc<paged_attention>();
    const size_t kv_group_size = desc->heads_num / desc->kv_heads_num;
    if (gqa_multi_tokens_rows_per_sg % kv_group_size != 0) {
        return false;
    }

    const size_t head_size = desc->k_head_size;
    if (head_size != desc->v_head_size || head_size % (u4_elems_per_byte * subgroup_size) != 0 || head_size > 256) {
        return false;
    }

    if (params.get_input_layout(PagedAttentionInputIdx::QUERY).data_type != data_types::f16) {
        return false;
    }
    if (!get_kv_compressed(params) && params.get_input_layout(PagedAttentionInputIdx::KEY_CACHE).data_type != data_types::f16) {
        return false;
    }

    // Double-buffered f16 K and V tiles
    const size_t slm_size = 4 * paged_attention_block_size * head_size * sizeof(uint16_t);
    return slm_size <= info.max_local_mem_size;
}

// Speculative decoding validation step: MIXED stage where every subsequence has only a few new query tokens
inline GQAMultiTokensKernel select_gqa_multi_tokens_kernel(const kernel_impl_params& params, const PagedAttentionStage& stage) {
    if (stage != PagedAttentionStage::MIXED || !supports_gqa_multi_tokens_fallback_kernel(params)) {
        return GQAMultiTokensKernel::NONE;
    }

    // pa_small_q_opt.cl reads the K page d-major only, and the fallback stage is not built where the DPAS
    // kernel is supported, so a token-major K page (either layout) stays on the regular MIXED readers.
    if (get_k_token_major(params) || is_by_channel_tm_page(params))
        return GQAMultiTokensKernel::NONE;

    const auto max_tokens = get_max_gqa_multi_tokens_per_subsequence();
    const auto max_subsequence_len = get_max_subsequence_len(params);
    if (max_tokens <= 0 || max_subsequence_len > static_cast<size_t>(max_tokens)) {
        return GQAMultiTokensKernel::NONE;
    }

    const auto forced = get_forced_gqa_multi_tokens_kernel();
    if (forced == GQAMultiTokensKernel::NONE || forced == GQAMultiTokensKernel::FALLBACK) {
        return *forced;
    }

    if (!supports_gqa_multi_tokens_dpas_kernel(params)) {
        return GQAMultiTokensKernel::FALLBACK;
    }

    if (forced != GQAMultiTokensKernel::SMALL_Q && prefer_gqa_multi_tokens_fallback_kernel(max_subsequence_len, get_max_context_len(params))) {
        return GQAMultiTokensKernel::FALLBACK;
    }

    const auto subgroups_num = ceil_div(max_subsequence_len, get_gqa_multi_tokens_per_sg(params));
    if (subgroups_num * subgroup_size > params.get_device_info().max_work_group_size) {
        return GQAMultiTokensKernel::NONE;
    }

    return GQAMultiTokensKernel::SMALL_Q;
}

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
inline bool can_use_gqa_multi_tokens_kernel(const kernel_impl_params& params, const PagedAttentionStage& stage) {
    return select_gqa_multi_tokens_kernel(params, stage) != GQAMultiTokensKernel::NONE;
}
#endif

inline void add_gqa_jit_constants(JitConstants& jit, const kernel_impl_params& params) {
    const auto desc = params.typed_desc<paged_attention>();
    const size_t kv_group_size = desc->heads_num / desc->kv_heads_num;
    const auto heads_per_wi = get_heads_per_wi(kv_group_size);

    jit.remove("HEADS_PER_WI");
    jit.make("HEADS_PER_WI", heads_per_wi);
    jit.make("ITERATIONS_PER_KV_HEADS_GROUP", ceil_div(kv_group_size, heads_per_wi));
    jit.make("HEADS_LEFTOVERS_NUM", kv_group_size % heads_per_wi);
}

inline size_t get_gqa_heads_num(size_t heads_num, size_t kv_heads_num) {
    const size_t kv_group_size = heads_num / kv_heads_num;
    return kv_heads_num * ceil_div(kv_group_size, get_heads_per_wi(kv_group_size));
}

int64_t get_aligned_seq_len(const kernel_impl_params& impl_param, const PagedAttentionStage& stage, int64_t target_seq_len_block_size = 16) {
    // Since at prefill stage Q, K, V inputs may contain multiple sequences with arbitrary
    // target sequence lengths each (shape is [sequences_num * target_seq_len, num_heads * head_size]),
    // to apply blocking to the first dimension (target_seq_len of each sequence), we need to calculate aligned total
    // target sequence length for proper kernel dispatching
    // For instance, if input contains two sequences with 35 and 28 sequence lengths each,
    // the Q, K, V inputs at prefill stage will have shapes [35 + 28, num_heads * head_size]; considering kernel's
    // target_seq_len_block_size equals 16, we need to launch kernel instances for the following ranges:
    // [0, 15], [16, 31], [32, 34], [35, 50], [51, 62], so aligned target_seq_len_block_size should be 5 * 16 = 80,
    // and 5 kernels instances should be launched (for each range, some of them containing leftovers)
    //
    // In general, to obtain length for each sequence, we have to parse subsequence_begins input,
    // which contains begin and end indexes for each sequence (for above example it will contain three values: {0, 35, 63})
    // However, as long as kernel's target_seq_len_block_size matches with vLLM's block_size,
    // we can reuse block_indices_shape[0] size to determine total aligned sequences length size, avoiding
    // memory access at runtime, because vLLM internally uses similar logic to configure blocks for KV cache

    auto calculate_aligned_seq_len = [&]() {
        const auto& input_mem = impl_param.memory_deps;
        const auto subsequence_begins_mem = input_mem.at(PagedAttentionInputIdx::SUBSEQUENCE_BEGINS);
        mem_lock<int32_t, mem_lock_type::read> subsequence_begins_mem_lock(subsequence_begins_mem, *impl_param.strm);

        int64_t aligned_seq_len = 0;
        if (stage == PagedAttentionStage::MIXED) {
            const auto past_lens_mem = input_mem.at(PagedAttentionInputIdx::PAST_LENS);
            mem_lock<int32_t, mem_lock_type::read> past_lens_mem_lock(past_lens_mem, *impl_param.strm);

            for (size_t i = 0; i < subsequence_begins_mem_lock.size() - 1; i++) {
                auto past_len = past_lens_mem_lock[i];
                int64_t seq_length = subsequence_begins_mem_lock[i + 1] - subsequence_begins_mem_lock[i];

                // Since in MIXED execution mode the present KV-cache can be appended to the past KV-cache at any offset inside block,
                // to ensure proper alignment and update_kv_cache kernel scheduling, we need to account for the number of unaligned tokens
                // in the first block
                // For example, if we need to store values in the following slots:
                //
                // block0: |O|O|O|O|O|O|O|O|O|O|O|O|U|U|U|U|
                // block1: |U|U|U|U|U|U|U|U|U|U|U|U|U|U|U|U|
                // block2: |U|U|U|U|U|U|E|E|E|E|E|E|E|E|E|E|
                // Where O - occupied slots, U - currently beeing updated slots, E - empty slots
                //
                // We need to schedule 3 update_kv_cache operations:
                // - For ranges of block0: [12-15]
                // - For ranges of block1: [0-15]
                // - For ranges of block2: [0-5]
                //
                // Therefore, consider an additional increment of aligned_seq_len to properly process all the blocks

                auto occupied_slots_num = past_len % target_seq_len_block_size;
                if (past_len != 0 && seq_length + occupied_slots_num > target_seq_len_block_size) {
                    aligned_seq_len += target_seq_len_block_size;
                    seq_length -= target_seq_len_block_size - occupied_slots_num;
                }

                aligned_seq_len += align_to(seq_length, target_seq_len_block_size);
            }
        } else {
            for (size_t i = 0; i < subsequence_begins_mem_lock.size() - 1; i++) {
                auto prompt_length = subsequence_begins_mem_lock[i + 1] - subsequence_begins_mem_lock[i];
                aligned_seq_len += align_to(prompt_length, target_seq_len_block_size);
            }
        }

        return aligned_seq_len;
    };

    int64_t aligned_seq_len = 0;
    if (stage == PagedAttentionStage::PREFILL) {
        const auto desc = impl_param.typed_desc<paged_attention>();
        if (static_cast<int64_t>(paged_attention::block_size) == target_seq_len_block_size) {
            const auto& block_indices_ps = impl_param.get_input_layout(PagedAttentionInputIdx::BLOCK_INDICES).get_partial_shape();

            aligned_seq_len = block_indices_ps[0].get_length() * target_seq_len_block_size;
        } else {
            aligned_seq_len = calculate_aligned_seq_len();
        }
    } else {
        aligned_seq_len = calculate_aligned_seq_len();
    }

    return aligned_seq_len;
}

size_t get_partitioning_size(const kernel_impl_params& params, size_t head_size, PagedAttentionStage stage) {
    size_t partition_size = 0;
    if (stage == PagedAttentionStage::PREFILL) {
        partition_size = head_size * get_sg_number_scale_factor(params.get_device_info(), head_size, SDPAStage::MULTI_TOKENS);
    } else {
        partition_size = seq_len_partition_size;
    }

    return partition_size;
}

PagedAttentionStage get_paged_attention_stage(const kernel_impl_params& impl_param) {
    const auto& query_shape = impl_param.get_input_layout(PagedAttentionInputIdx::QUERY).get_partial_shape();
    const auto& past_lens_shape = impl_param.get_input_layout(PagedAttentionInputIdx::PAST_LENS).get_partial_shape();

    if (query_shape.is_static() && past_lens_shape.is_static()) {
        if (query_shape[0].get_length() == past_lens_shape[0].get_length()) {
            return PagedAttentionStage::GENERATE;
        }

        const auto& memory_deps = impl_param.memory_deps;
        const auto past_lens_mem = memory_deps.at(PagedAttentionInputIdx::PAST_LENS);
        mem_lock<int32_t, mem_lock_type::read> past_lens_mem_lock(past_lens_mem, *impl_param.strm);

        const auto past_lens_size = past_lens_mem_lock.size();
        for (size_t i = 0; i < past_lens_size; i++) {
            if (past_lens_mem_lock[i] != 0) {
                return PagedAttentionStage::MIXED;
            }
        }
        return PagedAttentionStage::PREFILL;
    }
    return PagedAttentionStage::UNKNOWN;
}

JitConstants make_uint4_kv_cache_jit_constants(const kernel_impl_params& params) {
    ov::intel_gpu::JitConstants jit;
    const auto desc = params.typed_desc<paged_attention>();
    const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
    const auto& kv_dt = params.input_layouts[PagedAttentionInputIdx::KEY].data_type;

    if (data_type_traits::is_i4_u4(kv_cache_dt)) {
        const auto scales_zp_size = get_element_size(kv_dt) * 2;  // fp16 scale + fp16 zp = 4 bytes
        const auto is_key_by_channel = desc->is_key_by_channel;
        jit.make("IS_INT4_COMPRESSED", true);
        if (is_key_by_channel) {
            // K BY_CHANNEL: head_size is NOT packed (outer dim), block_size IS packed (inner dim)
            jit.make("PACKED_K_HEAD_SIZE", desc->k_head_size);
            jit.make("PACKED_ADJUSTED_K_HEAD_SIZE", desc->k_head_size);
            jit.make("PACKED_K_BLOCK_SIZE", paged_attention_block_size / u4_elems_per_byte);
        } else {
            // K BY_TOKEN: head_size IS packed (inner dim), block_size is NOT packed
            const auto packed_k_head_size = kernel_selector::Align(desc->k_head_size / u4_elems_per_byte, subgroup_size);
            jit.make("PACKED_K_HEAD_SIZE", packed_k_head_size);
            jit.make("PACKED_ADJUSTED_K_HEAD_SIZE", packed_k_head_size + scales_zp_size);
            jit.make("PACKED_K_BLOCK_SIZE", paged_attention_block_size);
        }
        // V per-token: head_size IS packed (inner dim)
        jit.make("PACKED_V_HEAD_SIZE", (kernel_selector::Align(desc->v_head_size / u4_elems_per_byte, subgroup_size)));
        jit.make("PACKED_ADJUSTED_V_HEAD_SIZE", (kernel_selector::Align(desc->v_head_size / u4_elems_per_byte, subgroup_size)) + scales_zp_size);

        // Dual-nibble V-cache optimization: each lane reads 1 packed byte (2 nibbles) via BLOCK_READN
        // Only applicable when PACKED_V_HEAD_SIZE is divisible by SUBGROUP_SIZE (no padding lanes needed)
        if (is_v_head_aligned_for_dual_nibble(desc->v_head_size)) {
            jit.make("USE_DUAL_NIBBLE_V_OPT", 1);
        }
    } else {
        jit.make("IS_INT4_COMPRESSED", false);
    }

    return jit;
}

class PagedAttentionGeneratorBase : public KernelGenerator {
public:
    explicit PagedAttentionGeneratorBase(std::string_view stage_suffix) : KernelGenerator("paged_attention_opt", stage_suffix) {}
    PagedAttentionGeneratorBase(std::string_view kernel_name, std::string_view stage_suffix) : KernelGenerator(kernel_name, stage_suffix) {}
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = make_base_jit_constants(params);
        auto desc = params.typed_desc<paged_attention>();
        const size_t kv_group_size = desc->heads_num / desc->kv_heads_num;
        jit.make("U4_ELEMS_PER_BYTE", u4_elems_per_byte);
        jit.make("K_HEAD_SIZE", desc->k_head_size);
        jit.make("V_HEAD_SIZE", desc->v_head_size);
        jit.make("HEADS_NUM", desc->heads_num);
        jit.make("KV_HEADS_NUM", desc->kv_heads_num);
        jit.make("KV_HEADS_GROUP_SIZE", kv_group_size);
        jit.make("SEQ_LEN_PARTITION_SIZE", seq_len_partition_size);
        jit.make("PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
        jit.make("SUBGROUP_SIZE", subgroup_size);
        jit.make("SLIDING_WINDOW_SIZE", desc->sliding_window);
        jit.make("SWA_BLOCK_SKIP_ENABLED", desc->sliding_window > 0 && !desc->has_scores_output());

        const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
        const bool is_kv_compressed = get_kv_compressed(params);
        jit.make("IS_KV_COMPRESSED", is_kv_compressed);
        jit.make("XE2_QK_MULTIPLICATION", params.get_device_info().arch == gpu_arch::xe2);

        // For dual-nibble V opt, use PACKED_V_HEAD_SIZE for SG_SCALE_FACTOR calculation to match WG dispatch
        const bool dual_nibble_v = can_use_dual_nibble_v(is_kv_compressed, kv_cache_dt, desc->v_head_size);
        const size_t effective_head_size = dual_nibble_v ? desc->v_head_size / u4_elems_per_byte : desc->v_head_size;
        jit.make("SG_SCALE_FACTOR", get_pa_sg_number_scale_factor(params.get_device_info(), effective_head_size, SDPAStage::SINGLE_TOKEN, is_kv_compressed));

        const auto is_key_by_channel = desc->is_key_by_channel;
        if (is_kv_compressed) {
            const auto& kv_dt = params.input_layouts[PagedAttentionInputIdx::KEY].data_type;
            auto scales_zp_size = get_element_size(kv_dt) * 2;  // scale + zp
            if (data_type_traits::is_i4_u4(kv_cache_dt)) {
                jit.make("SCALE_ZP_SIZE_PER_TOKEN", scales_zp_size);
                jit.add(make_uint4_kv_cache_jit_constants(params));
            }

            if (data_type_traits::is_i4_u4(kv_cache_dt)) {
                if (is_key_by_channel) {
                    // INT4 BY_CHANNEL: K dim order {0,1,3,2}, block_size packed in innermost dim
                    jit.make("IS_KEY_BY_CHANNEL", 1);
                    jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size);
                    jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size / u4_elems_per_byte + scales_zp_size);
                } else {
                    // INT4 BY_TOKEN: K dim order {0,1,2,3}, head_size packed
                    jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size + scales_zp_size);
                    jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
                }
                jit.make("ADJUSTED_V_HEAD_SIZE", desc->v_head_size + scales_zp_size);
            } else if (is_key_by_channel) {
                jit.make("IS_KEY_BY_CHANNEL", 1);
                jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size);
                jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size + scales_zp_size);
                jit.make("ADJUSTED_V_HEAD_SIZE", desc->v_head_size + scales_zp_size);
            } else {
                jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size + scales_zp_size);
                jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
                jit.make("ADJUSTED_V_HEAD_SIZE", desc->v_head_size + scales_zp_size);
            }
        } else {
            jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size);
            jit.make("ADJUSTED_V_HEAD_SIZE", desc->v_head_size);
            jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
        }

        jit.make("IS_KEY_TOKEN_MAJOR", get_k_token_major(params, "decode") ? 1 : 0);

        if (desc->scale_val.has_value()) {
            jit.make("SCALE_VAL", desc->scale_val.value());
        } else {
            const size_t scale_input_idx = PagedAttentionInputIdx::SCALE;
            jit.make("HAS_SCALE_INPUT", 1);
            jit.add(make_type_jit_constants("SCALE_INPUT", params.input_layouts[scale_input_idx].data_type));
        }

        if (desc->has_alibi) {
            const size_t alibi_input_idx = PagedAttentionInputIdx::ALIBI;
            jit.make("HAS_ALIBI", 1);
            jit.add(make_type_jit_constants("ALIBI_INPUT", params.input_layouts[alibi_input_idx].data_type));
        }

        if (desc->has_sink_input) {
            const auto& sink_layout = params.input_layouts[PagedAttentionInputIdx::SINKS];
            jit.make("SINK_DATA_T", to_ocl_type(sink_layout.data_type));
            jit.make("HAS_SINK_INPUT", 1);
        }
        if (desc->has_scores_output()) {
            jit.make("PAGED_ATTENTION_SCORES_OUTPUT", 1);
            if (desc->has_score_aggregation) {
                jit.make("HAS_SCORE_AGGREGATION", 1);
            }
        }

        const size_t score_aggregation_idx = PagedAttentionInputIdx::SCORE_AGGREGATION;
        jit.add(make_type_jit_constants("SCORE_AGGREGATION_INPUT", params.input_layouts[score_aggregation_idx].data_type));

        if (desc->has_rotated_blocks) {
            jit.make("HAS_ROTATED_BLOCKS", 1);
        }

        jit.add(make_type_jit_constants("SOFTMAX_ACCUMULATOR", softmax_accumulator_type));
        return jit;
    }

    static void add_intermediate_inputs(Arguments& args, bool has_scores_output, bool is_multi_token_kernel = false, bool has_score_aggregation = false) {
        uint32_t internal_buffers_num = 3;  // kv cache update buffers
        if (has_scores_output) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_buffers_num++});  // softmax_results
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_buffers_num++});  // subsequent_offsets
            if (has_score_aggregation) {
                // Cumulative window size sum buffer
                args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_buffers_num++});  // subsequent_offsets
            }
        }

        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_buffers_num++});  // exp_sums
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_buffers_num++});  // max_logits
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_buffers_num++});  // intermediate output

        if (is_multi_token_kernel) {
            // MULTIPLE_TOKENS kernels needs additional information related to mapping
            // launched kernel instances to subsequence indexes
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_buffers_num++});  // gws_subseq_mapping
        }
    }
};

class PagedAttentionGeneratorSingleToken : public PagedAttentionGeneratorBase {
public:
    PagedAttentionGeneratorSingleToken() : PagedAttentionGeneratorBase("_single_token") {}
    PagedAttentionGeneratorSingleToken(std::string_view stage_suffix) : PagedAttentionGeneratorBase(stage_suffix) {}

    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorBase::get_jit_constants(params);
        jit.make("SDPA_STAGE_0", 1);
        jit.make("HEADS_PER_WI", 1);

        const auto desc = params.typed_desc<paged_attention>();
        const auto has_alibi = params.get_input_layout(PagedAttentionInputIdx::ALIBI).count() > 0;
        const auto has_scale_input = !desc->scale_val.has_value();

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;

        constexpr static std::array input_ids = {PagedAttentionInputIdx::QUERY,
                                                 PagedAttentionInputIdx::KEY_CACHE,
                                                 PagedAttentionInputIdx::VALUE_CACHE,
                                                 PagedAttentionInputIdx::PAST_LENS,
                                                 PagedAttentionInputIdx::BLOCK_INDICES,
                                                 PagedAttentionInputIdx::BLOCK_INDICES_BEGINS};
        for (size_t i = 0; i < input_ids.size(); i++) {
            const size_t tensor_id = input_ids[i];
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(i), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_scale_input) {
            const size_t tensor_id = PagedAttentionInputIdx::SCALE;
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(6), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_alibi) {
            const size_t tensor_id = PagedAttentionInputIdx::ALIBI;
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(7), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[0], out_offsets_map.at(0)));
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;

        const auto desc = params.typed_desc<paged_attention>();
        const auto has_alibi = params.get_input_layout(PagedAttentionInputIdx::ALIBI).count() > 0;
        const auto has_scale_input = !desc->scale_val.has_value();
        const auto has_scores_output = desc->has_scores_output();
        const auto has_sink_input = desc->has_sink_input;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QUERY});                 // queries
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::KEY_CACHE});             // keys
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::VALUE_CACHE});           // values
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::PAST_LENS});             // past_lens
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::BLOCK_INDICES});         // block_indices
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::BLOCK_INDICES_BEGINS});  // block_indices_begins

        if (has_scale_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SCALE});  // scale
        }

        if (has_alibi) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ALIBI});  // alibi
        }

        if (has_sink_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SINKS});  // sink
        }

        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        add_intermediate_inputs(args, has_scores_output, false, desc->has_score_aggregation);

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);

            const size_t total_tokens = params.input_layouts[0].get_partial_shape()[0].get_length();
            const size_t heads_num = desc->heads_num;
            const size_t v_head_size = desc->v_head_size;
            const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
            const bool dual_nibble_v = can_use_dual_nibble_v(get_kv_compressed(params), kv_cache_dt, v_head_size);
            const size_t head_size = dual_nibble_v ? v_head_size / u4_elems_per_byte : v_head_size;

            auto sg_scale = get_pa_sg_number_scale_factor(params.get_device_info(), head_size, SDPAStage::SINGLE_TOKEN, get_kv_compressed(params));
            wgs.global = {total_tokens, heads_num, head_size * rtp->num_of_partitions * sg_scale};
            wgs.local = {1, 1, head_size * sg_scale};
        }};
    }
};

class PagedAttentionGeneratorGQASingleToken : public PagedAttentionGeneratorSingleToken {
public:
    PagedAttentionGeneratorGQASingleToken() : PagedAttentionGeneratorSingleToken("_gqa_single_token") {}

    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorSingleToken::get_jit_constants(params);
        add_gqa_jit_constants(jit, params);
        return jit;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);

            const size_t total_tokens = params.input_layouts[0].get_partial_shape()[0].get_length();
            const size_t heads_num = desc->heads_num;
            const size_t v_head_size = desc->v_head_size;
            const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
            const bool dual_nibble_v = can_use_dual_nibble_v(get_kv_compressed(params), kv_cache_dt, v_head_size);
            const size_t head_size = dual_nibble_v ? v_head_size / u4_elems_per_byte : v_head_size;
            auto sg_scale = get_pa_sg_number_scale_factor(params.get_device_info(), head_size, SDPAStage::SINGLE_TOKEN, get_kv_compressed(params));
            const auto gqa_heads_num = get_gqa_heads_num(heads_num, desc->kv_heads_num);
            wgs.global = {total_tokens, gqa_heads_num, head_size * rtp->num_of_partitions * sg_scale};
            wgs.local = {1, 1, head_size * sg_scale};
        }};
    }
};

class PagedAttentionGeneratorSingleTokenFinalization : public PagedAttentionGeneratorBase {
public:
    PagedAttentionGeneratorSingleTokenFinalization() : PagedAttentionGeneratorBase("_single_token_finalization") {}
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorBase::get_jit_constants(params);
        jit.make("SDPA_STAGE_1", 1);
        jit.make("HEADS_PER_WI", 1);

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;

        jit.add(make_layout_jit_constants("INPUT3", params.input_layouts[5], in_offsets_map.at(5)));
        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[0], out_offsets_map.at(0)));

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;
        const auto desc = params.typed_desc<paged_attention>();

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::PAST_LENS});  // past_lens
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        const auto has_scores_output = desc->has_scores_output();
        add_intermediate_inputs(args, has_scores_output, false, desc->has_score_aggregation);

        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});  // total_partitions_num

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            auto& scalars = kd.params.scalars;
            scalars.resize(1);

            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);

            const size_t total_tokens = params.input_layouts[0].get_partial_shape()[0].get_length();
            const size_t heads_num = desc->heads_num;
            const size_t head_size = desc->v_head_size;

            wgs.global = {total_tokens, heads_num, head_size};
            wgs.local = {1, 1, subgroup_size};

            scalars[0].t = ScalarDescriptor::Types::UINT32;
            scalars[0].v.u32 = static_cast<uint32_t>(rtp->num_of_partitions);
        }};
    }
};

class PagedAttentionGeneratorMultiTokens : public PagedAttentionGeneratorBase {
public:
    PagedAttentionGeneratorMultiTokens() : PagedAttentionGeneratorBase("_multi_tokens") {}
    PagedAttentionGeneratorMultiTokens(std::string_view kernel_name, std::string_view stage_suffix) : PagedAttentionGeneratorBase(kernel_name, stage_suffix) {}

    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorBase::get_jit_constants(params);
        jit.make("SDPA_STAGE_0", 1);
        jit.make("MULTI_TOKENS_PROCESSING", 1);
        jit.make("HEADS_PER_WI", 1);

        const auto desc = params.typed_desc<paged_attention>();
        if (desc->has_token_type_ids) {
            jit.make("HAS_TOKEN_TYPE_IDS", 1);
        }
        const auto has_alibi = params.get_input_layout(PagedAttentionInputIdx::ALIBI).count() > 0;
        const auto has_qq_bias = desc->has_qq_bias;
        const auto has_scale_input = !desc->scale_val.has_value();

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;

        constexpr static std::array input_ids = {PagedAttentionInputIdx::QUERY,
                                                 PagedAttentionInputIdx::KEY_CACHE,
                                                 PagedAttentionInputIdx::VALUE_CACHE,
                                                 PagedAttentionInputIdx::PAST_LENS,
                                                 PagedAttentionInputIdx::BLOCK_INDICES,
                                                 PagedAttentionInputIdx::BLOCK_INDICES_BEGINS,
                                                 PagedAttentionInputIdx::SUBSEQUENCE_BEGINS};
        for (size_t i = 0; i < input_ids.size(); i++) {
            const size_t tensor_id = input_ids[i];
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(i), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_scale_input) {
            const size_t tensor_id = PagedAttentionInputIdx::SCALE;
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(7), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_alibi) {
            const size_t tensor_id = PagedAttentionInputIdx::ALIBI;
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(8), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_qq_bias) {
            jit.make("HAS_QQ_BIAS", 1);
            const auto& qq_layout = params.input_layouts[PagedAttentionInputIdx::QQ_BIAS];
            jit.make("QQ_BIAS_DATA_T", to_ocl_type(qq_layout.data_type));
            const auto& qq_begins_layout = params.input_layouts[PagedAttentionInputIdx::QQ_BIAS_BEGINS];
            jit.make("QQ_BIAS_BEGINS_DATA_T", to_ocl_type(qq_begins_layout.data_type));
        }
        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[0], out_offsets_map.at(0)));
        if (desc->has_token_type_ids) {
            // the kernel checks the runtime size: an empty token_type_ids input disables the bidirectional masking
            const size_t tensor_id = PagedAttentionInputIdx::TOKEN_TYPE_IDS;
            jit.add(make_layout_jit_constants("TOKEN_TYPE_IDS", params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;

        const auto desc = params.typed_desc<paged_attention>();
        const auto has_alibi = params.get_input_layout(PagedAttentionInputIdx::ALIBI).count() > 0;
        const auto has_qq_bias = desc->has_qq_bias;
        const auto has_scale_input = !desc->scale_val.has_value();
        const auto has_scores_output = desc->has_scores_output();

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QUERY});                 // queries
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::KEY_CACHE});             // keys
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::VALUE_CACHE});           // values
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::PAST_LENS});             // past_lens
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::BLOCK_INDICES});         // block_indices
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::BLOCK_INDICES_BEGINS});  // block_indices_begins
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});    // subsequence_begins

        if (has_scale_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SCALE});  // scale
        }

        if (has_alibi) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ALIBI});  // alibi
        }

        if (desc->has_sink_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SINKS});  // sink
        }

        if (has_qq_bias) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QQ_BIAS});         // qq_bias
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QQ_BIAS_BEGINS});  // qq_bias_begins
        }
        if (desc->has_token_type_ids) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::TOKEN_TYPE_IDS});  // token_type_ids
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        add_intermediate_inputs(args, has_scores_output, true, desc->has_score_aggregation);
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);
            const size_t total_tokens = params.input_layouts[0].get_partial_shape()[0].get_length();
            const size_t heads_num = desc->heads_num;
            const size_t v_head_size = desc->v_head_size;
            const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
            const bool dual_nibble_v = can_use_dual_nibble_v(get_kv_compressed(params), kv_cache_dt, v_head_size);
            const size_t head_size = dual_nibble_v ? v_head_size / u4_elems_per_byte : v_head_size;

            auto sg_scale = get_pa_sg_number_scale_factor(params.get_device_info(), head_size, SDPAStage::MULTI_TOKENS, get_kv_compressed(params));
            wgs.global = {total_tokens, heads_num, head_size * rtp->num_of_partitions * sg_scale};
            wgs.local = {1, 1, head_size * sg_scale};
        }};
    }
};

// Speculative multi-token decode with GQA: one subgroup owns TOKENS_PER_SG query tokens x KV_HEADS_GROUP_SIZE heads
// = 8 rows (the DPAS M tile); the K/V tile is dequantized into a single shared SLM buffer.
class PagedAttentionGeneratorSmallQ : public PagedAttentionGeneratorMultiTokens {
public:
    PagedAttentionGeneratorSmallQ() : PagedAttentionGeneratorMultiTokens("pa_small_q_opt", "_gqa_multi_tokens") {}

    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorMultiTokens::get_jit_constants(params);
        jit.make("TOKENS_PER_SG", get_gqa_multi_tokens_per_sg(params));
        jit.make("SINGLE_KV_SLM", 1);
        return jit;
    }

    [[nodiscard]] std::string get_build_options(const kernel_impl_params& params) const override {
        return PagedAttentionGeneratorMultiTokens::get_build_options(params) + " -Dcl_intel_subgroup_matrix_multiply_accumulate";
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);
            const size_t subsequences_num = params.input_layouts[PagedAttentionInputIdx::PAST_LENS].get_partial_shape()[0].get_length();
            const size_t local_size = ceil_div(get_max_subsequence_len(params), get_gqa_multi_tokens_per_sg(params)) * subgroup_size;

            wgs.global = {subsequences_num, desc->kv_heads_num, local_size * rtp->num_of_partitions};
            wgs.local = {1, 1, local_size};
        }};
    }
};

// Multi-token (speculative decoding) variant without DPAS, processing several query heads sharing one KV head per work-group
class PagedAttentionGeneratorGQAMultiTokensFallback : public PagedAttentionGeneratorMultiTokens {
public:
    PagedAttentionGeneratorGQAMultiTokensFallback() : PagedAttentionGeneratorMultiTokens("paged_attention_opt", "_gqa_multi_tokens_fallback") {}

    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorMultiTokens::get_jit_constants(params);
        add_gqa_jit_constants(jit, params);
        return jit;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);
            const size_t total_tokens = params.input_layouts[0].get_partial_shape()[0].get_length();
            const size_t v_head_size = desc->v_head_size;
            const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
            const bool dual_nibble_v = can_use_dual_nibble_v(get_kv_compressed(params), kv_cache_dt, v_head_size);
            const size_t head_size = dual_nibble_v ? v_head_size / u4_elems_per_byte : v_head_size;

            auto sg_scale = get_pa_sg_number_scale_factor(params.get_device_info(), head_size, SDPAStage::MULTI_TOKENS, get_kv_compressed(params));
            const auto gqa_heads_num = get_gqa_heads_num(desc->heads_num, desc->kv_heads_num);
            wgs.global = {total_tokens, gqa_heads_num, head_size * rtp->num_of_partitions * sg_scale};
            wgs.local = {1, 1, head_size * sg_scale};
        }};
    }
};

class PagedAttentionGeneratorMultiTokensFinalization : public PagedAttentionGeneratorBase {
public:
    PagedAttentionGeneratorMultiTokensFinalization() : PagedAttentionGeneratorBase("_multi_tokens_finalization") {}
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorBase::get_jit_constants(params);
        jit.make("SDPA_STAGE_1", 1);
        jit.make("MULTI_TOKENS_PROCESSING", 1);
        jit.make("HEADS_PER_WI", 1);
        const bool has_token_type_ids = params.typed_desc<paged_attention>()->has_token_type_ids;
        if (has_token_type_ids) {
            jit.make("HAS_TOKEN_TYPE_IDS", 1);
        }

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;

        jit.add(make_layout_jit_constants("INPUT3", params.input_layouts[5], in_offsets_map.at(5)));
        jit.add(make_layout_jit_constants("INPUT6", params.input_layouts[6], in_offsets_map.at(6)));
        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[0], out_offsets_map.at(0)));
        if (has_token_type_ids) {
            const size_t tensor_id = PagedAttentionInputIdx::TOKEN_TYPE_IDS;
            jit.add(make_layout_jit_constants("TOKEN_TYPE_IDS", params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;
        const auto desc = params.typed_desc<paged_attention>();

        if (params.is_dynamic() && desc->has_token_type_ids) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});  // to read the runtime size of token_type_ids
        }
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::PAST_LENS});           // past_lens
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});  // subsequence_begins
        if (desc->has_token_type_ids) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::TOKEN_TYPE_IDS});  // token_type_ids
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        const auto has_scores_output = desc->has_scores_output();
        add_intermediate_inputs(args, has_scores_output, true, desc->has_score_aggregation);

        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});  // total_partitions_num

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            auto& scalars = kd.params.scalars;
            scalars.resize(1);

            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);

            const size_t total_tokens = params.input_layouts[0].get_partial_shape()[0].get_length();
            const size_t heads_num = desc->heads_num;
            const size_t head_size = desc->v_head_size;

            wgs.global = {total_tokens, heads_num, head_size};
            wgs.local = {1, 1, subgroup_size};

            scalars[0].t = ScalarDescriptor::Types::UINT32;
            scalars[0].v.u32 = static_cast<uint32_t>(rtp->num_of_partitions);
        }};
    }
};

// Precomputes, for every token, the first/last index of its bidirectional (token_type_ids == 1) run,
// so that sdpa_micro (USE_TT_BOUNDS) compares indices instead of scanning token_type_ids between q and k.
class PagedAttentionGeneratorTTBounds : public PagedAttentionGeneratorBase {
public:
    PagedAttentionGeneratorTTBounds() : PagedAttentionGeneratorBase("_tt_bounds") {}
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorBase::get_jit_constants(params);
        jit.make("TT_BOUNDS_STAGE", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::TOKEN_TYPE_IDS});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 4});  // tt_bounds
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});           // num_seqs
        args.push_back({ArgumentDescriptor::Types::SCALAR, 1});           // token_type_ids element count (0 = empty input)
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            auto& scalars = kd.params.scalars;
            scalars.resize(2);

            constexpr size_t wg_size = 256;  // TT_BOUNDS_WG
            const size_t num_seqs = params.input_layouts[PagedAttentionInputIdx::SUBSEQUENCE_BEGINS].get_partial_shape()[0].get_length() - 1;
            const auto& tt_layout = params.input_layouts[PagedAttentionInputIdx::TOKEN_TYPE_IDS];
            const size_t tt_count = tt_layout.is_static() ? ov::shape_size(tt_layout.get_shape()) : 0;

            wgs.global = {num_seqs * wg_size, 1, 1};
            wgs.local = {wg_size, 1, 1};

            scalars[0].t = ScalarDescriptor::Types::UINT32;
            scalars[0].v.u32 = static_cast<uint32_t>(num_seqs);
            scalars[1].t = ScalarDescriptor::Types::UINT32;
            scalars[1].v.u32 = static_cast<uint32_t>(tt_count);
        }};
    }
};

class PagedAttentionGeneratorScoresCalculation : public PagedAttentionGeneratorBase {
public:
    PagedAttentionGeneratorScoresCalculation() : PagedAttentionGeneratorBase("_scores_calculation") {}
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = PagedAttentionGeneratorBase::get_jit_constants(params);
        jit.make("SDPA_STAGE_2", 1);
        jit.make("HEADS_PER_WI", 1);

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;

        jit.add(make_layout_jit_constants("INPUT3", params.input_layouts[5], in_offsets_map.at(5)));
        jit.add(make_layout_jit_constants("INPUT6", params.input_layouts[6], in_offsets_map.at(6)));
        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[0], out_offsets_map.at(0)));
        jit.add(make_layout_jit_constants("OUTPUT1", params.output_layouts[1], out_offsets_map.at(1)));

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;

        const auto desc = params.typed_desc<paged_attention>();

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::PAST_LENS});           // past_lens
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});  // subsequence_begins
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 1});                                          // out scores

        const auto has_scores_output = desc->has_scores_output();
        add_intermediate_inputs(args, has_scores_output, false, desc->has_score_aggregation);

        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});  // total_partitions_num

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);

            const auto& past_lens = params.input_layouts[PagedAttentionInputIdx::PAST_LENS];
            const auto subsequences_number = static_cast<size_t>(past_lens.get_partial_shape()[0].get_length());

            wgs.global = {rtp->partition_size * rtp->num_of_partitions, 1, subsequences_number};
            wgs.local = {rtp->partition_size, 1, 1};

            auto& scalars = kd.params.scalars;
            scalars.resize(1);
            const auto is_mixed_mode = rtp->stage == PagedAttentionStage::MIXED;
            scalars[0].t = ScalarDescriptor::Types::UINT32;
            scalars[0].v.u32 = static_cast<uint32_t>(is_mixed_mode);
        }};
    }
};

class AdaptiveRKVDiversityGenerator : public KernelGenerator {
public:
    AdaptiveRKVDiversityGenerator() : KernelGenerator("pa_adaptive_rkv_diversity_ref") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = make_base_jit_constants(params);

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;

        constexpr static std::array input_ids = {PagedAttentionInputIdx::KEY_CACHE,
                                                 PagedAttentionInputIdx::ADAPTIVE_RKV_EVICTABLE_SIZES,
                                                 PagedAttentionInputIdx::ADAPTIVE_RKV_DIVERSITY_BLOCK_SET_INDICES,
                                                 PagedAttentionInputIdx::ADAPTIVE_RKV_DIVERSITY_BLOCK_SET_INDICES_BEGINS};

        for (size_t i = 0; i < input_ids.size(); i++) {
            const size_t tensor_id = input_ids.at(i);
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(i), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        constexpr size_t diversity_output_id = 2;
        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[diversity_output_id], out_offsets_map.at(diversity_output_id)));

        const auto desc = params.typed_desc<paged_attention>();
        jit.make("K_HEAD_SIZE", desc->k_head_size);
        jit.make("HEADS_NUM", desc->heads_num);
        jit.make("KV_HEADS_NUM", desc->kv_heads_num);
        jit.make("PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
        jit.make("SUBGROUP_SIZE", subgroup_size);
        jit.make("EPSILON", std::numeric_limits<float>::epsilon());
        jit.make("SIZEOF_HALF", 2);
        jit.make("COMPRESSED_EXTRA_DIMS", 4);

        // KV cache compression support
        const bool kv_cache_compressed = get_kv_compressed(params);
        jit.make("KV_CACHE_COMPRESSED", kv_cache_compressed);

        // Always define KEY_CACHE_QUANT_MODE for macro expansion (even if not used in uncompressed mode)
        int key_cache_quant_mode = 0;  // Default
        if (kv_cache_compressed) {
            const auto quant_mode = params.get_program().get_config().get_key_cache_quant_mode();
            if (quant_mode == ov::internal::CacheQuantMode::BY_CHANNEL) {
                key_cache_quant_mode = 1;
            } else if (quant_mode == ov::internal::CacheQuantMode::BY_TOKEN) {
                key_cache_quant_mode = 2;
            }
        }
        jit.make("KEY_CACHE_QUANT_MODE", key_cache_quant_mode);
        jit.make("IS_KEY_TOKEN_MAJOR", get_k_token_major(params, "rkv") ? 1 : 0);

        jit.add(make_type_jit_constants("ACCUMULATOR", softmax_accumulator_type));
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::KEY_CACHE});
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ADAPTIVE_RKV_EVICTABLE_SIZES});
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ADAPTIVE_RKV_DIVERSITY_BLOCK_SET_INDICES});
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ADAPTIVE_RKV_DIVERSITY_BLOCK_SET_INDICES_BEGINS});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 2});

        // Adaptive RKV diversity buffers (only with scores output)
        // Allocated after all scores buffers: base index 8 (no aggregation) or 9 (with aggregation)
        const auto desc = params.typed_desc<paged_attention>();
        if (desc->has_adaptive_rkv) {
            const uint32_t diversity_base_idx = desc->has_score_aggregation ? 9 : 8;
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, diversity_base_idx + 0});  // similarity_matrix
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, diversity_base_idx + 1});  // aggregated_similarities
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, diversity_base_idx + 2});  // row_means
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, diversity_base_idx + 3});  // block_sums
        }

        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});  // start_size scalar

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            auto& scalars = kd.params.scalars;
            scalars.resize(1);

            const auto& evictable_sizes = params.input_layouts[PagedAttentionInputIdx::ADAPTIVE_RKV_EVICTABLE_SIZES];
            const size_t batch_size = static_cast<size_t>(evictable_sizes.get_partial_shape()[0].get_length());

            wgs.global = {batch_size * subgroup_size, 1, 1};
            wgs.local = {subgroup_size, 1, 1};

            // Set start_size scalar
            const auto& memory_deps = params.memory_deps;
            const auto start_size_mem = memory_deps.at(PagedAttentionInputIdx::ADAPTIVE_RKV_START_SIZE);
            mem_lock<int32_t, mem_lock_type::read> start_size_lock(start_size_mem, *params.strm);

            scalars[0].t = ScalarDescriptor::Types::INT32;
            scalars[0].v.s32 = start_size_lock[0];
        }};
    }
};

class KVCacheUpdateGenerator : public KernelGenerator {
public:
    KVCacheUpdateGenerator() : KernelGenerator("pa_kv_cache_update_ref") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = make_base_jit_constants(params);

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;

        // constexpr static std::array input_ids = {1, 2, 5, 7, 8, 6};
        constexpr static std::array input_ids = {PagedAttentionInputIdx::KEY,
                                                 PagedAttentionInputIdx::VALUE,
                                                 PagedAttentionInputIdx::PAST_LENS,
                                                 PagedAttentionInputIdx::BLOCK_INDICES,
                                                 PagedAttentionInputIdx::BLOCK_INDICES_BEGINS,
                                                 PagedAttentionInputIdx::SUBSEQUENCE_BEGINS};

        for (size_t i = 0; i < input_ids.size(); i++) {
            const size_t tensor_id = input_ids.at(i);
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(i), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        constexpr size_t key_cache_id = PagedAttentionInputIdx::KEY_CACHE;
        constexpr size_t value_cache_id = PagedAttentionInputIdx::VALUE_CACHE;

        jit.add(make_layout_jit_constants("OUTPUT", params.input_layouts[key_cache_id], in_offsets_map.at(key_cache_id)));
        jit.add(make_layout_jit_constants("OUTPUT" + to_code_string(1), params.input_layouts[value_cache_id], in_offsets_map.at(value_cache_id)));

        const auto desc = params.typed_desc<paged_attention>();
        const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
        const auto is_key_by_channel = desc->is_key_by_channel;
        OPENVINO_ASSERT(is_key_by_channel == (params.get_program().get_config().get_key_cache_quant_mode() == ov::internal::CacheQuantMode::BY_CHANNEL),
                        "[GPU] Paged Attention key cache quantization mode mismatch: prim.key_cache_by_channel : ",
                        is_key_by_channel,
                        " and exec_config : ",
                        params.get_program().get_config().get_key_cache_quant_mode());

        // const auto pa_block_size = static_cast<int32_t>(paged_attention::block_size);
        jit.make("U4_ELEMS_PER_BYTE", u4_elems_per_byte);
        jit.make("K_HEAD_SIZE", desc->k_head_size);
        jit.make("V_HEAD_SIZE", desc->v_head_size);
        jit.make("HEADS_NUM", desc->heads_num);
        jit.make("KV_HEADS_NUM", desc->kv_heads_num);
        jit.make("PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
        jit.make("SUBGROUP_SIZE", subgroup_size);
        jit.make("GENERATE_STAGE_K_BLOCK_SIZE", get_generate_stage_block_size(desc->k_head_size));
        jit.make("GENERATE_STAGE_V_BLOCK_SIZE", get_generate_stage_block_size(desc->v_head_size));

        const bool is_kv_compressed = get_kv_compressed(params);
        jit.make("IS_KV_COMPRESSED", is_kv_compressed ? 1 : 0);
        if (is_kv_compressed) {
            auto data_type = params.input_layouts[PagedAttentionInputIdx::KEY].data_type;  // key tensor data size
            auto scales_zp_size = get_element_size(data_type) * 2;                         // scale + zp
            if (data_type_traits::is_i4_u4(kv_cache_dt)) {
                jit.make("SCALE_ZP_SIZE_PER_TOKEN", scales_zp_size);
                jit.add(make_uint4_kv_cache_jit_constants(params));
            }

            if (data_type_traits::is_i4_u4(kv_cache_dt)) {
                if (is_key_by_channel) {
                    // INT4 BY_CHANNEL: K dim order {0,1,3,2}, block_size packed in innermost dim
                    jit.make("IS_KEY_BY_CHANNEL", 1);
                    jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size);
                    jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size / u4_elems_per_byte + scales_zp_size);
                } else {
                    // INT4 BY_TOKEN: K dim order {0,1,2,3}, head_size packed
                    jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size + scales_zp_size);
                    jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
                }
                jit.make("NUM_K_HEAD_SIZE_PARTITIONS", get_num_k_head_size_partitions(desc->is_key_by_channel, desc->k_head_size));
            } else if (is_key_by_channel) {
                jit.make("IS_KEY_BY_CHANNEL", 1);
                jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size);
                jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size + scales_zp_size);
                jit.make("NUM_K_HEAD_SIZE_PARTITIONS", get_num_k_head_size_partitions(desc->is_key_by_channel, desc->k_head_size));
            } else {
                jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size + scales_zp_size);
                jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
            }
            jit.make("ADJUSTED_V_HEAD_SIZE", desc->v_head_size + scales_zp_size);
        } else {
            jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
            jit.make("ADJUSTED_K_HEAD_SIZE", desc->k_head_size);
            jit.make("ADJUSTED_V_HEAD_SIZE", desc->v_head_size);
        }

        jit.make("IS_KEY_TOKEN_MAJOR", get_k_token_major(params, "writer") ? 1 : 0);

        // Token-major i8 BY_CHANNEL. Separate from IS_KEY_TOKEN_MAJOR (which stays 0 for BY_CHANNEL) so
        // that the pa_sdpa_opt readers keep their d-major load; only this writer, rotate, sdpa_ocl
        // (MIXED) and sdpa_ocl_decode read the relaid-out page. The page SIZE is identical either way,
        // so none of the ADJUSTED_* values above change; only the in-page addressing does.
        // i8 and u4. An INT4 BY_CHANNEL page packs two TOKENS per byte upstream, along the axis this
        // flips; the token-major arm re-packs it two CHANNELS per byte, which is why the writer needs a
        // branch rather than just new strides. XAttention is excluded: its cache is built and read by
        // the CM path, which does not know this layout.
        // The layout is read off the PHYSICAL cache shape -- dim[2] holding the adjusted block size
        // is exactly what transformations_pipeline.cpp materialized for the token-major BY_CHANNEL
        // page (only where paged_attention::by_channel_token_major_readable() allows it). XAttention
        // never qualifies.
        const auto k_scales_zp_size = is_kv_compressed ? get_element_size(params.input_layouts[PagedAttentionInputIdx::KEY].data_type) * 2 : 0;
        const bool k_by_channel_token_major = !desc->has_xattention && is_key_by_channel &&
                                              cldnn::paged_attention::k_by_channel_token_major_layout(
                                                  params.input_layouts[PagedAttentionInputIdx::KEY_CACHE].get_partial_shape(),
                                                  data_type_traits::is_i4_u4(kv_cache_dt) ? paged_attention_block_size / u4_elems_per_byte + k_scales_zp_size
                                                                                          : paged_attention_block_size + k_scales_zp_size);
        jit.make("IS_KEY_BY_CHANNEL_TOKEN_MAJOR", k_by_channel_token_major ? 1 : 0);

        // Give the PREFILL stage one extra workgroup along gws[2] that only quantizes V. V is
        // BY_TOKEN over all of its head dims (a sub_group reduction), so a single workgroup has to own
        // it -- and in prefill that same workgroup also quantizes K for every channel, then loops over
        // all 16 tokens of V serially. Splitting them makes the cost max(K, V) instead of K + V.
        // Measured on a 2-block dispatch (head 128, 8 kv heads, B70): u4 19.1 us -> 14.3 us,
        // i8 8.2 us -> 5.6 us.
        //
        // Only BY_CHANNEL K can do this -- otherwise K is itself per-token and shares the reduction
        // structure, leaving nothing to overlap. And only PREFILL benefits: in generate, K is already
        // split over NUM_K_HEAD_SIZE_PARTITIONS workgroups and V costs 315 ns standalone but only
        // 22 ns when appended to a workgroup's K (2755 -> 2777 ns), because K is a long dependent
        // chain whose idle issue slots absorb it. An extra workgroup there would be pure overhead.
        const bool separate_v_wg_prefill = is_kv_compressed && is_key_by_channel;
        jit.make("HAS_SEPARATE_V_WG_PREFILL", separate_v_wg_prefill ? 1 : 0);

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        // Inputs
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::KEY});                   // key
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::VALUE});                 // value
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::PAST_LENS});             // past_lens
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::BLOCK_INDICES});         // block_indices
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::BLOCK_INDICES_BEGINS});  // block_indices_begins
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});    // subsequence_begins

        // Outputs
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::KEY_CACHE});    // key_cache
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::VALUE_CACHE});  // value_cache

        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 2});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            auto& scalars = kd.params.scalars;
            scalars.resize(1);

            const auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);

            const auto is_prefill = rtp->stage == PagedAttentionStage::PREFILL || rtp->stage == PagedAttentionStage::MIXED;
            auto heads_number = desc->kv_heads_num;

            if (is_prefill) {
                const auto blocks_number = rtp->paged_attention_aligned_seq_len / paged_attention_block_size;

                // One extra workgroup along gws[2] that does only V, when the kernel was compiled for
                // it (HAS_SEPARATE_V_WG_PREFILL). Must agree with that jit constant exactly: too few
                // workgroups and V is never written, too many and V is written twice.
                const bool separate_v_wg = get_kv_compressed(params) && desc->is_key_by_channel;
                wgs.global = {blocks_number, heads_number, subgroup_size * (separate_v_wg ? 2 : 1)};
                wgs.local = {1, 1, subgroup_size};
            } else {
                const auto& key_input = params.input_layouts[0];
                const auto sequences_number = key_input.get_partial_shape()[0].get_length();
                size_t head_size_partition = get_num_k_head_size_partitions(desc->is_key_by_channel, desc->k_head_size);
                wgs.global = {static_cast<size_t>(sequences_number), heads_number, subgroup_size * head_size_partition};
                wgs.local = {1, 1, subgroup_size};
            }

            scalars[0].t = ScalarDescriptor::Types::UINT32;
            scalars[0].v.u32 = static_cast<uint32_t>(is_prefill);
        }};
    }
};

class KVCacheRotateGenerator : public KernelGenerator {
public:
    KVCacheRotateGenerator() : KernelGenerator("pa_kv_cache_rotate_ref") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto desc = params.typed_desc<paged_attention>();
        const auto& in_offsets_map = params.in_port_to_shape_info_offset;

        constexpr static std::array input_ids = {PagedAttentionInputIdx::ROTATED_BLOCK_INDICES,
                                                 PagedAttentionInputIdx::ROTATION_DELTAS,
                                                 PagedAttentionInputIdx::ROTATION_TRIG_LUT};

        for (size_t i = 0; i < input_ids.size(); i++) {
            const size_t tensor_id = input_ids.at(i);
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(i), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        constexpr size_t key_cache_id = PagedAttentionInputIdx::KEY_CACHE;
        jit.add(make_layout_jit_constants("OUTPUT", params.input_layouts[key_cache_id], in_offsets_map.at(key_cache_id)));
        jit.make("HEAD_SIZE", desc->k_head_size);
        jit.make("HEADS_NUM", desc->heads_num);
        jit.make("KV_HEADS_NUM", desc->kv_heads_num);
        jit.make("PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
        jit.make("SUBGROUP_SIZE", subgroup_size);
        const bool is_kv_compressed = get_kv_compressed(params);
        jit.make("IS_KV_COMPRESSED", is_kv_compressed ? 1 : 0);

        const auto original_cache_dt = params.get_input_layout(PagedAttentionInputIdx::KEY).data_type;
        jit.add(make_type_jit_constants("UNCOMPRESSED", original_cache_dt));

        const auto is_key_by_channel = desc->is_key_by_channel;
        jit.make("IS_KEY_BY_CHANNEL", (is_kv_compressed && is_key_by_channel) ? 1 : 0);
        if (is_kv_compressed) {
            auto scales_zp_size = get_element_size(original_cache_dt) * 2;  // scale + zp;
            const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
            // Token-major i8/u4 BY_CHANNEL is read off the PHYSICAL cache shape (adjusted block size
            // at dim[2]), matching the single layout decision in transformations_pipeline.cpp. XAttention
            // never qualifies.
            const bool k_by_channel_token_major = !desc->has_xattention && is_key_by_channel &&
                                                  cldnn::paged_attention::k_by_channel_token_major_layout(
                                                      params.input_layouts[PagedAttentionInputIdx::KEY_CACHE].get_partial_shape(),
                                                      data_type_traits::is_i4_u4(kv_cache_dt) ? paged_attention_block_size / u4_elems_per_byte + scales_zp_size
                                                                                              : paged_attention_block_size + scales_zp_size);
            jit.make("IS_KEY_BY_CHANNEL_TOKEN_MAJOR", k_by_channel_token_major ? 1 : 0);
            if (data_type_traits::is_i4_u4(kv_cache_dt)) {
                jit.add(make_uint4_kv_cache_jit_constants(params));
                jit.make("U4_ELEMS_PER_BYTE", u4_elems_per_byte);
                jit.make("SCALE_ZP_SIZE_PER_TOKEN", scales_zp_size);
                // INT4 BY_CHANNEL: packed data plus one f16 scale/zp pair per channel.
                jit.make("IS_KEY_BY_CHANNEL", 1);
                jit.make("ADJUSTED_HEAD_SIZE", desc->k_head_size);
                jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size / u4_elems_per_byte + scales_zp_size);
                jit.make("NUM_K_HEAD_SIZE_PARTITIONS", get_num_k_head_size_partitions(desc->is_key_by_channel, desc->k_head_size));
                jit.make("ADJUSTED_V_HEAD_SIZE", desc->v_head_size + scales_zp_size);
            } else if (is_key_by_channel) {
                jit.make("ADJUSTED_HEAD_SIZE", desc->k_head_size);
                jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size + scales_zp_size);
            } else {
                jit.make("ADJUSTED_HEAD_SIZE", desc->k_head_size + scales_zp_size);
                jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
            }
        } else {
            jit.make("IS_KEY_BY_CHANNEL_TOKEN_MAJOR", 0);
            jit.make("ADJUSTED_HEAD_SIZE", desc->k_head_size);
            jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", paged_attention_block_size);
        }

        jit.make("IS_KEY_TOKEN_MAJOR", get_k_token_major(params, "rotate") ? 1 : 0);

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ROTATED_BLOCK_INDICES});  // rotated_block_indices
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ROTATION_DELTAS});        // rotation_deltas
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ROTATION_TRIG_LUT});      // rotation_trig_lut

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::KEY_CACHE});  // key_cache

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;

            const auto desc = params.typed_desc<paged_attention>();
            const auto& rotated_block_indices_input = params.input_layouts[PagedAttentionInputIdx::ROTATED_BLOCK_INDICES];
            auto heads_number = static_cast<size_t>(desc->kv_heads_num);
            auto blocks_to_rotate = static_cast<size_t>(rotated_block_indices_input.get_partial_shape()[0].get_length());
            const bool is_kv_compressed = get_kv_compressed(params);

            wgs.global = {subgroup_size, heads_number, blocks_to_rotate};
            wgs.local = {subgroup_size, is_kv_compressed ? 1 : heads_number, 1};
        }};
    }
};

class PagedAttentionSDPAOptGeneratorMultiToken : public SDPAOptGeneratorBase {
public:
    PagedAttentionSDPAOptGeneratorMultiToken() : SDPAOptGeneratorBase("sdpa_opt", "_multi_tokens", false) {}
    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        const auto desc = params.typed_desc<paged_attention>();
        const auto has_alibi = params.get_input_layout(PagedAttentionInputIdx::ALIBI).count() > 0;
        const auto has_scale_input = !desc->scale_val.has_value();
        const auto has_scores_output = desc->has_scores_output();
        const auto has_score_aggregation = desc->has_score_aggregation;

        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QUERY});               // query
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::KEY});                 // key
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::VALUE});               // value
        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});  // subsequence_begins
        if (has_scale_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SCALE});  // scale
        }
        if (has_alibi) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::ALIBI});  // alibi
        }

        if (desc->has_token_type_ids) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::TOKEN_TYPE_IDS});  // token_type_ids
        }

        if (desc->has_sink_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SINKS});  // sink
        }

        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 2});

        if (has_scores_output) {
            uint32_t internal_index = 3;
            // Intermediate buffers for PagedAttention scores calculation:
            // softmax_results, subsequence_offsets, exp_sums, max_logits, tmp_out
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_index++});  // softmax_results
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_index++});  // subsequence_offsets
            if (has_score_aggregation) {
                args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_index++});  // cumulative_score_aggregation_sum
            }
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_index++});  // exp_sums
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_index++});  // max_logits
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, internal_index++});  // tmp_out

            // Scalar used for proper offset calculation of intermediate data buffers
            args.push_back({ArgumentDescriptor::Types::SCALAR, 0});
        }

        return args;
    }

    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = SDPAOptGeneratorBase::get_jit_constants_base(params, SDPAStage::MULTI_TOKENS, false);
        const auto desc = params.typed_desc<paged_attention>();
        const auto has_alibi = params.get_input_layout(PagedAttentionInputIdx::ALIBI).count() > 0;
        const auto has_scale_input = !desc->scale_val.has_value();

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;

        constexpr static std::array input_ids = {PagedAttentionInputIdx::QUERY,
                                                 PagedAttentionInputIdx::KEY,
                                                 PagedAttentionInputIdx::VALUE,
                                                 PagedAttentionInputIdx::SUBSEQUENCE_BEGINS};
        for (size_t i = 0; i < input_ids.size(); i++) {
            const size_t tensor_id = input_ids.at(i);
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(i), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        if (has_scale_input) {
            const size_t tensor_id = PagedAttentionInputIdx::SCALE;
            jit.add(make_layout_jit_constants("INPUT4", params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_alibi) {
            const size_t tensor_id = PagedAttentionInputIdx::ALIBI;
            if (has_scale_input) {
                jit.add(make_layout_jit_constants("INPUT5", params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
            } else {
                jit.add(make_layout_jit_constants("INPUT4", params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
            }
        }

        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[0], out_offsets_map.at(0)));

        jit.make("SDPA_STAGE_0", 1);
        jit.make("TARGET_SEQ_LEN_BLOCK_SIZE", get_target_seq_len_block_size());
        jit.make("SLIDING_WINDOW_SIZE", desc->sliding_window);

        // int64_t target_seq_len = 1;
        // if (!params.is_dynamic()) {
        //     target_seq_len = get_aligned_seq_len(params, PagedAttentionStage::PREFILL);
        // }
        // jit.make("TARGET_SEQ_LEN", target_seq_len);
        jit.make("IS_KV_COMPRESSED", 0);

        if (desc->has_token_type_ids) {
            jit.make("HAS_TOKEN_TYPE_IDS", 1);
        }

        if (desc->has_sink_input) {
            const auto& sink_layout = params.input_layouts[PagedAttentionInputIdx::SINKS];
            jit.make("SINK_DATA_T", to_ocl_type(sink_layout.data_type));
            jit.make("HAS_SINK_INPUT", 1);
        }

        return jit;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            auto& wgs = kd.params.workGroups;
            auto& scalars = kd.params.scalars;
            auto desc = params.typed_desc<paged_attention>();
            auto* rtp = static_cast<PagedAttentionRuntimeParams*>(rt_params);
            const size_t heads_num = desc->heads_num;
            const size_t head_size = desc->v_head_size;

            const size_t sg_num_scale = get_sg_number_scale_factor(params.get_device_info(), head_size, SDPAStage::MULTI_TOKENS);

            wgs.global = {heads_num, ceil_div(rtp->paged_attention_aligned_seq_len, get_target_seq_len_block_size()), head_size * sg_num_scale};
            wgs.local = {1, 1, head_size * sg_num_scale};

            scalars.resize(1);
            scalars[0].t = ScalarDescriptor::Types::UINT32;
            scalars[0].v.u32 = static_cast<uint32_t>(align_to(rtp->max_context_len, rtp->sdpa_opt_seq_len_partition_size));
        }};
    }
};

}  // namespace

class PagedAttentionOptImpl : public SDPAImplBase {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::PagedAttentionOptImpl)

    // Dispatch (e.g. PREFILL vs MIXED stage) is decided by reading past_lens/subsequence_begins contents
    bool supports_replay() const override {
        return false;
    }

    Stage::Ptr kv_cache_update = make_stage<KVCacheUpdateGenerator>();
    Stage::Ptr pa_single_token = make_stage<PagedAttentionGeneratorSingleToken>();
    Stage::Ptr pa_gqa_single_token = make_stage<PagedAttentionGeneratorGQASingleToken>();
    Stage::Ptr pa_single_token_finalization = make_stage<PagedAttentionGeneratorSingleTokenFinalization>();
    Stage::Ptr pa_multi_token = make_stage<PagedAttentionGeneratorMultiTokens>();
    Stage::Ptr pa_small_q = make_stage<PagedAttentionGeneratorSmallQ>();
    Stage::Ptr pa_gqa_multi_token_fallback = make_stage<PagedAttentionGeneratorGQAMultiTokensFallback>();
    Stage::Ptr pa_multi_token_finalization = make_stage<PagedAttentionGeneratorMultiTokensFinalization>();
    Stage::Ptr pa_sdpa_opt = make_stage<PagedAttentionSDPAOptGeneratorMultiToken>();
    Stage::Ptr kv_cache_rotate = make_stage<KVCacheRotateGenerator>();
    Stage::Ptr pa_scores_calc = make_stage<PagedAttentionGeneratorScoresCalculation>();
    Stage::Ptr pa_diversity_calc = make_stage<AdaptiveRKVDiversityGenerator>();
    // GENERATE stage alternative to pa_single_token / pa_gqa_single_token; feeds the same
    // pa_single_token_finalization. Only added when SDPAOclDecodeGenerator::supported().
    Stage::Ptr pa_sdpa_ocl_decode = make_stage<SDPAOclDecodeGenerator>();
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    // The DPAS PREFILL/MIXED kernels. Both types exist in every impl, because a loaded or cloned impl is
    // default-constructed and only gets _order (indices into _stages) back; the params ctor adds one pair
    // (choose_dpas_backend) and everything after that reads has_stage() (dpas_backend), never the environment.
    // The sdpa_ocl pair comes first so it keeps indices 13/14.
    Stage::Ptr pa_sdpa_ocl = make_stage<SDPAOclGenerator>(true);
    Stage::Ptr pa_sdpa_ocl_mixed = make_stage<SDPAOclGenerator>(false);
    Stage::Ptr pa_sdpa_micro = make_stage<SDPAMicroGenerator>(true);
    Stage::Ptr pa_sdpa_micro_mixed = make_stage<SDPAMicroGenerator>(false);
    Stage::Ptr pa_tt_bounds = make_stage<PagedAttentionGeneratorTTBounds>();
#endif

    PagedAttentionOptImpl() : SDPAImplBase(PagedAttentionOpt::get_type_info_static()) {}
    explicit PagedAttentionOptImpl(const kernel_impl_params& params) : PagedAttentionOptImpl() {
        const auto desc = params.typed_desc<paged_attention>();
        const bool has_scores_output = desc->has_scores_output();
        const bool has_rotated_blocks = desc->has_rotated_blocks;
        const bool has_adaptive_rkv = desc->has_adaptive_rkv;

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        switch (choose_dpas_backend(params)) {
        case DpasBackend::ocl:
            add_stage(pa_sdpa_ocl, params);
            add_stage(pa_sdpa_ocl_mixed, params);
            break;
        case DpasBackend::micro:
            add_stage(pa_sdpa_micro, params);
            add_stage(pa_sdpa_micro_mixed, params);
            if (pa_micro_uses_tt_bounds(*desc)) {
                add_stage(pa_tt_bounds, params);
            }
            break;
        case DpasBackend::none:
            break;
        }
#endif

        add_stage(kv_cache_update, params);
        add_stage(pa_multi_token, params);
        if (supports_gqa_multi_tokens_dpas_kernel(params)) {
            add_stage(pa_small_q, params);
        }
        if (supports_gqa_multi_tokens_fallback_kernel(params)) {
            add_stage(pa_gqa_multi_token_fallback, params);
        }
        add_stage(pa_multi_token_finalization, params);
        add_stage(pa_single_token, params);
        add_stage(pa_gqa_single_token, params);
        add_stage(pa_single_token_finalization, params);
        add_stage(pa_sdpa_opt, params);

        // supported() must be decidable from the descriptor / config / environment alone, because an
        // added stage gets COMPILED regardless of whether it is ever dispatched.
        if (SDPAOclDecodeGenerator::supported(params)) {
            add_stage(pa_sdpa_ocl_decode, params);
        }

        if (has_rotated_blocks) {
            add_stage(kv_cache_rotate, params);
        }

        if (has_scores_output) {
            add_stage(pa_scores_calc, params);
        }

        if (has_adaptive_rkv) {
            add_stage(pa_diversity_calc, params);
        }
    }

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    enum class DpasBackend{none, ocl, micro};

    // The DPAS kernel staged for a PA stage. has_stage() rather than the gate, so a loaded or cloned impl (and one
    // whose add_stage() swallowed a codegen failure) dispatches only what was actually built.
    DpasBackend dpas_backend(const PagedAttentionStage& stage) const {
        if (stage == PagedAttentionStage::PREFILL)
            return has_stage(pa_sdpa_ocl) ? DpasBackend::ocl : has_stage(pa_sdpa_micro) ? DpasBackend::micro : DpasBackend::none;
        if (stage == PagedAttentionStage::MIXED)
            return has_stage(pa_sdpa_ocl_mixed) ? DpasBackend::ocl : has_stage(pa_sdpa_micro_mixed) ? DpasBackend::micro : DpasBackend::none;
        return DpasBackend::none;
    }

    // Upstream let sdpa_micro serve MIXED with token_type_ids (bidirectional masking is implemented only in its
    // PREFILL kernel, and in MIXED neither sdpa_micro nor paged_attention_opt.cl consumes token_type_ids). Here
    // sdpa_ocl implements the mask for MIXED too, and sdpa_micro is kept off that combination -- see below.
    // TODO: implement bidirectional attention for MIXED with token_type_ids in sdpa_micro
    bool can_use_micro_sdpa_for(const kernel_impl_params& params, const PagedAttentionStage& stage) const {
        const auto backend = dpas_backend(stage);
        // Speculative decoding MIXED case is faster with the GQA multi-token kernel than with micro SDPA
        if (backend == DpasBackend::none || can_use_gqa_multi_tokens_kernel(params, stage))
            return false;
        const auto desc = params.typed_desc<paged_attention>();
        // The bidirectional image-token mask exists for PREFILL and MIXED in sdpa_ocl, but for PREFILL
        // only in sdpa_micro (sdpa_micro.cl still gates its bidir block on IS_PREFILL), so MIXED has to
        // follow the backend. GENERATE never has a DPAS stage (dpas_backend() above) and needs nothing anyway:
        // that stage is defined by one new token per subsequence, so a query's image group is the
        // query itself and the rule degenerates to plain causal.
        // The fallback this leaves -- pa_multi_token / paged_attention_opt.cl -- has NO token_type_ids
        // support at all and silently applies a plain causal mask; update_rt_params() logs when that
        // combination is actually dispatched.
        if (desc->has_token_type_ids && stage != PagedAttentionStage::PREFILL && backend == DpasBackend::micro)
            return false;
        // sdpa_micro's MIXED variant reads the K cache d-major (problem_kq.A.layout = N, ldk =
        // block_size, plus a K0 pointer pre-compensation for micro's Layout::N A-offset), so it
        // cannot read a token-major cache. PREFILL is unaffected: it reads the contiguous KEY input,
        // not the cache. Fall back to pa_multi_token for MIXED, which shares the (already
        // token-major-aware) K load in paged_attention_opt.cl -- for the uncompressed / BY_TOKEN
        // page of k_token_major() only. The token-major BY_CHANNEL page is rejected below.
        if (stage == PagedAttentionStage::MIXED && backend == DpasBackend::micro && get_k_token_major(params))
            return false;
        // sdpa_ocl's MIXED cache dequant needs the data region to be a plain [block_size, row] tile
        // with its comp appended AFTER it. Three layouts satisfy that:
        //   i8 BY_TOKEN     comp is two trailing per-token f16 arrays.
        //   i8 BY_CHANNEL   only under paged_attention::k_by_channel_token_major_for()'s staging switch
        //                   and where by_channel_token_major_readable() allows the page; it relays the
        //                   per-column comp to a trailing per-channel array. UPSTREAM
        //                   BY_CHANNEL keeps a (scale, zp) pair inline at the end of every column and
        //                   is d-major, so the reader would take both the data and the comp from the
        //                   wrong offsets.
        //   u4 BY_CHANNEL   the same switch, which additionally re-packs K two CHANNELS per byte and
        //                   moves V's inline per-row comp to a trailing per-token array. Upstream INT4
        //                   is d-major with two TOKENS per K byte and V's comp inside each row.
        // i4 and INT4 BY_TOKEN never do -- the predicate rejects both -- and neither exists in practice
        // (execution_config.cpp asserts against 4-bit BY_TOKEN keys and auto-selects u4). Anything left
        // goes to pa_multi_token, which handles every layout. The mixed kernel still COMPILES for the
        // rejected cases (IS_PA_KV_COMPRESSED is keyed on the cache data type, because
        // PagedAttentionOptImpl's ctor add_stage()s prefill AND mixed) -- it just must not dispatch.
        if (stage == PagedAttentionStage::MIXED && get_kv_compressed(params)) {
            const bool by_channel_tm = is_by_channel_tm_page(params);
            if (backend == DpasBackend::micro) {
                // The check is about the page, not the kernel: sdpa_micro reads K d-major (see above),
                // so it must not see the token-major BY_CHANNEL page either.
                if (by_channel_tm)
                    return false;
            } else {
                const bool int4 = data_type_traits::is_i4_u4(params.get_program().get_config().get_kv_cache_precision());
                // int4 has no d-major reader here at all, so it needs the switch unconditionally; i8 only
                // needs it in BY_CHANNEL, since BY_TOKEN is already the layout this kernel reads.
                if (int4 ? !by_channel_tm : (desc->is_key_by_channel && !by_channel_tm))
                    return false;
            }
        }
        return true;
    }

    // Which DPAS kernel serves PREFILL/MIXED of this op, decided once per impl from the descriptor, config,
    // environment and device -- never per shape -- and remembered only as the staged pair (dpas_backend()).
    // paged_attention::by_channel_token_major_readable() replays the shared checks and the sdpa_ocl branch that do
    // not depend on the K page (the GENERATE half is SDPAOclDecodeGenerator::supported()); change them together.
    static DpasBackend choose_dpas_backend(const kernel_impl_params& params) {
        auto& engine = params.get_program().get_engine();
        const auto& info = params.get_device_info();
        const auto desc = params.typed_desc<paged_attention>();

        // Knob (OV_GPU_ENABLE_SDPA_MICRO=0): force PagedAttention onto the OCL sdpa_opt path
        // instead of the oneDNN-derived micro kernel, for accuracy A/B without rebuilding.
        if (!params.get_program().get_config().get_enable_sdpa_micro()) {
            GPU_DEBUG_TRACE_DETAIL << "[GPU] PA micro SDPA kernel DISABLED via OV_GPU_ENABLE_SDPA_MICRO=0; "
                                      "falling back to OCL paged_attention/sdpa_opt kernel.\n";
            return DpasBackend::none;
        }

        if (params.get_device_info().supports_immad) {
            const auto supports_microkernels = cldnn::query_microkernels_supported(engine, params.get_program().get_config());
            if (info.arch < gpu_arch::xe_hpg || !supports_microkernels) {
                return DpasBackend::none;
            }
        } else {
            return DpasBackend::none;
        }

        ov::Dimension head_num = desc->heads_num;
        ov::Dimension kv_heads_num = desc->kv_heads_num;

        // supposed k_heads_num==v_heads_num?
        if (head_num.is_dynamic() || kv_heads_num.is_dynamic()) {
            return DpasBackend::none;
        }

        if (desc->k_head_size > 512 || desc->v_head_size > 512) {
            return DpasBackend::none;
        }

        if (desc->has_scores_output() || desc->has_score_aggregation) {
            return DpasBackend::none;
        }

        if (desc->has_alibi) {
            return DpasBackend::none;
        }

        // Disable micro SDPA for INT4 BY_TOKEN due to accuracy issues
        const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
        if (data_type_traits::is_i4_u4(kv_cache_dt) && !desc->is_key_by_channel) {
            return DpasBackend::none;
        }

        // TEMP(S9): xe_hpg only. An op sdpa_ocl refuses (SDPAOclGenerator::supported(), i.e. its tier is not ready) keeps
        // the sdpa_micro lane below instead of the opt kernels, exactly as with TEST_USE_SDPA_OCL_HPG off. Remove at the
        // default flip (docs "no cross-lane fallback"). The per-dispatch gate can_use_micro_sdpa_for() is not touched.
        if (cldnn::paged_attention::sdpa_ocl_selected(info) && (info.arch != gpu_arch::xe_hpg || SDPAOclGenerator::supported(params))) {
            if (!SDPAOclGenerator::supported(params)) {
                return DpasBackend::none;
            }
            // sdpa_ocl takes the KQ contraction depth from k_head_size and the S*V value split from v_head_size
            // independently, so it only needs a tiling to exist for the pair.
            //
            // This is not just an optimisation. The token-major BY_CHANNEL K page, which pa_multi_token (the
            // MIXED fallback) reads d-major, is only created when paged_attention::by_channel_token_major_readable()
            // replays this check, so a pair rejected here costs the model that page (and its speed) --
            // mismatching the two gave NaN, the k_head_size != v_head_size bug this gate used to cause.
            if (desc->k_head_size != desc->v_head_size && !SDPAOclGenerator::supports_head_sizes(info.arch, desc->k_head_size, desc->v_head_size)) {
                return DpasBackend::none;
            }
            return DpasBackend::ocl;
        }

        // sdpa_micro derives both of its ugemm packages from one d_max, so it needs the two head sizes to be equal.
        if (desc->k_head_size != desc->v_head_size) {
            return DpasBackend::none;
        }
        // WA: Disable micro SDPA on xe3p due to oneDNN micro-kernel accuracy / determinism
        // issues (inf/nan, run-to-run nondeterminism in the generated systolic ugemm).
        if (info.arch == gpu_arch::xe3p) {
            return DpasBackend::none;
        }
        // sdpa_micro.cl loads Q as packed halves and stores half output, so an f32 query (f32 inference precision)
        // would be read wrong. Its codegen happens to reject f32 today ("No matching kernel", swallowed by
        // add_stage), which is not a guarantee.
        if (params.get_input_layout(PagedAttentionInputIdx::QUERY).data_type != ov::element::f16 || params.get_output_layout(0).data_type != ov::element::f16) {
            return DpasBackend::none;
        }
        return DpasBackend::micro;
    }

    static size_t get_micro_tile_qsize(KernelData& kernel_data) {
        OPENVINO_ASSERT(!kernel_data.micro_kernels.empty(), "[GPU] Invalid kernels passed to get_tile_qsize() function");

        const auto& gemms = kernel_data.micro_kernels;
        const auto wg_tile_q = gemms[0]->p.getSetting("wg_tile_n");
        return wg_tile_q;
    }

    size_t get_query_block_size(const kernel_impl_params& params, const PagedAttentionStage& stage, const bool use_micro_sdpa) const {
        const auto default_block_size = 16;
        if (use_micro_sdpa) {
            // The sdpa_ocl value solves a tiling for the device, so it must not be asked for on the sdpa_micro lane.
            const auto backend = dpas_backend(stage);
            if (backend == DpasBackend::ocl)
                return SDPAOclGenerator::get_query_block_size(params, stage == PagedAttentionStage::PREFILL);
            if (backend == DpasBackend::micro)
                return get_micro_tile_qsize(stage == PagedAttentionStage::PREFILL ? pa_sdpa_micro->kd : pa_sdpa_micro_mixed->kd);
        }
        return default_block_size;
    }
#else
    size_t get_query_block_size(const kernel_impl_params& params, const PagedAttentionStage& stage, const bool use_micro_sdpa) const {
        const auto default_block_size = 16;
        return default_block_size;
    }
#endif

    void update_rt_params(const primitive_inst& instance) override {
        update_stages_flags(instance);
        const auto& params = *instance.get_impl_params();
        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<PagedAttentionRuntimeParams>();
        }
        auto* rt_params = static_cast<PagedAttentionRuntimeParams*>(m_rt_params.get());
        const auto& desc = params.typed_desc<paged_attention>();

        auto stage = get_paged_attention_stage(params);
        rt_params->max_context_len = get_max_context_len(params);
        rt_params->stage = stage;

        // Diagnostic: what the stage classifier actually saw. Two things are worth reading out.
        //
        // (1) past_lens[0] against the query length, which is what decides how much of a MIXED
        //     kernel's key range is CACHED context versus this iteration's NEW tokens -- i.e. how much
        //     sdpa_ocl's PA_CUR_KV_F16 split can win (and how much sdpa_micro was already winning by
        //     doing the same split).
        // (2) past_lens_shape[0] against mem_lock::size(). get_paged_attention_stage() scans the
        //     LATTER, which is _mem->size()/sizeof(T) -- the ALLOCATED element count, not the logical
        //     sequence count -- so if they differ, a stale entry past the last real sequence can turn
        //     a plain prefill (every real past_len == 0) into a MIXED dispatch.
        // Delete once the MIXED-stage tuning is done.
#ifndef SDPA_OCL_NO_GETENV  // TEMP(ttft32), see sdpa_ocl_utils.hpp
        if (std::getenv("SDPA_OCL_TRACE_STAGE") != nullptr && !params.is_dynamic()) {
            static const char* const kStageName[] = {"GENERATE", "PREFILL", "MIXED", "UNKNOWN"};
            const auto& q_ps = params.get_input_layout(PagedAttentionInputIdx::QUERY).get_partial_shape();
            const auto& pl_ps = params.get_input_layout(PagedAttentionInputIdx::PAST_LENS).get_partial_shape();
            std::ostringstream os;
            os << "[pa_stage] " << kStageName[static_cast<size_t>(stage)] << " q_tokens=" << q_ps[0] << " max_context_len=" << rt_params->max_context_len
               << " past_lens_shape=" << pl_ps[0];
            const auto& mem_deps = params.memory_deps;
            if (mem_deps.count(PagedAttentionInputIdx::PAST_LENS) != 0) {
                mem_lock<int32_t, mem_lock_type::read> pl(mem_deps.at(PagedAttentionInputIdx::PAST_LENS), *params.strm);
                os << " past_lens_alloc=" << pl.size() << " past_lens=[";
                for (size_t i = 0; i < std::min<size_t>(pl.size(), 8); i++)
                    os << (i ? "," : "") << pl[i];
                os << (pl.size() > 8 ? ",...]" : "]");
            }
            if (mem_deps.count(PagedAttentionInputIdx::SUBSEQUENCE_BEGINS) != 0) {
                mem_lock<int32_t, mem_lock_type::read> sb(mem_deps.at(PagedAttentionInputIdx::SUBSEQUENCE_BEGINS), *params.strm);
                os << " subseq_len=[";
                for (size_t i = 0; i + 1 < std::min<size_t>(sb.size(), 9); i++)
                    os << (i ? "," : "") << (sb[i + 1] - sb[i]);
                os << "]";
            }
            std::cerr << os.str() << std::endl;
        }
#endif

        rt_params->partition_size = get_partitioning_size(params, desc->v_head_size, rt_params->stage);

        auto effective_context_len = rt_params->max_context_len;
        // scores_output is only used in SnapKV path, and it doesn't yet handle the SWA block skip offset
        const bool swa_partitions = rt_params->stage == PagedAttentionStage::GENERATE || rt_params->stage == PagedAttentionStage::MIXED;
        if (desc->sliding_window > 0 && swa_partitions && !desc->has_scores_output()) {
            // The window straddles one extra block when the length is not block-aligned:
            //     aligned      |####|####|####|      3 blocks
            //     unaligned      |##|####|####|##|   4 blocks
            // num_of_partitions is shared by the batch, so size it for the unaligned case. In MIXED every token of a
            // subsequence starts at the window of its first token, which adds up to the subsequence length.
            const size_t extra_tokens = rt_params->stage == PagedAttentionStage::MIXED ? get_max_subsequence_len(params) : 0;
            const auto total_blocks = ceil_div(rt_params->max_context_len, paged_attention_block_size);
            const auto max_window_blocks = ceil_div(desc->sliding_window + extra_tokens, paged_attention_block_size) + 1;
            effective_context_len = std::min(total_blocks, max_window_blocks) * paged_attention_block_size;
        }
        rt_params->num_of_partitions = ceil_div(effective_context_len, rt_params->partition_size);

        if ((rt_params->stage == PagedAttentionStage::PREFILL || rt_params->stage == PagedAttentionStage::MIXED) && !params.is_dynamic()) {
            rt_params->paged_attention_aligned_seq_len = static_cast<size_t>(get_aligned_seq_len(params, rt_params->stage));
        }

        rt_params->sdpa_opt_seq_len_partition_size = get_seq_len_partition_size(params.get_device_info(), desc->v_head_size, SDPAStage::MULTI_TOKENS);

        if (desc->has_score_aggregation) {
            const auto& input_mem = params.memory_deps;
            const auto score_aggregation = input_mem.at(PagedAttentionInputIdx::SCORE_AGGREGATION);
            mem_lock<int32_t, mem_lock_type::read> score_aggregation_mem_lock(score_aggregation, *params.strm);

            auto total_tokens_num = 0;
            for (size_t i = 0; i < score_aggregation_mem_lock.size(); i++) {
                total_tokens_num += score_aggregation_mem_lock[i];
            }
            rt_params->paged_attention_snap_kv_tokens = total_tokens_num;
        } else {
            rt_params->paged_attention_snap_kv_tokens = 0;
        }

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        rt_params->use_micro_sdpa = can_use_micro_sdpa_for(params, rt_params->stage);
#else
        rt_params->use_micro_sdpa = false;
#endif

        // Only sdpa_ocl / sdpa_micro implement the bidirectional image-token mask; the MIXED fallback
        // (pa_multi_token -> paged_attention_opt.cl) has no token_type_ids support at all and returns a
        // plain causal result with no other signal. Reachable on a non-DPAS device, on the sdpa_micro lane
        // (pre-Xe2 XMX or TEST_USE_SDPA_OCL=0), in a build without micro kernels, and for the KV-compression
        // layouts can_use_micro_sdpa_for() rejects. The
        // buffer count matters because has_token_type_ids is a COMPILE-time flag over a possibly
        // dynamic shape while "[B_token | 0]" makes an empty tensor legal and harmless. layout::count()
        // throws on a dynamic layout, hence the is_dynamic() guard first (same order as
        // sdpa_ocl_token_type_ids_count()).
        if (rt_params->stage == PagedAttentionStage::MIXED && desc->has_token_type_ids && !rt_params->use_micro_sdpa && !params.is_dynamic() &&
            params.input_layouts.size() > static_cast<size_t>(PagedAttentionInputIdx::TOKEN_TYPE_IDS) &&
            params.input_layouts[PagedAttentionInputIdx::TOKEN_TYPE_IDS].count() > 0) {
            GPU_DEBUG_LOG << "paged_attention: MIXED with non-empty token_type_ids fell back to pa_multi_token, which "
                             "ignores it -- the bidirectional image-token mask will NOT be applied to this step\n";
        }

        rt_params->query_block_size = get_query_block_size(params, rt_params->stage, rt_params->use_micro_sdpa);
#ifdef ENABLE_ONEDNN_FOR_GPU
        rt_params->pair_query_blocks = rt_params->use_micro_sdpa && rt_params->stage == PagedAttentionStage::PREFILL &&
                                       dpas_backend(PagedAttentionStage::PREFILL) == DpasBackend::ocl && SDPAOclGenerator::uses_hpg_pa_prefill(params);
#endif

        // has_stage() rather than supported() alone: the stage is only compiled when the ctor saw
        // the same predicate, and dispatching an unbuilt stage would crash.
        rt_params->use_ocl_decode = rt_params->stage == PagedAttentionStage::GENERATE && has_stage(pa_sdpa_ocl_decode);

        rt_params->gqa_multi_tokens_kernel = GQAMultiTokensKernel::NONE;
        if (rt_params->stage == PagedAttentionStage::GENERATE && !rt_params->use_ocl_decode) {
            if (desc->has_sink_input) {
                rt_params->use_gqa_kernel = false;
            } else {
                rt_params->use_gqa_kernel = can_use_gqa_kernel(params, PagedAttentionStage::GENERATE, rt_params->max_context_len);
            }
        } else if (rt_params->stage == PagedAttentionStage::MIXED && !rt_params->use_micro_sdpa) {
            rt_params->gqa_multi_tokens_kernel = select_gqa_multi_tokens_kernel(params, rt_params->stage);
            rt_params->use_gqa_kernel = rt_params->gqa_multi_tokens_kernel != GQAMultiTokensKernel::NONE;
        } else {
            rt_params->use_gqa_kernel = false;
        }

        // The token-major BY_CHANNEL K page has two readers here: sdpa_ocl for MIXED and sdpa_ocl_decode
        // for GENERATE. transformations_pipeline.cpp only creates it when
        // paged_attention::by_channel_token_major_readable() promises both get chosen; if a gate refused
        // anyway (the two drifted apart, or add_stage() swallowed a decode codegen failure), the d-major
        // fallback would silently return garbage, so stop here instead.
        if (is_by_channel_tm_page(params)) {
#ifdef ENABLE_ONEDNN_FOR_GPU
            const bool mixed_reads_page = rt_params->use_micro_sdpa && dpas_backend(PagedAttentionStage::MIXED) == DpasBackend::ocl;
#else
            const bool mixed_reads_page = false;
#endif
            const bool generate_ok = rt_params->stage != PagedAttentionStage::GENERATE || rt_params->use_ocl_decode;
            const bool mixed_ok = rt_params->stage != PagedAttentionStage::MIXED || mixed_reads_page;
            OPENVINO_ASSERT(generate_ok && mixed_ok && !desc->has_adaptive_rkv,
                            "[GPU] paged_attention ",
                            desc->id,
                            ": the i8/u4 BY_CHANNEL K cache is token-major, but the ",
                            rt_params->stage == PagedAttentionStage::GENERATE ? "GENERATE" : "MIXED/R-KV",
                            " reader chosen for it reads the page d-major. paged_attention::by_channel_token_major_readable() "
                            "and the reader gates disagree.");
        }
    }

    Stage::Ptr& get_gqa_multi_token_stage(GQAMultiTokensKernel kernel) {
        switch (kernel) {
        case GQAMultiTokensKernel::SMALL_Q:
            return pa_small_q;
        case GQAMultiTokensKernel::FALLBACK:
            return pa_gqa_multi_token_fallback;
        default:
            OPENVINO_THROW("[GPU] Unexpected GQA multi-token kernel for PagedAttention");
        }
    }

    // update impl_parameter and rt_parameter
    void update(primitive_inst& inst, const kernel_impl_params& impl_params) override {
        SDPAImplBase::update(inst, impl_params);
        update_rt_params(inst);
    }

    event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        const auto& params = *instance.get_impl_params();
        const auto desc = params.typed_desc<paged_attention>();
        const bool has_scores_output = desc->has_scores_output();
        const bool has_rotated_blocks = desc->has_rotated_blocks;
        const bool has_adaptive_rkv = desc->has_adaptive_rkv;

        update_stages_flags(instance);
        kernel_dump_info.clear_entries();
        auto* rt_params = static_cast<PagedAttentionRuntimeParams*>(m_rt_params.get());
        assert(rt_params != nullptr);
        prepare_internal_buffers(static_cast<paged_attention_inst&>(instance),
                                 rt_params->stage,
                                 rt_params->use_micro_sdpa,
                                 rt_params->query_block_size,
                                 rt_params->pair_query_blocks);
        std::vector<event::ptr> res_event = events;
        if (desc->write_kv_cache) {
            if (has_rotated_blocks) {
                const auto& rotated_block_indices_input = params.get_input_layout(PagedAttentionInputIdx::ROTATED_BLOCK_INDICES);
                if (rotated_block_indices_input.get_partial_shape()[0].get_length() > 0) {
                    res_event = {execute_stage(res_event, instance, kv_cache_rotate)};
                }
            }
            res_event = {execute_stage(res_event, instance, kv_cache_update)};
        }

        if (rt_params->stage == PagedAttentionStage::PREFILL) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
            if (rt_params->use_micro_sdpa) {
                const bool prefill_uses_micro = dpas_backend(PagedAttentionStage::PREFILL) == DpasBackend::micro;
                auto& prefill_stage = prefill_uses_micro ? pa_sdpa_micro : pa_sdpa_ocl;
                if (prefill_uses_micro && pa_micro_uses_tt_bounds(*desc)) {
                    res_event = {execute_stage(res_event, instance, pa_tt_bounds)};
                }
                res_event = {execute_stage(res_event, instance, prefill_stage)};
            } else
#endif
            {
                res_event = {execute_stage(res_event, instance, pa_sdpa_opt)};
            }
        } else if (rt_params->stage == PagedAttentionStage::GENERATE || rt_params->stage == PagedAttentionStage::MIXED) {
            const auto multi_tokens_mode = rt_params->stage == PagedAttentionStage::MIXED;
            auto num_of_partitions = rt_params->num_of_partitions;
            if (rt_params->use_ocl_decode) {
                // GENERATE only (set in update_rt_params); writes the same per-partition
                // intermediates, so the finalization below still applies.
                res_event = {execute_stage(res_event, instance, pa_sdpa_ocl_decode)};
            } else if (rt_params->use_gqa_kernel && !rt_params->use_micro_sdpa) {
                res_event = {execute_stage(res_event,
                                           instance,
                                           multi_tokens_mode ? get_gqa_multi_token_stage(rt_params->gqa_multi_tokens_kernel) : pa_gqa_single_token)};
            } else {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
                if (multi_tokens_mode && rt_params->use_micro_sdpa) {
                    const bool mixed_uses_micro = dpas_backend(PagedAttentionStage::MIXED) == DpasBackend::micro;
                    auto& mixed_stage = mixed_uses_micro ? pa_sdpa_micro_mixed : pa_sdpa_ocl_mixed;
                    if (mixed_uses_micro && pa_micro_uses_tt_bounds(*desc)) {
                        res_event = {execute_stage(res_event, instance, pa_tt_bounds)};
                    }
                    res_event = {execute_stage(res_event, instance, mixed_stage)};
                } else
#endif
                {
                    res_event = {execute_stage(res_event, instance, multi_tokens_mode ? pa_multi_token : pa_single_token)};
                }
            }
            if (num_of_partitions > 1 && !rt_params->use_micro_sdpa) {
                res_event = {execute_stage(res_event, instance, multi_tokens_mode ? pa_multi_token_finalization : pa_single_token_finalization)};
            }
        }

        if (has_scores_output) {
            res_event = {execute_stage(res_event, instance, pa_scores_calc)};
        }

        if (has_adaptive_rkv) {
            // Check layout to see if evictable_sizes has data before executing diversity kernel
            const auto& evictable_sizes_layout = params.get_input_layout(PagedAttentionInputIdx::ADAPTIVE_RKV_EVICTABLE_SIZES);
            if (evictable_sizes_layout.count() > 0) {
                res_event = {execute_stage(res_event, instance, pa_diversity_calc)};
            }
        }

        return res_event[0];
    }

    bool requires_update(primitive_inst& inst, const kernel_impl_params& impl_params) const override {
        const auto stage = get_paged_attention_stage(impl_params);

        // In case of MIXED mode execution Paged Attention may require dispatch data update and internal
        // buffers reallocation even if the input shapes haven't been changed. Therefore, check the current execution
        // mode and update parameters if needed
        return stage == PagedAttentionStage::MIXED;
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& params) const override {
        /*
         * Internal buffers allocation owners and users (numbers represent unique buffers names,
         * not the real indexes in _intermediates_memory structure):
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | Stage                                                      | Allocates & uses      | Reuses             |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | KV_CACHE_UPDATE                                            | [0, 1, 2]             |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | SDPA (1st token)                                           |                       | [0, 1, 2]          |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | PA_SDPA (2nd+ token)                                       | [5, 6, 7]             |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | PA_SDPA (mixed mode)                                       | [5, 6, 7, 8]          |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | SDPA (1st token) + scores output                           |                       | [0, 1, 2, 3, 4]    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | PA_SDPA (2nd+ token) + scores output                       | [3, 4, 5, 6, 7]       |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | PA_SDPA (mixed mode) + scores output                       | [3, 4, 5, 6, 7, 8]    |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | SDPA (1st token) + scores output aggregation               |                       | [0, 1, 2, 3, 4, 5] |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | PA_SDPA (2nd+ token) + scores output aggregation           | [3, 4, 5, 6, 7, 8]    |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | PA_SDPA (mixed mode) + scores output aggregation           | [3, 4, 5, 6, 7, 8, 9] |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | SDPA (1st token, micro-kernel)                             | [last (8/9/10)]       |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | Adaptive RKV Diversity (scores output)                     | [8, 9, 10, 11]        |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         * | Adaptive RKV Diversity (scores output + aggregation)       | [9, 10, 11, 12]       |                    |
         * +------------------------------------------------------------+-----------------------+--------------------+
         *
         * Description:
         * 0, 1, 2    - Buffers used for proper blocks distribution for kv_cache_update and
         *              sdpa_opt (1st token calculation) block configuration over target_seq_len dimension.
         *              Filled in paged_attention_inst::on_execute() call.
         * 3, 4       - Optional buffers used for PA scores output calculation, storing intermediate
         *              softmax values by partitions (filled in PA/SDPA kernels) and sequence length offsets
         *              for each subsequence (filled in paged_attention_inst::on_execute() call).
         * 5, 6, 7    - Used for 2nd+ PA calculation (for softmax exp_sums, max_logits, and intermediate output).
         *              Filled in PA/SDPA kernels.
         * 8          - Optional buffer used for mixed PA execution mode, mapping gws idx to subsequence id.
         *              Filled in paged_attention_inst::on_execute() call.
         * 8-11/9-12  - Optional buffers for Adaptive RKV diversity calculation (similarity_matrix,
         *              aggregated_similarities, row_means, block_sums). Allocated when has_adaptive_rkv=true,
         *              regardless of stage. Actual kernel execution determined at runtime by evictable_sizes.
         *              Index range depends on score_aggregation: without=[8-11], with=[9-12].
         *              Filled in pa_diversity_calc kernel.
         * last       - Used for defining query block index for the currently processing subsequence and mapping
         *              gws index to subsequence idx. Values stored in pairs like:
         *              [block_idx0, subsequence_idx0, block_idx1, subsequence_idx0, ..., block_idx0, subsequence_idx1].
         *              Filled in paged_attention_inst::on_execute() call for sdpa-micro kernel only.
         */

        std::vector<BufferDescriptor> internal_buffers;
        const auto desc = params.typed_desc<paged_attention>();
        const auto indexes_dt = ov::element::u8;
        const auto element_size = 4;  // 4 bytes
        const int64_t target_seq_len_block_size = 16;

        auto stage = PagedAttentionStage::UNKNOWN;
        size_t partition_size = 256;
        size_t num_of_partitions = 1;
        auto* rt_params = static_cast<PagedAttentionRuntimeParams*>(m_rt_params.get());
        if (rt_params != nullptr && rt_params->num_of_partitions != 0) {
            stage = rt_params->stage;
            partition_size = rt_params->partition_size;
            num_of_partitions = rt_params->num_of_partitions;
        } else {
            stage = get_paged_attention_stage(params);
            partition_size = get_partitioning_size(params, desc->v_head_size, stage);
            const auto max_context_len = get_max_context_len(params);
            num_of_partitions = ceil_div(max_context_len, partition_size);
        }
        bool can_use_micro_sdpa = false;
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // Keep internal buffer layout decision aligned with execute() path.
        // If runtime params are already prepared, they are the source of truth.
        if (rt_params != nullptr && rt_params->num_of_partitions != 0) {
            can_use_micro_sdpa = rt_params->use_micro_sdpa;
        } else {
            can_use_micro_sdpa = can_use_micro_sdpa_for(params, stage);
        }
#endif
        GPU_DEBUG_TRACE_DETAIL << "get_internal_buffer_descs: stage = " << static_cast<size_t>(stage) << std::endl;
        int64_t paged_attention_aligned_seq_len = -1;
        if (!params.is_dynamic()) {
            auto block_size = get_query_block_size(params, stage, can_use_micro_sdpa);
            paged_attention_aligned_seq_len = get_aligned_seq_len(params, stage, block_size);
        }
        const auto target_seq_len = std::max<int64_t>(paged_attention_aligned_seq_len, 1);
        const auto indexes_buf_size = static_cast<int64_t>(ceil_div(target_seq_len, target_seq_len_block_size)) * element_size;

        const bool lockable = true;
        const bool not_shareable = false;
        internal_buffers.emplace_back(indexes_buf_size, indexes_dt, lockable, not_shareable);  // 0
        internal_buffers.emplace_back(indexes_buf_size, indexes_dt, lockable, not_shareable);  // 1
        internal_buffers.emplace_back(indexes_buf_size, indexes_dt, lockable, not_shareable);  // 2

        const auto& input = params.input_layouts[0];
        const int64_t total_tokens = input.get_partial_shape()[0].get_length();

        auto buf_elements_count = static_cast<int64_t>(total_tokens * desc->heads_num * num_of_partitions);
        auto tmp_out_elements_count = static_cast<int64_t>(total_tokens * desc->heads_num * desc->v_head_size * num_of_partitions);

        const bool has_scores_output = desc->has_scores_output();
        if (has_scores_output) {
            const auto& past_lens = params.input_layouts[PagedAttentionInputIdx::PAST_LENS];
            auto subsequences_number = past_lens.get_partial_shape()[0].get_length();

            auto get_snap_kv_tokens = [&](bool has_score_aggregation) {
                const auto& input_mem = params.memory_deps;
                auto paged_attention_snap_kv_tokens = 0;
                if (has_score_aggregation) {
                    const auto score_aggregation = input_mem.at(PagedAttentionInputIdx::SCORE_AGGREGATION);
                    mem_lock<int32_t, mem_lock_type::read> score_aggregation_mem_lock(score_aggregation, *params.strm);

                    auto total_tokens_num = 0;
                    for (size_t i = 0; i < score_aggregation_mem_lock.size(); i++) {
                        total_tokens_num += score_aggregation_mem_lock[i];
                    }
                    paged_attention_snap_kv_tokens = total_tokens_num;
                }
                return paged_attention_snap_kv_tokens;
            };

            size_t snap_kv_tokens = 0;
            if (rt_params) {
                snap_kv_tokens = rt_params->paged_attention_snap_kv_tokens;
            } else {
                snap_kv_tokens = get_snap_kv_tokens(desc->has_score_aggregation);
            }
            auto tokens_number = desc->has_score_aggregation ? snap_kv_tokens : subsequences_number;
            auto softmax_buf_elements_count = static_cast<int64_t>(tokens_number * desc->heads_num * num_of_partitions * partition_size) * element_size;

            // Softmax intermediate output
            internal_buffers.emplace_back(softmax_buf_elements_count, indexes_dt);  // 3
            // Precalculated accumulated sequence length offsets for each subsequence
            internal_buffers.emplace_back(subsequences_number * element_size, indexes_dt, lockable, not_shareable);  // 4

            if (desc->has_score_aggregation) {
                // Cumulative window size sum buffer
                internal_buffers.emplace_back((subsequences_number + 1) * element_size, indexes_dt, lockable, not_shareable);  // 5
            }

            if (stage == PagedAttentionStage::PREFILL) {
                // Recalculate buf_size as in case of PREFILL stage it's not needed to allocate buffer per each input token
                buf_elements_count = tokens_number * static_cast<int64_t>(desc->heads_num) * num_of_partitions;

                // Intermediate tmp output buffer is not used for PREFILL stage
                tmp_out_elements_count = get_element_size(softmax_accumulator_type);
            }
        }

        // PREFILL stage without scores_output doesn't require additional buffers for softmax, exp_sums and max_logits.
        // GENERATE/MIXED stages require additional buffers for softmax, exp_sums and max_logits.
        if (!can_use_micro_sdpa && (stage != PagedAttentionStage::PREFILL || has_scores_output)) {
            internal_buffers.emplace_back(buf_elements_count * element_size, indexes_dt);      // 5: softmax exp_sums
            internal_buffers.emplace_back(buf_elements_count * element_size, indexes_dt);      // 6: softmax max_logits
            internal_buffers.emplace_back(tmp_out_elements_count * element_size, indexes_dt);  // 7: intermediate output
        }

        const auto multi_tokens_mode = stage == PagedAttentionStage::MIXED;
        if (multi_tokens_mode && !can_use_micro_sdpa) {
            internal_buffers.emplace_back(total_tokens, softmax_accumulator_type, lockable, not_shareable);  // 9
        }

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        if (can_use_micro_sdpa) {
            const auto wg_tile_q = 8;  // This is set as the minimum size of query block for sharing between sdpa_micro_prefill and mixed.
            const auto target_seq_len = std::max(paged_attention_aligned_seq_len, static_cast<int64_t>(1));
            const auto indexes_buf_size = ceil_div(target_seq_len, wg_tile_q) * 2;
            internal_buffers.emplace_back(indexes_buf_size * 4, indexes_dt, lockable, not_shareable);
            // Only sdpa_micro reads the group bounds; sdpa_ocl consumes token_type_ids directly.
            if (pa_micro_uses_tt_bounds(*desc) && dpas_backend(stage) == DpasBackend::micro) {
                // 4: per-token [first, last] index of the token_type_ids == 1 run, filled by pa_tt_bounds.
                // Not lockable: only kernels access it, so it stays in device memory.
                internal_buffers.emplace_back(total_tokens * 2 * sizeof(int32_t), indexes_dt);
            }
        }
#endif

        // Adaptive RKV Diversity buffers (allocated when enabled, execution determined by runtime evictable_sizes)
        const bool has_adaptive_rkv = desc->has_adaptive_rkv;
        if (has_adaptive_rkv) {
            const auto& evictable_sizes_layout = params.input_layouts[PagedAttentionInputIdx::ADAPTIVE_RKV_EVICTABLE_SIZES];
            const auto batch_size = evictable_sizes_layout.get_partial_shape()[0].get_length();

            // Calculate actual buffer sizes based on runtime evictable_sizes
            size_t total_matrix_elements = 0;
            size_t total_vector_elements = 0;
            if (!params.memory_deps.empty() && params.memory_deps.count(PagedAttentionInputIdx::ADAPTIVE_RKV_EVICTABLE_SIZES) > 0) {
                const auto& evictable_sizes_mem = params.memory_deps.at(PagedAttentionInputIdx::ADAPTIVE_RKV_EVICTABLE_SIZES);
                mem_lock<int32_t, mem_lock_type::read> evictable_sizes_lock(evictable_sizes_mem, *params.strm);

                // Sum up actual sizes for each batch (dynamic allocation)
                for (size_t i = 0; i < evictable_sizes_lock.size(); i++) {
                    size_t evictable_size = static_cast<size_t>(evictable_sizes_lock[i]);
                    total_matrix_elements += evictable_size * evictable_size;
                    total_vector_elements += evictable_size;
                }
                GPU_DEBUG_TRACE_DETAIL << "Adaptive RKV: Allocating dynamic buffers - " << "matrix: " << total_matrix_elements
                                       << ", vector: " << total_vector_elements << std::endl;
            } else {
                // Fallback: use maximum size (512) if runtime values not available
                const size_t max_evictable_size = 512;
                total_matrix_elements = batch_size * max_evictable_size * max_evictable_size;
                total_vector_elements = batch_size * max_evictable_size;
                GPU_DEBUG_TRACE_DETAIL << "Adaptive RKV: Runtime sizes not available, using max=512" << std::endl;
            }

            // similarity_matrix, aggregated_similarities, row_means, block_sums
            internal_buffers.emplace_back(total_matrix_elements * sizeof(float), indexes_dt);
            internal_buffers.emplace_back(total_matrix_elements * sizeof(float), indexes_dt);
            internal_buffers.emplace_back(total_vector_elements * sizeof(float), indexes_dt);
            internal_buffers.emplace_back(total_vector_elements * sizeof(float), indexes_dt);
        }

        GPU_DEBUG_TRACE_DETAIL << "get_internal_buffer_descs: internal_buffers.size = " << internal_buffers.size() << std::endl;
        for (size_t i = 0; i < internal_buffers.size(); i++) {
            GPU_DEBUG_TRACE_DETAIL << "\tinternal_buffers[" << i << "] = " << internal_buffers[i].m_layout.to_short_string() << std::endl;
        }
        return internal_buffers;
    }

    static void prepare_internal_buffers(paged_attention_inst& instance,
                                         const PagedAttentionStage& stage,
                                         bool use_micro_sdpa,
                                         size_t query_block_size,
                                         bool pair_query_blocks) {
        const auto& desc = instance.get_impl_params()->typed_desc<paged_attention>();
        const bool has_scores_output = desc->has_scores_output();
        const bool has_score_aggregation = desc->has_score_aggregation;

        const auto required_mixed_stage_index = [&]() -> size_t {
            size_t sequential_gws_subseq_mapping_idx = 3;
            sequential_gws_subseq_mapping_idx += 3;  // exp_sums, max_logits, tmp_out
            if (has_scores_output) {
                sequential_gws_subseq_mapping_idx += 2;  // buffers 3, 4
                if (has_score_aggregation) {
                    sequential_gws_subseq_mapping_idx += 1;  // buffer 5
                }
            }
            return sequential_gws_subseq_mapping_idx;
        };

        if ((stage == PagedAttentionStage::UNKNOWN) || (stage == PagedAttentionStage::GENERATE && !has_scores_output && !use_micro_sdpa)) {
            return;
        }

        auto& stream = instance.get_network().get_stream();
        const auto past_lens_mem = instance.past_lens_memory_ptr();
        const auto subsequence_begins_mem = instance.subsequence_begins_memory_ptr();
        const auto& intermediates_memories = instance.get_intermediates_memories();
        mem_lock<int32_t, mem_lock_type::read> past_lens_mem_lock(past_lens_mem, stream);
        mem_lock<int32_t, mem_lock_type::read> subsequence_begins_mem_lock(subsequence_begins_mem, stream);
        std::unique_ptr<mem_lock<int32_t, mem_lock_type::write>> subsequence_offsets_lock = nullptr;
        std::unique_ptr<mem_lock<int32_t, mem_lock_type::write>> cumulative_window_size_sum_lock = nullptr;

        if (has_scores_output) {
            const size_t subsequence_offsets_idx = 4;

            OPENVINO_ASSERT(intermediates_memories.size() > subsequence_offsets_idx,
                            "[GPU] Unexpected number of intermediates buffers for Paged Attention for scores output calculation");

            const auto& subsequence_offsets_mem = intermediates_memories[subsequence_offsets_idx];
            subsequence_offsets_lock.reset(new mem_lock<int32_t, mem_lock_type::write>(subsequence_offsets_mem, stream));

            if (has_score_aggregation) {
                const size_t cumulative_window_size_sum_idx = 5;
                OPENVINO_ASSERT(intermediates_memories.size() > cumulative_window_size_sum_idx,
                                "[GPU] Unexpected number of intermediates buffers for Paged Attention for scores aggregation");

                auto cumulative_window_size_sum_mem = intermediates_memories[cumulative_window_size_sum_idx];
                cumulative_window_size_sum_lock.reset(new mem_lock<int32_t, mem_lock_type::write>(cumulative_window_size_sum_mem, stream));

                mem_lock<int32_t, mem_lock_type::read> score_aggregation_mem_lock(instance.score_aggregation_memory_ptr(), stream);

                // Transform window sizes to cumulative buffer for offsets precalculation
                // For example:
                // Original score aggregation buffer content: {4, 2, 1, 1}
                // Cumulative window size sum buffer content: {0, 4, 6, 7, 8}
                size_t cumulative_sum = 0;
                cumulative_window_size_sum_lock->operator[](0) = static_cast<int32_t>(cumulative_sum);
                for (size_t i = 0; i < score_aggregation_mem_lock.size(); i++) {
                    cumulative_sum += score_aggregation_mem_lock[i];
                    cumulative_window_size_sum_lock->operator[](i + 1) = static_cast<int32_t>(cumulative_sum);
                }
            }
        }

        if (stage == PagedAttentionStage::GENERATE && !use_micro_sdpa) {
            // For the generate stage it's not necessary to configure any other intermediate
            // buffers. Simply calculate the offsets and exit
            size_t subsequence_offsets_acc = 0;
            for (size_t i = 0; i < subsequence_begins_mem_lock.size() - 1; i++) {
                const auto past_len = past_lens_mem_lock[i];
                const auto seq_start = subsequence_begins_mem_lock[i];
                const auto seq_end = subsequence_begins_mem_lock[i + 1];
                const auto seq_length = seq_end - seq_start;

                if (subsequence_offsets_lock) {
                    subsequence_offsets_lock->operator[](i) = static_cast<int32_t>(subsequence_offsets_acc);
                    subsequence_offsets_acc += seq_length + past_len;
                }
            }

            return;
        }

        const auto blocks_indexes_start_idx = 0;
        const auto blocks_indexes_end_idx = 1;
        const auto blocked_gws_subseq_mapping_idx = 2;

        const auto& blocks_indexes_start_mem = intermediates_memories[blocks_indexes_start_idx];
        const auto& blocks_indexes_end_mem = intermediates_memories[blocks_indexes_end_idx];
        const auto& blocked_gws_subseq_mapping_mem = intermediates_memories[blocked_gws_subseq_mapping_idx];

        OPENVINO_ASSERT(subsequence_begins_mem->get_layout().data_type == data_types::i32);

        mem_lock<int32_t, mem_lock_type::write> blocks_indexes_start_lock(blocks_indexes_start_mem, stream);
        mem_lock<int32_t, mem_lock_type::write> blocks_indexes_end_lock(blocks_indexes_end_mem, stream);
        mem_lock<int32_t, mem_lock_type::write> blocked_gws_subseq_mapping_mem_lock(blocked_gws_subseq_mapping_mem, stream);
        std::unique_ptr<mem_lock<int32_t, mem_lock_type::write>> sequential_gws_subseq_mapping_lock = nullptr;
        std::unique_ptr<mem_lock<int32_t, mem_lock_type::write>> micro_sdpa_block_starts_and_gws_mapping_lock = nullptr;

        if (stage == PagedAttentionStage::MIXED && !use_micro_sdpa) {
            const auto sequential_gws_subseq_mapping_idx = required_mixed_stage_index();
            const auto required_intermediate_buffers = sequential_gws_subseq_mapping_idx + 1;

            OPENVINO_ASSERT(intermediates_memories.size() >= required_intermediate_buffers,
                            "[GPU] Unexpected number of intermediates buffers for Paged Attention for mixed stage: expected at least ",
                            required_intermediate_buffers,
                            ", got ",
                            intermediates_memories.size(),
                            ", scores_output=",
                            has_scores_output,
                            ", score_aggregation=",
                            has_score_aggregation,
                            ", micro_sdpa=",
                            use_micro_sdpa);

            const auto& sequential_gws_subseq_mapping_mem = intermediates_memories[sequential_gws_subseq_mapping_idx];
            sequential_gws_subseq_mapping_lock.reset(new mem_lock<int32_t, mem_lock_type::write>(sequential_gws_subseq_mapping_mem, stream));
        }

        if (use_micro_sdpa) {
            const auto memory_idx = 3;  // intermediate_idx for micro kernel
            OPENVINO_ASSERT(intermediates_memories.size() > memory_idx,
                            "[GPU] Unexpected number of intermediates buffers for Paged Attention for micro SDPA: expected at least ",
                            memory_idx + 1,
                            ", got ",
                            intermediates_memories.size(),
                            ", mixed_stage_index=",
                            required_mixed_stage_index());
            const auto& memory = intermediates_memories[memory_idx];
            micro_sdpa_block_starts_and_gws_mapping_lock.reset(new mem_lock<int32_t, mem_lock_type::write>(memory, stream));
        }

        size_t index = 0;
        size_t micro_sdpa_index = 0;
        size_t subsequence_offsets_acc = 0;
        const auto pa_block_size = static_cast<int>(paged_attention::block_size);
        for (size_t i = 0; i < subsequence_begins_mem_lock.size() - 1; i++) {
            const auto past_len = past_lens_mem_lock[i];
            const auto seq_start = subsequence_begins_mem_lock[i];
            const auto seq_end = subsequence_begins_mem_lock[i + 1];
            const auto seq_length = seq_end - seq_start;

            int32_t j = 0;
            if (past_len != 0) {
                auto block_start_pos = seq_start;
                auto empty_slots = pa_block_size - (past_len % pa_block_size);
                auto block_end_pos = seq_start + std::min(empty_slots, seq_length);

                blocks_indexes_start_lock[index] = block_start_pos;
                blocks_indexes_end_lock[index] = block_end_pos;
                blocked_gws_subseq_mapping_mem_lock[index] = static_cast<int32_t>(i);

                index++;

                auto added_slots = block_end_pos - block_start_pos;
                j += added_slots;
            }

            for (; j < seq_length; j += pa_block_size) {
                auto block_start_pos = subsequence_begins_mem_lock[i] + j;
                auto block_end_pos = std::min(block_start_pos + pa_block_size, seq_end);

                blocks_indexes_start_lock[index] = block_start_pos;
                blocks_indexes_end_lock[index] = block_end_pos;
                blocked_gws_subseq_mapping_mem_lock[index] = static_cast<int32_t>(i);

                index++;
            }

            if (micro_sdpa_block_starts_and_gws_mapping_lock) {
                const auto block_size = static_cast<int>(query_block_size);
                for (int32_t j = 0; j < seq_length; j += block_size) {
                    auto block_start_pos = subsequence_begins_mem_lock[i] + j;
                    micro_sdpa_block_starts_and_gws_mapping_lock->operator[](micro_sdpa_index++) = block_start_pos;
                    micro_sdpa_block_starts_and_gws_mapping_lock->operator[](micro_sdpa_index++) = static_cast<int32_t>(i);
                }
            }

            if (stage == PagedAttentionStage::MIXED && !use_micro_sdpa) {
                for (int32_t idx = seq_start; idx < seq_end; idx++) {
                    sequential_gws_subseq_mapping_lock->operator[](idx) = static_cast<int32_t>(i);
                }
            }

            if (subsequence_offsets_lock) {
                subsequence_offsets_lock->operator[](i) = static_cast<int32_t>(subsequence_offsets_acc);
                subsequence_offsets_acc += seq_length + past_len;
            }
        }

        // The xe_hpg PA PREFILL kernel: the query blocks go heaviest, lightest, second heaviest, ... by causal key count,
        // so the last workgroups to start are short ones instead of the whole diagonal tail. Every workgroup reads its own
        // (block start, subsequence) pair, so any order computes the same result.
        if (micro_sdpa_block_starts_and_gws_mapping_lock && pair_query_blocks) {
            auto& mapping = *micro_sdpa_block_starts_and_gws_mapping_lock;
            const auto block_size = static_cast<int32_t>(query_block_size);
            std::vector<std::pair<int32_t, int32_t>> blocks(micro_sdpa_index / 2);
            for (size_t b = 0; b < blocks.size(); b++) {
                blocks[b] = {mapping[2 * b], mapping[2 * b + 1]};
            }
            const auto causal_keys = [&](const std::pair<int32_t, int32_t>& block) {
                const auto begin = subsequence_begins_mem_lock[block.second];
                return std::min(block.first - begin + block_size, subsequence_begins_mem_lock[block.second + 1] - begin);
            };
            std::stable_sort(blocks.begin(), blocks.end(), [&](const auto& a, const auto& b) {
                return causal_keys(a) < causal_keys(b);
            });
            for (size_t b = 0; b < blocks.size(); b++) {
                const auto& block = blocks[(b & 1) ? b / 2 : blocks.size() - 1 - b / 2];
                mapping[2 * b] = block.first;
                mapping[2 * b + 1] = block.second;
            }
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<PagedAttentionOptImpl>(this);
    }
};

std::unique_ptr<primitive_impl> PagedAttentionOpt::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<paged_attention>());
    try {
        return std::make_unique<PagedAttentionOptImpl>(params);
    } catch (const std::exception& e) {
        OPENVINO_THROW("Failed to create PagedAttentionOpt: ", e.what());
    }
}

}  // namespace ov::intel_gpu::ocl

namespace cldnn {

// Replays, per op, the parts of PagedAttentionOptImpl::choose_dpas_backend() (its sdpa_ocl branch) /
// can_use_micro_sdpa_for() (MIXED reader = sdpa_ocl_selected) and SDPAOclDecodeGenerator::supported() (GENERATE
// reader = sdpa_ocl_decode_reader_available) that do not depend on the page itself. Change it together with those gates.
bool paged_attention::by_channel_token_major_readable(const device_info& info,
                                                      bool microkernels_supported,
                                                      const ov::element::Type& infer_precision,
                                                      const std::vector<by_channel_tm_op_info>& ops) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    // Two independent readers: MIXED = sdpa_ocl_selected() (the lane), GENERATE = sdpa_ocl_decode_reader_available().
    // Neither implies the other (an xe_hpg sdpa_ocl lane has no GENERATE reader). MIXED also asks for microkernel
    // support, and sdpa_ocl_decode for an f16 query and output.
    if (!sdpa_ocl_selected(info) || !sdpa_ocl_decode_reader_available(info) || !microkernels_supported || infer_precision != ov::element::f16) {
        return false;
    }
    // sdpa_ocl_decode tiles K by the DPAS depth and V by the subgroup size, both 16.
    constexpr size_t decode_head_size_align = 16;
    for (const auto& op : ops) {
        // Neither gate serves a scores output (adaptive R-KV has one too, and its diversity kernel reads
        // the page d-major) or alibi. Both serve qq_bias, but its only user, EAGLE3, reorders the cache
        // from a separate kv-update model through pa_kv_cache_reorder, which reads the page d-major (and
        // has no PA op here to learn otherwise).
        if (op.has_scores_output || op.has_adaptive_rkv || op.has_alibi || op.has_qq_bias) {
            return false;
        }
        const size_t k = op.k_head_size;
        const size_t v = op.v_head_size;
        if (k == 0 || v == 0 || k > 512 || v > 512 || k % decode_head_size_align != 0 || v % decode_head_size_align != 0) {
            return false;
        }
        if (k != v && !ov::intel_gpu::ocl::SDPAOclGenerator::supports_head_sizes(info.arch, k, v)) {
            return false;
        }
        // An unknown query head count is fine: paged_attention_inst asserts heads % kv_heads anyway.
        if (op.kv_heads_num == 0 || (op.heads_num != 0 && op.heads_num % op.kv_heads_num != 0)) {
            return false;
        }
    }
    return true;
#else
    // Without oneDNN there is no sdpa_ocl MIXED stage at all: MIXED always runs pa_multi_token.
    (void)info;
    (void)microkernels_supported;
    (void)infer_precision;
    (void)ops;
    return false;
#endif
}

}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::paged_attention)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::PagedAttentionOptImpl)
