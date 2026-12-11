// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <utility>

#include "../utils/kernel_generator.hpp"
#include "paged_attention_inst.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

enum class PagedAttentionStage : uint8_t { GENERATE = 0, PREFILL = 1, MIXED = 2, UNKNOWN = 3 };

// Kernel used for MIXED stage with few query tokens per subsequence (speculative decoding)
enum class GQAMultiTokensKernel : uint8_t { NONE = 0, SMALL_Q = 1, FALLBACK = 2 };

// Split-K partition size of the 2nd+ token path, and the type its softmax intermediates
// (exp_sums / max_logits / tmp_out) are stored in. Every stage-0 kernel that feeds
// paged_attention_opt.cl's SDPA_STAGE_1 finalization must agree with it on both, and the internal
// buffers are sized from them -- hence one definition here rather than one per implementation file.
inline constexpr size_t pa_seq_len_partition_size = 256;
inline constexpr ov::element::Type pa_softmax_accumulator_type = ov::element::f32;

inline bool use_xe2_qk_multiplication(gpu_arch arch) {
    return arch >= gpu_arch::xe2;
}

inline size_t get_pa_heads_per_wi(size_t kv_group_size) {
    for (const size_t candidate : {static_cast<size_t>(4), static_cast<size_t>(3), static_cast<size_t>(2)}) {
        if (candidate > kv_group_size) {
            continue;
        }
        const auto leftovers = kv_group_size % candidate;
        if (leftovers == 0 || candidate - leftovers <= 1) {
            return candidate;
        }
    }
    return 1;
}

inline size_t get_pa_finalization_lws(size_t head_size, size_t max_work_group_size) {
    for (const size_t candidate : {static_cast<size_t>(64), static_cast<size_t>(32), static_cast<size_t>(16)}) {
        if (candidate <= max_work_group_size && head_size % candidate == 0) {
            return candidate;
        }
    }
    return 1;
}

inline std::array<uint32_t, 4> get_pa_kv_input_meta(const layout& key_layout,
                                                    const layout& value_layout,
                                                    int64_t kv_heads_num,
                                                    int64_t k_head_size,
                                                    int64_t v_head_size) {
    return {static_cast<uint32_t>(key_layout.get_linear_offset()),
            static_cast<uint32_t>(kv_heads_num * k_head_size + key_layout.data_padding._lower_size[1] +
                                  key_layout.data_padding._upper_size[1]),
            static_cast<uint32_t>(value_layout.get_linear_offset()),
            static_cast<uint32_t>(kv_heads_num * v_head_size + value_layout.data_padding._lower_size[1] +
                                  value_layout.data_padding._upper_size[1])};
}

inline std::array<uint32_t, 2> get_pa_query_input_meta(const layout& query_layout, int64_t heads_num, int64_t k_head_size) {
    return {static_cast<uint32_t>(query_layout.get_linear_offset()),
            static_cast<uint32_t>(heads_num * k_head_size + query_layout.data_padding._lower_size[1] +
                                  query_layout.data_padding._upper_size[1])};
}

inline int32_t get_single_sequence_past_len(const memory::ptr& past_lens_mem,
                                            const memory::ptr& subsequence_begins_mem,
                                            PagedAttentionStage stage) {
    if (past_lens_mem == nullptr || past_lens_mem->count() != 1 || past_lens_mem->get_allocation_type() != allocation_type::usm_host) {
        return -1;
    }
    if (stage != PagedAttentionStage::GENERATE &&
        (subsequence_begins_mem == nullptr || subsequence_begins_mem->count() != 2 ||
         subsequence_begins_mem->get_allocation_type() != allocation_type::usm_host ||
         static_cast<const int32_t*>(subsequence_begins_mem->buffer_ptr())[0] != 0)) {
        return -1;
    }
    return static_cast<const int32_t*>(past_lens_mem->buffer_ptr())[0];
}

struct PagedAttentionRuntimeParams : public ImplRuntimeParams {
    PagedAttentionStage stage;
    size_t num_of_partitions;
    size_t partition_size;
    size_t max_context_len;
    size_t paged_attention_aligned_seq_len;
    size_t sdpa_opt_seq_len_partition_size;

    size_t paged_attention_snap_kv_tokens;
    // PREFILL / MIXED run sdpa_ocl (pa_sdpa_ocl / pa_sdpa_ocl_mixed).
    bool use_sdpa_ocl = false;
    bool use_gqa_kernel = false;
    GQAMultiTokensKernel gqa_multi_tokens_kernel = GQAMultiTokensKernel::NONE;
    // GENERATE stage runs sdpa_ocl_decode instead of pa_single_token / pa_gqa_single_token. Kept
    // separate from use_sdpa_ocl on purpose: that flag also suppresses the exp_sums / max_logits /
    // tmp_out internal buffers (get_internal_buffer_descs), which sdpa_ocl_decode needs.
    bool use_ocl_decode = false;
    size_t query_block_size = 16;
    int32_t single_seq_past_len = -2;
};

struct PagedAttentionOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::paged_attention::opt")
    explicit PagedAttentionOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_q_types = {
            ov::element::f32,
            ov::element::f16,
        };
        static constexpr std::array supported_kv_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::i8,
        };

        auto desc = node.as<paged_attention>().get_primitive();
        if (desc->has_xattention) {
            GPU_DEBUG_TRACE_DETAIL << "validate_impl() - false because XAttention is not supported with ocl. " << std::endl;
            return false;
        }

        // OCL PA kernel requires head_size >= 16 (SUBGROUPS_PER_WG = head_size / SUBGROUP_SIZE)
        OPENVINO_ASSERT(desc->k_head_size >= 16 && desc->v_head_size >= 16,
                        "[GPU] OCL PagedAttention kernel does not support head_size < 16."
                        " k_head_size=",
                        desc->k_head_size,
                        ", v_head_size=",
                        desc->v_head_size);

        const auto& q_layout = node.get_input_layout(0);
        const auto& k_layout = node.get_input_layout(1);
        const auto& v_layout = node.get_input_layout(2);
        const auto& out_layout = node.get_output_layout(0);
        if (!everyone_is(format::bfyx, q_layout.format, k_layout.format, v_layout.format, out_layout.format)) {
            return false;
        }

        if (!one_of(k_layout.data_type, supported_kv_types) || !one_of(v_layout.data_type, supported_kv_types)) {
            return false;
        }

        // A 4-bit K cache is BY_CHANNEL only: the token-major page has no 4-bit BY_TOKEN K kind (paged_attention.hpp; the
        // execution config rejects it for PA models too). Refused here, not in the generators: an exception there is
        // swallowed by add_stage and leaves a stage without a kernel.
        if (data_type_traits::is_i4_u4(node.get_program().get_config().get_kv_cache_precision()) && !desc->is_key_by_channel) {
            GPU_DEBUG_TRACE_DETAIL << "validate_impl() - false because a 4-bit K cache is BY_CHANNEL only." << std::endl;
            return false;
        }

        return one_of(q_layout.data_type, supported_q_types) && one_of(out_layout.data_type, supported_q_types);
    }
};

}  // namespace ov::intel_gpu::ocl
