// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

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
};

struct PagedAttentionOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::paged_attention::opt")
    explicit PagedAttentionOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_q_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::bf16,
        };
        static constexpr std::array supported_kv_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::bf16,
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
        const auto& kc_layout = node.get_input_layout(3);
        const auto& vc_layout = node.get_input_layout(4);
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

        // A bf16 uncompressed KV cache needs bf16 K/V and vice versa (mixed bf16 K/V + f16 cache is unsupported).
        auto bf16_mismatch = [](ov::element::Type cache, ov::element::Type data) {
            return data_type_traits::is_floating_point(cache) && cache != data &&
                   (cache == ov::element::bf16 || data == ov::element::bf16);
        };
        if (bf16_mismatch(kc_layout.data_type, k_layout.data_type) || bf16_mismatch(vc_layout.data_type, v_layout.data_type)) {
            return false;
        }

        return one_of(q_layout.data_type, supported_q_types) && one_of(out_layout.data_type, supported_q_types);
    }
};

}  // namespace ov::intel_gpu::ocl
