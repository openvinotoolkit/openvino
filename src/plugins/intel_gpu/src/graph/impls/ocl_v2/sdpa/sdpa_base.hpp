// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>

#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/primitives/vl_sdpa.hpp"
#include "kv_cache_inst.h"
#include "openvino/core/type.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "sdpa_utils.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct sdpa_configuration {
    int64_t k_head_size = -1;
    int64_t v_head_size = -1;
    int64_t heads_num = -1;
    int64_t kv_heads_num = -1;

    // GQA configuration
    int64_t kv_group_size = 1;
    int64_t broadcast_axis = -1;

    bool is_causal = false;
    bool causal_lower_right = false;
    bool has_alibi_input = false;
    bool is_kv_compressed = false;
    bool use_asymmetric_quantization = false;
    bool combine_scales_and_zp = false;
    bool per_head_quantization = false;

    // Paged Attention configuration
    bool is_paged_attention = false;
    size_t paged_attention_sliding_window = 0;
    int64_t paged_attention_block_size = 0;

    // Runtime Paged Attention params
    int64_t paged_attention_aligned_seq_len = -1;
    int64_t paged_attention_max_len = 0;
    int64_t paged_attention_snap_kv_tokens = 0;

    bool has_const_scale_val = false;
    float scale_val = 0.F;
    bool has_const_attn_mask_val = false;
    float attn_mask_val = 0.F;
    bool has_score_aggregation = false;
    bool has_rotated_blocks = false;

    // Sliding-window attention size in tokens: 0 = disabled (matches kernel guards `SLIDING_WINDOW_SIZE != 0`),
    // > 0 = window size. GQA's -1 "disabled" sentinel is normalized to 0 at the SDPA op boundary.
    int64_t sliding_window = 0;

    int64_t input_num;
};

struct SDPABase : public KernelGenerator {
    SDPABase(std::string_view name, std::string_view suffix, bool indirect) : KernelGenerator(name, suffix), m_indirect(indirect) {}
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override;
    [[nodiscard]] static std::pair<int64_t, int64_t> get_gqa_params(const kernel_impl_params& params);

    static sdpa_configuration get_sdpa_configuration(const kernel_impl_params& impl_param,
                                                     const std::vector<int64_t>& input_q_transpose_order,
                                                     const std::vector<int64_t>& input_k_transpose_order,
                                                     const std::vector<int64_t>& input_v_transpose_order);

    static bool is_int4_kv_cache(const kernel_impl_params& params);
    // Plain SDPA whose compressed K/V carry one scale (and zero point) per head-dim channel of a KV head, shared by every
    // token: the GPU GroupQueryAttentionDecomposition's quantized cache, scale tensors [B or 1, KV heads or 1, 1, head
    // size]. Per-token compression (kv_cache_compression.cpp) groups the head dim instead and has [B, KV heads, tokens, 1].
    static bool has_per_channel_compressed_kv(const kernel_impl_params& params);
    // Plain SDPA whose V order swaps the last two dims ({.., 3, 2}): V is stored [value][key], e.g. the GPU
    // GroupQueryAttentionDecomposition's [B, KV heads, head size, S] cache.
    static bool has_transposed_v(const kernel_impl_params& params);
    // has_transposed_v() with what sdpa_ocl's transposed-V readers take, on the sdpa_ocl lane: an f16 uncompressed V
    // (v_tile_t) or a per-channel compressed i8 or 4-bit one (v_t_i8_read).
    static bool transposed_v_reader_ok(const kernel_impl_params& params);
    // xe_hpg: the opt single-token stage reads a transposed V too (V_TRANSPOSED_READ: f16, or the per-channel cache of
    // opt_single_token_reads_per_channel()), and SDPAOptImpl gives it the op's one-query steps at the heads it takes;
    // elsewhere sdpa_ocl is the one reader.
    static bool opt_single_token_reads_transposed_v(const kernel_impl_params& params);
    // xe_hpg: the opt single-token stage reads per-channel compressed KV too (KV_COMP_PER_CHANNEL: a planar i8 or 4-bit
    // cache, f16 queries), and SDPAOptImpl gives it the op's one-query steps at the heads it takes.
    static bool opt_single_token_reads_per_channel(const kernel_impl_params& params);

    // Returns the effective K head size as actually used by SDPA-family OCL kernels (SDPAOpt/SDPAOcl
    // and PagedAttentionOpt share this via SDPABase). For PagedAttention this is simply the descriptor
    // field; for SDPA it is derived from the K input layout (honoring the transpose order), with the
    // int4 KV-cache override (physical K layout is packed to half size; use the logical, un-halved
    // head size taken from the query layout instead).
    static int64_t get_effective_k_head_size(const kernel_impl_params& params);
    // Returns the effective V head size. See get_effective_k_head_size() for details; the only
    // difference is that this is derived from the V input layout / v_head_size descriptor field.
    static int64_t get_effective_v_head_size(const kernel_impl_params& params);

    static bool requires_shape_canonicalization(const kernel_impl_params& impl_params);
    static kernel_impl_params static_canonicalize_shapes(const kernel_impl_params& impl_params);

    bool m_indirect;
};

class SDPAImplBase : public PrimitiveImplOCL {
public:
    explicit SDPAImplBase(const std::string& name) : PrimitiveImplOCL(name) {}
    explicit SDPAImplBase(const ov::DiscreteTypeInfo& info) : PrimitiveImplOCL(std::string(info.name)) {}

    void update(cldnn::primitive_inst& inst, const RuntimeParams& impl_params) override;

    static size_t get_beam_table_id(const std::shared_ptr<const scaled_dot_product_attention>& primitive) {
        return primitive->input_size() - 1;
    }

    static bool need_indirect_load(const scaled_dot_product_attention_inst& instance) {
        auto desc = instance.get_typed_desc<scaled_dot_product_attention>();

        if (!instance.has_indirect_inputs()) {
            return false;
        }

        const auto& params = *instance.get_impl_params();
        const auto indirect_axis = desc->indirect_axis;
        if (params.input_layouts[get_beam_table_id(desc)].get_partial_shape()[indirect_axis].get_length() == 1) {
            return false;
        }

        const auto& deps = instance.dependencies();

        const auto indirect_dep_idx = 1;
        const auto& indirect_dep = deps[indirect_dep_idx].first;
        if (dynamic_cast<const kv_cache_inst*>(indirect_dep) == nullptr) {
            return true;
        }

        auto state_layout = indirect_dep->get_impl_params()->get_input_layout(0);
        bool is_prefill = state_layout.count() == 0;
        return !is_prefill;
    }
};

// The descriptor of a packed VLSDPA seen as a non-causal paged-attention PREFILL (make_vl_sdpa_pa_view()). It only marks
// the view: a paged_attention with this dynamic type is never part of a graph.
struct vl_sdpa_pa_view_desc : public paged_attention {
    size_t hash() const override {
        return hash_combine(paged_attention::hash(), std::string_view("vl_sdpa_pa_view"));
    }
};

[[nodiscard]] inline bool is_vl_sdpa_pa_view(const kernel_impl_params& params) {
    return dynamic_cast<const vl_sdpa_pa_view_desc*>(params.desc.get()) != nullptr;
}

// A packed VLSDPA (Q/K/V/output [tokens, heads, head_size] with the {1, 0, 2} orders, subsequences delimited by
// cu_seqlens) as a non-causal PA PREFILL: the same token matrices [tokens, heads * head_size], cu_seqlens as
// SUBSEQUENCE_BEGINS and the default 1/sqrt(head_size) scale. nullopt when the op cannot be described so: other orders, a
// dynamic head count or head size, or a padding outside the head axis or a dynamic one.
std::optional<kernel_impl_params> make_vl_sdpa_pa_view(const kernel_impl_params& params);

// The params of a rank-3 SDPA seen as the canonical 4D problem (SDPABase::static_canonicalize_shapes), and those of a
// packed VLSDPA seen as a PA PREFILL (make_vl_sdpa_pa_view()), which is what the sdpa_ocl kernels' orders and layouts are
// written against. Any other op, the 4D hot path included, is referenced as it is: no copy of the params.
class SDPACanonicalParams {
public:
    explicit SDPACanonicalParams(const kernel_impl_params& params) : m_params(&params) {
        if (params.is_type<scaled_dot_product_attention>() && SDPABase::requires_shape_canonicalization(params)) {
            m_canonical.emplace(SDPABase::static_canonicalize_shapes(params));
            m_params = &*m_canonical;
        } else if (params.is_type<vl_sdpa>()) {
            m_canonical = make_vl_sdpa_pa_view(params);
            OPENVINO_ASSERT(m_canonical.has_value(), "[GPU] vl_sdpa ", params.desc->id, " cannot be described as a paged-attention PREFILL");
            m_params = &*m_canonical;
        }
    }
    SDPACanonicalParams(const SDPACanonicalParams&) = delete;
    SDPACanonicalParams& operator=(const SDPACanonicalParams&) = delete;

    [[nodiscard]] const kernel_impl_params& get() const {
        return *m_params;
    }

private:
    std::optional<kernel_impl_params> m_canonical;
    const kernel_impl_params* m_params;
};

}  // namespace ov::intel_gpu::ocl
