// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <limits>
#include <memory>
#include <utility>

#include "../primitive_ocl_base.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "intel_gpu/runtime/memory.hpp"

namespace ov::intel_gpu::ocl {

#define MOE_INTERNAL_BUFFER_UP_OUTPUT                      0   // up output
#define MOE_INTERNAL_BUFFER_DOWN_OUTPUT                    1   // down output
#define MOE_INTERNAL_BUFFER_GATE_UP_INPUT                  2   // gather input tensor
#define MOE_INTERNAL_BUFFER_ROUTING_WEIGHTS                3   // routing_weights
#define MOE_INTERNAL_BUFFER_GATE_OUTPUT                    4   // gate output
#define MOE_INTERNAL_BUFFER_EXPERT_MASK_BATCH              5   // expert_mask_batch
#define MOE_INTERNAL_BUFFER_EXPERT_MASK_TOPK               6   // expert_mask_topk
#define MOE_INTERNAL_BUFFER_ACTIVATED_EXPERT_IDS           7   // experts_ids for each activated expert
#define MOE_INTERNAL_BUFFER_TOKEN_LEN_PER_ACTIVATED_EXPERT 8   // token len (input gather tokens) for each activated expert
#define MOE_INTERNAL_BUFFER_TOKEN_IDX_PER_EXPERT           9   // token idx per expert
#define MOE_INTERNAL_BUFFER_ACTUAL_USED_EXPERT_NUM         10  // num_actual_used_experts
#define MOE_INTERNAL_BUFFER_GROUPED_OFFSETS                11  // int32_t cumulative end-offsets per expert for OneDNN grouped GEMM
#define MOE_INTERNAL_BUFFER_ROW_LUT                        12  // gathered row index per (token, topk), inverse of token idx per expert
// Dynamically quantized activations of the expert GEMMs: the int8 values of the gathered rows (the GEMM input) live in
// buffer 2 and those of the hidden states, one row per token, in buffer 1, which the down projection writes only after
// the gather.
#define MOE_INTERNAL_BUFFER_DQ_HIDDEN_STATES        MOE_INTERNAL_BUFFER_DOWN_OUTPUT  // int8 hidden states
#define MOE_INTERNAL_BUFFER_DQ_GEMM_INPUT_SCALES    13                               // per-group dequantization scales of the int8 gathered rows
#define MOE_INTERNAL_BUFFER_DQ_HIDDEN_STATES_SCALES 14                               // per-group dequantization scales of the int8 hidden states
#define MOE_INTERNAL_BUFFER_INT3_TILES              15                               // {expert, first row} per prefill row tile of the u3 expert GEMMs

// Scale / zero point slots of an offloaded layer (gate/up/down), at fixed indices so that they keep the loaded experts
#define MOE_INTERNAL_BUFFER_OTD_SCALE_SLOTS 16
#define MOE_INTERNAL_BUFFER_OTD_ZP_SLOTS    19
#define MOE_INTERNAL_BUFFER_OTD_END         22

enum class MOE3GemmInputIndex : uint8_t {
    HIDDEN_STATES = 0,
    TOPK_WEIGHTS = 1,
    TOPK_INDICES = 2,
    WEIGHT_0 = 3,
    SCALE_0 = 4,
    ZP_0 = 5,
    WEIGHT_1 = 6,
    SCALE_1 = 7,
    ZP_1 = 8,
    WEIGHT_2 = 9,
    SCALE_2 = 10,
    ZP_2 = 11,
    // Shared expert inputs (optional, when num_shared_expert > 0)
    // Always start at index 12 regardless of routing type.
    SHARED_GATE_WEIGHT = 12,
    SHARED_GATE_SCALE = 13,
    SHARED_GATE_ZP = 14,
    SHARED_UP_WEIGHT = 15,
    SHARED_UP_SCALE = 16,
    SHARED_UP_ZP = 17,
    SHARED_DOWN_WEIGHT = 18,
    SHARED_DOWN_SCALE = 19,
    SHARED_DOWN_ZP = 20,
    SHARED_GATE_GATE_WEIGHT = 21
};

struct MoE3GemmRuntimeParams : public ImplRuntimeParams {};

// Whether the primitive has a shared expert, given its config and input count
inline bool has_shared_expert(const cldnn::MOECompressed::Config& config, size_t input_count) {
    return config.num_shared_expert > 0 && input_count > static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_GATE_WEIGHT);
}

inline bool has_shared_expert(const RuntimeParams& params) {
    return has_shared_expert(params.typed_desc<cldnn::moe_3gemm_fused_compressed>()->_config, params.input_layouts.size());
}

// Whether a GEMM has a zero point: symmetric GEMMs keep an empty placeholder while the others of the layer may be asymmetric
inline bool gemm_has_zp(bool config_has_zp, const cldnn::layout& zp) {
    return config_has_zp && zp.data_type != ov::element::Type_t::dynamic && zp.count() != 0;
}

// The same for a bound zero point buffer, which is absent for a GEMM without zero point input
inline bool gemm_has_zp(bool config_has_zp, const cldnn::memory::ptr& zp) {
    return zp && gemm_has_zp(config_has_zp, zp->get_layout());
}

// Weight group size of a projection with K = k. group_size == SIZE_MAX means per-channel compression: a single group
// spans the whole K
inline size_t get_group_size(const cldnn::MOECompressed::Config& config, size_t k) {
    return config.group_size == std::numeric_limits<size_t>::max() ? k : config.group_size;
}

// Selects the gate activation MOE_GATE_ACT of moe_gate_activation.cl (SwiGLU by default)
inline void add_gate_activation_jit(JitConstants& jit, ov::op::internal::MOE::Activation_type activation_type) {
    switch (activation_type) {
    case ov::op::internal::MOE::Activation_type::SWIGLU:
        break;
    case ov::op::internal::MOE::Activation_type::GEGLU_TANH:
        jit.make("GATE_ACT_GELU_TANH", 1);
        break;
    case ov::op::internal::MOE::Activation_type::GEGLU_ERF:
        jit.make("GATE_ACT_GELU_ERF", 1);
        break;
    default:
        OPENVINO_THROW("MoE: unsupported gate activation ", static_cast<int>(activation_type));
    }
}

}  // namespace ov::intel_gpu::ocl