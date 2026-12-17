// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <vector>

#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/graph/topology.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "primitive.hpp"

namespace cldnn {

using PagedGatedDeltaNet = ov::op::internal::PagedGatedDeltaNet;

/// @brief paged_gated_delta_net primitive
/// @details Performs paged gated_delta_net.
struct paged_gated_delta_net : public primitive_base<paged_gated_delta_net> {
    CLDNN_DECLARE_PRIMITIVE(paged_gated_delta_net)

    enum PagedGatedDeltaNetInputIdx {
        QUERY = 0,
        KEY = 1,
        VALUE = 2,
        RECURRENT_STATE_TABLE = 3,
        GATE = 4,
        BETA = 5,
        SUBSEQUENCE_BEGINS = 6,
        BLOCK_INDICES = 7,
        BLOCK_INDICES_BEGINS = 8,
        PAST_LENS = 9,
        CACHE_INTERVAL = 10,
        // fused_gate only: GATE and BETA then hold the raw projections a and b
        GATE_BIAS = 11,
        GATE_SCALE = 12,
        // fused_norm only: the gated RMS norm of the output, see fused_norm
        NORM_GAMMA = 13,
        Z = 14,
    };

    paged_gated_delta_net() : primitive_base("", {}) {}

    paged_gated_delta_net(const primitive_id& id,
                          const std::vector<input_info>& inputs,
                          bool use_qk_l2norm = false,
                          float q_l2_norm_eps = 1e-6F,
                          float k_l2_norm_eps = 1e-6F)
        : primitive_base(id, inputs),
          use_qk_l2norm(use_qk_l2norm),
          q_l2_norm_eps(q_l2_norm_eps),
          k_l2_norm_eps(k_l2_norm_eps) {
        OPENVINO_ASSERT((inputs.size() == 11 || inputs.size() == 13 || inputs.size() == 15),
                        "[GPU] Unexpected inputs number for paged_gated_delta_net primitive: ",
                        inputs.size());
    }

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, k_head_size);
        seed = hash_combine(seed, v_head_size);
        seed = hash_combine(seed, k_heads_num);
        seed = hash_combine(seed, v_heads_num);
        seed = hash_combine(seed, use_qk_l2norm);
        seed = hash_combine(seed, q_l2_norm_eps);
        seed = hash_combine(seed, k_l2_norm_eps);
        seed = hash_combine(seed, fused_gate);
        seed = hash_combine(seed, fused_norm);
        seed = hash_combine(seed, norm_eps);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const paged_gated_delta_net>(rhs);
        return k_head_size == rhs_casted.k_head_size && v_head_size == rhs_casted.v_head_size && k_heads_num == rhs_casted.k_heads_num &&
               v_heads_num == rhs_casted.v_heads_num && use_qk_l2norm == rhs_casted.use_qk_l2norm && q_l2_norm_eps == rhs_casted.q_l2_norm_eps &&
               k_l2_norm_eps == rhs_casted.k_l2_norm_eps && fused_gate == rhs_casted.fused_gate && fused_norm == rhs_casted.fused_norm &&
               norm_eps == rhs_casted.norm_eps;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<paged_gated_delta_net>::save(ob);
        ob << k_head_size;
        ob << v_head_size;
        ob << k_heads_num;
        ob << v_heads_num;
        ob << use_qk_l2norm;
        ob << q_l2_norm_eps;
        ob << k_l2_norm_eps;
        ob << fused_gate;
        ob << fused_norm;
        ob << norm_eps;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<paged_gated_delta_net>::load(ib);
        ib >> k_head_size;
        ib >> v_head_size;
        ib >> k_heads_num;
        ib >> v_heads_num;
        ib >> use_qk_l2norm;
        ib >> q_l2_norm_eps;
        ib >> k_l2_norm_eps;
        ib >> fused_gate;
        ib >> fused_norm;
        ib >> norm_eps;
    }

    size_t k_head_size = 0;
    size_t v_head_size = 0;
    size_t k_heads_num = 0;
    size_t v_heads_num = 0;
    bool use_qk_l2norm = false;
    float q_l2_norm_eps = 1e-6F;
    float k_l2_norm_eps = 1e-6F;
    // gate = gate_scale * softplus(a + gate_bias) and beta = sigmoid(b), from the raw a / b at GATE / BETA
    bool fused_gate = false;
    // out = o * rsqrt(mean(o^2) + norm_eps) * NORM_GAMMA * sigmoid(Z) per value head, the mean over the head size; needs fused_gate.
    // Z is [tokens, ..., v_heads * head size], read through its pitch and first element
    bool fused_norm = false;
    float norm_eps = 1e-6F;
};

}  // namespace cldnn
