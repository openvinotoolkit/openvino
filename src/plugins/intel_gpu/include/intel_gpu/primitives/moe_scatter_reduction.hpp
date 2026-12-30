// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "openvino/op/moe.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "primitive.hpp"

namespace cldnn {

/// @brief
/// @details
struct moe_scatter_reduction : public primitive_base<moe_scatter_reduction> {
    CLDNN_DECLARE_PRIMITIVE(moe_scatter_reduction)

    using expert_type = ov::op::internal::MOE::Expert_type;

    moe_scatter_reduction() : primitive_base("", {}) {}

    /// @brief Constructs moe_scatter_reduction primitive of GEMM2_BIAS_SWIGLU_CLAMP (moe_gemm) MoE.
    ///
    /// @param id                            This primitive id.
    /// @param input                         Input data primitive id.
    /// @param experts_per_token             sorted topk expert id per token
    /// @param expert_weights_per_token      sorted topk expert id weight per token
    /// @param tokens_per_expert             tokens per expert
    /// @param experts_info_offsets          cumulative end offset of each expert in tokens_per_expert
    /// @param tokens_len_per_expert         tokens len_per_expert
    /// @param experts_ids                   exert_ids actually used
    moe_scatter_reduction(const primitive_id& id,
                          const input_info& data,
                          const input_info& experts_per_token,
                          const input_info& expert_weights_per_token,
                          const input_info& tokens_per_expert,
                          const input_info& experts_info_offsets,
                          const input_info& tokens_len_per_expert,
                          const input_info& experts_ids,
                          const ov::op::internal::MOECompressed::Config& moe_config)
        : primitive_base(id, {data, experts_per_token, expert_weights_per_token, tokens_per_expert, experts_info_offsets, tokens_len_per_expert, experts_ids}),
          num_active_experts_per_token(static_cast<int32_t>(moe_config.top_k)),
          has_batch_dim(moe_config.has_batch_dim) {}

    /// @brief Constructs moe_scatter_reduction primitive of GEMM3_SWIGLU (GroupedMatMul) MoE, which has the sorted row
    /// of each (token, k) position (row_lut) instead of the per-expert token lists of the 2GEMM one:
    /// output[t] = sum_k expert_weights[t, k] * data[row_lut[t * top_k + k]], output shape [T, hidden].
    /// @param data            expert-sorted rows [T * top_k, hidden]
    /// @param expert_weights  router weights [T, top_k]
    /// @param row_lut         sorted row of each flat (token, k) position [T * top_k]
    moe_scatter_reduction(const primitive_id& id, const input_info& data, const input_info& expert_weights, const input_info& row_lut, int32_t top_k)
        : primitive_base(id, {data, expert_weights, row_lut}),
          num_active_experts_per_token(top_k),
          has_batch_dim(false),
          moe_type(expert_type::GEMM3_SWIGLU) {}

    int32_t num_active_experts_per_token = 0;
    bool has_batch_dim = true;
    expert_type moe_type = expert_type::GEMM2_BIAS_SWIGLU_CLAMP;

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, num_active_experts_per_token);
        seed = hash_combine(seed, has_batch_dim);
        seed = hash_combine(seed, static_cast<int>(moe_type));
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const moe_scatter_reduction>(rhs);

        return num_active_experts_per_token == rhs_casted.num_active_experts_per_token && has_batch_dim == rhs_casted.has_batch_dim &&
               moe_type == rhs_casted.moe_type;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<moe_scatter_reduction>::save(ob);
        ob << num_active_experts_per_token;
        ob << has_batch_dim;
        ob << make_data(&moe_type, sizeof(moe_type));
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<moe_scatter_reduction>::load(ib);
        ib >> num_active_experts_per_token;
        ib >> has_batch_dim;
        ib >> make_data(&moe_type, sizeof(moe_type));
    }
};
}  // namespace cldnn

