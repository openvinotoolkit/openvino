// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <filesystem>
#include <vector>
#include <string>

#include "ov_ops/moe_compressed.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "primitive.hpp"

namespace cldnn {
using MOECompressed = ov::op::internal::MOECompressed;

struct moe_weights {
    cldnn::memory::ptr gate_w = nullptr;
    cldnn::memory::ptr gate_s = nullptr;
    cldnn::memory::ptr gate_z = nullptr;
    cldnn::memory::ptr up_w = nullptr;
    cldnn::memory::ptr up_s = nullptr;
    cldnn::memory::ptr up_z = nullptr;
    cldnn::memory::ptr down_w = nullptr;
    cldnn::memory::ptr down_s = nullptr;
    cldnn::memory::ptr down_z = nullptr;
};

/// @brief Lightweight, serializable descriptor for the offload-to-disk (OTD) weight strategy.
/// @details Consolidates the OTD plumbing so the primitive carries a single cohesive field
/// instead of loose members. Empty/zero values mean OTD is disabled (fully resident). This is
/// the only OTD state that participates in blob-cache serialization; the runtime
/// IExpertWeightProvider is rebuilt from it on the impl side.
struct moe_otd_descriptor {
    std::vector<size_t> weight_bin_offsets;
    std::filesystem::path weights_path;
    size_t lru_expert_num = 0;

    bool operator==(const moe_otd_descriptor& rhs) const {
        return weight_bin_offsets == rhs.weight_bin_offsets && weights_path == rhs.weights_path &&
               lru_expert_num == rhs.lru_expert_num;
    }

    void save(BinaryOutputBuffer& ob) const {
        ob << weight_bin_offsets;
        ob << weights_path.string();
        ob << lru_expert_num;
    }

    void load(BinaryInputBuffer& ib) {
        ib >> weight_bin_offsets;
        std::string path_str;
        ib >> path_str;
        weights_path = path_str;
        ib >> lru_expert_num;
    }
};

/// @brief moe compressed primitive
/// @details Performs moe compressed
struct moe_3gemm_fused_compressed : public primitive_base<moe_3gemm_fused_compressed> {
    CLDNN_DECLARE_PRIMITIVE(moe_3gemm_fused_compressed)

    // Only the gate/up/down weights are streamed from the weights file: scales and zero points stay resident
    static constexpr size_t serialized_weight_offset_count = 3;

    enum class input_index : size_t {
        hidden_states = 0,
        topk_weights,
        topk_indices,
        weight_0,
        scale_0,
        zp_0,
        weight_1,
        scale_1,
        zp_1,
        weight_2,
        scale_2,
        zp_2,
        count
    };
    static constexpr size_t input_count = static_cast<size_t>(input_index::count);

    moe_3gemm_fused_compressed() : primitive_base("", {}) {}

    // @brief Constructs moe primitive / layer.
    //
    // @param id      An identifier of new primitive.
    // @param inputs  A list of Input primitive ids (inputs).
    //                   0: hidden_states - input tensor with hidden representations
    //                   1: topk_weights - [num_tokens, top_k] normalized routing weights from MoERouterFused
    //                   2: topk_indices - [num_tokens, top_k] expert indices from MoERouterFused
    //                   3: w0_weight - expert weights for first projection,
    //                      shape [num_experts, inter_size, group_num, group_size]
    //                   4: w0_scale - expert scale for first projection for compressed experts,
    //                      shape [num_experts, inter_size, group_num, 1]
    //                   5: w0_zp - expert zp for first projection for compressed experts,
    //                      shape [num_experts, inter_size, group_num, 1]
    //                   6: w1_weight - expert weights for second projection,
    //                      shape [num_experts, inter_size, group_num, group_size]
    //                   7: w1_scale - expert scale for second projection for compressed experts,
    //                      shape [num_experts, inter_size, group_num, 1]
    //                   8: w1_zp - expert zp for second projection for compressed experts,
    //                      shape [num_experts, inter_size, group_num, 1]
    //                   9: w2_weight - expert weights for final projection,
    //                      shape [num_experts, hidden_size, group_num, group_size]
    //                   10: w2_scale - expert scale for final projection for compressed experts,
    //                      shape [num_experts, hidden_size, group_num, 1]
    //                   11: w2_zp - expert zp for final projection for compressed experts,
    //                      shape [num_experts, hidden_size, group_num, 1]
    //
    //                   Options for shared experts (if config.num_shared_expert > 0, always starting at index 12). The
    //                   shared expert may be compressed otherwise than the routed experts: weight types, zero points and
    //                   group size of its own (one group size for its three projections, or per channel);
    //                   config.group_size is the routed one. A zp of one value for all the weights has the shape
    //                   [1, 1, 1, 1] (u3 weights only).
    //                   12: shared_gate_weight - shared expert weights for first projection,
    //                      shape [1, inter_size, group_num, group_size]
    //                   13: shared_gate_scale - shared expert scale for first projection,
    //                      shape [1, inter_size, group_num, 1]
    //                   14: shared_gate_zp - shared expert zp for first projection,
    //                      shape [1, inter_size, group_num, 1]
    //                   15: shared_up_weight - shared expert weights for second projection,
    //                      shape [1, inter_size, group_num, group_size]
    //                   16: shared_up_scale - shared expert scale for second projection,
    //                      shape [1, inter_size, group_num, 1]
    //                   17: shared_up_zp - shared expert zp for second projection,
    //                      shape [1, inter_size, group_num, 1]
    //                   18: shared_down_weight - shared expert weights for final projection,
    //                      shape [1, hidden_size, group_num, group_size]
    //                   19: shared_down_scale - shared expert scale for final projection,
    //                      shape [1, hidden_size, group_num, 1]
    //                   20: shared_down_zp - shared expert zp for final projection,
    //                      shape [1, hidden_size, group_num, 1]
    //                   21: shared_gate_gate_weight - shared expert gate weight for gating,
    //                      shape [hidden_size]
    //
    moe_3gemm_fused_compressed(const primitive_id& id,
                               const std::vector<input_info>& inputs,
                               const MOECompressed::Config& config,
                               const std::vector<size_t>& weight_bin_offsets = {},
                               const std::filesystem::path& weights_path = {},
                               size_t lru_expert_num = 0,
                               bool is_gemm2_bias_swiglu_clamp = false)
        : primitive_base(id, inputs, 1, {optional_data_type()}),
          _config(config),
          _otd{weight_bin_offsets, weights_path, lru_expert_num},
          _is_gemm2_bias_swiglu_clamp(is_gemm2_bias_swiglu_clamp) {}

    MOECompressed::Config _config;
    moe_otd_descriptor _otd;
    bool _is_gemm2_bias_swiglu_clamp = false;

    static bool same_config(const MOECompressed::Config& lhs, const MOECompressed::Config& rhs) {
        return lhs.expert_type == rhs.expert_type && lhs.expert_alpha == rhs.expert_alpha && lhs.expert_beta == rhs.expert_beta &&
               lhs.gate_idx == rhs.gate_idx && lhs.activation_type == rhs.activation_type && lhs.hidden_size == rhs.hidden_size &&
               lhs.inter_size == rhs.inter_size && lhs.num_expert == rhs.num_expert && lhs.num_shared_expert == rhs.num_shared_expert &&
               lhs.top_k == rhs.top_k && lhs.group_size == rhs.group_size && lhs.has_batch_dim == rhs.has_batch_dim && lhs.has_zp == rhs.has_zp &&
               lhs.out_type == rhs.out_type && lhs.scale_factor == rhs.scale_factor;
    }

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, static_cast<int>(_config.expert_type));
        seed = hash_combine(seed, _config.expert_alpha);
        seed = hash_combine(seed, _config.expert_beta);
        seed = hash_combine(seed, _config.gate_idx);
        seed = hash_combine(seed, static_cast<int>(_config.activation_type));
        seed = hash_combine(seed, _config.hidden_size);
        seed = hash_combine(seed, _config.inter_size);
        seed = hash_combine(seed, _config.num_expert);
        seed = hash_combine(seed, _config.num_shared_expert);
        seed = hash_combine(seed, _config.top_k);
        seed = hash_combine(seed, _config.group_size);
        seed = hash_combine(seed, _config.has_batch_dim);
        seed = hash_combine(seed, _config.has_zp);
        seed = hash_combine(seed, _config.out_type.hash());
        seed = hash_combine(seed, _config.scale_factor.has_value());
        if (_config.scale_factor.has_value()) {
            seed = hash_combine(seed, _config.scale_factor.value());
        }
        seed = hash_combine(seed, _otd.lru_expert_num);
        seed = hash_combine(seed, _is_gemm2_bias_swiglu_clamp);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const moe_3gemm_fused_compressed>(rhs);

        return same_config(_config, rhs_casted._config) && _otd == rhs_casted._otd && _is_gemm2_bias_swiglu_clamp == rhs_casted._is_gemm2_bias_swiglu_clamp;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<moe_3gemm_fused_compressed>::save(ob);
        ob << make_data(&_config, sizeof(_config));
        _otd.save(ob);
        ob << _is_gemm2_bias_swiglu_clamp;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<moe_3gemm_fused_compressed>::load(ib);
        ib >> make_data(&_config, sizeof(_config));
        _otd.load(ib);
        ib >> _is_gemm2_bias_swiglu_clamp;
    }
};

}  // namespace cldnn
