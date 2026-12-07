// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <algorithm>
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

    // N_BLOCK * SUBGROUP_NUM of the batched GEMV kernels: their dispatch is uniform only for sizes that are multiples of it
    static constexpr size_t gemv_n_align = 32;

    /// @brief FAKE_GROUP_SIZE of moe_3gemm_swiglu_mlp.cl: the K elements of one iteration of the batched GEMV (decode) kernels.
    /// @details Groups smaller than 2 lanes' worth are split inside an iteration of 4 elements per lane, which keeps the weight block
    /// reads a full cache line wide, or 2 for sizes that are not multiples of that.
    static size_t gemv_iteration_size(size_t hidden_size, size_t inter_size, size_t gate_up_group_size, size_t down_group_size, size_t subgroup_size) {
        const size_t group_size = std::min(gate_up_group_size, down_group_size);
        if (group_size >= 2 * subgroup_size) {
            return std::min(group_size, size_t{128});
        }
        return hidden_size % (4 * subgroup_size) == 0 && inter_size % (4 * subgroup_size) == 0 ? 4 * subgroup_size : 2 * subgroup_size;
    }

    /// @brief Whether the batched GEMV kernels take the shape. They have block-read branches for 2, 4 and 8 elements per lane only, an
    /// iteration holds whole groups or lies within one (a smaller group has the subgroup size), and K is a whole number of iterations.
    static bool is_gemv_shape_supported(size_t hidden_size, size_t inter_size, size_t gate_up_group_size, size_t down_group_size, size_t subgroup_size) {
        const size_t iteration = gemv_iteration_size(hidden_size, inter_size, gate_up_group_size, down_group_size, subgroup_size);
        const size_t elements_per_lane = iteration / subgroup_size;
        const auto fits = [&](size_t group_size) {
            return group_size < iteration ? group_size == subgroup_size : group_size % iteration == 0;
        };
        return iteration % subgroup_size == 0 && (elements_per_lane == 2 || elements_per_lane == 4 || elements_per_lane == 8) && fits(gate_up_group_size) &&
               fits(down_group_size) && hidden_size % iteration == 0 && inter_size % iteration == 0 && hidden_size % gemv_n_align == 0 &&
               inter_size % gemv_n_align == 0;
    }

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
    //                   Options for shared experts (if config.num_shared_expert > 0, always starting at index 12):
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
                               size_t lru_expert_num = 0)
        : primitive_base(id, inputs, 1, {optional_data_type()}),
          _config(config),
          _otd{weight_bin_offsets, weights_path, lru_expert_num} {}

    MOECompressed::Config _config;
    moe_otd_descriptor _otd;

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const moe_3gemm_fused_compressed>(rhs);

        return std::memcmp(&_config, &rhs_casted._config, sizeof(_config)) == 0 && _otd == rhs_casted._otd;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<moe_3gemm_fused_compressed>::save(ob);
        ob << make_data(&_config, sizeof(_config));
        _otd.save(ob);
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<moe_3gemm_fused_compressed>::load(ib);
        ib >> make_data(&_config, sizeof(_config));
        _otd.load(ib);
    }
};

}  // namespace cldnn
