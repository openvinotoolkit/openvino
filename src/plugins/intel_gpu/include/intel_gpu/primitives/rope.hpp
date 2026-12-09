// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace cldnn {
using RoPE = ov::op::internal::RoPE;

/// @brief Rotary Position Embedding primitive
struct rope : public primitive_base<rope> {
    CLDNN_DECLARE_PRIMITIVE(rope);

    rope() : primitive_base("", {}) {}

    /// @brief Constructs rope primitive
    /// @param id This primitive id
    /// @param inputs Inputs primitive ids
    /// @param config Specific RoPE config
    /// @param gather_rank Required for correct processing of gather input (if applicable)
    rope(const primitive_id& id,
         const std::vector<input_info>& inputs,
         const RoPE::Config& config,
         size_t gather_rank = 0,
         bool fuse_rms_norm = false,
         float rms_epsilon = 0.0F,
         bool rms_has_gamma = true)
        : primitive_base(id, inputs),
          config(config),
          gather_rank(gather_rank),
          fuse_rms_norm(fuse_rms_norm),
          rms_epsilon(rms_epsilon),
          rms_has_gamma(rms_has_gamma) {
            OPENVINO_ASSERT((!config.support_2d_rope
                || (config.support_2d_rope && config.is_chatglm)),
                "2D RoPE is currently only supported in Chatglm!");
            OPENVINO_ASSERT(!config.input_interleaved || ov::op::internal::is_plain_rotate_half(config),
                            "input_interleaved is only supported for plain RotateHalf RoPE");
        }

    RoPE::Config config;
    size_t gather_rank = 0;
    // Set when a preceding per-head RMSNorm is folded into the RoPE kernel; input 3 is then gamma when rms_has_gamma is true.
    bool fuse_rms_norm = false;
    float rms_epsilon = 0.0F;
    bool rms_has_gamma = true;

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, config.gather_position_arg_id);
        seed = hash_combine(seed, config.head_cnt);
        seed = hash_combine(seed, config.head_size);
        seed = hash_combine(seed, config.input_trans0213);
        seed = hash_combine(seed, config.is_chatglm);
        seed = hash_combine(seed, config.support_2d_rope);
        seed = hash_combine(seed, config.support_3d_rope);
        seed = hash_combine(seed, config.output_trans0213);
        seed = hash_combine(seed, config.is_interleaved);
        seed = hash_combine(seed, config.input_interleaved);
        seed = hash_combine(seed, config.is_qwen);
        seed = hash_combine(seed, config.use_rope_cache);
        seed = hash_combine(seed, config.is_ltx_video);
        seed = hash_combine(seed, config.rotary_ndims);
        seed = hash_combine(seed, config.cos_sin_ndims);
        seed = hash_combine(seed, config.slice_start);
        seed = hash_combine(seed, config.slice_stop);
        seed = hash_combine(seed, gather_rank);
        seed = hash_combine(seed, fuse_rms_norm);
        seed = hash_combine(seed, rms_epsilon);
        seed = hash_combine(seed, rms_has_gamma);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const rope>(rhs);

        return config.gather_position_arg_id == rhs_casted.config.gather_position_arg_id &&
               config.head_cnt == rhs_casted.config.head_cnt &&
               config.head_size == rhs_casted.config.head_size &&
               config.input_trans0213 == rhs_casted.config.input_trans0213 &&
               config.is_chatglm == rhs_casted.config.is_chatglm &&
               config.support_2d_rope == rhs_casted.config.support_2d_rope &&
               config.support_3d_rope == rhs_casted.config.support_3d_rope &&
               config.output_trans0213 == rhs_casted.config.output_trans0213 &&
               config.is_interleaved == rhs_casted.config.is_interleaved &&
               config.input_interleaved == rhs_casted.config.input_interleaved &&
               config.is_qwen == rhs_casted.config.is_qwen &&
               config.use_rope_cache == rhs_casted.config.use_rope_cache &&
               config.is_ltx_video == rhs_casted.config.is_ltx_video &&
               config.rotary_ndims == rhs_casted.config.rotary_ndims &&
               config.cos_sin_ndims == rhs_casted.config.cos_sin_ndims &&
               config.slice_start == rhs_casted.config.slice_start &&
               config.slice_stop == rhs_casted.config.slice_stop &&
               gather_rank == rhs_casted.gather_rank &&
               fuse_rms_norm == rhs_casted.fuse_rms_norm &&
               rms_epsilon == rhs_casted.rms_epsilon &&
               rms_has_gamma == rhs_casted.rms_has_gamma;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<rope>::save(ob);
        ob << config.gather_position_arg_id;
        ob << config.head_cnt;
        ob << config.head_size;
        ob << config.input_trans0213;
        ob << config.is_chatglm;
        ob << config.support_2d_rope;
        ob << config.support_3d_rope;
        ob << config.output_trans0213;
        ob << config.is_interleaved;
        ob << config.input_interleaved;
        ob << config.is_qwen;
        ob << config.use_rope_cache;
        ob << config.is_ltx_video;
        ob << config.rotary_ndims;
        ob << config.cos_sin_ndims;
        ob << config.slice_start;
        ob << config.slice_stop;
        ob << gather_rank;
        ob << fuse_rms_norm;
        ob << rms_epsilon;
        ob << rms_has_gamma;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<rope>::load(ib);
        ib >> config.gather_position_arg_id;
        ib >> config.head_cnt;
        ib >> config.head_size;
        ib >> config.input_trans0213;
        ib >> config.is_chatglm;
        ib >> config.support_2d_rope;
        ib >> config.support_3d_rope;
        ib >> config.output_trans0213;
        ib >> config.is_interleaved;
        ib >> config.input_interleaved;
        ib >> config.is_qwen;
        ib >> config.use_rope_cache;
        ib >> config.is_ltx_video;
        ib >> config.rotary_ndims;
        ib >> config.cos_sin_ndims;
        ib >> config.slice_start;
        ib >> config.slice_stop;
        ib >> gather_rank;
        ib >> fuse_rms_norm;
        ib >> rms_epsilon;
        ib >> rms_has_gamma;
    }
};
}  // namespace cldnn
