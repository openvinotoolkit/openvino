// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "primitive.hpp"

namespace cldnn {

struct stateless_kv : public primitive_base<stateless_kv> {
    CLDNN_DECLARE_PRIMITIVE(stateless_kv)

    stateless_kv() : primitive_base("", {}) {}

    stateless_kv(const primitive_id& id,
                 const std::vector<input_info>& inputs,
                 const int64_t concat_axis,
                 const bool is_seq_len_present_len,
                 const int64_t window_size = -1,
                 const bool has_pos_idx = false,
                 const bool sliding_window_cache = false,
                 const bool has_min_present_len = false)
        : primitive_base(id, inputs),
          concat_axis(concat_axis),
          is_seq_len_present_len(is_seq_len_present_len),
          window_size(window_size),
          has_pos_idx(has_pos_idx),
          sliding_window_cache(sliding_window_cache),
          has_min_present_len(has_min_present_len) {
        OPENVINO_ASSERT(concat_axis >= 0, "[GPU] stateless_kv concat_axis must be normalized");
        OPENVINO_ASSERT(window_size == -1 || window_size > 0, "[GPU] stateless_kv window_size must be -1 or > 0");
        if (window_size == -1) {
            OPENVINO_ASSERT(!sliding_window_cache, "[GPU] stateless_kv window_size == -1 requires non-sliding_window_cache");
        }
        if (has_min_present_len) {
            OPENVINO_ASSERT(!has_pos_idx && window_size == -1 && !sliding_window_cache,
                            "[GPU] stateless_kv min_present_len cannot be combined with pos_idx, window_size, or sliding_window_cache");
            OPENVINO_ASSERT(inputs.size() == 4, "[GPU] stateless_kv with min_present_len requires 4 inputs");
        }
    }

    int64_t concat_axis = 0;
    bool is_seq_len_present_len = true;
    int64_t window_size = -1;
    bool has_pos_idx = false;
    bool sliding_window_cache = false;
    bool has_min_present_len = false;

    static constexpr uint8_t kAuxModeNoneOrCurLen = 0;
    static constexpr uint8_t kAuxModePosIdx = 1;
    static constexpr uint8_t kAuxModeMinPresentLen = 2;

    bool has_cur_len() const {
        return !has_pos_idx && !has_min_present_len && input.size() == 4;
    }

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, concat_axis);
        seed = hash_combine(seed, is_seq_len_present_len);
        seed = hash_combine(seed, window_size);
        seed = hash_combine(seed, has_pos_idx);
        seed = hash_combine(seed, sliding_window_cache);
        if (has_min_present_len) {
            seed = hash_combine(seed, has_min_present_len);
        }
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const stateless_kv>(rhs);

        return concat_axis == rhs_casted.concat_axis && is_seq_len_present_len == rhs_casted.is_seq_len_present_len && window_size == rhs_casted.window_size &&
               has_pos_idx == rhs_casted.has_pos_idx && sliding_window_cache == rhs_casted.sliding_window_cache &&
               has_min_present_len == rhs_casted.has_min_present_len;
    }

    void save(BinaryOutputBuffer& ob) const override {
        static_assert(sizeof(bool) == sizeof(uint8_t), "stateless_kv aux_mode replaces the legacy bool byte");
        primitive_base<stateless_kv>::save(ob);
        ob << concat_axis;
        ob << is_seq_len_present_len;
        ob << window_size;
        uint8_t aux_mode = kAuxModeNoneOrCurLen;
        if (has_pos_idx) {
            aux_mode = kAuxModePosIdx;
        } else if (has_min_present_len) {
            aux_mode = kAuxModeMinPresentLen;
        }
        ob << aux_mode;
        ob << sliding_window_cache;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<stateless_kv>::load(ib);
        ib >> concat_axis;
        ib >> is_seq_len_present_len;
        ib >> window_size;
        uint8_t aux_mode = kAuxModeNoneOrCurLen;
        ib >> aux_mode;
        OPENVINO_ASSERT(aux_mode <= kAuxModeMinPresentLen, "[GPU] stateless_kv invalid serialized aux mode: ", static_cast<int>(aux_mode));
        has_pos_idx = (aux_mode == kAuxModePosIdx);
        has_min_present_len = (aux_mode == kAuxModeMinPresentLen);
        ib >> sliding_window_cache;
        OPENVINO_ASSERT(!has_min_present_len || (!has_pos_idx && window_size == -1 && !sliding_window_cache && input.size() == 4),
                        "[GPU] stateless_kv loaded invalid min_present_len configuration");
    }
};
}  // namespace cldnn
