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
                 const bool should_zero_tail = false,
                 const bool force_no_growth = false)
        : primitive_base(id, inputs),
          concat_axis(concat_axis),
          is_seq_len_present_len(is_seq_len_present_len),
          window_size(window_size),
          has_pos_idx(has_pos_idx),
          sliding_window_cache(sliding_window_cache),
          should_zero_tail(should_zero_tail),
          force_no_growth(force_no_growth) {
        OPENVINO_ASSERT(concat_axis >= 0, "[GPU] stateless_kv concat_axis must be normalized");
        OPENVINO_ASSERT(window_size == -1 || window_size > 0, "[GPU] stateless_kv window_size must be -1 or > 0");
        const auto input_count = inputs.size();
        if (has_pos_idx) {
            OPENVINO_ASSERT(input_count == 4, "[GPU] stateless_kv with pos_idx requires 4 inputs");
        } else {
            OPENVINO_ASSERT(input_count == 3 || input_count == 5,
                            "[GPU] stateless_kv without pos_idx requires 3 inputs or 5 inputs with both cur_len and total_seq_len");
        }
        if (window_size == -1) {
            OPENVINO_ASSERT(!sliding_window_cache, "[GPU] stateless_kv window_size == -1 requires non-sliding_window_cache");
        }
    }

    int64_t concat_axis = 0;
    bool is_seq_len_present_len = true;
    int64_t window_size = -1;
    bool has_pos_idx = false;
    bool sliding_window_cache = false;
    bool should_zero_tail = false;
    bool force_no_growth = false;

    bool has_cur_len() const {
        return !has_pos_idx && input.size() == 5;
    }

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, concat_axis);
        seed = hash_combine(seed, is_seq_len_present_len);
        seed = hash_combine(seed, window_size);
        seed = hash_combine(seed, has_pos_idx);
        seed = hash_combine(seed, sliding_window_cache);
        seed = hash_combine(seed, should_zero_tail);
        seed = hash_combine(seed, force_no_growth);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const stateless_kv>(rhs);

        return concat_axis == rhs_casted.concat_axis && is_seq_len_present_len == rhs_casted.is_seq_len_present_len && window_size == rhs_casted.window_size &&
               has_pos_idx == rhs_casted.has_pos_idx && sliding_window_cache == rhs_casted.sliding_window_cache &&
               should_zero_tail == rhs_casted.should_zero_tail && force_no_growth == rhs_casted.force_no_growth;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<stateless_kv>::save(ob);
        ob << concat_axis;
        ob << is_seq_len_present_len;
        ob << window_size;
        ob << has_pos_idx;
        ob << sliding_window_cache;
        ob << should_zero_tail;
        ob << force_no_growth;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<stateless_kv>::load(ib);
        ib >> concat_axis;
        ib >> is_seq_len_present_len;
        ib >> window_size;
        ib >> has_pos_idx;
        ib >> sliding_window_cache;
        ib >> should_zero_tail;
        ib >> force_no_growth;
    }
};
}  // namespace cldnn
