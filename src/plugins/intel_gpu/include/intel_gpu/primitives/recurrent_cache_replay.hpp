// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "primitive.hpp"

namespace cldnn {
struct recurrent_cache_replay : primitive_base<recurrent_cache_replay> {
    CLDNN_DECLARE_PRIMITIVE(recurrent_cache_replay)
    recurrent_cache_replay() : primitive_base("", {}) {}
    recurrent_cache_replay(const primitive_id& id,
                           const std::vector<input_info>& inputs,
                           int64_t history = 0,
                           bool grouped_heads = true)
        : primitive_base(id, inputs, 2),
          history(history),
          grouped_heads(grouped_heads) {}

    size_t hash() const override {
        return hash_combine(hash_combine(primitive::hash(), history), grouped_heads);
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        const auto& other = downcast<const recurrent_cache_replay>(rhs);
        return history == other.history && grouped_heads == other.grouped_heads;
    }

    void save(BinaryOutputBuffer& buffer) const override {
        primitive_base::save(buffer);
        buffer << history << grouped_heads;
    }

    void load(BinaryInputBuffer& buffer) override {
        primitive_base::load(buffer);
        buffer >> history >> grouped_heads;
    }

    int64_t history = 0;
    bool grouped_heads = true;
};
}  // namespace cldnn
