// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_indexer.hpp"
#include "primitive.hpp"

namespace cldnn {

/// @brief DeepSeek-V4 compressed sparse attention operations (ov::op::internal::DSV4* and PagedDSV4*).
/// @details Paged forms write the caches of their inputs in place.
struct dsv4 : public primitive_base<dsv4> {
    CLDNN_DECLARE_PRIMITIVE(dsv4)

    enum class Kind : uint8_t { compress, paged_compress, index, paged_index, attend, paged_attend };

    dsv4() : primitive_base("", {}) {}

    dsv4(const primitive_id& id, const std::vector<input_info>& inputs, Kind kind, size_t num_outputs, std::vector<optional_data_type> output_types)
        : primitive_base(id, inputs, num_outputs, std::move(output_types)),
          kind(kind) {}

    Kind kind = Kind::compress;
    int64_t ratio = 0;
    int64_t key_offset = 0;
    int64_t top_k = 0;
    int32_t candidate_mode = 0;  // 0 none, 1 select, 2 restrict
    int64_t candidate_block = 1;
    int64_t candidate_top_k = 0;
    float scale = 1.f;
    int64_t window = 0;

    bool is_paged() const {
        return kind == Kind::paged_compress || kind == Kind::paged_index || kind == Kind::paged_attend;
    }

    void set_indexer(const ov::op::internal::DSV4IndexerConfig& c) {
        ratio = c.ratio;
        key_offset = c.key_offset;
        top_k = c.top_k;
        candidate_mode = static_cast<int32_t>(c.candidate_mode);
        candidate_block = c.candidate_block;
        candidate_top_k = c.candidate_top_k;
    }

    void set_attention(const ov::op::internal::DSV4AttentionConfig& c) {
        scale = c.scale;
        window = c.window;
        ratio = c.ratio;
    }

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, static_cast<uint8_t>(kind));
        seed = hash_combine(seed, ratio);
        seed = hash_combine(seed, key_offset);
        seed = hash_combine(seed, top_k);
        seed = hash_combine(seed, candidate_mode);
        seed = hash_combine(seed, candidate_block);
        seed = hash_combine(seed, candidate_top_k);
        seed = hash_combine(seed, scale);
        seed = hash_combine(seed, window);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs))
            return false;
        auto r = downcast<const dsv4>(rhs);
        return kind == r.kind && ratio == r.ratio && key_offset == r.key_offset && top_k == r.top_k && candidate_mode == r.candidate_mode &&
               candidate_block == r.candidate_block && candidate_top_k == r.candidate_top_k && scale == r.scale && window == r.window;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<dsv4>::save(ob);
        ob << make_data(&kind, sizeof(kind));
        ob << ratio << key_offset << top_k << candidate_mode << candidate_block << candidate_top_k << scale << window;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<dsv4>::load(ib);
        ib >> make_data(&kind, sizeof(kind));
        ib >> ratio >> key_offset >> top_k >> candidate_mode >> candidate_block >> candidate_top_k >> scale >> window;
    }
};

}  // namespace cldnn
