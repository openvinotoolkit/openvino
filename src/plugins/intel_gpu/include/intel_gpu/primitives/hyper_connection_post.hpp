// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <vector>

#include "primitive.hpp"

namespace cldnn {

/// @brief mHC branch update, ov::op::internal::GatedResidual with kind MANIFOLD and mode WRITE:
/// out[.., d, :] = y[.., :] * post[.., d] + sum_s comb[.., s, d] * residual[.., s, :].
/// Inputs (in this order): y [.., D], residual [.., C*D], post [.., C], comb [.., C, C] ([src][dst]).
/// Output [.., C*D].
struct hyper_connection_post : public primitive_base<hyper_connection_post> {
    CLDNN_DECLARE_PRIMITIVE(hyper_connection_post)

    hyper_connection_post() : primitive_base("", {}) {}

    hyper_connection_post(const primitive_id& id, const std::vector<input_info>& inputs, int64_t n_streams, int64_t hidden_size)
        : primitive_base(id, inputs),
          n_streams(n_streams),
          hidden_size(hidden_size) {}

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, n_streams);
        seed = hash_combine(seed, hidden_size);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        auto rhs_casted = downcast<const hyper_connection_post>(rhs);
        return n_streams == rhs_casted.n_streams && hidden_size == rhs_casted.hidden_size;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<hyper_connection_post>::save(ob);
        ob << n_streams;
        ob << hidden_size;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<hyper_connection_post>::load(ib);
        ib >> n_streams;
        ib >> hidden_size;
    }

    int64_t n_streams = 4;    ///< C
    int64_t hidden_size = 0;  ///< D
};

}  // namespace cldnn
