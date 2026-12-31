// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/opsets/opset1.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::test {

// The steps of the query that the op applies: the query_norm / query_rope attributes. kExportedNormAndRope is the
// decomposed RMSNorm and RoPE of an exported model, which the plugin fuses into the indexer when it compiles the model.
enum class QSAIndexerQueryFusionType { kNormAndRope, kNormOnly, kRopeOnly, kNone, kExportedNormAndRope };

// The query RMSNorm gamma of exported_qsa_query.
inline std::vector<float> exported_qsa_query_gamma(size_t dim) {
    std::vector<float> gamma(dim);
    for (size_t i = 0; i < dim; i++) {
        gamma[i] = 0.5F + 0.25F * static_cast<float>(i % 5);
    }
    return gamma;
}

// The query preprocessing as exported: the RMSNorm x / sqrt(mean(x ^ 2) + eps) * gamma of the [B, L, H, D] query,
// transposed to [B, H, L, D], then the rotate-half RoPE of its first `rotary_dim` channels concatenated with the
// others. cos / sin are [B, L, rotary_dim].
inline ov::Output<ov::Node> exported_qsa_query(const ov::Output<ov::Node>& query,
                                               const ov::Output<ov::Node>& cos,
                                               const ov::Output<ov::Node>& sin,
                                               size_t rotary_dim,
                                               float eps) {
    using namespace ov::opset1;
    const auto type = query.get_element_type();
    const auto dim = static_cast<size_t>(query.get_partial_shape()[3].get_length());
    const auto i64 = [](const std::vector<int64_t>& values) {
        return Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
    };
    const auto scalar = [type](float value) {
        return Constant::create(type, ov::Shape{}, {value});
    };
    const auto mean = std::make_shared<ReduceMean>(std::make_shared<Power>(query, scalar(2.0F)), i64({-1}), true);
    const auto rms = std::make_shared<Sqrt>(std::make_shared<Add>(mean, scalar(eps)));
    const auto gamma = Constant::create(type, ov::Shape{1, 1, 1, dim}, exported_qsa_query_gamma(dim));
    const auto normed = std::make_shared<Multiply>(std::make_shared<Divide>(query, rms), gamma);
    const auto head_first = std::make_shared<Transpose>(normed, i64({0, 2, 1, 3}));
    const auto last_axis = i64({3});
    const auto rot = static_cast<int64_t>(rotary_dim);
    const auto split =
        std::make_shared<VariadicSplit>(head_first, last_axis, i64({rot, static_cast<int64_t>(dim) - rot}));
    const auto halves = std::make_shared<VariadicSplit>(split->output(0), last_axis, i64({rot / 2, rot / 2}));
    const auto negated = std::make_shared<Multiply>(halves->output(1), scalar(-1.0F));
    const auto rotated = std::make_shared<Concat>(ov::OutputVector{negated, halves->output(0)}, -1);
    const auto with_heads = [&](const ov::Output<ov::Node>& rows) {
        return std::make_shared<Unsqueeze>(rows, i64({1}));
    };
    const auto rope = std::make_shared<Add>(std::make_shared<Multiply>(split->output(0), with_heads(cos)),
                                            std::make_shared<Multiply>(rotated, with_heads(sin)));
    return std::make_shared<Concat>(ov::OutputVector{rope, split->output(1)}, -1);
}

// float <-> f32 / f16 / bf16 tensors.
inline std::vector<float> read_tensor_to_f32(const ov::Tensor& t) {
    std::vector<float> out(t.get_size());
    if (t.get_element_type() == ov::element::bf16) {
        std::copy_n(t.data<const ov::bfloat16>(), out.size(), out.begin());
    } else if (t.get_element_type() == ov::element::f16) {
        std::copy_n(t.data<const ov::float16>(), out.size(), out.begin());
    } else {
        std::copy_n(t.data<const float>(), out.size(), out.begin());
    }
    return out;
}

inline void write_f32_to_tensor(ov::Tensor& t, const std::vector<float>& data) {
    if (t.get_element_type() == ov::element::bf16) {
        std::copy(data.begin(), data.end(), t.data<ov::bfloat16>());
    } else if (t.get_element_type() == ov::element::f16) {
        std::copy(data.begin(), data.end(), t.data<ov::float16>());
    } else {
        std::copy(data.begin(), data.end(), t.data<float>());
    }
}

// Rotate-half RoPE of the first `rotary_dim` channels of `row`; cos_row / sin_row hold `rotary_dim` values each.
inline void rope_rotate_half(float* row, size_t rotary_dim, const float* cos_row, const float* sin_row) {
    const size_t half = rotary_dim / 2;
    for (size_t j = 0; j < half; j++) {
        const float x0 = row[j];
        const float x1 = row[j + half];
        row[j] = x0 * cos_row[j] - x1 * sin_row[j];
        row[j + half] = x1 * cos_row[j + half] + x0 * sin_row[j + half];
    }
}

// RMSNorm with the weight, then the RoPE of the first `rotary_dim` channels (the steps the op applies: `norm`, `rope`).
inline void query_row_ref(const float* src,
                          float* dst,
                          const float* weight,
                          size_t dim,
                          size_t rotary_dim,
                          float eps,
                          const float* cos_row,
                          const float* sin_row,
                          bool norm,
                          bool rope) {
    if (norm) {
        float sumsq = 0.0F;
        for (size_t d = 0; d < dim; d++) {
            sumsq += src[d] * src[d];
        }
        const float inv_rms = 1.0F / std::sqrt(sumsq / static_cast<float>(dim) + eps);
        for (size_t d = 0; d < dim; d++) {
            dst[d] = src[d] * inv_rms * weight[d];
        }
    } else {
        std::copy_n(src, dim, dst);
    }
    if (rope) {
        rope_rotate_half(dst, rotary_dim, cos_row, sin_row);
    }
}

}  // namespace ov::test
