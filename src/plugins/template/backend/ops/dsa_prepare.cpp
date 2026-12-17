// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "openvino/op/dsa_prepare.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "evaluate_node.hpp"

using namespace ov;

template <>
bool evaluate_node<ov::op::internal::DSAPrepare>(std::shared_ptr<ov::Node> node,
                                                 ov::TensorVector& outputs,
                                                 const ov::TensorVector& inputs) {
    using Op = ov::op::internal::DSAPrepare;
    const auto block = static_cast<size_t>(ov::as_type_ptr<Op>(node)->get_key_block_size());
    const auto& raw = inputs[Op::InputIdx::RAW_INDEX_KEYS];
    if (raw.get_element_type() != element::f32)
        return false;
    const auto& past = inputs[Op::InputIdx::PAST_BLOCK_INDEX_KEYS];
    const auto& lengths = inputs[Op::InputIdx::KEY_LENGTH];
    const auto& tail = inputs[Op::InputIdx::PAST_INCOMPLETE_RAW_KEYS];
    const auto& bias = inputs[Op::InputIdx::POOL_BIAS];
    const auto shape = raw.get_shape();
    OPENVINO_ASSERT(shape.size() == 3 && shape[2] % 2 == 0);
    const auto batch = shape[0], count = shape[1], width = shape[2], dim = width / 2;
    const auto cache = past.get_shape();
    OPENVINO_ASSERT(cache.size() == 3 && cache[0] == batch && cache[2] == dim);
    OPENVINO_ASSERT(tail.get_shape() == Shape({batch, block - 1, width}));
    OPENVINO_ASSERT(bias.get_shape() == Shape({dim, block}));
    OPENVINO_ASSERT(lengths.get_size() == 1 || lengths.get_size() == batch);
    std::vector<size_t> previous(batch);
    size_t blocks = 0;
    for (size_t n = 0; n < batch; ++n) {
        const auto i = lengths.get_size() == 1 ? 0 : n;
        const auto len = lengths.get_element_type() == element::i32 ? lengths.data<const int32_t>()[i]
                                                                    : lengths.data<const int64_t>()[i];
        OPENVINO_ASSERT(len >= 0 && static_cast<size_t>(len) >= count);
        previous[n] = static_cast<size_t>(len) - count;
        OPENVINO_ASSERT(previous[n] / block <= cache[1]);
        blocks = std::max(blocks, static_cast<size_t>(len) / block);
    }
    auto& pooled = outputs[Op::OutputIdx::BLOCK_INDEX_KEYS];
    auto& remainder = outputs[Op::OutputIdx::INCOMPLETE_RAW_KEYS];
    pooled.set_shape({batch, blocks, dim});
    remainder.set_shape(tail.get_shape());
    std::fill_n(pooled.data<float>(), pooled.get_size(), 0.f);
    std::fill_n(remainder.data<float>(), remainder.get_size(), 0.f);
    std::vector<float> scores(block);
    for (size_t n = 0; n < batch; ++n) {
        const auto cached = previous[n] / block;
        if (cached)
            std::copy_n(past.data<const float>() + n * cache[1] * dim,
                        cached * dim,
                        pooled.data<float>() + n * blocks * dim);
        // Only the unfinished block needs to be combined with this call's rows.
        const auto pending = previous[n] % block;
        const auto row = [&](size_t i) {
            return i < pending ? tail.data<const float>() + (n * (block - 1) + i) * width
                               : raw.data<const float>() + (n * count + i - pending) * width;
        };
        size_t start = 0;
        for (; start + block <= pending + count; start += block) {
            for (size_t c = 0; c < dim; ++c) {
                float peak = -std::numeric_limits<float>::infinity();
                for (size_t s = 0; s < block; ++s) {
                    scores[s] = row(start + s)[dim + c] + bias.data<const float>()[c * block + s];
                    peak = std::max(peak, scores[s]);
                }
                float sum = 0, weight = 0;
                for (size_t s = 0; s < block; ++s) {
                    const auto w = std::exp(scores[s] - peak);
                    sum += w * row(start + s)[c];
                    weight += w;
                }
                pooled.data<float>()[(n * blocks + cached + start / block) * dim + c] = sum / weight;
            }
        }
        for (size_t i = start; i < pending + count; ++i)
            std::copy_n(row(i), width, remainder.data<float>() + (n * (block - 1) + i - start) * width);
    }
    return true;
}
