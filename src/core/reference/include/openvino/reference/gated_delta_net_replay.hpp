// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "openvino/reference/convert.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::reference {

inline void gated_delta_net_replay(const TensorVector& inputs, TensorVector& outputs, bool grouped_heads) {
    const auto& q_shape = inputs[0].get_shape();
    const auto& v_shape = inputs[2].get_shape();
    const auto batch = v_shape[0];
    const auto tokens = v_shape[1];
    const auto qk_heads = q_shape[2];
    const auto heads = v_shape[2];
    const auto dk = q_shape[3];
    const auto dv = v_shape[3];
    const auto gate_width = inputs[4].get_shape()[3];
    const auto capacity = inputs[6].get_shape()[1];
    const auto scale = 1.0f / std::sqrt(static_cast<float>(dk));
    const bool commit_live = *static_cast<const uint8_t*>(inputs[11].data()) != 0;

    std::array<std::vector<float>, 10> converted_inputs;
    std::array<const float*, 10> data{};
    for (size_t i = 0; i < data.size(); ++i) {
        const auto& tensor = inputs[i];
        if (tensor.get_size() == 0) {
            continue;
        }
        if (tensor.get_element_type() == element::f32) {
            data[i] = tensor.data<const float>();
        } else {
            auto& storage = converted_inputs[i];
            storage.resize(tensor.get_size());
            convert(tensor.data<const float16>(), storage.data(), storage.size());
            data[i] = storage.data();
        }
    }

    std::array<std::vector<float>, 2> converted_outputs;
    std::array<float*, 2> results{};
    for (size_t i = 0; i < results.size(); ++i) {
        if (outputs[i].get_element_type() == element::f32) {
            results[i] = outputs[i].data<float>();
        } else {
            converted_outputs[i].resize(outputs[i].get_size());
            results[i] = converted_outputs[i].data();
        }
    }

    std::vector<float> row(dk);
    for (size_t b = 0; b < batch; ++b) {
        const int64_t count = inputs[10].get_element_type() == element::i64 ? inputs[10].data<const int64_t>()[b]
                                                                            : inputs[10].data<const int32_t>()[b];
        const size_t replay = count > 0 ? static_cast<size_t>(std::min<uint64_t>(capacity, count)) : 0;
        for (size_t h = 0; h < heads; ++h) {
            const auto qk_head = grouped_heads ? h / (heads / qk_heads) : h % qk_heads;
            for (size_t channel = 0; channel < dv; ++channel) {
                const auto state_offset = ((b * heads + h) * dv + channel) * dk;
                std::copy_n(data[3] + state_offset, dk, row.begin());
                const auto advance = [&](size_t token, bool pending) {
                    const auto time_offset = b * (pending ? capacity : tokens) + token;
                    const auto head_offset = time_offset * heads + h;
                    const auto* key = data[pending ? 6 : 1] + (time_offset * qk_heads + qk_head) * dk;
                    const auto* gate = data[pending ? 8 : 4] + head_offset * gate_width;
                    const auto value = data[pending ? 7 : 2][head_offset * dv + channel];
                    const auto beta = data[pending ? 9 : 5][head_offset];
                    for (size_t i = 0; i < dk; ++i) {
                        row[i] *= std::exp(gate[gate_width == 1 ? 0 : i]);
                    }
                    const auto delta = beta * (value - std::inner_product(row.begin(), row.end(), key, 0.0f));
                    for (size_t i = 0; i < dk; ++i) {
                        row[i] += key[i] * delta;
                    }
                };

                for (size_t t = 0; t < replay; ++t) {
                    advance(t, true);
                }
                if (!commit_live) {
                    std::copy(row.begin(), row.end(), results[1] + state_offset);
                }
                for (size_t t = 0; t < tokens; ++t) {
                    advance(t, false);
                    const auto time_offset = b * tokens + t;
                    const auto* query = data[0] + (time_offset * qk_heads + qk_head) * dk;
                    results[0][(time_offset * heads + h) * dv + channel] =
                        scale * std::inner_product(row.begin(), row.end(), query, 0.0f);
                }
                if (commit_live) {
                    std::copy(row.begin(), row.end(), results[1] + state_offset);
                }
            }
        }
    }

    for (size_t i = 0; i < results.size(); ++i) {
        if (!converted_outputs[i].empty()) {
            convert(results[i], outputs[i].data<float16>(), converted_outputs[i].size());
        }
    }
}

}  // namespace ov::reference
