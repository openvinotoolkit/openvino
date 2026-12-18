// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cmath>

#include "openvino/opsets/opset13.hpp"

namespace tests {

struct RecurrentOptions {
    bool wrong_delta = false;
    bool nonzero_state = false;
    bool short_trip_count = false;
    bool wrong_output_index = false;
    bool expose_state = false;
};

inline std::shared_ptr<ov::Model> recurrent_model(const RecurrentOptions& options = {},
                                                 ov::element::Type type = ov::element::f32) {
    using namespace ov::opset13;
    using Value = ov::Output<ov::Node>;
    constexpr int64_t tokens = 16, heads = 3, key_width = 32, value_width = 48;
    const ov::Shape q_shape{1, tokens, heads, key_width}, v_shape{1, tokens, heads, value_width};
    const ov::Shape state_shape{1, heads, key_width, value_width}, scalar_shape{1, tokens, heads};
    auto integer = [](std::initializer_list<int64_t> values) {
        return Constant::create(ov::element::i64, {values.size()}, values);
    };
    auto scalar = [type](float value) { return Constant::create(type, {}, {value}); };
    auto normalize = [&](const Value& input) -> Value {
        auto sum = std::make_shared<ReduceSum>(std::make_shared<Power>(input, scalar(2)), integer({-1}), true);
        auto denominator = std::make_shared<Sqrt>(std::make_shared<Add>(sum, scalar(1e-6f)));
        return std::make_shared<Multiply>(input, std::make_shared<Divide>(scalar(1), denominator));
    };
    auto q = std::make_shared<Parameter>(type, q_shape);
    auto k = std::make_shared<Parameter>(type, q_shape);
    auto v = std::make_shared<Parameter>(type, v_shape);
    auto g = std::make_shared<Parameter>(type, scalar_shape);
    auto beta = std::make_shared<Parameter>(type, scalar_shape);
    auto normalized_q = std::make_shared<Multiply>(normalize(q), scalar(1.f / std::sqrt(float(key_width))));
    auto normalized_k = normalize(k);
    auto gate = std::make_shared<Multiply>(scalar(-1), std::make_shared<SoftPlus>(g));

    auto iteration = std::make_shared<Parameter>(ov::element::i64, ov::Shape{});
    auto state = std::make_shared<Parameter>(type, state_shape);
    auto decay = std::make_shared<Parameter>(type, scalar_shape);
    auto body_k = std::make_shared<Parameter>(type, q_shape);
    auto body_v = std::make_shared<Parameter>(type, v_shape);
    auto body_beta = std::make_shared<Parameter>(type, scalar_shape);
    auto body_q = std::make_shared<Parameter>(type, q_shape);
    auto buffer = std::make_shared<Parameter>(type, v_shape);
    auto at = [&](const Value& data) -> Value {
        return std::make_shared<Gather>(data, iteration, Constant::create(ov::element::i64, {}, {1}));
    };
    auto unsqueeze = [&](const Value& data, int64_t axis) -> Value {
        return std::make_shared<Unsqueeze>(data, Constant::create(ov::element::i64, {}, {axis}));
    };
    auto reshape = [&](const Value& data, const Value& shape, bool special_zero = false) -> Value {
        return std::make_shared<Reshape>(data, shape, special_zero);
    };
    auto gated_state = std::make_shared<Multiply>(state, unsqueeze(unsqueeze(at(decay), 2), 3));
    auto key = unsqueeze(at(body_k), 3);
    auto projected = std::make_shared<ReduceSum>(
        std::make_shared<Multiply>(gated_state, key), integer({-2}), false);
    Value delta = options.wrong_delta ? Value(std::make_shared<Add>(at(body_v), projected))
                                    : Value(std::make_shared<Subtract>(at(body_v), projected));
    auto scaled_delta = std::make_shared<Multiply>(delta, unsqueeze(at(body_beta), 2));
    auto updated = std::make_shared<Add>(gated_state, std::make_shared<Multiply>(key, unsqueeze(scaled_delta, 2)));
    auto output = std::make_shared<ReduceSum>(
        std::make_shared<Multiply>(updated, unsqueeze(at(body_q), 3)), integer({-2}), false);
    auto flat_buffer = reshape(buffer, integer({-1}));
    auto flat_size = std::make_shared<ReduceProd>(
        std::make_shared<ShapeOf>(buffer, ov::element::i64), Constant::create(ov::element::i64, {}, {0}), false);
    auto range = std::make_shared<Range>(Constant::create(ov::element::i64, {}, {0}), flat_size,
                                         Constant::create(ov::element::i64, {}, {1}), ov::element::i64);
    auto output_shape = integer({1, tokens, heads, value_width});
    Value output_index = options.wrong_output_index
        ? Value(std::make_shared<Add>(iteration, Constant::create(ov::element::i64, {}, {1})))
        : Value(iteration);
    auto indices = std::make_shared<Gather>(
        reshape(range, output_shape, true), output_index, Constant::create(ov::element::i64, {}, {1}));
    auto scatter = std::make_shared<ScatterNDUpdate>(flat_buffer, reshape(indices, integer({-1, 1})),
                                                    reshape(output, integer({-1})));
    auto updated_buffer = reshape(scatter, output_shape, true);
    auto condition = Constant::create(ov::element::boolean, {}, {true});
    auto body = std::make_shared<ov::Model>(
        ov::OutputVector{condition, updated, updated_buffer},
        ov::ParameterVector{iteration, state, decay, body_k, body_v, body_beta, body_q, buffer});
    auto loop = std::make_shared<Loop>(
        Constant::create(ov::element::i64, {}, {options.short_trip_count ? tokens - 1 : tokens}), condition);
    loop->set_function(body);
    loop->set_special_body_ports({0, 0});
    loop->set_merged_input(state, std::make_shared<Broadcast>(scalar(options.nonzero_state ? 1 : 0),
                                  integer({1, heads, key_width, value_width})), updated);
    loop->set_invariant_input(decay, std::make_shared<Exp>(gate));
    loop->set_invariant_input(body_k, normalized_k);
    loop->set_invariant_input(body_v, v);
    loop->set_invariant_input(body_beta, std::make_shared<Sigmoid>(beta));
    loop->set_invariant_input(body_q, normalized_q);
    loop->set_merged_input(buffer, std::make_shared<Broadcast>(scalar(0),
                                   integer({1, tokens, heads, value_width})), updated_buffer);
    auto loop_output = loop->get_iter_value(updated_buffer, -1);
    ov::OutputVector results{loop_output};
    if (options.expose_state)
        results.push_back(loop->get_iter_value(updated, -1));
    return std::make_shared<ov::Model>(results, ov::ParameterVector{q, k, v, g, beta});
}

}  // namespace tests
