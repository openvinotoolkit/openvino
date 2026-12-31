// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// ggml hyper-connection operations (Qwen4 and DeepSeek-V4 residual streams).
// Shapes are OpenVINO order, the reverse of ggml's ne.

#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_residual.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

using namespace ov::op;

namespace {
// Builder case 106 passes flattened residual streams and the parameters of the
// manifold projection. Ordinary ggml HC nodes still take precomputed gates.
OutputVector manifold_connection(const NodeContext& context, internal::GatedResidual::Mode mode) {
    using Op = internal::GatedResidual;
    num_inputs_check(context, 4, 4);
    const auto width = context.get_attribute<int64_t>("hidden_size");
    const auto streams = context.get_attribute<int64_t>("streams");
    const auto iterations = context.get_attribute<int64_t>("sinkhorn_iterations");
    FRONT_END_OP_CONVERSION_CHECK(width > 0 && streams == 4 && iterations > 0,
                                  "Expected four residual streams, positive width and positive Sinkhorn iterations");
    Op::Config config;
    config.kind = Op::Kind::MANIFOLD;
    config.mode = mode;
    config.hc_count = streams;
    config.hidden_size = width;
    config.produce_write_gate = mode == Op::Mode::READ;
    config.epsilon = context.get_attribute<float>("eps");
    config.mix_eps = context.get_attribute<float>("mix_eps");
    config.sinkhorn_iterations = iterations;
    OutputVector inputs{context.get_input(0)};
    if (mode == Op::Mode::READ) {
        const auto channels = static_dim(context.get_input(0), -1, "manifold residual");
        inputs.push_back(v0::Constant::create(ov::element::f32, {static_cast<size_t>(channels)}, {1.f}));
    }
    for (int i = 1; i < 4; ++i)
        inputs.push_back(to_type(context.get_input(i), ov::element::f32));
    const auto node = std::make_shared<Op>(inputs, config);
    node->set_friendly_name(context.get_name());
    return node->outputs();
}
}  // namespace

// ggml_dsv4_hc_pre: x [1, T, hc, E] collapsed to [1, 1, T, E] by per-stream weights [1, 1, T, hc],
// or (gated) scale * sum_h x * sigmoid(gate) with a gate shaped like x.
OutputVector translate_dsv4_hc_pre(const NodeContext& context) {
    if (context.get_op_case() == 106)
        return manifold_connection(context, internal::GatedResidual::Mode::READ);
    num_inputs_check(context, 2, 2);
    auto x = to_type(context.get_input(0), ov::element::f32);
    auto weights = to_type(context.get_input(1), ov::element::f32);
    const int64_t streams = static_dim(x, -2, "DSV4_HC_PRE input");
    const bool gated = context.get_attribute<bool>("gated", weights.get_partial_shape() == x.get_partial_shape());
    ov::Output<ov::Node> factors =
        gated ? std::make_shared<v0::Sigmoid>(weights)->output(0)
              : std::make_shared<v1::Reshape>(weights, i64s({0, -1, streams, 1}), true)->output(0);
    ov::Output<ov::Node> summed =
        std::make_shared<v1::ReduceSum>(std::make_shared<v1::Multiply>(x, factors), i64s({2}), false);
    const float scale = context.get_attribute<float>("scale", 1.0f);
    if (scale != 1.0f)
        summed = std::make_shared<v1::Multiply>(summed, v0::Constant::create(ov::element::f32, {}, {scale}));
    return rename_outputs_with_suffix({std::make_shared<v0::Unsqueeze>(summed, i64s({1}))}, context.get_name());
}

// ggml_dsv4_hc_post: out[t, dst] = x[t] * post[t, dst] + sum_src comb[t, src, dst] * residual[t, src]
// with x [1, 1, T, E], residual [1, T, hc, E], post [1, 1, T, hc] and the optional comb
// [1, T, hc_src, hc_dst]; without comb the residual passes through per stream.
OutputVector translate_dsv4_hc_post(const NodeContext& context) {
    if (context.get_op_case() == 106)
        return manifold_connection(context, internal::GatedResidual::Mode::WRITE);
    num_inputs_check(context, 3, 4);
    auto residual = to_type(context.get_input(1), ov::element::f32);
    const int64_t width = static_dim(residual, -1, "DSV4_HC_POST residual");
    const int64_t streams = static_dim(residual, -2, "DSV4_HC_POST residual");
    auto x =
        std::make_shared<v1::Reshape>(to_type(context.get_input(0), ov::element::f32), i64s({0, -1, 1, width}), true);
    auto post =
        std::make_shared<v1::Reshape>(to_type(context.get_input(2), ov::element::f32), i64s({0, -1, streams, 1}), true);
    ov::Output<ov::Node> carried = residual;
    if (context.get_input_size() == 4)
        carried = std::make_shared<v0::MatMul>(to_type(context.get_input(3), ov::element::f32), residual, true, false);
    auto result = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(x, post), carried);
    return rename_outputs_with_suffix({result}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
