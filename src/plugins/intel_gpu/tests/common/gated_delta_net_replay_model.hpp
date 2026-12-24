// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/opsets/opset13.hpp"

namespace ov::test::intel_gpu {

enum class ReplayPattern {
    canonical,
    expose_pending_attention,
    fuse_qk_l2norm,
    non_iota_mask,
    convert_commit,
};

struct GatedDeltaNetReplayModel {
    std::shared_ptr<Model> model;
    OutputVector fused_inputs;
};

inline GatedDeltaNetReplayModel make_gated_delta_net_replay_model(Dimension batch,
                                                                 Dimension tokens,
                                                                 int64_t dk,
                                                                 int64_t dv,
                                                                 bool interleaved,
                                                                 ReplayPattern pattern = ReplayPattern::canonical,
                                                                 element::Type precision = element::f32) {
    using namespace ov::opset13;
    using ov::op::internal::GatedDeltaNet;

    constexpr int64_t hk = 2;
    constexpr int64_t hv = 4;
    constexpr int64_t pending = 4;

    const auto commit_type = pattern == ReplayPattern::convert_commit ? element::i64 : element::i32;
    const auto parameter = [&](const PartialShape& shape) {
        return std::make_shared<Parameter>(precision, shape);
    };
    ParameterVector parameters{
        parameter({batch, tokens, hk, dk}),
        parameter({batch, tokens, hk, dk}),
        parameter({batch, tokens, hv, dv}),
        parameter({batch, hv, dv, dk}),
        parameter({batch, tokens, hv, 1}),
        parameter({batch, tokens, hv, 1}),
        parameter({batch, pending, hk, dk}),
        parameter({batch, pending, hv, dv}),
        parameter({batch, pending, hv, 1}),
        parameter({batch, pending, hv, 1}),
        std::make_shared<Parameter>(element::i32, PartialShape{batch}),
        std::make_shared<Parameter>(commit_type, Shape{}),
    };
    const auto axes = [](const std::vector<int64_t>& values) {
        return Constant::create(element::i64, {values.size()}, values);
    };
    const auto batch_shape = std::make_shared<Gather>(std::make_shared<ShapeOf>(parameters[3]), axes({0}), axes({0}));
    const auto counts = std::make_shared<Reshape>(parameters[10], batch_shape, false);
    const std::vector<int32_t> indices = pattern == ReplayPattern::non_iota_mask ? std::vector<int32_t>{0, 2, 1, 3}
                                                                                : std::vector<int32_t>{0, 1, 2, 3};
    const auto positions = Constant::create(element::i32, {1, pending}, indices);
    const auto valid = std::make_shared<Less>(positions, std::make_shared<Unsqueeze>(counts, axes({1})));
    const auto mask = std::make_shared<Unsqueeze>(valid, axes({2, 3}));
    const auto zero = Constant::create(precision, Shape{}, {0.f});
    const auto mask_pending = [&](const Output<Node>& input) {
        const auto enabled = std::make_shared<Broadcast>(mask, std::make_shared<ShapeOf>(input));
        return std::make_shared<Select>(enabled, input, zero);
    };
    const auto expand_heads = [&](const Output<Node>& input) -> Output<Node> {
        if (interleaved) {
            return std::make_shared<Gather>(input, axes({0, 1, 0, 1}), axes({2}));
        }
        return input;
    };
    const auto squeeze = [&](const Output<Node>& input) {
        return std::make_shared<Squeeze>(input, axes({3}));
    };

    const auto layout = axes({0, 1, 3, 2});
    const auto state = std::make_shared<Transpose>(parameters[3], layout);
    const auto pk = expand_heads(mask_pending(parameters[6]));
    const auto replay = std::make_shared<GatedDeltaNet>(pk,
                                                        pk,
                                                        mask_pending(parameters[7]),
                                                        state,
                                                        squeeze(mask_pending(parameters[8])),
                                                        squeeze(mask_pending(parameters[9])));
    const auto live = std::make_shared<GatedDeltaNet>(expand_heads(parameters[0]),
                                                      expand_heads(parameters[1]),
                                                      parameters[2],
                                                      replay->output(1),
                                                      squeeze(parameters[4]),
                                                      squeeze(parameters[5]),
                                                      pattern == ReplayPattern::fuse_qk_l2norm);
    live->set_friendly_name("live_gdn");
    Output<Node> commit = parameters[11];
    if (pattern == ReplayPattern::convert_commit) {
        commit = std::make_shared<Convert>(commit, element::i32);
    }
    const auto enabled = std::make_shared<NotEqual>(commit, Constant::create(element::i32, Shape{}, {0}));
    const auto selected = std::make_shared<Select>(enabled, live->output(1), replay->output(1));
    OutputVector outputs{live->output(0), std::make_shared<Transpose>(selected, layout)};
    if (pattern == ReplayPattern::expose_pending_attention) {
        outputs.push_back(replay->output(0));
    }

    OutputVector fused_inputs(parameters.begin(), parameters.end());
    fused_inputs[10] = counts;
    return {std::make_shared<Model>(outputs, parameters), std::move(fused_inputs)};
}

}  // namespace ov::test::intel_gpu
