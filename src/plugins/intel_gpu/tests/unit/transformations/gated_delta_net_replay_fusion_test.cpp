// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/gated_delta_net_replay_fusion.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "intel_gpu/op/gated_delta_net_replay.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/pass/manager.hpp"

namespace {
using namespace ov;
using namespace ov::opset13;
using ov::intel_gpu::op::GatedDeltaNetReplay;
using ov::op::internal::GatedDeltaNet;

std::shared_ptr<Model> make_replay_model(bool expose_pending_attention) {
    ParameterVector inputs;
    const auto parameter = [&](const PartialShape& shape, element::Type type = element::f32) {
        auto p = std::make_shared<Parameter>(type, shape);
        inputs.push_back(p);
        return p;
    };
    const auto axes = [](const std::vector<int64_t>& values) {
        return Constant::create(element::i64, {values.size()}, values);
    };

    const auto state = parameter({-1, 2, 8, 16});
    const auto count = parameter({-1}, element::i32);
    const auto commit = parameter({}, element::i32);
    const auto batch = std::make_shared<Gather>(std::make_shared<ShapeOf>(state), axes({0}), axes({0}));
    const auto counts = std::make_shared<Reshape>(count, batch, false);
    const auto positions = Constant::create(element::i32, {1, 3}, {0, 1, 2});
    const auto valid = std::make_shared<Less>(positions, std::make_shared<Unsqueeze>(counts, axes({1})));
    const auto mask = std::make_shared<Unsqueeze>(valid, axes({2, 3}));
    const auto mask_pending = [&](const PartialShape& shape) {
        const auto data = parameter(shape);
        const auto selected = std::make_shared<Broadcast>(mask, std::make_shared<ShapeOf>(data));
        return std::make_shared<Select>(selected, data, Constant::create(element::f32, {}, {0.f}));
    };
    const auto squeeze = [&](const Output<Node>& input) {
        return std::make_shared<Squeeze>(input, axes({3}));
    };

    const auto layout = axes({0, 1, 3, 2});
    const auto standard_state = std::make_shared<Transpose>(state, layout);
    const auto pk = mask_pending({-1, 3, 2, 16});
    const auto replay = std::make_shared<GatedDeltaNet>(pk,
                                                        pk,
                                                        mask_pending({-1, 3, 2, 8}),
                                                        standard_state,
                                                        squeeze(mask_pending({-1, 3, 2, 1})),
                                                        squeeze(mask_pending({-1, 3, 2, 1})));
    const auto live = std::make_shared<GatedDeltaNet>(parameter({-1, -1, 2, 16}),
                                                      parameter({-1, -1, 2, 16}),
                                                      parameter({-1, -1, 2, 8}),
                                                      replay->output(1),
                                                      squeeze(parameter({-1, -1, 2, 1})),
                                                      squeeze(parameter({-1, -1, 2, 1})));
    const auto condition = std::make_shared<NotEqual>(commit, Constant::create(element::i32, {}, {0}));
    const auto selected = std::make_shared<Select>(condition, live->output(1), replay->output(1));
    OutputVector outputs{live->output(0), std::make_shared<Transpose>(selected, layout)};
    if (expose_pending_attention) {
        outputs.push_back(replay->output(0));
    }
    return std::make_shared<Model>(outputs, inputs);
}

TEST(GatedDeltaNetReplayFusionTest, ReplacesBothOutputs) {
    const auto model = make_replay_model(false);
    pass::Manager manager;
    manager.register_pass<ov::intel_gpu::GatedDeltaNetReplayFusion>();
    manager.run_passes(model);

    const auto attention = model->get_results()[0]->input_value(0);
    const auto state = model->get_results()[1]->input_value(0);
    ASSERT_TRUE(is_type<GatedDeltaNetReplay>(attention.get_node()));
    EXPECT_EQ(attention.get_node(), state.get_node());
    EXPECT_EQ(attention.get_index(), 0);
    EXPECT_EQ(state.get_index(), 1);
    EXPECT_EQ(state.get_partial_shape(), (PartialShape{-1, 2, 8, 16}));
}

TEST(GatedDeltaNetReplayFusionTest, PreservesUsedPendingAttention) {
    const auto model = make_replay_model(true);
    pass::Manager manager;
    manager.register_pass<ov::intel_gpu::GatedDeltaNetReplayFusion>();
    manager.run_passes(model);

    EXPECT_TRUE(is_type<GatedDeltaNet>(model->get_results()[0]->get_input_node_ptr(0)));
    EXPECT_TRUE(is_type<Transpose>(model->get_results()[1]->get_input_node_ptr(0)));
    EXPECT_TRUE(is_type<GatedDeltaNet>(model->get_results()[2]->get_input_node_ptr(0)));
}
}  // namespace
