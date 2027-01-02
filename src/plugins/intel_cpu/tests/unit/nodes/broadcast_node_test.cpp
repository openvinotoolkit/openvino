// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>

#include "graph.h"
#include "openvino/core/model.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"

using namespace ov::intel_cpu;

// The graph skips nodes with an empty output, so call the node directly to check it is safe on its own.
TEST(BroadcastNodeTest, PlainExecuteWithEmptyOutputIsNoOp) {
    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1});
    const auto target_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 1});
    const auto broadcast = std::make_shared<ov::op::v1::Broadcast>(data, target_shape);
    const std::shared_ptr<const ov::Model> model =
        std::make_shared<ov::Model>(ov::OutputVector{broadcast}, ov::ParameterVector{data});

    Config config;
    const auto context = std::make_shared<GraphContext>(config, std::make_shared<WeightsSharing>(), false);
    Graph graph;
    graph.CreateGraph(model, context);

    const auto& nodes = graph.GetNodes();
    const auto it = std::find_if(nodes.begin(), nodes.end(), [](const NodePtr& node) {
        return node->getType() == Type::Broadcast;
    });
    ASSERT_NE(it, nodes.end());
    const auto& broadcast_node = *it;
    ASSERT_FALSE(broadcast_node->isDynamicNode());
    ASSERT_TRUE(broadcast_node->getChildEdgeAt(0)->getMemory().getShape().hasZeroDims());

    dnnl::stream strm(context->getEngine());
    EXPECT_NO_THROW(broadcast_node->executeStatic(strm));
}
