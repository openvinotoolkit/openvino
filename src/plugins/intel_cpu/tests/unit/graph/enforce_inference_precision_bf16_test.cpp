// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "graph.h"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

using namespace ov::intel_cpu;

namespace {

const std::string matmul_before_name = "matmul_before";
const std::string cumsum_name = "cumsum";
const std::string softmax_name = "softmax";
const std::string matmul_after_name = "matmul_after";

NodePtr find_graph_node_by_name(const Graph& graph, const std::string& name) {
    for (const auto& node : graph.GetNodes()) {
        if (node->getName() == name || node->getOriginalLayers().find(name) != std::string::npos) {
            return node;
        }
    }
    return nullptr;
}

std::shared_ptr<const ov::Model> create_model_with_tagged_node() {
    const auto shape = ov::Shape{1, 32};
    const auto weights_shape = ov::Shape{32, 32};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto matmul_before =
        std::make_shared<ov::op::v0::MatMul>(input,
                                             ov::op::v0::Constant::create(ov::element::f32, weights_shape, {1.0f}));
    matmul_before->set_friendly_name(matmul_before_name);

    auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1});
    auto cumsum = std::make_shared<ov::op::v0::CumSum>(matmul_before, axis);
    cumsum->set_friendly_name(cumsum_name);
    ov::disable_conversion(cumsum, ov::element::f32, ov::element::bf16);

    auto island_softmax = std::make_shared<ov::op::v8::Softmax>(cumsum, 1);
    island_softmax->set_friendly_name(softmax_name);

    auto matmul_after =
        std::make_shared<ov::op::v0::MatMul>(island_softmax,
                                             ov::op::v0::Constant::create(ov::element::f32, weights_shape, {1.0f}));
    matmul_after->set_friendly_name(matmul_after_name);
    auto output = std::make_shared<ov::op::v0::Convert>(matmul_after, ov::element::bf16);

    return std::make_shared<const ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(output)},
                                             ov::ParameterVector{input});
}

void expect_node_precision(const NodePtr& node, const ov::element::Type& precision) {
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->getOriginalInputPrecisionAtPort(0), precision) << node->getName();
    EXPECT_EQ(node->getOriginalOutputPrecisionAtPort(0), precision) << node->getName();
}

}  // namespace

TEST(EnforceInferencePrecisionBF16Test, KeepsFp32IslandBetweenMandatoryBF16Nodes) {
    Config config;
    config.inferencePrecision = ov::element::bf16;
    config.inferencePrecisionSetExplicitly = true;

    auto context = std::make_shared<GraphContext>(config, nullptr, false);
    Graph graph;
    graph.Init(create_model_with_tagged_node(), context);

    expect_node_precision(find_graph_node_by_name(graph, matmul_before_name), ov::element::bf16);
    expect_node_precision(find_graph_node_by_name(graph, cumsum_name), ov::element::f32);
    expect_node_precision(find_graph_node_by_name(graph, softmax_name), ov::element::f32);
    expect_node_precision(find_graph_node_by_name(graph, matmul_after_name), ov::element::bf16);
}

namespace {

// position_ids (i32) -> Unsqueeze -> Convert(f32) * inv_freq -> Concat(x, x) -> Sin, Cos -> q * cos + q * sin ->
// MatMul. The angles are computed with a Multiply, so that Pattern 1 of Graph::EnforceInferencePrecision (a MatMul fed
// by a Convert of integers is kept in f32 with the subgraphs around it) does not apply. No node name contains another
// one: the nodes are looked up by substring.
std::shared_ptr<ov::Model> create_rope_angles_model() {
    constexpr size_t length = 16, half_dim = 8;
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, length});
    auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, length, 2 * half_dim});
    auto positions = std::make_shared<ov::op::v0::Convert>(
        std::make_shared<ov::op::v0::Unsqueeze>(position_ids,
                                                ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1})),
        ov::element::f32);
    positions->set_friendly_name("positions");
    auto angles = std::make_shared<ov::op::v1::Multiply>(
        positions,
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
    angles->set_friendly_name("angles");
    auto table = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{angles, angles}, -1);
    table->set_friendly_name("table");
    auto cos = std::make_shared<ov::op::v0::Cos>(table);
    cos->set_friendly_name("cos");
    auto sin = std::make_shared<ov::op::v0::Sin>(table);
    sin->set_friendly_name("sin");
    auto q_cos = std::make_shared<ov::op::v1::Multiply>(q, cos);
    q_cos->set_friendly_name("q_rot_c");
    auto rotated = std::make_shared<ov::op::v1::Add>(q_cos, std::make_shared<ov::op::v1::Multiply>(q, sin));
    rotated->set_friendly_name("rotated");
    auto projection = std::make_shared<ov::op::v0::MatMul>(
        rotated,
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2 * half_dim, 2 * half_dim}, {1.0f}));
    projection->set_friendly_name("projection");
    auto output = std::make_shared<ov::op::v0::Convert>(projection, ov::element::bf16);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(output)},
                                       ov::ParameterVector{position_ids, q});
}

}  // namespace

// Under bf16, DisableFP16CompForRopeAngles marks the angle chain with the (f32, f16) form (rt_info only): Node reads it
// as "keep the original precision", which EnforceInferencePrecision honors node by node. The angles stay f32, while the
// rotation of q and the projection are enforced to bf16.
TEST(EnforceInferencePrecisionBF16Test, KeepsRopeAnglesMarkedByDisableFP16CompForRopeAngles) {
    const auto model = create_rope_angles_model();
    const auto nodes = model->get_ordered_ops().size();
    EXPECT_FALSE(ov::pass::DisableFP16CompForRopeAngles().run_on_model(model));
    EXPECT_EQ(model->get_ordered_ops().size(), nodes);
    for (const auto& node : model->get_ordered_ops()) {
        const auto& name = node->get_friendly_name();
        // the node-local form only: disable_conversion(node, f16) would be propagated by
        // MarkSugraphsToKeepInMixedPrecision (run inside ConvertPrecision)
        EXPECT_FALSE(ov::is_conversion_disabled(node, ov::element::f16)) << name;
        const bool angle = name == "positions" || name == "angles" || name == "table" || name == "cos" || name == "sin";
        if (angle) {
            EXPECT_TRUE(ov::is_conversion_disabled(node, ov::element::f32, ov::element::f16)) << name;
        }
        if (name == "q_rot_c" || name == "rotated" || name == "projection") {
            EXPECT_FALSE(ov::is_conversion_disabled(node, ov::element::f32, ov::element::f16)) << name;
        }
    }

    Config config;
    config.inferencePrecision = ov::element::bf16;
    config.inferencePrecisionSetExplicitly = true;
    auto context = std::make_shared<GraphContext>(config, nullptr, false);
    Graph graph;
    graph.Init(model, context);

    for (const auto& name : {"table", "cos", "sin"}) {
        const auto node = find_graph_node_by_name(graph, name);
        ASSERT_NE(node, nullptr) << name;
        expect_node_precision(node, ov::element::f32);
        EXPECT_TRUE(node->keepOrigPrecision()) << name;
    }
    // the input of the angle Multiply is the integer positions when the Convert is fused into it; q stays f32 at the
    // input of the rotation, as a model input read by an Eltwise
    const auto expect_output_precision = [&](const std::string& name, const ov::element::Type& precision) {
        const auto node = find_graph_node_by_name(graph, name);
        ASSERT_NE(node, nullptr) << name;
        EXPECT_EQ(node->getOriginalOutputPrecisionAtPort(0), precision) << name;
    };
    expect_output_precision("positions", ov::element::f32);
    expect_output_precision("angles", ov::element::f32);
    for (const auto& name : {"q_rot_c", "rotated", "projection"}) {
        const auto node = find_graph_node_by_name(graph, name);
        ASSERT_NE(node, nullptr) << name;
        expect_output_precision(name, ov::element::bf16);
        EXPECT_FALSE(node->keepOrigPrecision()) << name;
    }
}
