// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_transformations/moe_topology.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

#include "moe/moe_infer_utils.hpp"
#include "moe_transformations/apply_moe_device_routed_transforms.hpp"
#include "moe_transformations/device_routed_moe_transform.hpp"
#include "moe_transformations/moe_transformation.hpp"
#include "moe_transformations/moe_unroll_patterns.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "partitioning/online/group.hpp"
#include "partitioning/online/snapshot.hpp"
#include "partitioning/patterns/moe.hpp"

namespace {

enum class Routing { SOFTMAX_TOPK, TOPK_SOFTMAX, SIGMOID_BIAS, SCALED, UNNORMALIZED };

struct Graph {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Node> scatter;
    std::shared_ptr<ov::op::v11::TopK> topk;
    std::shared_ptr<ov::op::v1::ReduceSum> reduction;
};

Graph make_moe(Routing routing, bool grouped = false, size_t tokens = 1, int64_t k = 2, bool shared = false) {
    size_t experts = 4;  // non-const: the weight lambda below must actually capture it
    constexpr size_t hidden = 8, intermediate = 16;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{tokens, hidden});
    auto logits = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{tokens, experts});
    input->set_friendly_name("hidden");
    logits->set_friendly_name("selection_input");
    ov::Output<ov::Node> selection = logits;
    std::shared_ptr<ov::Node> probabilities;
    if (routing == Routing::SOFTMAX_TOPK || routing == Routing::SCALED) {
        probabilities = std::make_shared<ov::op::v8::Softmax>(logits, 1);
        selection = probabilities;
    } else if (routing == Routing::SIGMOID_BIAS) {
        probabilities = std::make_shared<ov::op::v0::Sigmoid>(logits);
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{experts}, {0.9f, -0.7f, 0.3f, 0.0f});
        selection = std::make_shared<ov::op::v1::Add>(probabilities, bias);
    }
    auto topk = std::make_shared<ov::op::v11::TopK>(selection,
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {k}),
                                                    -1,
                                                    ov::op::v11::TopK::Mode::MAX,
                                                    ov::op::v11::TopK::SortType::SORT_VALUES);
    ov::Output<ov::Node> scores = topk->output(0);
    if (routing == Routing::SIGMOID_BIAS)
        scores = std::make_shared<ov::op::v6::GatherElements>(probabilities, topk->output(1), 1);
    if (routing == Routing::TOPK_SOFTMAX) {
        scores = std::make_shared<ov::op::v8::Softmax>(scores, 1);
    } else if (routing != Routing::UNNORMALIZED) {
        ov::Output<ov::Node> denominator =
            std::make_shared<ov::op::v1::ReduceSum>(scores,
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                    true);
        if (routing == Routing::SIGMOID_BIAS)
            denominator =
                std::make_shared<ov::op::v1::Add>(denominator,
                                                  ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f}));
        scores = std::make_shared<ov::op::v1::Divide>(scores, denominator);
        if (routing == Routing::SCALED) {
            auto scales = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{experts}, {0.5f, 1.5f, 0.8f, 2.0f});
            auto selected_scales =
                std::make_shared<ov::op::v8::Gather>(scales,
                                                     topk->output(1),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
            scores = std::make_shared<ov::op::v1::Multiply>(scores, selected_scales);
        }
    }
    auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{tokens, experts}, {0.0f});
    auto indices = std::make_shared<ov::op::v0::Convert>(topk->output(1), ov::element::i32);
    auto scatter = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        zero,
        indices,
        scores,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}));
    auto transposed =
        std::make_shared<ov::op::v1::Transpose>(scatter,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0}));
    auto routing_weights = std::make_shared<ov::op::v1::Reshape>(
        transposed,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<size_t>{experts, tokens, 1}),
        false);
    auto tile = std::make_shared<ov::op::v0::Tile>(
        input,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<size_t>{experts, 1}));
    auto batched = std::make_shared<ov::op::v1::Reshape>(
        tile,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<size_t>{experts, tokens, hidden}),
        false);
    auto weight = [grouped, experts](size_t rows, size_t cols, int seed) -> ov::Output<ov::Node> {
        std::vector<int8_t> values(experts * rows * cols);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<int8_t>((i * 3 + i / (rows * cols) + static_cast<size_t>(seed)) % 8) - 4;
        ov::Shape shape = grouped ? ov::Shape{experts, rows, cols / 4, 4} : ov::Shape{experts, rows, cols};
        auto compressed = ov::op::v0::Constant::create(ov::element::i4, shape, values);
        auto converted = std::make_shared<ov::op::v0::Convert>(compressed, ov::element::f32);
        shape.back() = 1;
        auto scales = ov::op::v0::Constant::create(ov::element::f32, shape, {0.0625f});
        ov::Output<ov::Node> result = std::make_shared<ov::op::v1::Multiply>(converted, scales);
        if (grouped)
            result = std::make_shared<ov::op::v1::Reshape>(
                result,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<size_t>{experts, rows, cols}),
                false);
        return std::make_shared<ov::op::v0::Convert>(result, ov::element::f32);
    };
    auto gate = std::make_shared<ov::op::v0::MatMul>(batched, weight(intermediate, hidden, 1), false, true);
    auto up = std::make_shared<ov::op::v0::MatMul>(batched, weight(intermediate, hidden, 2), false, true);
    auto activation = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
    auto down = std::make_shared<ov::op::v0::MatMul>(activation, weight(hidden, intermediate, 3), false, true);
    auto expert_output = std::make_shared<ov::op::v1::Reshape>(
        down,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<size_t>{experts, tokens, hidden}),
        false);
    auto weighted = std::make_shared<ov::op::v1::Multiply>(expert_output, routing_weights);
    auto reduction =
        std::make_shared<ov::op::v1::ReduceSum>(weighted,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                false);
    ov::Output<ov::Node> output = reduction;
    if (shared)
        output = std::make_shared<ov::op::v1::Add>(
            output,
            std::make_shared<ov::op::v0::MatMul>(
                input,
                ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden, hidden}, {0.125f}),
                false,
                false));
    return {std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input, logits}),
            scatter,
            topk,
            reduction};
}

ov::TensorVector evaluate(const std::shared_ptr<ov::Model>& original) {
    // Model::evaluate has no sub-byte Gather or GatherElements evaluator.
    // Widen storage losslessly in a REFERENCE COPY and express the 2D
    // GatherElements as batched Gather; the graph under test stays packed INT4.
    auto model = original->clone();
    for (const auto& node : model->get_ordered_ops()) {
        if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            if (constant->get_element_type() == ov::element::i4)
                ov::replace_node(constant,
                                 ov::op::v0::Constant::create(ov::element::i8,
                                                              constant->get_shape(),
                                                              constant->cast_vector<int8_t>()));
        } else if (auto gather = ov::as_type_ptr<ov::op::v6::GatherElements>(node)) {
            EXPECT_EQ(gather->get_axis(), 1);
            EXPECT_EQ(gather->get_input_partial_shape(0).rank(), ov::Rank(2));
            ov::replace_node(
                gather,
                std::make_shared<ov::op::v8::Gather>(gather->input_value(0),
                                                     gather->input_value(1),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}),
                                                     1));
        }
    }
    model->validate_nodes_and_infer_types();
    ov::TensorVector inputs;
    for (const auto& parameter : model->get_parameters()) {
        ov::Tensor tensor(ov::element::f32, parameter->get_shape());
        for (size_t i = 0; i < tensor.get_size(); ++i)
            tensor.data<float>()[i] = static_cast<float>((i * 7 + 3) % 19) / 8.0f - 1.0f;
        inputs.push_back(tensor);
    }
    ov::TensorVector outputs;
    for (const auto& output : model->outputs())
        outputs.emplace_back(output.get_element_type(), output.get_shape());
    EXPECT_TRUE(model->evaluate(outputs, inputs));
    return outputs;
}

class GenericMoETest : public ::testing::TestWithParam<std::tuple<Routing, bool, int64_t>> {};

TEST_P(GenericMoETest, DeviceRoutingPreservesScoresAndSlicesOnlySelectedExperts) {
    const auto [routing, grouped, k] = GetParam();
    auto graph = make_moe(routing, grouped, 1, k, true);
    const auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
    ASSERT_TRUE(topology);
    EXPECT_EQ(topology->num_experts, 4u);
    EXPECT_EQ(topology->num_selected, static_cast<size_t>(k));
    EXPECT_EQ(topology->scores, graph.scatter->input_value(2));
    const auto before = evaluate(graph.model);
    ASSERT_TRUE(ov::npuw::ApplyMoEDeviceRoutedTransforms().run_on_model(graph.model));
    graph.model->validate_nodes_and_infer_types();
    const auto after = evaluate(graph.model);
    ASSERT_EQ(before[0].get_shape(), after[0].get_shape());
    for (size_t i = 0; i < before[0].get_size(); ++i)
        EXPECT_NEAR(before[0].data<float>()[i], after[0].data<float>()[i], 1e-5f);
    size_t sparse_matmuls = 0;
    for (const auto& node : graph.model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::MatMul>(node) && node->get_output_shape(0).size() == 3) {
            EXPECT_EQ(node->get_output_shape(0)[0], static_cast<size_t>(k));
            ++sparse_matmuls;
        }
        EXPECT_FALSE(ov::is_type<ov::op::v12::ScatterElementsUpdate>(node));
    }
    EXPECT_EQ(sparse_matmuls, 3u);
}

INSTANTIATE_TEST_SUITE_P(RoutingSemantics,
                         GenericMoETest,
                         ::testing::Combine(::testing::Values(Routing::SOFTMAX_TOPK,
                                                              Routing::TOPK_SOFTMAX,
                                                              Routing::SIGMOID_BIAS,
                                                              Routing::SCALED,
                                                              Routing::UNNORMALIZED),
                                            ::testing::Bool(),
                                            ::testing::Values(int64_t{1}, int64_t{2}, int64_t{4})));

// Exercise the complete boundary independently of the legacy Scatter lookup.
// Layout 0: [E,T,1]; layout 1: [E,1,T,1]; layout 2: [E,T,1,1].
std::shared_ptr<ov::Node> configure_score_boundary(Graph& graph,
                                                   size_t views,
                                                   size_t layout,
                                                   bool reverse_multiply,
                                                   bool scatter_v3) {
    auto weighted = ov::as_type_ptr<ov::op::v1::Multiply>(graph.reduction->input_value(0).get_node_shared_ptr());
    auto transpose = weighted->input_value(1).get_node_shared_ptr()->input_value(0).get_node_shared_ptr();
    const auto tokens = graph.topk->get_input_shape(0)[0];
    const ov::Shape score_shape =
        layout == 0 ? ov::Shape{4, tokens, 1} : (layout == 1 ? ov::Shape{4, 1, tokens, 1} : ov::Shape{4, tokens, 1, 1});
    const std::vector<int64_t> axes =
        layout == 0 ? std::vector<int64_t>{2} : (layout == 1 ? std::vector<int64_t>{1, 3} : std::vector<int64_t>{2, 3});
    ov::Output<ov::Node> scores = transpose;
    for (size_t i = 0; i < views; ++i) {
        if (i == (views == 1 ? 0 : 1)) {
            scores = std::make_shared<ov::op::v0::Unsqueeze>(
                scores,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes));
        } else {
            const auto shape = i == 0 ? ov::Shape{4, tokens} : score_shape;
            scores = std::make_shared<ov::op::v1::Reshape>(
                scores,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{shape.size()}, shape),
                false);
        }
    }
    ov::Output<ov::Node> expert = weighted->input_value(0);
    if (layout != 0) {
        auto shape = score_shape;
        shape.back() = 8;
        expert = std::make_shared<ov::op::v1::Reshape>(
            expert,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{shape.size()}, shape),
            false);
    }
    weighted->input(0).replace_source_output(reverse_multiply ? scores : expert);
    weighted->input(1).replace_source_output(reverse_multiply ? expert : scores);
    std::shared_ptr<ov::Node> scatter = graph.scatter;
    if (scatter_v3) {
        scatter = std::make_shared<ov::op::v3::ScatterElementsUpdate>(graph.scatter->input_value(0),
                                                                      graph.scatter->input_value(1),
                                                                      graph.scatter->input_value(2),
                                                                      graph.scatter->input_value(3));
        ov::replace_node(graph.scatter, scatter);
        // Do not retain an obsolete consumer of the router outputs: Snapshot
        // expects every live consumer to belong to the model being partitioned.
        graph.scatter = scatter;
    }
    ov::Output<ov::Node> indices = graph.topk->output(1);
    for (const auto type : {ov::element::i32, ov::element::i64, ov::element::i32, ov::element::i64})
        indices = std::make_shared<ov::op::v0::Convert>(indices, type);
    scatter->input(1).replace_source_output(indices);
    graph.model->validate_nodes_and_infer_types();
    return scatter;
}

class BatchedMoEBoundaryTest : public ::testing::TestWithParam<std::tuple<size_t, size_t, bool, bool>> {};

TEST_P(BatchedMoEBoundaryTest, SharedPatternPreservesHostIsolationAndDeviceNumerics) {
    const auto [views, layout, reverse_multiply, scatter_v3] = GetParam();
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const size_t tokens : {size_t{1}, size_t{7}}) {
        SCOPED_TRACE(tokens);
        auto graph = make_moe(Routing::SIGMOID_BIAS, true, tokens, 2, true);
        const auto scatter = configure_score_boundary(graph, views, layout, reverse_multiply, scatter_v3);
        const auto topology = pattern.match(graph.reduction);
        ASSERT_TRUE(topology);
        EXPECT_TRUE(pattern.has_expert_candidate(graph.reduction));
        EXPECT_EQ(topology->topk, graph.topk);
        EXPECT_EQ(topology->indices, graph.topk->output(1));
        EXPECT_EQ(topology->scores, scatter->input_value(2));
        EXPECT_EQ(topology->num_experts, 4u);
        EXPECT_EQ(topology->num_selected, 2u);
        EXPECT_EQ(ov::npuw::moe::can_device_route(*topology), tokens == 1);

        auto snapshot = std::make_shared<ov::npuw::online::Snapshot>(graph.model);
        snapshot->buildGraph();
        ov::pass::GraphRewrite host;
        host.add_matcher<ov::npuw::patterns::moe::BatchedExpert>(snapshot, "expert");
        host.run_on_model(graph.model);
        EXPECT_EQ(graph.topk->get_rt_info().at(ov::npuw::patterns::moe::RT_INFO_MOE_K).as<size_t>(), 2u);
        EXPECT_EQ(snapshot->getNodeToGroupMap()->at(topology->weighted_output)->isolatedTag(), "expert");
        EXPECT_EQ(snapshot->getNodeToGroupMap()->at(graph.reduction)->isolatedTag() == "expert", tokens == 1);
        if (tokens == 1) {
            const auto expected = evaluate(graph.model);
            ASSERT_TRUE(ov::npuw::ApplyMoEDeviceRoutedTransforms().run_on_model(graph.model));
            const auto actual = evaluate(graph.model);
            ASSERT_EQ(actual[0].get_shape(), expected[0].get_shape());
            for (size_t i = 0; i < actual[0].get_size(); ++i)
                EXPECT_NEAR(actual[0].data<float>()[i], expected[0].data<float>()[i], 1e-5f);
        } else {
            const auto nodes = graph.model->get_ordered_ops();
            EXPECT_FALSE(ov::npuw::pass::DeviceRoutedMoETransform().run_on_model(graph.model));
            EXPECT_EQ(nodes, graph.model->get_ordered_ops());
        }
    }
}

TEST(GenericMoETopologyTest, ExpertCandidateKeepsLenientChecksSeparateFromDeviceEligibility) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const bool unsupported_expert : {false, true}) {
        SCOPED_TRACE(unsupported_expert);
        auto graph = make_moe(Routing::TOPK_SOFTMAX);
        const auto topology = pattern.match(graph.reduction);
        ASSERT_TRUE(topology);
        if (unsupported_expert) {
            const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(topology->expert_output.get_node_shared_ptr());
            ASSERT_NE(reshape, nullptr);
            const auto down = ov::as_type_ptr<ov::op::v0::MatMul>(reshape->get_input_node_shared_ptr(0));
            ASSERT_NE(down, nullptr);
            auto reverse =
                std::make_shared<ov::op::v1::Reverse>(down->input_value(0),
                                                      ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
                                                      ov::op::v1::Reverse::Mode::INDEX);
            down->input(0).replace_source_output(reverse);
        } else {
            auto intermediate = std::make_shared<ov::op::v0::Convert>(graph.topk->output(1), ov::element::f32);
            auto indices = std::make_shared<ov::op::v0::Convert>(intermediate, ov::element::i32);
            graph.scatter->input(1).replace_source_output(indices);
        }
        graph.model->validate_nodes_and_infer_types();
        EXPECT_FALSE(pattern.match(graph.reduction));
        EXPECT_TRUE(pattern.has_expert_candidate(graph.reduction));
    }
}

TEST(GenericMoETopologyTest, ExpertCandidateRequiresTiledBatchedExperts) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const bool invalid_tile : {false, true}) {
        SCOPED_TRACE(invalid_tile);
        auto graph = make_moe(Routing::TOPK_SOFTMAX);
        const auto topology = pattern.match(graph.reduction);
        ASSERT_TRUE(topology);
        if (invalid_tile) {
            topology->tile->input(1).replace_source_output(
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 1}));
        } else {
            const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(topology->expert_output.get_node_shared_ptr());
            ASSERT_NE(reshape, nullptr);
            const auto down = ov::as_type_ptr<ov::op::v0::MatMul>(reshape->get_input_node_shared_ptr(0));
            ASSERT_NE(down, nullptr);
            auto weight =
                std::make_shared<ov::op::v8::Gather>(down->input_value(1),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
            down->input(1).replace_source_output(weight);
            graph.model->validate_nodes_and_infer_types();
        }
        EXPECT_FALSE(pattern.match(graph.reduction));
        EXPECT_FALSE(pattern.has_expert_candidate(graph.reduction));
    }
}

TEST(GenericMoETopologyTest, ExpertCandidateDoesNotWeakenStrictRouterShapeChecks) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const ov::Shape& logits_shape : {ov::Shape{1, 4}, ov::Shape{2, 5}}) {
        SCOPED_TRACE(logits_shape);
        auto graph = make_moe(Routing::TOPK_SOFTMAX, false, 2);
        ASSERT_TRUE(pattern.match(graph.reduction));

        auto logits = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, logits_shape);
        graph.topk->input(0).replace_source_output(logits);
        graph.model->add_parameters({logits});
        ASSERT_NO_THROW(graph.model->validate_nodes_and_infer_types());

        EXPECT_FALSE(pattern.match(graph.reduction));
        EXPECT_TRUE(pattern.has_expert_candidate(graph.reduction));
    }
}

INSTANTIATE_TEST_SUITE_P(ScoreViews,
                         BatchedMoEBoundaryTest,
                         ::testing::Combine(::testing::Values(size_t{1}, size_t{2}, size_t{7}),
                                            ::testing::Values(size_t{0}, size_t{1}, size_t{2}),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

TEST(GenericMoETopologyTest, DeclarativeBoundaryRejectsExcessScoreViewsWithoutMutation) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX);
    configure_score_boundary(graph, 8, 0, false, false);
    const auto nodes = graph.model->get_ordered_ops();
    EXPECT_FALSE(ov::npuw::moe::BatchedMoEPattern().match(graph.reduction));
    EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
    EXPECT_FALSE(ov::npuw::pass::DeviceRoutedMoETransform().run_on_model(graph.model));
    EXPECT_EQ(nodes, graph.model->get_ordered_ops());
}

TEST(GenericMoETopologyTest, DeclarativeBoundaryRejectsEscapingValuesWithoutMutation) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (size_t boundary = 0; boundary < 5; ++boundary) {
        SCOPED_TRACE(boundary);
        auto graph = make_moe(Routing::TOPK_SOFTMAX);
        const auto topology = pattern.match(graph.reduction);
        ASSERT_TRUE(topology);
        const ov::OutputVector values{graph.scatter,
                                      topology->score_transpose,
                                      topology->broadcast_scores,
                                      topology->expert_output,
                                      topology->weighted_output};
        graph.model->add_results({std::make_shared<ov::op::v0::Result>(values[boundary])});
        const auto nodes = graph.model->get_ordered_ops();
        EXPECT_FALSE(pattern.match(graph.reduction));
        EXPECT_FALSE(ov::npuw::pass::DeviceRoutedMoETransform().run_on_model(graph.model));
        EXPECT_EQ(nodes, graph.model->get_ordered_ops());
    }
}

TEST(GenericMoETopologyTest, DeclarativeBoundaryRejectsInvalidPermutationAndIndexConversions) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const bool invalid_permutation : {false, true}) {
        auto graph = make_moe(Routing::TOPK_SOFTMAX, false, 4);
        const auto topology = pattern.match(graph.reduction);
        ASSERT_TRUE(topology);
        if (invalid_permutation) {
            topology->score_transpose->input(1).replace_source_output(
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1}));
        } else {
            graph.scatter->input(1).replace_source_output(std::make_shared<ov::op::v0::Convert>(
                std::make_shared<ov::op::v0::Convert>(graph.topk->output(1), ov::element::f32),
                ov::element::i64));
        }
        graph.model->validate_nodes_and_infer_types();
        EXPECT_FALSE(pattern.match(graph.reduction));
    }
}

TEST(GenericMoETopologyTest, PureBoundaryPatternDoesNotRetainModelsOrStaleMatches) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    std::weak_ptr<ov::Node> reduction;
    {
        auto graph = make_moe(Routing::TOPK_SOFTMAX);
        reduction = graph.reduction;
        ASSERT_TRUE(pattern.match(graph.reduction));
        graph.scatter->input(0).replace_source_output(
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {1.0f}));
        EXPECT_FALSE(pattern.match(graph.reduction));
        graph.scatter->input(0).replace_source_output(
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.0f}));
        EXPECT_TRUE(pattern.match(graph.reduction));
    }
    EXPECT_TRUE(reduction.expired());
}

TEST(GenericMoETopologyTest, SharedPatternCoversGroupedAndPlainWeightsOutsideLegacySkeletons) {
    for (const bool plain_weights : {false, true}) {
        auto graph = make_moe(Routing::SIGMOID_BIAS, true, 7);
        if (plain_weights) {
            for (const auto& node : graph.model->get_ordered_ops()) {
                if (const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(node))
                    matmul->input(1).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::f32, matmul->get_input_shape(1), {0.125f}));
            }
            graph.model->validate_nodes_and_infer_types();
        }
        const auto topology = ov::npuw::moe::BatchedMoEPattern().match(graph.reduction);
        ASSERT_TRUE(topology);
        auto snapshot = std::make_shared<ov::npuw::online::Snapshot>(graph.model);
        snapshot->buildGraph();
        ov::pass::GraphRewrite legacy;
        legacy.add_matcher<ov::npuw::patterns::moe::GPTOSSExpert>(snapshot, "expert");
        legacy.add_matcher<ov::npuw::patterns::moe::Qwen3Expert>(snapshot, "expert");
        legacy.add_matcher<ov::npuw::patterns::moe::Gemma4Expert>(snapshot, "expert");
        legacy.add_matcher<ov::npuw::patterns::moe::GPTOSSRouter>(snapshot, "router");
        legacy.add_matcher<ov::npuw::patterns::moe::Qwen3Router>(snapshot, "router");
        legacy.add_matcher<ov::npuw::patterns::moe::Gemma4Router>(snapshot, "router");
        legacy.run_on_model(graph.model);
        EXPECT_NE(snapshot->getNodeToGroupMap()->at(topology->weighted_output)->isolatedTag(), "expert");
        EXPECT_FALSE(graph.topk->get_rt_info().count(ov::npuw::patterns::moe::RT_INFO_MOE_K));
        ov::pass::GraphRewrite generic;
        generic.add_matcher<ov::npuw::patterns::moe::BatchedExpert>(snapshot, "expert");
        generic.run_on_model(graph.model);
        EXPECT_EQ(snapshot->getNodeToGroupMap()->at(topology->weighted_output)->isolatedTag(), "expert");
        EXPECT_EQ(graph.topk->get_rt_info().at(ov::npuw::patterns::moe::RT_INFO_MOE_K).as<size_t>(), 2u);
    }
}

TEST(GenericMoETopologyTest, HostMatcherTagsSigmoidBiasAndGroupedWeightsWithoutNames) {
    auto graph = make_moe(Routing::SIGMOID_BIAS, true, 7);
    auto snapshot = std::make_shared<ov::npuw::online::Snapshot>(graph.model);
    snapshot->buildGraph();
    ov::pass::GraphRewrite rewrite;
    rewrite.add_matcher<ov::npuw::patterns::moe::BatchedExpert>(snapshot, "expert");
    rewrite.run_on_model(graph.model);
    ASSERT_TRUE(graph.topk->get_rt_info().count(ov::npuw::patterns::moe::RT_INFO_MOE_K));
    EXPECT_EQ(graph.topk->get_rt_info().at(ov::npuw::patterns::moe::RT_INFO_MOE_K).as<size_t>(), 2u);
    auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
    ASSERT_TRUE(topology);
    EXPECT_EQ(topology->weighted_output->get_rt_info().at(ov::npuw::patterns::moe::RT_INFO_MOE_K).as<size_t>(), 2u);
    EXPECT_EQ(snapshot->getNodeToGroupMap()->at(topology->weighted_output)->isolatedTag(), "expert");
    EXPECT_NE(snapshot->getNodeToGroupMap()->at(topology->reduction)->isolatedTag(), "expert");
    EXPECT_FALSE(ov::npuw::pass::DeviceRoutedMoETransform().run_on_model(graph.model));
}

TEST(GenericMoETopologyTest, LegacyRouterUsesSelectionKInsteadOfAnUnrelatedScoreTopK) {
    for (const bool legacy_first : {false, true}) {
        ov::ResultVector results;
        ov::ParameterVector parameters;
        std::vector<std::shared_ptr<ov::op::v11::TopK>> selections, score_topks;
        for (const int64_t score_k : {3, 4}) {
            auto graph = make_moe(Routing::UNNORMALIZED, false, 1, 2);
            // Match GPTOSS's legacy score pattern, but keep the actual expert
            // selection TopK separate (K=2 in both layers).
            auto weight = std::make_shared<ov::op::v1::Multiply>(
                ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 8}, {0.125f}),
                ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f}));
            auto matmul =
                std::make_shared<ov::op::v0::MatMul>(graph.model->get_parameters()[0],
                                                     std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32),
                                                     false,
                                                     true);
            auto biased =
                std::make_shared<ov::op::v1::Add>(matmul,
                                                  ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {0.0f}));
            auto score_topk = std::make_shared<ov::op::v11::TopK>(
                biased,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {score_k}),
                1,
                ov::op::v11::TopK::Mode::MAX,
                ov::op::v11::TopK::SortType::SORT_VALUES);
            score_topk->set_friendly_name("layer" + std::to_string(score_k) + ".router/score_topk");
            auto softmax = std::make_shared<ov::op::v8::Softmax>(score_topk->output(0), 1);
            auto scores =
                std::make_shared<ov::op::v8::Slice>(softmax,
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
            graph.scatter->input(2).replace_source_output(scores);
            graph.model->validate_nodes_and_infer_types();
            ASSERT_TRUE(ov::npuw::moe::match_batched_moe(graph.scatter));
            results.push_back(graph.model->get_results()[0]);
            parameters.insert(parameters.end(),
                              graph.model->get_parameters().begin(),
                              graph.model->get_parameters().end());
            selections.push_back(graph.topk);
            score_topks.push_back(score_topk);
        }
        auto model = std::make_shared<ov::Model>(results, parameters);
        auto snapshot = std::make_shared<ov::npuw::online::Snapshot>(model);
        snapshot->buildGraph();
        ov::pass::GraphRewrite rewrite;
        if (legacy_first)
            rewrite.add_matcher<ov::npuw::patterns::moe::GPTOSSRouter>(snapshot, "router");
        rewrite.add_matcher<ov::npuw::patterns::moe::BatchedExpert>(snapshot, "expert");
        if (!legacy_first)
            rewrite.add_matcher<ov::npuw::patterns::moe::GPTOSSRouter>(snapshot, "router");
        EXPECT_NO_THROW(rewrite.run_on_model(model));
        for (const auto& topk : selections)
            EXPECT_EQ(topk->get_rt_info().at(ov::npuw::patterns::moe::RT_INFO_MOE_K).as<size_t>(), 2u);
        for (const auto& topk : score_topks)
            EXPECT_FALSE(topk->get_rt_info().count(ov::npuw::patterns::moe::RT_INFO_MOE_K));
    }
}

TEST(GenericMoETopologyTest, RejectsNonzeroScatterBaseWithoutMutation) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX);
    graph.scatter->input(0).replace_source_output(
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {1.0f}));
    const auto original = graph.model->get_ordered_ops();
    EXPECT_FALSE(ov::npuw::pass::DeviceRoutedMoETransform().run_on_model(graph.model));
    EXPECT_EQ(original, graph.model->get_ordered_ops());
}

TEST(GenericMoETopologyTest, RejectsTopKValuesUsedAsIndices) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX);
    graph.scatter->input(1).replace_source_output(
        std::make_shared<ov::op::v0::Convert>(graph.topk->output(0), ov::element::i32));
    EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
}

TEST(GenericMoETopologyTest, AcceptsExpertAxisAndRejectsTokenAxis) {
    for (const int64_t axis : {1, -1, 0, -2}) {
        SCOPED_TRACE(axis);
        auto graph = make_moe(Routing::TOPK_SOFTMAX, false, 4, 4);
        graph.topk->set_axis(axis);
        graph.model->validate_nodes_and_infer_types();
        EXPECT_EQ(ov::npuw::moe::match_batched_moe(graph.scatter).has_value(), axis == 1 || axis == -1);
    }
}

TEST(GenericMoETopologyTest, RejectsReductionScatter) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX);
    ov::as_type_ptr<ov::op::v12::ScatterElementsUpdate>(graph.scatter)
        ->set_reduction(ov::op::v12::ScatterElementsUpdate::Reduction::PROD);
    EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
}

TEST(GenericMoETopologyTest, FullDevicePipelineAcceptsBothTopKIndexTypes) {
    for (const auto index_type : {ov::element::i32, ov::element::i64}) {
        for (const bool grouped : {false, true}) {
            SCOPED_TRACE(index_type.get_type_name());
            auto graph = make_moe(Routing::TOPK_SOFTMAX, grouped);
            graph.topk->set_index_element_type(index_type);
            graph.model->validate_nodes_and_infer_types();
            // make_moe also inserts an i32 Convert before the scatter.
            const auto before = evaluate(graph.model);
            ASSERT_TRUE(ov::npuw::ApplyMoEDeviceRoutedTransforms().run_on_model(graph.model));
            const auto after = evaluate(graph.model);
            ASSERT_EQ(before[0].get_shape(), after[0].get_shape());
            for (size_t i = 0; i < before[0].get_size(); ++i)
                EXPECT_NEAR(before[0].data<float>()[i], after[0].data<float>()[i], 1e-5f);
            size_t packed_gathers = 0;
            for (const auto& node : graph.model->get_ordered_ops()) {
                const auto gather = ov::as_type_ptr<ov::op::v8::Gather>(node);
                if (gather && gather->get_input_element_type(0) == ov::element::i4) {
                    ++packed_gathers;
                    EXPECT_EQ(gather->get_input_shape(0).size(), 2u);
                }
            }
            EXPECT_EQ(packed_gathers, 3u);
        }
    }
}

TEST(GenericMoETopologyTest, RejectsPDPDExpertScalesWithoutMutationEvenWhenAllExpertsAreSelected) {
    for (const int64_t k : {2, 4}) {
        auto graph = make_moe(Routing::UNNORMALIZED, false, 1, k);
        auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
        ASSERT_TRUE(topology);
        for (const auto& node : topology->expert_nodes) {
            if (auto mm = ov::as_type_ptr<ov::op::v0::MatMul>(node)) {
                auto base = ov::op::v0::Constant::create(ov::element::f32, mm->get_input_shape(1), {1.0f});
                auto scales = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.0f, 2.0f, 3.0f, 4.0f});
                mm->input(1).replace_source_output(std::make_shared<ov::op::v1::Multiply>(
                    base,
                    scales,
                    ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::PDPD, 0)));
                break;
            }
        }
        graph.model->validate_nodes_and_infer_types();
        const auto original_nodes = graph.model->get_ordered_ops();
        EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
        EXPECT_FALSE(ov::npuw::pass::DeviceRoutedMoETransform().run_on_model(graph.model));
        EXPECT_EQ(original_nodes, graph.model->get_ordered_ops());
    }
}

TEST(GenericMoETopologyTest, RequestedDeviceRoutingDoesNotSilentlyRunDense) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX);
    graph.scatter->input(0).replace_source_output(
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {1.0f}));
    EXPECT_THROW(ov::npuw::ApplyMoEDeviceRoutedTransforms().run_on_model(graph.model), ov::Exception);
}

TEST(GenericMoETopologyTest, RejectsSharedProjectionFeatureAxisWithoutChangingNumerics) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX, false, 1, 4);
    const auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
    ASSERT_TRUE(topology);
    auto logits = graph.model->get_parameters().at(1);
    ov::replace_node(logits, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {1.0f, 3.0f, 2.0f, 4.0f}));
    graph.model->remove_parameter(logits);
    std::vector<float> values(4 * 8);
    for (size_t index = 0; index < values.size(); ++index)
        values[index] = static_cast<float>(index / 8 + 1);
    auto shifted =
        std::make_shared<ov::op::v1::Add>(topology->expert_output,
                                          ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {10.0f}));
    auto projection =
        std::make_shared<ov::op::v0::MatMul>(shifted,
                                             ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 8}, values),
                                             false,
                                             true);
    topology->weighted_output->input(0).replace_source_output(projection);
    graph.model->validate_nodes_and_infer_types();
    const auto before = evaluate(graph.model);
    ASSERT_EQ(before[0].get_shape(), (ov::Shape{1, 4}));
    EXPECT_NE(before[0].data<float>()[0], before[0].data<float>()[3]);
    const auto original_nodes = graph.model->get_ordered_ops();
    EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
    EXPECT_FALSE(ov::npuw::pass::DeviceRoutedMoETransform().run_on_model(graph.model));
    EXPECT_EQ(original_nodes, graph.model->get_ordered_ops());
    const auto after = evaluate(graph.model);
    ASSERT_EQ(before[0].get_shape(), after[0].get_shape());
    for (size_t feature = 0; feature < before[0].get_size(); ++feature)
        EXPECT_NEAR(before[0].data<float>()[feature], after[0].data<float>()[feature], 1e-6f);
}

TEST(GenericMoETopologyTest, RejectsUnsupportedActivationPrefixBeforeHostIsolation) {
    for (const size_t tokens : {size_t{1}, size_t{7}}) {
        SCOPED_TRACE(tokens);
        auto graph = make_moe(Routing::TOPK_SOFTMAX, false, tokens);
        const auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
        ASSERT_TRUE(topology);
        const auto tile_users = topology->tile->output(0).get_target_inputs();
        ASSERT_EQ(tile_users.size(), 1u);
        auto view = ov::as_type_ptr<ov::op::v1::Reshape>(tile_users.begin()->get_node()->shared_from_this());
        ASSERT_TRUE(view);
        const auto consumers = view->output(0).get_target_inputs();
        auto relu = std::make_shared<ov::op::v0::Relu>(view);
        for (auto input : consumers)
            input.replace_source_output(relu);
        graph.model->validate_nodes_and_infer_types();
        const auto original_nodes = graph.model->get_ordered_ops();
        EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
        auto snapshot = std::make_shared<ov::npuw::online::Snapshot>(graph.model);
        snapshot->buildGraph();
        ov::pass::GraphRewrite rewrite;
        rewrite.add_matcher<ov::npuw::patterns::moe::BatchedExpert>(snapshot, "expert");
        rewrite.run_on_model(graph.model);
        EXPECT_FALSE(graph.topk->get_rt_info().count(ov::npuw::patterns::moe::RT_INFO_MOE_K));
        EXPECT_NE(snapshot->getNodeToGroupMap()->at(topology->weighted_output)->isolatedTag(), "expert");
        EXPECT_EQ(original_nodes, graph.model->get_ordered_ops());
    }
}

TEST(GenericMoETopologyTest, RejectsReductionAcrossHiddenInsteadOfExperts) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX);
    auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
    ASSERT_TRUE(topology);
    topology->reduction->input(1).replace_source_output(
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}));
    graph.model->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
}

TEST(GenericMoETopologyTest, RejectsExpertViewsThatMixTokensAndFeatures) {
    auto graph = make_moe(Routing::TOPK_SOFTMAX, false, 2);
    const auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
    ASSERT_TRUE(topology);
    for (const auto& node : topology->expert_nodes) {
        if (ov::is_type<ov::op::v1::Reshape>(node) && node->input_value(0).get_node_shared_ptr() == topology->tile) {
            node->input(1).replace_source_output(
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {4, 1, 16}));
        } else if (ov::is_type<ov::op::v0::MatMul>(node)) {
            node->input(1).replace_source_output(
                ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 16, 16}, {0.125f}));
        }
    }
    graph.model->validate_nodes_and_infer_types();
    EXPECT_EQ(graph.model->get_output_shape(0), (ov::Shape{2, 8}));
    EXPECT_FALSE(ov::npuw::moe::match_batched_moe(graph.scatter));
}

std::shared_ptr<ov::Model> make_host_expert_model(bool grouped, size_t tokens, bool mixed_precision = false) {
    auto graph = make_moe(Routing::SIGMOID_BIAS, grouped, tokens);
    auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
    if (!topology)
        throw std::runtime_error("Test expert topology did not match");
    if (mixed_precision) {
        // Exercise a real FP16 expert arm whose output is converted to f32
        // before the final mixture, rather than a no-op Convert.
        graph.model->get_parameters()[0]->set_element_type(ov::element::f16);
        for (const auto& node : topology->expert_nodes) {
            if (auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node))
                convert->set_destination_type(ov::element::f16);
            for (auto input : node->inputs()) {
                if (auto constant =
                        ov::as_type_ptr<ov::op::v0::Constant>(input.get_source_output().get_node_shared_ptr())) {
                    if (constant->get_element_type() == ov::element::f32)
                        input.replace_source_output(ov::op::v0::Constant::create(ov::element::f16,
                                                                                 constant->get_shape(),
                                                                                 constant->cast_vector<float>()));
                }
            }
        }
        topology->weighted_output->input(0).replace_source_output(
            std::make_shared<ov::op::v0::Convert>(topology->expert_output, ov::element::f32));
        graph.model->validate_nodes_and_infer_types();
        topology = ov::npuw::moe::match_batched_moe(graph.scatter);
        if (!topology)
            throw std::runtime_error("Mixed-precision expert topology did not match");
    }
    // Reproduce the partition boundary: hidden state, broadcast router scores,
    // and original compressed constants become parameters/closures.
    auto scores = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, topology->broadcast_scores.get_shape());
    scores->set_friendly_name("router_scores");
    topology->weighted_output->input(1).replace_source_output(scores);
    auto hidden = graph.model->get_parameters()[0];
    ov::ParameterVector parameters{hidden, scores};
    std::unordered_map<std::shared_ptr<ov::Node>, std::shared_ptr<ov::op::v0::Parameter>> closures;
    for (const auto& node : topology->expert_nodes) {
        for (auto input : node->inputs()) {
            auto constant = ov::as_type_ptr<ov::op::v0::Constant>(input.get_source_output().get_node_shared_ptr());
            if (!constant || constant->get_shape().size() < 3)
                continue;
            auto& parameter = closures[constant];
            if (!parameter) {
                parameter =
                    std::make_shared<ov::op::v0::Parameter>(constant->get_element_type(), constant->get_shape());
                parameter->set_friendly_name(constant->get_friendly_name());
                parameters.push_back(parameter);
            }
            input.replace_source_output(parameter);
        }
    }
    ov::Output<ov::Node> output = tokens == 1 ? topology->reduction->output(0) : topology->weighted_output->output(0);
    return std::make_shared<ov::Model>(ov::OutputVector{output}, parameters);
}

TEST(GenericMoETopologyTest, HostGroupedClosuresAndTopOneDecode) {
    for (const bool grouped : {false, true}) {
        for (const size_t k : {size_t{1}, size_t{2}}) {
            auto model = make_host_expert_model(grouped, 1);
            auto experts = ov::npuw::function::MoEExperts::from(model, k, 16);
            ASSERT_TRUE(experts) << "grouped=" << grouped << " k=" << k;
            ASSERT_EQ(experts->_transformed_models.size(), 1u);
            const auto& transformed = experts->_transformed_models.begin()->second;
            EXPECT_EQ(transformed->get_output_shape(0), (ov::Shape{1, 8}));
            for (const auto& entry : experts->_param_mapping)
                EXPECT_EQ(entry.second.size(), k);
        }
    }
}

enum class WeightOffset { ADD, SUBTRACT, REVERSE_SUBTRACT };

class GenericMoEHostWeightChainTest : public ::testing::TestWithParam<std::tuple<bool, WeightOffset, bool, size_t>> {};

TEST_P(GenericMoEHostWeightChainTest, LowersClosureExpressionsAndPreservesSelectedExpertNumerics) {
    const auto [grouped, offset_op, shared_metadata, k] = GetParam();
    auto graph = make_moe(Routing::UNNORMALIZED, grouped, 1, static_cast<int64_t>(k));
    std::shared_ptr<ov::Node> shared_weight;
    for (const auto& node : graph.model->get_ordered_ops()) {
        const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        if (!matmul)
            continue;
        const auto weight_shape = matmul->get_input_shape(1);
        // Gate/up share a complete expression. A closure reused by two MatMuls
        // must still have exactly K bindings, not two independently unrolled sets.
        if (shared_weight && shared_weight->get_output_shape(0) == weight_shape) {
            matmul->input(1).replace_source_output(shared_weight);
            continue;
        }
        auto dequant = matmul->input_value(1).get_node_shared_ptr()->input_value(0);
        if (grouped)
            dequant = dequant.get_node_shared_ptr()->input_value(0);
        const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(dequant.get_node_shared_ptr());
        ASSERT_TRUE(multiply);
        auto metadata_shape = multiply->get_input_shape(1);
        if (shared_metadata)
            metadata_shape[0] = 1;
        std::vector<float> offsets(ov::shape_size(metadata_shape)), scales(offsets.size());
        for (size_t i = 0; i < offsets.size(); ++i) {
            offsets[i] = static_cast<float>(1 + i % 7) / 4.0f;
            scales[i] = static_cast<float>(1 + i % 5) / 32.0f;
        }
        auto zero_point = ov::op::v0::Constant::create(ov::element::f32, metadata_shape, offsets);
        auto scale = ov::op::v0::Constant::create(ov::element::f32, metadata_shape, scales);
        ov::Output<ov::Node> shifted;
        if (offset_op == WeightOffset::ADD)
            shifted = std::make_shared<ov::op::v1::Add>(multiply->input_value(0), zero_point);
        else if (offset_op == WeightOffset::SUBTRACT)
            shifted = std::make_shared<ov::op::v1::Subtract>(multiply->input_value(0), zero_point);
        else
            shifted = std::make_shared<ov::op::v1::Subtract>(zero_point, multiply->input_value(0));
        // Reuse zero_point within the expression as well as across projections.
        ov::Output<ov::Node> weight =
            std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(shifted, scale), zero_point);
        // A lower-rank constant is shared, even when its feature size equals E
        // (group_size == E == 4). It must not be sliced as an expert operand.
        const auto width = weight.get_shape().back();
        std::vector<float> feature_scales(width);
        for (size_t i = 0; i < width; ++i)
            feature_scales[i] = static_cast<float>(i + 1) / static_cast<float>(width);
        auto feature_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{width}, feature_scales);
        feature_scale->set_friendly_name("shared_feature_scale_" + matmul->get_friendly_name());
        weight = std::make_shared<ov::op::v1::Multiply>(weight, feature_scale);
        if (grouped)
            weight = std::make_shared<ov::op::v1::Reshape>(
                weight,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{weight_shape.size()}, weight_shape),
                false);
        auto converted = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32);
        matmul->input(1).replace_source_output(converted);
        if (!shared_weight)
            shared_weight = converted;
    }
    graph.model->validate_nodes_and_infer_types();
    const auto topology = ov::npuw::moe::match_batched_moe(graph.scatter);
    ASSERT_TRUE(topology) << "The host regression must exercise a supported structural contract";

    auto hidden = graph.model->get_parameters()[0];
    auto scores = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, topology->broadcast_scores.get_shape());
    scores->set_friendly_name("router_scores");
    topology->weighted_output->input(1).replace_source_output(scores);
    auto reference =
        std::make_shared<ov::Model>(ov::OutputVector{topology->reduction}, ov::ParameterVector{hidden, scores});
    auto host = reference->clone();
    ov::TensorVector inputs{ov::Tensor(ov::element::f32, hidden->get_shape()),
                            ov::Tensor(ov::element::f32, scores->get_shape())};
    // Reproduce the host partition boundary: packed weights, zero points and
    // scales, including the lower-rank shared feature scale, become closures.
    for (const auto& node : host->get_ordered_ops()) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (!constant ||
            (constant->get_shape().size() < 3 && constant->get_friendly_name().find("shared_feature_scale_") != 0))
            continue;
        auto parameter = std::make_shared<ov::op::v0::Parameter>(constant->get_element_type(), constant->get_shape());
        parameter->set_friendly_name(constant->get_friendly_name());
        host->add_parameters({parameter});
        ov::Tensor tensor(constant->get_element_type(), constant->get_shape());
        std::memcpy(tensor.data(), constant->get_data_ptr(), tensor.get_byte_size());
        inputs.push_back(tensor);
        ov::replace_node(constant, parameter);
    }
    host->validate_nodes_and_infer_types();
    const auto experts = ov::npuw::function::MoEExperts::from(host, k, 16);
    ASSERT_TRUE(experts);
    const auto& transformed = experts->_transformed_models.at(0);
    ASSERT_EQ(transformed->get_parameters().size(), 1 + k * (host->get_parameters().size() - 1));
    for (size_t pi = 1; pi < host->get_parameters().size(); ++pi) {
        ASSERT_TRUE(experts->_param_mapping.count(pi)) << host->get_parameters()[pi]->get_friendly_name();
        ASSERT_EQ(experts->_param_mapping.at(pi).size(), k);
        auto shape = host->get_parameters()[pi]->get_shape();
        if (shape.size() >= 3 && shape[0] == 4)
            shape[0] = 1;
        for (const auto index : experts->_param_mapping.at(pi)) {
            const auto& parameter = transformed->get_parameters().at(index);
            EXPECT_EQ(parameter->get_shape(), shape);
            EXPECT_EQ(parameter->get_element_type(), host->get_parameters()[pi]->get_element_type());
        }
    }

    for (const auto& selection : {std::vector<size_t>{3, 1}, std::vector<size_t>{2, 0}}) {
        for (size_t i = 0; i < inputs[0].get_size(); ++i)
            inputs[0].data<float>()[i] = static_cast<float>(static_cast<int>(i % 5) - 2) / 8.0f;
        std::fill_n(inputs[1].data<float>(), inputs[1].get_size(), 0.0f);
        for (size_t slot = 0; slot < k; ++slot)
            inputs[1].data<float>()[selection[slot]] = slot == 0 ? 0.75f : -0.25f;
        ov::TensorVector selected_inputs(transformed->get_parameters().size());
        selected_inputs.at(experts->_expert_input.compiled.value()) = inputs[0];
        for (size_t pi = 1; pi < inputs.size(); ++pi) {
            for (size_t slot = 0; slot < k; ++slot) {
                const auto& source = inputs[pi];
                auto selected = source.get_shape().size() >= 3 && source.get_shape()[0] == 4
                                    ? ov::npuw::moe::slice_expert_weight(source, selection[slot], 4)
                                    : source;
                selected_inputs.at(experts->_param_mapping.at(pi)[slot]) = selected;
            }
        }
        ov::TensorVector expected{ov::Tensor(ov::element::f32, reference->get_output_shape(0))};
        ov::TensorVector actual{ov::Tensor(ov::element::f32, transformed->get_output_shape(0))};
        ASSERT_TRUE(reference->evaluate(expected, {inputs[0], inputs[1]}));
        ASSERT_TRUE(transformed->evaluate(actual, selected_inputs));
        ASSERT_EQ(expected[0].get_shape(), actual[0].get_shape());
        for (size_t i = 0; i < actual[0].get_size(); ++i)
            EXPECT_NEAR(actual[0].data<float>()[i], expected[0].data<float>()[i], 1e-5f);
    }
}

INSTANTIATE_TEST_SUITE_P(
    HostDequantization,
    GenericMoEHostWeightChainTest,
    ::testing::Combine(::testing::Bool(),
                       ::testing::Values(WeightOffset::ADD, WeightOffset::SUBTRACT, WeightOffset::REVERSE_SUBTRACT),
                       ::testing::Bool(),
                       ::testing::Values(size_t{1}, size_t{2})));

TEST(GenericMoETopologyTest, HostUnrollRejectsUnsupportedWeightArithmeticWithoutMutation) {
    for (const bool pdpd : {false, true}) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 1, 8});
        auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 8, 8});
        auto scales = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 8, 1});
        ov::Output<ov::Node> expression;
        if (pdpd)
            expression =
                std::make_shared<ov::op::v1::Multiply>(weights,
                                                       scales,
                                                       ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::PDPD, 0));
        else
            expression = std::make_shared<ov::op::v1::Divide>(weights, scales);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input, expression, false, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input, weights, scales});
        const auto before = model->get_ordered_ops();
        const auto parameters = model->get_parameters();
        ov::pass::GraphRewrite rewrite;
        rewrite.add_matcher<ov::npuw::pass::UnrollMoEMatMul>(model);
        EXPECT_FALSE(rewrite.run_on_model(model));
        EXPECT_EQ(before, model->get_ordered_ops());
        EXPECT_EQ(parameters, model->get_parameters());
    }
}

TEST(GenericMoETopologyTest, PrefillTokenCountEqualToHiddenSizeDoesNotReshapeHidden) {
    auto model = make_host_expert_model(true, 8);
    auto experts = ov::npuw::function::MoEExperts::from(model, 2, 3);
    ASSERT_TRUE(experts);
    const auto& transformed = experts->_transformed_models.at(3);
    EXPECT_EQ(transformed->get_output_shape(0), (ov::Shape{1, 3, 8}));
    const auto hidden = transformed->get_parameters().at(experts->_expert_input.compiled.value());
    EXPECT_EQ(hidden->get_shape(), (ov::Shape{3, 8}));
}

TEST(GenericMoETopologyTest, HostRejectsUnsupportedActivationAndRouterParameterLayouts) {
    auto activation = make_host_expert_model(false, 1);
    activation->get_parameters()[0]->set_partial_shape(ov::Shape{1, 1, 8});
    activation->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::function::MoEExperts::from(activation, 2, 3));

    auto router = make_host_expert_model(false, 1);
    router->get_parameters()[1]->set_partial_shape(ov::Shape{4, 1, 1, 1, 1});
    router->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::function::MoEExperts::from(router, 2, 3));
}

TEST(GenericMoETopologyTest, HostPrefillResizesOnlyTokensAcrossAnExpertOutputConvert) {
    for (const bool grouped : {false, true}) {
        auto model = make_host_expert_model(grouped, 7, true);
        const auto original_params = model->get_parameters();
        auto experts = ov::npuw::function::MoEExperts::from(model, 2, 3);
        ASSERT_TRUE(experts);
        const auto& transformed = experts->_transformed_models.at(3);
        EXPECT_EQ(transformed->get_output_shape(0), (ov::Shape{1, 3, 8}));
        EXPECT_EQ(transformed->get_parameters().at(experts->_expert_input.compiled.value())->get_shape(),
                  (ov::Shape{3, 8}));
        ASSERT_EQ(original_params.size(), transformed->get_parameters().size());
        for (size_t i = 2; i < original_params.size(); ++i) {
            auto expected = original_params[i]->get_shape();
            expected[0] = 1;
            EXPECT_EQ(transformed->get_parameters()[i]->get_shape(), expected);
        }
    }
}

TEST(GenericMoERuntimeTest, KeepsTinySignedScoresAndSkipsOnlyExactZero) {
    ov::Tensor scores(ov::element::f32, ov::Shape{4, 1, 1});
    const std::vector<float> values{0.0f, 1e-9f, -1e-10f, 0.5f};
    std::copy(values.begin(), values.end(), scores.data<float>());
    std::map<size_t, std::vector<size_t>> tokens, experts;
    auto selected = ov::npuw::moe::parse_selected_experts_from_router(ov::get_tensor_impl(scores), 4, tokens, experts);
    EXPECT_EQ(selected, (std::vector<size_t>{1, 2, 3}));
    EXPECT_EQ(tokens.at(0), selected);
    std::fill_n(scores.data<float>(), 4, 0.0f);
    EXPECT_TRUE(
        ov::npuw::moe::parse_selected_experts_from_router(ov::get_tensor_impl(scores), 4, tokens, experts).empty());
    scores.data<float>()[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(ov::npuw::moe::parse_selected_experts_from_router(ov::get_tensor_impl(scores), 4, tokens, experts),
                 ov::Exception);
}

TEST(GenericMoERuntimeTest, ValidatesSubByteExpertBoundariesAndIndices) {
    ov::Tensor aligned(ov::element::i4, ov::Shape{4, 2, 4});
    EXPECT_EQ(ov::npuw::moe::slice_expert_weight(aligned, 3, 4).get_shape(), (ov::Shape{1, 2, 4}));
    EXPECT_THROW(ov::npuw::moe::slice_expert_weight(aligned, 4, 4), ov::Exception);
    ov::Tensor unaligned(ov::element::i4, ov::Shape{4, 3, 1});
    EXPECT_THROW(ov::npuw::moe::slice_expert_weight(unaligned, 1, 4), ov::Exception);
}

}  // namespace
