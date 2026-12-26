// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/tile_flat_moe.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "moe/moe_infer_utils.hpp"
#include "moe_transformations/moe_topology.hpp"
#include "moe_transformations/moe_transformation.hpp"
#include "moe_transformations/moe_transformation_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/openvino.hpp"

namespace {

using ov::element::f32;
using ov::element::i64;

constexpr size_t E = 4, I = 4, H = 4, K = 2;

std::shared_ptr<ov::op::v0::Constant> ints(ov::Shape shape, const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(i64, shape, values);
}

// INT4 group-compressed weight: Reshape(Convert(i4 [rows, groups, size]) * scale) -> [rows, groups * size]
ov::Output<ov::Node> compressed(size_t rows, size_t groups, size_t group_size, unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> value(-8, 7);
    std::vector<int32_t> data(rows * groups * group_size);
    for (auto& x : data) {
        x = value(generator);
    }
    std::vector<float> scales(rows * groups);
    for (auto& x : scales) {
        x = 0.01f * static_cast<float>(1 + value(generator) + 8);
    }
    const auto weight = ov::op::v0::Constant::create(ov::element::i4, {rows, groups, group_size}, data);
    const auto scale = ov::op::v0::Constant::create(f32, {rows, groups, 1}, scales);
    const auto product =
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v0::Convert>(weight, f32), scale);
    return std::make_shared<ov::op::v1::Reshape>(
        product,
        ints({2}, {static_cast<int64_t>(rows), static_cast<int64_t>(groups * group_size)}),
        false);
}

// The exported flat MoE: sigmoid router, soft-capped activation, experts folded into features.
// Several layers use the same weight constants, as the passes of a looped layer do.
std::shared_ptr<ov::Model> make_model(ov::Dimension tokens = ov::Dimension::dynamic(), size_t layers = 1) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{tokens, int64_t{H}});
    const auto router_weight = ov::op::v0::Constant::create(f32,
                                                            {E, H},
                                                            std::vector<float>{0.9f,
                                                                               -0.4f,
                                                                               0.2f,
                                                                               0.1f,
                                                                               -0.3f,
                                                                               0.8f,
                                                                               0.5f,
                                                                               -0.7f,
                                                                               0.4f,
                                                                               0.3f,
                                                                               -0.9f,
                                                                               0.6f,
                                                                               -0.2f,
                                                                               -0.5f,
                                                                               0.7f,
                                                                               0.95f});
    const auto gate_weight = compressed(E * I, H / 2, 2, 1);
    const auto up_weight = compressed(E * I, H / 2, 2, 2);
    // Columns are compressed in groups of I, so an expert owns exactly one group
    const auto down_weight = compressed(H, E, I, 3);

    const auto softcap = [](const ov::Output<ov::Node>& value, float cap) -> ov::Output<ov::Node> {
        const auto limit = ov::op::v0::Constant::create(f32, {1, 1, 1}, {cap});
        const auto scaled = std::make_shared<ov::op::v1::Divide>(value, limit);
        return std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v0::Tanh>(scaled), limit);
    };
    const auto layer = [&](const ov::Output<ov::Node>& hidden) -> ov::Output<ov::Node> {
        const auto logits = std::make_shared<ov::op::v0::MatMul>(hidden, router_weight, false, true);
        const auto score = std::make_shared<ov::op::v0::Sigmoid>(logits);
        const auto topk = std::make_shared<ov::op::v11::TopK>(score,
                                                              ov::op::v0::Constant::create(i64, {}, {K}),
                                                              1,
                                                              ov::op::TopKMode::MAX,
                                                              ov::op::TopKSortType::NONE);
        const auto indices = std::make_shared<ov::op::v0::Convert>(topk->output(1), ov::element::i32);
        const auto selected = std::make_shared<ov::op::v6::GatherElements>(score, indices, 1);
        const auto zeros = std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(f32, {}, {0.f}),
                                                                   std::make_shared<ov::op::v3::ShapeOf>(logits, i64));
        const auto scatter =
            std::make_shared<ov::op::v12::ScatterElementsUpdate>(zeros, indices, selected, ints({}, {1}));

        const auto projection = [&](const ov::Output<ov::Node>& weight) -> ov::Output<ov::Node> {
            const auto flat = std::make_shared<ov::op::v0::MatMul>(hidden, weight, false, true);
            return std::make_shared<ov::op::v1::Reshape>(flat, ints({3}, {-1, E, I}), false);
        };
        const auto gate = projection(gate_weight);
        const auto gated =
            std::make_shared<ov::op::v1::Multiply>(softcap(gate, 4.f), std::make_shared<ov::op::v0::Sigmoid>(gate));
        const auto activation = std::make_shared<ov::op::v1::Multiply>(gated, softcap(projection(up_weight), 25.f));

        const auto weighted =
            std::make_shared<ov::op::v1::Multiply>(activation,
                                                   std::make_shared<ov::op::v0::Unsqueeze>(scatter, ints({}, {2})));
        const auto flat = std::make_shared<ov::op::v1::Reshape>(weighted, ints({2}, {-1, E * I}), false);
        return std::make_shared<ov::op::v0::MatMul>(flat, down_weight, false, true);
    };

    ov::Output<ov::Node> output = input;
    for (size_t i = 0; i < layers; ++i) {
        output = layer(output);
    }
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(output)},
                                       ov::ParameterVector{input});
}

// Constants which have a leading expert axis
size_t expert_constants(const std::shared_ptr<ov::Model>& model) {
    size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (constant && constant->get_shape().size() >= 3 && constant->get_shape()[0] == E) {
            ++count;
        }
    }
    return count;
}

std::vector<float> run(const std::shared_ptr<ov::Model>& model, size_t tokens) {
    ov::Core core;
    auto request = core.compile_model(model, "CPU", ov::hint::inference_precision(f32)).create_infer_request();
    ov::Tensor input(f32, {tokens, H});
    std::mt19937 generator(7);
    std::uniform_real_distribution<float> value(-2.f, 2.f);
    for (size_t i = 0; i < input.get_size(); ++i) {
        input.data<float>()[i] = value(generator);
    }
    request.set_input_tensor(input);
    request.infer();
    const auto output = request.get_output_tensor();
    return {output.data<float>(), output.data<float>() + output.get_size()};
}

TEST(TileFlatMoETest, KeepsResultsForSeveralTokenCounts) {
    const auto original = make_model();
    const auto rewritten = make_model();
    ov::npuw::TileFlatMoE pass;
    ASSERT_TRUE(pass.run_on_model(rewritten));
    EXPECT_EQ(pass.rewritten_layers(), 1u);

    for (size_t tokens : {size_t{1}, size_t{5}}) {
        const auto expected = run(original, tokens);
        const auto actual = run(rewritten, tokens);
        ASSERT_EQ(expected.size(), actual.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(expected[i], actual[i], 1e-4f) << "tokens " << tokens << " element " << i;
        }
    }
}

TEST(TileFlatMoETest, ProducesTheBatchedMoETopology) {
    const auto model = make_model();
    ov::npuw::TileFlatMoE pass;
    ASSERT_TRUE(pass.run_on_model(model));

    size_t found = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto moe = ov::npuw::moe::BatchedMoEPattern().match(node)) {
            ++found;
            EXPECT_EQ(moe->num_experts, E);
            EXPECT_EQ(moe->num_selected, K);
        }
    }
    EXPECT_EQ(found, 1u);
}

// Cuts the expert partition out of the rewritten graph the way NPUW does: hidden states, routed
// scores and the compressed expert constants become parameters.
struct HostPartition {
    std::shared_ptr<ov::Model> model;
    ov::TensorVector inputs;  // hidden, scores [E, T, 1], constants with a leading expert axis
};

HostPartition cut_experts(size_t tokens) {
    const auto model = make_model(static_cast<int64_t>(tokens));
    ov::npuw::TileFlatMoE pass;
    OPENVINO_ASSERT(pass.run_on_model(model));
    std::optional<ov::npuw::moe::BatchedMoE> moe;
    for (const auto& node : model->get_ordered_ops()) {
        if (!moe) {
            moe = ov::npuw::moe::BatchedMoEPattern().match(node);
        }
    }
    OPENVINO_ASSERT(moe);

    const auto scores = std::make_shared<ov::op::v0::Parameter>(f32, moe->broadcast_scores.get_shape());
    scores->set_friendly_name("router_scores");
    moe->weighted_output->input(1).replace_source_output(scores);
    const auto hidden = model->get_parameters()[0];
    ov::Output<ov::Node> output = tokens == 1 ? moe->reduction->output(0) : moe->weighted_output->output(0);

    HostPartition result;
    result.model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{hidden, scores});
    result.inputs = {ov::Tensor(f32, hidden->get_shape()), ov::Tensor(f32, scores->get_shape())};
    for (const auto& node : result.model->get_ordered_ops()) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (!constant || constant->get_shape().size() < 3 || constant->get_shape()[0] != E) {
            continue;
        }
        const auto parameter =
            std::make_shared<ov::op::v0::Parameter>(constant->get_element_type(), constant->get_shape());
        parameter->set_friendly_name(constant->get_friendly_name());
        result.model->add_parameters({parameter});
        ov::Tensor tensor(constant->get_element_type(), constant->get_shape());
        std::memcpy(tensor.data(), constant->get_data_ptr(), tensor.get_byte_size());
        result.inputs.push_back(tensor);
        ov::replace_node(constant, parameter);
    }
    result.model->validate_nodes_and_infer_types();
    return result;
}

TEST(TileFlatMoETest, HostRoutedExpertsComputeOnlyTheSelectedOnes) {
    auto partition = cut_experts(1);
    const auto reference = partition.model->clone();
    const auto experts = ov::npuw::function::MoEExperts::from(partition.model, K, 16);
    ASSERT_TRUE(experts);
    EXPECT_EQ(experts->_num_experts, E);
    const auto transformed = experts->_transformed_models.begin()->second;

    auto& inputs = partition.inputs;
    for (size_t i = 0; i < inputs[0].get_size(); ++i) {
        inputs[0].data<float>()[i] = static_cast<float>(static_cast<int>(i % 5) - 2) / 8.0f;
    }
    const std::vector<size_t> selection{3, 1};
    std::fill_n(inputs[1].data<float>(), inputs[1].get_size(), 0.f);
    inputs[1].data<float>()[selection[0]] = 0.75f;
    inputs[1].data<float>()[selection[1]] = 0.25f;

    ov::TensorVector selected(transformed->get_parameters().size());
    selected.at(experts->_expert_input.compiled.value()) = inputs[0];
    // Every constant with an expert axis has to be fed per selected expert
    ASSERT_EQ(experts->_param_mapping.size(), inputs.size() - 1);
    for (size_t index = 1; index < inputs.size(); ++index) {
        for (size_t slot = 0; slot < K; ++slot) {
            selected.at(experts->_param_mapping.at(index)[slot]) =
                ov::npuw::moe::slice_expert_weight(inputs[index], selection[slot], E);
        }
    }
    ov::TensorVector expected{ov::Tensor(f32, reference->get_output_shape(0))};
    ov::TensorVector actual{ov::Tensor(f32, transformed->get_output_shape(0))};
    ASSERT_TRUE(reference->evaluate(expected, inputs));
    ASSERT_TRUE(transformed->evaluate(actual, selected));
    ASSERT_EQ(expected[0].get_shape(), actual[0].get_shape());
    for (size_t i = 0; i < actual[0].get_size(); ++i) {
        EXPECT_NEAR(actual[0].data<float>()[i], expected[0].data<float>()[i], 1e-5f);
    }
}

TEST(TileFlatMoETest, HostRoutedPrefillExpertsAreAccepted) {
    const auto partition = cut_experts(32);
    const auto experts = ov::npuw::function::MoEExperts::from(partition.model, K, 16);
    ASSERT_TRUE(experts);
    EXPECT_EQ(experts->_num_experts, E);
    EXPECT_EQ(experts->_num_active_experts, K);
}

TEST(TileFlatMoETest, LayersKeepSharingTheirWeights) {
    const auto original = make_model(ov::Dimension::dynamic(), 2);
    const auto rewritten = make_model(ov::Dimension::dynamic(), 2);
    ov::npuw::TileFlatMoE pass;
    ASSERT_TRUE(pass.run_on_model(rewritten));
    EXPECT_EQ(pass.rewritten_layers(), 2u);
    // Data and scales of gate, up and down, once for both layers
    EXPECT_EQ(expert_constants(rewritten), 6u);

    const auto expected = run(original, 3);
    const auto actual = run(rewritten, 3);
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(expected[i], actual[i], 1e-4f) << "element " << i;
    }
}

TEST(TileFlatMoETest, LeavesRewrittenLayersAlone) {
    const auto model = make_model();
    ov::npuw::TileFlatMoE pass;
    ASSERT_TRUE(pass.run_on_model(model));
    EXPECT_FALSE(pass.run_on_model(model));
    EXPECT_EQ(pass.rewritten_layers(), 0u);
}

TEST(TileFlatMoETest, IgnoresModelWithoutRouting) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{2, 4});
    const auto relu = std::make_shared<ov::op::v0::Relu>(input);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(relu)},
                                                   ov::ParameterVector{input});
    ov::npuw::TileFlatMoE pass;
    EXPECT_FALSE(pass.run_on_model(model));
}

}  // namespace
