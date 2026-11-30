// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_transformations/fuse_sequential_topk_router.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <random>

#include "moe_transformations/moe_topology.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/runtime/tensor.hpp"

namespace {

constexpr size_t kTokens = 3;
constexpr size_t kExperts = 4;
constexpr size_t kHidden = 8;

enum class Variant {
    PHIMOE,           // the PhiMoE sparsemixer selection: fuse
    I32_SELECTION,    // both index outputs converted to i32 before the Concat: fuse, keep i32
    INDEPENDENT,      // second TopK reads other logits: keep
    MASK_WITH_ZERO,   // first choice is masked with 0, not -inf: keep
    MASK_F16_LOWEST,  // f32 logits masked with the f16 lowest value (f32 logits can be lower): keep
    REVERSED_CONCAT,  // Concat(idx2, idx1): keep
    K2_FIRST,         // first TopK has k=2: keep
    SCATTER_AXIS_0,   // the mask is scattered on another axis: keep
};

ov::Output<ov::Node> i64_scalar(int64_t value) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {value});
}

std::shared_ptr<ov::op::v11::TopK> argmax(const ov::Output<ov::Node>& data, int64_t k = 1) {
    return std::make_shared<ov::op::v11::TopK>(data,
                                               i64_scalar(k),
                                               -1,
                                               ov::op::v11::TopK::Mode::MAX,
                                               ov::op::v11::TopK::SortType::NONE,
                                               ov::element::i64);
}

struct Router {
    std::shared_ptr<ov::op::v0::Parameter> logits;
    std::shared_ptr<ov::op::v0::Parameter> other_logits;
    std::shared_ptr<ov::op::v11::TopK> first;
    std::shared_ptr<ov::op::v11::TopK> second;
    std::shared_ptr<ov::op::v0::Concat> selection;
};

// The PhiMoE graph (OV PyTorch frontend export):
//   idx1   = TopK(logits, 1)
//   masked = ScatterElementsUpdate(logits, Convert(idx1), Slice(Broadcast(-inf, ShapeOf)), -1)
//   idx2   = TopK(masked, 1); selection = Concat(idx1, idx2, -1)
Router make_router(Variant variant) {
    Router r;
    r.logits = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kExperts});
    r.other_logits = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kExperts});
    r.first = argmax(r.logits, variant == Variant::K2_FIRST ? 2 : 1);
    auto first_i32 = std::make_shared<ov::op::v0::Convert>(r.first->output(1), ov::element::i32);
    float mask = -std::numeric_limits<float>::infinity();
    if (variant == Variant::MASK_WITH_ZERO) {
        mask = 0.0f;
    } else if (variant == Variant::MASK_F16_LOWEST) {
        mask = static_cast<float>(std::numeric_limits<ov::float16>::lowest());
    }
    auto shape = std::make_shared<ov::op::v3::ShapeOf>(first_i32, ov::element::i32);
    auto fill =
        std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(ov::element::f32, {}, {mask}), shape);
    auto updates =
        std::make_shared<ov::op::v8::Slice>(fill,
                                            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 0}),
                                            shape,
                                            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 1}));
    auto masked =
        std::make_shared<ov::op::v12::ScatterElementsUpdate>(r.logits,
                                                             first_i32,
                                                             updates,
                                                             i64_scalar(variant == Variant::SCATTER_AXIS_0 ? 0 : -1));
    r.second = argmax(variant == Variant::INDEPENDENT ? ov::Output<ov::Node>(r.other_logits) : masked->output(0));
    ov::OutputVector parts{r.first->output(1), r.second->output(1)};
    if (variant == Variant::I32_SELECTION) {
        parts = {std::make_shared<ov::op::v0::Convert>(parts[0], ov::element::i32),
                 std::make_shared<ov::op::v0::Convert>(parts[1], ov::element::i32)};
    }
    if (variant == Variant::REVERSED_CONCAT) {
        std::swap(parts[0], parts[1]);
    }
    r.selection = std::make_shared<ov::op::v0::Concat>(parts, -1);
    r.selection->set_friendly_name("router/selection");
    r.selection->output(0).set_names({"router_selection"});
    return r;
}

size_t count_topk(const std::shared_ptr<ov::Model>& model, uint64_t k) {
    size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto topk = ov::as_type_ptr<ov::op::v11::TopK>(node)) {
            count += topk->get_k() == k ? 1 : 0;
        }
    }
    return count;
}

std::shared_ptr<ov::Model> router_model(const Router& r) {
    return std::make_shared<ov::Model>(ov::OutputVector{r.selection}, ov::ParameterVector{r.logits, r.other_logits});
}

ov::Tensor random_logits(std::mt19937& rng, bool with_ties) {
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    ov::Tensor logits(ov::element::f32, ov::Shape{kTokens, kExperts});
    auto* data = logits.data<float>();
    for (size_t i = 0; i < logits.get_size(); ++i) {
        data[i] = with_ties ? static_cast<float>(static_cast<int>(dist(rng)) / 2) : dist(rng);
    }
    return logits;
}

std::shared_ptr<ov::Node> skip_convert(std::shared_ptr<ov::Node> node) {
    while (ov::is_type<ov::op::v0::Convert>(node)) {
        node = node->input_value(0).get_node_shared_ptr();
    }
    return node;
}

template <typename T>
std::vector<T> evaluate(const std::shared_ptr<ov::Model>& model,
                        const ov::TensorVector& inputs,
                        const ov::Shape& shape) {
    ov::TensorVector outputs{ov::Tensor(model->get_results().front()->get_output_element_type(0), shape)};
    EXPECT_TRUE(model->evaluate(outputs, inputs));
    const auto* data = outputs[0].data<T>();
    return {data, data + outputs[0].get_size()};
}

class FuseSequentialTopKRouterFuses : public ::testing::TestWithParam<Variant> {};

TEST_P(FuseSequentialTopKRouterFuses, ReplacesSelectionAndKeepsIndicesTypeAndNames) {
    const auto variant = GetParam();
    auto model = router_model(make_router(variant));
    auto reference = model->clone();
    const auto type = variant == Variant::I32_SELECTION ? ov::element::i32 : ov::element::i64;

    EXPECT_TRUE(ov::npuw::pass::FuseSequentialTopKRouter().run_on_model(model));
    model->validate_nodes_and_infer_types();
    EXPECT_EQ(count_topk(model, 2), 1u);
    const auto& result = model->get_results().front();
    EXPECT_EQ(result->get_output_element_type(0), type);
    EXPECT_EQ(result->input_value(0).get_names(), std::unordered_set<std::string>{"router_selection"});
    auto source = skip_convert(result->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(ov::is_type<ov::op::v11::TopK>(source));
    EXPECT_TRUE(ov::as_type_ptr<ov::op::v11::TopK>(source)->get_stable());

    // Random logits, and logits with many equal values: equal logits keep the lower index first.
    std::mt19937 rng(7);
    for (int iteration = 0; iteration < 32; ++iteration) {
        const auto logits = random_logits(rng, iteration % 2 == 1);
        const ov::TensorVector inputs{logits, logits};
        if (type == ov::element::i32) {
            EXPECT_EQ(evaluate<int32_t>(model, inputs, {kTokens, 2}),
                      evaluate<int32_t>(reference, inputs, {kTokens, 2}));
        } else {
            EXPECT_EQ(evaluate<int64_t>(model, inputs, {kTokens, 2}),
                      evaluate<int64_t>(reference, inputs, {kTokens, 2}));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(FuseSequentialTopKRouter,
                         FuseSequentialTopKRouterFuses,
                         ::testing::Values(Variant::PHIMOE, Variant::I32_SELECTION));

class FuseSequentialTopKRouterKeeps : public ::testing::TestWithParam<Variant> {};

TEST_P(FuseSequentialTopKRouterKeeps, DoesNotChangeOtherGraphs) {
    auto model = router_model(make_router(GetParam()));
    EXPECT_FALSE(ov::npuw::pass::FuseSequentialTopKRouter().run_on_model(model));
    EXPECT_EQ(count_topk(model, 2), GetParam() == Variant::K2_FIRST ? 1u : 0u);
    EXPECT_TRUE(ov::is_type<ov::op::v0::Concat>(model->get_results().front()->input_value(0).get_node()));
}

INSTANTIATE_TEST_SUITE_P(FuseSequentialTopKRouter,
                         FuseSequentialTopKRouterKeeps,
                         ::testing::Values(Variant::INDEPENDENT,
                                           Variant::MASK_WITH_ZERO,
                                           Variant::MASK_F16_LOWEST,
                                           Variant::REVERSED_CONCAT,
                                           Variant::K2_FIRST,
                                           Variant::SCATTER_AXIS_0));

// A PhiMoE-like MoE layer. As in the export, the routing weights use idx1 and idx2 directly (so the original
// TopK nodes stay), and only the expert mask uses the Concat:
//   mask = ScatterElementsUpdate(zero, Convert(selection), weights, 1)
std::shared_ptr<ov::Model> make_phimoe_layer() {
    auto r = make_router(Variant::PHIMOE);
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kHidden});
    auto w1 = std::make_shared<ov::op::v8::Gather>(r.logits, r.first->output(1), i64_scalar(1), 1);
    auto w2 = std::make_shared<ov::op::v8::Gather>(r.logits, r.second->output(1), i64_scalar(1), 1);
    auto weights =
        std::make_shared<ov::op::v8::Softmax>(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{w1, w2}, 1), 1);
    auto zero = std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                        std::make_shared<ov::op::v3::ShapeOf>(r.logits));
    auto mask = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        zero,
        std::make_shared<ov::op::v0::Convert>(r.selection, ov::element::i32),
        weights,
        i64_scalar(1));
    auto transposed =
        std::make_shared<ov::op::v1::Transpose>(mask,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0}));
    auto routing = std::make_shared<ov::op::v1::Reshape>(
        transposed,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{kExperts, -1, 1}),
        false);
    auto tile = std::make_shared<ov::op::v0::Tile>(
        input,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<size_t>{kExperts, 1}));
    auto batched = std::make_shared<ov::op::v1::Reshape>(
        tile,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{kExperts, -1, kHidden}),
        false);
    // A SwiGLU expert body with i4 per-channel weights (BatchedMoEPattern wants at least two expert MatMuls).
    auto weight = [](int seed) -> ov::Output<ov::Node> {
        std::vector<int8_t> values(kExperts * kHidden * kHidden);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<int8_t>((i * 3 + static_cast<size_t>(seed)) % 8) - 4;
        }
        auto compressed = ov::op::v0::Constant::create(ov::element::i4, ov::Shape{kExperts, kHidden, kHidden}, values);
        auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kExperts, kHidden, 1}, {0.0625f});
        return std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v0::Convert>(compressed, ov::element::f32),
            scale);
    };
    auto gate = std::make_shared<ov::op::v0::MatMul>(batched, weight(1), false, true);
    auto up = std::make_shared<ov::op::v0::MatMul>(batched, weight(2), false, true);
    auto activation = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
    auto down = std::make_shared<ov::op::v0::MatMul>(activation, weight(3), false, true);
    auto weighted = std::make_shared<ov::op::v1::Multiply>(down, routing);
    auto reduction =
        std::make_shared<ov::op::v1::ReduceSum>(weighted,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                false);
    return std::make_shared<ov::Model>(ov::OutputVector{reduction},
                                       ov::ParameterVector{input, r.logits, r.other_logits});
}

std::optional<ov::npuw::moe::BatchedMoE> find_moe(const std::shared_ptr<ov::Model>& model) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto moe = pattern.match(node)) {
            return moe;
        }
    }
    return std::nullopt;
}

TEST(FuseSequentialTopKRouter, MakesPhiMoeLayerVisibleToBatchedMoEPatternAndKeepsOutput) {
    auto model = make_phimoe_layer();
    auto reference = model->clone();
    EXPECT_FALSE(find_moe(model).has_value());

    EXPECT_TRUE(ov::npuw::pass::FuseSequentialTopKRouter().run_on_model(model));
    model->validate_nodes_and_infer_types();
    const auto moe = find_moe(model);
    ASSERT_TRUE(moe.has_value());
    EXPECT_EQ(moe->num_selected, 2u);
    EXPECT_EQ(moe->num_experts, kExperts);
    EXPECT_EQ(count_topk(model, 1), 2u);  // the routing weights still use both argmax steps

    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int iteration = 0; iteration < 8; ++iteration) {
        ov::Tensor hidden(ov::element::f32, ov::Shape{kTokens, kHidden});
        for (size_t i = 0; i < hidden.get_size(); ++i) {
            hidden.data<float>()[i] = dist(rng);
        }
        const auto logits = random_logits(rng, iteration % 2 == 1);
        const ov::TensorVector inputs{hidden, logits, logits};
        EXPECT_EQ(evaluate<float>(model, inputs, {kTokens, kHidden}),
                  evaluate<float>(reference, inputs, {kTokens, kHidden}));
    }
}

}  // namespace
