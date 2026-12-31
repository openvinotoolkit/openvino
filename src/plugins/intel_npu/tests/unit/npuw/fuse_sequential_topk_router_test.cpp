// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_transformations/fuse_sequential_topk_router.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "moe_transformations/moe_topology.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/runtime/tensor.hpp"

namespace {

constexpr size_t kTokens = 3;
constexpr size_t kExperts = 4;
constexpr size_t kHidden = 8;

enum class Variant {
    PHIMOE,             // the PhiMoE sparsemixer router: rewrite
    I32_SELECTION,      // both index outputs converted to i32 before the Concat: rewrite, keep i32
    VALUES_WEIGHTS,     // the routing weights use the TopK values: rewrite
    MASK_F32_LOWEST,    // f32 logits masked with the lowest finite f32 value: rewrite
    SHARED_SELECTION,   // a second selection (i32) reads the same two steps: rewrite both
    INDEPENDENT,        // the second TopK reads other logits: keep
    MASK_WITH_ZERO,     // the first choice is masked with 0: keep
    MASK_F16_LOWEST,    // f32 logits masked with the f16 lowest value (f32 logits can be lower): keep
    MASK_VIA_BOOLEAN,   // -inf converted to boolean and back, so the mask is 1: keep
    REVERSED_CONCAT,    // Concat(i2, i1): keep
    K2_FIRST,           // the first TopK has k=2: keep
    SCATTER_AXIS_0,     // the mask is scattered on another axis: keep
    EXPERTS_FROM_ONE,   // the expert axis is [1, 4], so TopK(k=2) does not fit every shape: keep
    LOGITS_NOT_MATMUL,  // the logits are not a MatMul output: keep
};

std::string variant_name(const ::testing::TestParamInfo<Variant>& info) {
    static const char* names[] = {"PhiMoE",
                                  "I32Selection",
                                  "ValuesWeights",
                                  "MaskF32Lowest",
                                  "SharedSelection",
                                  "Independent",
                                  "MaskWithZero",
                                  "MaskF16Lowest",
                                  "MaskViaBoolean",
                                  "ReversedConcat",
                                  "K2First",
                                  "ScatterAxis0",
                                  "ExpertsFromOne",
                                  "LogitsNotMatMul"};
    return names[static_cast<size_t>(info.param)];
}

ov::Output<ov::Node> i64_scalar(int64_t value) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {value});
}

ov::Output<ov::Node> i64_vector(int64_t value) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {value});
}

std::shared_ptr<ov::op::v11::TopK> argmax(const ov::Output<ov::Node>& data, int64_t k = 1) {
    return std::make_shared<ov::op::v11::TopK>(data,
                                               i64_scalar(k),
                                               -1,
                                               ov::op::v11::TopK::Mode::MAX,
                                               ov::op::v11::TopK::SortType::NONE,
                                               ov::element::i64);
}

struct Inputs {
    ov::ParameterVector params;
    ov::Output<ov::Node> logits;
    ov::Output<ov::Node> other_logits;
};

// logits = MatMul(input, I): equal to the input, so a test sets the logits directly.
Inputs make_inputs(Variant variant) {
    Inputs in;
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kExperts});
    const auto other = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kExperts});
    in.params = {input, other};
    in.other_logits = other;
    if (variant == Variant::LOGITS_NOT_MATMUL) {
        in.logits = input;
    } else if (variant == Variant::EXPERTS_FROM_ONE) {
        const auto weight =
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                    ov::PartialShape{kExperts, ov::Dimension(1, kExperts)});
        in.params.push_back(weight);
        in.logits = std::make_shared<ov::op::v0::MatMul>(input, weight);
    } else {
        std::vector<float> identity(kExperts * kExperts, 0.0f);
        for (size_t i = 0; i < kExperts; ++i) {
            identity[i * kExperts + i] = 1.0f;
        }
        in.logits = std::make_shared<ov::op::v0::MatMul>(
            input,
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kExperts, kExperts}, identity));
    }
    return in;
}

// The masked logits as in the OV PyTorch frontend export:
//   ScatterElementsUpdate(logits, indices, Slice(Broadcast(mask, ShapeOf(indices))), axis)
ov::Output<ov::Node> mask_first_choice(const ov::Output<ov::Node>& logits,
                                       const ov::Output<ov::Node>& indices,
                                       Variant variant) {
    float mask = -std::numeric_limits<float>::infinity();
    if (variant == Variant::MASK_WITH_ZERO) {
        mask = 0.0f;
    } else if (variant == Variant::MASK_F16_LOWEST) {
        mask = static_cast<float>(std::numeric_limits<ov::float16>::lowest());
    } else if (variant == Variant::MASK_F32_LOWEST) {
        mask = std::numeric_limits<float>::lowest();
    }
    ov::Output<ov::Node> fill = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {mask});
    if (variant == Variant::MASK_VIA_BOOLEAN) {
        fill = std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v0::Convert>(fill, ov::element::boolean),
                                                     ov::element::f32);
    }
    const auto shape = std::make_shared<ov::op::v3::ShapeOf>(indices, ov::element::i32);
    const auto updates =
        std::make_shared<ov::op::v8::Slice>(std::make_shared<ov::op::v3::Broadcast>(fill, shape),
                                            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 0}),
                                            shape,
                                            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 1}));
    return std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        logits,
        indices,
        updates,
        i64_scalar(variant == Variant::SCATTER_AXIS_0 ? 0 : -1));
}

ov::Output<ov::Node> gather(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& indices) {
    return std::make_shared<ov::op::v8::Gather>(data, indices, i64_scalar(1), 1);
}

// The routing weights read both steps: their values, or the logits at their indices (the second from the
// masked logits, as in PhiMoE).
ov::Output<ov::Node> routing_weights(Variant variant,
                                     const ov::Output<ov::Node>& logits,
                                     const ov::Output<ov::Node>& masked,
                                     const ov::OutputVector& first,
                                     const ov::OutputVector& second) {
    ov::OutputVector parts{first[0], second[0]};
    if (variant != Variant::VALUES_WEIGHTS) {
        parts = {gather(logits, first[1]), gather(masked, second[1])};
    }
    return std::make_shared<ov::op::v8::Softmax>(std::make_shared<ov::op::v0::Concat>(parts, 1), 1);
}

struct Router {
    Inputs in;
    ov::Output<ov::Node> selection;
    std::optional<ov::Output<ov::Node>> selection_i32;  // SHARED_SELECTION: a second selection of the same steps
    ov::Output<ov::Node> weights;
};

// The PhiMoE router: i1 = TopK(logits, 1); masked = mask(logits, i1); i2 = TopK(masked, 1);
// selection = Concat(i1, i2).
Router make_router(Variant variant) {
    Router r;
    r.in = make_inputs(variant);
    const auto first = argmax(r.in.logits, variant == Variant::K2_FIRST ? 2 : 1);
    const auto first_i32 = std::make_shared<ov::op::v0::Convert>(first->output(1), ov::element::i32);
    const auto masked = mask_first_choice(r.in.logits, first_i32, variant);
    const auto second = argmax(variant == Variant::INDEPENDENT ? r.in.other_logits : masked);
    ov::OutputVector parts{first->output(1), second->output(1)};
    if (variant == Variant::I32_SELECTION) {
        parts = {std::make_shared<ov::op::v0::Convert>(parts[0], ov::element::i32),
                 std::make_shared<ov::op::v0::Convert>(parts[1], ov::element::i32)};
    }
    if (variant == Variant::REVERSED_CONCAT) {
        std::swap(parts[0], parts[1]);
    }
    r.selection = std::make_shared<ov::op::v0::Concat>(parts, -1);
    if (variant == Variant::SHARED_SELECTION) {
        r.selection_i32 = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{std::make_shared<ov::op::v0::Convert>(first->output(1), ov::element::i32),
                             std::make_shared<ov::op::v0::Convert>(second->output(1), ov::element::i32)},
            -1);
    }
    r.weights = routing_weights(variant, r.in.logits, masked, first->outputs(), second->outputs());
    return r;
}

// The expected router: both steps read their slot of one stable TopK(k=2).
Router make_reference_router(Variant variant) {
    Router r;
    r.in = make_inputs(variant);
    const auto topk = std::make_shared<ov::op::v11::TopK>(r.in.logits,
                                                          i64_scalar(2),
                                                          1,
                                                          ov::op::v11::TopK::Mode::MAX,
                                                          ov::op::v11::TopK::SortType::SORT_VALUES,
                                                          ov::element::i64,
                                                          true);
    const auto slot = [&](size_t port, int64_t index) -> ov::Output<ov::Node> {
        return std::make_shared<ov::op::v8::Slice>(topk->output(port),
                                                   i64_vector(index),
                                                   i64_vector(index + 1),
                                                   i64_vector(1),
                                                   i64_vector(1));
    };
    const ov::OutputVector first{slot(0, 0), slot(1, 0)};
    const ov::OutputVector second{slot(0, 1), slot(1, 1)};
    const auto first_i32 = std::make_shared<ov::op::v0::Convert>(first[1], ov::element::i32);
    const auto masked = mask_first_choice(r.in.logits, first_i32, variant);
    r.selection = topk->output(1);
    if (variant == Variant::I32_SELECTION) {
        r.selection = std::make_shared<ov::op::v0::Convert>(r.selection, ov::element::i32);
    }
    if (variant == Variant::SHARED_SELECTION) {
        r.selection_i32 = std::make_shared<ov::op::v0::Convert>(topk->output(1), ov::element::i32);
    }
    r.weights = routing_weights(variant, r.in.logits, masked, first, second);
    return r;
}

std::shared_ptr<ov::Model> router_model(Router r) {
    r.selection.get_node()->set_friendly_name("router/selection");
    r.selection.set_names({"router_selection"});
    r.weights.get_node()->set_friendly_name("router/weights");
    r.weights.set_names({"router_weights"});
    ov::OutputVector results{r.selection, r.weights};
    if (r.selection_i32) {
        r.selection_i32->get_node()->set_friendly_name("router/selection_i32");
        r.selection_i32->set_names({"router_selection_i32"});
        results.push_back(*r.selection_i32);
    }
    return std::make_shared<ov::Model>(results, r.in.params);
}

// The fixture runs the pass with its checks (unique names, rt_info, graph comparison with model_ref).
class FuseSequentialTopKRouterFixture : public TransformationTestsF {
public:
    // The fixture also checks that each Result producer keeps its friendly name and tensor names, so the
    // rewritten selection must carry the Concat's names.
    FuseSequentialTopKRouterFixture() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::npuw::pass::FuseSequentialTopKRouter>();
    }
};

class FuseSequentialTopKRouterTest : public FuseSequentialTopKRouterFixture,
                                     public ::testing::WithParamInterface<Variant> {};

class FuseSequentialTopKRouterRewrites : public FuseSequentialTopKRouterTest {};

TEST_P(FuseSequentialTopKRouterRewrites, DerivesBothStepsFromOneTopK) {
    model = router_model(make_router(GetParam()));
    model_ref = router_model(make_reference_router(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(FuseSequentialTopKRouter,
                         FuseSequentialTopKRouterRewrites,
                         ::testing::Values(Variant::PHIMOE,
                                           Variant::I32_SELECTION,
                                           Variant::VALUES_WEIGHTS,
                                           Variant::MASK_F32_LOWEST,
                                           Variant::SHARED_SELECTION),
                         variant_name);

class FuseSequentialTopKRouterKeeps : public FuseSequentialTopKRouterTest {};

TEST_P(FuseSequentialTopKRouterKeeps, DoesNotChangeOtherGraphs) {
    model = router_model(make_router(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(FuseSequentialTopKRouter,
                         FuseSequentialTopKRouterKeeps,
                         ::testing::Values(Variant::INDEPENDENT,
                                           Variant::MASK_WITH_ZERO,
                                           Variant::MASK_F16_LOWEST,
                                           Variant::MASK_VIA_BOOLEAN,
                                           Variant::REVERSED_CONCAT,
                                           Variant::K2_FIRST,
                                           Variant::SCATTER_AXIS_0,
                                           Variant::EXPERTS_FROM_ONE,
                                           Variant::LOGITS_NOT_MATMUL),
                         variant_name);

// Numeric and topology checks. They run after the fixture pipeline (TearDown) on the transformed model,
// against a copy of the model taken before the pipeline.

class FuseSequentialTopKRouterChecked : public FuseSequentialTopKRouterFixture {
protected:
    using Check =
        std::function<void(const std::shared_ptr<ov::Model>& original, const std::shared_ptr<ov::Model>& transformed)>;
    Check post_check;

    void TearDown() override {
        const auto original = model->clone();
        FuseSequentialTopKRouterFixture::TearDown();
        if (!HasFailure() && post_check) {
            post_check(original, model);
        }
    }
};

size_t count_topk(const std::shared_ptr<ov::Model>& model, uint64_t k) {
    size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto topk = ov::as_type_ptr<ov::op::v11::TopK>(node)) {
            count += topk->get_k() == k ? 1 : 0;
        }
    }
    return count;
}

ov::Tensor make_logits(const std::vector<float>& values) {
    ov::Tensor logits(ov::element::f32, ov::Shape{kTokens, kExperts});
    std::copy(values.begin(), values.end(), logits.data<float>());
    return logits;
}

ov::Tensor random_logits(std::mt19937& rng, bool with_ties) {
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::vector<float> values(kTokens * kExperts);
    for (auto& value : values) {
        value = with_ties ? static_cast<float>(static_cast<int>(dist(rng)) / 2) : dist(rng);
    }
    return make_logits(values);
}

std::vector<ov::Tensor> infer(const std::shared_ptr<ov::Model>& model,
                              const ov::TensorVector& inputs,
                              const ov::Shape& shape) {
    ov::TensorVector outputs;
    for (const auto& result : model->get_results()) {
        outputs.emplace_back(result->get_output_element_type(0), shape);
    }
    EXPECT_TRUE(model->evaluate(outputs, inputs));
    return outputs;
}

std::vector<int64_t> indices_of(const ov::Tensor& tensor) {
    if (tensor.get_element_type() == ov::element::i32) {
        const auto* data = tensor.data<int32_t>();
        return {data, data + tensor.get_size()};
    }
    const auto* data = tensor.data<int64_t>();
    return {data, data + tensor.get_size()};
}

std::vector<float> floats_of(const ov::Tensor& tensor) {
    const auto* data = tensor.data<float>();
    return {data, data + tensor.get_size()};
}

// Expert IDs (integer outputs) and weights (f32 outputs) must be equal, element by element.
void expect_same_outputs(const std::vector<ov::Tensor>& actual, const std::vector<ov::Tensor>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i].get_element_type() == ov::element::f32) {
            EXPECT_EQ(floats_of(actual[i]), floats_of(expected[i])) << "output " << i;
        } else {
            EXPECT_EQ(indices_of(actual[i]), indices_of(expected[i])) << "output " << i;
        }
    }
}

class FuseSequentialTopKRouterNumerics : public FuseSequentialTopKRouterChecked,
                                         public ::testing::WithParamInterface<Variant> {};

TEST_P(FuseSequentialTopKRouterNumerics, KeepsSelectionAndWeightsForFiniteAndEqualLogits) {
    model = router_model(make_router(GetParam()));
    model_ref = router_model(make_reference_router(GetParam()));
    post_check = [](const std::shared_ptr<ov::Model>& original, const std::shared_ptr<ov::Model>& transformed) {
        EXPECT_EQ(count_topk(transformed, 1), 0u);
        EXPECT_EQ(count_topk(transformed, 2), 1u);
        // Random logits, and logits with many equal values: equal logits keep the lower index first.
        std::mt19937 rng(7);
        for (int iteration = 0; iteration < 32; ++iteration) {
            const auto logits = random_logits(rng, iteration % 2 == 1);
            const ov::TensorVector inputs{logits, logits};
            expect_same_outputs(infer(transformed, inputs, {kTokens, 2}), infer(original, inputs, {kTokens, 2}));
        }
    };
}

INSTANTIATE_TEST_SUITE_P(FuseSequentialTopKRouter,
                         FuseSequentialTopKRouterNumerics,
                         ::testing::Values(Variant::PHIMOE,
                                           Variant::I32_SELECTION,
                                           Variant::VALUES_WEIGHTS,
                                           Variant::MASK_F32_LOWEST,
                                           Variant::SHARED_SELECTION),
                         variant_name);

// The only difference to the two argmax steps: when a logit equals the masking value, the steps select the
// first expert twice, the rewritten router two different experts.
TEST_F(FuseSequentialTopKRouterChecked, LogitEqualToMaskSelectsTwoDifferentExperts) {
    model = router_model(make_router(Variant::MASK_F32_LOWEST));
    model_ref = router_model(make_reference_router(Variant::MASK_F32_LOWEST));
    post_check = [](const std::shared_ptr<ov::Model>& original, const std::shared_ptr<ov::Model>& transformed) {
        const float lowest = std::numeric_limits<float>::lowest();
        const auto logits = make_logits({0, lowest, lowest, lowest, 1, 2, 0, 0, 3, 3, 3, 3});
        const ov::TensorVector inputs{logits, logits};
        EXPECT_EQ(indices_of(infer(original, inputs, {kTokens, 2})[0]), (std::vector<int64_t>{0, 0, 1, 0, 0, 1}));
        EXPECT_EQ(indices_of(infer(transformed, inputs, {kTokens, 2})[0]), (std::vector<int64_t>{0, 1, 1, 0, 0, 1}));
    };
}

// A PhiMoE-like MoE layer without router/expert names, so only the structure can identify it. The expert
// mask uses the selection:
//   mask = ScatterElementsUpdate(zero, Convert(selection), weights, 1)
// (no Convert when the selection is already i32).
ov::Output<ov::Node> make_phimoe_layer(const ov::Output<ov::Node>& input,
                                       const Router& r,
                                       const ov::Output<ov::Node>& selection) {
    const auto zero =
        std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                std::make_shared<ov::op::v3::ShapeOf>(r.in.logits));
    const auto indices = selection.get_element_type() == ov::element::i32
                             ? selection
                             : std::make_shared<ov::op::v0::Convert>(selection, ov::element::i32)->output(0);
    const auto mask = std::make_shared<ov::op::v12::ScatterElementsUpdate>(zero, indices, r.weights, i64_scalar(1));
    const auto transposed =
        std::make_shared<ov::op::v1::Transpose>(mask,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0}));
    const auto routing = std::make_shared<ov::op::v1::Reshape>(
        transposed,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{kExperts, -1, 1}),
        false);
    const auto tile = std::make_shared<ov::op::v0::Tile>(
        input,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<size_t>{kExperts, 1}));
    const auto batched = std::make_shared<ov::op::v1::Reshape>(
        tile,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{kExperts, -1, kHidden}),
        false);
    // A SwiGLU expert body with i4 per-channel weights (BatchedMoEPattern wants at least two expert MatMuls).
    const auto weight = [](int seed) -> ov::Output<ov::Node> {
        std::vector<int8_t> values(kExperts * kHidden * kHidden);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<int8_t>((i * 3 + static_cast<size_t>(seed)) % 8) - 4;
        }
        const auto compressed =
            ov::op::v0::Constant::create(ov::element::i4, ov::Shape{kExperts, kHidden, kHidden}, values);
        const auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kExperts, kHidden, 1}, {0.0625f});
        return std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v0::Convert>(compressed, ov::element::f32),
            scale);
    };
    const auto gate = std::make_shared<ov::op::v0::MatMul>(batched, weight(1), false, true);
    const auto up = std::make_shared<ov::op::v0::MatMul>(batched, weight(2), false, true);
    const auto activation = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
    const auto down = std::make_shared<ov::op::v0::MatMul>(activation, weight(3), false, true);
    const auto weighted = std::make_shared<ov::op::v1::Multiply>(down, routing);
    return std::make_shared<ov::op::v1::ReduceSum>(weighted,
                                                   ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                   false);
}

// One MoE layer per selection of the router: SHARED_SELECTION gives two expert boundaries on one router.
std::shared_ptr<ov::Model> make_phimoe_model(const Router& r) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kHidden});
    ov::OutputVector outputs{make_phimoe_layer(input, r, r.selection)};
    if (r.selection_i32) {
        outputs.push_back(make_phimoe_layer(input, r, *r.selection_i32));
    }
    ov::ParameterVector params{input};
    params.insert(params.end(), r.in.params.begin(), r.in.params.end());
    return std::make_shared<ov::Model>(outputs, params);
}

std::vector<ov::npuw::moe::BatchedMoE> find_moes(const std::shared_ptr<ov::Model>& model) {
    const ov::npuw::moe::BatchedMoEPattern pattern;
    std::vector<ov::npuw::moe::BatchedMoE> found;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto moe = pattern.match(node)) {
            found.push_back(*moe);
        }
    }
    return found;
}

class FuseSequentialTopKRouterTopology : public FuseSequentialTopKRouterChecked,
                                         public ::testing::WithParamInterface<Variant> {};

TEST_P(FuseSequentialTopKRouterTopology, MakesEveryPhiMoeBoundaryVisibleToBatchedMoEPatternAndKeepsOutput) {
    model = make_phimoe_model(make_router(GetParam()));
    model_ref = make_phimoe_model(make_reference_router(GetParam()));
    const size_t boundaries = GetParam() == Variant::SHARED_SELECTION ? 2u : 1u;
    EXPECT_TRUE(find_moes(model).empty());
    post_check = [boundaries](const std::shared_ptr<ov::Model>& original,
                              const std::shared_ptr<ov::Model>& transformed) {
        const auto moes = find_moes(transformed);
        ASSERT_EQ(moes.size(), boundaries);
        for (const auto& moe : moes) {
            EXPECT_EQ(moe.num_selected, 2u);
            EXPECT_EQ(moe.num_experts, kExperts);
        }
        EXPECT_EQ(count_topk(transformed, 1), 0u);

        std::mt19937 rng(11);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int iteration = 0; iteration < 8; ++iteration) {
            ov::Tensor hidden(ov::element::f32, ov::Shape{kTokens, kHidden});
            for (size_t i = 0; i < hidden.get_size(); ++i) {
                hidden.data<float>()[i] = dist(rng);
            }
            const auto logits = random_logits(rng, iteration % 2 == 1);
            const ov::TensorVector inputs{hidden, logits, logits};
            expect_same_outputs(infer(transformed, inputs, {kTokens, kHidden}),
                                infer(original, inputs, {kTokens, kHidden}));
        }
    };
}

INSTANTIATE_TEST_SUITE_P(FuseSequentialTopKRouter,
                         FuseSequentialTopKRouterTopology,
                         ::testing::Values(Variant::PHIMOE, Variant::SHARED_SELECTION),
                         variant_name);

}  // namespace
