// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/stacked_weighted_sum_to_matmul.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/low_precision/mark_dequantization_subgraph.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

namespace {

ParameterVector make_parts(size_t n, const element::Type& type, const PartialShape& shape) {
    ParameterVector parts;
    for (size_t i = 0; i < n; ++i) {
        parts.push_back(std::make_shared<op::v0::Parameter>(type, shape));
    }
    return parts;
}

std::shared_ptr<Node> make_stack(const ParameterVector& parts) {
    OutputVector unsqueezed;
    for (const auto& part : parts) {
        unsqueezed.push_back(
            std::make_shared<op::v0::Unsqueeze>(part, op::v0::Constant::create(element::i64, {1}, {0})));
    }
    return std::make_shared<op::v0::Concat>(unsqueezed, 0);
}

std::shared_ptr<Node> make_reduce_sum(const Output<Node>& input, int64_t axis = 0, bool keep_dims = false) {
    return std::make_shared<op::v1::ReduceSum>(input, op::v0::Constant::create(element::i64, {1}, {axis}), keep_dims);
}

// Per-part weights [n, 1, ..., 1] for a stack of the given rank
std::shared_ptr<Node> make_part_weights(const element::Type& type,
                                        size_t stack_rank,
                                        const std::vector<float>& values) {
    Shape shape(stack_rank, 1);
    shape[0] = values.size();
    return op::v0::Constant::create(type, shape, values);
}

std::shared_ptr<Node> make_weighted_sum(const Output<Node>& stack, const Output<Node>& weights) {
    return make_reduce_sum(std::make_shared<op::v1::Multiply>(stack, weights));
}

// Reference for the K weighted sums of one stack:
//
//   stack [n, d...] -> Reshape [n, D] -> MatMul(W [K, n], .) -> Split(0) (if K > 1) -> K x Reshape to [d...]
//
// The pass visits the sums in topological order. For sums that feed the Results in order this is the reverse order,
// so row j of W holds the weights of sum K-1-j, and Split output j replaces it. Returns the sums in their own order.
OutputVector make_matmul_sums(const Output<Node>& stack, const std::vector<std::vector<float>>& weights) {
    const auto k_sums = weights.size();
    const auto parts = static_cast<int64_t>(weights[0].size());
    std::vector<float> flat_weights;
    for (size_t j = 0; j < k_sums; ++j) {
        const auto& row = weights[k_sums - 1 - j];
        flat_weights.insert(flat_weights.end(), row.begin(), row.end());
    }
    auto flat =
        std::make_shared<op::v1::Reshape>(stack,
                                          op::v0::Constant::create(element::i64, {2}, std::vector<int64_t>{parts, -1}),
                                          false);
    auto matmul = std::make_shared<op::v0::MatMul>(
        op::v0::Constant::create(stack.get_element_type(), {k_sums, static_cast<size_t>(parts)}, flat_weights),
        flat);
    OutputVector rows{matmul};
    if (k_sums > 1) {
        rows =
            std::make_shared<op::v1::Split>(matmul, op::v0::Constant::create(element::i64, {}, {0}), k_sums)->outputs();
    }
    // The shape of the stack without its first dimension; folded for a static stack
    const auto part_shape = op::util::make_try_fold<op::v8::Slice>(
        op::util::make_try_fold<op::v3::ShapeOf>(stack, element::i64),
        op::v0::Constant::create(element::i64, {1}, {1}),
        op::v0::Constant::create(element::i64, {1}, {std::numeric_limits<int64_t>::max()}),
        op::v0::Constant::create(element::i64, {1}, {1}),
        op::v0::Constant::create(element::i64, {1}, {0}));
    OutputVector sums(k_sums);
    for (size_t j = 0; j < k_sums; ++j) {
        sums[k_sums - 1 - j] = std::make_shared<op::v1::Reshape>(rows[j], part_shape, false);
    }
    return sums;
}

struct StackedWeightedSumParams {
    std::string name;
    element::Type type;
    PartialShape part_shape;
    std::vector<std::vector<float>> weights;  // one row of n weights per weighted sum
};

std::shared_ptr<Model> getModel(const StackedWeightedSumParams& p) {
    auto parts = make_parts(p.weights[0].size(), p.type, p.part_shape);
    auto stack = make_stack(parts);
    OutputVector sums;
    for (const auto& row : p.weights) {
        sums.push_back(
            make_weighted_sum(stack, make_part_weights(p.type, stack->get_output_partial_shape(0).size(), row)));
    }
    return std::make_shared<Model>(sums, parts);
}

std::shared_ptr<Model> getModelRef(const StackedWeightedSumParams& p) {
    auto parts = make_parts(p.weights[0].size(), p.type, p.part_shape);
    return std::make_shared<Model>(make_matmul_sums(make_stack(parts), p.weights), parts);
}

class StackedWeightedSumToMatMulTest : public TransformationTestsF {
public:
    StackedWeightedSumToMatMulTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::StackedWeightedSumToMatMul>();
    }
};

class StackedWeightedSumToMatMulAfterMarkDequantizationTest : public TransformationTestsF {
public:
    StackedWeightedSumToMatMulAfterMarkDequantizationTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MarkDequantization>(element::TypeVector{element::u8});
        manager.register_pass<pass::StackedWeightedSumToMatMul>();
    }
};

class StackedWeightedSumToMatMulParamTest : public StackedWeightedSumToMatMulTest,
                                            public WithParamInterface<StackedWeightedSumParams> {
public:
    static std::string getTestCaseName(const TestParamInfo<StackedWeightedSumParams>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        StackedWeightedSumToMatMulTest::SetUp();
        model = getModel(GetParam());
        model_ref = getModelRef(GetParam());
    }
};

}  // namespace

TEST_P(StackedWeightedSumToMatMulParamTest, Transform) {}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    StackedWeightedSumToMatMulParamTest,
    Values(
        StackedWeightedSumParams{"f32_static_4parts_1sum", element::f32, {1, 8, 16}, {{1.f, 2.f, 3.f, 4.f}}},
        StackedWeightedSumParams{"f32_static_3parts_3sums",
                                 element::f32,
                                 {2, 5},
                                 {{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}, {7.f, 8.f, 9.f}}},
        StackedWeightedSumParams{"f16_static_2parts_2sums", element::f16, {2, 5}, {{0.5f, 1.5f}, {2.f, -1.f}}},
        StackedWeightedSumParams{"f32_dynamic_2parts_2sums", element::f32, {-1, -1, 16}, {{0.25f, 0.75f}, {1.f, -1.f}}},
        StackedWeightedSumParams{"f32_static_1part_1sum", element::f32, {2, 5}, {{3.f}}}),
    StackedWeightedSumToMatMulParamTest::getTestCaseName);

// Weights are a dequantized constant subgraph, as in quantized ControlNets
TEST_F(StackedWeightedSumToMatMulTest, DequantizedWeights) {
    {
        auto parts = make_parts(4, element::f32, {1, 8, 16});
        auto quantized = op::v0::Constant::create(element::u16, {4, 1, 1, 1}, {100, 200, 300, 400});
        auto zero_point = op::v0::Constant::create(element::u16, {}, {100});
        auto shifted = std::make_shared<op::v1::Subtract>(std::make_shared<op::v0::Convert>(quantized, element::f32),
                                                          std::make_shared<op::v0::Convert>(zero_point, element::f32));
        auto weights = std::make_shared<op::v1::Multiply>(shifted, op::v0::Constant::create(element::f32, {}, {0.5f}));
        auto mul = std::make_shared<op::v1::Multiply>(weights, make_stack(parts));
        model = std::make_shared<Model>(OutputVector{make_reduce_sum(mul)}, parts);
    }
    {
        auto parts = make_parts(4, element::f32, {1, 8, 16});
        model_ref = std::make_shared<Model>(make_matmul_sums(make_stack(parts), {{0.f, 50.f, 100.f, 150.f}}), parts);
    }
}

// u8 weights marked by MarkDequantization, which disables their constant folding, are still folded into W
TEST_F(StackedWeightedSumToMatMulAfterMarkDequantizationTest, DequantizedU8Weights) {
    {
        auto parts = make_parts(4, element::f32, {1, 8, 16});
        auto quantized = op::v0::Constant::create(element::u8, {4, 1, 1, 1}, {100, 110, 120, 130});
        auto zero_point = op::v0::Constant::create(element::u8, {}, {100});
        auto shifted = std::make_shared<op::v1::Subtract>(std::make_shared<op::v0::Convert>(quantized, element::f32),
                                                          std::make_shared<op::v0::Convert>(zero_point, element::f32));
        auto weights = std::make_shared<op::v1::Multiply>(shifted, op::v0::Constant::create(element::f32, {}, {0.5f}));
        model = std::make_shared<Model>(OutputVector{make_weighted_sum(make_stack(parts), weights)}, parts);
    }
    {
        auto parts = make_parts(4, element::f32, {1, 8, 16});
        model_ref = std::make_shared<Model>(make_matmul_sums(make_stack(parts), {{0.f, 5.f, 10.f, 15.f}}), parts);
    }
}

// The weights are a Concat too (not folded yet) and come first
TEST_F(StackedWeightedSumToMatMulTest, ConcatWeightsFirst) {
    {
        auto parts = make_parts(2, element::f32, {2, 3});
        auto weights =
            std::make_shared<op::v0::Concat>(OutputVector{op::v0::Constant::create(element::f32, {1, 1, 1}, {1.f}),
                                                          op::v0::Constant::create(element::f32, {1, 1, 1}, {2.f})},
                                             0);
        auto mul = std::make_shared<op::v1::Multiply>(weights, make_stack(parts));
        model = std::make_shared<Model>(OutputVector{make_reduce_sum(mul)}, parts);
    }
    {
        auto parts = make_parts(2, element::f32, {2, 3});
        model_ref = std::make_shared<Model>(make_matmul_sums(make_stack(parts), {{1.f, 2.f}}), parts);
    }
}

// Any floating-point tensor with a static first dimension is a stack, not only a Concat of unsqueezed parts
TEST_F(StackedWeightedSumToMatMulTest, TensorStack) {
    {
        auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{3, 2, 5});
        model = std::make_shared<Model>(
            OutputVector{make_weighted_sum(stack, make_part_weights(element::f32, 3, {1.f, 2.f, 3.f}))},
            ParameterVector{stack});
    }
    {
        auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{3, 2, 5});
        model_ref = std::make_shared<Model>(make_matmul_sums(stack, {{1.f, 2.f, 3.f}}), ParameterVector{stack});
    }
}

// Sums are grouped by stack: one MatMul per stack. The pass visits the sums in reverse order of the Results (b1, b0,
// a1, a0), so W of each stack has the rows of its sums in reverse order.
TEST_F(StackedWeightedSumToMatMulTest, TwoStacks) {
    {
        auto a = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 2, 3});
        auto b = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{3, 4});
        auto a0 = make_weighted_sum(a, make_part_weights(element::f32, 3, {1.f, 2.f}));
        auto a1 = make_weighted_sum(a, make_part_weights(element::f32, 3, {3.f, 4.f}));
        auto b0 = make_weighted_sum(b, make_part_weights(element::f32, 2, {0.5f, 1.f, 1.5f}));
        auto b1 = make_weighted_sum(b, make_part_weights(element::f32, 2, {2.f, 2.5f, 3.f}));
        model = std::make_shared<Model>(OutputVector{a0, a1, b0, b1}, ParameterVector{a, b});
    }
    {
        auto a = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 2, 3});
        auto b = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{3, 4});
        auto a_flat = std::make_shared<op::v1::Reshape>(a, op::v0::Constant::create(element::i64, {2}, {2, -1}), false);
        auto a_w = op::v0::Constant::create(element::f32, {2, 2}, {3.f, 4.f, 1.f, 2.f});
        auto a_split = std::make_shared<op::v1::Split>(std::make_shared<op::v0::MatMul>(a_w, a_flat),
                                                       op::v0::Constant::create(element::i64, {}, {0}),
                                                       2);
        auto a_shape = op::v0::Constant::create(element::i64, {2}, {2, 3});
        auto a1 = std::make_shared<op::v1::Reshape>(a_split->output(0), a_shape, false);
        auto a0 = std::make_shared<op::v1::Reshape>(a_split->output(1), a_shape, false);

        auto b_flat = std::make_shared<op::v1::Reshape>(b, op::v0::Constant::create(element::i64, {2}, {3, -1}), false);
        auto b_w = op::v0::Constant::create(element::f32, {2, 3}, {2.f, 2.5f, 3.f, 0.5f, 1.f, 1.5f});
        auto b_split = std::make_shared<op::v1::Split>(std::make_shared<op::v0::MatMul>(b_w, b_flat),
                                                       op::v0::Constant::create(element::i64, {}, {0}),
                                                       2);
        auto b_shape = op::v0::Constant::create(element::i64, {1}, {4});
        auto b1 = std::make_shared<op::v1::Reshape>(b_split->output(0), b_shape, false);
        auto b0 = std::make_shared<op::v1::Reshape>(b_split->output(1), b_shape, false);

        model_ref = std::make_shared<Model>(OutputVector{a0, a1, b0, b1}, ParameterVector{a, b});
    }
}

// Sums with and without keep_dims share one MatMul; a keep_dims sum keeps the leading 1
TEST_F(StackedWeightedSumToMatMulTest, KeepDims) {
    {
        auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, -1, 3});
        auto sum0 =
            make_reduce_sum(std::make_shared<op::v1::Multiply>(stack, make_part_weights(element::f32, 3, {1.f, 2.f})));
        auto sum1 =
            make_reduce_sum(std::make_shared<op::v1::Multiply>(stack, make_part_weights(element::f32, 3, {3.f, 4.f})),
                            0,
                            true);
        model = std::make_shared<Model>(OutputVector{sum0, sum1}, ParameterVector{stack});
    }
    {
        auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, -1, 3});
        auto flat =
            std::make_shared<op::v1::Reshape>(stack, op::v0::Constant::create(element::i64, {2}, {2, -1}), false);
        auto w = op::v0::Constant::create(element::f32, {2, 2}, {3.f, 4.f, 1.f, 2.f});
        auto split = std::make_shared<op::v1::Split>(std::make_shared<op::v0::MatMul>(w, flat),
                                                     op::v0::Constant::create(element::i64, {}, {0}),
                                                     2);
        auto part_shape = std::make_shared<op::v8::Slice>(
            std::make_shared<op::v3::ShapeOf>(stack, element::i64),
            op::v0::Constant::create(element::i64, {1}, {1}),
            op::v0::Constant::create(element::i64, {1}, {std::numeric_limits<int64_t>::max()}),
            op::v0::Constant::create(element::i64, {1}, {1}),
            op::v0::Constant::create(element::i64, {1}, {0}));
        auto keep_dims_shape =
            std::make_shared<op::v0::Concat>(OutputVector{op::v0::Constant::create(element::i64, {1}, {1}), part_shape},
                                             0);
        auto sum1 = std::make_shared<op::v1::Reshape>(split->output(0), keep_dims_shape, false);
        auto sum0 = std::make_shared<op::v1::Reshape>(split->output(1), part_shape, false);
        model_ref = std::make_shared<Model>(OutputVector{sum0, sum1}, ParameterVector{stack});
    }
}

// A sum of one stack is itself the stack of another sum: rewriting in reverse order rewires the second MatMul to the
// first MatMul's output instead of keeping the old ReduceSum live
TEST_F(StackedWeightedSumToMatMulTest, ChainedSums) {
    {
        auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, -1});
        auto sum1 = make_weighted_sum(stack, make_part_weights(element::f32, 3, {1.f, 2.f}));
        auto sum2 = make_weighted_sum(sum1, make_part_weights(element::f32, 2, {3.f, 4.f, 5.f}));
        model = std::make_shared<Model>(OutputVector{sum2}, ParameterVector{stack});
    }
    {
        auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, -1});
        auto sums1 = make_matmul_sums(stack, {{1.f, 2.f}});
        auto sums2 = make_matmul_sums(sums1[0], {{3.f, 4.f, 5.f}});
        model_ref = std::make_shared<Model>(sums2, ParameterVector{stack});
    }
}

// A scalar weight applies to every part
TEST_F(StackedWeightedSumToMatMulTest, ScalarWeight) {
    {
        auto parts = make_parts(3, element::f32, {2, 5});
        model = std::make_shared<Model>(
            OutputVector{make_weighted_sum(make_stack(parts), op::v0::Constant::create(element::f32, {}, {0.5f}))},
            parts);
    }
    {
        auto parts = make_parts(3, element::f32, {2, 5});
        model_ref = std::make_shared<Model>(make_matmul_sums(make_stack(parts), {{0.5f, 0.5f, 0.5f}}), parts);
    }
}

TEST_F(StackedWeightedSumToMatMulTest, StackUsedElsewhere) {
    {
        auto parts = make_parts(2, element::f32, {2, 3});
        auto stack = make_stack(parts);
        auto sum = make_weighted_sum(stack, make_part_weights(element::f32, 3, {1.f, 2.f}));
        model = std::make_shared<Model>(OutputVector{sum, std::make_shared<op::v0::Relu>(stack)}, parts);
    }
    {
        auto parts = make_parts(2, element::f32, {2, 3});
        auto stack = make_stack(parts);
        auto sums = make_matmul_sums(stack, {{1.f, 2.f}});
        model_ref = std::make_shared<Model>(OutputVector{sums[0], std::make_shared<op::v0::Relu>(stack)}, parts);
    }
}

TEST_F(StackedWeightedSumToMatMulTest, NonConstantWeightsNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    auto weights = std::make_shared<op::v0::Parameter>(element::f32, Shape{2, 1, 1});
    auto sum = make_weighted_sum(make_stack(parts), weights);
    parts.push_back(weights);
    model = std::make_shared<Model>(OutputVector{sum}, parts);
}

TEST_F(StackedWeightedSumToMatMulTest, PerElementWeightsNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    auto weights = op::v0::Constant::create(element::f32, {2, 1, 3}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    model = std::make_shared<Model>(OutputVector{make_weighted_sum(make_stack(parts), weights)}, parts);
}

TEST_F(StackedWeightedSumToMatMulTest, OtherReduceAxisNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    auto mul = std::make_shared<op::v1::Multiply>(make_stack(parts), make_part_weights(element::f32, 3, {1.f, 2.f}));
    model = std::make_shared<Model>(OutputVector{make_reduce_sum(mul, 1)}, parts);
}

TEST_F(StackedWeightedSumToMatMulTest, ProductUsedElsewhereNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    auto mul = std::make_shared<op::v1::Multiply>(make_stack(parts), make_part_weights(element::f32, 3, {1.f, 2.f}));
    model = std::make_shared<Model>(OutputVector{make_reduce_sum(mul), std::make_shared<op::v0::Relu>(mul)}, parts);
}

// Weights of a higher rank than the stack broadcast it to a new shape
TEST_F(StackedWeightedSumToMatMulTest, WeightsAddingDimensionNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(make_stack(parts), make_part_weights(element::f32, 4, {1.f, 2.f}))},
        parts);
}

// Weights with more values than the stack's first dimension broadcast the stack along it
TEST_F(StackedWeightedSumToMatMulTest, WeightsBroadcastingStackNotTransformed) {
    auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 4});
    model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(stack, make_part_weights(element::f32, 2, {1.f, 2.f, 3.f}))},
        ParameterVector{stack});
}

TEST_F(StackedWeightedSumToMatMulTest, IntegerStackNotTransformed) {
    auto parts = make_parts(2, element::i32, {2, 3});
    model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(make_stack(parts), make_part_weights(element::i32, 3, {1.f, 2.f}))},
        parts);
}

TEST_F(StackedWeightedSumToMatMulTest, DynamicFirstDimNotTransformed) {
    auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, 2, 5});
    model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(stack, op::v0::Constant::create(element::f32, {}, {0.5f}))},
        ParameterVector{stack});
}

// A zero-length stacking axis would flatten to [0, 1] via [0, -1], mismatching the final Reshape
TEST_F(StackedWeightedSumToMatMulTest, ZeroLengthStackNotTransformed) {
    auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{0, 3});
    model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(stack, op::v0::Constant::create(element::f32, {}, {0.5f}))},
        ParameterVector{stack});
}

// Lower-rank weights [3] on a [3, 3] stack broadcast along columns, not along the stacking axis
TEST_F(StackedWeightedSumToMatMulTest, LowerRankWeightsNotTransformed) {
    auto stack = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{3, 3});
    auto weights = op::v0::Constant::create(element::f32, {3}, {1.f, 2.f, 3.f});
    model = std::make_shared<Model>(OutputVector{make_weighted_sum(stack, weights)}, ParameterVector{stack});
}