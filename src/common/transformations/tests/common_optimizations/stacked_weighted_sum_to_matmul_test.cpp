// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/stacked_weighted_sum_to_matmul.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/common_optimizations.hpp"
#include "transformations/convert_precision.hpp"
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

std::shared_ptr<Node> make_stack(const ParameterVector& parts, int64_t axis = 0) {
    OutputVector unsqueezed;
    for (const auto& part : parts) {
        unsqueezed.push_back(
            std::make_shared<op::v0::Unsqueeze>(part, op::v0::Constant::create(element::i64, {1}, {axis})));
    }
    return std::make_shared<op::v0::Concat>(unsqueezed, axis);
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

// MatMul(W[K, n], Reshape(stack, [n, -1])) -> Split -> Reshape to the shape of a part
OutputVector make_matmul_sums(const ParameterVector& parts,
                              const Output<Node>& stack,
                              const std::vector<std::vector<float>>& weights) {
    const auto type = stack.get_element_type();
    std::vector<float> flat_weights;
    for (const auto& row : weights) {
        flat_weights.insert(flat_weights.end(), row.begin(), row.end());
    }
    auto flat = std::make_shared<op::v1::Reshape>(
        stack,
        op::v0::Constant::create(element::i64, {2}, std::vector<int64_t>{static_cast<int64_t>(parts.size()), -1}),
        false);
    auto matmul =
        std::make_shared<op::v0::MatMul>(op::v0::Constant::create(type, {weights.size(), parts.size()}, flat_weights),
                                         flat);
    OutputVector rows{matmul};
    if (weights.size() > 1) {
        rows = std::make_shared<op::v1::Split>(matmul, op::v0::Constant::create(element::i64, {}, {0}), weights.size())
                   ->outputs();
    }
    const auto part_shape = op::util::make_try_fold<op::v3::ShapeOf>(parts[0], element::i64);
    OutputVector results;
    for (const auto& row : rows) {
        results.push_back(std::make_shared<op::v1::Reshape>(row, part_shape, false));
    }
    return results;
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
    return std::make_shared<Model>(make_matmul_sums(parts, make_stack(parts), p.weights), parts);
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
    Values(StackedWeightedSumParams{"f32_static_4parts_1sum", element::f32, {1, 8, 16}, {{1.f, 2.f, 3.f, 4.f}}},
           StackedWeightedSumParams{"f32_static_3parts_3sums",
                                    element::f32,
                                    {2, 5},
                                    {{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}, {7.f, 8.f, 9.f}}},
           StackedWeightedSumParams{"f16_static_2parts_2sums", element::f16, {2, 5}, {{0.5f, 1.5f}, {2.f, -1.f}}},
           StackedWeightedSumParams{"f32_dynamic_2parts_2sums",
                                    element::f32,
                                    {-1, -1, 16},
                                    {{0.25f, 0.75f}, {1.f, -1.f}}}),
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
        model_ref =
            std::make_shared<Model>(make_matmul_sums(parts, make_stack(parts), {{0.f, 50.f, 100.f, 150.f}}), parts);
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
        model_ref = std::make_shared<Model>(make_matmul_sums(parts, make_stack(parts), {{0.5f, 0.5f, 0.5f}}), parts);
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
        auto sums = make_matmul_sums(parts, stack, {{1.f, 2.f}});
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

TEST_F(StackedWeightedSumToMatMulTest, KeepDimsNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    auto mul = std::make_shared<op::v1::Multiply>(make_stack(parts), make_part_weights(element::f32, 3, {1.f, 2.f}));
    model = std::make_shared<Model>(OutputVector{make_reduce_sum(mul, 0, true)}, parts);
}

TEST_F(StackedWeightedSumToMatMulTest, LastAxisStackNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    auto mul = std::make_shared<op::v1::Multiply>(make_stack(parts, -1),
                                                  op::v0::Constant::create(element::f32, {2}, {1.f, 2.f}));
    model = std::make_shared<Model>(OutputVector{make_reduce_sum(mul, -1)}, parts);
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

// Plugins run CommonOptimizations after ConvertPrecision, so an Exp feeding the weighted sum stays in f32
TEST(TransformationTests, StackedWeightedSumToMatMulKeepsExpInF32AfterConvertPrecision) {
    auto parts = make_parts(2, element::f32, {2, 3});
    OutputVector unsqueezed;
    for (const auto& part : parts) {
        unsqueezed.push_back(std::make_shared<op::v0::Unsqueeze>(std::make_shared<op::v0::Exp>(part),
                                                                 op::v0::Constant::create(element::i64, {1}, {0})));
    }
    auto stack = std::make_shared<op::v0::Concat>(unsqueezed, 0);
    auto model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(stack, make_part_weights(element::f32, 3, {1e-3f, 2e-3f}))},
        parts);

    pass::Manager manager;
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true,
                                                  false);
    manager.register_pass<pass::CommonOptimizations>();
    manager.run_passes(model);

    size_t exps = 0, matmuls = 0;
    for (const auto& op : model->get_ops()) {
        ASSERT_FALSE(ov::is_type<op::v1::ReduceSum>(op));
        if (ov::is_type<op::v0::Exp>(op)) {
            ++exps;
            EXPECT_EQ(op->get_output_element_type(0), element::f32);
        } else if (ov::is_type<op::v0::MatMul>(op)) {
            ++matmuls;
            EXPECT_EQ(op->get_output_element_type(0), element::f32);
        }
    }
    EXPECT_EQ(exps, 2);
    EXPECT_EQ(matmuls, 1);
}
