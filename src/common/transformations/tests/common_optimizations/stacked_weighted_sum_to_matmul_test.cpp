// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/stacked_weighted_sum_to_matmul.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <numeric>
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

// Indices of the given weighted sums (by the Result they feed) in the order the pass visits them: the topological
// order of the ReduceSums. Rows of W follow this order.
std::vector<size_t> visit_order(const std::shared_ptr<Model>& model, const std::vector<size_t>& sums) {
    std::vector<size_t> order;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<op::v1::ReduceSum>(op)) {
            const auto index = static_cast<size_t>(model->get_result_index(op->output(0)));
            if (std::find(sums.begin(), sums.end(), index) != sums.end()) {
                order.push_back(index);
            }
        }
    }
    return order;
}

// MatMul(W, Reshape(stack, [n, -1])) -> Split -> Reshape to the shape of a part (of an unsqueezed part for the sums
// in `keep_dims_sums`), where row j of W is weights[order[j]]. Returns the sums indexed like `weights`.
OutputVector make_matmul_sums(const ParameterVector& parts,
                              const Output<Node>& stack,
                              const std::vector<std::vector<float>>& weights,
                              const std::vector<size_t>& order,
                              const std::vector<size_t>& keep_dims_sums = {}) {
    const auto type = stack.get_element_type();
    std::vector<float> flat_weights;
    for (const auto k : order) {
        flat_weights.insert(flat_weights.end(), weights[k].begin(), weights[k].end());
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
    const auto unsqueezed_part_shape =
        op::util::make_try_fold<op::v3::ShapeOf>(stack.get_node()->input_value(0), element::i64);
    OutputVector results(weights.size());
    for (size_t j = 0; j < order.size(); ++j) {
        const bool keep_dims =
            std::find(keep_dims_sums.begin(), keep_dims_sums.end(), order[j]) != keep_dims_sums.end();
        results[order[j]] =
            std::make_shared<op::v1::Reshape>(rows[j], keep_dims ? unsqueezed_part_shape : part_shape, false);
    }
    return results;
}

OutputVector make_matmul_sum(const ParameterVector& parts, const Output<Node>& stack, const std::vector<float>& row) {
    return make_matmul_sums(parts, stack, {row}, {0});
}

std::vector<size_t> all_sums(size_t count) {
    std::vector<size_t> sums(count);
    std::iota(sums.begin(), sums.end(), 0);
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

std::shared_ptr<Model> getModelRef(const StackedWeightedSumParams& p, const std::vector<size_t>& order) {
    auto parts = make_parts(p.weights[0].size(), p.type, p.part_shape);
    return std::make_shared<Model>(make_matmul_sums(parts, make_stack(parts), p.weights, order), parts);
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
        model_ref = getModelRef(GetParam(), visit_order(model, all_sums(GetParam().weights.size())));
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
            std::make_shared<Model>(make_matmul_sum(parts, make_stack(parts), {0.f, 50.f, 100.f, 150.f}), parts);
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
        model_ref = std::make_shared<Model>(make_matmul_sum(parts, make_stack(parts), {0.f, 5.f, 10.f, 15.f}), parts);
    }
}

// The weights are a Concat too (not folded yet) and come first: the stack is the Concat of unsqueezed parts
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
        model_ref = std::make_shared<Model>(make_matmul_sum(parts, make_stack(parts), {1.f, 2.f}), parts);
    }
}

// Sums are grouped by stack: one MatMul per stack
TEST_F(StackedWeightedSumToMatMulTest, TwoStacks) {
    const std::vector<std::vector<float>> weights_a{{1.f, 2.f}, {3.f, 4.f}};
    const std::vector<std::vector<float>> weights_b{{0.5f, 1.f, 1.5f}, {2.f, 2.5f, 3.f}};
    auto make_parts_ab = []() {
        return std::make_pair(make_parts(2, element::f32, {2, 3}), make_parts(3, element::f32, {4}));
    };
    {
        auto [parts_a, parts_b] = make_parts_ab();
        auto stack_a = make_stack(parts_a);
        auto stack_b = make_stack(parts_b);
        OutputVector sums;
        for (const auto& row : weights_a) {
            sums.push_back(make_weighted_sum(stack_a, make_part_weights(element::f32, 3, row)));
        }
        for (const auto& row : weights_b) {
            sums.push_back(make_weighted_sum(stack_b, make_part_weights(element::f32, 2, row)));
        }
        ParameterVector params = parts_a;
        params.insert(params.end(), parts_b.begin(), parts_b.end());
        model = std::make_shared<Model>(sums, params);
    }
    {
        auto order_a = visit_order(model, {0, 1});
        auto order_b = visit_order(model, {2, 3});
        std::for_each(order_b.begin(), order_b.end(), [](size_t& k) {
            k -= 2;
        });
        auto [parts_a, parts_b] = make_parts_ab();
        auto sums = make_matmul_sums(parts_a, make_stack(parts_a), weights_a, order_a);
        const auto sums_b = make_matmul_sums(parts_b, make_stack(parts_b), weights_b, order_b);
        sums.insert(sums.end(), sums_b.begin(), sums_b.end());
        ParameterVector params = parts_a;
        params.insert(params.end(), parts_b.begin(), parts_b.end());
        model_ref = std::make_shared<Model>(sums, params);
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
        model_ref = std::make_shared<Model>(make_matmul_sum(parts, make_stack(parts), {0.5f, 0.5f, 0.5f}), parts);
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
        auto sums = make_matmul_sum(parts, stack, {1.f, 2.f});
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

// Sums with and without keep_dims share one MatMul; a keep_dims sum keeps the leading 1
TEST_F(StackedWeightedSumToMatMulTest, KeepDims) {
    const std::vector<std::vector<float>> weights{{1.f, 2.f}, {3.f, 4.f}};
    {
        auto parts = make_parts(2, element::f32, {2, 3});
        auto stack = make_stack(parts);
        OutputVector sums;
        for (size_t k = 0; k < weights.size(); ++k) {
            auto mul = std::make_shared<op::v1::Multiply>(stack, make_part_weights(element::f32, 3, weights[k]));
            sums.push_back(make_reduce_sum(mul, 0, k == 1));
        }
        model = std::make_shared<Model>(sums, parts);
    }
    {
        auto parts = make_parts(2, element::f32, {2, 3});
        model_ref = std::make_shared<Model>(
            make_matmul_sums(parts, make_stack(parts), weights, visit_order(model, all_sums(2)), {1}),
            parts);
    }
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

TEST_F(StackedWeightedSumToMatMulTest, IntegerStackNotTransformed) {
    auto parts = make_parts(2, element::i32, {2, 3});
    model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(make_stack(parts), make_part_weights(element::i32, 3, {1.f, 2.f}))},
        parts);
}

// Parts unsqueezed on another axis are not stacked along the reduced axis
TEST_F(StackedWeightedSumToMatMulTest, UnsqueezeOnOtherAxisNotTransformed) {
    auto parts = make_parts(2, element::f32, {2, 3});
    OutputVector unsqueezed;
    for (const auto& part : parts) {
        unsqueezed.push_back(
            std::make_shared<op::v0::Unsqueeze>(part, op::v0::Constant::create(element::i64, {1}, {1})));
    }
    auto stack = std::make_shared<op::v0::Concat>(unsqueezed, 0);
    model = std::make_shared<Model>(
        OutputVector{make_weighted_sum(stack, op::v0::Constant::create(element::f32, {4, 1, 1}, {1.f, 2.f, 3.f, 4.f}))},
        parts);
}
