// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sign.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/tensor_iterator.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/precision_sensitive_attribute.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/opsets/opset2_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"
#include "transformations/fp16_compression/mark_floatpoint_range.hpp"
#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

using namespace testing;
using namespace ov;
using namespace std;
using namespace ov::opset10;

namespace v0 = ov::op::v0;

namespace {
void disable_fp16_conversion(const std::vector<std::shared_ptr<Node>>& nodes) {
    for (const auto& node : nodes) {
        disable_conversion(node, element::f16);
    }
}
}  // namespace

class SquarePrecisionTests : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        // The runtime-key comparator does not detect unexpected keys.
        ASSERT_EQ(is_conversion_disabled(checked_node, element::f16), expected_disabled);
    }

    shared_ptr<Node> checked_node;
    bool expected_disabled = false;
};

TEST_F(SquarePrecisionTests, MarkSquareForMixedPrecision) {
    auto input = make_shared<Parameter>(element::f32, PartialShape::dynamic());
    auto square = make_shared<Multiply>(input, input);
    checked_node = square;
    expected_disabled = true;
    model = make_shared<Model>(OutputVector{square}, ParameterVector{input});
    model_ref = model->clone();
    disable_conversion(model_ref->get_results().at(0)->input_value(0).get_node_shared_ptr(), element::f16);
}

TEST_F(SquarePrecisionTests, DoNotMarkSquareOnQuantizedPath) {
    auto input = make_shared<Parameter>(element::f32, Shape{1, 16});
    auto low = Constant::create(element::f32, Shape{}, {-1000.0f});
    auto high = Constant::create(element::f32, Shape{}, {1000.0f});
    auto fq = make_shared<FakeQuantize>(input, low, high, low, high, 256);
    auto square = make_shared<Multiply>(fq, fq);
    checked_node = square;
    model = make_shared<Model>(OutputVector{square}, ParameterVector{input});
}

TEST_F(SquarePrecisionTests, DoNotMarkSquareAfterReshapeOnQuantizedPath) {
    auto input = make_shared<Parameter>(element::f32, Shape{1, 16});
    auto low = Constant::create(element::f32, Shape{}, {-1000.0f});
    auto high = Constant::create(element::f32, Shape{}, {1000.0f});
    auto fq = make_shared<FakeQuantize>(input, low, high, low, high, 256);
    auto shape = Constant::create(element::i64, Shape{2}, {2, 8});
    auto reshape = make_shared<Reshape>(fq, shape, false);
    auto quantized_square = make_shared<Multiply>(reshape, reshape);
    auto square = make_shared<Multiply>(input, input);
    checked_node = quantized_square;
    model = make_shared<Model>(OutputVector{quantized_square, square}, ParameterVector{input});
    model_ref = model->clone();
    disable_conversion(model_ref->get_results().at(1)->input_value(0).get_node_shared_ptr(), element::f16);
}

TEST_F(SquarePrecisionTests, DoNotMarkMultiplyOfDifferentInputs) {
    auto input = make_shared<Parameter>(element::f32, Shape{1, 16});
    auto other = make_shared<Parameter>(element::f32, Shape{1, 16});
    auto multiply = make_shared<Multiply>(input, other);
    checked_node = multiply;
    model = make_shared<Model>(OutputVector{multiply}, ParameterVector{input, other});
}

TEST_F(SquarePrecisionTests, DoNotMarkMultiplyOfDifferentOutputs) {
    auto input = make_shared<Parameter>(element::f32, Shape{2, 16});
    auto axis = Constant::create(element::i64, Shape{}, {0});
    auto split = make_shared<ov::op::v1::Split>(input, axis, 2);
    auto multiply = make_shared<Multiply>(split->output(0), split->output(1));
    checked_node = multiply;
    model = make_shared<Model>(OutputVector{multiply}, ParameterVector{input});
}

TEST_F(SquarePrecisionTests, DoNotMarkNonF32Square) {
    auto input = make_shared<Parameter>(element::i32, Shape{1, 16});
    auto square = make_shared<Multiply>(input, input);
    checked_node = square;
    model = make_shared<Model>(OutputVector{square}, ParameterVector{input});
}

TEST_F(SquarePrecisionTests, DoNotMarkF16SquareWithF32Output) {
    auto input = make_shared<Parameter>(element::f16, Shape{1, 16});
    auto square =
        make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(element::TypeVector{element::f16, element::f16},
                                                               element::TypeVector{element::f32},
                                                               input,
                                                               input);
    checked_node = square;
    model = make_shared<Model>(OutputVector{square}, ParameterVector{input});
}

TEST_F(SquarePrecisionTests, DoNotMarkF32SquareWithF16Output) {
    auto input = make_shared<Parameter>(element::f32, Shape{1, 16});
    auto square =
        make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(element::TypeVector{element::f32, element::f32},
                                                               element::TypeVector{element::f16},
                                                               input,
                                                               input);
    checked_node = square;
    model = make_shared<Model>(OutputVector{square}, ParameterVector{input});
}

TEST(TransformationTests, keep_precission_sensitive_fp32_1) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(exp_1, element::f16);
        disable_conversion(reduce_sum_1, element::f16);
        disable_conversion(mul_1, element::f16);
        disable_conversion(factor_const, element::f16);
        disable_conversion(factor_const_decompressed, element::f16);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, keep_precission_sensitive_fp32_with_reducemean) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_mean_1 = make_shared<ReduceMean>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_mean_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(exp_1, element::f16);
        disable_conversion(reduce_mean_1, element::f16);
        disable_conversion(mul_1, element::f16);
        disable_conversion(factor_const, element::f16);
        disable_conversion(factor_const_decompressed, element::f16);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkSugraphsToKeepInMixedPrecision_reducesum_without_exp) {
    // ReduceSum without Exp is not a precision sensitive case,
    // no nodes should be marked with disable_fp16_compression
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
    auto reduce_sum_1 = make_shared<ReduceSum>(input_1, reduction_axes);

    auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
    auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
    auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
    auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

    model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, keep_precission_sensitive_fp32_2) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto unsqueeze_axes = Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<Unsqueeze>(exp_1, unsqueeze_axes);
        auto reduce_sum_1 = make_shared<ReduceSum>(unsqueeze_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto unsqueeze_axes = Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<Unsqueeze>(exp_1, unsqueeze_axes);
        auto reduce_sum_1 = make_shared<ReduceSum>(unsqueeze_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(exp_1, ov::element::f16);
        disable_conversion(reduce_sum_1, ov::element::f16);
        disable_conversion(mul_1, ov::element::f16);
        disable_conversion(unsqueeze_1, ov::element::f16);
        disable_conversion(factor_const, ov::element::f16);
        disable_conversion(factor_const_decompressed, ov::element::f16);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, keep_precission_sensitive_fp32_3) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);
        auto addition_const = Constant::create(element::f32, Shape{1}, {0.1f});
        auto add_1 = make_shared<Add>(reduce_sum_1, addition_const);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(add_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);
        auto addition_const = Constant::create(element::f32, Shape{1}, {0.1f});
        auto add_1 = make_shared<Add>(reduce_sum_1, addition_const);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(add_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(exp_1, ov::element::f16);
        disable_conversion(reduce_sum_1, ov::element::f16);
        disable_conversion(mul_1, ov::element::f16);
        disable_conversion(add_1, ov::element::f16);
        disable_conversion(addition_const, ov::element::f16);
        disable_conversion(factor_const, ov::element::f16);
        disable_conversion(factor_const_decompressed, ov::element::f16);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    //    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, keep_precission_sensitive_fp32_7) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    // subgraph from t2t-vit-7
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3136, 32});
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3136, 32});
        auto input_3 = make_shared<Parameter>(element::f32, Shape{1, 3136, 64, 1});
        auto input_4 = make_shared<Parameter>(element::f32, Shape{128, 64});
        auto exp_1 = make_shared<Exp>(input_1);
        auto exp_2 = make_shared<Exp>(input_2);

        auto factor_1 = Constant::create(element::f32, Shape{1}, {0.5});  // add decompression
        auto mul_1 = make_shared<Multiply>(exp_1, factor_1);
        auto factor_2 = Constant::create(element::f32, Shape{1}, {0.5});
        auto mul_2 = make_shared<Multiply>(exp_2, factor_2);

        auto const_unsqueeze_1 = Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_1 = make_shared<Reshape>(mul_1, const_unsqueeze_1, false);

        auto const_unsqueeze_2 = Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_2 = make_shared<Reshape>(mul_2, const_unsqueeze_1, false);
        auto reduction_axes_1 = Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_1 = make_shared<ReduceSum>(mul_2, reduction_axes_1, true);
        auto mul_3 = make_shared<Multiply>(reduce_sum_1, mul_1);
        auto mul_4 = make_shared<Multiply>(input_3, unsqueeze_2);

        auto reduction_axes_2 = Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_2 = make_shared<ReduceSum>(mul_4, reduction_axes_2);
        auto reduction_axes_3 = Constant::create(element::i64, Shape{1}, {2});
        auto reduce_sum_3 = make_shared<ReduceSum>(mul_3, reduction_axes_3, true);

        auto broadcast_to_shape = Constant::create(element::i64, Shape{3}, {1, 1, 1});
        auto broadcast = make_shared<Broadcast>(reduce_sum_3, broadcast_to_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto tile_shape = Constant::create(element::i64, Shape{3}, {1, 1, 64});
        auto tile = make_shared<Tile>(broadcast, tile_shape);
        auto eps_const = Constant::create(element::f32, Shape{1}, {1.e-10});
        auto add_1 = make_shared<Add>(tile, eps_const);

        auto const_unsqueeze_3 = Constant::create(element::i64, Shape{4}, {1, 1, 64, 32});
        auto unsqueeze_3 = make_shared<Reshape>(reduce_sum_2, const_unsqueeze_3, false);
        auto mul_5 = make_shared<Multiply>(unsqueeze_1, unsqueeze_3);

        auto reduction_axes_4 = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_4 = make_shared<ReduceSum>(mul_5, reduction_axes_4);

        auto div_1 = make_shared<Divide>(reduce_sum_4, add_1);
        auto matmul_1 = make_shared<MatMul>(div_1, input_4, false, true);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2, input_3, input_4});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3136, 32});
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3136, 32});
        auto input_3 = make_shared<Parameter>(element::f32, Shape{1, 3136, 64, 1});
        auto input_4 = make_shared<Parameter>(element::f32, Shape{128, 64});
        auto exp_1 = make_shared<Exp>(input_1);
        auto exp_2 = make_shared<Exp>(input_2);

        auto factor_1 = Constant::create(element::f32, Shape{1}, {0.5});  // add decompression
        auto mul_1 = make_shared<Multiply>(exp_1, factor_1);
        auto factor_2 = Constant::create(element::f32, Shape{1}, {0.5});
        auto mul_2 = make_shared<Multiply>(exp_2, factor_2);

        auto const_unsqueeze_1 = Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_1 = make_shared<Reshape>(mul_1, const_unsqueeze_1, false);

        auto const_unsqueeze_2 = Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_2 = make_shared<Reshape>(mul_2, const_unsqueeze_2, false);
        auto reduction_axes_1 = Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_1 = make_shared<ReduceSum>(mul_2, reduction_axes_1, true);
        auto mul_3 = make_shared<Multiply>(reduce_sum_1, mul_1);
        auto mul_4 = make_shared<Multiply>(input_3, unsqueeze_2);

        auto reduction_axes_2 = Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_2 = make_shared<ReduceSum>(mul_4, reduction_axes_2);
        auto reduction_axes_3 = Constant::create(element::i64, Shape{1}, {2});
        auto reduce_sum_3 = make_shared<ReduceSum>(mul_3, reduction_axes_3, true);

        auto broadcast_to_shape = Constant::create(element::i64, Shape{3}, {1, 1, 1});
        auto broadcast = make_shared<Broadcast>(reduce_sum_3, broadcast_to_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto tile_shape = Constant::create(element::i64, Shape{3}, {1, 1, 64});
        auto tile = make_shared<Tile>(broadcast, tile_shape);
        auto eps_const = Constant::create(element::f32, Shape{1}, {1.e-10});
        auto add_1 = make_shared<Add>(tile, eps_const);

        auto const_unsqueeze_3 = Constant::create(element::i64, Shape{4}, {1, 1, 64, 32});
        auto unsqueeze_3 = make_shared<Reshape>(reduce_sum_2, const_unsqueeze_3, false);
        auto mul_5 = make_shared<Multiply>(unsqueeze_1, unsqueeze_3);

        auto reduction_axes_4 = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_4 = make_shared<ReduceSum>(mul_5, reduction_axes_4);

        auto div_1 = make_shared<Divide>(reduce_sum_4, add_1);
        auto matmul_1 = make_shared<MatMul>(div_1, input_4, false, true);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(mul_1, ov::element::f16);
        disable_conversion(mul_2, ov::element::f16);
        disable_conversion(mul_3, ov::element::f16);
        disable_conversion(mul_4, ov::element::f16);
        disable_conversion(mul_5, ov::element::f16);
        disable_conversion(unsqueeze_1, ov::element::f16);
        disable_conversion(unsqueeze_2, ov::element::f16);
        disable_conversion(unsqueeze_3, ov::element::f16);
        disable_conversion(reduce_sum_1, ov::element::f16);
        disable_conversion(reduce_sum_2, ov::element::f16);
        disable_conversion(reduce_sum_3, ov::element::f16);
        disable_conversion(reduce_sum_4, ov::element::f16);
        disable_conversion(exp_1, ov::element::f16);
        disable_conversion(exp_2, ov::element::f16);
        disable_conversion(tile, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(add_1, ov::element::f16);
        disable_conversion(broadcast, ov::element::f16);
        disable_conversion(div_1, ov::element::f16);

        disable_conversion(factor_1, ov::element::f16);
        disable_conversion(factor_2, ov::element::f16);

        disable_conversion(broadcast_to_shape, ov::element::f16);
        disable_conversion(tile_shape, ov::element::f16);
        disable_conversion(const_unsqueeze_1, ov::element::f16);
        disable_conversion(const_unsqueeze_2, ov::element::f16);
        disable_conversion(const_unsqueeze_3, ov::element::f16);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2, input_3, input_4});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, DivisionByZeroMinimalPattern) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    const float eps_value = 1.0e-12f;
    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto divide = std::make_shared<Divide>(input_1, add);
        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto divide = std::make_shared<Divide>(input_1, add);
        disable_conversion(divide, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(add, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, DivisionByZeroEpsWithConvert) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    const float eps_value = 1.0e-5f;
    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f16, Shape{1}, {eps_value});
        auto convert_eps = std::make_shared<Convert>(eps_const, element::f32);

        auto add = std::make_shared<Add>(input_2, convert_eps);
        auto divide = std::make_shared<Divide>(input_1, add);
        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f16, Shape{1}, {eps_value});
        auto convert_eps = std::make_shared<Convert>(eps_const, element::f32);
        auto add = std::make_shared<Add>(input_2, convert_eps);
        auto divide = std::make_shared<Divide>(input_1, add);
        disable_conversion(divide, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(convert_eps, ov::element::f16);
        disable_conversion(add, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, PowWithNegativeExponent) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    const float eps_value = 1.0e-12f;
    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto pow_exp_const = Constant::create(element::f32, Shape{1}, {-1.77});
        auto pow = std::make_shared<Power>(add, pow_exp_const);
        auto mul = std::make_shared<Multiply>(input_1, pow);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto pow_exp_const = Constant::create(element::f32, Shape{1}, {-1.77});
        auto pow = std::make_shared<Power>(add, pow_exp_const);
        auto mul = std::make_shared<Multiply>(input_1, pow);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(add, ov::element::f16);
        disable_conversion(pow_exp_const, ov::element::f16);
        disable_conversion(pow, ov::element::f16);
        disable_conversion(mul, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{mul}, ParameterVector{input_1, input_2});
    }
    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, PowWithPositiveExponent) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    // graph should be left unchanged
    const float eps_value = 1.0e-12f;
    auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
    auto add = std::make_shared<Add>(input_2, eps_const);
    auto pow_exp_const = Constant::create(element::f32, Shape{1}, {1.77});
    auto pow = std::make_shared<Power>(add, pow_exp_const);
    auto mul = std::make_shared<Multiply>(input_1, pow);

    model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, DivisionByZeroMinimalPatternUnchanged) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    // if eps_value is greater than normalized_fp16_min then leave graph unchanged
    const float eps_value = 0.0001f;
    auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
    auto add = std::make_shared<Add>(input_2, eps_const);
    auto divide = std::make_shared<Divide>(input_1, add);

    model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, DivisionByZeroInL2NormWithSqrtAndWithMax) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    const float eps_value = 1.0e-12f;
    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{}, {eps_value});
        auto max = std::make_shared<Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(max);
        auto divide = std::make_shared<Divide>(input, sqrt);

        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{}, {eps_value});
        auto max = std::make_shared<Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(max);
        auto divide = std::make_shared<Divide>(input, sqrt);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(exp, ov::element::f16);
        disable_conversion(pow, ov::element::f16);
        disable_conversion(reduce_sum, ov::element::f16);
        disable_conversion(max, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(sqrt, ov::element::f16);
        disable_conversion(divide, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});
    }
    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, DivisionByZeroMaxAndEpsWithConvert) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    const float eps_value = 1.0e-5f;
    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f16, Shape{}, {eps_value});
        auto convert_eps = std::make_shared<Convert>(eps_const, element::f32);
        auto max = std::make_shared<Maximum>(reduce_sum, convert_eps);
        auto sqrt = std::make_shared<Sqrt>(max);
        auto divide = std::make_shared<Divide>(input, sqrt);

        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f16, Shape{}, {eps_value});
        auto convert_eps = std::make_shared<Convert>(eps_const, element::f32);
        auto max = std::make_shared<Maximum>(reduce_sum, convert_eps);
        auto sqrt = std::make_shared<Sqrt>(max);
        auto divide = std::make_shared<Divide>(input, sqrt);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(exp, ov::element::f16);
        disable_conversion(pow, ov::element::f16);
        disable_conversion(reduce_sum, ov::element::f16);
        disable_conversion(max, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(convert_eps, ov::element::f16);
        disable_conversion(sqrt, ov::element::f16);
        disable_conversion(divide, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});
    }
    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, DivisionByZeroInL2NormWithSqrtAndWithAdd) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    const float eps_value = 1.e-12f;
    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(add);
        auto divide = std::make_shared<Divide>(input, sqrt);

        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(add);
        auto divide = std::make_shared<Divide>(input, sqrt);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(exp, ov::element::f16);
        disable_conversion(pow, ov::element::f16);
        disable_conversion(sqrt, ov::element::f16);
        disable_conversion(reduce_sum, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(add, ov::element::f16);
        disable_conversion(divide, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});
    }
    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkReduceOpExpToKeepInMixedPrecision_with_reducesum) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
        disable_conversion(exp_1, ov::element::f16);
        disable_conversion(mul_1, ov::element::f16);
        disable_conversion(reduce_sum_1, ov::element::f16);
        disable_conversion(factor_const_decompressed, ov::element::f16);
        disable_conversion(factor_const, ov::element::f16);
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkReduceOpExpToKeepInMixedPrecision_with_reducemean) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_mean_1 = make_shared<ReduceMean>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_mean_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_mean_1 = make_shared<ReduceMean>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_mean_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
        disable_conversion(exp_1, ov::element::f16);
        disable_conversion(mul_1, ov::element::f16);
        disable_conversion(reduce_mean_1, ov::element::f16);
        disable_conversion(factor_const_decompressed, ov::element::f16);
        disable_conversion(factor_const, ov::element::f16);
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkReduceOpExpToKeepInMixedPrecision_reducesum_without_exp) {
    // ReduceSum without Exp is not a precision sensitive case
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
    auto reduce_sum_1 = make_shared<ReduceSum>(input_1, reduction_axes);

    auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
    auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
    auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
    auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

    model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkReduceOpExpToKeepInMixedPrecision_reducesum_exp_through_unsqueeze) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto unsqueeze_axes = Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<Unsqueeze>(exp_1, unsqueeze_axes);
        auto reduce_sum_1 = make_shared<ReduceSum>(unsqueeze_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto unsqueeze_axes = Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<Unsqueeze>(exp_1, unsqueeze_axes);
        auto reduce_sum_1 = make_shared<ReduceSum>(unsqueeze_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
        disable_conversion(exp_1, ov::element::f16);
        disable_conversion(mul_1, ov::element::f16);
        disable_conversion(reduce_sum_1, ov::element::f16);
        disable_conversion(factor_const_decompressed, ov::element::f16);
        disable_conversion(factor_const, ov::element::f16);
        disable_conversion(unsqueeze_1, ov::element::f16);
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

// check marking of Division with eps
TEST(TransformationTests, MarkDivWithEps) {
    const float eps_value = 1.e-12f;
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto divide = std::make_shared<Divide>(input_1, add);

        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto divide = std::make_shared<Divide>(input_1, add);
        disable_conversion(divide, ov::element::f16);
        disable_conversion(add, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});
    }
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);

    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkDivWithEpsToKeepInMixedPrecision_PowWithNegativeExponent) {
    const float eps_value = 1.e-12f;
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto pow_exp_const = Constant::create(element::f32, Shape{1}, {-1.77});
        auto pow = std::make_shared<Power>(add, pow_exp_const);
        auto mul = std::make_shared<Multiply>(input_1, pow);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{input_1, input_2});
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(input_2, eps_const);
        auto pow_exp_const = Constant::create(element::f32, Shape{1}, {-1.77});
        auto pow = std::make_shared<Power>(add, pow_exp_const);
        auto mul = std::make_shared<Multiply>(input_1, pow);
        disable_conversion(mul, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(add, ov::element::f16);
        disable_conversion(pow_exp_const, ov::element::f16);
        disable_conversion(pow, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{mul}, ParameterVector{input_1, input_2});
    }
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkDivWithEpsToKeepInMixedPrecision_PowWithPositiveExponent) {
    // graph should be left unchanged because of the positive z in pow
    const float eps_value = 1.e-12f;
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
    auto add = std::make_shared<Add>(input_2, eps_const);
    auto pow_exp_const = Constant::create(element::f32, Shape{1}, {1.77});
    auto pow = std::make_shared<Power>(add, pow_exp_const);
    auto mul = std::make_shared<Multiply>(input_1, pow);

    model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkDivWithEpsToKeepInMixedPrecision_MinimalPatternUnchanged) {
    // if eps_value is greater than normalized_fp16_min then leave graph unchanged
    const float eps_value = 0.0001f;
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    auto input_1 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto input_2 = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
    auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
    auto add = std::make_shared<Add>(input_2, eps_const);
    auto divide = std::make_shared<Divide>(input_1, add);

    model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkFloatingPointRange) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto begin = Constant::create(element::i64, Shape{}, {0});
        auto step = Constant::create(element::i64, Shape{}, {1});

        auto end = make_shared<Parameter>(element::i64, Shape{});

        auto range_1 = make_shared<op::v4::Range>(begin, end, step, element::f32);
        auto range_2 = make_shared<op::v4::Range>(begin, end, step, element::f32);

        auto convert_1 = make_shared<Convert>(range_1, element::i64);
        auto convert_2 = make_shared<Convert>(convert_1, element::f32);

        auto unsqueeze_const = Constant::create(element::i64, Shape{2}, {-1, 1});
        auto unsqueeze = make_shared<Unsqueeze>(range_2, unsqueeze_const);

        auto greater = make_shared<Greater>(convert_2, unsqueeze);
        auto convert = make_shared<Convert>(greater, element::f32);

        auto multiply_const = Constant::create(element::f32, Shape{}, {1.f});
        auto multiply = make_shared<Multiply>(convert, multiply_const);

        model = make_shared<Model>(OutputVector{convert}, ParameterVector{end});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto begin = Constant::create(element::i64, Shape{}, {0});
        auto step = Constant::create(element::i64, Shape{}, {1});

        auto end = make_shared<Parameter>(element::i64, Shape{});

        auto range_1 = make_shared<op::v4::Range>(begin, end, step, element::f32);
        auto range_2 = make_shared<op::v4::Range>(begin, end, step, element::f32);

        auto convert_1 = make_shared<Convert>(range_1, element::i64);
        auto convert_2 = make_shared<Convert>(convert_1, element::f32);

        auto unsqueeze_const = Constant::create(element::i64, Shape{2}, {-1, 1});
        auto unsqueeze = make_shared<Unsqueeze>(range_2, unsqueeze_const);

        auto greater = make_shared<Greater>(convert_2, unsqueeze);
        auto convert = make_shared<Convert>(greater, element::f32);

        auto multiply_const = Constant::create(element::f32, Shape{}, {1.f});
        auto multiply = make_shared<Multiply>(convert, multiply_const);

        // marking nodes to be kept in fp32 for mixed precision
        disable_conversion(begin, ov::element::f16);
        disable_conversion(end, ov::element::f16);
        disable_conversion(step, ov::element::f16);
        disable_conversion(range_1, ov::element::f16);
        disable_conversion(range_2, ov::element::f16);
        disable_conversion(convert_1, ov::element::f16);
        disable_conversion(convert_2, ov::element::f16);
        disable_conversion(unsqueeze, ov::element::f16);
        disable_conversion(greater, ov::element::f16);
        disable_conversion(convert, ov::element::f16);

        model_ref = make_shared<Model>(OutputVector{convert}, ParameterVector{end});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkDivWithEpsToKeepInMixedPrecision_InL2NormWithSqrtAndWithMax) {
    const float eps_value = 1.e-12f;
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{}, {eps_value});
        auto max = std::make_shared<Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(max);
        auto divide = std::make_shared<Divide>(input, sqrt);

        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{}, {eps_value});
        auto max = std::make_shared<Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(max);
        auto divide = std::make_shared<Divide>(input, sqrt);
        disable_conversion(divide, ov::element::f16);

        disable_conversion(exp, ov::element::f16);
        disable_conversion(pow, ov::element::f16);
        disable_conversion(reduce_sum, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(max, ov::element::f16);
        disable_conversion(sqrt, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});
    }
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkDivWithEpsToKeepInMixedPrecision_InL2NormWithSqrtAndWithAdd) {
    const float eps_value = 1.e-12f;
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(add);
        auto divide = std::make_shared<Divide>(input, sqrt);

        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto input = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<Power>(input, exp);
        auto axes_const = Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<ReduceSum>(pow, axes_const);
        auto eps_const = Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<Add>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<Sqrt>(add);
        auto divide = std::make_shared<Divide>(input, sqrt);
        disable_conversion(divide, ov::element::f16);

        disable_conversion(exp, ov::element::f16);
        disable_conversion(pow, ov::element::f16);
        disable_conversion(reduce_sum, ov::element::f16);
        disable_conversion(eps_const, ov::element::f16);
        disable_conversion(add, ov::element::f16);
        disable_conversion(sqrt, ov::element::f16);

        model_ref = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input});
    }
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkDivWithEpsToKeepInMixedPrecision_disable_for_quantized_nodes_1) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    // despite there are sensitive Exp->ReduceSum nodes, but because of the FQ they will
    // be inferred in int8 therefore no need to mark them: model and model_ref should match
    auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto exp_1 = make_shared<opset10::Exp>(input_1);

    auto in_low = op::v0::Constant::create(element::f32, Shape{}, {0.f});
    auto in_high = op::v0::Constant::create(element::f32, Shape{}, {5.f});
    auto out_low = op::v0::Constant::create(element::f32, Shape{}, {2.f});
    auto out_high = op::v0::Constant::create(element::f32, Shape{}, {4.f});
    auto fq_1 = make_shared<opset10::FakeQuantize>(exp_1, in_low, in_high, out_low, out_high, 256);

    auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
    auto reduce_sum_1 = make_shared<opset10::ReduceSum>(fq_1, reduction_axes);

    auto fq_2 = make_shared<opset10::FakeQuantize>(reduce_sum_1, in_low, in_high, out_low, out_high, 256);
    auto matmul_1 = make_shared<opset10::MatMul>(fq_2, input_2);

    model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, MarkDivWithEpsToKeepInMixedPrecision_disable_for_quantized_nodes_2) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    // despite there are sensitive Exp->ReduceSum nodes, but because of the FQ they will
    // be inferred in int8 therefore no need to mark them: model and model_ref should match
    auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
    auto exp_1 = make_shared<opset10::Exp>(input_1);

    auto in_low = op::v0::Constant::create(element::f32, Shape{}, {0.f});
    auto in_high = op::v0::Constant::create(element::f32, Shape{}, {5.f});
    auto out_low = op::v0::Constant::create(element::f32, Shape{}, {2.f});
    auto out_high = op::v0::Constant::create(element::f32, Shape{}, {4.f});
    auto fq_1 = make_shared<opset10::FakeQuantize>(exp_1, in_low, in_high, out_low, out_high, 256);

    auto unsqueeze_axes = opset10::Constant::create(element::i64, Shape{1}, {1});
    auto unsqueeze_1 = make_shared<opset10::Unsqueeze>(fq_1, unsqueeze_axes);

    auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
    auto reduce_sum_1 = make_shared<opset10::ReduceSum>(unsqueeze_1, reduction_axes);

    auto fq_2 = make_shared<opset10::FakeQuantize>(reduce_sum_1, in_low, in_high, out_low, out_high, 256);
    auto matmul_1 = make_shared<opset10::MatMul>(fq_2, input_2);

    model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::RUNTIME_KEYS)
                        .enable(FunctionsComparator::CONST_VALUES);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = fc(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = fc(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST_F(TransformationTestsF, MarkRandomUniformAsPrecisionSensitive) {
    auto param = std::make_shared<v0::Parameter>(ov::element::i32, ov::PartialShape{2});
    auto random_uniform = std::make_shared<ov::op::v8::RandomUniform>(param,
                                                                      v0::Constant::create(element::f32, {}, {0}),
                                                                      v0::Constant::create(element::f32, {}, {1}),
                                                                      element::f32);
    auto less = std::make_shared<ov::op::v1::Less>(random_uniform, v0::Constant::create(element::f32, {1, 1}, {0.5}));
    auto res = std::make_shared<v0::Result>(less);

    model = std::make_shared<ov::Model>(OutputVector{res}, ParameterVector{param});

    precisions_map fp_convert_precision_map = {{ov::element::f32, ov::element::f16}};

    type_to_fuse_map empty_fuse_map;

    model_ref = model->clone();
    manager.register_pass<ov::pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<ov::pass::AlignMixedFP32FP16Types>();
    manager.register_pass<ov::pass::ConvertPrecision>(fp_convert_precision_map, empty_fuse_map, true, false, true);
}

TEST(TransformationTests, keep_precission_sensitive_integer_to_float_subgraph) {
    // DeBERTa-like relative position bucket computation:
    // integer positions -> f32 -> elementwise math -> integer buckets.
    // Rounding the f32 chain to f16 can change the result of Ceiling and silently
    // produce a wrong bucket index, so the whole chain must stay in f32.
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    {
        auto relative_position = make_shared<Parameter>(element::i64, Shape{2, 4});
        auto relative_position_f = make_shared<Convert>(relative_position, element::f32);
        auto abs = make_shared<Abs>(relative_position_f);
        auto zero = Constant::create(element::f32, Shape{}, {0});
        auto greater = make_shared<Greater>(abs, zero);
        auto less = make_shared<Less>(abs, zero);
        auto condition = make_shared<LogicalAnd>(greater, less);
        auto select_1 = make_shared<Select>(condition, abs, zero);
        auto two = Constant::create(element::f32, Shape{}, {2});
        auto divide_1 = make_shared<Divide>(select_1, two);
        auto log = make_shared<Log>(divide_1);
        auto divide_2 = make_shared<Divide>(log, two);
        auto multiply_1 = make_shared<Multiply>(divide_2, two);
        auto ceiling = make_shared<Ceiling>(multiply_1);
        auto add = make_shared<Add>(ceiling, zero);
        auto multiply_2 = make_shared<Multiply>(add, two);
        auto select_2 = make_shared<Select>(condition, multiply_2, zero);
        auto bucket = make_shared<Convert>(select_2, element::i64);

        model = make_shared<Model>(OutputVector{bucket}, ParameterVector{relative_position});

        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.run_passes(model);
    }

    {
        auto relative_position = make_shared<Parameter>(element::i64, Shape{2, 4});
        auto relative_position_f = make_shared<Convert>(relative_position, element::f32);
        auto abs = make_shared<Abs>(relative_position_f);
        auto zero = Constant::create(element::f32, Shape{}, {0});
        auto greater = make_shared<Greater>(abs, zero);
        auto less = make_shared<Less>(abs, zero);
        auto condition = make_shared<LogicalAnd>(greater, less);
        auto select_1 = make_shared<Select>(condition, abs, zero);
        auto two = Constant::create(element::f32, Shape{}, {2});
        auto divide_1 = make_shared<Divide>(select_1, two);
        auto log = make_shared<Log>(divide_1);
        auto divide_2 = make_shared<Divide>(log, two);
        auto multiply_1 = make_shared<Multiply>(divide_2, two);
        auto ceiling = make_shared<Ceiling>(multiply_1);
        auto add = make_shared<Add>(ceiling, zero);
        auto multiply_2 = make_shared<Multiply>(add, two);
        auto select_2 = make_shared<Select>(condition, multiply_2, zero);
        auto bucket = make_shared<Convert>(select_2, element::i64);

        disable_fp16_conversion({relative_position,
                                 relative_position_f,
                                 abs,
                                 zero,
                                 greater,
                                 less,
                                 condition,
                                 select_1,
                                 divide_1,
                                 log,
                                 divide_2,
                                 multiply_1,
                                 ceiling,
                                 add,
                                 multiply_2,
                                 select_2,
                                 two});
        mark_as_precision_sensitive(bucket->input(0));

        model_ref = make_shared<Model>(OutputVector{bucket}, ParameterVector{relative_position});
    }

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    // need to compare twice to ensure that no extra nodes are marked
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_keep_precission_sensitive_integer_to_float_subgraph) {
    // The marking must also survive the real f16 compression pass: the whole
    // integer -> float -> integer chain stays in f32.
    auto relative_position = make_shared<Parameter>(element::i64, Shape{2, 4});
    auto relative_position_f = make_shared<Convert>(relative_position, element::f32);
    auto abs = make_shared<Abs>(relative_position_f);
    auto ceiling = make_shared<Ceiling>(abs);
    auto bucket = make_shared<Convert>(ceiling, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{relative_position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    EXPECT_EQ(relative_position_f->get_output_element_type(0), element::f32);
    EXPECT_EQ(abs->get_output_element_type(0), element::f32);
    EXPECT_EQ(ceiling->get_output_element_type(0), element::f32);
    EXPECT_EQ(bucket->get_input_element_type(0), element::f32);
    EXPECT_EQ(bucket->get_output_element_type(0), element::i64);
}

TEST(TransformationTests, do_not_mark_integer_to_float_subgraph_with_matmul) {
    // MatMul is a natural boundary of the elementwise index math, so the subgraph must not be marked.
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    auto relative_position = make_shared<Parameter>(element::i64, Shape{2, 4});
    auto relative_position_f = make_shared<Convert>(relative_position, element::f32);
    auto weights = make_shared<Parameter>(element::f32, Shape{4, 4});
    auto matmul = make_shared<MatMul>(relative_position_f, weights);
    auto bucket = make_shared<Convert>(matmul, element::i64);

    model = make_shared<Model>(OutputVector{bucket}, ParameterVector{relative_position, weights});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_FALSE(is_precision_sensitive(bucket->input(0)))
        << "a MatMul boundary must not make the integer result precision sensitive";
    EXPECT_FALSE(is_conversion_disabled(relative_position_f, element::f16));

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, do_not_mark_integer_to_float_subgraph_without_integer_result) {
    // The same integer-to-float conversion is not precision sensitive when its result stays floating point.
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    auto relative_position = make_shared<Parameter>(element::i64, Shape{2, 4});
    auto relative_position_f = make_shared<Convert>(relative_position, element::f32);
    auto abs = make_shared<Abs>(relative_position_f);
    auto sqrt = make_shared<Sqrt>(abs);

    model = make_shared<Model>(OutputVector{sqrt}, ParameterVector{relative_position});
    model_ref = model->clone();

    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_FALSE(is_conversion_disabled(relative_position_f, element::f16))
        << "a purely floating point result must stay compressible";

    const FunctionsComparator func_comparator =
        FunctionsComparator::with_default().enable(FunctionsComparator::RUNTIME_KEYS);
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
    result = func_comparator(model, model_ref);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_preserves_integer_bucket_value) {
    // Numerical counterpart of ConvertPrecision_keep_precission_sensitive_integer_to_float_subgraph.
    // 48 * 1.0000625 is 48.003 in f32, so Ceiling must return 49. Near 48 the f16 spacing is
    // 0.03125, so a compressed chain rounds the value to 48.0 and Ceiling returns 48 instead.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto scale = Constant::create(element::f32, Shape{}, {1.0000625f});
    auto scaled = make_shared<Multiply>(position_f, scale);
    auto ceiling = make_shared<Ceiling>(scaled);
    auto bucket = make_shared<Convert>(ceiling, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    std::vector<int64_t> position_data{48};
    TensorVector inputs{Tensor(element::i64, Shape{1}, position_data.data())};
    TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    EXPECT_EQ(outputs[0].data<int64_t>()[0], 49)
        << "f16 compression must not change the integer bucket produced by Ceiling";
}

TEST(TransformationTests, ConvertPrecision_preserves_deberta_log_bucket_chain) {
    // End-to-end reproduction of make_log_bucket_position from issue #40075. The real chain has
    // two integer-to-float conversions feeding the same Log/Ceiling tail plus a Select branch;
    // f16 rounding of the Ceiling input moves several distances one bucket closer to zero.
    constexpr int64_t buckets = 256;
    constexpr int64_t max_position = 512;
    constexpr int64_t mid_i = buckets / 2;
    constexpr float mid = static_cast<float>(mid_i);
    std::vector<int64_t> position_data{129, 198, 216, 260, 290, 313, 349, 511};

    auto position = make_shared<Parameter>(element::i64, Shape{position_data.size()});
    auto mid_const = Constant::create(element::i64, Shape{}, {buckets / 2});
    auto minus_mid_const = Constant::create(element::i64, Shape{}, {-buckets / 2});
    auto near = make_shared<LogicalAnd>(make_shared<Less>(position, mid_const),
                                        make_shared<Greater>(position, minus_mid_const));
    auto abs_pos = make_shared<Select>(near,
                                       Constant::create(element::i64, Shape{}, {buckets / 2 - 1}),
                                       make_shared<Abs>(position));

    auto divisor = Constant::create(element::f32, Shape{}, {mid});
    auto log_pos = make_shared<Log>(make_shared<Divide>(make_shared<Convert>(abs_pos, element::f32), divisor));
    auto log_base = static_cast<float>(std::log(static_cast<float>(max_position - 1) / mid));
    auto normalized = make_shared<Divide>(log_pos, Constant::create(element::f32, Shape{}, {log_base}));
    auto scaled = make_shared<Multiply>(normalized, Constant::create(element::f32, Shape{}, {mid - 1.0f}));
    auto ceiling = make_shared<Ceiling>(scaled);
    auto signed_bucket =
        make_shared<Multiply>(make_shared<Add>(ceiling, Constant::create(element::f32, Shape{}, {mid})),
                              make_shared<Convert>(make_shared<Sign>(position), element::f32));

    auto direct = make_shared<Convert>(position, element::f32);
    auto direct_branch = make_shared<LessEqual>(abs_pos, mid_const);
    auto selected = make_shared<Select>(direct_branch, direct, signed_bucket);
    auto bucket = make_shared<Convert>(selected, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    TensorVector inputs{Tensor(element::i64, Shape{position_data.size()}, position_data.data())};
    TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    for (size_t i = 0; i < position_data.size(); ++i) {
        const auto p = position_data[i];
        const auto a = (p < mid_i && p > -mid_i) ? (mid_i - 1) : (p > 0 ? p : -p);
        const auto expected = a <= mid_i ? p
                                         : static_cast<int64_t>((std::ceil(std::log(static_cast<float>(a) / mid) /
                                                                           log_base * static_cast<float>(mid_i - 1)) +
                                                                 mid) *
                                                                (p > 0 ? 1 : -1));
        EXPECT_EQ(outputs[0].data<int64_t>()[i], expected) << "distance " << p;
    }
}

TEST(TransformationTests, ConvertPrecision_keeps_integer_rounding_ops_in_fp32) {
    // Ceiling, Floor and Round are all precision sensitive when they feed an integer conversion:
    // rounding the input to f16 first can move a value across the integer boundary, so every one
    // of them must keep the whole chain in f32. Each case picks an offset that f16 rounds across
    // the integer boundary, so the structural and the numerical check fail together without the
    // pass.
    struct RoundingCase {
        std::function<std::shared_ptr<Node>(const std::shared_ptr<Node>&)> make_rounding;
        float offset;
        int64_t expected;
    };
    const std::vector<RoundingCase> cases{{[](const std::shared_ptr<Node>& input) {
                                               return std::make_shared<Ceiling>(input);
                                           },
                                           0.003f,
                                           49},
                                          {[](const std::shared_ptr<Node>& input) {
                                               return std::make_shared<Floor>(input);
                                           },
                                           0.99999f,
                                           48},
                                          {[](const std::shared_ptr<Node>& input) {
                                               return std::make_shared<Round>(input,
                                                                              op::v5::Round::RoundMode::HALF_TO_EVEN);
                                           },
                                           0.50001f,
                                           49}};

    for (const auto& test_case : cases) {
        auto position = make_shared<Parameter>(element::i64, Shape{1});
        auto position_f = make_shared<Convert>(position, element::f32);
        auto offset = Constant::create(element::f32, Shape{}, {test_case.offset});
        auto shifted = make_shared<Add>(position_f, offset);
        auto rounded = test_case.make_rounding(shifted);
        auto bucket = make_shared<Convert>(rounded, element::i64);
        auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position});

        pass::Manager manager;
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      type_to_fuse_map{},
                                                      true);
        manager.run_passes(model);

        EXPECT_EQ(position_f->get_output_element_type(0), element::f32) << rounded->get_type_name();
        EXPECT_EQ(shifted->get_output_element_type(0), element::f32) << rounded->get_type_name();
        EXPECT_EQ(rounded->get_output_element_type(0), element::f32) << rounded->get_type_name();
        EXPECT_EQ(bucket->get_input_element_type(0), element::f32) << rounded->get_type_name();
        EXPECT_EQ(bucket->get_output_element_type(0), element::i64) << rounded->get_type_name();

        std::vector<int64_t> position_data{48};
        TensorVector inputs{Tensor(element::i64, Shape{1}, position_data.data())};
        TensorVector outputs(model->get_output_size());
        ASSERT_TRUE(model->evaluate(outputs, inputs));
        EXPECT_EQ(outputs[0].data<int64_t>()[0], test_case.expected) << rounded->get_type_name();
    }
}

TEST(TransformationTests, ConvertPrecision_preserves_truncating_conversion_without_rounding_op) {
    // Ceiling, Floor and Round are not the only way a rounding error becomes a discrete
    // difference: Convert(f32 -> i64) truncates, so a value that f32 places just below an
    // integer and f16 rounds up to it also changes the result. 47 * 0.9999998 is 46.99999 in
    // f32 and truncates to 46; in f16 the factor rounds to 1.0 and the result is 47.
    auto position = make_shared<Parameter>(element::i64, Shape{2});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto scale = Constant::create(element::f32, Shape{}, {0.9999998f});
    auto scaled = make_shared<Multiply>(position_f, scale);
    auto bucket = make_shared<Convert>(scaled, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    EXPECT_EQ(position_f->get_output_element_type(0), element::f32);
    EXPECT_EQ(scaled->get_output_element_type(0), element::f32);
    EXPECT_EQ(bucket->get_input_element_type(0), element::f32);

    std::vector<int64_t> position_data{47, -47};
    TensorVector inputs{Tensor(element::i64, Shape{2}, position_data.data())};
    TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));
    EXPECT_EQ(outputs[0].data<int64_t>()[0], 46);
    EXPECT_EQ(outputs[0].data<int64_t>()[1], -46);
}

TEST(TransformationTests, ConvertPrecision_keeps_unrelated_float_subgraph_in_fp16) {
    // The integer bucket chain must stay in f32, but an independent floating point branch that
    // never converts back to an integer must still be compressed.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto scale = Constant::create(element::f32, Shape{}, {1.0000625f});
    auto scaled = make_shared<Multiply>(position_f, scale);
    auto ceiling = make_shared<Ceiling>(scaled);
    auto bucket = make_shared<Convert>(ceiling, element::i64);

    auto data = make_shared<Parameter>(element::f32, Shape{1});
    auto factor = Constant::create(element::f32, Shape{}, {2.0f});
    auto unrelated = make_shared<Multiply>(data, factor);

    auto model = make_shared<Model>(OutputVector{bucket, unrelated}, ParameterVector{position, data});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    EXPECT_EQ(position_f->get_output_element_type(0), element::f32);
    EXPECT_EQ(scaled->get_output_element_type(0), element::f32);
    EXPECT_EQ(ceiling->get_output_element_type(0), element::f32);

    EXPECT_EQ(data->get_output_element_type(0), element::f16) << "unrelated parameter not compressed";
    EXPECT_EQ(unrelated->get_output_element_type(0), element::f16) << "unrelated branch not compressed";
}

TEST(TransformationTests, ConvertPrecision_keeps_forward_side_branch_in_fp16) {
    // Marking the source Convert would propagate down to every consumer, including a floating
    // point side branch that never reaches the integer conversion. Only the backward chain to the
    // terminal conversion is precision sensitive, so the side branch must still be compressed.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto scale = Constant::create(element::f32, Shape{}, {1.0000625f});
    auto scaled = make_shared<Multiply>(position_f, scale);
    auto ceiling = make_shared<Ceiling>(scaled);
    auto bucket = make_shared<Convert>(ceiling, element::i64);

    auto factor = Constant::create(element::f32, Shape{}, {2.0f});
    auto side_branch = make_shared<Multiply>(scaled, factor);

    auto model = make_shared<Model>(OutputVector{bucket, side_branch}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    EXPECT_EQ(position_f->get_output_element_type(0), element::f32);
    EXPECT_EQ(scaled->get_output_element_type(0), element::f32);
    EXPECT_EQ(ceiling->get_output_element_type(0), element::f32);
    EXPECT_EQ(side_branch->get_output_element_type(0), element::f16)
        << "a forward side branch of the protected chain must still be compressed";
}

TEST(TransformationTests, ConvertPrecision_keeps_other_input_of_protected_binary_op_in_fp32) {
    // A floating point operand that is otherwise unrelated is still part of the value being
    // rounded before a float-to-integer conversion. The backward walk must follow both inputs
    // of the binary operation, so that operand must stay in f32 as well.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto scale = Constant::create(element::f32, Shape{}, {1.0000625f});
    auto scaled = make_shared<Multiply>(position_f, scale);

    auto offset = make_shared<Parameter>(element::f32, Shape{1});
    auto shifted = make_shared<Add>(scaled, offset);
    auto ceiling = make_shared<Ceiling>(shifted);
    auto bucket = make_shared<Convert>(ceiling, element::i64);

    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position, offset});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    EXPECT_EQ(position_f->get_output_element_type(0), element::f32);
    EXPECT_EQ(scaled->get_output_element_type(0), element::f32);
    EXPECT_EQ(shifted->get_output_element_type(0), element::f32);
    EXPECT_EQ(ceiling->get_output_element_type(0), element::f32);
    EXPECT_EQ(offset->get_output_element_type(0), element::f32)
        << "the other input of a protected binary op must not be rounded to f16";
}

TEST(TransformationTests, ConvertPrecision_compresses_integer_to_float_without_integer_terminal) {
    // An integer-to-float conversion whose result stays floating point is not an index
    // computation, so it must still be compressed to f16.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto abs = make_shared<Abs>(position_f);
    auto sqrt = make_shared<Sqrt>(abs);
    auto model = make_shared<Model>(OutputVector{sqrt}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    EXPECT_EQ(position_f->get_output_element_type(0), element::f16);
    EXPECT_EQ(abs->get_output_element_type(0), element::f16);
    EXPECT_EQ(sqrt->get_output_element_type(0), element::f16);
}

TEST(TransformationTests, ConvertPrecision_preserves_integer_bucket_selected_by_comparison) {
    // The int-to-float Convert here feeds only a boolean comparison. f16 rounds the
    // threshold 47.999 to 48.0, flipping Greater(48, threshold) from true to false and
    // selecting the wrong bucket. The boolean output must not terminate the subgraph walk.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto threshold = Constant::create(element::f32, Shape{}, {47.999f});
    auto cond = make_shared<Greater>(position_f, threshold);
    auto true_bucket = Constant::create(element::f32, Shape{}, {100.0f});
    auto false_bucket = Constant::create(element::f32, Shape{}, {200.0f});
    auto selected = make_shared<Select>(cond, true_bucket, false_bucket);
    auto bucket = make_shared<Convert>(selected, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    std::vector<int64_t> position_data{48};
    TensorVector inputs{Tensor(element::i64, Shape{1}, position_data.data())};
    TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    EXPECT_EQ(outputs[0].data<int64_t>()[0], 100)
        << "f16 compression must not flip a comparison that selects an integer bucket";
}

TEST(TransformationTests, ConvertPrecision_preserves_bucket_selected_by_boolean_chain) {
    // The sensitive value reaches Select only through the boolean condition:
    // Greater -> LogicalAnd -> Select(const, const). f16 rounds 47.999 to 48.0, so
    // Greater(48, 47.999) flips from true to false and the wrong constant is selected.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto lower = Constant::create(element::f32, Shape{}, {47.999f});
    auto upper = Constant::create(element::f32, Shape{}, {48.5f});
    auto above_lower = make_shared<Greater>(position_f, lower);
    auto below_upper = make_shared<Less>(position_f, upper);
    auto both = make_shared<LogicalAnd>(above_lower, below_upper);
    auto true_bucket = Constant::create(element::f32, Shape{}, {100.0f});
    auto false_bucket = Constant::create(element::f32, Shape{}, {200.0f});
    auto selected = make_shared<Select>(both, true_bucket, false_bucket);
    auto bucket = make_shared<Convert>(selected, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    std::vector<int64_t> position_data{48};
    TensorVector inputs{Tensor(element::i64, Shape{1}, position_data.data())};
    TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    EXPECT_EQ(outputs[0].data<int64_t>()[0], 100)
        << "f16 compression must not flip a boolean chain that selects an integer bucket";
}

TEST(TransformationTests, ConvertPrecision_preserves_boolean_terminal_conversion) {
    // The float chain ends in Convert(boolean -> i64) rather than Convert(f32 -> i64).
    // The comparison result still has to be computed from f32 values.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto threshold = Constant::create(element::f32, Shape{}, {47.999f});
    auto cond = make_shared<Greater>(position_f, threshold);
    auto bucket = make_shared<Convert>(cond, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true);
    manager.run_passes(model);

    std::vector<int64_t> position_data{48};
    TensorVector inputs{Tensor(element::i64, Shape{1}, position_data.data())};
    TensorVector outputs(model->get_output_size());
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    EXPECT_EQ(outputs[0].data<int64_t>()[0], 1) << "f16 compression must not flip a comparison converted to an integer";
}

TEST(TransformationTests, MarkIntegerToFloatSubgraph_marks_shared_terminal_chain) {
    // Two int-to-float Converts feed the same bucket tail. Both must be found; the memoized walk
    // must not stop after the first source Convert.
    auto position1 = make_shared<Parameter>(element::i64, Shape{1});
    auto position2 = make_shared<Parameter>(element::i64, Shape{1});
    auto position1_f = make_shared<Convert>(position1, element::f32);
    auto position2_f = make_shared<Convert>(position2, element::f32);
    auto sum = make_shared<Add>(position1_f, position2_f);
    auto ceiling = make_shared<Ceiling>(sum);
    auto bucket = make_shared<Convert>(ceiling, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position1, position2});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_TRUE(is_precision_sensitive(bucket->input(0)));
    EXPECT_TRUE(is_conversion_disabled(position1_f, element::f16));
    EXPECT_TRUE(is_conversion_disabled(position2_f, element::f16));
    EXPECT_TRUE(is_conversion_disabled(sum, element::f16));
}

TEST(TransformationTests, MarkIntegerToFloatSubgraph_reuses_cached_shared_tail_for_different_sources) {
    // Two int-to-float sources reach the same downstream tail through different intermediate ops.
    // The tail (Multiply -> Ceiling -> Convert) must be reused from cache, and both source chains
    // must still be marked as precision sensitive.
    auto position1 = make_shared<Parameter>(element::i64, Shape{1});
    auto position2 = make_shared<Parameter>(element::i64, Shape{1});
    auto position1_f = make_shared<Convert>(position1, element::f32);
    auto position2_f = make_shared<Convert>(position2, element::f32);

    auto offset1 = Constant::create(element::f32, Shape{}, {1.0f});
    auto offset2 = Constant::create(element::f32, Shape{}, {2.0f});
    auto branch1 = make_shared<Add>(position1_f, offset1);
    auto branch2 = make_shared<Add>(position2_f, offset2);

    auto shared = make_shared<Multiply>(branch1, branch2);
    auto ceiling = make_shared<Ceiling>(shared);
    auto bucket = make_shared<Convert>(ceiling, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket}, ParameterVector{position1, position2});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_TRUE(is_precision_sensitive(bucket->input(0)));
    EXPECT_TRUE(is_conversion_disabled(position1_f, element::f16));
    EXPECT_TRUE(is_conversion_disabled(position2_f, element::f16));
    EXPECT_TRUE(is_conversion_disabled(branch1, element::f16));
    EXPECT_TRUE(is_conversion_disabled(branch2, element::f16));
    EXPECT_TRUE(is_conversion_disabled(shared, element::f16));
    EXPECT_TRUE(is_conversion_disabled(ceiling, element::f16));
}

TEST(TransformationTests, MarkIntegerToFloatSubgraph_follows_all_split_outputs) {
    // Split has several outputs; the walk must continue from every one of them.
    auto position = make_shared<Parameter>(element::i64, Shape{2, 4});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto axis = Constant::create(element::i64, Shape{}, {1});
    auto split = make_shared<Split>(position_f, axis, 2);
    auto ceiling1 = make_shared<Ceiling>(split->output(0));
    auto bucket1 = make_shared<Convert>(ceiling1, element::i64);
    auto ceiling2 = make_shared<Ceiling>(split->output(1));
    auto bucket2 = make_shared<Convert>(ceiling2, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket1, bucket2}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_TRUE(is_precision_sensitive(bucket1->input(0))) << "first Split output not followed";
    EXPECT_TRUE(is_precision_sensitive(bucket2->input(0))) << "second Split output not followed";
}

TEST(TransformationTests, MarkIntegerToFloatSubgraph_marks_every_terminal_convert) {
    // One int-to-float Convert can feed more than one float-to-int Convert through different
    // branches. Every terminal conversion needs its input marked, not just the first one found.
    auto position = make_shared<Parameter>(element::i64, Shape{1});
    auto position_f = make_shared<Convert>(position, element::f32);
    auto scale = Constant::create(element::f32, Shape{}, {1.0000625f});
    auto scaled = make_shared<Multiply>(position_f, scale);
    auto ceiling1 = make_shared<Ceiling>(scaled);
    auto bucket1 = make_shared<Convert>(ceiling1, element::i64);
    auto offset = Constant::create(element::f32, Shape{}, {0.5f});
    auto shifted = make_shared<Add>(scaled, offset);
    auto ceiling2 = make_shared<Ceiling>(shifted);
    auto bucket2 = make_shared<Convert>(ceiling2, element::i64);
    auto model = make_shared<Model>(OutputVector{bucket1, bucket2}, ParameterVector{position});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_TRUE(is_precision_sensitive(bucket1->input(0))) << "first terminal convert not marked";
    EXPECT_TRUE(is_precision_sensitive(bucket2->input(0))) << "second terminal convert not marked";
}

TEST(TransformationTests, MarkIntegerToFloatSubgraph_allows_f16_on_outgoing_convert_to_unrelated_consumer) {
    // The DeBERTa log-bucket chain must remain in f32, but a Convert inserted by
    // AlignMixedFP32FP16Types on the outgoing edge from Log to an unrelated Add must still be
    // allowed to compress to f16.
    auto relative_position = make_shared<Parameter>(element::i64, Shape{4});
    auto absolute_position = make_shared<Parameter>(element::i64, Shape{4});
    auto unrelated_input = make_shared<Parameter>(element::f32, Shape{4});

    auto absolute_position_f = make_shared<Convert>(absolute_position, element::f32);
    auto log_divisor = Constant::create(element::f32, Shape{1}, {128.0f});
    auto log_input = make_shared<Divide>(absolute_position_f, log_divisor);
    auto log = make_shared<Log>(log_input);
    auto bucket_divisor = Constant::create(element::f32, Shape{1}, {1.38629436f});
    auto normalized_log = make_shared<Divide>(log, bucket_divisor);
    auto bucket_scale = Constant::create(element::f32, Shape{1}, {127.0f});
    auto scaled_log = make_shared<Multiply>(normalized_log, bucket_scale);
    auto ceiling = make_shared<Ceiling>(scaled_log);
    auto bucket_offset = Constant::create(element::f32, Shape{1}, {128.0f});
    auto offset_bucket = make_shared<Add>(ceiling, bucket_offset);

    auto sign_i = make_shared<Sign>(relative_position);
    auto sign_f = make_shared<Convert>(sign_i, element::f32);
    auto signed_bucket = make_shared<Multiply>(offset_bucket, sign_f);
    auto direct_bucket = make_shared<Convert>(relative_position, element::f32);
    auto near_position_limit = Constant::create(element::i64, Shape{1}, {128});
    auto use_direct_bucket = make_shared<LessEqual>(absolute_position, near_position_limit);
    auto selected_bucket = make_shared<Select>(use_direct_bucket, direct_bucket, signed_bucket);
    auto bucket = make_shared<Convert>(selected_bucket, element::i64);
    auto unrelated_consumer = make_shared<Add>(log, unrelated_input);
    auto unrelated_branch = make_shared<Multiply>(absolute_position_f, unrelated_input);

    auto model = make_shared<Model>(OutputVector{bucket, unrelated_consumer, unrelated_branch},
                                    ParameterVector{relative_position, absolute_position, unrelated_input});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.run_passes(model);

    EXPECT_TRUE(is_conversion_disabled(log, element::f16));
    EXPECT_TRUE(is_conversion_disabled(ceiling, element::f16));
    EXPECT_TRUE(is_conversion_disabled(normalized_log, element::f16));
    EXPECT_TRUE(is_conversion_disabled(selected_bucket, element::f16));
    EXPECT_TRUE(is_precision_sensitive(bucket->input(0)));

    bool found_outgoing_log_conversion = false;
    for (const auto& input : unrelated_consumer->inputs()) {
        const auto convert = as_type_ptr<v0::Convert>(input.get_source_output().get_node_shared_ptr());
        if (convert && convert->input_value(0).get_node_shared_ptr() == log) {
            found_outgoing_log_conversion = true;
            EXPECT_FALSE(is_conversion_disabled(convert, element::f16));
        }
    }
    ASSERT_TRUE(found_outgoing_log_conversion) << "no outgoing Convert from Log to unrelated Add";

    EXPECT_FALSE(is_conversion_disabled(unrelated_branch, element::f16));
    EXPECT_FALSE(is_conversion_disabled(unrelated_input, element::f16));
}

namespace {

class MarkAndAlignTests : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();
    }

    // Exp -> ReduceMean is a precision-sensitive path
    static std::shared_ptr<Model> getModel(bool is_marked) {
        auto param = make_shared<Parameter>(element::f32, Shape{1, 1, 4});
        auto exp = make_shared<Exp>(param);
        auto mean = make_shared<ReduceMean>(exp, Constant::create(element::i64, Shape{1}, {2}), true);
        return wrapIntoTensorIterator(param, make_shared<Result>(mean), is_marked);
    }

    static std::shared_ptr<Model> getModelRef(bool is_marked) {
        auto param = make_shared<Parameter>(element::f32, Shape{1, 1, 4});
        auto decompressed_to_f32 = make_shared<Convert>(param, element::f32);
        disable_conversion(decompressed_to_f32, element::f16);
        pass::disable_constant_folding(decompressed_to_f32);
        auto exp = make_shared<Exp>(decompressed_to_f32);
        disable_conversion(exp, element::f16);
        auto mean = make_shared<ReduceMean>(exp, Constant::create(element::i64, Shape{1}, {2}), true);
        disable_conversion(mean, element::f16);
        auto compressed_to_f16 = make_shared<Convert>(mean, element::f32);
        pass::disable_constant_folding(compressed_to_f16);
        return wrapIntoTensorIterator(param, make_shared<Result>(compressed_to_f16), is_marked);
    }

private:
    // TensorIterator, because FunctionsComparator compares the bodies of SubGraphOp only
    static std::shared_ptr<Model> wrapIntoTensorIterator(const std::shared_ptr<Parameter>& body_param,
                                                         const std::shared_ptr<Result>& body_result,
                                                         bool is_marked) {
        auto input = make_shared<Parameter>(element::f32, Shape{2, 1, 4});
        auto tensor_iterator = make_shared<TensorIterator>();
        tensor_iterator->set_body(make_shared<Model>(OutputVector{body_result}, ParameterVector{body_param}));
        tensor_iterator->set_sliced_input(body_param, input, 0, 1, 1, -1, 0);
        auto output = tensor_iterator->get_concatenated_slices(body_result, 0, 1, 1, -1, 0);
        if (is_marked) {
            // ConvertPrecision still enters the body of such a node, when another conversion pair is left for it
            disable_conversion(tensor_iterator, element::f32, element::f16);
        }
        return make_shared<Model>(OutputVector{make_shared<Result>(output)}, ParameterVector{input});
    }
};

}  // namespace

TEST_F(MarkAndAlignTests, ProcessBodyOfTensorIterator) {
    model = getModel(false);
    model_ref = getModelRef(false);
}

TEST_F(MarkAndAlignTests, ProcessBodyOfMarkedTensorIterator) {
    model = getModel(true);
    model_ref = getModelRef(true);
}

namespace {

class MarkSugraphsTests : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        // FunctionsComparator reports only the rt_info keys of model_ref that are missing in model,
        // so a temporary key left in the transformed body is not detected by the comparison
        for (const auto& node : model->get_ops()) {
            if (const auto tensor_iterator = as_type_ptr<TensorIterator>(node)) {
                for (const auto& body_node : tensor_iterator->get_function()->get_ops()) {
                    EXPECT_FALSE(pass::is_range_path(body_node)) << body_node;
                }
            }
        }
    }

    // The body has no f32, but the parent has
    static std::shared_ptr<Model> getModel(bool is_marked) {
        auto body_param = make_shared<Parameter>(element::bf16, Shape{1, 1, 4});
        auto begin = Constant::create(element::bf16, Shape{}, {0.f});
        auto end = Constant::create(element::bf16, Shape{}, {8.f});
        auto step = Constant::create(element::bf16, Shape{}, {1.f});
        auto range = make_shared<op::v4::Range>(begin, end, step, element::bf16);
        if (is_marked) {
            for (const auto& node : NodeVector{begin, end, step, range}) {
                disable_conversion(node, element::f16);
            }
        }
        auto body_result = make_shared<Result>(range);
        auto tensor_iterator = make_shared<TensorIterator>();
        tensor_iterator->set_body(make_shared<Model>(OutputVector{body_result}, ParameterVector{body_param}));
        auto input = make_shared<Parameter>(element::bf16, Shape{2, 1, 4});
        tensor_iterator->set_sliced_input(body_param, input, 0, 1, 1, -1, 0);
        auto output = tensor_iterator->get_iter_value(body_result, -1);
        auto f32_param = make_shared<Parameter>(element::f32, Shape{1});
        return make_shared<Model>(OutputVector{make_shared<Result>(output), make_shared<Result>(f32_param)},
                                  ParameterVector{input, f32_param});
    }
};

}  // namespace

TEST_F(MarkSugraphsTests, ErasesTemporaryMarkersInBodyWithoutF32) {
    model = getModel(false);
    model_ref = getModel(true);
}

struct NoF32Case {
    std::string name;
    std::function<std::shared_ptr<Model>()> getModel;
};

// ConvertPrecision(f32 -> f16) doesn't change a model without f32 tensors, so the passes must leave it as is
class MarkAndAlignSkipModelWithoutF32 : public testing::WithParamInterface<NoF32Case>, public MarkAndAlignTests {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<NoF32Case>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        MarkAndAlignTests::SetUp();
        model = GetParam().getModel();
    }
};

TEST_P(MarkAndAlignSkipModelWithoutF32, ModelIsNotChanged) {}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    MarkAndAlignSkipModelWithoutF32,
    testing::Values(NoF32Case{"BF16_ExpInReduceOpPath",
                              [] {
                                  auto input = make_shared<Parameter>(element::bf16, Shape{1, 4});
                                  auto exp = make_shared<Exp>(input);
                                  auto mean =
                                      make_shared<ReduceMean>(exp, Constant::create(element::i64, Shape{1}, {1}), true);
                                  return make_shared<Model>(OutputVector{mean}, ParameterVector{input});
                              }},
                    NoF32Case{"BF16_Range",
                              [] {
                                  auto range =
                                      make_shared<op::v4::Range>(Constant::create(element::bf16, Shape{}, {0.f}),
                                                                 Constant::create(element::bf16, Shape{}, {8.f}),
                                                                 Constant::create(element::bf16, Shape{}, {1.f}),
                                                                 element::bf16);
                                  return make_shared<Model>(OutputVector{range}, ParameterVector{});
                              }},
                    NoF32Case{"F16_DivWithEps",
                              [] {
                                  auto input_1 = make_shared<Parameter>(element::f16, PartialShape::dynamic(3));
                                  auto input_2 = make_shared<Parameter>(element::f16, PartialShape::dynamic(3));
                                  auto add =
                                      make_shared<Add>(input_2, Constant::create(element::f16, Shape{1}, {1.0e-5f}));
                                  auto divide = make_shared<Divide>(input_1, add);
                                  return make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});
                              }}),
    MarkAndAlignSkipModelWithoutF32::getTestCaseName);
