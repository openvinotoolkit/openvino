// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/tensor_iterator.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/opsets/opset2_decl.hpp"
#include "openvino/opsets/opset8_decl.hpp"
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

namespace {

struct MeanPoolingEncoderGraph {
    std::shared_ptr<Model> model;
    std::vector<std::shared_ptr<Node>> residual_adds;
    std::vector<std::shared_ptr<Node>> norms;
    std::shared_ptr<ReduceSum> numerator_sum;
    std::shared_ptr<ReduceSum> denominator_sum;
    std::shared_ptr<Multiply> hidden_mask_multiply;
    std::shared_ptr<Divide> divide;
    std::shared_ptr<Maximum> denominator_maximum;
};

struct EpsilonDenominator {
    std::shared_ptr<Parameter> input;
    std::shared_ptr<Add> add;
};

EpsilonDenominator make_epsilon_denominator() {
    EpsilonDenominator denominator;
    denominator.input = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    auto sum = std::make_shared<ReduceSum>(denominator.input, Constant::create(element::i64, Shape{1}, {1}), true);
    denominator.add = std::make_shared<Add>(sum, Constant::create(element::f32, Shape{1}, {1.e-12f}));
    return denominator;
}

MeanPoolingEncoderGraph make_mean_pooling_encoder(bool pre_norm) {
    MeanPoolingEncoderGraph graph;
    const auto input = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    std::shared_ptr<Node> hidden = input;
    const auto axes = Constant::create(element::i64, Shape{1}, {1});
    const auto gamma = Constant::create(element::f32, Shape{1, 4}, {1.f, 1.f, 1.f, 1.f});
    const auto beta = Constant::create(element::f32, Shape{1, 4}, {0.f, 0.f, 0.f, 0.f});

    for (size_t layer = 0; layer < 3; ++layer) {
        std::shared_ptr<Node> norm;
        std::shared_ptr<Node> affine;
        std::shared_ptr<Node> residual;
        if (pre_norm) {
            norm = std::make_shared<op::v6::MVN>(hidden, axes, true, 1.e-5f, op::MVNEpsMode::INSIDE_SQRT);
            auto scaled = std::make_shared<Multiply>(norm, gamma);
            affine = std::make_shared<Add>(scaled, beta);
            residual = std::make_shared<Add>(hidden, affine);
            hidden = residual;
        } else {
            auto scaled = std::make_shared<Multiply>(hidden, gamma);
            affine = std::make_shared<Add>(scaled, beta);
            residual = std::make_shared<Add>(hidden, affine);
            norm = std::make_shared<op::v6::MVN>(residual, axes, true, 1.e-5f, op::MVNEpsMode::INSIDE_SQRT);
            hidden = norm;
        }
        graph.norms.push_back(norm);
        graph.residual_adds.push_back(residual);
    }

    auto mask = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    graph.hidden_mask_multiply = std::make_shared<Multiply>(hidden, mask);
    graph.numerator_sum = std::make_shared<ReduceSum>(graph.hidden_mask_multiply, axes, true);
    graph.denominator_sum = std::make_shared<ReduceSum>(mask, axes, true);
    auto epsilon = Constant::create(element::f32, Shape{1}, {1.e-12f});
    graph.denominator_maximum = std::make_shared<Maximum>(graph.denominator_sum, epsilon);
    graph.divide = std::make_shared<Divide>(graph.numerator_sum, graph.denominator_maximum);
    graph.model = std::make_shared<Model>(OutputVector{graph.divide}, ParameterVector{input, mask});
    return graph;
}

void expect_pooling_kept_and_encoder_unmarked(const MeanPoolingEncoderGraph& graph) {
    for (const auto& add : graph.residual_adds) {
        EXPECT_FALSE(is_conversion_disabled(add, element::f16));
    }
    for (const auto& norm : graph.norms) {
        EXPECT_FALSE(is_conversion_disabled(norm, element::f16));
    }
    EXPECT_TRUE(is_conversion_disabled(graph.numerator_sum, element::f16));
    EXPECT_TRUE(is_conversion_disabled(graph.denominator_sum, element::f16));
    EXPECT_TRUE(is_conversion_disabled(graph.hidden_mask_multiply, element::f16));
    EXPECT_TRUE(is_conversion_disabled(graph.divide, element::f16));
    EXPECT_TRUE(is_conversion_disabled(graph.denominator_maximum, element::f16));
}

}  // namespace

TEST(TransformationTests, MarkSugraphsToKeepInMixedPrecision_post_norm_mean_pooling_stops_at_hidden_edge) {
    auto graph = make_mean_pooling_encoder(false);
    pass::detail::mark_stop_propagate_up(graph.hidden_mask_multiply->input(0));

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(graph.model);

    expect_pooling_kept_and_encoder_unmarked(graph);
    EXPECT_FALSE(pass::detail::is_stop_propagate_up(graph.hidden_mask_multiply->input(0)));
}

TEST(TransformationTests, MarkSugraphsToKeepInMixedPrecision_pre_norm_mean_pooling_stops_at_hidden_edge) {
    auto graph = make_mean_pooling_encoder(true);
    pass::detail::mark_stop_propagate_up(graph.hidden_mask_multiply->input(0));

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(graph.model);

    expect_pooling_kept_and_encoder_unmarked(graph);
    EXPECT_FALSE(pass::detail::is_stop_propagate_up(graph.hidden_mask_multiply->input(0)));
}

TEST(TransformationTests, MarkSugraphsToKeepInMixedPrecision_untagged_div_with_eps_keeps_numerator_reduce_sum) {
    auto input = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    auto numerator = std::make_shared<ReduceSum>(input, Constant::create(element::i64, Shape{1}, {1}), true);
    const auto denominator = make_epsilon_denominator();
    auto divide = std::make_shared<Divide>(numerator, denominator.add);
    auto model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input, denominator.input});

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_TRUE(is_conversion_disabled(numerator, element::f16));
}

TEST(TransformationTests, MarkSugraphsToKeepInMixedPrecision_upward_stop_is_per_consumer_edge) {
    auto input = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    auto producer = std::make_shared<ReduceSum>(input, Constant::create(element::i64, Shape{1}, {1}), true);
    const auto denominator = make_epsilon_denominator();
    auto stopped_consumer = std::make_shared<Divide>(producer, denominator.add);
    auto flowing_consumer = std::make_shared<Divide>(producer, denominator.add);
    auto model = std::make_shared<Model>(OutputVector{stopped_consumer, flowing_consumer},
                                         ParameterVector{input, denominator.input});
    pass::detail::mark_stop_propagate_up(stopped_consumer->input(0));

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_TRUE(is_conversion_disabled(producer, element::f16));

    auto both_stopped_input = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    auto both_stopped_producer =
        std::make_shared<ReduceSum>(both_stopped_input, Constant::create(element::i64, Shape{1}, {1}), true);
    const auto both_stopped_denominator = make_epsilon_denominator();
    auto both_stopped_first = std::make_shared<Divide>(both_stopped_producer, both_stopped_denominator.add);
    auto both_stopped_second = std::make_shared<Divide>(both_stopped_producer, both_stopped_denominator.add);
    auto both_stopped_model =
        std::make_shared<Model>(OutputVector{both_stopped_first, both_stopped_second},
                                ParameterVector{both_stopped_input, both_stopped_denominator.input});
    pass::detail::mark_stop_propagate_up(both_stopped_first->input(0));
    pass::detail::mark_stop_propagate_up(both_stopped_second->input(0));

    pass::Manager both_stopped_manager;
    both_stopped_manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    both_stopped_manager.run_passes(both_stopped_model);

    EXPECT_FALSE(is_conversion_disabled(both_stopped_producer, element::f16));
}

TEST(TransformationTests, MarkSugraphsToKeepInMixedPrecision_upward_stop_respects_convert_edges) {
    auto input = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    auto producer = std::make_shared<ReduceSum>(input, Constant::create(element::i64, Shape{1}, {1}), true);
    auto convert = std::make_shared<Convert>(producer, element::f32);
    const auto denominator = make_epsilon_denominator();
    auto divide = std::make_shared<Divide>(convert, denominator.add);
    auto model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input, denominator.input});
    pass::detail::mark_stop_propagate_up(divide->input(0));

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    EXPECT_FALSE(is_conversion_disabled(convert, element::f16));
    EXPECT_FALSE(is_conversion_disabled(producer, element::f16));

    auto constant = Constant::create(element::f32, Shape{1, 4}, {1.f, 1.f, 1.f, 1.f});
    auto constant_convert = std::make_shared<Convert>(constant, element::f32);
    const auto constant_denominator = make_epsilon_denominator();
    auto constant_divide = std::make_shared<Divide>(constant_convert, constant_denominator.add);
    auto constant_model =
        std::make_shared<Model>(OutputVector{constant_divide}, ParameterVector{constant_denominator.input});
    pass::detail::mark_stop_propagate_up(constant_convert->input(0));

    pass::Manager constant_manager;
    constant_manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    constant_manager.run_passes(constant_model);

    EXPECT_TRUE(is_conversion_disabled(constant_convert, element::f16));
    EXPECT_FALSE(is_conversion_disabled(constant, element::f16));
}

TEST(TransformationTests, MarkSugraphsToKeepInMixedPrecision_cleans_up_stop_markers_recursively) {
    auto main_input = std::make_shared<Parameter>(element::f32, Shape{1, 4});
    auto then_input = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 4});
    auto then_add =
        std::make_shared<Add>(then_input, Constant::create(element::f32, Shape{1, 4}, {1.f, 1.f, 1.f, 1.f}));
    auto then_result = std::make_shared<op::v0::Result>(then_add);
    auto then_body = std::make_shared<Model>(OutputVector{then_result}, ParameterVector{then_input});
    auto else_input = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 4});
    auto else_add =
        std::make_shared<Add>(else_input, Constant::create(element::f32, Shape{1, 4}, {1.f, 1.f, 1.f, 1.f}));
    auto else_result = std::make_shared<op::v0::Result>(else_add);
    auto else_body = std::make_shared<Model>(OutputVector{else_result}, ParameterVector{else_input});
    auto condition = Constant::create(element::boolean, Shape{}, {true});
    auto if_op = std::make_shared<opset8::If>(condition);
    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    if_op->set_input(main_input, then_input, else_input);
    if_op->set_output(then_result, else_result);
    auto model = std::make_shared<Model>(OutputVector{if_op}, ParameterVector{main_input});
    pass::detail::mark_stop_propagate_up(if_op->input(0));
    pass::detail::mark_stop_propagate_up(then_add->input(0));
    pass::detail::mark_stop_propagate_up(else_add->input(0));

    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);

    for (const auto& node : model->get_ops()) {
        for (const auto& input : node->inputs()) {
            EXPECT_FALSE(pass::detail::is_stop_propagate_up(input));
        }
    }
    for (const auto& node : then_body->get_ops()) {
        for (const auto& input : node->inputs()) {
            EXPECT_FALSE(pass::detail::is_stop_propagate_up(input));
        }
    }
    for (const auto& node : else_body->get_ops()) {
        for (const auto& input : node->inputs()) {
            EXPECT_FALSE(pass::detail::is_stop_propagate_up(input));
        }
    }
}
