// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <functional>
#include <map>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/tensor_iterator.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/opsets/opset2_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"
#include "transformations/fp16_compression/mark_floatpoint_range.hpp"
#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

using namespace testing;
using namespace ov;
using namespace std;
using namespace ov::opset10;

namespace v0 = ov::op::v0;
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

// the number of nodes of each type with a floating-point output whose conversion to f16 is disabled, in the model and
// in the bodies of its subgraph nodes (a mark on an integer node changes nothing)
map<string, size_t> f16_disabled_real_ops(const shared_ptr<Model>& model) {
    map<string, size_t> counts;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_output_element_type(0).is_real() && is_conversion_disabled(node, element::f16)) {
            counts[node->get_type_name()]++;
        }
        if (const auto multi_subgraph = as_type_ptr<op::util::MultiSubGraphOp>(node)) {
            for (const auto& body : multi_subgraph->get_functions()) {
                for (const auto& [type, count] : f16_disabled_real_ops(body)) {
                    counts[type] += count;
                }
            }
        }
    }
    return counts;
}

// The comparison of TransformationTestsF checks that the marks of model_ref are set in model, not the converse: the
// marks model_ref does not expect are checked here. Without model_ref, the reference is the model before the passes,
// so a pattern that must not be marked is checked as well.
class MarkSumDivCountTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        EXPECT_EQ(f16_disabled_real_ops(model), f16_disabled_real_ops(model_ref));
    }
};

// sum(hidden * mask, 1) / mask.sum(1, keepdim=True): masked mean pooling without eps (HF ModernBERT). The residual Adds
// and the MatMul consuming them must keep their precision. The mask is read by both sums: its Convert to f32 is kept in
// fp32 too (no round trip through f16). With marked, the expected marks of MarkSumDivCount are set (the reference).
shared_ptr<Model> getMaskedMeanPoolingModel(const PartialShape& hidden_shape, bool marked) {
    auto hidden = make_shared<Parameter>(element::f32, hidden_shape);
    auto residual = make_shared<Parameter>(element::f32, hidden_shape);
    auto add_1 = make_shared<Add>(hidden, residual);
    auto add_2 = make_shared<Add>(add_1, residual);
    auto weights = Constant::create(element::f32, Shape{8, 8}, vector<float>(64, 0.5f));
    auto other_branch = make_shared<MatMul>(add_2, weights);

    auto mask = make_shared<Parameter>(element::i64, PartialShape{hidden_shape[0], hidden_shape[1]});
    auto mask_unsqueezed = make_shared<Unsqueeze>(mask, Constant::create(element::i64, Shape{1}, {-1}));
    auto mask_converted = make_shared<Convert>(mask_unsqueezed, element::f32);
    auto masked = make_shared<Multiply>(add_2, mask_converted);
    auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), false);
    auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), true);
    auto count_converted = make_shared<Convert>(count, element::f32);
    auto mean = make_shared<Divide>(sum, count_converted);
    auto classifier = make_shared<MatMul>(mean, weights);

    if (marked) {
        for (const auto& node : NodeVector{mask_converted, masked, sum, count_converted, mean}) {
            disable_conversion(node, element::f16);
        }
    }
    return make_shared<Model>(OutputVector{classifier, other_branch}, ParameterVector{hidden, residual, mask});
}

// the models as the branches of an If
shared_ptr<Model> wrap_masked_mean_pooling_in_if(const shared_ptr<Model>& then_body,
                                                 const shared_ptr<Model>& else_body) {
    auto if_op = make_shared<If>(Constant::create(element::boolean, Shape{1}, {true}));
    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    ParameterVector params;
    for (size_t i = 0; i < then_body->get_parameters().size(); ++i) {
        const auto& body_param = then_body->get_parameters()[i];
        params.push_back(make_shared<Parameter>(body_param->get_element_type(), body_param->get_partial_shape()));
        if_op->set_input(params.back(), body_param, else_body->get_parameters()[i]);
    }
    OutputVector outputs;
    for (size_t i = 0; i < then_body->get_results().size(); ++i) {
        outputs.push_back(if_op->set_output(then_body->get_results()[i], else_body->get_results()[i]));
    }
    return make_shared<Model>(outputs, params);
}

shared_ptr<Model> getMaskedMeanPoolingModelRef(const PartialShape& hidden_shape) {
    return getMaskedMeanPoolingModel(hidden_shape, true);
}

class MarkSumDivCountMaskedMeanPoolingTest : public MarkSumDivCountTest, public WithParamInterface<PartialShape> {
public:
    static string getTestCaseName(const TestParamInfo<PartialShape>& info) {
        return info.param.is_static() ? "static" : "dynamic";
    }
};

}  // namespace

TEST_P(MarkSumDivCountMaskedMeanPoolingTest, CompareWithRefs) {
    model = getMaskedMeanPoolingModel(GetParam(), false);
    model_ref = getMaskedMeanPoolingModelRef(GetParam());
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         MarkSumDivCountMaskedMeanPoolingTest,
                         Values(PartialShape{2, 16, 8}, PartialShape{-1, -1, 8}),
                         MarkSumDivCountMaskedMeanPoolingTest::getTestCaseName);

// sum(hidden * w, 1) / w.sum(1) with float weights: the weighted product is kept in fp32 as well
TEST_F(MarkSumDivCountTest, FloatWeights) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto residual = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto add = make_shared<Add>(hidden, residual);
        auto weights = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto weighted = make_shared<Multiply>(add, weights);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(weights, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, residual, weights});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// wav2vec2 heads: the integer count is reshaped to [B, 1] before the Convert
TEST_F(MarkSumDivCountTest, ReshapedIntegerCount) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::i64, PartialShape{2, -1});
        auto mask_converted =
            make_shared<Convert>(make_shared<Unsqueeze>(mask, Constant::create(element::i64, Shape{1}, {-1})),
                                 element::f32);
        auto masked = make_shared<Multiply>(hidden, mask_converted);
        auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), false);
        auto target_shape = Constant::create(element::i64, Shape{2}, {-1, 1});
        auto count_reshaped = make_shared<Reshape>(count, target_shape, false);
        auto count_converted = make_shared<Convert>(count_reshaped, element::f32);
        auto mean = make_shared<Divide>(sum, count_converted);
        if (marked) {
            for (const auto& node : NodeVector{mask_converted, masked, sum, count_converted, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the converted count is unsqueezed to [B, 1]: the Unsqueeze is on the count path, kept in fp32 as well
TEST_F(MarkSumDivCountTest, UnsqueezedConvertedCount) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::i64, PartialShape{2, -1});
        auto mask_converted =
            make_shared<Convert>(make_shared<Unsqueeze>(mask, Constant::create(element::i64, Shape{1}, {-1})),
                                 element::f32);
        auto masked = make_shared<Multiply>(hidden, mask_converted);
        auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count_converted = make_shared<Convert>(count, element::f32);
        auto unsqueeze_axis = Constant::create(element::i64, Shape{1}, {-1});
        auto count_unsqueezed = make_shared<Unsqueeze>(count_converted, unsqueeze_axis);
        auto mean = make_shared<Divide>(sum, count_unsqueezed);
        if (marked) {
            for (const auto& node : NodeVector{mask_converted, masked, sum, count_converted, count_unsqueezed, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// masked RMSNorm x / sqrt(sum(x * x * mask) / sum(mask) + eps): MarkDivWithEps and the propagation keep the whole norm
// in fp32, including x * x above the masked mean; MarkSumDivCount does not change these marks (non-regression)
TEST_F(MarkSumDivCountTest, MaskedRMSNormKeepsSquareMarked) {
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto square = make_shared<Multiply>(x, x);
        auto masked = make_shared<Multiply>(square, mask);
        auto sum_axes = Constant::create(element::i64, Shape{1}, {1});
        auto sum = make_shared<ReduceSum>(masked, sum_axes, true);
        auto count_axes = Constant::create(element::i64, Shape{1}, {1});
        auto count = make_shared<ReduceSum>(mask, count_axes, true);
        auto mean = make_shared<Divide>(sum, count);
        auto eps = Constant::create(element::f32, Shape{}, {1e-6f});
        auto add_eps = make_shared<Add>(mean, eps);
        auto root = make_shared<Sqrt>(add_eps);
        auto normalized = make_shared<Divide>(x, root);
        if (marked) {
            for (const auto& node : NodeVector{square, masked, sum, count, mean, eps, add_eps, root, normalized}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{normalized}, ParameterVector{x, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the masking product also feeds a Relu: the sum reads an fp32 copy of it, the Relu reads the product as without the
// mean (marked in place, it would read the fp32 product through a Convert)
TEST_F(MarkSumDivCountTest, SharedProductIsCopied) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto weights = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto weighted = make_shared<Multiply>(hidden, weights);
        auto other = make_shared<Relu>(weighted);
        const auto weighted_mean = marked ? make_shared<Multiply>(hidden, weights) : weighted;
        auto sum = make_shared<ReduceSum>(weighted_mean, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(weights, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{weighted_mean, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean, other}, ParameterVector{hidden, weights});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the count mask.sum(1) also feeds a Relu: the clamp reads an fp32 copy of the count, the Relu reads the count as
// without the mean
TEST_F(MarkSumDivCountTest, DivisorSumWithOtherConsumerIsCopied) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto masked = make_shared<Multiply>(hidden, mask);
        auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), false);
        auto axes = Constant::create(element::i64, Shape{1}, {1});
        auto count = make_shared<ReduceSum>(mask, axes, false);
        auto count_mean = marked ? make_shared<ReduceSum>(mask, axes, false) : count;
        auto min_count = Constant::create(element::f32, Shape{}, {1.0f});
        auto count_clamped = make_shared<Maximum>(count_mean, min_count);
        auto mean = make_shared<Divide>(sum, count_clamped);
        auto side = make_shared<Relu>(count);
        if (marked) {
            for (const auto& node : NodeVector{masked, sum, count_mean, min_count, count_clamped, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean, side}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the sum also feeds a Relu: the copies cascade from the sum to the product, the mean reads fp32 copies of both and
// the Relu reads the sum of the product as without the mean
TEST_F(MarkSumDivCountTest, SumWithOtherConsumerCopiesProduct) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto axes = Constant::create(element::i64, Shape{1}, {1});
        auto masked = make_shared<Multiply>(hidden, mask);
        auto sum = make_shared<ReduceSum>(masked, axes, true);
        auto masked_mean = marked ? make_shared<Multiply>(hidden, mask) : masked;
        auto sum_mean = marked ? make_shared<ReduceSum>(masked_mean, axes, true) : sum;
        auto sum_squeezed = make_shared<Squeeze>(sum_mean);
        auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum_squeezed, count);
        auto side = make_shared<Relu>(sum);
        if (marked) {
            for (const auto& node : NodeVector{masked_mean, sum_mean, sum_squeezed, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean, side}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x.sum(1) / x.shape[1]: the length read from the shape, converted to fp32, is the divisor; the integer shape path
// keeps its type
TEST_F(MarkSumDivCountTest, ShapeOfLengthDivisor) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), false);
        auto length = make_shared<Gather>(make_shared<ShapeOf>(hidden),
                                          Constant::create(element::i64, Shape{1}, {1}),
                                          Constant::create(element::i64, Shape{}, {0}));
        auto length_converted = make_shared<Convert>(length, element::f32);
        auto mean = make_shared<Divide>(sum, length_converted);
        if (marked) {
            for (const auto& node : NodeVector{sum, length_converted, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x.sum(1) / L with a static L, after ConvertDivideWithConstant: a Multiply by the Constant 1 / L
TEST_F(MarkSumDivCountTest, StaticLengthMultiply) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 8});
        auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), false);
        auto inverse_length = Constant::create(element::f32, Shape{}, {1.0f / 4096});
        auto mean = make_shared<Multiply>(inverse_length, sum);
        if (marked) {
            for (const auto& node : NodeVector{sum, inverse_length, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x.sum(1) / L in an fp16-compressed model: 1 / L is an f16 Constant with its decompression Convert, both marked with
// the mean
TEST_F(MarkSumDivCountTest, StaticLengthMultiplyCompressed) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 8});
        auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), false);
        auto inverse_length_f16 = Constant::create(element::f16, Shape{}, {1.0f / 4096});
        auto inverse_length = make_shared<Convert>(inverse_length_f16, element::f32);
        auto mean = make_shared<Multiply>(sum, inverse_length);
        if (marked) {
            for (const auto& node : NodeVector{sum, inverse_length_f16, inverse_length, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the count clamped with Maximum (ONNX Clip, count.clamp(min=1)); an eps of 1 is not matched by MarkDivWithEps
TEST_F(MarkSumDivCountTest, MaximumClampedCount) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto masked = make_shared<Multiply>(hidden, mask);
        auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), false);
        auto min_count = Constant::create(element::f32, Shape{}, {1.0f});
        auto count_clamped = make_shared<Maximum>(count, min_count);
        auto mean = make_shared<Divide>(sum, count_clamped);
        if (marked) {
            for (const auto& node : NodeVector{masked, sum, count, min_count, count_clamped, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x / x.sum(1) (a normalization, e.g. in a softmax): the sum is the divisor, not a mean, not marked
TEST_F(MarkSumDivCountTest, DivisionBySumIsNotMarked) {
    auto x = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
    auto sum = make_shared<ReduceSum>(x, Constant::create(element::i64, Shape{1}, {1}), true);
    auto normalized = make_shared<Divide>(x, sum);
    model = make_shared<Model>(OutputVector{normalized}, ParameterVector{x});
}

// a sum negated, i.e. scaled by a factor that is not 1 / L: not marked
TEST_F(MarkSumDivCountTest, NegatedSumIsNotMarked) {
    auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
    auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), false);
    auto negated = make_shared<Multiply>(sum, Constant::create(element::f32, Shape{1}, {-1.0f}));
    model = make_shared<Model>(OutputVector{negated}, ParameterVector{hidden});
}

// a product of a sum by a tensor computed at run time is not a mean: not marked
TEST_F(MarkSumDivCountTest, MultiplyByTensorIsNotMarked) {
    auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
    auto scale = make_shared<Parameter>(element::f32, PartialShape{2, 8});
    auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), false);
    auto product = make_shared<Multiply>(sum, scale);
    model = make_shared<Model>(OutputVector{product}, ParameterVector{hidden, scale});
}

namespace {

// x.sum(1) * c with c a Constant of shape {2, 1} holding the given values, f32 or f16 with its decompression Convert
shared_ptr<Model> getSumByConstantModel(const vector<float>& values, bool compressed, bool marked) {
    auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 8});
    auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), false);
    NodeVector factor;
    factor.push_back(Constant::create(compressed ? element::f16 : element::f32, Shape{2, 1}, values));
    if (compressed) {
        factor.push_back(make_shared<Convert>(factor[0], element::f32));
    }
    auto mean = make_shared<Multiply>(sum, factor.back());
    if (marked) {
        factor.insert(factor.end(), {sum, mean});
        for (const auto& node : factor) {
            disable_conversion(node, element::f16);
        }
    }
    return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden});
}

}  // namespace

// per-row lengths 4096 and 1 folded into a Constant: the inverse counts [1 / 4096, 1] after ConvertDivideWithConstant
// (the row with one token divides by 1); the sum of the first row can overflow fp16
TEST_F(MarkSumDivCountTest, MixedCountsInverseLengths) {
    model = getSumByConstantModel({1.0f / 4096, 1.0f}, false, false);
    model_ref = getSumByConstantModel({1.0f / 4096, 1.0f}, false, true);
}

TEST_F(MarkSumDivCountTest, MixedCountsInverseLengthsCompressed) {
    model = getSumByConstantModel({1.0f / 4096, 1.0f}, true, false);
    model_ref = getSumByConstantModel({1.0f / 4096, 1.0f}, true, true);
}

// a factor of 1 everywhere returns the sum itself, which overflows fp16 whatever the precision of the sum: not a mean,
// not marked
TEST_F(MarkSumDivCountTest, UnitFactorIsNotMarked) {
    model = getSumByConstantModel({1.0f, 1.0f}, false, false);
}

// a factor above 1 is a scale, not the inverse of a count: not marked
TEST_F(MarkSumDivCountTest, ScaleAboveOneIsNotMarked) {
    model = getSumByConstantModel({0.5f, 2.0f}, false, false);
}

// sum(reshape(hidden * w)) / sum(w): the product reaches the sum through a shape operation, kept in fp32 with it
// (512 * 256 overflows fp16 before the sum)
TEST_F(MarkSumDivCountTest, ReshapedProductIsMarked) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto weights = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto weighted = make_shared<Multiply>(hidden, weights);
        auto reshaped = make_shared<Reshape>(weighted, Constant::create(element::i64, Shape{2}, {2, 128}), false);
        auto sum = make_shared<ReduceSum>(reshaped, Constant::create(element::i64, Shape{1}, {1}), true);
        auto count = make_shared<ReduceSum>(weights, Constant::create(element::i64, Shape{2}, {1, 2}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{weighted, reshaped, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, weights});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

TEST_F(MarkSumDivCountTest, TransposedProductIsMarked) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto weights = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto weighted = make_shared<Multiply>(hidden, weights);
        auto transposed = make_shared<Transpose>(weighted, Constant::create(element::i64, Shape{3}, {0, 2, 1}));
        auto sum = make_shared<ReduceSum>(transposed, Constant::create(element::i64, Shape{1}, {2}), false);
        auto count = make_shared<ReduceSum>(weights, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{weighted, transposed, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, weights});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// a shape operation between the input and the sum without a product: it moves fp16 values, not marked
TEST_F(MarkSumDivCountTest, ReshapedInputWithoutProductIsNotExtended) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto residual = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto add = make_shared<Add>(hidden, residual);
        auto reshaped = make_shared<Reshape>(add, Constant::create(element::i64, Shape{2}, {2, 128}), false);
        auto sum = make_shared<ReduceSum>(reshaped, Constant::create(element::i64, Shape{1}, {1}), false);
        auto length = Constant::create(element::f32, Shape{}, {128.0f});
        auto mean = make_shared<Divide>(sum, length);
        if (marked) {
            for (const auto& node : NodeVector{sum, length, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, residual});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

// sum(x * w, 1) / sum(w, 1) with w = a * b and x = hidden + residual. With hidden_shared, x also feeds a MatMul (the
// next layer); with weight_shared, w also feeds a Relu, and in the reference the sums read a copy of w
shared_ptr<Model> getComputedWeightsModel(bool hidden_shared, bool weight_shared, bool marked) {
    auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
    auto residual = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
    auto x = make_shared<Add>(hidden, residual);
    auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto b = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto w = make_shared<Multiply>(a, b);
    const auto w_mean = marked && weight_shared ? make_shared<Multiply>(a, b) : w;
    auto weighted = make_shared<Multiply>(x, w_mean);
    auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
    auto count = make_shared<ReduceSum>(w_mean, Constant::create(element::i64, Shape{1}, {1}), false);
    auto mean = make_shared<Divide>(sum, count);
    OutputVector outputs{mean};
    if (hidden_shared) {
        outputs.push_back(make_shared<MatMul>(x, Constant::create(element::f32, Shape{8, 8}, vector<float>(64, 0.5f))));
    }
    if (weight_shared) {
        outputs.push_back(make_shared<Relu>(w));
    }
    if (marked) {
        for (const auto& node : NodeVector{w_mean, weighted, sum, count, mean}) {
            disable_conversion(node, element::f16);
        }
    }
    return make_shared<Model>(outputs, ParameterVector{hidden, residual, a, b});
}

}  // namespace

// w = a * b read by both sums: in fp16, 256 * 256 is inf before both sums and the mean NaN; w is kept in fp32, the
// residual Add feeding the next layer keeps fp16
TEST_F(MarkSumDivCountTest, ComputedSharedWeights) {
    model = getComputedWeightsModel(true, false, false);
    model_ref = getComputedWeightsModel(true, false, true);
}

// the residual Add feeds only the pooling: it produces the pooled tensor, not the weights, and keeps fp16
TEST_F(MarkSumDivCountTest, ExclusiveHiddenProducerNotMarked) {
    model = getComputedWeightsModel(false, false, false);
    model_ref = getComputedWeightsModel(false, false, true);
}

// w also feeds a Relu: a copy of w is computed in fp32 for both sums, the Relu reads w as without the mean
TEST_F(MarkSumDivCountTest, SharedWeightWithOtherConsumer) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    model = getComputedWeightsModel(false, true, false);
    model_ref = getComputedWeightsModel(false, true, true);
}

namespace {

// sum(x * w, 1) / sum(w, 1) with w = (a * b) * c and a = a0 + a1; with inner_shared, a * b also feeds a Clamp, and in
// the reference w reads a copy of a * b
shared_ptr<Model> getNestedWeightsModel(bool inner_shared, bool marked) {
    auto x = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
    auto a0 = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto a1 = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto b = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto c = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto a = make_shared<Add>(a0, a1);
    auto inner = make_shared<Multiply>(a, b);
    const auto inner_mean = marked && inner_shared ? make_shared<Multiply>(a, b) : inner;
    auto w = make_shared<Multiply>(inner_mean, c);
    auto weighted = make_shared<Multiply>(x, w);
    auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
    auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
    auto mean = make_shared<Divide>(sum, count);
    OutputVector outputs{mean};
    if (inner_shared) {
        outputs.push_back(make_shared<Clamp>(inner, 0.0, 1.0));
    }
    if (marked) {
        NodeVector kept{inner_mean, w, weighted, sum, count, mean};
        if (!inner_shared) {
            kept.push_back(a);
        }
        for (const auto& node : kept) {
            disable_conversion(node, element::f16);
        }
    }
    return make_shared<Model>(outputs, ParameterVector{x, a0, a1, b, c});
}

}  // namespace

// a = a0 + a1 and a * b only feed the computation of w: kept in fp32 with it ((a * b) * c can overflow at a * b)
TEST_F(MarkSumDivCountTest, NestedWeightProduct) {
    model = getNestedWeightsModel(false, false);
    model_ref = getNestedWeightsModel(false, true);
}

// a * b also feeds a Clamp outside the mean: a copy of a * b is computed in fp32 for the mean (256 * 256 overflows
// fp16), the Clamp reads a * b as without the mean; the operations computing a * b are not kept, so a keeps fp16
TEST_F(MarkSumDivCountTest, NestedWeightProductWithOtherConsumer) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    model = getNestedWeightsModel(true, false);
    model_ref = getNestedWeightsModel(true, true);
}

// w = a * b is kept by another pattern before this pass and also feeds a MatMul: w is left as it is, not copied, so the
// MatMul reads it as without the mean (through a Convert of the fp32 w, which the other pattern asks for)
TEST_F(MarkSumDivCountTest, WeightKeptByOtherMarkIsNotCopied) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto b = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto w = make_shared<Multiply>(a, b);
        disable_conversion(w, element::f16);
        auto weighted = make_shared<Multiply>(x, w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        auto side = make_shared<MatMul>(w, Constant::create(element::f32, Shape{1, 4}, vector<float>(4, 0.5f)));
        if (marked) {
            for (const auto& node : NodeVector{weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean, side}, ParameterVector{x, a, b});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// w = a * b also feeds ShapeOf v0 and v3: a shape does not depend on the precision, so w is kept in place, not copied
TEST_F(MarkSumDivCountTest, WeightReadByShapeOfIsNotCopied) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto b = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto w = make_shared<Multiply>(a, b);
        auto weighted = make_shared<Multiply>(x, w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        auto shape_v0 = make_shared<v0::ShapeOf>(w);
        auto shape_v3 = make_shared<ov::op::v3::ShapeOf>(w);
        if (marked) {
            for (const auto& node : NodeVector{w, weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean, shape_v0, shape_v3}, ParameterVector{x, a, b});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// w = Transpose(a * b) read by both sums: the copies the two paths share lead to a * b, kept in fp32 with the
// Transpose (in fp16, 256 * 256 is inf before both sums)
TEST_F(MarkSumDivCountTest, TransposedWeight) {
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, 1, 16});
        auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto b = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto product = make_shared<Multiply>(a, b);
        auto w = make_shared<Transpose>(product, Constant::create(element::i64, Shape{3}, {0, 2, 1}));
        auto weighted = make_shared<Multiply>(x, w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {2}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {2}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{product, w, weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{x, a, b});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// sum(Split(r)[0] * mask) / sum(Split(r)[1]): two outputs of one Split are two tensors, not a weight read by both sums;
// the residual Add and the Split keep fp16
TEST_F(MarkSumDivCountTest, SplitOutputsAreNotOneWeight) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto residual = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, 16, 4});
        auto add = make_shared<Add>(hidden, residual);
        auto split = make_shared<Split>(add, Constant::create(element::i64, Shape{}, {2}), 2);
        auto weighted = make_shared<Multiply>(split->output(0), mask);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(split->output(1), Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, residual, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// w = Split(a * b)[1] read by both sums, Split(a * b)[0] also feeds a Relu: the sums read output 1 of an fp32 copy of
// the Split, the Relu reads output 0 of the Split as without the mean
TEST_F(MarkSumDivCountTest, SplitWeightCopiedByOutput) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 2});
        auto b = make_shared<Parameter>(element::f32, PartialShape{2, 16, 2});
        auto r = make_shared<Multiply>(a, b);
        auto axis = Constant::create(element::i64, Shape{}, {2});
        auto split = make_shared<Split>(r, axis, 2);
        auto split_mean = marked ? make_shared<Split>(r, axis, 2) : split;
        auto weighted = make_shared<Multiply>(x, split_mean->output(1));
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count =
            make_shared<ReduceSum>(split_mean->output(1), Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        auto side = make_shared<Relu>(split->output(0));
        if (marked) {
            for (const auto& node : NodeVector{split_mean, weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean, side}, ParameterVector{x, a, b});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// sentence-transformers weightedmean (without its clamp) with a static length: w = mask * positions, the positions
// folded into a Constant; in fp16 the positions above 2048 round, so the Constant is kept in fp32 with w
TEST_F(MarkSumDivCountTest, MaskTimesPositionWeights) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 1});
        vector<float> positions(4096);
        for (size_t i = 0; i < positions.size(); ++i) {
            positions[i] = static_cast<float>(i + 1);
        }
        auto positions_constant = Constant::create(element::f32, Shape{1, 4096, 1}, positions);
        auto w = make_shared<Multiply>(mask, positions_constant);
        auto weighted = make_shared<Multiply>(hidden, w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{positions_constant, w, weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

// x.sum(1) / c, and side * c outside the mean (or, with two_means, a second mean side.sum(0) / c). In the reference
// with another consumer, the mean reads an f32 copy of c and the other consumer c
shared_ptr<Model> getSharedDivisorModel(bool two_means, bool marked) {
    auto x = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
    auto side = make_shared<Parameter>(element::f32, PartialShape{2, 8});
    auto constant = Constant::create(element::f32, Shape{}, {100000.0f});
    auto sum = make_shared<ReduceSum>(x, Constant::create(element::i64, Shape{1}, {1}), false);
    const shared_ptr<Node> mean_constant =
        marked && !two_means ? Constant::create(element::f32, Shape{}, {100000.0f}) : constant;
    auto mean = make_shared<Divide>(sum, mean_constant);
    NodeVector kept{sum, mean_constant, mean};
    OutputVector outputs{mean};
    if (two_means) {
        auto second_sum = make_shared<ReduceSum>(side, Constant::create(element::i64, Shape{1}, {0}), false);
        auto second_mean = make_shared<Divide>(second_sum, constant);
        kept.insert(kept.end(), {second_sum, second_mean});
        outputs.push_back(second_mean);
    } else {
        outputs.push_back(make_shared<Multiply>(side, constant));
    }
    if (marked) {
        for (const auto& node : kept) {
            disable_conversion(node, element::f16);
        }
    }
    return make_shared<Model>(outputs, ParameterVector{x, side});
}

}  // namespace

// c is also read by side * c: the mean reads an f32 copy of c, and side * c still reads c compressed to f16 (see
// ConvertPrecisionMeanConstantTest.SharedStaticDivisorAboveF16Range)
TEST_F(MarkSumDivCountTest, SharedConstantIsCloned) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    model = getSharedDivisorModel(false, false);
    model_ref = getSharedDivisorModel(false, true);
}

// w = MatMul(a, B) read by both sums: the mark propagation does not go through a MatMul, so W and B keep fp16; the
// sums and the product are kept
TEST_F(MarkSumDivCountTest, MatMulWeightKeepsF16) {
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 4});
        auto w = make_shared<MatMul>(a, Constant::create(element::f32, Shape{4, 1}, vector<float>(4, 0.5f)));
        auto weighted = make_shared<Multiply>(x, w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{x, a});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// w = (a * positions) * c, the positions folded into a Constant read above w: kept in fp32 with a * positions
// (positions above 2048 round in fp16)
TEST_F(MarkSumDivCountTest, ConstantAboveWeightIsKept) {
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 8});
        auto a = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 1});
        auto c = make_shared<Parameter>(element::f32, PartialShape{2, 4096, 1});
        vector<float> values(4096);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(i + 1);
        }
        auto positions = Constant::create(element::f32, Shape{1, 4096, 1}, values);
        auto inner = make_shared<Multiply>(a, positions);
        auto w = make_shared<Multiply>(inner, c);
        auto weighted = make_shared<Multiply>(x, w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{positions, inner, w, weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{x, a, c});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x * w.expand(...) / sum(w) with w = a * b: the Broadcast is a copy on the way from w to the product, kept with w
TEST_F(MarkSumDivCountTest, BroadcastWeight) {
    auto getModel = [](bool marked) {
        auto x = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto b = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
        auto w = make_shared<Multiply>(a, b);
        auto expanded = make_shared<Broadcast>(w, Constant::create(element::i64, Shape{3}, {2, 16, 8}));
        auto weighted = make_shared<Multiply>(x, expanded);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{w, expanded, weighted, sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{x, a, b});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Maximum(1, count): the count is the second input of the clamp
TEST_F(MarkSumDivCountTest, MaximumClampedCountConstantFirst) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto masked = make_shared<Multiply>(hidden, mask);
        auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), false);
        auto min_count = Constant::create(element::f32, Shape{}, {1.0f});
        auto count_clamped = make_shared<Maximum>(min_count, count);
        auto mean = make_shared<Divide>(sum, count_clamped);
        if (marked) {
            for (const auto& node : NodeVector{masked, sum, count, min_count, count_clamped, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// c read by two means only: both means still read c itself, kept in fp32 (a copy would leave c unused)
TEST(MarkSumDivCountConstantTest, ConstantSharedByMeansIsKeptInPlace) {
    auto model = getSharedDivisorModel(true, false);
    shared_ptr<Node> constant;
    for (const auto& node : model->get_ordered_ops()) {
        if (is_type<Constant>(node) && node->get_element_type() == element::f32) {
            constant = node;
        }
    }
    ASSERT_NE(constant, nullptr);
    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);
    EXPECT_EQ(constant->output(0).get_target_inputs().size(), 2u);
    EXPECT_TRUE(is_conversion_disabled(constant, element::f16));
}

// w = a * Convert(c) with c an f16 Constant and its decompression Convert, the Convert also read by side * Convert(c):
// the mean reads an fp32 copy of the Convert, still a decompression as the Convert it replaces, and side * Convert(c)
// reads the Convert and c as without the mean
TEST(MarkSumDivCountConstantTest, CopiedDecompressionKeepsItsMark) {
    auto x = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
    auto a = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto side_in = make_shared<Parameter>(element::f32, PartialShape{2, 16, 1});
    auto c = Constant::create(element::f16, Shape{}, {3.0f});
    auto decompression = make_shared<Convert>(c, element::f32);
    mark_as_decompression(decompression);
    auto w = make_shared<Multiply>(a, decompression);
    auto weighted = make_shared<Multiply>(x, w);
    auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
    auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
    auto mean = make_shared<Divide>(sum, count);
    auto side = make_shared<Multiply>(side_in, decompression);
    auto model = make_shared<Model>(OutputVector{mean, side}, ParameterVector{x, a, side_in});
    pass::Manager manager;
    manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);
    const auto kept_convert = w->get_input_node_shared_ptr(1);
    ASSERT_NE(kept_convert, decompression);
    EXPECT_TRUE(is_type<Convert>(kept_convert));
    EXPECT_TRUE(is_conversion_disabled(kept_convert, element::f16));
    EXPECT_TRUE(is_decompression(kept_convert));
    const auto kept_constant = as_type_ptr<Constant>(kept_convert->get_input_node_shared_ptr(0));
    ASSERT_NE(kept_constant, nullptr);
    EXPECT_EQ(kept_constant->get_element_type(), element::f16);
    EXPECT_EQ(kept_constant->cast_vector<float>(), vector<float>{3.0f});
    EXPECT_EQ(side->get_input_node_shared_ptr(1), decompression);
    EXPECT_TRUE(is_decompression(decompression));
    EXPECT_FALSE(is_conversion_disabled(decompression, element::f16));
    EXPECT_EQ(decompression->get_input_node_shared_ptr(0), c);
    EXPECT_FALSE(is_conversion_disabled(c, element::f16));
}

// a Squeeze without axes after the sum (PyTorch .squeeze(), ONNX Squeeze) and a clamped count (count.clamp(min=1))
TEST_F(MarkSumDivCountTest, SqueezedSumClampedCount) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, -1, 1});
        auto masked = make_shared<Multiply>(hidden, mask);
        auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), true);
        auto sum_squeezed = make_shared<Squeeze>(sum);
        auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count_clamped = make_shared<Clamp>(count, 1.0, 1e9);
        auto mean = make_shared<Divide>(sum_squeezed, count_clamped);
        if (marked) {
            for (const auto& node : NodeVector{masked, sum, sum_squeezed, count, count_clamped, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the pass runs on the parent model, then on each If body, and marks the masked means of a model after its
// propagation: marked from the parent run, they would spread to the residual Adds in the body run.
// FunctionsComparator does not compare the If bodies: TearDown compares the marked nodes per type, bodies included.
TEST_F(MarkSumDivCountTest, MaskedMeanPoolingInIfBodies) {
    model = wrap_masked_mean_pooling_in_if(getMaskedMeanPoolingModel(PartialShape{2, 16, 8}, false),
                                           getMaskedMeanPoolingModel(PartialShape{2, 16, 8}, false));
    model_ref = wrap_masked_mean_pooling_in_if(getMaskedMeanPoolingModelRef(PartialShape{2, 16, 8}),
                                               getMaskedMeanPoolingModelRef(PartialShape{2, 16, 8}));
}

// an input of dynamic rank and axes computed at run time: marked
TEST_F(MarkSumDivCountTest, DynamicRankRuntimeAxes) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape::dynamic());
        auto weights = make_shared<Parameter>(element::f32, PartialShape::dynamic());
        auto axes = make_shared<Parameter>(element::i64, PartialShape{1});
        auto sum = make_shared<ReduceSum>(hidden, axes, true);
        auto count = make_shared<ReduceSum>(weights, axes, true);
        auto mean = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{sum, count, mean}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{mean}, ParameterVector{hidden, weights, axes});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the sum and the divisor are taken over different axes: the sum can still exceed the fp16 range, marked
TEST_F(MarkSumDivCountTest, DifferentAxes) {
    auto getModel = [](bool marked) {
        auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto mask = make_shared<Parameter>(element::f32, PartialShape{2, 16, 8});
        auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), true);
        auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {2}), true);
        auto ratio = make_shared<Divide>(sum, count);
        if (marked) {
            for (const auto& node : NodeVector{sum, count, ratio}) {
                disable_conversion(node, element::f16);
            }
        }
        return make_shared<Model>(OutputVector{ratio}, ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

// getMaskedMeanPoolingModel after ConvertPrecision(f32 -> f16) with precision sensitive nodes kept in f32: the masked
// product, the sum, the count Convert and the division are computed in f32, the producers (the residual Adds) and the
// consumers (the classifier) of the pooling keep f16. The mask is converted to f32 directly.
shared_ptr<Model> getMaskedMeanPoolingConvertedModelRef(const PartialShape& hidden_shape) {
    auto hidden = make_shared<Parameter>(element::f16, hidden_shape);
    auto residual = make_shared<Parameter>(element::f16, hidden_shape);
    auto add_1 = make_shared<Add>(hidden, residual);
    auto add_2 = make_shared<Add>(add_1, residual);
    auto weights = Constant::create(element::f16, Shape{8, 8}, vector<float>(64, 0.5f));
    auto other_branch = make_shared<MatMul>(add_2, weights);

    auto mask = make_shared<Parameter>(element::i64, PartialShape{hidden_shape[0], hidden_shape[1]});
    auto mask_unsqueezed = make_shared<Unsqueeze>(mask, Constant::create(element::i64, Shape{1}, {-1}));
    auto mask_converted = make_shared<Convert>(mask_unsqueezed, element::f32);
    auto masked = make_shared<Multiply>(make_shared<Convert>(add_2, element::f32), mask_converted);
    auto sum = make_shared<ReduceSum>(masked, Constant::create(element::i64, Shape{1}, {1}), false);
    auto count = make_shared<ReduceSum>(mask, Constant::create(element::i64, Shape{1}, {1}), true);
    auto count_converted = make_shared<Convert>(count, element::f32);
    auto mean = make_shared<Divide>(sum, count_converted);
    auto classifier = make_shared<MatMul>(make_shared<Convert>(mean, element::f16), weights);
    return make_shared<Model>(OutputVector{classifier, other_branch}, ParameterVector{hidden, residual, mask});
}

// the model as the body of a Loop with one iteration; the model inputs are invariant inputs of the Loop
shared_ptr<Model> wrap_masked_mean_pooling_in_loop(const shared_ptr<Model>& pooling) {
    auto results = pooling->get_results();
    results.push_back(make_shared<Result>(Constant::create(element::boolean, Shape{}, {true})));
    const auto body = make_shared<Model>(results, pooling->get_parameters());
    auto loop = make_shared<Loop>(Constant::create(element::i64, Shape{}, {1}),
                                  Constant::create(element::boolean, Shape{}, {true}));
    loop->set_function(body);
    loop->set_special_body_ports({-1, static_cast<int64_t>(results.size() - 1)});
    ParameterVector params;
    for (const auto& body_param : body->get_parameters()) {
        params.push_back(make_shared<Parameter>(body_param->get_element_type(), body_param->get_partial_shape()));
        loop->set_invariant_input(body_param, params.back());
    }
    OutputVector outputs;
    for (size_t i = 0; i + 1 < results.size(); ++i) {
        outputs.push_back(loop->get_iter_value(results[i], -1));
    }
    return make_shared<Model>(outputs, params);
}

// ConvertPrecision(f32 -> f16) keeping the precision sensitive nodes in f32, with convert_input_output_precision left
// true. The CPU and GPU plugins pass false, which only adds Converts at the model boundaries (covered by the shared
// functional test MeanPoolingF16Test), but those Converts in front of the Results lose the tensor names that
// TransformationTestsF checks; the bodies of subgraph nodes are always converted with true. FunctionsComparator
// compares the bodies of Loop/TensorIterator only: the If bodies are compared in TearDown.
class ConvertPrecisionMaskedMeanTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      type_to_fuse_map{},
                                                      true);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        const auto if_op = find_if_node(model);
        const auto if_op_ref = find_if_node(model_ref);
        ASSERT_EQ(if_op == nullptr, if_op_ref == nullptr);
        if (if_op) {
            for (size_t i = 0; i < if_op->get_internal_subgraphs_size(); ++i) {
                const auto result = comparator.compare(if_op->get_function(static_cast<int>(i)),
                                                       if_op_ref->get_function(static_cast<int>(i)));
                EXPECT_TRUE(result.valid) << result.message;
            }
        }
    }

private:
    static shared_ptr<If> find_if_node(const shared_ptr<Model>& m) {
        for (const auto& node : m->get_ordered_ops()) {
            if (const auto if_op = as_type_ptr<If>(node)) {
                return if_op;
            }
        }
        return nullptr;
    }
};

}  // namespace

TEST_F(ConvertPrecisionMaskedMeanTest, MaskedMeanPoolingKeptInFP32) {
    model = getMaskedMeanPoolingModel(PartialShape{-1, -1, 8}, false);
    model_ref = getMaskedMeanPoolingConvertedModelRef(PartialShape{-1, -1, 8});
}

// MarkSugraphsToKeepInMixedPrecision runs on the parent model, where its GraphRewrites visit the bodies (Loop or If),
// then on each body. MarkSumDivCount marks the nodes of the model it runs on only, so the masked means of a body are
// marked by the run on the body, after its propagation: they are kept in f32 without spreading to the residual Adds.
TEST_F(ConvertPrecisionMaskedMeanTest, MaskedMeanPoolingInLoopBodyKeptInFP32) {
    model = wrap_masked_mean_pooling_in_loop(getMaskedMeanPoolingModel(PartialShape{2, 16, 8}, false));
    model_ref = wrap_masked_mean_pooling_in_loop(getMaskedMeanPoolingConvertedModelRef(PartialShape{2, 16, 8}));
}

TEST_F(ConvertPrecisionMaskedMeanTest, MaskedMeanPoolingInIfBodyKeptInFP32) {
    model = wrap_masked_mean_pooling_in_if(getMaskedMeanPoolingModel(PartialShape{2, 16, 8}, false),
                                           getMaskedMeanPoolingModel(PartialShape{2, 16, 8}, false));
    model_ref = wrap_masked_mean_pooling_in_if(getMaskedMeanPoolingConvertedModelRef(PartialShape{2, 16, 8}),
                                               getMaskedMeanPoolingConvertedModelRef(PartialShape{2, 16, 8}));
}

// sum(x * w, 1) / sum(w, 1) with w = a * b after ConvertPrecision(f32 -> f16): w, the product, both sums and the
// division are computed in f32 from the f16 inputs (256 * 256 is inf in f16); the residual Add feeding the next layer
// and the classifier keep f16
TEST_F(ConvertPrecisionMaskedMeanTest, ComputedSharedWeightsKeptInFP32) {
    auto getModel = [](bool converted) {
        const auto type = converted ? element::f16 : element::f32;
        auto hidden = make_shared<Parameter>(type, PartialShape{2, 16, 8});
        auto residual = make_shared<Parameter>(type, PartialShape{2, 16, 8});
        auto a = make_shared<Parameter>(type, PartialShape{2, 16, 1});
        auto b = make_shared<Parameter>(type, PartialShape{2, 16, 1});
        auto x = make_shared<Add>(hidden, residual);
        const auto to_f32 = [&](const Output<Node>& value) -> Output<Node> {
            return converted ? make_shared<Convert>(value, element::f32)->output(0) : value;
        };
        auto w = make_shared<Multiply>(to_f32(a), to_f32(b));
        auto weighted = make_shared<Multiply>(to_f32(x), w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        auto classifier = make_shared<Relu>(converted ? make_shared<Convert>(mean, element::f16)->output(0) : mean);
        auto next_layer = make_shared<MatMul>(x, Constant::create(type, Shape{8, 8}, vector<float>(64, 0.5f)));
        return make_shared<Model>(OutputVector{classifier, next_layer}, ParameterVector{hidden, residual, a, b});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// w = (a * b) * 0.5 with Clamp(a * b, 0, 1) as another output, after ConvertPrecision(f32 -> f16): a copy of a * b and
// w are computed in f32 for the mean (256 * 256 is inf in f16), the Clamp reads a * b computed in f16 as without the
// mean
TEST_F(ConvertPrecisionMaskedMeanTest, WeightProductWithSideBranchKeptInFP32) {
    auto getModel = [](bool converted) {
        const auto type = converted ? element::f16 : element::f32;
        auto x = make_shared<Parameter>(type, PartialShape{2, 16, 8});
        auto a = make_shared<Parameter>(type, PartialShape{2, 16, 1});
        auto b = make_shared<Parameter>(type, PartialShape{2, 16, 1});
        const auto to_f32 = [&](const Output<Node>& value) -> Output<Node> {
            return converted ? make_shared<Convert>(value, element::f32)->output(0) : value;
        };
        auto product = make_shared<Multiply>(a, b);
        const auto product_mean = converted ? make_shared<Multiply>(to_f32(a), to_f32(b)) : product;
        auto w = make_shared<Multiply>(product_mean, Constant::create(element::f32, Shape{}, {0.5f}));
        auto weighted = make_shared<Multiply>(to_f32(x), w);
        auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
        auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
        auto mean = make_shared<Divide>(sum, count);
        auto classifier = make_shared<Relu>(converted ? make_shared<Convert>(mean, element::f16)->output(0) : mean);
        auto side = make_shared<Clamp>(product, 0.0, 1.0);
        return make_shared<Model>(OutputVector{classifier, side}, ParameterVector{x, a, b});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

// p = a * C with C = 100000, w = p * scale in sum(x * w) / sum(w), and s * p as another output. With marked, the
// reference marks of MarkSumDivCount: w reads a copy of p reading a copy of C. With converted, the reference after
// ConvertPrecision(f32 -> f16): s * p reads p computed in f16 from C clamped to 65504, as without the mean (a Convert
// of p computed in f32 would give inf for |a| above 0.66, and s * inf NaN for s = 0)
shared_ptr<Model> getWeightOfLargeConstantModel(bool marked, bool converted) {
    const auto type = converted ? element::f16 : element::f32;
    auto x = make_shared<Parameter>(type, PartialShape{2, 16, 8});
    auto a = make_shared<Parameter>(type, PartialShape{2, 16, 1});
    auto scale = make_shared<Parameter>(type, PartialShape{2, 16, 1});
    auto s = make_shared<Parameter>(type, PartialShape{2, 16, 1});
    const auto to_f32 = [&](const Output<Node>& value) -> Output<Node> {
        return converted ? make_shared<Convert>(value, element::f32)->output(0) : value;
    };
    auto c = Constant::create(type, Shape{}, {converted ? 65504.0f : 100000.0f});
    auto p = make_shared<Multiply>(a, c);
    auto c_mean = marked || converted ? Constant::create(element::f32, Shape{}, {100000.0f}) : c;
    auto p_mean = marked || converted ? make_shared<Multiply>(to_f32(a), c_mean) : p;
    auto w = make_shared<Multiply>(p_mean, to_f32(scale));
    auto weighted = make_shared<Multiply>(to_f32(x), w);
    auto sum = make_shared<ReduceSum>(weighted, Constant::create(element::i64, Shape{1}, {1}), false);
    auto count = make_shared<ReduceSum>(w, Constant::create(element::i64, Shape{1}, {1}), false);
    auto mean = make_shared<Divide>(sum, count);
    auto classifier = make_shared<Relu>(converted ? make_shared<Convert>(mean, element::f16)->output(0) : mean);
    auto side = make_shared<Multiply>(s, p);
    if (marked) {
        for (const auto& node : NodeVector{c_mean, p_mean, w, weighted, sum, count, mean}) {
            disable_conversion(node, element::f16);
        }
    }
    return make_shared<Model>(OutputVector{classifier, side}, ParameterVector{x, a, scale, s});
}

}  // namespace

// p also feeds s * p: the side branch reads p computed in f16 from C clamped to 65504, as without the mean
// (CONST_VALUES checks the clamp, which the comparison ignores otherwise)
TEST_F(ConvertPrecisionMaskedMeanTest, WeightOfLargeConstantKeepsSideBranch) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    model = getWeightOfLargeConstantModel(false, false);
    model_ref = getWeightOfLargeConstantModel(false, true);
}

// p also feeds s * p: the mean reads a copy of p and of C, s * p reads the originals (CONSUMERS_COUNT checks that the
// side branch is not rewired to the copies, which the comparison ignores otherwise)
TEST_F(MarkSumDivCountTest, WeightOfLargeConstantIsCopied) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    model = getWeightOfLargeConstantModel(false, false);
    model_ref = getWeightOfLargeConstantModel(true, false);
}

namespace {

// sum(hidden * C, 1) / sum(mask, 1) with C = 100000, and s * (hidden * C) as another output. With marked, the reference
// marks of MarkSumDivCount: the sum reads a copy of the product reading a copy of C. With converted, the reference
// after ConvertPrecision(f32 -> f16): s * p reads p computed in f16 from C clamped to 65504, as without the mean
shared_ptr<Model> getProductOfLargeConstantModel(bool marked, bool converted) {
    const auto type = converted ? element::f16 : element::f32;
    auto hidden = make_shared<Parameter>(type, PartialShape{2, 16, 8});
    auto mask = make_shared<Parameter>(type, PartialShape{2, 16, 1});
    auto s = make_shared<Parameter>(type, PartialShape{2, 16, 8});
    const auto to_f32 = [&](const Output<Node>& value) -> Output<Node> {
        return converted ? make_shared<Convert>(value, element::f32)->output(0) : value;
    };
    auto c = Constant::create(type, Shape{}, {converted ? 65504.0f : 100000.0f});
    auto p = make_shared<Multiply>(hidden, c);
    auto c_mean = marked || converted ? Constant::create(element::f32, Shape{}, {100000.0f}) : c;
    auto p_mean = marked || converted ? make_shared<Multiply>(to_f32(hidden), c_mean) : p;
    auto sum = make_shared<ReduceSum>(p_mean, Constant::create(element::i64, Shape{1}, {1}), false);
    auto count = make_shared<ReduceSum>(to_f32(mask), Constant::create(element::i64, Shape{1}, {1}), false);
    auto mean = make_shared<Divide>(sum, count);
    auto classifier = make_shared<Relu>(converted ? make_shared<Convert>(mean, element::f16)->output(0) : mean);
    auto side = make_shared<Multiply>(s, p);
    if (marked) {
        for (const auto& node : NodeVector{c_mean, p_mean, sum, count, mean}) {
            disable_conversion(node, element::f16);
        }
    }
    return make_shared<Model>(OutputVector{classifier, side}, ParameterVector{hidden, mask, s});
}

}  // namespace

// the summed product also feeds s * p: the sum reads a copy of the product and of C, s * p reads the originals
// (CONSUMERS_COUNT checks that s * p is not rewired to the copies)
TEST_F(MarkSumDivCountTest, ProductOfLargeConstantIsCopied) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    model = getProductOfLargeConstantModel(false, false);
    model_ref = getProductOfLargeConstantModel(true, false);
}

// the summed product also feeds s * p: s * p reads hidden * 65504 computed in f16 as without the mean, not inf from the
// fp32 product (CONST_VALUES checks the clamp); the mean reads hidden * 100000 computed in f32
TEST_F(ConvertPrecisionMaskedMeanTest, ProductOfLargeConstantKeepsSideBranch) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    model = getProductOfLargeConstantModel(false, false);
    model_ref = getProductOfLargeConstantModel(false, true);
}

namespace {

// Relu(x.sum(1) * c) or Relu(x.sum(1) / c), with another consumer of c when shared; the Relu is an unmarked consumer of
// the mean, as a classifier in a model
shared_ptr<Model> getMeanByConstantModel(bool divide, float value, bool shared) {
    auto hidden = make_shared<Parameter>(element::f32, PartialShape{2, -1, 8});
    auto sum = make_shared<ReduceSum>(hidden, Constant::create(element::i64, Shape{1}, {1}), false);
    auto constant = Constant::create(element::f32, Shape{}, {value});
    shared_ptr<Node> mean;
    if (divide) {
        mean = make_shared<Divide>(sum, constant);
    } else {
        mean = make_shared<Multiply>(sum, constant);
    }
    OutputVector outputs{make_shared<Relu>(mean)};
    if (shared) {
        outputs.push_back(make_shared<Multiply>(hidden, constant));
    }
    return make_shared<Model>(outputs, ParameterVector{hidden});
}

// getMeanByConstantModel after ConvertPrecision(f32 -> f16) with precision sensitive nodes kept in f32: the sum and the
// mean read the input through a Convert to f32 and c in f32, the Relu reads the mean through a Convert to f16; the
// other consumer of c reads c compressed to f16 as without the mean, clamped to the f16 range (a runtime Convert
// would give inf above 65504), and the mean reads an f32 copy of c
shared_ptr<Model> getMeanByConstantModelRef(bool divide, float value, bool shared) {
    auto hidden = make_shared<Parameter>(element::f16, PartialShape{2, -1, 8});
    auto sum = make_shared<ReduceSum>(make_shared<Convert>(hidden, element::f32),
                                      Constant::create(element::i64, Shape{1}, {1}),
                                      false);
    auto constant = Constant::create(element::f32, Shape{}, {value});
    shared_ptr<Node> mean;
    if (divide) {
        mean = make_shared<Divide>(sum, constant);
    } else {
        mean = make_shared<Multiply>(sum, constant);
    }
    OutputVector outputs{make_shared<Relu>(make_shared<Convert>(mean, element::f16))};
    if (shared) {
        outputs.push_back(
            make_shared<Multiply>(hidden, Constant::create(element::f16, Shape{}, {std::min(value, 65504.0f)})));
    }
    return make_shared<Model>(outputs, ParameterVector{hidden});
}

// The comparator checks f32 Constants with an absolute tolerance of 1e-4, which a small 1 / L converted to 0 would
// pass: the f32 Constant read by the mean is also checked for its exact value.
class ConvertPrecisionMeanConstantTest : public TransformationTestsF {
public:
    ConvertPrecisionMeanConstantTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      type_to_fuse_map{},
                                                      true);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        const auto relu = model->get_results()[0]->get_input_node_ptr(0);
        const auto mean = relu->get_input_node_ptr(0)->get_input_node_shared_ptr(0);
        const auto constant = as_type_ptr<Constant>(mean->get_input_node_shared_ptr(1));
        ASSERT_NE(constant, nullptr);
        EXPECT_EQ(constant->cast_vector<float>(), vector<float>{value});
    }

protected:
    void set_models(bool divide, float constant_value, bool shared) {
        value = constant_value;
        model = getMeanByConstantModel(divide, value, shared);
        model_ref = getMeanByConstantModelRef(divide, value, shared);
    }

private:
    float value = 0.0f;
};

}  // namespace

// 1 / 2^26 rounds to 0 in f16: the mean would be 0
TEST_F(ConvertPrecisionMeanConstantTest, InverseLengthBelowF16Range) {
    set_models(false, 1.0f / 67108864, false);
}

// 1 / 30000 is subnormal in f16 (from L = 16385)
TEST_F(ConvertPrecisionMeanConstantTest, SubnormalInverseLength) {
    set_models(false, 1.0f / 30000, false);
}

// 100000 is clamped to 65504 in f16: the mean would be 1.5 times too large
TEST_F(ConvertPrecisionMeanConstantTest, StaticDivisorAboveF16Range) {
    set_models(true, 100000.0f, false);
}

// c also read by an unmarked node: the mean reads it in f32, the other node in f16 as without the mean
TEST_F(ConvertPrecisionMeanConstantTest, SharedInverseLength) {
    set_models(false, 1.0f / 30000, true);
}

// c = 100000 also read by hidden * c: hidden * c reads 65504 as without the mean, not inf (0 * inf would be NaN)
TEST_F(ConvertPrecisionMeanConstantTest, SharedStaticDivisorAboveF16Range) {
    set_models(true, 100000.0f, true);
}
