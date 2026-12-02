// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"

#include <gtest/gtest.h>

#include <optional>
#include <utility>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/precision_sensitive_attribute.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

using namespace testing;
using namespace ov;
using namespace std;
using namespace ov::opset10;

TEST_F(TransformationTestsF, align_mixed_fp16_fp32_1) {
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

        pass::Manager manager;
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto convert_to_f32_1 = make_shared<Convert>(input_1, element::f32);
        auto exp_1 = make_shared<Exp>(convert_to_f32_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto convert_to_f16_1 = make_shared<Convert>(mul_1, element::f32);
        auto matmul_1 = make_shared<MatMul>(convert_to_f16_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }
}

TEST_F(TransformationTestsF, align_mixed_fp16_fp32_2) {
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

        pass::Manager manager;
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();

        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto convert_to_f32_1 = make_shared<Convert>(input_1, element::f32);
        auto exp_1 = make_shared<Exp>(convert_to_f32_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto unsqueeze_axes = Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<Unsqueeze>(exp_1, unsqueeze_axes);
        auto reduce_sum_1 = make_shared<ReduceSum>(unsqueeze_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(reduce_sum_1, factor_const_decompressed);
        auto convert_to_f16_1 = make_shared<Convert>(mul_1, element::f32);
        auto matmul_1 = make_shared<MatMul>(convert_to_f16_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }
}

TEST_F(TransformationTestsF, align_mixed_fp16_fp32_3) {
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

        pass::Manager manager;
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto convert_to_f32_1 = make_shared<Convert>(input_1, element::f32);
        auto exp_1 = make_shared<Exp>(convert_to_f32_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});

        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);
        auto addition_const = Constant::create(element::f32, Shape{1}, {0.1f});
        auto add_1 = make_shared<Add>(reduce_sum_1, addition_const);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<Multiply>(add_1, factor_const_decompressed);
        auto convert_to_f16_1 = make_shared<Convert>(mul_1, element::f32);
        auto matmul_1 = make_shared<MatMul>(convert_to_f16_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }
}

TEST_F(TransformationTestsF, align_mixed_fp16_fp32_with_rand_uniform) {
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<Exp>(input_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);

        auto out_shape = Constant::create(element::i64, Shape{3}, {1, 3, 224});
        auto minval = Constant::create(element::f32, Shape{}, {1});
        auto maxval = Constant::create(element::f32, Shape{}, {10});
        auto rand_uniform = make_shared<RandomUniform>(out_shape, minval, maxval, element::f32);
        auto rand_uniform_add_factor = make_shared<Add>(rand_uniform, factor_const_decompressed);

        auto mul_1 = make_shared<Multiply>(reduce_sum_1, rand_uniform_add_factor);
        auto matmul_1 = make_shared<MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        pass::Manager manager;
        manager.register_pass<pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<pass::AlignMixedFP32FP16Types>();
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto convert_to_f32_1 = make_shared<Convert>(input_1, element::f32);
        auto exp_1 = make_shared<Exp>(convert_to_f32_1);
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<ReduceSum>(exp_1, reduction_axes);

        auto factor_const = Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<Convert>(factor_const, element::f32);

        auto out_shape = Constant::create(element::i64, Shape{3}, {1, 3, 224});
        auto minval = Constant::create(element::f32, Shape{}, {1});
        auto maxval = Constant::create(element::f32, Shape{}, {10});
        auto rand_uniform = make_shared<RandomUniform>(out_shape, minval, maxval, element::f32);
        auto rand_uniform_add_factor = make_shared<Add>(rand_uniform, factor_const_decompressed);

        auto mul_1 = make_shared<Multiply>(reduce_sum_1, rand_uniform_add_factor);
        auto convert_to_f16_1 = make_shared<Convert>(mul_1, element::f32);
        auto matmul_1 = make_shared<MatMul>(convert_to_f16_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }
}

namespace {

// The two forms of the "kept in f32" mark: the (f32, f16) one, node-local, and disable_conversion(node, f16), which
// MarkSugraphsToKeepInMixedPrecision propagates
enum class KeptMark { NodeLocal, Propagated };

void mark_kept(const shared_ptr<Node>& node, KeptMark mark) {
    if (mark == KeptMark::NodeLocal) {
        disable_conversion(node, element::f32, element::f16);
    } else {
        disable_conversion(node, element::f16);
    }
}

DisabledPrecisionMap disabled_conversions_of_node(const shared_ptr<Node>& node) {
    const auto& rt_info = node->get_rt_info();
    const auto it = rt_info.find(DisablePrecisionConversion::get_type_info_static());
    return it == rt_info.end() ? DisabledPrecisionMap{}
                               : it->second.as<DisablePrecisionConversion>().m_disabled_precisions;
}

// The exact marks of a node: only the given form, or none
void expect_kept_mark(const shared_ptr<Node>& node, const std::optional<KeptMark>& mark) {
    DisabledPrecisionMap expected;
    if (mark == KeptMark::NodeLocal) {
        expected[element::f32].insert(element::f16);
    } else if (mark == KeptMark::Propagated) {
        expected[element::dynamic].insert(element::f16);
    }
    EXPECT_EQ(disabled_conversions_of_node(node), expected) << node;
}

void run_align(const shared_ptr<Model>& model) {
    pass::Manager manager;
    manager.register_pass<pass::AlignMixedFP32FP16Types>();
    manager.run_passes(model);
}

void expect_same_graph(const shared_ptr<Model>& model, const shared_ptr<Model>& model_ref) {
    const auto res =
        FunctionsComparator::with_default().enable(FunctionsComparator::PRECISIONS).compare(model, model_ref);
    EXPECT_TRUE(res.valid) << res.message;
}

shared_ptr<Convert> producing_convert(const Input<Node>& input) {
    return as_type_ptr<Convert>(input.get_source_output().get_node_shared_ptr());
}

class AlignMixedFP32FP16TypesKeptMarkTest : public testing::TestWithParam<KeptMark> {
public:
    static string getTestCaseName(const testing::TestParamInfo<KeptMark>& info) {
        return info.param == KeptMark::NodeLocal ? "NodeLocal" : "Propagated";
    }
};

}  // namespace

// A kept node gets a Convert in front of it, with the same mark form as the node (so that the Convert in front of a
// node with the node-local form is not propagated by a later MarkSugraphsToKeepInMixedPrecision either), and an
// unmarked Convert after it, which ConvertPrecision turns into an f32 -> f16 one.
TEST_P(AlignMixedFP32FP16TypesKeptMarkTest, InsertsConvertsAroundKeptNode) {
    const auto mark = GetParam();
    auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
    auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
    auto exp = make_shared<Exp>(input_1);
    mark_kept(exp, mark);
    auto matmul = make_shared<MatMul>(exp, input_2);
    auto model = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    run_align(model);

    auto ref_input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
    auto ref_input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
    auto ref_exp = make_shared<Exp>(make_shared<Convert>(ref_input_1, element::f32));
    auto ref_matmul = make_shared<MatMul>(make_shared<Convert>(ref_exp, element::f32), ref_input_2);
    expect_same_graph(model, make_shared<Model>(OutputVector{ref_matmul}, ParameterVector{ref_input_1, ref_input_2}));

    const auto before = producing_convert(exp->input(0));
    ASSERT_NE(before, nullptr);
    expect_kept_mark(before, mark);
    EXPECT_TRUE(pass::constant_folding_is_disabled(before));
    const auto after = producing_convert(matmul->input(0));
    ASSERT_NE(after, nullptr);
    expect_kept_mark(after, std::nullopt);
    EXPECT_TRUE(pass::constant_folding_is_disabled(after));
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         AlignMixedFP32FP16TypesKeptMarkTest,
                         testing::Values(KeptMark::NodeLocal, KeptMark::Propagated),
                         AlignMixedFP32FP16TypesKeptMarkTest::getTestCaseName);

// Adjacent nodes kept with the two mark forms, in either order: no Convert between them.
TEST(TransformationTests, AlignMixedFP32FP16TypesNoConvertBetweenKeptForms) {
    for (const auto& [first_mark, second_mark] : {std::make_pair(KeptMark::Propagated, KeptMark::NodeLocal),
                                                  std::make_pair(KeptMark::NodeLocal, KeptMark::Propagated)}) {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        auto exp = make_shared<Exp>(input_1);
        mark_kept(exp, first_mark);
        auto sqrt = make_shared<Sqrt>(exp);
        mark_kept(sqrt, second_mark);
        auto matmul = make_shared<MatMul>(sqrt, input_2);
        auto model = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
        run_align(model);

        auto ref_input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        auto ref_input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        auto ref_sqrt = make_shared<Sqrt>(make_shared<Exp>(make_shared<Convert>(ref_input_1, element::f32)));
        auto ref_matmul = make_shared<MatMul>(make_shared<Convert>(ref_sqrt, element::f32), ref_input_2);
        expect_same_graph(model,
                          make_shared<Model>(OutputVector{ref_matmul}, ParameterVector{ref_input_1, ref_input_2}));
        EXPECT_EQ(sqrt->get_input_node_shared_ptr(0), exp);
        const auto before = producing_convert(exp->input(0));
        ASSERT_NE(before, nullptr);
        expect_kept_mark(before, first_mark);
    }
}

// A consumer input that is precision sensitive reads the kept node directly, for the node-local form too.
TEST(TransformationTests, AlignMixedFP32FP16TypesNoConvertBeforePrecisionSensitiveInput) {
    auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
    auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 8});
    auto exp = make_shared<Exp>(input_1);
    mark_kept(exp, KeptMark::NodeLocal);
    auto multiply = make_shared<Multiply>(input_2, exp);
    mark_as_precision_sensitive(multiply->input(1));
    auto model = make_shared<Model>(OutputVector{multiply}, ParameterVector{input_1, input_2});
    run_align(model);

    EXPECT_EQ(multiply->get_input_node_shared_ptr(1), exp);
    EXPECT_EQ(multiply->get_input_node_shared_ptr(0), input_2);
}
