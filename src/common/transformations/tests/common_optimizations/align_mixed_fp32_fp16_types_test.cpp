// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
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

KeptMark other_mark(KeptMark mark) {
    return mark == KeptMark::NodeLocal ? KeptMark::Propagated : KeptMark::NodeLocal;
}

DisabledPrecisionMap disabled_conversions_of(const shared_ptr<Node>& node) {
    const auto& rt_info = node->get_rt_info();
    const auto it = rt_info.find(DisablePrecisionConversion::get_type_info_static());
    return it == rt_info.end() ? DisabledPrecisionMap{}
                               : it->second.as<DisablePrecisionConversion>().m_disabled_precisions;
}

// The comparator checks the presence of the rt_info keys of the reference only (DisablePrecisionConversion and
// DisableConstantFolding have no equality), and the names of the nodes feeding the Results only: the disabled
// conversions and constant folding are compared both ways, node by node, and so are the friendly names set on the
// reference.
// The pass runs runs() times against the same reference: a second run must not change the model.
class AlignMixedFP32FP16TypesMarksTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        for (size_t i = 0; i < runs(); ++i) {
            manager.register_pass<pass::AlignMixedFP32FP16Types>();
        }
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        const auto ops = model->get_ordered_ops();
        const auto ref_ops = model_ref->get_ordered_ops();
        ASSERT_EQ(ops.size(), ref_ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            EXPECT_EQ(disabled_conversions_of(ops[i]), disabled_conversions_of(ref_ops[i])) << *ops[i];
            EXPECT_EQ(pass::constant_folding_is_disabled(ops[i]), pass::constant_folding_is_disabled(ref_ops[i]))
                << *ops[i];
            // a friendly name that is set differs from the unique name (as in UniqueNamesHolder::init_names)
            if (ref_ops[i]->get_friendly_name() != ref_ops[i]->get_name()) {
                EXPECT_EQ(ops[i]->get_friendly_name(), ref_ops[i]->get_friendly_name());
            }
        }
    }

protected:
    virtual size_t runs() const = 0;
};

class AlignMixedFP32FP16TypesRunsTest : public AlignMixedFP32FP16TypesMarksTest, public WithParamInterface<size_t> {
public:
    static string getTestCaseName(const testing::TestParamInfo<size_t>& info) {
        return "runs=" + to_string(info.param);
    }

protected:
    size_t runs() const override {
        return GetParam();
    }
};

using KeptMarkParams = tuple<KeptMark, size_t>;

class AlignMixedFP32FP16TypesKeptMarkTest : public AlignMixedFP32FP16TypesMarksTest,
                                            public WithParamInterface<KeptMarkParams> {
public:
    static string getTestCaseName(const testing::TestParamInfo<KeptMarkParams>& info) {
        const auto& [mark, runs] = info.param;
        return string(mark == KeptMark::NodeLocal ? "NodeLocal" : "Propagated") + "_runs=" + to_string(runs);
    }

protected:
    size_t runs() const override {
        return get<1>(GetParam());
    }
};

}  // namespace

// A kept node gets a Convert in front of it, with the same mark form as the node (so that the Convert in front of a
// node with the node-local form is not propagated by a later MarkSugraphsToKeepInMixedPrecision either), and an
// unmarked Convert after it, which ConvertPrecision turns into an f32 -> f16 one.
TEST_P(AlignMixedFP32FP16TypesKeptMarkTest, InsertsConvertsAroundKeptNode) {
    const auto mark = get<0>(GetParam());
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto exp = make_shared<Exp>(input_1);
        exp->set_friendly_name("exp");
        mark_kept(exp, mark);
        auto matmul = make_shared<MatMul>(exp, input_2);
        matmul->set_friendly_name("matmul");
        model = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto before = make_shared<Convert>(input_1, element::f32);
        before->set_friendly_name("input_1_decompressed_to_f32");
        mark_kept(before, mark);
        pass::disable_constant_folding(before);
        auto exp = make_shared<Exp>(before);
        exp->set_friendly_name("exp");
        mark_kept(exp, mark);
        auto after = make_shared<Convert>(exp, element::f32);
        after->set_friendly_name("exp_compressed_to_f16");
        pass::disable_constant_folding(after);
        auto matmul = make_shared<MatMul>(after, input_2);
        matmul->set_friendly_name("matmul");
        model_ref = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
}

// Adjacent nodes kept with the two mark forms, in either order (the parameter is the form of the first one): no
// Convert between them.
TEST_P(AlignMixedFP32FP16TypesKeptMarkTest, NoConvertBetweenKeptForms) {
    const auto first_mark = get<0>(GetParam());
    const auto second_mark = other_mark(first_mark);
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto exp = make_shared<Exp>(input_1);
        exp->set_friendly_name("exp");
        mark_kept(exp, first_mark);
        auto sqrt = make_shared<Sqrt>(exp);
        sqrt->set_friendly_name("sqrt");
        mark_kept(sqrt, second_mark);
        auto matmul = make_shared<MatMul>(sqrt, input_2);
        matmul->set_friendly_name("matmul");
        model = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto before = make_shared<Convert>(input_1, element::f32);
        before->set_friendly_name("input_1_decompressed_to_f32");
        mark_kept(before, first_mark);
        pass::disable_constant_folding(before);
        auto exp = make_shared<Exp>(before);
        exp->set_friendly_name("exp");
        mark_kept(exp, first_mark);
        auto sqrt = make_shared<Sqrt>(exp);
        sqrt->set_friendly_name("sqrt");
        mark_kept(sqrt, second_mark);
        auto after = make_shared<Convert>(sqrt, element::f32);
        after->set_friendly_name("sqrt_compressed_to_f16");
        pass::disable_constant_folding(after);
        auto matmul = make_shared<MatMul>(after, input_2);
        matmul->set_friendly_name("matmul");
        model_ref = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
}

// A kept node shares its producer with an unkept node and has two unkept consumers: the unkept node reads the producer
// directly, and each unkept consumer input reads the kept node through its own Convert.
TEST_P(AlignMixedFP32FP16TypesKeptMarkTest, InsertsConvertsAroundKeptNodeWithSharedProducerAndConsumers) {
    const auto mark = get<0>(GetParam());
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_2->set_friendly_name("input_2");
        auto exp = make_shared<Exp>(input_1);
        exp->set_friendly_name("exp");
        mark_kept(exp, mark);
        auto relu = make_shared<Relu>(input_1);
        relu->set_friendly_name("relu");
        auto add = make_shared<Add>(exp, relu);
        add->set_friendly_name("add");
        auto multiply = make_shared<Multiply>(exp, input_2);
        multiply->set_friendly_name("multiply");
        model = make_shared<Model>(OutputVector{add, multiply}, ParameterVector{input_1, input_2});
    }
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_2->set_friendly_name("input_2");
        auto before = make_shared<Convert>(input_1, element::f32);
        before->set_friendly_name("input_1_decompressed_to_f32");
        mark_kept(before, mark);
        pass::disable_constant_folding(before);
        auto exp = make_shared<Exp>(before);
        exp->set_friendly_name("exp");
        mark_kept(exp, mark);
        auto relu = make_shared<Relu>(input_1);
        relu->set_friendly_name("relu");
        // the order of the consumers, hence of the name suffixes of the two Converts, is not fixed: names not checked
        auto after_add = make_shared<Convert>(exp, element::f32);
        pass::disable_constant_folding(after_add);
        auto add = make_shared<Add>(after_add, relu);
        add->set_friendly_name("add");
        auto after_multiply = make_shared<Convert>(exp, element::f32);
        pass::disable_constant_folding(after_multiply);
        auto multiply = make_shared<Multiply>(after_multiply, input_2);
        multiply->set_friendly_name("multiply");
        model_ref = make_shared<Model>(OutputVector{add, multiply}, ParameterVector{input_1, input_2});
    }
}

// A Convert of the model (constant folding enabled, so not one this pass inserts) after a kept node is an ordinary
// consumer: it reads the kept node through an inserted Convert.
TEST_P(AlignMixedFP32FP16TypesKeptMarkTest, ReadsModelConvertAfterKeptNodeThroughConvert) {
    const auto mark = get<0>(GetParam());
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto exp = make_shared<Exp>(input_1);
        exp->set_friendly_name("exp");
        mark_kept(exp, mark);
        auto user = make_shared<Convert>(exp, element::f32);
        user->set_friendly_name("user");
        auto matmul = make_shared<MatMul>(user, input_2);
        matmul->set_friendly_name("matmul");
        model = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto before = make_shared<Convert>(input_1, element::f32);
        before->set_friendly_name("input_1_decompressed_to_f32");
        mark_kept(before, mark);
        pass::disable_constant_folding(before);
        auto exp = make_shared<Exp>(before);
        exp->set_friendly_name("exp");
        mark_kept(exp, mark);
        auto after = make_shared<Convert>(exp, element::f32);
        after->set_friendly_name("exp_compressed_to_f16");
        pass::disable_constant_folding(after);
        auto user = make_shared<Convert>(after, element::f32);
        user->set_friendly_name("user");
        auto matmul = make_shared<MatMul>(user, input_2);
        matmul->set_friendly_name("matmul");
        model_ref = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
}

// A kept f16 -> f32 Convert with constant folding disabled (e.g. a decompression Convert) changes the type, so it is
// not one this pass inserts: it gets a Convert in front of it like any kept node.
TEST_P(AlignMixedFP32FP16TypesKeptMarkTest, InsertsConvertBeforeKeptTypeChangingConvert) {
    const auto mark = get<0>(GetParam());
    {
        auto input_1 = make_shared<Parameter>(element::f16, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto decompress = make_shared<Convert>(input_1, element::f32);
        decompress->set_friendly_name("decompress");
        mark_kept(decompress, mark);
        pass::disable_constant_folding(decompress);
        auto matmul = make_shared<MatMul>(decompress, input_2);
        matmul->set_friendly_name("matmul");
        model = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
    {
        auto input_1 = make_shared<Parameter>(element::f16, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{8, 8});
        input_2->set_friendly_name("input_2");
        auto before = make_shared<Convert>(input_1, element::f16);
        before->set_friendly_name("input_1_decompressed_to_f32");
        mark_kept(before, mark);
        pass::disable_constant_folding(before);
        auto decompress = make_shared<Convert>(before, element::f32);
        decompress->set_friendly_name("decompress");
        mark_kept(decompress, mark);
        pass::disable_constant_folding(decompress);
        auto after = make_shared<Convert>(decompress, element::f32);
        after->set_friendly_name("decompress_compressed_to_f16");
        pass::disable_constant_folding(after);
        auto matmul = make_shared<MatMul>(after, input_2);
        matmul->set_friendly_name("matmul");
        model_ref = make_shared<Model>(OutputVector{matmul}, ParameterVector{input_1, input_2});
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         AlignMixedFP32FP16TypesKeptMarkTest,
                         testing::Combine(testing::Values(KeptMark::NodeLocal, KeptMark::Propagated),
                                          testing::Values(size_t{1}, size_t{2})),
                         AlignMixedFP32FP16TypesKeptMarkTest::getTestCaseName);

// A consumer input that is precision sensitive reads the kept node directly, for the node-local form too.
TEST_P(AlignMixedFP32FP16TypesRunsTest, NoConvertBeforePrecisionSensitiveInput) {
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_2->set_friendly_name("input_2");
        auto exp = make_shared<Exp>(input_1);
        exp->set_friendly_name("exp");
        mark_kept(exp, KeptMark::NodeLocal);
        auto multiply = make_shared<Multiply>(input_2, exp);
        multiply->set_friendly_name("multiply");
        mark_as_precision_sensitive(multiply->input(1));
        model = make_shared<Model>(OutputVector{multiply}, ParameterVector{input_1, input_2});
    }
    {
        auto input_1 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_1->set_friendly_name("input_1");
        auto input_2 = make_shared<Parameter>(element::f32, Shape{1, 8});
        input_2->set_friendly_name("input_2");
        auto before = make_shared<Convert>(input_1, element::f32);
        before->set_friendly_name("input_1_decompressed_to_f32");
        mark_kept(before, KeptMark::NodeLocal);
        pass::disable_constant_folding(before);
        auto exp = make_shared<Exp>(before);
        exp->set_friendly_name("exp");
        mark_kept(exp, KeptMark::NodeLocal);
        auto multiply = make_shared<Multiply>(input_2, exp);
        multiply->set_friendly_name("multiply");
        mark_as_precision_sensitive(multiply->input(1));
        model_ref = make_shared<Model>(OutputVector{multiply}, ParameterVector{input_1, input_2});
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         AlignMixedFP32FP16TypesRunsTest,
                         testing::Values(size_t{1}, size_t{2}),
                         AlignMixedFP32FP16TypesRunsTest::getTestCaseName);
