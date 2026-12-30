// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/normalize_l2_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

TEST_F(TransformationTestsF, NormalizeL2FusionWithMax) {
    const float eps_value = 0.000099f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(3));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{}, {eps_value});
        auto max = std::make_shared<opset4::Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<opset4::Sqrt>(max);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});
        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(3));
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto normalize_l2 = std::make_shared<opset4::NormalizeL2>(input, axes_const, eps_value, op::EpsMode::MAX);

        model_ref = std::make_shared<ov::Model>(OutputVector{normalize_l2}, ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithMaxIncorrectExp) {
    const float eps_value = 0.0009f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(2));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {3.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{1}, {0});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{}, {eps_value});
        auto max = std::make_shared<opset4::Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<opset4::Sqrt>(max);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});

        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithMaxIncorrectEpsValueShape) {
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(2));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{1}, {0});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{2}, {1, 2});
        auto max = std::make_shared<opset4::Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<opset4::Sqrt>(max);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});

        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithAdd) {
    const float eps_value = 0.000099f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(3));
        auto exp = opset4::Constant::create(element::f32, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<opset4::Add>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<opset4::Sqrt>(add);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});

        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(3));
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto normalize_l2 = std::make_shared<opset4::NormalizeL2>(input, axes_const, eps_value, op::EpsMode::ADD);

        model_ref = std::make_shared<ov::Model>(OutputVector{normalize_l2}, ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithAddIncorrectExp) {
    const float eps_value = 0.0009f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(2));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {1.9f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{}, {eps_value});
        auto add = std::make_shared<opset4::Add>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<opset4::Sqrt>(add);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});
        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithAddIncorrectEpsValueShape) {
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(4));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{1}, {0});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{2}, {1, 2});
        auto add = std::make_shared<opset4::Add>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<opset4::Sqrt>(add);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});
        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithMaxMul) {
    const float eps_value = 0.000099f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 2, 3});
        auto exp = opset4::Constant::create(element::f16, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{}, {eps_value});
        auto max = std::make_shared<opset4::Maximum>(reduce_sum, eps_const);
        auto power_const = opset4::Constant::create(element::f16, Shape{}, {-0.5f});
        auto unsqrt = std::make_shared<opset8::Power>(max, power_const);
        auto mul = std::make_shared<opset4::Multiply>(input, unsqrt);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});
        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 2, 3});
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto normalize_l2 = std::make_shared<opset4::NormalizeL2>(input, axes_const, eps_value, op::EpsMode::MAX);

        model_ref = std::make_shared<ov::Model>(OutputVector{normalize_l2}, ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithMaxMulIncorrectSecondExp) {
    const float eps_value = 0.000099f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(3));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{}, {eps_value});
        auto max = std::make_shared<opset4::Maximum>(reduce_sum, eps_const);
        auto power_const = opset4::Constant::create(element::f16, Shape{}, {-0.6f});
        auto unsqrt = std::make_shared<opset8::Power>(max, power_const);
        auto mul = std::make_shared<opset4::Multiply>(input, unsqrt);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithMaxSqrtAsPower) {
    const float eps_value = 0.000099f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(3));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{}, {eps_value});
        auto max = std::make_shared<opset4::Maximum>(reduce_sum, eps_const);
        auto sqrt_exp = opset4::Constant::create(element::f16, Shape{}, {0.5f});
        auto sqrt = std::make_shared<opset4::Power>(max, sqrt_exp);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});
        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(3));
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto normalize_l2 = std::make_shared<opset4::NormalizeL2>(input, axes_const, eps_value, op::EpsMode::MAX);

        model_ref = std::make_shared<ov::Model>(OutputVector{normalize_l2}, ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, NormalizeL2FusionWithMaxSqrtAsPowerIncorrectPowerExp) {
    const float eps_value = 0.0009f;
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(3));
        auto exp = opset4::Constant::create(element::f16, Shape{}, {2.f});
        auto pow = std::make_shared<opset4::Power>(input, exp);
        auto axes_const = opset4::Constant::create(element::i64, Shape{2}, {0, 1});
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes_const);
        auto eps_const = opset4::Constant::create(element::f16, Shape{}, {eps_value});
        auto max = std::make_shared<opset4::Maximum>(reduce_sum, eps_const);
        auto sqrt_exp = opset4::Constant::create(element::f16, Shape{}, {0.9f});
        auto sqrt = std::make_shared<opset4::Power>(max, sqrt_exp);
        auto divide = std::make_shared<opset4::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{input});

        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }
}

namespace {
// Builds either x / sqrt(max(ReduceSum(x^2, axes), eps)) or x * pow(add(ReduceSum(x^2, axes), eps), -0.5)
std::shared_ptr<ov::Model> make_normalize_l2_subgraph(const PartialShape& data_shape,
                                                      const std::vector<int64_t>& axes,
                                                      bool keep_dims,
                                                      const Shape& eps_shape = Shape{},
                                                      bool mul_add_form = false) {
    auto input = std::make_shared<opset8::Parameter>(element::f32, data_shape);
    auto exp = opset8::Constant::create(element::f32, Shape{}, {2.f});
    auto pow = std::make_shared<opset8::Power>(input, exp);
    auto axes_const = opset8::Constant::create(element::i64, Shape{axes.size()}, axes);
    auto reduce_sum = std::make_shared<opset8::ReduceSum>(pow, axes_const, keep_dims);
    auto eps_const = opset8::Constant::create(element::f32, eps_shape, {0.001f});
    std::shared_ptr<Node> result;
    if (mul_add_form) {
        auto add = std::make_shared<opset8::Add>(reduce_sum, eps_const);
        auto neg_half = opset8::Constant::create(element::f32, Shape{}, {-0.5f});
        auto rsqrt = std::make_shared<opset8::Power>(add, neg_half);
        result = std::make_shared<opset8::Multiply>(input, rsqrt);
    } else {
        auto max = std::make_shared<opset8::Maximum>(reduce_sum, eps_const);
        auto sqrt = std::make_shared<opset8::Sqrt>(max);
        result = std::make_shared<opset8::Divide>(input, sqrt);
    }
    return std::make_shared<ov::Model>(OutputVector{result}, ParameterVector{input});
}

std::shared_ptr<ov::Model> make_normalize_l2_ref(const PartialShape& data_shape,
                                                 const std::vector<int64_t>& axes,
                                                 op::EpsMode eps_mode) {
    auto input = std::make_shared<opset8::Parameter>(element::f32, data_shape);
    auto axes_const = opset8::Constant::create(element::i64, Shape{axes.size()}, axes);
    auto normalize_l2 = std::make_shared<opset8::NormalizeL2>(input, axes_const, 0.001f, eps_mode);
    return std::make_shared<ov::Model>(OutputVector{normalize_l2}, ParameterVector{input});
}
}  // namespace

class NormalizeL2FusionShapeTest : public TransformationTestsF {
protected:
    // The subgraph must be replaced by an equivalent NormalizeL2 (same axes, eps and eps mode).
    void expect_fused(const PartialShape& data_shape,
                      const std::vector<int64_t>& axes,
                      bool keep_dims,
                      bool mul_add_form = false) {
        model = make_normalize_l2_subgraph(data_shape, axes, keep_dims, Shape{}, mul_add_form);
        manager.register_pass<ov::pass::NormalizeL2Fusion>();
        model_ref = make_normalize_l2_ref(data_shape, axes, mul_add_form ? op::EpsMode::ADD : op::EpsMode::MAX);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

    // Without model_ref the fixture checks that the model is left unchanged.
    void expect_not_fused(const PartialShape& data_shape,
                          const std::vector<int64_t>& axes,
                          bool keep_dims,
                          const Shape& eps_shape = Shape{},
                          bool mul_add_form = false) {
        model = make_normalize_l2_subgraph(data_shape, axes, keep_dims, eps_shape, mul_add_form);
        manager.register_pass<ov::pass::NormalizeL2Fusion>();
    }
};

TEST_F(NormalizeL2FusionShapeTest, KeepDimsStaticShape) {
    expect_fused({2, 3, 4}, {1, 2}, true);
}

TEST_F(NormalizeL2FusionShapeTest, KeepDimsDynamicBatch) {
    expect_fused({-1, 3, 4}, {1, 2}, true);
}

TEST_F(NormalizeL2FusionShapeTest, KeepDimsMulAddForm) {
    expect_fused({2, 3, 4}, {1}, true, true);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsLeadingAxes) {
    expect_fused({2, 3, 4}, {0, 1}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsLeadingAxesDynamicDims) {
    expect_fused({-1, -1, 4}, {0, 1}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsLeadingAxesUnsorted) {
    expect_fused({2, 3, 4}, {1, 0}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsLeadingNegativeAxes) {
    expect_fused({2, 3, 4}, {-3, -2}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsLeadingAxisMulAddForm) {
    expect_fused({2, 3, 4}, {0}, false, true);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsReportedShapeNotFused) {
    // x:[A,1,C] reduced over axis 2 without keep_dims gives [A,1], so Divide broadcasts the output to [A,A,C],
    // while NormalizeL2 would output [A,1,C].
    expect_not_fused({4, 1, 3}, {2}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsTrailingAxisNotFused) {
    // Reduced tensor [N] would broadcast against the last dimension of [N, N]: not equivalent to NormalizeL2.
    expect_not_fused({4, 4}, {1}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsNegativeTrailingAxisNotFused) {
    expect_not_fused({4, 4}, {-1}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsNonContiguousAxesNotFused) {
    // axes {0, 2} on [3,3,3] reduce to [3], which broadcasts against the last dimension.
    expect_not_fused({3, 3, 3}, {0, 2}, false);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsTrailingAxisMulAddFormNotFused) {
    expect_not_fused({4, 4}, {1}, false, Shape{}, true);
}

TEST_F(NormalizeL2FusionShapeTest, NoKeepDimsBroadcastToLargerShapeNotFused) {
    // data [3, 3] reduced over leading axis 0 without keep_dims gives [3]; with eps [1, 1, 1] the Divide
    // output is [1, 3, 3] (rank 3), while NormalizeL2 would output the data shape [3, 3].
    expect_not_fused({3, 3}, {0}, false, Shape{1, 1, 1});
}

TEST_F(NormalizeL2FusionShapeTest, KeepDimsHighRankEpsNotFused) {
    expect_not_fused({3, 4}, {1}, true, Shape{1, 1, 1});
}

TEST_F(NormalizeL2FusionShapeTest, DynamicRankNotFused) {
    expect_not_fused(PartialShape::dynamic(), {1}, true);
}
