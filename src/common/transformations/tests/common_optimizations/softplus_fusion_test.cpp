// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/softplus_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

TEST_F(TransformationTestsF, SoftPlusFusing) {
    {
        auto input0 = std::make_shared<opset4::Parameter>(element::f32, Shape{3, 1, 2});
        auto exp = std::make_shared<opset4::Exp>(input0);
        auto input_const = opset4::Constant::create(element::f32, Shape{1}, {1.0});
        auto add = std::make_shared<opset4::Add>(exp, input_const);
        auto log = std::make_shared<opset4::Log>(add);

        model = std::make_shared<ov::Model>(OutputVector{log}, ParameterVector{input0});

        manager.register_pass<ov::pass::SoftPlusFusion>();
    }

    {
        auto data = std::make_shared<opset4::Parameter>(element::f32, Shape{3, 1, 2});
        auto softplus = std::make_shared<opset4::SoftPlus>(data);

        model_ref = std::make_shared<ov::Model>(OutputVector{softplus}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, SoftPlusFusingDynamic) {
    {
        auto input0 = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto exp = std::make_shared<opset4::Exp>(input0);
        auto input_const = opset4::Constant::create(element::f32, Shape{1}, {1.0});
        auto add = std::make_shared<opset4::Add>(exp, input_const);
        auto log = std::make_shared<opset4::Log>(add);

        model = std::make_shared<ov::Model>(OutputVector{log}, ParameterVector{input0});

        manager.register_pass<ov::pass::SoftPlusFusion>();
    }

    {
        auto data = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto softplus = std::make_shared<opset4::SoftPlus>(data);

        model_ref = std::make_shared<ov::Model>(OutputVector{softplus}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, SoftPlusFusingNegative) {
    {
        auto input0 = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto exp = std::make_shared<opset4::Exp>(input0);
        auto input_const = opset4::Constant::create(element::f32, Shape{1}, {-1.0});
        auto add = std::make_shared<opset4::Add>(exp, input_const);
        auto log = std::make_shared<opset4::Log>(add);

        model = std::make_shared<ov::Model>(OutputVector{log}, ParameterVector{input0});

        manager.register_pass<ov::pass::SoftPlusFusion>();
    }

    {
        auto input0 = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto exp = std::make_shared<opset4::Exp>(input0);
        auto input_const = opset4::Constant::create(element::f32, Shape{1}, {-1.0});
        auto add = std::make_shared<opset4::Add>(exp, input_const);
        auto log = std::make_shared<opset4::Log>(add);

        model_ref = std::make_shared<ov::Model>(OutputVector{log}, ParameterVector{input0});
    }
}

class SoftPlusFusionTests : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::SoftPlusFusion>();
    }
};

struct SoftPlusShapeCase {
    const char* name;
    PartialShape input_shape;
    Shape constant_shape;
    op::AutoBroadcastType broadcast;
    bool expect_fusion;
    bool swapped = false;
};

class SoftPlusShapeTests : public SoftPlusFusionTests, public WithParamInterface<SoftPlusShapeCase> {};

TEST_P(SoftPlusShapeTests, PreservesBroadcastShape) {
    const auto& params = GetParam();
    auto input = std::make_shared<opset4::Parameter>(element::f32, params.input_shape);
    auto exp = std::make_shared<opset4::Exp>(input);
    auto one = opset4::Constant::create(element::f32, params.constant_shape, {1.0});
    auto add = params.swapped ? std::make_shared<opset4::Add>(one, exp, params.broadcast)
                              : std::make_shared<opset4::Add>(exp, one, params.broadcast);
    auto log = std::make_shared<opset4::Log>(add);
    model = std::make_shared<ov::Model>(OutputVector{log}, ParameterVector{input});

    if (params.expect_fusion) {
        auto ref_input = std::make_shared<opset4::Parameter>(element::f32, params.input_shape);
        auto softplus = std::make_shared<opset4::SoftPlus>(ref_input);
        model_ref = std::make_shared<ov::Model>(OutputVector{softplus}, ParameterVector{ref_input});
    }
}

INSTANTIATE_TEST_SUITE_P(
    SoftPlusBroadcast,
    SoftPlusShapeTests,
    Values(
        SoftPlusShapeCase{"RankExpansion", Shape{4}, Shape{1, 1}, op::AutoBroadcastType::NUMPY, false},
        SoftPlusShapeCase{"DynamicRankTensor", PartialShape::dynamic(), Shape{1}, op::AutoBroadcastType::NUMPY, false},
        SoftPlusShapeCase{"DynamicRankScalar", PartialShape::dynamic(), Shape{}, op::AutoBroadcastType::NUMPY, true},
        SoftPlusShapeCase{"NoneRefinesDimension", PartialShape::dynamic(1), Shape{1}, op::AutoBroadcastType::NONE, false},
        SoftPlusShapeCase{"NoneRefinesRank", PartialShape::dynamic(), Shape{}, op::AutoBroadcastType::NONE, false},
        SoftPlusShapeCase{"NoneEqualShape", Shape{1}, Shape{1}, op::AutoBroadcastType::NONE, true},
        SoftPlusShapeCase{"PdpdPreservesShape", Shape{3, 1}, Shape{1}, op::AutoBroadcastType::PDPD, true},
        SoftPlusShapeCase{"PdpdSwapped", Shape{1}, Shape{1}, op::AutoBroadcastType::PDPD, true, true}),
    [](const TestParamInfo<SoftPlusShapeCase>& info) {
        return std::string(info.param.name);
    });

TEST_F(SoftPlusFusionTests, SoftPlusDoesNotFuseRankExpandingConstantBeforeReduction) {
    auto input = std::make_shared<opset4::Parameter>(element::f32, Shape{4});
    auto exp = std::make_shared<opset4::Exp>(input);
    auto one = opset4::Constant::create(element::f32, Shape{1, 1}, {1.0});
    auto add = std::make_shared<opset4::Add>(one, exp);
    auto log = std::make_shared<opset4::Log>(add);
    auto axes = opset4::Constant::create(element::i64, Shape{1}, {0});
    auto sum = std::make_shared<opset4::ReduceSum>(log, axes, false);
    auto residual = std::make_shared<opset4::Add>(sum, input);
    model = std::make_shared<ov::Model>(OutputVector{residual}, ParameterVector{input});

    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}
