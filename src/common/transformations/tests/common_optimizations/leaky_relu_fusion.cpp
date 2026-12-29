// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/leaky_relu_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <queue>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;

namespace v0 = ov::op::v0;
TEST_F(TransformationTestsF, LeakyReluFusionConstant) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{2, 2});
        auto alpha = opset8::Constant::create(element::f32, Shape{1}, {0.1});
        auto multiply = std::make_shared<opset8::Multiply>(data, alpha);
        auto max = std::make_shared<opset8::Maximum>(data, multiply);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::LeakyReluFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto alpha = opset8::Constant::create(element::f32, Shape{1}, {0.1});
        auto leaky_relu = std::make_shared<opset8::PRelu>(data, alpha);
        model_ref = std::make_shared<Model>(OutputVector{leaky_relu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, LeakyReluFusionConstantGreaterThanOne) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{2, 2});
        auto alpha = opset8::Constant::create(element::f32, Shape{1}, {1.1});
        auto multiply = std::make_shared<opset8::Multiply>(data, alpha);
        auto max = std::make_shared<opset8::Maximum>(data, multiply);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::LeakyReluFusion>();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, LeakyReluFusionConstantAlphaOnFirstInput) {
    {
        auto alpha = opset8::Constant::create(element::f32, Shape{1}, {0.1});
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{2, 2});
        auto multiply = std::make_shared<opset8::Multiply>(alpha, data);
        auto max = std::make_shared<opset8::Maximum>(multiply, data);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::LeakyReluFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto alpha = opset8::Constant::create(element::f32, Shape{1}, {0.1});
        auto leaky_relu = std::make_shared<opset8::PRelu>(data, alpha);
        model_ref = std::make_shared<Model>(OutputVector{leaky_relu}, ParameterVector{data});
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, LeakyReluFusionScalar) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{2, 2});
        auto alpha = opset8::Constant::create(element::f32, Shape{}, {0.1});
        auto multiply = std::make_shared<opset8::Multiply>(data, alpha);
        auto max = std::make_shared<opset8::Maximum>(data, multiply);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::LeakyReluFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto alpha = opset8::Constant::create(element::f32, Shape{}, {0.1});
        auto leaky_relu = std::make_shared<opset8::PRelu>(data, alpha);
        model_ref = std::make_shared<Model>(OutputVector{leaky_relu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, LeakyReluFusionParameter) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{2, 2});
        auto alpha = std::make_shared<opset8::Parameter>(element::f32, Shape{});
        auto multiply = std::make_shared<opset8::Multiply>(data, alpha);
        auto max = std::make_shared<opset8::Maximum>(data, multiply);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data, alpha});

        manager.register_pass<ov::pass::LeakyReluFusion>();
    }
}

namespace {

std::shared_ptr<Model> build_leaky_relu_model(const PartialShape& data_shape, const Shape& alpha_shape) {
    auto data = std::make_shared<opset8::Parameter>(element::f32, data_shape);
    auto alpha = opset8::Constant::create(element::f32, alpha_shape, {0.1f});
    auto multiply = std::make_shared<opset8::Multiply>(data, alpha);
    auto max = std::make_shared<opset8::Maximum>(data, multiply);
    return std::make_shared<Model>(OutputVector{max}, ParameterVector{data});
}

}  // namespace

TEST_F(TransformationTestsF, LeakyReluFusionBroadcastShapeMismatch) {
    model = build_leaky_relu_model(Shape{4}, Shape{1, 1});
    manager.register_pass<ov::pass::LeakyReluFusion>();
}

TEST_F(TransformationTestsF, LeakyReluFusionDynamicDimBroadcast) {
    model = build_leaky_relu_model(PartialShape::dynamic(1), Shape{1, 1});
    manager.register_pass<ov::pass::LeakyReluFusion>();
}

TEST_F(TransformationTestsF, LeakyReluFusionScalarInput1DConst) {
    model = build_leaky_relu_model(Shape{}, Shape{1});
    manager.register_pass<ov::pass::LeakyReluFusion>();
}

TEST_F(TransformationTestsF, LeakyReluFusionDynamicRankNonScalarConst) {
    model = build_leaky_relu_model(PartialShape::dynamic(), Shape{1, 1});
    manager.register_pass<ov::pass::LeakyReluFusion>();
}

TEST_F(TransformationTestsF, LeakyReluFusionMultiplyAutoBroadcastNone) {
    auto data = std::make_shared<opset8::Parameter>(element::f32, PartialShape::dynamic(1));
    auto alpha = opset8::Constant::create(element::f32, Shape{1}, {0.1f});
    auto multiply = std::make_shared<opset8::Multiply>(data, alpha, op::AutoBroadcastType::NONE);
    auto max = std::make_shared<opset8::Maximum>(data, multiply);
    model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});
    manager.register_pass<ov::pass::LeakyReluFusion>();
}

TEST_F(TransformationTestsF, LeakyReluFusionShapePreservingBroadcast) {
    {
        model = build_leaky_relu_model(Shape{1, 4}, Shape{1, 1});
        manager.register_pass<ov::pass::LeakyReluFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{1, 4});
        auto alpha = opset8::Constant::create(element::f32, Shape{1, 1}, {0.1f});
        auto leaky_relu = std::make_shared<opset8::PRelu>(data, alpha);
        model_ref = std::make_shared<Model>(OutputVector{leaky_relu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, LeakyReluFusionDynamicRankScalarConst) {
    {
        model = build_leaky_relu_model(PartialShape::dynamic(), Shape{});
        manager.register_pass<ov::pass::LeakyReluFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto alpha = opset8::Constant::create(element::f32, Shape{}, {0.1f});
        auto leaky_relu = std::make_shared<opset8::PRelu>(data, alpha);
        model_ref = std::make_shared<Model>(OutputVector{leaky_relu}, ParameterVector{data});
    }
}
