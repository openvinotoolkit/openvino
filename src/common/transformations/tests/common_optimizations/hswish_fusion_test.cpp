// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/hswish_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/hsigmoid.hpp"
#include "openvino/op/hswish.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/opsets/opset7_decl.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/hsigmoid_fusion.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

TEST_F(TransformationTestsF, HSwishFusionWithReluDivF16) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, min);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto div = std::make_shared<opset7::Divide>(mul, div_constant);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithReluDivF32) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{});
        auto add_constant = opset7::Constant::create(element::f32, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f32, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, min);
        auto div_constant = opset7::Constant::create(element::f32, Shape{}, {6.0});
        auto div = std::make_shared<opset7::Divide>(mul, div_constant);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{});
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithReluMul) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul_first = std::make_shared<opset7::Multiply>(input, min);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.1666666716});
        auto mul_second = std::make_shared<opset7::Multiply>(mul_first, mul_constant);

        model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});

        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithoutRelu) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto max_constant = opset7::Constant::create(element::f16, Shape{}, {0.0});
        auto max = std::make_shared<opset7::Maximum>(add, max_constant);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(max, min_constant);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto div = std::make_shared<opset7::Divide>(min, div_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, div);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        auto gr = manager.register_pass<pass::GraphRewrite>();
        gr->add_matcher<ov::pass::HSigmoidFusion>();
        gr->add_matcher<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithClampMul) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<opset7::Clamp>(add, 0.0f, 6.0f);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {1.0 / 6.0});
        auto mul_first = std::make_shared<opset7::Multiply>(clamp, mul_constant);
        auto mul_second = std::make_shared<opset7::Multiply>(input, mul_first);

        model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});

        auto gr = manager.register_pass<pass::GraphRewrite>();
        gr->add_matcher<ov::pass::HSigmoidFusion>();
        gr->add_matcher<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithClampDiv) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<opset7::Clamp>(add, 0.0f, 6.0f);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto div = std::make_shared<opset7::Divide>(clamp, div_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, div);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        auto gr = manager.register_pass<pass::GraphRewrite>();
        gr->add_matcher<ov::pass::HSigmoidFusion>();
        gr->add_matcher<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithReluMulWrongConstValue) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul_first = std::make_shared<opset7::Multiply>(input, min);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.167});
        auto mul_second = std::make_shared<opset7::Multiply>(mul_first, mul_constant);

        model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});

        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul_first = std::make_shared<opset7::Multiply>(input, min);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.167});
        auto mul_second = std::make_shared<opset7::Multiply>(mul_first, mul_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithReluDivWrongConstValue) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, Shape{});
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.01});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.002});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, min);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {0.1});
        auto div = std::make_shared<opset7::Divide>(mul, div_constant);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, Shape{});
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.01});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.002});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, min);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {0.0});
        auto div = std::make_shared<opset7::Divide>(mul, div_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithoutReluWrongConstValue) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto max_constant = opset7::Constant::create(element::f16, Shape{}, {0.22});
        auto max = std::make_shared<opset7::Maximum>(add, max_constant);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.01});
        auto min = std::make_shared<opset7::Minimum>(max, min_constant);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {6.002});
        auto div = std::make_shared<opset7::Divide>(min, div_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, div);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        auto gr = manager.register_pass<pass::GraphRewrite>();
        gr->add_matcher<ov::pass::HSigmoidFusion>();
        gr->add_matcher<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto max_constant = opset7::Constant::create(element::f16, Shape{}, {0.22});
        auto max = std::make_shared<opset7::Maximum>(add, max_constant);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.01});
        auto min = std::make_shared<opset7::Minimum>(max, min_constant);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {6.002});
        auto div = std::make_shared<opset7::Divide>(min, div_constant);
        auto mul = std::make_shared<opset7::Multiply>(input, div);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithClampWrongConstValue) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<opset7::Clamp>(add, 0.11f, 6.02f);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.98 / 6.15});
        auto mul_first = std::make_shared<opset7::Multiply>(clamp, mul_constant);
        auto mul_second = std::make_shared<opset7::Multiply>(input, mul_first);

        model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});

        auto gr = manager.register_pass<pass::GraphRewrite>();
        gr->add_matcher<ov::pass::HSigmoidFusion>();
        gr->add_matcher<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<opset7::Clamp>(add, 0.11f, 6.02f);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.98 / 6.15});
        auto mul_first = std::make_shared<opset7::Multiply>(clamp, mul_constant);
        auto mul_second = std::make_shared<opset7::Multiply>(input, mul_first);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithHSigmoidMul) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hsigmoid = std::make_shared<opset7::HSigmoid>(input);
        auto mul = std::make_shared<opset7::Multiply>(input, hsigmoid);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithClamp) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<opset7::Clamp>(add, 0.0f, 6.0f);
        auto mul = std::make_shared<opset7::Multiply>(input, clamp);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        auto gr = manager.register_pass<pass::GraphRewrite>();
        gr->add_matcher<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hswish = std::make_shared<opset7::HSwish>(input);
        auto mul_const = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto mul = std::make_shared<opset7::Multiply>(hswish, mul_const);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithClampWithWrongConstant) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<opset7::Clamp>(add, 0.11f, 6.32f);
        auto mul = std::make_shared<opset7::Multiply>(input, clamp);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        auto gr = manager.register_pass<pass::GraphRewrite>();
        gr->add_matcher<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<opset7::Clamp>(add, 0.11f, 6.32f);
        auto mul = std::make_shared<opset7::Multiply>(input, clamp);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});
    }
}

namespace {

std::shared_ptr<ov::Model> build_hswish_relu_div_model(const PartialShape& input_shape,
                                                       const Shape& add_shape,
                                                       const Shape& min_shape,
                                                       const Shape& div_shape) {
    auto input = std::make_shared<opset7::Parameter>(element::f32, input_shape);
    auto add_constant = opset7::Constant::create(element::f32, add_shape, {3.0f});
    auto add = std::make_shared<opset7::Add>(input, add_constant);
    auto relu = std::make_shared<opset7::Relu>(add);
    auto min_constant = opset7::Constant::create(element::f32, min_shape, {6.0f});
    auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
    auto mul = std::make_shared<opset7::Multiply>(input, min);
    auto div_constant = opset7::Constant::create(element::f32, div_shape, {6.0f});
    auto div = std::make_shared<opset7::Divide>(mul, div_constant);
    return std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
}

}  // namespace

TEST_F(TransformationTestsF, HSwishFusionWithReluDivBroadcastAdd) {
    model = build_hswish_relu_div_model(Shape{4}, Shape{1, 1}, Shape{}, Shape{});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithReluDivBroadcastMin) {
    model = build_hswish_relu_div_model(Shape{4}, Shape{}, Shape{1, 1}, Shape{});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithReluDivBroadcastDiv) {
    model = build_hswish_relu_div_model(Shape{4}, Shape{}, Shape{}, Shape{1, 1});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithReluDivDynamicDimBroadcast) {
    model = build_hswish_relu_div_model(PartialShape::dynamic(1), Shape{1, 1}, Shape{}, Shape{});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithScalarInput1DConst) {
    model = build_hswish_relu_div_model(Shape{}, Shape{1}, Shape{}, Shape{});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithReluMulBroadcast) {
    auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{4});
    auto add_constant = opset7::Constant::create(element::f32, Shape{}, {3.0f});
    auto add = std::make_shared<opset7::Add>(input, add_constant);
    auto relu = std::make_shared<opset7::Relu>(add);
    auto min_constant = opset7::Constant::create(element::f32, Shape{}, {6.0f});
    auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
    auto mul_first = std::make_shared<opset7::Multiply>(input, min);
    auto mul_constant = opset7::Constant::create(element::f32, Shape{1, 1}, {1.0f / 6.0f});
    auto mul_second = std::make_shared<opset7::Multiply>(mul_first, mul_constant);

    model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithClampBroadcast) {
    auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{4});
    auto add_constant = opset7::Constant::create(element::f32, Shape{1, 1}, {3.0f});
    auto add = std::make_shared<opset7::Add>(input, add_constant);
    auto clamp = std::make_shared<opset7::Clamp>(add, 0.0f, 6.0f);
    auto mul = std::make_shared<opset7::Multiply>(input, clamp);

    model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithDynamicRankNonScalarConst) {
    model = build_hswish_relu_div_model(PartialShape::dynamic(), Shape{1, 1}, Shape{}, Shape{});
    manager.register_pass<ov::pass::HSwishFusion>();
}

TEST_F(TransformationTestsF, HSwishFusionWithShapePreservingBroadcast) {
    {
        model = build_hswish_relu_div_model(Shape{1, 4}, Shape{1, 1}, Shape{1, 1}, Shape{1, 1});
        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{1, 4});
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSwishFusionWithDynamicRankScalarConst) {
    {
        model = build_hswish_relu_div_model(PartialShape::dynamic(), Shape{}, Shape{}, Shape{});
        manager.register_pass<ov::pass::HSwishFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f32, PartialShape::dynamic());
        auto hswish = std::make_shared<opset7::HSwish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hswish}, ParameterVector{input});
    }
}
