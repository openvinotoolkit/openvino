// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/swish_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"
using namespace ov;
using namespace testing;

TEST_F(TransformationTestsF, SwishFusionWithBeta) {
    {
        auto input = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto beta = std::make_shared<opset4::Parameter>(element::f32, Shape{});
        auto mul = std::make_shared<opset4::Multiply>(input, beta);
        auto neg = std::make_shared<opset4::Negative>(mul);
        auto exp = std::make_shared<opset4::Exp>(neg);
        auto constant = opset4::Constant::create(element::f32, Shape{1}, {1.0});
        auto add = std::make_shared<opset4::Add>(exp, constant);
        auto div = std::make_shared<opset4::Divide>(input, add);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input, beta});

        manager.register_pass<ov::pass::SwishFusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto beta = std::make_shared<opset4::Parameter>(element::f32, Shape{});
        auto swish = std::make_shared<opset4::Swish>(input, beta);

        model_ref = std::make_shared<ov::Model>(OutputVector{swish}, ParameterVector{input, beta});
    }
}

TEST_F(TransformationTestsF, SwishFusionWithoutBeta) {
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto neg = std::make_shared<opset4::Negative>(input);
        auto exp = std::make_shared<opset4::Exp>(neg);
        auto constant = opset4::Constant::create(element::f16, Shape{}, {1.0});
        auto add = std::make_shared<opset4::Add>(exp, constant);
        auto div = std::make_shared<opset4::Divide>(input, add);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::SwishFusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto swish = std::make_shared<opset4::Swish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{swish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, SwishFusionWithoutBetaNonOneAddConstant) {
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto neg = std::make_shared<opset4::Negative>(input);
        auto exp = std::make_shared<opset4::Exp>(neg);
        auto constant = opset4::Constant::create(element::f16, Shape{}, {1.1});
        auto add = std::make_shared<opset4::Add>(exp, constant);
        auto div = std::make_shared<opset4::Divide>(input, add);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::SwishFusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto neg = std::make_shared<opset4::Negative>(input);
        auto exp = std::make_shared<opset4::Exp>(neg);
        auto constant = opset4::Constant::create(element::f16, Shape{}, {1.1});
        auto add = std::make_shared<opset4::Add>(exp, constant);
        auto div = std::make_shared<opset4::Divide>(input, add);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        model_ref = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, SwishFusionWithSigmoid) {
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto sig = std::make_shared<opset4::Sigmoid>(input);
        auto mul = std::make_shared<opset4::Multiply>(input, sig);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        manager.register_pass<ov::pass::SwishFusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto swish = std::make_shared<opset4::Swish>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{swish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, SwishFusionWithSigmoidWithBeta) {
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto beta = std::make_shared<opset4::Parameter>(element::f16, Shape{});
        auto mul_beta = std::make_shared<opset4::Multiply>(input, beta);
        auto sig = std::make_shared<opset4::Sigmoid>(mul_beta);
        auto mul = std::make_shared<opset4::Multiply>(input, sig);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input, beta});

        manager.register_pass<ov::pass::SwishFusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape::dynamic(1));
        auto beta = std::make_shared<opset4::Parameter>(element::f16, Shape{});
        auto swish = std::make_shared<opset4::Swish>(input, beta);

        model_ref = std::make_shared<ov::Model>(OutputVector{swish}, ParameterVector{input, beta});
    }
}

TEST_F(TransformationTestsF, SwishFusionWithSigmoidWithBetaConstant) {
    // test where the beta constant has multiple but the same value
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape{-1, 3});
        auto beta = opset4::Constant::create(element::f16, Shape{3}, {2.0, 2.0, 2.0});
        auto mul_beta = std::make_shared<opset4::Multiply>(input, beta);
        auto sig = std::make_shared<opset4::Sigmoid>(mul_beta);
        auto mul = std::make_shared<opset4::Multiply>(input, sig);

        model = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{input});

        manager.register_pass<ov::pass::SwishFusion>();
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, PartialShape{-1, 3});
        auto beta = opset4::Constant::create(element::f16, Shape{}, {2.0});
        auto swish = std::make_shared<opset4::Swish>(input, beta);

        model_ref = std::make_shared<ov::Model>(OutputVector{swish}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, SwishFusionWithBetaDynamicRankBetaNotFused) {
    // beta of a dynamic rank can add dimensions to x, so the result does not have the shape of x
    auto input = std::make_shared<opset4::Parameter>(element::f32, PartialShape{64, 2, 16});
    auto beta = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic());
    auto mul = std::make_shared<opset4::Multiply>(input, beta);
    auto neg = std::make_shared<opset4::Negative>(mul);
    auto exp = std::make_shared<opset4::Exp>(neg);
    auto constant = opset4::Constant::create(element::f32, Shape{}, {1.0});
    auto add = std::make_shared<opset4::Add>(exp, constant);
    auto div = std::make_shared<opset4::Divide>(input, add);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input, beta});

    manager.register_pass<ov::pass::SwishFusion>();
}

namespace {

enum class SwishPattern { SigmoidWithBeta, WithBeta, WithoutBeta };

struct SwishBroadcastCase {
    SwishPattern pattern;
    PartialShape input_shape;
    Shape beta_shape;  // constant beta, not used by WithoutBeta
    Shape one_shape;   // constant 1 of the Add, not used by SigmoidWithBeta
    bool fused;
};

std::shared_ptr<ov::Model> getModel(const SwishBroadcastCase& c) {
    auto input = std::make_shared<opset4::Parameter>(element::f32, c.input_shape);
    std::shared_ptr<Node> root;
    if (c.pattern == SwishPattern::SigmoidWithBeta) {
        auto beta = opset4::Constant::create(element::f32, c.beta_shape, {2.0});
        auto sig = std::make_shared<opset4::Sigmoid>(std::make_shared<opset4::Multiply>(input, beta));
        root = std::make_shared<opset4::Multiply>(input, sig);
    } else {
        Output<Node> scaled = input;
        if (c.pattern == SwishPattern::WithBeta) {
            auto beta = opset4::Constant::create(element::f32, c.beta_shape, {2.0});
            scaled = std::make_shared<opset4::Multiply>(input, beta);
        }
        auto exp = std::make_shared<opset4::Exp>(std::make_shared<opset4::Negative>(scaled));
        auto one = opset4::Constant::create(element::f32, c.one_shape, {1.0});
        root = std::make_shared<opset4::Divide>(input, std::make_shared<opset4::Add>(exp, one));
    }
    return std::make_shared<ov::Model>(OutputVector{root}, ParameterVector{input});
}

std::shared_ptr<ov::Model> getModelRef(const SwishBroadcastCase& c) {
    auto input = std::make_shared<opset4::Parameter>(element::f32, c.input_shape);
    std::shared_ptr<Node> swish;
    if (c.pattern == SwishPattern::WithoutBeta) {
        swish = std::make_shared<opset4::Swish>(input);
    } else {
        auto beta = opset4::Constant::create(element::f32, Shape{}, {2.0});
        swish = std::make_shared<opset4::Swish>(input, beta);
    }
    return std::make_shared<ov::Model>(OutputVector{swish}, ParameterVector{input});
}

std::string shape_to_name(const PartialShape& shape) {
    if (shape.rank().is_dynamic()) {
        return "dynrank";
    }
    if (shape.size() == 0) {
        return "scalar";
    }
    std::ostringstream ss;
    for (size_t i = 0; i < shape.size(); ++i) {
        ss << (i ? "x" : "") << (shape[i].is_static() ? std::to_string(shape[i].get_length()) : "dyn");
    }
    return ss.str();
}

std::ostream& operator<<(std::ostream& os, const SwishBroadcastCase& c) {
    switch (c.pattern) {
    case SwishPattern::SigmoidWithBeta:
        os << "SigmoidWithBeta_input_" << shape_to_name(c.input_shape) << "_beta_" << shape_to_name(c.beta_shape);
        break;
    case SwishPattern::WithBeta:
        os << "WithBeta_input_" << shape_to_name(c.input_shape) << "_beta_" << shape_to_name(c.beta_shape) << "_one_"
           << shape_to_name(c.one_shape);
        break;
    case SwishPattern::WithoutBeta:
        os << "WithoutBeta_input_" << shape_to_name(c.input_shape) << "_one_" << shape_to_name(c.one_shape);
        break;
    }
    return os << (c.fused ? "_fused" : "_not_fused");
}

class SwishFusionBroadcastTest : public WithParamInterface<SwishBroadcastCase>, public TransformationTestsF {
public:
    static std::string getTestCaseName(const TestParamInfo<SwishBroadcastCase>& info) {
        std::ostringstream ss;
        ss << info.param;
        return ss.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& c = GetParam();
        model = getModel(c);
        if (c.fused) {
            model_ref = getModelRef(c);
        }
        manager.register_pass<ov::pass::SwishFusion>();
    }
};

TEST_P(SwishFusionBroadcastTest, CompareWithRef) {}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    SwishFusionBroadcastTest,
    Values(
        // beta broadcasts x to a larger dimension: x [1,16] * beta [8,1] is [8,16]
        SwishBroadcastCase{SwishPattern::SigmoidWithBeta, PartialShape{1, 16}, Shape{8, 1}, Shape{}, false},
        SwishBroadcastCase{SwishPattern::WithBeta, PartialShape{1, 16}, Shape{8, 1}, Shape{}, false},
        // a dynamic dimension of x can be 1 at runtime: x [?] * beta [3] is [3]
        SwishBroadcastCase{SwishPattern::SigmoidWithBeta, PartialShape{-1}, Shape{3}, Shape{}, false},
        // a one-element constant of a higher rank adds a dimension: [64,2,16] becomes [1,64,2,16]
        SwishBroadcastCase{SwishPattern::SigmoidWithBeta, PartialShape{64, 2, 16}, Shape{1, 1, 1, 1}, Shape{}, false},
        SwishBroadcastCase{SwishPattern::WithBeta, PartialShape{64, 2, 16}, Shape{}, Shape{1, 1, 1, 1}, false},
        SwishBroadcastCase{SwishPattern::WithoutBeta, PartialShape{64, 2, 16}, Shape{}, Shape{1, 1, 1, 1}, false},
        // with a dynamic input rank, only scalar constants are known not to add dimensions
        SwishBroadcastCase{SwishPattern::SigmoidWithBeta, PartialShape::dynamic(), Shape{1}, Shape{}, false},
        SwishBroadcastCase{SwishPattern::WithBeta, PartialShape::dynamic(), Shape{}, Shape{1}, false},
        SwishBroadcastCase{SwishPattern::WithoutBeta, PartialShape::dynamic(), Shape{}, Shape{1}, false},
        SwishBroadcastCase{SwishPattern::SigmoidWithBeta, PartialShape::dynamic(), Shape{}, Shape{}, true},
        SwishBroadcastCase{SwishPattern::WithBeta, PartialShape::dynamic(), Shape{}, Shape{}, true},
        SwishBroadcastCase{SwishPattern::WithoutBeta, PartialShape::dynamic(), Shape{}, Shape{}, true},
        // constants that keep the shape of x are fused
        SwishBroadcastCase{SwishPattern::SigmoidWithBeta, PartialShape{8, 16}, Shape{8, 1}, Shape{}, true},
        SwishBroadcastCase{SwishPattern::SigmoidWithBeta, PartialShape{64, 2, 16}, Shape{1, 1, 1}, Shape{}, true},
        SwishBroadcastCase{SwishPattern::WithBeta, PartialShape{64, 2, 16}, Shape{}, Shape{1, 1, 1}, true},
        SwishBroadcastCase{SwishPattern::WithoutBeta, PartialShape{1, 64, 2, 16}, Shape{}, Shape{1, 1, 1, 1}, true}),
    SwishFusionBroadcastTest::getTestCaseName);

}  // namespace
