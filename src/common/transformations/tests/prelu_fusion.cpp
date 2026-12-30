// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#define _USE_MATH_DEFINES

#include "transformations/common_optimizations/prelu_fusion.hpp"

#include <gtest/gtest.h>
#include <math.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/pass/manager.hpp"

using namespace testing;
using namespace ov;

TEST_F(TransformationTestsF, PReluFusionNegativeAdd) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto neg = std::make_shared<opset8::Negative>(data);
        auto relu_neg = std::make_shared<opset8::Relu>(neg);
        auto neg2 = std::make_shared<opset8::Negative>(relu_neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(neg2, mul_const);
        auto add = std::make_shared<opset8::Add>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto prelu_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto prelu = std::make_shared<opset8::PRelu>(data, prelu_const);
        model_ref = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, PReluFusionNegativeSub) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto neg = std::make_shared<opset8::Negative>(data);
        auto relu_neg = std::make_shared<opset8::Relu>(neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto sub = std::make_shared<opset8::Subtract>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{sub}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto prelu_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto prelu = std::make_shared<opset8::PRelu>(data, prelu_const);
        model_ref = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, PReluFusionMultiplyAdd) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto mul_neg_const = opset8::Constant::create(element::f32, Shape{1}, {-1.0});
        auto mul_neg = std::make_shared<opset8::Multiply>(data, mul_neg_const);
        auto relu_neg = std::make_shared<opset8::Relu>(mul_neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{1}, {-0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto add = std::make_shared<opset8::Add>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto prelu_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto prelu = std::make_shared<opset8::PRelu>(data, prelu_const);
        model_ref = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, PReluFusionMultiplySub) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto mul_neg_const = opset8::Constant::create(element::f32, Shape{1}, {-1.0});
        auto mul_neg = std::make_shared<opset8::Multiply>(data, mul_neg_const);
        auto relu_neg = std::make_shared<opset8::Relu>(mul_neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto sub = std::make_shared<opset8::Subtract>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{sub}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto prelu_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto prelu = std::make_shared<opset8::PRelu>(data, prelu_const);
        model_ref = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, PReluFusionFail) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto mul_neg_const = opset8::Constant::create(element::f32, Shape{1}, {2.0});
        auto mul_neg = std::make_shared<opset8::Multiply>(data, mul_neg_const);
        auto relu_neg = std::make_shared<opset8::Relu>(mul_neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{1}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto sub = std::make_shared<opset8::Subtract>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{sub}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

TEST_F(TransformationTestsF, PReluFusionAbsSubMulMulAdd) {
    using namespace std;
    using namespace ov::opset10;
    {
        const auto data = make_shared<Parameter>(element::f32, Shape{1, 128});
        const auto relu = make_shared<Relu>(data);
        const auto abs = make_shared<Abs>(data);
        const auto sub = make_shared<Subtract>(data, abs);
        const auto mul_1_const = Constant::create(element::f32, Shape{1}, {0.022});
        const auto mul_1 = make_shared<Multiply>(sub, mul_1_const);
        const auto mul_2_const = Constant::create(element::f32, Shape{1}, {0.5});
        const auto mul_2 = make_shared<Multiply>(mul_1, mul_2_const);
        const auto add = make_shared<Add>(relu, mul_2);
        model = make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }
    {
        const auto data = make_shared<Parameter>(element::f32, Shape{1, 128});
        const auto prelu_const = Constant::create(element::f32, Shape{1}, {0.022});
        const auto prelu = make_shared<PRelu>(data, prelu_const);
        model_ref = make_shared<Model>(OutputVector{prelu}, ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, PReluFusionNegReluMulAdd) {
    using namespace std;
    using namespace ov::opset10;
    {
        const auto data = make_shared<Parameter>(element::f32, Shape{2, 12});
        const auto relu_pos = make_shared<Relu>(data);
        const auto neg = make_shared<Negative>(data);
        const auto relu_neg = make_shared<Relu>(neg);
        const auto mul_const = Constant::create(element::f32, Shape{1}, {0.235});
        const auto mul = make_shared<Multiply>(relu_neg, mul_const);
        const auto add = make_shared<Add>(relu_pos, mul);
        model = make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }
    {
        const auto data = make_shared<Parameter>(element::f32, Shape{2, 12});
        const auto prelu_const = Constant::create(element::f32, Shape{1}, {-0.235});
        const auto prelu = make_shared<PRelu>(data, prelu_const);
        model_ref = make_shared<Model>(OutputVector{prelu}, ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

// The slope must not broadcast the data input to a larger shape, as PRelu keeps the data shape.
TEST_F(TransformationTestsF, PReluFusionNegativeAddSlopeBroadcastsData) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto neg = std::make_shared<opset8::Negative>(data);
        auto relu_neg = std::make_shared<opset8::Relu>(neg);
        auto neg2 = std::make_shared<opset8::Negative>(relu_neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{2, 128}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(neg2, mul_const);
        auto add = std::make_shared<opset8::Add>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

TEST_F(TransformationTestsF, PReluFusionNegativeSubSlopeBroadcastsData) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto neg = std::make_shared<opset8::Negative>(data);
        auto relu_neg = std::make_shared<opset8::Relu>(neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{2, 128}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto sub = std::make_shared<opset8::Subtract>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{sub}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

TEST_F(TransformationTestsF, PReluFusionMultiplyAddSlopeBroadcastsData) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto mul_neg_const = opset8::Constant::create(element::f32, Shape{1}, {-1.0});
        auto mul_neg = std::make_shared<opset8::Multiply>(data, mul_neg_const);
        auto relu_neg = std::make_shared<opset8::Relu>(mul_neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{2, 128}, {-0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto add = std::make_shared<opset8::Add>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

TEST_F(TransformationTestsF, PReluFusionMultiplySubSlopeBroadcastsData) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{1, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto mul_neg_const = opset8::Constant::create(element::f32, Shape{1}, {-1.0});
        auto mul_neg = std::make_shared<opset8::Multiply>(data, mul_neg_const);
        auto relu_neg = std::make_shared<opset8::Relu>(mul_neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{2, 128}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto sub = std::make_shared<opset8::Subtract>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{sub}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

TEST_F(TransformationTestsF, PReluFusionAbsSubMulMulAddSlopeBroadcastsData) {
    using namespace std;
    using namespace ov::opset10;
    {
        const auto data = make_shared<Parameter>(element::f32, Shape{1, 128});
        const auto relu = make_shared<Relu>(data);
        const auto abs = make_shared<Abs>(data);
        const auto sub = make_shared<Subtract>(data, abs);
        const auto mul_1_const = Constant::create(element::f32, Shape{2, 128}, {0.022});
        const auto mul_1 = make_shared<Multiply>(sub, mul_1_const);
        const auto mul_2_const = Constant::create(element::f32, Shape{1}, {0.5});
        const auto mul_2 = make_shared<Multiply>(mul_1, mul_2_const);
        const auto add = make_shared<Add>(relu, mul_2);
        model = make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

TEST_F(TransformationTestsF, PReluFusionNegReluMulAddSlopeBroadcastsData) {
    using namespace std;
    using namespace ov::opset10;
    {
        const auto data = make_shared<Parameter>(element::f32, Shape{1, 12});
        const auto relu_pos = make_shared<Relu>(data);
        const auto neg = make_shared<Negative>(data);
        const auto relu_neg = make_shared<Relu>(neg);
        const auto mul_const = Constant::create(element::f32, Shape{2, 12}, {0.235});
        const auto mul = make_shared<Multiply>(relu_neg, mul_const);
        const auto add = make_shared<Add>(relu_pos, mul);
        model = make_shared<Model>(OutputVector{add}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

TEST_F(TransformationTestsF, PReluFusionNegativeSubDynamicRankData) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, PartialShape::dynamic());
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto neg = std::make_shared<opset8::Negative>(data);
        auto relu_neg = std::make_shared<opset8::Relu>(neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{2, 128}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto sub = std::make_shared<opset8::Subtract>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{sub}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    model_ref = model->clone();
}

// A slope with the same shape as the data input is still fused.
TEST_F(TransformationTestsF, PReluFusionNegativeSubSlopeSameShapeAsData) {
    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{2, 128});
        auto relu_pos = std::make_shared<opset8::Relu>(data);
        auto neg = std::make_shared<opset8::Negative>(data);
        auto relu_neg = std::make_shared<opset8::Relu>(neg);
        auto mul_const = opset8::Constant::create(element::f32, Shape{2, 128}, {0.001});
        auto mul = std::make_shared<opset8::Multiply>(relu_neg, mul_const);
        auto sub = std::make_shared<opset8::Subtract>(relu_pos, mul);

        model = std::make_shared<Model>(OutputVector{sub}, ParameterVector{data});

        manager.register_pass<ov::pass::PReluFusion>();
    }

    {
        auto data = std::make_shared<opset8::Parameter>(element::f32, Shape{2, 128});
        auto prelu_const = opset8::Constant::create(element::f32, Shape{2, 128}, {0.001});
        auto prelu = std::make_shared<opset8::PRelu>(data, prelu_const);
        model_ref = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{data});
    }
}
