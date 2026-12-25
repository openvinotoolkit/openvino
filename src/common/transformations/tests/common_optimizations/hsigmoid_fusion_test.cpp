// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/hsigmoid_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/hsigmoid.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/opsets/opset7_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
TEST_F(TransformationTestsF, HSigmoidFusionWithReluDivF16) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto div = std::make_shared<opset7::Divide>(min, div_constant);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hsigmoid = std::make_shared<opset7::HSigmoid>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithReluDivF32) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{});
        auto add_constant = opset7::Constant::create(element::f32, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f32, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto div_constant = opset7::Constant::create(element::f32, Shape{}, {6.0});
        auto div = std::make_shared<opset7::Divide>(min, div_constant);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{});
        auto hsigmoid = std::make_shared<opset7::HSigmoid>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithReluMul) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.1666666716});
        auto mul_second = std::make_shared<opset7::Multiply>(min, mul_constant);

        model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hsigmoid = std::make_shared<opset7::HSigmoid>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithoutRelu) {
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

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hsigmoid = std::make_shared<opset7::HSigmoid>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithClampMul) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<op::v0::Clamp>(add, 0.0f, 6.0f);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {1.0 / 6.0});
        auto mul_first = std::make_shared<opset7::Multiply>(clamp, mul_constant);

        model = std::make_shared<ov::Model>(OutputVector{mul_first}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hsigmoid = std::make_shared<opset7::HSigmoid>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithClampDivBroadcastIncreasesRank) {
    auto input = std::make_shared<v0::Parameter>(element::f32, Shape{4});
    auto add_constant = v0::Constant::create(element::f32, Shape{1, 1}, {3.0});
    auto add = std::make_shared<v1::Add>(input, add_constant);
    auto clamp = std::make_shared<v0::Clamp>(add, 0.0f, 6.0f);
    auto div_constant = v0::Constant::create(element::f32, Shape{}, {6.0});
    auto div = std::make_shared<v1::Divide>(clamp, div_constant);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    model_ref = model->clone();

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionWithClampDiv) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = v0::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<v1::Add>(input, add_constant);
        auto clamp = std::make_shared<v0::Clamp>(add, 0.0f, 6.0f);
        auto div_constant = v0::Constant::create(element::f16, Shape{}, {6.0});
        auto div = std::make_shared<v1::Divide>(clamp, div_constant);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto hsigmoid = std::make_shared<opset7::HSigmoid>(input);

        model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithReluMulWrongConstValue) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.167});
        auto mul_second = std::make_shared<opset7::Multiply>(min, mul_constant);

        model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.0});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.167});
        auto mul_second = std::make_shared<opset7::Multiply>(min, mul_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithReluDivWrongConstValue) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, Shape{});
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.01});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.002});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {0.0});
        auto div = std::make_shared<opset7::Divide>(min, div_constant);

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, Shape{});
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.01});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto relu = std::make_shared<opset7::Relu>(add);
        auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.002});
        auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
        auto div_constant = opset7::Constant::create(element::f16, Shape{}, {0.0});
        auto div = std::make_shared<opset7::Divide>(min, div_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithoutReluWrongConstValue) {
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

        model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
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

        model_ref = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithClampWrongConstValue) {
    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<op::v0::Clamp>(add, 0.11f, 6.02f);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.98 / 6.15});
        auto mul_first = std::make_shared<opset7::Multiply>(clamp, mul_constant);

        model = std::make_shared<ov::Model>(OutputVector{mul_first}, ParameterVector{input});

        manager.register_pass<ov::pass::HSigmoidFusion>();
    }

    {
        auto input = std::make_shared<opset7::Parameter>(element::f16, PartialShape::dynamic(1));
        auto add_constant = opset7::Constant::create(element::f16, Shape{}, {3.11});
        auto add = std::make_shared<opset7::Add>(input, add_constant);
        auto clamp = std::make_shared<op::v0::Clamp>(add, 0.11f, 6.02f);
        auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.98 / 6.15});
        auto mul_first = std::make_shared<opset7::Multiply>(clamp, mul_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul_first}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, HSigmoidFusionWithReluDivF32BroadcastIncreasesRank) {
    auto input = std::make_shared<opset7::Parameter>(element::f32, Shape{4});
    auto add_constant = opset7::Constant::create(element::f32, Shape{1, 1}, {3.0});
    auto add = std::make_shared<opset7::Add>(input, add_constant);
    auto relu = std::make_shared<opset7::Relu>(add);
    auto min_constant = opset7::Constant::create(element::f32, Shape{}, {6.0});
    auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
    auto div_constant = opset7::Constant::create(element::f32, Shape{}, {6.0});
    auto div = std::make_shared<opset7::Divide>(min, div_constant);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    model_ref = model->clone();

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionWithReluMulBroadcastIncreasesRank) {
    auto input = std::make_shared<opset7::Parameter>(element::f16, Shape{4});
    auto add_constant = opset7::Constant::create(element::f16, Shape{1, 1}, {3.0});
    auto add = std::make_shared<opset7::Add>(input, add_constant);
    auto relu = std::make_shared<opset7::Relu>(add);
    auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
    auto min = std::make_shared<opset7::Minimum>(relu, min_constant);
    auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {0.1666666716});
    auto mul_second = std::make_shared<opset7::Multiply>(min, mul_constant);

    model = std::make_shared<ov::Model>(OutputVector{mul_second}, ParameterVector{input});
    model_ref = model->clone();

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionWithoutReluBroadcastIncreasesRank) {
    auto input = std::make_shared<opset7::Parameter>(element::f16, Shape{4});
    auto add_constant = opset7::Constant::create(element::f16, Shape{1, 1}, {3.0});
    auto add = std::make_shared<opset7::Add>(input, add_constant);
    auto max_constant = opset7::Constant::create(element::f16, Shape{}, {0.0});
    auto max = std::make_shared<opset7::Maximum>(add, max_constant);
    auto min_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
    auto min = std::make_shared<opset7::Minimum>(max, min_constant);
    auto div_constant = opset7::Constant::create(element::f16, Shape{}, {6.0});
    auto div = std::make_shared<opset7::Divide>(min, div_constant);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    model_ref = model->clone();

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionWithClampMulBroadcastIncreasesRank) {
    auto input = std::make_shared<opset7::Parameter>(element::f16, Shape{4});
    auto add_constant = opset7::Constant::create(element::f16, Shape{1, 1}, {3.0});
    auto add = std::make_shared<opset7::Add>(input, add_constant);
    auto clamp = std::make_shared<op::v0::Clamp>(add, 0.0f, 6.0f);
    auto mul_constant = opset7::Constant::create(element::f16, Shape{}, {1.0 / 6.0});
    auto mul_first = std::make_shared<opset7::Multiply>(clamp, mul_constant);

    model = std::make_shared<ov::Model>(OutputVector{mul_first}, ParameterVector{input});
    model_ref = model->clone();

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionDynamicRankNonScalarConstant) {
    auto input = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
    auto three = v0::Constant::create(element::f32, Shape{1}, {3.0});
    auto add = std::make_shared<v1::Add>(input, three);
    auto clamp = std::make_shared<v0::Clamp>(add, 0.0f, 6.0f);
    auto six = v0::Constant::create(element::f32, Shape{}, {6.0});
    auto div = std::make_shared<v1::Divide>(clamp, six);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    model_ref = model->clone();

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionDynamicRankScalarConstants) {
    auto input = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
    auto three = v0::Constant::create(element::f32, Shape{}, {3.0});
    auto add = std::make_shared<v1::Add>(input, three);
    auto clamp = std::make_shared<v0::Clamp>(add, 0.0f, 6.0f);
    auto six = v0::Constant::create(element::f32, Shape{}, {6.0});
    auto div = std::make_shared<v1::Divide>(clamp, six);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

    auto data = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
    auto hsigmoid = std::make_shared<opset7::HSigmoid>(data);
    model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{data});

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionShapePreservingBroadcast) {
    auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 4});
    auto three = v0::Constant::create(element::f32, Shape{1, 1}, {3.0});
    auto add = std::make_shared<v1::Add>(input, three);
    auto clamp = std::make_shared<v0::Clamp>(add, 0.0f, 6.0f);
    auto six = v0::Constant::create(element::f32, Shape{}, {6.0});
    auto div = std::make_shared<v1::Divide>(clamp, six);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});

    auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 4});
    auto hsigmoid = std::make_shared<opset7::HSigmoid>(data);
    model_ref = std::make_shared<ov::Model>(OutputVector{hsigmoid}, ParameterVector{data});

    manager.register_pass<ov::pass::HSigmoidFusion>();
}

TEST_F(TransformationTestsF, HSigmoidFusionDivideBroadcastIncreasesRank) {
    auto input = std::make_shared<v0::Parameter>(element::f32, Shape{4});
    auto three = v0::Constant::create(element::f32, Shape{}, {3.0});
    auto add = std::make_shared<v1::Add>(input, three);
    auto clamp = std::make_shared<v0::Clamp>(add, 0.0f, 6.0f);
    auto six = v0::Constant::create(element::f32, Shape{1, 1}, {6.0});
    auto div = std::make_shared<v1::Divide>(clamp, six);

    model = std::make_shared<ov::Model>(OutputVector{div}, ParameterVector{input});
    model_ref = model->clone();

    manager.register_pass<ov::pass::HSigmoidFusion>();
}
