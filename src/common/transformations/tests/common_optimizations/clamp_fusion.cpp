// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/clamp_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <queue>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/opsets/opset5_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;

namespace v0 = ov::op::v0;
TEST_F(TransformationTestsF, ClampFusion) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto min_const = opset5::Constant::create(element::f32, Shape{1}, {0.1});
        auto max_const = opset5::Constant::create(element::f32, Shape{1}, {5});
        auto max = std::make_shared<opset5::Maximum>(data, min_const);
        auto min = std::make_shared<opset5::Minimum>(max, max_const);
        model = std::make_shared<Model>(OutputVector{min}, ParameterVector{data});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto clamp = std::make_shared<opset5::Clamp>(data, 0.1, 5);
        model_ref = std::make_shared<Model>(OutputVector{clamp}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ClampFusionScalars) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto min_const = opset5::Constant::create(element::f32, Shape{}, {0.1});
        auto max_const = opset5::Constant::create(element::f32, Shape{}, {5});
        auto max = std::make_shared<opset5::Maximum>(data, min_const);
        auto min = std::make_shared<opset5::Minimum>(max, max_const);
        model = std::make_shared<Model>(OutputVector{min}, ParameterVector{data});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto clamp = std::make_shared<opset5::Clamp>(data, 0.1, 5);
        model_ref = std::make_shared<Model>(OutputVector{clamp}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ClampFusionNonConstMin) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto min_val = std::make_shared<opset5::Parameter>(element::f32, Shape{});
        auto max_const = opset5::Constant::create(element::f32, Shape{}, {5});
        auto max = std::make_shared<opset5::Maximum>(data, min_val);
        auto min = std::make_shared<opset5::Minimum>(max, max_const);
        model = std::make_shared<Model>(OutputVector{min}, ParameterVector{data, min_val});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto min_val = std::make_shared<opset5::Parameter>(element::f32, Shape{});
        auto max_const = opset5::Constant::create(element::f32, Shape{}, {5});
        auto max = std::make_shared<opset5::Maximum>(data, min_val);
        auto min = std::make_shared<opset5::Minimum>(max, max_const);
        model_ref = std::make_shared<Model>(OutputVector{min}, ParameterVector{data, min_val});
    }
}

TEST_F(TransformationTestsF, ClampFusionMinMax) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto min_const = opset5::Constant::create(element::f32, Shape{1}, {0.1});
        auto max_const = opset5::Constant::create(element::f32, Shape{1}, {5});
        auto min = std::make_shared<opset5::Minimum>(data, max_const);
        auto max = std::make_shared<opset5::Maximum>(min, min_const);

        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto clamp = std::make_shared<opset5::Clamp>(data, 0.1, 5);
        model_ref = std::make_shared<Model>(OutputVector{clamp}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ClampFusionMinMaxScalars) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto min_const = opset5::Constant::create(element::f32, Shape{}, {0.1});
        auto max_const = opset5::Constant::create(element::f32, Shape{}, {5});
        auto min = std::make_shared<opset5::Minimum>(data, max_const);
        auto max = std::make_shared<opset5::Maximum>(min, min_const);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto clamp = std::make_shared<opset5::Clamp>(data, 0.1, 5);
        model_ref = std::make_shared<Model>(OutputVector{clamp}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ClampFusionMinMaxNonConstMax) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto max_val = std::make_shared<opset5::Parameter>(element::f32, Shape{});
        auto max_const = opset5::Constant::create(element::f32, Shape{}, {5});
        auto min = std::make_shared<opset5::Minimum>(data, max_const);
        auto max = std::make_shared<opset5::Maximum>(min, max_val);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data, max_val});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 2});
        auto min_val = std::make_shared<opset5::Parameter>(element::f32, Shape{});
        auto max_const = opset5::Constant::create(element::f32, Shape{}, {5});
        auto min = std::make_shared<opset5::Minimum>(data, max_const);
        auto max = std::make_shared<opset5::Maximum>(min, min_val);
        model_ref = std::make_shared<Model>(OutputVector{max}, ParameterVector{data, min_val});
    }
}

TEST_F(TransformationTestsF, ClampFusionBroadcastBeforeReduceSum) {
    auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{4});
    auto max_const = opset5::Constant::create(element::f32, Shape{}, {1.0});
    auto min_const = opset5::Constant::create(element::f32, Shape{1, 1}, {0.0});
    auto min = std::make_shared<opset5::Minimum>(data, max_const);
    auto max = std::make_shared<opset5::Maximum>(min, min_const);
    auto axis = opset5::Constant::create(element::i64, Shape{1}, {0});
    auto sum = std::make_shared<opset5::ReduceSum>(max, axis, false);
    auto add = std::make_shared<opset5::Add>(sum, data);
    model = std::make_shared<Model>(OutputVector{add}, ParameterVector{data});

    manager.register_pass<ov::pass::ClampFusion>();
    manager.register_pass<ov::pass::InjectionPass>([](const std::shared_ptr<Model>& optimized) {
        std::vector<float> input{-1.f, -0.25f, 0.5f, 2.f};
        TensorVector outputs(1);
        ASSERT_TRUE(optimized->evaluate(outputs, {Tensor(element::f32, Shape{4}, input.data())}));
        ASSERT_EQ(outputs[0].get_shape(), Shape{4});
        const auto* values = outputs[0].data<float>();
        EXPECT_EQ(std::vector<float>(values, values + 4), (std::vector<float>{-1.f, -0.25f, 1.f, 3.f}));
    });
}

TEST_F(TransformationTestsF, ClampFusionMinMaxFirstOpBroadcastIncreasesRank) {
    auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{4});
    auto max_const = opset5::Constant::create(element::f32, Shape{1, 1}, {1.0});
    auto min_const = opset5::Constant::create(element::f32, Shape{}, {0.0});
    auto min = std::make_shared<opset5::Minimum>(data, max_const);
    auto max = std::make_shared<opset5::Maximum>(min, min_const);
    model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

    manager.register_pass<ov::pass::ClampFusion>();
}

TEST_F(TransformationTestsF, ClampFusionMaxMinBroadcastIncreasesRank) {
    auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{4});
    auto min_const = opset5::Constant::create(element::f32, Shape{1, 1}, {0.0});
    auto max_const = opset5::Constant::create(element::f32, Shape{}, {1.0});
    auto max = std::make_shared<opset5::Maximum>(data, min_const);
    auto min = std::make_shared<opset5::Minimum>(max, max_const);
    model = std::make_shared<Model>(OutputVector{min}, ParameterVector{data});

    manager.register_pass<ov::pass::ClampFusion>();
}

TEST_F(TransformationTestsF, ClampFusionMaxMinSecondOpBroadcastIncreasesRank) {
    auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{4});
    auto min_const = opset5::Constant::create(element::f32, Shape{}, {0.0});
    auto max_const = opset5::Constant::create(element::f32, Shape{1, 1}, {1.0});
    auto max = std::make_shared<opset5::Maximum>(data, min_const);
    auto min = std::make_shared<opset5::Minimum>(max, max_const);
    model = std::make_shared<Model>(OutputVector{min}, ParameterVector{data});

    manager.register_pass<ov::pass::ClampFusion>();
}

TEST_F(TransformationTestsF, ClampFusionDynamicRankNonScalarConstant) {
    auto data = std::make_shared<opset5::Parameter>(element::f32, PartialShape::dynamic());
    auto max_const = opset5::Constant::create(element::f32, Shape{}, {1.0});
    auto min_const = opset5::Constant::create(element::f32, Shape{1}, {0.0});
    auto min = std::make_shared<opset5::Minimum>(data, max_const);
    auto max = std::make_shared<opset5::Maximum>(min, min_const);
    model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

    manager.register_pass<ov::pass::ClampFusion>();
}

TEST_F(TransformationTestsF, ClampFusionDynamicRankScalarConstants) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, PartialShape::dynamic());
        auto max_const = opset5::Constant::create(element::f32, Shape{}, {1.0});
        auto min_const = opset5::Constant::create(element::f32, Shape{}, {0.0});
        auto min = std::make_shared<opset5::Minimum>(data, max_const);
        auto max = std::make_shared<opset5::Maximum>(min, min_const);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto clamp = std::make_shared<opset5::Clamp>(data, 0.0, 1.0);
        model_ref = std::make_shared<Model>(OutputVector{clamp}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ClampFusionShapePreservingBroadcast) {
    {
        auto data = std::make_shared<opset5::Parameter>(element::f32, Shape{2, 4});
        auto max_const = opset5::Constant::create(element::f32, Shape{1, 1}, {1.0});
        auto min_const = opset5::Constant::create(element::f32, Shape{1, 1}, {0.0});
        auto min = std::make_shared<opset5::Minimum>(data, max_const);
        auto max = std::make_shared<opset5::Maximum>(min, min_const);
        model = std::make_shared<Model>(OutputVector{max}, ParameterVector{data});

        manager.register_pass<ov::pass::ClampFusion>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 4});
        auto clamp = std::make_shared<opset5::Clamp>(data, 0.0, 1.0);
        model_ref = std::make_shared<Model>(OutputVector{clamp}, ParameterVector{data});
    }
}
