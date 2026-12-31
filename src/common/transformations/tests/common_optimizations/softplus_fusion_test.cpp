// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/softplus_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>
#include <tuple>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/log.hpp"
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

namespace {

// input shape, constant shape, whether the fusion is expected
using SoftPlusFusionConstantRankParams = std::tuple<PartialShape, Shape, bool>;

std::shared_ptr<ov::Model> getModel(const PartialShape& input_shape, const Shape& constant_shape) {
    auto input = std::make_shared<opset4::Parameter>(element::f32, input_shape);
    auto exp = std::make_shared<opset4::Exp>(input);
    auto constant = opset4::Constant::create(element::f32, constant_shape, {1.0});
    auto add = std::make_shared<opset4::Add>(exp, constant);
    auto log = std::make_shared<opset4::Log>(add);
    return std::make_shared<ov::Model>(OutputVector{log}, ParameterVector{input});
}

std::shared_ptr<ov::Model> getModelRef(const PartialShape& input_shape) {
    auto input = std::make_shared<opset4::Parameter>(element::f32, input_shape);
    auto softplus = std::make_shared<opset4::SoftPlus>(input);
    return std::make_shared<ov::Model>(OutputVector{softplus}, ParameterVector{input});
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

class SoftPlusFusionConstantRankTest : public testing::WithParamInterface<SoftPlusFusionConstantRankParams>,
                                       public TransformationTestsF {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SoftPlusFusionConstantRankParams>& info) {
        const auto& [input_shape, constant_shape, fused] = info.param;
        return "input_" + shape_to_name(input_shape) + "_constant_" + shape_to_name(constant_shape) +
               (fused ? "_fused" : "_not_fused");
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [input_shape, constant_shape, fused] = GetParam();
        model = getModel(input_shape, constant_shape);
        if (fused) {
            model_ref = getModelRef(input_shape);
        }
        manager.register_pass<ov::pass::SoftPlusFusion>();
    }
};

TEST_P(SoftPlusFusionConstantRankTest, CompareWithRef) {}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         SoftPlusFusionConstantRankTest,
                         ::testing::Values(
                             // The constant cannot change the output shape: fused
                             SoftPlusFusionConstantRankParams{PartialShape{3}, Shape{}, true},
                             SoftPlusFusionConstantRankParams{PartialShape{2, 3}, Shape{1, 1}, true},
                             SoftPlusFusionConstantRankParams{PartialShape::dynamic(), Shape{}, true},
                             // The constant would add leading dimensions (issue #41574): not fused
                             SoftPlusFusionConstantRankParams{PartialShape{3}, Shape{1, 1, 1, 1}, false},
                             SoftPlusFusionConstantRankParams{PartialShape::dynamic(1), Shape{1, 1}, false},
                             SoftPlusFusionConstantRankParams{PartialShape::dynamic(), Shape{1}, false}),
                         SoftPlusFusionConstantRankTest::getTestCaseName);

}  // namespace
