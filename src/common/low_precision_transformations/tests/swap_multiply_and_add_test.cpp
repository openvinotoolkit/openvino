// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/graph_comparator.hpp"
#include "low_precision/network_helper.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "ov_ops/type_relaxed.hpp"

namespace {
using ov::pass::low_precision::NetworkHelper;

// x * a + b with the scale a [1, 2] = {0, 1} and the bias b [2, 1] = {0, 0}: a and b have the same number of
// elements, but b / a has their broadcasted shape [2, 2]. Where both the scale and the bias are 0, b / a is 0.
const ov::Shape scaleShape{1, 2};
const std::vector<float> scaleValues{0.f, 1.f};
const ov::Shape biasShape{2, 1};
const std::vector<float> biasValues{0.f, 0.f};
const ov::Shape biasDivScaleShape{2, 2};
const std::vector<float> biasDivScaleValues{0.f, 0.f, 0.f, 0.f};

std::shared_ptr<ov::Model> getReference(const ov::PartialShape& inputShape) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputShape);
    const auto biasDivScale = ov::op::v0::Constant::create(ov::element::f32, biasDivScaleShape, biasDivScaleValues);
    const auto add = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Add>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(input, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(biasDivScale, ov::element::f32).get());
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, scaleShape, scaleValues);
    const auto multiply = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(add, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(scale, ov::element::f32).get());
    return std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{input});
}

class SwapMultiplyAndAddTest : public testing::TestWithParam<ov::PartialShape> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ov::PartialShape>& obj) {
        std::ostringstream result;
        result << "inputShape=" << obj.param;
        return result.str();
    }
};

TEST_P(SwapMultiplyAndAddTest, ZeroScaleWithZeroBiasKeepsZerosForBroadcastedConstants) {
    const auto& inputShape = GetParam();
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputShape);
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, scaleShape, scaleValues);
    const auto multiply = std::make_shared<ov::op::v1::Multiply>(input, scale);
    const auto bias = ov::op::v0::Constant::create(ov::element::f32, biasShape, biasValues);
    const auto add = std::make_shared<ov::op::v1::Add>(multiply, bias);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input});

    const auto newMultiply = NetworkHelper::swapMultiplyAndAdd(add, 0);
    model->validate_nodes_and_infer_types();

    ASSERT_NE(newMultiply, add) << "Multiply and Add are not swapped";
    const auto newAdd = ov::as_type_ptr<ov::op::v1::Add>(newMultiply->get_input_node_shared_ptr(0));
    ASSERT_NE(newAdd, nullptr) << "Add is not the first input of the new Multiply";
    const auto biasDivScale = ov::as_type_ptr<ov::op::v0::Constant>(newAdd->get_input_node_shared_ptr(1));
    ASSERT_NE(biasDivScale, nullptr) << "The second input of the new Add is not a Constant";
    ASSERT_EQ(biasDivScale->get_shape(), biasDivScaleShape);
    const auto values = biasDivScale->cast_vector<float>();
    for (size_t i = 0; i < values.size(); ++i) {
        EXPECT_FALSE(std::isnan(values[i])) << "Element " << i << " of the new Add constant is NaN";
    }

    const auto res = compare_functions(model, getReference(inputShape), true);
    ASSERT_TRUE(res.first) << res.second;
}

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         SwapMultiplyAndAddTest,
                         ::testing::Values(ov::PartialShape{2, 2}, ov::PartialShape{ov::Dimension::dynamic(), 2}),
                         SwapMultiplyAndAddTest::getTestCaseName);
}  // namespace
