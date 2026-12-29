// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "low_precision/network_helper.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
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

// Applies NetworkHelper::swapMultiplyAndAdd to x * a + b, where a and b are constants.
class SwapMultiplyAndAdd : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("SwapMultiplyAndAdd");
    SwapMultiplyAndAdd() {
        using namespace ov::pass::pattern;
        const auto multiply = wrap_type<ov::op::v1::Multiply>({any_input(), wrap_type<ov::op::v0::Constant>()});
        const auto add = wrap_type<ov::op::v1::Add>({multiply, wrap_type<ov::op::v0::Constant>()});
        register_matcher(std::make_shared<Matcher>(add, "SwapMultiplyAndAdd"), [](Matcher& m) {
            const auto add = ov::as_type_ptr<ov::op::v1::Add>(m.get_match_root());
            return NetworkHelper::swapMultiplyAndAdd(add, 0) != add;
        });
    }
};

std::shared_ptr<ov::Model> getModel(const ov::PartialShape& inputShape) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputShape);
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, scaleShape, scaleValues);
    const auto multiply = std::make_shared<ov::op::v1::Multiply>(input, scale);
    const auto bias = ov::op::v0::Constant::create(ov::element::f32, biasShape, biasValues);
    const auto add = std::make_shared<ov::op::v1::Add>(multiply, bias);
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input});
}

std::shared_ptr<ov::Model> getModelRef(const ov::PartialShape& inputShape) {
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

class SwapMultiplyAndAddTest : public TransformationTestsF, public testing::WithParamInterface<ov::PartialShape> {
public:
    SwapMultiplyAndAddTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<ov::PartialShape>& obj) {
        std::ostringstream result;
        result << "inputShape=" << obj.param;
        return result.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        model = getModel(GetParam());
        model_ref = getModelRef(GetParam());
        manager.register_pass<SwapMultiplyAndAdd>();
        // swapMultiplyAndAdd gives the new Multiply the name of the old Multiply, not of the replaced Add
        disable_result_friendly_names_check();
    }
};

TEST_P(SwapMultiplyAndAddTest, ZeroScaleWithZeroBiasKeepsZerosForBroadcastedConstants) {}

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         SwapMultiplyAndAddTest,
                         ::testing::Values(ov::PartialShape{2, 2}, ov::PartialShape{ov::Dimension::dynamic(), 2}),
                         SwapMultiplyAndAddTest::getTestCaseName);
}  // namespace
