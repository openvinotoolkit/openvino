// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "low_precision/network_helper.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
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

namespace pdpdBroadcast {
// PDPD broadcasting aligns the second input of an eltwise at its axis, NUMPY broadcasting aligns it to the right.
// swapMultiplyAndAdd rebuilds the Add and the Multiply with NUMPY broadcasting, so it swaps them only when their PDPD
// axis aligns the second input to the right: axis -1 or the rank difference.
struct PdpdBroadcastTestValues {
    ov::op::AutoBroadcastSpec multiplyBroadcast;
    ov::Shape scaleShape;
    ov::op::AutoBroadcastSpec addBroadcast;
    ov::Shape biasShape;
};

using PdpdBroadcastParams = std::tuple<ov::PartialShape, PdpdBroadcastTestValues>;

// one value per channel: b / a = {2 / 1, 6 / 2} when a and b are aligned with the same axis
const std::vector<float> scaleValues{1.f, 2.f};
const std::vector<float> biasValues{2.f, 6.f};
const ov::Shape biasDivScaleShape{1, 2, 1, 1};
const std::vector<float> biasDivScaleValues{2.f, 3.f};

// x * a + b
std::shared_ptr<ov::Model> getModel(const ov::PartialShape& inputShape, const PdpdBroadcastTestValues& values) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputShape);
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, values.scaleShape, scaleValues);
    const auto multiply = std::make_shared<ov::op::v1::Multiply>(input, scale, values.multiplyBroadcast);
    const auto bias = ov::op::v0::Constant::create(ov::element::f32, values.biasShape, biasValues);
    const auto add = std::make_shared<ov::op::v1::Add>(multiply, bias, values.addBroadcast);
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input});
}

// (x + b / a) * a
std::shared_ptr<ov::Model> getModelRef(const ov::PartialShape& inputShape, const PdpdBroadcastTestValues& values) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputShape);
    const auto biasDivScale = ov::op::v0::Constant::create(ov::element::f32, biasDivScaleShape, biasDivScaleValues);
    const auto add = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Add>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(input, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(biasDivScale, ov::element::f32).get());
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, values.scaleShape, scaleValues);
    const auto multiply = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(add, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(scale, ov::element::f32).get());
    return std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{input});
}

class SwapMultiplyAndAddPdpdBroadcastTest : public TransformationTestsF,
                                            public testing::WithParamInterface<PdpdBroadcastParams> {
public:
    SwapMultiplyAndAddPdpdBroadcastTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<PdpdBroadcastParams>& obj) {
        const auto& [inputShape, values] = obj.param;
        const auto toString = [](const ov::op::AutoBroadcastSpec& broadcast) {
            std::ostringstream result;
            result << broadcast.m_type;
            if (broadcast.m_type == ov::op::AutoBroadcastType::PDPD) {
                result << "_axis" << broadcast.m_axis;
            }
            return result.str();
        };
        std::ostringstream result;
        result << "inputShape=" << inputShape << "_multiply=" << toString(values.multiplyBroadcast)
               << "_scale=" << values.scaleShape << "_add=" << toString(values.addBroadcast)
               << "_bias=" << values.biasShape;
        return result.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [inputShape, values] = GetParam();
        model = getModel(inputShape, values);
        manager.register_pass<SwapMultiplyAndAdd>();
    }
};

TEST_P(SwapMultiplyAndAddPdpdBroadcastTest, NotSwappedWhenAxisIsNotAlignedToTheRight) {
    // the Multiply and the Add keep their PDPD broadcasting
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

class SwapMultiplyAndAddPdpdBroadcastAlignedToTheRightTest : public SwapMultiplyAndAddPdpdBroadcastTest {
protected:
    void SetUp() override {
        SwapMultiplyAndAddPdpdBroadcastTest::SetUp();
        const auto& [inputShape, values] = GetParam();
        model_ref = getModelRef(inputShape, values);
        // swapMultiplyAndAdd gives the new Multiply the name of the old Multiply, not of the replaced Add
        disable_result_friendly_names_check();
    }

    void TearDown() override {
        SwapMultiplyAndAddPdpdBroadcastTest::TearDown();
        // FunctionsComparator::ATTRIBUTES cannot compare the type overrides of TypeRelaxed ops, so the broadcasting of
        // the new Add and Multiply is checked here
        for (const auto& op : model->get_ordered_ops()) {
            if (const auto eltwise = ov::as_type_ptr<ov::op::util::BinaryElementwiseArithmetic>(op)) {
                EXPECT_EQ(eltwise->get_autob().m_type, ov::op::AutoBroadcastType::NUMPY) << *eltwise;
            }
        }
    }
};

TEST_P(SwapMultiplyAndAddPdpdBroadcastAlignedToTheRightTest, SwappedWithNumpyBroadcast) {}

const ov::op::AutoBroadcastSpec numpy(ov::op::AutoBroadcastType::NUMPY);
const ov::op::AutoBroadcastSpec pdpdAxis1(ov::op::AutoBroadcastType::PDPD, 1);
const ov::op::AutoBroadcastSpec pdpdAxisMinus1(ov::op::AutoBroadcastType::PDPD, -1);

const std::vector<ov::PartialShape> notAlignedInputShapes = {
    // b / a would get the NUMPY broadcast shape of a and b, [1, 2, 1, 2], which does not broadcast with x
    {1, 2, 3, 4},
    {ov::Dimension::dynamic(), 2, 3, 4},
    // b / a [1, 2, 1, 2] broadcasts with x, but would align a or b with the last axis of x instead of the channels
    {1, 2, 3, 2},
    // the rank difference of the inputs is unknown
    ov::PartialShape::dynamic(),
};

const std::vector<PdpdBroadcastTestValues> notAlignedToTheRight = {
    // the Multiply aligns a {2} with the channels, NUMPY would align it with the last axis
    {pdpdAxis1, {2}, numpy, {1, 2, 1, 1}},
    // the Add aligns b {2} with the channels, NUMPY would align it with the last axis
    {numpy, {1, 2, 1, 1}, pdpdAxis1, {2}},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         SwapMultiplyAndAddPdpdBroadcastTest,
                         ::testing::Combine(::testing::ValuesIn(notAlignedInputShapes),
                                            ::testing::ValuesIn(notAlignedToTheRight)),
                         SwapMultiplyAndAddPdpdBroadcastTest::getTestCaseName);

const std::vector<ov::PartialShape> alignedInputShapes = {
    {1, 2, 3, 4},
    {ov::Dimension::dynamic(), 2, 3, 4},
};

const std::vector<PdpdBroadcastTestValues> alignedToTheRight = {
    // the axis is -1
    {pdpdAxisMinus1, {2, 1, 1}, numpy, {1, 2, 1, 1}},
    {numpy, {1, 2, 1, 1}, pdpdAxisMinus1, {2, 1, 1}},
    // the axis is the rank difference of the inputs
    {pdpdAxis1, {2, 1, 1}, numpy, {1, 2, 1, 1}},
    {numpy, {1, 2, 1, 1}, pdpdAxis1, {2, 1, 1}},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         SwapMultiplyAndAddPdpdBroadcastAlignedToTheRightTest,
                         ::testing::Combine(::testing::ValuesIn(alignedInputShapes),
                                            ::testing::ValuesIn(alignedToTheRight)),
                         SwapMultiplyAndAddPdpdBroadcastAlignedToTheRightTest::getTestCaseName);
}  // namespace pdpdBroadcast

namespace emptyConstants {
// a or b has no elements and the other one has a single value: b / a has their broadcasted shape, which has no
// elements either, so the new Add adds an empty constant
struct EmptyConstantTestValues {
    ov::PartialShape inputShape;
    ov::Shape scaleShape;
    std::vector<float> scaleValues;
    ov::Shape biasShape;
    std::vector<float> biasValues;
    ov::Shape biasDivScaleShape;
};

// x * a + b
std::shared_ptr<ov::Model> getModel(const EmptyConstantTestValues& values) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, values.inputShape);
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, values.scaleShape, values.scaleValues);
    const auto multiply = std::make_shared<ov::op::v1::Multiply>(input, scale);
    const auto bias = ov::op::v0::Constant::create(ov::element::f32, values.biasShape, values.biasValues);
    const auto add = std::make_shared<ov::op::v1::Add>(multiply, bias);
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input});
}

// (x + b / a) * a with an empty b / a
std::shared_ptr<ov::Model> getModelRef(const EmptyConstantTestValues& values) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, values.inputShape);
    const auto biasDivScale =
        ov::op::v0::Constant::create(ov::element::f32, values.biasDivScaleShape, std::vector<float>{});
    const auto add = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Add>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(input, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(biasDivScale, ov::element::f32).get());
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, values.scaleShape, values.scaleValues);
    const auto multiply = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(
        std::vector<ov::element::Type>{ov::element::f32, ov::element::f32},
        std::vector<ov::element::Type>{ov::element::f32},
        ov::op::TemporaryReplaceOutputType(add, ov::element::f32).get(),
        ov::op::TemporaryReplaceOutputType(scale, ov::element::f32).get());
    return std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{input});
}

class SwapMultiplyAndAddEmptyConstantTest : public TransformationTestsF,
                                            public testing::WithParamInterface<EmptyConstantTestValues> {
public:
    SwapMultiplyAndAddEmptyConstantTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<EmptyConstantTestValues>& obj) {
        std::ostringstream result;
        result << "inputShape=" << obj.param.inputShape << "_scale=" << obj.param.scaleShape
               << "_bias=" << obj.param.biasShape;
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

TEST_P(SwapMultiplyAndAddEmptyConstantTest, EmptyScaleOrBiasGivesEmptyBiasDivScale) {}

const std::vector<EmptyConstantTestValues> emptyConstantValues = {
    // a [0] has no elements, b is a scalar
    {{2, 1}, {0}, {}, {}, {1.f}, {0}},
    // a is a scalar, b [0] has no elements
    {{2, 1}, {}, {2.f}, {0}, {}, {0}},
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         SwapMultiplyAndAddEmptyConstantTest,
                         ::testing::ValuesIn(emptyConstantValues),
                         SwapMultiplyAndAddEmptyConstantTest::getTestCaseName);
}  // namespace emptyConstants
}  // namespace
