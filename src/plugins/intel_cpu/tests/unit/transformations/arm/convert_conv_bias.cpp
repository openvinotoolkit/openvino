// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/arm/pass/convert_conv_bias.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/rt_info/dequantization_node.hpp"

namespace {

using namespace ov;
using ov::intel_cpu::ConvertConvolutionBias;

constexpr float dequantization_scale = 0.5f;
const Shape channel_bias_shape{1, 16, 1, 1};
const op::AutoBroadcastSpec numpy_broadcast{op::AutoBroadcastType::NUMPY};

std::shared_ptr<Node> makeConvolution(const std::shared_ptr<op::v0::Parameter>& input, element::Type weights_type) {
    const Strides strides{1, 1};
    const CoordinateDiff pads{0, 0};
    const auto weights = op::v0::Constant::create(weights_type, Shape{16, 3, 3, 3}, {1});
    if (input->get_element_type() == element::f32 && weights_type == element::f32) {
        return std::make_shared<op::v1::Convolution>(input, weights, strides, pads, pads, strides);
    }
    return std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
        element::TypeVector{element::f32, element::f32},
        element::TypeVector{element::f32},
        op::TemporaryReplaceOutputType(input, element::f32).get(),
        op::TemporaryReplaceOutputType(weights, element::f32).get(),
        strides,
        pads,
        pads,
        strides);
}

std::shared_ptr<Node> makeAdd(const Output<Node>& lhs,
                              const Output<Node>& rhs,
                              const op::AutoBroadcastSpec& autob = numpy_broadcast) {
    if (lhs.get_element_type() == rhs.get_element_type()) {
        return std::make_shared<op::v1::Add>(lhs, rhs, autob);
    }
    return std::make_shared<op::TypeRelaxed<op::v1::Add>>(element::TypeVector{element::f32, element::f32},
                                                          element::TypeVector{element::f32},
                                                          op::TemporaryReplaceOutputType(lhs, element::f32).get(),
                                                          op::TemporaryReplaceOutputType(rhs, element::f32).get(),
                                                          autob);
}

std::shared_ptr<op::v0::FakeQuantize> makeFakeQuantize(const Output<Node>& input, element::Type type) {
    const bool is_signed = type == element::i8;
    const float low = is_signed ? -128.f : 0.f;
    const float high = is_signed ? 127.f : 255.f;
    return as_type_ptr<op::v0::FakeQuantize>(
        test::utils::make_fake_quantize(input, type, 256, {}, {low}, {high}, {low}, {high}));
}

std::shared_ptr<Node> applyScale(const Output<Node>& data) {
    return std::make_shared<op::v1::Multiply>(data,
                                              op::v0::Constant::create(element::f32, {1}, {dequantization_scale}));
}

std::shared_ptr<Model> getModel(
    element::Type input_type,
    element::Type weights_type,
    const std::shared_ptr<op::v0::Constant>& bias = op::v0::Constant::create(element::f32, channel_bias_shape, {1.5f}),
    const op::AutoBroadcastSpec& autob = numpy_broadcast,
    bool bias_first = false,
    bool keep_fq_output_precision = false) {
    const auto input = std::make_shared<op::v0::Parameter>(input_type, Shape{1, 3, 224, 224});
    const auto conv = makeConvolution(input, weights_type);
    const auto scaled = applyScale(conv);
    const auto add = bias_first ? makeAdd(bias, scaled, autob) : makeAdd(scaled, bias, autob);
    const auto fq = makeFakeQuantize(add, input_type);
    fq->set_output_type(0, keep_fq_output_precision ? element::f32 : input_type, fq->get_output_shape(0));
    return std::make_shared<Model>(OutputVector{fq}, ParameterVector{input});
}

std::shared_ptr<Model> getModelRef(element::Type input_type, element::Type weights_type) {
    const auto input = std::make_shared<op::v0::Parameter>(input_type, Shape{1, 3, 224, 224});
    const auto conv = makeConvolution(input, weights_type);
    const auto bias = op::v0::Constant::create(element::f32, channel_bias_shape, {3.f});
    const auto round = std::make_shared<op::v5::Round>(bias, op::v5::Round::RoundMode::HALF_TO_EVEN);
    const auto convert = std::make_shared<op::v0::Convert>(round, element::i32);
    const auto scaled = applyScale(makeAdd(conv, convert));
    mark_as_dequantization_node(scaled);
    return std::make_shared<Model>(OutputVector{makeFakeQuantize(scaled, input_type)}, ParameterVector{input});
}

class ConvertConvolutionBiasTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        manager.register_pass<ConvertConvolutionBias>();
    }
};

struct AppliedBiasCase {
    element::Type input_type;
    element::Type weights_type;
    bool bias_first = false;
};

class ConvertConvolutionBiasApplied : public ConvertConvolutionBiasTest,
                                      public testing::WithParamInterface<AppliedBiasCase> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<AppliedBiasCase>& info) {
        const auto& [input_type, weights_type, bias_first] = info.param;
        return input_type.get_type_name() + "_" + weights_type.get_type_name() + (bias_first ? "_BiasFirst" : "");
    }
};

TEST_P(ConvertConvolutionBiasApplied, ReordersBiasAndScale) {
    const auto& [input_type, weights_type, bias_first] = GetParam();
    const auto bias = op::v0::Constant::create(element::f32, channel_bias_shape, {1.5f});
    model = getModel(input_type, weights_type, bias, numpy_broadcast, bias_first);
    model_ref = getModelRef(input_type, weights_type);
}

INSTANTIATE_TEST_SUITE_P(Arm,
                         ConvertConvolutionBiasApplied,
                         testing::Values(AppliedBiasCase{element::u8, element::i8},
                                         AppliedBiasCase{element::u8, element::u8},
                                         AppliedBiasCase{element::i8, element::i8},
                                         AppliedBiasCase{element::u8, element::i8, /*bias_first=*/true}),
                         ConvertConvolutionBiasApplied::getTestCaseName);

TEST_F(ConvertConvolutionBiasTest, BiasAlreadyI32_NotApplied) {
    model = getModel(element::u8, element::i8, op::v0::Constant::create(element::i32, channel_bias_shape, {1}));
}

TEST_F(ConvertConvolutionBiasTest, F32Input_F32Weights_NotApplied) {
    model = getModel(element::f32, element::f32);
}

TEST_F(ConvertConvolutionBiasTest, FqOutputDoesNotMatchActivationPrecision_NotApplied) {
    model = getModel(element::i8,
                     element::i8,
                     op::v0::Constant::create(element::f32, channel_bias_shape, {1.5f}),
                     numpy_broadcast,
                     /*bias_first=*/false,
                     /*keep_fq_output_precision=*/true);
}

TEST_F(ConvertConvolutionBiasTest, PdpdAxis1Bias_NotApplied) {
    const auto bias = op::v0::Constant::create(element::f32, {16}, {1.5f});
    model = getModel(element::u8, element::i8, bias, op::AutoBroadcastSpec(op::AutoBroadcastType::PDPD, 1));
}

std::shared_ptr<op::v0::FakeQuantize> makeTypeRelaxedU8FakeQuantize(const Output<Node>& input,
                                                               float inputLow = 0.F,
                                                               float inputHigh = 255.F) {
    return std::make_shared<op::TypeRelaxed<op::v0::FakeQuantize>>(
        element::TypeVector{element::f32, element::f32, element::f32, element::f32, element::f32},
        element::TypeVector{element::u8},
        input,
        op::v0::Constant::create(element::f32, {}, {inputLow}),
        op::v0::Constant::create(element::f32, {}, {inputHigh}),
        op::v0::Constant::create(element::f32, {}, {0.f}),
        op::v0::Constant::create(element::f32, {}, {255.f}),
        256);
}

std::shared_ptr<Node> makeSparseConv(const Output<Node>& input) {
    const auto weights = op::v0::Constant::create(element::i8, Shape{64, 64, 3, 3}, {1});
    return std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
        element::TypeVector{element::f32, element::f32},
        element::TypeVector{element::f32},
        op::TemporaryReplaceOutputType(input, element::f32).get(),
        op::TemporaryReplaceOutputType(weights, element::f32).get(),
        Strides{1, 1},
        CoordinateDiff{1, 1},
        CoordinateDiff{1, 1},
        Strides{1, 1});
}

const Shape sparse_input_shape{1, 64, 32, 32};
const Shape sparse_bias_shape{1, 64, 1, 1};

TEST_F(ConvertConvolutionBiasTest, ReluBeforeFqWithSupportedRequantization_Applied) {
#if !defined(OV_CPU_TEST_WITH_ARM_I8MM)
    test_skipped = true;
    GTEST_SKIP() << "Arm I8MM is disabled in this build";
#endif
    if (!ov::with_cpu_arm_i8mm()) {
        test_skipped = true;
        GTEST_SKIP() << "Arm I8MM is required";
    }
    {
        const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
        const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {1.5F});
        const auto relu = std::make_shared<op::v0::Relu>(makeAdd(applyScale(makeSparseConv(input)), bias));
        model = std::make_shared<Model>(OutputVector{makeTypeRelaxedU8FakeQuantize(relu, -1.F, 254.F)},
                                        ParameterVector{input});
    }
    {
        const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
        const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {3.F});
        const auto rounded = std::make_shared<op::v5::Round>(bias, op::v5::Round::RoundMode::HALF_TO_EVEN);
        const auto converted = std::make_shared<op::v0::Convert>(rounded, element::i32);
        const auto scaled = applyScale(makeAdd(makeSparseConv(input), converted));
        mark_as_dequantization_node(scaled);
        const auto relu = std::make_shared<op::v0::Relu>(scaled);
        model_ref = std::make_shared<Model>(OutputVector{makeTypeRelaxedU8FakeQuantize(relu, -1.F, 254.F)},
                                            ParameterVector{input});
    }
}

TEST_F(ConvertConvolutionBiasTest, ReluBeforeFqWithOutOfRangeAccumulatorBias_NotApplied) {
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto scale = op::v0::Constant::create(element::f32, Shape{}, {0x1p-26F});
    const auto scaled = std::make_shared<op::v1::Multiply>(makeSparseConv(input), scale);
    const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {64.F});
    const auto relu = std::make_shared<op::v0::Relu>(makeAdd(scaled, bias));
    model = std::make_shared<Model>(OutputVector{makeTypeRelaxedU8FakeQuantize(relu, -1.F, 254.F)},
                                    ParameterVector{input});
}

TEST_F(ConvertConvolutionBiasTest, ReluBeforeFqWithFractionalAccumulatorBias_NotApplied) {
#if !defined(OV_CPU_TEST_WITH_ARM_I8MM)
    test_skipped = true;
    GTEST_SKIP() << "Arm I8MM is disabled in this build";
#endif
    if (!ov::with_cpu_arm_i8mm()) {
        test_skipped = true;
        GTEST_SKIP() << "Arm I8MM is required";
    }
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {0.625F});
    const auto relu = std::make_shared<op::v0::Relu>(makeAdd(applyScale(makeSparseConv(input)), bias));
    model = std::make_shared<Model>(OutputVector{makeTypeRelaxedU8FakeQuantize(relu, -1.F, 254.F)},
                                    ParameterVector{input});
}

TEST_F(ConvertConvolutionBiasTest, ScalarBiasAndScaleBeforeRelu_NotApplied) {
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto scale = op::v0::Constant::create(element::f32, Shape{}, {0.75F});
    const auto scaled = std::make_shared<op::v1::Multiply>(makeSparseConv(input), scale);
    const auto bias = op::v0::Constant::create(element::f32, Shape{}, {0.49F});
    const auto relu = std::make_shared<op::v0::Relu>(makeAdd(scaled, bias));
    const auto fq = makeTypeRelaxedU8FakeQuantize(relu, -1.F, 254.F);
    model = std::make_shared<Model>(OutputVector{fq}, ParameterVector{input});
}

TEST_F(ConvertConvolutionBiasTest, SharedScaleBeforeRelu_NotApplied) {
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {0.25F});
    const auto scaled = applyScale(makeSparseConv(input));
    const auto relu = std::make_shared<op::v0::Relu>(makeAdd(scaled, bias));
    const auto fq = makeTypeRelaxedU8FakeQuantize(relu, -1.F, 254.F);
    model = std::make_shared<Model>(OutputVector{fq, scaled}, ParameterVector{input});
}

TEST_F(ConvertConvolutionBiasTest, SharedInputSubtractBeforeRelu_NotApplied) {
#if !defined(OV_CPU_TEST_WITH_ARM_I8MM)
    test_skipped = true;
    GTEST_SKIP() << "Arm I8MM is disabled in this build";
#endif
    if (!ov::with_cpu_arm_i8mm()) {
        test_skipped = true;
        GTEST_SKIP() << "Arm I8MM is required";
    }
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto zeroPoint = op::v0::Constant::create(element::u8, Shape{}, {1});
    const auto subtract = std::make_shared<op::TypeRelaxed<op::v1::Subtract>>(
        element::TypeVector{element::f32, element::f32},
        element::TypeVector{element::f32},
        op::TemporaryReplaceOutputType(input, element::f32).get(),
        op::TemporaryReplaceOutputType(zeroPoint, element::f32).get());
    const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {0.25F});
    const auto relu = std::make_shared<op::v0::Relu>(makeAdd(applyScale(makeSparseConv(subtract)), bias));
    const auto fq = makeTypeRelaxedU8FakeQuantize(relu, -1.F, 254.F);
    model = std::make_shared<Model>(OutputVector{fq, subtract}, ParameterVector{input});
}

TEST_F(ConvertConvolutionBiasTest, SharedReluBeforeFq_NotApplied) {
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {0.25F});
    const auto relu = std::make_shared<op::v0::Relu>(makeAdd(applyScale(makeSparseConv(input)), bias));
    const auto fq = makeTypeRelaxedU8FakeQuantize(relu);
    model = std::make_shared<Model>(OutputVector{fq, relu}, ParameterVector{input});
}

TEST_F(ConvertConvolutionBiasTest, SwishBeforeFq_NotApplied) {
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {1.5F});
    const auto swish = std::make_shared<op::v4::Swish>(makeAdd(applyScale(makeSparseConv(input)), bias));
    model = std::make_shared<Model>(OutputVector{makeTypeRelaxedU8FakeQuantize(swish, -1.F, 254.F)},
                                    ParameterVector{input});
}

TEST_F(ConvertConvolutionBiasTest, ReluBeforeFqWithUnsupportedRequantization_NotApplied) {
    const auto input = std::make_shared<op::v0::Parameter>(element::u8, sparse_input_shape);
    const auto conv = makeSparseConv(input);
    const auto scale = op::v0::Constant::create(element::f32, Shape{}, {1.F / 32.F});
    const auto scaled = std::make_shared<op::v1::Multiply>(conv, scale);
    const auto bias = op::v0::Constant::create(element::f32, sparse_bias_shape, {1.F / 64.F});
    const auto relu = std::make_shared<op::v0::Relu>(makeAdd(scaled, bias));
    const auto fq = makeTypeRelaxedU8FakeQuantize(relu, -1.F / 512.F, 254.F / 512.F);
    model = std::make_shared<Model>(OutputVector{fq}, ParameterVector{input});
}

}  // namespace
