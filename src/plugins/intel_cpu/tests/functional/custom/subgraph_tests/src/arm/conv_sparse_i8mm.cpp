// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/visibility.hpp"

#if defined(OPENVINO_ARCH_ARM64)

#    include <gtest/gtest.h>

#    include <algorithm>
#    include <cstddef>
#    include <cstdint>
#    include <memory>
#    include <sstream>
#    include <string>
#    include <vector>

#    include "common_test_utils/node_builders/fake_quantize.hpp"
#    include "internal_properties.hpp"
#    include "openvino/op/abs.hpp"
#    include "openvino/op/add.hpp"
#    include "openvino/op/clamp.hpp"
#    include "openvino/op/constant.hpp"
#    include "openvino/op/convert.hpp"
#    include "openvino/op/convolution.hpp"
#    include "openvino/op/fake_quantize.hpp"
#    include "openvino/op/max_pool.hpp"
#    include "openvino/op/multiply.hpp"
#    include "openvino/op/parameter.hpp"
#    include "openvino/op/prelu.hpp"
#    include "openvino/op/relu.hpp"
#    include "openvino/op/subtract.hpp"
#    include "openvino/runtime/core.hpp"
#    include "openvino/runtime/exec_model_info.hpp"
#    include "openvino/runtime/properties.hpp"
#    include "openvino/runtime/system_conf.hpp"
#    include "ov_ops/type_relaxed.hpp"
#    include "shared_test_classes/base/ov_subgraph.hpp"
#    include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov::test {
namespace {

std::shared_ptr<op::v0::Constant> scalarF32(float value) {
    return op::v0::Constant::create(element::f32, Shape{}, {value});
}

struct WeightSpec {
    size_t stride = 17;
    size_t offset = 5;
    int maxAbs = 5;
    float baseScale = 0.001F;
    float channelScaleBase = 0.0005F;
    float channelScaleStep = 0.00005F;
    float fqBound = 0.127F;

    float channelScale(size_t channel) const {
        return channelScaleBase + channelScaleStep * static_cast<float>(channel % 8);
    }
};

std::shared_ptr<Node> makeScaledWeights(size_t ic,
                                        size_t oc,
                                        bool weightFakeQuantize,
                                        bool perChannelScales,
                                        const WeightSpec& spec) {
    const size_t valueCount = static_cast<size_t>(2 * spec.maxAbs + 1);
    const Shape shape{oc, ic, 3, 3};
    const size_t count = oc * ic * 3 * 3;
    if (weightFakeQuantize) {
        std::vector<float> wData(count);
        for (size_t i = 0; i < count; ++i) {
            const int q = static_cast<int>((i * spec.stride + spec.offset) % valueCount) - spec.maxAbs;
            wData[i] = spec.baseScale * static_cast<float>(q);
        }
        const auto weights = op::v0::Constant::create(element::f32, shape, wData);
        const auto wLo = scalarF32(-spec.fqBound);
        const auto wHi = scalarF32(spec.fqBound);
        return std::make_shared<op::v0::FakeQuantize>(weights, wLo, wHi, wLo, wHi, 255);
    }

    std::vector<int8_t> wData(count);
    for (size_t i = 0; i < count; ++i) {
        wData[i] = static_cast<int8_t>(static_cast<int>((i * spec.stride + spec.offset) % valueCount) - spec.maxAbs);
    }
    const auto weights = op::v0::Constant::create(element::i8, shape, wData);
    const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
    std::shared_ptr<Node> scales;
    if (perChannelScales) {
        std::vector<float> channelScales(oc);
        for (size_t c = 0; c < oc; ++c) {
            channelScales[c] = spec.channelScale(c);
        }
        scales = op::v0::Constant::create(element::f32, Shape{oc, 1, 1, 1}, channelScales);
    } else {
        scales = scalarF32(spec.baseScale);
    }
    return std::make_shared<op::v1::Multiply>(convert, scales);
}

std::shared_ptr<Node> makeBiasAdd(const std::shared_ptr<Node>& conv,
                                  size_t oc,
                                  size_t height,
                                  bool spatialBias,
                                  float channelBase,
                                  float channelStep) {
    std::shared_ptr<Node> bias;
    if (spatialBias) {
        std::vector<float> biasValues(height);
        for (size_t y = 0; y < height; ++y) {
            biasValues[y] = 0.25F * static_cast<float>(y + 1);
        }
        bias = op::v0::Constant::create(element::f32, Shape{1, 1, height, 1}, biasValues);
    } else {
        std::vector<float> biasValues(oc);
        for (size_t c = 0; c < oc; ++c) {
            biasValues[c] = channelBase + channelStep * static_cast<float>(c);
        }
        bias = op::v0::Constant::create(element::f32, Shape{1, oc, 1, 1}, biasValues);
    }
    return std::make_shared<op::v1::Add>(conv, bias);
}

struct SparseI8mmU8Params {
    size_t height = 16;
    size_t width = 65;
    float inputLow = 0.F;
    float inputHigh = 25.5F;
    float outputLow = 0.F;
    float outputHigh = 19.07F;
    bool withBias = true;
    bool withRelu = false;
    bool perChannelScales = false;
    bool weightFakeQuantize = false;
    bool spatialBias = false;
    bool exactAccumulatorBias = false;
    bool expectJit = true;
};

class ConvSparseI8mmU8 : public testing::WithParamInterface<SparseI8mmU8Params>,
                         public SubgraphBaseTest,
                         public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SparseI8mmU8Params>& obj) {
        const auto& p = obj.param;
        std::ostringstream os;
        os << "H=" << p.height << "_W=" << p.width << "_inLo=" << p.inputLow << "_outLo=" << p.outputLow
              << "_bias=" << p.withBias << "_relu=" << p.withRelu << "_pcScale=" << p.perChannelScales
              << "_weightFQ=" << p.weightFakeQuantize
                  << "_spatialBias=" << p.spatialBias << "_exactAccumulatorBias=" << p.exactAccumulatorBias;
        return os.str();
    }

protected:
    void SetUp() override {
        const auto& p = GetParam();
        constexpr size_t channels = 64;
        targetDevice = utils::DEVICE_CPU;
        selectedType = p.expectJit ? "jit_I8" : CPUTestsBase::any_type;
        if (p.spatialBias) {
            configuration = {ov::hint::inference_precision(element::f32)};
        }

        const Shape inShape{1, channels, p.height, p.width};
        init_input_shapes(static_partial_shapes_to_test_representation({inShape}));
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inShape);
        const auto fqIn = utils::make_fake_quantize(param,
                                                    element::f32,
                                                    256,
                                                    {},
                                                    {p.inputLow},
                                                    {p.inputHigh},
                                                    {p.inputLow},
                                                    {p.inputHigh});
        const auto weightSpec = p.exactAccumulatorBias
                                    ? WeightSpec{.channelScaleBase = 0x1p-10F, .channelScaleStep = 0x1p-13F}
                                    : WeightSpec{};
        const auto scaledWeights =
            makeScaledWeights(channels, channels, p.weightFakeQuantize, p.perChannelScales, weightSpec);
        const auto conv = std::make_shared<op::v1::Convolution>(fqIn,
                                                                scaledWeights,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        std::shared_ptr<Node> cur = conv;
        if (p.exactAccumulatorBias) {
            const float inputScale = (p.inputHigh - p.inputLow) / 255.F;
            std::vector<float> biasValues(channels);
            for (size_t channel = 0; channel < channels; ++channel) {
                const int accumulatorBias = static_cast<int>(channel) - static_cast<int>(channels / 2);
                biasValues[channel] = inputScale * weightSpec.channelScale(channel) * accumulatorBias;
            }
            const auto bias = op::v0::Constant::create(element::f32, Shape{1, channels, 1, 1}, biasValues);
            cur = std::make_shared<op::v1::Add>(conv, bias);
        } else if (p.withBias || p.spatialBias) {
            cur = makeBiasAdd(conv, channels, p.height, p.spatialBias, -0.3F, 0.02F);
        }
        if (p.withRelu) {
            cur = std::make_shared<op::v0::Relu>(cur);
        }
        const auto fqOut = utils::make_fake_quantize(cur,
                                                     element::f32,
                                                     256,
                                                     {},
                                                     {p.outputLow},
                                                     {p.outputHigh},
                                                     {p.outputLow},
                                                     {p.outputHigh});
        const Shape poolKernel{p.height >= 2 ? 2U : 1U, p.width >= 2 ? 2U : 1U};
        const auto pool = std::make_shared<op::v1::MaxPool>(fqOut, Strides{1, 1}, Shape{0, 0}, Shape{0, 0}, poolKernel);
        function = std::make_shared<Model>(OutputVector{pool}, ParameterVector{param});
        // Allow ~2.5 output quantization bins for fixed-point requantization rounding.
        const double outBinWidth = static_cast<double>(p.outputHigh - p.outputLow) / 255.0;
        abs_threshold = p.spatialBias ? 1e-4 : std::max(0.2, 2.5 * outBinWidth);
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto& p = GetParam();
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<float>();
        const float step = (p.inputHigh - p.inputLow) / 255.F;
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            // Mix exact-zero quantized blocks (inputLow -> u8 0) with non-uniform values to exercise sparse skipping.
            const size_t bucket = (i * 29 + 7) % 256;
            inPtr[i] = (i % 16 < 8) ? p.inputLow : (p.inputLow + step * static_cast<float>(bucket));
        }
        inputs = {{param, tensor}};
    }

    void validate() override {
        SubgraphBaseTest::validate();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto impl = convolutions.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_EQ(impl == "jit_I8", GetParam().expectJit) << "impl=" << impl;
        CheckPluginRelatedResults(compiledModel, "Convolution");
    }
};

TEST_P(ConvSparseI8mmU8, CompareWithRefs) {
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvSparseI8mm_U8,
    ConvSparseI8mmU8,
    testing::Values(SparseI8mmU8Params{.inputLow = -2.0F,
                                       .inputHigh = 13.9375F,
                                       .outputLow = -1.2F,
                                       .outputHigh = 19.2F,
                                       .withRelu = true,
                                       .perChannelScales = true,
                                       .exactAccumulatorBias = true},
                    SparseI8mmU8Params{.inputLow = -2.0F,
                                       .inputHigh = 13.9375F,
                                       .outputLow = -1.2F,
                                       .outputHigh = 19.2F,
                                       .withRelu = true,
                                       .perChannelScales = true,
                                       .expectJit = false},
                    SparseI8mmU8Params{.outputLow = -1.2F, .outputHigh = 19.2F, .withBias = false, .withRelu = true},
                    SparseI8mmU8Params{.withBias = false},
                    SparseI8mmU8Params{.weightFakeQuantize = true},
                    SparseI8mmU8Params{.height = 1,
                                       .width = 1024,
                                       .inputLow = -12.9F,
                                       .inputHigh = 12.6F,
                                       .outputLow = -12.9F,
                                       .outputHigh = 12.6F},
                    SparseI8mmU8Params{.height = 1024,
                                       .width = 1,
                                       .inputLow = -25.5F,
                                       .inputHigh = 0.F,
                                       .outputLow = -12.9F,
                                       .outputHigh = 12.6F},
                    SparseI8mmU8Params{.spatialBias = true, .expectJit = false},
                    SparseI8mmU8Params{.height = 7, .width = 7, .expectJit = false}),
    ConvSparseI8mmU8::getTestCaseName);

struct U8QuantizationFallbackParams {
    float inputHigh = 255.F;
    float weightScale = 0.125F;
    float biasValue = 0.375F;
    float fqLow = -0.25F;
    float fqStep = 1.F;
    bool perChannelRanges = false;
    bool withRelu = false;
    size_t channels = 64;
    bool withMaxPool = false;
    float firstInputChannelValue = 0.F;
};

void checkU8QuantizationFallback(const U8QuantizationFallbackParams& params, float firstCode, float secondCode) {
    const auto channels = params.channels;
    constexpr size_t spatial = 32;
    const Shape inputShape{1, channels, spatial, spatial};
    const auto input = std::make_shared<op::v0::Parameter>(element::f32, inputShape);
    const auto zero = scalarF32(0.F);
    const auto high = scalarF32(255.F);
    const auto inputHigh = scalarF32(params.inputHigh);
    const auto fqInput = std::make_shared<op::v0::FakeQuantize>(input, zero, inputHigh, zero, inputHigh, 256);
    const auto weights = makeScaledWeights(channels, channels, false, false, WeightSpec{.baseScale = params.weightScale});
    const auto conv = std::make_shared<op::v1::Convolution>(fqInput,
                                                          weights,
                                                          Strides{1, 1},
                                                          CoordinateDiff{1, 1},
                                                          CoordinateDiff{1, 1},
                                                          Strides{1, 1});
    const auto biased = makeBiasAdd(conv, channels, spatial, false, params.biasValue, 0.F);
    std::shared_ptr<Node> fqSource = biased;
    if (params.withRelu) {
        fqSource = std::make_shared<op::v0::Relu>(biased);
    }
    auto fqLow = scalarF32(params.fqLow);
    auto fqHigh = scalarF32(params.fqLow + 255.F * params.fqStep);
    if (params.perChannelRanges) {
        std::vector<float> lows(channels);
        std::vector<float> highs(channels);
        for (size_t channel = 0; channel < channels; ++channel) {
            lows[channel] = channel % 2 == 0 ? -4.F : -100.F;
            highs[channel] = lows[channel] + 255.F;
        }
        const Shape rangesShape{1, channels, 1, 1};
        fqLow = op::v0::Constant::create(element::f32, rangesShape, lows);
        fqHigh = op::v0::Constant::create(element::f32, rangesShape, highs);
    }
    const auto fq = std::make_shared<op::v0::FakeQuantize>(fqSource, fqLow, fqHigh, zero, high, 256);
    std::shared_ptr<Node> output = fq;
    if (params.withMaxPool) {
        output = std::make_shared<op::v1::MaxPool>(fq, Strides{1, 1}, Shape{0, 0}, Shape{1, 1}, Shape{2, 2});
    }
    const auto model = std::make_shared<Model>(OutputVector{output}, ParameterVector{input});
    auto compiled = Core{}.compile_model(model, utils::DEVICE_CPU, ov::hint::inference_precision(element::f32));
    auto request = compiled.create_infer_request();
    auto tensor = request.get_input_tensor();
    std::fill_n(tensor.data<float>(), tensor.get_size(), 0.F);
    std::fill_n(tensor.data<float>(), spatial * spatial, params.firstInputChannelValue);
    request.infer();
    const auto result = request.get_output_tensor();
    ASSERT_EQ(result.get_shape(), inputShape);
    constexpr size_t interior = spatial + 1;
    EXPECT_EQ(result.data<const float>()[interior], firstCode);
    EXPECT_EQ(result.data<const float>()[spatial * spatial + interior], secondCode);
}

TEST(ConvSparseI8mmU8Fallback, smoke_PerChannelShifts) {
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    checkU8QuantizationFallback({.biasValue = 1.F, .perChannelRanges = true}, 5.F, 101.F);
}

TEST(ConvSparseI8mmU8Fallback, smoke_FractionalShift) {
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    checkU8QuantizationFallback({}, 1.F, 1.F);
}

TEST(ConvSparseI8mmU8Fallback, smoke_FractionalAccumulatorBias) {
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    checkU8QuantizationFallback({.weightScale = 0.5F,
                                 .biasValue = 0.625F,
                                 .fqLow = -1.F,
                                 .withRelu = true,
                                 .withMaxPool = true},
                                2.F,
                                2.F);
}

TEST(ConvSparseI8mmU8Fallback, smoke_PerChannelShiftsAtAclChannelLimit) {
    checkU8QuantizationFallback({.biasValue = 1.F, .perChannelRanges = true, .channels = 512}, 5.F, 101.F);
}

TEST(ConvSparseI8mmU8Fallback, smoke_FractionalShiftAtAclChannelLimit) {
    checkU8QuantizationFallback({.channels = 512, .withMaxPool = true, .firstInputChannelValue = 1.F}, 0.F, 0.F);
}

TEST(ConvSparseI8mmU8Fallback, smoke_PreservesFloatBiasAtAclChannelLimit) {
    checkU8QuantizationFallback({.inputHigh = 255.F / 16.F,
                                 .weightScale = 0.5F,
                                 .biasValue = 1.F / 64.F,
                                 .fqLow = -1.F / 512.F,
                                 .fqStep = 1.F / 512.F,
                                 .channels = 512,
                                 .withMaxPool = true},
                                9.F,
                                9.F);
}

class ConvSparseI8mmU8RatioFallback : public testing::TestWithParam<bool> {};

TEST_P(ConvSparseI8mmU8RatioFallback, PreservesFloatBias) {
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    checkU8QuantizationFallback({.inputHigh = 255.F / 16.F,
                                 .weightScale = 0.5F,
                                 .biasValue = 1.F / 64.F,
                                 .fqLow = -1.F / 512.F,
                                 .fqStep = 1.F / 512.F,
                                 .withRelu = GetParam()},
                                9.F,
                                9.F);
}

INSTANTIATE_TEST_SUITE_P(smoke, ConvSparseI8mmU8RatioFallback, testing::Bool());

struct SparseI8mmF32Params {
    size_t ic = 16;
    size_t oc = 32;
    size_t height = 32;
    size_t width = 65;
    float inputLow = -0.32F;
    float inputHigh = 2.23F;
    bool spatialBias = false;
    bool expectJit = true;
};

class ConvSparseI8mmF32 : public testing::WithParamInterface<SparseI8mmF32Params>,
                          public SubgraphBaseTest,
                          public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SparseI8mmF32Params>& obj) {
        const auto& p = obj.param;
        std::ostringstream os;
        os << "IC=" << p.ic << "_OC=" << p.oc << "_H=" << p.height << "_W=" << p.width << "_inLo=" << p.inputLow
           << "_spatialBias=" << p.spatialBias;
        return os.str();
    }

protected:
    void SetUp() override {
        const auto& p = GetParam();
        targetDevice = utils::DEVICE_CPU;
        selectedType = p.expectJit ? "jit_I8" : CPUTestsBase::any_type;
        if (p.spatialBias) {
            configuration = {ov::hint::inference_precision(element::f32)};
        } else if (ov::with_cpu_neon_fp16()) {
            configuration = {ov::hint::inference_precision(element::f16)};
        }
        const Shape inShape{1, p.ic, p.height, p.width};
        init_input_shapes(static_partial_shapes_to_test_representation({inShape}));
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inShape);
        const auto fqIn = utils::make_fake_quantize(param,
                                                    element::f32,
                                                    256,
                                                    {},
                                                    {p.inputLow},
                                                    {p.inputHigh},
                                                    {p.inputLow},
                                                    {p.inputHigh});
        const WeightSpec spec{.stride = 13,
                              .offset = 3,
                              .maxAbs = 4,
                              .baseScale = 0.02F,
                              .channelScaleBase = 0.015F,
                              .channelScaleStep = 0.002F,
                              .fqBound = 1.27F};
        const auto scaledWeights = makeScaledWeights(p.ic, p.oc, false, true, spec);
        const auto conv = std::make_shared<op::v1::Convolution>(fqIn,
                                                                scaledWeights,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        const auto add = makeBiasAdd(conv, p.oc, p.height, p.spatialBias, -0.4F, 0.03F);
        const auto prelu = std::make_shared<op::v0::PRelu>(add, scalarF32(0.1F));
        const auto fqOut = utils::make_fake_quantize(prelu, element::f32, 256, {}, {-1.F}, {5.F}, {-1.F}, {5.F});
        function = std::make_shared<Model>(OutputVector{fqOut}, ParameterVector{param});
        abs_threshold = p.spatialBias ? 1e-4 : (p.expectJit ? 0.06 : 0.1);
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto& p = GetParam();
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<float>();
        const float step = (p.inputHigh - p.inputLow) / 255.F;
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            const size_t bucket = (i * 31 + 11) % 256;
            inPtr[i] = (p.expectJit && (i % 16 < 8)) ? p.inputLow : (p.inputLow + step * static_cast<float>(bucket));
        }
        inputs = {{param, tensor}};
    }

    void validate() override {
        SubgraphBaseTest::validate();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto impl = convolutions.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_EQ(impl == "jit_I8", GetParam().expectJit) << "impl=" << impl;
        if (!GetParam().spatialBias && ov::with_cpu_neon_fp16()) {
            EXPECT_EQ(impl.find("f32"), std::string::npos) << "unexpected f32 fallback: " << impl;
        }
        CheckPluginRelatedResults(compiledModel, "Convolution");
    }
};

TEST_P(ConvSparseI8mmF32, CompareWithRefs) {
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvSparseI8mm_F32,
    ConvSparseI8mmF32,
    testing::Values(SparseI8mmF32Params{},
                    SparseI8mmF32Params{.height = 1, .width = 1024, .inputLow = -1.29F, .inputHigh = 1.26F},
                    SparseI8mmF32Params{.height = 1024, .width = 1, .inputLow = -2.55F, .inputHigh = 0.F},
                    SparseI8mmF32Params{.ic = 64, .oc = 128, .expectJit = false},
                    SparseI8mmF32Params{.spatialBias = true, .expectJit = false}),
    ConvSparseI8mmF32::getTestCaseName);

class ConvSparseI8mmClampFQ : public SubgraphBaseTest, public CPUTestsBase {
protected:
    void SetUp() override {
        constexpr size_t channels = 64;
        constexpr size_t height = 16;
        constexpr size_t width = 65;
        targetDevice = utils::DEVICE_CPU;
        selectedType = "jit_I8";
        // Disable Snippets so PostSnippets FakeQuantizeDecomposition does not decompose FQ before
        // GraphOptimizer::FuseClampAndFakeQuantize fuses Clamp into FakeQuantize's crop bounds.
        configuration = {ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)};

        const Shape inShape{1, channels, height, width};
        init_input_shapes(static_partial_shapes_to_test_representation({inShape}));
        const auto param = std::make_shared<op::v0::Parameter>(element::u8, inShape);
        const Shape filterShape{channels, channels, 3, 3};
        const auto weights = op::v0::Constant::create(element::i8, filterShape, {2});
        const auto conv = std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
            element::TypeVector{element::f32, element::f32},
            element::TypeVector{element::f32},
            op::TemporaryReplaceOutputType(param, element::f32).get(),
            op::TemporaryReplaceOutputType(weights, element::f32).get(),
            Strides{1, 1},
            CoordinateDiff{1, 1},
            CoordinateDiff{1, 1},
            Strides{1, 1});
        // Interior pixels with input=1 and weights=2 accumulate 9 * 64 * 2 = 1152 -> 144 without Clamp, 64 with Clamp.
        const auto clamp = std::make_shared<op::v0::Clamp>(conv, 0.0, 512.0);
        const auto fq = std::make_shared<op::TypeRelaxed<op::v0::FakeQuantize>>(
            element::TypeVector{element::f32, element::f32, element::f32, element::f32, element::f32},
            element::TypeVector{element::u8},
            clamp,
            scalarF32(0.F),
            scalarF32(2040.F),
            scalarF32(0.F),
            scalarF32(255.F),
            256);
        function = std::make_shared<Model>(OutputVector{fq}, ParameterVector{param});

        const auto refData = std::make_shared<op::v0::Convert>(param, element::f32);
        const auto refWeights = op::v0::Constant::create(element::f32, filterShape, {2.F});
        const auto refConv = std::make_shared<op::v1::Convolution>(refData,
                                                                   refWeights,
                                                                   Strides{1, 1},
                                                                   CoordinateDiff{1, 1},
                                                                   CoordinateDiff{1, 1},
                                                                   Strides{1, 1});
        const auto refClamp = std::make_shared<op::v0::Clamp>(refConv, 0.0, 512.0);
        const auto refFq = std::make_shared<op::v0::FakeQuantize>(refClamp,
                                                                  scalarF32(0.F),
                                                                  scalarF32(2040.F),
                                                                  scalarF32(0.F),
                                                                  scalarF32(255.F),
                                                                  256);
        const auto refOut = std::make_shared<op::v0::Convert>(refFq, element::u8);
        functionRefs = std::make_shared<Model>(OutputVector{refOut}, ParameterVector{param})->clone();
        abs_threshold = 0.0;
        rel_threshold = 0.0;
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<uint8_t>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            inPtr[i] = (i % 7 == 0) ? uint8_t{0} : uint8_t{1};
        }
        inputs = {{param, tensor}};
    }

    void validate() override {
        SubgraphBaseTest::validate();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        CheckPluginRelatedResults(compiledModel, "Convolution");
    }
};

TEST_F(ConvSparseI8mmClampFQ, smoke_PreservesFusedClampCropBounds) {
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    run();
}

enum class UnfusableTailKind : uint8_t { DoubleRelu, F32BiasRelu, UnsupportedUnary };

// Verify FuseConvolutionAndZeroPointsARM leaves Subtract explicit when intermediate ops between Conv and FQ(u8)
// cannot fuse into ACL or SparseI8mm U8 (so the graph does not fail executor selection).
class ConvZeroPointUnfusableTail : public testing::WithParamInterface<UnfusableTailKind>,
                                 public SubgraphBaseTest,
                                 public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<UnfusableTailKind>& info) {
        switch (info.param) {
        case UnfusableTailKind::DoubleRelu:
            return "DoubleRelu";
        case UnfusableTailKind::F32BiasRelu:
            return "F32BiasRelu";
        case UnfusableTailKind::UnsupportedUnary:
            return "UnsupportedUnary";
        }
        return "Unknown";
    }

protected:
    void SetUp() override {
        constexpr size_t channels = 64;
        constexpr size_t height = 16;
        constexpr size_t width = 65;
        constexpr uint8_t zeroPoint = 32;
        targetDevice = utils::DEVICE_CPU;
        configuration = {ov::hint::inference_precision(element::f32),
                         ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)};

        const Shape inShape{1, channels, height, width};
        init_input_shapes(static_partial_shapes_to_test_representation({inShape}));
        const auto param = std::make_shared<op::v0::Parameter>(element::u8, inShape);
        const Shape filterShape{channels, channels, 3, 3};
        const auto zp = op::v0::Constant::create(element::u8, Shape{}, {zeroPoint});
        const auto weights = op::v0::Constant::create(element::i8, filterShape, {1});

        auto buildTail = [kind = GetParam()](const std::shared_ptr<Node>& conv, bool reference) {
            std::shared_ptr<Node> source;
            if (kind == UnfusableTailKind::DoubleRelu) {
                source = std::make_shared<op::v0::Relu>(std::make_shared<op::v0::Relu>(conv));
            } else if (kind == UnfusableTailKind::F32BiasRelu) {
                const auto bias = op::v0::Constant::create(element::f32, Shape{1, channels, 1, 1}, {1.5F});
                source = std::make_shared<op::v0::Relu>(std::make_shared<op::v1::Add>(conv, bias));
            } else {
                source = std::make_shared<op::v0::Abs>(conv);
            }
            // Negative inputLow keeps Relu alive past ReluFakeQuantizeFusion so GraphOptimizer sees the full tail.
            if (reference) {
                const auto fq = std::make_shared<op::v0::FakeQuantize>(source,
                                                                       scalarF32(-10.F),
                                                                       scalarF32(245.F),
                                                                       scalarF32(0.F),
                                                                       scalarF32(255.F),
                                                                       256);
                return std::static_pointer_cast<Node>(std::make_shared<op::v0::Convert>(fq, element::u8));
            }
            return std::static_pointer_cast<Node>(std::make_shared<op::TypeRelaxed<op::v0::FakeQuantize>>(
                element::TypeVector{element::f32, element::f32, element::f32, element::f32, element::f32},
                element::TypeVector{element::u8},
                source,
                scalarF32(-10.F),
                scalarF32(245.F),
                scalarF32(0.F),
                scalarF32(255.F),
                256));
        };

        const auto sub = std::make_shared<op::TypeRelaxed<op::v1::Subtract>>(
            element::TypeVector{element::f32, element::f32},
            element::TypeVector{element::f32},
            op::TemporaryReplaceOutputType(param, element::f32).get(),
            op::TemporaryReplaceOutputType(zp, element::f32).get());
        const auto conv = std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
            element::TypeVector{element::f32, element::f32},
            element::TypeVector{element::f32},
            sub,
            op::TemporaryReplaceOutputType(weights, element::f32).get(),
            Strides{1, 1},
            CoordinateDiff{1, 1},
            CoordinateDiff{1, 1},
            Strides{1, 1});
        function = std::make_shared<Model>(OutputVector{buildTail(conv, false)}, ParameterVector{param});

        const auto refSub = std::make_shared<op::v1::Subtract>(std::make_shared<op::v0::Convert>(param, element::f32),
                                                               scalarF32(static_cast<float>(zeroPoint)));
        const auto refConv =
            std::make_shared<op::v1::Convolution>(refSub,
                                                  op::v0::Constant::create(element::f32, filterShape, {1.F}),
                                                  Strides{1, 1},
                                                  CoordinateDiff{1, 1},
                                                  CoordinateDiff{1, 1},
                                                  Strides{1, 1});
        functionRefs = std::make_shared<Model>(OutputVector{buildTail(refConv, true)}, ParameterVector{param})->clone();
        abs_threshold = 1.0;
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<uint8_t>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            inPtr[i] = static_cast<uint8_t>(28 + (i % 9));
        }
        inputs = {{param, tensor}};
    }

    void validate() override {
        SubgraphBaseTest::validate();
        const auto runtimeModel = compiledModel.get_runtime_model();
        const auto convolutions = GetNodesWithTypes(runtimeModel, {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto impl = convolutions.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_NE(impl, "jit_I8") << "unexpected INT8 JIT impl=" << impl;
        EXPECT_NE(impl.find("f32"), std::string::npos) << "expected f32 fallback impl, got " << impl;
        EXPECT_FALSE(GetNodesWithTypes(runtimeModel, {"Eltwise"}).empty())
            << "expected Subtract zero-point Eltwise node to remain explicit";
    }
};

TEST_P(ConvZeroPointUnfusableTail, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvSparseI8mm_ZeroPointUnfusableTail,
                         ConvZeroPointUnfusableTail,
                         testing::Values(UnfusableTailKind::DoubleRelu,
                                         UnfusableTailKind::F32BiasRelu,
                                         UnfusableTailKind::UnsupportedUnary),
                         ConvZeroPointUnfusableTail::getTestCaseName);

}  // namespace
}  // namespace ov::test

#endif
