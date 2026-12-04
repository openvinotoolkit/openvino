// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/node_builders/activation.hpp"
#include "common_test_utils/node_builders/group_convolution.hpp"
#include "internal_properties.hpp"
#include "openvino/core/any.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/common_util.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "transformations/rt_info/disable_constant_folding.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

enum class ConvType { Regular, Depthwise, Conv3D };
inline std::ostream& operator<<(std::ostream& os, ConvType conv) {
    switch (conv) {
    case ConvType::Regular:
        return os << "Regular";
    case ConvType::Depthwise:
        return os << "Depthwise";
    case ConvType::Conv3D:
        return os << "Conv3D";
    }
    return os;
}

struct QuantizationParams {
    std::vector<std::vector<float>> inputIntervals;   // quantize intervals before convolution
    std::vector<std::vector<float>> outputIntervals;  // quantize intervals after convolution
    std::vector<size_t> fqConstShapes;                // fq constant shapes
    element::Type expectedPrecision;                  // convolution expected precision
    bool perChannelWeightsScale;                      // use per-channel scale on weights
    double absoluteThreshold = 1e-2f;
    std::vector<float> perChannelScales{0.02F, 0.025F, 0.03F, 0.035F};
};

struct ConvAndFQConfig {
    ov::AnyMap properties;
    Shape weightsShape;
    Strides strides;
    CoordinateDiff pads;
    CPUSpecificParams cpuParams{{}, {}, {}, CPUTestsBase::any_type};
    bool withMatMul = true;
};

typedef std::tuple<InputShape,          // input shape
                   element::Type,       // input precision
                   QuantizationParams,  // quantization parameters
                   bool,                // bias presence
                   bool,                // swish presence
                   ConvType,            // convolution type
                   ConvAndFQConfig      // plugin and convolution configuration
                   >
    ConvAndFQTestParams;

class ConvAndFQ : public testing::WithParamInterface<ConvAndFQTestParams>,
                  virtual public SubgraphBaseTest,
                  public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvAndFQTestParams>& obj) {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, testConfig] =
            obj.param;
        std::ostringstream results;

        results << "IS=" << inputShape << "_InPRC=" << inputPrecision
                << "_ExpectedPRC=" << quantizationParams.expectedPrecision << "_InputIntervals=";
        for (const auto& vecInt : quantizationParams.inputIntervals) {
            results << ov::util::vector_to_string(vecInt) << ",";
        }
        results << "_OutputIntervals=";
        for (const auto& vecInt : quantizationParams.outputIntervals) {
            results << ov::util::vector_to_string(vecInt) << ",";
        }
        results << "_fqShapes=" << ov::util::vector_to_string(quantizationParams.fqConstShapes)
                << "_withBias=" << withBias << "_withSwish=" << withSwish << "_convolutionType=" << convType
                << "_perChannelWeightsScale=" << quantizationParams.perChannelWeightsScale
                << "_targetDevice=" << utils::DEVICE_CPU;
        if (!testConfig.weightsShape.empty()) {
            const auto hint = testConfig.properties.find(ov::hint::inference_precision.name());
            results << "_Config=" << (hint == testConfig.properties.end() ? "Default" : hint->second.as<std::string>())
                    << CPUTestsBase::getTestCaseName(testConfig.cpuParams);
        }

        return results.str();
    }

protected:
    void SetUp() override {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, testConfig] =
            this->GetParam();
        targetDevice = utils::DEVICE_CPU;
        configuration = testConfig.properties;
        const auto hint = configuration.find(ov::hint::inference_precision.name());
        if (hint != configuration.end() && hint->second.as<element::Type>() == element::f16) {
            const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
            if (std::find(capabilities.begin(), capabilities.end(), "FP16") == capabilities.end()) {
                GTEST_SKIP() << "CPU does not support FP16 inference";
            }
        }
        const bool isDepthwise = convType == ConvType::Depthwise;
        auto weightsShape = testConfig.weightsShape;
        if (weightsShape.empty()) {
            switch (convType) {
            case ConvType::Regular:
                weightsShape = Shape{4, 3, 2, 2};
                break;
            case ConvType::Depthwise:
                weightsShape = Shape{3, 1, 1, 2, 2};
                break;
            case ConvType::Conv3D:
                weightsShape = Shape{4, 3, 2, 2, 2};
                break;
            }
        }
        const size_t numOutChannels = isDepthwise ? weightsShape[0] * weightsShape[1] : weightsShape[0];
        const auto weights = utils::make_constant(element::i8, weightsShape);
        ov::Shape scaleShape(weightsShape.size(), 1);
        std::vector<float> scaleValues{0.625F};
        if (quantizationParams.perChannelWeightsScale) {
            scaleShape[0] = numOutChannels;
            scaleValues.resize(numOutChannels);
            const auto& perChannelScales = quantizationParams.perChannelScales;
            for (size_t channel = 0; channel < numOutChannels; ++channel) {
                scaleValues[channel] = perChannelScales[channel % perChannelScales.size()];
            }
        }
        const auto scales = op::v0::Constant::create(element::f32, scaleShape, scaleValues);

        std::shared_ptr<Node> bias;
        if (withBias) {
            ov::Shape biasShape(weightsShape.size() - (isDepthwise ? 1 : 0), 1);
            biasShape[1] = numOutChannels;
            bias = std::make_shared<op::v0::Convert>(utils::make_constant(element::f16, biasShape), element::f32);
        }
        buildModel(weights, scales, bias, testConfig.withMatMul);
    }

    void buildModel(const std::shared_ptr<Node>& weights,
                    const std::shared_ptr<Node>& scales,
                    const std::shared_ptr<Node>& bias,
                    bool withMatMul) {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, testConfig] =
            GetParam();
        abs_threshold = quantizationParams.absoluteThreshold;
        targetDevice = utils::DEVICE_CPU;
        std::tie(inFmts, outFmts, priority, selectedType) = testConfig.cpuParams;
        if (selectedType != CPUTestsBase::any_type) {
            selectedType = makeSelectedTypeStr(selectedType, quantizationParams.expectedPrecision);
        }
        init_input_shapes({inputShape});
        ov::ParameterVector input_params{std::make_shared<op::v0::Parameter>(inputPrecision, inputDynamicShapes[0])};

        const auto& inputIntervals = quantizationParams.inputIntervals;
        const auto& outputIntervals = quantizationParams.outputIntervals;
        const auto fq_before = utils::make_fake_quantize(input_params[0],
                                                         inputPrecision,
                                                         256,
                                                         quantizationParams.fqConstShapes,
                                                         inputIntervals[0],
                                                         inputIntervals[1],
                                                         inputIntervals[2],
                                                         inputIntervals[3]);

        const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
        if (!testConfig.weightsShape.empty()) {
            ov::disable_constant_folding(convert);
        }
        const auto multiply = std::make_shared<op::v1::Multiply>(convert, scales);
        const size_t spatialRank = static_cast<size_t>(inputDynamicShapes[0].rank().get_length()) - 2;
        const auto strides = testConfig.strides.empty() ? Strides(spatialRank, 1) : testConfig.strides;
        const auto pads = testConfig.pads.empty() ? CoordinateDiff(spatialRank, 0) : testConfig.pads;
        const Strides dilations(spatialRank, 1);
        const auto padding = op::PadType::EXPLICIT;

        std::shared_ptr<Node> conv;
        if (convType == ConvType::Depthwise) {
            conv = utils::make_group_convolution(fq_before,
                                                 multiply,
                                                 inputPrecision,
                                                 strides,
                                                 pads,
                                                 pads,
                                                 dilations,
                                                 padding);
        } else {
            conv = std::make_shared<op::v1::Convolution>(fq_before, multiply, strides, pads, pads, dilations, padding);
        }

        auto fqInput = conv;
        if (bias) {
            fqInput = std::make_shared<op::v1::Add>(conv, bias);
        }
        if (withSwish) {
            fqInput = ov::test::utils::make_activation(fqInput,
                                                       inputPrecision,
                                                       ov::test::utils::ActivationTypes::Swish,
                                                       {},
                                                       {1.0F});
        }

        auto fq_after = ov::test::utils::make_fake_quantize(fqInput,
                                                            inputPrecision,
                                                            256,
                                                            {},
                                                            {outputIntervals[0][0]},
                                                            {outputIntervals[1][0]},
                                                            {outputIntervals[2][0]},
                                                            {outputIntervals[3][0]});

        if (!withMatMul) {
            function = create_ov_model(inputPrecision, input_params, fq_after, "ConvFQ");
            return;
        }

        auto matmul_const = ov::test::utils::make_constant(ov::element::i8, {1, 1});
        auto convert_mm = std::make_shared<op::v0::Convert>(matmul_const, inputPrecision);
        auto multiply_mm =
            std::make_shared<op::v1::Multiply>(convert_mm, op::v0::Constant::create(inputPrecision, {1, 1}, {0.1}));
        const auto matMul = std::make_shared<ov::op::v0::MatMul>(fq_after, multiply_mm, false, false);

        function = create_ov_model(inputPrecision, input_params, matMul, "ConvFQ");
    }
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::Tensor tensor;
        ov::test::utils::InputGenerateData in_data;
        const auto& intervals = std::get<2>(this->GetParam()).inputIntervals;
        const float low = *std::min_element(intervals[0].begin(), intervals[0].end());
        const float high = *std::max_element(intervals[1].begin(), intervals[1].end());
        in_data.start_from = low;
        in_data.range = static_cast<uint32_t>(std::ceil(high - low));
        in_data.resolution = 256;
        tensor =
            ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[0], in_data);
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
    void validate() override {
        SubgraphBaseTest::validate();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1u);
        const auto& conv = convolutions.front();
        const auto expectedPrecision = std::get<QuantizationParams>(GetParam()).expectedPrecision;
        EXPECT_EQ(conv->get_rt_info().at(exec_model_info::RUNTIME_PRECISION).as<element::Type>(), expectedPrecision);
        CheckPluginRelatedResults(compiledModel, "Convolution");
        if (selectedType != CPUTestsBase::any_type) {
            EXPECT_EQ(conv->get_output_element_type(0), expectedPrecision);
            for (const auto& input : conv->inputs()) {
                EXPECT_EQ(input.get_element_type(), expectedPrecision);
            }
        }
    }
};

TEST_P(ConvAndFQ, CompareWithRefs) {
    run();
}

namespace {

#if defined(OPENVINO_ARCH_ARM64)
// The floating fallback requires the low-precision passes enabled by default on ARM64.
ConvAndFQTestParams makeFallbackParams(ov::AnyMap properties, element::Type precision) {
    properties.insert(ov::num_streams(1));
    properties.insert(ov::inference_num_threads(1));
    const std::vector<std::vector<float>> intervals{{-0.5f}, {127.0f}, {-0.5f}, {127.0f}};
    // The channel product must exceed 2048 for oneDNN to select ACL GEMM on SVE.
    const ConvAndFQConfig config{properties, {160, 16, 3, 3}, {2, 2}, {1, 1}, {{nhwc}, {nhwc}, {}, ".*acl"}, false};
    // Allow two output FQ quanta for f16 rounding after moving scales.
    const QuantizationParams quantization{intervals,
                                          intervals,
                                          {},
                                          precision,
                                          true,
                                          1.0f + 1e-5f,
                                          {0.0009765625f, 0.001953125f, 0.0029296875f, 0.00390625f}};
    return {InputShape{{}, {{1, 16, 32, 32}}}, element::f32, quantization, true, false, ConvType::Regular, config};
}

// The shared CPU test configuration supplies f32 when no hint is specified.
INSTANTIATE_TEST_SUITE_P(smoke_LPConvFallback_CPU,
                         ConvAndFQ,
                         ::testing::Values(makeFallbackParams(cpu_f16_plugin_config, element::f16),
                                           makeFallbackParams(cpu_f32_plugin_config, element::f32),
                                           makeFallbackParams(empty_plugin_config, element::f32)),
                         ConvAndFQ::getTestCaseName);

class LPConvFallbackZeroPoint : public SubgraphBaseStaticTest {
protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        abs_threshold = 0;
        rel_threshold = 0;

        const auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 1, 2, 2});
        const auto inputFQ =
            utils::make_fake_quantize(input, element::f32, 256, {}, {-32.0f}, {223.0f}, {-32.0f}, {223.0f});
        const auto weights = op::v0::Constant::create(element::i8, Shape{2, 1, 2, 2}, {1, 0, 1, 1, -1, 0, -1, -1});
        const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
        const auto scales = op::v0::Constant::create(element::f32, Shape{2, 1, 1, 1}, {0.03125f, 0.0625f});
        const auto multiply = std::make_shared<op::v1::Multiply>(convert, scales);
        const auto convolution = std::make_shared<op::v1::Convolution>(inputFQ,
                                                                       multiply,
                                                                       Strides{1, 1},
                                                                       CoordinateDiff{0, 0},
                                                                       CoordinateDiff{0, 0},
                                                                       Strides{1, 1});
        const auto bias = op::v0::Constant::create(element::f32, Shape{1, 2, 1, 1}, {0.25f, 0.5f});
        const auto add = std::make_shared<op::v1::Add>(convolution, bias);
        const auto swish = std::make_shared<op::v4::Swish>(add);
        const auto outputFQ =
            utils::make_fake_quantize(swish, element::f32, 256, {}, {-1.28f}, {1.27f}, {0.0f}, {255.0f});
        const auto output = std::make_shared<op::v0::Convert>(outputFQ, element::u8);
        function = std::make_shared<Model>(OutputVector{output}, ParameterVector{input}, "LPConvFallbackZeroPoint");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        auto tensor = ov::Tensor(element::f32, targetInputStaticShapes.front());
        std::fill_n(tensor.data<float>(), tensor.get_size(), 0.0f);
        inputs = {{function->get_parameters().front(), tensor}};
    }
};

TEST_F(LPConvFallbackZeroPoint, smoke_CompareWithRefs) {
    run();
}

class ConvAndFQZeroPointRounding : public ConvAndFQ {
protected:
    void SetUp() override {
        const auto weights =
            op::v0::Constant::create(element::i8, {4, 4, 1, 1}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
        const auto scales = op::v0::Constant::create(element::f32, {4, 1, 1, 1}, {0.012F, 0.011F, 0.014F, 0.017F});
        const auto bias = op::v0::Constant::create(element::f32, {1, 4, 1, 1}, {0.012F, -0.018F, 0.032F, -0.041F});
        buildModel(weights, scales, bias, false);
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto input = function->input();
        Tensor tensor(input.get_element_type(), targetInputStaticShapes[0]);
        std::fill_n(tensor.data<float>(), tensor.get_size(), 0.0F);
        inputs.insert({input.get_node_shared_ptr(), tensor});
    }
};

TEST_P(ConvAndFQZeroPointRounding, CompareWithRefs) {
    run();
}

// The destination range puts -255 * low / (high - low) just below 128 in float.
// Truncating to 127 shifts the output by one bin (~0.0061), above the 0.001 tolerance.
const QuantizationParams zeroPointRoundingParams{{{0.F}, {0.64194745F}, {0.F}, {0.64194745F}},
                                                 {{-0.78389084F}, {0.777767F}, {-0.78389084F}, {0.777767F}},
                                                 {},
                                                 element::u8,
                                                 true,
                                                 1e-3};

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQZeroPointRounding_CPU,
                         ConvAndFQZeroPointRounding,
                         ::testing::Combine(::testing::Values(InputShape{{}, {{1, 4, 4, 4}}}),
                                            ::testing::Values(element::f32),
                                            ::testing::Values(zeroPointRoundingParams),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ConvAndFQConfig{})),
                         ConvAndFQZeroPointRounding::getTestCaseName);

// Conv1 has an i8 input. Its output FQ uses i8, so conv2 receives an i8 zero point.
// ACL cannot fuse the i8 zero point. Conv2 uses the f32 precision set by the test framework.
class ConvAndFQChainedI8ZeroPoint : public ConvAndFQ {
protected:
    void SetUp() override {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, testConfig] =
            GetParam();
        abs_threshold = quantizationParams.absoluteThreshold;
        targetDevice = utils::DEVICE_CPU;
        std::tie(inFmts, outFmts, priority, selectedType) = CPUSpecificParams{{}, {}, {}, CPUTestsBase::any_type};
        init_input_shapes({inputShape});
        ov::ParameterVector input_params{std::make_shared<op::v0::Parameter>(inputPrecision, inputDynamicShapes[0])};

        auto convBlock = [](const std::shared_ptr<Node>& input,
                            size_t inChannels,
                            float low,
                            float high,
                            const std::string& name) -> std::shared_ptr<Node> {
            const auto weights = utils::make_constant(element::i8, ov::Shape{4, inChannels, 2, 2});
            const auto scales = op::v0::Constant::create(element::f32, {4, 1, 1, 1}, {0.02F, 0.025F, 0.03F, 0.035F});
            const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
            const auto multiply = std::make_shared<op::v1::Multiply>(convert, scales);
            const auto conv = std::make_shared<op::v1::Convolution>(input,
                                                                    multiply,
                                                                    Strides{1, 1},
                                                                    CoordinateDiff{0, 0},
                                                                    CoordinateDiff{0, 0},
                                                                    Strides{1, 1},
                                                                    op::PadType::EXPLICIT);
            conv->set_friendly_name(name);
            const auto bias =
                std::make_shared<op::v0::Convert>(utils::make_constant(element::f16, ov::Shape{1, 4, 1, 1}),
                                                  element::f32);
            const auto add = std::make_shared<op::v1::Add>(conv, bias);
            auto fq_after =
                ov::test::utils::make_fake_quantize(add, element::f32, 256, {}, {low}, {high}, {low}, {high});

            return fq_after;
        };

        const auto& inputIntervals = quantizationParams.inputIntervals;
        const auto& outputIntervals = quantizationParams.outputIntervals;
        const auto fq_before = utils::make_fake_quantize(input_params[0],
                                                         inputPrecision,
                                                         256,
                                                         quantizationParams.fqConstShapes,
                                                         inputIntervals[0],
                                                         inputIntervals[1],
                                                         inputIntervals[2],
                                                         inputIntervals[3]);
        const auto conv1_fq = convBlock(fq_before, 3, outputIntervals[0][0], outputIntervals[1][0], "conv1");
        const auto conv2_fq = convBlock(conv1_fq, 4, outputIntervals[0][0], outputIntervals[1][0], "conv2");
        const auto pool =
            std::make_shared<op::v1::MaxPool>(conv2_fq, Strides{1, 1}, Shape{0, 0}, Shape{0, 0}, Shape{2, 2});
        function = create_ov_model(inputPrecision, input_params, pool, "ConvChainFQ");
    }

    void validate() override {
        SubgraphBaseTest::validate();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 2u);
        for (const auto& conv : convolutions) {
            const auto precision = conv->get_rt_info().at(exec_model_info::RUNTIME_PRECISION).as<element::Type>();
            if (conv->get_friendly_name() == "conv1") {
                EXPECT_EQ(precision, element::i8);
            }

            if (conv->get_friendly_name() == "conv2") {
                EXPECT_EQ(precision, std::get<QuantizationParams>(GetParam()).expectedPrecision);
            }
        }
        CheckPluginRelatedResults(compiledModel, "Convolution");
    }
};

TEST_P(ConvAndFQChainedI8ZeroPoint, CompareWithRefs) {
    run();
}

const QuantizationParams chainedI8ZeroPointParams{{{-1.45F}, {1.44F}, {-1.45F}, {1.44F}},
                                                  {{0.F}, {2.55F}, {0.F}, {2.55F}},
                                                  {},
                                                  element::f32,
                                                  true};

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQChainedI8ZeroPoint_CPU,
                         ConvAndFQChainedI8ZeroPoint,
                         ::testing::Combine(::testing::Values(InputShape{{}, {{1, 3, 8, 8}}}),
                                            ::testing::Values(element::f32),
                                            ::testing::Values(chainedI8ZeroPointParams),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ConvAndFQConfig{})),
                         ConvAndFQChainedI8ZeroPoint::getTestCaseName);
#endif

std::vector<InputShape> inputShapes{{{}, {{4, 3, 2, 2}}}, {{-1, 3, -1, 2}, {{1, 3, 4, 2}}}};
std::vector<InputShape> inputShapes3D{{{}, {{4, 3, 2, 2, 2}}}};

#if defined(OPENVINO_ARCH_ARM64)
const element::Type expectedConvPrecBySignedFQRange = element::i8;
const element::Type expectedConvPrecByUnsignedFQRange = element::u8;
const element::Type expectedConvPrecZeroPointNoBias = element::i8;
const element::Type expectedConvPrecPerTensorZeroPointWithBias = element::u8;
#else
const element::Type expectedConvPrecBySignedFQRange = element::f32;
const element::Type expectedConvPrecByUnsignedFQRange = element::f32;
const element::Type expectedConvPrecZeroPointNoBias = element::f32;
const element::Type expectedConvPrecPerTensorZeroPointWithBias = element::f32;
#endif

const std::vector<std::vector<float>> signedIntervals{{-1.28f}, {1.27f}, {-1.28f}, {1.27f}};
const std::vector<std::vector<float>> unsignedIntervals{{0.f}, {2.55f}, {0.f}, {2.55f}};

std::vector<QuantizationParams> quantizationParams{
    {signedIntervals, signedIntervals, {}, expectedConvPrecBySignedFQRange, false},        // i8 -> i8, per-tensor
    {unsignedIntervals, unsignedIntervals, {}, expectedConvPrecByUnsignedFQRange, false},  // u8 -> u8, per-tensor
    {signedIntervals, signedIntervals, {}, expectedConvPrecBySignedFQRange, true},         // i8 -> i8, per-channel
};

std::vector<QuantizationParams> mixedOutputQuantizationParams{
    {unsignedIntervals, signedIntervals, {}, expectedConvPrecByUnsignedFQRange, false},  // u8 -> i8
    {signedIntervals, unsignedIntervals, {}, expectedConvPrecBySignedFQRange, false},    // i8 -> u8
};

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_CPU,
                         ConvAndFQ,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(quantizationParams),
                                            ::testing::Values(false, true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ConvAndFQConfig{})),
                         ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQMixedOutput_CPU,
                         ConvAndFQ,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(mixedOutputQuantizationParams),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ConvAndFQConfig{})),
                         ConvAndFQ::getTestCaseName);

// upstream ACL's dequantize-to-F32 convolution path (int8_dequantize_f32_path) only accepts
// QASYMM8_SIGNED (i8) src, not u8, so a u8-src Swish conv currently falls back to plain f32
// need to update this test later after upstream ACL has supported u8 src
std::vector<QuantizationParams> withSwishQuantizationParams{
    {signedIntervals, signedIntervals, {}, expectedConvPrecBySignedFQRange, false},  // i8 -> i8, per-tensor
    {unsignedIntervals, unsignedIntervals, {}, element::f32, false},  // u8 -> u8, per-tensor (fallbacks to f32)
    {signedIntervals, signedIntervals, {}, expectedConvPrecBySignedFQRange, true},  // i8 -> i8, per-channel
};

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_withSwish_CPU,
                         ConvAndFQ,
                         ::testing::Combine(::testing::Values(inputShapes.front()),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(withSwishQuantizationParams),
                                            ::testing::Values(true),  // withBias
                                            ::testing::Values(true),  // withSwish
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ConvAndFQConfig{})),
                         ConvAndFQ::getTestCaseName);

const std::vector<std::vector<float>> asymmetricIntervals{{-0.32f}, {2.23f}, {-0.32f}, {2.23f}};  // zp = 32
const std::vector<std::vector<float>> perChannelAsymmetricIntervals{{-0.32f, -0.64f, -0.26f},     // zp = 32, 64, 26
                                                                    {2.23f, 1.91f, 2.29f},
                                                                    {-0.32f, -0.64f, -0.26f},
                                                                    {2.23f, 1.91f, 2.29f}};

std::vector<QuantizationParams> asymmetricZeroPointParams{
    {asymmetricIntervals, signedIntervals, {}, expectedConvPrecZeroPointNoBias, false},  // per-tensor zp
    {perChannelAsymmetricIntervals,
     signedIntervals,
     {1, 3, 1, 1},
     expectedConvPrecZeroPointNoBias,
     false},  // per-channel zp
};

std::vector<QuantizationParams> asymmetricZeroPointWithBiasParams{
    {asymmetricIntervals, signedIntervals, {}, expectedConvPrecPerTensorZeroPointWithBias, false},  // per-tensor zp
    {perChannelAsymmetricIntervals, signedIntervals, {1, 3, 1, 1}, element::f32, false},            // per-channel zp
};

// LPT GroupConvolutionTransformation is disabled on ARM -> expected precision f32
std::vector<QuantizationParams> asymmetricZeroPointDepthwiseParams{
    {asymmetricIntervals, signedIntervals, {}, element::f32, false},                      // per-tensor zp
    {perChannelAsymmetricIntervals, signedIntervals, {1, 3, 1, 1}, element::f32, false},  // per-channel zp
};

// ACL cannot fuse the zero point into a 3D convolution. The convolution falls back to f32.
std::vector<QuantizationParams> asymmetricZeroPoint3DParams{
    {asymmetricIntervals, signedIntervals, {}, element::f32, false},  // per-tensor zp
};

// no bias -> FQ tail stays i8, so the zero point is not fused (same as 4D no-bias) and the Subtract stays
std::vector<QuantizationParams> asymmetricZeroPoint3DNoBiasParams{
    {asymmetricIntervals, signedIntervals, {}, expectedConvPrecZeroPointNoBias, false},  // per-tensor zp
};

std::vector<QuantizationParams> withSwishDynamicQuantizationParams{
    {signedIntervals, signedIntervals, {}, expectedConvPrecBySignedFQRange, false},  // i8 -> i8, per-tensor
    {unsignedIntervals, unsignedIntervals, {}, element::f32, false},  // u8 -> u8, per-tensor (fallbacks to f32)
    {signedIntervals, signedIntervals, {}, element::f32, true},       // i8 -> f32, per-channel (fallbacks to f32)
};

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvAndFQ_asymmetricZeroPointNoBias_CPU,
    ConvAndFQ,
    ::testing::Combine(::testing::ValuesIn(inputShapes),
                       ::testing::Values(element::f32),
                       ::testing::ValuesIn(asymmetricZeroPointParams),
                       ::testing::Values(false),  // withBias adds Add(bias) between the Convolution and the output FQ
                       ::testing::Values(false),  // withSwish
                       ::testing::Values(ConvType::Regular),
                       ::testing::Values(ConvAndFQConfig{})),
    ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvAndFQ_asymmetricZeroPointWithBias_CPU,
    ConvAndFQ,
    ::testing::Combine(::testing::ValuesIn(inputShapes),
                       ::testing::Values(element::f32),
                       ::testing::ValuesIn(asymmetricZeroPointWithBiasParams),
                       ::testing::Values(true),   // withBias adds Add(bias) between the Convolution and the output FQ.
                       ::testing::Values(false),  // withSwish
                       ::testing::Values(ConvType::Regular),
                       ::testing::Values(ConvAndFQConfig{})),
    ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvAndFQ_asymmetricZeroPointDepthwise_CPU,
    ConvAndFQ,
    ::testing::Combine(::testing::ValuesIn(inputShapes),
                       ::testing::Values(element::f32),
                       ::testing::ValuesIn(asymmetricZeroPointDepthwiseParams),
                       ::testing::Values(true),   // withBias adds Add(bias) between the Convolution and the output FQ.
                       ::testing::Values(false),  // withSwish
                       ::testing::Values(ConvType::Depthwise),
                       ::testing::Values(ConvAndFQConfig{})),
    ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvAndFQ_asymmetricZeroPoint3D_CPU,
    ConvAndFQ,
    ::testing::Combine(::testing::ValuesIn(inputShapes3D),
                       ::testing::Values(element::f32),
                       ::testing::ValuesIn(asymmetricZeroPoint3DParams),
                       ::testing::Values(true),   // withBias adds Add(bias) between the Convolution and the output FQ.
                       ::testing::Values(false),  // withSwish
                       ::testing::Values(ConvType::Conv3D),
                       ::testing::Values(ConvAndFQConfig{})),
    ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvAndFQ_asymmetricZeroPoint3DNoBias_CPU,
    ConvAndFQ,
    ::testing::Combine(::testing::ValuesIn(inputShapes3D),
                       ::testing::Values(element::f32),
                       ::testing::ValuesIn(asymmetricZeroPoint3DNoBiasParams),
                       ::testing::Values(false),  // withBias adds Add(bias) between the Convolution and the output FQ.
                       ::testing::Values(false),  // withSwish
                       ::testing::Values(ConvType::Conv3D),
                       ::testing::Values(ConvAndFQConfig{})),
    ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_withSwish_CPU_Dynamic,
                         ConvAndFQ,
                         ::testing::Combine(::testing::Values(inputShapes.back()),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(withSwishDynamicQuantizationParams),
                                            ::testing::Values(true),  // withBias
                                            ::testing::Values(true),  // withSwish
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ConvAndFQConfig{})),
                         ConvAndFQ::getTestCaseName);
}  // namespace
}  // namespace test
}  // namespace ov
