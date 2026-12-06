// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <tuple>

#include "common_test_utils/node_builders/activation.hpp"
#include "common_test_utils/node_builders/group_convolution.hpp"
#include "internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/util/common_util.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "snippets/pass/tokenization.hpp"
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
};

typedef std::tuple<InputShape,          // input shape
                   element::Type,       // input precision
                   QuantizationParams,  // quantization parameters
                   bool,                // bias presence
                   bool,                // swish presence
                   ConvType,            // convolution type
                   std::string          // device name
                   >
    ConvAndFQTestParams;

class ConvAndFQ : public testing::WithParamInterface<ConvAndFQTestParams>,
                  virtual public SubgraphBaseTest,
                  public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvAndFQTestParams>& obj) {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, targetName] =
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
                << "_targetDevice=" << targetName;

        return results.str();
    }

protected:
    void SetUp() override {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, targetName] =
            this->GetParam();
        const bool isDepthwise = convType == ConvType::Depthwise;
        const size_t numOutChannels = isDepthwise ? 3 : 4;
        ov::Shape weightsShape;
        switch (convType) {
        case ConvType::Regular:
            weightsShape = ov::Shape{4, 3, 2, 2};
            break;
        case ConvType::Depthwise:
            weightsShape = ov::Shape{3, 1, 1, 2, 2};
            break;
        case ConvType::Conv3D:
            weightsShape = ov::Shape{4, 3, 2, 2, 2};
            break;
        }
        const auto weights = utils::make_constant(element::i8, weightsShape);
        ov::Shape scaleShape(weightsShape.size(), 1);
        std::vector<float> scaleValues{0.625F};
        if (quantizationParams.perChannelWeightsScale) {
            scaleShape[0] = numOutChannels;
            scaleValues = {0.02F, 0.025F, 0.03F, 0.035F};
            scaleValues.resize(numOutChannels);
        }
        const auto scales = op::v0::Constant::create(element::f32, scaleShape, scaleValues);

        std::shared_ptr<Node> bias;
        if (withBias) {
            ov::Shape biasShape(weightsShape.size() - (isDepthwise ? 1 : 0), 1);
            biasShape[1] = numOutChannels;
            bias = std::make_shared<op::v0::Convert>(utils::make_constant(element::f16, biasShape), element::f32);
        }
        buildModel(weights, scales, bias, true);
    }

    void buildModel(const std::shared_ptr<Node>& weights,
                    const std::shared_ptr<Node>& scales,
                    const std::shared_ptr<Node>& bias,
                    bool withMatMul) {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, targetName] =
            GetParam();
        abs_threshold = quantizationParams.absoluteThreshold;
        targetDevice = targetName;
        std::tie(inFmts, outFmts, priority, selectedType) = CPUSpecificParams{{}, {}, {}, CPUTestsBase::any_type};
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
        const auto multiply = std::make_shared<op::v1::Multiply>(convert, scales);
        const size_t spatialRank = static_cast<size_t>(inputDynamicShapes[0].rank().get_length()) - 2;
        const Strides strides(spatialRank, 1);
        const CoordinateDiff pads(spatialRank, 0);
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
    void runAndCheckConvolution() {
        run();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1u);
        EXPECT_EQ(convolutions.front()->get_rt_info().at(exec_model_info::RUNTIME_PRECISION).as<element::Type>(),
                  std::get<QuantizationParams>(GetParam()).expectedPrecision);
        CheckPluginRelatedResults(compiledModel, "Convolution");
    }
};

TEST_P(ConvAndFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    runAndCheckConvolution();
}

#if defined(OPENVINO_ARCH_ARM64)
namespace {

auto sdotScalar(float value) {
    return op::v0::Constant::create(element::f32, Shape{}, {value});
}

TEST(smoke_SdotConvolutionCPU, U8Oc16DirectExecution) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    ov::Core core;
    constexpr size_t batch = 2;
    constexpr size_t ic = 3;
    constexpr size_t height = 16;
    constexpr size_t width = 65;
    for (const size_t oc : {16U, 32U, 64U}) {
        SCOPED_TRACE(::testing::Message() << "oc=" << oc);
        const Shape inShape{batch, ic, height, width};
        const auto param = std::make_shared<op::v0::Parameter>(element::u8, inShape);
        std::vector<int8_t> wData(oc * ic * 3 * 3);
        for (size_t i = 0; i < wData.size(); ++i) {
            wData[i] = static_cast<int8_t>(static_cast<int>((i * 19 + 7) % 31) - 15);
        }
        const auto weights = op::v0::Constant::create(element::i8, Shape{oc, ic, 3, 3}, wData);
        const auto conv = std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
            element::TypeVector{element::f32, element::f32},
            element::TypeVector{element::f32},
            op::TemporaryReplaceOutputType(param, element::f32).get(),
            op::TemporaryReplaceOutputType(weights, element::f32).get(),
            Strides{1, 1},
            CoordinateDiff{1, 1},
            CoordinateDiff{1, 1},
            Strides{1, 1});
        const auto model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{param});
        auto compiled = core.compile_model(model,
                                           utils::DEVICE_CPU,
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        const auto convs = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convs.size(), 1U);
        EXPECT_EQ(convs.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>(), "jit_I8");
        auto req = compiled.create_infer_request();
        auto input = req.get_input_tensor();
        auto* inPtr = input.data<uint8_t>();
        for (size_t i = 0; i < input.get_size(); ++i) {
            inPtr[i] = static_cast<uint8_t>((i * 37 + 13) & 0xff);
        }
        req.infer();
        const auto output = req.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (Shape{batch, oc, height, width}));
        const auto* outPtr = output.data<const float>();
        for (size_t b = 0; b < batch; ++b) {
            for (size_t cOut = 0; cOut < oc; ++cOut) {
                for (size_t y = 0; y < height; ++y) {
                    for (size_t x = 0; x < width; ++x) {
                        int32_t acc = 0;
                        for (size_t cIn = 0; cIn < ic; ++cIn) {
                            for (size_t ky = 0; ky < 3; ++ky) {
                                const size_t iy = y + ky - 1;
                                if (iy >= height) {
                                    continue;
                                }
                                for (size_t kx = 0; kx < 3; ++kx) {
                                    const size_t ix = x + kx - 1;
                                    if (ix >= width) {
                                        continue;
                                    }
                                    const uint8_t a = inPtr[((b * ic + cIn) * height + iy) * width + ix];
                                    const int8_t w = wData[((cOut * ic + cIn) * 3 + ky) * 3 + kx];
                                    acc += static_cast<int32_t>(a) * static_cast<int32_t>(w);
                                }
                            }
                        }
                        const size_t idx = ((b * oc + cOut) * height + y) * width + x;
                        ASSERT_FLOAT_EQ(outPtr[idx], static_cast<float>(acc))
                            << "b=" << b << " oc=" << cOut << " y=" << y << " x=" << x;
                    }
                }
            }
        }
    }
}

TEST(smoke_SdotConvolutionCPU, SelectsJitOnlyForZeroPointZero) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    ov::Core core;
    for (const auto& [low, biasFirst, pdpd] : {std::tuple{0.F, false, false},
                                               std::tuple{0.F, true, false},
                                               std::tuple{-0.32F, false, false},
                                               std::tuple{0.F, false, true}}) {
        SCOPED_TRACE(::testing::Message() << "low=" << low << ", biasFirst=" << biasFirst << ", pdpd=" << pdpd);
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 3, 32, 65});
        const auto lo = sdotScalar(low);
        const auto hi = sdotScalar(low + 2.55F);
        const auto data = std::make_shared<op::v0::FakeQuantize>(param, lo, hi, lo, hi, 256);
        const auto weights = op::v0::Constant::create(element::i8, Shape{16, 3, 3, 3}, {1});
        const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
        const auto scaled = std::make_shared<op::v1::Multiply>(convert, sdotScalar(0.02F));
        const auto conv = std::make_shared<op::v1::Convolution>(data,
                                                                scaled,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        const auto biasValue =
            pdpd ? op::v0::Constant::create(element::f32, Shape{1, 16, 1, 1}, {-0.2F}) : sdotScalar(-0.2F);
        const auto broadcast = pdpd ? op::AutoBroadcastSpec(op::AutoBroadcastType::PDPD, 0)
                                    : op::AutoBroadcastSpec(op::AutoBroadcastType::NUMPY);
        const auto bias = biasFirst ? std::make_shared<op::v1::Add>(biasValue, conv, broadcast)
                                    : std::make_shared<op::v1::Add>(conv, biasValue, broadcast);
        const auto prelu = std::make_shared<op::v0::PRelu>(bias, sdotScalar(0.1F));
        const auto model = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{param});
        auto compiled = core.compile_model(model,
                                           utils::DEVICE_CPU,
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        auto request = compiled.create_infer_request();
        auto input = request.get_input_tensor();
        std::fill_n(input.data<float>(), input.get_size(), 1.F);
        request.infer();

        const auto convolutions = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto impl = convolutions.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>();
#    if defined(ANDROID) || defined(__ANDROID__)
        EXPECT_NE(impl, "jit_I8");
#    else
        EXPECT_EQ(impl == "jit_I8", low == 0.F);
#    endif
        const auto output = request.get_output_tensor();
        EXPECT_NEAR(output.data<const float>()[0], 0.04F, 0.002F);
        EXPECT_NEAR(output.data<const float>()[66], 0.34F, 0.002F);
    }
}

TEST(smoke_SdotConvolutionCPU, SpatialAddMatchesReference) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    constexpr size_t batches = 2, channels = 16, height = 8, width = 128;
    const auto param = std::make_shared<op::v0::Parameter>(element::f32, Shape{batches, 3, height, width});
    const auto low = sdotScalar(0.F);
    const auto high = sdotScalar(2.55F);
    const auto data = std::make_shared<op::v0::FakeQuantize>(param, low, high, low, high, 256);
    const auto weights = op::v0::Constant::create(element::i8, Shape{channels, 3, 3, 3}, {1});
    const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
    std::vector<float> channelScales(channels);
    for (size_t channel = 0; channel < channels; ++channel) {
        channelScales[channel] = 0.02F * static_cast<float>(channel + 1);
    }
    const auto scales = op::v0::Constant::create(element::f32, Shape{channels, 1, 1, 1}, channelScales);
    const auto scaled = std::make_shared<op::v1::Multiply>(convert, scales);
    const auto conv = std::make_shared<op::v1::Convolution>(data,
                                                            scaled,
                                                            Strides{1, 1},
                                                            CoordinateDiff{1, 1},
                                                            CoordinateDiff{1, 1},
                                                            Strides{1, 1});
    std::vector<float> biasValues(batches * height);
    for (size_t row = 0; row < biasValues.size(); ++row) {
        biasValues[row] = static_cast<float>(row + 1);
    }
    const auto spatialBias = op::v0::Constant::create(element::f32, Shape{batches, 1, height, 1}, biasValues);
    ov::Core core;
    for (const bool biasFirst : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "biasFirst=" << biasFirst);
        const auto add = biasFirst ? std::make_shared<op::v1::Add>(spatialBias, conv)
                                   : std::make_shared<op::v1::Add>(conv, spatialBias);
        const auto prelu = std::make_shared<op::v0::PRelu>(add, sdotScalar(0.1F));
        const auto model = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{param});
        auto compiled = core.compile_model(model, utils::DEVICE_CPU, ov::hint::inference_precision(element::f32));
        auto request = compiled.create_infer_request();
        auto input = request.get_input_tensor();
        std::fill_n(input.data<float>(), input.get_size(), 0.F);
        request.infer();

        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (Shape{batches, channels, height, width}));
        const auto* values = output.data<const float>();
        for (size_t index = 0; index < output.get_size(); ++index) {
            const auto batch = index / (channels * height * width);
            const auto row = (index / width) % height;
            ASSERT_FLOAT_EQ(values[index], biasValues[batch * height + row]) << "index=" << index;
        }
    }
}

class ConvAndFQSdotOc1 : public testing::WithParamInterface<bool>, public SubgraphBaseTest, public CPUTestsBase {
protected:
    static constexpr uint8_t zeroPoint = 116;

    void SetUp() override {
        const bool asymmetric = GetParam();
        targetDevice = utils::DEVICE_CPU;
        selectedType = asymmetric ? "jit_I8" : "jit_i8";
        configuration = {ov::hint::inference_precision(element::f32),
                         ov::intel_cpu::snippets_mode(asymmetric ? ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK
                                                                 : ov::intel_cpu::SnippetsMode::DISABLE)};
        constexpr size_t channels = 28;
        const Shape inputShape{1, channels, 32, 65};
        init_input_shapes(static_partial_shapes_to_test_representation({inputShape}));
        const auto param = std::make_shared<op::v0::Parameter>(asymmetric ? element::u8 : element::i8, inputShape);
        Output<Node> data = param;
        Output<Node> referenceData = std::make_shared<op::v0::Convert>(param, element::f32);
        const element::TypeVector f32Inputs{element::f32, element::f32};
        const element::TypeVector f32Output{element::f32};
        if (asymmetric) {
            const auto zp = op::v0::Constant::create(element::u8, Shape{1, channels, 1, 1}, {zeroPoint});
            const auto sub = std::make_shared<op::TypeRelaxed<op::v1::Subtract>>(
                f32Inputs,
                f32Output,
                op::TemporaryReplaceOutputType(param, element::f32).get(),
                op::TemporaryReplaceOutputType(zp, element::f32).get());
            sub->set_friendly_name("ActivationZeroPointSubtract");
            // Tokenize the epilogue, but leave the subtract visible to the zero-point fusion.
            snippets::pass::SetSnippetsNodeType(sub, snippets::pass::SnippetsNodeType::SkippedByPlugin);
            data = sub;
            referenceData = std::make_shared<op::v1::Subtract>(referenceData, sdotScalar(zeroPoint));
        }
        std::vector<int8_t> weights(channels * 9);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<int8_t>(static_cast<int>(i % 7) - 2);
        }
        const Shape filterShape{1, channels, 3, 3};
        const auto filter = op::v0::Constant::create(element::i8, filterShape, weights);
        const Strides strides{1, 1};
        const CoordinateDiff padsBegin{0, 1};
        const CoordinateDiff padsEnd{2, 1};
        const auto conv = std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
            f32Inputs,
            f32Output,
            op::TemporaryReplaceOutputType(data, element::f32).get(),
            op::TemporaryReplaceOutputType(filter, element::f32).get(),
            strides,
            padsBegin,
            padsEnd,
            strides);
        const auto refFilter = op::v0::Constant::create(element::f32, filterShape, weights);
        const auto refConv =
            std::make_shared<op::v1::Convolution>(referenceData, refFilter, strides, padsBegin, padsEnd, strides);
        const auto epilogue = [asymmetric](const Output<Node>& input) -> Output<Node> {
            if (asymmetric) {
                const auto scale = sdotScalar(0.125F);
                return std::make_shared<op::v1::Multiply>(std::make_shared<op::v0::PRelu>(input, scale), scale);
            }
            return std::make_shared<op::v1::Add>(input,
                                                 op::v0::Constant::create(element::f32, Shape{1, 1, 1, 1}, {7.F}));
        };
        function = std::make_shared<Model>(OutputVector{epilogue(conv)}, ParameterVector{param});
        functionRefs = std::make_shared<Model>(OutputVector{epilogue(refConv)}, ParameterVector{param})->clone();
        abs_threshold = 1e-6;
        rel_threshold = 1e-6;
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const bool asymmetric = GetParam();
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            const auto value = static_cast<int>(i % 23) - 11;
            if (asymmetric) {
                tensor.data<uint8_t>()[i] = static_cast<uint8_t>(value + zeroPoint);
            } else {
                tensor.data<int8_t>()[i] = static_cast<int8_t>(value);
            }
        }
        inputs = {{param, tensor}};
    }
};

TEST_P(ConvAndFQSdotOc1, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
    if (GetParam()) {
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto names = convolutions.front()->get_rt_info().at(exec_model_info::ORIGINAL_NAMES).as<std::string>();
        EXPECT_NE(names.find("ActivationZeroPointSubtract"), std::string::npos);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotSignedOc1, ConvAndFQSdotOc1, testing::Values(false));
#    if !defined(ANDROID) && !defined(__ANDROID__)
INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotUnsignedOc1, ConvAndFQSdotOc1, testing::Values(true));
#    endif

}  // namespace
#endif

namespace {

#if defined(OPENVINO_ARCH_ARM64)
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
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    runAndCheckConvolution();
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
                                            ::testing::Values(utils::DEVICE_CPU)),
                         ConvAndFQZeroPointRounding::getTestCaseName);

// conv1 has a signed (i8) input -> its unsigned output FQ is forced to i8, so conv2 gets an i8 zero point
// i8 zero point is not fusable on ARM, so conv2 must fall back to fp16 instead of i8 with an unfused Subtract
class ConvAndFQChainedI8ZeroPoint : public ConvAndFQ {
protected:
    void SetUp() override {
        const auto& [inputShape, inputPrecision, quantizationParams, withBias, withSwish, convType, targetName] =
            GetParam();
        abs_threshold = quantizationParams.absoluteThreshold;
        targetDevice = targetName;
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
};

TEST_P(ConvAndFQChainedI8ZeroPoint, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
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

const QuantizationParams chainedI8ZeroPointParams{{{-1.45F}, {1.44F}, {-1.45F}, {1.44F}},
                                                  {{0.F}, {2.55F}, {0.F}, {2.55F}},
                                                  {},
                                                  element::f16,
                                                  true};

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQChainedI8ZeroPoint_CPU,
                         ConvAndFQChainedI8ZeroPoint,
                         ::testing::Combine(::testing::Values(InputShape{{}, {{1, 3, 8, 8}}}),
                                            ::testing::Values(element::f32),
                                            ::testing::Values(chainedI8ZeroPointParams),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(utils::DEVICE_CPU)),
                         ConvAndFQChainedI8ZeroPoint::getTestCaseName);

TEST(smoke_SdotConvolutionCPU, MultiBlockOutputChannels) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    ov::Core core;
    for (const size_t oc : {32U, 64U}) {
        SCOPED_TRACE(::testing::Message() << "oc=" << oc);
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 3, 32, 65});
        const auto data = std::make_shared<op::v0::FakeQuantize>(param,
                                                                 sdotScalar(0.F),
                                                                 sdotScalar(2.55F),
                                                                 sdotScalar(0.F),
                                                                 sdotScalar(2.55F),
                                                                 256);
        std::vector<int8_t> wData(oc * 3 * 3 * 3);
        for (size_t i = 0; i < wData.size(); ++i) {
            wData[i] = static_cast<int8_t>(static_cast<int>(i % 5) - 1);
        }
        const auto weights = op::v0::Constant::create(element::i8, Shape{oc, 3, 3, 3}, wData);
        const auto scaled = std::make_shared<op::v1::Multiply>(std::make_shared<op::v0::Convert>(weights, element::f32),
                                                               sdotScalar(0.02F));
        const auto conv = std::make_shared<op::v1::Convolution>(data,
                                                                scaled,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        const auto bias = std::make_shared<op::v1::Add>(conv, sdotScalar(-0.2F));
        const auto prelu = std::make_shared<op::v0::PRelu>(bias, sdotScalar(0.1F));
        const auto model = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{param});

        auto compiled = core.compile_model(model,
                                           utils::DEVICE_CPU,
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        const auto convs = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convs.size(), 1U);
#    if defined(ANDROID) || defined(__ANDROID__)
        EXPECT_NE(convs.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>(), "jit_I8");
#    else
        EXPECT_EQ(convs.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>(), "jit_I8");
#    endif
        auto req = compiled.create_infer_request();
        auto input = req.get_input_tensor();
        std::fill_n(input.data<float>(), input.get_size(), 1.F);
        req.infer();
        const auto output = req.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (Shape{1, oc, 32, 65}));
        for (size_t i = 0; i < output.get_size(); ++i) {
            ASSERT_TRUE(std::isfinite(output.data<const float>()[i]));
        }
    }
}

#    if defined(OV_CPU_WITH_ACL) && !defined(ANDROID) && !defined(__ANDROID__) && !defined(_MSC_VER)
TEST(smoke_SparseI8mmConvolutionCPU, U8AndF32DispatchAndAccuracy) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    const auto* disableI8mmEnv = std::getenv("OV_CPU_ARM_DISABLE_I8MM");
    const bool i8mmEnabled = !disableI8mmEnv || std::string_view(disableI8mmEnv) != "1";

    ov::Core core;
    // 1. Requantized U8 output (< 512 channels, no LPT channel gate): 64 -> 64, W%4 == 1 tail.
    for (const auto& [inLo, inHi, withRelu] : {std::tuple{0.F, 25.5F, true}, std::tuple{-2.0F, 13.9375F, false}}) {
        SCOPED_TRACE(::testing::Message() << "inLo=" << inLo << " withRelu=" << withRelu);
        const Shape inShape{1, 64, 16, 65};
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inShape);
        const auto fqIn = utils::make_fake_quantize(param, element::f32, 256, {}, {inLo}, {inHi}, {inLo}, {inHi});
        const auto wei = op::v0::Constant::create(element::i8, Shape{64, 64, 3, 3}, {2});
        const auto wMul = std::make_shared<op::v1::Multiply>(std::make_shared<op::v0::Convert>(wei, element::f32),
                                                             sdotScalar(0.001F));
        const auto conv = std::make_shared<op::v1::Convolution>(fqIn,
                                                                wMul,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        const auto bias = op::v0::Constant::create(element::f32, Shape{1, 64, 1, 1}, std::vector<float>(64, 0.1F));
        std::shared_ptr<Node> cur = std::make_shared<op::v1::Add>(conv, bias);
        if (withRelu) {
            cur = std::make_shared<op::v0::Relu>(cur);
        }
        const auto fqOut = utils::make_fake_quantize(cur, element::f32, 256, {}, {0.F}, {19.07F}, {0.F}, {19.07F});
        const auto pool =
            std::make_shared<op::v1::MaxPool>(fqOut, Strides{1, 1}, Shape{0, 0}, Shape{0, 0}, Shape{2, 2});
        const auto model = std::make_shared<Model>(OutputVector{pool}, ParameterVector{param});

        auto compiled = core.compile_model(model,
                                           utils::DEVICE_CPU,
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        const auto convs = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convs.size(), 1U);
        const auto impl = convs.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_EQ(impl, i8mmEnabled ? "jit_I8" : "winograd_acl_f16");
        auto req = compiled.create_infer_request();
        auto input = req.get_input_tensor();
        std::fill_n(input.data<float>(), input.get_size(), 1.F);
        req.infer();
        const auto out = req.get_output_tensor();
        for (size_t i = 0; i < out.get_size(); ++i) {
            ASSERT_TRUE(std::isfinite(out.data<const float>()[i]));
        }
    }

    // 2. FP32 output with PRelu + asymmetric zero point: 16 -> 32 -> jit_I8 (I8MM) / f16 (DotProd); 64 -> 128 -> f16.
    for (const auto& [ic, oc, expectJitOnI8mm] : {std::tuple{16U, 32U, true}, std::tuple{64U, 128U, false}}) {
        SCOPED_TRACE(::testing::Message() << "ic=" << ic << " oc=" << oc);
        const Shape inShape{1, ic, 32, 65};
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inShape);
        const auto fqIn = utils::make_fake_quantize(param, element::f32, 256, {}, {-0.32F}, {2.23F}, {-0.32F}, {2.23F});
        const auto wei = op::v0::Constant::create(element::i8, Shape{oc, ic, 3, 3}, {1});
        const auto wMul =
            std::make_shared<op::v1::Multiply>(std::make_shared<op::v0::Convert>(wei, element::f32), sdotScalar(0.02F));
        const auto conv = std::make_shared<op::v1::Convolution>(fqIn,
                                                                wMul,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        const auto bias = op::v0::Constant::create(element::f32, Shape{1, oc, 1, 1}, std::vector<float>(oc, -0.2F));
        const auto add = std::make_shared<op::v1::Add>(conv, bias);
        const auto prelu = std::make_shared<op::v0::PRelu>(add, sdotScalar(0.1F));
        const auto fqOut = utils::make_fake_quantize(prelu, element::f32, 256, {}, {-1.F}, {5.F}, {-1.F}, {5.F});
        const auto model = std::make_shared<Model>(OutputVector{fqOut}, ParameterVector{param});

        auto compiled = core.compile_model(model,
                                           utils::DEVICE_CPU,
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        const auto convs = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convs.size(), 1U);
        const auto impl = convs.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_EQ(impl == "jit_I8", i8mmEnabled && expectJitOnI8mm) << "impl=" << impl;
        EXPECT_EQ(impl.find("f32"), std::string::npos) << "unexpected f32 fallback: " << impl;
    }
}
#    endif
#endif

std::vector<InputShape> inputShapes{{{}, {{4, 3, 2, 2}}}, {{-1, 3, -1, 2}, {{1, 3, 4, 2}}}};
std::vector<InputShape> inputShapes3D{{{}, {{4, 3, 2, 2, 2}}}};

#if defined(OPENVINO_ARCH_ARM64)
const element::Type expectedConvPrecBySignedFQRange = element::i8;
const element::Type expectedConvPrecByUnsignedFQRange = element::u8;
const element::Type expectedConvPrecZeroPointNoBias = element::i8;
const element::Type expectedConvPrecPerTensorZeroPointWithBias = element::u8;
const element::Type expectedConvPrecPerChannelZeroPointWithBias = element::f16;
const element::Type expected3DConvPrecPerTensorZeroPointWithBias = element::f16;
#else
const element::Type expectedConvPrecBySignedFQRange = element::f32;
const element::Type expectedConvPrecByUnsignedFQRange = element::f32;
const element::Type expectedConvPrecZeroPointNoBias = element::f32;
const element::Type expectedConvPrecPerTensorZeroPointWithBias = element::f32;
const element::Type expectedConvPrecPerChannelZeroPointWithBias = element::f32;
const element::Type expected3DConvPrecPerTensorZeroPointWithBias = element::f32;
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
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQMixedOutput_CPU,
                         ConvAndFQ,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(mixedOutputQuantizationParams),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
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
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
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
    {perChannelAsymmetricIntervals,
     signedIntervals,
     {1, 3, 1, 1},
     expectedConvPrecPerChannelZeroPointWithBias,
     false},  // per-channel zp
};

// LPT GroupConvolutionTransformation is disabled on ARM -> expected precision f32
std::vector<QuantizationParams> asymmetricZeroPointDepthwiseParams{
    {asymmetricIntervals, signedIntervals, {}, element::f32, false},                      // per-tensor zp
    {perChannelAsymmetricIntervals, signedIntervals, {1, 3, 1, 1}, element::f32, false},  // per-channel zp
};

// 3D conv with bias is rejected by ACL (rank 5), so the zero point must not be fused and the conv falls back to fp16
std::vector<QuantizationParams> asymmetricZeroPoint3DParams{
    {asymmetricIntervals, signedIntervals, {}, expected3DConvPrecPerTensorZeroPointWithBias, false},  // per-tensor zp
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
                       ::testing::Values(ov::test::utils::DEVICE_CPU)),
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
                       ::testing::Values(ov::test::utils::DEVICE_CPU)),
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
                       ::testing::Values(ov::test::utils::DEVICE_CPU)),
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
                       ::testing::Values(ov::test::utils::DEVICE_CPU)),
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
                       ::testing::Values(ov::test::utils::DEVICE_CPU)),
    ConvAndFQ::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_withSwish_CPU_Dynamic,
                         ConvAndFQ,
                         ::testing::Combine(::testing::Values(inputShapes.back()),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(withSwishDynamicQuantizationParams),
                                            ::testing::Values(true),  // withBias
                                            ::testing::Values(true),  // withSwish
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         ConvAndFQ::getTestCaseName);
}  // namespace
}  // namespace test
}  // namespace ov