// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include "common_test_utils/node_builders/activation.hpp"
#include "common_test_utils/node_builders/group_convolution.hpp"
#include "internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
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

namespace {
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
}  // namespace

struct QuantizationParams {
    std::vector<std::vector<float>> inputIntervals;   // quantize intervals before convolution
    std::vector<std::vector<float>> outputIntervals;  // quantize intervals after convolution
    std::vector<size_t> fqConstShapes;                // fq constant shapes
    element::Type expectedPrecision;                  // convolution expected precision
    bool perChannelWeightsScale;                      // use per-channel scale on weights
    double absoluteThreshold = 1e-2f;
    bool disableSnippets = false;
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
                    bool withMatMul,
                    const CoordinateDiff& padsBegin = {},
                    const CoordinateDiff& padsEnd = {}) {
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

        std::shared_ptr<Node> convWeights = weights;
        if (scales) {
            const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
            convWeights = std::make_shared<op::v1::Multiply>(convert, scales);
        }
        const size_t spatialRank = static_cast<size_t>(inputDynamicShapes[0].rank().get_length()) - 2;
        const Strides strides(spatialRank, 1);
        const CoordinateDiff resolvedPadsBegin = padsBegin.empty() ? CoordinateDiff(spatialRank, 0) : padsBegin;
        const CoordinateDiff resolvedPadsEnd = padsEnd.empty() ? CoordinateDiff(spatialRank, 0) : padsEnd;
        const Strides dilations(spatialRank, 1);
        const auto padding = op::PadType::EXPLICIT;

        std::shared_ptr<Node> conv;
        if (convType == ConvType::Depthwise) {
            conv = utils::make_group_convolution(fq_before,
                                                 convWeights,
                                                 inputPrecision,
                                                 strides,
                                                 resolvedPadsBegin,
                                                 resolvedPadsEnd,
                                                 dilations,
                                                 padding);
        } else {
            conv = std::make_shared<op::v1::Convolution>(fq_before,
                                                         convWeights,
                                                         strides,
                                                         resolvedPadsBegin,
                                                         resolvedPadsEnd,
                                                         dilations,
                                                         padding);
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

namespace {

// The ConvType overload above lives in this unnamed namespace, so it hides ov::test::operator<< for InputShape.
using ov::test::operator<<;

#if defined(OPENVINO_ARCH_ARM64)
auto sdotScalar(float value) {
    return op::v0::Constant::create(element::f32, Shape{}, {value});
}

using SdotU8Oc16DirectParams = std::tuple<size_t, cpu_memory_format_t>;

class ConvAndFQSdotU8Oc16Direct : public testing::WithParamInterface<SdotU8Oc16DirectParams>,
                                  public SubgraphBaseTest,
                                  public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SdotU8Oc16DirectParams>& obj) {
        const auto& [oc, inputFormat] = obj.param;
        return "OC=" + std::to_string(oc) + "_input=" + cpu_fmt2str(inputFormat);
    }

protected:
    void SetUp() override {
        const auto& [oc, inputFormat] = GetParam();
        constexpr size_t batch = 2;
        constexpr size_t ic = 3;
        constexpr size_t height = 16;
        constexpr size_t width = 65;
        targetDevice = utils::DEVICE_CPU;
        selectedType = "jit_I8";
        inFmts = {inputFormat};
        outFmts = {nhwc};
        const Shape inShape{batch, ic, height, width};
        init_input_shapes(static_partial_shapes_to_test_representation({inShape}));

        const auto param = std::make_shared<op::v0::Parameter>(element::u8, inShape);
        constexpr size_t weightStride = 19;
        constexpr size_t weightOffset = 7;
        constexpr int weightMaxAbs = 15;
        constexpr size_t weightValueCount = 2 * weightMaxAbs + 1;
        std::vector<int8_t> wData(oc * ic * 3 * 3);
        for (size_t i = 0; i < wData.size(); ++i) {
            wData[i] = static_cast<int8_t>(static_cast<int>((i * weightStride + weightOffset) % weightValueCount) -
                                           weightMaxAbs);
        }
        const Shape filterShape{oc, ic, 3, 3};
        const auto weights = op::v0::Constant::create(element::i8, filterShape, wData);
        const auto conv = std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
            element::TypeVector{element::f32, element::f32},
            element::TypeVector{element::f32},
            op::TemporaryReplaceOutputType(param, element::f32).get(),
            op::TemporaryReplaceOutputType(weights, element::f32).get(),
            Strides{1, 1},
            CoordinateDiff{1, 1},
            CoordinateDiff{1, 1},
            Strides{1, 1});
        conv->get_rt_info() = getCPUInfo();
        function = std::make_shared<Model>(OutputVector{conv}, ParameterVector{param});

        const auto refData = std::make_shared<op::v0::Convert>(param, element::f32);
        const auto refWeights = op::v0::Constant::create(element::f32, filterShape, wData);
        const auto refConv = std::make_shared<op::v1::Convolution>(refData,
                                                                   refWeights,
                                                                   Strides{1, 1},
                                                                   CoordinateDiff{1, 1},
                                                                   CoordinateDiff{1, 1},
                                                                   Strides{1, 1});
        functionRefs = std::make_shared<Model>(OutputVector{refConv}, ParameterVector{param})->clone();
        abs_threshold = 1e-5;
        rel_threshold = 1e-5;
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<uint8_t>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            inPtr[i] = static_cast<uint8_t>((i * 37 + 13) & 0xff);
        }
        inputs = {{param, tensor}};
    }

    void validate() override {
        SubgraphBaseTest::validate();
        ASSERT_EQ(GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"}).size(), 1U);
        CheckPluginRelatedResults(compiledModel, "Convolution");
    }
};

TEST_P(ConvAndFQSdotU8Oc16Direct, CompareWithRefs) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotU8Oc16Direct,
                         ConvAndFQSdotU8Oc16Direct,
                         testing::Values(SdotU8Oc16DirectParams{16U, nchw},
                                         SdotU8Oc16DirectParams{32U, nchw},
                                         SdotU8Oc16DirectParams{64U, nchw},
                                         SdotU8Oc16DirectParams{32U, nhwc}),
                         ConvAndFQSdotU8Oc16Direct::getTestCaseName);

struct SdotU8Oc16PreluParams {
    size_t oc;
    float inputLow;
    bool biasFirst = false;
    bool pdpdBias = false;
    bool spatialBias = false;
    bool disableSnippets = false;
    bool weightFakeQuantize = false;
    bool fqTail = false;
    bool expectJit = true;
};

class ConvAndFQSdotU8Oc16Prelu : public testing::WithParamInterface<SdotU8Oc16PreluParams>,
                                 public SubgraphBaseTest,
                                 public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SdotU8Oc16PreluParams>& obj) {
        const auto& p = obj.param;
        std::ostringstream os;
        os << "OC=" << p.oc << "_low=" << p.inputLow << "_biasFirst=" << p.biasFirst << "_pdpd=" << p.pdpdBias
           << "_spatialBias=" << p.spatialBias << "_noSnippets=" << p.disableSnippets
           << "_weightFQ=" << p.weightFakeQuantize << "_fqTail=" << p.fqTail;
        return os.str();
    }

protected:
    void SetUp() override {
        const auto& p = GetParam();
        targetDevice = utils::DEVICE_CPU;
        selectedType = p.expectJit ? "jit_I8" : CPUTestsBase::any_type;
        if (p.spatialBias || (p.fqTail && !p.pdpdBias)) {
            configuration = {ov::hint::inference_precision(element::f32)};
        }
        if (p.disableSnippets) {
            configuration.emplace(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        }

        const size_t batches = p.spatialBias ? 2U : 1U;
        const size_t height = p.spatialBias ? 8U : 32U;
        const size_t width = p.spatialBias ? 128U : 65U;
        const Shape inShape{batches, 3, height, width};
        init_input_shapes(static_partial_shapes_to_test_representation({inShape}));

        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inShape);
        const auto lo = sdotScalar(p.inputLow);
        const auto hi = sdotScalar(p.inputLow + 2.55F);
        const auto data = std::make_shared<op::v0::FakeQuantize>(param, lo, hi, lo, hi, 256);

        constexpr size_t weightValueCount = 5;
        constexpr int weightShift = 1;
        std::shared_ptr<Node> scaled;
        if (p.weightFakeQuantize) {
            std::vector<float> wData(p.oc * 3 * 3 * 3);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] = 0.02F * static_cast<float>(static_cast<int>(i % weightValueCount) - weightShift);
            }
            const auto weights = op::v0::Constant::create(element::f32, Shape{p.oc, 3, 3, 3}, wData);
            const auto wLo = sdotScalar(-1.27F);
            const auto wHi = sdotScalar(1.27F);
            scaled = std::make_shared<op::v0::FakeQuantize>(weights, wLo, wHi, wLo, wHi, 255);
        } else {
            std::vector<int8_t> wData(p.oc * 3 * 3 * 3);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] = static_cast<int8_t>(static_cast<int>(i % weightValueCount) - weightShift);
            }
            const auto weights = op::v0::Constant::create(element::i8, Shape{p.oc, 3, 3, 3}, wData);
            const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
            std::shared_ptr<Node> scales;
            if (p.spatialBias || (p.fqTail && !p.pdpdBias)) {
                std::vector<float> channelScales(p.oc);
                for (size_t c = 0; c < p.oc; ++c) {
                    channelScales[c] = 0.02F * static_cast<float>(c + 1);
                }
                scales = op::v0::Constant::create(element::f32, Shape{p.oc, 1, 1, 1}, channelScales);
            } else {
                scales = sdotScalar(0.02F);
            }
            scaled = std::make_shared<op::v1::Multiply>(convert, scales);
        }
        const auto conv = std::make_shared<op::v1::Convolution>(data,
                                                                scaled,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});

        std::shared_ptr<Node> biasValue;
        if (p.spatialBias) {
            std::vector<float> biasValues(batches * height);
            for (size_t row = 0; row < biasValues.size(); ++row) {
                biasValues[row] = static_cast<float>(row + 1);
            }
            biasValue = op::v0::Constant::create(element::f32, Shape{batches, 1, height, 1}, biasValues);
        } else if (p.pdpdBias && p.fqTail) {
            std::vector<float> biasValues(p.oc);
            for (size_t c = 0; c < p.oc; ++c) {
                biasValues[c] = 0.5F + 0.25F * static_cast<float>(c);
            }
            biasValue = op::v0::Constant::create(element::f32, Shape{p.oc}, biasValues);
        } else if (p.pdpdBias || p.fqTail) {
            std::vector<float> biasValues(p.oc);
            for (size_t c = 0; c < p.oc; ++c) {
                biasValues[c] = p.fqTail ? 0.5F + 0.1F * static_cast<float>(c) : -0.2F;
            }
            biasValue = op::v0::Constant::create(element::f32, Shape{1, p.oc, 1, 1}, biasValues);
        } else {
            biasValue = sdotScalar(-0.2F);
        }
        const auto broadcast = p.pdpdBias ? op::AutoBroadcastSpec(op::AutoBroadcastType::PDPD, p.fqTail ? 1 : 0)
                                          : op::AutoBroadcastSpec(op::AutoBroadcastType::NUMPY);
        const auto add = p.biasFirst ? std::make_shared<op::v1::Add>(biasValue, conv, broadcast)
                                     : std::make_shared<op::v1::Add>(conv, biasValue, broadcast);
        std::shared_ptr<Node> tail;
        if (p.fqTail) {
            const auto outLo = sdotScalar(0.F);
            const auto outHi = sdotScalar(25.5F);
            tail = std::make_shared<op::v0::FakeQuantize>(add, outLo, outHi, outLo, outHi, 256);
        } else {
            tail = std::make_shared<op::v0::PRelu>(add, sdotScalar(0.1F));
        }
        function = std::make_shared<Model>(OutputVector{tail}, ParameterVector{param});
        abs_threshold = p.fqTail ? 0.2 : (p.spatialBias ? 1e-4 : 1e-2);
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto& p = GetParam();
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<float>();
        if (p.spatialBias) {
            std::fill_n(inPtr, tensor.get_size(), 0.F);
        } else {
            for (size_t i = 0; i < tensor.get_size(); ++i) {
                inPtr[i] = p.inputLow + 0.01F * static_cast<float>((i * 29 + 7) % 256);
            }
        }
        inputs = {{param, tensor}};
    }

    void validate() override {
        SubgraphBaseTest::validate();
        CheckPluginRelatedResults(compiledModel, "Convolution");
        const auto& p = GetParam();
        if (!p.expectJit) {
            const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
            ASSERT_EQ(convolutions.size(), 1U);
            const auto& rtInfo = convolutions.front()->get_rt_info();
            EXPECT_NE(rtInfo.at(exec_model_info::IMPL_TYPE).as<std::string>(), "jit_I8");
            if (p.pdpdBias && p.fqTail) {
                EXPECT_EQ(rtInfo.at(exec_model_info::RUNTIME_PRECISION).as<element::Type>(), element::f32);
            }
        }
    }
};

TEST_P(ConvAndFQSdotU8Oc16Prelu, CompareWithRefs) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }
    run();
}

const std::vector<SdotU8Oc16PreluParams> sdotU8Oc16PreluCases{
    {.oc = 16U, .inputLow = 0.F},
    {.oc = 16U, .inputLow = 0.F, .biasFirst = true},
    {.oc = 16U, .inputLow = 0.F, .pdpdBias = true, .expectJit = false},
    {.oc = 16U, .inputLow = -0.32F, .expectJit = false},
    {.oc = 16U, .inputLow = 0.F, .disableSnippets = true},
    {.oc = 16U, .inputLow = 0.F, .weightFakeQuantize = true},
    {.oc = 32U, .inputLow = 0.F},
    {.oc = 64U, .inputLow = 0.F},
    {.oc = 16U, .inputLow = 0.F, .spatialBias = true, .expectJit = false},
    {.oc = 16U, .inputLow = 0.F, .biasFirst = true, .spatialBias = true, .expectJit = false},
    {.oc = 16U, .inputLow = 0.F, .fqTail = true, .expectJit = false},
    {.oc = 16U, .inputLow = 0.F, .biasFirst = true, .fqTail = true, .expectJit = false},
    {.oc = 16U, .inputLow = 0.F, .pdpdBias = true, .fqTail = true, .expectJit = false},
    {.oc = 16U, .inputLow = 0.F, .spatialBias = true, .fqTail = true, .expectJit = false},
    {.oc = 16U, .inputLow = 0.F, .biasFirst = true, .spatialBias = true, .fqTail = true, .expectJit = false},
};

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotU8Oc16Prelu,
                         ConvAndFQSdotU8Oc16Prelu,
                         testing::ValuesIn(sdotU8Oc16PreluCases),
                         ConvAndFQSdotU8Oc16Prelu::getTestCaseName);

struct SdotOc1Params {
    bool asymmetric = false;
    bool maxPoolRelu = false;
};

class ConvAndFQSdotOc1 : public testing::WithParamInterface<SdotOc1Params>,
                         public SubgraphBaseTest,
                         public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SdotOc1Params>& obj) {
        const auto& p = obj.param;
        std::ostringstream os;
        os << "asymmetric=" << p.asymmetric << "_maxPoolRelu=" << p.maxPoolRelu;
        return os.str();
    }

protected:
    static constexpr uint8_t zeroPoint = 116;

    void SetUp() override {
        const auto& p = GetParam();
        const bool asymmetric = p.asymmetric;
        targetDevice = utils::DEVICE_CPU;
        selectedType = asymmetric ? "jit_I8" : "jit_i8";
        const auto snippetsMode = (asymmetric && !p.maxPoolRelu) ? ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK
                                                                 : ov::intel_cpu::SnippetsMode::DISABLE;
        configuration = {ov::hint::inference_precision(element::f32), ov::intel_cpu::snippets_mode(snippetsMode)};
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
        constexpr size_t weightValueCount = 7;
        constexpr int weightShift = 2;
        std::vector<int8_t> weights(channels * 9);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<int8_t>(static_cast<int>(i % weightValueCount) - weightShift);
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
        const auto epilogue = [p](const Output<Node>& input) -> Output<Node> {
            if (p.maxPoolRelu) {
                const auto pool =
                    std::make_shared<op::v1::MaxPool>(input, Strides{2, 2}, Shape{0, 0}, Shape{0, 0}, Shape{2, 2});
                return std::make_shared<op::v0::Relu>(pool);
            }
            if (p.asymmetric) {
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
        const bool asymmetric = GetParam().asymmetric;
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

    void validate() override {
        SubgraphBaseTest::validate();
        CheckPluginRelatedResults(compiledModel, "Convolution");
        if (GetParam().asymmetric) {
            const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
            ASSERT_EQ(convolutions.size(), 1U);
            const auto names =
                convolutions.front()->get_rt_info().at(exec_model_info::ORIGINAL_NAMES).as<std::string>();
            EXPECT_NE(names.find("ActivationZeroPointSubtract"), std::string::npos);
        }
    }
};

TEST_P(ConvAndFQSdotOc1, CompareWithRefs) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotSignedOc1,
                         ConvAndFQSdotOc1,
                         testing::Values(SdotOc1Params{.asymmetric = false}),
                         ConvAndFQSdotOc1::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotUnsignedOc1,
                         ConvAndFQSdotOc1,
                         testing::Values(SdotOc1Params{.asymmetric = true},
                                         SdotOc1Params{.asymmetric = true, .maxPoolRelu = true}),
                         ConvAndFQSdotOc1::getTestCaseName);

const element::Type expectedFallbackPrecision = ov::with_cpu_neon_fp16() ? element::f16 : element::f32;

class ConvAndFQSdotOc1Lpt : public ConvAndFQ {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvAndFQTestParams>& obj) {
        auto name = ConvAndFQ::getTestCaseName(obj);
        if (std::get<QuantizationParams>(obj.param).disableSnippets) {
            name += "_SnippetsDisabled";
        }
        return name;
    }

protected:
    virtual bool useWeightFakeQuantize() const {
        return false;
    }

    void SetUp() override {
        const size_t channels = std::get<0>(GetParam()).second.front()[1];
        constexpr size_t weightValueCount = 7;
        constexpr int weightShift = 2;
        const Shape filterShape{1, channels, 3, 3};
        std::shared_ptr<Node> weights;
        std::shared_ptr<Node> scales;
        if (useWeightFakeQuantize()) {
            std::vector<float> wData(channels * 9);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] = 0.02F * static_cast<float>(static_cast<int>(i % weightValueCount) - weightShift);
            }
            const auto rawWeights = op::v0::Constant::create(element::f32, filterShape, wData);
            const auto wLo = sdotScalar(-1.27F);
            const auto wHi = sdotScalar(1.27F);
            weights = std::make_shared<op::v0::FakeQuantize>(rawWeights, wLo, wHi, wLo, wHi, 255);
        } else {
            std::vector<int8_t> wData(channels * 9);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] = static_cast<int8_t>(static_cast<int>(i % weightValueCount) - weightShift);
            }
            weights = op::v0::Constant::create(element::i8, filterShape, wData);
            scales = sdotScalar(0.02F);
        }
        const auto bias = std::get<3>(GetParam()) ? sdotScalar(-0.25F) : nullptr;
        buildModel(weights, scales, bias, false, CoordinateDiff{0, 1}, CoordinateDiff{2, 1});
        const auto& quantizationParams = std::get<QuantizationParams>(GetParam());
        if (quantizationParams.expectedPrecision == element::i8) {
            selectedType = "jit_i8";
        } else if (quantizationParams.expectedPrecision == element::u8) {
            selectedType = "jit_I8";
        }
        if (quantizationParams.disableSnippets) {
            configuration.emplace(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        }
    }

    void validate() override {
        SubgraphBaseTest::validate();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto& rtInfo = convolutions.front()->get_rt_info();
        const auto expectedPrecision = std::get<QuantizationParams>(GetParam()).expectedPrecision;
        EXPECT_EQ(rtInfo.at(exec_model_info::RUNTIME_PRECISION).as<element::Type>(), expectedPrecision);
        CheckPluginRelatedResults(compiledModel, "Convolution");
        if (expectedPrecision != element::i8 && expectedPrecision != element::u8) {
            const auto impl = rtInfo.at(exec_model_info::IMPL_TYPE).as<std::string>();
            EXPECT_NE(impl, "jit_I8");
            EXPECT_NE(impl, "jit_i8");
        }
    }
};

class ConvAndFQSdotOc1LptWeightFQ : public ConvAndFQSdotOc1Lpt {
protected:
    bool useWeightFakeQuantize() const override {
        return true;
    }
};

TEST_P(ConvAndFQSdotOc1Lpt, CompareWithRefs) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }
    run();
}

TEST_P(ConvAndFQSdotOc1LptWeightFQ, CompareWithRefs) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }
    run();
}

const QuantizationParams sdotOc1LptUniformZpParams{{{-0.32F}, {2.23F}, {-0.32F}, {2.23F}},
                                                   {{-12.8F}, {12.7F}, {-12.8F}, {12.7F}},
                                                   {},
                                                   element::u8,
                                                   false,
                                                   0.2};

std::vector<QuantizationParams> makeSdotOc1LptParams() {
    constexpr size_t channels = 4;
    const auto& outIntervals = sdotOc1LptUniformZpParams.outputIntervals;
    const std::vector<float> perChLow{-0.32F, -0.37F, -0.42F, -0.47F};
    const std::vector<float> perChHigh{2.23F, 2.18F, 2.13F, 2.08F};
    auto noSnippetsParams = sdotOc1LptUniformZpParams;
    noSnippetsParams.disableSnippets = true;
    return {
        {{{-1.28F}, {1.27F}, {-1.28F}, {1.27F}}, outIntervals, {}, element::i8, false, 0.2},
        {{{0.F}, {2.55F}, {0.F}, {2.55F}}, outIntervals, {}, element::u8, false, 0.2},
        sdotOc1LptUniformZpParams,
        noSnippetsParams,
        {{perChLow, perChHigh, perChLow, perChHigh}, outIntervals, {1, channels, 1, 1}, element::f32, false, 0.2},
    };
}

const InputShape sdotOc1LptInputShape{{}, {{1, 4, 32, 65}}};

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotOc1Lpt,
                         ConvAndFQSdotOc1Lpt,
                         ::testing::Combine(::testing::Values(sdotOc1LptInputShape),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(makeSdotOc1LptParams()),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(utils::DEVICE_CPU)),
                         ConvAndFQSdotOc1Lpt::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SdotOc1LptWeightFQ,
                         ConvAndFQSdotOc1LptWeightFQ,
                         ::testing::Combine(::testing::Values(sdotOc1LptInputShape),
                                            ::testing::Values(element::f32),
                                            ::testing::Values(sdotOc1LptUniformZpParams),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(ConvType::Regular),
                                            ::testing::Values(utils::DEVICE_CPU)),
                         ConvAndFQSdotOc1LptWeightFQ::getTestCaseName);

#    if defined(OV_CPU_WITH_ACL)
bool isSparseI8mmRuntimeEnabled() {
#        if defined(OV_CPU_WITH_ARM_I8MM)
    return ov::with_cpu_arm_i8mm();
#        else
    return false;
#        endif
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
    bool expectJit = true;
};

class ConvAndFQSparseI8mmU8 : public testing::WithParamInterface<SparseI8mmU8Params>,
                              public SubgraphBaseTest,
                              public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SparseI8mmU8Params>& obj) {
        const auto& p = obj.param;
        std::ostringstream os;
        os << "H=" << p.height << "_W=" << p.width << "_inLo=" << p.inputLow << "_outLo=" << p.outputLow
           << "_bias=" << p.withBias << "_relu=" << p.withRelu << "_pcScale=" << p.perChannelScales
           << "_weightFQ=" << p.weightFakeQuantize << "_spatialBias=" << p.spatialBias;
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

        constexpr size_t weightStride = 17;
        constexpr size_t weightOffset = 5;
        constexpr int weightMaxAbs = 5;
        constexpr size_t weightValueCount = 2 * weightMaxAbs + 1;
        std::shared_ptr<Node> scaledWeights;
        if (p.weightFakeQuantize) {
            std::vector<float> wData(channels * channels * 3 * 3);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] =
                    0.001F * static_cast<float>(static_cast<int>((i * weightStride + weightOffset) % weightValueCount) -
                                                weightMaxAbs);
            }
            const auto weights = op::v0::Constant::create(element::f32, Shape{channels, channels, 3, 3}, wData);
            const auto wLo = sdotScalar(-0.127F);
            const auto wHi = sdotScalar(0.127F);
            scaledWeights = std::make_shared<op::v0::FakeQuantize>(weights, wLo, wHi, wLo, wHi, 255);
        } else {
            std::vector<int8_t> wData(channels * channels * 3 * 3);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] = static_cast<int8_t>(static_cast<int>((i * weightStride + weightOffset) % weightValueCount) -
                                               weightMaxAbs);
            }
            const auto weights = op::v0::Constant::create(element::i8, Shape{channels, channels, 3, 3}, wData);
            const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
            std::shared_ptr<Node> scales;
            if (p.perChannelScales) {
                std::vector<float> channelScales(channels);
                for (size_t c = 0; c < channels; ++c) {
                    channelScales[c] = 0.0005F + 0.00005F * static_cast<float>(c % 8);
                }
                scales = op::v0::Constant::create(element::f32, Shape{channels, 1, 1, 1}, channelScales);
            } else {
                scales = sdotScalar(0.001F);
            }
            scaledWeights = std::make_shared<op::v1::Multiply>(convert, scales);
        }

        const auto conv = std::make_shared<op::v1::Convolution>(fqIn,
                                                                scaledWeights,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        std::shared_ptr<Node> cur = conv;
        if (p.spatialBias) {
            std::vector<float> biasValues(p.height);
            for (size_t y = 0; y < p.height; ++y) {
                biasValues[y] = 0.25F * static_cast<float>(y + 1);
            }
            const auto bias = op::v0::Constant::create(element::f32, Shape{1, 1, p.height, 1}, biasValues);
            cur = std::make_shared<op::v1::Add>(cur, bias);
        } else if (p.withBias) {
            std::vector<float> biasValues(channels);
            for (size_t c = 0; c < channels; ++c) {
                biasValues[c] = -0.3F + 0.02F * static_cast<float>(c);
            }
            const auto bias = op::v0::Constant::create(element::f32, Shape{1, channels, 1, 1}, biasValues);
            cur = std::make_shared<op::v1::Add>(cur, bias);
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
        const auto pool =
            std::make_shared<op::v1::MaxPool>(fqOut, Strides{1, 1}, Shape{0, 0}, Shape{0, 0}, Shape{2, 2});
        function = std::make_shared<Model>(OutputVector{pool}, ParameterVector{param});
        // U8 requantization bin width is (outputHigh - outputLow) / 255 ~= 0.08; allow ~2.5 bins for fixed-point
        // rounding.
        abs_threshold = p.spatialBias ? 1e-4 : 0.2;
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto& p = GetParam();
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<float>();
        const float step = (p.inputHigh - p.inputLow) / 255.F;
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            // Mix exact-zero (inputLow == 0) blocks with non-uniform activations to exercise sparse block skipping.
            const size_t bucket = (i * 29 + 7) % 256;
            inPtr[i] = (i % 16 < 8) ? 0.F : (p.inputLow + step * static_cast<float>(bucket));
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

TEST_P(ConvAndFQSparseI8mmU8, CompareWithRefs) {
    if (!isSparseI8mmRuntimeEnabled()) {
        GTEST_SKIP() << "Arm I8MM build and hardware support are required";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvAndFQ_SparseI8mmU8,
    ConvAndFQSparseI8mmU8,
    testing::Values(SparseI8mmU8Params{.withRelu = true, .perChannelScales = true},
                    // Negative outputLow keeps Relu alive through CommonOptimizations (step 0.08, exact zp = 15).
                    SparseI8mmU8Params{.inputLow = -2.0F,
                                       .inputHigh = 13.9375F,
                                       .outputLow = -1.2F,
                                       .outputHigh = 19.2F,
                                       .withRelu = true,
                                       .perChannelScales = true},
                    SparseI8mmU8Params{.outputLow = -1.2F, .outputHigh = 19.2F, .withBias = false, .withRelu = true},
                    SparseI8mmU8Params{.inputLow = -2.0F, .inputHigh = 13.9375F},
                    SparseI8mmU8Params{.withBias = false},
                    SparseI8mmU8Params{.weightFakeQuantize = true},
                    SparseI8mmU8Params{.spatialBias = true, .expectJit = false},
                    SparseI8mmU8Params{.height = 7, .width = 7, .expectJit = false}),
    ConvAndFQSparseI8mmU8::getTestCaseName);

class ConvAndFQSparseI8mmClampFQ : public SubgraphBaseTest, public CPUTestsBase {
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
            sdotScalar(0.F),
            sdotScalar(2040.F),
            sdotScalar(0.F),
            sdotScalar(255.F),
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
                                                                  sdotScalar(0.F),
                                                                  sdotScalar(2040.F),
                                                                  sdotScalar(0.F),
                                                                  sdotScalar(255.F),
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

TEST_F(ConvAndFQSparseI8mmClampFQ, PreservesFusedClampCropBounds) {
    if (!isSparseI8mmRuntimeEnabled()) {
        GTEST_SKIP() << "Arm I8MM build and hardware support are required";
    }
    run();
}

struct SparseI8mmF32Params {
    size_t ic = 16;
    size_t oc = 32;
    bool biasFirst = false;
    bool disableSnippets = false;
    bool weightFakeQuantize = false;
    bool spatialBias = false;
    bool expectJit = true;
};

class ConvAndFQSparseI8mmF32 : public testing::WithParamInterface<SparseI8mmF32Params>,
                               public SubgraphBaseTest,
                               public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SparseI8mmF32Params>& obj) {
        const auto& p = obj.param;
        std::ostringstream os;
        os << "IC=" << p.ic << "_OC=" << p.oc << "_biasFirst=" << p.biasFirst << "_noSnippets=" << p.disableSnippets
           << "_weightFQ=" << p.weightFakeQuantize << "_spatialBias=" << p.spatialBias;
        return os.str();
    }

protected:
    void SetUp() override {
        const auto& p = GetParam();
        constexpr size_t height = 32;
        constexpr size_t width = 65;
        targetDevice = utils::DEVICE_CPU;
        selectedType = p.expectJit ? "jit_I8" : CPUTestsBase::any_type;
        if (p.spatialBias) {
            configuration = {ov::hint::inference_precision(element::f32)};
        } else if (ov::with_cpu_neon_fp16()) {
            configuration = {ov::hint::inference_precision(element::f16)};
        }
        if (p.disableSnippets) {
            configuration.emplace(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        }

        const Shape inShape{1, p.ic, height, width};
        init_input_shapes(static_partial_shapes_to_test_representation({inShape}));
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inShape);
        const auto fqIn = utils::make_fake_quantize(param, element::f32, 256, {}, {-0.32F}, {2.23F}, {-0.32F}, {2.23F});

        constexpr size_t weightStride = 13;
        constexpr size_t weightOffset = 3;
        constexpr int weightMaxAbs = 4;
        constexpr size_t weightValueCount = 2 * weightMaxAbs + 1;
        std::shared_ptr<Node> scaledWeights;
        if (p.weightFakeQuantize) {
            std::vector<float> wData(p.oc * p.ic * 3 * 3);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] =
                    0.02F * static_cast<float>(static_cast<int>((i * weightStride + weightOffset) % weightValueCount) -
                                               weightMaxAbs);
            }
            const auto weights = op::v0::Constant::create(element::f32, Shape{p.oc, p.ic, 3, 3}, wData);
            const auto wLo = sdotScalar(-1.27F);
            const auto wHi = sdotScalar(1.27F);
            scaledWeights = std::make_shared<op::v0::FakeQuantize>(weights, wLo, wHi, wLo, wHi, 255);
        } else {
            std::vector<int8_t> wData(p.oc * p.ic * 3 * 3);
            for (size_t i = 0; i < wData.size(); ++i) {
                wData[i] = static_cast<int8_t>(static_cast<int>((i * weightStride + weightOffset) % weightValueCount) -
                                               weightMaxAbs);
            }
            const auto weights = op::v0::Constant::create(element::i8, Shape{p.oc, p.ic, 3, 3}, wData);
            const auto convert = std::make_shared<op::v0::Convert>(weights, element::f32);
            std::vector<float> channelScales(p.oc);
            for (size_t c = 0; c < p.oc; ++c) {
                channelScales[c] = 0.015F + 0.002F * static_cast<float>(c % 8);
            }
            const auto scales = op::v0::Constant::create(element::f32, Shape{p.oc, 1, 1, 1}, channelScales);
            scaledWeights = std::make_shared<op::v1::Multiply>(convert, scales);
        }

        const auto conv = std::make_shared<op::v1::Convolution>(fqIn,
                                                                scaledWeights,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});

        std::shared_ptr<Node> bias;
        if (p.spatialBias) {
            std::vector<float> biasValues(height);
            for (size_t y = 0; y < height; ++y) {
                biasValues[y] = -0.5F + 0.05F * static_cast<float>(y);
            }
            bias = op::v0::Constant::create(element::f32, Shape{1, 1, height, 1}, biasValues);
        } else {
            std::vector<float> biasValues(p.oc);
            for (size_t c = 0; c < p.oc; ++c) {
                biasValues[c] = -0.4F + 0.03F * static_cast<float>(c);
            }
            bias = op::v0::Constant::create(element::f32, Shape{1, p.oc, 1, 1}, biasValues);
        }
        const auto add =
            p.biasFirst ? std::make_shared<op::v1::Add>(bias, conv) : std::make_shared<op::v1::Add>(conv, bias);
        const auto prelu = std::make_shared<op::v0::PRelu>(add, sdotScalar(0.1F));
        const auto fqOut = utils::make_fake_quantize(prelu, element::f32, 256, {}, {-1.F}, {5.F}, {-1.F}, {5.F});
        function = std::make_shared<Model>(OutputVector{fqOut}, ParameterVector{param});
        // Output FakeQuantize bin width is 6.0 / 255 ~= 0.0235; allow ~2.5 bins for INT8 rounding and ~4 bins for
        // FP16 Winograd fallback on 64->128.
        abs_threshold = p.spatialBias ? 1e-4 : (p.expectJit ? 0.06 : 0.1);
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        const auto param = function->get_parameters().front();
        Tensor tensor(param->get_element_type(), targetInputStaticShapes.front());
        auto* inPtr = tensor.data<float>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            inPtr[i] = -0.32F + 0.01F * static_cast<float>((i * 31 + 11) % 256);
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

TEST_P(ConvAndFQSparseI8mmF32, CompareWithRefs) {
    if (!isSparseI8mmRuntimeEnabled()) {
        GTEST_SKIP() << "Arm I8MM build and hardware support are required";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvAndFQ_SparseI8mmF32,
                         ConvAndFQSparseI8mmF32,
                         testing::Values(SparseI8mmF32Params{},
                                         SparseI8mmF32Params{.biasFirst = true},
                                         SparseI8mmF32Params{.disableSnippets = true},
                                         SparseI8mmF32Params{.weightFakeQuantize = true},
                                         SparseI8mmF32Params{.ic = 64, .oc = 128, .expectJit = false},
                                         SparseI8mmF32Params{.spatialBias = true, .expectJit = false}),
                         ConvAndFQSparseI8mmF32::getTestCaseName);
#    endif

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
                                                  expectedFallbackPrecision,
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

/*
 * u8 activations with a per-tensor zero point, and a u8 FakeQuantize whose output scale (0.5) cannot be folded into
 * an ACL int8 destination:
 *   Parameter(u8) -> Subtract(u8 zero point 32) -> 1x1 identity Convolution -> FakeQuantize(u8, [0, 255] -> [0, 127.5])
 * Such a FakeQuantize is not fused into a u8 convolution, so the convolution does not run on ACL int8 and the
 * Subtract must stay in the graph instead of becoming an ACL input zero point.
 * With snippets disabled FakeQuantizeDecomposition does not run, so the FakeQuantize reaches graph fusion as is.
 */
class ConvZeroPointAndNonFoldableFQ : public testing::WithParamInterface<InputShape>,
                                      virtual public SubgraphBaseTest,
                                      public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<InputShape>& obj) {
        std::ostringstream results;
        results << "IS=" << obj.param;
        return results.str();
    }

protected:
    static constexpr size_t channels = 4;

    // Built twice: the plugin model with u8 precisions on Subtract/FakeQuantize, and the f32 reference model
    // with explicit Converts, since the reference implementation does not evaluate a u8 FakeQuantize.
    std::shared_ptr<Model> buildModel(bool reference) {
        auto param = std::make_shared<op::v0::Parameter>(element::u8, inputDynamicShapes[0]);
        param->set_friendly_name("input");
        auto zeroPoint = op::v0::Constant::create(element::u8, Shape{}, {32});

        std::shared_ptr<Node> subtract;
        if (reference) {
            subtract = std::make_shared<op::v1::Subtract>(std::make_shared<op::v0::Convert>(param, element::f32),
                                                          std::make_shared<op::v0::Convert>(zeroPoint, element::f32));
        } else {
            subtract = std::make_shared<op::TypeRelaxed<op::v1::Subtract>>(
                element::TypeVector{element::f32, element::f32},
                element::TypeVector{element::f32},
                op::TemporaryReplaceOutputType(param, element::f32).get(),
                op::TemporaryReplaceOutputType(zeroPoint, element::f32).get());
        }

        std::vector<float> weightsData(channels * channels, 0.0F);
        for (size_t i = 0; i < channels; i++) {
            weightsData[i * channels + i] = 1.0F;
        }
        auto weights = op::v0::Constant::create(element::f32, Shape{channels, channels, 1, 1}, weightsData);
        auto conv = std::make_shared<op::v1::Convolution>(subtract,
                                                          weights,
                                                          Strides{1, 1},
                                                          CoordinateDiff{0, 0},
                                                          CoordinateDiff{0, 0},
                                                          Strides{1, 1},
                                                          op::PadType::EXPLICIT);

        auto fq = ov::test::utils::make_fake_quantize(conv, element::f32, 256, {}, {0.F}, {255.F}, {0.F}, {127.5F});
        std::shared_ptr<Node> result;
        if (reference) {
            result = std::make_shared<op::v0::Convert>(fq, element::u8);
        } else {
            result = std::make_shared<op::TypeRelaxed<op::v0::FakeQuantize>>(*as_type_ptr<op::v0::FakeQuantize>(fq),
                                                                             element::u8);
        }
        return std::make_shared<Model>(OutputVector{result}, ParameterVector{param}, "ConvZeroPointAndNonFoldableFQ");
    }

    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        init_input_shapes({GetParam()});
        function = buildModel(false);
        functionRefs = buildModel(true);
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto input = function->input();
        Tensor tensor(input.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<uint8_t>();
        // Even values in [0, 254], starting at the zero point: below it the result clamps to 0, and (x - 32) / 2 is
        // an integer, so the u8 result is exact.
        for (size_t i = 0; i < tensor.get_size(); i++) {
            data[i] = static_cast<uint8_t>((32 + 2 * i) % 256);
        }
        inputs.insert({input.get_node_shared_ptr(), tensor});
    }
};

TEST_P(ConvZeroPointAndNonFoldableFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    CheckNumberOfNodesWithType(compiledModel, "Convolution", 1);
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvZeroPointAndNonFoldableFQ_CPU,
                         ConvZeroPointAndNonFoldableFQ,
                         ::testing::Values(InputShape{{}, {{1, 4, 4, 4}}},
                                           InputShape{{-1, 4, -1, -1}, {{1, 4, 4, 4}, {2, 4, 3, 5}}}),
                         ConvZeroPointAndNonFoldableFQ::getTestCaseName);

/*
 * INT8 Convolution followed by an i8 FakeQuantize whose output scale is not 1:
 *   Parameter(i8) -> 1x1 identity Convolution(i8 weights) -> FakeQuantize(i8, [-128, 127] -> [-64, 63.5] or
 * per-channel) ACL int8 convolution cannot apply such an output scale, so the FakeQuantize must stay a separate node.
 * The graph is built as it looks after LPT, with i8 precisions set directly: a FakeQuantize is a fusion candidate for
 * an i8 convolution only if its output is i8 too.
 * With snippets disabled FakeQuantizeDecomposition does not run, so the FakeQuantize reaches graph fusion as is.
 */
using ConvInt8AndNonFoldableFQParams = std::tuple<InputShape,  // input shape
                                                  bool         // per-channel output ranges
                                                  >;

class ConvInt8AndNonFoldableFQ : public testing::WithParamInterface<ConvInt8AndNonFoldableFQParams>,
                                 virtual public SubgraphBaseTest,
                                 public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvInt8AndNonFoldableFQParams>& obj) {
        const auto& [inputShape, perChannelOutput] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_perChannelOutput=" << perChannelOutput;
        return results.str();
    }

protected:
    static constexpr size_t channels = 4;

    // Built twice: the plugin model with i8 precisions on Convolution/FakeQuantize, and the f32 reference model
    // with explicit Converts, since the reference implementation does not evaluate an i8 FakeQuantize.
    std::shared_ptr<Model> buildModel(bool reference) {
        auto param = std::make_shared<op::v0::Parameter>(element::i8, inputDynamicShapes[0]);
        param->set_friendly_name("input");

        std::vector<int8_t> weightsData(channels * channels, 0);
        for (size_t i = 0; i < channels; i++) {
            weightsData[i * channels + i] = 1;
        }
        auto weights = op::v0::Constant::create(element::i8, Shape{channels, channels, 1, 1}, weightsData);

        const Strides strides{1, 1};
        const CoordinateDiff pads{0, 0};
        std::shared_ptr<Node> conv;
        if (reference) {
            conv = std::make_shared<op::v1::Convolution>(std::make_shared<op::v0::Convert>(param, element::f32),
                                                         std::make_shared<op::v0::Convert>(weights, element::f32),
                                                         strides,
                                                         pads,
                                                         pads,
                                                         strides);
        } else {
            conv = std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
                element::TypeVector{element::f32, element::f32},
                element::TypeVector{element::f32},
                op::TemporaryReplaceOutputType(param, element::f32).get(),
                op::TemporaryReplaceOutputType(weights, element::f32).get(),
                strides,
                pads,
                pads,
                strides);
        }

        // Output scales of 0.5 and 0.25.
        const bool perChannelOutput = std::get<1>(GetParam());
        const auto outputShape = perChannelOutput ? Shape{1, channels, 1, 1} : Shape{};
        const auto outputLow = perChannelOutput ? std::vector<float>{-64.F, -32.F, -64.F, -32.F} : std::vector{-64.F};
        const auto outputHigh =
            perChannelOutput ? std::vector<float>{63.5F, 31.75F, 63.5F, 31.75F} : std::vector{63.5F};
        auto fq =
            std::make_shared<op::v0::FakeQuantize>(conv,
                                                   op::v0::Constant::create(element::f32, Shape{}, {-128.F}),
                                                   op::v0::Constant::create(element::f32, Shape{}, {127.F}),
                                                   op::v0::Constant::create(element::f32, outputShape, outputLow),
                                                   op::v0::Constant::create(element::f32, outputShape, outputHigh),
                                                   256);
        std::shared_ptr<Node> result;
        if (reference) {
            // Convert truncates, and the f32 FakeQuantize result can be slightly off the integer.
            const auto round = std::make_shared<op::v5::Round>(fq, op::v5::Round::RoundMode::HALF_TO_EVEN);
            result = std::make_shared<op::v0::Convert>(round, element::i8);
        } else {
            result = std::make_shared<op::TypeRelaxed<op::v0::FakeQuantize>>(*fq, element::i8);
        }
        return std::make_shared<Model>(OutputVector{result}, ParameterVector{param}, "ConvInt8AndNonFoldableFQ");
    }

    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        selectedType = "acl_i8";
        configuration.insert(ov::hint::inference_precision(element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        init_input_shapes({std::get<0>(GetParam())});
        function = buildModel(false);
        functionRefs = buildModel(true);
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto input = function->input();
        Tensor tensor(input.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<int8_t>();
        // Multiples of 4 in [-128, 124]: x / 2 and x / 4 are integers, so the i8 result is exact.
        for (size_t i = 0; i < tensor.get_size(); i++) {
            data[i] = static_cast<int8_t>(static_cast<int>(4 * i % 256) - 128);
        }
        inputs.insert({input.get_node_shared_ptr(), tensor});
    }
};

TEST_P(ConvInt8AndNonFoldableFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();

    CheckPluginRelatedResults(compiledModel, "Convolution");
    CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", 1);
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvInt8AndNonFoldableFQ_CPU,
                         ConvInt8AndNonFoldableFQ,
                         ::testing::Combine(::testing::Values(InputShape{{}, {{1, 4, 4, 4}}},
                                                              InputShape{{-1, 4, -1, -1},
                                                                         {{1, 4, 4, 4}, {2, 4, 3, 5}}}),
                                            ::testing::Values(false, true)),
                         ConvInt8AndNonFoldableFQ::getTestCaseName);
#endif

std::vector<InputShape> inputShapes{{{}, {{4, 3, 2, 2}}}, {{-1, 3, -1, 2}, {{1, 3, 4, 2}}}};
std::vector<InputShape> inputShapes3D{{{}, {{4, 3, 2, 2, 2}}}};

#if defined(OPENVINO_ARCH_ARM64)
const element::Type expectedConvPrecBySignedFQRange = element::i8;
const element::Type expectedConvPrecByUnsignedFQRange = element::u8;
const element::Type expectedConvPrecZeroPointNoBias = element::i8;
const element::Type expectedConvPrecPerTensorZeroPointWithBias = element::u8;
const element::Type expectedConvPrecPerChannelZeroPointWithBias = expectedFallbackPrecision;
const element::Type expected3DConvPrecPerTensorZeroPointWithBias = expectedFallbackPrecision;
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