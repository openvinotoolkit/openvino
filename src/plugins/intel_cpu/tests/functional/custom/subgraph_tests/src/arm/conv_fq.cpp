// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "common_test_utils/node_builders/activation.hpp"
#include "common_test_utils/node_builders/group_convolution.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/util/common_util.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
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

#    if defined(__APPLE__)
class ScopedMaskInt8Env {
public:
    explicit ScopedMaskInt8Env(const char* value) {
        if (const char* prev = std::getenv("OV_CPU_EXPERIMENT_MASK_INT8")) {
            m_hadPrev = true;
            m_prev = prev;
        }
        if (value != nullptr) {
            setenv("OV_CPU_EXPERIMENT_MASK_INT8", value, 1);
        } else {
            unsetenv("OV_CPU_EXPERIMENT_MASK_INT8");
        }
    }

    ~ScopedMaskInt8Env() {
        if (m_hadPrev) {
            setenv("OV_CPU_EXPERIMENT_MASK_INT8", m_prev.c_str(), 1);
        } else {
            unsetenv("OV_CPU_EXPERIMENT_MASK_INT8");
        }
    }

private:
    bool m_hadPrev = false;
    std::string m_prev;
};

struct MaskI8mmCaseParams {
    Shape inputShape;
    size_t outChannels;
    float inLow;
    float inHigh;
    bool perChannelScales;
    bool withRelu;
};

class ConvAndFQMaskI8mm : public testing::WithParamInterface<MaskI8mmCaseParams>,
                          public SubgraphBaseTest,
                          public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MaskI8mmCaseParams>& info) {
        const auto& p = info.param;
        std::ostringstream os;
        os << "IS=" << p.inputShape << "_OC=" << p.outChannels << "_inLow=" << p.inLow
           << "_perCh=" << p.perChannelScales << "_relu=" << p.withRelu;
        return os.str();
    }

protected:
    void SetUp() override {
        const auto& p = GetParam();
        targetDevice = utils::DEVICE_CPU;
        selectedType = "jit_I8";
        abs_threshold = 0.2;
        init_input_shapes(static_partial_shapes_to_test_representation({p.inputShape}));

        const size_t ic = p.inputShape[1];
        const size_t oc = p.outChannels;
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, p.inputShape);
        const auto fqIn =
            utils::make_fake_quantize(param, element::f32, 256, {}, {p.inLow}, {p.inHigh}, {p.inLow}, {p.inHigh});

        std::vector<int8_t> wData(oc * ic * 9);
        for (size_t i = 0; i < wData.size(); ++i) {
            wData[i] = static_cast<int8_t>(static_cast<int>((i * 13 + 7) % 31) - 15);
        }
        const auto weights = op::v0::Constant::create(element::i8, Shape{oc, ic, 3, 3}, wData);
        const auto wConv = std::make_shared<op::v0::Convert>(weights, element::f32);
        std::shared_ptr<op::v0::Constant> scales;
        if (p.perChannelScales) {
            std::vector<float> sVals(oc);
            for (size_t c = 0; c < oc; ++c) {
                sVals[c] = 0.0004F + 0.000001F * static_cast<float>(c % 64);
            }
            scales = op::v0::Constant::create(element::f32, Shape{oc, 1, 1, 1}, sVals);
        } else {
            scales = op::v0::Constant::create(element::f32, Shape{1, 1, 1, 1}, {0.0005F});
        }
        const auto wMul = std::make_shared<op::v1::Multiply>(wConv, scales);
        const auto conv = std::make_shared<op::v1::Convolution>(fqIn,
                                                                wMul,
                                                                Strides{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                CoordinateDiff{1, 1},
                                                                Strides{1, 1});
        std::vector<float> bVals(oc);
        for (size_t c = 0; c < oc; ++c) {
            bVals[c] = (static_cast<float>(c % 17) - 8.F) * 0.25F;
        }
        const auto bias = op::v0::Constant::create(element::f32, Shape{1, oc, 1, 1}, bVals);
        std::shared_ptr<Node> cur = std::make_shared<op::v1::Add>(conv, bias);
        if (p.withRelu) {
            cur = std::make_shared<op::v0::Relu>(cur);
        }
        const auto fqOut = utils::make_fake_quantize(cur, element::f32, 256, {}, {0.F}, {25.5F}, {0.F}, {25.5F});
        // Add a quantized identity MatMul consumer so LPT preserves u8 output on fqOut for asymmetric zero-point
        // fusion while keeping every spatial/channel output element observable.
        const size_t w = p.inputShape[3];
        std::vector<int8_t> eye(w * w, 0);
        for (size_t i = 0; i < w; ++i) {
            eye[i * w + i] = 1;
        }
        const auto mmWeights = op::v0::Constant::create(element::i8, Shape{w, w}, eye);
        const auto mmConv = std::make_shared<op::v0::Convert>(mmWeights, element::f32);
        const auto mmScaled =
            std::make_shared<op::v1::Multiply>(mmConv, op::v0::Constant::create(element::f32, Shape{1, 1}, {1.0F}));
        const auto matMul = std::make_shared<op::v0::MatMul>(fqOut, mmScaled, false, false);
        ParameterVector params{param};
        function = create_ov_model(element::f32, params, matMul, "MaskI8mmConvFQ");
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& p = GetParam();
        const auto param = function->get_parameters().front();
        Tensor tensor(element::f32, targetInputStaticShapes.front());
        auto* data = tensor.data<float>();
        const size_t total = tensor.get_size();
        const float step = (p.inHigh - p.inLow) / 255.F;
        // Mix exact zeros (post-ReLU sparse pattern) with nonuniform nonzero values.
        for (size_t i = 0; i < total; ++i) {
            if (p.inLow == 0.F && (i % 5 != 0)) {
                data[i] = 0.F;
            } else {
                data[i] = p.inLow + step * static_cast<float>((i * 29 + 11) % 256);
            }
        }
        inputs.insert({param, tensor});
    }
};

TEST_P(ConvAndFQMaskI8mm, CompareWithRefsAndAcl) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }
    {
        ScopedMaskInt8Env env("i8mm");
        run();
        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        EXPECT_EQ(convolutions.front()->get_rt_info().at(exec_model_info::RUNTIME_PRECISION).as<element::Type>(),
                  element::u8);
        CheckPluginRelatedResults(compiledModel, "Convolution");
    }

    // Verify exact output agreement with ACL INT8 on the same inputs.
    const auto inputTensor = inputs.begin()->second;
    auto i8mmReq = compiledModel.create_infer_request();
    i8mmReq.set_input_tensor(inputTensor);
    i8mmReq.infer();
    const auto i8mmOut = i8mmReq.get_output_tensor();

    ov::Core core;
    std::shared_ptr<ov::Model> aclModel = function->clone();
    ScopedMaskInt8Env aclEnv("acl");
    auto aclCompiled = core.compile_model(aclModel, utils::DEVICE_CPU, ov::hint::inference_precision(element::f32));
    const auto aclConvs = GetNodesWithTypes(aclCompiled.get_runtime_model(), {"Convolution"});
    ASSERT_EQ(aclConvs.size(), 1U);
    EXPECT_EQ(aclConvs.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>(), "acl_I8");
    auto aclReq = aclCompiled.create_infer_request();
    aclReq.set_input_tensor(inputTensor);
    aclReq.infer();
    const auto aclOut = aclReq.get_output_tensor();

    ASSERT_EQ(i8mmOut.get_size(), aclOut.get_size());
    const auto* got = i8mmOut.data<const float>();
    const auto* ref = aclOut.data<const float>();
    for (size_t i = 0; i < i8mmOut.get_size(); ++i) {
        ASSERT_FLOAT_EQ(got[i], ref[i]) << "Mismatch vs acl_I8 at index " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke_ConvAndFQ_MaskI8mm_CPU,
    ConvAndFQMaskI8mm,
    ::testing::Values(
        // Multi-batch, strip boundary (H=12 > maxRowsPerStrip=11), W%4==1 tail (like W=33), ReLU + per-channel scales.
        MaskI8mmCaseParams{{2, 512, 12, 5}, 512, 0.F, 25.5F, true, true},
        // Nonzero asymmetric input zero point (zp=32), W%4==3 tail, no ReLU.
        MaskI8mmCaseParams{{1, 512, 4, 7}, 512, -3.2F, 22.3F, true, false},
        // W%4==2 tail, per-tensor scale, ReLU.
        MaskI8mmCaseParams{{1, 512, 4, 6}, 512, 0.F, 25.5F, false, true},
        // Single-row (H=1: top & bottom borders active simultaneously) with nonzero input zero point.
        MaskI8mmCaseParams{{1, 512, 1, 5}, 512, -3.2F, 22.3F, true, false},
        // Single-column (W=1: left & right borders active simultaneously) with nonzero input zero point.
        MaskI8mmCaseParams{{1, 512, 5, 1}, 512, -3.2F, 22.3F, true, false}),
    ConvAndFQMaskI8mm::getTestCaseName);

TEST(smoke_MaskI8mmConvolutionCPU, DispatchAndRejection) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP() << "Arm I8MM is required";
    }

    auto makeModel = [](Shape inShape,
                        size_t oc,
                        Strides stride,
                        Strides dilation,
                        CoordinateDiff pad,
                        bool withBias,
                        bool withSwish,
                        bool withOutFq) {
        const size_t ic = inShape[1];
        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inShape);
        const auto fqIn = utils::make_fake_quantize(param, element::f32, 256, {}, {0.F}, {36.24F}, {0.F}, {36.24F});
        const auto weights = op::v0::Constant::create(element::i8, Shape{oc, ic, 3, 3}, {3});
        const auto wConv = std::make_shared<op::v0::Convert>(weights, element::f32);
        std::vector<float> sVals(oc);
        for (size_t c = 0; c < oc; ++c) {
            sVals[c] = 0.0003F + 0.000002F * static_cast<float>(c % 64);
        }
        const auto scales = op::v0::Constant::create(element::f32, Shape{oc, 1, 1, 1}, sVals);
        const auto wMul = std::make_shared<op::v1::Multiply>(wConv, scales);
        const auto conv = std::make_shared<op::v1::Convolution>(fqIn, wMul, stride, pad, pad, dilation);
        conv->set_friendly_name("Convolution_36728");
        std::shared_ptr<Node> cur = conv;
        if (withBias) {
            const auto bias = op::v0::Constant::create(element::f32, Shape{1, oc, 1, 1}, {0.1F});
            cur = std::make_shared<op::v1::Add>(cur, bias);
        }
        if (withSwish) {
            cur = std::make_shared<op::v4::Swish>(cur);
        } else {
            cur = std::make_shared<op::v0::Relu>(cur);
        }
        if (withOutFq) {
            cur = utils::make_fake_quantize(cur, element::f32, 256, {}, {0.F}, {19.07F}, {0.F}, {19.07F});
        }
        return std::make_shared<Model>(OutputVector{cur}, ParameterVector{param}, "MaskDispatchTest");
    };

    auto compiledImpl = [](const std::shared_ptr<Model>& model) {
        ov::Core core;
        auto compiled = core.compile_model(model,
                                           utils::DEVICE_CPU,
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        const auto convs = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        EXPECT_EQ(convs.size(), 1U);
        return convs.front()->get_rt_info().at(exec_model_info::IMPL_TYPE).as<std::string>();
    };

    // Mask R-CNN target shape toggle gating: default/bogus keep FP16 Winograd; acl -> acl_I8; i8mm -> jit_I8.
    {
        auto model = makeModel({100, 2048, 33, 33}, 256, {1, 1}, {1, 1}, {1, 1}, true, false, true);
        {
            ScopedMaskInt8Env env(nullptr);
            EXPECT_NE(compiledImpl(model->clone()), "jit_I8");
        }
        {
            ScopedMaskInt8Env env("unsupported_value");
            EXPECT_NE(compiledImpl(model->clone()), "jit_I8");
        }
        {
            ScopedMaskInt8Env env("acl");
            EXPECT_EQ(compiledImpl(model->clone()), "acl_I8");
        }
        {
            ScopedMaskInt8Env env("i8mm");
            EXPECT_EQ(compiledImpl(model->clone()), "jit_I8");
        }
    }

    // Explicit rejection of unsupported contracts even when OV_CPU_EXPERIMENT_MASK_INT8=i8mm.
    ScopedMaskInt8Env env("i8mm");
    EXPECT_NE(compiledImpl(makeModel({1, 512, 8, 8}, 520, {1, 1}, {1, 1}, {1, 1}, true, false, true)), "jit_I8");
    EXPECT_NE(compiledImpl(makeModel({1, 512, 8, 8}, 512, {2, 2}, {1, 1}, {1, 1}, true, false, true)), "jit_I8");
    EXPECT_NE(compiledImpl(makeModel({1, 512, 8, 8}, 512, {1, 1}, {2, 2}, {1, 1}, true, false, true)), "jit_I8");
    EXPECT_NE(compiledImpl(makeModel({1, 512, 8, 8}, 512, {1, 1}, {1, 1}, {0, 0}, true, false, true)), "jit_I8");
    EXPECT_NE(compiledImpl(makeModel({1, 512, 8, 8}, 512, {1, 1}, {1, 1}, {1, 1}, false, false, true)), "jit_I8");
    EXPECT_NE(compiledImpl(makeModel({1, 512, 8, 8}, 512, {1, 1}, {1, 1}, {1, 1}, true, true, true)), "jit_I8");
    EXPECT_NE(compiledImpl(makeModel({1, 512, 8, 8}, 512, {1, 1}, {1, 1}, {1, 1}, true, false, false)), "jit_I8");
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