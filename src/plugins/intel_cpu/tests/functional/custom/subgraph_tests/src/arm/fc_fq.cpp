// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

/*
 * ACL low-precision FullyConnected with constant i8 weights and an i8 destination:
 *   FakeQuantize -> MatMul(i8, i8) -> Multiply -> Add(bias) -> FakeQuantize
 * ACLLowpFullyConnectedExecutor repacks weights into the arm_compute::WeightFormat ACL reports.
 * A non-concrete format (ANY/UNSPECIFIED) gives a zero-sized weights buffer and a SIGSEGV in
 * compile_model(). An f32 destination takes a different probe arm, so keep the i8 output.
 */

typedef std::tuple<InputShape,         // input shape
                   element::Type,      // network precision
                   CPUSpecificParams,  // expected implementation
                   std::string         // device name
                   >
    FCAndFQTestParams;

class FCAndFQ : public testing::WithParamInterface<FCAndFQTestParams>,
                virtual public SubgraphBaseTest,
                public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCAndFQTestParams>& obj) {
        const auto& [inputShape, netPrecision, cpuParams, targetName] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_netPRC=" << netPrecision << "_targetDevice=" << targetName
                << CPUTestsBase::getTestCaseName(cpuParams);
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64;
    static constexpr size_t outChannels = 32;

    void SetUp() override {
        const auto& [inputShape, netPrecision, cpuParams, targetName] = this->GetParam();
        abs_threshold = 1e-2f;
        targetDevice = targetName;
        // Pin the implementation: the whole point is that the ACL low-precision executor runs.
        std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
        init_input_shapes({inputShape});

        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(netPrecision, inputDynamicShapes[0])};

        // Signed activation range -> i8 activations.
        auto fq_before = ov::test::utils::make_fake_quantize(input_params[0],
                                                            netPrecision,
                                                            256,
                                                            {},
                                                            {-1.28f},
                                                            {1.27f},
                                                            {-1.28f},
                                                            {1.27f});

        // Constant i8 weights with the dequantization Convert+Multiply that LPT leaves behind.
        // Per-tensor only: ACL rejects per-channel dequantization (fullyconnected_implementations.cpp).
        auto weights = ov::test::utils::make_constant(element::i8, ov::Shape{outChannels, inChannels});
        auto convert_weights = std::make_shared<op::v0::Convert>(weights, netPrecision);
        auto dequantized_weights =
            std::make_shared<op::v1::Multiply>(convert_weights,
                                               op::v0::Constant::create(netPrecision, {1, 1}, {0.015f}));

        // transpose_b == true -> weights are [outChannels, inChannels], i.e. a FullyConnected.
        std::shared_ptr<ov::Node> fqInput =
            std::make_shared<ov::op::v0::MatMul>(fq_before, dequantized_weights, false, true);

        // Bias is mandatory: FCMulAddFQBlock matches MatMul -> Multiply -> Add -> FakeQuantize, so
        // without a non-i32 constant Add the output FakeQuantize is not fused and the dst stays f32.
        auto bias = ov::test::utils::make_constant(element::f16, ov::Shape{1, outChannels});
        auto convert_bias = std::make_shared<op::v0::Convert>(bias, netPrecision);
        fqInput = std::make_shared<ov::op::v1::Add>(fqInput, convert_bias);

        // Signed output range -> i8 destination. Do not relax to f32, see the note above.
        auto fq_after =
            ov::test::utils::make_fake_quantize(fqInput, netPrecision, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});

        // Without a quantized consumer the output FakeQuantize is not fused and the FC dst stays
        // f32. Weights are tiny and uniform so a 1-LSB rounding difference is not amplified.
        auto tail_weights =
            op::v0::Constant::create(element::i8, ov::Shape{1, outChannels}, std::vector<int8_t>(outChannels, 1));
        auto tail_convert = std::make_shared<op::v0::Convert>(tail_weights, netPrecision);
        auto tail_dequantized =
            std::make_shared<op::v1::Multiply>(tail_convert,
                                               op::v0::Constant::create(netPrecision, {1, 1}, {0.01f}));
        auto tail = std::make_shared<ov::op::v0::MatMul>(fq_after, tail_dequantized, false, true);

        function = create_ov_model(netPrecision, input_params, tail, "FCAndFQ");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        // Model::inputs() returns by value; bind the vector, not an element of the temporary.
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = -1;
        in_data.range = 2;
        in_data.resolution = 256;
        auto tensor =
            ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[0], in_data);
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }

    // Fails if the graph stops being quantized or leaves ACL, so the test cannot pass vacuously.
    void checkQuantizedAclFullyConnected() {
        const auto runtime_model = compiledModel.get_runtime_model();
        size_t quantizedAclCount = 0;
        for (const auto& op : runtime_model->get_ops()) {
            const auto& rt = op->get_rt_info();
            if (rt.at(ov::exec_model_info::LAYER_TYPE).as<std::string>() != "FullyConnected") {
                continue;
            }
            const auto runtimePrecision = rt.at(ov::exec_model_info::RUNTIME_PRECISION).as<ov::element::Type>();
            const auto outputPrecision = rt.at(ov::exec_model_info::OUTPUT_PRECISIONS).as<ov::element::Type>();
            const auto implType = rt.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
            if (runtimePrecision == element::i8 && outputPrecision == element::i8 &&
                implType.find("acl") != std::string::npos) {
                ++quantizedAclCount;
            }
        }
        EXPECT_EQ(quantizedAclCount, 1U)
            << "Expected one ACL FullyConnected with i8 activations and an i8 destination";
    }
};

TEST_P(FCAndFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    // This used to SIGSEGV in compile_model(), so completing run() is itself part of the check.
    run();

    checkQuantizedAclFullyConnected();
    CheckPluginRelatedResults(compiledModel, "FullyConnected");
}

// On 32-bit ARM filterCPUInfo() leaves no parameters, so the suite is legitimately empty there.
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FCAndFQ);

namespace {

// 3D matches the [batch, tokens, hidden] shape of the transformer models that hit this.
std::vector<InputShape> inputShapes{
    {{}, {{16, 64}}},
    {{}, {{1, 16, 64}}},
    {{-1, -1, 64}, {{1, 16, 64}, {1, 32, 64}}},
};

const std::vector<CPUSpecificParams> cpuParams{
    CPUSpecificParams{{}, {}, {}, CPUTestsBase::makeSelectedTypeStr("gemm_acl", element::i8)}};

INSTANTIATE_TEST_SUITE_P(smoke_FCAndFQ_CPU,
                         FCAndFQ,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(filterCPUInfo(cpuParams)),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         FCAndFQ::getTestCaseName);

}  // namespace

/*
 * Floating-point FullyConnected followed by a FakeQuantize whose output ranges vary along the last axis:
 *   MatMul(f32, const f32 weights) -> FakeQuantize(output high [1, 2, 3, 4] on the last axis)
 * The output scale is not 1, so the FakeQuantize cannot be folded into an ACL int8 destination, but the
 * FullyConnected is f32 and never runs on the ACL int8 executor: the FakeQuantize must still be fused.
 * With snippets disabled FakeQuantizeDecomposition does not run, so the FakeQuantize reaches graph fusion as is;
 * a standalone FakeQuantize on axis 2 is not supported by the node.
 */
class FCAndNonFoldableFQ : public testing::WithParamInterface<InputShape>,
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

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        init_input_shapes({GetParam()});

        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};

        // Permutation weights: every output is exactly one input value, so the FakeQuantize input is exact.
        std::vector<float> weightsData(channels * channels, 0.0f);
        for (size_t o = 0; o < channels; o++) {
            weightsData[o * channels + (channels - 1 - o)] = 1.0f;
        }
        auto weights = op::v0::Constant::create(element::f32, ov::Shape{channels, channels}, weightsData);
        auto fc = std::make_shared<ov::op::v0::MatMul>(params[0], weights, false, true);

        auto inputLow = op::v0::Constant::create(element::f32, ov::Shape{}, {0.0f});
        auto inputHigh = op::v0::Constant::create(element::f32, ov::Shape{}, {1.0f});
        auto outputLow = op::v0::Constant::create(element::f32, ov::Shape{}, {0.0f});
        auto outputHigh =
            op::v0::Constant::create(element::f32, ov::Shape{1, 1, channels}, std::vector<float>{1.f, 2.f, 3.f, 4.f});
        auto fq = std::make_shared<ov::op::v0::FakeQuantize>(fc, inputLow, inputHigh, outputLow, outputHigh, 17);

        function = create_ov_model(element::f32, params, fq, "FCAndNonFoldableFQ");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        // Multiples of 1/16 in [-1, 2): below, inside and above the input range, and never halfway between two of
        // the 17 levels, so rounding is exact.
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = -1;
        in_data.range = 3;
        in_data.resolution = 16;
        auto tensor =
            ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[0], in_data);
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCAndNonFoldableFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();

    CheckNumberOfNodesWithType(compiledModel, "FullyConnected", 1);
    CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", 0);
}

namespace {

const std::vector<InputShape> nonFoldableFQInputShapes{
    {{}, {{1, 2, 4}}},
    {{-1, -1, 4}, {{1, 2, 4}, {2, 5, 4}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCAndNonFoldableFQ_CPU,
                         FCAndNonFoldableFQ,
                         ::testing::ValuesIn(nonFoldableFQInputShapes),
                         FCAndNonFoldableFQ::getTestCaseName);

}  // namespace

/*
 * INT8 FullyConnected followed by a FakeQuantize whose input ranges vary along the last axis:
 *   FakeQuantize(i8) -> MatMul(i8, const i8 weights) -> FakeQuantize(per-channel input ranges on the last axis)
 * ACLLowpFullyConnectedExecutor accepts only a FakeQuantize with per-tensor input scale/shift, so this one is applied
 * by oneDNN as a post-op and must be fused regardless of its output ranges.
 * With snippets disabled FakeQuantizeDecomposition does not run, so the FakeQuantize reaches graph fusion as is;
 * a standalone FakeQuantize on axis 2 is not supported by the node.
 */
using FCAndPerChannelFQParams = std::tuple<InputShape,  // input shape
                                           bool         // per-channel output ranges
                                           >;

class FCAndPerChannelFQ : public testing::WithParamInterface<FCAndPerChannelFQParams>,
                          virtual public SubgraphBaseTest,
                          public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCAndPerChannelFQParams>& obj) {
        const auto& [inputShape, perChannelOutput] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_perChannelOutput=" << perChannelOutput;
        return results.str();
    }

protected:
    static constexpr size_t channels = 4;

    void SetUp() override {
        const auto& [inputShape, perChannelOutput] = GetParam();
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        abs_threshold = 1e-3f;
        init_input_shapes({inputShape});

        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        // Signed activation range -> i8 activations.
        auto fqBefore =
            ov::test::utils::make_fake_quantize(params[0], element::f32, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});

        // Identity i8 weights with a unit dequantization scale, so every output is exactly one quantized input.
        std::vector<int8_t> weightsData(channels * channels, 0);
        for (size_t i = 0; i < channels; i++) {
            weightsData[i * channels + i] = 1;
        }
        auto weights = op::v0::Constant::create(element::i8, ov::Shape{channels, channels}, weightsData);
        auto convertWeights = std::make_shared<op::v0::Convert>(weights, element::f32);
        auto dequantizedWeights =
            std::make_shared<op::v1::Multiply>(convertWeights, op::v0::Constant::create(element::f32, {1, 1}, {1.0f}));
        auto fc = std::make_shared<ov::op::v0::MatMul>(fqBefore, dequantizedWeights, false, true);

        auto perChannel = [](const std::vector<float>& values) {
            return op::v0::Constant::create(element::f32, ov::Shape{1, 1, channels}, values);
        };
        auto perTensor = [](float value) {
            return op::v0::Constant::create(element::f32, ov::Shape{}, {value});
        };
        // Level steps of 0.01 and 0.005: inputs on the 0.01 grid never fall halfway between two levels.
        auto inputLow = perChannel({-1.28f, -0.64f, 0.0f, -1.275f});
        auto inputHigh = perChannel({1.27f, 0.635f, 2.55f, 0.0f});
        std::shared_ptr<ov::Node> outputLow = perTensor(-1.28f);
        std::shared_ptr<ov::Node> outputHigh = perTensor(1.27f);
        if (perChannelOutput) {
            outputLow = perChannel({0.0f, -1.0f, 0.0f, -3.0f});
            outputHigh = perChannel({1.0f, 2.0f, 3.0f, 4.0f});
        }
        auto fq = std::make_shared<ov::op::v0::FakeQuantize>(fc, inputLow, inputHigh, outputLow, outputHigh, 256);

        function = create_ov_model(element::f32, params, fq, "FCAndPerChannelFQ");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::Tensor tensor(funcInput.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<float>();
        // Steps of 0.01 over the i8 activation range, so the input FakeQuantize is exact.
        for (size_t i = 0; i < tensor.get_size(); i++) {
            data[i] = -1.28f + 0.01f * static_cast<float>((32 + i * 37) % 256);
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCAndPerChannelFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();

    CheckNumberOfNodesWithType(compiledModel, "FullyConnected", 1);
    // Only the input FakeQuantize stays: the output one is fused into the FullyConnected.
    CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", 1);
}

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_FCAndPerChannelFQ_CPU,
                         FCAndPerChannelFQ,
                         ::testing::Combine(::testing::ValuesIn(nonFoldableFQInputShapes),
                                            ::testing::Values(false, true)),
                         FCAndPerChannelFQ::getTestCaseName);

}  // namespace

#if defined(OPENVINO_ARCH_ARM64)
/*
 * INT8 FullyConnected followed by a FakeQuantize with per-tensor input ranges whose output scale is not 1:
 *   FakeQuantize(i8) -> MatMul(const i8 weights) -> FakeQuantize([0, 1] -> [0, 2] or per-channel output ranges)
 * The FullyConnected runs on ACL int8 with an f32 destination, where a fused FakeQuantize would not be applied, so the
 * FakeQuantize must stay a separate node. Rank 2, since a standalone per-channel FakeQuantize supports axis 1 only.
 * With snippets disabled FakeQuantizeDecomposition does not run, so the FakeQuantize reaches graph fusion as is.
 */
using FCInt8AndNonFoldableFQParams = std::tuple<InputShape,  // input shape
                                                bool         // per-channel output ranges
                                                >;

class FCInt8AndNonFoldableFQ : public testing::WithParamInterface<FCInt8AndNonFoldableFQParams>,
                               virtual public SubgraphBaseTest,
                               public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCInt8AndNonFoldableFQParams>& obj) {
        const auto& [inputShape, perChannelOutput] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_perChannelOutput=" << perChannelOutput;
        return results.str();
    }

protected:
    static constexpr size_t channels = 4;

    void SetUp() override {
        const auto& [inputShape, perChannelOutput] = GetParam();
        targetDevice = utils::DEVICE_CPU;
        selectedType = "gemm_acl_i8";
        configuration.insert(ov::hint::inference_precision(element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        abs_threshold = 1e-3F;
        init_input_shapes({inputShape});

        ov::ParameterVector params{std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        // Signed activation range -> i8 activations.
        const auto fqBefore =
            utils::make_fake_quantize(params[0], element::f32, 256, {}, {-1.28F}, {1.27F}, {-1.28F}, {1.27F});

        // Identity i8 weights with a unit dequantization scale, so every output is exactly one quantized input.
        std::vector<int8_t> weightsData(channels * channels, 0);
        for (size_t i = 0; i < channels; i++) {
            weightsData[i * channels + i] = 1;
        }
        const auto weights = op::v0::Constant::create(element::i8, Shape{channels, channels}, weightsData);
        const auto convertWeights = std::make_shared<op::v0::Convert>(weights, element::f32);
        const auto dequantizedWeights =
            std::make_shared<op::v1::Multiply>(convertWeights,
                                               op::v0::Constant::create(element::f32, Shape{1, 1}, {1.0F}));
        const auto fc = std::make_shared<op::v0::MatMul>(fqBefore, dequantizedWeights, false, true);

        // 17 levels: LPT does not turn the FakeQuantize into a u8/i8 one with a unit output scale.
        const auto inputLow = op::v0::Constant::create(element::f32, Shape{}, {0.0F});
        const auto inputHigh = op::v0::Constant::create(element::f32, Shape{}, {1.0F});
        const auto outputLow = op::v0::Constant::create(element::f32, Shape{}, {0.0F});
        const auto outputHigh =
            perChannelOutput
                ? op::v0::Constant::create(element::f32, Shape{1, channels}, std::vector<float>{1.F, 2.F, 3.F, 4.F})
                : op::v0::Constant::create(element::f32, Shape{}, {2.0F});
        const auto fq = std::make_shared<op::v0::FakeQuantize>(fc, inputLow, inputHigh, outputLow, outputHigh, 17);

        function = create_ov_model(element::f32, params, fq, "FCInt8AndNonFoldableFQ");
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto input = function->input();
        Tensor tensor(input.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<float>();
        // Steps of 0.01 over the i8 activation range: the input FakeQuantize is exact, and no value falls halfway
        // between two of the 17 levels.
        for (size_t i = 0; i < tensor.get_size(); i++) {
            data[i] = -1.28F + 0.01F * static_cast<float>((32 + i * 37) % 256);
        }
        inputs.insert({input.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCInt8AndNonFoldableFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();

    CheckPluginRelatedResults(compiledModel, "FullyConnected");
    // Both the input and the output FakeQuantize stay in the graph.
    CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", 2);
}

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_FCInt8AndNonFoldableFQ_CPU,
                         FCInt8AndNonFoldableFQ,
                         ::testing::Combine(::testing::Values(InputShape{{}, {{4, 4}}},
                                                              InputShape{{-1, 4}, {{4, 4}, {7, 4}}}),
                                            ::testing::Values(false, true)),
                         FCInt8AndNonFoldableFQ::getTestCaseName);

}  // namespace

/*
 * INT8 FullyConnected with per-channel weight scales, a dynamic shape and an f32 destination:
 *   FakeQuantize(u8/i8) -> MatMul(const i8 weights, scales[outChannels, 1]) -> [Add(bias)] -> [Sigmoid]
 * The scales are fused into the FullyConnected. ACL cannot apply them to an f32 destination, so
 * ACLLowpFullyConnectedExecutor applies them after the matrix multiplication, and a fused activation after the scales.
 */
using FCPerChannelScalesParams = std::tuple<InputShape,     // input shape
                                            element::Type,  // quantized activations type
                                            bool,           // bias
                                            bool            // sigmoid
                                            >;

class FCPerChannelScales : public testing::WithParamInterface<FCPerChannelScalesParams>,
                           virtual public SubgraphBaseTest,
                           public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCPerChannelScalesParams>& obj) {
        const auto& [inputShape, srcType, withBias, withSigmoid] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_src=" << srcType << "_bias=" << withBias << "_sigmoid=" << withSigmoid;
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64;
    static constexpr size_t outChannels = 32;

    void SetUp() override {
        const auto& [inputShape, srcType, withBias, withSigmoid] = GetParam();
        targetDevice = utils::DEVICE_CPU;
        selectedType = srcType == element::u8 ? "gemm_acl_I8" : "gemm_acl_i8";
        configuration.insert(ov::hint::inference_precision(element::f32));
        abs_threshold = 1e-3F;
        init_input_shapes({inputShape});

        inputLow = srcType == element::u8 ? 0.0F : -1.28F;
        const float inputHigh = inputLow + 2.55F;
        ov::ParameterVector params{std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        const auto fq = utils::make_fake_quantize(params[0],
                                                  element::f32,
                                                  256,
                                                  {},
                                                  {inputLow},
                                                  {inputHigh},
                                                  {inputLow},
                                                  {inputHigh});

        std::vector<int8_t> weightsData(outChannels * inChannels);
        for (size_t i = 0; i < weightsData.size(); i++) {
            weightsData[i] = static_cast<int8_t>(static_cast<int>((i * 101 + i / inChannels * 13) % 255) - 127);
        }
        std::vector<float> scalesData(outChannels);
        std::vector<float> biasData(outChannels);
        for (size_t i = 0; i < outChannels; i++) {
            scalesData[i] = 0.0002F * static_cast<float>(i + 1);
            biasData[i] = 0.05F * static_cast<float>(i) - 0.8F;
        }
        const auto weights = op::v0::Constant::create(element::i8, Shape{outChannels, inChannels}, weightsData);
        const auto convertWeights = std::make_shared<op::v0::Convert>(weights, element::f32);
        const auto dequantizedWeights = std::make_shared<op::v1::Multiply>(
            convertWeights,
            op::v0::Constant::create(element::f32, Shape{outChannels, 1}, scalesData));
        std::shared_ptr<ov::Node> last = std::make_shared<op::v0::MatMul>(fq, dequantizedWeights, false, true);
        if (withBias) {
            last =
                std::make_shared<op::v1::Add>(last,
                                              op::v0::Constant::create(element::f32, Shape{1, outChannels}, biasData));
        }
        if (withSigmoid) {
            last = std::make_shared<op::v0::Sigmoid>(last);
        }

        function = create_ov_model(element::f32, params, last, "FCPerChannelScales");
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto input = function->input();
        Tensor tensor(input.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<float>();
        // Steps of 0.01 over the activation range, so the input FakeQuantize is exact.
        for (size_t i = 0; i < tensor.get_size(); i++) {
            data[i] = inputLow + 0.01F * static_cast<float>((32 + i * 37) % 256);
        }
        inputs.insert({input.get_node_shared_ptr(), tensor});
    }

    float inputLow = 0.0F;
};

TEST_P(FCPerChannelScales, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();

    CheckPluginRelatedResults(compiledModel, "FullyConnected");
}

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_FCPerChannelScales_CPU,
                         FCPerChannelScales,
                         ::testing::Combine(::testing::Values(InputShape{{-1, 64}, {{2, 64}, {5, 64}, {1, 64}}},
                                                              InputShape{{-1, -1, 64}, {{1, 4, 64}, {2, 3, 64}}}),
                                            ::testing::Values(element::u8, element::i8),
                                            ::testing::Values(false, true),
                                            ::testing::Values(false, true)),
                         FCPerChannelScales::getTestCaseName);

}  // namespace
#endif
}  // namespace test
}  // namespace ov
