// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

/*
 * FakeQuantize -> MatMul(transpose_b) with i8 weights and a per-output-channel dequantization scale, f32 output:
 *   Parameter -> FakeQuantize -> MatMul <- Multiply(Convert(i8 weights), scales[N, 1])
 * With an activation zero point of 0 (u8) or 128 (shifted to i8) no zero-point correction is needed, so on ARM the
 * dequantization Multiply is fused into FullyConnected as per-channel dqScales. With a dynamic input shape the
 * ACL low-precision executor rejects per-channel scales on update and the oneDNN FullyConnected executor takes
 * the node; it must apply attrs.dqScales, as the oneDNN MatMul and Convolution executors do. Without them the
 * output was the unscaled integer accumulator.
 */

typedef std::tuple<InputShape,              // input shape
                   std::pair<float, float>  // FakeQuantize input range (low, high)
                   >
    FCPerChannelDequantizationParams;

class FCPerChannelDequantization : public testing::WithParamInterface<FCPerChannelDequantizationParams>,
                                   virtual public SubgraphBaseTest,
                                   public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCPerChannelDequantizationParams>& obj) {
        const auto& [inputShape, range] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_FQ=" << range.first << "_" << range.second;
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64;
    static constexpr size_t outChannels = 32;

    void SetUp() override {
        const auto& [inputShape, range] = this->GetParam();
        targetDevice = ov::test::utils::DEVICE_CPU;
        // f32 keeps the expected values exact; with f16 the faulty output overflows to inf instead.
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f32});
        abs_threshold = 2e-2f;
        fqRange = range;
        init_input_shapes({inputShape});

        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        auto fq = ov::test::utils::make_fake_quantize(input_params[0],
                                                      element::f32,
                                                      256,
                                                      {},
                                                      {range.first},
                                                      {range.second},
                                                      {range.first},
                                                      {range.second});

        // Distinct scales per output channel, so applying channel 0's scale everywhere is detectable.
        std::vector<float> scales(outChannels);
        for (size_t i = 0; i < outChannels; ++i) {
            scales[i] = 0.002f * static_cast<float>(i + 1);
        }
        auto weights = ov::test::utils::make_constant(element::i8, ov::Shape{outChannels, inChannels});
        auto convert_weights = std::make_shared<op::v0::Convert>(weights, element::f32);
        auto dequantized_weights =
            std::make_shared<op::v1::Multiply>(convert_weights,
                                               op::v0::Constant::create(element::f32, {outChannels, 1}, scales));
        auto fc = std::make_shared<ov::op::v0::MatMul>(fq, dequantized_weights, false, true);

        function = create_ov_model(element::f32, input_params, fc, "FCPerChannelDequantization");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = fqRange.first;
        in_data.range = static_cast<uint32_t>(std::ceil(fqRange.second - fqRange.first));
        in_data.resolution = 256;
        auto tensor =
            ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[0], in_data);
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }

    std::pair<float, float> fqRange;
};

TEST_P(FCPerChannelDequantization, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
}

namespace {

void expectInt8OneDnnFullyConnected(const ov::CompiledModel& compiledModel,
                                    const std::string& expectedLayerName = {},
                                    const std::string& expectedFusedFqName = {},
                                    bool expectTensorParallel = false) {
    if (expectTensorParallel) {
        EXPECT_TRUE(compiledModel.get_property(ov::intel_cpu::enable_tensor_parallel));
    }

    const auto runtimeModel = compiledModel.get_runtime_model();
    size_t matched = 0U;
    for (const auto& op : runtimeModel->get_ops()) {
        const auto& rt = op->get_rt_info();
        const auto layerType = rt.at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
        const auto originalNames = rt.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>();
        if (!expectedFusedFqName.empty() && layerType == "FakeQuantize") {
            EXPECT_EQ(originalNames.find(expectedFusedFqName), std::string::npos);
        }
        if (layerType != "FullyConnected") {
            continue;
        }
        if (!expectedLayerName.empty() && originalNames.find(expectedLayerName) == std::string::npos) {
            continue;
        }
        if (!expectedFusedFqName.empty()) {
            EXPECT_NE(originalNames.find(expectedFusedFqName), std::string::npos);
        }
        const auto runtimePrecision = rt.at(ov::exec_model_info::RUNTIME_PRECISION).as<ov::element::Type>();
        const auto implType = rt.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        if (runtimePrecision == element::i8 && implType.find("acl") == std::string::npos) {
            ++matched;
        }
    }
    EXPECT_EQ(matched, 1U);
}

}  // namespace

/*
 * Dynamic INT8 FullyConnected with bias followed by per-channel FakeQuantize:
 *   Parameter -> FQ_in -> MatMul <- Multiply(Convert(i8), scales[N, 1]) -> Add(bias) -> FQ_out(per-channel)
 * On ARM, ConvertFullyConnectedBias moves bias before dequantization in accumulator units.
 * Per-channel FQ_out keeps ACL from running (at runtime with Snippets ON, or at creation with Snippets OFF),
 * so the oneDNN FullyConnected executor runs and must scale accumulator bias by attrs.dqScales.
 */
class FCPerChannelDequantizationWithBias : public testing::WithParamInterface<ov::intel_cpu::SnippetsMode>,
                                           virtual public SubgraphBaseTest,
                                           public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ov::intel_cpu::SnippetsMode>& obj) {
        std::ostringstream results;
        results << "SnippetsMode=" << obj.param;
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64U;
    static constexpr size_t outChannels = 32U;

    void SetUp() override {
        const auto snippetsMode = this->GetParam();
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(ov::element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(snippetsMode));
        abs_threshold = 2e-2F;
        init_input_shapes({{{-1, inChannels}, {{2, inChannels}}}});

        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        auto fq_in = ov::test::utils::make_fake_quantize(input_params[0],
                                                         element::f32,
                                                         256,
                                                         {},
                                                         {-1.28F},
                                                         {1.27F},
                                                         {-1.28F},
                                                         {1.27F});

        std::vector<float> scales(outChannels);
        std::vector<float> bias(outChannels);
        std::vector<float> fqOutLow(outChannels);
        std::vector<float> fqOutHigh(outChannels);
        for (size_t i = 0U; i < outChannels; ++i) {
            scales[i] = 0.002F * static_cast<float>(i + 1U);
            // Row 0 fills inputs with -0.10F -> q = -10, weights = 1, dot = -640; bias cancels dot product.
            bias[i] = 640.0F * 0.01F * scales[i];
            const float channelScale = 1.0F + 0.01F * static_cast<float>(i);
            fqOutLow[i] = -1.28F * channelScale;
            fqOutHigh[i] = 1.27F * channelScale;
        }

        auto weights = op::v0::Constant::create(element::i8,
                                                ov::Shape{outChannels, inChannels},
                                                std::vector<int8_t>(outChannels * inChannels, 1));
        auto convert_weights = std::make_shared<op::v0::Convert>(weights, element::f32);
        auto dequantized_weights =
            std::make_shared<op::v1::Multiply>(convert_weights,
                                               op::v0::Constant::create(element::f32, {outChannels, 1}, scales));
        auto fc = std::make_shared<ov::op::v0::MatMul>(fq_in, dequantized_weights, false, true);
        fc->set_friendly_name("target_fc");
        auto add =
            std::make_shared<ov::op::v1::Add>(fc, op::v0::Constant::create(element::f32, {1, outChannels}, bias));
        auto fq_out = std::make_shared<ov::op::v0::FakeQuantize>(
            add,
            op::v0::Constant::create(element::f32, {1, outChannels}, fqOutLow),
            op::v0::Constant::create(element::f32, {1, outChannels}, fqOutHigh),
            op::v0::Constant::create(element::f32, {}, {-1.28F}),
            op::v0::Constant::create(element::f32, {}, {1.27F}),
            256);
        fq_out->set_friendly_name("target_fq_out");

        // Quantized consumer forces LPT to quantize fq_out to i8 so ConvertFullyConnectedBias fires;
        // identity i8 weights preserve each individual channel's output value unchanged.
        std::vector<int8_t> identityWeights(outChannels * outChannels, 0);
        for (size_t i = 0U; i < outChannels; ++i) {
            identityWeights[i * outChannels + i] = 1;
        }
        auto tail_weights = op::v0::Constant::create(element::i8, ov::Shape{outChannels, outChannels}, identityWeights);
        auto tail_convert = std::make_shared<op::v0::Convert>(tail_weights, element::f32);
        auto tail_dequantized =
            std::make_shared<op::v1::Multiply>(tail_convert, op::v0::Constant::create(element::f32, {1, 1}, {1.0F}));
        auto tail = std::make_shared<ov::op::v0::MatMul>(fq_out, tail_dequantized, false, true);

        function = create_ov_model(element::f32, input_params, tail, "FCPerChannelDequantizationWithBias");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::Tensor tensor(funcInput.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<float>();
        const size_t rows = targetInputStaticShapes[0][0];
        for (size_t r = 0U; r < rows; ++r) {
            const float val = (r == 0U) ? -0.10F : 0.05F;
            std::fill_n(data + r * inChannels, inChannels, val);
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCPerChannelDequantizationWithBias, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    const std::string expectedFusedFq = (GetParam() == ov::intel_cpu::SnippetsMode::DISABLE) ? "target_fq_out" : "";
    expectInt8OneDnnFullyConnected(compiledModel, "target_fc", expectedFusedFq);
}

using FCPerChannelDequantizationTPParams = std::tuple<InputShape,  // input shape
                                                      size_t       // output channels
                                                      >;

class FCPerChannelDequantizationTensorParallel : public testing::WithParamInterface<FCPerChannelDequantizationTPParams>,
                                                 virtual public SubgraphBaseTest,
                                                 public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCPerChannelDequantizationTPParams>& obj) {
        const auto& [inputShape, outChannels] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_OC=" << outChannels;
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64U;

    void SetUp() override {
        const auto& [inputShape, outChannels] = this->GetParam();
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(ov::element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        configuration.insert(ov::hint::model_distribution_policy(
            std::set<ov::hint::ModelDistributionPolicy>{ov::hint::ModelDistributionPolicy::TENSOR_PARALLEL}));
        configuration.insert(ov::intel_cpu::enable_tensor_parallel(true));
        configuration.insert(ov::num_streams(1));
        configuration.insert(ov::inference_num_threads(1));
        abs_threshold = 2e-2F;
        init_input_shapes({inputShape});

        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        auto fq = ov::test::utils::make_fake_quantize(input_params[0],
                                                      element::f32,
                                                      256,
                                                      {},
                                                      {-1.28F},
                                                      {1.27F},
                                                      {-1.28F},
                                                      {1.27F});

        std::vector<float> scales(outChannels);
        for (size_t i = 0U; i < outChannels; ++i) {
            scales[i] = 0.002F * static_cast<float>(i + 1U);
        }
        auto weights = ov::test::utils::make_constant(element::i8, ov::Shape{outChannels, inChannels});
        auto convert_weights = std::make_shared<op::v0::Convert>(weights, element::f32);
        auto dequantized_weights =
            std::make_shared<op::v1::Multiply>(convert_weights,
                                               op::v0::Constant::create(element::f32, {outChannels, 1}, scales));
        auto fc = std::make_shared<ov::op::v0::MatMul>(fq, dequantized_weights, false, true);

        function = create_ov_model(element::f32, input_params, fc, "FCPerChannelDequantizationTensorParallel");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = -1.28;
        in_data.range = 3;
        in_data.resolution = 256;
        auto tensor =
            ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[0], in_data);
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCPerChannelDequantizationTensorParallel, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    expectInt8OneDnnFullyConnected(compiledModel, {}, {}, true);
}

/*
 * Tensor-parallel INT8 FullyConnected with bias and fused per-channel FakeQuantize:
 *   Parameter -> FQ_in -> MatMul <- Multiply(Convert(i8), scales[N, 1]) -> Add(bias) -> FQ_out(per-channel) -> tail
 * Slicing ARG_DST per shard requires slicing attrs.dqScales AND the fused FakeQuantize channel parameters
 * identically, while keeping descriptor selection unsliced so OC_shard == 1 (e.g. OC=3 split 1+2) does not
 * make rank 0 treat the per-channel FakeQuantize as per-tensor during ExecutorFactory filtering.
 */
class FCPerChannelDequantizationWithBiasTensorParallel
    : public testing::WithParamInterface<FCPerChannelDequantizationTPParams>,
      virtual public SubgraphBaseTest,
      public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCPerChannelDequantizationTPParams>& obj) {
        const auto& [inputShape, outChannels] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_OC=" << outChannels;
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64U;

    void SetUp() override {
        const auto& [inputShape, outChannels] = this->GetParam();
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(ov::element::f32));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        configuration.insert(ov::hint::model_distribution_policy(
            std::set<ov::hint::ModelDistributionPolicy>{ov::hint::ModelDistributionPolicy::TENSOR_PARALLEL}));
        configuration.insert(ov::intel_cpu::enable_tensor_parallel(true));
        configuration.insert(ov::num_streams(1));
        configuration.insert(ov::inference_num_threads(1));
        abs_threshold = 2e-2F;
        init_input_shapes({inputShape});

        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        auto fq_in = ov::test::utils::make_fake_quantize(input_params[0],
                                                         element::f32,
                                                         256,
                                                         {},
                                                         {-1.28F},
                                                         {1.27F},
                                                         {-1.28F},
                                                         {1.27F});

        std::vector<float> scales(outChannels);
        std::vector<float> bias(outChannels);
        std::vector<float> fqOutLow(outChannels);
        std::vector<float> fqOutHigh(outChannels);
        for (size_t i = 0U; i < outChannels; ++i) {
            scales[i] = 0.002F * static_cast<float>(i + 1U);
            // Row 0 fills inputs with -0.10F -> q = -10, weights = 1, dot = -640; bias cancels dot product.
            bias[i] = 640.0F * 0.01F * scales[i];
            const float channelScale = 1.0F + 0.01F * static_cast<float>(i);
            fqOutLow[i] = -1.28F * channelScale;
            fqOutHigh[i] = 1.27F * channelScale;
        }

        auto weights = op::v0::Constant::create(element::i8,
                                                ov::Shape{outChannels, inChannels},
                                                std::vector<int8_t>(outChannels * inChannels, 1));
        auto convert_weights = std::make_shared<op::v0::Convert>(weights, element::f32);
        auto dequantized_weights =
            std::make_shared<op::v1::Multiply>(convert_weights,
                                               op::v0::Constant::create(element::f32, {outChannels, 1}, scales));
        auto fc = std::make_shared<ov::op::v0::MatMul>(fq_in, dequantized_weights, false, true);
        fc->set_friendly_name("target_fc");
        auto add =
            std::make_shared<ov::op::v1::Add>(fc, op::v0::Constant::create(element::f32, {1, outChannels}, bias));
        auto fq_out = std::make_shared<ov::op::v0::FakeQuantize>(
            add,
            op::v0::Constant::create(element::f32, {1, outChannels}, fqOutLow),
            op::v0::Constant::create(element::f32, {1, outChannels}, fqOutHigh),
            op::v0::Constant::create(element::f32, {}, {-1.28F}),
            op::v0::Constant::create(element::f32, {}, {1.27F}),
            256);
        fq_out->set_friendly_name("target_fq_out");

        std::vector<int8_t> identityWeights(outChannels * outChannels, 0);
        for (size_t i = 0U; i < outChannels; ++i) {
            identityWeights[i * outChannels + i] = 1;
        }
        auto tail_weights = op::v0::Constant::create(element::i8, ov::Shape{outChannels, outChannels}, identityWeights);
        auto tail_convert = std::make_shared<op::v0::Convert>(tail_weights, element::f32);
        auto tail_dequantized =
            std::make_shared<op::v1::Multiply>(tail_convert, op::v0::Constant::create(element::f32, {1, 1}, {1.0F}));
        auto tail = std::make_shared<ov::op::v0::MatMul>(fq_out, tail_dequantized, false, true);

        function =
            create_ov_model(element::f32, input_params, tail, "FCPerChannelDequantizationWithBiasTensorParallel");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::Tensor tensor(funcInput.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<float>();
        const size_t rows = targetInputStaticShapes[0][0];
        for (size_t r = 0U; r < rows; ++r) {
            const float val = (r == 0U) ? -0.10F : 0.05F;
            std::fill_n(data + r * inChannels, inChannels, val);
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCPerChannelDequantizationWithBiasTensorParallel, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    expectInt8OneDnnFullyConnected(compiledModel, "target_fc", "target_fq_out", true);
}

namespace {

const std::vector<InputShape> inputShapes{
    {{}, {{2, 64}}},
    {{-1, 64}, {{2, 64}, {5, 64}}},
    {{-1, -1, 64}, {{1, 4, 64}, {2, 3, 64}}},
};

// Zero point 0 (u8) and 128 (shifted to i8) fuse the scales into FullyConnected; zero point 85 keeps a
// separate dequantization and serves as a control.
const std::vector<std::pair<float, float>> fqRanges{
    {0.f, 2.55f},
    {-1.28f, 1.27f},
    {-0.5f, 1.f},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCPerChannelDequantization_CPU,
                         FCPerChannelDequantization,
                         ::testing::Combine(::testing::ValuesIn(inputShapes), ::testing::ValuesIn(fqRanges)),
                         FCPerChannelDequantization::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_FCPerChannelDequantizationWithBias_CPU,
                         FCPerChannelDequantizationWithBias,
                         ::testing::Values(ov::intel_cpu::SnippetsMode::ENABLE, ov::intel_cpu::SnippetsMode::DISABLE),
                         FCPerChannelDequantizationWithBias::getTestCaseName);

const std::vector<FCPerChannelDequantizationTPParams> tpParams{
    {{{}, {{2, 64}}}, 32U},
    {{{}, {{2, 64}}}, 33U},
    {{{-1, 64}, {{2, 64}, {5, 64}}}, 32U},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCPerChannelDequantizationTP_CPU,
                         FCPerChannelDequantizationTensorParallel,
                         ::testing::ValuesIn(tpParams),
                         FCPerChannelDequantizationTensorParallel::getTestCaseName);

const std::vector<FCPerChannelDequantizationTPParams> biasTpParams{
    {{{}, {{2, 64}}}, 33U},
    {{{-1, 64}, {{2, 64}, {5, 64}}}, 33U},
    {{{}, {{2, 64}}}, 3U},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCPerChannelDequantizationWithBiasTP_CPU,
                         FCPerChannelDequantizationWithBiasTensorParallel,
                         ::testing::ValuesIn(biasTpParams),
                         FCPerChannelDequantizationWithBiasTensorParallel::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
