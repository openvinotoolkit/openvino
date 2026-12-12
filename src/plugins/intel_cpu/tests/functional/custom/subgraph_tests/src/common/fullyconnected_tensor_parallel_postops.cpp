// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

namespace {

void expectFusedFakeQuantizeWithTensorParallel(const ov::CompiledModel& compiledModel,
                                               const std::string& expectedFcName,
                                               const std::string& expectedFqName) {
    EXPECT_TRUE(compiledModel.get_property(ov::intel_cpu::enable_tensor_parallel));

    const auto runtimeModel = compiledModel.get_runtime_model();
    size_t matchedFc = 0U;
    for (const auto& op : runtimeModel->get_ops()) {
        const auto& rt = op->get_rt_info();
        const auto layerType = rt.at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
        const auto originalNames = rt.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>();
        if (layerType == "FakeQuantize") {
            EXPECT_EQ(originalNames.find(expectedFqName), std::string::npos);
        }
        if (layerType == "FullyConnected" && originalNames.find(expectedFcName) != std::string::npos) {
            EXPECT_NE(originalNames.find(expectedFqName), std::string::npos);
            ++matchedFc;
        }
    }
    EXPECT_EQ(matchedFc, 1U);
}

using FCTensorParallelFQParams = std::tuple<InputShape,  // input shape
                                            size_t,      // output channels
                                            ov::Shape,   // dequantization scale shape ({1}, {OC}, {OC, 1})
                                            bool         // mixed-broadcast output FakeQuantize
                                            >;

class FCTensorParallelPerChannelFakeQuantize : public testing::WithParamInterface<FCTensorParallelFQParams>,
                                               virtual public SubgraphBaseTest,
                                               public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCTensorParallelFQParams>& obj) {
        const auto& [inputShape, outChannels, scaleShape, mixedBroadcastFq] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_OC=" << outChannels << "_ScaleShape=" << scaleShape
                << "_MixedFQ=" << mixedBroadcastFq;
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64U;

    void SetUp() override {
        const auto& [inputShape, outChannels, scaleShape, mixedBroadcastFq] = this->GetParam();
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

        const size_t rank = inputDynamicShapes[0].size();
        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        auto fq_in = ov::test::utils::make_fake_quantize(input_params[0],
                                                         element::f32,
                                                         256,
                                                         {},
                                                         {-1.28F},
                                                         {1.27F},
                                                         {-1.28F},
                                                         {1.27F});

        const bool postMatMul1DScale = (scaleShape.size() == 1U && scaleShape[0] > 1U);
        const size_t weightScaleCount = postMatMul1DScale ? 1U : ov::shape_size(scaleShape);
        std::vector<float> scales(outChannels);
        for (size_t i = 0U; i < outChannels; ++i) {
            scales[i] = 0.002F * static_cast<float>(i + 1U);
        }

        auto weights = op::v0::Constant::create(element::i8,
                                                ov::Shape{outChannels, inChannels},
                                                std::vector<int8_t>(outChannels * inChannels, 1));
        auto convert_weights = std::make_shared<op::v0::Convert>(weights, element::f32);
        std::shared_ptr<ov::Node> matmul_rhs = convert_weights;
        if (!postMatMul1DScale) {
            const ov::Shape weightScaleShape = (weightScaleCount == 1U) ? ov::Shape{1U, 1U} : scaleShape;
            const std::vector<float> weightScales(scales.begin(), scales.begin() + weightScaleCount);
            matmul_rhs = std::make_shared<op::v1::Multiply>(
                convert_weights,
                op::v0::Constant::create(element::f32, weightScaleShape, weightScales));
        }

        std::shared_ptr<ov::Node> fc = std::make_shared<ov::op::v0::MatMul>(fq_in, matmul_rhs, false, true);
        fc->set_friendly_name("target_fc");

        if (postMatMul1DScale) {
            fc = std::make_shared<op::v1::Multiply>(fc, op::v0::Constant::create(element::f32, scaleShape, scales));
        }

        ov::Shape fqChannelShape(rank, 1U);
        fqChannelShape.back() = outChannels;

        std::vector<float> fqOutLow(outChannels);
        std::vector<float> fqOutHigh(outChannels);
        for (size_t i = 0U; i < outChannels; ++i) {
            const float channelScale = 1.0F + 0.01F * static_cast<float>(i);
            fqOutLow[i] = -1.28F * channelScale;
            fqOutHigh[i] = 1.27F * channelScale;
        }

        std::shared_ptr<ov::Node> inputLowConst =
            mixedBroadcastFq ? op::v0::Constant::create(element::f32, {}, {-1.28F})
                             : op::v0::Constant::create(element::f32, fqChannelShape, fqOutLow);
        std::shared_ptr<ov::Node> inputHighConst = op::v0::Constant::create(element::f32, fqChannelShape, fqOutHigh);
        auto fq_out = std::make_shared<ov::op::v0::FakeQuantize>(fc,
                                                                 inputLowConst,
                                                                 inputHighConst,
                                                                 op::v0::Constant::create(element::f32, {}, {-1.28F}),
                                                                 op::v0::Constant::create(element::f32, {}, {1.27F}),
                                                                 256);
        fq_out->set_friendly_name("target_fq_out");

        function = create_ov_model(element::f32, input_params, fq_out, "FCTensorParallelPerChannelFakeQuantize");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::Tensor tensor(funcInput.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<float>();
        const size_t total = ov::shape_size(targetInputStaticShapes[0]);
        for (size_t i = 0U; i < total; ++i) {
            data[i] = ((i % 7U) == 0U) ? -0.10F : 0.05F;
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCTensorParallelPerChannelFakeQuantize, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    expectFusedFakeQuantizeWithTensorParallel(compiledModel, "target_fc", "target_fq_out");
}

const std::vector<FCTensorParallelFQParams> fqTpParams{
    {{{}, {{2, 64}}}, 33U, {1U}, false},
    {{{}, {{2, 64}}}, 33U, {33U, 1U}, false},
    {{{}, {{2, 64}}}, 33U, {33U}, false},
    {{{}, {{1, 4, 64}}}, 33U, {33U, 1U}, true},
    {{{-1, -1, 64}, {{1, 4, 64}, {2, 3, 64}}}, 33U, {33U, 1U}, true},
    {{{}, {{2, 64}}}, 3U, {3U, 1U}, false},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCTensorParallelPerChannelFQ_CPU,
                         FCTensorParallelPerChannelFakeQuantize,
                         ::testing::ValuesIn(fqTpParams),
                         FCTensorParallelPerChannelFakeQuantize::getTestCaseName);

using FCTensorParallelScaleShiftParams = std::tuple<InputShape,  // input shape
                                                    size_t       // output channels
                                                    >;

class FCTensorParallelPerChannelScaleShift : public testing::WithParamInterface<FCTensorParallelScaleShiftParams>,
                                             virtual public SubgraphBaseTest,
                                             public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCTensorParallelScaleShiftParams>& obj) {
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
        abs_threshold = 1e-5F;
        init_input_shapes({inputShape});

        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0])};
        std::vector<float> weightsData(outChannels * inChannels);
        for (size_t i = 0U; i < outChannels * inChannels; ++i) {
            weightsData[i] = ((i % 2U) == 0U ? 0.05F : -0.05F);
        }
        auto weights = op::v0::Constant::create(element::f32, ov::Shape{outChannels, inChannels}, weightsData);
        auto fc = std::make_shared<ov::op::v0::MatMul>(input_params[0], weights, false, true);

        std::vector<float> slopes(outChannels);
        std::vector<float> mulScales(outChannels);
        std::vector<float> addShifts(outChannels);
        for (size_t i = 0U; i < outChannels; ++i) {
            slopes[i] = 0.1F + 0.01F * static_cast<float>(i);
            mulScales[i] = 0.5F + 0.02F * static_cast<float>(i);
            addShifts[i] = -0.25F + 0.03F * static_cast<float>(i);
        }

        auto prelu =
            std::make_shared<op::v0::PRelu>(fc, op::v0::Constant::create(element::f32, {1U, outChannels}, slopes));
        auto mul =
            std::make_shared<op::v1::Multiply>(prelu,
                                               op::v0::Constant::create(element::f32, {1U, outChannels}, mulScales));
        auto add =
            std::make_shared<op::v1::Add>(mul, op::v0::Constant::create(element::f32, {1U, outChannels}, addShifts));

        function = create_ov_model(element::f32, input_params, add, "FCTensorParallelPerChannelScaleShift");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::Tensor tensor(funcInput.get_element_type(), targetInputStaticShapes[0]);
        auto* data = tensor.data<float>();
        const size_t total = ov::shape_size(targetInputStaticShapes[0]);
        for (size_t i = 0U; i < total; ++i) {
            data[i] = -0.5F + 0.02F * static_cast<float>(i % 64U);
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
};

TEST_P(FCTensorParallelPerChannelScaleShift, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    EXPECT_TRUE(compiledModel.get_property(ov::intel_cpu::enable_tensor_parallel));
}

const std::vector<FCTensorParallelScaleShiftParams> scaleShiftTpParams{
    {{{}, {{2, 64}}}, 33U},
    {{{-1, 64}, {{2, 64}, {5, 64}}}, 33U},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCTensorParallelPerChannelScaleShift_CPU,
                         FCTensorParallelPerChannelScaleShift,
                         ::testing::ValuesIn(scaleShiftTpParams),
                         FCTensorParallelPerChannelScaleShift::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
