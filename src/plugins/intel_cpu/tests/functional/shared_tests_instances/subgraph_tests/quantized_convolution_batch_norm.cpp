// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/quantized_convolution_batch_norm.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "utils/precision_support.h"

using namespace ov::test;

namespace {

class QuantizedConvolutionBatchNorm : public ov::test::QuantizedConvolutionBatchNorm {
protected:
    void TearDown() override {
#if defined(OPENVINO_ARCH_X86_64)
        if (!ov::intel_cpu::hasAvx2Support() && std::get<0>(GetParam()) == ConvType::CONVOLUTION_BACKPROP) {
            SKIP_IF_CURRENT_TEST_IS_DISABLED();
            const auto runtimeModel = compiledModel.get_runtime_model();
            size_t deconvolutions = 0;
            for (const auto& node : runtimeModel->get_ordered_ops()) {
                const auto& rtInfo = node->get_rt_info();
                const auto layerType = rtInfo.find(ov::exec_model_info::LAYER_TYPE);
                ASSERT_NE(layerType, rtInfo.end());
                if (layerType->second.as<std::string>() == "Deconvolution") {
                    ++deconvolutions;
                    ASSERT_EQ(ov::element::f32, node->input_value(0).get_element_type());
                    ASSERT_EQ(ov::element::i8, node->input_value(1).get_element_type());
                }
            }
            ASSERT_GT(deconvolutions, 0);
            return;
        }
#endif
        ov::test::QuantizedConvolutionBatchNorm::TearDown();
    }
};

TEST_P(QuantizedConvolutionBatchNorm, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_QuantizedConvolutionBatchNorm, QuantizedConvolutionBatchNorm,
                         ::testing::Combine(
                             ::testing::ValuesIn({ConvType::CONVOLUTION, ConvType::CONVOLUTION_BACKPROP}),
                             ::testing::ValuesIn({
                                 QuantizeType::FAKE_QUANTIZE,
                                 QuantizeType::QUANTIZE_DEQUANTIZE,
                                 QuantizeType::COMPRESSED_WEIGHTS}),
                             ::testing::ValuesIn({IntervalsType::PER_TENSOR, IntervalsType::PER_CHANNEL}),
                             ::testing::Values(false),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         QuantizedConvolutionBatchNorm::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_QuantizedConvolutionBatchNormTransposeOnWeights, QuantizedConvolutionBatchNorm,
                         ::testing::Combine(
                             ::testing::ValuesIn({ConvType::CONVOLUTION, ConvType::CONVOLUTION_BACKPROP}),
                             ::testing::ValuesIn({
                                 QuantizeType::FAKE_QUANTIZE}),
                             ::testing::ValuesIn({IntervalsType::PER_TENSOR, IntervalsType::PER_CHANNEL}),
                             ::testing::Values(true),
                             ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         QuantizedConvolutionBatchNorm::getTestCaseName);

} // namespace
