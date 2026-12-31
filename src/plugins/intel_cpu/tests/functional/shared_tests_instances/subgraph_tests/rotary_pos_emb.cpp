// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "subgraph_tests/rotary_pos_emb.hpp"

#include "openvino/runtime/exec_model_info.hpp"
#include "utils/precision_support.h"

namespace ov {
namespace test {

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(RoPETestChatGLMSlice);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(RoPETestChatGLM2DRoPEStridedSlice);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(RoPETestChatGLMStridedSlice);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(RoPETestGPTOSS);

namespace {

class RoPETestChatGLMSliceCPU : public RoPETestChatGLMSlice {};
class RoPETestChatGLM2DRoPEStridedSliceCPU : public RoPETestChatGLM2DRoPEStridedSlice {};
class RoPETestChatGLMStridedSliceCPU : public RoPETestChatGLMStridedSlice {};
class RoPETestGPTOSSCPU : public RoPETestGPTOSS {};

void checkRoPEResults(const std::shared_ptr<const ov::Model>& runtimeModel, size_t expectedEltwiseCount) {
    size_t ropeCount = 0;
    size_t eltwiseCount = 0;
    for (const auto& node : runtimeModel->get_ops()) {
        const auto& info = node->get_rt_info();
        const auto type = info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
        ropeCount += type == "RoPE";
        if (type == "Eltwise") {
            ++eltwiseCount;
#if defined(OPENVINO_ARCH_X86_64)
            if (!ov::intel_cpu::hasAvx2Support()) {
                ASSERT_EQ(info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>(), "ref_f32");
            }
#endif
        }
    }
#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::intel_cpu::hasAvx2Support()) {
        ASSERT_EQ(ropeCount, 0);
        ASSERT_EQ(eltwiseCount, expectedEltwiseCount);
        return;
    }
#endif
    ASSERT_EQ(ropeCount, 1);
}

TEST_P(RoPETestChatGLMSliceCPU, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    checkRoPEResults(compiledModel.get_runtime_model(), 6);
}

TEST_P(RoPETestChatGLM2DRoPEStridedSliceCPU, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    checkRoPEResults(compiledModel.get_runtime_model(), 6);
}

TEST_P(RoPETestChatGLMStridedSliceCPU, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    checkRoPEResults(compiledModel.get_runtime_model(), 6);
}

TEST_P(RoPETestGPTOSSCPU, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    checkRoPEResults(compiledModel.get_runtime_model(), 6);
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestLlama2StridedSlice,
                         RoPETestLlama2StridedSlice,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestLlama2StridedSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLMStridedSlice,
                         RoPETestChatGLMStridedSliceCPU,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestChatGLMStridedSliceCPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestQwen7bStridedSlice,
                         RoPETestQwen7bStridedSlice,
                         ::testing::Combine(::testing::Values(true, false),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestQwen7bStridedSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestGPTJStridedSlice,
                         RoPETestGPTJStridedSlice,
                         ::testing::Combine(::testing::Values(true, false),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestGPTJStridedSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestLlama2Slice,
                         RoPETestLlama2Slice,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestLlama2Slice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLMSlice,
                         RoPETestChatGLMSliceCPU,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestChatGLMSliceCPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestQwen7bSlice,
                         RoPETestQwen7bSlice,
                         ::testing::Combine(::testing::Values(true, false),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestQwen7bSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestGPTJSlice,
                         RoPETestGPTJSlice,
                         ::testing::Combine(::testing::Values(true, false),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestGPTJSlice::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLM,
                         RoPETestChatGLM2DRoPEStridedSliceCPU,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestChatGLM2DRoPEStridedSliceCPU::getTestCaseName);

const std::vector<std::string> vit_param = {"VariadicSplit", "Slice", "StridedSlice"};
INSTANTIATE_TEST_SUITE_P(smoke_RoPETestQwenVL,
                         RoPETestQwenVL,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::ValuesIn(vit_param)),
                         RoPETestQwenVL::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestChatGLM,
                         RoPETestChatGLMHF,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values(true, false)),
                         RoPETestChatGLMHF::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestGPTOSS,
                         RoPETestGPTOSSCPU,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestGPTOSSCPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestLtxVideo,
                         RoPETestLtxVideo,
                         ::testing::Combine(::testing::Values(ov::element::f32, ov::element::bf16, ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestLtxVideo::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestLtxVideoTables,
                         RoPETestLtxVideoTables,
                         ::testing::Combine(::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestLtxVideoTables::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_RoPETestFlux,
                         RoPETestFlux,
                         ::testing::Combine(::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         RoPETestFlux::getTestCaseName);

}  // namespace test
}  // namespace ov
