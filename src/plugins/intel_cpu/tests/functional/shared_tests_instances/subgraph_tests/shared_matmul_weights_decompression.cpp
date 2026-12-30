// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/shared_matmul_weights_decompression.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"

#include "common_test_utils/test_constants.hpp"
#include "internal_properties.hpp"
#include "utils/precision_support.h"

using namespace ov::test;

namespace {
TEST_P(SharedMatmulWeightsDecompression, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::intel_cpu::hasAvx2Support()) {
        const auto results = compiledModel.get_runtime_model()->get_results();
        ASSERT_EQ(results.size(), 2);
        for (const auto& result : results) {
            const auto matmul = result->get_input_node_shared_ptr(0);
            ASSERT_GE(matmul->get_input_size(), 2);
            EXPECT_EQ(matmul->get_input_element_type(1), matmul->get_input_element_type(0));
        }
        return;
    }
#endif
    check_results();
}
const std::vector<MatMulDecompressionShapeParams> input_shapes = {
    {{{}, {{1, 1, 256}}}, {256, 128}},
    {{{}, {{1, 1, 256}}}, {256, 128}, 64ul},
};
const MatMulDecompressionShapeParams grouped_brgemm_shape = {{{}, {{1, 40, 512}}}, {512, 256}, 64ul};
const std::vector<ElementType> decompression_precisions = {ov::element::f16, ov::element::f32};
const std::vector<ElementType> weights_precisions = {ov::element::u8, ov::element::u4};
const std::vector<bool> transpose_weights = {true, false};

std::map<std::string, std::string> additional_config = {};
INSTANTIATE_TEST_SUITE_P(smoke_MatMulSharedCompressedWeights,
                         SharedMatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(utils::DEVICE_CPU),
                                            ::testing::ValuesIn(input_shapes),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::ValuesIn(transpose_weights),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),
                                            ::testing::Values(additional_config)),
                         SharedMatmulWeightsDecompression::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_MatMulGroupedWeightsDecompressionBRGEMM,
                        SharedMatmulWeightsDecompression,
                        ::testing::Combine(::testing::Values(utils::DEVICE_CPU),
                                        ::testing::Values(grouped_brgemm_shape),
                                        ::testing::Values(ov::element::u4),
                                        ::testing::Values(ov::element::f32),
                                        ::testing::Values(true),
                                        ::testing::Values(ov::test::utils::DecompressionType::full),
                                        ::testing::Values(true),
                                        ::testing::Values(additional_config)),
                        SharedMatmulWeightsDecompression::getTestCaseName);

std::map<std::string, std::string> model_distribution_config = {
    {ov::hint::model_distribution_policy.name(), "TENSOR_PARALLEL"},
    {ov::intel_cpu::enable_tensor_parallel.name(), "true"},
    {ov::num_streams.name(), "1"},
    {ov::inference_num_threads.name(), "1"}};
INSTANTIATE_TEST_SUITE_P(smoke_Model_Distribution_MatMulSharedCompressedWeights,
                         SharedMatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(utils::DEVICE_CPU),
                                            ::testing::ValuesIn(input_shapes),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),
                                            ::testing::Values(model_distribution_config)),
                         SharedMatmulWeightsDecompression::getTestCaseName);

}  // namespace
