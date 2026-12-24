// Copyright (C) 2018-2026 Intel Corporation
// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <utility>
#include <vector>

#include "custom/subgraph_tests/src/classes/moe.hpp"
#include "utils/cpu_test_utils.hpp"
using namespace CPUTestUtils;
namespace ov {
namespace test {
namespace {
const std::vector<MoEType> moe_types = {MoEType::MoE2GeMM, MoEType::MoE3GeMM};

const std::vector<MoeTestShapeParams> moe_params_smoke = {
    {
        {{-1, -1, 256}, {{2, 15, 256}, {2, 1, 256}, {3, 8, 256}}},  // data_shape,
                                                                    // seq_len=dynamic, hidden_size=256
        4,                                                          // topk
        8,                                                          // number_of_experts
        512                                                         // intermediate_size
    },
    {
        {{-1, -1, 128}, {{1, 32, 128}, {1, 1, 128}, {1, 16, 128}}},  // Different seq length
        2,                                                           // topk
        4,                                                           // number_of_experts
        256                                                          // intermediate_size
    },
};

std::vector<MoeTestShapeParams> with_masked_routing(std::vector<MoeTestShapeParams> moe_params) {
    for (auto& params : moe_params) {
        params.masked_routing = true;
    }
    return moe_params;
}
const std::vector<MoeTestShapeParams> moe_params_masked_routing = with_masked_routing(moe_params_smoke);

std::vector<ov::AnyMap> generate_f32_config() {
    return {{{ov::hint::dynamic_quantization_group_size.name(), std::numeric_limits<uint64_t>::max()},
             {ov::hint::inference_precision.name(), ov::element::f32}}};
}

#if !defined(_MSC_VER)
// MSVC builds only the KleidiAI assembly kernels, which do not include the f16 ones
std::vector<ov::AnyMap> generate_f16_config() {
    return {{{ov::hint::dynamic_quantization_group_size.name(), std::numeric_limits<uint64_t>::max()},
             {ov::hint::inference_precision.name(), ov::element::f16}}};
}
#endif

const std::vector<std::pair<ov::element::Type, int>> weights_precision_and_group_size = {
    {ov::element::i8, -1},
    {ov::element::i4, -1},
    {ov::element::i4, 32},
    {ov::element::i4, 64},
};

std::vector<MoeCompressedWeightsTestParams> compressed_weights_params(
    const std::vector<MoEType>& types,
    MoEActivationType activation_type,
    const std::vector<ov::AnyMap>& configs,
    const std::vector<MoeTestShapeParams>& moe_params = moe_params_smoke) {
    std::vector<MoeCompressedWeightsTestParams> params;
    for (const auto& shape_params : moe_params) {
        for (const auto moe_type : types) {
            for (const auto& [weights_precision, group_size] : weights_precision_and_group_size) {
                for (const auto& config : configs) {
                    params.emplace_back(shape_params,
                                        moe_type,
                                        activation_type,
                                        weights_precision,
                                        ov::element::f32,                           // decompression precision
                                        ov::element::f32,                           // scale precision
                                        ov::test::utils::DecompressionType::full,   // decompression multiply type
                                        ov::test::utils::DecompressionType::empty,  // decompression subtract type
                                        false,                                      // reshape on decompression
                                        group_size,                                 // decompression group size
                                        config,
                                        true);  // use_matmul_decompression_impl
                }
            }
        }
    }
    return params;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_MoESubgraph_basic,
                         MoESubgraphTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::ValuesIn(moe_types),
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::ValuesIn(generate_f32_config())),
                         MoESubgraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoESubgraph_3gemm_gelu,
                         MoESubgraphTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::Values(MoEType::MoE3GeMM),
                                            ::testing::Values(MoEActivationType::GELU),
                                            ::testing::ValuesIn(generate_f32_config())),
                         MoESubgraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoESubgraph_masked_routing,
                         MoESubgraphTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_masked_routing),
                                            ::testing::ValuesIn(moe_types),
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::ValuesIn(generate_f32_config())),
                         MoESubgraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_MoeCompressedWeights,
    MoECompressedWeightsSubgraphTest,
    ::testing::ValuesIn(compressed_weights_params(moe_types, MoEActivationType::SWISH, generate_f32_config())),
    MoECompressedWeightsSubgraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_MoeCompressedWeights_3gemm_gelu,
    MoECompressedWeightsSubgraphTest,
    ::testing::ValuesIn(compressed_weights_params({MoEType::MoE3GeMM}, MoEActivationType::GELU, generate_f32_config())),
    MoECompressedWeightsSubgraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoeCompressedWeights_masked_routing,
                         MoECompressedWeightsSubgraphTest,
                         ::testing::ValuesIn(compressed_weights_params(moe_types,
                                                                       MoEActivationType::SWISH,
                                                                       generate_f32_config(),
                                                                       moe_params_masked_routing)),
                         MoECompressedWeightsSubgraphTest::getTestCaseName);

#if !defined(_MSC_VER)
INSTANTIATE_TEST_SUITE_P(
    smoke_MoeCompressedWeights_f16,
    MoECompressedWeightsSubgraphTest,
    ::testing::ValuesIn(compressed_weights_params(moe_types, MoEActivationType::SWISH, generate_f16_config())),
    MoECompressedWeightsSubgraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_MoeCompressedWeights_3gemm_gelu_f16,
    MoECompressedWeightsSubgraphTest,
    ::testing::ValuesIn(compressed_weights_params({MoEType::MoE3GeMM}, MoEActivationType::GELU, generate_f16_config())),
    MoECompressedWeightsSubgraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoeCompressedWeights_masked_routing_f16,
                         MoECompressedWeightsSubgraphTest,
                         ::testing::ValuesIn(compressed_weights_params(moe_types,
                                                                       MoEActivationType::SWISH,
                                                                       generate_f16_config(),
                                                                       moe_params_masked_routing)),
                         MoECompressedWeightsSubgraphTest::getTestCaseName);
#endif

}  // namespace test
}  // namespace ov