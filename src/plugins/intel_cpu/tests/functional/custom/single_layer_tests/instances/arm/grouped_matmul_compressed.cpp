// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/grouped_matmul.hpp"

#include <cstdint>

#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/properties.hpp"

namespace {
using namespace ov::test;
using ov::test::utils::DecompressionType;

// KleidiAI supports symmetric i8/i4 weights and asymmetric group-wise u4 weights with u4 zero-points.
// Dynamic activation quantization (fcDynamicQuantizationGroupSize) must be
// disabled (set to UINT64_MAX) to enable the static-weight-compression path,
// following the same convention as smoke_MatMulCompressedWeights_Kleidiai.
const ov::AnyMap kleidiai_compressed_config = {
    ov::hint::dynamic_quantization_group_size(UINT64_MAX)};

const std::vector<ov::element::Type> weights_precisions = {ov::element::i8, ov::element::i4};
const std::vector<ov::element::Type> decompression_precisions = {ov::element::f32};

const std::vector<GroupedMatMulShapeParams> shapes = {
    // 3D x 3D: A:[G,M,K] x B:[G,N,K] -> [G,M,N], dynamic M dim.
    {{ov::PartialShape{4, -1, 128}, {{4, 8, 128}, {4, 1, 128}, {4, 16, 128}}}, {4, 256, 128}, {}},
    {{ov::PartialShape{8, -1, 256}, {{8, 4, 256}, {8, 1, 256}}}, {8, 512, 256}, {}},
    // 2D x 3D: A:[T,K] x B:[G,N,K] -> [T,N], dynamic T dim.
    {{ov::PartialShape{-1, 128}, {{16, 128}, {32, 128}, {8, 128}}}, {4, 256, 128}, TokensPerExpert{{8, 0, 8, 0}, {0, 16, 0, 16}, {4, 4, 0, 0}}},
    {{ov::PartialShape{-1, 128}, {{12, 128}, {20, 128}}}, {4, 256, 128}, TokensPerExpert{{4, 5, 3, 0}, {0, 7, 6, 7}}},
    {{ov::PartialShape{-1, 256}, {{16, 256}, {32, 256}}}, {8, 512, 256}, TokensPerExpert{{4, 2, 2, 2, 2, 2, 1, 1}, {2, 6, 4, 4, 4, 4, 4, 4}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmul")),
                         GroupedMatMulLayerTest::getTestCaseName);

// Corner cases: odd K, non-power-of-2 N
const std::vector<GroupedMatMulShapeParams> shapes_corner_cases = {
    {{ov::PartialShape{4, -1, 77}, {{4, 8, 77}, {4, 1, 77}, {4, 8, 77}}}, {4, 123, 77}, {}},
    {{ov::PartialShape{-1, 77}, {{12, 77}, {20, 77}}}, {4, 123, 77}, TokensPerExpert{{4, 5, 3, 0}, {0, 7, 6, 7}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_CornerCases,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_corner_cases),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmul")),
                         GroupedMatMulLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            // Symmetric i8/i4 with channel-wise scales; asymmetric u4 is covered below
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmulCompressed"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_CornerCases,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_corner_cases),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::i8),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmulCompressed"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

// KleidiAI needs an even K for 4-bit weights, so odd-K i4 falls back to the decompressed GatherMatmul
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_CornerCases_I4OddK,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_corner_cases),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::i4),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmul"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

// INT8 KleidiAI experts run a 1-row GEMV kernel when an expert gets one row and a 16x4 GEMM
// kernel otherwise. Each expert keeps its executor across iterations, so its row count goes
// 1 -> many -> 1. N % 4 != 0. In 2D x 3D entries every T must be distinct (the routing row is
// looked up by input shape) and each routing row must sum to T.
const std::vector<GroupedMatMulShapeParams> shapes_kernel_switch = {
    // 3D x 3D: every expert gets M rows; M: 1 -> 17 -> 1 -> 3
    {{ov::PartialShape{4, -1, 64}, {{4, 1, 64}, {4, 17, 64}, {4, 1, 64}, {4, 3, 64}}}, {4, 30, 64}, {}},
    // 2D x 3D: rows per expert e0: 1, 1, 0; e1: 1, 2, 1; e2: 1, 17, 0; e3: 1, 17, 1
    {{ov::PartialShape{-1, 77}, {{4, 77}, {37, 77}, {2, 77}}},
     {4, 30, 77},
     TokensPerExpert{{1, 1, 1, 1}, {1, 2, 17, 17}, {0, 1, 0, 1}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_KernelSwitch,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_kernel_switch),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::i8),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmulCompressed"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_Asym,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::u4),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(32, 64),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmulCompressed"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

const std::vector<GroupedMatMulShapeParams> shapes_single_expert = {
    {{ov::PartialShape{1, -1, 128}, {{1, 8, 128}, {1, 1, 128}}}, {1, 256, 128}, {}},
    {{ov::PartialShape{-1, 128}, {{8, 128}, {1, 128}}}, {1, 256, 128}, TokensPerExpert{{8}, {1}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_SingleExpert,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_single_expert),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmulCompressed"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_Asym_SingleExpert,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_single_expert),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::u4),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmulCompressed"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

// The KleidiAI executor reads f32 scales only; f16 scales kept by dynamic inference precision fall back.
const ov::AnyMap kleidiai_f16_scales_config = {ov::hint::dynamic_quantization_group_size(UINT64_MAX),
                                               ov::hint::inference_precision(ov::element::dynamic)};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_F16Scales_Fallback,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmul"),
                                            ::testing::Values(kleidiai_f16_scales_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

const std::vector<GroupedMatMulShapeParams> shapes_asym_fallback = {
    {{ov::PartialShape{4, -1, 384}, {{4, 8, 384}, {4, 1, 384}}}, {4, 123, 384}, {}},
};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_Asym_Fallback,
                         GroupedMatMulCompressedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_asym_fallback),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::u4),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(16, 128),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values("GatherMatmul"),
                                            ::testing::Values(kleidiai_compressed_config)),
                         GroupedMatMulCompressedLayerTest::getTestCaseName);

}  // namespace
