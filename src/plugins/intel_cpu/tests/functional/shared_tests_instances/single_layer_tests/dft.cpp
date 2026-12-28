// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/dft.hpp"

#include <vector>

#include "common_test_utils/test_constants.hpp"

namespace {
using ov::test::DFTLayerTest;

const std::vector<ov::test::utils::DFTOpType> op_types = {ov::test::utils::DFTOpType::FORWARD,
                                                          ov::test::utils::DFTOpType::INVERSE};

const std::vector<ov::element::Type> input_type = {ov::element::f32, ov::element::bf16};
const std::vector<ov::test::utils::InputLayerType> axes_in_type = {ov::test::utils::InputLayerType::CONSTANT,
                                                                   ov::test::utils::InputLayerType::PARAMETER};

const std::vector<ov::test::utils::InputLayerType> signal_size_in_type = {ov::test::utils::InputLayerType::CONSTANT,
                                                                          ov::test::utils::InputLayerType::PARAMETER};

const std::vector<std::vector<ov::Shape>> input_shapes_static = {
    {{10, 4, 20, 32, 2}},
    {{2, 5, 7, 8, 2}},
    {{1, 120, 128, 1, 2}},
};

const std::vector<std::vector<ov::test::InputShape>> input_shapes = {
    // Dynamic shapes
    {{{{-1, 4, 20, 32, 2}}, {{10, 4, 20, 32, 2}, {1, 4, 20, 32, 2}}}},
    {{{{-1, -1, -1, -1, 2}}, {{2, 5, 7, 8, 2}, {10, 4, 20, 32, 2}}}},

    // Static shapes
    {{{{10, 4, 20, 32, 2}}, {{10, 4, 20, 32, 2}}}},
    {{{{2, 5, 7, 8, 2}}, {{2, 5, 7, 8, 2}}}},
    {{{{1, 120, 128, 1, 2}}, {{1, 120, 128, 1, 2}}}},
};

/* 1D DFT */

const std::vector<std::vector<int64_t>> axes1D = {{0}, {1}, {2}, {3}, {-2}};
const std::vector<std::vector<int64_t>> signalSizes1D = {{}, {16}, {40}};

const auto testCase1D = ::testing::Combine(::testing::ValuesIn(input_shapes),
                                           ::testing::ValuesIn(input_type),
                                           ::testing::ValuesIn(axes1D),
                                           ::testing::ValuesIn(signalSizes1D),
                                           ::testing::ValuesIn(op_types),
                                           ::testing::Values(ov::test::utils::DEVICE_CPU),
                                           ::testing::ValuesIn(axes_in_type),
                                           ::testing::ValuesIn(signal_size_in_type));

/* 2D DFT */

const std::vector<std::vector<int64_t>> axes2D = {{0, 1}, {2, 1}, {2, 3}, {2, 0}, {1, 3}, {-1, -2}};
const std::vector<std::vector<int64_t>> signalSizes2D = {{}, {5, 7}, {4, 10}, {16, 8}};

const auto testCase2D = ::testing::Combine(::testing::ValuesIn(input_shapes),
                                           ::testing::ValuesIn(input_type),
                                           ::testing::ValuesIn(axes2D),
                                           ::testing::ValuesIn(signalSizes2D),
                                           ::testing::ValuesIn(op_types),
                                           ::testing::Values(ov::test::utils::DEVICE_CPU),
                                           ::testing::ValuesIn(axes_in_type),
                                           ::testing::ValuesIn(signal_size_in_type));

/* 3D DFT */

const std::vector<std::vector<int64_t>> axes3D = {
    {0, 1, 2},
    {1, 2, 3},
    {0, 2, 3},
    {2, 3, 1},
    {-3, -1, -2},
};

const std::vector<std::vector<int64_t>> signalSizes3D = {{}, {4, 8, 16}, {7, 11, 32}};

const auto testCase3D =
    ::testing::Combine(::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_static)),
                       ::testing::ValuesIn(input_type),
                       ::testing::ValuesIn(axes3D),
                       ::testing::ValuesIn(signalSizes3D),
                       ::testing::ValuesIn(op_types),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(axes_in_type),
                       ::testing::ValuesIn(signal_size_in_type));

/* 4D DFT */

const std::vector<std::vector<int64_t>> axes4D = {{0, 1, 2, 3}, {-1, 2, 0, 1}};
const std::vector<std::vector<int64_t>> signalSizes4D = {{}, {5, 2, 5, 2}};

const auto testCase4D =
    ::testing::Combine(::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_static)),
                       ::testing::ValuesIn(input_type),
                       ::testing::ValuesIn(axes4D),
                       ::testing::ValuesIn(signalSizes4D),
                       ::testing::ValuesIn(op_types),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(axes_in_type),
                       ::testing::ValuesIn(signal_size_in_type));

/* DFT of a 1D signal */

// Only a rank 2 input calls DFT::fft() with parallelize = true
const std::vector<std::vector<ov::test::InputShape>> input_shapes_rank2 = {
    {{ov::PartialShape{-1, 2}, {{16, 2}, {64, 2}, {10, 2}}}},
};

const std::vector<std::vector<int64_t>> signalSizesRank2 = {{}, {32}};

const auto testCaseRank2 = ::testing::Combine(::testing::ValuesIn(input_shapes_rank2),
                                              ::testing::Values(ov::element::f32),
                                              ::testing::Values(std::vector<int64_t>{0}),
                                              ::testing::ValuesIn(signalSizesRank2),
                                              ::testing::ValuesIn(op_types),
                                              ::testing::Values(ov::test::utils::DEVICE_CPU),
                                              ::testing::ValuesIn(axes_in_type),
                                              ::testing::ValuesIn(signal_size_in_type));

// DFT::fft() splits a stage into separate blockIteration(block, 1, ...) calls only when
// half the signal, in complex samples, is at least dnnl::utils::get_cache_size(3, false)
// in bytes (per core L3 on ARM). 2^22 samples split wherever that is 4 MiB or less.
// Inverse only: at this length forward outputs are large enough for f32 rounding to
// exceed abs_threshold.
// Skipped on x86: the x86 JIT path still picks twiddles by numBlocks instead of the
// stage block count.
#if !defined(OPENVINO_ARCH_X86_64)
const std::vector<std::vector<ov::Shape>> input_shapes_rank2_large = {{{4194304, 2}}};

const auto testCaseRank2Large =
    ::testing::Combine(::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_rank2_large)),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(std::vector<int64_t>{0}),
                       ::testing::Values(std::vector<int64_t>{}),
                       ::testing::Values(ov::test::utils::DFTOpType::INVERSE),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                       ::testing::Values(ov::test::utils::InputLayerType::CONSTANT));
#endif

INSTANTIATE_TEST_SUITE_P(smoke_TestsDFT_rank2, DFTLayerTest, testCaseRank2, DFTLayerTest::getTestCaseName);
#if !defined(OPENVINO_ARCH_X86_64)
INSTANTIATE_TEST_SUITE_P(smoke_TestsDFT_rank2_large, DFTLayerTest, testCaseRank2Large, DFTLayerTest::getTestCaseName);
#endif
INSTANTIATE_TEST_SUITE_P(smoke_TestsDFT_1d, DFTLayerTest, testCase1D, DFTLayerTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_TestsDFT_2d, DFTLayerTest, testCase2D, DFTLayerTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_TestsDFT_3d, DFTLayerTest, testCase3D, DFTLayerTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_TestsDFT_4d, DFTLayerTest, testCase4D, DFTLayerTest::getTestCaseName);

// Exercise the rank-2 FFT path and twiddle-cache growth/reuse, with and without signal padding/truncation.
const std::vector<std::vector<ov::test::InputShape>> fft_input_shapes = {
    {{{-1, 2}, {{2, 2}, {4, 2}, {8, 2}, {32, 2}, {16, 2}, {64, 2}}}},
};
INSTANTIATE_TEST_SUITE_P(smoke_TestsDFT_FFTFallback,
                         DFTLayerTest,
                         ::testing::Combine(::testing::ValuesIn(fft_input_shapes),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(std::vector<int64_t>{0}),
                                            ::testing::Values(std::vector<int64_t>{},
                                                              std::vector<int64_t>{16},
                                                              std::vector<int64_t>{5}),
                                            ::testing::ValuesIn(op_types),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::ValuesIn(axes_in_type),
                                            ::testing::ValuesIn(signal_size_in_type)),
                         DFTLayerTest::getTestCaseName);
}  // namespace
