// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/transpose.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Transpose {
namespace {
ov::AnyMap additional_config;

const auto cpuParams_ndhwc = CPUSpecificParams {{ndhwc}, {}, {}, {}};
const auto cpuParams_ncdhw = CPUSpecificParams {{ncdhw}, {}, {}, {}};

const auto cpuParams_nChw16c = CPUSpecificParams {{nChw16c}, {}, {}, {}};
const auto cpuParams_nCdhw16c = CPUSpecificParams {{nCdhw16c}, {}, {}, {}};

const auto cpuParams_nChw8c = CPUSpecificParams {{nChw8c}, {}, {}, {}};
const auto cpuParams_nCdhw8c = CPUSpecificParams {{nCdhw8c}, {}, {}, {}};
const auto cpuParams_nspc = CPUSpecificParams {{acdb}, {}, {}, {}};

const std::vector<ov::element::Type> netPrecisions = {
        ov::element::i8,
        ov::element::bf16,
        ov::element::f32
};

const std::vector<CPUSpecificParams> CPUParams4D_blocked = {
        cpuParams_nChw16c,
        cpuParams_nChw8c,
};

INSTANTIATE_TEST_SUITE_P(smoke_staticShapes4DC16_TransposeBlocked, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(dynamicInputShapes4DC16()),
                                 ::testing::ValuesIn(inputOrder4D()),
                                 ::testing::ValuesIn(netPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::ValuesIn(CPUParams4D_blocked)),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_staticShapes4DC32_TransposeBlocked, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(dynamicInputShapes4DC32()),
                                 ::testing::ValuesIn(inputOrder4D()),
                                 ::testing::ValuesIn(netPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::ValuesIn(CPUParams4D_blocked)),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_dynamicShapes4D_Transpose, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(dynamicInputShapes4D()),
                                 ::testing::ValuesIn(inputOrder4D()),
                                 ::testing::Values(ov::element::bf16),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::ValuesIn({CPUSpecificParams{}, cpuParams_nspc})),
                         TransposeLayerCPUTest::getTestCaseName);

const std::vector<InputShape> staticInputShapes5DC16 = {InputShape{
    // dynamic
    {-1, 16, -1, -1, -1},
    // Static shapes
    {{2, 16, 5, 6, 5}, {3, 16, 6, 5, 6}, {2, 16, 5, 6, 5}}}
};

const std::vector<InputShape> staticInputShapes5DC32 = {InputShape{
    // dynamic
    {-1, 32, -1, -1, -1},
    // Static shapes
    {{4, 32, 5, 6, 5}, {5, 32, 6, 5, 6}, {4, 32, 5, 6, 5}}}
};

const std::vector<InputShape> dynamicInputShapes5D = {InputShape{
    // dynamic
    {ov::Dimension(1, 20), ov::Dimension(5, 150), ov::Dimension(5, 40), ov::Dimension(5, 40), ov::Dimension(5, 40)},
    // target
    {{1, 32, 5, 6, 5}, {2, 32, 6, 5, 6}, {4, 55, 5, 6, 5}, {3, 129, 6, 5, 6}, {1, 32, 5, 6, 5}}}
};

const std::vector<std::vector<size_t>> inputOrder5D = {
        std::vector<size_t>{0, 1, 2, 3, 4},
        std::vector<size_t>{0, 4, 2, 3, 1},
        std::vector<size_t>{0, 4, 2, 1, 3},
        std::vector<size_t>{0, 2, 3, 4, 1},
        std::vector<size_t>{0, 2, 4, 3, 1},
        std::vector<size_t>{0, 3, 2, 4, 1},
        std::vector<size_t>{0, 3, 1, 4, 2},
        std::vector<size_t>{1, 0, 2, 3, 4},
        std::vector<size_t>{},
};

const std::vector<std::vector<size_t>> inputOrderPerChannels5D = {
        std::vector<size_t>{0, 1, 2, 3, 4},
        std::vector<size_t>{0, 4, 2, 3, 1},
        std::vector<size_t>{0, 4, 2, 1, 3},
        std::vector<size_t>{0, 2, 4, 3, 1},
        std::vector<size_t>{0, 3, 2, 4, 1},
        std::vector<size_t>{0, 3, 1, 4, 2},
        std::vector<size_t>{1, 0, 2, 3, 4},
        std::vector<size_t>{},
};

const std::vector<CPUSpecificParams> CPUParams5D = {
        cpuParams_nCdhw16c,
        cpuParams_nCdhw8c,
        cpuParams_ncdhw,
};

INSTANTIATE_TEST_SUITE_P(smoke_staticShapes5DC16_Transpose, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(staticInputShapes5DC16),
                                 ::testing::ValuesIn(inputOrder5D),
                                 ::testing::ValuesIn(netPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::ValuesIn(CPUParams5D)),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_staticShapes5DC32_Transpose, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(staticInputShapes5DC32),
                                 ::testing::ValuesIn(inputOrder5D),
                                 ::testing::ValuesIn(netPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::ValuesIn(CPUParams5D)),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_dynamicShapes5D_Transpose, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(dynamicInputShapes5D),
                                 ::testing::ValuesIn(inputOrder5D),
                                 ::testing::Values(ov::element::bf16),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{})),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_staticShapes5DC16_PermutePerChannels, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(staticInputShapes5DC16),
                                 ::testing::ValuesIn(inputOrderPerChannels5D),
                                 ::testing::ValuesIn(netPrecisionsPerChannels()),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(cpuParams_ndhwc)),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_staticShapes5DC32_PermutePerChannels, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(staticInputShapes5DC32),
                                 ::testing::ValuesIn(inputOrderPerChannels5D),
                                 ::testing::ValuesIn(netPrecisionsPerChannels()),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(cpuParams_ndhwc)),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_dynamicShapes5D_PermutePerChannels, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(dynamicInputShapes5D),
                                 ::testing::ValuesIn(inputOrderPerChannels5D),
                                 ::testing::ValuesIn(netPrecisionsPerChannels()),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{})),
                         TransposeLayerCPUTest::getTestCaseName);

const std::vector<InputShape> staticInputShapes1D = {InputShape{
    // dynamic
    {-1},
    // Static shapes
    {{24}}}
};

const std::vector<std::vector<size_t>> inputOrder1D = {std::vector<size_t>{0}};

INSTANTIATE_TEST_SUITE_P(smoke_staticShapes1D_Transpose, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(staticInputShapes1D),
                                 ::testing::ValuesIn(inputOrder1D),
                                 ::testing::Values(ov::element::f32),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{})),
                         TransposeLayerCPUTest::getTestCaseName);

// On x64, transposes that move the innermost dimension may run as a oneDNN reorder (16x16 tiles). The shapes below
// fall back to the permute kernel (implementation type unknown); the dynamic ones take the reorder for some shapes.
const std::vector<ov::element::Type> innermostSwapPrecisions = {
        ov::element::f32,
        ov::element::bf16,
        ov::element::i8,
        ov::element::i32,
};

const std::vector<InputShape> innermostSwapShapes2D = {
    InputShape{{}, {{251, 72}}},
    InputShape{{}, {{4088, 128}}},
    InputShape{{}, {{4095, 128}}},
    InputShape{{}, {{4096, 85}}},
    InputShape{{-1, -1}, {{251, 72}, {1, 72}, {17, 1}, {64, 64}, {251, 72}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_Transpose2D_InnermostSwap, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(innermostSwapShapes2D),
                                 ::testing::Values(std::vector<size_t>{1, 0}),
                                 ::testing::ValuesIn(innermostSwapPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{})),
                         TransposeLayerCPUTest::getTestCaseName);

const std::vector<InputShape> innermostSwapShapes3D = {
    InputShape{{}, {{30, 4, 33}}},
    InputShape{{-1, -1, -1}, {{30, 4, 33}, {2, 1, 8}, {1, 5, 1}, {3, 8, 8}, {30, 4, 33}}},
};

const std::vector<std::vector<size_t>> innermostSwapOrders3D = {
        std::vector<size_t>{0, 2, 1},
        std::vector<size_t>{2, 1, 0},
        std::vector<size_t>{1, 0, 2},
};

INSTANTIATE_TEST_SUITE_P(smoke_Transpose3D_InnermostSwap, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(innermostSwapShapes3D),
                                 ::testing::ValuesIn(innermostSwapOrders3D),
                                 ::testing::ValuesIn(innermostSwapPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{})),
                         TransposeLayerCPUTest::getTestCaseName);

const std::vector<InputShape> innermostSwapShapes4D = {
    InputShape{{}, {{1, 72, 8, 32}}},
    InputShape{{}, {{4, 145, 6, 64}}},  // not tiled (145 is not a multiple of 16)
    InputShape{{}, {{30, 4, 33, 1}}},
    InputShape{{-1, -1, -1, -1}, {{1, 72, 8, 32}, {30, 4, 33, 1}, {2, 1, 1, 7}, {1, 72, 8, 32}}},
};

const std::vector<std::vector<size_t>> innermostSwapOrders4D = {
        std::vector<size_t>{0, 2, 3, 1},
        std::vector<size_t>{0, 2, 1, 3},
        std::vector<size_t>{3, 2, 1, 0},
        std::vector<size_t>{1, 0, 3, 2},
};

INSTANTIATE_TEST_SUITE_P(smoke_Transpose4D_InnermostSwap, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(innermostSwapShapes4D),
                                 ::testing::ValuesIn(innermostSwapOrders4D),
                                 ::testing::ValuesIn(innermostSwapPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{{nchw}, {}, {}, {}})),
                         TransposeLayerCPUTest::getTestCaseName);

// Innermost dimension kept ({0, 1, 3, 2, 4, 5}, window-partition-like), or moved but not tiled (7 and 24 are not
// multiples of 16).
INSTANTIATE_TEST_SUITE_P(smoke_Transpose6D_InnermostSwap, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::Values(InputShape{{}, {{1, 4, 7, 4, 7, 24}}}),
                                 ::testing::Values(std::vector<size_t>{0, 1, 4, 5, 3, 2},
                                                   std::vector<size_t>{0, 1, 3, 2, 4, 5}),
                                 ::testing::ValuesIn(innermostSwapPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{})),
                         TransposeLayerCPUTest::getTestCaseName);

// Shapes that oneDNN usually runs as a reorder in 16x16 tiles. Tiling depends on the ISA, thread count and oneDNN
// version, so the implementation type is not checked here.
INSTANTIATE_TEST_SUITE_P(smoke_Transpose2D_TiledReorder, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::Values(InputShape{{}, {{4096, 128}}}),
                                 ::testing::Values(std::vector<size_t>{1, 0}),
                                 ::testing::ValuesIn(innermostSwapPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{{}, {}, {}, CPUTestsBase::any_type})),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Transpose4D_TiledReorder, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::Values(InputShape{{}, {{1, 4096, 4, 32}}}),
                                 ::testing::Values(std::vector<size_t>{0, 2, 3, 1}),
                                 ::testing::ValuesIn(innermostSwapPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{{nchw}, {}, {}, CPUTestsBase::any_type})),
                         TransposeLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Transpose6D_TiledReorder, TransposeLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::Values(InputShape{{}, {{1, 3, 32, 2, 2, 64}}}),
                                 ::testing::Values(std::vector<size_t>{0, 1, 4, 5, 3, 2}),
                                 ::testing::ValuesIn(innermostSwapPrecisions),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU),
                                 ::testing::Values(additional_config),
                                 ::testing::Values(CPUSpecificParams{{}, {}, {}, CPUTestsBase::any_type})),
                         TransposeLayerCPUTest::getTestCaseName);
}  // namespace
}  // namespace Transpose
}  // namespace test
}  // namespace ov