// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/matmul.hpp"

#include "internal_properties.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace MatMul {
/* ============= MatMul ============= */
namespace matmul {

static const std::vector<CPUSpecificParams>& filterSpecificParamsFC() {
    static const std::vector<CPUSpecificParams> specificParams = {CPUSpecificParams{{}, {}, {"acl"}, "acl"}};
    return specificParams;
}

static const std::vector<CPUSpecificParams>& filterSpecificParamsFC_FP32_NoPostOps() {
#if defined(OV_CPU_WITH_KLEIDIAI)
    static const std::vector<CPUSpecificParams> specificParams = {
        ov::with_cpu_arm_sme2() ? CPUSpecificParams{{}, {}, {"kleidiai"}, "kleidiai"}
                                : CPUSpecificParams{{}, {}, {"acl"}, "acl"}};
#else
    static const std::vector<CPUSpecificParams> specificParams = {CPUSpecificParams{{}, {}, {"acl"}, "acl"}};
#endif
    return specificParams;
}

std::vector<fusingSpecificParams> fusingParamsSet2D_smoke_no_postops{emptyFusingSpec, fusingBias};
std::vector<fusingSpecificParams> fusingParamsSet2D_smoke_postops{fusingRelu, fusingTanh};

const auto testParams2D_smoke =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(IS2D_smoke()),
                                          ::testing::Values(ElementType::f32),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(utils::InputLayerType::CONSTANT),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(emptyAdditionalConfig())),
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet2D_smoke_no_postops),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC_FP32_NoPostOps())));
const auto testParams2D_smoke_postops =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(IS2D_smoke()),
                                          ::testing::Values(ElementType::f32),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(utils::InputLayerType::CONSTANT),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(emptyAdditionalConfig())),
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet2D_smoke_postops),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_2D, MatMulLayerCPUTest, testParams2D_smoke, MatMulLayerCPUTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_FC_2D_PostOps,
                         MatMulLayerCPUTest,
                         testParams2D_smoke_postops,
                         MatMulLayerCPUTest::getTestCaseName);

std::vector<fusingSpecificParams> fusingParamsSet2D_smoke_f16{emptyFusingSpec, fusingBias, fusingRelu};
const auto testParams2D_smoke_f16 = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(IS2D_smoke()),
                       ::testing::Values(ElementType::f16),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::CONSTANT),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(ov::AnyMap({ov::hint::inference_precision(ov::element::f16)}))),
    ::testing::Values(MatMulNodeType::FullyConnected),
    ::testing::ValuesIn(fusingParamsSet2D_smoke_f16),
    ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_2D_f16,
                         MatMulLayerCPUTest,
                         testParams2D_smoke_f16,
                         MatMulLayerCPUTest::getTestCaseName);

static std::pair<std::vector<ShapeRelatedParams>, std::vector<ShapeRelatedParams>> splitIS3DSmokeByWeightRank() {
    std::vector<ShapeRelatedParams> rank2Weights;
    std::vector<ShapeRelatedParams> rank3Weights;
    for (const auto& shapeParam : IS3D_smoke()) {
        const auto& weightShapes = shapeParam.inputShapes.at(1).second;
        if (!weightShapes.empty() && weightShapes.front().size() == 2) {
            rank2Weights.push_back(shapeParam);
        } else {
            rank3Weights.push_back(shapeParam);
        }
    }
    return {rank2Weights, rank3Weights};
}

std::vector<fusingSpecificParams> fusingParamsSet3D_smoke_no_postops{emptyFusingSpec, fusingBias};
std::vector<fusingSpecificParams> fusingParamsSet3D_smoke_postops{fusingRelu, fusingTanh};
const auto fullyConnectedParams3D_smoke = ::testing::Combine(::testing::ValuesIn(IS3D_smoke()),
                                                             ::testing::Values(ElementType::f32),
                                                             ::testing::Values(ElementType::dynamic),
                                                             ::testing::Values(ElementType::dynamic),
                                                             ::testing::Values(utils::InputLayerType::CONSTANT),
                                                             ::testing::Values(ov::test::utils::DEVICE_CPU),
                                                             ::testing::Values(emptyAdditionalConfig()));
const auto fullyConnectedParams3D_smoke_rank2_wei =
    ::testing::Combine(::testing::ValuesIn(splitIS3DSmokeByWeightRank().first),
                       ::testing::Values(ElementType::f32),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::CONSTANT),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(emptyAdditionalConfig()));
const auto fullyConnectedParams3D_smoke_rank3_wei =
    ::testing::Combine(::testing::ValuesIn(splitIS3DSmokeByWeightRank().second),
                       ::testing::Values(ElementType::f32),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::CONSTANT),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(emptyAdditionalConfig()));
std::vector<fusingSpecificParams> fusingParamsSet3D_smoke_f16{emptyFusingSpec, fusingBias, fusingRelu};
const auto fullyConnectedParams3D_smoke_f16 =
    ::testing::Combine(::testing::ValuesIn(IS3D_smoke()),
                       ::testing::Values(ElementType::f16),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::CONSTANT),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(ov::AnyMap({ov::hint::inference_precision(ov::element::f16)})));
const auto testParams3D_smoke =
    ::testing::Combine(fullyConnectedParams3D_smoke_rank2_wei,
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet3D_smoke_no_postops),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC_FP32_NoPostOps())));
const auto testParams3D_smoke_rank3_wei =
    ::testing::Combine(fullyConnectedParams3D_smoke_rank3_wei,
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet3D_smoke_no_postops),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
const auto testParams3D_smoke_postops =
    ::testing::Combine(fullyConnectedParams3D_smoke,
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet3D_smoke_postops),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
const auto testParams3D_smoke_f16 = ::testing::Combine(fullyConnectedParams3D_smoke_f16,
                                                       ::testing::Values(MatMulNodeType::FullyConnected),
                                                       ::testing::ValuesIn(fusingParamsSet3D_smoke_f16),
                                                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_3D, MatMulLayerCPUTest, testParams3D_smoke, MatMulLayerCPUTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_FC_3D_Rank3Wei,
                         MatMulLayerCPUTest,
                         testParams3D_smoke_rank3_wei,
                         MatMulLayerCPUTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_FC_3D_PostOps,
                         MatMulLayerCPUTest,
                         testParams3D_smoke_postops,
                         MatMulLayerCPUTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_FC_3D_f16,
                         MatMulLayerCPUTest,
                         testParams3D_smoke_f16,
                         MatMulLayerCPUTest::getTestCaseName);

const std::vector<ShapeRelatedParams> IS = {
    {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {false, false}},
    {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {true, false}},
    {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {false, true}},
    {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {true, true}},
};

std::vector<fusingSpecificParams> fusingParamsSet4D_smoke_postops{fusingRelu, fusingTanh};

const auto testParams4D_smoke =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(IS),
                                          ::testing::Values(ElementType::f32),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(utils::InputLayerType::CONSTANT),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(emptyAdditionalConfig())),
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC_FP32_NoPostOps())));
const auto testParams4D_smoke_postops =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(IS),
                                          ::testing::Values(ElementType::f32),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(utils::InputLayerType::CONSTANT),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(emptyAdditionalConfig())),
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet4D_smoke_postops),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_4D, MatMulLayerCPUTest, testParams4D_smoke, MatMulLayerCPUTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_FC_4D_PostOps,
                         MatMulLayerCPUTest,
                         testParams4D_smoke_postops,
                         MatMulLayerCPUTest::getTestCaseName);

std::vector<fusingSpecificParams> fusingParamsSet4D_smoke_f16{emptyFusingSpec, fusingRelu};

const auto testParams4D_smoke_f16 = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(IS),
                       ::testing::Values(ElementType::f16),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::CONSTANT),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(ov::AnyMap({ov::hint::inference_precision(ov::element::f16)}))),
    ::testing::Values(MatMulNodeType::FullyConnected),
    ::testing::ValuesIn(fusingParamsSet4D_smoke_f16),
    ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_4D_f16,
                         MatMulLayerCPUTest,
                         testParams4D_smoke_f16,
                         MatMulLayerCPUTest::getTestCaseName);

const std::vector<ShapeRelatedParams> sme2FCShapes = {
    {static_shapes_to_test_representation({{1, 64}, {64, 17}}), {false, false}},
    {static_shapes_to_test_representation({{1, 64}, {64, 17}}), {false, true}},
    {static_shapes_to_test_representation({{32, 64}, {64, 17}}), {false, false}},
    {static_shapes_to_test_representation({{32, 64}, {64, 17}}), {false, true}},
    {static_shapes_to_test_representation({{37, 64}, {64, 17}}), {false, false}},
    {static_shapes_to_test_representation({{37, 64}, {64, 17}}), {false, true}},
};

static const std::vector<CPUSpecificParams>& sme2FCSpecificParams() {
#if defined(OV_CPU_WITH_KLEIDIAI)
    static const std::vector<CPUSpecificParams> specificParams =
        ov::with_cpu_arm_sme2() ? std::vector<CPUSpecificParams>{CPUSpecificParams{{}, {}, {"kleidiai"}, "kleidiai"}}
                                : std::vector<CPUSpecificParams>{};
#else
    static const std::vector<CPUSpecificParams> specificParams{};
#endif
    return specificParams;
}

const auto sme2FCParams = ::testing::Combine(::testing::Combine(::testing::ValuesIn(sme2FCShapes),
                                                                ::testing::Values(ElementType::f32),
                                                                ::testing::Values(ElementType::dynamic),
                                                                ::testing::Values(ElementType::dynamic),
                                                                ::testing::Values(utils::InputLayerType::CONSTANT),
                                                                ::testing::Values(ov::test::utils::DEVICE_CPU),
                                                                ::testing::Values(emptyAdditionalConfig())),
                                             ::testing::Values(MatMulNodeType::FullyConnected),
                                             ::testing::Values(emptyFusingSpec, fusingBias),
                                             ::testing::ValuesIn(sme2FCSpecificParams()));

INSTANTIATE_TEST_SUITE_P(smoke_SME2_F32_FullyConnected,
                         MatMulLayerCPUTest,
                         sme2FCParams,
                         MatMulLayerCPUTest::getTestCaseName);

// The ACL FullyConnected executor does not support 5D inputs. With f32 weights a fused activation must not select
// the KleidiAI executor, which clamps the matmul output before the activation.
const std::vector<ShapeRelatedParams> IS5D = {
    {static_shapes_to_test_representation({{1, 1, 1, 2, 4}, {4, 4}}), {false, false}},
};

const auto testParams5D_activation_smoke = ::testing::Combine(
    ::testing::Combine(
        ::testing::ValuesIn(IS5D),
        ::testing::Values(ElementType::f32),
        ::testing::Values(ElementType::dynamic),
        ::testing::Values(ElementType::dynamic),
        ::testing::Values(utils::InputLayerType::CONSTANT),
        ::testing::Values(ov::test::utils::DEVICE_CPU),
        ::testing::Values(ov::AnyMap({ov::hint::inference_precision(ov::element::f32),
                                      ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)}))),
    ::testing::Values(MatMulNodeType::FullyConnected),
    ::testing::Values(fusingRelu),
    ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_5D_Activation,
                         MatMulLayerCPUTest,
                         testParams5D_activation_smoke,
                         MatMulLayerCPUTest::getTestCaseName);

const std::vector<ShapeRelatedParams> IS6D_f16_fallback = {
    {static_shapes_to_test_representation({{1, 1, 8, 4, 2, 2}, {1, 2, 8, 4, 2, 1}}), {false, false}},
};

const auto testParams6D_MM_f16_fallback = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(IS6D_f16_fallback),
                       ::testing::Values(ElementType::f32),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::PARAMETER),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(ov::AnyMap({ov::hint::inference_precision(ov::element::f16),
                                                     ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)}))),
    ::testing::Values(MatMulNodeType::MatMul),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(CPUSpecificParams{{}, {}, {}, "ref_any"}));
INSTANTIATE_TEST_SUITE_P(smoke_MM_6D_f16_Fallback,
                         MatMulLayerCPUTest,
                         testParams6D_MM_f16_fallback,
                         MatMulLayerCPUTest::getTestCaseName);

const std::vector<ShapeRelatedParams> IS4D_f16_acl = {
    {static_shapes_to_test_representation({{1, 2, 8, 4}, {1, 2, 4, 2}}), {false, false}},
};

const auto testParams4D_MM_f16_acl = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(IS4D_f16_acl),
                       ::testing::Values(ElementType::f32),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::PARAMETER),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(ov::AnyMap({ov::hint::inference_precision(ov::element::f16),
                                                     ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)}))),
    ::testing::Values(MatMulNodeType::MatMul),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(CPUSpecificParams{{}, {}, {}, "gemm_acl"}));
INSTANTIATE_TEST_SUITE_P(smoke_MM_4D_f16_ACL,
                         MatMulLayerCPUTest,
                         testParams4D_MM_f16_acl,
                         MatMulLayerCPUTest::getTestCaseName);

}  // namespace matmul
}  // namespace MatMul
}  // namespace test
}  // namespace ov
