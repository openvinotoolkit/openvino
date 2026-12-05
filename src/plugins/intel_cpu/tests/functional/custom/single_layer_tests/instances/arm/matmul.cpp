// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/matmul.hpp"
#include "internal_properties.hpp"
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

std::vector<fusingSpecificParams> fusingParamsSet2D_smoke {
    emptyFusingSpec,
    fusingBias,
    fusingRelu,
    fusingTanh
};

const auto testParams2D_smoke =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(IS2D_smoke()),
                                          ::testing::Values(ElementType::f32),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(utils::InputLayerType::CONSTANT),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(emptyAdditionalConfig())),
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet2D_smoke),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_2D, MatMulLayerCPUTest, testParams2D_smoke, MatMulLayerCPUTest::getTestCaseName);


std::vector<fusingSpecificParams> fusingParamsSet2D_smoke_f16 {
        emptyFusingSpec,
        fusingBias,
        fusingRelu
};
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
INSTANTIATE_TEST_SUITE_P(smoke_FC_2D_f16, MatMulLayerCPUTest, testParams2D_smoke_f16, MatMulLayerCPUTest::getTestCaseName);

std::vector<fusingSpecificParams> fusingParamsSet3D_smoke {
    emptyFusingSpec,
    fusingBias,
    fusingRelu,
    fusingTanh
};
const auto fullyConnectedParams3D_smoke = ::testing::Combine(::testing::ValuesIn(IS3D_smoke()),
                                                             ::testing::Values(ElementType::f32),
                                                             ::testing::Values(ElementType::dynamic),
                                                             ::testing::Values(ElementType::dynamic),
                                                             ::testing::Values(utils::InputLayerType::CONSTANT),
                                                             ::testing::Values(ov::test::utils::DEVICE_CPU),
                                                             ::testing::Values(emptyAdditionalConfig()));
std::vector<fusingSpecificParams> fusingParamsSet3D_smoke_f16 {
        emptyFusingSpec,
        fusingBias,
        fusingRelu
};
const auto fullyConnectedParams3D_smoke_f16 =
    ::testing::Combine(::testing::ValuesIn(IS3D_smoke()),
                       ::testing::Values(ElementType::f16),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(ElementType::dynamic),
                       ::testing::Values(utils::InputLayerType::CONSTANT),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::Values(ov::AnyMap({ov::hint::inference_precision(ov::element::f16)})));
const auto testParams3D_smoke = ::testing::Combine(fullyConnectedParams3D_smoke,
                                                   ::testing::Values(MatMulNodeType::FullyConnected),
                                                   ::testing::ValuesIn(fusingParamsSet3D_smoke),
                                                   ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
const auto testParams3D_smoke_f16 = ::testing::Combine(fullyConnectedParams3D_smoke_f16,
                                                   ::testing::Values(MatMulNodeType::FullyConnected),
                                                   ::testing::ValuesIn(fusingParamsSet3D_smoke_f16),
                                                   ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_3D, MatMulLayerCPUTest, testParams3D_smoke, MatMulLayerCPUTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(smoke_FC_3D_f16, MatMulLayerCPUTest, testParams3D_smoke_f16, MatMulLayerCPUTest::getTestCaseName);

const std::vector<ShapeRelatedParams> IS = {
        {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {false, false}},
        {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {true, false}},
        {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {false, true}},
        {static_shapes_to_test_representation({{1, 2, 32, 120}, {120, 5}}), {true, true}},
};

std::vector<fusingSpecificParams> fusingParamsSet4D_smoke {
        emptyFusingSpec,
        fusingRelu,
        fusingTanh
};

const auto testParams4D_smoke =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(IS),
                                          ::testing::Values(ElementType::f32),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(utils::InputLayerType::CONSTANT),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(emptyAdditionalConfig())),
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::ValuesIn(fusingParamsSet4D_smoke),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_4D, MatMulLayerCPUTest, testParams4D_smoke, MatMulLayerCPUTest::getTestCaseName);

std::vector<fusingSpecificParams> fusingParamsSet4D_smoke_f16 {
        emptyFusingSpec,
        fusingRelu
};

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
INSTANTIATE_TEST_SUITE_P(smoke_FC_4D_f16, MatMulLayerCPUTest, testParams4D_smoke_f16, MatMulLayerCPUTest::getTestCaseName);

// The ACL FullyConnected executor does not support 5D inputs. With f32 weights a fused activation must not select
// the KleidiAI executor, which clamps the matmul output before the activation.
const std::vector<ShapeRelatedParams> IS5D = {
        {static_shapes_to_test_representation({{1, 1, 1, 2, 4}, {4, 4}}), {false, false}},
};

const auto testParams5D_activation_smoke =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(IS5D),
                                          ::testing::Values(ElementType::f32),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(ElementType::dynamic),
                                          ::testing::Values(utils::InputLayerType::CONSTANT),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(ov::AnyMap(
                                              {ov::hint::inference_precision(ov::element::f32),
                                               ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)}))),
                       ::testing::Values(MatMulNodeType::FullyConnected),
                       ::testing::Values(fusingRelu),
                       ::testing::ValuesIn(filterCPUInfo(filterSpecificParamsFC())));
INSTANTIATE_TEST_SUITE_P(smoke_FC_5D_Activation, MatMulLayerCPUTest, testParams5D_activation_smoke,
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

/* ============= MatMul with folded batch dimensions ============= */
#if defined(OPENVINO_ARCH_ARM64)
// Rank > 4, or a partial batch broadcast (grouped-query attention: the query heads of a group share one key/value
// head), which oneDNN's ACL matmul rejects as is. The plugin folds the batch dimensions so ACL takes them.
const CPUSpecificParams batchFoldAcl{{}, {}, {"gemm_acl"}, "gemm_acl"};
const CPUSpecificParams batchFoldAny{{}, {}, {}, CPUTestsBase::any_type};
// Snippets would take the fused eltwise ops on static shapes before the CPU graph fuses them into the MatMul.
const ov::AnyMap batchFoldF32{ov::hint::inference_precision(ov::element::f32),
                              ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)};
const ov::AnyMap batchFoldF16{ov::hint::inference_precision(ov::element::f16),
                              ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)};

// Shapes as [..., M, K] x [..., K, N]; a transposed input is transposed by the test.
const std::vector<ShapeRelatedParams> IS_BatchFold = {
    // grouped-query attention P x V and Q x K^T: [B, Hk, G, M, K] x [B, Hk, 1, K, N]
    {static_shapes_to_test_representation({{1, 2, 4, 24, 32}, {1, 2, 1, 32, 40}}), {false, false}},
    {static_shapes_to_test_representation({{1, 2, 4, 24, 32}, {1, 2, 1, 32, 40}}), {false, true}},
    {static_shapes_to_test_representation({{2, 4, 24, 32}, {2, 1, 32, 40}}), {false, false}},
    {static_shapes_to_test_representation({{1, 1, 2, 4, 24, 32}, {1, 1, 2, 1, 32, 40}}), {false, false}},
    // decode: one query row per head; the f32 query-key products, and the larger f16 ones, run with a column-major
    // copy of the query (the copy itself is checked by the DnnlMatMulPrimitive unit test)
    {static_shapes_to_test_representation({{1, 2, 4, 1, 32}, {1, 2, 1, 32, 40}}), {false, false}},
    {static_shapes_to_test_representation({{1, 2, 4, 1, 32}, {1, 2, 1, 32, 40}}), {false, true}},
    {static_shapes_to_test_representation({{1, 2, 4, 1, 128}, {1, 2, 1, 128, 512}}), {false, true}},
    // the same with a src that broadcasts over the weights batch
    {static_shapes_to_test_representation({{1, 4, 1, 128}, {3, 1, 128, 512}}), {false, true}},
    // rank 5 without broadcast, and src [1, G] x weights [B, 1]
    {static_shapes_to_test_representation({{2, 3, 4, 24, 32}, {2, 3, 4, 32, 40}}), {false, false}},
    {static_shapes_to_test_representation({{1, 4, 24, 32}, {3, 1, 32, 40}}), {false, false}},
    // weights that broadcast over the whole batch of a transposed src: the batch dims merge into one
    {static_shapes_to_test_representation({{2, 3, 4, 24, 32}, {1, 1, 1, 32, 40}}), {true, false}},
};

// f16 also folds a query-key product too small for the column-major copy, as it has no other implementation.
const std::vector<ShapeRelatedParams> IS_BatchFold_f16_only = {
    {static_shapes_to_test_representation({{1, 2, 4, 1, 3}, {1, 2, 1, 3, 3}}), {false, true}},
};

// In f16, the CPU graph keeps the per-tensor Multiply as a separate Eltwise node next to these MatMuls, also on
// rank-4 shapes that need no fold, so the f16 suite checks Relu only.
const std::vector<fusingSpecificParams> fusingParamsBatchFold{emptyFusingSpec, fusingRelu, fusingMultiplyPerTensor};
const std::vector<fusingSpecificParams> fusingParamsBatchFold_f16{emptyFusingSpec, fusingRelu};

const auto batchFoldParams =
    [](const std::vector<ShapeRelatedParams>& shapes, utils::InputLayerType secondInput, const ov::AnyMap& config) {
        return ::testing::Combine(::testing::ValuesIn(shapes),
                                  ::testing::Values(ElementType::f32),
                                  ::testing::Values(ElementType::dynamic),
                                  ::testing::Values(ElementType::dynamic),
                                  ::testing::Values(secondInput),
                                  ::testing::Values(ov::test::utils::DEVICE_CPU),
                                  ::testing::Values(config));
    };

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold, utils::InputLayerType::PARAMETER, batchFoldF32),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::ValuesIn(fusingParamsBatchFold),
                       ::testing::Values(batchFoldAcl)),
    MatMulLayerCPUTest::getTestCaseName);

const std::vector<ShapeRelatedParams> IS_BatchFold_all_f16 = [] {
    auto shapes = IS_BatchFold;
    shapes.insert(shapes.end(), IS_BatchFold_f16_only.begin(), IS_BatchFold_f16_only.end());
    return shapes;
}();

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold_f16,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold_all_f16, utils::InputLayerType::PARAMETER, batchFoldF16),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::ValuesIn(fusingParamsBatchFold_f16),
                       ::testing::Values(batchFoldAcl)),
    MatMulLayerCPUTest::getTestCaseName);

// Batched constant weights stay a MatMul node on ARM.
const std::vector<ShapeRelatedParams> IS_BatchFold_ConstWeights = {
    {static_shapes_to_test_representation({{1, 2, 4, 24, 32}, {1, 2, 1, 32, 40}}), {false, false}},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold_ConstWeights,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold_ConstWeights, utils::InputLayerType::CONSTANT, batchFoldF32),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(batchFoldAcl)),
    MatMulLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold_ConstWeights_f16,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold_ConstWeights, utils::InputLayerType::CONSTANT, batchFoldF16),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(batchFoldAcl)),
    MatMulLayerCPUTest::getTestCaseName);

// Already taken by ACL as they are: unchanged.
const std::vector<ShapeRelatedParams> IS_BatchFold_NoChurn = {
    {static_shapes_to_test_representation({{2, 4, 24, 32}, {2, 4, 32, 40}}), {false, false}},
    {static_shapes_to_test_representation({{8, 24, 32}, {8, 32, 40}}), {false, true}},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold_NoChurn,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold_NoChurn, utils::InputLayerType::PARAMETER, batchFoldF32),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(batchFoldAcl)),
    MatMulLayerCPUTest::getTestCaseName);

// Not folded, still correct (f32 has the reference GEMM): a transposed src with a partial broadcast, a weights
// broadcast on a leading batch dimension, and an f32 query-key product with a few rows that is too small for the
// column-major copy, kept on its current path.
const std::vector<ShapeRelatedParams> IS_BatchFold_Negative = {
    {static_shapes_to_test_representation({{2, 4, 24, 32}, {2, 1, 32, 40}}), {true, false}},
    {static_shapes_to_test_representation({{2, 4, 24, 32}, {1, 4, 32, 40}}), {false, false}},
    {static_shapes_to_test_representation({{1, 2, 4, 1, 3}, {1, 2, 1, 3, 3}}), {false, true}},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold_Negative,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold_Negative, utils::InputLayerType::PARAMETER, batchFoldF32),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(batchFoldAny)),
    MatMulLayerCPUTest::getTestCaseName);

// Dynamic sequence lengths with a static group broadcast. In f16 nothing but ACL can run them, so a pass proves
// the runtime shapes were folded; f32 checks the results only.
const std::vector<ShapeRelatedParams> IS_BatchFold_Dynamic = {
    {{{{1, 2, 4, -1, 32}, {{1, 2, 4, 24, 32}, {1, 2, 4, 7, 32}, {1, 2, 4, 24, 32}}},
      {{1, 2, 1, 32, -1}, {{1, 2, 1, 32, 40}, {1, 2, 1, 32, 9}, {1, 2, 1, 32, 40}}}},
     {false, false}},
    {{{{2, 4, -1, 32}, {{2, 4, 24, 32}, {2, 4, 1, 32}}}, {{2, 1, 32, -1}, {{2, 1, 32, 40}, {2, 1, 32, 64}}}},
     {false, true}},
    // src's first batch dim ({1, 2} vs {4, 8}) can only broadcast, as no size is common to both ranges: the dummy
    // shapes keep it 1, so the weights-only dims merge into the batch and src's group of 4 folds into M, as at runtime
    {{{{{1, 2}, 1, 4, 24, 32}, {{1, 1, 4, 24, 32}, {1, 1, 4, 24, 32}}},
      {{{4, 8}, {3, 5}, 1, 32, 40}, {{4, 3, 1, 32, 40}, {8, 5, 1, 32, 40}}}},
     {false, false}},
    // src's dynamic first batch dim ({1, 2}) cannot reach the static 4 of the weights: the dummy shapes keep it 1
    {{{{{1, 2}, 1, 4, 24, 32}, {{1, 1, 4, 24, 32}, {1, 1, 4, 24, 32}}}, {{4, 3, 1, 32, 40}, {{4, 3, 1, 32, 40}}}},
     {false, false}},
    // the weights' dynamic first batch dim ({1, 2}) cannot reach the static 3 of a transposed src: the dummy shapes
    // keep it 1, so the whole batch merges, as at runtime
    {{{{3, 1, 4, 24, 32}, {{3, 1, 4, 24, 32}}}, {{{1, 2}, 1, 1, 32, 40}, {{1, 1, 1, 32, 40}}}}, {true, false}},
    // the mirror of the {1, 2} vs {4, 8} case, with a transposed src: the weights' first batch dim ({1, 2}) can only
    // broadcast over src's ({3, 5}), so the whole batch merges
    {{{{{3, 5}, 1, 4, 24, 32}, {{3, 1, 4, 24, 32}}}, {{{1, 2}, 1, 1, 32, 40}, {{1, 1, 1, 32, 40}}}}, {true, false}},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold_Dynamic_f16,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold_Dynamic, utils::InputLayerType::PARAMETER, batchFoldF16),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(batchFoldAcl)),
    MatMulLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_MM_BatchFold_Dynamic,
    MatMulLayerCPUTest,
    ::testing::Combine(batchFoldParams(IS_BatchFold_Dynamic, utils::InputLayerType::PARAMETER, batchFoldF32),
                       ::testing::Values(MatMulNodeType::MatMul),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(batchFoldAny)),
    MatMulLayerCPUTest::getTestCaseName);
#endif  // OPENVINO_ARCH_ARM64

}  // namespace matmul
}  // namespace MatMul
}  // namespace test
}  // namespace ov