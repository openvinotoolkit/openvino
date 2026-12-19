// Copyright (C) 2018-2026 Intel Corporation
// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/subgraph_tests/src/classes/matmul_weights_decompression.hpp"

#include <algorithm>
#include <sstream>
#include <string>

#include "common_test_utils/node_builders/activation.hpp"
#include "internal_properties.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/util/env_util.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

namespace {
using namespace ov::test::utils;

const std::vector<ov::AnyMap> dyn_quant_configs_kleidiai = {
    {ov::hint::dynamic_quantization_group_size(UINT64_MAX), ov::hint::inference_precision(ov::element::f32)},
#if !defined(_MSC_VER)
    // MSVC builds only the KleidiAI assembly kernels, which do not include the f16 ones
    {ov::hint::dynamic_quantization_group_size(UINT64_MAX), ov::hint::inference_precision(ov::element::f16)},
#endif
};
// The KleidiAI executor fuses an activation only into an f32 output
const ov::AnyMap enable_dyn_quant_config_kleidiai = {ov::hint::dynamic_quantization_group_size(UINT64_MAX),
                                                     ov::hint::inference_precision(ov::element::f32)};
const std::vector<ov::test::ElementType> decompression_precisions = {ov::element::f32};
// Fused activations are covered by the Kleidiai_Activations suites below
const std::vector<fusingSpecificParams> fusing_params{emptyFusingSpec};

const std::vector<ov::test::ElementType> weights_precisions_kleidiai = {ov::element::i8, ov::element::i4};
const std::vector<MatMulDecompressionShapeParams> input_shapes_kleidiai = {
    {{{-1, -1, -1}, {{1, 4, 16}, {10, 16, 16}}}, {16, 32}},
    {{{}, {{1, 4, 16}}}, {1, 16, 32}},
    {{{}, {{5, 40, 96}}}, {1, 96, 240}},
    {{{}, {{1, 4, 48}}}, {48, 256}},
    {{{-1, -1, -1}, {{10, 40, 110}, {11, 40, 110}}}, {1, 110, 256}},
};
const std::vector<bool> transpose_weights_kleidiai = {true, false};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_Kleidiai,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_kleidiai),
                                            ::testing::ValuesIn(weights_precisions_kleidiai),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::ValuesIn(transpose_weights_kleidiai),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(dyn_quant_configs_kleidiai),
                                            ::testing::ValuesIn(fusing_params),
                                            ::testing::Values(true)),
                         MatmulWeightsDecompression::getTestCaseName);

// The KleidiAI executor runs a single supported activation after a compressed FullyConnected.
// The fused ops of the fusing params must be inside the FullyConnected and the other post-ops must stay outside it.
// The FullyConnected must keep its compressed weights.
class MatmulWeightsDecompressionPostOps : public MatmulWeightsDecompression {
protected:
    void check_post_ops() {
        const auto& test_param = GetParam();
        const ov::element::Type compressed_weights_precision = std::get<1>(test_param);
        const auto& [post_op_mgr, fused_ops] = std::get<9>(test_param);

        std::shared_ptr<ov::Node> fc;
        for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
            if (node->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>() == "FullyConnected") {
                ASSERT_EQ(fc, nullptr) << "Expected a single FullyConnected";
                fc = node;
            }
        }
        ASSERT_NE(fc, nullptr) << "FullyConnected was not found";
        EXPECT_EQ(fc->get_input_element_type(1), compressed_weights_precision);

        const auto fc_names = fc->get_rt_info().at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>();
        std::istringstream post_ops(post_op_mgr->getFusedOpsNames());
        for (std::string post_op; std::getline(post_ops, post_op, '.');) {
            const bool expect_fused = std::find(fused_ops.begin(), fused_ops.end(), post_op) != fused_ops.end();
            EXPECT_EQ(fc_names.find(post_op) != std::string::npos, expect_fused)
                << post_op << (expect_fused ? " is not fused into " : " is fused into ") << fc_names;
        }
    }
};

TEST_P(MatmulWeightsDecompressionPostOps, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_post_ops();
}

// A static activation can run in a separate Snippets subgraph instead of the FullyConnected,
// so the check that the activation is fused needs dynamic shapes.
const std::vector<MatMulDecompressionShapeParams> input_shapes_kleidiai_activations = {
    {{{-1, -1, -1}, {{1, 4, 16}, {10, 16, 16}}}, {16, 32}},
    {{{-1, -1, -1}, {{1, 4, 48}, {2, 3, 48}}}, {48, 256}},
};
const std::vector<fusingSpecificParams> fusing_params_kleidiai_activations{fusingRelu,
                                                                           fusingSigmoid,
                                                                           fusingTanh,
                                                                           fusingElu,
                                                                           fusingClamp,
                                                                           fusingSoftPlus,
                                                                           fusingSqrt};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_Kleidiai_Activations,
    MatmulWeightsDecompressionPostOps,
    ::testing::Combine(::testing::ValuesIn(input_shapes_kleidiai_activations),
                       ::testing::ValuesIn(weights_precisions_kleidiai),
                       ::testing::ValuesIn(decompression_precisions),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(true),
                       ::testing::Values(DecompressionType::full),
                       ::testing::Values(DecompressionType::empty),
                       ::testing::Values(false),
                       ::testing::Values(enable_dyn_quant_config_kleidiai),
                       ::testing::ValuesIn(fusing_params_kleidiai_activations),
                       ::testing::Values(true)),
    MatmulWeightsDecompression::getTestCaseName);

const auto unfusedAbs = fusingSpecificParams{std::get<0>(fusingAbs), {}};
const auto fusedReluUnfusedSigmoid =
    fusingSpecificParams{std::make_shared<postNodesMgr>(std::vector<postNodeBuilder>{
                             {[](postNodeConfig& cfg) {
                                  return utils::make_activation(cfg.input, cfg.type, utils::Relu);
                              },
                              "Relu"},
                             {[](postNodeConfig& cfg) {
                                  return utils::make_activation(cfg.input, cfg.type, utils::Sigmoid);
                              },
                              "Sigmoid"}}),
                         {"Relu"}};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_Kleidiai_UnfusedPostOps,
    MatmulWeightsDecompressionPostOps,
    ::testing::Combine(::testing::ValuesIn(input_shapes_kleidiai_activations),
                       ::testing::ValuesIn(weights_precisions_kleidiai),
                       ::testing::ValuesIn(decompression_precisions),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(true),
                       ::testing::Values(DecompressionType::full),
                       ::testing::Values(DecompressionType::empty),
                       ::testing::Values(false),
                       ::testing::Values(enable_dyn_quant_config_kleidiai),
                       ::testing::Values(unfusedAbs, fusedReluUnfusedSigmoid),
                       ::testing::Values(true)),
    MatmulWeightsDecompression::getTestCaseName);

// MatMul -> Convert(i32) -> Relu. Without Snippets, ARM folds the Convert into the Relu, so the Relu has an i32
// output, which the KleidiAI executor cannot write. The output is an integer, so the dynamic quantization error
// can change it by one.
class MatmulWeightsDecompressionIntegerPostOps : public MatmulWeightsDecompressionPostOps {
protected:
    void SetUp() override {
        MatmulWeightsDecompressionPostOps::SetUp();
        abs_threshold = 1.5;
    }
};

TEST_P(MatmulWeightsDecompressionIntegerPostOps, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_post_ops();
}

const auto unfusedConvertI32Relu =
    fusingSpecificParams{std::make_shared<postNodesMgr>(std::vector<postNodeBuilder>{
                             {[](postNodeConfig& cfg) {
                                  auto convert = std::make_shared<ov::op::v0::Convert>(cfg.input, ov::element::i32);
                                  convert->set_friendly_name("ConvertI32");
                                  return convert;
                              },
                              "ConvertI32"},
                             {[](postNodeConfig& cfg) {
                                  return utils::make_activation(cfg.input, cfg.type, utils::Relu);
                              },
                              "Relu"}}),
                         {}};

const ov::AnyMap dyn_quant_f32_no_snippets_config_kleidiai = {
    ov::hint::dynamic_quantization_group_size(UINT64_MAX),
    ov::hint::inference_precision(ov::element::f32),
    ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE)};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_Kleidiai_IntegerPostOps,
    MatmulWeightsDecompressionIntegerPostOps,
    ::testing::Combine(::testing::ValuesIn(input_shapes_kleidiai_activations),
                       ::testing::ValuesIn(weights_precisions_kleidiai),
                       ::testing::ValuesIn(decompression_precisions),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(true),
                       ::testing::Values(DecompressionType::full),
                       ::testing::Values(DecompressionType::empty),
                       ::testing::Values(false),
                       ::testing::Values(dyn_quant_f32_no_snippets_config_kleidiai),
                       ::testing::Values(unfusedConvertI32Relu),
                       ::testing::Values(true)),
    MatmulWeightsDecompression::getTestCaseName);

const std::vector<MatMulDecompressionShapeParams> group_input_shape_params_kleidiai = {
    // dynamic batch dim, multiple concrete shapes exercised, IC/group_size=64/64 -> numGroups=1 (per-channel kernel)
    {
        {{-1, -1, -1}, {{10, 40, 64}, {11, 40, 64}}},  // data_shape
        {64, 128},                                     // weights_shape
        64                                             // group size
    },
    // dynamic batch dim, multiple concrete shapes exercised, IC/group_size=64/32 -> numGroups=2 (group-wise kernel)
    {
        {{-1, -1, -1}, {{10, 40, 64}, {11, 40, 64}}},  // data_shape
        {64, 128},                                     // weights_shape
        32                                             // group size
    },
    // group_size == IC=16 -> numGroups=1, runs the per-channel kernel
    {
        {{-1, -1, -1}, {{1, 4, 16}, {10, 16, 16}}},  // data_shape
        {16, 32},                                    // weights_shape
        16                                           // group size
    },
    // small/fast smoke case, numGroups=2
    {{{}, {{1, 1, 64}}}, {64, 16}, 32},
    // more than 2 groups
    {
        {{}, {{1, 4, 128}}},
        {128, 64},
        32  // numGroups=4
    },
    // degenerate: group_size == IC -> numGroups=1, falls back to the non-group kernel path
    {{{}, {{1, 4, 32}}}, {32, 40}, 32}};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeightsGrp_Kleidiai,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(group_input_shape_params_kleidiai),
                                            ::testing::Values(ov::element::i4),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::ValuesIn(transpose_weights_kleidiai),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(dyn_quant_configs_kleidiai),
                                            ::testing::ValuesIn(fusing_params),
                                            ::testing::Values(true)),
                         MatmulWeightsDecompression::getTestCaseName);

// KleidiAI has no group-wise kernel for groups that are not a multiple of 32, so these weights are decompressed.
const std::vector<MatMulDecompressionShapeParams> group_input_shape_params_kleidiai_fallback = {
    {{{-1, -1, -1}, {{1, 4, 32}, {10, 16, 32}}}, {32, 32}, 16},  // IC/group_size=32/16 -> numGroups=2
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeightsGrp_Kleidiai_fallback,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(group_input_shape_params_kleidiai_fallback),
                                            ::testing::Values(ov::element::i4),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::ValuesIn(transpose_weights_kleidiai),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(dyn_quant_configs_kleidiai),
                                            ::testing::ValuesIn(fusing_params),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::getTestCaseName);

const std::vector<MatMulDecompressionShapeParams> input_shapes_with_groups = {
    {{{}, {{1, 7, 256}}}, {256, 128}, 32lu},        // group_size = 32
    {{{-1, -1, -1}, {{10, 40, 64}, {11, 40, 64}}},  // data_shape
     {64, 128},                                     // weights_shape
     32lu},                                         // group_size = 16
};

const std::vector<ov::AnyMap> enable_dyn_quant_config_kleidiai_asym = {
    {ov::hint::dynamic_quantization_group_size(UINT64_MAX), ov::hint::inference_precision("f32")},
#if !defined(_MSC_VER)
    // MSVC builds only the KleidiAI assembly kernels, which do not include the f16 ones
    {ov::hint::dynamic_quantization_group_size(UINT64_MAX), ov::hint::inference_precision("f16")},
#endif
};
INSTANTIATE_TEST_SUITE_P(
    smoke_MatMulCompressedWeightsGrp_Kleidiai_asym,
    MatmulWeightsDecompression,
    ::testing::Combine(::testing::ValuesIn(input_shapes_with_groups),
                       ::testing::Values(ov::element::u4),
                       ::testing::ValuesIn(decompression_precisions),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(true),
                       ::testing::Values(DecompressionType::full),  // group-wise requires full
                       ::testing::Values(DecompressionType::full),  // asymmetric with zero-point
                       ::testing::Values(false),
                       ::testing::ValuesIn(enable_dyn_quant_config_kleidiai_asym),
                       ::testing::ValuesIn(fusing_params),
                       ::testing::Values(true)),  // should_use_decompression_impl() can also be passed
    MatmulWeightsDecompression::getTestCaseName);

const std::vector<ov::test::ElementType> weights_precisions = {ov::element::u8, ov::element::i8};

const ov::AnyMap basic_config = {ov::hint::inference_precision(ov::element::f16)};

bool should_use_decompression_impl() {
#ifdef CPU_DEBUG_CAPS
    return ov::util::getenv_bool("OV_CPU_ENABLE_DNNL_MAMTUL_FOR_FC");
#else
    return false;
#endif
}

const std::vector<MatMulDecompressionShapeParams> input_shapes = {
    {{{-1, -1, -1}, {{1, 4, 16}, {10, 16, 16}}}, {16, 32}},
    {{{}, {{1, 8, 16}}}, {16, 32}, 4ul},
    {{{}, {{1, 4, 16}}}, {1, 16, 32}},
    {{{}, {{5, 40, 96}}}, {1, 96, 240}},
    {{{}, {{1, 4, 48}}}, {48, 256}},
    {{{}, {{1, 11, 104}}}, {104, 77}, 104ul},
    {{{-1, -1, -1}, {{10, 40, 110}, {11, 40, 110}}}, {1, 110, 256}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(true),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(basic_config),
                                            ::testing::ValuesIn(fusing_params),
                                            ::testing::Values(should_use_decompression_impl())),
                         MatmulWeightsDecompression::getTestCaseName);

const std::vector<MatMulDecompressionShapeParams> input_shapes_corner_cases = {
    {{{-1, -1, -1}, {{1, 4, 16}}}, {1, 16, 32}},
    {{{-1, -1, -1}, {{1, 4, 16}}}, {16, 32}},
    {{{-1, -1, -1}, {{1, 5, 16}}}, {16, 32}, 4ul},
    {{{-1, -1, -1}, {{1, 1, 128}}}, {128, 128}, 16ul},
};

const std::vector<bool> transpose_weights = {true, false};
const std::vector<DecompressionType> decompression_multiply_type = {DecompressionType::full};
const std::vector<DecompressionType> decompression_subtract_type = {DecompressionType::full,
                                                                    DecompressionType::scalar,
                                                                    DecompressionType::empty};
const std::vector<bool> reshape_on_decompression = {true, false};
const std::vector<ov::test::ElementType> decompression_precisions_corner_cases = {ov::element::f16, ov::element::f32};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_corner_cases,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_corner_cases),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions_corner_cases),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::ValuesIn(transpose_weights),
                                            ::testing::ValuesIn(decompression_multiply_type),
                                            ::testing::ValuesIn(decompression_subtract_type),
                                            ::testing::ValuesIn(reshape_on_decompression),
                                            ::testing::Values(basic_config),
                                            ::testing::Values(emptyFusingSpec),
                                            ::testing::Values(should_use_decompression_impl())),
                         MatmulWeightsDecompression::getTestCaseName);

// INT8 KleidiAI FC runs a 1-row GEMV kernel when M == 1 and a 16x4 GEMM kernel otherwise
// (the i8mm path keeps the GEMM at M == 1 on a CPU without dotprod).
// M is the product of all activation dims except the last one (e.g. {2, 8, 64} -> M = 16).
// Dynamic entries compile once and run every target shape on the same executor, so the
// kernel switches back and forth between calls.
const std::vector<MatMulDecompressionShapeParams> input_shapes_kleidiai_i8_kernel_switch = {
    // M: 1 -> 37 -> 1 -> 2 -> 16 -> 3 (the last two use the batch dim)
    {{{-1, -1, -1}, {{1, 1, 64}, {1, 37, 64}, {1, 1, 64}, {1, 2, 64}, {2, 8, 64}, {3, 1, 64}}}, {64, 96}},
    // M == 1, K not a multiple of 32, N not a multiple of 4
    {{{}, {{1, 1, 77}}}, {77, 30}},
    // M == 1 with 3D weights
    {{{}, {{1, 1, 64}}}, {1, 64, 36}},
    // M smaller than the GEMM mr
    {{{-1, -1, -1}, {{1, 2, 48}, {1, 3, 48}}}, {48, 64}},
    // GEMM block boundaries (16, 17, 33), then back to the GEMV
    {{{-1, -1, -1}, {{1, 16, 128}, {1, 17, 128}, {1, 33, 128}, {1, 1, 128}}}, {128, 40}},
    // N < 4 with M == 1 and M > 1
    {{{-1, -1, -1}, {{1, 1, 32}, {1, 5, 32}}}, {32, 3}},
    // 2D activations, M: 1 -> 20 -> 1
    {{{-1, 96}, {{1, 96}, {20, 96}, {1, 96}}}, {96, 50}},
};

const ov::AnyMap kleidiai_i8_kernel_switch_config = {ov::hint::dynamic_quantization_group_size(UINT64_MAX),
                                                     ov::hint::inference_precision(ov::element::f32)};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_Kleidiai_i8_kernel_switch,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_kleidiai_i8_kernel_switch),
                                            ::testing::Values(ov::element::i8),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(true, false),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(kleidiai_i8_kernel_switch_config),
                                            ::testing::ValuesIn(fusing_params),
                                            ::testing::Values(true)),
                         MatmulWeightsDecompression::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov