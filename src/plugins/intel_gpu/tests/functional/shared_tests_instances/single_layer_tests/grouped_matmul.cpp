// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/grouped_matmul.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/properties.hpp"

namespace {
using ov::test::GroupedMatMulCompressedLayerTest;
using ov::test::GroupedMatMulCompressedParams;
using ov::test::GroupedMatMulLayerTest;
using ov::test::GroupedMatMulShapeParams;
using ov::test::TokensPerExpert;
using ov::test::utils::DecompressionType;

bool immad_supported() {
    auto core = ov::test::utils::create_core();
    const auto caps = core.get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
    return std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::HW_MATMUL) != caps.end();
}

// When GroupedMatMul unsupported natively it is converted to MatMul by ConvertGroupedMatMulToMatMul:
// the 2Dx3D case folds into per-group FullyConnected, the 3Dx3D case into a batched Gemm.
std::string expected_primitive(const std::string& native, const std::string& decomposed) {
    return immad_supported() ? native : decomposed;
}

// oneDNN grouped_gemm runs 2Dx3D GroupedMatMul also on non-systolic devices from Xe-HPG (gfx 12.55, e.g. MTL).
bool onednn_grouped_gemm_supported() {
    if (immad_supported()) {
        return true;
    }
    auto core = ov::test::utils::create_core();
    const auto arch = core.get_property(ov::test::utils::DEVICE_GPU, ov::device::architecture);
    const auto pos = arch.find("arch=v");
    int major = 0;
    int minor = 0;
    if (pos == std::string::npos || std::sscanf(arch.c_str() + pos, "arch=v%d.%d", &major, &minor) != 2) {
        return false;
    }
    return major > 12 || (major == 12 && minor >= 55);
}

std::string expected_2d3d_primitive(const std::string& native, const std::string& decomposed) {
    return onednn_grouped_gemm_supported() ? native : decomposed;
}

bool bf16_supported() {
    auto core = ov::test::utils::create_core();
    const auto caps = core.get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
    return std::find(caps.begin(), caps.end(), ov::device::capability::BF16) != caps.end();
}

class GroupedMatMulCompressedLayerTest_GPU : public GroupedMatMulCompressedLayerTest {
protected:
    void check_results() {
        // Validates weights precision is preserved in the compiled model by
        // finding the FC / GroupedMatMul node in the exec graph and inspecting
        // the weights_precision / wzp_precision rt_info attributes.
        const auto& test_param = GetParam();
        const ov::element::Type expected_weights_prec = std::get<2>(test_param);
        // The native grouped_matmul keeps the compressed zero point. Without immad, the decomposed FullyConnected zero point
        // follows the inference precision, or the decompression precision when the inference precision is dynamic.
        // Without bf16 support, bf16 runs in f32.
        ov::element::Type decomposed_zp_prec = expected_weights_prec;
        if (!immad_supported()) {
            auto inference_prec = compiledModel.get_property(ov::hint::inference_precision);
            if (inference_prec == ov::element::bf16 && !bf16_supported()) {
                inference_prec = ov::element::f32;
            }
            decomposed_zp_prec = inference_prec == ov::element::dynamic ? std::get<3>(test_param) : inference_prec;
        }
        const auto subtract_type = std::get<6>(test_param);
        // A per-tensor zero point may be folded into the primitive or widened, so only full ones are checked.
        const bool has_zero_point = (subtract_type == DecompressionType::full);

        auto runtime_model = compiledModel.get_runtime_model();
        auto nodes = ov::test::GetNodesWithTypes(runtime_model, {"FullyConnected", "grouped_matmul", "Gemm"});
        ASSERT_FALSE(nodes.empty()) << "No FullyConnected, grouped_matmul, or Gemm node found in the runtime model";

        for (const auto& n : nodes) {
            const auto& rt = n->get_rt_info();
            auto it = rt.find("weights_precision");
            if (it == rt.end())
                continue;

            ov::element::Type actual_prec(it->second.as<std::string>());
            ASSERT_EQ(actual_prec, expected_weights_prec)
                << "Node '" << n->get_friendly_name()
                << "' has weights_precision=" << actual_prec
                << " but expected " << expected_weights_prec;

            if (has_zero_point) {
                auto zp_it = rt.find("wzp_precision");
                ASSERT_TRUE(zp_it != rt.end())
                    << "Node '" << n->get_friendly_name()
                    << "' is missing 'wzp_precision' rt_info";
                const auto expected_zp_prec =
                    rt.at("layerType").as<std::string>() == "grouped_matmul" ? expected_weights_prec : decomposed_zp_prec;
                ov::element::Type actual_zp_prec(zp_it->second.as<std::string>());
                ASSERT_EQ(actual_zp_prec, expected_zp_prec)
                    << "Node '" << n->get_friendly_name()
                    << "' has wzp_precision=" << actual_zp_prec
                    << " but expected " << expected_zp_prec;
            }
        }
    }
};

TEST_P(GroupedMatMulCompressedLayerTest_GPU, Inference) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    check_results();
}

// bf16 activations run as bf16 on devices with bf16 support and are converted to f32 on the others.
class GroupedMatMulCompressedBf16LayerTest_GPU : public GroupedMatMulCompressedLayerTest_GPU {
protected:
    void SetUp() override {
        GroupedMatMulCompressedLayerTest_GPU::SetUp();
        // The plugin accumulates bf16 in f32, with or without bf16 support; the reference would otherwise accumulate in bf16.
        convert_precisions = {{ov::element::bf16, ov::element::f32}};
    }

    void check_runtime_precision() {
        // grouped_matmul runs only after bf16 has been converted to f32.
        if (expected_primitive_ != "GroupedMatMulCompressed") {
            return;
        }
        auto nodes = ov::test::GetNodesWithTypes(compiledModel.get_runtime_model(), {"grouped_matmul"});
        ASSERT_FALSE(nodes.empty()) << "No grouped_matmul node found in the runtime model";
        for (const auto& n : nodes) {
            const auto& rt = n->get_rt_info();
            auto it = rt.find(ov::exec_model_info::RUNTIME_PRECISION);
            ASSERT_TRUE(it != rt.end()) << "Node '" << n->get_friendly_name() << "' has no runtime precision";
            ASSERT_EQ(ov::element::Type(it->second.as<std::string>()), ov::element::f32)
                << "Node '" << n->get_friendly_name() << "' runs with unexpected precision";
        }
    }
};

TEST_P(GroupedMatMulCompressedBf16LayerTest_GPU, Inference) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    check_results();
    check_runtime_precision();
}

const std::vector<GroupedMatMulShapeParams> shapes_3d_3d = {
    // 3D x 3D: A:[G,M,K] x B:[G,N,K] -> [G,M,N], dynamic M dim.
    // The GPU plugin lowers this case to a fully_connected (see ops/grouped_matmul.cpp),
    {{ov::PartialShape{4, -1, 128}, {{4, 8, 128}, {4, 1, 128}, {4, 16, 128}}}, {4, 256, 128}, {}},
    {{ov::PartialShape{8, -1, 256}, {{8, 4, 256}, {8, 1, 256}}}, {8, 512, 256}, {}},
};

const std::vector<GroupedMatMulShapeParams> shapes_3d_3d_static = {
    // 3D x 3D with a static M dim: the whole model is static.
    {{ov::PartialShape{4, 8, 128}, {{4, 8, 128}}}, {4, 256, 128}, {}},
    {{ov::PartialShape{8, 1, 256}, {{8, 1, 256}}}, {8, 512, 256}, {}},
};

const std::vector<GroupedMatMulShapeParams> shapes_2d_3d = {
    // 2D x 3D: A:[T,K] x B:[G,N,K] -> [T,N], dynamic T dim.
    {{ov::PartialShape{-1, 128}, {{16, 128}, {32, 128}, {8, 128}}}, {4, 256, 128}, TokensPerExpert{{8, 0, 8, 0}, {0, 16, 0, 16}, {4, 4, 0, 0}}},
    {{ov::PartialShape{-1, 128}, {{12, 128}, {20, 128}}}, {4, 256, 128}, TokensPerExpert{{4, 5, 3, 0}, {0, 7, 6, 7}}},
    {{ov::PartialShape{-1, 256}, {{16, 256}, {32, 256}}}, {8, 512, 256}, TokensPerExpert{{4, 2, 2, 2, 2, 2, 1, 1}, {2, 6, 4, 4, 4, 4, 4, 4}}},
};

const std::vector<GroupedMatMulShapeParams> shapes_2d_3d_static = {
    // 2D x 3D with a static T dim: the whole model is static.
    {{ov::PartialShape{16, 128}, {{16, 128}}}, {4, 256, 128}, TokensPerExpert{{8, 0, 8, 0}}},
    {{ov::PartialShape{10, 256}, {{10, 256}}}, {8, 512, 256}, TokensPerExpert{{3, 0, 4, 0, 0, 2, 1, 0}}},
};

const std::vector<ov::element::Type> weights_precisions = {ov::element::u8, ov::element::u4};
const std::vector<ov::element::Type> decompression_precisions = {ov::element::f16};
const std::vector<DecompressionType> subtract_types = {DecompressionType::full, DecompressionType::empty};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_f16_2d3d,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMul", "FullyConnected"))),
                         GroupedMatMulLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_f16_2d3d_static,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d_static),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMul", "FullyConnected"))),
                         GroupedMatMulLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_f16_3d3d,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d_3d),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_primitive("GroupedMatMul", "Gemm"))),
                         GroupedMatMulLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_f16_3d3d_static,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d_3d_static),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_primitive("GroupedMatMul", "MatMul"))),
                         GroupedMatMulLayerTest::getTestCaseName);

// The native 2Dx3D implementation (oneDNN grouped_gemm) also supports f32 activations (f32 inference precision is set by
// core_configuration for f32 models).
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_f32_2d3d,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMul", "FullyConnected"))),
                         GroupedMatMulLayerTest::getTestCaseName);

// 3Dx3D GroupedMatMul is lowered to a batched FullyConnected, which also supports f32, so it stays native.
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_f32_3d3d,
                         GroupedMatMulLayerTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_primitive("GroupedMatMul", "Gemm"))),
                         GroupedMatMulLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_2d3d,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(-1, 128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMulCompressed", "FullyConnectedCompressed")),
                                            ::testing::Values(ov::AnyMap{})),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

// oneDNN grouped_gemm has no per-tensor weight zero point, so such a GroupedMatMul is split into per-expert compressed MatMuls.
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_2d3d_scalar_zp,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::scalar),
                                            ::testing::Values(true),
                                            ::testing::Values(-1, 128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(std::string("FullyConnectedCompressed")),
                                            ::testing::Values(ov::AnyMap{})),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

// oneDNN grouped_gemm has no per-tensor weight scale either.
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_2d3d_scalar_scale,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::scalar),
                                            ::testing::Values(DecompressionType::empty, DecompressionType::scalar),
                                            ::testing::Values(true),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(std::string("FullyConnectedCompressed")),
                                            ::testing::Values(ov::AnyMap{})),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_2d3d_static,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d_static),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::u8),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMulCompressed", "FullyConnectedCompressed")),
                                            ::testing::Values(ov::AnyMap{})),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_3d3d,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d_3d),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(-1, 128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_primitive("GroupedMatMulCompressed", "Gemm")),
                                            ::testing::Values(ov::AnyMap{})),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_3d3d_static,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d_3d_static),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::u8),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_primitive("GroupedMatMulCompressed", "MatMul")),
                                            ::testing::Values(ov::AnyMap{})),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_f32_2d3d,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(-1, 128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMulCompressed", "FullyConnectedCompressed")),
                                            ::testing::Values(ov::AnyMap{})),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

// With dynamic inference precision (also selected by ov::hint::ExecutionMode::ACCURACY) the activation type is kept
// as is: f16 and f32 activations stay native, other types are decomposed.
const ov::AnyMap dynamic_precision_config = {ov::hint::inference_precision(ov::element::dynamic)};

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_DynamicPrecision_f32_2d3d,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMulCompressed", "FullyConnectedCompressed")),
                                            ::testing::Values(dynamic_precision_config)),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

// Per-channel f16 scales leave Multiply -> Convert(f32) without a Reshape, which FC compression does not match.
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_DynamicPrecision_f32_2d3d_per_channel,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMulCompressed", "FullyConnected")),
                                            ::testing::Values(dynamic_precision_config)),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_DynamicPrecision_f16_2d3d,
                         GroupedMatMulCompressedLayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(-1, 128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("GroupedMatMulCompressed", "FullyConnectedCompressed")),
                                            ::testing::Values(dynamic_precision_config)),
                         GroupedMatMulCompressedLayerTest_GPU::getTestCaseName);

// oneDNN grouped_gemm is not used for bf16 activations, so 2Dx3D GroupedMatMul is decomposed on devices with bf16 support.
// The other devices run bf16 inference precision as f32.
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_bf16_2d3d,
                         GroupedMatMulCompressedBf16LayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(-1, 128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(bf16_supported() ? std::string("FullyConnected")
                                                                               : expected_2d3d_primitive("GroupedMatMulCompressed", "FullyConnectedCompressed")),
                                            ::testing::Values(ov::AnyMap{ov::hint::inference_precision(ov::element::bf16)})),
                         GroupedMatMulCompressedBf16LayerTest_GPU::getTestCaseName);

// A bf16 model with dynamic precision keeps bf16 activations through the transformations, so it is always decomposed.
INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_DynamicPrecision_bf16_2d3d,
                         GroupedMatMulCompressedBf16LayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::bf16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(128),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(expected_2d3d_primitive("FullyConnected", "FullyConnectedCompressed")),
                                            ::testing::Values(dynamic_precision_config)),
                         GroupedMatMulCompressedBf16LayerTest_GPU::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_GroupedMatMul_Compressed_DynamicPrecision_bf16_2d3d_per_channel,
                         GroupedMatMulCompressedBf16LayerTest_GPU,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d_3d),
                                            ::testing::Values(ov::element::bf16),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(subtract_types),
                                            ::testing::Values(true),
                                            ::testing::Values(-1),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::Values(std::string("FullyConnected")),
                                            ::testing::Values(dynamic_precision_config)),
                         GroupedMatMulCompressedBf16LayerTest_GPU::getTestCaseName);
}  // namespace
