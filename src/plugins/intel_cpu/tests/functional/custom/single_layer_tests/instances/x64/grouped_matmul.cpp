// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/grouped_matmul.hpp"

#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "transformations/rt_info/decompression.hpp"

namespace ov::test::grouped_matmul {

using CPUTestUtils::CPUSpecificParams;
using CPUTestUtils::CPUTestsBase;
using ov::test::utils::DecompressionType;

namespace {

// The node runs a oneDNN inner_product per group, so the impl type is the one the inner_product
// picks for the [M, K] x [N, K] shape of a single group.
const std::vector<CPUSpecificParams>& filter_specific_params_brgemm() {
    if (ov::with_cpu_x86_avx512_core()) {
        const static std::vector<CPUSpecificParams> specific_params{
            CPUSpecificParams{{}, {}, {"brgemm_avx512"}, "brgemm_avx512"}};
        return specific_params;
    } else if (ov::with_cpu_x86_avx2()) {
        const static std::vector<CPUSpecificParams> specific_params{
            CPUSpecificParams{{}, {}, {"brgemm_avx2"}, "brgemm_avx2"}};
        return specific_params;
    } else {
        const static std::vector<CPUSpecificParams> specific_params{};
        return specific_params;
    }
}

// See the N == 1 shapes below.
const std::vector<CPUSpecificParams>& filter_specific_params_jit_gemm() {
    const static std::vector<CPUSpecificParams> specific_params{CPUSpecificParams{{}, {}, {"jit_gemm"}, "jit_gemm"}};
    return specific_params;
}

// bf16 comes from the inference_precision property (see the test class), so the impl type is not checked.
const std::vector<CPUSpecificParams>& filter_specific_params_bf16() {
    if (ov::with_cpu_x86_bfloat16()) {
        const static std::vector<CPUSpecificParams> specific_params{
            CPUSpecificParams{{}, {}, {}, CPUTestsBase::any_type}};
        return specific_params;
    } else {
        const static std::vector<CPUSpecificParams> specific_params{};
        return specific_params;
    }
}

}  // namespace

const ov::AnyMap bf16_config{{ov::hint::inference_precision.name(), ov::element::bf16}};

const std::vector<ov::element::Type> weights_precisions = {ov::element::u8,
                                                           ov::element::i8,
                                                           ov::element::u4,
                                                           ov::element::i4,
                                                           ov::element::u3};

const std::vector<ov::element::Type> decompression_precisions = {ov::element::f32};

const std::vector<DecompressionType> sub_decompression_types = {DecompressionType::full,
                                                                DecompressionType::scalar,
                                                                DecompressionType::empty};
// 3D x 3D: A:[G,M,K] x B:[G,N,K] -> [G,M,N], dynamic M dim.
const std::vector<GroupedMatMulShapeParams> shapes_3d = {
    {{ov::PartialShape{4, -1, 128}, {{4, 8, 128}, {4, 1, 128}, {4, 16, 128}}}, {4, 256, 128}, {}},
    {{ov::PartialShape{8, -1, 256}, {{8, 4, 256}, {8, 1, 256}}}, {8, 512, 256}, {}}};

// 2D x 3D: A:[T,K] x B:[G,N,K] + offsets[G] -> [T,N], dynamic T dim. Includes inactive experts.
const std::vector<GroupedMatMulShapeParams> shapes_2d = {
    {{ov::PartialShape{-1, 128}, {{16, 128}, {32, 128}, {8, 128}}},
     {4, 256, 128},
     TokensPerExpert{{8, 0, 8, 0}, {0, 16, 0, 16}, {4, 4, 0, 0}}},
    {{ov::PartialShape{-1, 128}, {{12, 128}, {20, 128}}}, {4, 256, 128}, TokensPerExpert{{4, 5, 3, 0}, {0, 7, 6, 7}}},
    {{ov::PartialShape{-1, 128}, {{1, 128}}}, {4, 256, 128}, TokensPerExpert{{0, 1, 0, 0}}},
    {{ov::PartialShape{-1, 256}, {{16, 256}, {32, 256}}},
     {8, 512, 256},
     TokensPerExpert{{4, 2, 2, 2, 2, 2, 1, 1}, {2, 6, 4, 4, 4, 4, 4, 4}}}};

const ov::AnyMap empty_plugin_config{};

INSTANTIATE_TEST_SUITE_P(smoke_3D,
                         GroupedMatMulLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_2D,
                         GroupedMatMulLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_3D,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(sub_decompression_types),
                                            ::testing::Values(false),
                                            ::testing::Values(-1, 16),
                                            ::testing::Values(true),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_2D,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(sub_decompression_types),
                                            ::testing::Values(false),
                                            ::testing::Values(-1, 16),
                                            ::testing::Values(true),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// N == 1 is rejected by GroupedMatMul::isSupportedCompressedOperation, so the compression pass is
// vetoed: the dequantization subgraph is folded and the native node runs on plain f32 weights.
const std::vector<GroupedMatMulShapeParams> shapes_no_decompression_impl = {
    {{ov::PartialShape{4, -1, 128}, {{4, 8, 128}}}, {4, 1, 128}, {}},
    {{ov::PartialShape{-1, 128}, {{16, 128}}}, {4, 1, 128}, TokensPerExpert{{4, 4, 4, 4}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_NoDecompressionImpl,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_no_decompression_impl),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::u8),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(false),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_jit_gemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// Corner cases: odd K, non-power-of-2 N
const std::vector<GroupedMatMulShapeParams> shapes_corner_cases = {
    {{ov::PartialShape{4, -1, 77}, {{4, 8, 77}, {4, 1, 77}, {4, 8, 77}}}, {4, 123, 77}, {}},
    {{ov::PartialShape{-1, 77}, {{12, 77}, {20, 77}}}, {4, 123, 77}, TokensPerExpert{{4, 5, 3, 0}, {0, 7, 6, 7}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_CornerCases,
                         GroupedMatMulLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_corner_cases),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_CornerCases,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_corner_cases),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(sub_decompression_types),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(true),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// BF16
INSTANTIATE_TEST_SUITE_P(smoke_2D_bf16,
                         GroupedMatMulLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(bf16_config),
                                            ::testing::ValuesIn(filter_specific_params_bf16())),
                         GroupedMatMulLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_2D_bf16,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(-1, 16),
                                            ::testing::Values(true),
                                            ::testing::Values(bf16_config),
                                            ::testing::ValuesIn(filter_specific_params_bf16())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// Routing corner cases of the 2D x 3D form: a single token, all tokens funnelled into one expert
// (first / last), and exactly one token per expert.
const std::vector<GroupedMatMulShapeParams> shapes_routing_edge_cases = {
    {{ov::PartialShape{-1, 128}, {{1, 128}}}, {4, 256, 128}, TokensPerExpert{{1, 0, 0, 0}}},
    {{ov::PartialShape{-1, 128}, {{16, 128}, {12, 128}}}, {4, 256, 128}, TokensPerExpert{{16, 0, 0, 0}, {0, 0, 0, 12}}},
    {{ov::PartialShape{-1, 128}, {{4, 128}}}, {4, 256, 128}, TokensPerExpert{{1, 1, 1, 1}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_RoutingEdgeCases,
                         GroupedMatMulLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_routing_edge_cases),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_RoutingEdgeCases,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_routing_edge_cases),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(sub_decompression_types),
                                            ::testing::Values(false),
                                            ::testing::Values(-1, 16),
                                            ::testing::Values(true),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// Dynamic quantization of activations (requires VNNI): u3 / u4 weights
const std::vector<ov::element::Type> dyn_quant_weights_precisions = {ov::element::u4, ov::element::u3, ov::element::u8};
const ov::AnyMap dyn_quant_config = {{ov::hint::dynamic_quantization_group_size.name(), uint64_t(32)}};

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_DynQuant_2D,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(dyn_quant_weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(sub_decompression_types),
                                            ::testing::Values(false),
                                            ::testing::Values(-1, 32),
                                            ::testing::Values(true),
                                            ::testing::Values(dyn_quant_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_DynQuant_3D,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(dyn_quant_weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::ValuesIn(sub_decompression_types),
                                            ::testing::Values(false),
                                            ::testing::Values(-1, 32),
                                            ::testing::Values(true),
                                            ::testing::Values(dyn_quant_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// Row counts per expert around the chunking boundaries of GroupedMatMulDnnlExecutor::execute():
// a multiple of 16 plus a remainder (17, 33, 40), the 512 and 1024 granularity switches
// (511, 512, 513, 1030) and an inactive expert next to a large one.
const std::vector<GroupedMatMulShapeParams> shapes_chunking = {
    {{ov::PartialShape{-1, 128}, {{62, 128}}}, {4, 64, 128}, TokensPerExpert{{17, 0, 40, 5}}},
    {{ov::PartialShape{-1, 128}, {{81, 128}}}, {4, 64, 128}, TokensPerExpert{{33, 48, 0, 0}}},
    {{ov::PartialShape{-1, 128}, {{1024, 128}}}, {4, 64, 128}, TokensPerExpert{{511, 0, 513, 0}}},
    {{ov::PartialShape{-1, 128}, {{1024, 128}}}, {4, 96, 128}, TokensPerExpert{{0, 512, 512, 0}}},
    {{ov::PartialShape{-1, 128}, {{1111, 128}}}, {4, 64, 128}, TokensPerExpert{{1030, 33, 48, 0}}},
};

// offsets[G-1] < total tokens: the trailing rows belong to no group and must be zero.
const std::vector<GroupedMatMulShapeParams> shapes_tail = {
    {{ov::PartialShape{-1, 128}, {{40, 128}}}, {3, 48, 128}, TokensPerExpert{{10, 12, 8}}},
    {{ov::PartialShape{-1, 128}, {{100, 128}}}, {4, 48, 128}, TokensPerExpert{{17, 0, 40, 0}}},
    {{ov::PartialShape{-1, 128}, {{30, 128}}}, {2, 48, 128}, TokensPerExpert{{0, 0}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_UnassignedTail,
                         GroupedMatMulLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_tail),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_Chunking,
                         GroupedMatMulLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_chunking),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_Chunking,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_chunking),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(decompression_precisions),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(-1),
                                            ::testing::Values(true),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// MXFP4 (OCP MX): f4e2m1 weights with one f8e8m0 scale per 32 weights, no zero point.
INSTANTIATE_TEST_SUITE_P(smoke_Compressed_mxfp4_3D,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_3d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f4e2m1),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f8e8m0),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(32),
                                            ::testing::Values(true),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_mxfp4_2D,
                         GroupedMatMulCompressedLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes_2d),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f4e2m1),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f8e8m0),
                                            ::testing::Values(DecompressionType::full),
                                            ::testing::Values(DecompressionType::empty),
                                            ::testing::Values(false),
                                            ::testing::Values(32),
                                            ::testing::Values(true),
                                            ::testing::Values(empty_plugin_config),
                                            ::testing::ValuesIn(filter_specific_params_brgemm())),
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

namespace {
// Graphs coming from the IR and GGUF readers carry no decompression mark on the f8e8m0 scale Convert,
// while the test builders add one. Clear it so the model matches what those readers produce.
void unmark_e8m0_scale_converts(const std::shared_ptr<ov::Node>& node) {
    if (ov::is_type<ov::op::v0::Convert>(node) && node->get_input_element_type(0) == ov::element::f8e8m0) {
        ov::unmark_as_decompression(node);
    }
    for (const auto& input : node->input_values()) {
        unmark_e8m0_scale_converts(input.get_node_shared_ptr());
    }
}

// Number of tensors of the compiled model held as f8e8m0 (scales that were not widened).
size_t count_e8m0_tensors(const std::shared_ptr<const ov::Model>& runtime_model) {
    size_t count = 0;
    for (const auto& op : runtime_model->get_ordered_ops()) {
        for (const auto& output : op->outputs()) {
            count += output.get_element_type() == ov::element::f8e8m0;
        }
        for (const auto& input : op->inputs()) {
            count += input.get_element_type() == ov::element::f8e8m0;
        }
    }
    return count;
}
}  // namespace

// Expert MXFP4 weights: the f8e8m0 scales must reach the compiled GroupedMatMul node unwidened.
class GroupedMatMulMXFP4ScalesCPUTest : public GroupedMatMulCompressedLayerCPUTest {
protected:
    std::shared_ptr<ov::Node> build_weights() override {
        auto weights = GroupedMatMulCompressedLayerCPUTest::build_weights();
        if (clear_decompression_mark()) {
            unmark_e8m0_scale_converts(weights);
        }
        return weights;
    }

    virtual bool clear_decompression_mark() const {
        return true;
    }

    void validate() override {
        GroupedMatMulCompressedLayerCPUTest::validate();
        EXPECT_GT(count_e8m0_tensors(compiledModel.get_runtime_model()), 0u)
            << "MXFP4 expert scales were widened instead of staying f8e8m0";
    }
};

// Same, with the decompression mark on the scale Convert kept (as the shared builders and FuseMOEExperts produce it).
class GroupedMatMulMXFP4MarkedScalesCPUTest : public GroupedMatMulMXFP4ScalesCPUTest {
    bool clear_decompression_mark() const override {
        return false;
    }
};

TEST_P(GroupedMatMulMXFP4ScalesCPUTest, CompareWithRefs) {
    run();
}

TEST_P(GroupedMatMulMXFP4MarkedScalesCPUTest, CompareWithRefs) {
    run();
}

const auto mxfp4_e8m0_scales_params = ::testing::Combine(::testing::ValuesIn(shapes_3d),
                                                         ::testing::Values(ov::element::f32),
                                                         ::testing::Values(ov::element::f4e2m1),
                                                         ::testing::Values(ov::element::f16),
                                                         ::testing::Values(ov::element::f8e8m0),
                                                         ::testing::Values(DecompressionType::full),
                                                         ::testing::Values(DecompressionType::empty),
                                                         ::testing::Values(false),
                                                         ::testing::Values(32),
                                                         ::testing::Values(true),
                                                         ::testing::Values(empty_plugin_config),
                                                         ::testing::ValuesIn(filter_specific_params_brgemm()));

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_mxfp4_scales_e8m0,
                         GroupedMatMulMXFP4ScalesCPUTest,
                         mxfp4_e8m0_scales_params,
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_Compressed_mxfp4_marked_scales_e8m0,
                         GroupedMatMulMXFP4MarkedScalesCPUTest,
                         mxfp4_e8m0_scales_params,
                         GroupedMatMulCompressedLayerCPUTest::get_test_case_name);

// FullyConnected (2D weights) is unchanged: its scales are still widened, no f8e8m0 tensor in the compiled model.
TEST(smoke_FullyConnected_mxfp4_scales, WidenedForFullyConnected) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 128});
    auto weights = ov::test::utils::initMatMulDecompressionSubgraphQuantization(ov::Shape{128, 64},  // [K, N]
                                                                                32,
                                                                                ov::element::f32,
                                                                                ov::element::f4e2m1,
                                                                                ov::element::f16,
                                                                                ov::element::f8e8m0,
                                                                                false,
                                                                                DecompressionType::full,
                                                                                DecompressionType::empty,
                                                                                false);
    unmark_e8m0_scale_converts(weights);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(param, weights);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{param});
    auto compiled = ov::Core().compile_model(model, ov::test::utils::DEVICE_CPU);
    EXPECT_EQ(count_e8m0_tensors(compiled.get_runtime_model()), 0u);
}

}  // namespace ov::test::grouped_matmul
