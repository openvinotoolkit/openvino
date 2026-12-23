// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe.hpp"

#include <cstdint>
#include <memory>
#include <sstream>
#include <vector>

#include "common_test_utils/node_builders/moe_builders.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "shared_test_classes/subgraph/weights_decompression_params.hpp"
#include "u3_symmetric_zero_point.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov::test {

inline std::ostream& operator<<(std::ostream& os, const MoEType& type) {
    switch (type) {
    case MoEType::MoE2GeMM:
        return os << "MoE2GeMM";
    case MoEType::MoE3GeMM:
        return os << "MoE3GeMM";
    default:
        OPENVINO_THROW("Unsupported MoEType");
    }
}

inline std::ostream& operator<<(std::ostream& os, const MoEActivationType& type) {
    switch (type) {
    case MoEActivationType::SWISH:
        return os << "SWISH";
    case MoEActivationType::GELU:
        return os << "GELU";
    default:
        OPENVINO_THROW("Unsupported MoEActivationType");
    }
}

// Masked routing: the GGUF frontend maps skipped expert ids to expert 0, so a token can select expert 0 several times
// and expert 0 can get more rows than there are tokens. This sends every route to expert 0: expert 0 gets topk rows per
// token and the other experts get none. The result does not depend on the order of the TopK output, which can differ
// between the plugin and the reference when router scores are nearly equal. Every route keeps its routing weight, so
// the output of every route contributes to the result. The router scatter sums the weights of a repeated expert
// (Reduction::SUM): the GatherMatmul graph adds the weighted output of every route, and with the default
// Reduction::NONE the reference model would keep only one of the weights.
static void apply_masked_routing(const std::shared_ptr<ov::Model>& model, size_t topk) {
    OPENVINO_ASSERT(topk >= 2, "Masked routing needs at least two routes per token");
    std::shared_ptr<ov::op::v12::ScatterElementsUpdate> router_scatter;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto scatter = ov::as_type_ptr<ov::op::v12::ScatterElementsUpdate>(node)) {
            OPENVINO_ASSERT(router_scatter == nullptr, "Expected one router ScatterElementsUpdate");
            router_scatter = scatter;
        }
    }
    OPENVINO_ASSERT(router_scatter != nullptr, "Router ScatterElementsUpdate not found");

    const auto indices = router_scatter->input_value(1);
    const auto expert_0 = ov::op::v0::Constant::create(indices.get_element_type(), ov::Shape{}, {0});
    const auto masked_indices =
        std::make_shared<ov::op::v3::Broadcast>(expert_0, std::make_shared<ov::op::v3::ShapeOf>(indices));
    router_scatter->input(1).replace_source_output(masked_indices);
    router_scatter->set_reduction(ov::op::v12::ScatterElementsUpdate::Reduction::SUM);
    model->validate_nodes_and_infer_types();
}

std::string MoESubgraphTest::generateBaseMoeTestName(const MoeTestShapeParams& moe_params,
                                               const MoEType& moe_type,
                                               const ov::AnyMap& additional_config) {
    std::ostringstream result;
    result << "IS=" << ov::test::utils::partialShape2str({moe_params.data_shape.first}) << "_";
    result << "TS=";
    for (const auto& static_shape : moe_params.data_shape.second) {
        result << ov::test::utils::vec2str(static_shape) << ",";
    }
    result << "top_k_experts=" << moe_params.topk << "_";
    result << "total_experts=" << moe_params.number_of_experts << "_";
    result << "intermediate_size=" << moe_params.intermediate_size << "_";
    if (moe_params.masked_routing) {
        result << "masked_routing_";
    }
    result << "moe_type=" << moe_type << "_";

    result << "config=(";
    for (const auto& configEntry : additional_config) {
        result << configEntry.first << "=" << configEntry.second.as<std::string>() << "_";
    }
    result << ")";

    return result.str();
}

std::string MoESubgraphTest::getTestCaseName(const testing::TestParamInfo<MoeTestParams>& obj) {
    const auto& [moe_params, moe_type, activation_type, additional_config] = obj.param;
    std::ostringstream result;
    result << generateBaseMoeTestName(moe_params, moe_type, additional_config);
    result << "_act=" << activation_type;
    return result.str();
}

size_t MoESubgraphTest::get_expected_gather_mm_count(MoEType moe_type) {
    switch (moe_type) {
    case MoEType::MoE2GeMM:
        return 2;
    case MoEType::MoE3GeMM:
        return 3;
    default:
        OPENVINO_THROW("Unsupported MoEType");
    }
}

std::set<std::shared_ptr<ov::Node>> MoESubgraphTest::get_gather_mm_nodes(const std::shared_ptr<const ov::Model>& model,
                                                                        MoEType moe_type) {
    const std::string expected_gather_mm_type = "GatherMatmul";
    std::set<std::shared_ptr<ov::Node>> gather_mm_nodes;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>() == expected_gather_mm_type) {
            gather_mm_nodes.insert(node);
        }
    }
    return gather_mm_nodes;
}

void MoESubgraphTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [moe_params, moe_type, activation_type, additional_config] = GetParam();

    configuration.insert(additional_config.begin(), additional_config.end());
    init_input_shapes({moe_params.data_shape});
    const MoePatternParams shape_params{moe_params.data_shape.first,
                                        moe_params.topk,
                                        moe_params.number_of_experts,
                                        moe_params.intermediate_size};
    inType = outType = ov::element::f32;

    auto itr = configuration.find(ov::hint::inference_precision.name());
    if (itr != configuration.end() && itr->second == ov::element::bf16) {
        rel_threshold = 0.1f;
        abs_threshold = 0.1f;
        inType = outType = ov::element::bf16;
    }

    if (moe_type == MoEType::MoE2GeMM) {
        ASSERT_TRUE(activation_type == MoEActivationType::SWISH) << "MoE2GeMM only supports SWISH activation";
        function = initMoE2GeMMSubgraph(shape_params, ov::element::f32, ov::element::f32);
    } else if (moe_type == MoEType::MoE3GeMM) {
        function = initMoE3GeMMSubgraph(shape_params,
                                        ov::element::f32,
                                        ov::element::f32,
                                        false,
                                        std::nullopt,
                                        std::nullopt,
                                        std::nullopt,
                                        std::nullopt,
                                        std::nullopt,
                                        std::nullopt,
                                        MoERoutingType::SOFTMAX,
                                        activation_type);
    } else {
        OPENVINO_THROW("Unsupported MoEType");
    }
    if (moe_params.masked_routing) {
        apply_masked_routing(function, moe_params.topk);
    }
}

void MoESubgraphTest::check_results() {
    const auto& moe_type = std::get<1>(GetParam());
    const auto& gather_mm_nodes = get_gather_mm_nodes(compiledModel.get_runtime_model(), moe_type);
    const size_t expected_gather_mm_count = get_expected_gather_mm_count(moe_type);
    EXPECT_EQ(gather_mm_nodes.size(), expected_gather_mm_count);
}

std::string MoECompressedWeightsSubgraphTest::getTestCaseName(const testing::TestParamInfo<MoeCompressedWeightsTestParams>& obj) {
    const auto& [moe_params,
                    moe_type,
                    activation_type,
                    weights_precision,
                    decompression_precision,
                    scale_precision,
                    decompression_multiply_type,
                    decompression_subtract_type,
                    reshape_on_decompression,
                    decompression_group_size,
                    additional_config,
                    use_matmul_decompression_impl] = obj.param;
    std::ostringstream result;
    result << MoESubgraphTest::generateBaseMoeTestName(moe_params, moe_type, additional_config) << "_";
    result << "act=" << activation_type << "_";
    result << "_WP=" << weights_precision << "_";
    result << "DP=" << decompression_precision << "_";
    result << "SP=" << scale_precision << "_";
    result << "DM=" << decompression_multiply_type << "_";
    result << "DS=" << decompression_subtract_type << "_";
    result << "RD=" << reshape_on_decompression << "_";
    result << "GS=" << decompression_group_size << "_";
    result << "use_matmul_decompression_impl=" << use_matmul_decompression_impl << "_";
    return result.str();
}

void MoECompressedWeightsSubgraphTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;

    rel_threshold = 1e-3f;
    abs_threshold = 1e-3f;

    const auto& [moe_params,
                    moe_type,
                    activation_type,
                    weights_precision,
                    decompression_precision,
                    scale_precision,
                    decompression_multiply_type,
                    decompression_subtract_type,
                    reshape_on_decompression,
                    decompression_group_size,
                    additional_config,
                    use_matmul_decompression_impl] = GetParam();

    configuration.insert(additional_config.begin(), additional_config.end());
    init_input_shapes({moe_params.data_shape});
    const MoePatternParams shape_params{moe_params.data_shape.first,
                                        moe_params.topk,
                                        moe_params.number_of_experts,
                                        moe_params.intermediate_size};
    inType = outType = ov::element::f32;

    auto itr = configuration.find(ov::hint::inference_precision.name());
    if (itr != configuration.end() && itr->second == ov::element::bf16) {
        rel_threshold = 0.1f;
        abs_threshold = 0.1f;
        inType = outType = ov::element::bf16;
    }
        if(ov::with_cpu_arm_dotprod() || ov::with_cpu_arm_i8mm()){
        rel_threshold = 0.05f;
        abs_threshold = 0.05f;
        }
    // ARM f16 inference gets the bf16 tolerance. Per-channel weights (decompression_group_size == -1) run the KleidiAI
    // kernels F16_I8_NEON_CHANNEL_SYM and F16_I4_NEON_CHANNEL_SYM (kleidiai_common.cpp), whose activation packer
    // kai_lhs_quant_pack_qai8dxp_f16_neon quantizes 4 rows at a time with truncation instead of rounding. Truncation
    // biases every activation toward zero, so the error adds up along K instead of cancelling, and outputs near zero
    // exceed abs 0.1: The groupwise f16 kernels quantize the activations with
    // kai_lhs_quant_pack_qsi8d32pscalef32_f16_neon, which does not truncate.
    if (itr != configuration.end() && itr->second == ov::element::f16 &&
        (ov::with_cpu_arm_dotprod() || ov::with_cpu_arm_i8mm())) {
        rel_threshold = 0.1f;
        abs_threshold = decompression_group_size == -1 ? 0.15f : 0.1f;
    }
    // Quantizing the activations adds a small noise on top of u3's 8-level weights,
    // so such dynamic quantization path gets a slightly looser threshold.
    const bool is_bf16 = itr != configuration.end() && itr->second == ov::element::bf16;
    const auto dq_itr = configuration.find(ov::hint::dynamic_quantization_group_size.name());
    const uint64_t dq_group_size = dq_itr != configuration.end() ? dq_itr->second.as<uint64_t>() : 32;
    const bool dyn_quant =
        dq_group_size != 0 && dq_group_size % 32 == 0 &&
        (decompression_group_size == -1 || static_cast<uint64_t>(decompression_group_size) % dq_group_size == 0);
    if (weights_precision == ov::element::u3 && !is_bf16 && dyn_quant &&
        (ov::with_cpu_x86_avx2_vnni() || ov::with_cpu_x86_avx512_core_vnni())) {
        rel_threshold = 0.05f;
        abs_threshold = 0.05f;
    }

    if (moe_type == MoEType::MoE2GeMM) {
        ASSERT_TRUE(activation_type == MoEActivationType::SWISH) << "MoE2GeMM only supports SWISH activation";
        function = initMoE2GeMMSubgraph(shape_params,
                                        ov::element::f32,
                                        weights_precision,
                                        true,
                                        decompression_precision,
                                        scale_precision,
                                        decompression_multiply_type,
                                        decompression_subtract_type,
                                        reshape_on_decompression,
                                        decompression_group_size);
    } else if (moe_type == MoEType::MoE3GeMM) {
        function = initMoE3GeMMSubgraph(shape_params,
                                        ov::element::f32,
                                        weights_precision,
                                        true,
                                        decompression_precision,
                                        scale_precision,
                                        decompression_multiply_type,
                                        decompression_subtract_type,
                                        reshape_on_decompression,
                                        decompression_group_size,
                                        MoERoutingType::SOFTMAX,
                                        activation_type);
    } else {
        OPENVINO_THROW("Unsupported MoEType");
    }
    if (moe_params.masked_routing) {
        apply_masked_routing(function, moe_params.topk);
    }
}

namespace {
// One input in [0.125, 2.125) with a resolution of 1/8, the same values for every run.
void generate_small_range_inputs(std::map<std::shared_ptr<ov::Node>, ov::Tensor>& inputs,
                                 const std::shared_ptr<ov::Model>& function,
                                 const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto& itTargetShape = targetInputStaticShapes.front();
    const auto& params = function->get_parameters();
    ASSERT_EQ(params.size(), 1);
    auto param = params.front();
    auto type = param->get_element_type();

    auto input_tensor =
        ov::test::utils::create_and_fill_tensor(type,
                                                itTargetShape,
                                                ov::test::utils::InputGenerateData(0.125, 2, 8, 1234));

    inputs.insert({param, input_tensor});
}
}  // namespace

void MoESubgraphSmallInputsTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    generate_small_range_inputs(inputs, function, targetInputStaticShapes);
}

void MoECompressedWeightsSubgraphTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    generate_small_range_inputs(inputs, function, targetInputStaticShapes);
}

void MoECompressedWeightsSubgraphTest::check_results() {
    const auto& test_param = GetParam();
    const auto& moe_type = std::get<1>(GetParam());
    const auto& gather_mm_nodes = MoESubgraphTest::get_gather_mm_nodes(compiledModel.get_runtime_model(), moe_type);
    const size_t expected_gather_mm_count = MoESubgraphTest::get_expected_gather_mm_count(moe_type);
    EXPECT_EQ(gather_mm_nodes.size(), expected_gather_mm_count);

    const ov::element::Type compressed_weights_precision = std::get<3>(test_param);
    const bool use_matmul_decompression_impl = std::get<11>(test_param);
    for (const auto& gather_mm_node : gather_mm_nodes) {
        const auto& expected_weights_precision = use_matmul_decompression_impl
                                                        ? compressed_weights_precision
                                                        : gather_mm_node->get_input_element_type(0);
        EXPECT_EQ(gather_mm_node->get_input_element_type(1), expected_weights_precision);
    }
}

TEST_P(MoESubgraphTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    #if defined(OPENVINO_ARCH_ARM)
        GTEST_SKIP();
    #endif
    run();
    check_results();
}

TEST_P(MoESubgraphSmallInputsTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
#if defined(OPENVINO_ARCH_ARM)
    GTEST_SKIP();
#elif defined(OPENVINO_ARCH_ARM64)
    if (!ov::with_cpu_arm_dotprod() && !ov::with_cpu_arm_i8mm()) {
        GTEST_SKIP();
    }
#endif
    run();
    check_results();
}

TEST_P(MoECompressedWeightsSubgraphTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    #if defined(OPENVINO_ARCH_ARM)
        GTEST_SKIP();
    #elif defined(OPENVINO_ARCH_ARM64)
        if (!ov::with_cpu_arm_dotprod() && !ov::with_cpu_arm_i8mm()){
            GTEST_SKIP();
        }
    #endif
    run();
    check_results();
}

void MoECompressedWeightsU3SymmetricZpSubgraphTest::SetUp() {
    MoECompressedWeightsSubgraphTest::SetUp();
    make_u3_symmetric_zero_points(function);
}

TEST_P(MoECompressedWeightsU3SymmetricZpSubgraphTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}
}  // namespace ov::test
