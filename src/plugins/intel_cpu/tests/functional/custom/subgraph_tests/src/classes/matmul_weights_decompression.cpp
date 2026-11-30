// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "matmul_weights_decompression.hpp"

#include <cstdint>
#include <limits>

#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "u3_symmetric_zero_point.hpp"
#include "utils/precision_support.h"

using namespace CPUTestUtils;

namespace ov {
namespace test {

std::string MatmulWeightsDecompression::getTestCaseName(
    const testing::TestParamInfo<MatmulWeightsDecompressionParams>& obj) {
    const auto& [shape_params,
                 weights_precision,
                 decompression_precision,
                 scale_precision,
                 transpose,
                 decompression_multiply_type,
                 decompression_subtract_type,
                 reshape_on_decompression,
                 additional_config,
                 fusing_params,
                 should_fuse] = obj.param;
    std::ostringstream result;
    result << shape_params << "_";
    result << "weights_precision=" << weights_precision << "_";
    result << "decompression_precision=" << decompression_precision << "_";
    result << "scale_precision=" << scale_precision << "_";
    result << "transpose_weights=" << transpose << "_";
    result << "decompression_multiply=" << decompression_multiply_type << "_";
    result << "decompression_subtract=" << decompression_subtract_type << "_";
    result << "reshape_on_decompression=" << reshape_on_decompression << "_";

    result << "config=(";
    for (const auto& configEntry : additional_config) {
        result << configEntry.first << ", " << configEntry.second.as<std::string>() << "_";
    }
    result << ")";
    result << CpuTestWithFusing::getTestCaseName(fusing_params) << "_";
    result << "should_fuse=" << should_fuse;

    return result.str();
}

std::shared_ptr<ov::Model> MatmulWeightsDecompression::initSubgraph(
    const ov::PartialShape& data_shape,
    const ov::Shape& weights_shape,
    const std::optional<ov::Shape>& post_multiply_shape,
    const int group_size,
    const ov::element::Type data_precision,
    const ov::element::Type weights_precision,
    const ov::element::Type decompression_precision,
    const ov::element::Type scale_precision,
    const bool transpose_weights,
    const ov::test::utils::DecompressionType decompression_multiply_type,
    const ov::test::utils::DecompressionType decompression_subtract_type,
    const bool reshape_on_decompression) {
    ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(data_precision, data_shape)};
    const auto weights_subgraph = initMatMulDecompressionSubgraph(weights_shape,
                                                                  group_size,
                                                                  data_precision,
                                                                  weights_precision,
                                                                  decompression_precision,
                                                                  scale_precision,
                                                                  transpose_weights,
                                                                  decompression_multiply_type,
                                                                  decompression_subtract_type,
                                                                  reshape_on_decompression);
    std::shared_ptr<ov::Node> node = std::make_shared<ov::op::v0::MatMul>(params[0], weights_subgraph);
    if (post_multiply_shape) {
        auto post_scale = std::make_shared<ov::op::v0::Constant>(data_precision, *post_multiply_shape, 2);
        node = std::make_shared<ov::op::v1::Multiply>(node, post_scale);
    }
    return create_ov_model(data_precision, params, node, "MatmulWeightsDecompression");
}

void MatmulWeightsDecompression::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [shape_params,
                 weights_precision,
                 decompression_precision,
                 scale_precision,
                 transpose_weights,
                 decompression_multiply_type,
                 decompression_subtract_type,
                 reshape_on_decompression,
                 additional_config,
                 fusing_params,
                 should_fuse] = GetParam();
    configuration.insert(additional_config.begin(), additional_config.end());
    std::tie(postOpMgrPtr, fusedOps) = fusing_params;
    init_input_shapes({shape_params.data_shape});

    const bool dyn_quant_enabled = configuration.count(ov::hint::dynamic_quantization_group_size.name()) &&
                                   configuration.at(ov::hint::dynamic_quantization_group_size.name()) != 0;
    const auto inference_precision_hint =
        configuration.count(ov::hint::inference_precision.name())
            ? configuration.at(ov::hint::inference_precision.name()).as<ov::element::Type>()
            : ov::element::dynamic;

    if (!configuration.count(ov::hint::dynamic_quantization_group_size.name())) {
        abs_threshold = 5e-3;
    }

    // if dynamic quantization is enabled
    if (dyn_quant_enabled) {
        abs_threshold = inference_precision_hint == ov::element::bf16 ? 0.2 : 0.1;
    }

    if (inference_precision_hint == ov::element::f16) {
        abs_threshold = 0.2;
    }

#if defined(OPENVINO_ARCH_X86_64)
    // Native fp8 matmul: the activations are quantized to f8e4m3 (one scale per token), whose relative rounding
    // error (up to 2^-4 per element) dominates; measured max relative error on the outputs is ~2%.
    if (dyn_quant_enabled && ov::intel_cpu::hasFp8NativeMatmulSupport() &&
        (weights_precision == ov::element::f8e4m3 || weights_precision == ov::element::f8e5m2)) {
        abs_threshold = 0.2;
        rel_threshold = 0.03;
    }
#endif

    ElementType netType = ov::element::f32;
    inType = outType = netType;

    function = initSubgraph(inputDynamicShapes[0],
                            shape_params.weights_shape,
                            shape_params.post_multiply_shape,
                            shape_params.decompression_group_size,
                            netType,
                            weights_precision,
                            decompression_precision,
                            scale_precision,
                            transpose_weights,
                            decompression_multiply_type,
                            decompression_subtract_type,
                            reshape_on_decompression);
}

void MatmulWeightsDecompression::check_results() {
    const auto& test_param = GetParam();
    const ov::element::Type compressed_weights_precision = std::get<1>(test_param);
    bool use_matmul_decompression_impl = std::get<10>(test_param);
#if defined(OPENVINO_ARCH_X86_64)
    // The compressed FC executor requires AVX2; below it the constant weights are folded to the data precision.
    use_matmul_decompression_impl = use_matmul_decompression_impl && ov::with_cpu_x86_avx2();
#endif

    const auto runtime_model = compiledModel.get_runtime_model();
    const auto result = runtime_model->get_result();
    auto fc = result->get_input_node_shared_ptr(0);
    // Handle precision conversion before output
    auto type = fc->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
    if (type == "Reorder" || type == "Convert" || type == "Subgraph")
        fc = fc->get_input_node_shared_ptr(0);

    type = fc->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
    EXPECT_EQ(type, "FullyConnected");

#if defined(OPENVINO_ARCH_X86_64)
    if (use_matmul_decompression_impl &&
        (compressed_weights_precision == ov::element::f8e4m3 || compressed_weights_precision == ov::element::f8e5m2)) {
        // fp8 weights stay compressed only with the oneDNN brgemm matmul kernel;
        // this also guards impl name parsing of the ISA.
        const auto implType = fc->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_NE(implType.find("brgemm"), std::string::npos) << "unexpected impl type: " << implType;
        EXPECT_NE(implType.find("avx512"), std::string::npos) << "unexpected impl type: " << implType;
    }
#endif

#if defined(OPENVINO_ARCH_ARM64) && defined(OV_CPU_WITH_KLEIDIAI)
    // Integer weights kept compressed under dynamic quantization (group size UINT64_MAX) must run
    // on the KleidiAI executor; the other ARM FC executors would take the decompressed weights.
    const auto dyn_quant_it = configuration.find(ov::hint::dynamic_quantization_group_size.name());
    const bool kleidiai_dyn_quant = dyn_quant_it != configuration.end() &&
                                    dyn_quant_it->second.as<uint64_t>() == std::numeric_limits<uint64_t>::max();
    if (use_matmul_decompression_impl && kleidiai_dyn_quant && compressed_weights_precision.is_integral()) {
        const auto implType = fc->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_NE(implType.find("kleidiai"), std::string::npos) << "unexpected impl type: " << implType;
    }
#endif

    const auto& expected_weights_precision =
        use_matmul_decompression_impl ? compressed_weights_precision : fc->get_input_element_type(0);
    EXPECT_EQ(fc->get_input_element_type(1), expected_weights_precision);
}

TEST_P(MatmulWeightsDecompression, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}

void MatmulWeightsDecompressionU3SymmetricZp::SetUp() {
    MatmulWeightsDecompression::SetUp();
    make_u3_symmetric_zero_points(function);
}

TEST_P(MatmulWeightsDecompressionU3SymmetricZp, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}

}  // namespace test
}  // namespace ov
