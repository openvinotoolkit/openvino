// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdlib>
#include <memory>
#include <optional>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/utils/utils.hpp"

namespace {
using ov::test::InputShape;

/*
 *                        Subtract_const(U8/NF4/U4/I4)
 *                             /
 *    Weights(U8/NF4/U4/I4)  Convert(F32)
 *       |                 /
 *    Convert(F32)   Reshape(optional)
 *            \        /       Multiply_const(F32)
 *            Subtract(optional)     /
 *                  \       Reshape(optional)
 *                   \       /
 *                   Multiply
 *                      |
 *      Data(F32)   Transpose(optional) or Multiply(optional)
 *            \     /
 *             Matmul
 *               |
 *              Bias
 */

struct ShapeParams {
    ShapeParams() = default;
    ShapeParams(InputShape data_shape, ov::Shape weights_shape, int weights_group_size = -1)
        : data_shape(std::move(data_shape)),
          weights_shape(std::move(weights_shape)),
          weights_group_size(weights_group_size) {}

    InputShape data_shape;
    ov::Shape weights_shape;
    // Decompression group size. If the value is equal to -1, ordinary decompression is used
    int weights_group_size;
};

using MatmulWeightsDecompressionParams = std::tuple<ShapeParams,                         // input shapes
                                                    ov::element::Type,                   // weights type
                                                    ov::element::Type,                   // activations type
                                                    ov::element::Type,                   // scale type
                                                    bool,                                // transpose on weights
                                                    ov::test::utils::DecompressionType,  // decompression subtract type
                                                    ov::test::utils::DecompressionType,  // decompression multiply type
                                                    bool,                                // reshape on decompression constants
                                                    bool,                                // extra multiply
                                                    bool,                                // parameter weights
                                                    uint64_t,                            // dynamic_quantization_group_size
                                                    float,                               // abs_threshold_f16
                                                    bool                                 // quantize activations to (mx)fp4 instead of the default (mx)fp8 (internal option)
                                                    >;

class MatmulWeightsDecompression : public testing::WithParamInterface<MatmulWeightsDecompressionParams>,
                                   virtual public ov::test::SubgraphBaseTest {
public:
    static std::string get_test_case_name(testing::TestParamInfo<MatmulWeightsDecompressionParams> obj) {
        const auto& [shape_params,
                     weights_precision,
                     activations_precision,
                     scale_precision,
                     transpose,
                     decompression_sub,
                     decompression_multiply,
                     reshape_on_decompression,
                     extra_multiply,
                     param_weights,
                     dyn_quan_group_size,
                     abs_threshold_f16,
                     fp4_activations] = obj.param;

        std::ostringstream result;
        result << "data_shape=";
        result << ov::test::utils::partialShape2str({shape_params.data_shape.first}) << "_";
        for (const auto& actual_shape : shape_params.data_shape.second) {
            result << ov::test::utils::partialShape2str({actual_shape}) << "_";
        }
        result << "_" << "weights_shape=" << shape_params.weights_shape << "_";
        result << "group_size=" << (shape_params.weights_group_size == -1 ? 1111 : shape_params.weights_group_size) << "_";
        if (decompression_multiply != ov::test::utils::DecompressionType::full) {
            result << "decompression_multiply=" << decompression_multiply << "_";
        }
        result << "weights_precision=" << weights_precision << "_";
        result << "activations_precision=" << activations_precision << "_";
        result << "scale_precision=" << scale_precision << "_";
        result << "transpose_weights=" << transpose << "_";
        result << "decompression_subtract=" << decompression_sub << "_";
        result << "reshape_on_decompression=" << reshape_on_decompression << "_";
        result << "extra_multiply=" << extra_multiply << "_";
        result << "param_weights=" << param_weights << "_";
        result << "dyn_quan_group_size=" << dyn_quan_group_size << "_";
        result << "fp4_activations=" << fp4_activations << "_";

        return result.str();
    }

    void configure_model() override {
        ov::preprocess::PrePostProcessor p(function);
        {
            if (inType != ov::element::Type_t::dynamic) {
                p.input(0).tensor().set_element_type(inType);
            }
        }

        {
            auto results = function->get_results();
            for (size_t i = 0; i < results.size(); i++) {
                if (outType != ov::element::Type_t::dynamic) {
                    p.output(i).tensor().set_element_type(outType);
                }
            }
        }
        function = p.build();
    }

protected:
    std::shared_ptr<ov::Model> init_subgraph(const ov::PartialShape& data_shape,
                                             const ov::Shape& weights_shape,
                                             const int group_size,
                                             const ov::element::Type data_precision,
                                             const ov::element::Type weights_precision,
                                             const ov::element::Type scale_precision,
                                             const bool transpose_weights,
                                             const ov::test::utils::DecompressionType decompression_multiply_type,
                                             const ov::test::utils::DecompressionType decompression_subtract_type,
                                             const bool reshape_on_decompression,
                                             const bool extra_multiply,
                                             const bool param_weight) {
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(data_precision, data_shape)};
        const std::optional<bool> insert_transpose_node = std::nullopt;
        const int seed = 1;
        const auto weights_subgraph = ov::test::utils::initMatMulDecompressionSubgraph(weights_shape,
                                                                                       group_size,
                                                                                       data_precision,
                                                                                       weights_precision,
                                                                                       data_precision,
                                                                                       scale_precision,
                                                                                       transpose_weights,
                                                                                       decompression_multiply_type,
                                                                                       decompression_subtract_type,
                                                                                       reshape_on_decompression,
                                                                                       insert_transpose_node,
                                                                                       seed,
                                                                                       extra_multiply,
                                                                                       param_weight);

        std::unordered_set<ov::Node*> visited_nodes;
        auto add_params = [&params](ov::Node* node) {
            if (auto param = std::dynamic_pointer_cast<ov::op::v0::Parameter>(node->shared_from_this())) {
                params.push_back(param);
            }
        };
        ov::op::util::visit_path(weights_subgraph.get(), visited_nodes, add_params, [](ov::Node*) {
            return false;
        });
        auto mat_mul = std::make_shared<ov::op::v0::MatMul>(params[0], weights_subgraph);
        return std::make_shared<ov::Model>(ov::OutputVector{mat_mul}, params, "MatmulWeightsDecompression");
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;

        const auto& [shape_params,
                     weights_precision,
                     activations_precision,
                     scale_precision,
                     transpose_weights,
                     decompression_sub,
                     decompression_multiply,
                     reshape_on_decompression,
                     extra_multiply,
                     param_weights,
                     dyn_quan_group_size,
                     abs_threshold_f16,
                     fp4_activations] = GetParam();

        init_input_shapes({shape_params.data_shape, {{}, {{shape_params.weights_shape}}}});

        inType = outType = activations_precision;

        const ov::element::Type scale_precision_to_use = scale_precision == ov::element::dynamic ? activations_precision : scale_precision;
        function = init_subgraph(inputDynamicShapes[0],
                                 shape_params.weights_shape,
                                 shape_params.weights_group_size,
                                 activations_precision,
                                 weights_precision,
                                 scale_precision_to_use,
                                 transpose_weights,
                                 decompression_multiply,
                                 decompression_sub,
                                 reshape_on_decompression,
                                 extra_multiply,
                                 param_weights);

        if (activations_precision == ov::element::f16) {
            abs_threshold = abs_threshold_f16;
        } else if (activations_precision == ov::element::bf16) {
            const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
            if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::BF16) == capabilities.end()) {
                GTEST_SKIP() << "Device does not support BF16";
            }
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
            abs_threshold = abs_threshold_f16;
        } else {
            abs_threshold = 1e-4f;
        }

        this->configuration.insert({ov::hint::dynamic_quantization_group_size(dyn_quan_group_size)});
        if (weights_precision == ov::element::f4e2m1) {
            // Internal options are not settable through the public API, only through the environment (prefix OV_)
            const auto env_name = std::string("OV_") + ov::intel_gpu::dynamic_quantization_fp4_activations.name();
            m_fp4_activations_env = std::make_unique<ov::test::utils::ScopedEnvVar>(env_name, fp4_activations ? "1" : "0");
        }
    }

    std::unique_ptr<ov::test::utils::ScopedEnvVar> m_fp4_activations_env;

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
          inputs.clear();
          const auto& model_inputs = function->inputs();
          for (size_t i = 0; i < model_inputs.size(); ++i) {
                const auto& model_input = model_inputs[i];
                ov::test::utils::InputGenerateData in_data;
                in_data.start_from = -1;
                in_data.range = 3;
                in_data.resolution = 10000;
                ov::Tensor tensor = ov::test::utils::create_and_fill_tensor(model_input.get_element_type(),
                    model_input.get_partial_shape().is_static() ? model_input.get_shape() : target_input_static_shapes[i],
                                                                            in_data);
                inputs.insert({model_input.get_node_shared_ptr(), tensor});
          }
    }

    bool has_hw_matmul() const {
        const auto caps = core->get_property(targetDevice, ov::device::capabilities);
        return std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::HW_MATMUL) != caps.end();
    }

    void validate() override {
        ov::test::SubgraphBaseTest::validate();
        const auto& test_param = GetParam();
        ov::element::Type weights_precision = std::get<1>(test_param);
        const auto runtime_model = compiledModel.get_runtime_model();
        for (const auto& n : runtime_model->get_ordered_ops()) {
            if (n->get_friendly_name() == "Compressed_weights") {
                ASSERT_EQ(n->get_output_element_type(0), weights_precision);
            }
        }
        // (mx)fp4 weights get (mx)fp8 activations unless the fp4 option is set; the suites run only where fp4 weights stay compressed (Xe3P+)
        if (weights_precision == ov::element::f4e2m1) {
            const bool fp4_activations = std::get<12>(test_param);
            const auto expected_type = fp4_activations ? ov::element::f4e2m1 : ov::element::f8e4m3;
            const bool is_mx = std::get<3>(test_param) == ov::element::f8e8m0;
            const auto dq_nodes = ov::test::GetNodesWithTypes(runtime_model, {"DynamicQuantize"});
            ASSERT_FALSE(dq_nodes.empty());
            for (const auto& n : dq_nodes) {
                EXPECT_EQ(n->get_output_element_type(0), expected_type);
                if (is_mx) {
                    EXPECT_EQ(n->get_rt_info().at("group_sizes").as<std::string>(), "1, 1, 32");
                }
            }
        }
        const auto& shape_params = std::get<0>(test_param);
        const bool param_weights = std::get<9>(test_param);
        if (!param_weights && shape_params.weights_group_size == 16) {
            const auto nodes = ov::test::GetNodesWithTypes(runtime_model, {"FullyConnected"});
            ASSERT_EQ(nodes.size(), 1u);
            // Constant inputs are omitted from the runtime graph; FC exposes its actual compressed weight type in rt_info.
            const auto& info = nodes.front()->get_rt_info();
            ASSERT_NE(info.find("weights_precision"), info.end());
            EXPECT_EQ(info.at("weights_precision").as<std::string>(), weights_precision.get_type_name());
        }
        if (!param_weights && shape_params.weights_group_size == 3 && (weights_precision == ov::element::i4 || weights_precision == ov::element::u4)) {
            const auto nodes = ov::test::GetNodesWithTypes(compiledModel.get_runtime_model(), {"FullyConnected"});
            ASSERT_EQ(nodes.size(), 1u);
            const auto implementation = nodes.front()->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
            EXPECT_NE(implementation.find("fully_connected_gpu_bfyx_ref"), std::string::npos) << implementation;
        }
        // u2 weights get int8 activations with per-channel or grouped scales, no or grouped zero points (groups of a multiple of 32)
        // and per-token groups, on Xe2 and Xe3
        // (IP versions 20 and 30) with oneDNN only
        if (weights_precision == ov::element::u2 && !param_weights) {
            const auto arch = core->get_property(targetDevice, ov::device::architecture);
#ifdef ENABLE_ONEDNN_FOR_GPU
            const auto pos = arch.find("arch=v");
            // 0 for an unknown format: no DynamicQuantize is then expected, so the eligible cases fail on Xe2 and Xe3
            const auto ip_major = pos == std::string::npos ? 0 : std::strtol(arch.c_str() + pos + 6, nullptr, 10);
            const bool grouped = shape_params.weights_group_size > 0 && shape_params.weights_group_size % 32 == 0;
            const auto zp_type = std::get<5>(test_param);
            const bool supported_zp = zp_type == ov::test::utils::DecompressionType::empty || (zp_type == ov::test::utils::DecompressionType::full && grouped);
            const bool supported_scale = grouped || shape_params.weights_group_size == -1;
            const bool per_token = std::get<10>(test_param) == std::numeric_limits<uint64_t>::max();
            const bool expect_dq = supported_scale && supported_zp && per_token && (ip_major == 20 || ip_major == 30);
#else
            const bool expect_dq = false;
#endif
            EXPECT_EQ(!ov::test::GetNodesWithTypes(runtime_model, {"DynamicQuantize"}).empty(), expect_dq) << arch;
        }
    }
};

TEST_P(MatmulWeightsDecompression, Inference) {
    const auto& [shape_params,
                 weights_precision,
                 activations_precision,
                 scale_precision,
                 transpose_weights,
                 decompression_sub,
                 decompression_multiply,
                 reshape_on_decompression,
                 extra_multiply,
                 param_weights,
                 dyn_quan_group_size,
                 abs_threshold_f16,
                 fp4_activations] = GetParam();
    // Sub-byte parameter weights need the non-transposed FC path which requires XMX
    if (param_weights && weights_precision.bitwidth() < 8) {
        if (weights_precision.bitwidth() < 4) {
            GTEST_SKIP() << "Compressed FC is not yet supported for parameter weights smaller than 4 bits.";
        }
        if (transpose_weights) {
            GTEST_SKIP() << "Sub-byte parameter weights with transposed layout need runtime transpose, which GPU can't do";
        }
        if (!has_hw_matmul()) {
            GTEST_SKIP() << "Non-transposed sub-byte parameter weights require XMX (HW_MATMUL capability)";
        }
    }
    run();
}

const std::vector<ov::element::Type> activations_precisions = {ov::element::f32, ov::element::f16};
const std::vector<ov::element::Type> weights_precisions = {ov::element::u8, ov::element::u4, ov::element::i4, ov::element::u3, ov::element::u2};
const std::vector<bool> transpose_weights = {true, false};
const std::vector<bool> param_weights = {true, false};
const std::vector<ShapeParams> input_shapes_basic = {
    {{{-1, -1, -1}, {{1, 4, 16}, {10, 16, 16}}}, {16, 32}},
    {{{}, {{1, 4, 16}}}, {16, 32}, 2ul},
    {{{}, {{1, 4, 16}}}, {1, 16, 32}},
    {{{}, {{1, 4, 48}}}, {48, 256}},
    {{{}, {{11, 339, 377}}}, {377, 335}}
};

const std::vector<ShapeParams> input_shapes_extra_multiply = {
    {{{}, {{1, 4, 2}}}, {2, 32}, 2ul},
    {{{}, {{1, 4, 16}}}, {1, 16, 32}},
};

const std::vector<ShapeParams> input_shapes_extra_multiply_non_trivial_batch_broadcast = {
    {{{}, {{1, 4, 16}}}, {16, 32}, 2ul},
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_basic,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_basic),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(activations_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::ValuesIn(transpose_weights),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(param_weights),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_extra_multiply,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_extra_multiply),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(activations_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(false),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(true),
                                            ::testing::ValuesIn(param_weights),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_extra_multiply_non_trivial_batch_broadcast_no_convert,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_extra_multiply_non_trivial_batch_broadcast),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(activations_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(false),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(true),
                                            ::testing::ValuesIn(param_weights),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

const std::vector<ShapeParams> input_shapes_corner_cases_basic = {
    {{{-1, -1, -1}, {{1, 4, 16}}}, {1, 16, 32}},
    {{{-1, -1, -1}, {{1, 4, 16}}}, {16, 32}},
    {{{-1, -1, 16}, {{1, 4, 16}}}, {16, 32}, 4},
    {{{-1, 16}, {{4, 16}}}, {16, 32}, 4},
};
const std::vector<ShapeParams> input_shapes_corner_cases_big = {
    {{{-1, -1, -1}, {{10, 40, 480}, {11, 40, 480}}}, {1, 480, 256}},
    {{{-1, -1, -1}, {{1, 1, 4096}}}, {4096, 4096}, 128},
    {{{-1, -1, -1}, {{1, 1, 4096}}}, {4096, 4096}},
    {{{-1, 4096}, {{1, 4096}}}, {4096, 4096}, 128},
};

const std::vector<ov::test::utils::DecompressionType> decompression_sub = {ov::test::utils::DecompressionType::full,
                                                                           ov::test::utils::DecompressionType::scalar,
                                                                           ov::test::utils::DecompressionType::empty};
const std::vector<ov::test::utils::DecompressionType> decompression_sub_no_full = {ov::test::utils::DecompressionType::scalar,
                                                                                   ov::test::utils::DecompressionType::empty};
const std::vector<ov::test::utils::DecompressionType> decompression_sub_no_scalar = {ov::test::utils::DecompressionType::full,
                                                                                     ov::test::utils::DecompressionType::empty};
const std::vector<bool> reshape_on_decompression = {true, false};

const std::vector<ShapeParams> input_shapes_grouped_scales = {
    {{{-1, 6}, {{1, 6}, {16, 6}, {2, 6}}}, {6, 8}, 3},
    {{{-1, 32}, {{1, 32}, {16, 32}, {2, 32}}}, {32, 8}, 16},
};
const std::vector<ShapeParams> input_shapes_grouped_zero_points = {
    {{{-1, 6}, {{1, 6}, {16, 6}, {2, 6}}}, {6, 8}, 3},
    {{{-1, -1, 6}, {{1, 1, 6}, {1, 16, 6}, {2, 2, 6}}}, {6, 8}, 3},
    {{{-1, 32}, {{1, 32}, {16, 32}, {2, 32}}}, {32, 8}, 16},
};
const std::vector<ov::element::Type> grouped_weights_precisions =
    {ov::element::i8, ov::element::u8, ov::element::i4, ov::element::u4, ov::element::u2, ov::element::u3};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_grouped_scales,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_grouped_scales),
                                            ::testing::ValuesIn(grouped_weights_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(0),
                                            ::testing::Values(0.001f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

// Scalar scales isolate the grouped zero-point boundary from the grouped scale boundary.
INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_grouped_zero_points,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_grouped_zero_points),
                                            ::testing::ValuesIn(grouped_weights_precisions),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::scalar),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(0),
                                            ::testing::Values(0.001f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_per_weight_zero_points,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, 32}, {{1, 32}, {16, 32}, {2, 32}}}, {32, 8}, 1}),
                                            ::testing::Values(ov::element::i4, ov::element::u4),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::scalar),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(0),
                                            ::testing::Values(0.001f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_corner_cases_basic,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_corner_cases_basic),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(activations_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::ValuesIn(transpose_weights),
                                            ::testing::ValuesIn(decompression_sub),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::ValuesIn(reshape_on_decompression),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(param_weights),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(MatMulCompressedWeights_corner_cases_big,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_corner_cases_big),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(activations_precisions),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::ValuesIn(transpose_weights),
                                            ::testing::ValuesIn(decompression_sub),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::ValuesIn(reshape_on_decompression),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(param_weights),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

// Grouped scales/zp of non-transposed sub-byte parameter weights: large K is needed for an error in the groups order to exceed the threshold
INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_non_transposed_param_weights_grouped,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, -1}, {{1, 1, 4096}}}, {4096, 512}, 128}),
                                            ::testing::Values(ov::element::u4, ov::element::i4),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(false),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(true),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

// per_tensor_zp=0 is not supported
// transpose_weights is not supported
// weight precision u4 is only supported
const std::vector<uint64_t> group_size = {128, 256, std::numeric_limits<int64_t>::max()};
INSTANTIATE_TEST_SUITE_P(
    smoke_MatMulCompressedWeights_dyn_quan,
    MatmulWeightsDecompression,
    ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 1024}, {{1024, 1, 1024}, {1, 1, 1024}, {1024, 1, 1024}}}, {1024, 1024}, 128}),  // shape
                       ::testing::Values(ov::element::u4),
                       ::testing::Values(ov::element::f16),
                       ::testing::Values(ov::element::f16),
                       ::testing::Values(false),
                       ::testing::ValuesIn(decompression_sub_no_full),
                       ::testing::Values(ov::test::utils::DecompressionType::full),
                       ::testing::Values(true),
                       ::testing::Values(false),
                       ::testing::Values(false),
                       ::testing::ValuesIn(group_size),
                       ::testing::Values(2.0f),  // Note: this is because of potential cldnn accuracy issue
                       ::testing::Values(false)),
    MatmulWeightsDecompression::get_test_case_name);

// u2: int8 activations with per-token groups only, and at run time only above 192 tokens. Groups of 8 (which oneDNN rejects)
// or 16 (no s8 kernel), a per-channel or a scalar zero point keep f16
const std::vector<ShapeParams> input_shapes_dyn_quan_u2 = {
    {{{-1, -1, 1024}, {{1024, 1, 1024}, {192, 1, 1024}, {1, 1, 1024}, {1024, 1, 1024}}}, {1024, 1024}, 128},
    {{{-1, -1, 1024}, {{1024, 1, 1024}, {1, 1, 1024}}}, {1024, 1024}, 8},
    {{{-1, -1, 1024}, {{1024, 1, 1024}, {1, 1, 1024}}}, {1024, 1024}, 16},
    {{{-1, -1, 1024}, {{1024, 1, 1024}, {1, 1, 1024}}}, {1024, 1024}},
};
INSTANTIATE_TEST_SUITE_P(
    smoke_MatMulCompressedWeights_dyn_quan_u2,
    MatmulWeightsDecompression,
    ::testing::Combine(::testing::ValuesIn(input_shapes_dyn_quan_u2),
                       ::testing::Values(ov::element::u2),
                       ::testing::Values(ov::element::f16),
                       ::testing::Values(ov::element::f16),
                       ::testing::Values(false, true),
                       ::testing::Values(ov::test::utils::DecompressionType::full,
                                         ov::test::utils::DecompressionType::scalar,
                                         ov::test::utils::DecompressionType::empty),
                       ::testing::Values(ov::test::utils::DecompressionType::full),
                       ::testing::Values(true),
                       ::testing::Values(false),
                       ::testing::Values(false),
                       ::testing::Values(128, std::numeric_limits<uint64_t>::max()),
                       ::testing::Values(2.0f),
                       ::testing::Values(false)),
    MatmulWeightsDecompression::get_test_case_name);

// Precomputed reduction is applied only to 8-bit weights, sub-byte weights check that it is skipped
INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_precomputed_reduction,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 1024}, {{1024, 1, 1024}}}, {1024, 1024}, 128}),  // shape
                                            ::testing::Values(ov::element::u8, ov::element::u4, ov::element::u3),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(decompression_sub_no_scalar),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(128),
                                            ::testing::Values(2.0f),  // Note: this is because of potential cldnn accuracy issue
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

// bf16 activations: dyn_quan runs for 1024 tokens and is skipped (keeping bf16) for a single token
INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_bf16,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 1024}, {{1024, 1, 1024}, {1, 1, 1024}, {1024, 1, 1024}}},
                                                                            {1024, 1024}, 128}),  // shape
                                            ::testing::Values(ov::element::u8, ov::element::u4),
                                            ::testing::Values(ov::element::bf16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(decompression_sub_no_scalar),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(128),
                                            ::testing::Values(4.0f)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_unaligned,     // dyn_quan is turned off because of innermost-shape
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::ValuesIn({ShapeParams{{{-1, -1, 1008}, {{1, 1, 1008}}}, {1008, 1024}, 1008}}),  // shape
                                            ::testing::Values(ov::element::u4),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(false),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(std::numeric_limits<int64_t>::max()),
                                            ::testing::Values(2.0f),  // Note: this is because of potential cldnn accuracy issue
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(
    smoke_MatMulCompressedWeights_dyn_quan_no_slm,
    MatmulWeightsDecompression,
    ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 1024}, {{2, 1, 1024}, {1, 1, 1024}, {2, 1, 1024}}}, {1024, 1}, 128}),  // shape
                       ::testing::Values(ov::element::u8),
                       ::testing::Values(ov::element::f16),
                       ::testing::Values(ov::element::f16),
                       ::testing::Values(false),
                       ::testing::ValuesIn(decompression_sub_no_full),
                       ::testing::Values(ov::test::utils::DecompressionType::full),
                       ::testing::Values(true),
                       ::testing::Values(false),
                       ::testing::Values(false),
                       ::testing::ValuesIn(group_size),
                       ::testing::Values(2.0f),  // Note: this is because of potential cldnn accuracy issue
                       ::testing::Values(false)),
    MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_3D_weight,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 32}, {{32, 128, 32}}}, {32, 32, 1024}, 32}),
                                            ::testing::Values(ov::element::u4),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(false),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(0),
                                            ::testing::Values(2.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_mxfp8,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 4096}, {{1, 1, 4096}, {8, 1, 4096}}}, {4096, 1024}, 32}),  // shape
                                            ::testing::ValuesIn({ov::element::f8e4m3, ov::element::f8e5m2}),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f8e8m0),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(32),
                                            ::testing::Values(2.5f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_fp8,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 128}, {{2, 1, 128}, {1, 1, 128}, {2, 1, 128}}}, {128, 16}, 128}),  // shape
                                            ::testing::ValuesIn({ov::element::f8e4m3, ov::element::f8e5m2}),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(std::vector<uint64_t>{32, 128, std::numeric_limits<uint64_t>::max()}),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_mxfp4,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 4096}, {{1, 1, 4096}, {8, 1, 4096}}}, {4096, 1024}, 32}),  // shape
                                            ::testing::ValuesIn({ov::element::f4e2m1}),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f8e8m0),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(32),
                                            ::testing::Values(3.0f),
                                            ::testing::Values(true)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_mxfp4_mxfp8,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 4096}, {{1, 1, 4096}, {8, 1, 4096}}}, {4096, 1024}, 32}),  // shape
                                            ::testing::ValuesIn({ov::element::f4e2m1}),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f8e8m0),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(std::vector<uint64_t>{32, std::numeric_limits<uint64_t>::max()}),
                                            ::testing::Values(3.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_fp4,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 128}, {{2, 1, 128}, {1, 1, 128}, {2, 1, 128}}}, {128, 16}, 128}),  // shape
                                            ::testing::ValuesIn({ov::element::f4e2m1}),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(std::vector<uint64_t>{32, 128, std::numeric_limits<uint64_t>::max()}),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(true)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_fp4_fp8,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 128}, {{2, 1, 128}, {1, 1, 128}, {2, 1, 128}}}, {128, 16}, 128}),  // shape
                                            ::testing::ValuesIn({ov::element::f4e2m1}),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(std::vector<uint64_t>{32, 128, std::numeric_limits<uint64_t>::max()}),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_scalar_wzp,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 1024}, {{1024, 1, 1024}}}, {1024, 1024}, 128}),
                                            ::testing::Values(ov::element::u4),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(false),
                                            ::testing::Values(ov::test::utils::DecompressionType::scalar),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(128),
                                            ::testing::Values(2.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_dyn_quan_precomputed_reduction_with_gs16,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{-1, -1, 128}, {{128, 1, 128}}}, {128, 128}, 16}),  // shape
                                            ::testing::Values(ov::element::u8),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(false),
                                            ::testing::ValuesIn(decompression_sub_no_scalar),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(128),
                                            ::testing::Values(2.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_input_4d,
                         MatmulWeightsDecompression,
                         ::testing::Combine(::testing::Values(ShapeParams{{{1, 1, -1, 2048}, {{1, 1, 2, 2048}}}, {2048, 512}, 32}),  // shape
                                            ::testing::Values(ov::element::u4),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(false),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);

// Compressed FC (Qwen3-8B q_proj prefill shape) followed by a Transpose, which runs as a separate OCL kernel
// reading the oneDNN gemm output on the same in-order queue without a host wait. A tail of the output channels can
// still be in the non-coherent L1 and the Transpose reads stale data.
// Needs a static shape and a non-oneDNN consumer: a oneDNN consumer or host read-back does not expose it.
class MatmulWeightsDecompressionWithConsumer : public MatmulWeightsDecompression {
protected:
    void SetUp() override {
        MatmulWeightsDecompression::SetUp();
        const auto mat_mul = function->get_results()[0]->input_value(0);
        const auto transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
        const auto transpose = std::make_shared<ov::op::v1::Transpose>(mat_mul, transpose_order);
        function = std::make_shared<ov::Model>(ov::OutputVector{transpose}, function->get_parameters(), "MatmulWeightsDecompressionWithConsumer");
    }
};

TEST_P(MatmulWeightsDecompressionWithConsumer, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_MatMulCompressedWeights_gemm_output_coherency,
                         MatmulWeightsDecompressionWithConsumer,
                         ::testing::Combine(::testing::Values(ShapeParams{{{}, {{1, 15, 4096}}}, {4096, 6144}, 128}),
                                            ::testing::ValuesIn({ov::element::u4, ov::element::u3}),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(0),
                                            ::testing::Values(1.0f),
                                            ::testing::Values(false)),
                         MatmulWeightsDecompression::get_test_case_name);
} // namespace
