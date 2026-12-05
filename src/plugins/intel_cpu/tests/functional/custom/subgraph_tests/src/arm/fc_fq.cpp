// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <tuple>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

// Exercise the integer FullyConnected fallback while retaining the bias after its scale.
using FCAndFQTestParams = std::tuple<InputShape, element::Type, std::string>;

class FCAndFQ : public testing::WithParamInterface<FCAndFQTestParams>,
                virtual public SubgraphBaseTest,
                public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCAndFQTestParams>& obj) {
        const auto& [inputShape, netPrecision, targetName] = obj.param;
        std::ostringstream results;
        results << "IS=" << inputShape << "_netPRC=" << netPrecision << "_targetDevice=" << targetName;
        return results.str();
    }

protected:
    static constexpr size_t inChannels = 64;
    static constexpr size_t outChannels = 32;

    void SetUp() override {
        const auto& [inputShape, netPrecision, targetName] = this->GetParam();
        abs_threshold = 1e-2f;
        targetDevice = targetName;
        init_input_shapes({inputShape});

        ov::ParameterVector input_params{std::make_shared<ov::op::v0::Parameter>(netPrecision, inputDynamicShapes[0])};

        // Signed activation range -> i8 activations.
        auto fq_before = ov::test::utils::make_fake_quantize(input_params[0],
                                                            netPrecision,
                                                            256,
                                                            {},
                                                            {-1.28f},
                                                            {1.27f},
                                                            {-1.28f},
                                                            {1.27f});

        // Constant i8 weights with the dequantization Convert+Multiply that LPT leaves behind.
        // Per-tensor weight dequantization keeps this test focused on bias placement.
        auto weights = ov::test::utils::make_constant(element::i8, ov::Shape{outChannels, inChannels});
        auto convert_weights = std::make_shared<op::v0::Convert>(weights, netPrecision);
        auto dequantized_weights =
            std::make_shared<op::v1::Multiply>(convert_weights,
                                               op::v0::Constant::create(netPrecision, {1, 1}, {0.015f}));

        // transpose_b == true -> weights are [outChannels, inChannels], i.e. a FullyConnected.
        std::shared_ptr<ov::Node> fqInput =
            std::make_shared<ov::op::v0::MatMul>(fq_before, dequantized_weights, false, true);

        // Keep a bias Add in the graph so the low-precision path exercises the quantized FC tail.
        auto bias = ov::test::utils::make_constant(element::f16, ov::Shape{1, outChannels});
        auto convert_bias = std::make_shared<op::v0::Convert>(bias, netPrecision);
        fqInput = std::make_shared<ov::op::v1::Add>(fqInput, convert_bias);

        // Signed output range exercises the quantized consumer after the f32-output FC fallback.
        auto fq_after =
            ov::test::utils::make_fake_quantize(fqInput, netPrecision, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});

        // Without a quantized consumer the output FakeQuantize is not fused and the FC dst stays
        // f32. Weights are tiny and uniform so a 1-LSB rounding difference is not amplified.
        auto tail_weights =
            op::v0::Constant::create(element::i8, ov::Shape{1, outChannels}, std::vector<int8_t>(outChannels, 1));
        auto tail_convert = std::make_shared<op::v0::Convert>(tail_weights, netPrecision);
        auto tail_dequantized =
            std::make_shared<op::v1::Multiply>(tail_convert,
                                               op::v0::Constant::create(netPrecision, {1, 1}, {0.01f}));
        auto tail = std::make_shared<ov::op::v0::MatMul>(fq_after, tail_dequantized, false, true);

        function = create_ov_model(netPrecision, input_params, tail, "FCAndFQ");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        // Model::inputs() returns by value; bind the vector, not an element of the temporary.
        const auto funcInputs = function->inputs();
        const auto& funcInput = funcInputs[0];
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = -1;
        in_data.range = 2;
        in_data.resolution = 256;
        auto tensor =
            ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[0], in_data);
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }

    void checkIntegerFullyConnectedWithF32Output() {
        const auto runtime_model = compiledModel.get_runtime_model();
        size_t expected_fc_count = 0;
        std::vector<std::string> observed_fc_paths;
        for (const auto& op : runtime_model->get_ops()) {
            const auto& rt = op->get_rt_info();
            if (rt.at(ov::exec_model_info::LAYER_TYPE).as<std::string>() != "FullyConnected") {
                continue;
            }
            const auto runtimePrecision = rt.at(ov::exec_model_info::RUNTIME_PRECISION).as<ov::element::Type>();
            const auto outputPrecision = rt.at(ov::exec_model_info::OUTPUT_PRECISIONS).as<ov::element::Type>();
            const auto implementation = rt.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
            const auto outputShape = op->get_output_partial_shape(0);
            std::ostringstream path;
            path << "shape " << outputShape << ", runtime precision " << runtimePrecision << ", output precision "
                 << outputPrecision << ", implementation " << implementation;
            observed_fc_paths.push_back(path.str());
            if (outputShape.rank().is_static() &&
                outputShape[outputShape.rank().get_length() - 1].is_static() &&
                outputShape[outputShape.rank().get_length() - 1].get_length() == outChannels &&
                runtimePrecision == element::i8 && outputPrecision == element::f32) {
                ++expected_fc_count;
            }
        }
        EXPECT_EQ(expected_fc_count, 1U)
            << "Expected the width-" << outChannels
            << " FullyConnected to use integer precision with an f32 output; observed FC paths: "
            << ov::test::utils::vec2str(observed_fc_paths);
    }
};

TEST_P(FCAndFQ, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    // This used to SIGSEGV in compile_model(), so completing run() is itself part of the check.
    run();

    checkIntegerFullyConnectedWithF32Output();
}

// On ARM variants where this functional graph cannot form a FullyConnected, the path assertion reports that directly.
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FCAndFQ);

namespace {

// 3D matches the [batch, tokens, hidden] shape of the transformer models that hit this.
std::vector<InputShape> inputShapes{
    {{}, {{16, 64}}},
    {{}, {{1, 16, 64}}},
    {{-1, -1, 64}, {{1, 16, 64}, {1, 32, 64}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCAndFQ_CPU,
                         FCAndFQ,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(element::f32),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         FCAndFQ::getTestCaseName);

TEST(CPUArmFCBiasFallback, FractionalAndIntegralNormalizedBiasMatchQDQReference) {
    auto make_model = [](const std::vector<int32_t>& bias_values, const std::vector<float>& weight_scales) {
        auto input = std::make_shared<op::v0::Parameter>(element::i8, Shape{2, 4});
        auto input_f32 = std::make_shared<op::v0::Convert>(input, element::f32);
        auto dequantized_input = std::make_shared<op::v1::Multiply>(
            input_f32,
            op::v0::Constant::create(element::f32, Shape{}, {0.5f}));

        auto weights = op::v0::Constant::create(element::i8,
                                                Shape{4, 4},
                                                std::vector<int8_t>{1, 0, 0, 0, 0, 1, 0, 0,
                                                                    0, 0, 1, 0, 0, 0, 0, 1});
        auto weights_f32 = std::make_shared<op::v0::Convert>(weights, element::f32);
        const auto weight_scale_shape = weight_scales.size() == 1 ? Shape{} : Shape{1, 4};
        auto dequantized_weights = std::make_shared<op::v1::Multiply>(
            weights_f32,
            op::v0::Constant::create(element::f32, weight_scale_shape, weight_scales));

        auto matmul = std::make_shared<op::v0::MatMul>(dequantized_input, dequantized_weights, false, false);
        auto bias = op::v0::Constant::create(element::i32, Shape{4}, bias_values);
        auto bias_f32 = std::make_shared<op::v0::Convert>(bias, element::f32);
        auto dequantized_bias = std::make_shared<op::v1::Multiply>(
            bias_f32,
            op::v0::Constant::create(element::f32, Shape{4}, {0.125f, 0.125f, 0.125f, 0.125f}));
        auto gemm = std::make_shared<op::v1::Add>(matmul, dequantized_bias);
        auto fq = ov::test::utils::make_fake_quantize(gemm,
                                                      element::f32,
                                                      256,
                                                      {},
                                                      {-16.0f},
                                                      {15.875f},
                                                      {-128.0f},
                                                      {127.0f});
        auto output = std::make_shared<op::v0::Convert>(fq, element::i8);
        return std::make_shared<Model>(OutputVector{output}, ParameterVector{input});
    };

    const std::vector<std::vector<int8_t>> input_values{{1, 1, 1, 1, 1, 1, 1, 1},
                                                        {1, 2, 1, 2, 2, 1, 2, 1}};
    const std::vector<std::vector<int8_t>> expected_fractional_per_channel{{3, 6, 10, 16, 3, 6, 10, 16},
                                                                           {3, 8, 10, 24, 4, 6, 14, 16}};
    const std::vector<std::vector<int8_t>> expected_fractional_per_tensor{{4, 6, 8, 10, 4, 6, 8, 10},
                                                                          {4, 8, 8, 12, 6, 6, 10, 10}};
    const std::vector<std::vector<int8_t>> expected_integral{{3, 6, 12, 24, 3, 6, 12, 24},
                                                             {3, 8, 12, 32, 4, 6, 16, 24}};

    ov::Core core;
    using FunctionalCase = std::tuple<std::vector<int32_t>, std::vector<float>, std::vector<std::vector<int8_t>>>;
    const std::vector<FunctionalCase> cases{{{2, 4, 6, 8}, {0.25f, 0.5f, 1.0f, 2.0f}, expected_fractional_per_channel},
                                             {{2, 4, 6, 8}, {0.5f}, expected_fractional_per_tensor},
                                             {{2, 4, 8, 16}, {0.25f, 0.5f, 1.0f, 2.0f}, expected_integral}};
    for (const auto& [bias_values, weight_scales, expected] : cases) {
        const auto model = make_model(bias_values, weight_scales);
        auto reference = core.compile_model(model, ov::test::utils::DEVICE_CPU, {{"LP_TRANSFORMS_MODE", false}});
        auto optimized = core.compile_model(model, ov::test::utils::DEVICE_CPU, {{"LP_TRANSFORMS_MODE", true}});
        for (size_t i = 0; i < input_values.size(); ++i) {
            Tensor input(element::i8, Shape{2, 4}, const_cast<int8_t*>(input_values[i].data()));
            auto reference_request = reference.create_infer_request();
            reference_request.set_input_tensor(input);
            reference_request.infer();
            auto optimized_request = optimized.create_infer_request();
            optimized_request.set_input_tensor(input);
            optimized_request.infer();

            const auto reference_output = reference_request.get_output_tensor();
            const auto optimized_output = optimized_request.get_output_tensor();
            ASSERT_EQ(reference_output.get_shape(), (Shape{2, 4}));
            ASSERT_EQ(optimized_output.get_shape(), (Shape{2, 4}));
            for (size_t j = 0; j < expected[i].size(); ++j) {
                EXPECT_EQ(reference_output.data<const int8_t>()[j], expected[i][j]);
                EXPECT_EQ(optimized_output.data<const int8_t>()[j], expected[i][j]);
            }
        }

        bool found_expected_fc = false;
        for (const auto& node : optimized.get_runtime_model()->get_ordered_ops()) {
            const auto& info = node->get_rt_info();
            const auto layer = info.find(ov::exec_model_info::LAYER_TYPE);
            if (layer == info.end() || layer->second.as<std::string>() != "FullyConnected") {
                continue;
            }
            const auto runtime_precision = info.at(ov::exec_model_info::RUNTIME_PRECISION).as<element::Type>();
            const auto output_precision = info.at(ov::exec_model_info::OUTPUT_PRECISIONS).as<element::Type>();
            found_expected_fc |= runtime_precision == element::i8 && output_precision == element::f32;
        }
        EXPECT_TRUE(found_expected_fc)
            << "Expected integer FullyConnected execution to retain an f32 output for bias-after-scale semantics";
    }
}

TEST(CPUArmFCBiasReassociation, FakeQuantizeBoundaryPreservesBiasAfterScale) {
    constexpr size_t reduction_size = 1021;
    auto input = std::make_shared<op::v0::Parameter>(element::i8, Shape{1, reduction_size});
    auto input_f32 = std::make_shared<op::v0::Convert>(input, element::f32);
    auto dequantized_input = std::make_shared<op::v1::Multiply>(
        input_f32,
        op::v0::Constant::create(element::f32, Shape{}, {1.0f}));

    std::vector<int8_t> weight_values(reduction_size * 64, 0);
    for (size_t i = 0; i < reduction_size; ++i) {
        weight_values[i * 64] = 1;
    }
    auto weights = op::v0::Constant::create(element::i8, Shape{reduction_size, 64}, weight_values);
    auto weights_f32 = std::make_shared<op::v0::Convert>(weights, element::f32);
    const float scale = 1.1f;
    auto dequantized_weights = std::make_shared<op::v1::Multiply>(
        weights_f32,
        op::v0::Constant::create(element::f32, Shape{}, {1.0f}));
    auto matmul = std::make_shared<op::v0::MatMul>(dequantized_input, dequantized_weights, false, false);
    auto scaled_matmul = std::make_shared<op::v1::Multiply>(
        matmul,
        op::v0::Constant::create(element::f32, Shape{}, {scale}));
    // For channel 0, x=-99999 and candidate=100000. In f32,
    // f32(f32(x * 1.1f) + 110000.0f) == 1.09375f, while
    // f32(f32(x + 100000) * 1.1f) == 1.1000000238418579f.
    // Keep the boundary bias on channel 0; the other channels remain below the FQ lower bound.
    std::vector<float> bias_values(64, 0.0f);
    bias_values[0] = 110000.0f;
    auto bias = op::v0::Constant::create(element::f32, Shape{64}, bias_values);
    auto biased = std::make_shared<op::v1::Add>(scaled_matmul, bias);
    auto fq = std::make_shared<op::v0::FakeQuantize>(
        biased,
        op::v0::Constant::create(element::f32, Shape{}, {1.09375f}),
        op::v0::Constant::create(element::f32, Shape{}, {1.10000002384185791015625f}),
        op::v0::Constant::create(element::f32, Shape{}, {0.0f}),
        op::v0::Constant::create(element::f32, Shape{}, {127.0f}),
        256);
    auto output = std::make_shared<op::v0::Convert>(fq, element::i8);
    auto model = std::make_shared<Model>(OutputVector{output}, ParameterVector{input});

    ov::Core core;
    auto reference = core.compile_model(model, ov::test::utils::DEVICE_CPU, {{"LP_TRANSFORMS_MODE", false}});
    auto optimized = core.compile_model(model, ov::test::utils::DEVICE_CPU, {{"LP_TRANSFORMS_MODE", true}});
    std::vector<int8_t> input_values(reduction_size, -98);
    input_values.back() = -39;
    Tensor tensor(element::i8, Shape{1, reduction_size}, input_values.data());

    auto reference_request = reference.create_infer_request();
    reference_request.set_input_tensor(tensor);
    reference_request.infer();
    auto optimized_request = optimized.create_infer_request();
    optimized_request.set_input_tensor(tensor);
    optimized_request.infer();

    const auto reference_output = reference_request.get_output_tensor();
    const auto optimized_output = optimized_request.get_output_tensor();
    ASSERT_EQ(reference_output.get_shape(), (Shape{1, 64}));
    ASSERT_EQ(optimized_output.get_shape(), (Shape{1, 64}));
    for (size_t i = 0; i < 64; ++i) {
        const int8_t expected = 0;
        EXPECT_EQ(reference_output.data<const int8_t>()[i], expected);
        EXPECT_EQ(optimized_output.data<const int8_t>()[i], expected);
    }

    bool found_f32_output_fc = false;
    for (const auto& node : optimized.get_runtime_model()->get_ordered_ops()) {
        const auto& info = node->get_rt_info();
        const auto layer = info.find(ov::exec_model_info::LAYER_TYPE);
        if (layer == info.end() || layer->second.as<std::string>() != "FullyConnected") {
            continue;
        }
        found_f32_output_fc |= info.at(ov::exec_model_info::RUNTIME_PRECISION).as<element::Type>() == element::i8 &&
                               info.at(ov::exec_model_info::OUTPUT_PRECISIONS).as<element::Type>() == element::f32;
    }
    EXPECT_TRUE(found_f32_output_fc)
        << "Expected integer FC accumulation with an f32 output so bias remains after scaling";
}

}  // namespace
}  // namespace test
}  // namespace ov
