// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "ov_ops/rms.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace {
using ov::test::InputShape;

/*
 *           Input(F32) Const(F32)
 *              |  \     /
 *              |  Power(F32) Const(I64)
 *              |      \       /
 *              |   ReduceMean(F32)
 *              |       |  Const(F32)
 *              |       |  /
 *              |      Add(F32)
 *              |       |
 *              |     Sqrt(F32) Const(F32)
 *              |       |      /
 *              |    Divide(F32)
 *              |      /
 *  Const(F32) Multiply(F32)
 *         \    |
 *         Multiply(F32)
 *              |
 *          Convert(F16)
 */
using RMSNormDecompositionParams = std::tuple<std::vector<InputShape>,             // input shapes
                                              ov::element::Type,                   // input precision
                                              ov::Shape>;                          // gamma shape; empty uses the last-axis shape

class RMSNormDecomposition : public testing::WithParamInterface<RMSNormDecompositionParams>,
                             virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RMSNormDecompositionParams>& obj) {
        const auto& [input_shapes, input_precision, gamma_shape] = obj.param;

        std::ostringstream result;
        result << "IS=(";
        for (const auto& shape : input_shapes) {
            result << ov::test::utils::partialShape2str({shape.first}) << "_";
        }
        result << ")_TS=";
        for (const auto& shape : input_shapes) {
            result << "(";
            if (!shape.second.empty()) {
                auto itr = shape.second.begin();
                do {
                    result << ov::test::utils::vec2str(*itr);
                } while (++itr != shape.second.end() && result << "_");
            }
            result << ")_";
        }
        result << "input_precision=" << input_precision;
        if (!gamma_shape.empty()) {
            result << "_gamma_shape=" << ov::test::utils::vec2str(gamma_shape);
        }
        return result.str();
    }

protected:
    std::shared_ptr<ov::Model> init_subgraph(std::vector<ov::PartialShape>& input_shapes,
                                             const ov::Shape& target_shape,
                                             const ov::element::Type input_precision,
                                             const ov::Shape& gamma_shape) {
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(input_precision, input_shapes[0])};

        // x^2
        auto power_const = ov::op::v0::Constant::create(input_precision, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(params[0], power_const);

        // ReduceMean(x^2,axes)
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);

        // ReduceMean(x^2,axes)+eps
        auto eps = ov::op::v0::Constant::create(input_precision, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);

        // Sqrt(ReduceMean(x^2,axes)+eps)
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);

        // 1/Sqrt(ReduceMean(x^2,axes)+eps)
        auto div_const = ov::op::v0::Constant::create(input_precision, {}, {1});
        auto div = std::make_shared<ov::op::v1::Divide>(div_const, sqrt);

        // x * 1/Sqrt(ReduceMean(x^2,axes)+eps)
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(params[0], div);

        // x * 1/Sqrt(ReduceMean(x^2,axes)+eps) * gamma
        auto dim = *target_shape.rbegin();

        auto tensor = ov::test::utils::create_and_fill_tensor(
            input_precision,
            gamma_shape.empty() ? ov::Shape{dim} : gamma_shape);
        auto gamma = std::make_shared<ov::op::v0::Constant>(tensor);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);

        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        return std::make_shared<ov::Model>(ov::OutputVector{comp}, params, "RMSNormDecomposition");
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;

        const auto& [input_shapes, input_precision, gamma_shape] = GetParam();

        init_input_shapes(input_shapes);

        inType = outType = input_precision;

        if (!gamma_shape.empty()) {
            rel_threshold = 1e-3f;
        }

        function = init_subgraph(inputDynamicShapes, targetStaticShapes.front().front(), input_precision, gamma_shape);
    }
};

TEST_P(RMSNormDecomposition, Inference) {
    run();
}

TEST_P(RMSNormDecomposition, Inference_cached) {
    std::string cacheDirName = ov::test::utils::generateTestFilePrefix() + "_gpu_model_cache";
    {
        ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
        ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
        ov::test::utils::removeDir(cacheDirName);
        core->set_property(ov::cache_dir(cacheDirName));
        compile_model();
    }
    {
        run();
        ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
        ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
        ov::test::utils::removeDir(cacheDirName);
    }
}

TEST(GemmaRMSGatherOverflow, KeepsResidualValuesFinite) {
    auto core = ov::test::utils::PluginCache::get().core();
    const auto input_shape = ov::Shape{1, 1, 2, 4};
    auto previous_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto residual_input_1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto residual_input_2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto attention_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 2, 4});

    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.0f});
    auto previous_rms = std::make_shared<ov::op::internal::RMS>(previous_input, scale, 1e-5);
    auto previous_add = std::make_shared<ov::op::v1::Add>(residual_input_1, residual_input_2);
    auto previous_residual_add = std::make_shared<ov::op::v1::Add>(previous_rms, previous_add);

    auto data_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {2, 4});
    auto data_reshape = std::make_shared<ov::op::v1::Reshape>(previous_residual_add, data_shape, false);
    auto indices = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1, 2}, {0, 1});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(data_reshape, indices, axis);
    gather->set_friendly_name("gemma_gather");

    auto unsqueeze_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto gather_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(gather, unsqueeze_axis);

    auto attention_rms = std::make_shared<ov::op::internal::RMS>(attention_input, scale, 1e-5);
    auto final_add = std::make_shared<ov::op::v1::Add>(attention_rms, gather_unsqueeze);
    auto final_rms = std::make_shared<ov::op::internal::RMS>(final_add, scale, 1e-5);
    final_rms->set_friendly_name("gemma_final_rms");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{final_rms},
                                             ov::ParameterVector{previous_input,
                                                                 residual_input_1,
                                                                 residual_input_2,
                                                                 attention_input});

    auto fp32_reference_model = model->clone();
    auto compiled_model = core->compile_model(model,
                                              ov::test::utils::DEVICE_GPU,
                                              ov::hint::inference_precision(ov::element::f16));
    auto fp32_reference = core->compile_model(fp32_reference_model,
                                              ov::test::utils::DEVICE_GPU,
                                              ov::hint::inference_precision(ov::element::f32));
    const std::vector<ov::Shape> input_shapes = {input_shape, input_shape, input_shape, {1, 1, 2, 4}};
    const std::vector<std::vector<float>> input_values = {
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
        {40000.0f, 35000.0f, 42000.0f, 30000.0f, 39000.0f, 37000.0f, 31000.0f, 45000.0f},
        {30000.0f, 32000.0f, 25000.0f, 36000.0f, 27000.0f, 29000.0f, 35000.0f, 21000.0f},
        {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f}
    };
    std::vector<ov::Tensor> inputs;
    for (size_t input_idx = 0; input_idx < input_shapes.size(); ++input_idx) {
        inputs.emplace_back(ov::element::f32, input_shapes[input_idx]);
        std::copy(input_values[input_idx].begin(), input_values[input_idx].end(), inputs.back().data<float>());
    }

    auto infer = [&inputs](ov::CompiledModel& compiled) {
        auto request = compiled.create_infer_request();
        for (size_t input_idx = 0; input_idx < inputs.size(); ++input_idx) {
            request.set_input_tensor(input_idx, inputs[input_idx]);
        }
        request.infer();
        const auto output = request.get_output_tensor();
        return std::vector<float>(output.data<const float>(), output.data<const float>() + output.get_size());
    };

    const auto reference_output = infer(fp32_reference);
    const auto output = infer(compiled_model);
    ASSERT_EQ(output.size(), reference_output.size());
    for (size_t idx = 0; idx < output.size(); ++idx) {
        ASSERT_TRUE(std::isfinite(reference_output[idx])) << "Non-finite FP32 reference output at " << idx;
        ASSERT_TRUE(std::isfinite(output[idx])) << "Non-finite FP16-hinted output at " << idx;
        EXPECT_NEAR(output[idx], reference_output[idx], 1e-4f) << "Mismatch at " << idx;
    }

    const auto runtime_model = compiled_model.get_runtime_model();
    std::shared_ptr<ov::Node> runtime_gather;
    std::shared_ptr<ov::Node> runtime_final_rms;
    for (const auto& node : runtime_model->get_ordered_ops()) {
        if (node->get_friendly_name() == "gemma_gather") {
            runtime_gather = node;
        } else if (node->get_friendly_name() == "gemma_final_rms") {
            runtime_final_rms = node;
        }
    }
    ASSERT_NE(runtime_gather, nullptr);
    ASSERT_NE(runtime_final_rms, nullptr);
    EXPECT_EQ(runtime_gather->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(runtime_gather->get_output_element_type(0), ov::element::f32);
    EXPECT_EQ(runtime_final_rms->get_input_element_type(0), ov::element::f32);
}

const std::vector<ov::element::Type> input_precisions = {ov::element::f32, ov::element::f16};

const std::vector<std::vector<InputShape>> input_shapes_basic = {
    {{{-1, -1, 96}, {{1, 4, 96}}}},
    {{{-1, -1, -1}, {{1, 2, 16}}}},
    {{{}, {{1, 2, 6}}}},
    {{{}, {{1, 2, 18}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_RMSNormDecomposition_basic,
                         RMSNormDecomposition,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_basic),
                                            ::testing::ValuesIn(input_precisions),
                                            ::testing::Values(ov::Shape{})),
                         RMSNormDecomposition::getTestCaseName);

const std::vector<std::vector<InputShape>> input_shapes_grouped_gamma = {
    {{{1, -1, 2, 2}, {{1, 2, 2, 2}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_RMSNormDecomposition_grouped_gamma,
                         RMSNormDecomposition,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_grouped_gamma),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::Shape{1, 1, 2, 2})),
                         RMSNormDecomposition::getTestCaseName);
} // namespace
