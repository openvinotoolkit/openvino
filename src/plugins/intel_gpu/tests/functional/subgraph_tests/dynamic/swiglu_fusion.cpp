// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <sstream>

#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "scoped_environment_variable.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

#ifdef ENABLE_DEBUG_CAPS
#    include <cmath>

#    include "openvino/opsets/opset13.hpp"
#endif

namespace {
using ov::test::InputShape;

using SwiGLUFusionParams = std::tuple<std::vector<InputShape>,   // input shapes
                                             ov::element::Type>;        // input precision

class SwiGLUFusion : public testing::WithParamInterface<SwiGLUFusionParams>,
                            virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SwiGLUFusionParams>& obj) {
        const auto& [input_shapes, input_precision] = obj.param;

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
        return result.str();
    }

protected:
    std::shared_ptr<ov::Model> init_subgraph(std::vector<ov::PartialShape>& input_shapes,
                                             const ov::Shape& target_shape,
                                             const ov::element::Type input_precision) {
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(input_precision, input_shapes[0])};

        // VariadicSplit(X, axis, split_lengths) = Xw, Xv
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {48, -1});
        auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(params[0], axis_const, split_lengths_const);

        // Swish(Xw) = Xw * (1.0 + exp(-beta * Xw))
        auto swish = std::make_shared<ov::op::v4::Swish>(variadic_split->output(0));

        // Mul(Xw, Xv) = Swish(Xw) * Xv
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, variadic_split->output(1));

        return std::make_shared<ov::Model>(ov::OutputVector{mul}, params, "SwiGLUFusion");
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;

        const auto& [input_shapes, input_precision] = GetParam();

        init_input_shapes(input_shapes);

        inType = outType = input_precision;

        function = init_subgraph(inputDynamicShapes, targetStaticShapes.front().front(), input_precision);
    }
};

TEST_P(SwiGLUFusion, Inference) {
    run();
}

TEST_P(SwiGLUFusion, Inference_cached) {
    std::string cacheDirName = ov::test::utils::generateTestFilePrefix() + "_gpu_model_cache";
    {
        ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
        ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
        ov::test::utils::removeDir(cacheDirName);
        configuration.insert(ov::cache_dir(cacheDirName));
        compile_model();
    }
    {
        run();
        ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
        ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
        ov::test::utils::removeDir(cacheDirName);
    }
}

const std::vector<ov::element::Type> input_precisions = {ov::element::f32, ov::element::f16};

const std::vector<std::vector<InputShape>> input_shapes_dyn = {
    {{{-1, -1, 96}, {{20, 1, 96}}}},
    {{{-1, -1, -1}, {{1, 1, 96}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_SwiGLUFusion_basic,
                         SwiGLUFusion,
                         ::testing::Combine(::testing::ValuesIn(input_shapes_dyn),
                                            ::testing::ValuesIn(input_precisions)),
                         SwiGLUFusion::getTestCaseName);

TEST(MixedSwiGLUFusion, smoke_per_model_option_preserves_results) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 64});
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{128, 64}, {0.01F});
    auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(input, convert, false, true);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
    auto lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {64, -1});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(matmul, axis, lengths);
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0F});
    auto swish = std::make_shared<ov::op::v4::Swish>(split->output(0), beta);
    auto product = std::make_shared<ov::op::v1::Multiply>(swish, split->output(1));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{input});
    ov::Core core;
    std::vector<std::vector<float>> outputs;
    for (bool enabled : {false, true}) {
        for (bool hsm : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "enabled=" << enabled << " hsm=" << hsm);
            auto compiled = core.compile_model(model,
                                               ov::test::utils::DEVICE_GPU,
                                               ov::hint::inference_precision(ov::element::f32),
                                               ov::intel_gpu::enable_experimental_mixed_swiglu(enabled),
                                               ov::intel_gpu::export_hsm_format(hsm));
            auto request = compiled.create_infer_request();
            auto tensor = request.get_input_tensor();
            std::fill_n(tensor.data<float>(), tensor.get_size(), 0.5F);
            request.infer();
            auto result = request.get_output_tensor();
            ASSERT_EQ(result.get_size(), size_t{64});
            outputs.emplace_back(result.data<float>(), result.data<float>() + result.get_size());
            EXPECT_EQ(compiled.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu), enabled);

            std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
            compiled.export_model(blob);
            blob.seekg(0);
            auto imported = core.import_model(blob, ov::test::utils::DEVICE_GPU);
            EXPECT_EQ(imported.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu), enabled);
            auto imported_request = imported.create_infer_request();
            auto imported_input = imported_request.get_input_tensor();
            std::fill_n(imported_input.data<float>(), imported_input.get_size(), 0.5F);
            imported_request.infer();
            const auto imported_result = imported_request.get_output_tensor();
            ASSERT_EQ(imported_result.get_size(), outputs.back().size());
            for (size_t i = 0; i < outputs.back().size(); ++i) {
                EXPECT_FLOAT_EQ(imported_result.data<const float>()[i], outputs.back()[i]);
            }
            blob.clear();
            blob.seekg(0);
            EXPECT_THROW(core.import_model(blob, ov::test::utils::DEVICE_GPU, ov::intel_gpu::enable_experimental_mixed_swiglu(!enabled)), ov::Exception);
        }
    }
    for (const auto& output : outputs) {
        for (size_t i = 0; i < outputs[0].size(); ++i) {
            EXPECT_NEAR(outputs[0][i], output[i], 2e-4F);
        }
    }
}

TEST(MixedSwiGLUFusion, smoke_import_uses_blob_option_instead_of_gpu_wide_default) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});
    auto relu = std::make_shared<ov::op::v0::Relu>(input);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{input});
    for (bool enabled : {false, true}) {
        for (bool hsm : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "enabled=" << enabled << " hsm=" << hsm);
            ov::Core core;
            auto compiled = core.compile_model(model,
                                               ov::test::utils::DEVICE_GPU,
                                               ov::intel_gpu::enable_experimental_mixed_swiglu(enabled),
                                               ov::intel_gpu::export_hsm_format(hsm));
            std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
            compiled.export_model(blob);
            core.set_property(ov::test::utils::DEVICE_GPU, ov::intel_gpu::enable_experimental_mixed_swiglu(!enabled));

            blob.seekg(0);
            auto imported = core.import_model(blob, ov::test::utils::DEVICE_GPU);
            EXPECT_EQ(imported.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu), enabled);
            auto request = imported.create_infer_request();
            auto input_tensor = request.get_input_tensor();
            std::fill_n(input_tensor.data<float>(), input_tensor.get_size(), 0.5F);
            request.infer();
            const auto result = request.get_output_tensor();
            ASSERT_EQ(result.get_size(), size_t{16});
            for (size_t i = 0; i < result.get_size(); ++i) {
                EXPECT_FLOAT_EQ(result.data<const float>()[i], 0.5F);
            }

            blob.clear();
            blob.seekg(0);
            EXPECT_THROW(core.import_model(blob, ov::test::utils::DEVICE_GPU, ov::intel_gpu::enable_experimental_mixed_swiglu(!enabled)), ov::Exception);
            blob.clear();
            blob.seekg(0);
            auto explicitly_matching = core.import_model(blob, ov::test::utils::DEVICE_GPU, ov::intel_gpu::enable_experimental_mixed_swiglu(enabled));
            EXPECT_EQ(explicitly_matching.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu), enabled);
        }
    }
}

TEST(MixedSwiGLUFusion, smoke_ordinary_fc_does_not_report_weights_precision) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 64});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128, 64}, {0.01F});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weights, false, true);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
    ov::Core core;
    for (bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        auto compiled = core.compile_model(model,
                                           ov::test::utils::DEVICE_GPU,
                                           ov::hint::inference_precision(ov::element::f32),
                                           ov::intel_gpu::enable_experimental_mixed_swiglu(enabled));
        bool found_fc = false;
        for (const auto& node : compiled.get_runtime_model()->get_ordered_ops()) {
            const auto& info = node->get_rt_info();
            const auto type = info.find(ov::exec_model_info::LAYER_TYPE);
            if (type != info.end() && type->second.as<std::string>() == "FullyConnected") {
                found_fc = true;
                EXPECT_EQ(info.find("weights_precision"), info.end());
            }
        }
        EXPECT_TRUE(found_fc);
    }
}

#ifdef ENABLE_DEBUG_CAPS
TEST(MixedSwiGLUFullPipeline, smoke_DisabledBackendFusionKeepsHalfWeights) {
    namespace ops = ov::opset13;
    constexpr size_t width = 64;
    constexpr size_t outputs = 7;
    const ov::float16 weight{0.02F};
    auto input = std::make_shared<ops::Parameter>(ov::element::f32, ov::Shape{1, 1, width});
    auto weights = ops::Constant::create(ov::element::f16, ov::Shape{2 * outputs, width}, {weight});
    auto convert = std::make_shared<ops::Convert>(weights, ov::element::f32);
    auto matmul = std::make_shared<ops::MatMul>(input, convert, false, true);
    auto split = std::make_shared<ops::VariadicSplit>(matmul,
                                                      ops::Constant::create(ov::element::i64, ov::Shape{}, {-1}),
                                                      ops::Constant::create(ov::element::i64, ov::Shape{2}, {outputs, outputs}));
    auto product = std::make_shared<ops::Multiply>(std::make_shared<ops::Swish>(split->output(0)), split->output(1));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{input});
    ScopedEnvironmentVariable enable_fusion("OV_GPU_DISABLE_FC_SWIGLU_FUSION", "0");
    ov::Core core;
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32),
                            ov::intel_gpu::enable_experimental_mixed_swiglu(true),
                            ov::enable_profiling(true),
                            ov::num_streams(1)};
    auto fused = core.compile_model(model, "GPU", config);
    auto fused_request = fused.create_infer_request();
    std::fill_n(fused_request.get_input_tensor().data<float>(), width, 0.5F);
    fused_request.infer();
    const auto fused_profile = fused_request.get_profiling_info();
    if (std::none_of(fused_profile.begin(), fused_profile.end(), [](const ov::ProfilingInfo& info) {
            return info.status == ov::ProfilingInfo::Status::EXECUTED && info.exec_type.find("fully_connected_gpu_swiglu_mixed") != std::string::npos;
        })) {
        GTEST_SKIP() << "The device does not select the experimental mixed SwiGLU kernel";
    }

    ScopedEnvironmentVariable disable_fusion("OV_GPU_DISABLE_FC_SWIGLU_FUSION", "1");
    auto fallback = core.compile_model(model, "GPU", config);
    auto request = fallback.create_infer_request();
    std::fill_n(request.get_input_tensor().data<float>(), width, 0.5F);
    request.infer();

    bool executed_swiglu = false;
    for (const auto& info : request.get_profiling_info()) {
        if (info.status == ov::ProfilingInfo::Status::EXECUTED) {
            EXPECT_EQ(info.exec_type.find("fully_connected_gpu_swiglu_mixed"), std::string::npos);
            executed_swiglu |= info.exec_type.find("swiglu_gpu") != std::string::npos;
        }
    }
    EXPECT_TRUE(executed_swiglu);
    std::shared_ptr<ov::Node> fc;
    std::shared_ptr<ov::Node> swiglu;
    for (const auto& node : fallback.get_runtime_model()->get_ordered_ops()) {
        const auto& info = node->get_rt_info();
        const auto type = info.find(ov::exec_model_info::LAYER_TYPE);
        if (type != info.end() && type->second.as<std::string>() == "FullyConnected") {
            ASSERT_EQ(fc, nullptr);
            fc = node;
        } else if (type != info.end() && type->second.as<std::string>() == "swiglu") {
            ASSERT_EQ(swiglu, nullptr);
            swiglu = node;
        }
    }
    ASSERT_NE(fc, nullptr);
    ASSERT_NE(swiglu, nullptr);
    ASSERT_NE(fc->get_rt_info().find("weights_precision"), fc->get_rt_info().end());
    EXPECT_EQ(fc->get_rt_info().at("weights_precision").as<std::string>(), "f16");
    ASSERT_EQ(swiglu->get_input_size(), 1);
    EXPECT_EQ(swiglu->get_input_node_shared_ptr(0), fc);
    const float projection = static_cast<float>(weight) * 0.5F * width;
    const float expected = projection / (1.0F + std::exp(-projection)) * projection;
    auto result = request.get_output_tensor();
    ASSERT_EQ(result.get_size(), outputs);
    for (size_t i = 0; i < outputs; ++i) {
        EXPECT_NEAR(result.data<const float>()[i], expected, 2e-6F);
        EXPECT_NEAR(result.data<const float>()[i], fused_request.get_output_tensor().data<const float>()[i], 2e-6F);
    }
}
#endif
} // namespace
