// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <filesystem>
#include <utility>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {
using ov::test::InputShape;

bool supports_fp16(const ov::Core& core) {
    const auto capabilities = core.get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
    return std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) != capabilities.end();
}

bool has_f16_fc_weights(const ov::CompiledModel& compiled) {
    const auto nodes = ov::test::GetNodesWithTypes(compiled.get_runtime_model(), {"FullyConnected"});
    OPENVINO_ASSERT(nodes.size() == 1u, "Expected a single FullyConnected");
    const auto& info = nodes.front()->get_rt_info();
    const auto it = info.find("weights_precision");
    return it != info.end() && it->second.as<std::string>() == ov::element::f16.get_type_name();
}

using FCF16WeightsParams = std::tuple<InputShape,  // activations shape
                                      ov::Shape,   // weights shape
                                      bool>;       // transpose_b

// f16 weights decompressed to f32 for a MatMul in a model inferred with f32 precision.
class FCF16WeightsF32Inference : public testing::WithParamInterface<FCF16WeightsParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FCF16WeightsParams>& obj) {
        const auto& [input_shape, weights_shape, transpose_b] = obj.param;
        std::ostringstream result;
        result << "IS=" << ov::test::utils::partialShape2str({input_shape.first}) << "_TS=";
        for (const auto& shape : input_shape.second) {
            result << ov::test::utils::vec2str(shape) << "_";
        }
        result << "W=" << ov::test::utils::vec2str(weights_shape) << "_transpose_b=" << transpose_b;
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [input_shape, weights_shape, transpose_b] = GetParam();
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration[ov::hint::inference_precision.name()] = ov::element::f32.get_type_name();
        // The weights are f16, so the f32 reference only differs by the f32 accumulation order.
        abs_threshold = 1e-3;
        rel_threshold = 1e-3;

        init_input_shapes({input_shape});
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto weights_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, weights_shape, ov::test::utils::InputGenerateData(-1, 2, 1000, 1));
        auto weights = std::make_shared<ov::op::v0::Constant>(weights_tensor);
        auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input, convert, false, transpose_b);
        function = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input}, "FCF16WeightsF32Inference");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& input = function->input(0);
        inputs.insert(
            {input.get_node_shared_ptr(),
             ov::test::utils::create_and_fill_tensor(ov::element::f32, target_input_static_shapes[0], ov::test::utils::InputGenerateData(-1, 2, 1000, 1))});
    }

    void check_results() {
        const auto nodes = ov::test::GetNodesWithTypes(compiledModel.get_runtime_model(), {"FullyConnected"});
        ASSERT_EQ(nodes.size(), 1u);
        const auto& info = nodes.front()->get_rt_info();
        ASSERT_NE(info.find("weights_precision"), info.end());
        EXPECT_EQ(info.at("weights_precision").as<std::string>(), ov::element::f16.get_type_name());
    }
};

TEST_P(FCF16WeightsF32Inference, Inference) {
    if (!supports_fp16(*core)) {
        GTEST_SKIP() << "FP16 support is required";
    }
    configuration[ov::intel_gpu::hint::keep_fc_f16_weights.name()] = true;
    run();
    check_results();
}

const std::vector<InputShape> input_shapes = {
    {{-1, -1, 128}, {{1, 1, 128}, {1, 17, 128}, {1, 512, 128}, {1, 1, 128}}},
    {{2, 33, 128}, {{2, 33, 128}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_FCF16WeightsF32Inference,
                         FCF16WeightsF32Inference,
                         ::testing::Combine(::testing::ValuesIn(input_shapes), ::testing::Values(ov::Shape{96, 128}), ::testing::Values(true)),
                         FCF16WeightsF32Inference::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_FCF16WeightsF32Inference_NonTransposed,
                         FCF16WeightsF32Inference,
                         ::testing::Combine(::testing::ValuesIn(input_shapes), ::testing::Values(ov::Shape{128, 96}), ::testing::Values(false)),
                         FCF16WeightsF32Inference::getTestCaseName);

// Weights tied between the embedding Gather and the output MatMul, e.g. embed_tokens and lm_head of an LLM.
class FCF16TiedWeightsF32Inference : public testing::WithParamInterface<InputShape>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<InputShape>& obj) {
        std::ostringstream result;
        result << "IS=" << ov::test::utils::partialShape2str({obj.param.first}) << "_TS=";
        for (const auto& shape : obj.param.second) {
            result << ov::test::utils::vec2str(shape) << "_";
        }
        return result.str();
    }

protected:
    static constexpr size_t vocab_size = 96;

    std::string cache_dir;

    void TearDown() override {
        if (!cache_dir.empty()) {
            std::filesystem::remove_all(cache_dir);
        }
        SubgraphBaseTest::TearDown();
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration[ov::hint::inference_precision.name()] = ov::element::f32.get_type_name();
        abs_threshold = 1e-3;
        rel_threshold = 1e-3;

        init_input_shapes({GetParam()});
        auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, inputDynamicShapes[0]);
        auto weights_tensor =
            ov::test::utils::create_and_fill_tensor(ov::element::f16, ov::Shape{vocab_size, 128}, ov::test::utils::InputGenerateData(-1, 2, 1000, 1));
        auto weights = std::make_shared<ov::op::v0::Constant>(weights_tensor);
        auto convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
        auto embeddings = std::make_shared<ov::op::v8::Gather>(convert, ids, axis);
        auto logits = std::make_shared<ov::op::v0::MatMul>(embeddings, convert, false, true);
        function = std::make_shared<ov::Model>(ov::OutputVector{logits}, ov::ParameterVector{ids}, "FCF16TiedWeightsF32Inference");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& input = function->input(0);
        inputs.insert(
            {input.get_node_shared_ptr(),
             ov::test::utils::create_and_fill_tensor(ov::element::i64, target_input_static_shapes[0], ov::test::utils::InputGenerateData(0, vocab_size))});
    }

    void check_results() {
        const auto runtime_model = compiledModel.get_runtime_model();
        const auto fc_nodes = ov::test::GetNodesWithTypes(runtime_model, {"FullyConnected"});
        ASSERT_EQ(fc_nodes.size(), 1u);
        const auto& info = fc_nodes.front()->get_rt_info();
        ASSERT_NE(info.find("weights_precision"), info.end());
        EXPECT_EQ(info.at("weights_precision").as<std::string>(), ov::element::f16.get_type_name());
        // The Gather reads the same f16 weights instead of an f32 copy.
        const auto gather_nodes = ov::test::GetNodesWithTypes(runtime_model, {"Gather"});
        ASSERT_EQ(gather_nodes.size(), 1u);
        EXPECT_EQ(gather_nodes.front()->get_rt_info().at(ov::exec_model_info::RUNTIME_PRECISION).as<std::string>(), ov::element::f16.get_type_name());
    }
};

TEST_P(FCF16TiedWeightsF32Inference, Inference) {
    if (!supports_fp16(*core)) {
        GTEST_SKIP() << "FP16 support is required";
    }
    configuration[ov::intel_gpu::hint::keep_fc_f16_weights.name()] = true;
    run();
    check_results();
}

TEST_P(FCF16TiedWeightsF32Inference, OptInSeparatesCacheEntries) {
    if (!supports_fp16(*core)) {
        GTEST_SKIP() << "FP16 support is required";
    }
    cache_dir = ov::test::utils::generateTestFilePrefix() + "_fc_f16_cache";
    configuration.emplace(ov::cache_dir(cache_dir));
    for (const auto& [enabled, cached] : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}, std::pair{true, true}}) {
        auto config = configuration;
        config[ov::intel_gpu::hint::keep_fc_f16_weights.name()] = enabled;
        const auto compiled = core->compile_model(function, targetDevice, config);
        EXPECT_EQ(compiled.get_property(ov::loaded_from_cache), cached);
        EXPECT_EQ(compiled.get_property(ov::intel_gpu::hint::keep_fc_f16_weights), enabled);
        EXPECT_EQ(has_f16_fc_weights(compiled), enabled);
    }
}

TEST_P(FCF16TiedWeightsF32Inference, OptInFromRuntimeOptions) {
    if (!supports_fp16(*core)) {
        GTEST_SKIP() << "FP16 support is required";
    }
    function->set_rt_info(ov::AnyMap{{ov::intel_gpu::hint::keep_fc_f16_weights.name(), "YES"}}, "runtime_options");
    const auto compiled = core->compile_model(function, targetDevice, configuration);
    EXPECT_TRUE(compiled.get_property(ov::intel_gpu::hint::keep_fc_f16_weights));
    EXPECT_TRUE(has_f16_fc_weights(compiled));

    // An explicit user value overrides the model runtime options.
    auto config = configuration;
    config[ov::intel_gpu::hint::keep_fc_f16_weights.name()] = false;
    const auto disabled = core->compile_model(function, targetDevice, config);
    EXPECT_FALSE(disabled.get_property(ov::intel_gpu::hint::keep_fc_f16_weights));
    EXPECT_FALSE(has_f16_fc_weights(disabled));
}

INSTANTIATE_TEST_SUITE_P(smoke_FCF16TiedWeightsF32Inference,
                         FCF16TiedWeightsF32Inference,
                         ::testing::Values(InputShape{{-1, -1}, {{1, 1}, {1, 17}, {2, 5}}}),
                         FCF16TiedWeightsF32Inference::getTestCaseName);
}  // namespace
