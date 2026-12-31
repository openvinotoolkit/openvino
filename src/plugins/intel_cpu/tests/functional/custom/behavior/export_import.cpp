// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-corer: Apache-2.0
//

#include "openvino/runtime/core.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "common_test_utils/test_common.hpp"
#include "common_test_utils/node_builders/eltwise.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "openvino/opsets/opset9_decl.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/opsets/opset9_decl.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {

using PropertiesParams = std::tuple<std::string, std::vector<ov::AnyMap>>;

class ExportOptimalNumStreams : public ::testing::TestWithParam<PropertiesParams> {};

std::shared_ptr<ov::Model> MakeMatMulModel() {
    const ov::Shape input_shape = {1, 4096};

    ov::ParameterVector params {std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape(input_shape))};
    auto matmul_const = ov::test::utils::make_constant(ov::element::f32, {4096, 1024});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(params[0], matmul_const);

    auto add_const = ov::test::utils::make_constant(ov::element::f32, {1, 1024});
    auto add = ov::test::utils::make_eltwise(matmul, add_const, ov::test::utils::EltwiseTypes::ADD);
    auto softmax = std::make_shared<ov::opset9::Softmax>(add);

    ov::OutputVector results{softmax};
    return std::make_shared<ov::Model>(results, params, "MatMulModel");
}

TEST_P(ExportOptimalNumStreams, OptimalNumStreams) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    auto original_model = MakeMatMulModel();
    ov::Core core;
    const auto& [device_name, properties] = GetParam();
    auto original_properties_input = properties[0];
    auto new_properties_input = properties[1];

    auto GetProperties = [&](ov::CompiledModel& network) {
        std::vector<std::string> properties;
        properties.push_back(network.get_property(ov::hint::performance_mode.name()).as<std::string>());
        properties.push_back(network.get_property(ov::num_streams.name()).as<std::string>());
        properties.push_back(network.get_property(ov::hint::scheduling_core_type.name()).as<std::string>());
        properties.push_back(network.get_property(ov::hint::enable_hyper_threading.name()).as<std::string>());
        properties.push_back(network.get_property(ov::hint::enable_cpu_pinning.name()).as<std::string>());
        properties.push_back(network.get_property(ov::inference_num_threads.name()).as<std::string>());
        properties.push_back(network.get_property(ov::hint::num_requests.name()).as<std::string>());
        return properties;
    };

    auto original_network = core.compile_model(original_model, device_name, original_properties_input);
    auto original_properties_output = GetProperties(original_network);

    auto new_network = core.compile_model(original_model, device_name, new_properties_input);
    auto new_properties_output = GetProperties(new_network);

    std::stringstream exported_model;
    original_network.export_model(exported_model);

    // import_model with original config can create the same multi_thread setting as compile_model
    {
        std::stringstream ss(exported_model.str());
        auto imported_network = core.import_model(ss, device_name, original_properties_input);
        auto imported_properties_output = GetProperties(imported_network);

        EXPECT_EQ(original_properties_output[0], imported_properties_output[0]);
        EXPECT_EQ(original_properties_output[1], imported_properties_output[1]);
        EXPECT_EQ(original_properties_output[2], imported_properties_output[2]);
        EXPECT_EQ(original_properties_output[3], imported_properties_output[3]);
        EXPECT_EQ(original_properties_output[4], imported_properties_output[4]);
        EXPECT_EQ(original_properties_output[5], imported_properties_output[5]);
        EXPECT_EQ(original_properties_output[6], imported_properties_output[6]);
    }

    // import_model with new properties can create the same multi_thread setting as compile_model with new properties
    {
        std::stringstream ss(exported_model.str());
        auto imported_network = core.import_model(ss, device_name, new_properties_input);
        auto imported_properties_output = GetProperties(imported_network);

        EXPECT_EQ(new_properties_output[0], imported_properties_output[0]);
        EXPECT_EQ(new_properties_output[1], imported_properties_output[1]);
        EXPECT_EQ(new_properties_output[2], imported_properties_output[2]);
        EXPECT_EQ(new_properties_output[3], imported_properties_output[3]);
        EXPECT_EQ(new_properties_output[4], imported_properties_output[4]);
        EXPECT_EQ(new_properties_output[5], imported_properties_output[5]);
        EXPECT_EQ(new_properties_output[6], imported_properties_output[6]);
    }
}

const std::vector<ov::AnyMap> testing_property_for_streams = {{ov::num_streams(1)}, {ov::num_streams(2)}};

const std::vector<ov::AnyMap> testing_property_for_threads = {{ov::inference_num_threads(1)},
                                                              {ov::inference_num_threads(4)}};

const std::vector<ov::AnyMap> testing_property_for_performance_mode = {
    {ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT)},
    {ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)}};

const std::vector<ov::AnyMap> testing_property_for_scheduling_core_type = {
    {ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::ANY_CORE)},
    {ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::PCORE_ONLY)},
    {ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::ECORE_ONLY)}};

const std::vector<ov::AnyMap> testing_property_for_enable_hyper_threading = {{ov::hint::enable_hyper_threading(true)},
                                                                             {ov::hint::enable_hyper_threading(false)}};

const std::vector<ov::AnyMap> testing_property_for_enable_cpu_pinning = {{ov::hint::enable_cpu_pinning(true)},
                                                                         {ov::hint::enable_cpu_pinning(false)}};

INSTANTIATE_TEST_SUITE_P(smoke_ExportImportTest,
                        ExportOptimalNumStreams,
                        ::testing::Combine(::testing::Values(std::string("CPU")),
                                           ::testing::Values(testing_property_for_streams,
                                                             testing_property_for_threads,
                                                             testing_property_for_performance_mode,
                                                             testing_property_for_scheduling_core_type,
                                                             testing_property_for_enable_hyper_threading,
                                                             testing_property_for_enable_cpu_pinning)));

// A stateful SDPA is fused with its KV cache into a plugin operation, which has to survive export and import.
// The parameter tells whether the inputs come as [B, L, H, S] and are transposed to [B, H, L, S] before the SDPA.
class ExportImportStatefulSDPA : public ::testing::TestWithParam<bool> {
protected:
    static constexpr size_t heads = 4;
    static constexpr size_t head_size = 16;

    static std::shared_ptr<ov::Model> make_model(bool transposed) {
        const auto type = ov::element::f32;
        const auto H = static_cast<int64_t>(heads);
        const auto S = static_cast<int64_t>(head_size);
        const auto shape = transposed ? ov::PartialShape{-1, -1, H, S} : ov::PartialShape{-1, H, -1, S};
        const int64_t length_axis = transposed ? 1 : 2;

        ov::ParameterVector params;
        auto add_param = [&](const std::string& name, ov::element::Type param_type, const ov::PartialShape& ps) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(param_type, ps));
            params.back()->output(0).set_names({name});
            return params.back();
        };
        const auto q = add_param("q", type, shape);
        const auto k = add_param("k", type, shape);
        const auto v = add_param("v", type, shape);
        const auto init = add_param("init", type, shape);
        const auto beam_idx = add_param("beam_idx", ov::element::i32, ov::PartialShape{-1});

        ov::SinkVector sinks;
        auto add_cache = [&](const ov::Output<ov::Node>& current, const std::string& name) {
            const auto variable =
                std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, type, name});
            const auto past = std::make_shared<ov::op::v6::ReadValue>(init, variable);
            const auto axis = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
            const auto gather = std::make_shared<ov::op::v8::Gather>(past, beam_idx, axis);
            const auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather, current}, length_axis);
            sinks.push_back(std::make_shared<ov::op::v6::Assign>(concat, variable));
            return concat;
        };
        auto to_bhls = [&](const ov::Output<ov::Node>& node) -> ov::Output<ov::Node> {
            if (!transposed) {
                return node;
            }
            const auto order = ov::op::v0::Constant::create(ov::element::i32, {4}, {0, 2, 1, 3});
            return std::make_shared<ov::op::v1::Transpose>(node, order);
        };
        const auto keys = add_cache(k, "past_k");
        const auto values = add_cache(v, "past_v");
        const auto sdpa =
            std::make_shared<ov::op::v13::ScaledDotProductAttention>(to_bhls(q), to_bhls(keys), to_bhls(values), true);
        return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, sinks, params, "StatefulSDPA");
    }

    static std::vector<float> infer(ov::InferRequest& request, bool transposed, size_t length, int seed) {
        auto shape = [&](size_t L) {
            return transposed ? ov::Shape{1, L, heads, head_size} : ov::Shape{1, heads, L, head_size};
        };
        for (const std::string name : {"q", "k", "v"}) {
            const ov::test::utils::InputGenerateData data(-1, 2, 256, seed++);
            request.set_tensor(name, ov::test::utils::create_and_fill_tensor(ov::element::f32, shape(length), data));
        }
        request.set_tensor("init", ov::Tensor(ov::element::f32, shape(0)));
        ov::Tensor beam_idx(ov::element::i32, {1});
        beam_idx.data<int32_t>()[0] = 0;
        request.set_tensor("beam_idx", beam_idx);
        request.infer();
        const auto output = request.get_output_tensor(0);
        return {output.data<const float>(), output.data<const float>() + output.get_size()};
    }
};

TEST_P(ExportImportStatefulSDPA, CompareWithCompiled) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto transposed = GetParam();
    ov::Core core;
    auto compiled = core.compile_model(make_model(transposed), "CPU");
    std::stringstream blob;
    compiled.export_model(blob);
    auto imported = core.import_model(blob, "CPU");

    for (const auto& model : {compiled, imported}) {
        ov::test::CheckNumberOfNodesWithType(model, "ScaledDotProductAttention", 1);
        ov::test::CheckNumberOfNodesWithType(model, "Concatenation", 0);
    }

    auto compiled_request = compiled.create_infer_request();
    auto imported_request = imported.create_infer_request();
    int seed = 1;
    for (const size_t length : {5, 1, 1}) {
        const auto expected = infer(compiled_request, transposed, length, seed);
        const auto actual = infer(imported_request, transposed, length, seed);
        ASSERT_EQ(expected, actual) << "sequence length " << length << ", seed " << seed;
        seed += 3;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_ExportImportTest,
                         ExportImportStatefulSDPA,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "BLHS" : "BHLS");
                         });

}  // namespace
