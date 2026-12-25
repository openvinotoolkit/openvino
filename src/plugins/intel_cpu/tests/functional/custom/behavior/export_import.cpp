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
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/opsets/opset9_decl.hpp"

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

// Two MatMul with separate but identical weights, the second one is in the body of a Loop if inLoop is true.
class ExportDuplicatedConstants : public ::testing::TestWithParam<bool> {
protected:
    static constexpr size_t size = 256;

    static std::shared_ptr<ov::Node> MakeMatMul(const ov::Output<ov::Node>& input) {
        std::vector<float> values(size * size);
        for (size_t i = 0; i < values.size(); i++) {
            values[i] = static_cast<float>(i % 101) / 1000.0F;
        }
        auto weights = ov::op::v0::Constant::create(ov::element::f32, {size, size}, values);
        return std::make_shared<ov::op::v0::MatMul>(input, weights);
    }

    static std::shared_ptr<ov::Model> MakeModel(bool inLoop) {
        const ov::Shape shape{1, size};
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto matmul = MakeMatMul(input);
        if (!inLoop) {
            return std::make_shared<ov::Model>(ov::OutputVector{MakeMatMul(matmul)}, ov::ParameterVector{input});
        }
        auto body_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto body_output = std::make_shared<ov::op::v0::Result>(MakeMatMul(body_input));
        auto condition =
            std::make_shared<ov::op::v0::Result>(ov::op::v0::Constant::create(ov::element::boolean, {}, {true}));
        auto body =
            std::make_shared<ov::Model>(ov::ResultVector{body_output, condition}, ov::ParameterVector{body_input});
        auto loop = std::make_shared<ov::op::v5::Loop>(ov::op::v0::Constant::create(ov::element::i32, {}, {2}),
                                                       ov::op::v0::Constant::create(ov::element::boolean, {}, {true}));
        loop->set_function(body);
        loop->set_special_body_ports({-1, 1});
        loop->set_merged_input(body_input, matmul, body_output);
        return std::make_shared<ov::Model>(ov::OutputVector{loop->get_iter_value(body_output, -1)},
                                           ov::ParameterVector{input});
    }

    static ov::Tensor Infer(ov::CompiledModel& model) {
        auto request = model.create_infer_request();
        ov::Tensor input(ov::element::f32, {1, size});
        std::fill_n(input.data<float>(), input.get_size(), 1.0F);
        request.set_input_tensor(input);
        request.infer();
        return request.get_output_tensor();
    }
};

TEST_P(ExportDuplicatedConstants, StoredOnce) {
    ov::Core core;
    auto compiled_model = core.compile_model(MakeModel(GetParam()), "CPU");
    std::stringstream blob;
    compiled_model.export_model(blob);

    const size_t weights_size = size * size * sizeof(float);
    EXPECT_GE(blob.str().size(), weights_size);
    EXPECT_LT(blob.str().size(), 2 * weights_size);

    auto imported_model = core.import_model(blob, "CPU");
    ov::test::utils::compare(Infer(compiled_model), Infer(imported_model));
}

INSTANTIATE_TEST_SUITE_P(smoke_ExportImport, ExportDuplicatedConstants, ::testing::Bool());

}  // namespace
