// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/subgraph_builders/conv_pool_relu_non_zero.hpp"
#include "common_test_utils/subgraph_builders/multi_single_conv.hpp"
#include "mock_common.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"

using ::testing::AnyNumber;
using ::testing::Truly;

using plugin_compile_model_param = std::tuple<ov::AnyMap,  // Core Properties
                                              ov::AnyMap,  // Plugin Properties
                                              uint32_t>;   // batch size

class PluginCompileModelTest : public ::testing::TestWithParam<plugin_compile_model_param> {
public:
    ov::AnyMap m_core_properities;
    ov::AnyMap m_plugin_properities;
    int m_batch_size;

    std::shared_ptr<NiceMock<ov::MockICore>> m_core;
    std::shared_ptr<NiceMock<MockAutoBatchInferencePlugin>> m_plugin;
    std::shared_ptr<ov::Model> m_model;
    ov::SoPtr<ov::IRemoteContext> m_remote_context;

    ov::SoPtr<MockICompiledModel> m_mock_compile_model;
    std::shared_ptr<MockICompiledModel> m_mock_i_compile_model;
    std::shared_ptr<NiceMock<MockIPlugin>> m_hardware_plugin;

public:
    static std::string getTestCaseName(const testing::TestParamInfo<plugin_compile_model_param>& obj) {
        const auto& [core_properities, plugin_properities, expect_batch_size] = obj.param;

        std::string res;
        for (auto& c : core_properities) {
            res += "_" + c.first + "_" + c.second.as<std::string>();
        }
        for (auto& c : plugin_properities) {
            res += "_" + c.first + "_" + c.second.as<std::string>();
        }
        res += "_" + std::to_string(expect_batch_size);
        return res;
    }

    void TearDown() override {
        m_core.reset();
        m_plugin.reset();
        m_model.reset();
        m_remote_context = {};
        m_mock_i_compile_model.reset();
        m_mock_compile_model = {};
    }

    void SetUp() override {
        std::tie(m_core_properities, m_plugin_properities, m_batch_size) = this->GetParam();
        m_core = std::shared_ptr<NiceMock<ov::MockICore>>(new NiceMock<ov::MockICore>());
        m_plugin =
            std::shared_ptr<NiceMock<MockAutoBatchInferencePlugin>>(new NiceMock<MockAutoBatchInferencePlugin>());
        m_plugin->set_core(m_core);
        m_hardware_plugin = std::shared_ptr<NiceMock<MockIPlugin>>(new NiceMock<MockIPlugin>());
        m_mock_i_compile_model = std::make_shared<NiceMock<MockICompiledModel>>(m_model, m_hardware_plugin);
        m_mock_compile_model = {m_mock_i_compile_model, {}};

        ON_CALL(*m_core, get_property(_, StrEq("PERFORMANCE_HINT")))
            .WillByDefault(Return(m_core_properities[ov::hint::performance_mode.name()]));

        ON_CALL(*m_core, get_property(_, StrEq("OPTIMAL_BATCH_SIZE"), _))
            .WillByDefault(Return(m_core_properities[ov::optimal_batch_size.name()]));

        ON_CALL(*m_core, get_property(_, StrEq("PERFORMANCE_HINT_NUM_REQUESTS")))
            .WillByDefault(Return(m_core_properities[ov::hint::num_requests.name()]));

        ON_CALL(*m_core, get_property(_, StrEq("GPU_MEMORY_STATISTICS"), _))
            .WillByDefault([&](const std::string& device, const std::string& key, const ov::AnyMap& options) {
                static int flag = 0;
                ov::Any value = m_core_properities[key];
                uint64_t data = flag * value.as<uint64_t>();
                std::map<std::string, uint64_t> ret = {{"xyz", data}};
                flag = flag ? 0 : 1;
                return ret;
            });

        ON_CALL(*m_core, get_property(_, StrEq("GPU_DEVICE_TOTAL_MEM_SIZE"), _))
            .WillByDefault(Return(m_core_properities[ov::intel_gpu::device_total_mem_size.name()]));

        ON_CALL(*m_core,
                compile_model(MatcherCast<const std::shared_ptr<const ov::Model>&>(_),
                              MatcherCast<const std::string&>(_),
                              _))
            .WillByDefault(Return(m_mock_compile_model));

        ON_CALL(*m_core,
                compile_model(MatcherCast<const std::shared_ptr<const ov::Model>&>(_),
                              MatcherCast<const ov::SoPtr<ov::IRemoteContext>&>(_),
                              _))
            .WillByDefault(Return(m_mock_compile_model));
    }
};

TEST_P(PluginCompileModelTest, PluginCompileModelTestCase) {
    m_model = ov::test::utils::make_multi_single_conv();
    OV_ASSERT_NO_THROW(m_plugin->compile_model(m_model, m_plugin_properities));
}

TEST_P(PluginCompileModelTest, PluginCompileModelWithRemoteContextTestCase) {
    m_model = ov::test::utils::make_multi_single_conv();
    OV_ASSERT_NO_THROW(m_plugin->compile_model(m_model, m_plugin_properities, m_remote_context));
}

TEST_P(PluginCompileModelTest, PluginCompileModelBatchedModelTestCase) {
    m_model = ov::test::utils::make_conv_pool_relu_non_zero({1, 1, 32, 32});
    auto batch = ov::Dimension(5);
    batch.set_symbol(std::make_shared<ov::Symbol>());
    auto p_shape = ov::PartialShape{batch, 1, 32, 32};
    m_model->reshape(p_shape);
    OV_ASSERT_NO_THROW(m_plugin->compile_model(m_model, m_plugin_properities));
}

TEST_P(PluginCompileModelTest, PluginCompileModelBatchedModelWithRemoteContextTestCase) {
    m_model = ov::test::utils::make_conv_pool_relu_non_zero({1, 1, 32, 32});
    auto batch = ov::Dimension(5);
    batch.set_symbol(std::make_shared<ov::Symbol>());
    auto p_shape = ov::PartialShape{batch, 1, 32, 32};
    m_model->reshape(p_shape);
    OV_ASSERT_NO_THROW(m_plugin->compile_model(m_model, m_plugin_properities, m_remote_context));
}

// AutoBatch reads PERFORMANCE_HINT through the 3-argument ICore::get_property, which the base fixture does not mock,
// so without this override compile_model never reaches the batching path.
class PluginCompileModelBatchingTest : public PluginCompileModelTest {
protected:
    void SetUp() override {
        PluginCompileModelTest::SetUp();
        ON_CALL(*m_core, get_property(_, StrEq(ov::hint::performance_mode.name()), _))
            .WillByDefault(Return(m_core_properities[ov::hint::performance_mode.name()]));
    }

    void expect_batched_compile_model_calls(int times) {
        const auto is_batched = [](const std::shared_ptr<const ov::Model>& model) {
            const auto& params = model->get_parameters();
            return std::any_of(params.begin(), params.end(), [](const std::shared_ptr<ov::op::v0::Parameter>& param) {
                return param->get_partial_shape()[0] != 1;
            });
        };
        EXPECT_CALL(*m_core,
                    compile_model(MatcherCast<const std::shared_ptr<const ov::Model>&>(_),
                                  MatcherCast<const std::string&>(_),
                                  _))
            .Times(AnyNumber());
        EXPECT_CALL(*m_core,
                    compile_model(MatcherCast<const std::shared_ptr<const ov::Model>&>(Truly(is_batched)),
                                  MatcherCast<const std::string&>(_),
                                  _))
            .Times(times);
    }
};

TEST_P(PluginCompileModelBatchingTest, BatchableModelIsCompiledWithBatch) {
    m_model = ov::test::utils::make_multi_single_conv();
    expect_batched_compile_model_calls(1);
    OV_ASSERT_NO_THROW(m_plugin->compile_model(m_model, m_plugin_properities));
}

// `indices` loses its batch dim (Squeeze) while its sequence dim reaches the output. Batching `table` would share
// one `indices` buffer between all batched requests, so the model must not be compiled with a batch.
TEST_P(PluginCompileModelBatchingTest, DroppedBatchDimIsNotBatched) {
    const auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1024});
    const auto table = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4096, 512});
    const auto gather =
        std::make_shared<ov::op::v8::Gather>(table, indices, ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
    const auto squeeze =
        std::make_shared<ov::op::v0::Squeeze>(gather, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}));
    m_model = std::make_shared<ov::Model>(ov::OutputVector{squeeze}, ov::ParameterVector{indices, table});

    expect_batched_compile_model_calls(0);
    OV_ASSERT_NO_THROW(m_plugin->compile_model(m_model, m_plugin_properities));
}

INSTANTIATE_TEST_SUITE_P(smoke_AutoBatch_BehaviorTests,
                         PluginCompileModelBatchingTest,
                         ::testing::Values(plugin_compile_model_param{
                             {{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT}},
                             {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("CPU(4)")}},
                             4}),
                         PluginCompileModelBatchingTest::getTestCaseName);

const std::vector<plugin_compile_model_param> plugin_compile_model_param_test = {
    // Case 1: explicitly apply batch size by config of AUTO_BATCH_DEVICE_CONFIG
    plugin_compile_model_param{
        {{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
         {ov::optimal_batch_size.name(), static_cast<unsigned int>(16)},
         {ov::hint::num_requests(12)},
         {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1024000)},
         {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(4096000000)}},
        {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("CPU(32)")}},
        32},
    plugin_compile_model_param{
        {{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
         {ov::optimal_batch_size.name(), static_cast<unsigned int>(16)},
         {ov::hint::num_requests(12)},
         {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1024000)},
         {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(4096000000)}},
        {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("GPU(32)")}},
        32},
    // Case 2: CPU batch size is figured out by min of opt_batch_size and infReq_num
    //         If config contains "PERFORMANCE_HINT_NUM_REQUESTS"
    plugin_compile_model_param{{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
                                {ov::optimal_batch_size.name(), static_cast<unsigned int>(16)},
                                {ov::hint::num_requests(12)},
                                {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1024000)},
                                {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(4096000000)}},
                               {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("CPU")}},
                               12},
    plugin_compile_model_param{{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
                                {ov::optimal_batch_size.name(), static_cast<unsigned int>(8)},
                                {ov::hint::num_requests(16)},
                                {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1024000)},
                                {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(4096000000)}},
                               {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("CPU")}},
                               8},
    plugin_compile_model_param{{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
                                {ov::optimal_batch_size.name(), static_cast<unsigned int>(8)},
                                {ov::hint::num_requests(2)},
                                {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1024000)},
                                {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(4096000000)}},
                               {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("CPU")}},
                               1},
    // Case 3: GPU batch size is figured out by
    //      1) min of opt_batch_size and infReq_num
    //      2) available_mem/one_graph_mem_footprint with power 2
    //  Final m_batch_size is the min of 1) and 2)
    plugin_compile_model_param{{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
                                {ov::optimal_batch_size.name(), static_cast<unsigned int>(16)},
                                {ov::hint::num_requests(12)},
                                {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1000)},
                                {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(5000)}},
                               {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("GPU")}},
                               4},
    plugin_compile_model_param{{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
                                {ov::optimal_batch_size.name(), static_cast<unsigned int>(16)},
                                {ov::hint::num_requests(12)},
                                {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1024000)},
                                {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(40960000)}},
                               {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("GPU")}},
                               12},
    plugin_compile_model_param{{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
                                {ov::optimal_batch_size.name(), static_cast<unsigned int>(32)},
                                {ov::hint::num_requests(24)},
                                {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1000)},
                                {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(18000)}},
                               {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("GPU")}},
                               16},
    plugin_compile_model_param{{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT},
                                {ov::optimal_batch_size.name(), static_cast<unsigned int>(32)},
                                {ov::hint::num_requests(48)},
                                {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1000)},
                                {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(180000)}},
                               {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("GPU")}},
                               32},
    // Case 4:
    plugin_compile_model_param{
        {{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::LATENCY},
         {ov::optimal_batch_size.name(), static_cast<unsigned int>(16)},
         {ov::hint::num_requests(12)},
         {ov::intel_gpu::memory_statistics.name(), static_cast<uint64_t>(1024000)},
         {ov::intel_gpu::device_total_mem_size.name(), static_cast<uint64_t>(4096000000)}},
        {{ov::auto_batch_timeout(static_cast<uint32_t>(200))}, {ov::device::priorities("CPU(32)")}},
        32},
};

INSTANTIATE_TEST_SUITE_P(smoke_AutoBatch_BehaviorTests,
                         PluginCompileModelTest,
                         ::testing::ValuesIn(plugin_compile_model_param_test),
                         PluginCompileModelTest::getTestCaseName);
