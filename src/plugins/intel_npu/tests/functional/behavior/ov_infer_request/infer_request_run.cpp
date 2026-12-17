// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock-matchers.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <regex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "behavior/ov_infer_request/inference.hpp"
#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common/zero_init_mock.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/log.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/opsets/opset8.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/threading/executor_manager.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

using CompilationParams = std::tuple<std::string,  // Device name
                                     ov::AnyMap    // Config
                                     >;

using ::testing::AllOf;
using ::testing::HasSubstr;

namespace ov {
namespace test {
namespace behavior {
class InferRequestRunTests : public ov::test::behavior::OVPluginTestBase,
                             public testing::WithParamInterface<CompilationParams> {
protected:
    std::shared_ptr<ov::Core> core = utils::PluginCache::get().core();
    ov::AnyMap configuration;
    std::shared_ptr<ov::Model> ov_model;
    ov::Output<const ov::Node> input;
    ov::Output<const ov::Node> output;
    std::string m_cache_dir;

public:
    static std::string getTestCaseName(const testing::TestParamInfo<CompilationParams>& obj) {
        std::string targetDevice;
        ov::AnyMap configuration;
        std::tie(targetDevice, configuration) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '_');
        targetDevice = ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU);

        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }

        return result.str();
    }

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        std::tie(target_device, configuration) = this->GetParam();
        OVPluginTestBase::SetUp();
        ov_model = getDefaultNGraphFunctionForTheDeviceNPU();  // FIXME: E#80555
    }

    std::string generateCacheDirName(const std::string& test_name) {
        using namespace std::chrono;
        // Generate unique file names based on test name, thread id and timestamp
        // This allows execution of tests in parallel (stress mode)
        auto hash = std::to_string(std::hash<std::string>()(test_name));
        std::stringstream ss;
        auto ts = duration_cast<nanoseconds>(high_resolution_clock::now().time_since_epoch());
        ss << hash << "_" << "_" << ts.count();
        return ss.str();
    }

    void TearDown() override {
        if (!m_cache_dir.empty()) {
            core->set_property({ov::cache_dir()});
            core.reset();
            ov::test::utils::PluginCache::get().reset();
            ov::test::utils::removeFilesWithExt<opt::FORCE>(m_cache_dir, "blob");
            ov::test::utils::removeDir(m_cache_dir);
        }

        if (!configuration.empty()) {
            utils::PluginCache::get().reset();
        }

        APIBaseTest::TearDown();
    }

    std::shared_ptr<ov::Model> createModel(element::Type type, const PartialShape& shape, const ov::Layout& layout) {
        ResultVector res;
        ParameterVector params;

        auto data1 = std::make_shared<ov::op::v0::Parameter>(type, shape);
        data1->set_friendly_name("input");
        data1->get_output_tensor(0).set_names({"tensor_input"});
        data1->set_layout(layout);
        auto constant = opset8::Constant::create(type, {1}, {1});
        auto op1 = std::make_shared<ov::op::v1::Add>(data1, constant);
        op1->set_friendly_name("Add");
        auto res1 = std::make_shared<ov::op::v0::Result>(op1);
        res1->set_friendly_name("Result");
        res1->get_output_tensor(0).set_names({"tensor_output"});
        params.push_back(data1);
        res.push_back(res1);

        return std::make_shared<Model>(res, params);
    }

    void setTilesIfSupported() {
        const auto supportedProperties =
            core->get_property(target_device, supported_properties.name()).as<std::vector<PropertyName>>();
        const bool tilesSupported =
            std::any_of(supportedProperties.begin(), supportedProperties.end(), [](const PropertyName& property) {
                return property == intel_npu::tiles.name();
            });

        if (tilesSupported) {
            configuration[ov::intel_npu::tiles.name()] = 2;
        }
    }

    bool isTurboSupported() {
        const auto supportedProperties =
            core->get_property(target_device, supported_properties.name()).as<std::vector<PropertyName>>();
        const bool turboSupported =
            std::any_of(supportedProperties.begin(), supportedProperties.end(), [](const PropertyName& property) {
                return property == intel_npu::turbo.name();
            });

        return turboSupported;
    }

    bool isRunInferencesSequentiallySupported() {
        const auto supportedProperties =
            core->get_property(target_device, supported_properties.name()).as<std::vector<PropertyName>>();
        const bool runInferencesSequentiallySupported =
            std::any_of(supportedProperties.begin(), supportedProperties.end(), [](const PropertyName& property) {
                return property == intel_npu::run_inferences_sequentially.name();
            });

        return runInferencesSequentiallySupported;
    }

    // Global executors are registered by the executor manager only when the compiled models are configured to share
    // their start/wait inference executors. Clearing them before the actual check makes the expected count independent
    // of the executors registered by the previously executed tests.
    static void resetGlobalExecutors() {
        ov::threading::executor_manager()->clear();
    }

    static size_t getGlobalExecutorsNumber() {
        return ov::threading::executor_manager()->get_executors_number();
    }

    // Builds one pipeline of chained compiled models for each given model priority. Since the model priority is part
    // of the command queue configuration, each pipeline ends up using its own command queue, thus its own pair of
    // global start/wait inference executors. Models belonging to the same pipeline share both the command queue and
    // the executors, so their inferences are executed sequentially relative to each other.
    void runSharedCommonQueuePipelines(const std::vector<ov::hint::Priority>& pipelinePriorities) {
        constexpr size_t modelsPerPipeline = 4;
        const auto shape = Shape{1, 64, 64, 256};
        const auto shapeSize = ov::shape_size(shape);
        const auto model = createModel(element::f32, shape, "N...");
        auto context = core->get_default_context(target_device);
        const size_t pipelineCount = pipelinePriorities.size();

        configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
        configuration[ov::intel_npu::shared_common_queue.name()] = true;

        std::vector<std::vector<ov::CompiledModel>> compiledModels(pipelineCount);
        std::vector<std::vector<ov::InferRequest>> inferenceRequests(pipelineCount);
        std::vector<std::vector<ov::Tensor>> outputTensors(pipelineCount);
        ov::Tensor inputTensor = context.create_host_tensor(ov::element::f32, shape);

        resetGlobalExecutors();

        for (size_t pipeline = 0; pipeline < pipelineCount; ++pipeline) {
            ov::AnyMap pipelineConfiguration = configuration;
            pipelineConfiguration[ov::hint::model_priority.name()] = pipelinePriorities[pipeline];

            for (size_t modelIndex = 0; modelIndex < modelsPerPipeline; ++modelIndex) {
                ov::CompiledModel compiledModel;
                OV_ASSERT_NO_THROW(compiledModel = core->compile_model(model, target_device, pipelineConfiguration));
                compiledModels[pipeline].push_back(compiledModel);
                inferenceRequests[pipeline].push_back(compiledModel.create_infer_request());
                outputTensors[pipeline].push_back(context.create_host_tensor(ov::element::f32, shape));
            }
        }

        EXPECT_EQ(getGlobalExecutorsNumber(), 2 * pipelineCount)
            << "Each command queue configuration shall get its own pair of global start/wait inference executors";

        for (size_t run = 0; run < 10; ++run) {
            auto* inputData = reinterpret_cast<float*>(inputTensor.data());
            std::fill(inputData, inputData + shapeSize, static_cast<float>(run));

            for (size_t pipeline = 0; pipeline < pipelineCount; ++pipeline) {
                inferenceRequests[pipeline][0].set_input_tensor(inputTensor);
                inferenceRequests[pipeline][0].set_output_tensor(outputTensors[pipeline][0]);
                inferenceRequests[pipeline][0].start_async();

                for (size_t modelIndex = 1; modelIndex < modelsPerPipeline; ++modelIndex) {
                    inferenceRequests[pipeline][modelIndex].set_input_tensor(outputTensors[pipeline][modelIndex - 1]);
                    inferenceRequests[pipeline][modelIndex].set_output_tensor(outputTensors[pipeline][modelIndex]);
                    inferenceRequests[pipeline][modelIndex].start_async();
                }
            }

            for (size_t pipeline = 0; pipeline < pipelineCount; ++pipeline) {
                inferenceRequests[pipeline][modelsPerPipeline - 1].wait();
            }

            for (size_t pipeline = 0; pipeline < pipelineCount; ++pipeline) {
                for (size_t modelIndex = 0; modelIndex < modelsPerPipeline; ++modelIndex) {
                    const auto* outputData = reinterpret_cast<const float*>(outputTensors[pipeline][modelIndex].data());
                    const auto expectedValue = static_cast<float>(run + modelIndex + 1);
                    for (size_t elementIndex = 0; elementIndex < shapeSize; ++elementIndex) {
                        ASSERT_NEAR(outputData[elementIndex], expectedValue, 1e-5)
                            << "Run=" << run << " Pipeline=" << pipeline << " Model=" << modelIndex
                            << " Expected=" << expectedValue << ", actual=" << outputData[elementIndex] << " for index "
                            << elementIndex;
                    }
                }
            }
        }
    }
};

using BooleanPrecisionCompilationParams = std::tuple<std::string,  // Device name
                                                     ov::AnyMap,   // Config
                                                     bool,         // With warmup infer()
                                                     bool>;        // With reset Infer Request

class BooleanPrecisionInferRequestRunTests : public ov::test::behavior::OVPluginTestBase,
                                             public testing::WithParamInterface<BooleanPrecisionCompilationParams> {
protected:
    std::shared_ptr<ov::Core> core = utils::PluginCache::get().core();
    ov::AnyMap configuration;
    std::shared_ptr<ov::Model> ov_model;
    bool withWarmUpInfer = false;
    bool withResetInferRequest = false;

    std::shared_ptr<ov::Model> createTwoInputLessEqualModel(const PartialShape& shape = {2, 16, 16, 16}) {
        auto param0 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, shape);
        param0->get_output_tensor(0).set_names({"tensor_input_0"});
        param0->set_layout("N...");
        auto param1 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, shape);
        param1->get_output_tensor(0).set_names({"tensor_input_1"});
        param1->set_layout("N...");
        auto lessEqual = std::make_shared<ov::op::v1::LessEqual>(param0, param1);
        auto result = std::make_shared<ov::op::v0::Result>(lessEqual);
        result->get_output_tensor(0).set_names({"tensor_output"});

        auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param0, param1});
        model->set_friendly_name("TwoInputLessEqual");
        return model;
    }

    std::shared_ptr<ov::Model> createTwoInputNonZeroAddModel(const PartialShape& shape = {2, 16, 16, 16}) {
        auto param0 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, shape);
        param0->get_output_tensor(0).set_names({"tensor_input_0"});
        param0->set_layout("N...");
        auto param1 = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, shape);
        param1->get_output_tensor(0).set_names({"tensor_input_1"});
        param1->set_layout("N...");
        auto nonZero0 = std::make_shared<ov::op::v3::NonZero>(param0);
        auto nonZero1 = std::make_shared<ov::op::v3::NonZero>(param1);
        // NonZero Op returns 2D tensor [rank(data), num_non_zero] where second value is dynamic depending on the input
        // need to workaround this for NPU_BATCH_MODE=PLUGIN using intermediary op e.g. ShapeOf
        auto shapeOf0 = std::make_shared<ov::op::v0::ShapeOf>(nonZero0);
        auto shapeOf1 = std::make_shared<ov::op::v0::ShapeOf>(nonZero1);
        auto add = std::make_shared<ov::op::v1::Add>(shapeOf0, shapeOf1);
        auto result = std::make_shared<ov::op::v0::Result>(add);
        result->get_output_tensor(0).set_names({"tensor_output"});

        auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param0, param1});
        model->set_friendly_name("TwoTwoInputNonZeroAddModel");
        return model;
    }

public:
    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        std::tie(target_device, configuration, withWarmUpInfer, withResetInferRequest) = this->GetParam();
        OVPluginTestBase::SetUp();
        ov_model = createTwoInputNonZeroAddModel();
    }
};

TEST_P(InferRequestRunTests, AllocatorCanDisposeBlobWhenOnlyInferRequestIsInScope) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        ov::InferRequest req;
        ov::Tensor outputTensor;
        {
            core.reset();
            ov::test::utils::PluginCache::get().reset();
        }
    }
}

TEST_P(InferRequestRunTests, MultipleExecutorStreamsTestsSyncInfers) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::CompiledModel compiled_model;

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(input = compiled_model.input());
    OV_ASSERT_NO_THROW(output = compiled_model.output());

    const int inferReqNumber = 256;
    std::array<ov::InferRequest, inferReqNumber> inferReqs;
    std::array<std::thread, inferReqNumber> inferReqsThreads;
    for (int i = 0; i < inferReqNumber; ++i) {
        OV_ASSERT_NO_THROW(inferReqs[i] = compiled_model.create_infer_request());
        OV_ASSERT_NO_THROW(inferReqs[i].get_tensor(input));
    }

    for (int i = 0; i < inferReqNumber; ++i) {
        ov::InferRequest& infReq = inferReqs[i];
        inferReqsThreads[i] = std::thread([&infReq]() -> void {
            OV_ASSERT_NO_THROW(infReq.infer());
        });
    }

    for (int i = 0; i < inferReqNumber; ++i) {
        inferReqsThreads[i].join();
        OV_ASSERT_NO_THROW(inferReqs[i].get_tensor(output));
    }
}

TEST_P(InferRequestRunTests, MultipleExecutorStreamsTestsAsyncInfers) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::CompiledModel compiled_model;

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(input = compiled_model.input());
    OV_ASSERT_NO_THROW(output = compiled_model.output());

    const int inferReqNumber = 256;
    std::array<ov::InferRequest, inferReqNumber> inferReqs;
    for (int i = 0; i < inferReqNumber; ++i) {
        OV_ASSERT_NO_THROW(inferReqs[i] = compiled_model.create_infer_request());
        OV_ASSERT_NO_THROW(inferReqs[i].get_tensor(input));
    }

    for (int i = 0; i < inferReqNumber; ++i) {
        OV_ASSERT_NO_THROW(inferReqs[i].start_async());
    }

    for (int i = 0; i < inferReqNumber; ++i) {
        inferReqs[i].wait();
        OV_ASSERT_NO_THROW(inferReqs[i].get_tensor(output));
    }
}

TEST_P(BooleanPrecisionInferRequestRunTests, BooleanTensorDataTypesForBooleanModelsWork) {
    // TODO: Also test createTwoInputLessEqualModel model when we have compiler support
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::CompiledModel compiled_model_boolean, compiled_model_boolean_imported;
    std::shared_ptr<ov::InferRequest> infer_request_boolean, infer_request_boolean_imported;

    bool isPVDriver = (core->get_property(target_device, ov::intel_npu::driver_version) == 1688);

    bool isDriverCompiler =
        (configuration.find(ov::intel_npu::compiler_type.name()) != configuration.end() &&
         configuration.find(ov::intel_npu::compiler_type.name())->second.as<ov::intel_npu::CompilerType>() ==
             ov::intel_npu::CompilerType::DRIVER);
    if (isPVDriver && isDriverCompiler) {
        GTEST_SKIP() << "CID from PV driver cannot compile models with boolean inputs!";
    }

    OV_ASSERT_NO_THROW(compiled_model_boolean = core->compile_model(ov_model, target_device, configuration));
    OPENVINO_ASSERT(compiled_model_boolean.input(0).get_element_type() == ov::element::boolean);
    OPENVINO_ASSERT(compiled_model_boolean.input(1).get_element_type() == ov::element::boolean);

    if (!isPVDriver) {
        std::stringstream ss;
        compiled_model_boolean.export_model(ss);
        OV_ASSERT_NO_THROW(compiled_model_boolean_imported = core->import_model(ss, target_device, configuration));
        infer_request_boolean_imported =
            std::make_shared<ov::InferRequest>(compiled_model_boolean_imported.create_infer_request());
    }
    infer_request_boolean = std::make_shared<ov::InferRequest>(compiled_model_boolean.create_infer_request());

    const auto infer_requests =
        (isPVDriver
             ? std::vector<std::shared_ptr<ov::InferRequest>>{infer_request_boolean}
             : std::vector<std::shared_ptr<ov::InferRequest>>{infer_request_boolean, infer_request_boolean_imported});

    auto [importMemoryBatchedTensor,
          importMemoryTensor_1,
          importMemoryTensor_2,
          unalignedBatchedTensor,
          unalignedTensor_1,
          unalignedTensor_2] = ov::test::utils::allocate_tensors(ov_model, ov::element::boolean);

    ov::Tensor ref_import_tensor(importMemoryBatchedTensor.get_element_type(), importMemoryBatchedTensor.get_shape());
    ov::Tensor ref_tensor_unaligned(unalignedBatchedTensor.get_element_type(), unalignedBatchedTensor.get_shape());
    importMemoryBatchedTensor.copy_to(ref_import_tensor);
    unalignedBatchedTensor.copy_to(ref_tensor_unaligned);

    for (auto infer_request : infer_requests) {
        auto reset_infer_request_cb = [&infer_request]() {
            auto compiled_model = infer_request->get_compiled_model();
            infer_request = std::make_shared<ov::InferRequest>(compiled_model.create_infer_request());
        };

        if (withWarmUpInfer) {
            infer_request->infer();
        }

        const auto& compiled_model = infer_request->get_compiled_model();

        OV_ASSERT_NO_THROW(
            ov::test::utils::set_tensors_and_infer(infer_request,
                                                   /* should_infer = */ false,
                                                   withResetInferRequest,
                                                   compiled_model.input(0),
                                                   std::vector<ov::Tensor>{importMemoryTensor_1, unalignedTensor_2},
                                                   reset_infer_request_cb));
        OV_ASSERT_NO_THROW(
            ov::test::utils::set_tensors_and_infer(infer_request,
                                                   /* should_infer = */ true,
                                                   withResetInferRequest,
                                                   compiled_model.input(1),
                                                   std::vector<ov::Tensor>{importMemoryTensor_2, unalignedTensor_1},
                                                   reset_infer_request_cb));

        OV_ASSERT_NO_THROW(ov::test::utils::set_tensor_and_infer(infer_request,
                                                                 /* should_infer = */ false,
                                                                 withResetInferRequest,
                                                                 compiled_model.input(0),
                                                                 importMemoryBatchedTensor,
                                                                 reset_infer_request_cb));
        OV_ASSERT_NO_THROW(ov::test::utils::set_tensor_and_infer(infer_request,
                                                                 /* should_infer = */ true,
                                                                 withResetInferRequest,
                                                                 compiled_model.input(1),
                                                                 unalignedBatchedTensor,
                                                                 reset_infer_request_cb));

        OV_ASSERT_NO_THROW(
            ov::test::utils::set_tensors_and_infer(infer_request,
                                                   /* should_infer = */ false,
                                                   withResetInferRequest,
                                                   compiled_model.input(0),
                                                   std::vector<ov::Tensor>{unalignedTensor_1, importMemoryTensor_1},
                                                   reset_infer_request_cb));
        OV_ASSERT_NO_THROW(
            ov::test::utils::set_tensors_and_infer(infer_request,
                                                   /* should_infer = */ true,
                                                   withResetInferRequest,
                                                   compiled_model.input(1),
                                                   std::vector<ov::Tensor>{unalignedTensor_2, importMemoryTensor_2},
                                                   reset_infer_request_cb));
    }  // for infer_request

    // ensure user tensors don't get altered during tests
    OV_ASSERT_NO_THROW(ov::test::utils::compare(ref_import_tensor, importMemoryBatchedTensor, ov::element::boolean));
    OV_ASSERT_NO_THROW(ov::test::utils::compare(ref_tensor_unaligned, importMemoryBatchedTensor, ov::element::boolean));
}

using ProfilingBlob = InferRequestRunTests;

TEST_P(ProfilingBlob, NoProfilingCompileProfilingImport) {
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> initStructs = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (initStructs->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 16)) {
        GTEST_SKIP() << "Skip since driver extension version is lower than expected";
    }
    ov::CompiledModel compiled_model;

    configuration[ov::enable_profiling.name()] = false;
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration[ov::enable_profiling.name()] = true;
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));

    ov::InferRequest inferReq;

    OV_ASSERT_NO_THROW(inferReq = compiled_model.create_infer_request());

    if (configuration.find(ov::intel_npu::profiling_type.name())->second == ov::intel_npu::ProfilingType::MODEL) {
        ASSERT_ANY_THROW(inferReq.infer());
    } else {
        OV_ASSERT_NO_THROW(inferReq.infer());
    }
}

TEST_P(ProfilingBlob, ProfilingCompileNoProfilingImport) {
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> initStructs = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (initStructs->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 16)) {
        GTEST_SKIP() << "Skip since driver extension version is lower than expected";
    }
    ov::CompiledModel compiled_model;

    configuration[ov::enable_profiling.name()] = true;
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration[ov::enable_profiling.name()] = false;
    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));

    ov::InferRequest inferReq;

    OV_ASSERT_NO_THROW(inferReq = compiled_model.create_infer_request());

    OV_ASSERT_NO_THROW(inferReq.infer());
}

TEST_P(ProfilingBlob, ProfilingCompileProfilingImport) {
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> initStructs = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (initStructs->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 16)) {
        GTEST_SKIP() << "Skip since driver extension version is lower than expected";
    }
    ov::CompiledModel compiled_model;

    configuration[ov::enable_profiling.name()] = true;
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    OV_ASSERT_NO_THROW(compiled_model = core->import_model(export_stream, target_device, configuration));

    ov::InferRequest inferReq;

    OV_ASSERT_NO_THROW(inferReq = compiled_model.create_infer_request());

    OV_ASSERT_NO_THROW(inferReq.infer());
}

using ProfilingBlobInferOnly = InferRequestRunTests;

TEST_P(ProfilingBlobInferOnly, PerfCountOnInferProfilingCompilesUnprofiledBlob) {
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> initStructs = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (initStructs->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 16)) {
        GTEST_SKIP() << "Skip since driver extension version is lower than expected";
    }

    configuration[ov::intel_npu::profiling_type.name()] = ov::intel_npu::ProfilingType::INFER;
    configuration[ov::enable_profiling.name()] = true;
    ov::CompiledModel compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));

    std::stringstream export_stream;
    compiled_model.export_model(export_stream);

    configuration[ov::intel_npu::profiling_type.name()] = ov::intel_npu::ProfilingType::MODEL;
    ov::CompiledModel imported_model;
    OV_ASSERT_NO_THROW(imported_model = core->import_model(export_stream, target_device, configuration));

    ov::InferRequest inferReq;
    OV_ASSERT_NO_THROW(inferReq = imported_model.create_infer_request());
    ASSERT_ANY_THROW(inferReq.infer());

    ov::InferRequest inferProfilingReq;
    OV_ASSERT_NO_THROW(inferProfilingReq = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inferProfilingReq.infer());
    EXPECT_FALSE(inferProfilingReq.get_profiling_info().empty());
}

TEST_P(ProfilingBlobInferOnly, NpuInferProfilerDestructorReportsL0Latency) {
    utils::LoggerLevelGuard level_guard(::intel_npu::Logger::global().level());
    configuration[ov::intel_npu::profiling_type.name()] = ov::intel_npu::ProfilingType::INFER;
    configuration[ov::log::level.name()] = ov::log::Level::INFO;
    configuration[ov::enable_profiling.name()] = true;
    ov::CompiledModel profiled_model;
    OV_ASSERT_NO_THROW(profiled_model = core->compile_model(ov_model, target_device, configuration));

    configuration[ov::enable_profiling.name()] = false;
    ov::CompiledModel unprofiled_model;
    OV_ASSERT_NO_THROW(unprofiled_model = core->compile_model(ov_model, target_device, configuration));

    const auto capture_request_logs = [](ov::CompiledModel& model, bool run_inference) {
        std::string logs;
        std::mutex logs_mutex;
        std::function<void(std::string_view)> log_callback = [&](std::string_view message) {
            std::lock_guard<std::mutex> lock(logs_mutex);
            logs.append(message);
            logs.push_back('\n');
        };

        {
            utils::LogCallbackGuard callback_guard(log_callback);
            {
                ov::InferRequest request = model.create_infer_request();
                if (run_inference) {
                    request.infer();
                }
                std::lock_guard<std::mutex> lock(logs_mutex);
                EXPECT_THAT(logs, ::testing::Not(HasSubstr("L0 latency ")));
            }
        }
        return logs;
    };

    const std::string profiled_logs = capture_request_logs(profiled_model, true);
    EXPECT_TRUE(std::regex_search(profiled_logs, std::regex("L0 latency AVG: [0-9]+\\.[0-9]{3} ms"))) << profiled_logs;
    EXPECT_TRUE(std::regex_search(profiled_logs, std::regex("L0 latency MIN: [0-9]+\\.[0-9]{3} ms"))) << profiled_logs;
    EXPECT_TRUE(std::regex_search(profiled_logs, std::regex("L0 latency MAX: [0-9]+\\.[0-9]{3} ms"))) << profiled_logs;

    EXPECT_THAT(capture_request_logs(profiled_model, false), ::testing::Not(HasSubstr("L0 latency ")));
    EXPECT_THAT(capture_request_logs(unprofiled_model, true), ::testing::Not(HasSubstr("L0 latency ")));
}

TEST_P(ProfilingBlobInferOnly, CacheDirDoesNotReuseBlobAcrossProfilingTypes) {
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> initStructs = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (initStructs->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 16)) {
        GTEST_SKIP() << "Skip since driver extension version is lower than expected";
    }

    m_cache_dir = generateCacheDirName(GetTestName());
    core->set_property({ov::cache_dir(m_cache_dir)});

    // warm cache with layer profiling blob
    configuration[ov::enable_profiling.name()] = true;
    configuration[ov::intel_npu::profiling_type.name()] = ov::intel_npu::ProfilingType::MODEL;
    ov::CompiledModel model_profiled;
    OV_ASSERT_NO_THROW(model_profiled = core->compile_model(ov_model, target_device, configuration));
    EXPECT_FALSE(model_profiled.get_property(ov::loaded_from_cache));

    // same PERF_COUNT, only PROFILING_TYPE differs: must be a cache miss
    configuration[ov::intel_npu::profiling_type.name()] = ov::intel_npu::ProfilingType::INFER;
    ov::CompiledModel infer_profiled;
    OV_ASSERT_NO_THROW(infer_profiled = core->compile_model(ov_model, target_device, configuration));
    EXPECT_FALSE(infer_profiled.get_property(ov::loaded_from_cache));
}

TEST_P(InferRequestRunTests, MultipleExecutorTestsSyncInfers) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::CompiledModel compiled_model;

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(input = compiled_model.input());
    OV_ASSERT_NO_THROW(output = compiled_model.output());

    const int inferReqNumber = 256;
    ov::InferRequest inferReq;
    ov::Tensor input_tensor;
    for (int i = 0; i < inferReqNumber; ++i) {
        OV_ASSERT_NO_THROW(inferReq = compiled_model.create_infer_request());
        OV_ASSERT_NO_THROW(input_tensor = inferReq.get_tensor(input));
        OV_ASSERT_NO_THROW(inferReq.set_input_tensor(input_tensor));
        OV_ASSERT_NO_THROW(inferReq.infer());
        OV_ASSERT_NO_THROW(inferReq.get_tensor(output));
    }
}

TEST_P(InferRequestRunTests, CheckOutputDataFromTwoRuns) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;
    ov::InferRequest inference_request;
    ov::Tensor first_output;
    ov::Tensor second_output;
    float* data;

    {
        OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
        OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
        auto tensor = inference_request.get_input_tensor();
        const size_t byte_size = tensor.get_byte_size();
        data = new float[byte_size / sizeof(float)];
        memset(data, 1, byte_size);
        ov::Tensor input_data_tensor{ov::element::f32, tensor.get_shape(), data};
        OV_ASSERT_NO_THROW(inference_request.set_input_tensor(input_data_tensor));
        OV_ASSERT_NO_THROW(inference_request.infer());
    }
    first_output = inference_request.get_output_tensor(0);

    for (int i = 0; i < 10; i++) {
        delete[] data;
        compiled_model = {};
        inference_request = {};

        {
            OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
            OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
            auto tensor = inference_request.get_input_tensor();
            const size_t byte_size = tensor.get_byte_size();
            data = new float[byte_size / sizeof(float)];
            memset(data, 1, byte_size);
            ov::Tensor input_data_tensor{ov::element::f32, tensor.get_shape(), data};
            OV_ASSERT_NO_THROW(inference_request.set_input_tensor(input_data_tensor));
            OV_ASSERT_NO_THROW(inference_request.infer());
        }
        second_output = inference_request.get_output_tensor(0);

        EXPECT_NE(first_output.data(), second_output.data());
        EXPECT_EQ(memcmp(first_output.data(), second_output.data(), second_output.get_byte_size()), 0);
    }
}

TEST_P(InferRequestRunTests, CheckOutputDataFromMultipleRunsUsingSameL0Tensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;
    ov::InferRequest inference_request;
    ov::Tensor first_output;
    ov::Tensor second_output;
    ov::Tensor global_input;

    {
        OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
        OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
        global_input = inference_request.get_input_tensor();
        const size_t byte_size = global_input.get_byte_size();
        memset(global_input.data(), 1, byte_size);
        OV_ASSERT_NO_THROW(inference_request.infer());
    }
    first_output = inference_request.get_output_tensor(0);

    for (int i = 0; i < 10; i++) {
        compiled_model = {};
        inference_request = {};

        {
            OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
            OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
            OV_ASSERT_NO_THROW(inference_request.set_input_tensor(global_input));
            OV_ASSERT_NO_THROW(inference_request.infer());
        }
        second_output = inference_request.get_output_tensor(0);

        EXPECT_NE(first_output.data(), second_output.data());
        EXPECT_EQ(memcmp(first_output.data(), second_output.data(), second_output.get_byte_size()), 0);
    }
}

TEST_P(InferRequestRunTests, RecreateL0TensorIfNeeded) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;
    ov::InferRequest inference_request;
    ov::Tensor first_output;
    ov::Tensor second_output;
    ov::Tensor global_input;
    float* data;

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    global_input = inference_request.get_input_tensor();
    memset(global_input.data(), 1, global_input.get_byte_size());
    OV_ASSERT_NO_THROW(inference_request.infer());
    first_output = inference_request.get_output_tensor(0);

    compiled_model = {};
    inference_request = {};

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inference_request.set_input_tensor(global_input));
    OV_ASSERT_NO_THROW(inference_request.infer());
    second_output = inference_request.get_output_tensor(0);

    EXPECT_NE(first_output.data(), second_output.data());
    EXPECT_EQ(memcmp(first_output.data(), second_output.data(), second_output.get_byte_size()), 0);

    for (int i = 0; i < 10; i++) {
        {
            const size_t byte_size = global_input.get_byte_size();
            data = new float[byte_size / sizeof(float)];
            memset(data, 1, byte_size);
            ov::Tensor input_data_tensor{ov::element::f32, global_input.get_shape(), data};
            OV_ASSERT_NO_THROW(inference_request.set_input_tensor(input_data_tensor));
            OV_ASSERT_NO_THROW(inference_request.infer());
        }
        second_output = inference_request.get_output_tensor(0);

        EXPECT_NE(first_output.data(), second_output.data());
        EXPECT_EQ(memcmp(first_output.data(), second_output.data(), second_output.get_byte_size()), 0);

        delete[] data;
    }
}

TEST_P(InferRequestRunTests, RunWithConstData) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;
    ov::InferRequest inference_request;
    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    const auto tensor = inference_request.get_input_tensor();
    const std::vector<float> data(tensor.get_byte_size() / sizeof(float));
    OV_ASSERT_NO_THROW(inference_request.set_input_tensor({ov::element::f32, tensor.get_shape(), data.data()}));
    OV_ASSERT_NO_THROW(inference_request.infer());
}

using RandomTensorOverZeroTensorRunTests = InferRequestRunTests;

TEST_P(RandomTensorOverZeroTensorRunTests, SetRandomTensorOverZeroTensor0) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;

    auto shape = Shape{1, 2, 2, 2};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    auto input_zero_tensor = inference_request.get_input_tensor(0);
    auto* input_zero_data = input_zero_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_zero_data[i] = 5.f;
    }

    inference_request.infer();  // Adds '1' to each element

    auto output_tensor = inference_request.get_output_tensor(0);
    auto* output_data = output_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(output_data[i], 6.f, 1e-5) << "Expected=6, actual=" << output_data[i] << " for index " << i;
    }

    float* buffer = new float[shape_size];
    ov::Tensor tensor{element::f32, shape, buffer};
    auto* input_data = tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 9.f;
    }

    inference_request.set_input_tensor(tensor);
    inference_request.infer();  // Adds '1' to each element
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(output_data[i], 10.f, 1e-5) << "Expected=10, actual=" << output_data[i] << " for index " << i;
    }

    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(input_zero_data[i], 5.f, 1e-5) << "Expected=5, actual=" << input_zero_data[i] << " for index " << i;
    }

    delete[] buffer;
}

TEST_P(RandomTensorOverZeroTensorRunTests, SetRandomTensorOverZeroTensor1) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;

    auto shape = Shape{1, 2, 2, 2};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request0, inference_request1;
    inference_request0 = compiled_model.create_infer_request();
    inference_request1 = compiled_model.create_infer_request();

    auto input_zero_tensor = inference_request0.get_input_tensor(0);
    auto* input_zero_data = input_zero_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_zero_data[i] = 5.f;
    }

    inference_request0.infer();  // Adds '1' to each element

    auto output_tensor0 = inference_request0.get_output_tensor(0);
    auto* output_data0 = output_tensor0.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(output_data0[i], 6.f, 1e-5) << "Expected=6, actual=" << output_data0[i] << " for index " << i;
    }

    inference_request1.set_input_tensor(output_tensor0);
    inference_request1.infer();  // Adds '1' to each element

    auto output_tensor1 = inference_request1.get_output_tensor(0);
    auto* output_data1 = output_tensor1.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(output_data1[i], 7.f, 1e-5) << "Expected=7, actual=" << output_data1[i] << " for index " << i;
    }

    float* buffer = new float[shape_size];
    ov::Tensor tensor{element::f32, shape, buffer};
    auto* input_data = tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 9.f;
    }

    inference_request1.set_input_tensor(tensor);
    inference_request1.infer();  // Adds '1' to each element

    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(output_data1[i], 10.f, 1e-5) << "Expected=10, actual=" << output_data1[i] << " for index " << i;
    }

    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(output_data0[i], 6.f, 1e-5) << "Expected=6, actual=" << output_data0[i] << " for index " << i;
    }

    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(input_zero_data[i], 5.f, 1e-5) << "Expected=5, actual=" << input_zero_data[i] << " for index " << i;
    }

    delete[] buffer;
}

using BatchingRunTests = InferRequestRunTests;

TEST_P(BatchingRunTests, CheckBatchingSupportInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;

    ov::InferRequest inference_request;
    auto batch_shape = Shape{4, 2, 32, 32};
    std::shared_ptr<ov::Model> ov_model_batch = createModel(element::f32, batch_shape, "N...");

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model_batch, target_device, configuration));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inference_request.infer());
}

TEST_P(BatchingRunTests, CheckBatchingSupportAsync) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;
    ov::InferRequest inference_request;
    auto batch_shape = Shape{4, 2, 32, 32};
    std::shared_ptr<ov::Model> ov_model_batch = createModel(element::f32, batch_shape, "N...");

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model_batch, target_device, configuration));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inference_request.start_async());
    inference_request.wait();
}

TEST_P(BatchingRunTests, UseCompilerBatchingErrorPluginBatching) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::CompiledModel compiled_model;

    ov::InferRequest inference_request;
    std::shared_ptr<ov::Model> ov_model_batch = getDefaultNGraphFunctionForTheDeviceNPU({4, 2, 32, 32});

    auto batch_mode = configuration[ov::intel_npu::batch_mode.name()].as<std::string>();
    try {
        compiled_model = core->compile_model(ov_model_batch, target_device, configuration);
        inference_request = compiled_model.create_infer_request();
        inference_request.start_async();
        inference_request.wait();
    } catch (std::exception& ex) {
        if (batch_mode != "PLUGIN") {
            ASSERT_FALSE(true) << ex.what();
        }
    }
}

TEST_P(BatchingRunTests, SetInputTensorInfer) {
    auto batch_shape = Shape{4, 2, 2, 2};
    auto shape_size = ov::shape_size(batch_shape);
    auto model = createModel(element::f32, batch_shape, "N...");
    float* buffer = new float[shape_size];

    ov::CompiledModel compiled_model;

    compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    ov::Tensor tensor{element::f32, batch_shape, buffer};

    inference_request.set_input_tensor(tensor);
    auto actual_tensor = inference_request.get_output_tensor(0);
    auto* actual = actual_tensor.data<float>();
    auto* input_data = tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 5.f;
    }

    inference_request.infer();  // Adds '1' to each element
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(actual[i], 6.f, 1e-5) << "Expected=6, actual=" << actual[i] << " for index " << i;
    }
}

TEST_P(BatchingRunTests, SetInputTensorAsync) {
    auto batch_shape = Shape{4, 2, 2, 2};
    auto shape_size = ov::shape_size(batch_shape);
    auto model = createModel(element::f32, batch_shape, "N...");
    float* buffer = new float[shape_size];

    ov::CompiledModel compiled_model;

    compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    ov::Tensor tensor{element::f32, batch_shape, buffer};

    inference_request.set_input_tensor(tensor);
    auto actual_tensor = inference_request.get_output_tensor(0);
    auto* actual = actual_tensor.data<float>();
    auto* input_data = tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 5.f;
    }

    inference_request.start_async();  // Adds '1' to each element
    inference_request.wait_for(std::chrono::milliseconds(1000));
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(actual[i], 6.f, 1e-5) << "Expected=6, actual=" << actual[i] << " for index " << i;
    }
}

TEST_P(BatchingRunTests, SetInputTensorInfer_Caching) {
    auto batch_shape = Shape{4, 2, 2, 2};
    auto shape_size = ov::shape_size(batch_shape);
    auto model = createModel(element::f32, batch_shape, "N...");
    float* buffer = new float[shape_size];

    ov::CompiledModel compiled_model;

    m_cache_dir = generateCacheDirName(GetTestName());
    core->set_property({ov::cache_dir(m_cache_dir)});
    auto compiled_model_no_cache = core->compile_model(model, target_device, configuration);
    compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    ov::Tensor tensor{element::f32, batch_shape, buffer};

    inference_request.set_input_tensor(tensor);
    auto actual_tensor = inference_request.get_output_tensor(0);
    auto* actual = actual_tensor.data<float>();
    auto* input_data = tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 5.f;
    }

    inference_request.infer();  // Adds '1' to each element
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(actual[i], 6.f, 1e-5) << "Expected=6, actual=" << actual[i] << " for index " << i;
    }

    delete[] buffer;
}

TEST_P(BatchingRunTests, CheckTwoRunsInfer) {
    auto batch_shape = Shape{4, 2, 2, 2};
    auto shape_size = ov::shape_size(batch_shape);
    auto model = createModel(element::f32, batch_shape, "N...");
    float* buffer = new float[shape_size];

    ov::CompiledModel compiled_model;

    auto context = core->get_default_context(target_device);

    compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    ov::Tensor tensor{element::f32, batch_shape, buffer};

    inference_request.set_input_tensor(tensor);
    auto actual_tensor = inference_request.get_output_tensor(0);
    auto* actual = actual_tensor.data<float>();
    auto* input_data = tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 5.f;
    }
    inference_request.infer();  // Adds '1' to each element
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(actual[i], 6.f, 1e-5) << "Expected=6, actual=" << actual[i] << " for index " << i;
    }

    auto l0_host_input_tensor = context.create_host_tensor(ov::element::f32, batch_shape);
    auto l0_host_output_tensor = context.create_host_tensor(ov::element::f32, actual_tensor.get_shape());

    auto* input_data_host_tensor = l0_host_input_tensor.data();
    input_data = reinterpret_cast<float*>(input_data_host_tensor);
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 5.f;
    }
    inference_request.set_input_tensor(l0_host_input_tensor);
    inference_request.set_output_tensor(l0_host_output_tensor);
    inference_request.infer();

    auto* actual_host_tensor = l0_host_output_tensor.data();
    actual = reinterpret_cast<float*>(actual_host_tensor);
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(actual[i], 6.f, 1e-5) << "Expected=6, actual=" << actual[i] << " for index " << i;
    }

    delete[] buffer;
}

using RunSeqTests = InferRequestRunTests;

TEST_P(RunSeqTests, CheckMultipleRunsSeq0) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    auto shape = Shape{1, 64, 64, 256};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    ov::CompiledModel compiled_model;

    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;

    resetGlobalExecutors();
    compiled_model = core->compile_model(model, target_device, configuration);

    const uint32_t inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);
    for (uint32_t i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();
        output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
    }

    EXPECT_EQ(getGlobalExecutorsNumber(), 0)
        << "The compiled model shall use dedicated executors when SHARED_COMMON_QUEUE is disabled";

    inference_request[0].set_input_tensor(input_tensor);
    inference_request[0].set_output_tensor(output_tensor[0]);

    const uint32_t runs = 10;
    for (uint32_t z = 0; z < runs; z++) {
        auto* input_data = reinterpret_cast<float*>(input_tensor.data());
        for (size_t i = 0; i < shape_size; ++i) {
            input_data[i] = static_cast<float>(z);
        }

        inference_request[0].start_async();  // Adds '1' to each element

        for (uint32_t i = 1; i < inferences; i++) {
            inference_request[i].set_input_tensor(output_tensor[i - 1]);
            inference_request[i].set_output_tensor(output_tensor[i]);

            inference_request[i].start_async();  // Adds '1' to each element
        }

        inference_request[inferences - 1].wait();

        float expected_result = static_cast<float>(z) + 1.f;

        for (uint32_t i = 0; i < inferences; i++) {
            auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
            for (size_t j = 0; j < shape_size; ++j) {
                ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                    << "Run=" << z << "Output=" << i << " Expected=" << expected_result
                    << ", actual=" << output_tensor_data[j] << " for index " << j;
            }
            expected_result++;
        }
    }
}

TEST_P(RunSeqTests, CheckMultipleRunsSeq1) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    auto shape = Shape{1, 64, 64, 256};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    ov::CompiledModel compiled_model;

    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;

    resetGlobalExecutors();
    compiled_model = core->compile_model(model, target_device, configuration);

    const int inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);

    for (int i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();
        output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
    }

    EXPECT_EQ(getGlobalExecutorsNumber(), 0)
        << "The compiled model shall use dedicated executors when SHARED_COMMON_QUEUE is disabled";

    inference_request[inferences - 1].set_input_tensor(input_tensor);
    inference_request[inferences - 1].set_output_tensor(output_tensor[inferences - 1]);

    const int runs = 10;
    for (int z = 0; z < runs; z++) {
        auto* input_data = reinterpret_cast<float*>(input_tensor.data());
        for (size_t i = 0; i < shape_size; ++i) {
            input_data[i] = static_cast<float>(z);
        }

        inference_request[inferences - 1].start_async();  // Adds '1' to each element

        for (int i = inferences - 2; i >= 0; i--) {
            inference_request[i].set_input_tensor(output_tensor[i + 1]);
            inference_request[i].set_output_tensor(output_tensor[i]);

            inference_request[i].start_async();  // Adds '1' to each element
        }

        inference_request[0].wait();

        float expected_result = static_cast<float>(z) + 1.f;

        for (int i = inferences - 1; i >= 0; i--) {
            auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
            for (size_t j = 0; j < shape_size; ++j) {
                ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                    << "Run=" << z << "Output=" << i << " Expected=" << expected_result
                    << ", actual=" << output_tensor_data[j] << " for index " << j;
            }
            expected_result++;
        }
    }
}

TEST_P(RunSeqTests, CheckMultipleRunsSeq2) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    auto shape = Shape{1, 64, 64, 256};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    ov::CompiledModel compiled_model;

    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;

    resetGlobalExecutors();
    compiled_model = core->compile_model(model, target_device, configuration);

    const int inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);

    for (int i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();
        output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
    }

    EXPECT_EQ(getGlobalExecutorsNumber(), 0)
        << "The compiled model shall use dedicated executors when SHARED_COMMON_QUEUE is disabled";

    inference_request[inferences - 1].set_input_tensor(input_tensor);
    inference_request[inferences - 1].set_output_tensor(output_tensor[inferences - 1]);

    auto* input_data = reinterpret_cast<float*>(input_tensor.data());
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 1.f;
    }

    inference_request[inferences - 1].start_async();

    for (int i = inferences - 2; i >= 0; i--) {
        inference_request[i].set_input_tensor(output_tensor[i + 1]);
        inference_request[i].set_output_tensor(output_tensor[i]);

        inference_request[i].start_async();
    }

    inference_request[0].wait();

    auto supportedProperties = core->get_property("NPU", supported_properties.name()).as<std::vector<PropertyName>>();

    bool isRunInferencesSequentially =
        std::any_of(supportedProperties.begin(), supportedProperties.end(), [](const PropertyName& property) {
            return property == intel_npu::run_inferences_sequentially.name();
        });

    if (::intel_npu::ZeroInitStructsHolder::getInstance()->getCommandQueueDdiTable().version() >=
        ZE_MAKE_VERSION(1, 1)) {
        ASSERT_TRUE(isRunInferencesSequentially);

        inference_request[5].start_async();
        inference_request[5].wait();
    } else {
        ASSERT_TRUE(!isRunInferencesSequentially);
        try {
            inference_request[5].start_async();
            inference_request[5].wait();
        } catch (const std::exception& ex) {
            ASSERT_FALSE(false) << ex.what();
            return;
        }

        ASSERT_FALSE(true) << "Exception is expected but it didn't throw any exception!";
    }
}

TEST_P(RunSeqTests, CheckMultipleRunsSeq3) {
    auto shape = Shape{1, 64, 64, 256};
    auto model = createModel(element::f32, shape, "N...");

    ov::CompiledModel compiled_model;

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;

    resetGlobalExecutors();
    compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    EXPECT_EQ(getGlobalExecutorsNumber(), 0)
        << "The compiled model shall use dedicated executors when SHARED_COMMON_QUEUE is disabled";

    OV_EXPECT_THROW(inference_request.infer(),
                    ov::Exception,
                    HasSubstr("Only start async is supported when RUN_INFERENCES_SEQUENTIALLY is enabled!"));
}

TEST_P(RunSeqTests, CheckMultipleRunsSeq4) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    ov::CompiledModel compiled_model;

    auto shape = Shape{1, 64, 64, 256};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;

    resetGlobalExecutors();
    compiled_model = core->compile_model(model, target_device, configuration);

    const int inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);

    for (int i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();
        output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
    }

    EXPECT_EQ(getGlobalExecutorsNumber(), 0)
        << "The compiled model shall use dedicated executors when SHARED_COMMON_QUEUE is disabled";

    const int runs = 10;
    for (int z = 0; z < runs; z++) {
        auto* input_data = reinterpret_cast<float*>(input_tensor.data());
        for (size_t i = 0; i < shape_size; ++i) {
            input_data[i] = static_cast<float>(z);
        }

        if (z % 2) {
            inference_request[inferences - 1].set_input_tensor(input_tensor);
            inference_request[inferences - 1].set_output_tensor(output_tensor[inferences - 1]);

            inference_request[inferences - 1].start_async();  // Adds '1' to each element

            for (int i = inferences - 2; i >= 0; i--) {
                inference_request[i].set_input_tensor(output_tensor[i + 1]);
                inference_request[i].set_output_tensor(output_tensor[i]);

                inference_request[i].start_async();  // Adds '1' to each element
            }

            inference_request[0].wait();

            float expected_result = static_cast<float>(z) + 1.f;

            for (int i = inferences - 1; i >= 0; i--) {
                auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
                for (size_t j = 0; j < shape_size; ++j) {
                    ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                        << "Run=" << z << "Output=" << i << " Expected=" << expected_result
                        << ", actual=" << output_tensor_data[j] << " for index " << j;
                }
                expected_result++;
            }
        } else {
            inference_request[0].set_input_tensor(input_tensor);
            inference_request[0].set_output_tensor(output_tensor[0]);

            inference_request[0].start_async();  // Adds '1' to each element

            for (uint32_t i = 1; i < inferences; i++) {
                inference_request[i].set_input_tensor(output_tensor[i - 1]);
                inference_request[i].set_output_tensor(output_tensor[i]);

                inference_request[i].start_async();  // Adds '1' to each element
            }

            inference_request[inferences - 1].wait();

            float expected_result = static_cast<float>(z) + 1.f;

            for (uint32_t i = 0; i < inferences; i++) {
                auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
                for (size_t j = 0; j < shape_size; ++j) {
                    ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                        << "Run=" << z << "Output=" << i << " Expected=" << expected_result
                        << ", actual=" << output_tensor_data[j] << " for index " << j;
                }
                expected_result++;
            }
        }
    }
}

TEST_P(RunSeqTests, CheckTurboWithMultipleRunsSeq) {
    bool turboSupported = isTurboSupported();
    if (!turboSupported) {
        GTEST_SKIP() << "Turbo is not supported by the current backend/driver.";
    }

    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    auto shape = Shape{1, 64, 64, 256};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model;

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    configuration[intel_npu::turbo.name()] = true;

    resetGlobalExecutors();
    compiled_model = core->compile_model(model, target_device, configuration);

    const int inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);

    for (int i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();
        output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
    }

    EXPECT_EQ(getGlobalExecutorsNumber(), 0)
        << "The compiled model shall use dedicated executors when SHARED_COMMON_QUEUE is disabled";

    const int runs = 10;
    for (int z = 0; z < runs; z++) {
        auto* input_data = reinterpret_cast<float*>(input_tensor.data());
        for (size_t i = 0; i < shape_size; ++i) {
            input_data[i] = static_cast<float>(z);
        }

        inference_request[inferences - 1].set_input_tensor(input_tensor);
        inference_request[inferences - 1].set_output_tensor(output_tensor[inferences - 1]);

        inference_request[inferences - 1].start_async();  // Adds '1' to each element

        for (int i = inferences - 2; i >= 0; i--) {
            inference_request[i].set_input_tensor(output_tensor[i + 1]);
            inference_request[i].set_output_tensor(output_tensor[i]);

            inference_request[i].start_async();  // Adds '1' to each element
        }

        inference_request[0].wait();

        float expected_result = static_cast<float>(z) + 1.f;

        for (int i = inferences - 1; i >= 0; i--) {
            auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
            for (size_t j = 0; j < shape_size; ++j) {
                ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                    << "Run=" << z << "Output=" << i << " Expected=" << expected_result
                    << ", actual=" << output_tensor_data[j] << " for index " << j;
            }
            expected_result++;
        }
    }
}

TEST_P(RunSeqTests, CheckMultipleCompiledModelsWithSharedCommonQueue) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }

    setTilesIfSupported();

    constexpr size_t modelCount = 8;
    const auto shape = Shape{1, 64, 64, 256};
    const auto shapeSize = ov::shape_size(shape);
    const auto model = createModel(element::f32, shape, "N...");
    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    configuration[ov::intel_npu::shared_common_queue.name()] = true;

    std::array<ov::CompiledModel, modelCount> compiledModels;
    std::array<ov::InferRequest, modelCount> inferenceRequests;
    std::array<ov::Tensor, modelCount> outputTensors;
    ov::Tensor inputTensor = context.create_host_tensor(ov::element::f32, shape);

    resetGlobalExecutors();
    for (size_t modelIndex = 0; modelIndex < modelCount; ++modelIndex) {
        OV_ASSERT_NO_THROW(compiledModels[modelIndex] = core->compile_model(model, target_device, configuration));
        inferenceRequests[modelIndex] = compiledModels[modelIndex].create_infer_request();
        outputTensors[modelIndex] = context.create_host_tensor(ov::element::f32, shape);
    }

    // All compiled models use the same command queue configuration, therefore they shall share a single pair of
    // start/wait inference executors.
    EXPECT_EQ(getGlobalExecutorsNumber(), 2)
        << "All compiled models shall share the same pair of global start/wait inference executors";

    for (size_t run = 0; run < 10; ++run) {
        auto* inputData = reinterpret_cast<float*>(inputTensor.data());
        const auto inputValue = static_cast<float>(run);
        std::fill(inputData, inputData + shapeSize, inputValue);

        inferenceRequests[0].set_input_tensor(inputTensor);
        inferenceRequests[0].set_output_tensor(outputTensors[0]);
        inferenceRequests[0].start_async();

        for (size_t modelIndex = 1; modelIndex < modelCount; ++modelIndex) {
            inferenceRequests[modelIndex].set_input_tensor(outputTensors[modelIndex - 1]);
            inferenceRequests[modelIndex].set_output_tensor(outputTensors[modelIndex]);
            inferenceRequests[modelIndex].start_async();
        }

        inferenceRequests[modelCount - 1].wait();

        for (size_t modelIndex = 0; modelIndex < modelCount; ++modelIndex) {
            const auto* outputData = reinterpret_cast<const float*>(outputTensors[modelIndex].data());
            const auto expectedValue = static_cast<float>(run + modelIndex + 1);
            for (size_t elementIndex = 0; elementIndex < shapeSize; ++elementIndex) {
                ASSERT_NEAR(outputData[elementIndex], expectedValue, 1e-5)
                    << "Run=" << run << " Model=" << modelIndex << " Expected=" << expectedValue
                    << ", actual=" << outputData[elementIndex] << " for index " << elementIndex;
            }
        }
    }
}

TEST_P(RunSeqTests, CheckMultipleCompiledModelsWithSharedCommonQueueSetProperty) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }

    setTilesIfSupported();

    constexpr size_t modelCount = 8;
    const auto shape = Shape{1, 64, 64, 256};
    const auto shapeSize = ov::shape_size(shape);
    const auto model = createModel(element::f32, shape, "N...");
    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    configuration[ov::intel_npu::shared_common_queue.name()] = true;

    core->set_property("NPU", configuration);

    std::array<ov::CompiledModel, modelCount> compiledModels;
    std::array<ov::InferRequest, modelCount> inferenceRequests;
    std::array<ov::Tensor, modelCount> outputTensors;
    ov::Tensor inputTensor = context.create_host_tensor(ov::element::f32, shape);

    resetGlobalExecutors();
    for (size_t modelIndex = 0; modelIndex < modelCount; ++modelIndex) {
        OV_ASSERT_NO_THROW(compiledModels[modelIndex] = core->compile_model(model, target_device));
        inferenceRequests[modelIndex] = compiledModels[modelIndex].create_infer_request();
        outputTensors[modelIndex] = context.create_host_tensor(ov::element::f32, shape);
    }

    // All compiled models use the same command queue configuration, therefore they shall share a single pair of
    // start/wait inference executors.
    EXPECT_EQ(getGlobalExecutorsNumber(), 2)
        << "All compiled models shall share the same pair of global start/wait inference executors";

    for (size_t run = 0; run < 10; ++run) {
        auto* inputData = reinterpret_cast<float*>(inputTensor.data());
        const auto inputValue = static_cast<float>(run);
        std::fill(inputData, inputData + shapeSize, inputValue);

        inferenceRequests[0].set_input_tensor(inputTensor);
        inferenceRequests[0].set_output_tensor(outputTensors[0]);
        inferenceRequests[0].start_async();

        for (size_t modelIndex = 1; modelIndex < modelCount; ++modelIndex) {
            inferenceRequests[modelIndex].set_input_tensor(outputTensors[modelIndex - 1]);
            inferenceRequests[modelIndex].set_output_tensor(outputTensors[modelIndex]);
            inferenceRequests[modelIndex].start_async();
        }

        inferenceRequests[modelCount - 1].wait();

        for (size_t modelIndex = 0; modelIndex < modelCount; ++modelIndex) {
            const auto* outputData = reinterpret_cast<const float*>(outputTensors[modelIndex].data());
            const auto expectedValue = static_cast<float>(run + modelIndex + 1);
            for (size_t elementIndex = 0; elementIndex < shapeSize; ++elementIndex) {
                ASSERT_NEAR(outputData[elementIndex], expectedValue, 1e-5)
                    << "Run=" << run << " Model=" << modelIndex << " Expected=" << expectedValue
                    << ", actual=" << outputData[elementIndex] << " for index " << elementIndex;
            }
        }
    }
}

TEST_P(RunSeqTests, CheckTwoPipelinesWithSharedCommonQueue) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }

    setTilesIfSupported();

    // Two different command queue configurations shall lead to four global executors.
    runSharedCommonQueuePipelines({ov::hint::Priority::LOW, ov::hint::Priority::HIGH});
}

TEST_P(RunSeqTests, CheckThreePipelinesWithSharedCommonQueue) {
    bool run_inferences_sequentially_supported = isRunInferencesSequentiallySupported();
    if (!run_inferences_sequentially_supported) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }

    setTilesIfSupported();

    // Three different command queue configurations shall lead to six global executors.
    runSharedCommonQueuePipelines({ov::hint::Priority::LOW, ov::hint::Priority::MEDIUM, ov::hint::Priority::HIGH});
}

TEST_P(RunSeqTests, CheckRunSeqWithSharedCommonQueue) {
    const ov::AnyMap configurationWithSharedQueue = {
        {ov::intel_npu::run_inferences_sequentially.name(), true},
        {ov::intel_npu::shared_common_queue.name(), true},
    };
    const bool commandQueueSupported =
        ::intel_npu::ZeroInitStructsHolder::getInstance()->getCommandQueueDdiTable().version() >= ZE_MAKE_VERSION(1, 1);

    {
        ov::Core testCore;
        static_cast<void>(testCore.get_property(target_device, ov::supported_properties));  // Initialize NPU plugin
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.set_property(target_device, configurationWithSharedQueue));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(testCore.set_property(target_device, configurationWithSharedQueue),
                                          ov::Exception,
                                          "Unsupported configuration key: NPU_RUN_INFERENCES_SEQUENTIALLY");
        }
    }

    {
        ov::Core testCore;
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.compile_model(ov_model, target_device, configurationWithSharedQueue));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(
                testCore.compile_model(ov_model, target_device, configurationWithSharedQueue),
                ov::Exception,
                "[ NOT_FOUND ] Option 'NPU_RUN_INFERENCES_SEQUENTIALLY' is not supported for current configuration");
        }
    }

    {
        ov::Core testCore;
        std::stringstream exportedModel;
        OV_ASSERT_NO_THROW(testCore.compile_model(ov_model, target_device).export_model(exportedModel));

        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.import_model(exportedModel, target_device, configurationWithSharedQueue));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(
                testCore.import_model(exportedModel, target_device, configurationWithSharedQueue),
                ov::Exception,
                "[ NOT_FOUND ] Option 'NPU_RUN_INFERENCES_SEQUENTIALLY' is not supported for current configuration");
        }
    }
}

TEST_P(RunSeqTests, CheckSharedCommonQueueAfterRunSeqSetProperty) {
    const ov::AnyMap runSeqConfiguration = {{ov::intel_npu::run_inferences_sequentially.name(), true}};
    const ov::AnyMap sharedQueueConfiguration = {{ov::intel_npu::shared_common_queue.name(), true}};
    const bool commandQueueSupported =
        ::intel_npu::ZeroInitStructsHolder::getInstance()->getCommandQueueDdiTable().version() >= ZE_MAKE_VERSION(1, 1);

    {
        ov::Core testCore;
        static_cast<void>(testCore.get_property(target_device, ov::supported_properties));  // Initialize NPU plugin
        OV_ASSERT_NO_THROW(testCore.set_property(target_device, runSeqConfiguration));
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.set_property(target_device, sharedQueueConfiguration));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(testCore.set_property(target_device, sharedQueueConfiguration),
                                          ov::Exception,
                                          ov::intel_npu::shared_common_queue.name());
        }
    }

    {
        ov::Core testCore;
        static_cast<void>(testCore.get_property(target_device, ov::supported_properties));  // Initialize NPU plugin
        OV_ASSERT_NO_THROW(testCore.set_property(target_device, runSeqConfiguration));
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.compile_model(ov_model, target_device, sharedQueueConfiguration));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(testCore.compile_model(ov_model, target_device, sharedQueueConfiguration),
                                          ov::Exception,
                                          ov::intel_npu::shared_common_queue.name());
        }
    }

    {
        ov::Core testCore;
        std::stringstream exportedModel;
        OV_ASSERT_NO_THROW(testCore.compile_model(ov_model, target_device).export_model(exportedModel));
        OV_ASSERT_NO_THROW(testCore.set_property(target_device, runSeqConfiguration));
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.import_model(exportedModel, target_device, sharedQueueConfiguration));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(testCore.import_model(exportedModel, target_device, sharedQueueConfiguration),
                                          ov::Exception,
                                          ov::intel_npu::shared_common_queue.name());
        }
    }
}

TEST_P(RunSeqTests, CheckRunSeqAfterSharedCommonQueueSetProperty) {
    const ov::AnyMap sharedQueueConfiguration = {{ov::intel_npu::shared_common_queue.name(), true}};
    const ov::AnyMap runSeqConfiguration = {{ov::intel_npu::run_inferences_sequentially.name(), true}};
    const bool commandQueueSupported =
        ::intel_npu::ZeroInitStructsHolder::getInstance()->getCommandQueueDdiTable().version() >= ZE_MAKE_VERSION(1, 1);

    {
        ov::Core testCore;
        static_cast<void>(testCore.get_property(target_device, ov::supported_properties));  // Initialize NPU plugin
        OV_ASSERT_NO_THROW(testCore.set_property(target_device, sharedQueueConfiguration));
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.set_property(target_device, runSeqConfiguration));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(testCore.set_property(target_device, runSeqConfiguration),
                                          ov::Exception,
                                          ov::intel_npu::run_inferences_sequentially.name());
        }
    }

    {
        ov::Core testCore;
        static_cast<void>(testCore.get_property(target_device, ov::supported_properties));  // Initialize NPU plugin
        OV_ASSERT_NO_THROW(testCore.set_property(target_device, sharedQueueConfiguration));
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.compile_model(ov_model, target_device, runSeqConfiguration));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(testCore.compile_model(ov_model, target_device, runSeqConfiguration),
                                          ov::Exception,
                                          ov::intel_npu::run_inferences_sequentially.name());
        }
    }

    {
        ov::Core testCore;
        std::stringstream exportedModel;
        OV_ASSERT_NO_THROW(testCore.compile_model(ov_model, target_device).export_model(exportedModel));
        OV_ASSERT_NO_THROW(testCore.set_property(target_device, sharedQueueConfiguration));
        if (commandQueueSupported) {
            OV_ASSERT_NO_THROW(testCore.import_model(exportedModel, target_device, runSeqConfiguration));
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(testCore.import_model(exportedModel, target_device, runSeqConfiguration),
                                          ov::Exception,
                                          ov::intel_npu::run_inferences_sequentially.name());
        }
    }
}

using BatchingRunSeqTests = InferRequestRunTests;

TEST_P(BatchingRunSeqTests, CheckMultipleBatchingRunsSeq) {
    auto shape = Shape{4, 2, 64, 64};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model;

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    configuration[ov::intel_npu::tiles.name()] = 2;

    resetGlobalExecutors();
    compiled_model = core->compile_model(model, target_device, configuration);

    const uint32_t inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);
    for (uint32_t i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();
        output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
    }

    EXPECT_EQ(getGlobalExecutorsNumber(), 0)
        << "The compiled model shall use dedicated executors when SHARED_COMMON_QUEUE is disabled";

    inference_request[0].set_input_tensor(input_tensor);
    inference_request[0].set_output_tensor(output_tensor[0]);

    const uint32_t runs = 10;
    for (uint32_t z = 0; z < runs; z++) {
        auto* input_data = reinterpret_cast<float*>(input_tensor.data());
        for (size_t i = 0; i < shape_size; ++i) {
            input_data[i] = static_cast<float>(z);
        }

        inference_request[0].start_async();  // Adds '1' to each element

        for (uint32_t i = 1; i < inferences; i++) {
            inference_request[i].set_input_tensor(output_tensor[i - 1]);
            inference_request[i].set_output_tensor(output_tensor[i]);

            inference_request[i].start_async();  // Adds '1' to each element
        }

        inference_request[inferences - 1].wait();

        float expected_result = static_cast<float>(z) + 1.f;

        for (uint32_t i = 0; i < inferences; i++) {
            auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
            for (size_t j = 0; j < shape_size; ++j) {
                ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                    << "Run=" << z << "Output=" << i << " Expected=" << expected_result
                    << ", actual=" << output_tensor_data[j] << " for index " << j;
            }
            expected_result++;
        }
    }
}

using DynamicBatchingTests = InferRequestRunTests;

TEST_P(DynamicBatchingTests, DynamicCheckMultipleBatchingRun0) {
    auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    size_t batch_size = 1;
    auto shape = Shape{batch_size, 2, 64, 64};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, modelShape, "N...");

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);

    ov::InferRequest inference_request;
    ov::Tensor input_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);

    inference_request = compiled_model.create_infer_request();

    inference_request.set_input_tensor(input_tensor);

    auto* input_data = reinterpret_cast<float*>(input_tensor.data());
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = static_cast<float>(batch_size);
    }

    inference_request.infer();  // Adds '1' to each element

    auto output_tensor = inference_request.get_output_tensor();

    float expected_result = static_cast<float>(batch_size) + 1.f;
    auto* output_tensor_data = reinterpret_cast<float*>(output_tensor.data());
    for (size_t j = 0; j < shape_size; ++j) {
        ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
            << "Run=" << batch_size << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
            << " for index " << j;
    }

    for (auto z = batch_size + 1; z <= 10; z++) {
        auto host_shape = Shape{z, 2, 64, 64};
        auto input_host_tensor = context.create_host_tensor(ov::element::f32, host_shape);

        inference_request.set_input_tensor(input_host_tensor);

        auto* input_data = reinterpret_cast<float*>(input_host_tensor.data());
        for (size_t i = 0; i < input_host_tensor.get_size(); ++i) {
            input_data[i] = static_cast<float>(z);
        }

        inference_request.infer();  // Adds '1' to each element

        auto output_test_tensor = inference_request.get_output_tensor();

        float expected_result = static_cast<float>(z) + 1.f;
        auto* output_tensor_data = reinterpret_cast<float*>(output_test_tensor.data());

        EXPECT_EQ(output_test_tensor.get_size(), input_host_tensor.get_size());

        for (size_t j = 0; j < output_test_tensor.get_size(); ++j) {
            ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                << "Run=" << z << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
                << " for index " << j;
        }
    }
}

TEST_P(DynamicBatchingTests, DynamicCheckMultipleBatchingRun1) {
    auto modelShape = PartialShape{-1, 2, 64, 64};
    size_t batch_size = 1;
    auto shape = Shape{batch_size, 2, 64, 64};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, modelShape, "N...");

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);

    ov::InferRequest inference_request;
    ov::Tensor input_tensor;

    input_tensor = ov::Tensor(ov::element::f32, shape);

    inference_request = compiled_model.create_infer_request();

    inference_request.set_input_tensor(input_tensor);

    auto* input_data = reinterpret_cast<float*>(input_tensor.data());
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = static_cast<float>(batch_size);
    }

    inference_request.infer();  // Adds '1' to each element

    auto output_tensor = inference_request.get_output_tensor();

    float expected_result = static_cast<float>(batch_size) + 1.f;
    auto* output_tensor_data = reinterpret_cast<float*>(output_tensor.data());
    for (size_t j = 0; j < shape_size; ++j) {
        ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
            << "Run=" << batch_size << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
            << " for index " << j;
    }

    for (auto z = batch_size + 1; z <= 10; z++) {
        auto host_shape = Shape{z, 2, 64, 64};
        auto input_host_tensor = ov::Tensor(ov::element::f32, host_shape);

        inference_request.set_input_tensor(input_host_tensor);

        auto* input_data = reinterpret_cast<float*>(input_host_tensor.data());
        for (size_t i = 0; i < input_host_tensor.get_size(); ++i) {
            input_data[i] = static_cast<float>(z);
        }

        inference_request.infer();  // Adds '1' to each element

        auto output_test_tensor = inference_request.get_output_tensor();

        float expected_result = static_cast<float>(z) + 1.f;
        auto* output_tensor_data = reinterpret_cast<float*>(output_test_tensor.data());

        EXPECT_EQ(output_test_tensor.get_size(), input_host_tensor.get_size());

        for (size_t j = 0; j < output_test_tensor.get_size(); ++j) {
            ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                << "Run=" << z << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
                << " for index " << j;
        }
    }
}

TEST_P(DynamicBatchingTests, DynamicCheckMultipleBatchingRun2) {
    auto modelShape = PartialShape{-1, 2, 64, 64};
    size_t batch_size = 3;
    auto shape = Shape{batch_size, 2, 64, 64};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, modelShape, "N...");

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);

    ov::InferRequest inference_request;
    ov::Tensor input_tensor;

    input_tensor = ov::Tensor(ov::element::f32, shape);

    inference_request = compiled_model.create_infer_request();

    inference_request.set_input_tensor(input_tensor);

    auto* input_data = reinterpret_cast<float*>(input_tensor.data());
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = static_cast<float>(batch_size);
    }

    inference_request.infer();  // Adds '1' to each element

    auto output_tensor = inference_request.get_output_tensor();

    float expected_result = static_cast<float>(batch_size) + 1.f;
    auto* output_tensor_data = reinterpret_cast<float*>(output_tensor.data());
    for (size_t j = 0; j < shape_size; ++j) {
        ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
            << "Run=" << batch_size << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
            << " for index " << j;
    }
}

TEST_P(DynamicBatchingTests, DynamicCheckMultipleBatchingRunsSeq) {
    auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto shape = Shape{4, 2, 64, 64};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, modelShape, "N...");

    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    configuration[ov::intel_npu::tiles.name()] = 2;
    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);

    const uint32_t inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    input_tensor = context.create_host_tensor(ov::element::f32, shape);
    for (uint32_t i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();
        output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
    }

    inference_request[0].set_input_tensor(input_tensor);
    inference_request[0].set_output_tensor(output_tensor[0]);

    const uint32_t runs = 10;
    for (uint32_t z = 0; z < runs; z++) {
        auto* input_data = reinterpret_cast<float*>(input_tensor.data());
        for (size_t i = 0; i < shape_size; ++i) {
            input_data[i] = static_cast<float>(z);
        }

        inference_request[0].start_async();  // Adds '1' to each element

        for (uint32_t i = 1; i < inferences; i++) {
            inference_request[i].set_input_tensor(output_tensor[i - 1]);
            inference_request[i].set_output_tensor(output_tensor[i]);

            inference_request[i].start_async();  // Adds '1' to each element
        }

        inference_request[inferences - 1].wait();

        float expected_result = static_cast<float>(z) + 1.f;

        for (uint32_t i = 0; i < inferences; i++) {
            auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
            for (size_t j = 0; j < shape_size; ++j) {
                ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                    << "Run=" << z << "Output=" << i << " Expected=" << expected_result
                    << ", actual=" << output_tensor_data[j] << " for index " << j;
            }
            expected_result++;
        }
    }
}

namespace {

// Fills the input with the given value, runs the inference and checks that the model added '1' to every element
void fillInferAndCheckAddOne(ov::InferRequest& inferenceRequest, ov::Tensor& inputTensor, const float value) {
    auto* inputData = inputTensor.data<float>();
    for (size_t i = 0; i < inputTensor.get_size(); ++i) {
        inputData[i] = value;
    }

    inferenceRequest.infer();  // Adds '1' to each element

    // The output tensor can be reallocated if the batch size changes, so always query it after the inference
    auto outputTensor = inferenceRequest.get_output_tensor();
    ASSERT_EQ(outputTensor.get_shape(), inputTensor.get_shape());

    const auto* outputData = outputTensor.data<float>();
    for (size_t j = 0; j < outputTensor.get_size(); ++j) {
        ASSERT_NEAR(outputData[j], value + 1.f, 1e-5)
            << "Batch=" << inputTensor.get_shape()[0] << " Expected=" << value + 1.f << ", actual=" << outputData[j]
            << " for index " << j;
    }
}

// Fills every element of the sample i of a batched tensor with i, so the position of each sample can be verified
void fillSamplesWithIndex(ov::Tensor& tensor) {
    const size_t batch = tensor.get_shape()[0];
    const size_t sampleSize = tensor.get_size() / batch;
    auto* data = tensor.data<float>();
    for (size_t sample = 0; sample < batch; ++sample) {
        std::fill(data + sample * sampleSize, data + (sample + 1) * sampleSize, static_cast<float>(sample));
    }
}

// Checks that the tensor has the given batch and that every element of the sample i is (i + 1), which is the result of
// running the "adds 1" model on a tensor filled with fillSamplesWithIndex
void checkSamplesWereComputed(const ov::Tensor& tensor, const size_t batch) {
    ASSERT_EQ(tensor.get_shape()[0], batch);
    const size_t sampleSize = tensor.get_size() / batch;
    const auto* data = tensor.data<float>();
    for (size_t j = 0; j < tensor.get_size(); ++j) {
        ASSERT_EQ(data[j], static_cast<float>(j / sampleSize) + 1.f) << "Sample " << j / sampleSize << ", index " << j;
    }
}

// Runs a chain of requests (the output of a request is the input of the next one) several times, changing the batch
// size between the runs. Request i adds '1' to each element, so every element of the sample s of the output i must be
// (value of the sample s in the input + i + 1).
// - reshapeInPlace == false: new tensors are created and set on every request for each batch size.
// - reshapeInPlace == true: the tensors are set once and then reshaped with set_shape, without calling the setters.
// The request i is created from the compiled model (i % compiledModels.size()), so with several compiled models the
// chain goes through all of them.
void runSequentialChainWithChangingBatch(std::vector<ov::CompiledModel>& compiledModels,
                                         ov::RemoteContext& context,
                                         const std::vector<size_t>& batches,
                                         const bool reshapeInPlace) {
    constexpr uint32_t inferences = 8;
    constexpr size_t maxBatch = 10;
    const Shape sampleShape{2, 64, 64};
    auto makeShape = [&](const size_t batch) {
        Shape shape{batch};
        shape.insert(shape.end(), sampleShape.begin(), sampleShape.end());
        return shape;
    };

    std::vector<ov::InferRequest> requests(inferences);
    // tensors[0] is the input of the first request, tensors[i + 1] is the output of the request i
    std::vector<ov::Tensor> tensors(inferences + 1);
    for (size_t i = 0; i < requests.size(); ++i) {
        requests[i] = compiledModels[i % compiledModels.size()].create_infer_request();
    }

    auto bindTensors = [&]() {
        for (uint32_t i = 0; i < inferences; i++) {
            requests[i].set_input_tensor(tensors[i]);
            requests[i].set_output_tensor(tensors[i + 1]);
        }
    };

    if (reshapeInPlace) {
        // Allocated once with the max batch, so the memory (and the pointers) stay the same while the shape changes
        for (auto& tensor : tensors) {
            tensor = context.create_host_tensor(ov::element::f32, makeShape(maxBatch));
        }
        for (auto& tensor : tensors) {
            tensor.set_shape(makeShape(batches.front()));
        }
        bindTensors();
    }

    for (size_t run = 0; run < batches.size(); ++run) {
        const size_t batch = batches[run];
        const auto shape = makeShape(batch);
        if (reshapeInPlace) {
            for (auto& tensor : tensors) {
                tensor.set_shape(shape);
            }
        } else {
            for (auto& tensor : tensors) {
                tensor = context.create_host_tensor(ov::element::f32, shape);
            }
            bindTensors();
        }

        // Every sample gets its own value (run * 100 + sample), so a sample written to (or read from) the wrong
        // position of the batch, or skipped, is detected. It also changes with every run, so a stale result is detected
        // as well.
        const size_t sampleSize = tensors[0].get_size() / batch;
        auto sampleValue = [&](const size_t sample) {
            return static_cast<float>(run * 100 + sample);
        };
        auto* inputData = tensors[0].data<float>();
        for (size_t sample = 0; sample < batch; ++sample) {
            std::fill(inputData + sample * sampleSize, inputData + (sample + 1) * sampleSize, sampleValue(sample));
        }

        for (uint32_t i = 0; i < inferences; i++) {
            requests[i].start_async();  // Adds '1' to each element
        }
        requests[inferences - 1].wait();
        // The tensors are rebound on all the requests in the next run, so none of them can still be running
        for (uint32_t i = 0; i + 1 < inferences; i++) {
            requests[i].wait();
        }

        for (uint32_t i = 0; i < inferences; i++) {
            const auto& output = tensors[i + 1];
            ASSERT_EQ(output.get_shape(), shape) << "Run=" << run << " Output=" << i;
            const auto* outputData = output.data<float>();
            for (size_t j = 0; j < output.get_size(); ++j) {
                const size_t sample = j / sampleSize;
                const float expected = sampleValue(sample) + static_cast<float>(i) + 1.f;
                ASSERT_EQ(outputData[j], expected)
                    << "Run=" << run << " Batch=" << batch << " Output=" << i << " Sample=" << sample
                    << " Expected=" << expected << ", actual=" << outputData[j] << " for index " << j;
            }
        }
    }
}

}  // namespace

// RUN_INFERENCES_SEQUENTIALLY with a dynamic batch handled by the plugin, changing the batch size between the runs by
// setting new tensors. Only for the drivers that support running the inferences sequentially.
TEST_P(DynamicBatchingTests, DynamicBatchRunsSeqChangingBatchSetTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!isRunInferencesSequentiallySupported()) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    std::vector<ov::CompiledModel> compiledModels{core->compile_model(model, target_device, configuration)};

    ASSERT_NO_FATAL_FAILURE(
        runSequentialChainWithChangingBatch(compiledModels, context, {4, 2, 7, 7, 1, 10, 3, 5, 8, 4}, false));
}

// Same, but the tensors are set once and reshaped with set_shape, without calling the setters again
TEST_P(DynamicBatchingTests, DynamicBatchRunsSeqChangingBatchSetShape) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!isRunInferencesSequentiallySupported()) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    auto context = core->get_default_context(target_device);

    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    std::vector<ov::CompiledModel> compiledModels{core->compile_model(model, target_device, configuration)};

    ASSERT_NO_FATAL_FAILURE(
        runSequentialChainWithChangingBatch(compiledModels, context, {4, 2, 7, 7, 1, 10, 3, 5, 8, 4}, true));
}

namespace {

// Compiles several different dynamic batch models (different batch upper bounds) sharing the same command queue, so
// the inferences of all of them have to be run sequentially, and runs a chain going through all of them.
void runSequentialChainThroughMultipleModels(
    ov::Core& core,
    const std::string& targetDevice,
    ov::AnyMap configuration,
    const std::function<std::shared_ptr<ov::Model>(const PartialShape&)>& create,
    const bool reshapeInPlace) {
    configuration[ov::intel_npu::run_inferences_sequentially.name()] = true;
    configuration[ov::intel_npu::shared_common_queue.name()] = true;

    auto context = core.get_default_context(targetDevice);
    std::vector<ov::CompiledModel> compiledModels;
    for (const int64_t upperBound : {10, 16, 12}) {
        const auto modelShape = PartialShape{ov::Dimension(1, upperBound), 2, 64, 64};
        compiledModels.push_back(core.compile_model(create(modelShape), targetDevice, configuration));
    }

    // The batch of the chain is limited by the smallest upper bound
    ASSERT_NO_FATAL_FAILURE(
        runSequentialChainWithChangingBatch(compiledModels, context, {4, 2, 7, 7, 1, 10, 3, 5, 8, 4}, reshapeInPlace));
}

}  // namespace

// RUN_INFERENCES_SEQUENTIALLY + SHARED_COMMON_QUEUE with several dynamic batch models: the requests of the chain belong
// to different compiled models and the batch changes between the runs, the inferences must still run in order.
TEST_P(DynamicBatchingTests, DynamicBatchRunsSeqMultipleModelsSetTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!isRunInferencesSequentiallySupported()) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    ASSERT_NO_FATAL_FAILURE(runSequentialChainThroughMultipleModels(
        *core,
        target_device,
        configuration,
        [this](const PartialShape& shape) {
            return createModel(element::f32, shape, "N...");
        },
        false));
}

TEST_P(DynamicBatchingTests, DynamicBatchRunsSeqMultipleModelsSetShape) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!isRunInferencesSequentiallySupported()) {
        GTEST_SKIP() << "Run inferences sequentially is not supported on this device.";
    }
    setTilesIfSupported();

    ASSERT_NO_FATAL_FAILURE(runSequentialChainThroughMultipleModels(
        *core,
        target_device,
        configuration,
        [this](const PartialShape& shape) {
            return createModel(element::f32, shape, "N...");
        },
        true));
}

// The same tensor object is reshaped (its batch changes) without calling set_tensor again. The plugin must detect the
// new batch size before running the inference.
TEST_P(DynamicBatchingTests, DynamicBatchReshapeSameTensorWithoutSetTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor inputTensor(ov::element::f32, Shape{2, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 1.f));

    // Inflation: reallocates the underlying memory of the tensor
    for (size_t batch = 3; batch <= 10; ++batch) {
        inputTensor.set_shape(Shape{batch, 2, 64, 64});
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, static_cast<float>(batch)));
    }

    // Deflation: the memory is kept, only the shape changes
    for (size_t batch = 9; batch >= 1; --batch) {
        inputTensor.set_shape(Shape{batch, 2, 64, 64});
        ASSERT_NO_FATAL_FAILURE(
            fillInferAndCheckAddOne(inferenceRequest, inputTensor, static_cast<float>(batch) + 100.f));
    }
}

TEST_P(DynamicBatchingTests, DynamicBatchPipelineRebuildReportsEachProfilerSummary) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    utils::LoggerLevelGuard level_guard(::intel_npu::Logger::global().level());
    configuration[ov::intel_npu::profiling_type.name()] = ov::intel_npu::ProfilingType::INFER;
    configuration[ov::enable_profiling.name()] = true;
    configuration[ov::log::level.name()] = ov::log::Level::INFO;

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_callback = [&](std::string_view message) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(message);
        logs.push_back('\n');
        if (message.find("L0 latency ") != std::string_view::npos) {
            std::cout << message << std::endl;
        }
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_callback);
        {
            constexpr size_t inferencesPerBatch = 8;
            const std::array<size_t, 2> initialBatches{2, 3};
            const std::array<size_t, 2> resizedBatches{4, 5};
            std::array<ov::InferRequest, 2> inferenceRequests;
            std::array<ov::Tensor, 2> inputTensors;

            for (size_t requestIndex = 0; requestIndex < inferenceRequests.size(); ++requestIndex) {
                inferenceRequests[requestIndex] = compiledModel.create_infer_request();
                inputTensors[requestIndex] =
                    ov::Tensor(ov::element::f32, Shape{initialBatches[requestIndex], 2, 64, 64});
                inferenceRequests[requestIndex].set_input_tensor(inputTensors[requestIndex]);

                for (size_t iteration = 0; iteration < inferencesPerBatch; ++iteration) {
                    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequests[requestIndex],
                                                                    inputTensors[requestIndex],
                                                                    static_cast<float>(iteration)));
                }

                inputTensors[requestIndex].set_shape(Shape{resizedBatches[requestIndex], 2, 64, 64});
                for (size_t iteration = 0; iteration < inferencesPerBatch; ++iteration) {
                    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequests[requestIndex],
                                                                    inputTensors[requestIndex],
                                                                    static_cast<float>(iteration + 100)));
                }
            }
        }
    }

    for (const auto* statistic : {"AVG", "MIN", "MAX"}) {
        const std::string message = std::string("L0 latency ") + statistic + ": ";
        size_t count = 0;
        size_t position = 0;
        while ((position = logs.find(message, position)) != std::string::npos) {
            ++count;
            position += message.size();
        }
        EXPECT_EQ(count, 4) << "Expected one " << statistic
                            << " summary for each request's two pipeline lifetimes. Logs:\n"
                            << logs;
    }
}

// Same as above, but set_tensor is called again with the same (reshaped) tensor object. The pointer to the tensor is
// unchanged, so the call must not be skipped.
TEST_P(DynamicBatchingTests, DynamicBatchReshapeSameTensorThenSetTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor inputTensor(ov::element::f32, Shape{2, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 1.f));

    for (size_t batch = 3; batch <= 10; ++batch) {
        inputTensor.set_shape(Shape{batch, 2, 64, 64});
        inferenceRequest.set_input_tensor(inputTensor);
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, static_cast<float>(batch)));
    }

    for (size_t batch = 9; batch >= 1; --batch) {
        inputTensor.set_shape(Shape{batch, 2, 64, 64});
        inferenceRequest.set_input_tensor(inputTensor);
        ASSERT_NO_FATAL_FAILURE(
            fillInferAndCheckAddOne(inferenceRequest, inputTensor, static_cast<float>(batch) + 100.f));
    }
}

// Calling set_tensor again with the same tensor and the same shape is a no-op and must keep producing correct results
TEST_P(DynamicBatchingTests, DynamicBatchSetSameTensorMultipleTimes) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor inputTensor(ov::element::f32, Shape{4, 2, 64, 64});
    for (size_t run = 0; run < 3; ++run) {
        inferenceRequest.set_input_tensor(inputTensor);
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, static_cast<float>(run)));
    }
}

// Setting a tensor with a batch bigger than the upper bound of the model must fail, and the request must remain usable
// with the previously set tensor
TEST_P(DynamicBatchingTests, DynamicBatchSetTensorBiggerThanModelUpperBound) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor inputTensor(ov::element::f32, Shape{4, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 1.f));

    const auto errorMessage = HasSubstr("The tensor shape is not compatible with the model input/output max shape");

    ov::Tensor tooBigInput(ov::element::f32, Shape{11, 2, 64, 64});
    OV_EXPECT_THROW(inferenceRequest.set_input_tensor(tooBigInput), ov::Exception, errorMessage);

    ov::Tensor tooBigOutput(ov::element::f32, Shape{11, 2, 64, 64});
    OV_EXPECT_THROW(inferenceRequest.set_output_tensor(tooBigOutput), ov::Exception, errorMessage);

    // The failed calls must not have changed the state of the request
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 2.f));
}

// Same check on a fresh request (no tensor set yet): the failure must not leave the request in a bad state
TEST_P(DynamicBatchingTests, DynamicBatchSetTensorBiggerThanModelUpperBoundBeforeFirstInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor tooBigInput(ov::element::f32, Shape{11, 2, 64, 64});
    OV_EXPECT_THROW(inferenceRequest.set_input_tensor(tooBigInput),
                    ov::Exception,
                    HasSubstr("The tensor shape is not compatible with the model input/output max shape"));

    // A valid tensor can still be set and used afterwards
    ov::Tensor inputTensor(ov::element::f32, Shape{3, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 1.f));
}

// ResNet-like input ([1..16, 3, 224, 224]): take the input tensor from the request before any set_tensor call, change
// its batch with set_shape and run. Equivalent of:
//   input_tensor = request.get_input_tensor(); input_tensor.set_shape((8, 3, 224, 224)); request.infer()
TEST_P(DynamicBatchingTests, DynamicBatchReshapeInputTensorReturnedByGetTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 16), 3, 224, 224};
    auto model = createModel(element::f32, modelShape, "N...");

    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    auto inputTensor = inferenceRequest.get_input_tensor();
    OV_ASSERT_NO_THROW(inputTensor.set_shape(Shape{8, 3, 224, 224}));

    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 3.f));

    for (size_t i = 0; i < compiledModel.outputs().size(); ++i) {
        const auto outputShape = inferenceRequest.get_output_tensor(i).get_shape();
        ASSERT_EQ(outputShape, (Shape{8, 3, 224, 224}));
    }

    // Change the batch again with the same tensor, both bigger and smaller
    for (size_t batch : {16u, 1u, 5u, 12u}) {
        OV_ASSERT_NO_THROW(inputTensor.set_shape(Shape{batch, 3, 224, 224}));
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, static_cast<float>(batch)));
    }
}

// Same model and flow as above, but the batch is never changed: the tensor returned by get_input_tensor is used as it
// is (default batch of 1). The new batch size check must not interfere and the results must stay correct.
TEST_P(DynamicBatchingTests, DynamicBatchUseInputTensorReturnedByGetTensorWithoutReshape) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 16), 3, 224, 224};
    auto model = createModel(element::f32, modelShape, "N...");

    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    auto inputTensor = inferenceRequest.get_input_tensor();
    ASSERT_EQ(inputTensor.get_shape()[0], 1u);

    // Several runs with the default batch
    for (size_t run = 0; run < 3; ++run) {
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, static_cast<float>(run)));
        ASSERT_EQ(inputTensor.get_shape()[0], 1u);
        for (size_t i = 0; i < compiledModel.outputs().size(); ++i) {
            ASSERT_EQ(inferenceRequest.get_output_tensor(i).get_shape(), (Shape{1, 3, 224, 224}));
        }
    }

    // Setting the same shape explicitly is a no-op for the batch
    OV_ASSERT_NO_THROW(inputTensor.set_shape(Shape{1, 3, 224, 224}));
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 10.f));
}

// The default-batch tensor is used first, then the batch is changed on the same tensor: a pipeline that already exists
// with the default batch must be rebuilt
TEST_P(DynamicBatchingTests, DynamicBatchReshapeInputTensorReturnedByGetTensorAfterDefaultRun) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 16), 3, 224, 224};
    auto model = createModel(element::f32, modelShape, "N...");

    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    auto inputTensor = inferenceRequest.get_input_tensor();
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 1.f));

    OV_ASSERT_NO_THROW(inputTensor.set_shape(Shape{8, 3, 224, 224}));
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 2.f));

    OV_ASSERT_NO_THROW(inputTensor.set_shape(Shape{1, 3, 224, 224}));
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 3.f));
}

// The output tensor is requested before the first inference (so it is allocated with the default batch), then the
// input batch is changed. The output must be reallocated for the new batch instead of being used with a pipeline
// created for a different batch size.
TEST_P(DynamicBatchingTests, DynamicBatchGetOutputTensorBeforeReshapeInputTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 16), 3, 224, 224};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    auto outputTensorBeforeReshape = inferenceRequest.get_output_tensor();
    ASSERT_EQ(outputTensorBeforeReshape.get_shape()[0], 1u);

    auto inputTensor = inferenceRequest.get_input_tensor();
    OV_ASSERT_NO_THROW(inputTensor.set_shape(Shape{8, 3, 224, 224}));

    // The output is queried again after the inference by the helper, as it may have been reallocated
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 4.f));
}

// The output is requested first, then the input is replaced twice with different batch sizes before the first
// inference: the second set_tensor must not be rejected because of the first one, and the last one must be used
TEST_P(DynamicBatchingTests, DynamicBatchGetOutputTensorThenReplaceInputTensorTwiceBeforeInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 16), 3, 224, 224};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    auto outputTensorBeforeSet = inferenceRequest.get_output_tensor();
    ASSERT_EQ(outputTensorBeforeSet.get_shape()[0], 1u);

    ov::Tensor inputTensor2(ov::element::f32, Shape{2, 3, 224, 224});
    ov::Tensor inputTensor3(ov::element::f32, Shape{3, 3, 224, 224});
    OV_ASSERT_NO_THROW(inferenceRequest.set_input_tensor(inputTensor2));
    OV_ASSERT_NO_THROW(inferenceRequest.set_input_tensor(inputTensor3));

    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor3, 1.f));
    ASSERT_EQ(inferenceRequest.get_output_tensor().get_shape()[0], 3u);

    // Going back to the first size, and to the same size twice, keeps working
    OV_ASSERT_NO_THROW(inferenceRequest.set_input_tensor(inputTensor2));
    OV_ASSERT_NO_THROW(inferenceRequest.set_input_tensor(inputTensor3));
    OV_ASSERT_NO_THROW(inferenceRequest.set_input_tensor(inputTensor2));
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor2, 2.f));
}

// Like DynamicBatchGetOutputTensorBeforeReshapeInputTensor, but the batch is changed by setting a new input tensor
// instead of reshaping: the output allocated
// with the default batch before the first inference must follow the new batch size
TEST_P(DynamicBatchingTests, DynamicBatchGetOutputTensorBeforeSetInputTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 16), 3, 224, 224};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    auto outputTensorBeforeSet = inferenceRequest.get_output_tensor();
    ASSERT_EQ(outputTensorBeforeSet.get_shape()[0], 1u);

    ov::Tensor inputTensor(ov::element::f32, Shape{8, 3, 224, 224});
    inferenceRequest.set_input_tensor(inputTensor);

    // The output must have the new batch after the inference (fetched again by the helper)
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor, 5.f));
    ASSERT_EQ(inferenceRequest.get_output_tensor().get_shape()[0], 8u);

    // And it keeps following the batch afterwards
    ov::Tensor biggerInputTensor(ov::element::f32, Shape{12, 3, 224, 224});
    inferenceRequest.set_input_tensor(biggerInputTensor);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, biggerInputTensor, 6.f));
}

// Two requests of the same compiled model work with different batch sizes and their inferences are interleaved. The
// batch size is per request: running one request must not change what the other one is going to run with.
TEST_P(DynamicBatchingTests, DynamicBatchTwoRequestsInterleavedInferences) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto requestA = compiledModel.create_infer_request();
    auto requestB = compiledModel.create_infer_request();

    ov::Tensor inputA(ov::element::f32, Shape{2, 2, 64, 64});
    requestA.set_input_tensor(inputA);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestA, inputA, 1.f));

    // B gets a batch-5 input, but it does not run yet
    ov::Tensor inputB(ov::element::f32, Shape{5, 2, 64, 64});
    requestB.set_input_tensor(inputB);

    // A runs again with its unchanged tensor, between B's set_tensor and B's first inference
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestA, inputA, 2.f));

    // B must still run with its own batch size
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestB, inputB, 3.f));

    // Keep alternating
    for (size_t run = 0; run < 3; ++run) {
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestA, inputA, 10.f + static_cast<float>(run)));
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestB, inputB, 20.f + static_cast<float>(run)));
    }
}

// Same, but one of the requests changes its batch (set_shape and set_tensor) while the other one keeps its own
TEST_P(DynamicBatchingTests, DynamicBatchTwoRequestsInterleavedBatchChanges) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto requestA = compiledModel.create_infer_request();
    auto requestB = compiledModel.create_infer_request();

    ov::Tensor inputA(ov::element::f32, Shape{2, 2, 64, 64});
    ov::Tensor inputB(ov::element::f32, Shape{5, 2, 64, 64});
    requestA.set_input_tensor(inputA);
    requestB.set_input_tensor(inputB);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestA, inputA, 1.f));
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestB, inputB, 2.f));

    for (size_t batch = 3; batch <= 9; ++batch) {
        // A grows with set_shape, B follows with a new tensor of a different size
        inputA.set_shape(Shape{batch, 2, 64, 64});
        ov::Tensor newInputB(ov::element::f32, Shape{10 - batch + 1, 2, 64, 64});
        requestB.set_input_tensor(newInputB);

        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestB, newInputB, static_cast<float>(batch)));
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestA, inputA, static_cast<float>(batch) + 100.f));
        ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(requestB, newInputB, static_cast<float>(batch) + 200.f));
    }
}

// After a batch-2 inference, a batch-3 input is set and the output is requested with get_output_tensor() before the
// next inference. No output was set by the user, so the plugin-allocated output must follow the new batch instead of
// being rejected as an output with the old batch size, and the tensor returned by the getter must receive the results.
TEST_P(DynamicBatchingTests, DynamicBatchGetOutputTensorAfterBatchChangeBeforeInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor inputTensor2(ov::element::f32, Shape{2, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor2);
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor2, 1.f));

    ov::Tensor inputTensor3(ov::element::f32, Shape{3, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor3);

    ov::Tensor outputTensor;
    OV_ASSERT_NO_THROW(outputTensor = inferenceRequest.get_output_tensor());
    ASSERT_EQ(outputTensor.get_shape(), (Shape{3, 2, 64, 64}));

    auto* inputData = inputTensor3.data<float>();
    std::fill(inputData, inputData + inputTensor3.get_size(), 7.f);
    OV_ASSERT_NO_THROW(inferenceRequest.infer());

    // The tensor obtained before the inference is the one the results were written to
    const auto* outputData = outputTensor.data<float>();
    for (size_t j = 0; j < outputTensor.get_size(); ++j) {
        ASSERT_EQ(outputData[j], 8.f) << "index " << j;
    }

    // And it is still the output of the request afterwards
    ASSERT_NO_FATAL_FAILURE(fillInferAndCheckAddOne(inferenceRequest, inputTensor3, 9.f));
    ASSERT_EQ(inferenceRequest.get_output_tensor().data(), outputTensor.data());
}

// After a batch-3 inference, a batch-6 output tensor (imported in Level Zero memory) is bound, shrunk to batch 3 and
// set again. The second set_tensor call must not be skipped: the backing Level Zero tensor still has batch 6, which
// would place the results of the 3 samples using the offsets of a batch of 6 samples.
TEST_P(DynamicBatchingTests, DynamicBatchSetSameOutputTensorAfterShrinkingIt) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    auto context = core->get_default_context(target_device);
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor inputTensor(ov::element::f32, Shape{3, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor);
    fillSamplesWithIndex(inputTensor);
    inferenceRequest.infer();
    ASSERT_NO_FATAL_FAILURE(checkSamplesWereComputed(inferenceRequest.get_output_tensor(), 3));

    auto outputTensor = context.create_host_tensor(ov::element::f32, Shape{6, 2, 64, 64});
    OV_ASSERT_NO_THROW(inferenceRequest.set_output_tensor(outputTensor));
    outputTensor.set_shape(Shape{3, 2, 64, 64});
    OV_ASSERT_NO_THROW(inferenceRequest.set_output_tensor(outputTensor));

    fillSamplesWithIndex(inputTensor);
    inferenceRequest.infer();
    // The results must be in the tensor set by the user, sample by sample
    ASSERT_NO_FATAL_FAILURE(checkSamplesWereComputed(outputTensor, 3));
}

// Same, but after the inference rejected the batch-6 output, the bound output is only shrunk to batch 3, without
// calling its setter again. The reshaped output binding must be synchronized before running: the backing Level Zero
// tensor still has batch 6, and the existing command lists would write the samples at the offsets of a batch of 6.
TEST_P(DynamicBatchingTests, DynamicBatchRecoverFromRejectedOutputByReshapingItWithoutSetter) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto modelShape = PartialShape{ov::Dimension(1, 10), 2, 64, 64};
    auto model = createModel(element::f32, modelShape, "N...");
    auto context = core->get_default_context(target_device);
    ov::CompiledModel compiledModel = core->compile_model(model, target_device, configuration);
    auto inferenceRequest = compiledModel.create_infer_request();

    ov::Tensor inputTensor(ov::element::f32, Shape{3, 2, 64, 64});
    inferenceRequest.set_input_tensor(inputTensor);
    fillSamplesWithIndex(inputTensor);
    inferenceRequest.infer();
    ASSERT_NO_FATAL_FAILURE(checkSamplesWereComputed(inferenceRequest.get_output_tensor(), 3));

    auto outputTensor = context.create_host_tensor(ov::element::f32, Shape{6, 2, 64, 64});
    OV_ASSERT_NO_THROW(inferenceRequest.set_output_tensor(outputTensor));
    fillSamplesWithIndex(inputTensor);
    OV_EXPECT_THROW(inferenceRequest.infer(), ov::Exception, HasSubstr("while the batch size of the inputs is"));

    // Reshape the bound output to the batch of the inputs, without binding it again
    outputTensor.set_shape(Shape{3, 2, 64, 64});
    fillSamplesWithIndex(inputTensor);
    OV_ASSERT_NO_THROW(inferenceRequest.infer());
    ASSERT_NO_FATAL_FAILURE(checkSamplesWereComputed(outputTensor, 3));

    // And it keeps working in the next runs
    fillSamplesWithIndex(inputTensor);
    OV_ASSERT_NO_THROW(inferenceRequest.infer());
    ASSERT_NO_FATAL_FAILURE(checkSamplesWereComputed(outputTensor, 3));
}

using ROITensorInference = OVInferRequestInferenceTests;

TEST_P(ROITensorInference, InferenceROITensor) {
    auto model = OVInferRequestInferenceTests::create_n_inputs(1, ov::element::f32, m_param.m_shape);
    auto compiled_model = ie->compile_model(model, target_device);

    ov::InferRequest req;
    req = compiled_model.create_infer_request();
    const std::string tensor_name = "tensor_input0";

    OV_EXPECT_THROW_HAS_SUBSTRING(req.set_tensor(tensor_name, m_param.m_input_tensor),
                                  ov::Exception,
                                  "tensor has a non-contiguous memory");
}

using SetShapeInferRunTests = InferRequestRunTests;

TEST_P(SetShapeInferRunTests, checkResultsAfterIOBlobReallocation) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto original_shape = Shape{1, 10, 10, 10};
    auto dummy_shape = Shape{1, 50, 100, 100};
    auto shape_size = ov::shape_size(original_shape);
    auto model = createModel(element::f32, original_shape, "N...");

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    input = compiled_model.input();
    output = compiled_model.output();

    ov::Tensor input_tensor, first_output_tensor, second_output_tensor;
    auto in_shape = input.get_shape();
    auto out_shape = output.get_shape();

    OV_ASSERT_NO_THROW(input_tensor = inference_request.get_tensor(input));
    auto* input_data = input_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 5.f;
    }

    OV_ASSERT_NO_THROW(inference_request.infer());
    OV_ASSERT_NO_THROW(first_output_tensor = inference_request.get_tensor(output));
    // create dummy Tensors to force the driver to allocate memory for the initial tensor somewhere else
    [[maybe_unused]] auto l0_host_dummy_tensor_0 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_1 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_2 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_3 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_4 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_5 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_6 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_7 = context.create_host_tensor(ov::element::f32, dummy_shape);

    auto* actual = first_output_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(actual[i], 6.f, 1e-5) << "Expected=6, actual=" << actual[i] << " for index " << i;
    }

    // imitates blob reallocation
    OV_ASSERT_NO_THROW(input_tensor.set_shape({1, 50, 20, 20}));
    OV_ASSERT_NO_THROW(input_tensor.set_shape(in_shape));

    OV_ASSERT_NO_THROW(second_output_tensor = inference_request.get_tensor(output));
    OV_ASSERT_NO_THROW(second_output_tensor.set_shape({1, 20, 20, 20}));
    OV_ASSERT_NO_THROW(second_output_tensor.set_shape(out_shape));

    OV_ASSERT_NO_THROW(input_tensor = inference_request.get_tensor(input));
    input_data = input_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 9.f;
    }

    OV_ASSERT_NO_THROW(inference_request.infer());
    OV_ASSERT_NO_THROW(second_output_tensor = inference_request.get_tensor(output));

    actual = second_output_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_NEAR(actual[i], 10.f, 1e-5) << "Expected=10, actual=" << actual[i] << " for index " << i;
    }
}

TEST_P(SetShapeInferRunTests, checkResultsAfterStateTensorsReallocation) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    testing::internal::Random random(1);
    ov::Tensor input_tensor;

    auto original_shape = Shape{1, 10, 10, 10};
    auto dummy_shape = Shape{1, 50, 100, 100};
    auto shape_size = ov::shape_size(original_shape);
    auto model = createModelWithStates(element::f32, original_shape);

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    auto input = compiled_model.input();
    OV_ASSERT_NO_THROW(input_tensor = inference_request.get_tensor(input));
    auto* input_data = input_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = static_cast<float>(random.Generate(10));
    }

    for (auto&& state : inference_request.query_state()) {
        state.reset();
    }

    OV_ASSERT_NO_THROW(inference_request.infer());

    auto output_tensor = inference_request.get_tensor("sigmod_state");
    auto output_data = output_tensor.data<float>();
    for (size_t i = 0; i < output_tensor.get_size(); i++) {
        ASSERT_NEAR(0.5f, output_data[i], 1e-5);
    }

    auto states = inference_request.query_state();
    for (auto state : states) {
        auto last_state = state.get_state();
        auto last_state_size = last_state.get_size();
        auto last_state_data = static_cast<float*>(last_state.data());

        ASSERT_TRUE(last_state_size != 0) << "State size should not be 0";

        for (size_t i = 0; i < last_state_size; ++i) {
            ASSERT_NEAR(0.0, last_state_data[i], 1e-5);
        }
    }

    // create dummy Tensors to force the driver to allocate memory for the initial tensor somewhere else
    [[maybe_unused]] auto l0_host_dummy_tensor_0 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_1 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_2 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_3 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_4 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_5 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_6 = context.create_host_tensor(ov::element::f32, dummy_shape);
    [[maybe_unused]] auto l0_host_dummy_tensor_7 = context.create_host_tensor(ov::element::f32, dummy_shape);

    for (auto item : inference_request.query_state()) {
        auto tensor_state = item.get_state();
        auto original_shape = tensor_state.get_shape();
        OV_ASSERT_NO_THROW(tensor_state.set_shape({1, 50, 20, 20}));
        OV_ASSERT_NO_THROW(tensor_state.set_shape(original_shape));
    }

    for (auto&& state : inference_request.query_state()) {
        state.reset();
    }

    for (auto state : states) {
        auto last_state = state.get_state();
        auto last_state_size = last_state.get_size();
        auto last_state_data = static_cast<float*>(last_state.data());

        ASSERT_TRUE(last_state_size != 0) << "State size should not be 0";

        for (size_t i = 0; i < last_state_size; ++i) {
            last_state_data[i] = 1.0f;
        }
    }

    OV_ASSERT_NO_THROW(inference_request.infer());

    for (auto state : states) {
        auto last_state = state.get_state();
        auto last_state_size = last_state.get_size();
        auto last_state_data = static_cast<float*>(last_state.data());

        ASSERT_TRUE(last_state_size != 0) << "State size should not be 0";

        for (size_t i = 0; i < last_state_size; ++i) {
            ASSERT_NEAR(input_data[i], last_state_data[i], 1e-5);
        }
    }
}

using CpuVaTensorsTests = InferRequestRunTests;

TEST_P(CpuVaTensorsTests, DontDestroyImportedMemory) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::InferRequest inference_request;
    ov::Tensor first_output;
    ov::Tensor second_output;
    ov::Tensor global_input;
    float* data;
    ov::CompiledModel compiled_model;

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    global_input = inference_request.get_input_tensor();
    memset(global_input.data(), 1, global_input.get_byte_size());
    OV_ASSERT_NO_THROW(inference_request.infer());
    first_output = inference_request.get_output_tensor(0);

    compiled_model = {};
    inference_request = {};

    OV_ASSERT_NO_THROW(compiled_model = core->compile_model(ov_model, target_device, configuration));
    OV_ASSERT_NO_THROW(inference_request = compiled_model.create_infer_request());
    OV_ASSERT_NO_THROW(inference_request.set_input_tensor(global_input));
    OV_ASSERT_NO_THROW(inference_request.infer());
    second_output = inference_request.get_output_tensor(0);

    EXPECT_NE(first_output.data(), second_output.data());
    EXPECT_EQ(memcmp(first_output.data(), second_output.data(), second_output.get_byte_size()), 0);

    const size_t byte_size = global_input.get_byte_size();
    data = static_cast<float*>(::operator new(byte_size, std::align_val_t(4096)));
    memset(data, 1, byte_size);

    for (int i = 0; i < 10; i++) {
        {
            ov::Tensor input_data_tensor{ov::element::f32, global_input.get_shape(), data};
            OV_ASSERT_NO_THROW(inference_request.set_input_tensor(input_data_tensor));
            OV_ASSERT_NO_THROW(inference_request.infer());
        }
        second_output = inference_request.get_output_tensor(0);

        EXPECT_NE(first_output.data(), second_output.data());
        EXPECT_EQ(memcmp(first_output.data(), second_output.data(), second_output.get_byte_size()), 0);
    }

    inference_request = {};

    ::operator delete(data, std::align_val_t(4096));
}

TEST_P(CpuVaTensorsTests, SetMultiplePageAllignedTensors) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);

    const int inferences = 32;
    ov::InferRequest inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    float* input_data;
    float* output_data[inferences];

    const auto input_byte_size = shape_size * sizeof(float);
    input_data = static_cast<float*>(::operator new(input_byte_size, std::align_val_t(4096)));
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 0.f;
    }
    input_tensor = ov::Tensor{ov::element::f32, shape, input_data};

    inference_request = compiled_model.create_infer_request();

    for (int i = 0; i < inferences; i++) {
        auto tensor = inference_request.get_output_tensor(0);
        const auto byte_size = tensor.get_byte_size();

        output_data[i] = static_cast<float*>(::operator new(byte_size, std::align_val_t(4096)));
        output_tensor[i] = ov::Tensor{ov::element::f32, tensor.get_shape(), output_data[i]};
    }

    inference_request.set_input_tensor(input_tensor);
    inference_request.set_output_tensor(output_tensor[0]);

    inference_request.infer();  // Adds '1' to each element

    for (int i = 1; i < inferences; i++) {
        inference_request.set_output_tensor(output_tensor[i]);
        inference_request.set_input_tensor(output_tensor[i - 1]);

        inference_request.infer();  // Adds '1' to each element
    }

    float expected_result = 1.f;

    for (int i = 0; i < inferences; i++) {
        auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
        EXPECT_EQ(output_tensor_data, output_data[i]);
        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                << "Output=" << i << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
                << " for index " << j;
        }
        expected_result++;
    }

    inference_request = {};

    input_tensor = {};
    ::operator delete(input_data, std::align_val_t(4096));
    for (int i = 0; i < inferences; i++) {
        output_tensor[i] = {};
        ::operator delete(output_data[i], std::align_val_t(4096));
    }
}

TEST_P(CpuVaTensorsTests, SetMultipleAllignedAndNotAllignedTensors) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);

    const int inferences = 32;
    ov::InferRequest inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    float* input_data;
    float* output_data[inferences];

    const auto input_byte_size = shape_size * sizeof(float);
    input_data = static_cast<float*>(::operator new(input_byte_size, std::align_val_t(4096)));
    input_tensor = ov::Tensor{ov::element::f32, shape, input_data};

    inference_request = compiled_model.create_infer_request();
    for (int i = 0; i < inferences; i++) {
        auto tensor = inference_request.get_output_tensor(0);
        const auto byte_size = tensor.get_byte_size();

        if (i % 2 == 0) {
            output_data[i] = static_cast<float*>(::operator new(byte_size, std::align_val_t(16)));
        } else {
            output_data[i] = static_cast<float*>(::operator new(byte_size, std::align_val_t(4096)));
        }
        output_tensor[i] = ov::Tensor{ov::element::f32, tensor.get_shape(), output_data[i]};
    }

    inference_request.set_input_tensor(input_tensor);
    inference_request.set_output_tensor(output_tensor[0]);

    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 0.f;
    }

    inference_request.infer();  // Adds '1' to each element

    for (int i = 1; i < inferences; i++) {
        inference_request.set_output_tensor(output_tensor[i]);
        inference_request.set_input_tensor(output_tensor[i - 1]);

        inference_request.infer();  // Adds '1' to each element
    }

    float expected_result = 1.f;

    for (int i = 0; i < inferences; i++) {
        auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                << "Output=" << i << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
                << " for index " << j;
        }
        expected_result++;
    }

    inference_request = {};

    input_tensor = {};
    ::operator delete(input_data, std::align_val_t(4096));
    for (int i = 0; i < inferences; i++) {
        output_tensor[i] = {};
        if (i % 2 == 0) {
            ::operator delete(output_data[i], std::align_val_t(16));
        } else {
            ::operator delete(output_data[i], std::align_val_t(4096));
        }
    }
}

TEST_P(CpuVaTensorsTests, SetMultipleRemoteAllignedAndNotAllignedTensors) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    auto context = core->get_default_context(target_device);
    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);

    const int inferences = 32;
    ov::InferRequest inference_request;
    ov::Tensor input_tensor;
    std::array<ov::Tensor, inferences> output_tensor;

    float* input_data;
    float* output_data[inferences];

    const auto input_byte_size = shape_size * sizeof(float);
    input_data = static_cast<float*>(::operator new(input_byte_size, std::align_val_t(16)));
    input_tensor = ov::Tensor{ov::element::f32, shape, input_data};

    inference_request = compiled_model.create_infer_request();
    for (int i = 0; i < inferences; i++) {
        auto tensor = inference_request.get_output_tensor(0);
        const auto byte_size = tensor.get_byte_size();

        if (i % 4 == 0) {
            output_data[i] = static_cast<float*>(::operator new(byte_size, std::align_val_t(16)));
            output_tensor[i] = ov::Tensor{ov::element::f32, tensor.get_shape(), output_data[i]};
        } else if (i % 4 == 1) {
            output_data[i] = static_cast<float*>(::operator new(byte_size, std::align_val_t(4096)));
            output_tensor[i] = ov::Tensor{ov::element::f32, tensor.get_shape(), output_data[i]};
        } else if (i % 4 == 2) {
            output_tensor[i] = context.create_host_tensor(ov::element::f32, shape);
        } else if (i % 4 == 3) {
            output_data[i] = static_cast<float*>(::operator new(byte_size, std::align_val_t(4096)));
            output_tensor[i] = ov::Tensor{ov::element::f32, tensor.get_shape(), output_data[i]};
        }
    }

    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 0.f;
    }

    inference_request.set_input_tensor(input_tensor);
    inference_request.set_output_tensor(output_tensor[0]);

    inference_request.infer();  // Adds '1' to each element

    for (int i = 1; i < inferences; i++) {
        inference_request.set_output_tensor(output_tensor[i]);
        inference_request.set_input_tensor(output_tensor[i - 1]);

        inference_request.infer();  // Adds '1' to each element
    }

    float expected_result = 1.f;

    for (int i = 0; i < inferences; i++) {
        auto* output_tensor_data = reinterpret_cast<float*>(output_tensor[i].data());
        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                << "Output=" << i << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
                << " for index " << j;
        }
        expected_result++;
    }

    inference_request = {};

    input_tensor = {};
    ::operator delete(input_data, std::align_val_t(16));
    for (int i = 0; i < inferences; i++) {
        output_tensor[i] = {};
        if (i % 4 == 0) {
            ::operator delete(output_data[i], std::align_val_t(16));
        } else if (i % 4 == 1) {
            ::operator delete(output_data[i], std::align_val_t(4096));
        } else if (i % 4 == 3) {
            ::operator delete(output_data[i], std::align_val_t(4096));
        }
    }
}

TEST_P(CpuVaTensorsTests, SetAndDestroyDifferentAlignedTensors) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request0, inference_request1;

    const auto input_byte_size = shape_size * sizeof(float);
    auto input_data = static_cast<float*>(::operator new(input_byte_size, std::align_val_t(4096)));
    // Create two tensors for the same buffer to mimic weights/data sharing among multiple inference requests
    auto input_tensor0 = ov::Tensor{ov::element::f32, shape, input_data};
    auto input_tensor1 = ov::Tensor{ov::element::f32, shape, input_data};

    inference_request0 = compiled_model.create_infer_request();
    inference_request1 = compiled_model.create_infer_request();

    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 6.f;
    }

    inference_request0.set_input_tensor(input_tensor0);
    inference_request0.infer();
    inference_request0.set_input_tensor(input_tensor1);
    inference_request1.set_input_tensor(input_tensor1);
    inference_request0.infer();

    auto output_tensor0 = inference_request0.get_output_tensor();
    inference_request0 = {};

    inference_request1.infer();
    inference_request1.set_input_tensor(input_tensor0);
    inference_request1.infer();

    auto output_tensor1 = inference_request1.get_output_tensor();
    inference_request1 = {};

    float expected_result = 7.f;

    auto* output_tensor_data = reinterpret_cast<float*>(output_tensor0.data());
    for (size_t j = 0; j < shape_size; ++j) {
        ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
            << " Expected=" << expected_result << ", actual=" << output_tensor_data[j] << " for index " << j;
    }

    output_tensor_data = reinterpret_cast<float*>(output_tensor1.data());
    for (size_t j = 0; j < shape_size; ++j) {
        ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
            << " Expected=" << expected_result << ", actual=" << output_tensor_data[j] << " for index " << j;
    }

    inference_request0 = {};
    inference_request1 = {};

    input_tensor0 = {};
    input_tensor1 = {};
    ::operator delete(input_data, std::align_val_t(4096));
}

TEST_P(CpuVaTensorsTests, checkResultsAfterStateTensorsUseImportCpuVa0) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    testing::internal::Random random(1);
    ov::Tensor input_tensor;

    auto original_shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(original_shape);
    auto model = createModelWithStates(element::f32, original_shape);

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    auto input = compiled_model.input();
    OV_ASSERT_NO_THROW(input_tensor = inference_request.get_tensor(input));
    auto* input_data = input_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = static_cast<float>(random.Generate(10));
    }

    float* state_data[3];
    ov::Tensor state_tensor[3];

    auto states = inference_request.query_state();

    auto get_tensor_state = states[0].get_state();
    auto tensor_state_shape = get_tensor_state.get_shape();
    auto l0_host_tensor = context.create_host_tensor(ov::element::f32, tensor_state_shape);
    states[0].set_state(l0_host_tensor);

    get_tensor_state = states[1].get_state();
    tensor_state_shape = get_tensor_state.get_shape();
    auto state_byte_size = ov::shape_size(tensor_state_shape) * sizeof(float);
    state_data[0] = static_cast<float*>(::operator new(state_byte_size, std::align_val_t(4096)));
    state_tensor[0] = ov::Tensor{ov::element::f32, tensor_state_shape, state_data[0]};
    states[1].set_state(state_tensor[0]);

    for (auto&& state : states) {
        state.reset();
    }

    OV_ASSERT_NO_THROW(inference_request.infer());

    auto output_tensor = inference_request.get_tensor("sigmod_state");
    auto output_data = output_tensor.data<float>();
    for (size_t i = 0; i < output_tensor.get_size(); i++) {
        ASSERT_NEAR(0.5f, output_data[i], 1e-5);
    }

    states = inference_request.query_state();

    get_tensor_state = states[0].get_state();
    tensor_state_shape = get_tensor_state.get_shape();
    state_byte_size = ov::shape_size(tensor_state_shape) * sizeof(float);
    state_data[1] = static_cast<float*>(::operator new(state_byte_size, std::align_val_t(4096)));
    state_tensor[1] = ov::Tensor{ov::element::f32, tensor_state_shape, state_data[1]};
    states[0].set_state(state_tensor[1]);

    get_tensor_state = states[1].get_state();
    tensor_state_shape = get_tensor_state.get_shape();
    state_byte_size = ov::shape_size(tensor_state_shape) * sizeof(float);
    state_data[2] = static_cast<float*>(::operator new(state_byte_size, std::align_val_t(64)));
    state_tensor[2] = ov::Tensor{ov::element::f32, tensor_state_shape, state_data[2]};
    states[1].set_state(state_tensor[2]);

    for (size_t i = 0; i < states[0].get_state().get_size(); ++i) {
        state_data[1][i] = 1.0f;
    }
    for (size_t i = 0; i < states[1].get_state().get_size(); ++i) {
        state_data[2][i] = 1.0f;
    }

    OV_ASSERT_NO_THROW(inference_request.infer());

    auto get_state_data = static_cast<float*>(l0_host_tensor.data());
    for (size_t i = 0; i < get_tensor_state.get_size(); ++i) {
        ASSERT_NEAR(0.0, get_state_data[i], 1e-5);
        ASSERT_NEAR(0.0, state_data[0][i], 1e-5);

        ASSERT_NEAR(input_data[i], state_data[1][i], 1e-5);
        ASSERT_NEAR(input_data[i], state_data[2][i], 1e-5);
    }

    inference_request = {};

    state_tensor[0] = {};
    state_tensor[1] = {};
    state_tensor[2] = {};

    ::operator delete(state_data[0], std::align_val_t(4096));
    ::operator delete(state_data[1], std::align_val_t(4096));
    ::operator delete(state_data[2], std::align_val_t(64));
}

TEST_P(CpuVaTensorsTests, checkResultsAfterStateTensorsUseImportCpuVa1) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    testing::internal::Random random(1);
    ov::Tensor input_tensor;

    auto original_shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(original_shape);
    auto model = createModelWithStates(element::f32, original_shape);

    auto context = core->get_default_context(target_device);

    ov::CompiledModel compiled_model = core->compile_model(model, target_device, configuration);
    ov::InferRequest inference_request;
    inference_request = compiled_model.create_infer_request();

    auto input = compiled_model.input();
    OV_ASSERT_NO_THROW(input_tensor = inference_request.get_tensor(input));
    auto* input_data = input_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = static_cast<float>(random.Generate(10));
    }

    float* state_data[3];
    ov::Tensor state_tensor[3];

    auto states = inference_request.query_state();

    auto get_tensor_state = states[0].get_state();
    auto tensor_state_shape = get_tensor_state.get_shape();
    auto l0_host_tensor = context.create_host_tensor(ov::element::f32, tensor_state_shape);
    states[0].set_state(l0_host_tensor);

    get_tensor_state = states[1].get_state();
    tensor_state_shape = get_tensor_state.get_shape();
    auto state_byte_size = ov::shape_size(tensor_state_shape) * sizeof(float);

    state_data[0] = static_cast<float*>(::operator new(state_byte_size, std::align_val_t(4096)));
    state_tensor[0] = ov::Tensor{ov::element::f32, tensor_state_shape, state_data[0]};
    states[1].set_state(state_tensor[0]);

    for (auto&& state : states) {
        state.reset();
    }

    OV_ASSERT_NO_THROW(inference_request.infer());

    auto output_tensor = inference_request.get_tensor("sigmod_state");
    auto output_data = output_tensor.data<float>();
    for (size_t i = 0; i < output_tensor.get_size(); i++) {
        ASSERT_NEAR(0.5f, output_data[i], 1e-5);
    }

    states = inference_request.query_state();

    get_tensor_state = states[0].get_state();
    tensor_state_shape = get_tensor_state.get_shape();
    state_byte_size = ov::shape_size(tensor_state_shape) * sizeof(float);
    state_data[1] = static_cast<float*>(::operator new(state_byte_size, std::align_val_t(64)));
    state_tensor[1] = ov::Tensor{ov::element::f32, tensor_state_shape, state_data[1]};
    states[0].set_state(state_tensor[1]);

    get_tensor_state = states[1].get_state();
    tensor_state_shape = get_tensor_state.get_shape();
    state_byte_size = ov::shape_size(tensor_state_shape) * sizeof(float);
    state_data[2] = static_cast<float*>(::operator new(state_byte_size, std::align_val_t(4096)));
    state_tensor[2] = ov::Tensor{ov::element::f32, tensor_state_shape, state_data[2]};
    states[1].set_state(state_tensor[2]);

    for (size_t i = 0; i < states[0].get_state().get_size(); ++i) {
        state_data[1][i] = 1.0f;
    }
    for (size_t i = 0; i < states[1].get_state().get_size(); ++i) {
        state_data[2][i] = 1.0f;
    }

    OV_ASSERT_NO_THROW(inference_request.infer());

    auto get_state_data = static_cast<float*>(l0_host_tensor.data());
    for (size_t i = 0; i < get_tensor_state.get_size(); ++i) {
        ASSERT_NEAR(0.0, get_state_data[i], 1e-5);
        ASSERT_NEAR(0.0, state_data[0][i], 1e-5);

        ASSERT_NEAR(input_data[i], state_data[1][i], 1e-5);
        ASSERT_NEAR(input_data[i], state_data[2][i], 1e-5);
    }

    inference_request = {};

    state_tensor[0] = {};
    state_tensor[1] = {};
    state_tensor[2] = {};

    ::operator delete(state_data[0], std::align_val_t(4096));
    ::operator delete(state_data[1], std::align_val_t(64));
    ::operator delete(state_data[2], std::align_val_t(4096));
}

TEST_P(CpuVaTensorsTests, checkResultsAfterRawMemoryIsDestroyedAndReallocatedAfterEachRun) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto zeroInit = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (!zeroInit->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "External memory standard allocation is not supported on this platform.";
    }

    ov::Core internal_core;
    ov::InferRequest inference_request;
    std::string logs;
    std::mutex logs_mutex;
    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(ov::element::f32, shape, "N...");

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        ov::CompiledModel compiled_model = internal_core.compile_model(model, target_device, configuration);
        internal_core.set_property(target_device, ov::log::level(ov::log::Level::DEBUG));
        inference_request = compiled_model.create_infer_request();
    }
    logs.clear();

    for (size_t i = 0; i < 10; ++i) {
        float* input_data = static_cast<float*>(::operator new(shape_size * sizeof(float), std::align_val_t(4096)));
        float* output_data = static_cast<float*>(::operator new(shape_size * sizeof(float), std::align_val_t(4096)));
        for (size_t j = 0; j < shape_size; ++j) {
            input_data[j] = static_cast<float>(i);
        }

        {
            utils::LogCallbackGuard log_callback_guard(log_cb);
            inference_request.set_input_tensor(ov::Tensor{ov::element::f32, shape, input_data});
            inference_request.set_output_tensor(ov::Tensor{ov::element::f32, shape, output_data});
            inference_request.infer();
        }

        ASSERT_NE(logs.find("deallocate the tensor data"), std::string::npos);

        logs.clear();

        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_data[j], input_data[j] + 1.0f, 1e-5)
                << "Run " << i << ": Expected=" << input_data[j] + 1.0f << ", actual=" << output_data[j]
                << " for index " << j;
        }

        ::operator delete(input_data, std::align_val_t(4096));
        ::operator delete(output_data, std::align_val_t(4096));
    }
}

TEST_P(CpuVaTensorsTests, checkResultsAfterRunningWithSameRawMemoryMultipleTimes) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto zeroInit = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (!zeroInit->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "External memory standard allocation is not supported on this platform.";
    }

    ov::Core internal_core;
    ov::InferRequest inference_request;
    std::string logs;
    std::mutex logs_mutex;
    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(ov::element::f32, shape, "N...");

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    float* input_data = static_cast<float*>(::operator new(shape_size * sizeof(float), std::align_val_t(4096)));
    float* output_data = static_cast<float*>(::operator new(shape_size * sizeof(float), std::align_val_t(4096)));

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        ov::CompiledModel compiled_model = internal_core.compile_model(model, target_device, configuration);
        internal_core.set_property(target_device, ov::log::level(ov::log::Level::DEBUG));
        inference_request = compiled_model.create_infer_request();
        inference_request.set_input_tensor(ov::Tensor{ov::element::f32, shape, input_data});
        inference_request.set_output_tensor(ov::Tensor{ov::element::f32, shape, output_data});
    }
    logs.clear();

    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < shape_size; ++j) {
            input_data[j] = static_cast<float>(i);
        }

        {
            utils::LogCallbackGuard log_callback_guard(log_cb);
            inference_request.infer();
        }

        if (i == 0) {
            ASSERT_EQ(logs.find("import the tensor data"), std::string::npos);
        } else {
            ASSERT_NE(logs.find("import the tensor data"), std::string::npos);
        }
        ASSERT_NE(logs.find("deallocate the tensor data"), std::string::npos);

        logs.clear();

        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_data[j], input_data[j] + 1.0f, 1e-5)
                << "Run " << i << ": Expected=" << input_data[j] + 1.0f << ", actual=" << output_data[j]
                << " for index " << j;
        }
    }

    ::operator delete(input_data, std::align_val_t(4096));
    ::operator delete(output_data, std::align_val_t(4096));
}

TEST_P(CpuVaTensorsTests, checkResultsAfterRunningWithSameZeroTensorMultipleTimes) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto zeroInit = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (!zeroInit->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "External memory standard allocation is not supported on this platform.";
    }

    ov::Core internal_core;
    ov::InferRequest inference_request;
    float *input_data, *output_data;
    ov::Tensor input_tensor, output_tensor;
    std::string logs;
    std::mutex logs_mutex;
    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(ov::element::f32, shape, "N...");

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        ov::CompiledModel compiled_model = internal_core.compile_model(model, target_device, configuration);
        internal_core.set_property(target_device, ov::log::level(ov::log::Level::DEBUG));
        inference_request = compiled_model.create_infer_request();
        input_tensor = inference_request.get_input_tensor();
        output_tensor = inference_request.get_output_tensor();
        input_data = input_tensor.data<float>();
        output_data = output_tensor.data<float>();
    }
    logs.clear();

    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < shape_size; ++j) {
            input_data[j] = static_cast<float>(i);
        }

        {
            utils::LogCallbackGuard log_callback_guard(log_cb);
            inference_request.infer();
        }

        ASSERT_EQ(logs.find("import the tensor data"), std::string::npos);
        ASSERT_EQ(logs.find("deallocate the tensor data"), std::string::npos);

        logs.clear();

        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_data[j], input_data[j] + 1.0f, 1e-5)
                << "Run " << i << ": Expected=" << input_data[j] + 1.0f << ", actual=" << output_data[j]
                << " for index " << j;
        }
    }
}

TEST_P(CpuVaTensorsTests, checkResultsAfterRunningWithSameZeroHostTensorMultipleTimes) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto zeroInit = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (!zeroInit->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "External memory standard allocation is not supported on this platform.";
    }

    ov::Core internal_core;
    auto context = internal_core.get_default_context(target_device);
    ov::InferRequest inference_request;
    std::string logs;
    std::mutex logs_mutex;
    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(ov::element::f32, shape, "N...");

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    ov::Tensor input_tensor = context.create_host_tensor(ov::element::f32, shape);
    ov::Tensor output_tensor = context.create_host_tensor(ov::element::f32, shape);
    float* input_data = input_tensor.data<float>();
    float* output_data = output_tensor.data<float>();

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        ov::CompiledModel compiled_model = internal_core.compile_model(model, target_device, configuration);
        internal_core.set_property(target_device, ov::log::level(ov::log::Level::DEBUG));
        inference_request = compiled_model.create_infer_request();
        inference_request.set_input_tensor(input_tensor);
        inference_request.set_output_tensor(output_tensor);
    }
    logs.clear();

    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < shape_size; ++j) {
            input_data[j] = static_cast<float>(i);
        }

        {
            utils::LogCallbackGuard log_callback_guard(log_cb);
            inference_request.infer();
        }

        ASSERT_EQ(logs.find("import the tensor data"), std::string::npos);
        ASSERT_EQ(logs.find("deallocate the tensor data"), std::string::npos);

        logs.clear();

        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_data[j], input_data[j] + 1.0f, 1e-5)
                << "Run " << i << ": Expected=" << input_data[j] + 1.0f << ", actual=" << output_data[j]
                << " for index " << j;
        }
    }
}

TEST_P(CpuVaTensorsTests, checkResultsAfterRunningWithSameRawMemoryMultipleTimesAllocatingRandomZeroMemoryInBetween) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto zeroInit = ::intel_npu::ZeroInitStructsHolder::getInstance();
    if (!zeroInit->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "External memory standard allocation is not supported on this platform.";
    }

    ov::Core internal_core;
    auto context = internal_core.get_default_context(target_device);
    auto shape = Shape{1, 16, 16, 16};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(ov::element::f32, shape, "N...");
    std::vector<ov::Tensor> input_tensor;

    float* input_data = static_cast<float*>(::operator new(shape_size * sizeof(float), std::align_val_t(4096)));
    float* output_data = static_cast<float*>(::operator new(shape_size * sizeof(float), std::align_val_t(4096)));

    ov::CompiledModel compiled_model = internal_core.compile_model(model, target_device, configuration);
    auto inference_request = compiled_model.create_infer_request();
    inference_request.set_input_tensor(ov::Tensor{ov::element::f32, shape, input_data});
    inference_request.set_output_tensor(ov::Tensor{ov::element::f32, shape, output_data});

    for (size_t i = 0; i < 5; ++i) {
        for (size_t j = 0; j < shape_size; ++j) {
            input_data[j] = static_cast<float>(i);
        }

        input_tensor.push_back(context.create_host_tensor(ov::element::f32, shape));
        input_tensor.push_back(context.create_host_tensor(ov::element::f32, shape));
        input_tensor.push_back(context.create_host_tensor(ov::element::f32, shape));
        input_tensor.push_back(context.create_host_tensor(ov::element::f32, shape));

        OV_ASSERT_NO_THROW(inference_request.infer());

        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_data[j], input_data[j] + 1.0f, 1e-5)
                << "Run " << i << ": Expected=" << input_data[j] + 1.0f << ", actual=" << output_data[j]
                << " for index " << j;
        }
    }

    ::operator delete(input_data, std::align_val_t(4096));
    ::operator delete(output_data, std::align_val_t(4096));
}

class DynamicBoundsTests : public InferRequestRunTests {
public:
    void SetUp() override {
        InferRequestRunTests::SetUp();
        configuration.insert({ov::intel_npu::compilation_mode.name(), ov::Any("DefaultHW")});
    }
};

TEST_P(DynamicBoundsTests, ChangeShapeAfterTensorIsSet) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto model_shape = PartialShape{1, ov::Dimension(1, 10), 2, 2};
    auto model = createModel(element::f32, model_shape, "N...");

    auto compiled_model = core->compile_model(model, target_device, configuration);
    // Create InferRequest
    ov::InferRequest req;
    req = compiled_model.create_infer_request();

    auto shape = Shape{1, 4, 2, 2};
    auto shape_size = ov::shape_size(shape);
    auto input_tensor = ov::Tensor{ov::element::f32, shape};
    auto output_tensor = ov::Tensor{ov::element::f32, shape};

    ASSERT_EQ(shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(shape, input_tensor.get_shape());
    ASSERT_EQ(shape, output_tensor.get_shape());

    req.set_input_tensor(input_tensor);
    req.set_output_tensor(output_tensor);

    auto input_data = input_tensor.data<float>();
    auto output_data = output_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 21.f;
    }

    req.infer();  // Adds '1' to each element

    auto expected = 22.f;
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_EQ(output_data[i], expected)
            << ": Expected=" << expected << ", actual=" << output_data[i] << " for index " << i;
    }

    auto input_data_after_run = input_tensor.data<float>();
    auto output_data_after_run = output_tensor.data<float>();

    ASSERT_EQ(input_data, input_data_after_run);
    ASSERT_EQ(output_data, output_data_after_run);

    auto new_shape = Shape{1, 6, 2, 2};
    auto new_shape_size = ov::shape_size(new_shape);
    input_tensor.set_shape(new_shape);
    output_tensor.set_shape(new_shape);

    ASSERT_EQ(new_shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(new_shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(new_shape, input_tensor.get_shape());
    ASSERT_EQ(new_shape, output_tensor.get_shape());

    input_data = input_tensor.data<float>();
    output_data = output_tensor.data<float>();

    for (size_t i = 0; i < new_shape_size; ++i) {
        input_data[i] = 25.f;
    }

    req.infer();  // Adds '1' to each element

    expected = 26.f;
    for (size_t i = 0; i < new_shape_size; ++i) {
        ASSERT_EQ(output_data[i], expected)
            << ": Expected=" << expected << ", actual=" << output_data[i] << " for index " << i;
    }

    ASSERT_EQ(new_shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(new_shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(new_shape, input_tensor.get_shape());
    ASSERT_EQ(new_shape, output_tensor.get_shape());

    input_data_after_run = input_tensor.data<float>();
    output_data_after_run = output_tensor.data<float>();

    ASSERT_EQ(input_data, input_data_after_run);
    ASSERT_EQ(output_data, output_data_after_run);
}

TEST_P(DynamicBoundsTests, ChangeShapeAfterTensorIsSetUsingAlignedExternalMemory) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto model_shape = PartialShape{1, ov::Dimension(1, 10), 4, 64};
    auto model = createModel(element::f32, model_shape, "N...");

    auto compiled_model = core->compile_model(model, target_device, configuration);
    // Create InferRequest
    ov::InferRequest req;
    req = compiled_model.create_infer_request();

    ov::Allocator allocator{ov::test::utils::DefaultAllocatorAligned{}};

    auto shape = Shape{1, 8, 4, 64};
    auto shape_size = ov::shape_size(shape);
    auto input_tensor = ov::Tensor{ov::element::f32, shape, allocator};
    auto output_tensor = ov::Tensor{ov::element::f32, shape, allocator};

    ASSERT_EQ(shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(shape, input_tensor.get_shape());
    ASSERT_EQ(shape, output_tensor.get_shape());

    req.set_input_tensor(input_tensor);
    req.set_output_tensor(output_tensor);

    auto* input_data = input_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 21.f;
    }

    req.infer();  // Adds '1' to each element

    auto expected = 22.f;
    auto* output_data = output_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_EQ(output_data[i], expected)
            << ": Expected=" << expected << ", actual=" << output_data[i] << " for index " << i;
    }

    auto new_shape = Shape{1, 6, 4, 64};
    auto new_shape_size = ov::shape_size(new_shape);
    input_tensor.set_shape(new_shape);
    output_tensor.set_shape(new_shape);

    ASSERT_EQ(new_shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(new_shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(new_shape, input_tensor.get_shape());
    ASSERT_EQ(new_shape, output_tensor.get_shape());

    input_data = input_tensor.data<float>();
    output_data = output_tensor.data<float>();

    for (size_t i = 0; i < new_shape_size; ++i) {
        input_data[i] = 25.f;
    }

    req.infer();  // Adds '1' to each element

    expected = 26.f;
    for (size_t i = 0; i < new_shape_size; ++i) {
        ASSERT_EQ(output_data[i], expected)
            << ": Expected=" << expected << ", actual=" << output_data[i] << " for index " << i;
    }

    ASSERT_EQ(new_shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(new_shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(new_shape, input_tensor.get_shape());
    ASSERT_EQ(new_shape, output_tensor.get_shape());
}

TEST_P(DynamicBoundsTests, RunningTwiceWithRemoteTensor) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto model_shape = PartialShape{1, ov::Dimension(1, 10), 4, 64};
    auto model = createModel(element::f32, model_shape, "N...");

    auto compiled_model = core->compile_model(model, target_device, configuration);
    // Create InferRequest
    ov::InferRequest req;
    req = compiled_model.create_infer_request();

    auto context = core->get_default_context(target_device);

    auto shape = Shape{1, 8, 4, 64};
    auto shape_size = ov::shape_size(shape);
    auto input_tensor = context.create_host_tensor(ov::element::f32, shape);
    auto output_tensor = context.create_host_tensor(ov::element::f32, shape);

    ASSERT_EQ(shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(shape, input_tensor.get_shape());
    ASSERT_EQ(shape, output_tensor.get_shape());

    req.set_input_tensor(input_tensor);
    req.set_output_tensor(output_tensor);

    auto* input_data = input_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 21.f;
    }

    req.infer();  // Adds '1' to each element

    auto expected = 22.f;
    auto* output_data = output_tensor.data<float>();
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_EQ(output_data[i], expected)
            << ": Expected=" << expected << ", actual=" << output_data[i] << " for index " << i;
    }

    for (size_t i = 0; i < shape_size; ++i) {
        input_data[i] = 25.f;
    }

    req.infer();  // Adds '1' to each element

    expected = 26.f;
    for (size_t i = 0; i < shape_size; ++i) {
        ASSERT_EQ(output_data[i], expected)
            << ": Expected=" << expected << ", actual=" << output_data[i] << " for index " << i;
    }

    ASSERT_EQ(shape_size * sizeof(float), input_tensor.get_byte_size());
    ASSERT_EQ(shape_size * sizeof(float), output_tensor.get_byte_size());
    ASSERT_EQ(shape, input_tensor.get_shape());
    ASSERT_EQ(shape, output_tensor.get_shape());
}

TEST_P(DynamicBoundsTests, ExpectErrorFromWrongTensorShape) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    auto model_shape = PartialShape{1, ov::Dimension(1, 10), 4, 64};
    auto model = createModel(element::f32, model_shape, "N...");

    auto compiled_model = core->compile_model(model, target_device, configuration);
    // Create InferRequest
    ov::InferRequest req;
    req = compiled_model.create_infer_request();

    auto context = core->get_default_context(target_device);
    auto input_tensor = context.create_host_tensor(ov::element::f32, Shape{1, 8, 2, 64});
    OV_EXPECT_THROW(req.set_input_tensor(input_tensor),
                    ov::Exception,
                    HasSubstr("The tensor shape is not compatible with the model input/output shape"));

    auto output_tensor = context.create_host_tensor(ov::element::f32, Shape{1, 8, 12, 64});
    OV_EXPECT_THROW(req.set_output_tensor(output_tensor),
                    ov::Exception,
                    HasSubstr("The tensor shape is not compatible with the model input/output shape"));
}

using NumStreamsTests = InferRequestRunTests;

TEST_P(NumStreamsTests, RunWithDifferentNumStreamsCheckResults) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    auto shape = Shape{1, 2, 64, 64};
    auto shape_size = ov::shape_size(shape);
    auto model = createModel(element::f32, shape, "N...");

    auto compiled_model = core->compile_model(model, target_device, configuration);
    const uint32_t inferences = 32;
    std::array<ov::InferRequest, inferences> inference_request;

    for (uint32_t i = 0; i < inferences; i++) {
        inference_request[i] = compiled_model.create_infer_request();

        auto input_tensor = inference_request[i].get_input_tensor();
        auto* input_data = reinterpret_cast<float*>(input_tensor.data());
        for (size_t j = 0; j < shape_size; ++j) {
            input_data[j] = static_cast<float>(i);
        }
    }

    for (uint32_t i = 0; i < inferences; i++) {
        OV_ASSERT_NO_THROW(inference_request[i].infer());
    }

    for (uint32_t i = 0; i < inferences; i++) {
        OV_ASSERT_NO_THROW(inference_request[i].start_async());
    }

    for (uint32_t i = 0; i < inferences; i++) {
        OV_ASSERT_NO_THROW(inference_request[i].wait());
    }

    for (uint32_t i = 0; i < inferences; i++) {
        float expected_result = static_cast<float>(i) + 1.f;
        auto output_tensor = inference_request[i].get_output_tensor();
        auto* output_tensor_data = reinterpret_cast<float*>(output_tensor.data());
        for (size_t j = 0; j < shape_size; ++j) {
            ASSERT_NEAR(output_tensor_data[j], expected_result, 1e-5)
                << "Inference=" << i << " Expected=" << expected_result << ", actual=" << output_tensor_data[j]
                << " for index " << j;
        }
    }
}

}  // namespace behavior
}  // namespace test
}  // namespace ov

using namespace ov::test::behavior;

namespace {

const std::vector<ov::AnyMap> configsInferRequestRunTests = {{}};

const std::vector<ov::AnyMap> configsBooleanPrecisionInferRequestRunTests = {
    {{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN),
      // platform needed only for NPU_COMPILER_TYPE_PLUGIN
      ov::intel_npu::platform(ov::intel_npu::Platform::standardize(
          ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU)))}},
    {{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)}}};

const std::vector<ov::AnyMap> configsWithDifferentNumStreamsTest = {{{ov::num_streams(0)}},
                                                                    {{ov::num_streams(2)}},
                                                                    {{ov::num_streams(8)}}};

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         InferRequestRunTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsInferRequestRunTests)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         NumStreamsTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsWithDifferentNumStreamsTest)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         BooleanPrecisionInferRequestRunTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsBooleanPrecisionInferRequestRunTests),
                                            ::testing::ValuesIn(std::vector<bool>{true, false}),  // with warmup infer
                                            ::testing::ValuesIn(std::vector<bool>{true,
                                                                                  false})),  // with reset infer request
                         ov::test::utils::appendPlatformTypeTestName<BooleanPrecisionInferRequestRunTests>);

const std::vector<ov::AnyMap> profilingConfigs{{ov::intel_npu::profiling_type(ov::intel_npu::ProfilingType::MODEL)},
                                               {ov::intel_npu::profiling_type(ov::intel_npu::ProfilingType::INFER)}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ProfilingBlob,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(profilingConfigs)),
                         InferRequestRunTests::getTestCaseName);

const std::vector<ov::AnyMap> inferProfilingOnlyConfig{
    {ov::intel_npu::profiling_type(ov::intel_npu::ProfilingType::INFER)}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ProfilingBlobInferOnly,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(inferProfilingOnlyConfig)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         RandomTensorOverZeroTensorRunTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsInferRequestRunTests)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         RunSeqTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsInferRequestRunTests)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         SetShapeInferRunTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsInferRequestRunTests)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         CpuVaTensorsTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsInferRequestRunTests)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         DynamicBoundsTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsInferRequestRunTests)),
                         InferRequestRunTests::getTestCaseName);

const std::vector<ov::AnyMap> batchingConfigs = {{ov::intel_npu::batch_mode(ov::intel_npu::BatchMode::PLUGIN)},
                                                 {ov::intel_npu::batch_mode(ov::intel_npu::BatchMode::COMPILER)},
                                                 {ov::intel_npu::batch_mode(ov::intel_npu::BatchMode::AUTO)}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         BatchingRunTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(batchingConfigs)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         BatchingRunSeqTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(batchingConfigs)),
                         InferRequestRunTests::getTestCaseName);

const std::vector<ov::AnyMap> DynamicBatchedConfigs = {{ov::intel_npu::batch_mode(ov::intel_npu::BatchMode::PLUGIN)}};

INSTANTIATE_TEST_SUITE_P(smoke_DynamicBatchingTests,
                         DynamicBatchingTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(DynamicBatchedConfigs)),
                         InferRequestRunTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         ROITensorInference,
                         ::testing::Combine(::testing::Values(tensor_roi::roi_nchw()),
                                            ::testing::Values(ov::test::utils::DEVICE_NPU)),
                         ov::test::utils::appendPlatformTypeTestName<OVInferRequestInferenceTests>);

}  // namespace
