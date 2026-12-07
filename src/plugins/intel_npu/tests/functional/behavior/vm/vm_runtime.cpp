// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <common_test_utils/test_common.hpp>
#include "common/npu_test_env_cfg.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_result.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"
#include "vm_runtime/npu_vm_runtime.hpp"

#include <openvino/openvino.hpp>
#include <openvino/opsets/opset6.hpp>
#include <openvino/util/common_util.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::string formatCheckedPaths(const std::vector<std::filesystem::path>& paths) {
    std::ostringstream oss;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (i != 0) {
            oss << "; ";
        }
        oss << paths[i].string();
    }
    return oss.str();
}

std::filesystem::path resolveExistingPathOrThrow(const std::filesystem::path& inputPath,
                                                 const std::string& resourceDescription) {
    if (inputPath.is_absolute() && std::filesystem::exists(inputPath)) {
        return inputPath;
    }

    std::vector<std::filesystem::path> candidates{inputPath};
    candidates.emplace_back(ov::test::utils::NpuTestEnvConfig::getInstance().OV_NPU_TESTS_BLOBS_PATH +
                            inputPath.string());
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate)) {
            return candidate;
        }
    }
    throw std::runtime_error("Cannot open " + resourceDescription + ": " + inputPath.string() +
                             ". Checked paths: " + formatCheckedPaths(candidates));
}

std::shared_ptr<ov::Model> createMaxPoolModel() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                         ov::PartialShape{1, 16, 720, ov::Dimension(10, 1280)});
    input->set_friendly_name("input1");
    auto maxpool = std::make_shared<ov::op::v1::MaxPool>(input, ov::Strides{1, 1}, ov::Shape{0, 0}, ov::Shape{0, 0},
                                                         ov::Shape{1, 1}, ov::op::RoundingType::FLOOR,
                                                         ov::op::PadType::EXPLICIT);
    maxpool->set_friendly_name("MaxPool_2");
    auto result = std::make_shared<ov::op::v0::Result>(maxpool);
    result->set_friendly_name("output");
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "MaxPool");
}

using NPUVMRuntimeTestParams = std::tuple<std::string, std::string, ov::AnyMap>;

}  // namespace

class NPUVMRuntimeCppTest : public testing::WithParamInterface<NPUVMRuntimeTestParams>,
                            public ov::test::TestsCommon {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<NPUVMRuntimeTestParams>& info) {
        std::string targetDevice;
        std::string modelPath;
        ov::AnyMap configuration;
        std::tie(targetDevice, modelPath, configuration) = info.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '.');

        std::ostringstream result;
        result << "target_platform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        result << "model=" << modelPath << "_";
        result << "target_device=" << targetDevice;
        return result.str();
    }

protected:
    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        std::string targetDevice;
        std::string modelPath;
        ov::AnyMap configuration;
        std::tie(targetDevice, modelPath, configuration) = GetParam();

        ov::Core core;
        const auto deviceNames = core.get_property("NPU", ov::available_devices.name()).as<std::vector<std::string>>();
        if (std::none_of(deviceNames.begin(), deviceNames.end(), [&](const std::string& name) {
                return targetDevice.find(name) != std::string::npos;
            })) {
            GTEST_SKIP() << "Target device " << targetDevice << " is unavailable";
        }

        const auto extension = std::filesystem::path(modelPath).extension().string();
        if (extension == ".xml") {
            const auto path = resolveExistingPathOrThrow(modelPath, "IR model");
            auto model = core.read_model(path.string());
            auto preprocessor = ov::preprocess::PrePostProcessor(model);
            for (size_t i = 0; i < model->inputs().size(); ++i) {
                preprocessor.input(i).tensor().set_element_type(ov::element::f16);
            }
            for (size_t i = 0; i < model->outputs().size(); ++i) {
                preprocessor.output(i).tensor().set_element_type(ov::element::f16);
            }
            core.compile_model(preprocessor.build(), targetDevice, configuration).export_model(blob);
        } else if (extension == ".blob") {
            const auto path = resolveExistingPathOrThrow(modelPath, "blob file");
            std::ifstream file(path, std::ios::binary);
            if (!file) {
                GTEST_FAIL() << "Failed to read blob file: " << path;
            }
            blob << file.rdbuf();
        } else if (modelPath == "MaxPool") {
            core.compile_model(createMaxPoolModel(), targetDevice, configuration).export_model(blob);
        } else {
            GTEST_FAIL() << "Unknown VM Runtime test model: " << modelPath;
        }
    }

    ov::Tensor getBlobTensor() const {
        const auto contents = blob.str();
        ov::Tensor tensor{ov::element::u8, ov::Shape{contents.size()}};
        std::memcpy(tensor.data(), contents.data(), contents.size());
        return tensor;
    }

    void prepareMemRefs(const npu_vm_runtime_handle_t& runtime,
                        const npu_vm_runtime_properties_t& properties,
                        const std::shared_ptr<intel_npu::ZeroInitStructsHolder>& initStructs,
                        std::vector<std::shared_ptr<intel_npu::ZeroMem>>& zeroMemories,
                        std::vector<npu_vm_runtime_mem_ref_handle_t>& inputs,
                        std::vector<npu_vm_runtime_mem_ref_handle_t>& outputs) {
        constexpr size_t kPageSize = 4096;
        for (uint32_t i = 0; i < properties.numOfGraphArgs; ++i) {
            ze_graph_argument_properties_3_t argument{};
            ze_graph_argument_metadata_t metadata{};
            std::vector<int64_t> upperBound;
            ASSERT_EQ(npuVMRuntimeGetMetadata(runtime, i, argument, metadata, upperBound),
                      NPU_VM_RUNTIME_RESULT_SUCCESS);

            std::vector<int64_t> sizes(argument.dims, argument.dims + argument.dims_count);
            std::vector<int64_t> strides(sizes.size());
            int64_t stride = 1;
            for (size_t dim = sizes.size(); dim > 0; --dim) {
                strides[dim - 1] = stride;
                stride *= sizes[dim - 1];
            }

            const ov::element::Type elementType{intel_npu::zeroUtils::toOVElementType(argument.devicePrecision)};
            const size_t byteSize = std::accumulate(sizes.begin(), sizes.end(), elementType.size(),
                                                    [](size_t total, int64_t size) {
                                                        return total * static_cast<size_t>(size);
                                                    });
            auto memory = intel_npu::zero_mem::allocate_memory(
                    initStructs, byteSize, kPageSize, argument.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT);
            auto memRef = npuVMRuntimeCreateMemRef(static_cast<int64_t>(sizes.size()));
            ASSERT_NE(memRef, nullptr);
            memRef->basePtr = memory->data();
            memRef->data = memory->data();
            memRef->sizes = std::move(sizes);
            memRef->strides = std::move(strides);

            zeroMemories.push_back(std::move(memory));
            if (argument.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT) {
                inputs.push_back(std::move(memRef));
            } else if (argument.type == ZE_GRAPH_ARGUMENT_TYPE_OUTPUT) {
                outputs.push_back(std::move(memRef));
            }
        }
    }

    void execute(const npu_vm_runtime_handle_t& runtime,
                 const npu_vm_runtime_properties_t& properties,
                 const std::shared_ptr<intel_npu::ZeroInitStructsHolder>& initStructs,
                 const std::shared_ptr<intel_npu::CommandQueue>& commandQueue,
                 const npu_vm_runtime_config_desc_t* config) {
        std::vector<std::shared_ptr<intel_npu::ZeroMem>> zeroMemories;
        std::vector<npu_vm_runtime_mem_ref_handle_t> inputs;
        std::vector<npu_vm_runtime_mem_ref_handle_t> outputs;
        ASSERT_NO_FATAL_FAILURE(prepareMemRefs(runtime, properties, initStructs, zeroMemories, inputs, outputs));

        npu_vm_runtime_create_execution_context_params_t createContextParams{initStructs, commandQueue};
        npu_vm_runtime_execution_context_handle_t executionContext;
        ASSERT_EQ(npuVMRuntimeCreateExecutionContext2(runtime, createContextParams, executionContext),
                  NPU_VM_RUNTIME_RESULT_SUCCESS);
        ASSERT_NE(executionContext, nullptr);

        npu_vm_runtime_execute_params2_t executeParams;
        executeParams.commandQueue = commandQueue;
        executeParams.pConfig = config;
        executeParams.inputs = std::move(inputs);
        executeParams.outputs = std::move(outputs);
        executeParams.executionContext = std::move(executionContext);
        ASSERT_EQ(npuVMRuntimeExecute2(runtime, executeParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
        EXPECT_EQ(npuVMRuntimeHostSync(runtime, executeParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    }

    std::stringstream blob;
};

TEST_P(NPUVMRuntimeCppTest, GetAPIVersion) {
    npu_vm_runtime_version_t version{};
    EXPECT_EQ(npuVMRuntimeGetAPIVersion(version), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(version, NPU_VM_RUNTIME_VERSION_CURRENT);
}

TEST_P(NPUVMRuntimeCppTest, GetMetadataForBytecodeBlob) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore) = GetParam();
    if (modelPath != "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to bytecode.blob";
    }

    auto blobTensor = getBlobTensor();
    npu_vm_runtime_handle_t runtime;
    npu_vm_runtime_properties_t properties;
    ASSERT_EQ(npuVMRuntimeCreate2(blobTensor, nullptr, runtime, properties), NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_EQ(properties.numOfGraphArgs, 2u);

    const std::array expectedNames{"Another example", "arithmetic"};
    const std::array expectedTypes{ZE_GRAPH_ARGUMENT_TYPE_INPUT, ZE_GRAPH_ARGUMENT_TYPE_OUTPUT};
    const std::array<uint32_t, 3> expectedDims{42, 100, 50};
    for (uint32_t i = 0; i < properties.numOfGraphArgs; ++i) {
        ze_graph_argument_properties_3_t argument{};
        ze_graph_argument_metadata_t metadata{};
        std::vector<int64_t> upperBound;
        ASSERT_EQ(npuVMRuntimeGetMetadata(runtime, i, argument, metadata, upperBound),
                  NPU_VM_RUNTIME_RESULT_SUCCESS);
        EXPECT_STREQ(argument.name, expectedNames[i]);
        EXPECT_EQ(argument.type, expectedTypes[i]);
        EXPECT_EQ(argument.networkPrecision, ZE_GRAPH_ARGUMENT_PRECISION_FP32);
        EXPECT_EQ(argument.devicePrecision, ZE_GRAPH_ARGUMENT_PRECISION_FP32);
        EXPECT_EQ(argument.dims_count, expectedDims.size());
        for (uint32_t dim = 0; dim < expectedDims.size(); ++dim) {
            EXPECT_EQ(argument.dims[dim], expectedDims[dim]);
        }
        EXPECT_EQ(metadata.type, expectedTypes[i]);
        EXPECT_STREQ(metadata.friendly_name, expectedNames[i]);
    }
}

TEST_P(NPUVMRuntimeCppTest, ExecuteCompiledModelWithSharedQueue) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore) = GetParam();
    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies to compiled OpenVINO models";
    }

    auto blobTensor = getBlobTensor();
    npu_vm_runtime_handle_t runtime;
    npu_vm_runtime_properties_t properties;
    ASSERT_EQ(npuVMRuntimeCreate2(blobTensor, nullptr, runtime, properties), NPU_VM_RUNTIME_RESULT_SUCCESS);

    auto initStructs = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    const intel_npu::CommandQueueDesc queueDesc{ZE_COMMAND_QUEUE_PRIORITY_NORMAL, std::nullopt, 0, nullptr, true};
    auto commandQueue = std::make_shared<intel_npu::CommandQueue>(initStructs, queueDesc);
    ASSERT_NO_FATAL_FAILURE(execute(runtime, properties, initStructs, commandQueue, nullptr));
}

TEST_P(NPUVMRuntimeCppTest, ExecuteCompiledModelWithQueueConfiguration) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore) = GetParam();
    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies to compiled OpenVINO models";
    }

    auto blobTensor = getBlobTensor();
    npu_vm_runtime_handle_t runtime;
    npu_vm_runtime_properties_t properties;
    ASSERT_EQ(npuVMRuntimeCreate2(blobTensor, nullptr, runtime, properties), NPU_VM_RUNTIME_RESULT_SUCCESS);

    auto initStructs = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    npu_vm_runtime_config_desc_t config{};
    config.type = NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY;
    config.value = ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW;
    ASSERT_NO_FATAL_FAILURE(execute(runtime, properties, initStructs, nullptr, &config));
}

const std::vector<std::string> devices = {"NPU.4000", "NPU.5010", "NPU.6010"};
const std::vector<std::string> interpreterModels = {"bytecode.blob", "MaxPool"};
const std::vector<ov::AnyMap> configsHostCompile = {
        {{"NPU_COMPILER_TYPE", "PLUGIN"}, {"NPU_COMPILATION_MODE", "HostCompile_Interpreter"}}};
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest_interpreter_runtime,
                         NPUVMRuntimeCppTest,
                         ::testing::Combine(::testing::ValuesIn(devices),
                                            ::testing::ValuesIn(interpreterModels),
                                            ::testing::ValuesIn(configsHostCompile)),
                         NPUVMRuntimeCppTest::getTestCaseName);
