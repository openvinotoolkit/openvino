// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <common_test_utils/test_common.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <openvino/openvino.hpp>
#include <openvino/opsets/opset6.hpp>
#include <openvino/util/common_util.hpp>
#include <sstream>
#include <tuple>

#include "common/npu_test_env_cfg.hpp"
#include "intel_npu/utils/vm/npu_vm_runtime_api.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"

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

std::vector<std::filesystem::path> getBlobSearchPaths(const std::filesystem::path& blobPath) {
    if (blobPath.is_absolute()) {
        return {blobPath};
    }

    std::vector<std::filesystem::path> candidates;
    candidates.push_back(blobPath);
    candidates.push_back(ov::test::utils::NpuTestEnvConfig::getInstance().OV_NPU_TESTS_BLOBS_PATH + blobPath.string());
    return candidates;
}

std::filesystem::path resolveExistingPathOrThrow(const std::filesystem::path& inputPath,
                                                 const std::string& resourceDescription) {
    const auto candidatePaths = getBlobSearchPaths(inputPath);

    for (const auto& candidate : candidatePaths) {
        if (std::filesystem::exists(candidate)) {
            return candidate;
        }
    }

    throw std::runtime_error("Cannot open " + resourceDescription + ": " + inputPath.string() +
                             ". Checked paths: " + formatCheckedPaths(candidatePaths));
}

std::shared_ptr<ov::Model> createMaxPoolModel() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                         ov::PartialShape{1, 16, 720, ov::Dimension(10, 1280)});
    input->set_friendly_name("input1");

    auto maxpool = std::make_shared<ov::op::v1::MaxPool>(input,
                                                         ov::Strides{1, 1},
                                                         ov::Shape{0, 0},
                                                         ov::Shape{0, 0},
                                                         ov::Shape{1, 1},
                                                         ov::op::RoundingType::FLOOR,
                                                         ov::op::PadType::EXPLICIT);
    maxpool->set_friendly_name("MaxPool_2");

    auto result = std::make_shared<ov::op::v0::Result>(maxpool);
    result->set_friendly_name("output");

    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "MaxPool");
}

}  // namespace

using NPUVMRuntimeCAPITestParams = std::tuple<std::string,  // Device name
                                              std::string,  // Model path or name
                                              ov::AnyMap    // Config
                                              >;

class NPUVMRuntimeCAPITest : public testing::WithParamInterface<NPUVMRuntimeCAPITestParams>,
                             public ov::test::TestsCommon {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<NPUVMRuntimeCAPITestParams>& obj) {
        std::string targetDevice;
        std::string modelPath;
        ov::AnyMap configuration;

        std::tie(targetDevice, modelPath, configuration) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '.');

        std::ostringstream result;
        result << "target_platform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        result << "model=" << modelPath << "_";
        result << "target_device=" << targetDevice << "_";

        if (!configuration.empty()) {
            using namespace ov::test::utils;
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }

        return result.str();
    }

protected:
    void SetUp() override {
        // Skip test according to plugin specific disabled_test_patterns() (if any)
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        try {
            std::string targetDevice;
            std::string modelPath;
            ov::AnyMap configuration;

            std::tie(targetDevice, modelPath, configuration) = this->GetParam();

            ov::Core core;

            const auto ext = std::filesystem::path(modelPath).extension().string();
            if (ext == ".xml") {
                compileBlobFromOvIR(core, modelPath, targetDevice, configuration);
            } else if (ext == ".blob") {
                loadBlobFromFile(modelPath);
            } else {
                compileBlobFromCustomModel(core, modelPath, targetDevice, configuration);
            }

            if (blob.str().empty()) {
                std::cerr << "[SetUp] Cannot export blob" << std::endl;
                GTEST_FAIL() << "Cannot export blob";
            }
        } catch (const std::runtime_error& error) {
            std::cerr << "[SetUp] std::runtime_error: " << error.what() << std::endl;
            GTEST_FAIL() << error.what();
        }
    }

    void compileBlobFromOvIR(ov::Core& core,
                             const std::string& modelPath,
                             const std::string& targetDevice,
                             const ov::AnyMap& config) {
        const auto resolvedPath = resolveExistingPathOrThrow(std::filesystem::path(modelPath), "IR model");
        auto model = core.read_model(resolvedPath.string());
        auto preprocessor = ov::preprocess::PrePostProcessor(model);
        for (size_t i = 0; i < model->inputs().size(); i++) {
            preprocessor.input(i).tensor().set_element_type(ov::element::f16);
        }
        for (size_t i = 0; i < model->outputs().size(); i++) {
            preprocessor.output(i).tensor().set_element_type(ov::element::f16);
        }
        auto compiledModel = core.compile_model(preprocessor.build(), targetDevice, config);
        compiledModel.export_model(blob);
    }

    // Reads a pre-compiled blob file directly into the blob stream, bypassing compilation.
    void loadBlobFromFile(const std::string& blobPath) {
        const auto resolvedPath = resolveExistingPathOrThrow(std::filesystem::path(blobPath), "blob file");

        std::ifstream file(resolvedPath, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Failed to read blob file: " + resolvedPath.string());
        }
        blob << file.rdbuf();
    }

    // Builds a named model via the OpenVINO C++ API, compiles, and exports to blob.
    void compileBlobFromCustomModel(ov::Core& core,
                                    const std::string& modelName,
                                    const std::string& targetDevice,
                                    const ov::AnyMap& config) {
        static const std::unordered_map<std::string, std::function<std::shared_ptr<ov::Model>()>> kBuilders = {
            {"MaxPool", createMaxPoolModel},
        };
        auto it = kBuilders.find(modelName);
        if (it == kBuilders.end()) {
            throw std::runtime_error("Unknown custom model name: " + modelName);
        }
        auto compiledModel = core.compile_model(it->second(), targetDevice, config);
        compiledModel.export_model(blob);
    }

    struct PreparedZeroMemRefs {
        std::vector<std::shared_ptr<intel_npu::ZeroMem>> buffers;
        std::vector<intel_npu::vm::MemRef> memRefs;
    };

    static ov::Shape toStaticShape(const ov::PartialShape& partialShape) {
        ov::Shape shape;
        if (!partialShape.rank().is_static()) {
            return shape;
        }
        shape.reserve(static_cast<size_t>(partialShape.rank().get_length()));
        for (const auto& dim : partialShape) {
            if (!dim.is_dynamic() && dim.get_length() >= 0) {
                shape.push_back(static_cast<size_t>(dim.get_length()));
            } else {
                shape.push_back(0);
            }
        }
        return shape;
    }

    // Allocates ZeroMem-backed memrefs for all graph arguments.
    static void prepareZeroMemRefs(const intel_npu::vm::IRuntime& runtime,
                                   const std::shared_ptr<intel_npu::ZeroInitStructsHolder>& initStruct,
                                   PreparedZeroMemRefs& inputs,
                                   PreparedZeroMemRefs& outputs) {
        constexpr std::size_t kPageSize = 4096;
        ASSERT_TRUE(runtime.metadata().has_value());
        const auto& metadata = runtime.metadata().value();

        auto allocateForDescriptors =
            [&](const std::vector<intel_npu::vm::IODescriptor>& descriptors, bool isInput, PreparedZeroMemRefs& out) {
                out.buffers.reserve(descriptors.size());
                out.memRefs.reserve(descriptors.size());
                for (const auto& desc : descriptors) {
                    const ov::Shape shapeFromCompiler = toStaticShape(desc.shapeFromCompiler);
                    const size_t totalSize = std::accumulate(shapeFromCompiler.begin(),
                                                             shapeFromCompiler.end(),
                                                             desc.precision.size(),
                                                             [](size_t a, size_t b) {
                                                                 return a * b;
                                                             });

                    auto memPtr = intel_npu::zero_mem::allocate_memory(initStruct, totalSize, kPageSize, isInput);
                    intel_npu::vm::MemRef memRef;
                    memRef.setArg(memPtr->data());
                    memRef.setOffset(0);
                    memRef.setSize(shapeFromCompiler);
                    memRef.updateStride();

                    out.buffers.push_back(std::move(memPtr));
                    out.memRefs.push_back(std::move(memRef));
                }
            };

        allocateForDescriptors(metadata.inputs, /*isInput=*/true, inputs);
        allocateForDescriptors(metadata.outputs, /*isInput=*/false, outputs);
    }

    // Initialises a command queue and Level Zero extension DDI tables.
    void setupZEInfrastructure(const std::shared_ptr<intel_npu::ZeroInitStructsHolder>& initStruct,
                               std::shared_ptr<intel_npu::CommandQueue>& commandQueue,
                               ze_graph_dditable_ext_t*& graphDdiTableExt,
                               ze_command_queue_npu_dditable_ext_t*& commandQueueDdiTableExt) {
        const intel_npu::CommandQueueDesc commandQueueDesc{
            ZE_COMMAND_QUEUE_PRIORITY_NORMAL,  // priority
            std::nullopt,                      // workload
            std::nullopt,                      // qos
            0,                                 // options
            nullptr,                           // owner_tag
            true,                              // shared_common_queue
        };

        commandQueue = std::make_shared<intel_npu::CommandQueue>(initStruct, commandQueueDesc);

        graphDdiTableExt = initStruct->getGraphDdiTable().getImpl();
        ASSERT_NE(graphDdiTableExt, nullptr) << "Driver Graph extension DDI table is unavailable";

        commandQueueDdiTableExt = initStruct->getCommandQueueDdiTable().getImpl();
    }

    // Creates a runtime instance from the compiled blob. Uses ASSERT to abort on failure so callers
    // receive a valid, non-null runtime. Keeps blobData alive for the lifetime of the test fixture.
    void createRuntime(std::shared_ptr<intel_npu::vm::IRuntime>& runtime,
                       const intel_npu::vm::RuntimeConfig& config = {}) {
        blobData = blob.str();
        const intel_npu::vm::Span<const uint8_t> blobSpan(reinterpret_cast<const uint8_t*>(blobData.data()),
                                                          blobData.size());
        ASSERT_NO_THROW(runtime = intel_npu::NPUVMRuntimeApi::createRuntime(blobSpan, config));
        ASSERT_NE(runtime, nullptr);
    }

    std::stringstream blob;
    std::string blobData;
};

TEST_P(NPUVMRuntimeCAPITest, GetMetadata_ReturnsValidArgProperties) {
    std::shared_ptr<intel_npu::vm::IRuntime> runtime;
    ASSERT_NO_FATAL_FAILURE(createRuntime(runtime));

    ASSERT_GT(runtime->numGraphArgs(), 0u);
    ASSERT_TRUE(runtime->metadata().has_value());
    const auto& metadata = runtime->metadata().value();
    EXPECT_EQ(runtime->numGraphArgs(), static_cast<uint32_t>(metadata.inputs.size() + metadata.outputs.size()));

    auto validateDescriptors = [](const std::vector<intel_npu::vm::IODescriptor>& descriptors) {
        for (const auto& desc : descriptors) {
            // Precision must be resolved — dynamic indicates an unhandled element type
            EXPECT_NE(desc.precision, ov::element::dynamic);

            // Name must be non-empty
            EXPECT_FALSE(desc.nameFromCompiler.empty());

            // Rank must be static and positive
            ASSERT_TRUE(desc.shapeFromCompiler.rank().is_static());
            EXPECT_GT(desc.shapeFromCompiler.rank().get_length(), 0);
        }
    };

    validateDescriptors(metadata.inputs);
    validateDescriptors(metadata.outputs);

    // Empty blob must throw
    EXPECT_THROW(intel_npu::NPUVMRuntimeApi::createRuntime(intel_npu::vm::Span<const uint8_t>{}), ov::Exception);

    // Invalid queue priority must throw
    {
        intel_npu::vm::RuntimeConfig invalidConfig{};
        invalidConfig.queuePriority = static_cast<ze_command_queue_priority_t>(99);
        const intel_npu::vm::Span<const uint8_t> blobSpan(reinterpret_cast<const uint8_t*>(blobData.data()),
                                                          blobData.size());
        EXPECT_THROW(intel_npu::NPUVMRuntimeApi::createRuntime(blobSpan, invalidConfig), ov::Exception);
    }

    // Null context/device when creating an execution context must throw
    {
        intel_npu::vm::ExecutionContextConfig invalidCtxConfig{};
        EXPECT_THROW(runtime->createExecutionContext(invalidCtxConfig), ov::Exception);
    }
}

// E#227224: PredictOutputShape is temporarily disabled.
TEST_P(NPUVMRuntimeCAPITest, DISABLED_PredictShape2) {
    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    ze_graph_dditable_ext_t* graphDdiTableExt = nullptr;
    ze_command_queue_npu_dditable_ext_t* commandQueueDdiTableExt = nullptr;
    ASSERT_NO_FATAL_FAILURE(setupZEInfrastructure(initStruct, commandQueue, graphDdiTableExt, commandQueueDdiTableExt));

    std::shared_ptr<intel_npu::vm::IRuntime> runtime;
    ASSERT_NO_FATAL_FAILURE(createRuntime(runtime));

    intel_npu::vm::ExecutionContextConfig ctxConfig{};
    ctxConfig.context = initStruct->getContext();
    ctxConfig.device = initStruct->getDevice();
    ctxConfig.commandQueue = nullptr;
    ctxConfig.graphDdiTableExt = graphDdiTableExt;
    ctxConfig.commandQueueDdiTableExt = commandQueueDdiTableExt;

    std::shared_ptr<intel_npu::vm::IExecutionContext> executionContext;
    ASSERT_NO_THROW(executionContext = runtime->createExecutionContext(ctxConfig));
    ASSERT_NE(executionContext, nullptr);

    struct LocalMemRef {
        const void* basePtr;
        const void* data;
        int64_t offset;
        std::vector<int64_t> sizes;
        std::vector<int64_t> strides;
        int64_t dimsCount;
        std::vector<int64_t> dynamicRanks;
    };

    ASSERT_TRUE(runtime->metadata().has_value());
    const auto& metadata = runtime->metadata().value();

    auto buildLocalMemRefs = [](const std::vector<intel_npu::vm::IODescriptor>& descriptors) {
        std::vector<LocalMemRef> result;
        result.reserve(descriptors.size());
        for (const auto& desc : descriptors) {
            const ov::Shape upperBounds = toStaticShape(desc.shapeFromCompiler);
            LocalMemRef localMemRef;
            localMemRef.basePtr = nullptr;
            localMemRef.data = nullptr;
            localMemRef.offset = 0;
            localMemRef.dimsCount = static_cast<int64_t>(upperBounds.size());
            // Upper bound shape — actual size may be smaller
            for (const size_t dim : upperBounds) {
                localMemRef.sizes.push_back(static_cast<int64_t>(dim));
            }
            const auto& irShape =
                desc.shapeFromIRModel.has_value() ? desc.shapeFromIRModel.value() : desc.shapeFromCompiler;
            if (irShape.rank().is_static()) {
                for (int64_t d = 0; d < irShape.rank().get_length(); d++) {
                    if (irShape[static_cast<size_t>(d)].is_dynamic()) {
                        localMemRef.dynamicRanks.push_back(d);
                    }
                }
            }
            // Compute row-major (NCHW) strides
            localMemRef.strides.reserve(localMemRef.sizes.size());
            int64_t stride = 1;
            for (auto it = localMemRef.sizes.rbegin(); it != localMemRef.sizes.rend(); ++it) {
                localMemRef.strides.push_back(stride);
                stride *= *it;
            }
            std::reverse(localMemRef.strides.begin(), localMemRef.strides.end());
            result.push_back(std::move(localMemRef));
        }
        return result;
    };

    const std::vector<LocalMemRef> inputs = buildLocalMemRefs(metadata.inputs);
    const std::vector<LocalMemRef> outputs = buildLocalMemRefs(metadata.outputs);

    std::vector<intel_npu::vm::MemRef> inputMemRefs;
    std::vector<intel_npu::vm::MemRef> outputMemRefs;
    inputMemRefs.reserve(inputs.size());
    outputMemRefs.reserve(outputs.size());
    for (const auto& input : inputs) {
        inputMemRefs.emplace_back(input.basePtr, input.data, input.offset, input.sizes, input.strides, input.dimsCount);
    }
    for (const auto& output : outputs) {
        outputMemRefs
            .emplace_back(output.basePtr, output.data, output.offset, output.sizes, output.strides, output.dimsCount);
    }

    EXPECT_NO_THROW(executionContext->predictOutputShape(
        intel_npu::vm::Span<intel_npu::vm::MemRef>(inputMemRefs.data(), inputMemRefs.size()),
        intel_npu::vm::Span<intel_npu::vm::MemRef>(outputMemRefs.data(), outputMemRefs.size())));
    // Verify the output shape
    for (size_t i = 0; i < outputs.size(); i++) {
        const auto& predicted = outputMemRefs[i];
        EXPECT_EQ(outputs[i].dimsCount, predicted.dimsCount);

        for (int64_t d = 0; d < outputs[i].dimsCount; d++) {
            EXPECT_TRUE(outputs[i].sizes[d] >= predicted.sizes[d]);
            EXPECT_TRUE(outputs[i].strides[d] >= predicted.strides[d]);
        }
    }
}

// Verifies that the metadata extracted from bytecode.blob matches the exact values defined in
// tests/lit/NPU/dialect/bytecode/serialization.mlir:
//   - 1 input ("Another example") and 1 output ("arithmetic")
//   - Shape [42, 100, 50], precision FP32
//
// The blob was generated with:
//   ./vpux-translate --split-input-file --platform=NPU5010 --export-bytecode
//       <compiler_repo>/tests/lit/NPU/dialect/bytecode/serialization.mlir -o bytecode.blob
TEST_P(NPUVMRuntimeCAPITest, GetMetadata_ExactValuesForBytecodeBlob_v2) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore) = this->GetParam();
    if (modelPath != "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to bytecode.blob";
    }

    std::shared_ptr<intel_npu::vm::IRuntime> runtime;
    ASSERT_NO_FATAL_FAILURE(createRuntime(runtime));

    // serialization.mlir metadata section defines 1 input + 1 output = 2 graph args
    ASSERT_EQ(runtime->numGraphArgs(), 2u);
    ASSERT_TRUE(runtime->metadata().has_value());
    const auto& metadata = runtime->metadata().value();
    ASSERT_EQ(metadata.inputs.size(), 1u);
    ASSERT_EQ(metadata.outputs.size(), 1u);

    const ov::PartialShape expectedShape{42, 100, 50};

    const auto& inputDesc = metadata.inputs[0];
    EXPECT_EQ(inputDesc.nameFromCompiler, "Another example");
    EXPECT_EQ(inputDesc.precision, ov::element::f32);
    EXPECT_EQ(inputDesc.shapeFromCompiler, expectedShape);
    EXPECT_EQ(inputDesc.nodeFriendlyName.empty() ? inputDesc.nameFromCompiler : inputDesc.nodeFriendlyName,
              "Another example");

    const auto& outputDesc = metadata.outputs[0];
    EXPECT_EQ(outputDesc.nameFromCompiler, "arithmetic");
    EXPECT_EQ(outputDesc.precision, ov::element::f32);
    EXPECT_EQ(outputDesc.shapeFromCompiler, expectedShape);
    EXPECT_EQ(outputDesc.nodeFriendlyName.empty() ? outputDesc.nameFromCompiler : outputDesc.nodeFriendlyName,
              "arithmetic");
}

TEST_P(NPUVMRuntimeCAPITest, ExecuteCompiledModel_v2) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore) = this->GetParam();

    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to compiled models";
    }

    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    ze_graph_dditable_ext_t* graphDdiTableExt = nullptr;
    ze_command_queue_npu_dditable_ext_t* commandQueueDdiTableExt = nullptr;
    ASSERT_NO_FATAL_FAILURE(setupZEInfrastructure(initStruct, commandQueue, graphDdiTableExt, commandQueueDdiTableExt));

    std::shared_ptr<intel_npu::vm::IRuntime> runtime;
    ASSERT_NO_FATAL_FAILURE(createRuntime(runtime));

    PreparedZeroMemRefs inputs;
    PreparedZeroMemRefs outputs;
    ASSERT_NO_FATAL_FAILURE(prepareZeroMemRefs(*runtime, initStruct, inputs, outputs));

    intel_npu::vm::ExecutionContextConfig ctxConfig{};
    ctxConfig.context = initStruct->getContext();
    ctxConfig.device = initStruct->getDevice();
    ctxConfig.commandQueue = nullptr;
    ctxConfig.graphDdiTableExt = graphDdiTableExt;
    ctxConfig.commandQueueDdiTableExt = commandQueueDdiTableExt;

    std::shared_ptr<intel_npu::vm::IExecutionContext> executionContext;
    ASSERT_NO_THROW(executionContext = runtime->createExecutionContext(ctxConfig));
    ASSERT_NE(executionContext, nullptr);

    const intel_npu::vm::Span<intel_npu::vm::MemRef> inputSpan(inputs.memRefs.data(), inputs.memRefs.size());
    const intel_npu::vm::Span<intel_npu::vm::MemRef> outputSpan(outputs.memRefs.data(), outputs.memRefs.size());
    EXPECT_NO_THROW(executionContext->execute(inputSpan, outputSpan));
    EXPECT_NO_THROW(executionContext->hostSync());
    // TODO: dump output to check accuracy once more models are supported
}

TEST_P(NPUVMRuntimeCAPITest, ExecuteCompiledModelWithSharedCmdQueue_v2) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore) = this->GetParam();

    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to compiled models";
    }

    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    ze_graph_dditable_ext_t* graphDdiTableExt = nullptr;
    ze_command_queue_npu_dditable_ext_t* commandQueueDdiTableExt = nullptr;
    ASSERT_NO_FATAL_FAILURE(setupZEInfrastructure(initStruct, commandQueue, graphDdiTableExt, commandQueueDdiTableExt));

    std::shared_ptr<intel_npu::vm::IRuntime> runtime;
    ASSERT_NO_FATAL_FAILURE(createRuntime(runtime));

    PreparedZeroMemRefs inputs;
    PreparedZeroMemRefs outputs;
    ASSERT_NO_FATAL_FAILURE(prepareZeroMemRefs(*runtime, initStruct, inputs, outputs));

    intel_npu::vm::ExecutionContextConfig ctxConfig{};
    ctxConfig.context = initStruct->getContext();
    ctxConfig.device = initStruct->getDevice();
    ctxConfig.commandQueue = commandQueue->handle();
    ctxConfig.graphDdiTableExt = graphDdiTableExt;
    ctxConfig.commandQueueDdiTableExt = commandQueueDdiTableExt;

    std::shared_ptr<intel_npu::vm::IExecutionContext> executionContext;
    ASSERT_NO_THROW(executionContext = runtime->createExecutionContext(ctxConfig));
    ASSERT_NE(executionContext, nullptr);

    const intel_npu::vm::Span<intel_npu::vm::MemRef> inputSpan(inputs.memRefs.data(), inputs.memRefs.size());
    const intel_npu::vm::Span<intel_npu::vm::MemRef> outputSpan(outputs.memRefs.data(), outputs.memRefs.size());
    EXPECT_NO_THROW(executionContext->execute(inputSpan, outputSpan, commandQueue->handle()));
    EXPECT_NO_THROW(executionContext->hostSync());
    // TODO: dump output to check accuracy once more models are supported
}

TEST_P(NPUVMRuntimeCAPITest, ExecuteCompiledModelWithCmdQueueConfig_v2) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore) = this->GetParam();

    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to compiled models";
    }

    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    ze_graph_dditable_ext_t* graphDdiTableExt = nullptr;
    ze_command_queue_npu_dditable_ext_t* commandQueueDdiTableExt = nullptr;
    ASSERT_NO_FATAL_FAILURE(setupZEInfrastructure(initStruct, commandQueue, graphDdiTableExt, commandQueueDdiTableExt));

    std::shared_ptr<intel_npu::vm::IRuntime> runtime;
    ASSERT_NO_FATAL_FAILURE(createRuntime(runtime));

    PreparedZeroMemRefs inputs;
    PreparedZeroMemRefs outputs;
    ASSERT_NO_FATAL_FAILURE(prepareZeroMemRefs(*runtime, initStruct, inputs, outputs));

    intel_npu::vm::ExecutionContextConfig ctxConfig{};
    ctxConfig.context = initStruct->getContext();
    ctxConfig.device = initStruct->getDevice();
    ctxConfig.commandQueue = nullptr;
    ctxConfig.graphDdiTableExt = graphDdiTableExt;
    ctxConfig.commandQueueDdiTableExt = commandQueueDdiTableExt;

    std::shared_ptr<intel_npu::vm::IExecutionContext> executionContext;
    ASSERT_NO_THROW(executionContext = runtime->createExecutionContext(ctxConfig));
    ASSERT_NE(executionContext, nullptr);

    const intel_npu::vm::Span<intel_npu::vm::MemRef> inputSpan(inputs.memRefs.data(), inputs.memRefs.size());
    const intel_npu::vm::Span<intel_npu::vm::MemRef> outputSpan(outputs.memRefs.data(), outputs.memRefs.size());

    const bool workloadTypeSupported =
        initStruct->getCommandQueueDdiTable().version() >= ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_0 &&
        commandQueueDdiTableExt != nullptr && commandQueueDdiTableExt->pfnSetWorkloadType != nullptr &&
        commandQueueDdiTableExt->pfnSetWorkloadType(commandQueue->handle(), ZE_WORKLOAD_TYPE_BACKGROUND) ==
            ZE_RESULT_SUCCESS;

    intel_npu::vm::QueueConfigUpdate queueConfig1{};
    queueConfig1.queuePriority = ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW;
    if (workloadTypeSupported) {
        queueConfig1.workloadType = ZE_WORKLOAD_TYPE_BACKGROUND;
    }
    EXPECT_NO_THROW(executionContext->execute(inputSpan, outputSpan, /*commandQueue=*/nullptr, queueConfig1));
    EXPECT_NO_THROW(executionContext->hostSync());

    intel_npu::vm::QueueConfigUpdate queueConfig2{};
    queueConfig2.queuePriority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    if (workloadTypeSupported) {
        queueConfig2.workloadType = ZE_WORKLOAD_TYPE_DEFAULT;
    }
    EXPECT_NO_THROW(executionContext->execute(inputSpan, outputSpan, /*commandQueue=*/nullptr, queueConfig2));
    EXPECT_NO_THROW(executionContext->hostSync());
    // TODO: dump output to check accuracy once more models are supported
}

const std::vector<std::string> interpreterModels = {
    // E#214461: Temporarily disabled because IR is unavailable in CI environment.
    // "CustomNet_canonical_strides_1x1_no_fork.xml",
    "bytecode.blob",
    "MaxPool"};

const std::vector<ov::AnyMap> configsHostCompile = {
    {{"NPU_COMPILER_TYPE", "PLUGIN"}, {"NPU_COMPILATION_MODE", "HostCompile_Interpreter"}}};
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest_interpreter_runtime,
                         NPUVMRuntimeCAPITest,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(interpreterModels),
                                            ::testing::ValuesIn(configsHostCompile)),
                         NPUVMRuntimeCAPITest::getTestCaseName);
