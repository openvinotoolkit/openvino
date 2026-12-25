// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <array>
#include <common_test_utils/test_common.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>
#include <sstream>
#include <tuple>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "intel_npu/utils/zero/zero_result.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"
#include "npu_bytecode_utils/network_description.hpp"
#include "openvino/openvino.hpp"
#include "openvino/opsets/opset6.hpp"
#include "openvino/util/common_util.hpp"
#include "openvino/util/shared_object.hpp"
#include "vm_runtime/npu_vm_runtime.hpp"

struct npu_vm_runtime_fntbl {
    using npu_vm_runtime_get_api_version_t = npu_vm_runtime_result_t(npu_vm_runtime_version_t* pVersion);
    using npu_vm_runtime_create_t = npu_vm_runtime_result_t(const npu_vm_runtime_blob_desc_t* desc,
                                                            npu_vm_runtime_handle_t* phRuntime,
                                                            npu_vm_runtime_properties_t* pProperties);
    using npu_vm_runtime_destroy_t = npu_vm_runtime_result_t(npu_vm_runtime_handle_t hRuntime);
    using npu_vm_runtime_get_metadata_t =
    npu_vm_runtime_result_t(npu_vm_runtime_handle_t hRuntime, intel_npu::vm::NetworkMetadata& metadata);
    using npu_vm_runtime_destroy_execution_context_t =
        npu_vm_runtime_result_t(npu_vm_runtime_execution_context_handle_t phExecutionHandle);
    using npu_vm_runtime_create_mem_ref_t = npu_vm_runtime_result_t(int64_t dimsCount,
                                                                    npu_vm_runtime_mem_ref_handle_t* phMemRef);

    using npu_vm_runtime_destroy_mem_ref_t = npu_vm_runtime_result_t(npu_vm_runtime_mem_ref_handle_t hMemRef);

    using npu_vm_runtime_set_mem_ref_t = npu_vm_runtime_result_t(npu_vm_runtime_mem_ref_handle_t hMemRef,
                                                                 const void* basePtr,
                                                                 const void* data,
                                                                 int64_t offset,
                                                                 int64_t* pSizes,
                                                                 int64_t* pStrides,
                                                                 int64_t dimsCount);

    using npu_vm_runtime_parse_mem_ref_t = npu_vm_runtime_result_t(npu_vm_runtime_mem_ref_handle_t hMemRef,
                                                                   const void** pBasePtr,
                                                                   const void** pData,
                                                                   int64_t* pOffset,
                                                                   int64_t* pSizes,
                                                                   int64_t* pStrides,
                                                                   int64_t* pDimsCount);

    using npu_vm_runtime_predict_output_shape2_t =
        npu_vm_runtime_result_t(npu_vm_runtime_handle_t hRuntime,
                                npu_vm_runtime_predict_output_shape_params_t2* pParams);

    using npu_vm_runtime_create2_t = npu_vm_runtime_result_t(const npu_vm_runtime_blob_desc_t* desc,
                                                             const npu_vm_runtime_config_desc_t* pConfig,
                                                             npu_vm_runtime_handle_t* phRuntime,
                                                             npu_vm_runtime_properties_t* pProperties);
    using npu_vm_runtime_create_execution_context2_t =
        npu_vm_runtime_result_t(npu_vm_runtime_handle_t hRuntime,
                                npu_vm_runtime_create_execution_context_params_t* pParams,
                                npu_vm_runtime_execution_context_handle_t* phExecutionHandle);
    using npu_vm_runtime_execute2_t = npu_vm_runtime_result_t(npu_vm_runtime_handle_t hRuntime,
                                                              npu_vm_runtime_execute_params2_t* pParams);
    using npu_vm_runtime_host_sync_t = npu_vm_runtime_result_t(npu_vm_runtime_handle_t hRuntime,
                                                               npu_vm_runtime_execute_params2_t* pParams);

    std::function<npu_vm_runtime_get_api_version_t> npuVMRuntimeGetAPIVersion = nullptr;
    std::function<npu_vm_runtime_create_t> npuVMRuntimeCreate = nullptr;
    std::function<npu_vm_runtime_destroy_t> npuVMRuntimeDestroy = nullptr;
    std::function<npu_vm_runtime_get_metadata_t> npuVMRuntimeGetMetadata = nullptr;
    std::function<npu_vm_runtime_destroy_execution_context_t> npuVMRuntimeDestroyExecutionContext = nullptr;
    std::function<npu_vm_runtime_create_mem_ref_t> npuVMRuntimeCreateMemRef = nullptr;
    std::function<npu_vm_runtime_destroy_mem_ref_t> npuVMRuntimeDestroyMemRef = nullptr;
    std::function<npu_vm_runtime_set_mem_ref_t> npuVMRuntimeSetMemRef = nullptr;
    std::function<npu_vm_runtime_parse_mem_ref_t> npuVMRuntimeParseMemRef = nullptr;
    std::function<npu_vm_runtime_predict_output_shape2_t> npuVMRuntimePredictOutputShape2 = nullptr;
    std::function<npu_vm_runtime_create2_t> npuVMRuntimeCreate2 = nullptr;
    std::function<npu_vm_runtime_create_execution_context2_t> npuVMRuntimeCreateExecutionContext2 = nullptr;
    std::function<npu_vm_runtime_execute2_t> npuVMRuntimeExecute2 = nullptr;
    std::function<npu_vm_runtime_host_sync_t> npuVMRuntimeHostSync = nullptr;

    void init(std::shared_ptr<void> lib, const std::string&) {
        npuVMRuntimeGetAPIVersion =
            reinterpret_cast<npu_vm_runtime_get_api_version_t*>(ov::util::get_symbol(lib, "npuVMRuntimeGetAPIVersion"));
        npuVMRuntimeCreate =
            reinterpret_cast<npu_vm_runtime_create_t*>(ov::util::get_symbol(lib, "npuVMRuntimeCreate"));
        npuVMRuntimeDestroy =
            reinterpret_cast<npu_vm_runtime_destroy_t*>(ov::util::get_symbol(lib, "npuVMRuntimeDestroy"));
        npuVMRuntimeGetMetadata =
            reinterpret_cast<npu_vm_runtime_get_metadata_t*>(ov::util::get_symbol(lib, "npuVMRuntimeGetMetadata"));
        npuVMRuntimeDestroyExecutionContext = reinterpret_cast<npu_vm_runtime_destroy_execution_context_t*>(
            ov::util::get_symbol(lib, "npuVMRuntimeDestroyExecutionContext"));

        npuVMRuntimeCreateMemRef =
            reinterpret_cast<npu_vm_runtime_create_mem_ref_t*>(ov::util::get_symbol(lib, "npuVMRuntimeCreateMemRef"));
        npuVMRuntimeDestroyMemRef =
            reinterpret_cast<npu_vm_runtime_destroy_mem_ref_t*>(ov::util::get_symbol(lib, "npuVMRuntimeDestroyMemRef"));
        npuVMRuntimeSetMemRef =
            reinterpret_cast<npu_vm_runtime_set_mem_ref_t*>(ov::util::get_symbol(lib, "npuVMRuntimeSetMemRef"));
        npuVMRuntimeParseMemRef =
            reinterpret_cast<npu_vm_runtime_parse_mem_ref_t*>(ov::util::get_symbol(lib, "npuVMRuntimeParseMemRef"));
        npuVMRuntimePredictOutputShape2 = reinterpret_cast<npu_vm_runtime_predict_output_shape2_t*>(
            ov::util::get_symbol(lib, "npuVMRuntimePredictOutputShape2"));

        npuVMRuntimeCreate2 =
            reinterpret_cast<npu_vm_runtime_create2_t*>(ov::util::get_symbol(lib, "npuVMRuntimeCreate2"));
        npuVMRuntimeCreateExecutionContext2 = reinterpret_cast<npu_vm_runtime_create_execution_context2_t*>(
            ov::util::get_symbol(lib, "npuVMRuntimeCreateExecutionContext2"));
        npuVMRuntimeExecute2 =
            reinterpret_cast<npu_vm_runtime_execute2_t*>(ov::util::get_symbol(lib, "npuVMRuntimeExecute2"));
        npuVMRuntimeHostSync =
            reinterpret_cast<npu_vm_runtime_execute2_t*>(ov::util::get_symbol(lib, "npuVMRuntimeHostSync"));
    }
};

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
                                              std::string,  // Library name
                                              ov::AnyMap    // Config
                                              >;

class NPUVMRuntimeCAPITest : public testing::WithParamInterface<NPUVMRuntimeCAPITestParams>,
                             public ov::test::TestsCommon {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<NPUVMRuntimeCAPITestParams>& obj) {
        std::string targetDevice;
        std::string modelPath;
        std::string libName;
        ov::AnyMap configuration;

        std::tie(targetDevice, modelPath, libName, configuration) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '.');

        std::ostringstream result;
        result << "target_platform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        result << "model=" << modelPath << "_";
        result << "target_device=" << targetDevice << "_";
        result << "library_name=" << libName << "_";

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
    void checkStatus(const std::string& step, const ze_result_t result) {
        if (ZE_RESULT_SUCCESS != result) {
            throw std::runtime_error("L0 " + step + " failed: " + intel_npu::ze_result_to_string(result) + ", code 0x" +
                                     std::to_string(result) + " - " + intel_npu::ze_result_to_description(result));
        }
    }

    void SetUp() override {
        // Skip test according to plugin specific disabled_test_patterns() (if any)
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        try {
            std::string targetDevice;
            std::string modelPath;
            std::string libName;
            ov::AnyMap configuration;

            std::tie(targetDevice, modelPath, libName, configuration) = this->GetParam();

            auto libpath = ov::util::make_plugin_library_name({}, libName);
#if defined(OPENVINO_ENABLE_UNICODE_PATH_SUPPORT) && defined(_WIN32)
            lib = ov::util::load_shared_object(ov::util::string_to_wstring(libpath).c_str());
#else
            lib = ov::util::load_shared_object(libpath.c_str());
#endif
            fntbl.init(lib, libName);

            ov::Core core;

            const auto ext = std::filesystem::path(modelPath).extension().string();
            if (ext == ".xml") {
                compileBlobFromOvIR(core, modelPath, targetDevice, configuration);

                const std::optional<ov::Tensor> scheduleOptional = ov::test::utils::extractDynamicSchedule(stream);
                ASSERT_TRUE(scheduleOptional.has_value());
                schedule = scheduleOptional.value();
            } else if (ext == ".blob") {
                loadBlobFromFile(modelPath);
            } else {
                compileBlobFromCustomModel(core, modelPath, targetDevice, configuration);

                const std::optional<ov::Tensor> scheduleOptional = ov::test::utils::extractDynamicSchedule(stream);
                ASSERT_TRUE(scheduleOptional.has_value());
                schedule = scheduleOptional.value();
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
        compiledModel.export_model(stream);
    }

    // Reads a pre-compiled blob file directly into the blob stream, bypassing compilation.
    void loadBlobFromFile(const std::string& blobPath) {
        const auto resolvedPath = resolveExistingPathOrThrow(std::filesystem::path(blobPath), "blob file");

        std::ifstream file(resolvedPath, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Failed to read blob file: " + resolvedPath.string());
        }
        stream << file.rdbuf();
        streamString = stream.str();
        schedule = ov::Tensor(ov::element::Type_t::u8, ov::Shape({streamString.size()}));
        std::memcpy(schedule.data(), streamString.data(), streamString.size());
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
        compiledModel.export_model(stream);
    }

    using ZeroMemRef = std::pair<std::shared_ptr<intel_npu::ZeroMem>, npu_vm_runtime_mem_ref_handle_t>;

    // Creates a runtime handle from the compiled blob. Uses ASSERT to abort on failure so callers
    // receive a valid, non-null handle.
    void createRuntimeHandle(npu_vm_runtime_handle_t& handle, npu_vm_runtime_properties_t& props) {
        npu_vm_runtime_blob_desc_t blobDesc;
        blobDesc.pInput = reinterpret_cast<const uint8_t*>(static_cast<const ov::Tensor&>(schedule).data());
        blobDesc.inputSize = schedule.get_byte_size();
        ASSERT_EQ(fntbl.npuVMRuntimeCreate(&blobDesc, &handle, &props), NPU_VM_RUNTIME_RESULT_SUCCESS);
        ASSERT_NE(handle, nullptr);
    }

    // Allocates ZeroMem-backed memref handles for all graph arguments.
    void prepareZeroMemRefs(npu_vm_runtime_handle_t handle,
                            const npu_vm_runtime_properties_t& props,
                            const std::shared_ptr<intel_npu::ZeroInitStructsHolder>& initStruct,
                            std::vector<ZeroMemRef>& inputs,
                            std::vector<ZeroMemRef>& outputs) {
        constexpr std::size_t kPageSize = 4096;
        intel_npu::vm::NetworkMetadata metadata;
        ASSERT_EQ(fntbl.npuVMRuntimeGetMetadata(handle, metadata), NPU_VM_RUNTIME_RESULT_SUCCESS);
        ASSERT_EQ(metadata.inputs.size() + metadata.outputs.size(), props.numOfGraphArgs);

        auto allocateMemRef = [&](const intel_npu::vm::IODescriptor& desc, bool isInput,
                                  std::vector<ZeroMemRef>& target) {
            ov::Shape shapeFromCompiler;
            if (desc.shapeFromCompiler.rank().is_static()) {
                for (const auto& dim : desc.shapeFromCompiler) {
                    if (!dim.is_dynamic() && dim.get_length() >= 0 &&
                        static_cast<uint64_t>(dim.get_length()) <= std::numeric_limits<uint32_t>::max()) {
                        shapeFromCompiler.push_back(static_cast<size_t>(dim.get_length()));
                    } else {
                        shapeFromCompiler.push_back(0);
                    }
                }
            }

            size_t totalSize = std::accumulate(shapeFromCompiler.begin(),
                                               shapeFromCompiler.end(),
                                               desc.precision.size(),
                                               [](size_t a, size_t b) {
                                                   return a * b;
                                               });

            std::shared_ptr<intel_npu::ZeroMem> memPtr =
                intel_npu::zero_mem::allocate_memory(initStruct, totalSize, kPageSize, isInput);

            void* pData = memPtr->data();
            std::vector<int64_t> tensorSize(shapeFromCompiler.begin(), shapeFromCompiler.end());
            std::vector<int64_t> tensorStride(tensorSize.size());
            int64_t stride = 1;
            for (int64_t j = static_cast<int64_t>(tensorSize.size()) - 1; j >= 0; j--) {
                tensorStride[j] = stride;
                stride *= tensorSize[j];
            }

            npu_vm_runtime_mem_ref_handle_t hMemRef;
            ASSERT_EQ(fntbl.npuVMRuntimeCreateMemRef(static_cast<int64_t>(tensorSize.size()), &hMemRef),
                      NPU_VM_RUNTIME_RESULT_SUCCESS);
            ASSERT_EQ(fntbl.npuVMRuntimeSetMemRef(hMemRef,
                                                  pData,
                                                  pData,
                                                  0,
                                                  tensorSize.data(),
                                                  tensorStride.data(),
                                                  static_cast<int64_t>(tensorSize.size())),
                      NPU_VM_RUNTIME_RESULT_SUCCESS);

            target.emplace_back(memPtr, hMemRef);
        };

        for (const auto& desc : metadata.inputs) {
            ASSERT_NO_FATAL_FAILURE(allocateMemRef(desc, /*isInput=*/true, inputs));
        }
        for (const auto& desc : metadata.outputs) {
            ASSERT_NO_FATAL_FAILURE(allocateMemRef(desc, /*isInput=*/false, outputs));
        }
    }

    // Extracts raw handles from ZeroMemRef pairs into a flat vector.
    static void extractHandles(const std::vector<ZeroMemRef>& memRefs,
                               std::vector<npu_vm_runtime_mem_ref_handle_t>& handles) {
        handles.reserve(memRefs.size());
        for (const auto& [mem, handle] : memRefs) {
            handles.push_back(handle);
        }
    }

    void destroyMemRefs(const std::vector<npu_vm_runtime_mem_ref_handle_t>& handles) {
        for (const auto h : handles) {
            EXPECT_EQ(fntbl.npuVMRuntimeDestroyMemRef(h), NPU_VM_RUNTIME_RESULT_SUCCESS);
        }
    }

    // Creates a runtime handle from the compiled blob. Uses ASSERT to abort on failure so callers
    // receive a valid, non-null handle.
    void createRuntimeHandle_v2(npu_vm_runtime_handle_t& handle, npu_vm_runtime_properties_t& props) {
        npu_vm_runtime_blob_desc_t blobDesc;
        blobDesc.pInput = reinterpret_cast<const uint8_t*>(static_cast<const ov::Tensor&>(schedule).data());
        blobDesc.inputSize = schedule.get_byte_size();
        ASSERT_EQ(fntbl.npuVMRuntimeCreate2(&blobDesc, nullptr, &handle, &props), NPU_VM_RUNTIME_RESULT_SUCCESS);
        ASSERT_NE(handle, nullptr);
    }

    // Builds execution parameters from the provided shared command queue and memref arg arrays.
    static npu_vm_runtime_execute_params2_t buildExecParams_v2(
        std::vector<npu_vm_runtime_mem_ref_handle_t>& inputArgs,
        std::vector<npu_vm_runtime_mem_ref_handle_t>& outputArgs,
        const std::shared_ptr<intel_npu::CommandQueue>& commandQueue,
        npu_vm_runtime_config_desc_t* pConfig,
        npu_vm_runtime_execution_context_handle_t executionContext) {
        npu_vm_runtime_execute_params2_t execParams;
        execParams.numOfInputs = static_cast<uint32_t>(inputArgs.size());
        execParams.pInputs = inputArgs.data();
        execParams.numOfOutputs = static_cast<uint32_t>(outputArgs.size());
        execParams.pOutputs = outputArgs.data();
        execParams.commandQueue = commandQueue;
        execParams.pConfig = pConfig;
        execParams.executionContext = executionContext;
        return execParams;
    }

    std::stringstream stream;
    std::string streamString;
    ov::Tensor schedule;
    std::shared_ptr<void> lib;
    npu_vm_runtime_fntbl fntbl;
};

TEST_P(NPUVMRuntimeCAPITest, GetAPIVersion_Success) {
    npu_vm_runtime_version_t version;
    auto result = fntbl.npuVMRuntimeGetAPIVersion(&version);
    EXPECT_EQ(result, NPU_VM_RUNTIME_RESULT_SUCCESS);

    std::string libName;
    std::tie(std::ignore, std::ignore, libName, std::ignore) = this->GetParam();
    EXPECT_EQ(version, NPU_VM_RUNTIME_VERSION_CURRENT);
}

TEST_P(NPUVMRuntimeCAPITest, GetMetadata_ReturnsValidArgProperties) {
    npu_vm_runtime_handle_t handle = nullptr;
    npu_vm_runtime_properties_t props;
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle(handle, props));

    ASSERT_GT(props.numOfGraphArgs, 0u);

    intel_npu::vm::NetworkMetadata metadata;
    ASSERT_EQ(fntbl.npuVMRuntimeGetMetadata(handle, metadata), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(metadata.inputs.size() + metadata.outputs.size(), props.numOfGraphArgs);

    auto validateDescriptor = [](const intel_npu::vm::IODescriptor& desc) {
        // Precision must be resolved — dynamic indicates unhandled element type
        EXPECT_NE(desc.precision, ov::element::dynamic);

        // Name must be non-empty
        EXPECT_FALSE(desc.nameFromCompiler.empty());

        // Rank must be static and positive
        ASSERT_TRUE(desc.shapeFromCompiler.rank().is_static());
        EXPECT_GT(desc.shapeFromCompiler.rank().get_length(), 0);
    };

    for (const auto& input : metadata.inputs) {
        validateDescriptor(input);
    }
    for (const auto& output : metadata.outputs) {
        validateDescriptor(output);
    }

    // Null handle must return an error
    {
        intel_npu::vm::NetworkMetadata invalidMetadata;
        EXPECT_NE(fntbl.npuVMRuntimeGetMetadata(nullptr, invalidMetadata), NPU_VM_RUNTIME_RESULT_SUCCESS);
    }

    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(handle), NPU_VM_RUNTIME_RESULT_SUCCESS);
}

// Verifies that the metadata extracted from bytecode.blob matches the exact values defined in
// tests/lit/NPU/dialect/bytecode/serialization.mlir:
//   - 1 input ("Another example") and 1 output ("arithmetic")
//   - Shape [42, 100, 50], precision FP32
//
// The blob was generated with:
//   ./vpux-translate --split-input-file --platform=NPU5010 --export-bytecode
//       <compiler_repo>/tests/lit/NPU/dialect/bytecode/serialization.mlir -o bytecode.blob
TEST_P(NPUVMRuntimeCAPITest, GetMetadata_ExactValuesForBytecodeBlob) {
    std::string modelPath;
    std::tie(std::ignore, modelPath, std::ignore, std::ignore) = this->GetParam();
    if (modelPath != "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to bytecode.blob";
    }

    npu_vm_runtime_handle_t handle = nullptr;
    npu_vm_runtime_properties_t props;
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle(handle, props));

    // serialization.mlir metadata section defines 1 input + 1 output = 2 graph args
    ASSERT_EQ(props.numOfGraphArgs, 2u);

    intel_npu::vm::NetworkMetadata metadata;
    ASSERT_EQ(fntbl.npuVMRuntimeGetMetadata(handle, metadata), NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_EQ(metadata.inputs.size(), 1u);
    ASSERT_EQ(metadata.outputs.size(), 1u);

    const ov::PartialShape expectedShape{42, 100, 50};

    EXPECT_EQ(metadata.inputs[0].nameFromCompiler, "Another example");
    EXPECT_EQ(metadata.inputs[0].precision, ov::element::f32);
    EXPECT_EQ(metadata.inputs[0].shapeFromCompiler, expectedShape);

    EXPECT_EQ(metadata.outputs[0].nameFromCompiler, "arithmetic");
    EXPECT_EQ(metadata.outputs[0].precision, ov::element::f32);
    EXPECT_EQ(metadata.outputs[0].shapeFromCompiler, expectedShape);

    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(handle), NPU_VM_RUNTIME_RESULT_SUCCESS);
}

// E#227224: PredictOutputShape is temporarily disabled.
TEST_P(NPUVMRuntimeCAPITest, DISABLED_PredictShape2) {
    npu_vm_runtime_handle_t handle = nullptr;
    npu_vm_runtime_properties_t props;
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle_v2(handle, props));

    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();

    npu_vm_runtime_execution_context_handle_t executionContextHandle = nullptr;
    npu_vm_runtime_create_execution_context_params_t createContextParams{initStruct->getZeroContext(),
                                                                         initStruct->getZeroDevice(),
                                                                         nullptr};
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(handle, &createContextParams, &executionContextHandle),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_NE(executionContextHandle, nullptr);

    struct LocalMemRef {
        const void* basePtr;
        const void* data;
        int64_t offset;
        std::vector<int64_t> sizes;
        std::vector<int64_t> strides;
        int64_t dimsCount;
        std::vector<int64_t> dynamicRanks;
    };

    std::vector<LocalMemRef> inputs;
    std::vector<LocalMemRef> outputs;

    intel_npu::vm::NetworkMetadata metadata;
    ASSERT_EQ(fntbl.npuVMRuntimeGetMetadata(handle, metadata), NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_EQ(metadata.inputs.size() + metadata.outputs.size(), props.numOfGraphArgs);

    auto makeLocalMemRef = [](const intel_npu::vm::IODescriptor& desc) {
        LocalMemRef localMemRef;
        localMemRef.basePtr = nullptr;
        localMemRef.data = nullptr;
        localMemRef.offset = 0;
        if (desc.shapeFromCompiler.rank().is_static()) {
            localMemRef.dimsCount = desc.shapeFromCompiler.rank().get_length();
            // Upper bound shape — actual size may be smaller
            for (const auto& dim : desc.shapeFromCompiler) {
                if (!dim.is_dynamic() && dim.get_length() >= 0 &&
                    static_cast<uint64_t>(dim.get_length()) <= std::numeric_limits<uint32_t>::max()) {
                    localMemRef.sizes.push_back(dim.get_length());
                } else {
                    localMemRef.sizes.push_back(0);
                }
            }
        } else {
            localMemRef.dimsCount = 0;
        }
        const auto& irShape = desc.shapeFromIRModel.has_value() ? desc.shapeFromIRModel.value() : desc.shapeFromCompiler;
        if (irShape.rank().is_static()) {
            for (int64_t d = 0; d < irShape.rank().get_length(); d++) {
                if (irShape[d].is_dynamic()) {
                    localMemRef.dynamicRanks.push_back(d);
                }
            }
        }
        // Compute row-major (NCHW) strides
        uint64_t stride = 1;
        localMemRef.strides.resize(localMemRef.dimsCount);
        for (int64_t d = localMemRef.dimsCount - 1; d >= 0; d--) {
            localMemRef.strides[d] = stride;
            stride *= localMemRef.sizes[d];
        }
        return localMemRef;
    };

    for (const auto& desc : metadata.inputs) {
        inputs.push_back(makeLocalMemRef(desc));
    }
    for (const auto& desc : metadata.outputs) {
        outputs.push_back(makeLocalMemRef(desc));
    }

    std::vector<npu_vm_runtime_mem_ref_handle_t> inputArgs;
    std::vector<npu_vm_runtime_mem_ref_handle_t> outputArgs;
    for (auto& input : inputs) {
        npu_vm_runtime_mem_ref_handle_t hMemRef;
        ASSERT_EQ(fntbl.npuVMRuntimeCreateMemRef(input.dimsCount, &hMemRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
        ASSERT_EQ(fntbl.npuVMRuntimeSetMemRef(hMemRef,
                                              input.basePtr,
                                              input.data,
                                              input.offset,
                                              input.sizes.data(),
                                              input.strides.data(),
                                              input.dimsCount),
                  NPU_VM_RUNTIME_RESULT_SUCCESS);
        inputArgs.push_back(hMemRef);
    }
    for (auto& output : outputs) {
        npu_vm_runtime_mem_ref_handle_t hMemRef;
        ASSERT_EQ(fntbl.npuVMRuntimeCreateMemRef(output.dimsCount, &hMemRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
        ASSERT_EQ(fntbl.npuVMRuntimeSetMemRef(hMemRef,
                                              output.basePtr,
                                              output.data,
                                              output.offset,
                                              output.sizes.data(),
                                              output.strides.data(),
                                              output.dimsCount),
                  NPU_VM_RUNTIME_RESULT_SUCCESS);
        outputArgs.push_back(hMemRef);
    }
    npu_vm_runtime_predict_output_shape_params_t2 predictParam;
    predictParam.pInputs = inputArgs.data();
    predictParam.numOfInputs = static_cast<uint32_t>(inputArgs.size());
    predictParam.pOutputs = outputArgs.data();
    predictParam.numOfOutputs = static_cast<uint32_t>(outputArgs.size());
    predictParam.executionContext = executionContextHandle;
    EXPECT_EQ(fntbl.npuVMRuntimePredictOutputShape2(handle, &predictParam), NPU_VM_RUNTIME_RESULT_SUCCESS);
    // Verify the output shape
    for (size_t i = 0; i < outputs.size(); i++) {
        LocalMemRef parsedMemRef;
        parsedMemRef.sizes.resize(outputs[i].dimsCount);
        parsedMemRef.strides.resize(outputs[i].dimsCount);
        EXPECT_EQ(fntbl.npuVMRuntimeParseMemRef(outputArgs[i],
                                                &parsedMemRef.basePtr,
                                                &parsedMemRef.data,
                                                &parsedMemRef.offset,
                                                parsedMemRef.sizes.data(),
                                                parsedMemRef.strides.data(),
                                                &parsedMemRef.dimsCount),
                  NPU_VM_RUNTIME_RESULT_SUCCESS);
        EXPECT_EQ(outputs[i].dimsCount, parsedMemRef.dimsCount);

        for (int64_t d = 0; d < outputs[i].dimsCount; d++) {
            EXPECT_TRUE(outputs[i].sizes[d] >= parsedMemRef.sizes[d]);
            EXPECT_TRUE(outputs[i].strides[d] >= parsedMemRef.strides[d]);
        }
    }
    EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(executionContextHandle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(handle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    destroyMemRefs(inputArgs);
    destroyMemRefs(outputArgs);
}

TEST_P(NPUVMRuntimeCAPITest, GetMetadata_ExactValuesForBytecodeBlob_v2) {
    std::string modelPath;
    std::string libName;
    std::tie(std::ignore, modelPath, libName, std::ignore) = this->GetParam();
    if (modelPath != "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to bytecode.blob";
    }

    npu_vm_runtime_version_t version;
    auto result = fntbl.npuVMRuntimeGetAPIVersion(&version);
    EXPECT_EQ(result, NPU_VM_RUNTIME_RESULT_SUCCESS);

    if (NPU_VM_RUNTIME_MAJOR_VERSION(version) < 2) {
        GTEST_SKIP() << "GetMetadata_ExactValuesForBytecodeBlob_v2 requires NPU VM Runtime v2.0 or later";
    }

    npu_vm_runtime_handle_t handle = nullptr;
    npu_vm_runtime_properties_t props;
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle_v2(handle, props));

    // serialization.mlir metadata section defines 1 input + 1 output = 2 graph args
    ASSERT_EQ(props.numOfGraphArgs, 2u);

    intel_npu::vm::NetworkMetadata metadata;
    ASSERT_EQ(fntbl.npuVMRuntimeGetMetadata(handle, metadata), NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_EQ(metadata.inputs.size(), 1u);
    ASSERT_EQ(metadata.outputs.size(), 1u);

    const ov::PartialShape expectedShape{42, 100, 50};

    EXPECT_EQ(metadata.inputs[0].nameFromCompiler, "Another example");
    EXPECT_EQ(metadata.inputs[0].precision, ov::element::f32);
    EXPECT_EQ(metadata.inputs[0].shapeFromCompiler, expectedShape);

    EXPECT_EQ(metadata.outputs[0].nameFromCompiler, "arithmetic");
    EXPECT_EQ(metadata.outputs[0].precision, ov::element::f32);
    EXPECT_EQ(metadata.outputs[0].shapeFromCompiler, expectedShape);

    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(handle), NPU_VM_RUNTIME_RESULT_SUCCESS);
}

TEST_P(NPUVMRuntimeCAPITest, ExecuteCompiledModel_v2) {
    std::string libName;
    std::string modelPath;
    std::tie(std::ignore, modelPath, libName, std::ignore) = this->GetParam();

    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to bytecode.blob";
    }
    npu_vm_runtime_version_t version;
    auto result = fntbl.npuVMRuntimeGetAPIVersion(&version);
    EXPECT_EQ(result, NPU_VM_RUNTIME_RESULT_SUCCESS);

    if (NPU_VM_RUNTIME_MAJOR_VERSION(version) < 2) {
        GTEST_SKIP() << "ExecuteCompiledModel_v2 requires NPU VM Runtime v2.0 or later";
    }

    npu_vm_runtime_handle_t handle = nullptr;
    npu_vm_runtime_properties_t props;
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle_v2(handle, props));

    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    std::vector<ZeroMemRef> inputs, outputs;
    ASSERT_NO_FATAL_FAILURE(prepareZeroMemRefs(handle, props, initStruct, inputs, outputs));

    std::vector<npu_vm_runtime_mem_ref_handle_t> inputArgs, outputArgs;
    extractHandles(inputs, inputArgs);
    extractHandles(outputs, outputArgs);

    npu_vm_runtime_execution_context_handle_t executionContextHandle = nullptr;
    npu_vm_runtime_create_execution_context_params_t createContextParams{initStruct->getZeroContext(),
                                                                         initStruct->getZeroDevice(),
                                                                         nullptr};
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(handle, &createContextParams, &executionContextHandle),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_NE(executionContextHandle, nullptr);

    const auto expectRejected = [&](npu_vm_runtime_create_execution_context_params_t other) {
        npu_vm_runtime_execution_context_handle_t rejected = nullptr;
        EXPECT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(handle, &other, &rejected),
                  NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE);
        EXPECT_EQ(rejected, nullptr);
        if (rejected != nullptr) {
            EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(rejected), NPU_VM_RUNTIME_RESULT_SUCCESS);
        }
    };
    const auto driver = std::static_pointer_cast<intel_npu::ZeroDriver>(initStruct->getZeroDriver());
    expectRejected({std::make_shared<intel_npu::ZeroContext>(driver, driver->getContextExt()),
                    createContextParams.device,
                    nullptr});
    expectRejected({createContextParams.context,
                    std::make_shared<intel_npu::ZeroDevice>(driver, initStruct->getDevice()),
                    nullptr});

    npu_vm_runtime_execution_context_handle_t second = nullptr;
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(handle, &createContextParams, &second),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_NE(second, nullptr);
    ASSERT_NE(second, executionContextHandle);

    std::vector<ZeroMemRef> secondInputs, secondOutputs;
    ASSERT_NO_FATAL_FAILURE(prepareZeroMemRefs(handle, props, initStruct, secondInputs, secondOutputs));
    std::vector<npu_vm_runtime_mem_ref_handle_t> secondInputArgs, secondOutputArgs;
    extractHandles(secondInputs, secondInputArgs);
    extractHandles(secondOutputs, secondOutputArgs);

    npu_vm_runtime_config_desc_t normal{NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY,
                                        ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
                                        nullptr};
    npu_vm_runtime_config_desc_t low{NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY,
                                     ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW,
                                     nullptr};
    auto execParams = buildExecParams_v2(inputArgs, outputArgs, nullptr, &normal, executionContextHandle);
    auto secondParams = buildExecParams_v2(secondInputArgs, secondOutputArgs, nullptr, &low, second);
    auto executeAndSync = [&](npu_vm_runtime_execute_params2_t& params) {
        const auto status = fntbl.npuVMRuntimeExecute2(handle, &params);
        return status == NPU_VM_RUNTIME_RESULT_SUCCESS ? fntbl.npuVMRuntimeHostSync(handle, &params) : status;
    };

    std::promise<void> ready;
    auto start = ready.get_future();
    auto worker = std::async(std::launch::async, [&] {
        ready.set_value();
        return executeAndSync(secondParams);
    });
    start.wait();
    EXPECT_EQ(executeAndSync(execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(worker.get(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(second), NPU_VM_RUNTIME_RESULT_SUCCESS);
    destroyMemRefs(secondInputArgs);
    destroyMemRefs(secondOutputArgs);

    EXPECT_EQ(executeAndSync(execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);

    // TODO: dump output to check accuracy once more models are supported
    EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(executionContextHandle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(handle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    destroyMemRefs(inputArgs);
    destroyMemRefs(outputArgs);
}

TEST_P(NPUVMRuntimeCAPITest, InvalidQueuePriorityDoesNotPublishRuntime_v2) {
    npu_vm_runtime_version_t version{};
    ASSERT_EQ(fntbl.npuVMRuntimeGetAPIVersion(&version), NPU_VM_RUNTIME_RESULT_SUCCESS);
    if (NPU_VM_RUNTIME_MAJOR_VERSION(version) < 2) {
        GTEST_SKIP() << "Requires VM Runtime v2";
    }

    const auto* data = reinterpret_cast<const uint8_t*>(static_cast<const ov::Tensor&>(schedule).data());
    const npu_vm_runtime_blob_desc_t desc{schedule.get_byte_size(), data};
    const npu_vm_runtime_config_desc_t config{NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY, 3, nullptr};
    npu_vm_runtime_properties_t props{};
    npu_vm_runtime_handle_t runtime = nullptr;
    EXPECT_EQ(fntbl.npuVMRuntimeCreate2(&desc, &config, &runtime, &props), NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE);
    EXPECT_EQ(runtime, nullptr);
    if (runtime != nullptr) {
        EXPECT_EQ(fntbl.npuVMRuntimeDestroy(runtime), NPU_VM_RUNTIME_RESULT_SUCCESS);
    }
}

TEST_P(NPUVMRuntimeCAPITest, RecreateRuntimeAfterContextLoss_v2) {
    npu_vm_runtime_version_t version{};
    ASSERT_EQ(fntbl.npuVMRuntimeGetAPIVersion(&version), NPU_VM_RUNTIME_RESULT_SUCCESS);
    if (NPU_VM_RUNTIME_MAJOR_VERSION(version) < 2 || std::get<1>(GetParam()) == "bytecode.blob") {
        GTEST_SKIP() << "Requires a compiled model and VM Runtime v2";
    }

    npu_vm_runtime_handle_t runtime = nullptr;
    npu_vm_runtime_properties_t props{};
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle_v2(runtime, props));
    auto holder = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    const intel_npu::CommandQueueDesc desc{ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
                                           std::nullopt,
                                           std::nullopt,
                                           0,
                                           nullptr,
                                           true};
    npu_vm_runtime_create_execution_context_params_t params{
        holder->getZeroContext(),
        holder->getZeroDevice(),
        std::make_shared<intel_npu::CommandQueue>(holder->getZeroContext(), holder->getZeroDevice(), desc)};
    const std::weak_ptr<intel_npu::CommandQueue> sharedQueue = params.commandQueue;
    npu_vm_runtime_execution_context_handle_t context = nullptr;
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(runtime, &params, &context), NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(context), NPU_VM_RUNTIME_RESULT_SUCCESS);
    params.commandQueue.reset();
    ASSERT_TRUE(sharedQueue.expired());
    intel_npu::ZeroInitStructsHolder::destroyContextForInstance(holder);
    ASSERT_EQ(holder->getContext(), nullptr);

    npu_vm_runtime_execution_context_handle_t replacement = nullptr;
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(runtime, &params, &replacement),
              NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE);
    ASSERT_EQ(replacement, nullptr);

    const auto newHolder = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    params = {newHolder->getZeroContext(), newHolder->getZeroDevice(), nullptr};
    EXPECT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(runtime, &params, &replacement),
              NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE);
    EXPECT_EQ(replacement, nullptr);
    if (replacement != nullptr) {
        EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(replacement), NPU_VM_RUNTIME_RESULT_SUCCESS);
        replacement = nullptr;
    }
    ASSERT_EQ(fntbl.npuVMRuntimeDestroy(runtime), NPU_VM_RUNTIME_RESULT_SUCCESS);

    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle_v2(runtime, props));
    auto mismatched = params;
    mismatched.device = holder->getZeroDevice();
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(runtime, &mismatched, &replacement),
              NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE);
    ASSERT_EQ(replacement, nullptr);
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(runtime, &params, &replacement), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(replacement), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(runtime), NPU_VM_RUNTIME_RESULT_SUCCESS);
}

TEST_P(NPUVMRuntimeCAPITest, ExecuteCompiledModelWithSharedCmdQueue_v2) {
    std::string libName;
    std::string modelPath;
    std::tie(std::ignore, modelPath, libName, std::ignore) = this->GetParam();

    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to bytecode.blob";
    }
    npu_vm_runtime_version_t version;
    auto result = fntbl.npuVMRuntimeGetAPIVersion(&version);
    EXPECT_EQ(result, NPU_VM_RUNTIME_RESULT_SUCCESS);

    if (NPU_VM_RUNTIME_MAJOR_VERSION(version) < 2) {
        GTEST_SKIP() << "ExecuteCompiledModel_v2 requires NPU VM Runtime v2.0 or later";
    }

    npu_vm_runtime_handle_t handle = nullptr;
    npu_vm_runtime_properties_t props;
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle_v2(handle, props));

    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    std::vector<ZeroMemRef> inputs, outputs;
    ASSERT_NO_FATAL_FAILURE(prepareZeroMemRefs(handle, props, initStruct, inputs, outputs));

    std::vector<npu_vm_runtime_mem_ref_handle_t> inputArgs, outputArgs;
    extractHandles(inputs, inputArgs);
    extractHandles(outputs, outputArgs);

    const intel_npu::CommandQueueDesc commandQueueDesc{
        ZE_COMMAND_QUEUE_PRIORITY_NORMAL,  // priority
        std::nullopt,                      // workload
        std::nullopt,                      // qos
        0,                                 // options
        nullptr,                           // owner_tag
        true,                              // shared_common_queue
    };
    auto commandQueue = std::make_shared<intel_npu::CommandQueue>(initStruct->getZeroContext(),
                                                                  initStruct->getZeroDevice(),
                                                                  commandQueueDesc);
    const std::weak_ptr<intel_npu::CommandQueue> weakCommandQueue = commandQueue;

    npu_vm_runtime_execution_context_handle_t executionContextHandle = nullptr;
    {
        npu_vm_runtime_create_execution_context_params_t createContextParams{initStruct->getZeroContext(),
                                                                             initStruct->getZeroDevice(),
                                                                             commandQueue};
        ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(handle, &createContextParams, &executionContextHandle),
                  NPU_VM_RUNTIME_RESULT_SUCCESS);
    }
    ASSERT_NE(executionContextHandle, nullptr);

    // Drop caller-held references before executing and synchronizing to verify ExecutionContext owns the queue.
    commandQueue.reset();
    EXPECT_FALSE(weakCommandQueue.expired());

    auto execParams = buildExecParams_v2(inputArgs,
                                         outputArgs,
                                         /*commandQueue*/ nullptr,
                                         /*pConfig*/ nullptr,
                                         executionContextHandle);
    EXPECT_EQ(fntbl.npuVMRuntimeExecute2(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_FALSE(weakCommandQueue.expired());
    EXPECT_EQ(fntbl.npuVMRuntimeHostSync(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_FALSE(weakCommandQueue.expired());

    // Rebind to another shared queue and drop caller-held references to it as well.
    const intel_npu::CommandQueueDesc reboundQueueDesc{
        ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH,  // priority
        std::nullopt,                             // workload
        std::nullopt,                             // qos
        0,                                        // options
        nullptr,                                  // owner_tag
        true,                                     // shared_common_queue
    };
    auto reboundQueue = std::make_shared<intel_npu::CommandQueue>(initStruct->getZeroContext(),
                                                                  initStruct->getZeroDevice(),
                                                                  reboundQueueDesc);
    const std::weak_ptr<intel_npu::CommandQueue> weakReboundQueue = reboundQueue;

    execParams.commandQueue = reboundQueue;
    EXPECT_EQ(fntbl.npuVMRuntimeExecute2(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    execParams.commandQueue.reset();
    reboundQueue.reset();

    // Rebinding destroys the old fence and releases the old queue; the new queue stays alive until context teardown.
    EXPECT_TRUE(weakCommandQueue.expired());
    EXPECT_FALSE(weakReboundQueue.expired());
    EXPECT_EQ(fntbl.npuVMRuntimeHostSync(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_FALSE(weakReboundQueue.expired());

    // TODO: dump output to check accuracy once more models are supported
    EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(executionContextHandle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_TRUE(weakReboundQueue.expired());
    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(handle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    destroyMemRefs(inputArgs);
    destroyMemRefs(outputArgs);
}

TEST_P(NPUVMRuntimeCAPITest, ExecuteCompiledModelWithCmdQueueConfig_v2) {
    std::string libName;
    std::string modelPath;
    std::tie(std::ignore, modelPath, libName, std::ignore) = this->GetParam();

    if (modelPath == "bytecode.blob") {
        GTEST_SKIP() << "Test applies only to bytecode.blob";
    }
    npu_vm_runtime_version_t version;
    auto result = fntbl.npuVMRuntimeGetAPIVersion(&version);
    EXPECT_EQ(result, NPU_VM_RUNTIME_RESULT_SUCCESS);

    if (NPU_VM_RUNTIME_MAJOR_VERSION(version) < 2) {
        GTEST_SKIP() << "ExecuteCompiledModel_v2 requires NPU VM Runtime v2.0 or later";
    }

    npu_vm_runtime_handle_t handle = nullptr;
    npu_vm_runtime_properties_t props;
    ASSERT_NO_FATAL_FAILURE(createRuntimeHandle_v2(handle, props));

    auto initStruct = std::make_shared<intel_npu::ZeroInitStructsHolder>();
    std::vector<ZeroMemRef> inputs, outputs;
    ASSERT_NO_FATAL_FAILURE(prepareZeroMemRefs(handle, props, initStruct, inputs, outputs));

    std::vector<npu_vm_runtime_mem_ref_handle_t> inputArgs, outputArgs;
    extractHandles(inputs, inputArgs);
    extractHandles(outputs, outputArgs);

    npu_vm_runtime_execution_context_handle_t executionContextHandle = nullptr;
    npu_vm_runtime_create_execution_context_params_t createContextParams{initStruct->getZeroContext(),
                                                                         initStruct->getZeroDevice(),
                                                                         nullptr};

    npu_vm_runtime_config_desc_t configDesc[2];
    configDesc[0].type = NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY;
    configDesc[0].value = ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW;
    configDesc[0].pNext = &configDesc[1];
    configDesc[1].type = NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE;
    configDesc[1].value = ZE_WORKLOAD_TYPE_BACKGROUND;
    configDesc[1].pNext = nullptr;
    ASSERT_EQ(fntbl.npuVMRuntimeCreateExecutionContext2(handle, &createContextParams, &executionContextHandle),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_NE(executionContextHandle, nullptr);

    auto execParams = buildExecParams_v2(inputArgs, outputArgs, nullptr, &configDesc[0], executionContextHandle);
    EXPECT_EQ(fntbl.npuVMRuntimeExecute2(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeHostSync(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);

    npu_vm_runtime_config_desc_t configDesc2{};
    configDesc2.type = NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY;
    configDesc2.value = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    execParams.pConfig = &configDesc2;
    EXPECT_EQ(fntbl.npuVMRuntimeExecute2(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeHostSync(handle, &execParams), NPU_VM_RUNTIME_RESULT_SUCCESS);
    // TODO: dump output to check accuracy once more models are supported
    EXPECT_EQ(fntbl.npuVMRuntimeDestroyExecutionContext(executionContextHandle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(fntbl.npuVMRuntimeDestroy(handle), NPU_VM_RUNTIME_RESULT_SUCCESS);
    destroyMemRefs(inputArgs);
    destroyMemRefs(outputArgs);
}

const std::vector<std::string> interpreterModels = {
    // E#214461: Temporarily disabled because IR is unavailable in CI environment.
    // "CustomNet_canonical_strides_1x1_no_fork.xml",
    "bytecode.blob",
    "MaxPool"};

const std::vector<std::string> interpreterLibNames = {"openvino_intel_npu_vm_runtime"};

const std::vector<ov::AnyMap> configsHostCompile = {
    {{"NPU_COMPILER_TYPE", "PLUGIN"}, {"NPU_COMPILATION_MODE", "HostCompile_Interpreter"}}};
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest_interpreter_runtime,
                         NPUVMRuntimeCAPITest,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(interpreterModels),
                                            ::testing::ValuesIn(interpreterLibNames),
                                            ::testing::ValuesIn(configsHostCompile)),
                         NPUVMRuntimeCAPITest::getTestCaseName);
