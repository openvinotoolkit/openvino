// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <stdlib.h>

#include <algorithm>
#include <common_test_utils/test_assertions.hpp>
#include <tuple>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/subgraph_builders/multi_single_conv.hpp"
#include "driver_compiler_adapter.hpp"
#include "graph.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "model_serializer.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/util/codec_xor.hpp"
#include "plugin_compiler_adapter.hpp"
#include "ze_graph_ext_wrappers.hpp"

using namespace intel_npu;

using CompilationParamsAndExtensionVersion = std::tuple<std::string,  // Device name
                                                        ov::AnyMap,   // Config
                                                        int>;         // Extension Version
namespace {
size_t calculate_size_with_alignment_padding(size_t size, size_t alignment) {
    return size + alignment - (size % alignment);
}

void expectSameDescriptors(const std::vector<IODescriptor>& actual, const std::vector<IODescriptor>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE("descriptor " + std::to_string(i) + " " + expected[i].nameFromCompiler);
        EXPECT_EQ(actual[i].nameFromCompiler, expected[i].nameFromCompiler);
        EXPECT_EQ(actual[i].precision, expected[i].precision);
        EXPECT_EQ(actual[i].shapeFromCompiler, expected[i].shapeFromCompiler);
        EXPECT_EQ(actual[i].isStateInput, expected[i].isStateInput);
        EXPECT_EQ(actual[i].isStateOutput, expected[i].isStateOutput);
        EXPECT_EQ(actual[i].isShapeTensor, expected[i].isShapeTensor);
        EXPECT_EQ(actual[i].isInitInputWeights, expected[i].isInitInputWeights);
        EXPECT_EQ(actual[i].isInitOutputWeights, expected[i].isInitOutputWeights);
        EXPECT_EQ(actual[i].isMainInputWeights, expected[i].isMainInputWeights);
        EXPECT_EQ(actual[i].relatedDescriptorIndex, expected[i].relatedDescriptorIndex);
        EXPECT_EQ(actual[i].nodeFriendlyName, expected[i].nodeFriendlyName);
        EXPECT_EQ(actual[i].outputTensorNames, expected[i].outputTensorNames);
        EXPECT_EQ(actual[i].shapeFromIRModel, expected[i].shapeFromIRModel);
        EXPECT_EQ(actual[i].indexUsedByDriver, expected[i].indexUsedByDriver);
        EXPECT_EQ(actual[i].supportsStridedLayout, expected[i].supportsStridedLayout);
    }
}
}  // namespace

namespace ov::test::behavior {
class ZeroGraphTest : public ::testing::TestWithParam<CompilationParamsAndExtensionVersion> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CompilationParamsAndExtensionVersion>& obj) {
        std::string targetDevice;
        ov::AnyMap configuration;
        uint32_t zeGraphNpuExtVersion;
        std::tie(targetDevice, configuration, zeGraphNpuExtVersion) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '_');

        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }
        result << "zeGraphNpuExtVersion=" + std::to_string(ZE_MAJOR_VERSION(zeGraphNpuExtVersion)) + "." +
                      std::to_string(ZE_MINOR_VERSION(zeGraphNpuExtVersion));

        return result.str();
    }

    size_t make_blob() {
        size_t alignedSize = 0;
        // use local zeGraphExt;
        auto localZeGraphExt = std::make_shared<ZeGraphExtWrappers>(zeroInitStruct);
        GraphDescriptor localGraphDescriptor = {};
        serializeIR();
        localGraphDescriptor = localZeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache());
        const uint8_t* blobPtr = nullptr;
        std::vector<uint8_t> blobVec;  // plugin needs to keep a copy of the blob for older drivers
        size_t blobSize = 0;
        localZeGraphExt->getGraphBinary(localGraphDescriptor, blobVec, blobPtr, blobSize);

        alignedSize = calculate_size_with_alignment_padding(blobSize, ::utils::STANDARD_PAGE_SIZE);
        blob = ::operator new(alignedSize, std::align_val_t(::utils::STANDARD_PAGE_SIZE));
        std::memcpy(blob, blobPtr, blobSize);
        localZeGraphExt->destroyGraph(localGraphDescriptor);

        return alignedSize;
    }

protected:
    void SetUp() override {
        _logGuard.emplace(ov::log::Level::ERR);
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        std::tie(targetDevice, configuration, zeGraphNpuExtVersion) = this->GetParam();

        model = ov::test::utils::make_multi_single_conv();
        blob = nullptr;

        ZeroTargetVersions targets;
        targets.graphNpuExtVersion = zeGraphNpuExtVersion;
        zeroInitStruct = std::make_shared<ZeroInitStructsHolder>(targets);
        zeGraphExt = std::make_shared<ZeGraphExtWrappers>(zeroInitStruct);
    }

    void TearDown() override {
        if (zeGraphExt != nullptr) {
            zeGraphExt->destroyGraph(graphDescriptor);
        }
        if (blob) {
            ::operator delete(blob, std::align_val_t(::utils::STANDARD_PAGE_SIZE));
        }
        _logGuard.reset();
    }

    bool isGraphExtLowerThan(uint32_t major, uint32_t minor) const {
        return zeroInitStruct->getGraphDdiTable().version() < ZE_MAKE_VERSION(major, minor);
    }

    void serializeIR() {
        const auto compilerProperties = zeroInitStruct->getCompilerProperties();
        ze_graph_compiler_version_info_t compilerVersion = {};
        compilerVersion.major = compilerProperties.versionMajor;
        compilerVersion.minor = compilerProperties.versionMinor;
        const auto maxOpsetVersion = compilerProperties.maxOpsetVersionSupported;
        // The test is not concerned with validating the serialization algorithm. Choose the "all-weights-copy" as the
        // safest version.
        serializedIR =
            ::intel_npu::compiler_utils::serializeIR(model,
                                                     compilerVersion,
                                                     maxOpsetVersion,
                                                     ov::intel_npu::ModelSerializerVersion::ALL_WEIGHTS_COPY,
                                                     [](const std::string&, const std::optional<std::string>&) {
                                                         return true;
                                                     });
    }

    bool bypassUmdCache() {
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                if (configItem.first == ov::cache_dir.name()) {
                    const auto set_cache_dir = configItem.second;
                    if (!set_cache_dir.empty()) {
                        return true;
                    }
                }
                if (configItem.first == ov::intel_npu::bypass_umd_caching.name()) {
                    if (configItem.second.as<bool>()) {
                        return true;
                    }
                }
            }
        }

        return false;
    }

    std::shared_ptr<ZeroInitStructsHolder> zeroInitStruct;
    std::shared_ptr<ZeGraphExtWrappers> zeGraphExt;
    ov::AnyMap configuration;

    ::intel_npu::SerializedIR serializedIR;
    GraphDescriptor graphDescriptor;

    std::shared_ptr<ov::Model> model;
    void* blob = nullptr;

    std::string targetDevice;
    std::string blobPath;
    uint32_t zeGraphNpuExtVersion;
    std::optional<utils::LoggerLevelGuard> _logGuard;
};

using ZeroGraphCompilationTests = ZeroGraphTest;

TEST_P(ZeroGraphCompilationTests, GetGraphInitIR) {
    serializeIR();
    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));
}

TEST_P(ZeroGraphCompilationTests, GetInitSetArgsDestroyGraphAlignedMemoryIR) {
    serializeIR();
    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));

    size_t totalSize = 1 * 3 * 24 * 24 * sizeof(float);
    std::shared_ptr<ZeroMem> buffer;
    OV_ASSERT_NO_THROW(
        buffer = ::intel_npu::zero_mem::allocate_memory(zeroInitStruct, totalSize, ::utils::STANDARD_PAGE_SIZE, false));

    OV_ASSERT_NO_THROW(zeGraphExt->setGraphArgumentValue(graphDescriptor, 0, buffer->data()));
}

TEST_P(ZeroGraphTest, GetGraphInitBlob) {
    size_t alignedSize = 0;
    OV_ASSERT_NO_THROW(alignedSize = make_blob());

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(blob, alignedSize));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));
}

TEST_P(ZeroGraphTest, GetNetworkMeta) {
    serializeIR();
    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));

    OV_ASSERT_NO_THROW(NetworkMetadata meta = zeGraphExt->getNetworkMeta(graphDescriptor));
}

using ZeroGraphMetadataTests = ZeroGraphTest;

// Stateful compiler-added arguments exercise the rank and shape reported by graph ext 1.22 against the 1.19 reference.
TEST_P(ZeroGraphMetadataTests, GetNetworkMetaOfGraphExt1_22MatchesGraphExt1_19) {
    if (isGraphExtLowerThan(1, 22)) {
        GTEST_SKIP() << "Test skipped because the graph ext version in use is lower than 1.22";
    }
    model = createModelWithStates(ov::element::f32, ov::Shape{1, 3, 24, 24});
    serializeIR();

    const auto getNetworkMeta = [&](const std::shared_ptr<ZeroInitStructsHolder>& initStruct) {
        ZeGraphExtWrappers wrappers(initStruct);
        auto descriptor = wrappers.getGraphDescriptor(serializedIR, "", bypassUmdCache());
        auto metadata = wrappers.getNetworkMeta(descriptor);
        wrappers.destroyGraph(descriptor);
        return metadata;
    };

    ZeroTargetVersions graphExt1_19Targets;
    graphExt1_19Targets.graphNpuExtVersion = ZE_GRAPH_EXT_VERSION_1_19;
    const auto graphExt1_19 = std::make_shared<ZeroInitStructsHolder>(graphExt1_19Targets);
    const auto expected = getNetworkMeta(graphExt1_19);
    const auto actual = getNetworkMeta(zeroInitStruct);

    expectSameDescriptors(actual.inputs, expected.inputs);
    expectSameDescriptors(actual.outputs, expected.outputs);

    const auto supportsStrides = [](const IODescriptor& descriptor) {
        return descriptor.supportsStridedLayout;
    };
    if (!std::any_of(expected.inputs.begin(), expected.inputs.end(), supportsStrides) &&
        !std::any_of(expected.outputs.begin(), expected.outputs.end(), supportsStrides)) {
        GTEST_SKIP() << "Descriptors match, but the graph ext 1.19 reference reports no dynamic strides support, "
                        "so the strides chained for properties_4 are unverified on this driver";
    }
}

TEST_P(ZeroGraphMetadataTests, GetNetworkMetaReportsRankForCompilerAddedSixDimensionalStates) {
    if (isGraphExtLowerThan(1, 22)) {
        GTEST_SKIP() << "Test skipped because the graph ext version in use is lower than 1.22";
    }
    const ov::Shape stateShape{1, 3, 24, 24, 1, 1};
    model = createModelWithStates(ov::element::f32, stateShape);
    serializeIR();

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));
    NetworkMetadata metadata;
    OV_ASSERT_NO_THROW(metadata = zeGraphExt->getNetworkMeta(graphDescriptor));

    const auto stateInput = std::find_if(metadata.inputs.begin(), metadata.inputs.end(), [](const IODescriptor& item) {
        return item.isStateInput;
    });
    const auto stateOutput =
        std::find_if(metadata.outputs.begin(), metadata.outputs.end(), [](const IODescriptor& item) {
            return item.isStateOutput;
        });

    ASSERT_NE(stateInput, metadata.inputs.end());
    ASSERT_NE(stateOutput, metadata.outputs.end());
    EXPECT_EQ(stateInput->shapeFromCompiler, ov::PartialShape(stateShape));
    EXPECT_EQ(stateOutput->shapeFromCompiler, ov::PartialShape(stateShape));
    EXPECT_FALSE(stateInput->shapeFromIRModel.has_value());
    EXPECT_FALSE(stateOutput->shapeFromIRModel.has_value());
}

TEST_P(ZeroGraphMetadataTests, GetNetworkMetaPreservesScalarIrShape) {
    if (isGraphExtLowerThan(1, 22)) {
        GTEST_SKIP() << "Test skipped because the graph ext version in use is lower than 1.22";
    }
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{});
    auto result = std::make_shared<ov::op::v0::Result>(parameter);
    model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter}, "scalar_model");
    serializeIR();

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));
    NetworkMetadata metadata;
    OV_ASSERT_NO_THROW(metadata = zeGraphExt->getNetworkMeta(graphDescriptor));

    ASSERT_EQ(metadata.inputs.size(), 1);
    ASSERT_EQ(metadata.outputs.size(), 1);
    EXPECT_EQ(metadata.inputs.front().shapeFromCompiler, ov::PartialShape{});
    EXPECT_EQ(metadata.outputs.front().shapeFromCompiler, ov::PartialShape{});
    ASSERT_TRUE(metadata.inputs.front().shapeFromIRModel.has_value());
    ASSERT_TRUE(metadata.outputs.front().shapeFromIRModel.has_value());
    EXPECT_EQ(*metadata.inputs.front().shapeFromIRModel, ov::PartialShape{});
    EXPECT_EQ(*metadata.outputs.front().shapeFromIRModel, ov::PartialShape{});
}

TEST_P(ZeroGraphTest, QueryGraph) {
    serializeIR();
    OV_ASSERT_NO_THROW(zeGraphExt->queryGraph(std::move(serializedIR), ""));
}

TEST_P(ZeroGraphTest, GetGraphBinary) {
    size_t alignedSize = 0;
    OV_ASSERT_NO_THROW(alignedSize = make_blob());

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(blob, alignedSize));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));

    const uint8_t* blobPtr = nullptr;
    std::vector<uint8_t> blobVec;
    OV_ASSERT_NO_THROW(zeGraphExt->getGraphBinary(graphDescriptor, blobVec, blobPtr, alignedSize));
}

TEST_P(ZeroGraphTest, SetGraphArgOnNullBuffer) {
    serializeIR();

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));

    ASSERT_ANY_THROW(zeGraphExt->setGraphArgumentValue(graphDescriptor, 0, nullptr));
}

TEST_P(ZeroGraphTest, GetInitSetArgsDestroyGraphAlignedMemoryMallocBlob) {
    size_t alignedSize = 0;
    OV_ASSERT_NO_THROW(alignedSize = make_blob());

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(blob, alignedSize));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));

    std::shared_ptr<ZeroMem> buffer;
    OV_ASSERT_NO_THROW(
        buffer =
            ::intel_npu::zero_mem::allocate_memory(zeroInitStruct, alignedSize, ::utils::STANDARD_PAGE_SIZE, false));

    OV_ASSERT_NO_THROW(zeGraphExt->setGraphArgumentValue(graphDescriptor, 0, buffer->data()));
}

TEST_P(ZeroGraphTest, GetInitSetArgsDestroyGraphNotAlignedMemoryMallocBlob) {
    size_t alignedSize = 0;
    OV_ASSERT_NO_THROW(alignedSize = make_blob());

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(blob, alignedSize));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));

    std::shared_ptr<ZeroMem> buffer;
    OV_ASSERT_NO_THROW(
        buffer =
            ::intel_npu::zero_mem::allocate_memory(zeroInitStruct, alignedSize, ::utils::STANDARD_PAGE_SIZE, false));

    OV_ASSERT_NO_THROW(zeGraphExt->setGraphArgumentValue(graphDescriptor, 0, static_cast<char*>(buffer->data()) + 1));
}

TEST_P(ZeroGraphTest, SetUnalignedAddressBlob) {
    // create blob -> compile model first
    void* blobAddressUnaligned = nullptr;
    size_t alignedSize;
    {
        // use local zeGraphExt;
        auto localZeGraphExt = std::make_shared<ZeGraphExtWrappers>(zeroInitStruct);
        GraphDescriptor localGraphDescriptor;
        serializeIR();
        OV_ASSERT_NO_THROW(localGraphDescriptor =
                               localZeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));
        const uint8_t* blobPtr = nullptr;
        std::vector<uint8_t> blobVec;  // plugin needs to keep a copy of the blob for older drivers
        size_t blobSize = 0;
        OV_ASSERT_NO_THROW(localZeGraphExt->getGraphBinary(localGraphDescriptor, blobVec, blobPtr, blobSize));

        alignedSize = calculate_size_with_alignment_padding(blobSize, ::utils::STANDARD_PAGE_SIZE);
        size_t unalignedSize = alignedSize + 16;
        blob = ::operator new(unalignedSize, std::align_val_t(::utils::STANDARD_PAGE_SIZE));
        blobAddressUnaligned = static_cast<uint8_t*>(blob) + 16;
        std::memcpy(blobAddressUnaligned, blobPtr, blobSize);
        localZeGraphExt->destroyGraph(localGraphDescriptor);
    }

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(blobAddressUnaligned, alignedSize));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));
    ASSERT_FALSE(zeGraphExt->isBlobDataImported(graphDescriptor));
}

TEST_P(ZeroGraphTest, SetUnalignedSizeBlob) {
    // create blob -> compile model first
    size_t alignedSize;
    size_t unalignedSize;
    {
        // use local zeGraphExt;
        auto localZeGraphExt = std::make_shared<ZeGraphExtWrappers>(zeroInitStruct);
        GraphDescriptor localGraphDescriptor;
        serializeIR();
        OV_ASSERT_NO_THROW(localGraphDescriptor =
                               localZeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache()));
        const uint8_t* blobPtr = nullptr;
        std::vector<uint8_t> blobVec;  // plugin needs to keep a copy of the blob for older drivers
        size_t blobSize = 0;
        OV_ASSERT_NO_THROW(localZeGraphExt->getGraphBinary(localGraphDescriptor, blobVec, blobPtr, blobSize));

        alignedSize = calculate_size_with_alignment_padding(blobSize, ::utils::STANDARD_PAGE_SIZE);
        unalignedSize = alignedSize + 16;
        blob = ::operator new(unalignedSize, std::align_val_t(::utils::STANDARD_PAGE_SIZE));
        std::memcpy(blob, blobPtr, blobSize);
        localZeGraphExt->destroyGraph(localGraphDescriptor);
    }

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(blob, unalignedSize));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));

    ASSERT_FALSE(zeGraphExt->isBlobDataImported(graphDescriptor));
}

TEST_P(ZeroGraphTest, SetAlignedBlob) {
    // create blob -> compile model first
    size_t alignedSize = 0;
    OV_ASSERT_NO_THROW(alignedSize = make_blob());

    OV_ASSERT_NO_THROW(graphDescriptor = zeGraphExt->getGraphDescriptor(blob, alignedSize));
    OV_ASSERT_NO_THROW(zeGraphExt->initializeGraph(graphDescriptor));
    if (zeroInitStruct->getGraphDdiTable().version() >= ZE_MAKE_VERSION(1, 13) &&
        zeroInitStruct->isExternalMemoryStandardAllocationSupported()) {
        ASSERT_TRUE(zeGraphExt->isBlobDataImported(graphDescriptor));
    } else {
        ASSERT_FALSE(zeGraphExt->isBlobDataImported(graphDescriptor));
    }
}

#ifdef _WIN32
TEST_P(ZeroGraphTest, CheckNoThrowOnUnsupportedFeature) {
    if (zeroInitStruct->getGraphDdiTable().version() >= ZE_MAKE_VERSION(1, 11)) {
        // Driver shall return NO_THROW_ON_UNSUPPORTED_FEATURE as supported to go further here
        if (zeroInitStruct->getGraphDdiTable().pfnCompilerIsOptionSupported(zeroInitStruct->getDevice(),
                                                                            ZE_NPU_DRIVER_OPTIONS,
                                                                            "NO_THROW_ON_UNSUPPORTED_FEATURE",
                                                                            nullptr) != ZE_RESULT_SUCCESS) {
            ADD_FAILURE() << "NO_THROW_ON_UNSUPPORTED_FEATURE shall be supported.";
        }
    }
}
#endif

TEST_P(ZeroGraphTest, DontDestroyZeroGraphWhenZeroContextIsDestroyed) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    std::string logs;
    std::mutex logsMutex;

    std::function<void(std::string_view)> logCb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logsMutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    auto localZeroInitStruct = std::make_shared<::intel_npu::ZeroInitStructsHolder>();

    {
        utils::LogCallbackGuard log_callback_guard(logCb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::WARNING);

        auto localZeroGraphExt = std::make_shared<ZeGraphExtWrappers>(localZeroInitStruct);
        serializeIR();
        GraphDescriptor localGraphDescriptor;
        OV_ASSERT_NO_THROW(localGraphDescriptor = localZeroGraphExt->getGraphDescriptor(serializedIR, ""));
        OV_ASSERT_NO_THROW(localZeroGraphExt->initializeGraph(localGraphDescriptor));

        ::intel_npu::ZeroInitStructsHolder::destroyContextForInstance(localZeroInitStruct);

        try {
            localZeroGraphExt->destroyGraph(localGraphDescriptor);
        } catch (const std::exception& ex) {
            ASSERT_FALSE(true) << ex.what();
        }
    }
    ASSERT_NE(logs.find("Context or graph is null while trying to destroy graph."), std::string::npos);
    ASSERT_EQ(logs.find("failed to destroy graph handle"), std::string::npos);
}

using IsOptionSupported = ZeroGraphTest;

TEST_P(IsOptionSupported, GetCompilerSupportedOptions) {
    std::optional<std::string> compilerSupportedOptions;
    OV_ASSERT_NO_THROW(compilerSupportedOptions = zeGraphExt->getCompilerSupportedOptions());
    if (zeroInitStruct->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 11)) {
        ASSERT_FALSE(compilerSupportedOptions.has_value());
    } else {
        ASSERT_TRUE(compilerSupportedOptions.has_value());
    }
}

TEST_P(IsOptionSupported, PropertyNotSupportedByDriver) {
    std::optional<bool> isOptionSupportedResult;
    OV_ASSERT_NO_THROW(isOptionSupportedResult = zeGraphExt->isOptionSupported("FAKE_OPTION"));
    if (zeroInitStruct->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 11)) {
        ASSERT_FALSE(isOptionSupportedResult.has_value());
    } else {
        ASSERT_TRUE(isOptionSupportedResult.has_value());
        ASSERT_FALSE(isOptionSupportedResult.value());
    }
}

TEST_P(IsOptionSupported, PropertySupportedByDriver) {
    std::optional<bool> isOptionSupportedResult;
    OV_ASSERT_NO_THROW(isOptionSupportedResult = zeGraphExt->isOptionSupported("PERFORMANCE_HINT"));
    if (zeroInitStruct->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 11)) {
        ASSERT_FALSE(isOptionSupportedResult.has_value());
    } else {
        ASSERT_TRUE(isOptionSupportedResult.has_value());
        ASSERT_TRUE(isOptionSupportedResult.value());
    }
}

using EncryptionCallbacks = ZeroGraphTest;

TEST_P(EncryptionCallbacks, EncryptionCallbacksSetSecureCompileFlag) {
    auto localZeGraphExt = std::make_shared<ZeGraphExtWrappers>(zeroInitStruct);
    serializeIR();
    if (zeroInitStruct->getGraphDdiTable().version() < ZE_MAKE_VERSION(1, 17)) {
        OV_EXPECT_THROW(
            localZeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache(), /* secureCompile = */ true),
            ov::Exception,
            testing::HasSubstr(
                "Secure compilation was requested, but the current driver version does not support it."));
    } else {
        OV_ASSERT_NO_THROW(
            localZeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache(), /* secureCompile = */ true));
    }
}

// Exercises Graph::set_qos and Graph::get_qos_info directly. get_qos_info queries the command queue used for execution,
// so it requires an initialized graph; the plugin initializes a deferred graph before querying QOS_INFO.
class ZeroGraphQosTest : public ZeroGraphTest {
protected:
    void SetUp() override {
        ZeroGraphTest::SetUp();
        if (IsSkipped()) {
            return;
        }
        if (!zeroInitStruct->isCommandQueueQosSupported()) {
            GTEST_SKIP() << "The QoS feature is not supported by the current driver.\n";
        }
        serializeIR();
    }

    // The Graph takes ownership of its descriptor and destroys it, so each graph gets its own one.
    std::shared_ptr<Graph> createGraph() {
        auto localGraphDescriptor = zeGraphExt->getGraphDescriptor(serializedIR, "", bypassUmdCache());
        auto metadata = zeGraphExt->getNetworkMeta(localGraphDescriptor);
        return std::make_shared<Graph>(zeGraphExt,
                                       zeroInitStruct,
                                       localGraphDescriptor,
                                       std::move(metadata),
                                       std::nullopt);
    }

    static Config createConfig(bool sharedCommonQueue, std::optional<ov::QoS> qos = std::nullopt) {
        auto options = std::make_shared<OptionsDesc>();
        options->add<MODEL_PRIORITY>();
        options->add<WORKLOAD_TYPE>();
        options->add<QOS>();
        options->add<TURBO>();
        options->add<RUN_INFERENCES_SEQUENTIALLY>();
        options->add<SHARED_COMMON_QUEUE>();
        options->add<PERF_COUNT>();

        Config config(options);
        config.update({{ov::intel_npu::shared_common_queue.name(), sharedCommonQueue ? "YES" : "NO"}});
        if (qos.has_value()) {
            config.update({{ov::qos.name(), ov::Any(qos.value()).as<std::string>()}});
        }
        return config;
    }

    // The effective level may be adjusted by the driver/OS based on other properties, so only check that it is
    // reported as requested by the user. The requested level itself is checked on the command queue descriptor.
    static void expectRequestedQos(const ov::QoSInfo& qosInfo) {
        EXPECT_NE(qosInfo.level, ov::QoS::DEFAULT) << "The effective level is never DEFAULT";
        EXPECT_TRUE(qosInfo.is_overridden);
    }

    static void expectDescriptorQos(const std::shared_ptr<Graph>& graph, ze_command_queue_qos_ext_t expectedQos) {
        auto desc = graph->get_command_queue_desc();
        ASSERT_TRUE(desc.qos().has_value());
        EXPECT_EQ(desc.qos().value(), expectedQos);
    }

    static void expectDriverDefaultQos(const ov::QoSInfo& qosInfo) {
        EXPECT_NE(qosInfo.level, ov::QoS::DEFAULT) << "The effective level is never DEFAULT";
        EXPECT_FALSE(qosInfo.is_overridden);
    }
};

TEST_P(ZeroGraphQosTest, GetQosInfoBeforeInitializeThrows) {
    auto graph = createGraph();
    ASSERT_FALSE(graph->init_completed());

    OV_EXPECT_THROW(std::ignore = graph->get_qos_info(),
                    ov::Exception,
                    testing::HasSubstr("only after the graph is initialized"));

    // The graph itself doesn't initialize as a side effect; the plugin initializes it before querying.
    ASSERT_FALSE(graph->init_completed());
}

TEST_P(ZeroGraphQosTest, SetQosBeforeInitializeUpdatesTheCommandQueueDescriptor) {
    auto graph = createGraph();

    OV_ASSERT_NO_THROW(graph->set_qos(ov::QoS::LOW));
    auto desc = graph->get_command_queue_desc();
    ASSERT_TRUE(desc.qos().has_value());
    EXPECT_EQ(desc.qos().value(), ZE_COMMAND_QUEUE_QOS_EXT_LOW);

    OV_ASSERT_NO_THROW(graph->set_qos(ov::QoS::DEFAULT));
    desc = graph->get_command_queue_desc();
    ASSERT_TRUE(desc.qos().has_value());
    EXPECT_EQ(desc.qos().value(), ZE_COMMAND_QUEUE_QOS_EXT_DEFAULT);

    ASSERT_FALSE(graph->init_completed());
}

TEST_P(ZeroGraphQosTest, InitializeAppliesTheConfiguredQos) {
    for (bool sharedCommonQueue : {true, false}) {
        auto graph = createGraph();
        OV_ASSERT_NO_THROW(graph->initialize(createConfig(sharedCommonQueue, ov::QoS::HIGH)));
        ASSERT_TRUE(graph->init_completed());

        expectDescriptorQos(graph, ZE_COMMAND_QUEUE_QOS_EXT_HIGH);
        EXPECT_EQ(graph->get_command_queue_desc().sharedCommonQueue(), sharedCommonQueue);

        ov::QoSInfo qosInfo{};
        OV_ASSERT_NO_THROW(qosInfo = graph->get_qos_info());
        expectRequestedQos(qosInfo);
        expectDescriptorQos(graph, ZE_COMMAND_QUEUE_QOS_EXT_HIGH);
    }
}

TEST_P(ZeroGraphQosTest, InitializeWithoutQosUsesTheDriverDefault) {
    for (bool sharedCommonQueue : {true, false}) {
        auto graph = createGraph();
        OV_ASSERT_NO_THROW(graph->initialize(createConfig(sharedCommonQueue)));

        EXPECT_FALSE(graph->get_command_queue_desc().qos().has_value());

        ov::QoSInfo qosInfo{};
        OV_ASSERT_NO_THROW(qosInfo = graph->get_qos_info());
        expectDriverDefaultQos(qosInfo);
    }
}

TEST_P(ZeroGraphQosTest, SetQosAfterInitializeIsReportedByGetQosInfo) {
    for (bool sharedCommonQueue : {true, false}) {
        auto graph = createGraph();
        OV_ASSERT_NO_THROW(graph->initialize(createConfig(sharedCommonQueue)));

        for (auto level : {ov::QoS::HIGH, ov::QoS::MEDIUM, ov::QoS::LOW, ov::QoS::UTILITY, ov::QoS::ECO}) {
            OV_ASSERT_NO_THROW(graph->set_qos(level));

            ov::QoSInfo qosInfo{};
            OV_ASSERT_NO_THROW(qosInfo = graph->get_qos_info());
            expectRequestedQos(qosInfo);
        }

        OV_ASSERT_NO_THROW(graph->set_qos(ov::QoS::DEFAULT));
        ov::QoSInfo qosInfo{};
        OV_ASSERT_NO_THROW(qosInfo = graph->get_qos_info());
        expectDriverDefaultQos(qosInfo);
    }
}

TEST_P(ZeroGraphQosTest, QosSetBeforeInitializeIsReplacedByTheInitializationConfig) {
    for (bool sharedCommonQueue : {true, false}) {
        auto graph = createGraph();
        OV_ASSERT_NO_THROW(graph->set_qos(ov::QoS::LOW));

        // The plugin keeps its configuration in sync with set_qos, so initialize always receives the latest level.
        OV_ASSERT_NO_THROW(graph->initialize(createConfig(sharedCommonQueue, ov::QoS::UTILITY)));

        ov::QoSInfo qosInfo{};
        OV_ASSERT_NO_THROW(qosInfo = graph->get_qos_info());
        expectRequestedQos(qosInfo);
        expectDescriptorQos(graph, ZE_COMMAND_QUEUE_QOS_EXT_UTILITY);
    }
}

TEST_P(ZeroGraphQosTest, QosOfOneGraphDoesNotAffectAnother) {
    for (bool sharedCommonQueue : {true, false}) {
        auto graph = createGraph();
        auto otherGraph = createGraph();
        OV_ASSERT_NO_THROW(graph->initialize(createConfig(sharedCommonQueue)));
        OV_ASSERT_NO_THROW(otherGraph->initialize(createConfig(sharedCommonQueue)));

        OV_ASSERT_NO_THROW(graph->set_qos(ov::QoS::ECO));

        expectRequestedQos(graph->get_qos_info());
        expectDriverDefaultQos(otherGraph->get_qos_info());
    }
}

TEST_P(ZeroGraphQosTest, ModelPriorityChangeAfterInitializeKeepsQos) {
    // When shared common queue is disabled, set_qos applies the level directly on the existing queue. If the driver
    // can't change the priority of an existing queue, set_model_priority recreates the queue from the descriptor,
    // and that level is lost. The plugin assumes this path is never taken when QoS is supported.
    ASSERT_TRUE(zeroInitStruct->isCommandQueueSetPrioritySupported())
        << "QoS is supported, but changing the priority of an existing queue is not. Graph::set_model_priority "
           "would recreate the queue and lose the QoS level.";

    // The effective QoS level may be adjusted by the driver/OS based on other properties, so only check that the
    // level requested by the user is still reported as overridden.
    for (bool sharedCommonQueue : {true, false}) {
        auto graph = createGraph();
        OV_ASSERT_NO_THROW(graph->initialize(createConfig(sharedCommonQueue)));

        // QoS first, then priority.
        OV_ASSERT_NO_THROW(graph->set_qos(ov::QoS::ECO));
        for (auto priority : {ov::hint::Priority::HIGH, ov::hint::Priority::LOW, ov::hint::Priority::MEDIUM}) {
            OV_ASSERT_NO_THROW(graph->set_model_priority(priority));
            EXPECT_TRUE(graph->get_qos_info().is_overridden)
                << "sharedCommonQueue=" << sharedCommonQueue << " priority=" << priority;
        }

        // Priority first, then QoS, then priority again.
        OV_ASSERT_NO_THROW(graph->set_model_priority(ov::hint::Priority::HIGH));
        OV_ASSERT_NO_THROW(graph->set_qos(ov::QoS::UTILITY));
        EXPECT_TRUE(graph->get_qos_info().is_overridden) << "sharedCommonQueue=" << sharedCommonQueue;
        OV_ASSERT_NO_THROW(graph->set_model_priority(ov::hint::Priority::LOW));
        EXPECT_TRUE(graph->get_qos_info().is_overridden) << "sharedCommonQueue=" << sharedCommonQueue;
    }
}

}  // namespace ov::test::behavior

namespace {
const std::vector<ov::AnyMap> configsGraphCompilationTests = {{},
                                                              {ov::cache_dir("test")},
                                                              {ov::intel_npu::bypass_umd_caching(true)}};

// tested versions interval is [1.5, TARGET]: the header may be newer than what the plugin asks the driver for
auto graphExtVersions =
    ::testing::Range(ZE_MAKE_VERSION(1, 5), static_cast<int>(::intel_npu::ZeroTargetVersions{}.graphNpuExtVersion) + 1);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ZeroGraphCompilationTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configsGraphCompilationTests),
                                            graphExtVersions),
                         ZeroGraphTest::getTestCaseName);

const std::vector<ov::AnyMap> emptyConfigsTests = {{}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ZeroGraphTest,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(emptyConfigsTests),
                                            graphExtVersions),
                         ZeroGraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         IsOptionSupported,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(emptyConfigsTests),
                                            graphExtVersions),
                         ZeroGraphTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         EncryptionCallbacks,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(emptyConfigsTests),
                                            graphExtVersions),
                         ZeroGraphTest::getTestCaseName);

// QoS handling does not depend on the graph extension version, so only the current one is used.
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ZeroGraphQosTest,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(emptyConfigsTests),
                                            ::testing::Values(ZE_GRAPH_EXT_VERSION_CURRENT)),
                         ZeroGraphTest::getTestCaseName);

// Graph ext 1.19 is the reference, so only 1.22 is tested
INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ZeroGraphMetadataTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(emptyConfigsTests),
                                            ::testing::Values(ZE_GRAPH_EXT_VERSION_1_22)),
                         ZeroGraphTest::getTestCaseName);

}  // namespace
