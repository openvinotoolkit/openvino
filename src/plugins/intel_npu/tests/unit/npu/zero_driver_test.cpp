// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_driver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_context.hpp"
#include "intel_npu/utils/zero/zero_ext_tables.hpp"
#include "npu/utils/zero_stubs.hpp"

// ZeroDriver talks to level zero through the ZeroApi instance. The tests put their own functions in the instance (and
// put the original ones back), so the driver the plugin looks for, its extensions and the extension tables are all
// made up and no driver is needed. When the loader is not on the machine the tests skip.

namespace {

using ::intel_npu::ZeroDriver;
using ::intel_npu::ZeroTargetVersions;

const auto kDriverHandle = reinterpret_cast<ze_driver_handle_t>(0xD0);

// What the stubs answer and the tables they hand out.
struct ApiState {
    ze_api_version_t apiVersion = ZE_API_VERSION_1_18;
    std::vector<ze_driver_extension_properties_t> extensions;

    ze_graph_dditable_ext_t graphImpl = {};
    ze_command_queue_npu_dditable_ext_t commandQueueImpl = {};
    ze_graph_profiling_dditable_ext_t profilingImpl = {};
    ze_context_npu_dditable_ext_t contextImpl = {};

    uint64_t allocatedMemory = 111;
    uint64_t totalMemory = 222;
    uint32_t contextOptions = 0;
    int contextDestroyCalls = 0;
    ze_driver_handle_t contextDriver = nullptr;
};

ApiState g;

ze_driver_extension_properties_t makeExtension(const char* name, uint32_t version) {
    ze_driver_extension_properties_t property = {};
    std::strncpy(property.name, name, sizeof(property.name) - 1);
    property.version = version;
    return property;
}

ze_result_t ZE_APICALL stub_zeContextCreate(ze_driver_handle_t driver,
                                            const ze_context_desc_t*,
                                            ze_context_handle_t* context) {
    g.contextDriver = driver;
    *context = reinterpret_cast<ze_context_handle_t>(0xC0);
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeContextDestroy(ze_context_handle_t) {
    ++g.contextDestroyCalls;
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stubQueryContextMemory(ze_context_handle_t,
                                              ze_graph_memory_query_type_t,
                                              ze_graph_memory_query_t* query) {
    query->allocated = g.allocatedMemory;
    query->total = g.totalMemory;
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stubSetContextProperties(ze_context_handle_t, ze_context_properties_npu_ext_t* properties) {
    g.contextOptions = properties->options;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeInit(ze_init_flags_t) {
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zelGetLoaderVersion(zel_component_version_t*) {
    return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
}
ze_result_t ZE_APICALL stub_zelLoaderGetVersions(size_t*, zel_component_version_t*) {
    return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
}
ze_result_t ZE_APICALL stub_zeDriverGet(uint32_t* count, ze_driver_handle_t* drivers) {
    *count = 1;
    if (drivers != nullptr) {
        drivers[0] = kDriverHandle;
    }
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeDriverGetProperties(ze_driver_handle_t, ze_driver_properties_t* properties) {
    constexpr ze_driver_uuid_t npuUuid = ze_intel_npu_driver_uuid;
    properties->uuid = npuUuid;
    properties->driverVersion = 1;
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeDriverGetApiVersion(ze_driver_handle_t, ze_api_version_t* version) {
    *version = g.apiVersion;
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeDriverGetExtensionProperties(ze_driver_handle_t,
                                                           uint32_t* count,
                                                           ze_driver_extension_properties_t* properties) {
    *count = static_cast<uint32_t>(g.extensions.size());
    if (properties != nullptr) {
        std::copy(g.extensions.begin(), g.extensions.end(), properties);
    }
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeDriverGetExtensionFunctionAddress(ze_driver_handle_t, const char* name, void** address) {
    if (std::strcmp(name, ZE_GRAPH_EXT_NAME) == 0) {
        *address = &g.graphImpl;
    } else if (std::strcmp(name, ZE_COMMAND_QUEUE_NPU_EXT_NAME) == 0) {
        *address = &g.commandQueueImpl;
    } else if (std::strcmp(name, ZE_PROFILING_DATA_EXT_NAME) == 0) {
        *address = &g.profilingImpl;
    } else if (std::strcmp(name, ZE_CONTEXT_NPU_EXT_NAME) == 0) {
        *address = &g.contextImpl;
    } else {
        return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    }
    return ZE_RESULT_SUCCESS;
}

class ZeroDriverStubbedTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!_api.available()) {
            GTEST_SKIP() << "The level zero loader is not available";
        }

        _api.replace(&intel_npu::ZeroApi::zeInit, &stub_zeInit);
        _api.replace(&intel_npu::ZeroApi::zelGetLoaderVersion, &stub_zelGetLoaderVersion);
        _api.replace(&intel_npu::ZeroApi::zelLoaderGetVersions, &stub_zelLoaderGetVersions);
        _api.replace(&intel_npu::ZeroApi::zeDriverGet, &stub_zeDriverGet);
        _api.replace(&intel_npu::ZeroApi::zeDriverGetProperties, &stub_zeDriverGetProperties);
        _api.replace(&intel_npu::ZeroApi::zeDriverGetApiVersion, &stub_zeDriverGetApiVersion);
        _api.replace(&intel_npu::ZeroApi::zeDriverGetExtensionProperties, &stub_zeDriverGetExtensionProperties);
        _api.replace(&intel_npu::ZeroApi::zeDriverGetExtensionFunctionAddress,
                     &stub_zeDriverGetExtensionFunctionAddress);
        _api.replace(&intel_npu::ZeroApi::zeContextCreate, &stub_zeContextCreate);
        _api.replace(&intel_npu::ZeroApi::zeContextDestroy, &stub_zeContextDestroy);
        g = ApiState{};
        g.graphImpl.pfnQueryContextMemory = stubQueryContextMemory;
        g.contextImpl.pfnSetProperties = stubSetContextProperties;
        // an older driver: the graph extension is behind the one the plugin looks for, the context one is missing
        g.extensions = {makeExtension(ZE_GRAPH_EXT_NAME, ZE_MAKE_VERSION(1, 16)),
                        makeExtension(ZE_COMMAND_QUEUE_NPU_EXT_NAME, ZE_MAKE_VERSION(1, 0)),
                        makeExtension(ZE_PROFILING_DATA_EXT_NAME, ZE_MAKE_VERSION(1, 0))};
    }

    zero_stubs::ZeroApiOverride _api;
};

}  // namespace

TEST_F(ZeroDriverStubbedTest, TablesAreCreatedForTheExtensionsTheDriverHas) {
    const ZeroDriver driver;
    const auto tables = driver.getExtTables();

    ASSERT_NE(tables, nullptr);
    EXPECT_EQ(driver.getHandle(), static_cast<void*>(kDriverHandle));
    EXPECT_EQ(tables->getGraphExt()->getImpl(), &g.graphImpl);
    EXPECT_EQ(tables->getCommandQueueExt()->getImpl(), &g.commandQueueImpl);
    EXPECT_NE(tables->getProfilingExt(), nullptr);
}

TEST_F(ZeroDriverStubbedTest, TablesGetTheNegotiatedVersions) {
    const ZeroDriver driver;
    const auto tables = driver.getExtTables();

    // the driver is behind the plugin: the table has what the driver has
    EXPECT_EQ(tables->getGraphExt()->version(), ZE_MAKE_VERSION(1, 16));
    EXPECT_EQ(tables->getCommandQueueExt()->version(), ZE_MAKE_VERSION(1, 0));
    EXPECT_EQ(driver.getExtensionVersion(ZE_GRAPH_EXT_NAME), ZE_MAKE_VERSION(1, 16));
}

TEST_F(ZeroDriverStubbedTest, TablesFollowTheVersionsTheTestAsksFor) {
    g.extensions[0] = makeExtension(ZE_GRAPH_EXT_NAME, ZE_MAKE_VERSION(1, 19));
    ZeroTargetVersions targets;
    targets.graphNpuExtVersion = ZE_MAKE_VERSION(1, 11);

    const ZeroDriver driver(targets);

    // the driver is ahead of the plugin: the table has what the plugin asked for
    EXPECT_EQ(driver.getExtTables()->getGraphExt()->version(), ZE_MAKE_VERSION(1, 11));
}

TEST_F(ZeroDriverStubbedTest, MissingExtensionGetsATableWithVersionZero) {
    const ZeroDriver driver;

    EXPECT_FALSE(driver.isContextExtSupported());
    EXPECT_EQ(driver.getContextExt()->version(), 0u);
    EXPECT_TRUE(driver.isCommandQueueExtSupported());
}

TEST_F(ZeroDriverStubbedTest, DeviceSyncIsNotSupportedByTheFirstCommandQueueExtensionVersion) {
    const ZeroDriver driver;  // the default driver has command queue extension 1.0

    EXPECT_FALSE(driver.isCommandQueueDeviceSyncSupported());
}

TEST_F(ZeroDriverStubbedTest, DeviceSyncIsSupportedFromCommandQueueExtensionVersion1_1) {
    g.extensions[1] = makeExtension(ZE_COMMAND_QUEUE_NPU_EXT_NAME, ZE_MAKE_VERSION(1, 1));

    const ZeroDriver driver;

    EXPECT_TRUE(driver.isCommandQueueDeviceSyncSupported());
}

TEST_F(ZeroDriverStubbedTest, DeviceSyncIsNotSupportedWithoutTheCommandQueueExtension) {
    g.extensions.erase(g.extensions.begin() + 1);

    const ZeroDriver driver;

    EXPECT_FALSE(driver.isCommandQueueDeviceSyncSupported());
}

TEST_F(ZeroDriverStubbedTest, DeviceSyncIsNotSupportedWhenTheCommandQueueExtensionHasAnOlderMajorVersion) {
    g.extensions[1] = makeExtension(ZE_COMMAND_QUEUE_NPU_EXT_NAME, ZE_MAKE_VERSION(0, 9));
    // a driver ahead of the plugin is clamped to the version the plugin asks for, only an older major is rejected

    const ZeroDriver driver;

    EXPECT_FALSE(driver.isExtensionSupported(ZE_COMMAND_QUEUE_NPU_EXT_NAME));
    EXPECT_FALSE(driver.isCommandQueueDeviceSyncSupported());
}

TEST_F(ZeroDriverStubbedTest, MissingProfilingExtensionGetsATableWhoseFunctionsThrow) {
    g.extensions.pop_back();
    ASSERT_EQ(std::string(g.extensions.back().name), std::string(ZE_COMMAND_QUEUE_NPU_EXT_NAME));

    const ZeroDriver driver;
    const auto profiling = driver.getExtTables()->getProfilingExt();

    EXPECT_EQ(profiling->version(), 0u);
    EXPECT_FALSE(driver.isExtensionSupported(ZE_PROFILING_DATA_EXT_NAME));
    EXPECT_ANY_THROW(profiling->pfnProfilingPoolCreate(nullptr, 0u, nullptr));
    EXPECT_ANY_THROW(profiling->pfnProfilingQueryDestroy(nullptr));
}

TEST_F(ZeroDriverStubbedTest, TablesStayValidAfterTheDriverIsGone) {
    auto driver = std::make_unique<ZeroDriver>();
    const auto tables = driver->getExtTables();
    const auto graph = tables->getGraphExt();

    driver.reset();

    EXPECT_EQ(graph->version(), ZE_MAKE_VERSION(1, 16));
    EXPECT_EQ(tables->getCommandQueueExt()->version(), ZE_MAKE_VERSION(1, 0));
}

TEST_F(ZeroDriverStubbedTest, EachTableKeepsTheLoaderLoaded) {
    const auto loaderUsers = _api.useCount();
    std::shared_ptr<ze_graph_dditable_ext_curr_t> graph;
    {
        const ZeroDriver driver;
        graph = driver.getExtTables()->getGraphExt();
    }

    // only the graph table is left, and it still holds the loader
    EXPECT_GT(_api.useCount(), loaderUsers);
    graph.reset();
    EXPECT_EQ(_api.useCount(), loaderUsers);
}

TEST_F(ZeroDriverStubbedTest, EveryAskGivesTheSameTables) {
    const ZeroDriver driver;

    EXPECT_EQ(driver.getExtTables(), driver.getExtTables());
    EXPECT_EQ(driver.getExtTables()->getGraphExt(), driver.getExtTables()->getGraphExt());
}

TEST_F(ZeroDriverStubbedTest, MissingGraphExtensionIsRejected) {
    g.extensions.erase(g.extensions.begin());

    EXPECT_ANY_THROW(ZeroDriver());
}

TEST_F(ZeroDriverStubbedTest, DriverWithAnotherApiMajorVersionIsRejected) {
    g.apiVersion = static_cast<ze_api_version_t>(ZE_MAKE_VERSION(2, 0));

    EXPECT_ANY_THROW(ZeroDriver());
}

TEST_F(ZeroDriverStubbedTest, ContextIsCreatedOnTheDriverAndDestroyedWithIt) {
    g.extensions.push_back(makeExtension(ZE_CONTEXT_NPU_EXT_NAME, ZE_MAKE_VERSION(1, 0)));
    const auto driver = std::make_shared<ZeroDriver>();
    {
        const intel_npu::ZeroContext context(driver, driver->getContextExt());

        EXPECT_EQ(g.contextDriver, kDriverHandle);
        EXPECT_EQ(context.getHandle(), reinterpret_cast<void*>(0xC0));
        EXPECT_EQ(context.getDriver(), driver);
        EXPECT_EQ(g.contextDestroyCalls, 0);
    }

    EXPECT_EQ(g.contextDestroyCalls, 1);
}

TEST_F(ZeroDriverStubbedTest, ContextReadsTheMemorySizesThroughTheGraphTable) {
    const auto driver = std::make_shared<ZeroDriver>();
    const intel_npu::ZeroContext context(driver, driver->getContextExt());

    EXPECT_EQ(context.getAllocMemSize(), 111u);
    EXPECT_EQ(context.getTotalMemSize(), 222u);
}

TEST_F(ZeroDriverStubbedTest, ContextReportsTheLegacyMemoryLimitForAnOldGraphExtension) {
    g.extensions[0] = makeExtension(ZE_GRAPH_EXT_NAME, ZE_MAKE_VERSION(1, 5));
    const auto driver = std::make_shared<ZeroDriver>();
    const intel_npu::ZeroContext context(driver, driver->getContextExt());

    EXPECT_EQ(context.getTotalMemSize(), 2147483648u);
}

TEST_F(ZeroDriverStubbedTest, ContextSetsTheOptionsThroughTheContextTable) {
    g.extensions.push_back(makeExtension(ZE_CONTEXT_NPU_EXT_NAME, ZE_MAKE_VERSION(1, 0)));
    const auto driver = std::make_shared<ZeroDriver>();
    intel_npu::ZeroContext context(driver, driver->getContextExt());

    context.setOptions(0x5);
    EXPECT_EQ(g.contextOptions, 0x5u);

    context.setOptions(0x2);
    EXPECT_EQ(g.contextOptions, 0x7u);

    context.clearOptions(0x1);
    EXPECT_EQ(g.contextOptions, 0x6u);
}
