// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_profiling.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "npu/utils/zero_stubs.hpp"
#include "openvino/core/except.hpp"

// ---- the pool, the query and the infer profiling ----
//
// The pool and the query call the functions of the profiling table of the driver, which the tests fill with their own,
// so they need no loader. The infer profiling calls level zero through the ZeroApi instance, these tests skip when the
// loader is not on the machine.

namespace {

using ::intel_npu::zeroProfiling::NpuInferProfiling;
using ::intel_npu::zeroProfiling::ProfilingPool;
using ::intel_npu::zeroProfiling::ProfilingQuery;
using ::zero_stubs::StubContext;
using ::zero_stubs::StubDevice;
using ::zero_stubs::StubDriver;
using ::zero_stubs::ZeroApiOverride;

const auto kGraphHandle = reinterpret_cast<ze_graph_handle_t>(0xB1);
const auto kPoolHandle = reinterpret_cast<ze_graph_profiling_pool_handle_t>(0xB2);
const auto kQueryHandle = reinterpret_cast<ze_graph_profiling_query_handle_t>(0xB3);
constexpr uint32_t kRawSize = 3;

struct ProfilingApiState {
    int poolCreateCalls = 0;
    ze_graph_handle_t poolGraph = nullptr;
    uint32_t poolCount = 0;
    ze_result_t poolCreateResult = ZE_RESULT_SUCCESS;
    ze_graph_profiling_pool_handle_t poolCreateHandle = kPoolHandle;
    int poolDestroyCalls = 0;
    ze_graph_profiling_pool_handle_t destroyedPool = nullptr;
    ze_result_t poolDestroyResult = ZE_RESULT_SUCCESS;
    bool throwOnPoolDestroy = false;

    int queryCreateCalls = 0;
    ze_graph_profiling_pool_handle_t queryPool = nullptr;
    uint32_t queryIndex = 0;
    int queryDestroyCalls = 0;
    ze_graph_profiling_query_handle_t destroyedQuery = nullptr;
    ze_result_t queryDestroyResult = ZE_RESULT_SUCCESS;
    bool throwOnQueryDestroy = false;
    bool poolAliveWhenQueryDestroyed = false;
    int poolDestroyCallsWhenQueryDestroyed = 0;

    int getDataCalls = 0;
    std::vector<ze_graph_profiling_type_t> getDataTypes;
    ze_result_t getDataResult = ZE_RESULT_SUCCESS;

    int propertiesCalls = 0;
    ze_device_handle_t propertiesDevice = nullptr;
    uint32_t propertiesVersion = ZE_PROFILING_DATA_EXT_VERSION_CURRENT;
};

ProfilingApiState gProf;

ze_result_t ZE_APICALL stubPoolCreate(ze_graph_handle_t graph, uint32_t count, ze_graph_profiling_pool_handle_t* pool) {
    ++gProf.poolCreateCalls;
    gProf.poolGraph = graph;
    gProf.poolCount = count;
    *pool = gProf.poolCreateHandle;
    return gProf.poolCreateResult;
}

ze_result_t ZE_APICALL stubPoolDestroy(ze_graph_profiling_pool_handle_t pool) {
    ++gProf.poolDestroyCalls;
    gProf.destroyedPool = pool;
    if (gProf.throwOnPoolDestroy) {
        throw std::runtime_error("synthetic failure of the pool destroy");
    }
    return gProf.poolDestroyResult;
}

ze_result_t ZE_APICALL stubQueryCreate(ze_graph_profiling_pool_handle_t pool,
                                       uint32_t index,
                                       ze_graph_profiling_query_handle_t* query) {
    ++gProf.queryCreateCalls;
    gProf.queryPool = pool;
    gProf.queryIndex = index;
    *query = kQueryHandle;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stubQueryDestroy(ze_graph_profiling_query_handle_t query) {
    ++gProf.queryDestroyCalls;
    gProf.destroyedQuery = query;
    gProf.poolDestroyCallsWhenQueryDestroyed = gProf.poolDestroyCalls;
    if (gProf.throwOnQueryDestroy) {
        throw std::runtime_error("synthetic failure of the query destroy");
    }
    return gProf.queryDestroyResult;
}

ze_result_t ZE_APICALL stubQueryGetData(ze_graph_profiling_query_handle_t,
                                        ze_graph_profiling_type_t type,
                                        uint32_t* size,
                                        uint8_t* data) {
    ++gProf.getDataCalls;
    gProf.getDataTypes.push_back(type);
    if (gProf.getDataResult != ZE_RESULT_SUCCESS) {
        return gProf.getDataResult;
    }
    if (type != ZE_GRAPH_PROFILING_RAW) {
        // the layer and the task data are empty, only the raw data has bytes
        if (data == nullptr) {
            *size = 0;
        }
        return ZE_RESULT_SUCCESS;
    }
    if (data == nullptr) {
        *size = kRawSize;
    } else {
        for (uint32_t i = 0; i < *size; ++i) {
            data[i] = static_cast<uint8_t>(10 + i);
        }
    }
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stubDeviceGetProfilingDataProperties(ze_device_handle_t device,
                                                            ze_device_profiling_data_properties_t* properties) {
    ++gProf.propertiesCalls;
    gProf.propertiesDevice = device;
    properties->extensionVersion = static_cast<ze_profiling_data_ext_version_t>(gProf.propertiesVersion);
    return ZE_RESULT_SUCCESS;
}

class ZeroProfilingObjectsTest : public ::testing::Test {
protected:
    void SetUp() override {
        gProf = ProfilingApiState{};
        setTable(ZE_PROFILING_DATA_EXT_VERSION_1_0);
        device = std::make_shared<StubDevice>(driver);
        context = std::make_shared<StubContext>(driver);
    }

    void setTable(uint32_t version) {
        ze_graph_profiling_dditable_ext_t impl = {};
        impl.pfnProfilingPoolCreate = &stubPoolCreate;
        impl.pfnProfilingPoolDestroy = &stubPoolDestroy;
        impl.pfnProfilingQueryCreate = &stubQueryCreate;
        impl.pfnProfilingQueryDestroy = &stubQueryDestroy;
        impl.pfnProfilingQueryGetData = &stubQueryGetData;
        impl.pfnDeviceGetProfilingDataProperties = &stubDeviceGetProfilingDataProperties;
        driver->setProfilingTable(impl, version);
    }

    std::shared_ptr<ProfilingPool> makePool() {
        return std::make_shared<ProfilingPool>(context, driver->getExtTables()->getProfilingExt(), kGraphHandle, 4);
    }

    // a query made from a pool the driver gave
    std::unique_ptr<ProfilingQuery> makeQuery(uint32_t index = 0) {
        auto query = std::make_unique<ProfilingQuery>(context, device, index);
        auto pool = makePool();
        EXPECT_TRUE(pool->create());
        query->create(pool);
        return query;
    }

    std::shared_ptr<StubDriver> driver = std::make_shared<StubDriver>(false);
    std::shared_ptr<StubDevice> device;
    std::shared_ptr<StubContext> context;
};

TEST_F(ZeroProfilingObjectsTest, PoolIsCreatedOnTheGraphWithTheRequestedNumberOfSlots) {
    const auto pool = makePool();

    EXPECT_TRUE(pool->create());

    EXPECT_EQ(gProf.poolCreateCalls, 1);
    EXPECT_EQ(gProf.poolGraph, kGraphHandle);
    EXPECT_EQ(gProf.poolCount, 4u);
    EXPECT_EQ(pool->_handle, kPoolHandle);
}

TEST_F(ZeroProfilingObjectsTest, PoolIsNotCreatedWhenTheDriverHasNoProfilingExtension) {
    setTable(0);
    const auto pool = makePool();

    EXPECT_FALSE(pool->create());

    EXPECT_EQ(gProf.poolCreateCalls, 0);
    EXPECT_EQ(pool->_handle, nullptr);
}

TEST_F(ZeroProfilingObjectsTest, PoolReportsFailureWhenTheDriverFailsToCreateIt) {
    gProf.poolCreateResult = ZE_RESULT_ERROR_UNKNOWN;
    const auto pool = makePool();

    EXPECT_FALSE(pool->create());
}

TEST_F(ZeroProfilingObjectsTest, PoolReportsFailureWhenTheDriverGivesNoHandle) {
    gProf.poolCreateHandle = nullptr;
    const auto pool = makePool();

    EXPECT_FALSE(pool->create());
}

TEST_F(ZeroProfilingObjectsTest, PoolIsDestroyedOnlyWhenItWasCreated) {
    {
        const auto notCreated = makePool();
    }
    EXPECT_EQ(gProf.poolDestroyCalls, 0);

    {
        const auto pool = makePool();
        ASSERT_TRUE(pool->create());
    }
    EXPECT_EQ(gProf.poolDestroyCalls, 1);
    EXPECT_EQ(gProf.destroyedPool, kPoolHandle);
}

TEST_F(ZeroProfilingObjectsTest, PoolDestructorDoesNotThrowWhenTheDriverFailsToDestroyIt) {
    auto pool = makePool();
    ASSERT_TRUE(pool->create());
    gProf.poolDestroyResult = ZE_RESULT_ERROR_UNKNOWN;

    EXPECT_NO_THROW(pool.reset());
    EXPECT_EQ(gProf.poolDestroyCalls, 1);
}

TEST_F(ZeroProfilingObjectsTest, PoolDestructorDoesNotThrowWhenTheDestroyFunctionThrows) {
    auto pool = makePool();
    ASSERT_TRUE(pool->create());
    gProf.throwOnPoolDestroy = true;

    EXPECT_NO_THROW(pool.reset());
    EXPECT_EQ(gProf.poolDestroyCalls, 1);
}

TEST_F(ZeroProfilingObjectsTest, QueryDestructorDoesNotThrowWhenTheDriverFailsToDestroyIt) {
    auto query = makeQuery();
    gProf.queryDestroyResult = ZE_RESULT_ERROR_UNKNOWN;

    EXPECT_NO_THROW(query.reset());
    EXPECT_EQ(gProf.queryDestroyCalls, 1);
    // the pool the query kept alive is still destroyed
    EXPECT_EQ(gProf.poolDestroyCalls, 1);
}

TEST_F(ZeroProfilingObjectsTest, QueryDestructorDoesNotThrowWhenTheDestroyFunctionThrows) {
    auto query = makeQuery();
    gProf.throwOnQueryDestroy = true;

    EXPECT_NO_THROW(query.reset());
    EXPECT_EQ(gProf.queryDestroyCalls, 1);
    EXPECT_EQ(gProf.poolDestroyCalls, 1);
}

TEST_F(ZeroProfilingObjectsTest, QueryIsCreatedFromTheSlotOfThePool) {
    const auto pool = makePool();
    ASSERT_TRUE(pool->create());
    ProfilingQuery query(context, device, 2);

    query.create(pool);

    EXPECT_EQ(gProf.queryCreateCalls, 1);
    EXPECT_EQ(gProf.queryPool, kPoolHandle);
    EXPECT_EQ(gProf.queryIndex, 2u);
    EXPECT_EQ(query.getHandle(), static_cast<void*>(kQueryHandle));
}

TEST_F(ZeroProfilingObjectsTest, QueryRefusesAMissingPool) {
    ProfilingQuery query(context, device, 0);

    OV_EXPECT_THROW_HAS_SUBSTRING(query.create(nullptr), ov::Exception, "profiling pool");
}

TEST_F(ZeroProfilingObjectsTest, QueryKeepsThePoolAliveUntilItIsDestroyed) {
    auto query = makeQuery();

    // the pool was given only to the query
    EXPECT_EQ(gProf.poolDestroyCalls, 0);

    query.reset();
    EXPECT_EQ(gProf.queryDestroyCalls, 1);
    EXPECT_EQ(gProf.destroyedQuery, kQueryHandle);
    // the query is destroyed first, and the pool after it
    EXPECT_EQ(gProf.poolDestroyCallsWhenQueryDestroyed, 0);
    EXPECT_EQ(gProf.poolDestroyCalls, 1);
}

TEST_F(ZeroProfilingObjectsTest, QueryThatWasNotCreatedIsNotDestroyed) {
    {
        const ProfilingQuery query(context, device, 0);
        EXPECT_EQ(query.getHandle(), nullptr);
    }

    EXPECT_EQ(gProf.queryDestroyCalls, 0);
}

TEST_F(ZeroProfilingObjectsTest, QueryAsksForTheSizeAndThenForTheRawData) {
    const auto query = makeQuery();

    const auto data = query->getData<uint8_t>();

    EXPECT_EQ(gProf.getDataCalls, 2);
    EXPECT_EQ(gProf.getDataTypes,
              (std::vector<ze_graph_profiling_type_t>{ZE_GRAPH_PROFILING_RAW, ZE_GRAPH_PROFILING_RAW}));
    EXPECT_EQ(data, (std::vector<uint8_t>{10, 11, 12}));
}

TEST_F(ZeroProfilingObjectsTest, QueryThrowsWhenTheDriverFailsToGiveTheData) {
    const auto query = makeQuery();
    gProf.getDataResult = ZE_RESULT_ERROR_UNKNOWN;

    EXPECT_ANY_THROW(query->getData<uint8_t>());
}

TEST_F(ZeroProfilingObjectsTest, QueryThatWasNotCreatedHasNoData) {
    const ProfilingQuery query(context, device, 0);

    EXPECT_TRUE(query.getData<uint8_t>().empty());
    EXPECT_EQ(gProf.getDataCalls, 0);
}

TEST_F(ZeroProfilingObjectsTest, LayerInfoIsRefusedForAQueryThatWasNotCreated) {
    const ProfilingQuery query(context, device, 0);

    OV_EXPECT_THROW_HAS_SUBSTRING(query.getLayerInfo(), ov::Exception, "No available profiling data.");
}

TEST_F(ZeroProfilingObjectsTest, LayerInfoChecksTheProfilingVersionOfTheDriverForTheDevice) {
    const auto query = makeQuery();

    EXPECT_NO_THROW(query->getLayerInfo());

    EXPECT_EQ(gProf.propertiesCalls, 1);
    EXPECT_EQ(gProf.propertiesDevice, static_cast<ze_device_handle_t>(device->getHandle()));
}

TEST_F(ZeroProfilingObjectsTest, LayerInfoIsRefusedWhenTheMajorVersionOfTheDriverDiffers) {
    const auto query = makeQuery();
    gProf.propertiesVersion = ZE_MAKE_VERSION((ZE_MAJOR_VERSION(ZE_PROFILING_DATA_EXT_VERSION_CURRENT) + 1), 0);

    OV_EXPECT_THROW_HAS_SUBSTRING(query->getLayerInfo(), ov::Exception, "Unsupported NPU driver.");
}

// ---- the infer profiling ----

constexpr uint64_t kTimerResolution = 1000000;  // one clock cycle is one microsecond

struct InferApiState {
    int propertiesCalls = 0;
    ze_device_handle_t propertiesDevice = nullptr;
    int allocCalls = 0;
    int failAllocOnCall = 0;  // the call that fails, 0 for none
    uint64_t timerResolution = kTimerResolution;
    ze_context_handle_t allocContext = nullptr;
    size_t allocSize = 0;
    size_t allocAlignment = 0;
    uint64_t buffers[2] = {};
    int freeCalls = 0;
    ze_context_handle_t freeContext = nullptr;
    std::vector<void*> freed;
};

InferApiState gInfer;

ze_result_t ZE_APICALL stubGetDeviceProperties(ze_device_handle_t device, ze_device_properties_t* properties) {
    ++gInfer.propertiesCalls;
    gInfer.propertiesDevice = device;
    properties->timerResolution = gInfer.timerResolution;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stubMemAllocHost(ze_context_handle_t context,
                                        const ze_host_mem_alloc_desc_t*,
                                        size_t size,
                                        size_t alignment,
                                        void** ptr) {
    const int call = ++gInfer.allocCalls;
    gInfer.allocContext = context;
    gInfer.allocSize = size;
    gInfer.allocAlignment = alignment;
    if (call == gInfer.failAllocOnCall) {
        return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    }
    *ptr = &gInfer.buffers[(call - 1) % 2];
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stubMemFree(ze_context_handle_t context, void* ptr) {
    ++gInfer.freeCalls;
    gInfer.freeContext = context;
    gInfer.freed.push_back(ptr);
    return ZE_RESULT_SUCCESS;
}

class ZeroInferProfilingTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!_api.available()) {
            GTEST_SKIP() << "The level zero loader is not available";
        }
        _api.replace(&intel_npu::ZeroApi::zeDeviceGetProperties, &stubGetDeviceProperties);
        _api.replace(&intel_npu::ZeroApi::zeMemAllocHost, &stubMemAllocHost);
        _api.replace(&intel_npu::ZeroApi::zeMemFree, &stubMemFree);
        gInfer = InferApiState{};

        driver = std::make_shared<StubDriver>(false);
        device = std::make_shared<StubDevice>(driver);
        context = std::make_shared<StubContext>(driver);
    }

    // the clock cycles of one inference, as the driver writes them in the buffers
    static void infer(NpuInferProfiling& profiling, uint64_t start, uint64_t end) {
        *static_cast<uint64_t*>(profiling.npu_ts_infer_start) = start;
        *static_cast<uint64_t*>(profiling.npu_ts_infer_end) = end;
        profiling.sampleNpuTimestamps();
    }

    std::shared_ptr<StubDriver> driver;
    std::shared_ptr<StubDevice> device;
    std::shared_ptr<StubContext> context;

private:
    ZeroApiOverride _api;
};

TEST_F(ZeroInferProfilingTest, ReadsTheTimerOfTheDeviceAndAllocatesTheTimestampBuffersOnTheContext) {
    const NpuInferProfiling profiling(context, device, ov::log::Level::ERR);

    EXPECT_EQ(gInfer.propertiesCalls, 1);
    EXPECT_EQ(gInfer.propertiesDevice, static_cast<ze_device_handle_t>(device->getHandle()));
    EXPECT_EQ(gInfer.allocCalls, 2);
    EXPECT_EQ(gInfer.allocContext, static_cast<ze_context_handle_t>(context->getHandle()));
    EXPECT_EQ(gInfer.allocSize, sizeof(uint64_t));
    EXPECT_EQ(gInfer.allocAlignment, 64u);
    EXPECT_NE(profiling.npu_ts_infer_start, profiling.npu_ts_infer_end);
}

TEST_F(ZeroInferProfilingTest, FreesTheTimestampBuffersOnTheContextWhenItIsDestroyed) {
    void* start = nullptr;
    void* end = nullptr;
    {
        const NpuInferProfiling profiling(context, device, ov::log::Level::ERR);
        start = profiling.npu_ts_infer_start;
        end = profiling.npu_ts_infer_end;
        EXPECT_EQ(gInfer.freeCalls, 0);
    }

    EXPECT_EQ(gInfer.freeCalls, 2);
    EXPECT_EQ(gInfer.freeContext, static_cast<ze_context_handle_t>(context->getHandle()));
    EXPECT_EQ(gInfer.freed, (std::vector<void*>{start, end}));
}

TEST_F(ZeroInferProfilingTest, FreesTheFirstBufferWhenTheSecondAllocationFails) {
    gInfer.failAllocOnCall = 2;

    EXPECT_ANY_THROW(NpuInferProfiling(context, device, ov::log::Level::WARNING));

    EXPECT_EQ(gInfer.allocCalls, 2);
    EXPECT_EQ(gInfer.freed, (std::vector<void*>{&gInfer.buffers[0]}));
}

TEST_F(ZeroInferProfilingTest, FreesNothingWhenTheFirstAllocationFails) {
    gInfer.failAllocOnCall = 1;

    EXPECT_ANY_THROW(NpuInferProfiling(context, device, ov::log::Level::WARNING));

    EXPECT_EQ(gInfer.freeCalls, 0);
}

TEST_F(ZeroInferProfilingTest, StatisticsAreRefusedWhenTheDeviceReportsNoTimerResolution) {
    gInfer.timerResolution = 0;
    NpuInferProfiling profiling(context, device, ov::log::Level::ERR);
    infer(profiling, 0, 100);

    OV_EXPECT_THROW_HAS_SUBSTRING(profiling.getNpuInferStatistics(), ov::Exception, "timer resolution of zero");
}

TEST_F(ZeroInferProfilingTest, HasNoStatisticsBeforeTheFirstInference) {
    const NpuInferProfiling profiling(context, device, ov::log::Level::ERR);

    EXPECT_TRUE(profiling.getNpuInferStatistics().empty());
}

TEST_F(ZeroInferProfilingTest, ReportsTheAverageTheMinimumAndTheMaximumOfTheInferences) {
    NpuInferProfiling profiling(context, device, ov::log::Level::ERR);

    infer(profiling, 100, 300);  // 200 us
    infer(profiling, 0, 100);    // 100 us
    infer(profiling, 0, 300);    // 300 us

    const auto statistics = profiling.getNpuInferStatistics();
    ASSERT_EQ(statistics.size(), 3u);
    EXPECT_EQ(statistics[0].node_name, "AVG");
    EXPECT_EQ(statistics[0].real_time, std::chrono::microseconds(200));
    EXPECT_EQ(statistics[1].node_name, "MIN");
    EXPECT_EQ(statistics[1].real_time, std::chrono::microseconds(100));
    EXPECT_EQ(statistics[2].node_name, "MAX");
    EXPECT_EQ(statistics[2].real_time, std::chrono::microseconds(300));
}

TEST_F(ZeroInferProfilingTest, ReportsEveryInferenceWhenTheLogLevelAsksForIt) {
    NpuInferProfiling profiling(context, device, ov::log::Level::WARNING);

    infer(profiling, 0, 100);
    infer(profiling, 0, 300);

    const auto statistics = profiling.getNpuInferStatistics();
    ASSERT_EQ(statistics.size(), 5u);
    EXPECT_EQ(statistics[0].node_name, "0");
    EXPECT_EQ(statistics[0].real_time, std::chrono::microseconds(100));
    EXPECT_EQ(statistics[1].node_name, "1");
    EXPECT_EQ(statistics[1].real_time, std::chrono::microseconds(300));
    EXPECT_EQ(statistics[2].node_name, "AVG");
}

}  // namespace
