// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_mem.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_context.hpp"
#include "npu/utils/zero_stubs.hpp"
#include "openvino/core/log.hpp"

// The memory is allocated and imported through a real ZeroContext, the level zero functions are the fake ones. When the
// loader is not on the machine the tests skip.

namespace {

using ::intel_npu::AllocationInfo;
using ::intel_npu::IContext;
using ::intel_npu::memory_purpose;
using ::intel_npu::ZeroMem;
using ::intel_npu::ZeroMemException;
using ::zero_stubs::FakeZeroMemory;
using ::zero_stubs::PageBuffer;

constexpr size_t kPage = PageBuffer::kPageSize;

// Collects what is logged while it is alive, at the given level.
class LogCapture {
public:
    explicit LogCapture(ov::log::Level level) : _previousLevel(::intel_npu::Logger::global().level()) {
        ::intel_npu::Logger::global().setLevel(level);
        _callback = [this](std::string_view message) {
            std::lock_guard<std::mutex> lock(_mutex);
            _logs.append(message);
            _logs.push_back('\n');
        };
        ov::util::set_log_callback(_callback);
    }
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;
    ~LogCapture() {
        ov::util::reset_log_callback();
        ::intel_npu::Logger::global().setLevel(_previousLevel);
    }

    bool contains(const std::string& text) {
        std::lock_guard<std::mutex> lock(_mutex);
        return _logs.find(text) != std::string::npos;
    }

private:
    ov::log::Level _previousLevel;
    std::function<void(std::string_view)> _callback;
    std::mutex _mutex;
    std::string _logs;
};

class ZeroMemTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!_api.available()) {
            GTEST_SKIP() << "The level zero loader is not available";
        }
        fake.install(_api);
        context = fake.makeContext();
    }

    FakeZeroMemory& fake = FakeZeroMemory::instance();
    zero_stubs::ZeroApiOverride _api;
    std::shared_ptr<IContext> context;
};

}  // namespace

TEST_F(ZeroMemTest, AllocationIsRoundedUpToTheAlignment) {
    const auto memory = context->allocateMemory(100, kPage);

    EXPECT_NE(memory->data(), nullptr);
    EXPECT_EQ(memory->size(), kPage);
    EXPECT_EQ(fake.liveAllocations(), 1u);
}

TEST_F(ZeroMemTest, AllocationOfNoBytesTakesOneAlignment) {
    const auto memory = context->allocateMemory(0, kPage);

    EXPECT_EQ(memory->size(), kPage);
}

TEST_F(ZeroMemTest, OnlyInputMemoryIsWriteCombined) {
    const auto output = context->allocateMemory(kPage, kPage, false);
    EXPECT_EQ(fake.lastAllocFlags, 0u);

    const auto input = context->allocateMemory(kPage, kPage, true);
    EXPECT_EQ(fake.lastAllocFlags, static_cast<uint32_t>(ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED));
}

TEST_F(ZeroMemTest, MemoryIsFreedWithTheLastReference) {
    auto memory = context->allocateMemory(kPage, kPage);
    auto copy = memory;

    memory = {};
    EXPECT_EQ(fake.freeCalls, 0);
    copy = {};
    EXPECT_EQ(fake.freeCalls, 1);
    EXPECT_EQ(fake.liveAllocations(), 0u);
}

TEST_F(ZeroMemTest, FailedAllocationThrows) {
    fake.allocResult = ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;

    EXPECT_THROW(context->allocateMemory(kPage, kPage), ov::Exception);
    EXPECT_EQ(fake.liveAllocations(), 0u);
}

TEST_F(ZeroMemTest, FailedFreeDoesNotThrow) {
    auto memory = context->allocateMemory(kPage, kPage);
    fake.freeResult = ZE_RESULT_ERROR_DEVICE_LOST;

    EXPECT_NO_THROW(memory = {});
}

TEST_F(ZeroMemTest, StandardAllocationIsImportedInPlace) {
    const PageBuffer buffer(2);

    auto memory = context->importStandardAllocation(true, buffer.page(0), 2 * kPage, true);

    EXPECT_EQ(memory->data(), buffer.page(0));
    EXPECT_EQ(memory->size(), 2 * kPage);
    EXPECT_EQ(fake.lastAllocFlags, static_cast<uint32_t>(ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED));
    memory = {};
    EXPECT_EQ(fake.freeCalls, 1);
}

TEST_F(ZeroMemTest, StandardAllocationImportNeedsTheSupportOfTheDevice) {
    const PageBuffer buffer(1);

    EXPECT_THROW(context->importStandardAllocation(false, buffer.page(0), kPage), ZeroMemException);
    EXPECT_EQ(fake.allocCalls, 0);
}

TEST_F(ZeroMemTest, StandardAllocationImportNeedsAnAlignedAddressAndSize) {
    const PageBuffer buffer(2);

    EXPECT_THROW(context->importStandardAllocation(true, buffer.page(0) + 1, kPage), ZeroMemException);
    EXPECT_THROW(context->importStandardAllocation(true, buffer.page(0), kPage + 1), ZeroMemException);
    EXPECT_EQ(fake.allocCalls, 0);
}

TEST_F(ZeroMemTest, FailedImportThrowsTheMemoryException) {
    const PageBuffer buffer(1);
    fake.allocResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;

    EXPECT_THROW(context->importStandardAllocation(true, buffer.page(0), kPage), ZeroMemException);
}

TEST_F(ZeroMemTest, ImportWhichEndsInsideAnotherAllocationThrows) {
    const PageBuffer buffer(2);
    const auto upper = context->importStandardAllocation(true, buffer.page(1), kPage);

    EXPECT_THROW(context->importStandardAllocation(true, buffer.page(0), 2 * kPage), ZeroMemException);
}

TEST_F(ZeroMemTest, ImportAdjacentToAnotherAllocationIsAccepted) {
    const PageBuffer buffer(2);
    const auto upper = context->importStandardAllocation(true, buffer.page(1), kPage);

    const auto lower = context->importStandardAllocation(true, buffer.page(0), kPage);

    EXPECT_NE(lower, upper);
    EXPECT_EQ(fake.liveAllocations(), 2u);
}

TEST_F(ZeroMemTest, SharedMemoryImportNeedsTheSupportOfTheDeviceAndAHandle) {
    const auto handle = reinterpret_cast<const void*>(0x5);

    EXPECT_THROW(context->importSharedMemory(false, handle, kPage), ov::Exception);
    EXPECT_THROW(context->importSharedMemory(true, nullptr, kPage), ov::Exception);
    EXPECT_EQ(fake.allocCalls, 0);
}

TEST_F(ZeroMemTest, SharedMemoryIsImported) {
    auto memory = context->importSharedMemory(true, reinterpret_cast<const void*>(0x5), kPage);

    EXPECT_NE(memory->data(), nullptr);
    EXPECT_EQ(memory->size(), kPage);
    memory = {};
    EXPECT_EQ(fake.liveAllocations(), 0u);
}

TEST_F(ZeroMemTest, MemoryKeepsItsContextAlive) {
    auto memory = context->allocateMemory(kPage, kPage);

    context = {};
    EXPECT_EQ(fake.contextDestroyCalls, 0);

    memory = {};
    EXPECT_EQ(fake.freeCalls, 1);
    EXPECT_EQ(fake.contextDestroyCalls, 1);
}

TEST_F(ZeroMemTest, MemoryOfADestroyedContextIsNotFreed) {
    // the memory takes the log level when it is allocated
    LogCapture logs(ov::log::Level::WARNING);
    const auto zeroContext = fake.makeContext();
    auto memory = zeroContext->allocateMemory(kPage, kPage);
    zeroContext->destroy();

    EXPECT_NO_THROW(memory = {});

    EXPECT_EQ(fake.freeCalls, 0);
    EXPECT_TRUE(logs.contains("Context is null while trying to free memory with id"));
}

TEST_F(ZeroMemTest, AllocationAndFreeAreLogged) {
    LogCapture logs(ov::log::Level::INFO);
    auto memory =
        context->allocateMemory(kPage, kPage, true, AllocationInfo(memory_purpose::input, "port:my_input_port"));

    EXPECT_TRUE(logs.contains("purpose=input name=\"port:my_input_port\""));
    EXPECT_TRUE(logs.contains("type=host"));
    EXPECT_FALSE(logs.contains("free id="));

    memory = {};
    EXPECT_TRUE(logs.contains("free id="));
}

TEST_F(ZeroMemTest, AllocationWithoutInfoIsLoggedAsUnknown) {
    LogCapture logs(ov::log::Level::INFO);

    const auto memory = context->allocateMemory(kPage, kPage);

    EXPECT_TRUE(logs.contains("purpose=unknown name=\"other:-\""));
}

TEST_F(ZeroMemTest, ImportsAreLoggedWithTheirType) {
    const PageBuffer buffer(1);
    LogCapture logs(ov::log::Level::INFO);

    const auto standard = context->importStandardAllocation(true, buffer.page(0), kPage);
    const auto shared = context->importSharedMemory(true, reinterpret_cast<const void*>(0x5), kPage);

    EXPECT_TRUE(logs.contains("type=standard_import"));
    EXPECT_TRUE(logs.contains("type=shared_import"));
}

TEST_F(ZeroMemTest, NothingIsLoggedBelowTheInfoLevel) {
    LogCapture logs(ov::log::Level::WARNING);

    auto memory = context->allocateMemory(kPage, kPage);
    memory = {};

    EXPECT_FALSE(logs.contains("alloc id="));
    EXPECT_FALSE(logs.contains("free id="));
}
