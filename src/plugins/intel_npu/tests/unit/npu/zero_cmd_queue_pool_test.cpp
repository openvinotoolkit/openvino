// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_cmd_queue_pool.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"
#include "npu/utils/zero_stubs.hpp"

// The pool creates its queues through the ZeroApi instance. Like the wrapper tests, these tests put their own functions
// in the instance (and put the original ones back) and hand out a new made up handle for every queue, so a queue that
// is shared and a queue that is created again can be told apart. When the loader is not on the machine, these tests
// skip.

namespace {

using ::intel_npu::CommandQueue;
using ::intel_npu::CommandQueueDesc;
using ::intel_npu::ZeroCmdQueuePool;
using ::zero_stubs::StubContext;
using ::zero_stubs::StubDevice;
using ::zero_stubs::StubDriver;
using ::zero_stubs::ZeroApiOverride;

std::atomic<int> createCalls{0};
std::atomic<int> destroyCalls{0};
std::atomic<uintptr_t> nextHandle{0x1000};

ze_result_t ZE_APICALL stub_zeCommandQueueCreate(ze_context_handle_t,
                                                 ze_device_handle_t,
                                                 const ze_command_queue_desc_t*,
                                                 ze_command_queue_handle_t* queue) {
    ++createCalls;
    *queue = reinterpret_cast<ze_command_queue_handle_t>(nextHandle.fetch_add(1));
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandQueueDestroy(ze_command_queue_handle_t) {
    ++destroyCalls;
    return ZE_RESULT_SUCCESS;
}

CommandQueueDesc makeDesc(ze_command_queue_priority_t priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL) {
    return CommandQueueDesc{priority, std::nullopt, std::nullopt, 0, nullptr, true};
}

class ZeroCmdQueuePoolTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!_api.available()) {
            GTEST_SKIP() << "The level zero loader is not available";
        }

        _api.replace(&intel_npu::ZeroApi::zeCommandQueueCreate, &stub_zeCommandQueueCreate);
        _api.replace(&intel_npu::ZeroApi::zeCommandQueueDestroy, &stub_zeCommandQueueDestroy);
        createCalls = 0;
        destroyCalls = 0;

        driver = std::make_shared<StubDriver>(false);
        driver->setCommandQueueTable(nullptr, ZE_MAKE_VERSION(1, 0));
        device = std::make_shared<StubDevice>(driver);
        context = std::make_shared<StubContext>(driver);
    }

    std::shared_ptr<CommandQueue> getQueue(const CommandQueueDesc& desc) {
        return ZeroCmdQueuePool::getInstance().getCommandQueue(context, device, desc);
    }

    std::shared_ptr<StubDriver> driver;
    std::shared_ptr<StubDevice> device;
    std::shared_ptr<StubContext> context;

private:
    ZeroApiOverride _api;
};

}  // namespace

TEST_F(ZeroCmdQueuePoolTest, SameContextDeviceAndDescriptorGiveTheSameQueue) {
    const auto first = getQueue(makeDesc());
    const auto second = getQueue(makeDesc());

    EXPECT_EQ(first, second);
    EXPECT_EQ(createCalls, 1);
}

TEST_F(ZeroCmdQueuePoolTest, DifferentDescriptorsGiveDifferentQueues) {
    const auto normal = getQueue(makeDesc(ZE_COMMAND_QUEUE_PRIORITY_NORMAL));
    const auto high = getQueue(makeDesc(ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH));

    EXPECT_NE(normal, high);
    EXPECT_NE(normal->handle(), high->handle());
    EXPECT_EQ(createCalls, 2);
}

TEST_F(ZeroCmdQueuePoolTest, DifferentDevicesGiveDifferentQueues) {
    const auto first = getQueue(makeDesc());
    const auto otherDevice = std::make_shared<StubDevice>(driver);

    const auto second = ZeroCmdQueuePool::getInstance().getCommandQueue(context, otherDevice, makeDesc());

    EXPECT_NE(first, second);
    EXPECT_EQ(createCalls, 2);
}

TEST_F(ZeroCmdQueuePoolTest, DifferentContextsGiveDifferentQueues) {
    const auto first = getQueue(makeDesc());
    const auto otherContext = std::make_shared<StubContext>(driver);

    const auto second = ZeroCmdQueuePool::getInstance().getCommandQueue(otherContext, device, makeDesc());

    EXPECT_NE(first, second);
    EXPECT_EQ(createCalls, 2);
}

TEST_F(ZeroCmdQueuePoolTest, QueueIsDestroyedWithItsLastUserAndCreatedAgainWhenAskedFor) {
    auto first = getQueue(makeDesc());
    const auto firstHandle = first->handle();
    EXPECT_EQ(destroyCalls, 0);

    first.reset();
    EXPECT_EQ(destroyCalls, 1);

    const auto second = getQueue(makeDesc());
    EXPECT_EQ(createCalls, 2);
    EXPECT_NE(second->handle(), firstHandle);
}

TEST_F(ZeroCmdQueuePoolTest, QueueStaysAliveWhileAnyUserHoldsIt) {
    auto first = getQueue(makeDesc());
    const auto second = getQueue(makeDesc());

    first.reset();

    EXPECT_EQ(destroyCalls, 0);
    EXPECT_EQ(second->handle(), getQueue(makeDesc())->handle());
}

TEST_F(ZeroCmdQueuePoolTest, ConcurrentRequestsForTheSameKeyShareOneQueue) {
    constexpr size_t threadCount = 8;
    std::vector<std::shared_ptr<CommandQueue>> queues(threadCount);
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;

    for (size_t i = 0; i < threadCount; ++i) {
        threads.emplace_back([&, i] {
            while (!go) {
                std::this_thread::yield();
            }
            queues[i] = getQueue(makeDesc());
        });
    }
    go = true;
    for (auto& thread : threads) {
        thread.join();
    }

    for (const auto& queue : queues) {
        EXPECT_EQ(queue, queues.front());
    }
    EXPECT_EQ(createCalls, 1);
}
