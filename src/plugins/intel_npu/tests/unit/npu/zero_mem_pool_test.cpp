// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_mem_pool.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <set>
#include <thread>
#include <vector>

#include "intel_npu/utils/zero/zero_context.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "npu/utils/zero_stubs.hpp"

// The pool is the one of a real ZeroContext, the level zero functions are the fake ones. When the loader is not on the
// machine the tests skip.

namespace {

using ::intel_npu::IContext;
using ::intel_npu::ZeroContext;
using ::intel_npu::ZeroMem;
using ::intel_npu::ZeroMemException;
using ::zero_stubs::FakeZeroMemory;
using ::zero_stubs::PageBuffer;

constexpr size_t kPage = PageBuffer::kPageSize;
constexpr size_t kThreads = 8;

// Runs the function on several threads which start together, and waits for all of them.
template <class Function>
void runConcurrently(size_t threadCount, const Function& function) {
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    for (size_t i = 0; i < threadCount; ++i) {
        threads.emplace_back([&, i] {
            while (!go) {
                std::this_thread::yield();
            }
            function(i);
        });
    }
    go = true;
    for (auto& thread : threads) {
        thread.join();
    }
}

class ZeroMemPoolTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!_api.available()) {
            GTEST_SKIP() << "The level zero loader is not available";
        }
        fake.install(_api);
        zeroContext = fake.makeContext();
        context = zeroContext;
    }

    size_t poolSize() const {
        return zeroContext->getZeroMemPool().mem_pool.size();
    }

    FakeZeroMemory& fake = FakeZeroMemory::instance();
    zero_stubs::ZeroApiOverride _api;
    std::shared_ptr<ZeroContext> zeroContext;
    std::shared_ptr<IContext> context;
};

}  // namespace

TEST_F(ZeroMemPoolTest, MemoryIsRegisteredWhileItIsUsed) {
    const PageBuffer buffer(1);
    auto allocated = context->allocateMemory(kPage, kPage);
    auto imported = context->importStandardAllocation(true, buffer.page(0), kPage);
    auto shared = context->importSharedMemory(true, reinterpret_cast<const void*>(0x5), kPage);
    EXPECT_EQ(poolSize(), 3u);

    allocated = {};
    EXPECT_EQ(poolSize(), 2u);
    imported = {};
    shared = {};
    EXPECT_EQ(poolSize(), 0u);
}

TEST_F(ZeroMemPoolTest, EveryContextHasItsOwnPool) {
    const auto other = fake.makeContext();

    const auto memory = context->allocateMemory(kPage, kPage);

    EXPECT_EQ(poolSize(), 1u);
    EXPECT_TRUE(other->getZeroMemPool().mem_pool.empty());
}

TEST_F(ZeroMemPoolTest, ImportOfRegisteredMemoryReturnsIt) {
    const auto allocated = context->allocateMemory(2 * kPage, kPage);

    const auto whole = context->importStandardAllocation(true, allocated->data(), 2 * kPage);
    const auto part = context->importStandardAllocation(true, static_cast<uint8_t*>(allocated->data()) + kPage, kPage);

    EXPECT_EQ(whole, allocated);
    EXPECT_EQ(part, allocated);
    EXPECT_EQ(fake.allocCalls, 1);
    EXPECT_EQ(poolSize(), 1u);
}

TEST_F(ZeroMemPoolTest, RegisteredMemoryIsReturnedEvenWithoutImportSupport) {
    const auto allocated = context->allocateMemory(kPage, kPage);

    EXPECT_EQ(context->importStandardAllocation(false, allocated->data(), kPage), allocated);
}

TEST_F(ZeroMemPoolTest, RangeLargerThanTheRegisteredMemoryThrows) {
    const PageBuffer buffer(2);
    const auto imported = context->importStandardAllocation(true, buffer.page(0), kPage);

    EXPECT_THROW(context->importStandardAllocation(true, buffer.page(0), 2 * kPage), ZeroMemException);
    EXPECT_EQ(poolSize(), 1u);
}

TEST_F(ZeroMemPoolTest, ReleasedMemoryIsImportedAgain) {
    const PageBuffer buffer(1);
    auto memory = context->importStandardAllocation(true, buffer.page(0), kPage);
    memory = {};

    memory = context->importStandardAllocation(true, buffer.page(0), kPage);

    EXPECT_EQ(fake.allocCalls, 2);
    EXPECT_EQ(poolSize(), 1u);
}

TEST_F(ZeroMemPoolTest, FailedImportRegistersNothing) {
    const PageBuffer buffer(1);
    fake.allocResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;

    EXPECT_THROW(context->importStandardAllocation(true, buffer.page(0), kPage), ZeroMemException);
    EXPECT_EQ(poolSize(), 0u);

    // the pool is not left locked
    fake.allocResult = ZE_RESULT_SUCCESS;
    EXPECT_NE(context->importStandardAllocation(true, buffer.page(0), kPage), nullptr);
}

TEST_F(ZeroMemPoolTest, DestroyingTheContextEmptiesThePool) {
    auto first = context->allocateMemory(kPage, kPage);
    auto second = context->allocateMemory(kPage, kPage);

    zeroContext->destroy();

    EXPECT_EQ(poolSize(), 0u);
    EXPECT_NO_THROW(zeroContext->destroy());
    EXPECT_EQ(fake.contextDestroyCalls, 1);
}

TEST_F(ZeroMemPoolTest, ConcurrentAllocationsAreAllRegistered) {
    std::array<std::shared_ptr<ZeroMem>, kThreads> memory;

    runConcurrently(kThreads, [&](size_t i) {
        memory[i] = context->allocateMemory(kPage, kPage);
    });

    EXPECT_EQ(std::set<std::shared_ptr<ZeroMem>>(memory.begin(), memory.end()).size(), kThreads);
    EXPECT_EQ(poolSize(), kThreads);

    runConcurrently(kThreads, [&](size_t i) {
        memory[i] = {};
    });

    EXPECT_EQ(poolSize(), 0u);
    EXPECT_EQ(fake.liveAllocations(), 0u);
}

TEST_F(ZeroMemPoolTest, ConcurrentImportsOfTheSameMemoryShareIt) {
    const PageBuffer buffer(1);
    std::array<std::shared_ptr<ZeroMem>, kThreads> memory;

    runConcurrently(kThreads, [&](size_t i) {
        memory[i] = context->importStandardAllocation(true, buffer.page(0), kPage);
    });

    for (const auto& imported : memory) {
        EXPECT_EQ(imported, memory.front());
    }
    EXPECT_EQ(fake.allocCalls, 1);
    EXPECT_EQ(poolSize(), 1u);
}

TEST_F(ZeroMemPoolTest, ConcurrentImportsAndReleasesLeaveNothingBehind) {
    constexpr size_t bufferCount = 3;
    constexpr size_t iterations = 500;
    const PageBuffer buffers(bufferCount);
    std::atomic<int> failures{0};

    runConcurrently(kThreads, [&](size_t i) {
        for (size_t j = 0; j < iterations; ++j) {
            const auto address = buffers.page((i + j) % bufferCount);
            try {
                const auto memory = context->importStandardAllocation(true, address, kPage);
                if (memory->data() != address) {
                    ++failures;
                }
            } catch (...) {
                ++failures;
            }
        }
    });

    EXPECT_EQ(failures, 0);
    EXPECT_EQ(poolSize(), 0u);
    EXPECT_EQ(fake.liveAllocations(), 0u);
    EXPECT_EQ(fake.allocCalls, fake.freeCalls);
}

TEST_F(ZeroMemPoolTest, ImportBlocksUntilTheFreeOfTheSameMemoryFinishes) {
    const PageBuffer buffer(1);
    auto memory = context->importStandardAllocation(true, buffer.page(0), kPage);

    std::promise<void> freeStarted;
    std::promise<void> freeAllowed;
    auto allowed = freeAllowed.get_future().share();
    std::atomic<bool> blockFree{true};
    fake.onFree = [&] {
        if (blockFree.exchange(false)) {
            freeStarted.set_value();
            allowed.wait();
        }
    };

    auto release = std::async(std::launch::async, [&] {
        memory = {};
    });
    if (freeStarted.get_future().wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        // let a free which starts late go through, otherwise the future of the release blocks forever
        freeAllowed.set_value();
        FAIL() << "Releasing the memory did not reach zeMemFree";
    }
    auto import = std::async(std::launch::async, [&] {
        return context->importStandardAllocation(true, buffer.page(0), kPage);
    });
    const auto statusWhileFreeing = import.wait_for(std::chrono::milliseconds(50));
    freeAllowed.set_value();
    release.get();
    const auto imported = import.get();

    EXPECT_EQ(statusWhileFreeing, std::future_status::timeout);
    EXPECT_EQ(fake.allocCalls, 2);
    EXPECT_EQ(poolSize(), 1u);
}

TEST_F(ZeroMemPoolTest, ImportOfMemoryBeingReleasedWaitsAndImportsItAgain) {
    const PageBuffer buffer(1);
    auto memory = context->importStandardAllocation(true, buffer.page(0), kPage);
    const std::weak_ptr<ZeroMem> released = memory;

    // The first query of the import is done while the pool is locked. Dropping the last reference there makes the
    // import find an expired entry of memory which is not freed yet, so it has to wait for the deleter.
    std::future<void> release;
    std::atomic<bool> releaseOnQuery{true};
    fake.onGetAllocProperties = [&] {
        if (releaseOnQuery.exchange(false)) {
            release = std::async(std::launch::async, [&] {
                memory = {};
            });
            while (!released.expired()) {
                std::this_thread::yield();
            }
        }
    };

    const auto imported = context->importStandardAllocation(true, buffer.page(0), kPage);
    ASSERT_TRUE(release.valid());
    release.get();

    EXPECT_NE(imported, nullptr);
    EXPECT_EQ(fake.allocCalls, 2);
    EXPECT_EQ(fake.freeCalls, 1);
    EXPECT_EQ(fake.liveAllocations(), 1u);
    EXPECT_EQ(poolSize(), 1u);
    EXPECT_TRUE(zeroContext->getZeroMemPool().notify_mem_pool.empty());
}

TEST_F(ZeroMemPoolTest, ContextsUsedConcurrentlyKeepTheirPoolsApart) {
    constexpr size_t allocationsPerContext = 32;
    const auto other = fake.makeContext();
    const std::array<std::shared_ptr<IContext>, 2> contexts{context, other};
    std::array<std::array<std::shared_ptr<ZeroMem>, allocationsPerContext>, 2> memory;

    runConcurrently(contexts.size(), [&](size_t c) {
        for (size_t i = 0; i < allocationsPerContext; ++i) {
            memory[c][i] = contexts[c]->allocateMemory(kPage, kPage);
        }
    });

    EXPECT_EQ(poolSize(), allocationsPerContext);
    EXPECT_EQ(other->getZeroMemPool().mem_pool.size(), allocationsPerContext);
}
