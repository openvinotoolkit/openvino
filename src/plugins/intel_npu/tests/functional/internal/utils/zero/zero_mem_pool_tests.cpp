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
#include <memory>
#include <mutex>
#include <random>
#include <thread>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "functional_test_utils/ov_plugin_cache.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_mem_types.hpp"
#include "intel_npu/utils/zero/zero_tensor.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/log.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

#ifdef _WIN32
#    include <windows.h>
#    define SLEEP_MS(x) Sleep(x)
#else
#    include <unistd.h>
#    define SLEEP_MS(x) usleep((x) * 1000)
#endif

using CompilationParams = std::string;

using ::intel_npu::AllocationInfo;
using ::intel_npu::memory_purpose;
using ::intel_npu::name_origin;
using ::testing::AllOf;
using ::testing::HasSubstr;

namespace ov {
namespace test {
namespace behavior {
class ZeroMemPoolTests : public ov::test::behavior::OVPluginTestBase,
                         public testing::WithParamInterface<CompilationParams> {
protected:
    std::shared_ptr<ov::Core> core = utils::PluginCache::get().core();
    ov::AnyMap configuration;
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> init_struct;
    std::shared_ptr<::intel_npu::OptionsDesc> options = std::make_shared<::intel_npu::OptionsDesc>();
    ::intel_npu::Config npu_config = ::intel_npu::Config(options);

public:
    static std::string getTestCaseName(const testing::TestParamInfo<CompilationParams>& obj) {
        std::string target_device;
        ov::AnyMap configuration;
        target_device = obj.param;
        std::replace(target_device.begin(), target_device.end(), ':', '_');
        target_device = ov::test::utils::getTestsPlatformFromEnvironmentOr(ov::test::utils::DEVICE_NPU);

        std::ostringstream result;
        result << "targetDevice=" << target_device << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(target_device) << "_";
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }

        return result.str();
    }

    void SetUp() override {
        target_device = this->GetParam();

        SKIP_IF_CURRENT_TEST_IS_DISABLED()
        OVPluginTestBase::SetUp();

        init_struct = ::intel_npu::ZeroInitStructsHolder::getInstance();
    }

    void TearDown() override {
        if (!configuration.empty()) {
            utils::PluginCache::get().reset();
        }

        init_struct = nullptr;
        APIBaseTest::TearDown();
    }
};

TEST_P(ZeroMemPoolTests, GetZeroMemoryData) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    void* data = ::operator new(4096, std::align_val_t(4096));

    std::shared_ptr<::intel_npu::ZeroMem> get_zero_mem;

    if (init_struct->isExternalMemoryStandardAllocationSupported()) {
        OV_ASSERT_NO_THROW(get_zero_mem =
                               ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct, data, 4096));
        ASSERT_TRUE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(init_struct->getContext(), data));
    } else {
        ASSERT_THROW(get_zero_mem = ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct, data, 4096),
                     ::intel_npu::ZeroMemException);
        ASSERT_FALSE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(init_struct->getContext(), data));
    }

    get_zero_mem = {};
    ASSERT_FALSE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(init_struct->getContext(), data));

    ::operator delete(data, std::align_val_t(4096));
}

TEST_P(ZeroMemPoolTests, AllocationExceedingMaxMemAllocSizeThrows) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    const uint64_t maxAllocSize = init_struct->getMaxMemAllocSize();
    constexpr uint64_t alignment = 4096;
    constexpr uint64_t padding = alignment;

    // A driver can report 0 when its underlying RAM query failed, rather than a genuine zero-byte device limit.
    // ZeroMem treats that as "no usable limit" and leaves availability to zeMemAllocHost, so there is no guard to
    // exercise here.
    if (maxAllocSize == 0) {
        GTEST_SKIP() << "Driver reports no usable maxMemAllocSize (0), cannot exercise the oversized-allocation guard";
    }

    // Some drivers report an effectively unbounded maxMemAllocSize (e.g. close to UINT64_MAX, meaning "no
    // enforced single-allocation cap"). Constructing an oversized request adds `padding` here, and ZeroMem's
    // constructor adds another `alignment - 1` while rounding up to a page boundary; guard against both
    // additions overflowing and wrapping around to a small, perfectly valid request, which could never
    // exercise the oversized-allocation guard.
    if (maxAllocSize > std::numeric_limits<uint64_t>::max() - padding - alignment) {
        GTEST_SKIP() << "Driver reports an unbounded maxMemAllocSize (" << maxAllocSize
                     << "), cannot construct an oversized request without integer overflow";
    }

    const size_t oversizedBytes = static_cast<size_t>(maxAllocSize) + padding;

    OV_EXPECT_THROW_HAS_SUBSTRING(
        ::intel_npu::zero_mem::allocate_memory(init_struct, oversizedBytes, 4096),
        ov::Exception,
        "exceeds the driver's maximum single allocation size");
}

// TEMPORARY local-only test: exercises the zeMemAllocHost driver-level failure path directly, by requesting more
// than the remaining aggregate memory budget tracked by the driver (totalMemSize - allocMemSize), which unlike
// maxAllocSize is a live, real resource counter rather than a self-reported static constant. Requires both
// OPENVINO_ASSERT guards in ZeroMem::ZeroMem (zero_mem.cpp) to be commented out locally, since otherwise the
// oversized request is rejected earlier by those guards and zeMemAllocHost is never reached. Must not be
// committed alongside those disabled guards.
TEST_P(ZeroMemPoolTests, AllocationExceedingRemainingMemSizeFailsInDriver) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    if (!init_struct->isTotalMemSizeAggregateBudget()) {
        GTEST_SKIP() << "Driver does not report a real aggregate memory budget, cannot exercise the "
                        "remaining-memory guard";
    }

    const uint64_t totalMemSize = init_struct->getTotalMemSize();
    const uint64_t allocMemSize = init_struct->getAllocMemSize();
    const uint64_t remainingMemSize = totalMemSize > allocMemSize ? totalMemSize - allocMemSize : 0;
    constexpr uint64_t alignment = 4096;
    constexpr uint64_t padding = alignment;

    if (remainingMemSize > std::numeric_limits<uint64_t>::max() - padding - alignment) {
        GTEST_SKIP() << "Remaining memory size (" << remainingMemSize
                     << ") is too close to UINT64_MAX, cannot construct an oversized request without integer "
                        "overflow";
    }

    const size_t oversizedBytes = static_cast<size_t>(remainingMemSize) + padding;
    std::cerr << "totalMemSize: " << totalMemSize << ", allocMemSize: " << allocMemSize
              << ", remainingMemSize: " << remainingMemSize << ", oversizedBytes: " << oversizedBytes << std::endl;

    OV_EXPECT_THROW_HAS_SUBSTRING(::intel_npu::zero_mem::allocate_memory(init_struct, oversizedBytes, alignment),
                                  ov::Exception,
                                  "zeMemAllocHost");
}

TEST_P(ZeroMemPoolTests, MultiThreadingReUseAlreadyAllocatedImportedMemory) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    if (init_struct->isExternalMemoryStandardAllocationSupported()) {
        const int threads_no = 256;
        std::array<std::thread, threads_no> threads;
        std::array<std::shared_ptr<::intel_npu::ZeroMem>, 5> zero_mem;
        std::array<void*, 3> data;

        // Prep: add few entries in the pool
        for (int i = 0; i < 3; i++) {
            data[i] = ::operator new(4096, std::align_val_t(4096));
            zero_mem[i] = ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct, data[i], 4096);
        }
        zero_mem[3] = ::intel_npu::zero_mem::allocate_memory(init_struct, 4096, 4096);
        zero_mem[4] = ::intel_npu::zero_mem::allocate_memory(init_struct, 4096, 4096);

        for (int i = 0; i < threads_no; ++i) {
            threads[i] = std::thread([this, &zero_mem, i]() -> void {
                for (int j = 0; j < 256; j++) {
                    std::shared_ptr<::intel_npu::ZeroMem> get_zero_mem;
                    OV_ASSERT_NO_THROW(
                        get_zero_mem = ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct,
                                                                                                zero_mem[i % 5]->data(),
                                                                                                4096));
                    SLEEP_MS(0);
                }
            });
        }

        for (int i = 0; i < threads_no; ++i) {
            threads[i].join();
        }

        for (int i = 0; i < 3; i++) {
            zero_mem[i] = {};
            ::operator delete(data[i], std::align_val_t(4096));
        }
    }
}

TEST_P(ZeroMemPoolTests, MultiThreadingImportMemoryReUseAndDestroyIt) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    if (init_struct->isExternalMemoryStandardAllocationSupported()) {
        constexpr int threads_no = 256;
        constexpr int no_of_buffers = 5;
        std::array<std::thread, threads_no> threads;
        std::array<void*, no_of_buffers> data;

        for (int i = 0; i < no_of_buffers; i++) {
            data[i] = ::operator new(4096, std::align_val_t(4096));
        }

        for (int i = 0; i < threads_no; ++i) {
            threads[i] = std::thread([&]() -> void {
                std::shared_ptr<::intel_npu::ZeroMem> zero_mem;
                for (int j = 0; j < threads_no; j++) {
                    OV_ASSERT_NO_THROW(
                        zero_mem = ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct,
                                                                                            data[j % no_of_buffers],
                                                                                            4096));
                    SLEEP_MS(0);
                    if (j % 2 == 0) {
                        zero_mem = {};
                    }
                }

                zero_mem = {};
            });
        }

        for (int i = 0; i < threads_no; ++i) {
            threads[i].join();
        }

        for (int i = 0; i < no_of_buffers; i++) {
            ::operator delete(data[i], std::align_val_t(4096));
        }
    }
}

TEST_P(ZeroMemPoolTests, GetPoolReturnsSamePoolForSameInitStruct) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto zero_init = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    auto local_init_struct_0 = zero_init;
    auto local_init_struct_1 = zero_init;

    auto mem0 = ::intel_npu::zero_mem::allocate_memory(local_init_struct_0, 4096, 4096);
    auto mem1 = ::intel_npu::zero_mem::allocate_memory(local_init_struct_1, 4096, 4096);
    ASSERT_EQ(zero_init->getZeroMemPool().mem_pool.size(), 2u);

    mem0 = {};
    mem1 = {};
    ASSERT_EQ(zero_init->getZeroMemPool().mem_pool.size(), 0u);
}

TEST_P(ZeroMemPoolTests, CheckDifferentZeroStructsHolderPools) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto zero_init_0 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    auto zero_init_1 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    auto zero_init_2 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();

    auto local_init_struct_0 = zero_init_0;
    auto local_init_struct_1 = zero_init_1;
    auto local_init_struct_2 = zero_init_2;

    auto& pool_init_0 = zero_init_0->getZeroMemPool().mem_pool;
    auto& pool_init_1 = zero_init_1->getZeroMemPool().mem_pool;
    auto& pool_init_2 = zero_init_2->getZeroMemPool().mem_pool;

    auto mem0_struct_global = ::intel_npu::zero_mem::allocate_memory(local_init_struct_0, 4096, 4096);
    auto mem0_struct_1 = ::intel_npu::zero_mem::allocate_memory(local_init_struct_1, 4096, 4096);
    auto mem0_struct_2 = ::intel_npu::zero_mem::allocate_memory(local_init_struct_2, 4096, 4096);
    auto mem1_struct_2 = ::intel_npu::zero_mem::allocate_memory(local_init_struct_2, 4096, 4096);

    ASSERT_TRUE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(local_init_struct_0->getContext(),
                                                                            mem0_struct_global->data()));
    ASSERT_FALSE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(local_init_struct_2->getContext(),
                                                                             mem0_struct_1->data()));
    ASSERT_FALSE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(local_init_struct_0->getContext(),
                                                                             mem1_struct_2->data()));

    ASSERT_EQ(pool_init_0.size(), 1u);
    ASSERT_EQ(pool_init_1.size(), 1u);
    ASSERT_EQ(pool_init_2.size(), 2u);

    mem0_struct_2 = {};
    ASSERT_EQ(pool_init_2.size(), 1u);
    local_init_struct_2 = {};
    zero_init_2 = {};
    ASSERT_EQ(pool_init_2.size(), 1u);
}

TEST_P(ZeroMemPoolTests, MultiThreadingDifferentZeroInitStructsHaveIsolatedPools) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    constexpr size_t threads_per_pool = 32;
    constexpr size_t total_threads = threads_per_pool * 3;

    auto zero_init_0 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    auto zero_init_1 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    auto zero_init_2 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();

    auto local_init_struct_0 = zero_init_0;
    auto local_init_struct_1 = zero_init_1;
    auto local_init_struct_2 = zero_init_2;

    std::array<std::thread, total_threads> threads;
    std::array<std::shared_ptr<::intel_npu::ZeroMem>, threads_per_pool> mem_pool_0;
    std::array<std::shared_ptr<::intel_npu::ZeroMem>, threads_per_pool> mem_pool_1;
    std::array<std::shared_ptr<::intel_npu::ZeroMem>, threads_per_pool> mem_pool_2;

    for (size_t i = 0; i < threads_per_pool; ++i) {
        threads[i] = std::thread([&, i]() -> void {
            OV_ASSERT_NO_THROW(mem_pool_0[i] = ::intel_npu::zero_mem::allocate_memory(local_init_struct_0, 4096, 4096));
        });
        threads[i + threads_per_pool] = std::thread([&, i]() -> void {
            OV_ASSERT_NO_THROW(mem_pool_1[i] = ::intel_npu::zero_mem::allocate_memory(local_init_struct_1, 4096, 4096));
        });
        threads[i + (threads_per_pool * 2)] = std::thread([&, i]() -> void {
            OV_ASSERT_NO_THROW(mem_pool_2[i] = ::intel_npu::zero_mem::allocate_memory(local_init_struct_2, 4096, 4096));
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    ASSERT_EQ(zero_init_0->getZeroMemPool().mem_pool.size(), threads_per_pool);
    ASSERT_EQ(zero_init_1->getZeroMemPool().mem_pool.size(), threads_per_pool);
    ASSERT_EQ(zero_init_2->getZeroMemPool().mem_pool.size(), threads_per_pool);

    for (size_t i = 0; i < threads_per_pool; ++i) {
        mem_pool_0[i] = {};
        mem_pool_1[i] = {};
        mem_pool_2[i] = {};
    }

    ASSERT_EQ(zero_init_0->getZeroMemPool().mem_pool.size(), 0u);
    ASSERT_EQ(zero_init_1->getZeroMemPool().mem_pool.size(), 0u);
    ASSERT_EQ(zero_init_2->getZeroMemPool().mem_pool.size(), 0u);
}

TEST_P(ZeroMemPoolTests, MultiThreadingImportMemoryReUseAndDestroyItWithMultipleInitStructs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    if (!init_struct->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "Test requires support for importing standard allocated memory as external memory, which is "
                        "not available on this platform.";
    }

    constexpr size_t init_structs_no = 3;
    constexpr size_t threads_per_pool = 32;
    constexpr size_t no_of_buffers = 5;

    auto zero_init_0 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    auto zero_init_1 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    auto zero_init_2 = std::make_shared<::intel_npu::ZeroInitStructsHolder>();

    std::array<std::shared_ptr<::intel_npu::ZeroInitStructsHolder>, init_structs_no> init_structs = {zero_init_0,
                                                                                                     zero_init_1,
                                                                                                     zero_init_2};

    std::array<std::array<void*, no_of_buffers>, init_structs_no> data = {};
    for (size_t s = 0; s < init_structs_no; ++s) {
        for (size_t i = 0; i < no_of_buffers; ++i) {
            data[s][i] = ::operator new(4096, std::align_val_t(4096));
        }
    }

    std::array<std::thread, threads_per_pool * init_structs_no> threads;
    for (size_t s = 0; s < init_structs_no; ++s) {
        for (size_t i = 0; i < threads_per_pool; ++i) {
            threads[s * threads_per_pool + i] = std::thread([&, s]() -> void {
                std::shared_ptr<::intel_npu::ZeroMem> zero_mem;
                for (size_t j = 0; j < threads_per_pool; ++j) {
                    OV_ASSERT_NO_THROW(
                        zero_mem = ::intel_npu::zero_mem::import_standard_allocation_memory(init_structs[s],
                                                                                            data[s][j % no_of_buffers],
                                                                                            4096));
                    SLEEP_MS(0);
                    if (j % 2 == 0) {
                        zero_mem = {};
                    }
                }
                zero_mem = {};
            });
        }
    }

    for (auto& t : threads) {
        t.join();
    }

    ASSERT_EQ(zero_init_0->getZeroMemPool().mem_pool.size(), 0u);
    ASSERT_EQ(zero_init_1->getZeroMemPool().mem_pool.size(), 0u);
    ASSERT_EQ(zero_init_2->getZeroMemPool().mem_pool.size(), 0u);

    for (size_t s = 0; s < init_structs_no; ++s) {
        for (size_t i = 0; i < no_of_buffers; ++i) {
            ::operator delete(data[s][i], std::align_val_t(4096));
        }
    }
}

TEST_P(ZeroMemPoolTests, ImportMemoryAdjacentToAlreadyImportedAllocation) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    if (!init_struct->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "Test requires support for importing standard allocated memory as external memory, which is "
                        "not available on this platform.";
    }

    // Allocate a single, contiguous two-page block so the two halves are guaranteed to be page-adjacent.
    constexpr size_t page = 4096;
    void* block = ::operator new(2 * page, std::align_val_t(page));
    auto* lower = static_cast<uint8_t*>(block);
    auto* upper = lower + page;

    // Import the upper page first so that it is a registered allocation in the L0 context.
    std::shared_ptr<::intel_npu::ZeroMem> upper_mem;
    OV_ASSERT_NO_THROW(upper_mem = ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct, upper, page));

    // The lower page's exclusive end pointer (lower + page) aliases the base of the already-imported upper page.
    // This must NOT be treated as an overlap: the regions merely abut, they do not overlap. Importing the lower
    // page must succeed.
    std::shared_ptr<::intel_npu::ZeroMem> lower_mem;
    OV_ASSERT_NO_THROW(lower_mem = ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct, lower, page));

    ASSERT_TRUE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(init_struct->getContext(), lower));
    ASSERT_TRUE(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(init_struct->getContext(), upper));

    lower_mem = {};
    upper_mem = {};
    ::operator delete(block, std::align_val_t(page));
}

TEST_P(ZeroMemPoolTests, DontDestroyZeroMemoryWhenZeroContextIsDestroyed) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    auto zero_init = std::make_shared<::intel_npu::ZeroInitStructsHolder>();

    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> zero_init_struct = zero_init;

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::WARNING);

        auto zero_memory = ::intel_npu::zero_mem::allocate_memory(zero_init_struct, 4096, 4096);
        ::intel_npu::ZeroInitStructsHolder::destroyContextForInstance(zero_init);

        try {
            zero_memory = {};
        } catch (const std::exception& ex) {
            ASSERT_FALSE(true) << ex.what();
        }
    }
    ASSERT_NE(logs.find("Context is null while trying to free memory with id"), std::string::npos);
    ASSERT_EQ(logs.find("L0 zeMemFree result:"), std::string::npos);
}

TEST_P(ZeroMemPoolTests, PoolIsEmptiedAfterContextIsDestroyed) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto zero_init = std::make_shared<::intel_npu::ZeroInitStructsHolder>();
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> zero_init_struct = zero_init;

    // Keep the ZeroMem objects alive on purpose: the pool must be cleared regardless of whether the
    // tracked instances are still referenced elsewhere.
    auto mem0 = ::intel_npu::zero_mem::allocate_memory(zero_init_struct, 4096, 4096);
    auto mem1 = ::intel_npu::zero_mem::allocate_memory(zero_init_struct, 4096, 4096);
    ASSERT_EQ(zero_init->getZeroMemPool().mem_pool.size(), 2u);

    ::intel_npu::ZeroInitStructsHolder::destroyContextForInstance(zero_init);

    ASSERT_EQ(zero_init->getZeroMemPool().mem_pool.size(), 0u);
    ASSERT_EQ(zero_init->getZeroMemPool().notify_mem_pool.size(), 0u);

    // Destroying an already-destroyed context must be a no-op and must not crash.
    OV_ASSERT_NO_THROW(::intel_npu::ZeroInitStructsHolder::destroyContextForInstance(zero_init));
    ASSERT_EQ(zero_init->getZeroMemPool().mem_pool.size(), 0u);

    mem0 = {};
    mem1 = {};
}

TEST_P(ZeroMemPoolTests, AllocateMemoryLogsPurposeNameAndType) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        const AllocationInfo info(memory_purpose::input, "port:my_input_port");
        auto zero_memory = ::intel_npu::zero_mem::allocate_memory(init_struct, 4096, 4096, true, info);
        const auto id_str = "alloc id=" + std::to_string(::intel_npu::zeroUtils::get_l0_context_memory_allocation_id(
                                              init_struct->getContext(),
                                              zero_memory->data()));
        {
            std::lock_guard<std::mutex> lock(logs_mutex);
            ASSERT_NE(logs.find(id_str), std::string::npos) << logs;
            ASSERT_NE(logs.find("purpose=input name=\"port:my_input_port\""), std::string::npos) << logs;
            ASSERT_NE(logs.find("type=host"), std::string::npos) << logs;
            ASSERT_EQ(logs.find("free id="), std::string::npos) << logs;
        }

        zero_memory = {};
    }

    ASSERT_NE(logs.find("free id="), std::string::npos) << logs;
    ASSERT_NE(logs.find("name=\"port:my_input_port\""), std::string::npos) << logs;
}

TEST_P(ZeroMemPoolTests, AllocateMemoryWithDefaultArgumentsLogsUnknownPurposeAndUnnamed) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        auto zero_memory = ::intel_npu::zero_mem::allocate_memory(init_struct, 4096, 4096);
        zero_memory = {};
    }

    ASSERT_NE(logs.find("purpose=unknown name=\"other:-\""), std::string::npos) << logs;
}

TEST_P(ZeroMemPoolTests, ImportStandardAllocationLogsTypePurposeAndName) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    if (!init_struct->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "Importing standard allocation is not supported with this driver version";
    }

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    void* data = ::operator new(4096, std::align_val_t(4096));
    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        const AllocationInfo info(memory_purpose::unknown, "other:user_buffer");
        auto zero_memory =
            ::intel_npu::zero_mem::import_standard_allocation_memory(init_struct, data, 4096, false, info);
        zero_memory = {};
    }
    ::operator delete(data, std::align_val_t(4096));

    ASSERT_NE(logs.find("type=standard_import"), std::string::npos) << logs;
    ASSERT_NE(logs.find("purpose=unknown name=\"other:user_buffer\""), std::string::npos) << logs;
    ASSERT_NE(logs.find("free id="), std::string::npos) << logs;
}

TEST_P(ZeroMemPoolTests, MemoryLogsAreNotEmittedBelowInfoLevel) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::WARNING);

        auto zero_memory = ::intel_npu::zero_mem::allocate_memory(init_struct, 4096, 4096);
        zero_memory = {};
    }

    ASSERT_EQ(logs.find("alloc id="), std::string::npos) << logs;
    ASSERT_EQ(logs.find("free id="), std::string::npos) << logs;
}

TEST_P(ZeroMemPoolTests, ZeroTensorLogsNameAndInputOutputPurpose) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        const ov::Shape shape{1, 1024};
        const AllocationInfo info(memory_purpose::output,
                                  make_allocation_name(name_origin::port, "my_output_port", ov::element::f32, shape));
        auto output_tensor =
            std::make_shared<::intel_npu::ZeroTensor>(init_struct, ov::element::f32, shape, false, info);
        auto input_tensor = std::make_shared<::intel_npu::ZeroTensor>(init_struct, ov::element::f32, shape, true);
        output_tensor = {};
        input_tensor = {};
    }

    ASSERT_NE(logs.find("purpose=output name=\"port:my_output_port:f32[1,1024]\""), std::string::npos) << logs;
    ASSERT_NE(logs.find("purpose=unknown name=\"other:-\""), std::string::npos) << logs;
}

TEST_P(ZeroMemPoolTests, ZeroTensorLogsExplicitPurpose) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    // set_shape with a larger shape reallocates the tensor, which needs the mutable command list extension
    if (init_struct->getMutableCommandListExtVersion() < ZE_MAKE_VERSION(1, 0)) {
        GTEST_SKIP() << "Re-shaping a tensor with a larger shape is not supported by the current driver.\n";
    }

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        const ov::Shape shape{4096};
        const AllocationInfo info(memory_purpose::input_output,
                                  make_allocation_name(name_origin::weightless_init, "inputs", ov::element::u8, shape));
        auto tensor = std::make_shared<::intel_npu::ZeroTensor>(init_struct, ov::element::u8, shape, true, info);
        // the purpose must be kept and the name must follow the new shape when the tensor is reallocated
        tensor->set_shape(ov::Shape{8192});
        tensor = {};
    }

    ASSERT_NE(logs.find("size=4096 purpose=input_output name=\"weightless_init:inputs:u8[4096]\""), std::string::npos)
        << logs;
    ASSERT_NE(logs.find("size=8192 purpose=input_output name=\"weightless_init:inputs:u8[8192]\""), std::string::npos)
        << logs;
    ASSERT_EQ(logs.find("purpose=input name"), std::string::npos) << logs;
}

TEST_P(ZeroMemPoolTests, ZeroTensorImportedFromUserTensorLogsUserTensorPurpose) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    if (!init_struct->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "Importing standard allocation is not supported with this driver version";
    }

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    const ov::Shape shape{1, 1024};
    void* data = ::operator new(ov::shape_size(shape) * sizeof(float), std::align_val_t(4096));
    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        auto user_tensor = make_tensor(ov::element::f32, shape, data);
        const AllocationInfo info(memory_purpose::unknown,
                                  make_allocation_name(name_origin::port, "user_port", ov::element::f32, shape));
        auto zero_tensor = std::make_shared<::intel_npu::ZeroTensor>(init_struct, user_tensor, info);
        zero_tensor = {};
    }
    ::operator delete(data, std::align_val_t(4096));

    // the direction of a user tensor is unknown, it must not be reported as input or output
    ASSERT_NE(logs.find("purpose=unknown name=\"port:user_port:f32[1,1024]\""), std::string::npos) << logs;
}

}  // namespace behavior
}  // namespace test
}  // namespace ov

using namespace ov::test::behavior;

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         ZeroMemPoolTests,
                         ::testing::Values(ov::test::utils::DEVICE_NPU),
                         ZeroMemPoolTests::getTestCaseName);
