// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "gtest/gtest.h"
#include "intel_gpu/runtime/device_query.hpp"
#include "vulkan/vulkan_api.hpp"
#include "vulkan/vulkan_device.hpp"
#include "vulkan/vulkan_engine.hpp"
#include "vulkan/vulkan_memory.hpp"

namespace cldnn::vulkan::test {

class vulkan_buffer_allocation_access {
public:
    static void force_staging(vulkan_buffer_allocation& allocation) {
        allocation.unmap();
    }

    static void force_non_coherent(vulkan_buffer_allocation& allocation, VkDeviceSize atom_size) {
        allocation._memory_flags &= ~static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        allocation._non_coherent_atom_size = atom_size;
    }
};

}  // namespace cldnn::vulkan::test

namespace {

using cldnn::vulkan::test::vulkan_buffer_allocation_access;

cldnn::layout byte_layout(int64_t count) {
    return {ov::PartialShape{1, 1, 1, count}, ov::element::u8, cldnn::format::bfyx};
}

void check_disjoint_locks(cldnn::engine& engine, cldnn::memory& buffer, cldnn::stream& stream, const uint8_t* mapped_base = nullptr) {
    auto first = engine.create_subbuffer(buffer, byte_layout(2), 1);
    auto second = engine.create_subbuffer(buffer, byte_layout(2), 3);
    auto* first_data = static_cast<uint8_t*>(first->lock(stream, cldnn::mem_lock_type::write));
    first_data[0] = 11;
    first_data[1] = 12;
    auto* second_data = static_cast<uint8_t*>(second->lock(stream, cldnn::mem_lock_type::read_write));
    second_data[0] = 21;
    second_data[1] = 22;
    first->unlock(stream);
    second->unlock(stream);

    std::array<uint8_t, 8> actual{};
    buffer.copy_to(stream, actual.data(), 0, 0, actual.size(), true);
    constexpr std::array<uint8_t, 8> expected{0, 11, 12, 21, 22, 0, 0, 0};
    EXPECT_EQ(actual, expected) << "Unlocking a staged subbuffer lost a write to a disjoint view";
    if (mapped_base != nullptr) {
        EXPECT_NE(first_data, mapped_base + 1);
        EXPECT_NE(second_data, mapped_base + 3);
    }
}

void check_mapped_non_coherent_locks(cldnn::vulkan::vulkan_engine& engine, cldnn::stream& stream) {
    using namespace cldnn::vulkan;
    const auto atom_size = std::max<VkDeviceSize>(engine.get_non_coherent_atom_size(), 8);
    auto allocator = std::make_shared<vulkan_memory_allocator>(atom_size, atom_size, atom_size, [&](size_t size) {
        return vulkan_buffer_allocation::create(engine, size, vulkan_buffer_memory_usage::host_staging);
    });
    auto region = allocator->allocate(8);
    const auto& allocation = region->get_allocation();
    const auto* mapped = static_cast<const uint8_t*>(allocation->get_mapped_data());
    ASSERT_NE(mapped, nullptr) << "The non-coherent test requires an active mapping";
    // Exercise the non-coherent policy on devices with coherent mappings or single-byte atoms.
    vulkan_buffer_allocation_access::force_non_coherent(*allocation, atom_size);
    vulkan_buffer buffer(&engine, byte_layout(static_cast<int64_t>(atom_size)), region, 0, atom_size, nullptr);
    buffer.fill(stream);
    check_disjoint_locks(engine, buffer, stream, mapped);
    const auto* whole_atom = buffer.lock(stream, cldnn::mem_lock_type::read);
    buffer.unlock(stream);
    EXPECT_EQ(whole_atom, mapped) << "An entire non-coherent atom must retain direct mapping access";
}

void check_padded_allocation_fallbacks(cldnn::vulkan::vulkan_engine& engine, cldnn::stream& stream) {
    using namespace cldnn::vulkan;
    constexpr size_t requested = 257;
    constexpr size_t padded = 260;
    constexpr size_t preferred = 1024;
    bool attempted_oversized_allocation = false;
    vulkan_memory_allocator bounded(sizeof(uint32_t), preferred, requested, [&](size_t size) {
        attempted_oversized_allocation = true;
        return vulkan_buffer_allocation::create(engine, size, vulkan_buffer_memory_usage::host_staging);
    });
    EXPECT_THROW(bounded.allocate(requested), std::bad_alloc);
    EXPECT_FALSE(attempted_oversized_allocation);

    std::vector<size_t> attempted;
    const auto retrying = std::make_shared<vulkan_memory_allocator>(sizeof(uint32_t), preferred, preferred, [&](size_t size) {
        attempted.push_back(size);
        if (attempted.size() == 1) {
            throw std::bad_alloc{};
        }
        return vulkan_buffer_allocation::create(engine, size, vulkan_buffer_memory_usage::host_staging);
    });
    auto region = retrying->allocate(requested);
    ASSERT_EQ(attempted.size(), 2U);
    EXPECT_EQ(attempted.back(), padded);
    ASSERT_EQ(region->get_size(), padded) << "Allocation fallback discarded transfer padding";
    vulkan_buffer_allocation_access::force_staging(*region->get_allocation());
    vulkan_buffer buffer(&engine, byte_layout(requested), region, 0, requested, nullptr);
    constexpr uint8_t pattern = 0x5A;
    buffer.fill(stream, pattern);
    std::array<uint8_t, requested> output{};
    buffer.copy_to(stream, output.data(), 0, 0, output.size(), true);
    std::array<uint8_t, requested> expected;
    expected.fill(pattern);
    EXPECT_EQ(output, expected) << "The padded fallback did not preserve every staged byte";

    attempted.clear();
    vulkan_memory_allocator allocator(sizeof(uint32_t), padded, preferred, [&](size_t size) -> vulkan_buffer_allocation::ptr {
        attempted.push_back(size);
        throw std::bad_alloc{};
    });
    EXPECT_THROW(allocator.allocate(requested), std::bad_alloc);
    EXPECT_EQ(attempted, std::vector<size_t>{padded}) << "An already padded request must not retry";
}

void check_strided_rows(cldnn::memory& buffer, cldnn::stream& stream) {
    constexpr size_t rows = 3;
    constexpr size_t columns = 6;
    constexpr size_t stride = 16;
    constexpr size_t buffer_offset = 61;
    std::array<uint8_t, rows * stride> input{};
    std::array<uint8_t, rows * stride> output{};
    output.fill(0xA5);
    auto expected = output;
    for (size_t row = 0; row < rows; ++row) {
        const auto host_offset = row * stride;
        const auto device_offset = buffer_offset + row * columns;
        for (size_t col = 0; col < columns; ++col) {
            input[host_offset + col] = static_cast<uint8_t>(1 + row * columns + col);
            expected[host_offset + col] = input[host_offset + col];
        }
        buffer.copy_from(stream, input.data(), host_offset, device_offset, columns, true);
    }
    for (size_t row = 0; row < rows; ++row) {
        buffer.copy_to(stream, output.data(), buffer_offset + row * columns, row * stride, columns, true);
    }
    EXPECT_EQ(output, expected) << "Staged strided transfer changed payload or padding";
    std::array<uint8_t, 2> boundaries{1, 1};
    buffer.copy_to(stream, boundaries.data(), buffer_offset - 1, 0, 1, true);
    buffer.copy_to(stream, boundaries.data(), buffer_offset + rows * columns, 1, 1, true);
    EXPECT_EQ(boundaries, (std::array<uint8_t, 2>{})) << "Staged upload changed adjacent bytes";
}

void check_device_copies(cldnn::engine& engine, cldnn::stream& stream) {
    using cldnn::vulkan::vulkan_buffer;
    for (const size_t count : {256, 257}) {
        auto source = engine.allocate_memory(byte_layout(count + 4), cldnn::allocation_type::vk_buffer, false);
        auto destination = engine.allocate_memory(byte_layout(count + 4), cldnn::allocation_type::vk_buffer, false);
        vulkan_buffer_allocation_access::force_staging(*static_cast<vulkan_buffer&>(*source).get_allocation());
        vulkan_buffer_allocation_access::force_staging(*static_cast<vulkan_buffer&>(*destination).get_allocation());
        destination->fill(stream, 0xA5);

        std::vector<uint8_t> expected(count + 4, 0xA5);
        for (size_t i = 0; i < count; ++i) {
            expected[i + 2] = static_cast<uint8_t>(i);
        }
        source->copy_from(stream, expected.data() + 2, 0, 1, count, true);
        source->copy_to(stream, *destination, 1, 2, count, true);
        std::vector<uint8_t> result(expected.size());
        destination->copy_to(stream, result.data(), 0, 0, result.size(), true);
        EXPECT_EQ(result, expected) << "Device copy changed the payload or adjacent bytes";
    }
}

TEST(VulkanDeviceSmoke, RetriesEnumerationAndReturnsWrittenEntries) {
    uint32_t count_queries = 0;
    const auto enumerate = [&](uint32_t* count, uint32_t* entries) {
        if (entries == nullptr) {
            *count = ++count_queries == 1 ? 1 : 3;
            return VK_SUCCESS;
        }
        if (*count < 2) {
            return VK_INCOMPLETE;
        }
        entries[0] = 11;
        entries[1] = 23;
        *count = 2;
        return VK_SUCCESS;
    };
    std::vector<uint32_t> entries;
    ASSERT_NO_THROW(entries = cldnn::vulkan::enumerate_vulkan<uint32_t>("enumerate test entries", enumerate));
    EXPECT_EQ(entries, (std::vector<uint32_t>{11, 23}));
}

TEST(VulkanMemorySmoke, ValidatesBufferAndViewLayouts) {
    using namespace cldnn;
    const auto devices = device_query(engine_types::vulkan, runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    auto engine = engine::create(engine_types::vulkan, runtime_types::vulkan, devices.begin()->second);
    auto buffer = engine->allocate_memory(byte_layout(64), allocation_type::vk_buffer, false);

    const auto padded = byte_layout(4).with_padding(padding({0, 0, 0, 2}));
    const auto padded_buffer = engine->allocate_memory(padded, allocation_type::vk_buffer, false);
    EXPECT_EQ(padded_buffer->size(), 8U);
    EXPECT_EQ(engine->create_subbuffer(*buffer, padded, 4)->size(), 8U);
    EXPECT_EQ(engine->reinterpret_buffer(*buffer, padded)->size(), 8U);

    const ov::Shape unsupported_shape(layout::max_rank() + 1, 1);
    const layout unsupported_rank{ov::PartialShape(unsupported_shape), ov::element::u8, format::bfyx};
    EXPECT_THROW(engine->create_subbuffer(*buffer, unsupported_rank, 0), ov::Exception);
    EXPECT_THROW(engine->reinterpret_buffer(*buffer, unsupported_rank), ov::Exception);

    const layout blocked{ov::PartialShape{1, 2, 1, 2}, ov::element::u8, format::b_fs_yx_fsv16};
    EXPECT_THROW(engine->allocate_memory(blocked, allocation_type::vk_buffer, false), ov::Exception);

    const auto large_extent = (std::numeric_limits<size_t>::max)() / 4;
    const auto oversized_storage = byte_layout(large_extent);
    EXPECT_EQ(oversized_storage.bytes_count(), large_extent);
    EXPECT_THROW(engine->allocate_memory(oversized_storage, allocation_type::vk_buffer, false), ov::Exception);
}

TEST(VulkanMemorySmoke, ReinterpretsBuffersWithinOriginalView) {
    using namespace cldnn;
    const auto devices = device_query(engine_types::vulkan, runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    auto engine = engine::create(engine_types::vulkan, runtime_types::vulkan, devices.begin()->second);
    auto buffer = engine->allocate_memory(byte_layout(64), allocation_type::vk_buffer, false);
    auto view = engine->create_subbuffer(*buffer, byte_layout(16), 8);

    auto smaller = engine->reinterpret_buffer(*view, byte_layout(8));
    EXPECT_EQ(smaller->size(), 8U);
    EXPECT_EQ(engine->reinterpret_buffer(*smaller, byte_layout(16))->size(), 16U);
    EXPECT_THROW(engine->reinterpret_buffer(*smaller, byte_layout(24)), ov::Exception);
}

TEST(VulkanMemorySmoke, ReportsAllocationLimitWithinDeviceLimits) {
    const auto devices = cldnn::device_query(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    for (const auto& [id, device] : devices) {
        SCOPED_TRACE(id);
        const auto physical_device = static_cast<const cldnn::vulkan::vulkan_device&>(*device).get_physical_device();
        VkPhysicalDeviceVulkan13Properties properties13{};
        properties13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        VkPhysicalDeviceVulkan11Properties properties11{};
        properties11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
        properties11.pNext = &properties13;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &properties11;
        vkGetPhysicalDeviceProperties2(physical_device, &properties);

        const auto& info = device->get_info();
        const auto alignment = std::max(
            {properties.properties.limits.minStorageBufferOffsetAlignment, properties.properties.limits.nonCoherentAtomSize, VkDeviceSize{sizeof(uint32_t)}});
        EXPECT_GT(info.max_alloc_mem_size, 0U);
        EXPECT_EQ(info.max_alloc_mem_size % alignment, 0U);
        EXPECT_LE(info.max_alloc_mem_size, info.max_global_mem_size);
        EXPECT_LE(info.max_alloc_mem_size, properties.properties.limits.maxStorageBufferRange);
        EXPECT_LE(info.max_alloc_mem_size, properties11.maxMemoryAllocationSize);
        EXPECT_LE(info.max_alloc_mem_size, properties13.maxBufferSize);
    }
}

VkDeviceSize get_backing_memory_size(const cldnn::vulkan::vulkan_buffer_allocation& allocation) {
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(allocation.get_device(), allocation.get_buffer(), &requirements);
    return requirements.size;
}

TEST(VulkanMemorySmoke, CountsStagingAndRetainedPoolMemory) {
    using namespace cldnn::vulkan;
    const auto devices = cldnn::device_query(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    const auto device = std::static_pointer_cast<vulkan_device>(devices.begin()->second);
    const auto can_reserve_one_byte = [&](VkDeviceSize limit) {
        if (!device->try_reserve_memory(0, 1, limit)) {
            return false;
        }
        device->release_memory(0, 1);
        return true;
    };

    {
        auto engine = cldnn::engine::create(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan, device);
        auto buffer = engine->allocate_memory(byte_layout(64), cldnn::allocation_type::vk_buffer, false);
        const auto& backing = *static_cast<vulkan_buffer&>(*buffer).get_allocation();
        const auto backing_size = get_backing_memory_size(backing);
        const auto backing_handle = backing.get_buffer();
        EXPECT_FALSE(can_reserve_one_byte(backing_size));
        EXPECT_TRUE(can_reserve_one_byte(backing_size + 1));

        {
            auto& vk_engine = static_cast<vulkan_engine&>(*engine);
            auto staging = vulkan_buffer_allocation::create(vk_engine, 32, vulkan_buffer_memory_usage::host_staging);
            const auto combined_size = backing_size + get_backing_memory_size(*staging);
            EXPECT_FALSE(can_reserve_one_byte(combined_size));
            EXPECT_TRUE(can_reserve_one_byte(combined_size + 1));
        }
        EXPECT_TRUE(can_reserve_one_byte(backing_size + 1));

        buffer.reset();
        EXPECT_EQ(engine->get_used_device_memory(cldnn::allocation_type::vk_buffer), 0U);
        EXPECT_FALSE(can_reserve_one_byte(backing_size));
        auto reused = engine->allocate_memory(byte_layout(64), cldnn::allocation_type::vk_buffer, false);
        EXPECT_EQ(static_cast<vulkan_buffer&>(*reused).get_allocation()->get_buffer(), backing_handle);
        EXPECT_TRUE(can_reserve_one_byte(backing_size + 1));
    }

    EXPECT_TRUE(can_reserve_one_byte(1));
}

TEST(VulkanMemorySmoke, AccountsForHeapBytesAndPhysicalAllocationSlots) {
    using cldnn::vulkan::vulkan_memory_budget;
    vulkan_memory_budget budget;
    const vulkan_memory_budget::limits first_heap{192, 64, 2};
    const vulkan_memory_budget::limits second_heap{192, 128, 2};

    ASSERT_TRUE(budget.try_reserve(0, 40, first_heap));
    EXPECT_FALSE(budget.try_reserve(0, 25, first_heap));
    ASSERT_TRUE(budget.try_reserve(1, 32, second_heap));
    EXPECT_FALSE(budget.try_reserve(1, 1, second_heap));

    budget.release(0, 40);
    ASSERT_TRUE(budget.try_reserve(1, 96, second_heap));
    EXPECT_FALSE(budget.try_reserve(0, 1, first_heap));
    budget.release(1, 32);
    budget.release(1, 96);
    ASSERT_TRUE(budget.try_reserve(0, 64, first_heap));
    budget.release(0, 64);
}

TEST(VulkanMemorySmoke, RejectsPhysicalAllocationsOnBudgetExhaustion) {
    using namespace cldnn::vulkan;
    const auto devices = cldnn::device_query(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    auto engine = cldnn::engine::create(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan, devices.begin()->second);
    auto& vk_engine = static_cast<vulkan_engine&>(*engine);
    const auto device = vk_engine.get_vulkan_device_object();

    // Simulate full heaps without allocating physical memory to fill them.
    constexpr auto total_limit = (std::numeric_limits<VkDeviceSize>::max)();
    const auto& properties = device->get_memory_properties();
    for (uint32_t index = 0; index < properties.memoryHeapCount; ++index) {
        ASSERT_TRUE(device->try_reserve_memory(index, properties.memoryHeaps[index].size, total_limit));
    }
    EXPECT_THROW(vulkan_buffer_allocation::create(vk_engine, 64, vulkan_buffer_memory_usage::device), std::bad_alloc);
    EXPECT_THROW(vulkan_buffer_allocation::create(vk_engine, 32, vulkan_buffer_memory_usage::host_staging), std::bad_alloc);
    for (uint32_t index = 0; index < properties.memoryHeapCount; ++index) {
        device->release_memory(index, properties.memoryHeaps[index].size);
    }
    EXPECT_NO_THROW(vulkan_buffer_allocation::create(vk_engine, 32, vulkan_buffer_memory_usage::host_staging));
}

TEST(VulkanMemorySmoke, ReclaimsIdleBlocksAfterAllocationFailure) {
    using namespace cldnn::vulkan;
    const auto devices = cldnn::device_query(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    auto engine = cldnn::engine::create(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan, devices.begin()->second);
    auto& vk_engine = static_cast<vulkan_engine&>(*engine);

    constexpr size_t preferred = 256;
    for (const auto requested : {size_t{192}, preferred}) {
        SCOPED_TRACE(requested);
        std::weak_ptr<vulkan_buffer_allocation> cached_block;
        auto allocator = std::make_shared<vulkan_memory_allocator>(sizeof(uint32_t), preferred, preferred, [&](size_t size) {
            if (!cached_block.expired()) {
                throw std::bad_alloc{};
            }
            return vulkan_buffer_allocation::create(vk_engine, size, vulkan_buffer_memory_usage::device);
        });

        auto idle = allocator->allocate(64);
        const auto live = allocator->allocate(128);
        ASSERT_NE(idle->get_allocation(), live->get_allocation());
        cached_block = idle->get_allocation();
        idle.reset();
        ASSERT_FALSE(cached_block.expired());

        vulkan_buffer_region::ptr recovered;
        ASSERT_NO_THROW(recovered = allocator->allocate(requested));
        EXPECT_TRUE(cached_block.expired());
        EXPECT_EQ(recovered->get_allocation()->get_size(), requested);
        EXPECT_EQ(allocator->allocate(16)->get_allocation(), live->get_allocation());
    }
}

TEST(VulkanMemorySmoke, ReclaimsIdleBlocksBeforeStagingRetry) {
    using namespace cldnn::vulkan;
    const auto devices = cldnn::device_query(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    auto engine = cldnn::engine::create(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan, devices.begin()->second);
    auto& vk_engine = static_cast<vulkan_engine&>(*engine);
    constexpr size_t preferred = 256;
    const auto allocator = std::make_shared<vulkan_memory_allocator>(sizeof(uint32_t), preferred, preferred, [&](size_t size) {
        return vulkan_buffer_allocation::create(vk_engine, size, vulkan_buffer_memory_usage::device);
    });

    auto idle = allocator->allocate(64);
    const auto live = allocator->allocate(128);
    ASSERT_NE(idle->get_allocation(), live->get_allocation());
    const std::weak_ptr<vulkan_buffer_allocation> cached_block = idle->get_allocation();
    idle.reset();
    ASSERT_FALSE(cached_block.expired());

    size_t attempts = 0;
    const auto allocate_staging = [&](size_t size) {
        ++attempts;
        if (!cached_block.expired()) {
            throw std::bad_alloc{};
        }
        return vulkan_buffer_allocation::create(vk_engine, size, vulkan_buffer_memory_usage::host_staging);
    };
    vulkan_buffer_allocation::ptr staging;
    ASSERT_NO_THROW(staging = allocator->allocate_staging(32, allocate_staging));
    EXPECT_TRUE(staging->is_mapped());
    EXPECT_EQ(attempts, 2U);
    EXPECT_TRUE(cached_block.expired());
    EXPECT_EQ(allocator->allocate(16)->get_allocation(), live->get_allocation());
}

TEST(VulkanMemorySmoke, PreservesPartialWritesAndNestedReads) {
    const auto devices = cldnn::device_query(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    auto engine = cldnn::engine::create(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan, devices.begin()->second);
    constexpr size_t size = 8;
    auto buffer = engine->allocate_memory(byte_layout(size), cldnn::allocation_type::vk_buffer, false);
    vulkan_buffer_allocation_access::force_staging(*static_cast<cldnn::vulkan::vulkan_buffer&>(*buffer).get_allocation());
    auto& stream = engine->get_service_stream();

    constexpr uint8_t staged_value = 0x11;
    constexpr uint8_t current_value = 0x22;
    constexpr uint8_t written_value = 0x33;
    buffer->fill(stream, staged_value);
    {
        const cldnn::mem_lock<const uint8_t, cldnn::mem_lock_type::read> read(buffer, stream);
        ASSERT_EQ(read[1], staged_value);
    }
    buffer->fill(stream, current_value);

    std::array<uint8_t, size> expected{};
    expected.fill(current_value);
    expected.front() = written_value;
    std::array<uint8_t, size> actual{};
    {
        cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> write(buffer, stream);
        write[0] = written_value;
        const cldnn::mem_lock<const uint8_t, cldnn::mem_lock_type::read> nested_read(buffer, stream);
        std::copy_n(nested_read.data(), actual.size(), actual.begin());
        EXPECT_EQ(actual, expected) << "Nested read must observe the partially written buffer";
    }

    buffer->copy_to(stream, actual.data(), 0, 0, actual.size(), true);
    EXPECT_EQ(actual, expected) << "Unlock must preserve the untouched bytes";
}

TEST(VulkanMemorySmoke, ChecksStagedTransfersAndAllocations) {
    const auto devices = cldnn::device_query(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan).get_available_devices();
    ASSERT_FALSE(devices.empty()) << "No Vulkan GPU detected";
    auto engine = cldnn::engine::create(cldnn::engine_types::vulkan, cldnn::runtime_types::vulkan, devices.begin()->second);
    auto buffer = engine->allocate_memory(byte_layout(4096), cldnn::allocation_type::vk_buffer, false);
    vulkan_buffer_allocation_access::force_staging(*static_cast<cldnn::vulkan::vulkan_buffer&>(*buffer).get_allocation());
    auto& stream = engine->get_service_stream();
    buffer->fill(stream);
    check_disjoint_locks(*engine, *buffer, stream);
    check_strided_rows(*buffer, stream);
    check_device_copies(*engine, stream);
    auto& vulkan_engine = static_cast<cldnn::vulkan::vulkan_engine&>(*engine);
    check_mapped_non_coherent_locks(vulkan_engine, stream);
    check_padded_allocation_fallbacks(vulkan_engine, stream);
}

}  // namespace
