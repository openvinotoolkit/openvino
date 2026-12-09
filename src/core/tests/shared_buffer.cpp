// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/shared_buffer.hpp"

#include <gmock/gmock.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/core/weights_prefetch.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/util/mmap_object.hpp"

namespace ov::test {
using ov::SharedStreamBuffer;

TEST(shared_stream_buffer, basic_read) {
    const char test_data[] = "Hello, World!";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), sizeof(test_data) - 1);

    std::istream stream(&buffer);
    std::string result;
    stream >> result;

    EXPECT_EQ(result, "Hello,");

    stream >> result;
    EXPECT_EQ(result, "World!");
}

TEST(shared_stream_buffer, xsgetn) {
    const char test_data[] = "ABCDEFGHIJ";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), sizeof(test_data) - 1);

    char result[5] = {0};
    std::istream stream(&buffer);
    stream.read(result, 5);

    EXPECT_EQ(std::string(result, 5), "ABCDE");
    EXPECT_EQ(stream.gcount(), 5);

    stream.read(result, 5);
    EXPECT_EQ(std::string(result, 5), "FGHIJ");
    EXPECT_EQ(stream.gcount(), 5);
}

TEST(shared_stream_buffer, xsgetn_overflow) {
    const char test_data[] = "ABC";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 3);

    char result[10] = {0};
    std::istream stream(&buffer);
    stream.read(result, 10);

    EXPECT_EQ(stream.gcount(), 3);
    EXPECT_EQ(std::string(result, 3), "ABC");
}

TEST(shared_stream_buffer, underflow_and_uflow) {
    const char test_data[] = "AB";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 2);

    std::istream stream(&buffer);

    // Read using get() which uses uflow
    EXPECT_EQ(stream.get(), 'A');
    EXPECT_EQ(stream.get(), 'B');
    EXPECT_EQ(stream.get(), std::char_traits<char>::eof());
}

TEST(shared_stream_buffer, showmanyc) {
    const char test_data[] = "ABCDEFGH";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 8);

    std::istream stream(&buffer);
    EXPECT_EQ(stream.rdbuf()->in_avail(), 8);

    stream.get();
    EXPECT_EQ(stream.rdbuf()->in_avail(), 7);

    char tmp[5];
    stream.read(tmp, 5);
    EXPECT_EQ(stream.rdbuf()->in_avail(), 2);
}

TEST(shared_stream_buffer, seekoff_beg) {
    const char test_data[] = "0123456789";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 10);

    std::istream stream(&buffer);

    stream.seekg(5, std::ios_base::beg);
    EXPECT_EQ(stream.tellg(), 5);
    EXPECT_EQ(stream.get(), '5');

    stream.seekg(0, std::ios_base::beg);
    EXPECT_EQ(stream.tellg(), 0);
    EXPECT_EQ(stream.get(), '0');

    stream.seekg(9, std::ios_base::beg);
    EXPECT_EQ(stream.tellg(), 9);
    EXPECT_EQ(stream.get(), '9');
}

TEST(shared_stream_buffer, seekoff_cur) {
    const char test_data[] = "0123456789";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 10);

    std::istream stream(&buffer);

    EXPECT_EQ(stream.get(), '0');

    stream.seekg(3, std::ios_base::cur);
    EXPECT_EQ(stream.tellg(), 4);
    EXPECT_EQ(stream.get(), '4');

    stream.seekg(-2, std::ios_base::cur);
    EXPECT_EQ(stream.tellg(), 3);
    EXPECT_EQ(stream.get(), '3');
}

TEST(shared_stream_buffer, seekoff_end) {
    const char test_data[] = "0123456789";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 10);

    std::istream stream(&buffer);

    stream.seekg(-1, std::ios_base::end);
    EXPECT_EQ(stream.tellg(), 9);
    EXPECT_EQ(stream.get(), '9');

    stream.seekg(-3, std::ios_base::end);
    EXPECT_EQ(stream.tellg(), 7);
    EXPECT_EQ(stream.get(), '7');

    stream.seekg(0, std::ios_base::end);
    EXPECT_EQ(stream.tellg(), 10);
    EXPECT_EQ(stream.get(), std::char_traits<char>::eof());
}

TEST(shared_stream_buffer, seekoff_invalid) {
    const char test_data[] = "0123456789";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 10);

    std::istream stream(&buffer);

    // Try to seek beyond buffer
    stream.seekg(20, std::ios_base::beg);
    EXPECT_TRUE(stream.fail());

    stream.clear();

    // Try to seek before beginning
    stream.seekg(-5, std::ios_base::beg);
    EXPECT_TRUE(stream.fail());
}

TEST(shared_stream_buffer, seekpos) {
    const char test_data[] = "0123456789";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 10);

    std::istream stream(&buffer);

    stream.seekg(7);
    EXPECT_EQ(stream.tellg(), 7);
    EXPECT_EQ(stream.get(), '7');

    stream.seekg(2);
    EXPECT_EQ(stream.tellg(), 2);
    EXPECT_EQ(stream.get(), '2');
}

TEST(shared_stream_buffer, large_size_no_memory) {
    // Test that SharedStreamBuffer can handle size > 2^32/2 (limitation of default streambuf implementations on
    // Windows)

    char dummy_data[10] = "test";
    constexpr size_t large_size = static_cast<size_t>(3000000000ULL);  // ~2.8GB, > 2^32/2

    // Create buffer claiming to be very large
    SharedStreamBuffer buffer(dummy_data, large_size);

    std::istream stream(&buffer);

    EXPECT_EQ(stream.rdbuf()->in_avail(), large_size);

    stream.seekg(1000000000, std::ios_base::beg);
    EXPECT_EQ(stream.tellg(), 1000000000);

    stream.seekg(2000000000, std::ios_base::beg);
    EXPECT_EQ(stream.tellg(), 2000000000);

    stream.seekg(-1000000000, std::ios_base::end);
    EXPECT_EQ(stream.tellg(), large_size - 1000000000);

    stream.seekg(0, std::ios_base::end);
    EXPECT_EQ(stream.tellg(), large_size);

    stream.seekg(0, std::ios_base::beg);
    EXPECT_EQ(stream.rdbuf()->in_avail(), large_size);
}

TEST(shared_stream_buffer, read_all_data) {
    const char test_data[] = "The quick brown fox jumps over the lazy dog";
    size_t data_size = sizeof(test_data) - 1;
    SharedStreamBuffer buffer(const_cast<char*>(test_data), data_size);

    std::istream stream(&buffer);
    std::string result;
    std::getline(stream, result);

    EXPECT_EQ(result, test_data);
}

TEST(shared_stream_buffer, sequential_operations) {
    const char test_data[] = "ABCDEFGHIJKLMNOP";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 16);

    std::istream stream(&buffer);

    char buf[5] = {0};
    stream.read(buf, 4);
    EXPECT_EQ(std::string(buf, 4), "ABCD");

    stream.seekg(8, std::ios_base::beg);
    EXPECT_EQ(stream.get(), 'I');

    stream.seekg(-5, std::ios_base::cur);
    EXPECT_EQ(stream.get(), 'E');

    stream.seekg(-2, std::ios_base::end);
    EXPECT_EQ(stream.get(), 'O');
}

TEST(shared_stream_buffer, negative_offset_from_current) {
    const char test_data[] = "0123456789ABCDEF";
    SharedStreamBuffer buffer(const_cast<char*>(test_data), 16);

    std::istream stream(&buffer);

    stream.seekg(10, std::ios_base::beg);
    EXPECT_EQ(stream.tellg(), 10);
    EXPECT_EQ(stream.get(), 'A');

    stream.seekg(-5, std::ios_base::cur);
    EXPECT_EQ(stream.tellg(), 6);
    EXPECT_EQ(stream.get(), '6');

    stream.seekg(-7, std::ios_base::cur);
    EXPECT_EQ(stream.tellg(), 0);
    EXPECT_EQ(stream.get(), '0');

    // Try to seek backward beyond beginning (should fail)
    stream.seekg(5, std::ios_base::beg);
    stream.clear();
    stream.seekg(-10, std::ios_base::cur);
    EXPECT_TRUE(stream.fail());
}

// ==================== SharedBuffer Tests ====================

class SharedBufferTest : public ::testing::Test {
protected:
    static constexpr size_t test_data_size = 100;
    char test_data[test_data_size] = "Test data for SharedBuffer tests";

    std::filesystem::path m_file_path;

    void SetUp() override {
        m_file_path = ov::test::utils::generateTestFilePrefix();
        std::ofstream os(m_file_path, std::ios::binary);
        os.write(test_data, test_data_size);
    }

    void TearDown() override {
        std::filesystem::remove(m_file_path);
    }
};

// Test basic SharedBuffer with shared_ptr<void> - no descriptor
TEST_F(SharedBufferTest, basic_shared_ptr_void_no_descriptor) {
    auto shared_obj = std::make_shared<int>(42);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(test_data, test_data_size, shared_obj);

    EXPECT_EQ(buffer->size(), test_data_size);
    EXPECT_EQ(buffer->data_as<char>(), test_data);

    // No descriptor provided, so get_descriptor() should return nullptr
    EXPECT_EQ(buffer->get_descriptor(), nullptr);
}

// Test SharedBuffer<MappedMemory> auto-creates descriptor via MMapDescriptor
TEST_F(SharedBufferTest, mapped_memory_creates_descriptor) {
    auto mapped_memory = ov::load_mmap_object(m_file_path);

    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped_memory->data(),
                                                                                        mapped_memory->size(),
                                                                                        mapped_memory);

    auto desc = buffer->get_descriptor();
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->get_id(), mapped_memory->get_id());
    EXPECT_NE(desc->get_id(), 0u);
    EXPECT_EQ(desc->get_offset(), 0u);

    std::weak_ptr<ov::AlignedBuffer> weak_source;
    { weak_source = desc->get_source_buffer(); }
    auto source = weak_source.lock();
    ASSERT_NE(source, nullptr);
    EXPECT_EQ(source->data(), mapped_memory->data());
    EXPECT_EQ(source->size(), mapped_memory->size());
}

// Test get_descriptor returns nullptr for regular AlignedBuffer
TEST_F(SharedBufferTest, regular_aligned_buffer_no_descriptor) {
    ov::AlignedBuffer buffer(100);
    EXPECT_EQ(buffer.get_descriptor(), nullptr);
}

// Test SharedBuffer lifetime - shared object should be kept alive
TEST_F(SharedBufferTest, shared_object_lifetime) {
    std::weak_ptr<int> weak_obj;
    {
        auto shared_obj = std::make_shared<int>(42);
        weak_obj = shared_obj;

        auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(test_data, test_data_size, shared_obj);

        // shared_obj goes out of scope, but buffer should keep it alive
        shared_obj.reset();
        EXPECT_FALSE(weak_obj.expired());
    }
    // buffer goes out of scope, now the object should be destroyed
    EXPECT_TRUE(weak_obj.expired());
}

// Test AlignedBuffer interface
TEST_F(SharedBufferTest, aligned_buffer_interface) {
    auto shared_obj = std::make_shared<int>(42);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(test_data, test_data_size, shared_obj);

    // Access through AlignedBuffer interface
    ov::AlignedBuffer* aligned = buffer.get();
    EXPECT_EQ(aligned->size(), test_data_size);
    EXPECT_EQ(aligned->data_as<char>(), test_data);
}

// ==================== SharedBuffer with explicit descriptor Tests ====================

TEST_F(SharedBufferTest, shared_ptr_void_with_explicit_descriptor) {
    auto mapped_memory = ov::load_mmap_object(m_file_path);

    // Create a source buffer from mapped memory
    auto source = std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(mapped_memory->data(),
                                                                            mapped_memory->size(),
                                                                            mapped_memory);

    // Create a descriptor manually
    auto descriptor = ov::create_base_descriptor(42, 10, source);

    // Create SharedBuffer with explicit descriptor
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(mapped_memory->data(),
                                                                            mapped_memory->size(),
                                                                            std::shared_ptr<void>{},
                                                                            descriptor);

    auto desc = buffer->get_descriptor();
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->get_id(), 42u);

    // The data in descriptor should match the pointer and size of the buffer
    EXPECT_THROW(std::ignore = std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(test_data,
                                                                                         test_data_size,
                                                                                         std::shared_ptr<void>{},
                                                                                         descriptor),
                 ov::Exception);
}

// ==================== SharedBuffer<shared_ptr<AlignedBuffer>> subbuffer Tests ====================
TEST_F(SharedBufferTest, aligned_buffer_derived_auto_inherits_descriptor) {
    auto mapped_memory = ov::load_mmap_object(m_file_path);

    // Create a parent SharedBuffer from MappedMemory (has descriptor)
    auto parent = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped_memory->data(),
                                                                                        mapped_memory->size(),
                                                                                        mapped_memory);

    auto parent_desc = parent->get_descriptor();
    ASSERT_NE(parent_desc, nullptr);

    // Create SharedBuffer<shared_ptr<AlignedBuffer>> using 2-arg data/size constructor
    // which should auto-inherit descriptor from the shared object
    auto child = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        parent->data_as<char>() + 5,
        20,
        std::static_pointer_cast<ov::AlignedBuffer>(parent));

    auto child_desc = child->get_descriptor();
    ASSERT_NE(child_desc, nullptr);
    EXPECT_EQ(child_desc->get_id(), parent_desc->get_id());
    EXPECT_EQ(child_desc->get_offset(), 5u);
}

TEST_F(SharedBufferTest, mmap_with_offset) {
    auto mapped_memory = ov::load_mmap_object(m_file_path);

    const auto offset = 10u;
    auto parent = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped_memory->data() + offset,
                                                                                        mapped_memory->size() - offset,
                                                                                        mapped_memory);

    auto parent_desc = parent->get_descriptor();
    ASSERT_NE(parent_desc, nullptr);
    EXPECT_EQ(parent_desc->get_offset(), offset);
}

TEST_F(SharedBufferTest, mmap_source_buffer) {
    auto mapped_memory = ov::load_mmap_object(m_file_path);

    const auto offset = 10u;
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped_memory->data() + offset,
                                                                                        mapped_memory->size() - offset,
                                                                                        mapped_memory);
    auto buffer_desc = buffer->get_descriptor();
    auto source_buffer = buffer_desc->get_source_buffer();
    ASSERT_NE(buffer_desc, nullptr);
    EXPECT_EQ(buffer_desc->get_id(), mapped_memory->get_id());
    EXPECT_EQ(buffer_desc->get_offset(), offset);
    ASSERT_NE(source_buffer, nullptr);

    auto source_desc = source_buffer->get_descriptor();
    ASSERT_NE(source_desc, nullptr);
    EXPECT_EQ(source_desc->get_id(), mapped_memory->get_id());
    EXPECT_EQ(source_desc->get_offset(), 0u);
}

TEST_F(SharedBufferTest, mmap_nested_buffer) {
    auto mapped_memory = ov::load_mmap_object(m_file_path);

    const auto offset = 10u;
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped_memory->data() + offset,
                                                                                        mapped_memory->size() - offset,
                                                                                        mapped_memory);
    auto nested_buffer =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(buffer->data_as<char>() + offset,
                                                                               buffer->size() - offset,
                                                                               buffer);

    auto nested_buffer_desc = nested_buffer->get_descriptor();
    auto source_buffer = nested_buffer_desc->get_source_buffer();
    ASSERT_NE(nested_buffer_desc, nullptr);
    EXPECT_EQ(nested_buffer_desc->get_id(), mapped_memory->get_id());
    EXPECT_EQ(nested_buffer_desc->get_offset(), offset * 2);
    ASSERT_NE(source_buffer, nullptr);

    auto source_desc = source_buffer->get_descriptor();
    ASSERT_NE(source_desc, nullptr);
    EXPECT_EQ(source_desc->get_id(), mapped_memory->get_id());
    EXPECT_EQ(source_desc->get_offset(), 0u);
}

TEST_F(SharedBufferTest, specialization_overload_resolution) {
    // Test various SharedBuffer constructor variants to ensure SFINAE and overload resolution work correctly
    {
        auto src_buffer = std::make_shared<ov::AlignedBuffer>(sizeof(float) * 4000);
        {
            auto sh_buff = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
                src_buffer->data_as<char>(),
                src_buffer->size(),
                src_buffer,
                ov::create_base_descriptor(10, 5, src_buffer));

            auto desc = sh_buff->get_descriptor();
            ASSERT_NE(desc, nullptr);
            EXPECT_EQ(desc->get_id(), 10u);
            EXPECT_EQ(desc->get_offset(),
                      0u);  // offset is calculated from source buffer pointer, not constructor argument
            EXPECT_EQ(desc->get_source_buffer(), src_buffer);
        }
        {
            auto sh_buff =
                std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(src_buffer->data_as<char>(),
                                                                                       src_buffer->size(),
                                                                                       src_buffer);

            EXPECT_EQ(sh_buff->get_descriptor(), nullptr);  // no descriptor to inherit
        }
    }
    {
        auto mapped_memory = ov::load_mmap_object(m_file_path);
        {
            auto sh_buff = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(
                mapped_memory->data(),
                mapped_memory->size(),
                mapped_memory,
                ov::create_base_descriptor(10, 5, nullptr));

            auto desc = sh_buff->get_descriptor();
            ASSERT_NE(desc, nullptr);
            EXPECT_EQ(desc->get_id(), 10u);
            EXPECT_EQ(desc->get_offset(), 0u);              // no source buffer provided, so offset should be 0
            EXPECT_EQ(desc->get_source_buffer(), nullptr);  // no source buffer provided
        }
        {
            auto sh_buff = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped_memory->data(),
                                                                                                 mapped_memory->size(),
                                                                                                 mapped_memory);

            auto desc = sh_buff->get_descriptor();
            ASSERT_NE(desc, nullptr);
            EXPECT_EQ(desc->get_id(), mapped_memory->get_id());
            EXPECT_EQ(desc->get_offset(), 0u);
            EXPECT_NE(desc->get_source_buffer(), nullptr);
        }
    }
}

class MockMappedMemory final : public ov::MappedMemory {
public:
    explicit MockMappedMemory(size_t size) : m_data(size, '\0'), m_id(1) {}

    const std::byte* data() const noexcept override final {
        return reinterpret_cast<const std::byte*>(m_data.data());
    }
    std::byte* data() noexcept override final {
        return reinterpret_cast<std::byte*>(m_data.data());
    }
    size_t size() const noexcept override final {
        return m_data.size();
    }
    std::optional<uint64_t> get_id() const noexcept override {
        return m_id;
    }

    void hint_evict(size_t offset, size_t size) noexcept override {
        hint_evict_mock(offset, size);
    }

    MOCK_METHOD(void, hint_evict_mock, (size_t offset, size_t size));

    MOCK_METHOD(ov::util::PrefetchToken, hint_prefetch, (size_t offset, size_t size), (noexcept, override));

private:
    std::vector<char> m_data;
    uint64_t m_id;
};

TEST_F(SharedBufferTest, mmap_shared_buffer_calls_hint_evict_with_own_region) {
    constexpr size_t mmap_size = 1024;
    constexpr size_t buf_offset = 128;
    constexpr size_t buf_size = 256;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data() + buf_offset,
                                                                                        buf_size,
                                                                                        mock);

    EXPECT_CALL(*mock, hint_evict_mock(buf_offset, buf_size)).Times(1);
    buffer->hint_evict();
}

TEST_F(SharedBufferTest, mmap_shared_buffer_full_mapping) {
    constexpr size_t mmap_size = 512;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data(), mmap_size, mock);

    EXPECT_CALL(*mock, hint_evict_mock(0u, mmap_size)).Times(1);
    buffer->hint_evict();
}

TEST_F(SharedBufferTest, aligned_shared_buffer_propagates_to_mmap) {
    constexpr size_t mmap_size = 2048;
    constexpr size_t parent_offset = 64;
    constexpr size_t child_offset = 32;  // relative to parent data ptr
    constexpr size_t child_size = 128;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);

    auto parent = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data() + parent_offset,
                                                                                        mmap_size - parent_offset,
                                                                                        mock);

    auto child = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        parent->data_as<char>() + child_offset,
        child_size,
        std::static_pointer_cast<ov::AlignedBuffer>(parent));

    // child lives at parent_offset + child_offset inside the mmap
    EXPECT_CALL(*mock, hint_evict_mock(parent_offset + child_offset, child_size)).Times(1);
    child->hint_evict();
}

TEST_F(SharedBufferTest, no_call_when_mmap_object_is_null) {
    constexpr size_t buf_size = 64;
    std::vector<char> storage(buf_size);

    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(
        storage.data(),
        buf_size,
        std::shared_ptr<ov::MappedMemory>{} /*null*/);
    EXPECT_NO_THROW(buffer->hint_evict());
}

TEST_F(SharedBufferTest, aligned_shared_buffer_propagates_prefetch_async_to_mmap) {
    constexpr size_t mmap_size = 2048;
    constexpr size_t parent_offset = 64;
    constexpr size_t child_offset = 32;
    constexpr size_t child_size = 128;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto parent = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data() + parent_offset,
                                                                                        mmap_size - parent_offset,
                                                                                        mock);
    auto child = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        parent->data_as<char>() + child_offset,
        child_size,
        std::static_pointer_cast<ov::AlignedBuffer>(parent));

    EXPECT_CALL(*mock, hint_prefetch(parent_offset + child_offset, child_size)).Times(1);
    child->hint_prefetch();
}

TEST_F(SharedBufferTest, memory_hints_interface_evict_propagates_to_mmap) {
    constexpr size_t mmap_size = 2048;
    constexpr size_t parent_offset = 64;
    constexpr size_t child_offset = 32;
    constexpr size_t child_size = 128;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto parent = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data() + parent_offset,
                                                                                        mmap_size - parent_offset,
                                                                                        mock);
    auto child = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        parent->data() + child_offset,
        child_size,
        std::static_pointer_cast<ov::AlignedBuffer>(parent));

    EXPECT_CALL(*mock, hint_evict_mock(parent_offset + child_offset, child_size)).Times(1);
    child->hint_evict();
}

TEST_F(SharedBufferTest, memory_hints_interface_prefetch_propagates_to_mmap) {
    constexpr size_t mmap_size = 2048;
    constexpr size_t parent_offset = 64;
    constexpr size_t child_offset = 32;
    constexpr size_t child_size = 128;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto parent = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data() + parent_offset,
                                                                                        mmap_size - parent_offset,
                                                                                        mock);
    auto child = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        parent->data() + child_offset,
        child_size,
        std::static_pointer_cast<ov::AlignedBuffer>(parent));

    EXPECT_CALL(*mock, hint_prefetch(parent_offset + child_offset, child_size)).Times(1);
    child->hint_prefetch();
}

TEST_F(SharedBufferTest, data_does_not_start_async_prefetch) {
    constexpr size_t mmap_size = 256;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data(), mmap_size, mock);

    EXPECT_CALL(*mock, hint_prefetch(::testing::_, ::testing::_)).Times(0);
    EXPECT_NE(buffer->data(), nullptr);
    EXPECT_NE(buffer->data_as<char>(), nullptr);
}

TEST_F(SharedBufferTest, mutable_buffer_data_matches_shared_region) {
    constexpr size_t mmap_size = 512;
    constexpr size_t buf_offset = 100;
    constexpr size_t buf_size = 200;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data() + buf_offset,
                                                                                        buf_size,
                                                                                        mock);
    EXPECT_EQ(buffer->data(), mock->data() + buf_offset);
    EXPECT_EQ(buffer->size(), buf_size);
    EXPECT_EQ(buffer->get_properties().offset, buf_offset);
    EXPECT_EQ(buffer->get_id(), mock->get_id());
}

class MockBuffer final : public ov::util::IMutableBuffer {
public:
    explicit MockBuffer(size_t size, std::optional<uint64_t> id = std::nullopt, size_t offset = 0)
        : m_data(size),
          m_id(id) {
        m_properties.offset = offset;
    }

    const std::byte* data() const noexcept override {
        return m_data.data();
    }
    std::byte* data() noexcept override {
        return m_data.data();
    }
    size_t size() const noexcept override {
        return m_data.size();
    }
    const ov::util::MemoryProperties& get_properties() const noexcept override {
        return m_properties;
    }
    std::optional<uint64_t> get_id() const noexcept override {
        return m_id;
    }

    MOCK_METHOD(void, hint_evict, (size_t offset, size_t size), (noexcept, override));
    MOCK_METHOD(ov::util::PrefetchToken, hint_prefetch, (size_t offset, size_t size), (noexcept, override));

private:
    std::vector<std::byte> m_data;
    ov::util::MemoryProperties m_properties;
    std::optional<uint64_t> m_id;
};

TEST_F(SharedBufferTest, common_buffer_with_mmap_evict_uses_own_region) {
    constexpr size_t mmap_size = 1024;
    constexpr size_t buf_offset = 128;
    constexpr size_t buf_size = 256;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(mock->data() + buf_offset,
                                                                                         buf_size,
                                                                                         mock);

    EXPECT_CALL(*mock, hint_evict_mock(buf_offset, buf_size)).Times(1);
    buffer->hint_evict();
}

TEST_F(SharedBufferTest, common_buffer_with_mmap_prefetch_uses_own_region) {
    constexpr size_t mmap_size = 1024;
    constexpr size_t buf_offset = 128;
    constexpr size_t buf_size = 256;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(mock->data() + buf_offset,
                                                                                         buf_size,
                                                                                         mock);

    EXPECT_CALL(*mock, hint_prefetch(buf_offset, buf_size)).Times(1);
    buffer->hint_prefetch();
}

TEST_F(SharedBufferTest, common_buffer_nested_shared_buffer_propagates_to_mmap) {
    constexpr size_t mmap_size = 2048;
    constexpr size_t parent_offset = 64;
    constexpr size_t child_offset = 32;
    constexpr size_t child_size = 128;

    auto mock = std::make_shared<MockMappedMemory>(mmap_size);
    auto parent = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data() + parent_offset,
                                                                                        mmap_size - parent_offset,
                                                                                        mock);
    auto child = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(parent->data() + child_offset,
                                                                                        child_size,
                                                                                        parent);

    EXPECT_EQ(parent->get_properties().offset, parent_offset);
    EXPECT_EQ(child->get_properties().offset, parent_offset + child_offset);
    EXPECT_CALL(*mock, hint_evict_mock(parent_offset + child_offset, child_size)).Times(1);
    EXPECT_CALL(*mock, hint_prefetch(parent_offset + child_offset, child_size)).Times(1);
    child->hint_evict();
    child->hint_prefetch();
}

TEST_F(SharedBufferTest, common_buffer_whole_range_forwards_full_region) {
    constexpr size_t size = 128;

    auto source = std::make_shared<MockBuffer>(size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(source->data(), size, source);

    EXPECT_CALL(*source, hint_evict(0u, size)).Times(1);
    EXPECT_CALL(*source, hint_prefetch(0u, size)).Times(1);
    buffer->hint_evict();
    buffer->hint_prefetch();
}

TEST_F(SharedBufferTest, common_buffer_sub_range_forwards_region_inside_buffer) {
    constexpr size_t size = 128;
    constexpr size_t offset = 16;

    auto source = std::make_shared<MockBuffer>(size);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(source->data() + offset,
                                                                                         size / 2,
                                                                                         source);

    EXPECT_CALL(*source, hint_evict(offset, size / 2)).Times(1);
    EXPECT_CALL(*source, hint_prefetch(offset, size / 2)).Times(1);
    buffer->hint_evict();
    buffer->hint_prefetch();

    // a region relative to the shared buffer is shifted by its offset in the source buffer
    EXPECT_CALL(*source, hint_evict(offset + 8, 16)).Times(1);
    buffer->hint_evict(8, 16);
}

// A view [offset, offset + buffer_size) of the source buffer.
class SharedBufferRegionHintTest : public ::testing::Test {
protected:
    static constexpr size_t source_size = 128;
    static constexpr size_t offset = 16;
    static constexpr size_t buffer_size = source_size / 2;
    static constexpr auto max_size = std::numeric_limits<size_t>::max();

    std::shared_ptr<MockBuffer> source = std::make_shared<MockBuffer>(source_size);
    std::shared_ptr<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>> buffer =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(source->data() + offset,
                                                                               buffer_size,
                                                                               source);
};

TEST_F(SharedBufferRegionHintTest, size_beyond_buffer_end_is_clipped) {
    EXPECT_CALL(*source, hint_evict(offset, buffer_size)).Times(1);
    buffer->hint_evict(0, source_size);

    EXPECT_CALL(*source, hint_evict(offset + 8, buffer_size - 8)).Times(1);
    buffer->hint_evict(8, source_size);

    EXPECT_CALL(*source, hint_prefetch(offset, buffer_size)).Times(1);
    buffer->hint_prefetch(0, max_size - 1);
}

TEST_F(SharedBufferRegionHintTest, dynamic_extent_is_rest_of_buffer_not_of_source) {
    EXPECT_CALL(*source, hint_evict(offset, buffer_size)).Times(1);
    buffer->hint_evict();

    EXPECT_CALL(*source, hint_evict(offset + 8, buffer_size - 8)).Times(1);
    buffer->hint_evict(8, std::dynamic_extent);

    EXPECT_CALL(*source, hint_prefetch(offset, buffer_size)).Times(1);
    buffer->hint_prefetch();

    EXPECT_CALL(*source, hint_prefetch(offset + 8, buffer_size - 8)).Times(1);
    buffer->hint_prefetch(8, std::dynamic_extent);
}

TEST_F(SharedBufferRegionHintTest, offset_outside_buffer_is_empty_region_at_buffer_end) {
    EXPECT_CALL(*source, hint_evict(offset + buffer_size, 0)).Times(3);
    buffer->hint_evict(buffer_size, 16);
    buffer->hint_evict(source_size, std::dynamic_extent);
    buffer->hint_evict(max_size, 16);

    EXPECT_CALL(*source, hint_prefetch(offset + buffer_size, 0)).Times(1);
    buffer->hint_prefetch(max_size, 16);
}

TEST_F(SharedBufferTest, common_buffer_keeps_source_id_and_offset) {
    constexpr size_t source_offset = 64;
    constexpr size_t region_offset = 16;

    auto source = std::make_shared<MockBuffer>(128, 7, source_offset);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(source->data() + region_offset,
                                                                                         32,
                                                                                         source);

    EXPECT_EQ(buffer->get_id(), 7u);
    // the offset is within the allocation, so the offset of the source buffer is added
    EXPECT_EQ(buffer->get_properties().offset, source_offset + region_offset);
}

TEST_F(SharedBufferTest, writable_mmap_shared_buffer_has_no_id) {
    auto mapped = ov::load_mmap_object(m_file_path, 0, std::dynamic_extent, ov::MmapMode::READ_WRITE);
    ASSERT_FALSE(mapped->get_id().has_value());

    auto buffer =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped->data(), mapped->size(), mapped);
    auto nested = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(buffer->data(), 8, buffer);

    EXPECT_FALSE(buffer->get_id().has_value());
    EXPECT_FALSE(nested->get_id().has_value());
}

TEST_F(SharedBufferTest, explicit_descriptor_id_is_kept) {
    auto source = std::make_shared<ov::AlignedBuffer>(64);
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::util::IBuffer>>>(
        source->data(),
        source->size(),
        source,
        ov::create_base_descriptor(42, 0, nullptr));

    EXPECT_EQ(buffer->get_id(), 42u);
}

static std::vector<std::shared_ptr<ov::Node>> make_mapped_constants(const std::shared_ptr<MockMappedMemory>& mock,
                                                                    size_t count,
                                                                    size_t size) {
    // hint_prefetch must return a handle PrefetchScheduler::acquire() can wait on without blocking.
    ON_CALL(*mock, hint_prefetch(::testing::_, ::testing::_)).WillByDefault(::testing::Invoke([](auto, auto) {
        std::promise<void> ready;
        ready.set_value();
        return ready.get_future().share();
    }));
    auto mapped =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mock->data(), count * size, mock);
    std::vector<std::shared_ptr<ov::Node>> ops;
    for (size_t i = 0; i < count; ++i) {
        auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
            mapped->data_as<char>() + i * size,
            size,
            std::static_pointer_cast<ov::AlignedBuffer>(mapped));
        ops.push_back(std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{size}, buffer));
    }
    return ops;
}

TEST_F(SharedBufferTest, constant_evicts_only_complete_pages_of_nested_mapping) {
    const auto page = static_cast<size_t>(ov::util::get_system_page_size());
    const auto mapping = std::make_shared<MockMappedMemory>(4 * page);
    const auto base = reinterpret_cast<uintptr_t>(mapping->data());
    const auto aligned_offset = (page - base % page) % page;
    const auto root = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapping->data(),
                                                                                            mapping->size(),
                                                                                            mapping);
    const auto slice =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(mapping->data() + aligned_offset + 1,
                                                                               2 * page,
                                                                               root);
    ov::op::v0::Constant constant(ov::element::u8, ov::Shape{2 * page}, slice);
    EXPECT_CALL(*mapping, hint_evict_mock(aligned_offset + page, page)).Times(1);
    ov::wsh::Extension::hint_evict_full_pages(constant);
    ::testing::Mock::VerifyAndClearExpectations(mapping.get());

    const auto small_slice =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(mapping->data() + aligned_offset + 1,
                                                                               page - 1,
                                                                               root);
    ov::op::v0::Constant small(ov::element::u8, ov::Shape{page - 1}, small_slice);
    EXPECT_CALL(*mapping, hint_evict_mock(::testing::_, ::testing::_)).Times(0);
    ov::wsh::Extension::hint_evict_full_pages(small);
}

TEST_F(SharedBufferTest, constant_full_page_eviction_requires_descriptor) {
    const auto page = static_cast<size_t>(ov::util::get_system_page_size());
    const auto mapping = std::make_shared<MockMappedMemory>(4 * page);
    const auto root = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapping->data(),
                                                                                            mapping->size(),
                                                                                            mapping);
    const auto slice = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(mapping->data(),
                                                                                              mapping->size(),
                                                                                              root,
                                                                                              nullptr);
    ov::op::v0::Constant constant(ov::element::u8, ov::Shape{4 * page}, slice);
    EXPECT_CALL(*mapping, hint_evict_mock(::testing::_, ::testing::_)).Times(0);
    ov::wsh::Extension::hint_evict_full_pages(constant);
}

TEST_F(SharedBufferTest, constant_evicts_complete_pages_of_source_range) {
    const auto page = static_cast<size_t>(ov::util::get_system_page_size());
    const auto mapping = std::make_shared<MockMappedMemory>(6 * page);
    const auto base = reinterpret_cast<uintptr_t>(mapping->data());
    const auto aligned_offset = (page - base % page) % page;
    const auto root = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapping->data(),
                                                                                            mapping->size(),
                                                                                            mapping);
    // The constant is a small view in the last page, the evicted range lies before it.
    const auto slice = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        mapping->data() + aligned_offset + 4 * page,
        16,
        root);
    ov::op::v0::Constant constant(ov::element::u8, ov::Shape{16}, slice);

    EXPECT_CALL(*mapping, hint_evict_mock(aligned_offset + page, 2 * page)).Times(1);
    ov::wsh::Extension::hint_evict_full_pages(constant, aligned_offset + 1, 3 * page);
    ::testing::Mock::VerifyAndClearExpectations(mapping.get());

    EXPECT_CALL(*mapping, hint_evict_mock(::testing::_, ::testing::_)).Times(0);
    ov::wsh::Extension::hint_evict_full_pages(constant, aligned_offset + 1, page);
}

TEST_F(SharedBufferTest, prefetch_scheduler_keeps_lookahead_window) {
    constexpr size_t count = 4;
    constexpr size_t size = 256;

    auto mock = std::make_shared<MockMappedMemory>(count * size);
    const auto ops = make_mapped_constants(mock, count, size);

    {
        // lookahead = 2: prefetch A, B; consume A, evict A, prefetch C; consume B, evict B, prefetch D; ...
        ::testing::InSequence in_sequence;
        EXPECT_CALL(*mock, hint_prefetch(0 * size, size));
        EXPECT_CALL(*mock, hint_prefetch(1 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(0 * size, size));
        EXPECT_CALL(*mock, hint_prefetch(2 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(1 * size, size));
        EXPECT_CALL(*mock, hint_prefetch(3 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(2 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(3 * size, size));
    }

    ov::util::OrderedPrefetchScheduler scheduler(ops, 2, 0);
    for (const auto& op : ops) {
        scheduler.acquire(*op);
        scheduler.release(*op);
    }
}

TEST_F(SharedBufferTest, prefetch_scheduler_extends_lookahead_below_min_bytes) {
    constexpr size_t count = 4;
    constexpr size_t size = 256;

    auto mock = std::make_shared<MockMappedMemory>(count * size);
    const auto ops = make_mapped_constants(mock, count, size);

    {
        // lookahead = 2, min_bytes = 600: prefetch A, B, C (768 bytes); consume A, evict A, prefetch D; ...
        ::testing::InSequence in_sequence;
        EXPECT_CALL(*mock, hint_prefetch(0 * size, size));
        EXPECT_CALL(*mock, hint_prefetch(1 * size, size));
        EXPECT_CALL(*mock, hint_prefetch(2 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(0 * size, size));
        EXPECT_CALL(*mock, hint_prefetch(3 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(1 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(2 * size, size));
        EXPECT_CALL(*mock, hint_evict_mock(3 * size, size));
    }

    ov::util::OrderedPrefetchScheduler scheduler(ops, 2, 600);
    for (const auto& op : ops) {
        scheduler.acquire(*op);
        scheduler.release(*op);
    }
}

TEST_F(SharedBufferTest, prefetch_scheduler_ignores_non_file_backed_constants_in_window) {
    constexpr size_t count = 2;
    constexpr size_t size = 256;

    auto mock = std::make_shared<MockMappedMemory>(count * size);
    const auto mapped_ops = make_mapped_constants(mock, count, size);
    std::vector<std::shared_ptr<ov::Node>> ops{
        std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{size}, std::vector<uint8_t>(size)),
        std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{size}, std::vector<uint8_t>(size))};
    ops.insert(ops.end(), mapped_ops.begin(), mapped_ops.end());

    EXPECT_CALL(*mock, hint_prefetch(0 * size, size)).Times(1);
    EXPECT_CALL(*mock, hint_prefetch(1 * size, size)).Times(1);

    ov::util::OrderedPrefetchScheduler scheduler(ops, 2, 0);
    ::testing::Mock::VerifyAndClearExpectations(mock.get());
}

TEST_F(SharedBufferTest, sequential_prefetch_scheduler_slides_window) {
    constexpr size_t region_offset = 64;
    auto mock = std::make_shared<MockMappedMemory>(1024);
    const auto mapped = ov::make_tensor(ov::make_tensor(ov::element::u8, ov::Shape{1024}, mock));
    {
        // Region [64, 964) of the mapping, window = 200, step = 100; offsets below are relative to the mapping.
        ::testing::InSequence in_sequence;
        EXPECT_CALL(*mock, hint_prefetch(region_offset + 0, 100));
        EXPECT_CALL(*mock, hint_prefetch(region_offset + 100, 100));
        EXPECT_CALL(*mock, hint_prefetch(region_offset + 200, 100));
        EXPECT_CALL(*mock, hint_prefetch(region_offset + 300, 100));
        EXPECT_CALL(*mock, hint_prefetch(region_offset + 400, 100));
        EXPECT_CALL(*mock, hint_prefetch(region_offset + 500, 100));
        EXPECT_CALL(*mock, hint_evict_mock(region_offset + 0, 300));
        EXPECT_CALL(*mock, hint_evict_mock(region_offset + 300, 600));
    }

    ov::util::SequentialPrefetchScheduler scheduler(ov::Tensor{mapped, {region_offset}, {region_offset + 900}},
                                                    200,
                                                    100);
    scheduler.advance(0, 50);     // window reaches 250
    scheduler.advance(50, 350);   // a large read extends the window past its end
    scheduler.advance(350, 360);  // whole steps before 350 are evicted
    scheduler.advance(900, 900);  // the end evicts the tail
}

TEST_F(SharedBufferTest, sequential_prefetch_scheduler_accepts_i8_tensor) {
    auto mock = std::make_shared<MockMappedMemory>(1024);
    const auto mapped = ov::make_tensor(ov::make_tensor(ov::element::i8, ov::Shape{1024}, mock));
    EXPECT_CALL(*mock, hint_prefetch(0, 100));
    EXPECT_CALL(*mock, hint_prefetch(100, 100));

    ov::util::SequentialPrefetchScheduler scheduler(mapped, 200, 100);
}

TEST_F(SharedBufferTest, sequential_prefetch_scheduler_skips_non_byte_tensor) {
    auto mock = std::make_shared<MockMappedMemory>(1024);
    EXPECT_CALL(*mock, hint_prefetch(::testing::_, ::testing::_)).Times(0);
    EXPECT_CALL(*mock, hint_evict_mock(::testing::_, ::testing::_)).Times(0);

    for (const auto& [type, shape] :
         {std::pair{ov::element::f32, ov::Shape{256}}, std::pair{ov::element::u8, ov::Shape{2, 512}}}) {
        const auto mapped = ov::make_tensor(ov::make_tensor(type, shape, mock));
        ov::util::SequentialPrefetchScheduler scheduler(mapped, 200, 100);
        scheduler.advance(0, 1024);
    }
}
}  // namespace ov::test
