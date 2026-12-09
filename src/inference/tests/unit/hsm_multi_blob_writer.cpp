// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_multi_blob_writer.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>

#include "common_test_utils/common_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"

namespace ov::test {
namespace hsm = ov::runtime::hsm;
namespace {

using hsm::MultiBlobWriter;

constexpr auto alignment = ov::util::min_page_alignment;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), {}};
}

void write_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream(path, std::ios::binary) << content;
}

void write(std::ostream& stream, const std::string& content) {
    stream.write(content.data(), static_cast<std::streamsize>(content.size()));
}

ov::util::MemoryView view_of(const std::string& s) {
    return {reinterpret_cast<const std::byte*>(s.data()), s.size()};
}

// `content` placed at the next alignment boundary after `prefix`.
std::string aligned_after(const std::string& prefix, const std::string& content) {
    auto expected = prefix;
    expected.resize(ov::util::align_size_up(prefix.size(), alignment), '\0');
    return expected + content;
}

class StringEncoder final : public hsm::ISectionEncoder {
public:
    explicit StringEncoder(std::string text) : m_text(std::move(text)) {}
    void encode(const hsm::SectionSink& sink) const override {
        sink(view_of(m_text));
    }

private:
    std::string m_text;
};

MultiBlobWriter open_writer(const std::filesystem::path& path) {
    auto writer = MultiBlobWriter::open(path);
    EXPECT_TRUE(writer.has_value());
    return std::move(writer).value();
}

class HsmMultiBlobWriterTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_dir = ov::test::utils::generateTestFilePrefix() + "_mbw";
        std::filesystem::create_directories(m_dir);
        m_path = m_dir / "blobs.bin";
    }

    void TearDown() override {
        std::filesystem::remove_all(m_dir);
    }

    std::filesystem::path m_dir;
    std::filesystem::path m_path;
};

}  // namespace

static_assert(std::is_move_constructible_v<MultiBlobWriter>);
static_assert(std::is_move_assignable_v<MultiBlobWriter>);
static_assert(!std::is_copy_constructible_v<MultiBlobWriter>);
static_assert(!std::is_copy_assignable_v<MultiBlobWriter>);

// --- open() and the file's lifetime ---

TEST_F(HsmMultiBlobWriterTest, open_creates_the_file_and_missing_parent_directories) {
    const auto path = m_dir / "a" / "b" / "blobs.bin";
    auto writer = open_writer(path);
    EXPECT_TRUE(std::filesystem::is_regular_file(path));
}

TEST_F(HsmMultiBlobWriterTest, open_fails_when_the_parent_is_a_regular_file) {
    write_file(m_path, "not a directory");
    EXPECT_FALSE(MultiBlobWriter::open(m_path / "blobs.bin").has_value());
}

TEST_F(HsmMultiBlobWriterTest, created_file_left_empty_is_removed) {
    { auto writer = open_writer(m_path); }
    EXPECT_FALSE(std::filesystem::exists(m_path));
}

TEST_F(HsmMultiBlobWriterTest, created_file_with_a_blob_is_kept) {
    {
        auto writer = open_writer(m_path);
        write(writer.next_stream(), "blob");
    }
    EXPECT_EQ(read_file(m_path), "blob");
}

TEST_F(HsmMultiBlobWriterTest, existing_empty_file_is_kept) {
    write_file(m_path, "");
    { auto writer = open_writer(m_path); }
    EXPECT_TRUE(std::filesystem::exists(m_path));
}

TEST_F(HsmMultiBlobWriterTest, moved_from_writer_does_not_remove_the_file) {
    std::optional<MultiBlobWriter> owner;
    {
        auto writer = open_writer(m_path);
        owner.emplace(std::move(writer));
    }
    EXPECT_TRUE(std::filesystem::exists(m_path));
    owner.reset();
    EXPECT_FALSE(std::filesystem::exists(m_path));
}

// --- next_stream() ---

TEST_F(HsmMultiBlobWriterTest, next_stream_pads_an_existing_file_to_the_alignment) {
    write_file(m_path, "PREFIX");
    {
        auto writer = open_writer(m_path);
        write(writer.next_stream(), "blob");
    }
    EXPECT_EQ(read_file(m_path), aligned_after("PREFIX", "blob"));
}

TEST_F(HsmMultiBlobWriterTest, next_stream_does_not_pad_an_aligned_file) {
    const std::string aligned(alignment, 'x');
    write_file(m_path, aligned);
    {
        auto writer = open_writer(m_path);
        write(writer.next_stream(), "blob");
    }
    EXPECT_EQ(read_file(m_path), aligned + "blob");
}

TEST_F(HsmMultiBlobWriterTest, next_stream_starts_every_blob_aligned_and_leaves_the_last_unpadded) {
    {
        auto writer = open_writer(m_path);
        write(writer.next_stream(), "first");
        write(writer.next_stream(), "second");
    }
    EXPECT_EQ(read_file(m_path), aligned_after("first", "second"));
}

TEST_F(HsmMultiBlobWriterTest, deferred_writer_can_patch_its_header_in_the_stream) {
    write_file(m_path, "PREFIX");
    {
        auto writer = open_writer(m_path);
        auto blob_writer = hsm::DeferredWriter::open(writer.next_stream());
        ASSERT_TRUE(blob_writer.has_value());
        // An unsized section makes DeferredWriter seek back to patch the header.
        blob_writer->add_section(hsm::any_device_id, hsm::model_tag, std::make_shared<StringEncoder>("payload"));
        ASSERT_EQ(blob_writer->finalize(), std::error_code{});
    }

    const auto bytes = read_file(m_path);
    ASSERT_GT(bytes.size(), alignment);
    EXPECT_EQ(bytes.substr(0, 6), "PREFIX");
    const hsm::ContainerView blob{reinterpret_cast<const std::byte*>(bytes.data()) + alignment,
                                  bytes.size() - alignment};
    ASSERT_TRUE(blob.validate());
    const auto section = blob.section(blob.manifest());
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(section.data()), section.size()), "payload");
}

// --- next_buffer() ---

TEST_F(HsmMultiBlobWriterTest, next_buffer_maps_a_blob_at_the_alignment_after_existing_bytes) {
    write_file(m_path, "PREFIX");
    {
        auto writer = open_writer(m_path);
        const auto buffer = writer.next_buffer(4);
        ASSERT_EQ(buffer.size(), 4u);
        std::memcpy(buffer.data(), "blob", 4);
    }
    EXPECT_EQ(read_file(m_path), aligned_after("PREFIX", "blob"));
}

TEST_F(HsmMultiBlobWriterTest, next_buffer_starts_every_blob_aligned_and_leaves_the_last_unpadded) {
    {
        auto writer = open_writer(m_path);
        std::memcpy(writer.next_buffer(5).data(), "first", 5);
        std::memcpy(writer.next_buffer(6).data(), "second", 6);
    }
    EXPECT_EQ(read_file(m_path), aligned_after("first", "second"));
}

TEST_F(HsmMultiBlobWriterTest, deferred_writer_writes_into_the_buffer) {
    const std::string payload = "model";
    constexpr auto container_size = sizeof(hsm::Header) + 5 + sizeof(hsm::ManifestEntry);
    {
        auto writer = open_writer(m_path);
        const auto buffer = writer.next_buffer(container_size);
        auto blob_writer = hsm::DeferredWriter::open(buffer.data(), buffer.size());
        ASSERT_TRUE(blob_writer.has_value());
        blob_writer->add_section(hsm::any_device_id, hsm::model_tag, view_of(payload));
        ASSERT_EQ(blob_writer->finalize(), std::error_code{});
    }

    const auto bytes = read_file(m_path);
    ASSERT_EQ(bytes.size(), container_size);
    const hsm::ContainerView blob{reinterpret_cast<const std::byte*>(bytes.data()), bytes.size()};
    ASSERT_TRUE(blob.validate());
    const auto section = blob.section(blob.manifest());
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(section.data()), section.size()), payload);
}

// --- one writer uses one way of writing ---

TEST_F(HsmMultiBlobWriterTest, next_buffer_after_next_stream_throws) {
    auto writer = open_writer(m_path);
    write(writer.next_stream(), "blob");
    EXPECT_THROW(writer.next_buffer(4), ov::Exception);
}

TEST_F(HsmMultiBlobWriterTest, next_stream_after_next_buffer_throws) {
    auto writer = open_writer(m_path);
    std::memcpy(writer.next_buffer(4).data(), "blob", 4);
    EXPECT_THROW(writer.next_stream(), ov::Exception);
}

}  // namespace ov::test
