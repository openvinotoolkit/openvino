// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_multi_blob_writer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"

namespace ov::test {
namespace hsm = ov::runtime::hsm;
namespace {

using hsm::MultiBlobWriter;

constexpr auto alignment = ov::util::min_page_alignment;
const auto context_tag = hsm::SectionTag::make_device_tag(/*local_id=*/1, /*is_inline=*/false);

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

std::string payload_of(const hsm::ContainerView& container) {
    const auto section = container.section(container.manifest());
    return {reinterpret_cast<const char*>(section.data()), section.size()};
}

hsm::ContainerView container_at(const std::string& bytes, size_t offset) {
    return hsm::ContainerView{reinterpret_cast<const std::byte*>(bytes.data()) + offset, bytes.size() - offset};
}

hsm::ContainerView container_at(const std::vector<std::byte>& bytes, size_t offset) {
    return hsm::ContainerView{bytes.data() + offset, bytes.size() - offset};
}

void write_model(std::ostream& stream, const std::string& payload) {
    auto writer = hsm::DeferredWriter::open(stream);
    ASSERT_TRUE(writer.has_value());
    writer->add_section(hsm::any_device_id, hsm::model_tag, view_of(payload));
    ASSERT_EQ(writer->finalize(), std::error_code{});
}

MultiBlobWriter open_writer(std::ostream& stream) {
    auto writer = MultiBlobWriter::open(stream);
    EXPECT_TRUE(writer.has_value());
    return std::move(writer).value();
}

MultiBlobWriter open_writer(std::span<std::byte> dst) {
    auto writer = MultiBlobWriter::open(dst);
    EXPECT_TRUE(writer.has_value());
    return std::move(writer).value();
}

// Writes part of its section, then throws.
class ThrowingEncoder final : public hsm::ISectionEncoder {
public:
    void encode(const hsm::SectionSink& sink) const override {
        sink(view_of("partial"));
        OPENVINO_THROW("encoder blew up");
    }
};

bool all_zero(const std::string& bytes) {
    return std::ranges::all_of(bytes, [](char c) {
        return c == '\0';
    });
}

bool all_zero(std::span<const std::byte> bytes) {
    return std::ranges::all_of(bytes, [](std::byte b) {
        return b == std::byte{0};
    });
}

// An in-memory file: a seek past the end is allowed, a write past `capacity` bytes fails like on a full disk,
// and in append mode every write goes to the end.
class FileStreamBuf final : public std::streambuf {
public:
    explicit FileStreamBuf(size_t capacity, bool append = false) : m_capacity{capacity}, m_append{append} {}

    const std::string& str() const {
        return m_data;
    }

protected:
    pos_type seekoff(off_type off, std::ios::seekdir dir, std::ios::openmode which) override {
        const auto base = dir == std::ios::beg ? 0 : dir == std::ios::cur ? m_position : m_data.size();
        return seekpos(static_cast<off_type>(base) + off, which);
    }

    pos_type seekpos(pos_type pos, std::ios::openmode) override {
        if (off_type(pos) < 0) {
            return pos_type(off_type(-1));
        }
        m_position = static_cast<size_t>(off_type(pos));
        return pos;
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (m_append) {
            m_position = m_data.size();
        }
        const auto count = std::min(static_cast<size_t>(n), m_capacity - std::min(m_position, m_capacity));
        if (count > 0) {
            m_data.resize(std::max(m_data.size(), m_position + count), '\0');
            m_data.replace(m_position, count, s, count);
            m_position += count;
        }
        return static_cast<std::streamsize>(count);
    }

private:
    std::string m_data;
    size_t m_position = 0;
    size_t m_capacity;
    bool m_append;
};

}  // namespace

static_assert(std::is_move_constructible_v<MultiBlobWriter>);
static_assert(std::is_move_assignable_v<MultiBlobWriter>);
static_assert(!std::is_copy_constructible_v<MultiBlobWriter>);
static_assert(!std::is_copy_assignable_v<MultiBlobWriter>);

// --- open() ---

TEST(HsmMultiBlobWriterTest, open_stream_rejects_a_failed_stream) {
    std::stringstream stream;
    stream.setstate(std::ios::badbit);
    EXPECT_FALSE(MultiBlobWriter::open(stream).has_value());
}

TEST(HsmMultiBlobWriterTest, open_stream_rejects_a_non_seekable_stream) {
    struct NonSeekableStreamBuf : std::streambuf {};  // the base seekoff/seekpos always fail
    NonSeekableStreamBuf buf;
    std::ostream stream(&buf);
    EXPECT_FALSE(MultiBlobWriter::open(stream).has_value());
}

TEST(HsmMultiBlobWriterTest, open_buffer_rejects_a_buffer_without_data) {
    EXPECT_FALSE(MultiBlobWriter::open(std::span<std::byte>{}).has_value());
}

// --- model blobs in a stream ---

TEST(HsmMultiBlobWriterTest, begin_model_blob_pads_from_the_current_position_to_the_alignment) {
    std::stringstream stream;
    write(stream, "PREFIX");
    auto writer = open_writer(stream);
    write(writer.begin_model_blob(), "blob");
    EXPECT_EQ(stream.str(), aligned_after("PREFIX", "blob"));
}

TEST(HsmMultiBlobWriterTest, begin_model_blob_does_not_pad_an_aligned_position) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    write(writer.begin_model_blob(), "blob");
    EXPECT_EQ(stream.str(), "blob");
}

TEST(HsmMultiBlobWriterTest, begin_model_blob_starts_every_blob_aligned_and_leaves_the_last_unpadded) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    write(writer.begin_model_blob(), "first");
    write(writer.begin_model_blob(), "second");
    EXPECT_EQ(stream.str(), aligned_after("first", "second"));
}

TEST(HsmMultiBlobWriterTest, reserve_model_blob_on_a_stream_writer_throws) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    EXPECT_THROW(writer.reserve_model_blob(4), ov::Exception);
}

// --- shared-context blobs in a stream ---

TEST(HsmMultiBlobWriterTest, finalize_writes_the_sections_as_a_shared_context_blob) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    const std::string payload = "context";
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    ASSERT_EQ(writer.finalize(), std::error_code{});

    const auto bytes = stream.str();
    const auto context = container_at(bytes, 0);
    ASSERT_TRUE(context.validate());
    EXPECT_EQ(context.header().magic, hsm::BlobMagic::multi);
    EXPECT_EQ(context.header().container_size, bytes.size());
    EXPECT_EQ(payload_of(context), payload);
}

TEST(HsmMultiBlobWriterTest, finalize_without_sections_writes_nothing) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    EXPECT_EQ(writer.finalize(), std::error_code{});
    EXPECT_TRUE(stream.str().empty());
}

TEST(HsmMultiBlobWriterTest, begin_model_blob_while_a_shared_context_blob_is_open_throws) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    const std::string payload = "context";
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    EXPECT_THROW(writer.begin_model_blob(), ov::Exception);
}

TEST(HsmMultiBlobWriterTest, shared_context_and_model_blobs_interleave_aligned) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    const std::string first_context = "context-1";
    const std::string second_context = "context-2";

    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(first_context)));
    ASSERT_EQ(writer.finalize(), std::error_code{});
    write_model(writer.begin_model_blob(), "model");
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(second_context)));
    ASSERT_EQ(writer.finalize(), std::error_code{});

    const auto bytes = stream.str();
    const auto context1 = container_at(bytes, 0);
    const auto model = container_at(bytes, alignment);
    const auto context2 = container_at(bytes, 2 * alignment);
    EXPECT_EQ(context1.header().magic, hsm::BlobMagic::multi);
    EXPECT_EQ(payload_of(context1), first_context);
    EXPECT_EQ(model.header().magic, hsm::BlobMagic::single);
    EXPECT_EQ(payload_of(model), "model");
    EXPECT_EQ(context2.header().magic, hsm::BlobMagic::multi);
    EXPECT_EQ(payload_of(context2), second_context);
}

// --- buffer ---

TEST(HsmMultiBlobWriterTest, reserve_model_blob_returns_aligned_parts_of_the_buffer_with_a_zeroed_gap) {
    std::vector<std::byte> buffer(2 * alignment, std::byte{0xAB});
    auto writer = open_writer(buffer);
    const auto first = writer.reserve_model_blob(5);
    const auto second = writer.reserve_model_blob(6);

    EXPECT_EQ(first.data(), buffer.data());
    EXPECT_EQ(first.size(), 5u);
    EXPECT_EQ(second.data(), buffer.data() + alignment);
    EXPECT_EQ(second.size(), 6u);
    EXPECT_TRUE(std::all_of(buffer.begin() + 5, buffer.begin() + alignment, [](std::byte b) {
        return b == std::byte{0};
    }));
}

TEST(HsmMultiBlobWriterTest, reserve_model_blob_that_does_not_fit_throws) {
    std::vector<std::byte> buffer(alignment + 4);
    auto writer = open_writer(buffer);
    writer.reserve_model_blob(1);
    EXPECT_THROW(writer.reserve_model_blob(5), ov::Exception);
}

TEST(HsmMultiBlobWriterTest, rejected_first_section_leaves_no_shared_context_blob_open) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    const auto inline_tag = hsm::SectionTag::make_device_tag(/*local_id=*/2, /*is_inline=*/true);
    const std::string too_big_for_inline(1000, 'x');
    EXPECT_FALSE(writer.add_section(hsm::any_device_id, inline_tag, view_of(too_big_for_inline)));

    EXPECT_NO_THROW(writer.begin_model_blob());
    EXPECT_EQ(writer.finalize(), std::error_code{});
    EXPECT_TRUE(stream.str().empty());
}

TEST(HsmMultiBlobWriterTest, add_section_on_a_full_buffer_returns_false) {
    std::vector<std::byte> buffer(alignment);
    auto writer = open_writer(buffer);
    writer.reserve_model_blob(alignment);
    const std::string payload = "context";
    bool added = true;
    EXPECT_NO_THROW(added = writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    EXPECT_FALSE(added);
    EXPECT_EQ(writer.finalize(), std::error_code{});
}

TEST(HsmMultiBlobWriterTest, add_section_on_a_stream_that_fails_while_padding_returns_false) {
    FileStreamBuf buf{10};  // no room for the padding up to the next blob
    std::ostream stream(&buf);
    write(stream, "PREFIX");
    auto writer = open_writer(stream);
    const std::string payload = "context";
    bool added = true;
    EXPECT_NO_THROW(added = writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    EXPECT_FALSE(added);
}

TEST(HsmMultiBlobWriterTest, add_section_on_a_stream_throwing_while_padding_lets_the_exception_through) {
    FileStreamBuf buf{10};
    std::ostream stream(&buf);
    write(stream, "PREFIX");
    auto writer = open_writer(stream);
    stream.exceptions(std::ios::badbit);
    const std::string payload = "context";
    EXPECT_THROW(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)), std::ios_base::failure);
}

TEST(HsmMultiBlobWriterTest, discard_after_a_reserve_that_does_not_fit_keeps_the_previous_blob) {
    std::vector<std::byte> buffer(alignment + 4);
    auto writer = open_writer(buffer);
    std::ranges::fill(writer.reserve_model_blob(3), std::byte{'x'});
    EXPECT_THROW(writer.reserve_model_blob(5), ov::Exception);
    writer.discard();

    EXPECT_EQ(buffer[0], std::byte{'x'});
    EXPECT_EQ(buffer[2], std::byte{'x'});
}

TEST(HsmMultiBlobWriterTest, begin_model_blob_on_a_buffer_writer_throws) {
    std::vector<std::byte> buffer(alignment);
    auto writer = open_writer(buffer);
    EXPECT_THROW(writer.begin_model_blob(), ov::Exception);
}

TEST(HsmMultiBlobWriterTest, shared_context_blob_in_a_buffer_is_followed_by_an_aligned_model_blob) {
    std::vector<std::byte> buffer(2 * alignment);
    auto writer = open_writer(buffer);
    const std::string payload = "context";
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    ASSERT_EQ(writer.finalize(), std::error_code{});
    const auto model = writer.reserve_model_blob(4);

    const auto context = container_at(buffer, 0);
    ASSERT_TRUE(context.validate());
    EXPECT_EQ(context.header().magic, hsm::BlobMagic::multi);
    EXPECT_EQ(payload_of(context), payload);
    EXPECT_EQ(model.data(), buffer.data() + alignment);
}

// --- a failed or discarded blob is replaced by the next one ---

TEST(HsmMultiBlobWriterTest, shared_context_blob_failing_with_an_exception_is_rolled_back) {
    std::stringstream stream;
    write(stream, "PREFIX");
    auto writer = open_writer(stream);
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, 100, std::make_shared<ThrowingEncoder>()));
    EXPECT_THROW(writer.finalize(), ov::Exception);
    EXPECT_TRUE(all_zero(stream.str().substr(alignment)));

    write_model(writer.begin_model_blob(), "model");
    const auto bytes = stream.str();
    EXPECT_EQ(bytes.substr(0, 6), "PREFIX");
    const auto model = container_at(bytes, alignment);
    ASSERT_TRUE(model.validate());
    EXPECT_EQ(payload_of(model), "model");
    EXPECT_TRUE(all_zero(bytes.substr(alignment + model.header().container_size)));
}

TEST(HsmMultiBlobWriterTest, discarded_model_blob_in_a_stream_is_replaced_by_the_next_one) {
    std::stringstream stream;
    write(stream, "PREFIX");
    auto writer = open_writer(stream);
    write(writer.begin_model_blob(), std::string(100, 'x'));  // a blob whose writer gave up halfway
    writer.discard();
    EXPECT_TRUE(all_zero(stream.str().substr(alignment)));

    write_model(writer.begin_model_blob(), "model");
    const auto bytes = stream.str();
    EXPECT_EQ(bytes.substr(0, 6), "PREFIX");
    const auto model = container_at(bytes, alignment);
    ASSERT_TRUE(model.validate());
    EXPECT_EQ(payload_of(model), "model");
    EXPECT_TRUE(all_zero(bytes.substr(alignment + model.header().container_size)));
}

TEST(HsmMultiBlobWriterTest, shared_context_blob_failing_with_a_full_stream_is_rolled_back) {
    FileStreamBuf buf{alignment + 80};  // room for the blob's header, not for its whole payload
    std::ostream stream(&buf);
    write(stream, "PREFIX");
    auto writer = open_writer(stream);
    const std::string payload(100, 'c');
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    EXPECT_EQ(writer.finalize(), hsm::WriteErrc::write_failed);
    EXPECT_TRUE(stream.good());
    EXPECT_EQ(buf.str().substr(0, 6), "PREFIX");
    EXPECT_TRUE(all_zero(buf.str().substr(alignment)));

    write_model(writer.begin_model_blob(), "m");
    const auto bytes = buf.str();
    const auto model = container_at(bytes, alignment);
    ASSERT_TRUE(model.validate());
    EXPECT_EQ(payload_of(model), "m");
}

TEST(HsmMultiBlobWriterTest, discard_recovers_a_failed_stream) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    write(writer.begin_model_blob(), std::string(100, 'x'));
    stream.setstate(std::ios::failbit);  // the blob's writer failed the stream halfway
    writer.discard();
    EXPECT_TRUE(stream.good());
    EXPECT_TRUE(all_zero(stream.str()));

    write_model(writer.begin_model_blob(), "model");
    const auto bytes = stream.str();
    const auto model = container_at(bytes, 0);
    ASSERT_TRUE(model.validate());
    EXPECT_EQ(payload_of(model), "model");
}

TEST(HsmMultiBlobWriterTest, shared_context_blob_that_does_not_fit_the_buffer_is_rolled_back) {
    std::vector<std::byte> buffer(alignment + 64, std::byte{0xAB});
    auto writer = open_writer(buffer);
    const std::string payload(buffer.size(), 'c');
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    EXPECT_EQ(writer.finalize(), hsm::WriteErrc::write_failed);
    constexpr auto written = sizeof(hsm::Header);  // the payload didn't fit, only the header was written
    EXPECT_TRUE(all_zero(std::span<const std::byte>{buffer}.first(written)));
    EXPECT_EQ(buffer[written], std::byte{0xAB});

    EXPECT_EQ(writer.reserve_model_blob(4).data(), buffer.data());
}

TEST(HsmMultiBlobWriterTest, shared_context_blob_failing_in_a_stream_zeroes_only_what_it_wrote) {
    std::stringstream stream;
    write(stream, std::string(3 * alignment, 'T'));  // existing content after the blob's place
    stream.seekp(0);
    auto writer = open_writer(stream);
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, 100, std::make_shared<ThrowingEncoder>()));
    EXPECT_THROW(writer.finalize(), ov::Exception);

    constexpr auto written = sizeof(hsm::Header) + 7;  // the header and the encoder's "partial"
    const auto bytes = stream.str();
    EXPECT_TRUE(all_zero(bytes.substr(0, written)));
    EXPECT_EQ(bytes.substr(written), std::string(3 * alignment - written, 'T'));
}

TEST(HsmMultiBlobWriterTest, shared_context_blob_in_an_append_mode_stream_fails) {
    FileStreamBuf buf{std::numeric_limits<size_t>::max(), /*append=*/true};
    std::ostream stream(&buf);
    auto writer = open_writer(stream);
    const std::string payload = "context";
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    EXPECT_EQ(writer.finalize(), hsm::WriteErrc::write_failed);
}

TEST(HsmMultiBlobWriterTest, discard_of_an_unwritten_blob_past_the_end_writes_nothing) {
    FileStreamBuf buf{4 * alignment};  // bounds the zeros a broken discard() would write
    std::ostream stream(&buf);
    write(stream, "PREFIX");
    stream.seekp(alignment);
    auto writer = open_writer(stream);
    writer.begin_model_blob();
    writer.discard();
    EXPECT_TRUE(stream.good());
    EXPECT_EQ(buf.str(), "PREFIX");
    EXPECT_EQ(stream.tellp(), std::streampos(alignment));
}

TEST(HsmMultiBlobWriterTest, discarded_model_blob_in_a_buffer_is_replaced_by_the_next_one) {
    std::vector<std::byte> buffer(alignment, std::byte{0xAB});
    auto writer = open_writer(buffer);
    std::ranges::fill(writer.reserve_model_blob(5), std::byte{'x'});
    writer.discard();
    EXPECT_TRUE(all_zero(std::span<const std::byte>{buffer}.first(5)));
    EXPECT_EQ(buffer[5], std::byte{0xAB});  // beyond the reserved part

    EXPECT_EQ(writer.reserve_model_blob(6).data(), buffer.data());
}

TEST(HsmMultiBlobWriterTest, discarded_model_blob_in_a_stream_zeroes_only_what_was_written) {
    std::stringstream stream;
    write(stream, std::string(3 * alignment, 'T'));  // existing content after the blob
    stream.seekp(0);
    auto writer = open_writer(stream);
    write(writer.begin_model_blob(), std::string(100, 'x'));
    writer.discard();

    const auto bytes = stream.str();
    EXPECT_TRUE(all_zero(bytes.substr(0, 100)));
    EXPECT_EQ(bytes.substr(100), std::string(3 * alignment - 100, 'T'));
    EXPECT_EQ(stream.tellp(), std::streampos(0));
}

TEST(HsmMultiBlobWriterTest, discard_does_not_touch_a_finished_shared_context_blob) {
    std::stringstream stream;
    auto writer = open_writer(stream);
    const std::string payload = "context";
    ASSERT_TRUE(writer.add_section(hsm::any_device_id, context_tag, view_of(payload)));
    ASSERT_EQ(writer.finalize(), std::error_code{});
    writer.discard();

    const auto bytes = stream.str();
    const auto context = container_at(bytes, 0);
    ASSERT_TRUE(context.validate());
    EXPECT_EQ(payload_of(context), payload);
}

}  // namespace ov::test
