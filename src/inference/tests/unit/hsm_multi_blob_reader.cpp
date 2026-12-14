// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_multi_blob_reader.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "openvino/util/memory.hpp"

namespace ov::test {
namespace hsm = ov::runtime::hsm;
namespace {

using hsm::MultiBlobReader;
using Texts = std::vector<std::string>;
using Contexts = std::optional<Texts>;

constexpr auto alignment = ov::util::min_page_alignment;

struct EntrySpec {
    hsm::DeviceId device;
    hsm::SectionTag tag;
    std::string payload;
};

EntrySpec context(const std::string& payload) {
    return {hsm::any_device_id, hsm::shared_context_tag, payload};
}

// Avoids GCC 11's -Wstringop-overread false positive on vector::insert(it, begin, end).
template <typename Container>
void append(std::vector<uint8_t>& dst, const Container& src) {
    if (!src.empty()) {
        const auto offset = dst.size();
        dst.resize(offset + src.size());
        std::memcpy(dst.data() + offset, src.data(), src.size());
    }
}

// One HSM container: header, pointer-mode section payloads, manifest.
std::vector<uint8_t> make_container(const hsm::BlobMagic& magic, const std::vector<EntrySpec>& specs) {
    std::vector<uint8_t> payloads;
    std::vector<uint8_t> manifest(specs.size() * sizeof(hsm::ManifestEntry));
    for (size_t i = 0; i < specs.size(); ++i) {
        hsm::ManifestEntry entry{};
        entry.device = specs[i].device;
        entry.tag = specs[i].tag;
        entry.offset = sizeof(hsm::Header) + payloads.size();
        entry.size = specs[i].payload.size();
        append(payloads, specs[i].payload);
        std::memcpy(manifest.data() + i * sizeof(entry), &entry, sizeof(entry));
    }

    hsm::Header header{};
    header.magic = magic;
    header.version_major = hsm::FormatVersion::major;
    header.version_minor = hsm::FormatVersion::minor;
    header.manifest_offset = sizeof(hsm::Header) + payloads.size();
    header.manifest_size = manifest.size();
    header.container_size = header.manifest_offset + header.manifest_size;

    std::vector<uint8_t> buffer(sizeof(header));
    std::memcpy(buffer.data(), &header, sizeof(header));
    append(buffer, payloads);
    append(buffer, manifest);
    return buffer;
}

std::vector<uint8_t> make_context_blob(const std::vector<EntrySpec>& specs) {
    return make_container(hsm::BlobMagic::multi, specs);
}

std::vector<uint8_t> make_model_blob(const std::vector<EntrySpec>& specs = {
                                         {hsm::any_device_id, hsm::model_tag, "model"}}) {
    return make_container(hsm::BlobMagic::single, specs);
}

// Appends `container` at the next alignment boundary of `file`, zero-filling the gap - the layout MBW writes.
void append_aligned(std::vector<uint8_t>& file, const std::vector<uint8_t>& container) {
    file.resize(ov::util::align_size_up(file.size(), alignment));
    append(file, container);
}

std::vector<uint8_t> make_file(const std::vector<std::vector<uint8_t>>& containers) {
    std::vector<uint8_t> file;
    for (const auto& container : containers) {
        append_aligned(file, container);
    }
    return file;
}

// Mock shared-context decoder: the section's bytes as text.
const hsm::SectionDecoder<std::string> decode_text = [](const hsm::Section& section) -> std::optional<std::string> {
    const auto bytes = section.to_bytes();
    return bytes ? std::optional(std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size()))
                 : std::nullopt;
};

Contexts decode_from_buffer(const std::vector<uint8_t>& file, const hsm::SectionDecoder<std::string>& decoder) {
    const auto reader = MultiBlobReader::open(file.data(), file.size());
    return reader ? Contexts(reader->decode_shared_context(decoder)) : std::nullopt;
}

Contexts decode_from_stream(std::istream& stream, const hsm::SectionDecoder<std::string>& decoder) {
    const auto reader = MultiBlobReader::open(stream);
    return reader ? Contexts(reader->decode_shared_context(decoder)) : std::nullopt;
}

// Decodes `file` from a buffer and from a stream; both must agree.
Contexts decode(const std::vector<uint8_t>& file, const hsm::SectionDecoder<std::string>& decoder = decode_text) {
    std::stringstream stream(std::string(file.begin(), file.end()));
    const auto from_buffer = decode_from_buffer(file, decoder);
    EXPECT_EQ(from_buffer, decode_from_stream(stream, decoder));
    return from_buffer;
}

}  // namespace

static_assert(std::is_move_constructible_v<MultiBlobReader>);
static_assert(std::is_move_assignable_v<MultiBlobReader>);
static_assert(!std::is_copy_constructible_v<MultiBlobReader>);
static_assert(!std::is_copy_assignable_v<MultiBlobReader>);

// --- open() ---

TEST(HsmMultiBlobReaderTest, open_stream_rejects_a_failed_stream) {
    std::stringstream stream;
    stream.setstate(std::ios::badbit);
    EXPECT_FALSE(MultiBlobReader::open(stream).has_value());
}

TEST(HsmMultiBlobReaderTest, open_stream_rejects_a_non_seekable_stream) {
    struct NonSeekableStreamBuf : std::streambuf {};  // the base seekoff/seekpos always fail
    NonSeekableStreamBuf buf;
    std::istream stream(&buf);
    EXPECT_FALSE(MultiBlobReader::open(stream).has_value());
}

TEST(HsmMultiBlobReaderTest, open_buffer_rejects_null_data_with_a_size) {
    EXPECT_FALSE(MultiBlobReader::open(static_cast<const std::byte*>(nullptr), sizeof(hsm::Header)).has_value());
}

TEST(HsmMultiBlobReaderTest, empty_file_has_no_shared_context) {
    EXPECT_EQ(decode({}), Texts{});
}

// --- what is read ---

TEST(HsmMultiBlobReaderTest, reads_shared_context_blobs_in_file_order_skipping_model_blobs) {
    const auto file = make_file({make_model_blob(),
                                 make_context_blob({context("ctx-1")}),
                                 make_model_blob({context("in-a-model-blob")}),
                                 make_context_blob({context("ctx-2")})});
    EXPECT_EQ(decode(file), Texts({"ctx-1", "ctx-2"}));
}

TEST(HsmMultiBlobReaderTest, reads_all_shared_context_sections_of_a_blob_in_manifest_order) {
    const auto file = make_file({make_context_blob({context("a"), context("b"), context("c")})});
    EXPECT_EQ(decode(file), Texts({"a", "b", "c"}));
}

TEST(HsmMultiBlobReaderTest, ignores_other_sections_of_a_shared_context_blob) {
    const auto file = make_file({make_context_blob({
        {hsm::any_device_id, hsm::model_tag, "model"},
        {hsm::cpu_device_id, hsm::shared_context_tag, "cpu-owned"},
        context("ctx"),
        {hsm::any_device_id, hsm::SectionTag::make_device_tag(hsm::shared_context, false), "device-tag"},
    })});
    EXPECT_EQ(decode(file), Texts({"ctx"}));
}

TEST(HsmMultiBlobReaderTest, omits_sections_the_decoder_rejects) {
    const hsm::SectionDecoder<std::string> decode_all_but_skip =
        [](const hsm::Section& section) -> std::optional<std::string> {
        const auto text = decode_text(section);
        return text == "skip" ? std::nullopt : text;
    };
    const auto file =
        make_file({make_context_blob({context("a"), context("skip")}), make_context_blob({context("b")})});
    EXPECT_EQ(decode(file, decode_all_but_skip), Texts({"a", "b"}));
}

// --- where the scan stops ---

TEST(HsmMultiBlobReaderTest, reads_a_file_with_final_padding) {
    auto file = make_file({make_context_blob({context("ctx")})});
    file.resize(ov::util::align_size_up(file.size(), alignment));
    EXPECT_EQ(decode(file), Texts({"ctx"}));
}

TEST(HsmMultiBlobReaderTest, stops_at_a_zeroed_blob) {
    auto file = make_file({make_context_blob({context("before")})});
    append_aligned(file, std::vector<uint8_t>(100, 0));  // e.g. a blob rolled back by the writer
    append_aligned(file, make_context_blob({context("after")}));
    EXPECT_EQ(decode(file), Texts({"before"}));
}

TEST(HsmMultiBlobReaderTest, does_not_find_a_blob_that_is_not_aligned) {
    auto file = make_file({make_context_blob({context("aligned")})});
    append(file, make_context_blob({context("unaligned")}));  // right after the first one, no padding
    EXPECT_EQ(decode(file), Texts({"aligned"}));
}

TEST(HsmMultiBlobReaderTest, stops_at_an_unsupported_major_version) {
    auto file = make_file({make_context_blob({context("v1")})});
    auto next = make_context_blob({context("v2")});
    auto header = hsm::Header::view(next.data());
    header.version_major = hsm::FormatVersion::major + 1;
    std::memcpy(next.data(), &header, sizeof(header));
    append_aligned(file, next);
    EXPECT_EQ(decode(file), Texts({"v1"}));
}

TEST(HsmMultiBlobReaderTest, rejects_a_shared_context_blob_with_a_section_outside_the_blob) {
    auto corrupt = make_context_blob({context("ctx")});
    const auto manifest_offset = static_cast<size_t>(hsm::Header::view(corrupt.data()).manifest_offset);
    hsm::ManifestEntry entry{};
    std::memcpy(&entry, corrupt.data() + manifest_offset, sizeof(entry));
    entry.size = corrupt.size();
    std::memcpy(corrupt.data() + manifest_offset, &entry, sizeof(entry));

    EXPECT_EQ(decode(make_file({make_context_blob({context("valid")}), corrupt})), std::nullopt);
}

TEST(HsmMultiBlobReaderTest, rejects_a_truncated_shared_context_blob) {
    auto file = make_file({make_model_blob(), make_context_blob({context("ctx")})});
    file.pop_back();
    EXPECT_EQ(decode(file), std::nullopt);
}

// --- stream specifics ---

TEST(HsmMultiBlobReaderTest, open_stream_starts_at_the_current_position) {
    std::string bytes(alignment, 'P');
    const auto file = make_file({make_context_blob({context("ctx")}), make_model_blob()});
    bytes.append(file.begin(), file.end());
    std::stringstream stream(bytes);
    stream.seekg(alignment);

    EXPECT_EQ(decode_from_stream(stream, decode_text), Texts({"ctx"}));
}

}  // namespace ov::test
