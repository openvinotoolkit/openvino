// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_weights.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"

namespace ov::test {
namespace hsm = ov::runtime::hsm;
namespace {

std::string collect(const hsm::ISectionEncoder& encoder) {
    std::string encoded;
    encoder.encode([&encoded](ov::util::MemoryView chunk) {
        encoded.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
    });
    return encoded;
}

std::shared_ptr<ov::AlignedBuffer> buffer_of(const std::string& bytes) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(bytes.size());
    std::memcpy(buffer->get_ptr(), bytes.data(), bytes.size());
    return buffer;
}

hsm::WeightsEncoder::Producer write(std::string bytes) {
    return [bytes = std::move(bytes)](std::ostream& out) {
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    };
}

hsm::Section section_of(const ov::AlignedBuffer& blob) {
    hsm::ManifestEntry entry{};
    entry.tag = hsm::weights_tag;
    entry.size = blob.size();
    return hsm::Section{entry, {blob.get_ptr<std::byte>(), blob.size()}};
}

std::string text_of(const ov::AlignedBuffer& buffer) {
    return {buffer.get_ptr<char>(), buffer.size()};
}

const std::string weights_bytes{"\x00\x01\x7f\x80\xfe\xff", 6};

}  // namespace

TEST(HsmWeightsTest, round_trips_weights) {
    const auto encoded = collect(hsm::WeightsEncoder{write(weights_bytes)});
    EXPECT_EQ(encoded, weights_bytes);

    const auto blob = buffer_of(encoded);
    const auto decoded = hsm::decode_weights(section_of(*blob));
    ASSERT_TRUE(decoded);
    EXPECT_EQ(text_of(**decoded), weights_bytes);
}

TEST(HsmWeightsTest, round_trips_through_deferred_writer_and_reader) {
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = hsm::DeferredWriter::open(stream);
    ASSERT_TRUE(writer);
    ASSERT_TRUE(writer->add_section(hsm::any_device_id,
                                    hsm::weights_tag,
                                    weights_bytes.size(),
                                    std::make_shared<hsm::WeightsEncoder>(write(weights_bytes)),
                                    {ov::util::min_page_alignment, 0}));
    ASSERT_FALSE(writer->finalize());

    stream.seekg(0);
    const auto reader = hsm::Reader::open(stream);
    ASSERT_TRUE(reader);
    const auto section = reader->section(hsm::weights);
    ASSERT_TRUE(section);
    const auto decoded = hsm::decode_weights(*section);
    ASSERT_TRUE(decoded);
    EXPECT_EQ(text_of(**decoded), weights_bytes);
}

TEST(HsmWeightsTest, encoder_writes_chunks_in_order) {
    const hsm::WeightsEncoder encoder{[](std::ostream& out) {
        out << "ab" << 'c';
        out.write("de", 2);
    }};

    EXPECT_EQ(collect(encoder), "abcde");
}

TEST(HsmWeightsTest, encoder_reports_stream_position) {
    std::streampos position;
    const hsm::WeightsEncoder encoder{[&position](std::ostream& out) {
        out << "abc";
        position = out.tellp();
    }};

    EXPECT_EQ(collect(encoder), "abc");
    EXPECT_EQ(position, std::streampos{3});
}

TEST(HsmWeightsTest, encoder_stream_does_not_seek) {
    bool seek_failed = false;
    const hsm::WeightsEncoder encoder{[&seek_failed](std::ostream& out) {
        out << "abc";
        out.seekp(0);
        seek_failed = out.fail();
        out.clear();
    }};

    EXPECT_EQ(collect(encoder), "abc");
    EXPECT_TRUE(seek_failed);
}

TEST(HsmWeightsTest, size_counts_bytes_without_encoding) {
    const hsm::WeightsEncoder encoder{write(weights_bytes)};
    EXPECT_EQ(encoder.size(), weights_bytes.size());
}

TEST(HsmWeightsTest, size_rejects_failed_stream) {
    const hsm::WeightsEncoder encoder{[](std::ostream& out) {
        out.setstate(std::ios::badbit);
    }};
    EXPECT_THROW(encoder.size(), ov::AssertFailure);
}

TEST(HsmWeightsTest, encoder_generates_weights_at_encode_time) {
    auto calls = std::make_shared<int>(0);
    const hsm::WeightsEncoder encoder{[calls](std::ostream& out) {
        ++*calls;
        out << "w";
    }};
    EXPECT_EQ(*calls, 0);

    EXPECT_EQ(collect(encoder), "w");
    EXPECT_EQ(*calls, 1);
}

TEST(HsmWeightsTest, encoder_writes_same_bytes_on_every_call) {
    const hsm::WeightsEncoder encoder{write(weights_bytes)};

    EXPECT_EQ(collect(encoder), weights_bytes);
    EXPECT_EQ(collect(encoder), weights_bytes);
}

TEST(HsmWeightsTest, encoder_accepts_empty_weights) {
    const hsm::WeightsEncoder encoder{[](std::ostream&) {}};
    EXPECT_EQ(collect(encoder), "");
}

TEST(HsmWeightsTest, encoder_rejects_failed_stream) {
    const hsm::WeightsEncoder encoder{[](std::ostream& out) {
        out << "w";
        out.setstate(std::ios::badbit);
    }};
    EXPECT_THROW(collect(encoder), ov::AssertFailure);
}

TEST(HsmWeightsTest, encoder_propagates_sink_exception) {
    const hsm::WeightsEncoder encoder{write(weights_bytes)};

    OV_EXPECT_THROW(encoder.encode([](ov::util::MemoryView) {
        OPENVINO_THROW("sink failure");
    }),
                    ov::Exception,
                    testing::HasSubstr("sink failure"));
}

TEST(HsmWeightsTest, encoder_prefers_sink_exception_over_producer_reaction) {
    const hsm::WeightsEncoder encoder{[](std::ostream& out) {
        out << "w";
        OPENVINO_ASSERT(out.good(), "producer saw a broken stream");
    }};

    OV_EXPECT_THROW(encoder.encode([](ov::util::MemoryView) {
        OPENVINO_THROW("sink failure");
    }),
                    ov::Exception,
                    testing::HasSubstr("sink failure"));
}

TEST(HsmWeightsTest, encoder_reports_overflow_through_deferred_writer) {
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = hsm::DeferredWriter::open(stream);
    ASSERT_TRUE(writer);
    ASSERT_TRUE(writer->add_section(hsm::any_device_id,
                                    hsm::weights_tag,
                                    weights_bytes.size() - 1,
                                    std::make_shared<hsm::WeightsEncoder>(write(weights_bytes)),
                                    {ov::util::min_page_alignment, 0}));

    OV_EXPECT_THROW(std::ignore = writer->finalize(),
                    ov::Exception,
                    testing::HasSubstr("wrote past its declared size"));
}

TEST(HsmWeightsTest, encoder_rejects_empty_producer) {
    EXPECT_THROW(hsm::WeightsEncoder{nullptr}, ov::AssertFailure);
}

TEST(HsmWeightsTest, empty_section_decodes_to_null_buffer) {
    hsm::ManifestEntry entry{};
    entry.tag = hsm::weights_tag;
    const hsm::Section section{entry, ov::util::MemoryView{}};

    const auto decoded = hsm::decode_weights(section);
    ASSERT_TRUE(decoded);
    EXPECT_EQ(*decoded, nullptr);
}

TEST(HsmWeightsTest, decode_is_zero_copy_and_keeps_source_blob_alive) {
    auto blob = buffer_of(weights_bytes);
    const auto* const data = blob->get_ptr();
    const auto section = section_of(*blob);

    auto decoded = hsm::decode_weights(section, blob);
    ASSERT_TRUE(decoded);
    EXPECT_EQ((*decoded)->get_ptr(), data);

    const std::weak_ptr<ov::AlignedBuffer> source = blob;
    blob.reset();
    EXPECT_FALSE(source.expired());
    EXPECT_EQ(text_of(**decoded), weights_bytes);

    decoded.reset();
    EXPECT_TRUE(source.expired());
}

TEST(HsmWeightsTest, decode_copies_without_source_blob) {
    const auto blob = buffer_of(weights_bytes);

    const auto decoded = hsm::decode_weights(section_of(*blob));
    ASSERT_TRUE(decoded);
    EXPECT_NE((*decoded)->get_ptr(), blob->get_ptr());
    EXPECT_EQ(text_of(**decoded), weights_bytes);
}

TEST(HsmWeightsTest, decodes_stream_section) {
    std::istringstream stream{weights_bytes};
    hsm::ManifestEntry entry{};
    entry.tag = hsm::weights_tag;
    entry.size = weights_bytes.size();
    const hsm::Section section{entry, stream, std::streampos{0}};

    const auto decoded = hsm::decode_weights(section, buffer_of("unused"));
    ASSERT_TRUE(decoded);
    EXPECT_EQ(text_of(**decoded), weights_bytes);
}

TEST(HsmWeightsTest, decode_reports_truncated_stream_section) {
    std::istringstream stream{"abc"};
    hsm::ManifestEntry entry{};
    entry.tag = hsm::weights_tag;
    entry.size = 8;
    const hsm::Section section{entry, stream, std::streampos{0}};

    EXPECT_FALSE(hsm::decode_weights(section).has_value());
}

}  // namespace ov::test
