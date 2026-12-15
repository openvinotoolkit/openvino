// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_section_io.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/runtime/hsm_deferred_writer.hpp"

namespace ov::test {
namespace hsm {
using namespace ov::runtime::hsm;
using namespace ov::mp::hsm;
}  // namespace hsm
namespace {

constexpr hsm::DeviceId fake_device_id = hsm::private_device_id_range_start + 7;
const auto first_tag = hsm::SectionTag::make_device_tag(0, false);
const auto second_tag = hsm::SectionTag::make_device_tag(1, false);

std::string pattern(size_t size) {
    std::string bytes(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<char>('a' + i % 26);
    }
    return bytes;
}

std::string write_container(const std::string& first, const std::string& second) {
    std::stringstream stream;
    auto writer = hsm::DeferredWriter::open(stream);
    EXPECT_TRUE(writer);
    writer->add_section(fake_device_id, first_tag, ov::util::as_memory_view(first));
    writer->add_section(fake_device_id, second_tag, ov::util::as_memory_view(second));
    EXPECT_FALSE(writer->finalize());
    return stream.str();
}

std::string read_all(std::istream& stream) {
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

}  // namespace

TEST(HsmOstreamSectionEncoderTest, producer_can_patch_what_it_wrote) {
    std::stringstream stream;
    auto writer = hsm::DeferredWriter::open(stream);
    ASSERT_TRUE(writer);
    writer->add_section(fake_device_id,
                        first_tag,
                        std::make_shared<hsm::OstreamSectionEncoder>(stream, [](std::ostream& section) {
                            EXPECT_EQ(section.tellp(), std::streampos(0));
                            section << "????payload";
                            EXPECT_EQ(section.tellp(), std::streampos(11));
                            section.seekp(0);
                            section << "HEAD";
                            section.seekp(0, std::ios_base::end);
                            section << '!';
                        }));
    ASSERT_FALSE(writer->finalize());

    auto reader = hsm::Reader::open(stream);
    ASSERT_TRUE(reader);
    const auto section = reader->section(fake_device_id, first_tag.id());
    ASSERT_TRUE(section);
    const auto bytes = section->to_bytes();
    ASSERT_TRUE(bytes);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size()), "HEADpayload!");
}

TEST(HsmOstreamSectionEncoderTest, producer_cannot_seek_past_what_it_wrote) {
    std::stringstream stream;
    auto writer = hsm::DeferredWriter::open(stream);
    ASSERT_TRUE(writer);
    writer->add_section(fake_device_id,
                        first_tag,
                        std::make_shared<hsm::OstreamSectionEncoder>(stream, [](std::ostream& section) {
                            section << "abc";
                            EXPECT_FALSE(section.seekp(4));
                            section.clear();
                            EXPECT_TRUE(section.seekp(3));
                        }));
    EXPECT_FALSE(writer->finalize());
}

class HsmSectionStreamBufTest : public ::testing::TestWithParam<bool> {
protected:
    // Larger than the chunk a stream-backed section is read in.
    const std::string m_first = pattern(200 * 1024 + 3);
    const std::string m_second = "the next section";
    const std::string m_container = write_container(m_first, m_second);
    std::istringstream m_container_stream{m_container};

    std::optional<hsm::Reader> open() {
        return GetParam()
                   ? hsm::Reader::open(reinterpret_cast<const std::byte*>(m_container.data()), m_container.size())
                   : hsm::Reader::open(m_container_stream);
    }
};

TEST_P(HsmSectionStreamBufTest, reads_the_section_and_stops_at_its_end) {
    auto reader = open();
    ASSERT_TRUE(reader);
    hsm::SectionStreamBuf buffer{*reader->section(fake_device_id, first_tag.id())};
    std::istream section{&buffer};
    EXPECT_EQ(read_all(section), m_first);
    EXPECT_EQ(section.peek(), std::char_traits<char>::eof());
}

TEST_P(HsmSectionStreamBufTest, reads_in_one_call) {
    auto reader = open();
    ASSERT_TRUE(reader);
    hsm::SectionStreamBuf buffer{*reader->section(fake_device_id, first_tag.id())};
    std::istream section{&buffer};
    std::string bytes(m_first.size() + 10, '\0');
    section.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    EXPECT_EQ(section.gcount(), static_cast<std::streamsize>(m_first.size()));
    bytes.resize(m_first.size());
    EXPECT_EQ(bytes, m_first);
}

TEST_P(HsmSectionStreamBufTest, seeks_within_the_section) {
    auto reader = open();
    ASSERT_TRUE(reader);
    hsm::SectionStreamBuf buffer{*reader->section(fake_device_id, first_tag.id())};
    std::istream section{&buffer};

    std::string bytes(10, '\0');
    section.seekg(100000);
    section.read(bytes.data(), 10);
    EXPECT_EQ(bytes, m_first.substr(100000, 10));
    EXPECT_EQ(section.tellg(), std::streampos(100010));

    section.seekg(-3, std::ios_base::end);
    EXPECT_EQ(read_all(section), m_first.substr(m_first.size() - 3));

    section.clear();
    EXPECT_FALSE(section.seekg(static_cast<std::streamoff>(m_first.size() + 1)));
}

TEST_P(HsmSectionStreamBufTest, an_empty_section_reads_nothing) {
    const auto container = write_container({}, m_second);
    std::istringstream container_stream{container};
    auto reader = GetParam() ? hsm::Reader::open(reinterpret_cast<const std::byte*>(container.data()), container.size())
                             : hsm::Reader::open(container_stream);
    ASSERT_TRUE(reader);
    hsm::SectionStreamBuf buffer{*reader->section(fake_device_id, first_tag.id())};
    std::istream section{&buffer};
    EXPECT_EQ(read_all(section), "");
}

INSTANTIATE_TEST_SUITE_P(Source,
                         HsmSectionStreamBufTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "buffer" : "stream";
                         });

TEST(HsmSectionTensorTest, a_section_inside_the_container_is_a_view_of_it) {
    auto bytes = write_container(pattern(1000), "second");
    const ov::Tensor container(ov::element::u8, ov::Shape{bytes.size()}, bytes.data());
    auto reader = hsm::Reader::open(static_cast<const std::byte*>(container.data()), container.get_byte_size());
    ASSERT_TRUE(reader);

    const auto tensor = hsm::section_tensor(*reader->section(fake_device_id, second_tag.id()), container);
    ASSERT_EQ(tensor.get_byte_size(), 6u);
    const auto* base = static_cast<const char*>(container.data());
    const auto* data = static_cast<const char*>(tensor.data());
    EXPECT_TRUE(data > base && data + 6 <= base + bytes.size());
    EXPECT_EQ(std::string(data, 6), "second");
}

TEST(HsmSectionTensorTest, a_section_read_from_a_stream_is_copied) {
    const auto bytes = write_container(pattern(1000), "second");
    std::istringstream stream{bytes};
    auto reader = hsm::Reader::open(stream);
    ASSERT_TRUE(reader);

    const auto tensor = hsm::section_tensor(*reader->section(fake_device_id, second_tag.id()));
    ASSERT_EQ(tensor.get_byte_size(), 6u);
    EXPECT_EQ(std::string(static_cast<const char*>(tensor.data()), 6), "second");
}

TEST(HsmSectionTensorTest, an_empty_section_is_an_empty_tensor) {
    const auto bytes = write_container({}, "second");
    std::istringstream stream{bytes};
    auto reader = hsm::Reader::open(stream);
    ASSERT_TRUE(reader);
    EXPECT_FALSE(hsm::section_tensor(*reader->section(fake_device_id, first_tag.id())));
}

}  // namespace ov::test
