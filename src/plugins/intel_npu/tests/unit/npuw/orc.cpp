// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "orc.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "lazy_tensor.hpp"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace {

using namespace ov::npuw::orc;

TEST(NpuwOrc, DetachedGeneratedConstantKeepsPackedDataForExport) {
    const std::array<uint8_t, 4> payload{0x10, 0x32, 0x54, 0x76};
    const ov::Shape shape{8};
    auto constant = std::make_shared<ov::op::v0::Constant>(ov::element::u4, shape, payload.data());
    using Marker = ov::frontend::gguf::DecodedGGUFConstant;
    constant->get_rt_info()[Marker::get_type_info_static()] = Marker{};
    const std::weak_ptr<ov::op::v0::Constant> owner = constant;
    ov::npuw::weights::op::Const lazy(constant);
    constant.reset();
    lazy.detach();
    ASSERT_FALSE(owner.expired());

    std::ostringstream output;
    auto writer = Stream::writer(output);
    lazy.serialize(writer);
    EXPECT_TRUE(owner.expired());

    std::istringstream input(output.str());
    auto reader = Stream::reader(input);
    ov::npuw::weights::op::Const restored;
    restored.serialize(reader);
    const auto tensor = restored.eval();
    EXPECT_EQ(tensor.get_element_type(), ov::element::u4);
    EXPECT_EQ(tensor.get_shape(), shape);
    ASSERT_EQ(tensor.get_byte_size(), payload.size());
    EXPECT_EQ(std::memcmp(tensor.data(), payload.data(), payload.size()), 0);
}

TEST(NpuwOrc, UnmarkedConstantExportsOriginalSnapshot) {
    ov::Tensor source(ov::element::u8, {1});
    source.data<uint8_t>()[0] = 17;
    ov::npuw::weights::op::Const lazy(std::make_shared<ov::op::v0::Constant>(source));
    lazy.detach();
    source.data<uint8_t>()[0] = 23;
    std::ostringstream output;
    auto writer = Stream::writer(output);
    lazy.serialize(writer);
    std::istringstream input(output.str());
    auto reader = Stream::reader(input);
    ov::npuw::weights::op::Const restored;
    restored.serialize(reader);
    EXPECT_EQ(restored.eval().data<uint8_t>()[0], 17);
}

// Small sequential TypeIds that fit in u16.
constexpr TypeId TYPE_NCMD = 0x0001u;
constexpr TypeId TYPE_META = 0x0002u;
constexpr TypeId TYPE_PART = 0x0003u;
constexpr TypeId TYPE_WGHT = 0x0004u;
constexpr TypeId TYPE_TEST = 0x0005u;
constexpr TypeId TYPE_UNKNOWN = 0xFFFFu;

const SchemaUUID TEST_UUID =
    {0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10};

struct BlobSummary {
    std::uint32_t subgraph_count = 0u;
    std::vector<std::string> devices;
};

void serialize(Stream& stream, BlobSummary& value) {
    stream & value.subgraph_count & value.devices;
}

struct MetaV1 {
    static constexpr Version kVersion = 1u;

    std::uint32_t subgraph_count = 0u;
    std::vector<std::string> devices;

    void serialize(Stream& stream) {
        stream & subgraph_count & devices;
    }
};

struct MetaV2 : MetaV1 {
    ORC_DECLARE_VERSION(MetaV2, MetaV1)

    bool weightless = false;

    void serialize(Stream& stream) {
        Prev::serialize(stream);
        stream & weightless;
    }
};

struct MetaV3 : MetaV2 {
    ORC_DECLARE_VERSION(MetaV3, MetaV2)

    std::string layout;

    void serialize(Stream& stream) {
        Prev::serialize(stream);
        stream & layout;
    }
};

void expect_blob_summary(const BlobSummary& expected, const BlobSummary& actual) {
    EXPECT_EQ(expected.subgraph_count, actual.subgraph_count);
    EXPECT_EQ(expected.devices, actual.devices);
}

struct CounterMeta {
    static constexpr Version kVersion = 0u;
    std::uint32_t value = 0u;

    // Tiny fixed payload used to prove that scoped sections can stream inline metadata
    // before nested ORC children without going through the higher-level Section tree API.
    void serialize(Stream& stream) {
        stream & value;
    }
};

}  // namespace

TEST(OrcTest, FileRoundTripsNestedSections) {
    const BlobSummary meta{2u, {"NPU"}};
    const BlobSummary part{7u, {"prefill", "decode"}};
    const BlobSummary wght{1u, {"lazy"}};

    const auto root =
        Section::container(TYPE_NCMD,
                           1u,
                           {make_payload_section(TYPE_META, 1u, meta),
                            Section::container(TYPE_PART, 1u, {make_payload_section(TYPE_TEST, 1u, part)}),
                            make_payload_section(TYPE_WGHT, 1u, wght)});

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    write_file(buffer, root, TEST_UUID);

    const auto decoded = read_file(buffer);
    ASSERT_TRUE(decoded.is_container());
    ASSERT_EQ(decoded.type, TYPE_NCMD);
    ASSERT_EQ(decoded.children.size(), 3u);

    EXPECT_EQ(decoded.children[0].type, TYPE_META);
    expect_blob_summary(meta, decode<BlobSummary>(decoded.children[0].payload));

    EXPECT_TRUE(decoded.children[1].is_container());
    ASSERT_EQ(decoded.children[1].children.size(), 1u);
    expect_blob_summary(part, decode<BlobSummary>(decoded.children[1].children[0].payload));

    EXPECT_EQ(decoded.children[2].type, TYPE_WGHT);
    expect_blob_summary(wght, decode<BlobSummary>(decoded.children[2].payload));
}

TEST(OrcTest, RejectsTruncatedFile) {
    const auto root =
        Section::container(TYPE_NCMD, 1u, {make_payload_section(TYPE_META, 1u, BlobSummary{3u, {"NPU"}})});

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    write_file(buffer, root, TEST_UUID);

    auto bytes = buffer.str();
    ASSERT_FALSE(bytes.empty());
    bytes.pop_back();

    std::stringstream truncated(bytes, std::ios::in | std::ios::out | std::ios::binary);
    EXPECT_THROW(read_file(truncated), ov::Exception);
}

TEST(OrcTest, RejectsLeafSizeExceedingAvailableDataBeforeAllocation) {
    SectionHeader header{TYPE_TEST,
                         1u,
                         static_cast<SectionFlags>(SectionFlag::LEAF),
                         std::numeric_limits<std::size_t>::max()};
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(buffer);
    writer & header;

    auto reader = Stream::reader(buffer);
    Section section;
    EXPECT_THROW(reader & section, ov::Exception);
    EXPECT_EQ(section.payload.capacity(), 0u);
}

TEST(OrcTest, RejectsContainerSizeExceedingAvailableDataBeforeAllocation) {
    SectionHeader header{TYPE_TEST, 1u, 0u, std::numeric_limits<std::size_t>::max()};
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(buffer);
    writer & header;

    auto reader = Stream::reader(buffer);
    Section section;
    EXPECT_THROW(reader & section, ov::Exception);
    EXPECT_TRUE(section.children.empty());
}

// A forged element count must not drive an unbounded vector::reserve()
// before any element has actually been decoded.
TEST(OrcTest, RejectsOversizedVectorCountBeforeReserve) {
    const std::size_t forged_count = 0x10000000ULL;  // ~268M elements => multi-GB reserve<uint64_t> if unguarded
    std::array<std::byte, sizeof(forged_count)> payload{};
    std::memcpy(payload.data(), &forged_count, sizeof(forged_count));

    auto reader = Stream::memory_reader(payload.data(), payload.size());
    std::vector<std::uint64_t> decoded;
    EXPECT_THROW(reader & decoded, ov::Exception);
    EXPECT_EQ(decoded.capacity(), 0u);
}

// Same forged count, but through an istream-backed Stream::reader — the actual path
// used by CompiledModel/LLMCompiledModel to decode embedded ParameterVector/NodeVector
// metadata. The available-byte preflight must reject it before reserve().
TEST(OrcTest, RejectsOversizedVectorCountViaIstreamReaderBeforeReserve) {
    const std::size_t forged_count = 0x10000000ULL;  // ~268M elements, no element data follows
    std::array<std::byte, sizeof(forged_count)> payload{};
    std::memcpy(payload.data(), &forged_count, sizeof(forged_count));

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    buffer.write(reinterpret_cast<const char*>(payload.data()), payload.size());

    auto reader = Stream::reader(buffer);
    std::vector<std::uint64_t> decoded;
    EXPECT_THROW(reader & decoded, ov::Exception);
    EXPECT_EQ(decoded.capacity(), 0u);
}

TEST(OrcTest, AcceptsVectorCountMatchingAvailableElements) {
    const std::size_t count = 1u;
    const std::uint64_t element = 7u;
    std::array<std::byte, sizeof(count) + sizeof(element)> payload{};
    std::memcpy(payload.data(), &count, sizeof(count));
    std::memcpy(payload.data() + sizeof(count), &element, sizeof(element));

    auto reader = Stream::memory_reader(payload.data(), payload.size());
    std::vector<std::uint64_t> decoded;
    reader & decoded;
    EXPECT_EQ(decoded, std::vector<std::uint64_t>({7u}));
}

TEST(OrcTest, StringRejectsSizeExceedingRemainingMemoryPayloadBeforeAllocation) {
    const auto claimed_size = std::numeric_limits<std::size_t>::max();
    std::vector<std::byte> payload(sizeof(claimed_size) + 1u);
    std::memcpy(payload.data(), &claimed_size, sizeof(claimed_size));

    auto stream = Stream::memory_reader(payload.data(), payload.size());
    std::string value;

    OV_EXPECT_THROW_HAS_SUBSTRING(stream & value, ov::Exception, "exceeds remaining payload 1");
}

TEST(OrcTest, StringRejectsSizeExceedingInputStreamPayloadBeforeAllocation) {
    const auto claimed_size = std::numeric_limits<std::size_t>::max();
    std::string payload(sizeof(claimed_size) + 1u, 'x');
    std::memcpy(payload.data(), &claimed_size, sizeof(claimed_size));

    std::istringstream input(payload, std::ios::in | std::ios::binary);
    auto stream = Stream::reader(input);
    std::string value;

    OV_EXPECT_THROW_HAS_SUBSTRING(stream & value, ov::Exception, "exceeds remaining payload 1");
}

TEST(OrcTest, StringRoundTripsThroughInputStream) {
    std::string original(200u * 1024u + 7u, '\0');
    for (std::size_t idx = 0; idx < original.size(); ++idx) {
        original[idx] = static_cast<char>(idx % 251u);
    }

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(buffer);
    writer & original;

    auto reader = Stream::reader(buffer);
    std::string restored;
    reader & restored;

    EXPECT_EQ(restored, original);
}

TEST(OrcTest, ScopedSectionsRoundTripMetadataBeforeChildren) {
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    write_file_header(buffer, TEST_UUID);
    with_section(buffer, TYPE_NCMD, CounterMeta::kVersion, 0u, [&] {
        auto root_stream = Stream::writer(buffer);
        CounterMeta root_meta{2u};
        root_stream & root_meta;

        with_section(buffer, TYPE_TEST, CounterMeta::kVersion, 0u, [&] {
            auto child_stream = Stream::writer(buffer);
            CounterMeta child_meta{7u};
            child_stream & child_meta;
        });
    });

    EXPECT_EQ(read_file_header(buffer).schema_uuid, TEST_UUID);

    ScopedReadSection root(buffer);
    EXPECT_EQ(root.header().type, TYPE_NCMD);
    auto root_stream = Stream::reader(buffer);
    CounterMeta root_meta;
    root_stream & root_meta;
    EXPECT_EQ(root_meta.value, 2u);

    ScopedReadSection child(buffer);
    EXPECT_EQ(child.header().type, TYPE_TEST);
    auto child_stream = Stream::reader(buffer);
    CounterMeta child_meta;
    child_stream & child_meta;
    EXPECT_EQ(child_meta.value, 7u);
    child.expect_end();
    root.expect_end();
}

TEST(OrcTest, ScopedSectionRejectsHeaderOutsideParentBeforeReading) {
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    with_leaf_section(buffer, TYPE_TEST, 0u, [] {});
    const auto position = buffer.tellg();
    OV_EXPECT_THROW_HAS_SUBSTRING(ScopedReadSection(buffer, 1u), ov::Exception, "header exceeds remaining parent");
    EXPECT_EQ(buffer.tellg(), position);
}

TEST(OrcTest, ScopedSectionRejectsBodyOutsideParent) {
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    with_leaf_section(buffer, TYPE_TEST, 0u, [&] {
        auto writer = Stream::writer(buffer);
        std::uint32_t value = 7u;
        writer & value;
    });
    OV_EXPECT_THROW_HAS_SUBSTRING(ScopedReadSection(buffer, buffer.str().size() - 1u),
                                  ov::Exception,
                                  "exceeds remaining payload");
}

TEST(OrcTest, ScopedSectionReaderRejectsFieldOutsideBodyBeforeReading) {
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    with_leaf_section(buffer, TYPE_META, 0u, [] {});
    auto writer = Stream::writer(buffer);
    std::uint32_t value = 7u;
    writer & value;
    ScopedReadSection section(buffer);
    auto reader = section.reader();
    const auto position = buffer.tellg();
    OV_EXPECT_THROW_HAS_SUBSTRING(reader & value, ov::Exception, "ORC read exceeds bounded input stream");
    EXPECT_EQ(buffer.tellg(), position);
}

TEST(OrcTest, RejectsScopedSectionSizeExceedingAvailableDataDuringConstruction) {
    SectionHeader header{TYPE_TEST, 1u, static_cast<SectionFlags>(SectionFlag::LEAF), 1u};
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(buffer);
    writer & header;

    OV_EXPECT_THROW_HAS_SUBSTRING(ScopedReadSection section(buffer),
                                  ov::Exception,
                                  "ORC section size exceeds available stream data");
}

TEST(OrcTest, ScopedSectionRejectsBodyOutsideStreamWithLargerParentLimit) {
    SectionHeader header{TYPE_TEST, 1u, static_cast<SectionFlags>(SectionFlag::LEAF), 1u};
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(buffer);
    writer & header;

    OV_EXPECT_THROW_HAS_SUBSTRING(ScopedReadSection(buffer, buffer.str().size() + 1u),
                                  ov::Exception,
                                  "ORC section size exceeds available stream data");
}

TEST(OrcTest, IsOrcReturnsTrueForValidBlob) {
    const auto root =
        Section::container(TYPE_NCMD, 1u, {make_payload_section(TYPE_META, 1u, BlobSummary{1u, {"NPU"}})});

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    write_file(buffer, root, TEST_UUID);

    // is_orc must return a header and leave the stream at its original position
    const auto header = is_orc(buffer);
    ASSERT_TRUE(header.has_value());
    EXPECT_EQ(header->version, 0u);
    EXPECT_EQ(header->schema_uuid, TEST_UUID);
    // read_file must still work after the probe
    EXPECT_NO_THROW(read_file(buffer));
}

TEST(OrcTest, IsOrcReturnsFalseForGarbage) {
    std::stringstream buffer("not an orc blob", std::ios::in | std::ios::out | std::ios::binary);
    EXPECT_FALSE(is_orc(buffer).has_value());
}

TEST(OrcTest, TryReadBytesAdvancesOnSuccessAndRollsBackOnFailure) {
    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    buffer.write("abcdef", 6);

    std::array<char, 3> prefix{};
    EXPECT_TRUE(try_read_bytes(buffer, prefix.data(), prefix.size()));
    EXPECT_EQ(std::string(prefix.data(), prefix.size()), "abc");
    EXPECT_EQ(buffer.tellg(), std::streampos{3});

    std::array<char, 8> oversized{};
    const auto pos_before_failure = buffer.tellg();
    EXPECT_FALSE(try_read_bytes(buffer, oversized.data(), oversized.size()));
    EXPECT_EQ(buffer.tellg(), pos_before_failure);
}

TEST(OrcTest, SchemaSkipsUnknownOptionalChildren) {
    const auto root = Section::container(TYPE_NCMD,
                                         1u,
                                         {make_payload_section(TYPE_META, 1u, BlobSummary{2u, {"NPU"}}),
                                          Section::raw(TYPE_UNKNOWN,
                                                       1u,
                                                       std::vector<std::byte>{std::byte{0xAB}, std::byte{0xCD}},
                                                       static_cast<SectionFlags>(SectionFlag::OPTIONAL)),
                                          make_payload_section(TYPE_WGHT, 1u, BlobSummary{1u, {"lazy"}})});

    Schema schema;
    schema.register_loader<BlobSummary>(TYPE_META, [](const Section& section, const Schema&) {
        return decode<BlobSummary>(section.payload);
    });
    schema.register_loader<BlobSummary>(TYPE_WGHT, [](const Section& section, const Schema&) {
        return decode<BlobSummary>(section.payload);
    });

    const auto children = schema.load_children(root);
    ASSERT_EQ(children.size(), 2u);
    EXPECT_EQ(children[0].type, TYPE_META);
    EXPECT_EQ(children[1].type, TYPE_WGHT);

    expect_blob_summary(BlobSummary{2u, {"NPU"}}, std::any_cast<BlobSummary>(children[0].value));
    expect_blob_summary(BlobSummary{1u, {"lazy"}}, std::any_cast<BlobSummary>(children[1].value));
}

TEST(OrcTest, SchemaRejectsUnknownRequiredChildren) {
    const auto root = Section::container(TYPE_NCMD,
                                         1u,
                                         {make_payload_section(TYPE_META, 1u, BlobSummary{2u, {"NPU"}}),
                                          Section::raw(TYPE_UNKNOWN, 1u, std::vector<std::byte>{std::byte{0xAA}})});

    Schema schema;
    schema.register_loader<BlobSummary>(TYPE_META, [](const Section& section, const Schema&) {
        return decode<BlobSummary>(section.payload);
    });

    EXPECT_THROW(schema.load_children(root), ov::Exception);
}

TEST(OrcTest, SchemaRejectsDuplicateRegistration) {
    Schema schema;
    schema.register_loader<BlobSummary>(TYPE_META, [](const Section& section, const Schema&) {
        return decode<BlobSummary>(section.payload);
    });

    EXPECT_THROW(
        {
            schema.register_loader<BlobSummary>(TYPE_META, [](const Section& section, const Schema&) {
                return decode<BlobSummary>(section.payload);
            });
        },
        ov::Exception);
}

TEST(OrcTest, SchemaRejectsTypedMismatch) {
    const auto section = make_payload_section(TYPE_META, 1u, BlobSummary{2u, {"NPU"}});

    Schema schema;
    schema.register_loader<BlobSummary>(TYPE_META, [](const Section& payload, const Schema&) {
        return decode<BlobSummary>(payload.payload);
    });

    EXPECT_THROW(schema.load<std::string>(section), ov::Exception);
}

TEST(OrcTest, LoadVersionedPayloadMigratesAcrossVersions) {
    Schema schema;
    schema.register_loader<MetaV3>(TYPE_META, [](const Section& section, const Schema&) {
        return load_versioned_payload<MetaV3, MetaV1, MetaV2, MetaV3>(section);
    });

    const auto meta_v1 =
        schema.load<MetaV3>(make_payload_section(TYPE_META, MetaV1::kVersion, MetaV1{3u, {"NPU", "CPU"}}));
    EXPECT_EQ(meta_v1.subgraph_count, 3u);
    EXPECT_EQ(meta_v1.devices, (std::vector<std::string>{"NPU", "CPU"}));
    EXPECT_FALSE(meta_v1.weightless);
    EXPECT_TRUE(meta_v1.layout.empty());

    MetaV2 v2;
    v2.subgraph_count = 4u;
    v2.devices = {"NPU"};
    v2.weightless = true;
    const auto meta_v2 = schema.load<MetaV3>(make_payload_section(TYPE_META, MetaV2::kVersion, v2));
    EXPECT_EQ(meta_v2.subgraph_count, 4u);
    EXPECT_EQ(meta_v2.devices, (std::vector<std::string>{"NPU"}));
    EXPECT_TRUE(meta_v2.weightless);
    EXPECT_TRUE(meta_v2.layout.empty());

    MetaV3 v3;
    v3.subgraph_count = 5u;
    v3.devices = {"NPU", "GPU"};
    v3.weightless = true;
    v3.layout = "split";
    const auto meta_v3 = schema.load<MetaV3>(make_payload_section(TYPE_META, MetaV3::kVersion, v3));
    EXPECT_EQ(meta_v3.subgraph_count, 5u);
    EXPECT_EQ(meta_v3.devices, (std::vector<std::string>{"NPU", "GPU"}));
    EXPECT_TRUE(meta_v3.weightless);
    EXPECT_EQ(meta_v3.layout, "split");
}

TEST(OrcTest, LoadVersionedPayloadRejectsUnsupportedVersion) {
    Schema schema;
    schema.register_loader<MetaV3>(TYPE_META, [](const Section& section, const Schema&) {
        return load_versioned_payload<MetaV3, MetaV1, MetaV2, MetaV3>(section);
    });

    const auto unsupported = make_payload_section(TYPE_META, 99u, MetaV1{1u, {"NPU"}});
    EXPECT_THROW(schema.load<MetaV3>(unsupported), ov::Exception);
}
