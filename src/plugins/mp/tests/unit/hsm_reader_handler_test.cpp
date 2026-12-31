// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_reader_handler.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <ostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"

namespace ov::mp {
namespace {

using ::testing::HasSubstr;

/// The fields of the metadata of a two-rank blob with one sharded state and one input; a test spoils one of them.
struct Fields {
    uint32_t world_size = 2;
    uint32_t parallelism = static_cast<uint32_t>(Parallelism::TENSOR);
    uint32_t sharded_states = 1;
    uint32_t state_replicas = 1;
    uint32_t device_name_length = 5;
    uint32_t inputs = 1;
    uint32_t input_names = 1;
    size_t size = std::string::npos;  ///< bytes kept of what the fields take
    std::string input_type = "f32";
    std::string input_shape = "[1,?,256]";
};

/// The metadata section as export_model() writes it.
std::string metadata(const Fields& fields) {
    std::ostringstream out;
    hsm::write_trivial(out, fields.world_size);
    hsm::write_trivial(out, fields.parallelism);
    hsm::write_trivial(out, fields.sharded_states);
    hsm::write_trivial(out, fields.state_replicas);
    for (const auto* name : {"DEV.0", "DEV.1"}) {
        hsm::write_trivial(out, fields.device_name_length);
        out << name;
    }
    hsm::write_string(out, "past_key_values.0.key");
    hsm::write_trivial(out, fields.inputs);
    hsm::write_string(out, "input");
    hsm::write_string(out, fields.input_type);
    hsm::write_string(out, fields.input_shape);
    hsm::write_trivial(out, fields.input_names);
    hsm::write_string(out, "input_ids");
    hsm::write_trivial(out, uint32_t{0});  // outputs
    return out.str().substr(0, fields.size);
}

/// A blob of `sections`, each one the bytes of the section of `id` with a rank, or none, in its reserved bytes.
std::string container(const std::vector<std::tuple<hsm::SectionId, uint32_t, std::string>>& sections) {
    std::stringstream stream;
    auto writer = runtime::hsm::DeferredWriter::open(stream);
    for (const auto& [id, rank, bytes] : sections) {
        const runtime::hsm::SectionTagReserved tag{id.tag, hsm::encode_section_index(rank)};
        OPENVINO_ASSERT(writer->add_section(id.device, tag, ov::util::as_memory_view(bytes)));
    }
    OPENVINO_ASSERT(!writer->finalize());
    return stream.str();
}

hsm::Metadata read_metadata(const Fields& fields) {
    const auto blob = container({{hsm::metadata, 0, metadata(fields)}});
    const auto reader = runtime::hsm::Reader::open(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
    OPENVINO_ASSERT(reader, "not an HSM container");
    const auto section = reader->section(hsm::metadata.device, hsm::metadata.tag);
    OPENVINO_ASSERT(section, "no metadata section");
    return read_hsm_metadata(*section);
}

TEST(HsmReaderHandlerTest, ReadsTheMetadataItsExportWrites) {
    const auto read = read_metadata(Fields{});
    EXPECT_EQ(read.world_size, 2u);
    EXPECT_EQ(read.device_names, (std::vector<std::string>{"DEV.0", "DEV.1"}));
    EXPECT_EQ(read.sharded_state_ids, std::vector<std::string>{"past_key_values.0.key"});
    ASSERT_EQ(read.inputs.size(), 1u);
    EXPECT_EQ(read.inputs[0].shape, (ov::PartialShape{1, -1, 256}));
    EXPECT_TRUE(read.outputs.empty());
}

struct CorruptedMetadata {
    std::string name;
    Fields fields;
    std::string reason;
};

void PrintTo(const CorruptedMetadata& corrupted, std::ostream* os) {
    *os << corrupted.name;
}

class HsmReaderHandlerMetadataTest : public ::testing::TestWithParam<CorruptedMetadata> {};

// A cache entry is untrusted input: every count and length is checked before it sizes anything.
TEST_P(HsmReaderHandlerMetadataTest, RejectsCorruptedMetadata) {
    OV_EXPECT_THROW(read_metadata(GetParam().fields), ov::Exception, HasSubstr(GetParam().reason));
}

INSTANTIATE_TEST_SUITE_P(
    HsmReaderHandler,
    HsmReaderHandlerMetadataTest,
    ::testing::Values(
        CorruptedMetadata{"OneRank", {1}, "implausible number of ranks"},
        CorruptedMetadata{"TooManyRanks", {hsm::max_world_size + 1}, "implausible number of ranks"},
        CorruptedMetadata{"PipelineParallelism",
                          {2, static_cast<uint32_t>(Parallelism::PIPELINE)},
                          "this runtime reads TENSOR blobs only"},
        CorruptedMetadata{"TooManyShardedStates",
                          {2, 0, hsm::max_sharded_states + 1},
                          "implausible number of sharded states"},
        CorruptedMetadata{"NoStateReplicas", {2, 0, 1, 0}, "implausible replication of the states"},
        CorruptedMetadata{"StateReplicasNotDividingTheRanks", {2, 0, 1, 3}, "implausible replication of the states"},
        CorruptedMetadata{"TooLongADeviceName",
                          {2, 0, 1, 1, hsm::max_device_name_length + 1},
                          "implausible string length"},
        CorruptedMetadata{"TooManyPorts", {2, 0, 1, 1, 5, hsm::max_ports + 1}, "implausible number of ports"},
        CorruptedMetadata{"TooManyPortNames",
                          {2, 0, 1, 1, 5, 1, hsm::max_port_names + 1},
                          "implausible number of port names"},
        CorruptedMetadata{"CutInsideANumber", {2, 0, 1, 1, 5, 1, 1, 6}, "truncated compiled blob"},
        CorruptedMetadata{"CutInsideADeviceName", {2, 0, 1, 1, 5, 1, 1, 22}, "truncated compiled blob"},
        CorruptedMetadata{"UnknownElementType", {.input_type = "f99"}, "Unsupported element type: f99"},
        CorruptedMetadata{"UnparsableShape", {.input_shape = "[1,x,256]"}, "Cannot parse dimension: \"x\""}),
    [](const ::testing::TestParamInfo<CorruptedMetadata>& info) {
        return info.param.name;
    });

/// A blob an import refuses, and why.
struct BrokenBlob {
    std::string name;
    std::function<std::string()> blob;
    std::string reason;
};

void PrintTo(const BrokenBlob& broken, std::ostream* os) {
    *os << broken.name;
}

std::string broken_blob_name(const ::testing::TestParamInfo<BrokenBlob>& info) {
    return info.param.name;
}

class HsmReaderHandlerSectionsTest : public ::testing::TestWithParam<BrokenBlob> {};

// The HSM reader passes every manifest entry on, so a section missing, given twice or inline is refused here.
TEST_P(HsmReaderHandlerSectionsTest, RejectsABlobWhoseSectionsDoNotFit) {
    const auto blob = GetParam().blob();
    const auto reader = runtime::hsm::Reader::open(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
    ASSERT_TRUE(reader);
    const auto read = [&] {
        HsmReaderHandler sections;
        reader->read_sections({&sections});
        sections.check_structure();
    };
    OV_EXPECT_THROW(read(), ov::Exception, HasSubstr(GetParam().reason));
}

hsm::SectionId inline_section(const hsm::SectionId& id) {
    return {id.device, runtime::hsm::SectionTag::make(id.tag.id(), true)};
}

INSTANTIATE_TEST_SUITE_P(HsmReaderHandler,
                         HsmReaderHandlerSectionsTest,
                         ::testing::Values(BrokenBlob{"MissingMetadata",
                                                      [] {
                                                          return container({{hsm::rank_blob, 0, "rank 0"}});
                                                      },
                                                      "missing metadata section"},
                                           BrokenBlob{"MissingRank",
                                                      [] {
                                                          return container({{hsm::metadata, 0, metadata(Fields{})},
                                                                            {hsm::rank_blob, 1, "rank 1"}});
                                                      },
                                                      "does not hold a section for every rank"},
                                           BrokenBlob{"DuplicatedMetadata",
                                                      [] {
                                                          const auto meta = metadata(Fields{});
                                                          return container(
                                                              {{hsm::metadata, 0, meta}, {hsm::metadata, 0, meta}});
                                                      },
                                                      "duplicated metadata section"},
                                           BrokenBlob{"DuplicatedRank",
                                                      [] {
                                                          return container({{hsm::metadata, 0, metadata(Fields{})},
                                                                            {hsm::rank_blob, 0, "rank 0"},
                                                                            {hsm::rank_blob, 0, "rank 0"}});
                                                      },
                                                      "duplicated section of a rank"},
                                           BrokenBlob{"InlineMetadata",
                                                      [] {
                                                          return container(
                                                              {{inline_section(hsm::metadata), 0, "inline"}});
                                                      },
                                                      "unexpected inline section"}),
                         broken_blob_name);

class HsmReaderHandlerRequirementsTest : public ::testing::TestWithParam<BrokenBlob> {};

TEST_P(HsmReaderHandlerRequirementsTest, NeedsExactlyOneRuntimeRequirementsSection) {
    const auto blob = GetParam().blob();
    const auto reader = runtime::hsm::Reader::open(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
    ASSERT_TRUE(reader);
    OV_EXPECT_THROW(check_hsm_runtime_requirements(*reader), ov::Exception, HasSubstr(GetParam().reason));
}

INSTANTIATE_TEST_SUITE_P(
    HsmReaderHandler,
    HsmReaderHandlerRequirementsTest,
    ::testing::Values(BrokenBlob{"Missing",
                                 [] {
                                     return container({{hsm::metadata, 0, metadata(Fields{})}});
                                 },
                                 "expected one runtime requirements section"},
                      BrokenBlob{"Twice",
                                 [] {
                                     const auto requirements = hsm::build_runtime_requirements();
                                     return container({{hsm::runtime_requirements, 0, requirements},
                                                       {hsm::runtime_requirements, 0, requirements}});
                                 },
                                 "expected one runtime requirements section"},
                      BrokenBlob{"Inline",
                                 [] {
                                     return container({{inline_section(hsm::runtime_requirements), 0, "inline"}});
                                 },
                                 "unexpected inline section"}),
    broken_blob_name);

}  // namespace
}  // namespace ov::mp
