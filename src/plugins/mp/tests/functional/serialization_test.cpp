// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Export / import of an MP compiled model.
//
// The blob is an internal cache artifact: it carries one rank device blob per
// rank and only loads back onto the topology it was produced on.  What these
// cases pin down is that a restored model computes the same thing as the one it
// was exported from -- the collectives are rebuilt from scratch on import, so a
// mistake there shows up as wrong numbers rather than as a load failure -- and
// that a blob which does not belong is refused instead of half-loaded.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "openvino/util/memory.hpp"
#include "rank_devices.hpp"
#include "tp_test_models.hpp"

namespace ov::mp::tp::tests {
namespace {

namespace hsm = ov::runtime::hsm;

constexpr size_t sequence_length = 16;

/// Two ranks everywhere: the blob layout does not vary with the world size,
/// and a third rank only makes the test slower.
constexpr uint32_t world_size = 2;

/// The wire values of the rank sections: device tag 0, with the rank in the reserved tag bytes.
constexpr hsm::SectionTag rank_tag = hsm::SectionTag::make_device_tag(0, /*is_inline=*/false);

bool is_rank_section(const hsm::ManifestEntry& entry) {
    return entry.device == hsm::mp_device_id && entry.tag.id() == rank_tag.id();
}

uint32_t rank_of(const hsm::ManifestEntry& entry) {
    uint32_t rank = 0;
    std::memcpy(&rank, entry.tag_reserved.data(), sizeof(rank));
    return rank;
}

struct BlobSection {
    hsm::ManifestEntry entry;
    std::vector<std::byte> payload;
};

class SectionCollector final : public hsm::ISectionReaderHandler {
public:
    bool handle_section(const hsm::ManifestEntry& entry, const hsm::Section& section) override {
        sections.push_back({entry, section.to_bytes().value()});
        return true;
    }

    std::vector<BlobSection> sections;
};

std::vector<BlobSection> read_blob_sections(const std::string& blob) {
    auto reader = hsm::Reader::open(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
    OPENVINO_ASSERT(reader, "not an HSM container");
    SectionCollector collector;
    reader->read_sections({&collector});
    return collector.sections;
}

/// Lays the sections out again, the way an MP blob of another layout would.
std::string write_blob(const std::vector<BlobSection>& sections) {
    std::stringstream stream;
    auto writer = hsm::DeferredWriter::open(stream);
    OPENVINO_ASSERT(writer, "cannot write an HSM container");
    for (const auto& [entry, payload] : sections) {
        OPENVINO_ASSERT(writer->add_section(entry.device,
                                            hsm::SectionTagReserved{entry.tag, entry.tag_reserved},
                                            payload,
                                            hsm::SectionAlignment{ov::util::min_page_alignment}),
                        "cannot add a section");
    }
    OPENVINO_ASSERT(!writer->finalize(), "cannot write an HSM container");
    return stream.str();
}

/// A stream that cannot be repositioned, like a pipe.
class UnseekableBuffer : public std::stringbuf {
protected:
    pos_type seekoff(off_type, std::ios_base::seekdir, std::ios_base::openmode) override {
        return pos_type(off_type(-1));
    }
    pos_type seekpos(pos_type, std::ios_base::openmode) override {
        return pos_type(off_type(-1));
    }
};

class MPSerializationTest : public ::testing::Test {
protected:
    void TearDown() override {
        if (!m_cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(m_cache_dir, ec);
        }
    }

    /// A cache directory unique to the running test, removed in TearDown.
    std::string cache_dir() {
        if (m_cache_dir.empty()) {
            const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
            // A parametrized test is named "<test>/<case>".
            auto name = std::string(info->name());
            std::replace(name.begin(), name.end(), '/', '_');
            m_cache_dir = (std::filesystem::temp_directory_path() / ("ov_mp_cache_" + name)).string();
            std::error_code ec;
            std::filesystem::remove_all(m_cache_dir, ec);
        }
        return m_cache_dir;
    }

    static ov::AnyMap tp_config() {
        return {tensor_parallel(), ov::hint::inference_precision(ov::element::f32)};
    }

    static ov::Tensor infer_to_host(ov::CompiledModel& compiled, const ov::Tensor& input) {
        auto request = compiled.create_infer_request();
        request.set_input_tensor(input);
        request.infer();

        // The output tensor belongs to the request; copy it out before the
        // request goes away at the end of this call.
        const auto& device = request.get_output_tensor(0);
        ov::Tensor host(device.get_element_type(), device.get_shape());
        device.copy_to(host);
        return host;
    }

    /// The import path rebuilds the collectives but reuses the very same rank
    /// blobs, so both sides run bit-identical kernels over bit-identical
    /// weights.  Anything but an exact match means the restored model is not
    /// the model that was exported.
    static void expect_identical(const ov::Tensor& exported, const ov::Tensor& imported) {
        ov::test::utils::compare(exported, imported, 0.0, 0.0);
    }

    std::string export_blob(const std::shared_ptr<ov::Model>& model) {
        std::stringstream blob;
        core.compile_model(model, mp_device(world_size), tp_config()).export_model(blob);
        return blob.str();
    }

    TestCore core;

private:
    std::string m_cache_dir;
};

TEST_F(MPSerializationTest, ImportedModelMatchesExportedOne) {
    BlockConfig config;
    auto model = make_transformer_block(config);
    const auto input = make_block_input(config, sequence_length);

    std::stringstream blob;
    ov::Tensor exported;
    {
        auto compiled = core.compile_model(model, mp_device(world_size), tp_config());
        exported = infer_to_host(compiled, input);
        compiled.export_model(blob);
    }
    ASSERT_GT(blob.str().size(), 0u);

    auto imported = core.import_model(blob, mp_device(world_size), tp_config());
    EXPECT_TRUE(imported.get_property(ov::loaded_from_cache));
    expect_identical(exported, infer_to_host(imported, input));
}

// The same with a vocabulary projection, whose Gather is a collective without
// a kernel of its own: its impl has to survive the round trip as well.
TEST_F(MPSerializationTest, ImportedModelWithAGatherMatchesExportedOne) {
    BlockConfig config;
    auto model = make_block_with_lm_head(config, 768);
    const auto input = make_block_input(config, sequence_length);

    std::stringstream blob;
    ov::Tensor exported;
    {
        auto compiled = core.compile_model(model, mp_device(world_size), tp_config());
        exported = infer_to_host(compiled, input);
        compiled.export_model(blob);
    }

    auto imported = core.import_model(blob, mp_device(world_size), tp_config());
    expect_identical(exported, infer_to_host(imported, input));
}

// With fewer KV heads than ranks the ranks share their KV-cache slices; an imported model reads
// and writes the whole state with one copy of each head, like the compiled one.
TEST_F(MPSerializationTest, ImportedModelKeepsTheSharedKvCacheSlices) {
    BlockConfig config;
    config.num_kv_heads = 1;
    config.stateful = true;
    auto model = make_transformer_block(config);

    std::stringstream blob;
    core.compile_model(model, mp_device(world_size), tp_config()).export_model(blob);
    auto request = core.import_model(blob, mp_device(world_size), tp_config()).create_infer_request();
    request.set_input_tensor(make_block_input(config, sequence_length));
    request.infer();
    for (auto&& state : request.query_state()) {
        auto whole = state.get_state();
        EXPECT_EQ(whole.get_shape()[1], 1u) << state.get_name();
        EXPECT_NO_THROW(state.set_state(whole));
    }
}

// The imported model has the ports of the exported one, so a caller that binds tensors by name or by index against
// the exported model keeps working against the imported one. With paged attention rank 0's cache ports hold only its
// share of the KV heads, so they cannot stand in for the model's.
class MPSerializationPortsTest : public MPSerializationTest, public ::testing::WithParamInterface<std::string> {};

TEST_P(MPSerializationPortsTest, ImportedModelKeepsPorts) {
    const auto model = GetParam() == "paged_attention" ? make_paged_attention_block(BlockConfig{})
                                                       : make_transformer_block(BlockConfig{});
    std::stringstream blob;
    auto compiled = core.compile_model(model, mp_device(world_size), tp_config());
    compiled.export_model(blob);

    auto imported = core.import_model(blob, mp_device(world_size), tp_config());

    ASSERT_EQ(imported.inputs().size(), compiled.inputs().size());
    ASSERT_EQ(imported.outputs().size(), compiled.outputs().size());
    for (size_t i = 0; i < compiled.inputs().size(); ++i) {
        EXPECT_EQ(imported.input(i).get_element_type(), compiled.input(i).get_element_type());
        EXPECT_EQ(imported.input(i).get_partial_shape(), compiled.input(i).get_partial_shape());
        EXPECT_EQ(imported.input(i).get_names(), compiled.input(i).get_names());
        EXPECT_EQ(imported.input(i).get_node()->get_friendly_name(), compiled.input(i).get_node()->get_friendly_name());
    }
    for (size_t i = 0; i < compiled.outputs().size(); ++i) {
        EXPECT_EQ(imported.output(i).get_element_type(), compiled.output(i).get_element_type());
        EXPECT_EQ(imported.output(i).get_partial_shape(), compiled.output(i).get_partial_shape());
        EXPECT_EQ(imported.output(i).get_names(), compiled.output(i).get_names());
    }
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPSerializationPortsTest,
                         ::testing::Values("transformer", "paged_attention"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });

// The end users never call export_model themselves; they set ov::cache_dir and
// expect the second compile to be a load.  That path goes through Core, which
// only offers it to a plugin that advertises EXPORT_IMPORT and a non-empty set
// of caching properties -- neither of which the plugin can be asked about here
// directly, so the observable effect stands in for both.
TEST_F(MPSerializationTest, CacheDirTurnsSecondCompileIntoImport) {
    BlockConfig config;
    auto model = make_transformer_block(config);
    const auto input = make_block_input(config, sequence_length);

    core.set_property(ov::cache_dir(cache_dir()));

    auto first = core.compile_model(model, mp_device(world_size), tp_config());
    EXPECT_FALSE(first.get_property(ov::loaded_from_cache));
    const auto reference = infer_to_host(first, input);

    auto second = core.compile_model(model, mp_device(world_size), tp_config());
    EXPECT_TRUE(second.get_property(ov::loaded_from_cache));
    expect_identical(reference, infer_to_host(second, input));

    core.set_property(ov::cache_dir(""));
}

// The MP blob already holds the rank blobs: the ranks must not write cache
// entries of their own, even with a core-wide cache directory.
TEST_F(MPSerializationTest, RanksAddNoCacheEntries) {
    BlockConfig config;
    auto model = make_transformer_block(config);

    core.set_property(ov::cache_dir(cache_dir()));
    core.compile_model(model, mp_device(world_size), tp_config());
    core.set_property(ov::cache_dir(""));

    std::vector<std::string> entries;
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir())) {
        entries.push_back(entry.path().filename().string());
    }
    EXPECT_EQ(entries.size(), 1u) << "cache entries: " << ov::Any(entries).as<std::string>();
}

// A cache path given for the rank devices as well reaches no rank compilation: the MP entry stays the only one.
TEST_F(MPSerializationTest, ACachePathForTheRankDevicesAddsNoEntry) {
    auto model = make_transformer_block(BlockConfig{});
    const std::filesystem::path path = cache_dir();
    for (const bool loaded : {false, true}) {
        auto compiled = core.compile_model(model,
                                           mp_device(world_size),
                                           tensor_parallel(),
                                           ov::cache_path(path),
                                           ov::device::properties(rank_device_type(), ov::cache_path(path)));
        EXPECT_EQ(compiled.get_property(ov::loaded_from_cache), loaded);
    }
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(path), std::filesystem::directory_iterator{}), 1);
}

// The cache entry is the MP container itself, with no Core header in front, so that Core can map it and the ranks
// can import their sections without a copy.
TEST_F(MPSerializationTest, CacheEntryIsAnHsmContainer) {
    core.set_property(ov::cache_dir(cache_dir()));
    core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tp_config());
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir())) {
        std::ifstream file(entry.path(), std::ios::binary);
        auto reader = hsm::Reader::open(file);
        ASSERT_TRUE(reader) << entry.path();
        EXPECT_EQ(reader->count(hsm::mp_device_id, hsm::model_tag), 1u) << entry.path();
    }
    core.set_property(ov::cache_dir(""));
}

// Core maps the cache entry, or without mmap hands it over as a stream; either way it loads the compiled model.
class MPSerializationMmapTest : public MPSerializationTest, public ::testing::WithParamInterface<bool> {};

TEST_P(MPSerializationMmapTest, CacheEntryLoadsTheCompiledModel) {
    BlockConfig config;
    auto model = make_transformer_block(config);
    const auto input = make_block_input(config, sequence_length);

    core.set_property(ov::cache_dir(cache_dir()));
    auto first = core.compile_model(model, mp_device(world_size), tp_config());
    const auto reference = infer_to_host(first, input);
    core.set_property(ov::enable_mmap(GetParam()));
    auto loaded = core.compile_model(model, mp_device(world_size), tp_config());
    EXPECT_TRUE(loaded.get_property(ov::loaded_from_cache));
    expect_identical(reference, infer_to_host(loaded, input));
    core.set_property(ov::cache_dir(""));
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPSerializationMmapTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "mmap" : "stream";
                         });

// A cache entry is keyed on the rank topology as well as on the model: the same
// IR split two ways and three ways produces different blobs, and handing one to
// the other would run a graph whose collectives expect ranks that are not there.
TEST_F(MPSerializationTest, DifferentWorldSizeGetsItsOwnCacheEntry) {
    BlockConfig config;
    auto model = make_transformer_block(config);

    core.set_property(ov::cache_dir(cache_dir()));

    auto two_ranks = core.compile_model(model, mp_device(2), tensor_parallel());
    EXPECT_FALSE(two_ranks.get_property(ov::loaded_from_cache));

    auto three_ranks = core.compile_model(model, mp_device(3), tensor_parallel());
    EXPECT_FALSE(three_ranks.get_property(ov::loaded_from_cache));

    core.set_property(ov::cache_dir(""));
}

// Explicit import bypasses the cache key, so the mismatch has to be caught by
// the blob itself.
TEST_F(MPSerializationTest, ImportRejectsMismatchedTopology) {
    BlockConfig config;
    auto model = make_transformer_block(config);

    std::stringstream blob;
    core.compile_model(model, mp_device(world_size), tp_config()).export_model(blob);

    OV_EXPECT_THROW(core.import_model(blob, mp_device(3)),
                    ov::Exception,
                    ::testing::HasSubstr("compiled blob was produced for " + rank_device(0) + "," + rank_device(1)));
}

// The blob fixes the parallelism; an import may restate it but not ask for another one.
TEST_F(MPSerializationTest, ImportRejectsADifferentParallelism) {
    std::stringstream blob;
    core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tp_config()).export_model(blob);

    OV_EXPECT_THROW(
        core.import_model(blob, mp_device(world_size), ov::mp::parallelism(ov::mp::Parallelism::PIPELINE)),
        ov::Exception,
        ::testing::HasSubstr("compiled blob was produced for MP_PARALLELISM TENSOR but PIPELINE was requested"));
}

TEST_F(MPSerializationTest, ImportRejectsForeignBlob) {
    std::stringstream blob;
    blob << "this is not an MP blob, not even close";
    OV_EXPECT_THROW(core.import_model(blob, mp_device(world_size), tp_config()),
                    ov::Exception,
                    ::testing::HasSubstr("the stream does not hold an MP compiled blob"));
    ov::Tensor tensor(ov::element::u8, ov::Shape{64});
    std::memset(tensor.data(), 0, tensor.get_byte_size());
    OV_EXPECT_THROW(core.import_model(tensor, mp_device(world_size), tp_config()),
                    ov::Exception,
                    ::testing::HasSubstr("the tensor does not hold an MP compiled blob"));
}

// The blob is written with its manifest at the end and read back from where it starts: a pipe will not do.
TEST_F(MPSerializationTest, ImportAndExportNeedASeekableStream) {
    UnseekableBuffer buffer;
    std::ostream out{&buffer};
    OV_EXPECT_THROW(
        core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tp_config()).export_model(out),
        ov::Exception,
        ::testing::HasSubstr("export_model needs a seekable stream"));
    std::istream in{&buffer};
    OV_EXPECT_THROW(core.import_model(in, mp_device(world_size), tp_config()),
                    ov::Exception,
                    ::testing::HasSubstr("import_model needs a seekable stream"));
}

// A name longer than an import reads back is refused on export rather than written into a blob that would
// never load: with a cache directory the model still compiles, it is just not cached.
TEST_F(MPSerializationTest, ExportRefusesWhatTheImportWouldReject) {
    auto model = make_transformer_block(BlockConfig{});
    model->output(0).get_tensor().add_names({std::string(5000, 'x')});

    std::stringstream blob;
    OV_EXPECT_THROW(core.compile_model(model, mp_device(world_size), tp_config()).export_model(blob),
                    ov::Exception,
                    ::testing::HasSubstr("...': an MP compiled blob holds strings of at most 4096 bytes"));

    core.set_property(ov::cache_dir(cache_dir()));
    core.compile_model(model, mp_device(world_size), tp_config());
    EXPECT_FALSE(core.compile_model(model, mp_device(world_size), tp_config()).get_property(ov::loaded_from_cache));
    core.set_property(ov::cache_dir(""));
}

// The blob is an HSM container: the runtime requirements an import checks first, the MP metadata, and one
// page-aligned section per rank, which a mapped blob can hand to its rank as is.
TEST_F(MPSerializationTest, ExportWritesAnHsmContainer) {
    auto compiled = core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tp_config());
    std::stringstream blob;
    compiled.export_model(blob);

    auto reader = hsm::Reader::open(blob);
    ASSERT_TRUE(reader);
    const auto requirements = reader->section(hsm::runtime_requirements_tag);
    ASSERT_TRUE(requirements);
    const auto bytes = requirements->to_bytes().value();
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
              compiled.get_property(ov::runtime_requirements));
    EXPECT_EQ(reader->count(hsm::mp_device_id, hsm::model_tag), 1u);

    std::vector<uint32_t> ranks;
    for (const auto& entry : reader->entries()) {
        if (is_rank_section(entry)) {
            EXPECT_EQ(entry.offset % ov::util::min_page_alignment, 0u) << "rank " << rank_of(entry);
            ranks.push_back(rank_of(entry));
        }
    }
    EXPECT_EQ(ranks, (std::vector<uint32_t>{0, 1}));
}

// Core hands a mapped cache entry over as a tensor; the ranks then import views of their sections.
TEST_F(MPSerializationTest, ImportFromATensorMatchesExportedOne) {
    BlockConfig config;
    const auto input = make_block_input(config, sequence_length);

    std::stringstream blob;
    ov::Tensor exported;
    {
        auto compiled = core.compile_model(make_transformer_block(config), mp_device(world_size), tp_config());
        exported = infer_to_host(compiled, input);
        compiled.export_model(blob);
    }
    const auto bytes = blob.str();
    ov::Tensor tensor(ov::element::u8, ov::Shape{bytes.size()});
    std::memcpy(tensor.data(), bytes.data(), bytes.size());

    auto imported = core.import_model(tensor, mp_device(world_size), tp_config());
    EXPECT_TRUE(imported.get_property(ov::loaded_from_cache));
    expect_identical(exported, infer_to_host(imported, input));
}

// Like any import, one from a stream stops right after the blob: whatever follows is the caller's.
TEST_F(MPSerializationTest, ImportLeavesTheStreamAfterTheBlob) {
    std::stringstream blob(export_blob(make_transformer_block(BlockConfig{})) + "tail");
    core.import_model(blob, mp_device(world_size), tp_config());
    std::string rest;
    blob >> rest;
    EXPECT_EQ(rest, "tail");
}

// A blob of another release or MP format is refused before any rank is read.
TEST_F(MPSerializationTest, ImportRejectsIncompatibleRuntimeRequirements) {
    auto compiled = core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tp_config());
    const auto requirements = compiled.get_property(ov::runtime_requirements);
    std::stringstream exported;
    compiled.export_model(exported);

    auto bytes = exported.str();
    const auto at = bytes.find(requirements);
    ASSERT_NE(at, std::string::npos);
    bytes[at + requirements.size() - 1] ^= 1;
    std::stringstream blob(bytes);
    OV_EXPECT_THROW(core.import_model(blob, mp_device(world_size), tp_config()),
                    ov::Exception,
                    ::testing::HasSubstr("incompatible runtime requirements"));
}

// The same policy answers ov::compatibility_check, so a caller can tell beforehand whether a blob loads.
TEST_F(MPSerializationTest, CompatibilityCheckFollowsTheRuntimeRequirements) {
    const auto requirements =
        core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tp_config())
            .get_property(ov::runtime_requirements);
    auto other = requirements;
    other.back() ^= 1;

    const auto check = [this](const ov::AnyMap& arguments) {
        return core.get_property("MP", ov::compatibility_check, arguments);
    };
    EXPECT_EQ(check({{ov::runtime_requirements.name(), requirements}}), ov::CompatibilityCheck::SUPPORTED);
    EXPECT_EQ(check({{ov::runtime_requirements.name(), other}}), ov::CompatibilityCheck::UNSUPPORTED);
    EXPECT_EQ(check({{ov::runtime_requirements.name(), std::string{}}}), ov::CompatibilityCheck::NOT_APPLICABLE);
    EXPECT_EQ(check({}), ov::CompatibilityCheck::NOT_APPLICABLE);
}

/// Where a blob is cut short: how many of its `full` bytes are kept.
struct Truncation {
    std::string name;
    std::function<size_t(size_t full)> kept;
};

void PrintTo(const Truncation& truncation, std::ostream* os) {
    *os << truncation.name;
}

class MPSerializationTruncationTest : public MPSerializationTest, public ::testing::WithParamInterface<Truncation> {};

// A blob cut short anywhere -- in the header, in a rank payload, in the manifest -- is refused before any of it is
// acted on.
TEST_P(MPSerializationTruncationTest, ImportRejectsATruncatedBlob) {
    const auto full = export_blob(make_transformer_block(BlockConfig{}));
    const auto size = GetParam().kept(full.size());
    std::stringstream truncated(full.substr(0, size));
    EXPECT_THROW(core.import_model(truncated, mp_device(world_size), tp_config()), ov::Exception)
        << size << " of " << full.size() << " bytes";
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPSerializationTruncationTest,
                         ::testing::Values(Truncation{"InTheHeader",
                                                      [](size_t) {
                                                          return size_t{16};
                                                      }},
                                           Truncation{"InARankPayload",
                                                      [](size_t full) {
                                                          return full / 2;
                                                      }},
                                           Truncation{"InTheManifest",
                                                      [](size_t full) {
                                                          return full - 1;
                                                      }}),
                         [](const ::testing::TestParamInfo<Truncation>& info) {
                             return info.param.name;
                         });

// Sections this runtime does not know are skipped, so that a later release can add some; the ones it needs must
// all be there.
TEST_F(MPSerializationTest, ImportSkipsUnknownSectionsButNotMissingOnes) {
    BlockConfig config;
    const auto input = make_block_input(config, sequence_length);

    std::stringstream blob;
    ov::Tensor exported;
    {
        auto compiled = core.compile_model(make_transformer_block(config), mp_device(world_size), tp_config());
        exported = infer_to_host(compiled, input);
        compiled.export_model(blob);
    }
    const auto sections = read_blob_sections(blob.str());

    auto extended = sections;
    hsm::ManifestEntry unknown{};
    unknown.device = hsm::mp_device_id;
    unknown.tag = hsm::SectionTag::make_device_tag(77, /*is_inline=*/false);
    extended.push_back({unknown, std::vector<std::byte>(16)});
    std::stringstream with_unknown(write_blob(extended));
    auto imported = core.import_model(with_unknown, mp_device(world_size), tp_config());
    expect_identical(exported, infer_to_host(imported, input));

    auto reduced = sections;
    std::erase_if(reduced, [](const BlobSection& section) {
        return is_rank_section(section.entry) && rank_of(section.entry) == world_size - 1;
    });
    std::stringstream without_rank(write_blob(reduced));
    OV_EXPECT_THROW(core.import_model(without_rank, mp_device(world_size), tp_config()),
                    ov::Exception,
                    ::testing::HasSubstr("it does not hold a section for every rank"));

    auto emptied = sections;
    for (auto& section : emptied) {
        if (is_rank_section(section.entry))
            section.payload.clear();
    }
    std::stringstream with_empty_rank(write_blob(emptied));
    OV_EXPECT_THROW(core.import_model(with_empty_rank, mp_device(world_size), tp_config()),
                    ov::Exception,
                    ::testing::HasSubstr("the section of a rank is empty"));
}

// A property that changes the rank blobs, given for the rank devices only,
// must still lead to a cache entry of its own.
TEST_F(MPSerializationTest, CacheKeyCoversRankDeviceProperties) {
    auto model = make_transformer_block(BlockConfig{});
    core.set_property(ov::cache_dir(cache_dir()));
    for (const auto precision : {ov::element::f32, ov::element::f16}) {
        auto compiled =
            core.compile_model(model,
                               mp_device(world_size),
                               tensor_parallel(),
                               ov::device::properties(rank_device_type(), ov::hint::inference_precision(precision)));
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache)) << precision;
        EXPECT_EQ(compiled.get_property(ov::hint::inference_precision), precision);
    }
    core.set_property(ov::cache_dir(""));
}

// The same for a property set on the MP plugin, which forwards it to the ranks.
TEST_F(MPSerializationTest, CacheKeyCoversPropertiesSetOnMP) {
    auto model = make_transformer_block(BlockConfig{});
    core.set_property(ov::cache_dir(cache_dir()));
    for (const auto precision : {ov::element::f32, ov::element::f16}) {
        core.set_property("MP", ov::hint::inference_precision(precision));
        auto compiled = core.compile_model(model, mp_device(world_size), tensor_parallel());
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache)) << precision;
        EXPECT_EQ(compiled.get_property(ov::hint::inference_precision), precision);
    }
    core.set_property(ov::cache_dir(""));
}

// The communication backend asked for is part of the cache key: an entry compiled for one is not loaded for another.
TEST_F(MPSerializationTest, CacheKeyCoversTheCommunicationBackend) {
    auto model = make_transformer_block(BlockConfig{});
    const std::vector<std::string> devices{rank_device(0), rank_device(1)};
    const auto backends = core.get_property(rank_device_type(),
                                            ov::mp::internal::communication_backends.name(),
                                            {{ov::mp::internal::device_group.name(), devices}})
                              .as<std::vector<std::string>>();
    ASSERT_FALSE(backends.empty());
    core.set_property(ov::cache_path(cache_dir()));
    for (const auto& backend : {std::string(ov::mp::auto_backend), backends.front()}) {
        auto compiled =
            core.compile_model(model, mp_device(world_size), tensor_parallel(), ov::mp::communication_backend(backend));
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache)) << backend;
    }
    auto again = core.compile_model(model,
                                    mp_device(world_size),
                                    tensor_parallel(),
                                    ov::mp::communication_backend(backends.front()));
    EXPECT_TRUE(again.get_property(ov::loaded_from_cache));
    core.set_property(ov::cache_path(""));
}

// Weightless caching keeps the weights out of the blob and reads them back from
// the model's .bin, where they are whole; every rank needs its own slice.
TEST_F(MPSerializationTest, WeightlessCacheRestoresTheRankWeights) {
    BlockConfig config;
    const auto input = make_block_input(config, sequence_length);
    const auto xml = std::filesystem::path(cache_dir()) / "model" / "block.xml";
    ov::save_model(make_transformer_block(config), xml.string(), /*compress_to_fp16=*/false);

    ov::Tensor reference;
    {
        auto compiled = core.compile_model(xml.string(), mp_device(world_size), tp_config());
        reference = infer_to_host(compiled, input);
    }

    auto config_with_cache = tp_config();
    config_with_cache[ov::cache_dir.name()] = (std::filesystem::path(cache_dir()) / "blobs").string();
    config_with_cache[ov::cache_mode.name()] = ov::CacheMode::OPTIMIZE_SIZE;
    for (int pass = 0; pass < 2; ++pass) {
        auto compiled = core.compile_model(xml.string(), mp_device(world_size), config_with_cache);
        EXPECT_EQ(compiled.get_property(ov::loaded_from_cache), pass == 1) << "pass " << pass;
        expect_identical(reference, infer_to_host(compiled, input));
    }
}

}  // namespace
}  // namespace ov::mp::tp::tests
