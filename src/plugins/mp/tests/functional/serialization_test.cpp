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
//
// Needs two or more rank devices (rank_devices.hpp); the suite skips otherwise.

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/runtime/core.hpp"
#include "rank_devices.hpp"
#include "tp_test_models.hpp"

namespace ov::mp::tp::tests {
namespace {

constexpr size_t sequence_length = 16;

/// Two ranks everywhere: the blob layout does not vary with the world size,
/// and a third rank only makes the test slower.
constexpr uint32_t world_size = 2;

class MPSerializationTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (const auto missing = missing_rank_devices(world_size); !missing.empty())
            GTEST_SKIP() << missing;
    }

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
            m_cache_dir =
                (std::filesystem::temp_directory_path() / ("ov_mp_cache_" + std::string(info->name()))).string();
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

    ov::Core core;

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

// The same with a vocabulary projection, whose gather is a collective without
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
// ports, so a caller that binds tensors by name or by index against the
// exported model keeps working against the imported one. With paged attention
// rank 0's cache ports hold only its share of the KV heads, so they cannot
// stand in for the model's.
TEST_F(MPSerializationTest, ImportedModelKeepsPorts) {
    for (const auto& model : {make_transformer_block(BlockConfig{}), make_paged_attention_block(BlockConfig{})}) {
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
            EXPECT_EQ(imported.input(i).get_node()->get_friendly_name(),
                      compiled.input(i).get_node()->get_friendly_name());
        }
        for (size_t i = 0; i < compiled.outputs().size(); ++i) {
            EXPECT_EQ(imported.output(i).get_element_type(), compiled.output(i).get_element_type());
            EXPECT_EQ(imported.output(i).get_partial_shape(), compiled.output(i).get_partial_shape());
            EXPECT_EQ(imported.output(i).get_names(), compiled.output(i).get_names());
        }
    }
}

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

// A cache entry is keyed on the rank topology as well as on the model: the same
// IR split two ways and three ways produces different blobs, and handing one to
// the other would run a graph whose collectives expect ranks that are not there.
TEST_F(MPSerializationTest, DifferentWorldSizeGetsItsOwnCacheEntry) {
    if (const auto missing = missing_rank_devices(3); !missing.empty())
        GTEST_SKIP() << missing << " to compare two world sizes";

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
    if (const auto missing = missing_rank_devices(3); !missing.empty())
        GTEST_SKIP() << missing << " to request a topology the blob was not built for";

    BlockConfig config;
    auto model = make_transformer_block(config);

    std::stringstream blob;
    core.compile_model(model, mp_device(world_size), tp_config()).export_model(blob);

    EXPECT_THROW(core.import_model(blob, mp_device(3)), ov::Exception);
}

// The blob fixes the parallelism; an import may restate it but not ask for another one.
TEST_F(MPSerializationTest, ImportRejectsADifferentParallelism) {
    std::stringstream blob;
    core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tp_config()).export_model(blob);

    OV_EXPECT_THROW(core.import_model(blob,
                                      mp_device(world_size),
                                      ov::mp::parallelism(ov::mp::Parallelism::PIPELINE)),
                    ov::Exception,
                    ::testing::HasSubstr("compiled blob was produced for MP_PARALLELISM TENSOR but PIPELINE was requested"));
}

TEST_F(MPSerializationTest, ImportRejectsForeignBlob) {
    std::stringstream blob;
    blob << "this is not an MP blob, not even close";
    EXPECT_THROW(core.import_model(blob, mp_device(world_size), tp_config()), ov::Exception);
}

// A name longer than an import reads back is refused on export rather than written into a blob that would
// never load: with a cache directory the model still compiles, it is just not cached.
TEST_F(MPSerializationTest, ExportRefusesWhatTheImportWouldReject) {
    auto model = make_transformer_block(BlockConfig{});
    model->output(0).get_tensor().add_names({std::string(5000, 'x')});

    std::stringstream blob;
    OV_EXPECT_THROW(core.compile_model(model, mp_device(world_size), tp_config()).export_model(blob),
                    ov::Exception,
                    ::testing::HasSubstr("(5000 bytes): an MP compiled blob holds strings of at most 4096 bytes"));

    core.set_property(ov::cache_dir(cache_dir()));
    core.compile_model(model, mp_device(world_size), tp_config());
    EXPECT_FALSE(core.compile_model(model, mp_device(world_size), tp_config()).get_property(ov::loaded_from_cache));
    core.set_property(ov::cache_dir(""));
}

// A blob that ends inside the MP header must be refused before any of it is
// acted on -- the world size and the per-rank lengths read from it drive both
// an allocation and a seek.
TEST_F(MPSerializationTest, ImportRejectsTruncatedHeader) {
    BlockConfig config;
    auto model = make_transformer_block(config);

    std::stringstream blob;
    core.compile_model(model, mp_device(world_size), tp_config()).export_model(blob);

    const auto full = blob.str();
    // Past the magic and the version, short of the device names.
    ASSERT_GT(full.size(), 14u);
    std::stringstream truncated(full.substr(0, 14));

    EXPECT_THROW(core.import_model(truncated, mp_device(world_size), tp_config()), ov::Exception);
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
