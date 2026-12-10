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

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "openvino/runtime/plugin_managed_cache.hpp"
#include "openvino/util/container_util.hpp"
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

namespace {

Qwen35HybridConfig hybrid_serialization_config() {
    Qwen35HybridConfig cfg;
    cfg.num_linear_layers = 3;
    cfg.hidden = 256;
    cfg.num_heads = 32;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.la_heads = 4;
    cfg.la_k_dim = 8;
    cfg.la_v_dim = 16;
    cfg.num_experts = 8;
    cfg.top_k = 2;
    cfg.moe_intermediate = 1024;
    cfg.group_size = 128;
    cfg.vocab_size = 256;
    cfg.weights_precision = ov::element::u4;
    cfg.activation_precision = ov::element::f32;
    cfg.paged = true;
    cfg.gather_before_lm_head = true;
    return cfg;
}

ov::AnyMap hybrid_tp_config() {
    return {
        tensor_parallel(),
        ov::device::properties(rank_device_type(),
                               ov::hint::inference_precision(ov::element::f16),
                               ov::hint::kv_cache_precision(ov::element::f16)),
    };
}

ov::AnyMap hybrid_ref_config() {
    return {
        ov::hint::inference_precision(ov::element::f16),
        ov::hint::kv_cache_precision(ov::element::f16),
    };
}

void expect_cache_groups_equal(const std::vector<ov::CacheGroupInfo>& lhs,
                               const std::vector<ov::CacheGroupInfo>& rhs) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (size_t g = 0; g < lhs.size(); ++g) {
        EXPECT_EQ(lhs[g].kind, rhs[g].kind) << "group " << g;
        EXPECT_EQ(lhs[g].block_size, rhs[g].block_size) << "group " << g;
        EXPECT_EQ(lhs[g].block_size_in_bytes, rhs[g].block_size_in_bytes) << "group " << g;
        ASSERT_EQ(lhs[g].tensors.size(), rhs[g].tensors.size()) << "group " << g;
        for (size_t i = 0; i < lhs[g].tensors.size(); ++i) {
            EXPECT_EQ(lhs[g].tensors[i].name, rhs[g].tensors[i].name);
            EXPECT_EQ(lhs[g].tensors[i].layer, rhs[g].tensors[i].layer);
            EXPECT_EQ(lhs[g].tensors[i].element_type, rhs[g].tensors[i].element_type);
            EXPECT_EQ(lhs[g].tensors[i].shape, rhs[g].tensors[i].shape);
        }
    }
}

std::pair<ov::Tensor, ov::Tensor> run_hybrid_prefill_and_decode(ov::InferRequest& req,
                                                                const Qwen35HybridConfig& cfg,
                                                                size_t kv_block_size) {
    auto set_i32 = [&](const std::string& name, const std::vector<int32_t>& values) {
        ov::Tensor t(ov::element::i32, ov::Shape{values.size()});
        std::copy(values.begin(), values.end(), t.data<int32_t>());
        req.set_tensor(name, t);
    };
    auto set_i64 = [&](const std::string& name, const std::vector<int64_t>& values) {
        ov::Tensor t(ov::element::i64, ov::Shape{values.size()});
        std::copy(values.begin(), values.end(), t.data<int64_t>());
        req.set_tensor(name, t);
    };
    auto set_scalar_i32 = [&](const std::string& name, int32_t value) {
        ov::Tensor t(ov::element::i32, ov::Shape{});
        *t.data<int32_t>() = value;
        req.set_tensor(name, t);
    };
    auto to_host = [](const ov::Tensor& t) {
        ov::Tensor host(t.get_element_type(), t.get_shape());
        t.copy_to(host);
        return host;
    };

    constexpr int32_t prefill_tokens = 12;
    const size_t kv_blocks = (static_cast<size_t>(prefill_tokens) + 1 + kv_block_size - 1) / kv_block_size;
    std::vector<int32_t> kv_ids(kv_blocks);
    std::iota(kv_ids.begin(), kv_ids.end(), 0);

    // Prefill
    req.set_tensor("input", make_block_input(ov::Shape{static_cast<size_t>(prefill_tokens), 1, cfg.hidden}, 41));
    set_i32("past_lens", {0});
    set_i32("subsequence_begins", {0, prefill_tokens});
    set_i32("block_indices", kv_ids);
    set_i32("block_indices_begins", {0, static_cast<int32_t>(kv_ids.size())});
    set_scalar_i32("max_context_len", prefill_tokens);
    set_i32("la.block_indices", {0, 0});
    set_i32("la.block_indices_begins", {0, 2});
    set_i32("la.past_lens", {0});
    set_i32("la.cache_interval", {0});
    set_i64("sampled_tokens_indices", {prefill_tokens - 1});
    req.infer();
    auto prefill_out = to_host(req.get_output_tensor(0));

    // Decode
    req.set_tensor("input", make_block_input(ov::Shape{1, 1, cfg.hidden}, 42));
    set_i32("past_lens", {prefill_tokens});
    set_i32("subsequence_begins", {0, 1});
    set_i32("block_indices", kv_ids);
    set_i32("block_indices_begins", {0, static_cast<int32_t>(kv_ids.size())});
    set_scalar_i32("max_context_len", prefill_tokens + 1);
    set_i32("la.block_indices", {0, 0});
    set_i32("la.block_indices_begins", {0, 2});
    set_i32("la.past_lens", {prefill_tokens});
    set_i32("la.cache_interval", {0});
    set_i64("sampled_tokens_indices", {0});
    req.infer();
    auto decode_out = to_host(req.get_output_tensor(0));

    return {std::move(prefill_out), std::move(decode_out)};
}

std::pair<ov::Tensor, ov::Tensor> allocate_and_run_hybrid_mp(ov::CompiledModel& compiled,
                                                             const Qwen35HybridConfig& cfg) {
    auto cache = compiled.get_property(ov::plugin_managed_cache);
    const auto groups = cache.get_groups();
    size_t kv_idx = groups.size();
    size_t la_idx = groups.size();
    for (size_t i = 0; i < groups.size(); ++i) {
        if (groups[i].kind == ov::CacheKind::KEY_VALUE)
            kv_idx = i;
        else if (groups[i].kind == ov::CacheKind::LINEAR_ATTENTION_STATE)
            la_idx = i;
    }
    OPENVINO_ASSERT(kv_idx < groups.size() && la_idx < groups.size());
    const size_t kv_block_size = groups[kv_idx].block_size;
    const size_t kv_blocks = (13 + kv_block_size - 1) / kv_block_size;
    cache.allocate(kv_idx, kv_blocks, true);
    cache.allocate(la_idx, 2, true);
    auto req = compiled.create_infer_request();
    return run_hybrid_prefill_and_decode(req, cfg, kv_block_size);
}

}  // namespace

// Export/import round-trip for a 4-layer Qwen3.5 hybrid MoE + Gated Output Attention +
// linear-attention model at world_size = 2 (and 4 when 4 GPUs are present): both KEY_VALUE
// and LINEAR_ATTENTION_STATE cache groups are restored on import and produce outputs matching
// both the freshly compiled MP model and the single-GPU reference.
TEST_F(MPSerializationTest, ImportedHybridMoEModelRestoresBothCacheGroupsAndMatchesReference) {
    const auto cfg = hybrid_serialization_config();
    auto model = make_qwen35_hybrid_block(cfg);

    // Single-GPU reference
    auto ref_compiled = core.compile_model(model, rank_device(0), hybrid_ref_config());
    const auto ref_groups =
        ref_compiled.get_property(ov::mp::internal::cache_groups.name()).as<std::vector<ov::CacheGroupInfo>>();
    ASSERT_EQ(ref_groups.size(), 2u);

    size_t ref_kv_block_size = 0;
    for (const auto& g : ref_groups) {
        if (g.kind == ov::CacheKind::KEY_VALUE)
            ref_kv_block_size = g.block_size;
    }
    ASSERT_GT(ref_kv_block_size, 0u);
    const size_t ref_kv_blocks = (13 + ref_kv_block_size - 1) / ref_kv_block_size;

    auto ref_req = ref_compiled.create_infer_request();
    auto ref_ctx = ref_compiled.get_context();
    std::vector<ov::Tensor> ref_cache_tensors;
    for (const auto& group : ref_groups) {
        const size_t nblocks = group.kind == ov::CacheKind::KEY_VALUE ? ref_kv_blocks : 2u;
        for (const auto& info : group.tensors) {
            auto shape = info.shape.get_max_shape();
            shape[0] = nblocks;
            auto remote = ref_ctx.create_tensor(info.element_type, shape);
            ov::Tensor zeros(info.element_type, shape);
            std::memset(zeros.data(), 0, zeros.get_byte_size());
            zeros.copy_to(remote);
            ref_req.set_tensor(info.name, remote);
            ref_cache_tensors.push_back(std::move(remote));
        }
    }
    const auto [ref_prefill, ref_decode] = run_hybrid_prefill_and_decode(ref_req, cfg, ref_kv_block_size);

    for (const uint32_t ws : {uint32_t{2}, uint32_t{4}}) {
        if (!missing_rank_devices(ws).empty())
            continue;
        SCOPED_TRACE("world_size=" + std::to_string(ws));

        std::stringstream blob;
        std::vector<ov::CacheGroupInfo> compiled_groups;
        ov::Tensor exported_prefill;
        ov::Tensor exported_decode;
        {
            auto compiled = core.compile_model(model, mp_device(ws), hybrid_tp_config());
            ASSERT_TRUE(ov::util::contains(compiled.get_property(ov::supported_properties),
                                           ov::plugin_managed_cache.name()));
            compiled_groups = compiled.get_property(ov::plugin_managed_cache).get_groups();
            expect_cache_groups_equal(compiled_groups, ref_groups);
            std::tie(exported_prefill, exported_decode) = allocate_and_run_hybrid_mp(compiled, cfg);
            compiled.export_model(blob);
        }
        ASSERT_GT(blob.str().size(), 0u);

        auto imported = core.import_model(blob, mp_device(ws), hybrid_tp_config());
        EXPECT_TRUE(imported.get_property(ov::loaded_from_cache));
        ASSERT_TRUE(
            ov::util::contains(imported.get_property(ov::supported_properties), ov::plugin_managed_cache.name()));
        const auto imported_groups = imported.get_property(ov::plugin_managed_cache).get_groups();
        expect_cache_groups_equal(imported_groups, compiled_groups);

        const auto [imported_prefill, imported_decode] = allocate_and_run_hybrid_mp(imported, cfg);
        expect_identical(exported_prefill, imported_prefill);
        expect_identical(exported_decode, imported_decode);
        ov::test::utils::compare(ref_prefill, imported_prefill, 1e-1, 5e-2);
        ov::test::utils::compare(ref_decode, imported_decode, 1e-1, 5e-2);
    }
}

// ov::cache_dir cache hit restores both KEY_VALUE and LINEAR_ATTENTION_STATE groups and
// reproduces the freshly compiled hybrid MoE model bit-for-bit.
TEST_F(MPSerializationTest, CacheDirRestoresHybridMoEModelWithBothCacheGroups) {
    const auto cfg = hybrid_serialization_config();
    auto model = make_qwen35_hybrid_block(cfg);

    core.set_property(ov::cache_dir(cache_dir()));

    std::vector<ov::CacheGroupInfo> first_groups;
    ov::Tensor first_prefill;
    ov::Tensor first_decode;
    {
        auto first = core.compile_model(model, mp_device(world_size), hybrid_tp_config());
        EXPECT_FALSE(first.get_property(ov::loaded_from_cache));
        first_groups = first.get_property(ov::plugin_managed_cache).get_groups();
        ASSERT_EQ(first_groups.size(), 2u);
        std::tie(first_prefill, first_decode) = allocate_and_run_hybrid_mp(first, cfg);
    }

    auto second = core.compile_model(model, mp_device(world_size), hybrid_tp_config());
    EXPECT_TRUE(second.get_property(ov::loaded_from_cache));
    const auto second_groups = second.get_property(ov::plugin_managed_cache).get_groups();
    expect_cache_groups_equal(second_groups, first_groups);

    const auto [second_prefill, second_decode] = allocate_and_run_hybrid_mp(second, cfg);
    expect_identical(first_prefill, second_prefill);
    expect_identical(first_decode, second_decode);

    core.set_property(ov::cache_dir(""));
}

}  // namespace
}  // namespace ov::mp::tp::tests
