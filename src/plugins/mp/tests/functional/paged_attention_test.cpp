// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// PagedAttention on TP: the cache the plugin owns, and the numbers it
// produces.
//
// Under tensor parallelism the KV cache is split by head across the rank
// devices, so the pipeline cannot allocate it through one remote context. The
// plugin manages it instead (ov::plugin_managed_cache), and these cases pin
// down both halves of that contract: what the facade reports and does, and
// that a model running on the resulting cache computes what a single rank
// device computes.
//
// Needs two or more rank devices (rank_devices.hpp); the suite skips otherwise.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/plugin_managed_cache.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include <cstdlib>
#include "openvino/util/container_util.hpp"
#include "rank_devices.hpp"
#include "tp_test_models.hpp"

namespace ov::mp::tp::tests {
namespace {

constexpr uint32_t world_size = 2;

/// Enough tokens to fill more than one block, so the block table is not
/// degenerate and a wrong stride shows up.
constexpr size_t prompt_tokens = 40;

/// The only group a paged-attention model without linear attention has.
constexpr size_t kv_group = 0;

std::vector<int32_t> block_range(size_t first, size_t count) {
    std::vector<int32_t> indices(count);
    std::iota(indices.begin(), indices.end(), static_cast<int32_t>(first));
    return indices;
}

class TPPagedAttentionTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (const auto missing = missing_rank_devices(world_size); !missing.empty())
            GTEST_SKIP() << missing;
    }

    /// The cache precision is pinned to f16 rather than left to the plugin,
    /// which would compress it to int8. Quantization is a step function, so the
    /// last-bit difference between a sharded and an unsharded reduction lands
    /// on a different level and the two runs diverge for a reason that has
    /// nothing to do with sharding.
    static ov::AnyMap reference_config() {
        return {ov::hint::kv_cache_precision(ov::element::f16)};
    }

    static ov::AnyMap tp_config() {
        auto config = reference_config();
        config.insert(tensor_parallel());
        return config;
    }

    ov::CompiledModel compile_reference(const std::shared_ptr<ov::Model>& model) {
        return core.compile_model(model, rank_device(0), reference_config());
    }

    static ov::PluginManagedCache cache_of(const ov::CompiledModel& compiled) {
        return compiled.get_property(ov::plugin_managed_cache);
    }

    static bool offers_cache(const ov::CompiledModel& compiled) {
        const auto supported = compiled.get_property(ov::supported_properties);
        return std::find(supported.begin(), supported.end(), ov::plugin_managed_cache.name()) != supported.end();
    }

    static size_t block_size_of(const ov::PluginManagedCache& cache) {
        return cache.get_groups().at(kv_group).block_size;
    }

    /// The KV cache a single device reports for its compiled model: what the TP model has to look like too.
    static ov::CacheGroupInfo device_cache(const ov::CompiledModel& compiled) {
        const auto groups =
            compiled.get_property(ov::mp::internal::cache_groups.name()).as<std::vector<ov::CacheGroupInfo>>();
        OPENVINO_ASSERT(groups.size() == 1, "expected one KV cache group, got ", groups.size());
        return groups.front();
    }

    /// Fills the scheduler metadata of a single sequence with `past` tokens
    /// cached and `tokens` new ones, its blocks listed in `blocks`.
    static void set_metadata(ov::InferRequest& request,
                             size_t past,
                             size_t tokens,
                             const std::vector<int32_t>& blocks) {
        auto scalar = [&](const char* name, int32_t value) {
            ov::Tensor tensor(ov::element::i32, ov::Shape{});
            tensor.data<int32_t>()[0] = value;
            request.set_tensor(name, tensor);
        };
        auto vector = [&](const char* name, const std::vector<int32_t>& values) {
            ov::Tensor tensor(ov::element::i32, ov::Shape{values.size()});
            std::copy(values.begin(), values.end(), tensor.data<int32_t>());
            request.set_tensor(name, tensor);
        };

        vector("past_lens", {static_cast<int32_t>(past)});
        vector("subsequence_begins", {0, static_cast<int32_t>(tokens)});
        vector("block_indices", blocks);
        vector("block_indices_begins", {0, static_cast<int32_t>(blocks.size())});
        scalar("max_context_len", static_cast<int32_t>(past + tokens));
    }

    /// One sequence occupying the first blocks of an otherwise unused cache.
    static void set_prefill_metadata(ov::InferRequest& request, size_t tokens, size_t block_size) {
        set_metadata(request, 0, tokens, block_range(0, (tokens + block_size - 1) / block_size));
    }

    /// Allocates the cache of a single-device model the way a paged-attention
    /// pipeline does, so the reference run has something to write into.
    static std::vector<ov::Tensor> allocate_reference_cache(ov::CompiledModel& compiled,
                                                            ov::InferRequest& request,
                                                            size_t blocks) {
        auto context = compiled.get_context();
        std::vector<ov::Tensor> cache;
        for (const auto& tensor : device_cache(compiled).tensors) {
            auto shape = tensor.shape.get_max_shape();
            shape[0] = blocks;
            cache.push_back(context.create_tensor(tensor.element_type, shape));
            request.set_tensor(tensor.name, cache.back());
        }
        return cache;
    }

    static ov::Tensor to_host(const ov::Tensor& tensor) {
        ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
        tensor.copy_to(host);
        return host;
    }

    static float max_abs_diff(const ov::Tensor& a, const ov::Tensor& b) {
        const auto host_a = to_host(a);
        const auto host_b = to_host(b);
        OPENVINO_ASSERT(host_a.get_element_type() == ov::element::f32 && host_a.get_shape() == host_b.get_shape());
        float diff = 0.0f;
        for (size_t i = 0; i < host_a.get_size(); ++i)
            diff = std::max(diff, std::abs(host_a.data<float>()[i] - host_b.data<float>()[i]));
        return diff;
    }

    /// The decode step following a prefill of `prompt_tokens`, writing to and
    /// attending over `blocks`.
    static ov::Tensor decode(ov::InferRequest& request, const BlockConfig& config, const std::vector<int32_t>& blocks) {
        request.set_tensor("input", make_paged_block_input(config, 1, 2));
        set_metadata(request, prompt_tokens, 1, blocks);
        request.infer();
        return to_host(request.get_output_tensor(0));
    }

    static void prefill(ov::InferRequest& request, const BlockConfig& config, size_t block_size) {
        request.set_tensor("input", make_paged_block_input(config, prompt_tokens, 1));
        set_prefill_metadata(request, prompt_tokens, block_size);
        request.infer();
    }

    ov::Core core;
};

// ---------------------------------------------------------------------------
// The controller contract
// ---------------------------------------------------------------------------

TEST_F(TPPagedAttentionTest, OffersTheCacheOnlyForPagedAttentionModels) {
    auto paged = core.compile_model(make_paged_attention_block(BlockConfig{}), mp_device(world_size), tp_config());
    EXPECT_TRUE(offers_cache(paged));
    EXPECT_TRUE(static_cast<bool>(cache_of(paged)));

    // A stateful model keeps its cache in variables, which the pipeline never
    // allocates; advertising a managed cache there would send it down the wrong
    // path.
    BlockConfig stateful;
    stateful.stateful = true;
    auto sdpa = core.compile_model(make_transformer_block(stateful), mp_device(world_size), tp_config());
    EXPECT_FALSE(offers_cache(sdpa));
}

TEST_F(TPPagedAttentionTest, ReportsTheModelLevelGroup) {
    // Everything the facade reports is about the model as if it were not
    // split: the shapes and the block size are those a single device reports, so
    // the scheduler budgets the whole block and not one rank's share. One KV
    // head is kept by both ranks and still counted once.
    BlockConfig one_kv_head;
    one_kv_head.num_kv_heads = 1;
    for (const auto& config : {BlockConfig{}, one_kv_head}) {
        SCOPED_TRACE(std::to_string(config.num_kv_heads) + " KV heads");
        auto reference = compile_reference(make_paged_attention_block(config));
        auto parallel = core.compile_model(make_paged_attention_block(config), mp_device(world_size), tp_config());

        const auto groups = cache_of(parallel).get_groups();
        ASSERT_EQ(groups.size(), 1u);
        const auto& group = groups[kv_group];
        const auto expected = device_cache(reference);
        EXPECT_EQ(group.kind, ov::CacheKind::KEY_VALUE);
        EXPECT_EQ(group.block_size, expected.block_size);
        EXPECT_EQ(group.block_size_in_bytes, expected.block_size_in_bytes);

        ASSERT_EQ(group.tensors.size(), expected.tensors.size());
        for (size_t i = 0; i < expected.tensors.size(); ++i) {
            SCOPED_TRACE(expected.tensors[i].name);
            EXPECT_EQ(group.tensors[i].name, expected.tensors[i].name);
            EXPECT_EQ(group.tensors[i].layer, expected.tensors[i].layer);
            EXPECT_EQ(group.tensors[i].element_type, expected.tensors[i].element_type);
            EXPECT_EQ(group.tensors[i].shape, expected.tensors[i].shape);
        }
        EXPECT_EQ(cache_of(parallel).get_num_allocated_blocks(kv_group), 0u);
    }
}

TEST_F(TPPagedAttentionTest, AllocatesReallocatesAndDeallocates) {
    auto compiled = core.compile_model(make_paged_attention_block(BlockConfig{}), mp_device(world_size), tp_config());
    auto cache = cache_of(compiled);

    cache.allocate(kv_group, 4, false);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), 4u);
    EXPECT_THROW(cache.allocate(kv_group, 8, false), ov::Exception);

    cache.reallocate(kv_group, 9, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), 9u);
    cache.reallocate(kv_group, 2, false);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), 2u);

    cache.deallocate(kv_group);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), 0u);
    EXPECT_NO_THROW(cache.deallocate(kv_group));
    EXPECT_THROW(cache.reallocate(kv_group, 4, false), ov::Exception);

    // Usable again after a deallocation -- a pipeline reuses the model across chats.
    cache.allocate(kv_group, 3, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), 3u);

    EXPECT_THROW(cache.allocate(kv_group + 1, 3, false), ov::Exception);
    EXPECT_THROW(cache.reallocate(kv_group, 0, false), ov::Exception);
}

TEST_F(TPPagedAttentionTest, TheCacheOutlivesItsCompiledModelAndCore) {
    ov::PluginManagedCache cache;
    {
        ov::Core local;
        auto compiled =
            local.compile_model(make_paged_attention_block(BlockConfig{}), mp_device(world_size), tp_config());
        cache = cache_of(compiled);
    }
    cache.allocate(kv_group, 4, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), 4u);
    cache.deallocate(kv_group);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), 0u);
}

TEST_F(TPPagedAttentionTest, AvailableMemoryFollowsTheAllocation) {
    auto compiled = core.compile_model(make_paged_attention_block(BlockConfig{}), mp_device(world_size), tp_config());
    // A request holds the cache too: freeing must reach it as well.
    auto request = compiled.create_infer_request();
    auto cache = cache_of(compiled);
    const size_t block_bytes = cache.get_groups()[kv_group].block_size_in_bytes;

    const size_t before = cache.get_available_memory();
    EXPECT_GT(before, 0u);
    EXPECT_EQ(before % block_bytes, 0u);

    constexpr size_t blocks = 4096;
    cache.allocate(kv_group, blocks, false);
    const size_t allocated = cache.get_available_memory();
    EXPECT_LE(allocated + blocks * block_bytes, before);

    cache.deallocate(kv_group);
    EXPECT_EQ(cache.get_available_memory(), before);
}

TEST_F(TPPagedAttentionTest, FailedReallocationKeepsTheCache) {
    BlockConfig config;
    auto model = make_paged_attention_block(config);
    auto reference_model = compile_reference(model);
    auto reference = reference_model.create_infer_request();
    auto parallel_model = core.compile_model(model, mp_device(world_size), tp_config());
    auto parallel = parallel_model.create_infer_request();

    auto cache = cache_of(parallel_model);
    const size_t block_size = block_size_of(cache);
    const size_t blocks = (prompt_tokens + block_size) / block_size;
    auto reference_cache = allocate_reference_cache(reference_model, reference, blocks);
    cache.allocate(kv_group, blocks, true);

    prefill(reference, config, block_size);
    prefill(parallel, config, block_size);

    // Far more than any device holds: the allocation is refused before anything is bound.
    const size_t too_many = cache.get_available_memory() / cache.get_groups()[kv_group].block_size_in_bytes * 16 + 1;
    EXPECT_THROW(cache.reallocate(kv_group, too_many, false), ov::Exception);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_group), blocks);

    // The prefill's keys and values are still there.
    ov::test::utils::compare(decode(reference, config, block_range(0, blocks)),
                             decode(parallel, config, block_range(0, blocks)),
                             1e-2,
                             1e-2);
}

TEST_F(TPPagedAttentionTest, RejectsTensorsOnCachePorts) {
    auto compiled = core.compile_model(make_paged_attention_block(BlockConfig{}), mp_device(world_size), tp_config());
    auto request = compiled.create_infer_request();
    const auto tensor = cache_of(compiled).get_groups()[kv_group].tensors.front();

    ov::Tensor host(tensor.element_type, tensor.shape.get_min_shape());
    EXPECT_THROW(request.set_tensor(tensor.name, host), ov::Exception);
    EXPECT_THROW(request.get_tensor(tensor.name), ov::Exception);
}

TEST_F(TPPagedAttentionTest, RefusesToInferWithoutACache) {
    auto compiled = core.compile_model(make_paged_attention_block(BlockConfig{}), mp_device(world_size), tp_config());
    auto request = compiled.create_infer_request();
    auto cache = cache_of(compiled);

    BlockConfig config;
    request.set_tensor("input", make_paged_block_input(config, prompt_tokens));
    set_prefill_metadata(request, prompt_tokens, block_size_of(cache));

    // Nothing allocated the cache, so there is nothing to attend over. Saying
    // so beats reading whatever the device memory held.
    EXPECT_THROW(request.infer(), ov::Exception);

    // Nor after it was freed again.
    cache.allocate(kv_group, 4, false);
    cache.deallocate(kv_group);
    EXPECT_THROW(request.infer(), ov::Exception);
}

// ---------------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------------

TEST_F(TPPagedAttentionTest, MatchesSingleDeviceOnAPrefill) {
    BlockConfig config;
    auto model = make_paged_attention_block(config);

    auto reference_model = compile_reference(model);
    auto reference = reference_model.create_infer_request();

    auto parallel_model = core.compile_model(model, mp_device(world_size), tp_config());
    auto cache = cache_of(parallel_model);
    const size_t block_size = block_size_of(cache);
    const size_t blocks = (prompt_tokens + block_size - 1) / block_size;

    auto reference_cache = allocate_reference_cache(reference_model, reference, blocks);
    cache.allocate(kv_group, blocks, false);
    // Created after the allocation: the cache is bound to it on creation.
    auto parallel = parallel_model.create_infer_request();

    auto input = make_paged_block_input(config, prompt_tokens);
    reference.set_tensor("input", input);
    parallel.set_tensor("input", input);
    set_prefill_metadata(reference, prompt_tokens, block_size);
    set_prefill_metadata(parallel, prompt_tokens, block_size);

    reference.infer();
    parallel.infer();

    // Splitting a reduction across devices reorders the additions, so the two
    // results differ in the last bits; f16 activations set the floor.
    ov::test::utils::compare(to_host(reference.get_output_tensor(0)),
                             to_host(parallel.get_output_tensor(0)),
                             1e-2,
                             1e-2);
}

TEST_F(TPPagedAttentionTest, MatchesSingleDeviceAcrossTwoSteps) {
    // One KV head: both ranks keep it and half of its query heads each. Fused projections: one
    // weight per fused projection, cut per part.
    BlockConfig one_kv_head;
    one_kv_head.num_kv_heads = 1;
    BlockConfig fused;
    fused.qkv = Fused::VARIADIC_SPLIT;
    fused.gate_up = Fused::SPLIT;
    for (const auto& config : {BlockConfig{}, one_kv_head, fused}) {
        SCOPED_TRACE(std::to_string(config.num_kv_heads) + " KV heads, fused " +
                     std::to_string(config.qkv != Fused::NONE));
        auto model = make_paged_attention_block(config);

        auto reference_model = compile_reference(model);
        auto reference = reference_model.create_infer_request();

        auto parallel_model = core.compile_model(model, mp_device(world_size), tp_config());
        // Created before the allocation: the cache is bound to it when allocated.
        auto parallel = parallel_model.create_infer_request();

        auto cache = cache_of(parallel_model);
        const size_t block_size = block_size_of(cache);
        const size_t blocks = (prompt_tokens + block_size) / block_size;

        auto reference_cache = allocate_reference_cache(reference_model, reference, blocks);
        cache.allocate(kv_group, blocks, false);

        // Prefill, then one generated token attending over what the prefill wrote.
        // A cache sharded inconsistently with the query heads is still fine on the
        // first step and wrong on the second.
        prefill(reference, config, block_size);
        prefill(parallel, config, block_size);

        // Growing the cache in between keeps what the prefill wrote and rebinds the request.
        cache.reallocate(kv_group, blocks + 5, true);

        ov::test::utils::compare(decode(reference, config, block_range(0, blocks)),
                                 decode(parallel, config, block_range(0, blocks)),
                                 1e-2,
                                 1e-2);
    }
}

TEST_F(TPPagedAttentionTest, CopiedBlocksHoldTheSameKeysAndValues) {
    // Copy-on-write duplicates blocks; the ranks hold different heads of the
    // same block indices, so each has to copy.
    BlockConfig config;
    auto model = make_paged_attention_block(config);
    auto reference_model = compile_reference(model);
    auto reference = reference_model.create_infer_request();
    auto parallel_model = core.compile_model(model, mp_device(world_size), tp_config());
    auto parallel = parallel_model.create_infer_request();

    auto cache = cache_of(parallel_model);
    const size_t block_size = block_size_of(cache);
    const size_t blocks = (prompt_tokens + block_size) / block_size;
    auto reference_cache = allocate_reference_cache(reference_model, reference, blocks);
    cache.allocate(kv_group, 2 * blocks + 1, false);

    prefill(reference, config, block_size);
    prefill(parallel, config, block_size);

    std::map<size_t, std::list<size_t>> copies;
    for (size_t block = 0; block < blocks; ++block)
        copies[block] = {blocks + 1 + block};
    cache.copy_blocks(kv_group, copies);

    ov::test::utils::compare(decode(reference, config, block_range(0, blocks)),
                             decode(parallel, config, block_range(blocks + 1, blocks)),
                             1e-2,
                             1e-2);

    EXPECT_THROW(cache.copy_blocks(kv_group, {{2 * blocks + 1, {0}}}), ov::Exception);
    EXPECT_THROW(cache.copy_blocks(kv_group, {{0, {2 * blocks + 1}}}), ov::Exception);
}

TEST_F(TPPagedAttentionTest, ZeroedBlocksMatchAZeroInitializedCache) {
    BlockConfig config;
    auto compiled = core.compile_model(make_paged_attention_block(config), mp_device(world_size), tp_config());
    auto request = compiled.create_infer_request();
    auto cache = cache_of(compiled);
    const size_t block_size = block_size_of(cache);
    const size_t blocks = (prompt_tokens + block_size) / block_size;
    const auto used = block_range(0, blocks);

    // A decode over a zero-initialized cache, as if the prefill had written zeros.
    cache.allocate(kv_group, blocks, true);
    const auto over_zeros = decode(request, config, used);

    prefill(request, config, block_size);
    const auto over_prefill = decode(request, config, used);
    // The cache matters, or the comparison below proves nothing.
    EXPECT_GT(max_abs_diff(over_zeros, over_prefill), 1e-2f);

    cache.zero_blocks(kv_group, {used.begin(), used.end()});
    EXPECT_EQ(max_abs_diff(over_zeros, decode(request, config, used)), 0.0f);

    EXPECT_THROW(cache.zero_blocks(kv_group, {blocks}), ov::Exception);
}

class TPHybridCacheTest : public ::testing::TestWithParam<uint32_t> {
protected:
    static uint32_t world_size() {
        return GetParam();
    }

    void SetUp() override {
        if (const auto missing = missing_rank_devices(world_size()); !missing.empty())
            GTEST_SKIP() << missing;
    }

    static Qwen35HybridConfig hybrid_config() {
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

    static ov::AnyMap reference_config() {
        return {
            ov::hint::inference_precision(ov::element::f16),
            ov::hint::kv_cache_precision(ov::element::f16),
        };
    }

    static ov::AnyMap tp_config() {
        return {
            tensor_parallel(),
            ov::device::properties(rank_device_type(),
                                   ov::hint::inference_precision(ov::element::f16),
                                   ov::hint::kv_cache_precision(ov::element::f16)),
        };
    }

    ov::CompiledModel compile_reference(const std::shared_ptr<ov::Model>& model) {
        return core.compile_model(model, rank_device(0), reference_config());
    }

    ov::CompiledModel compile_parallel(const std::shared_ptr<ov::Model>& model) {
        return core.compile_model(model, mp_device(world_size()), tp_config());
    }

    static ov::PluginManagedCache cache_of(const ov::CompiledModel& compiled) {
        return compiled.get_property(ov::plugin_managed_cache);
    }

    static std::vector<ov::CacheGroupInfo> device_cache_groups(const ov::CompiledModel& compiled) {
        return compiled.get_property(ov::mp::internal::cache_groups.name()).as<std::vector<ov::CacheGroupInfo>>();
    }

    static std::pair<size_t, size_t> find_hybrid_groups(const std::vector<ov::CacheGroupInfo>& groups) {
        size_t kv_idx = groups.size();
        size_t la_idx = groups.size();
        for (size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].kind == ov::CacheKind::KEY_VALUE)
                kv_idx = i;
            else if (groups[i].kind == ov::CacheKind::LINEAR_ATTENTION_STATE)
                la_idx = i;
        }
        return {kv_idx, la_idx};
    }

    /// Allocates and zero-initializes both KEY_VALUE and LINEAR_ATTENTION_STATE caches on the single-GPU reference.
    static std::vector<ov::Tensor> allocate_reference_hybrid_cache(ov::CompiledModel& compiled,
                                                                   ov::InferRequest& request,
                                                                   size_t kv_blocks,
                                                                   size_t la_blocks) {
        auto context = compiled.get_context();
        std::vector<ov::Tensor> tensors;
        for (const auto& group : device_cache_groups(compiled)) {
            const size_t num_blocks = group.kind == ov::CacheKind::KEY_VALUE ? kv_blocks : la_blocks;
            for (const auto& info : group.tensors) {
                auto shape = info.shape.get_max_shape();
                shape[0] = num_blocks;
                auto remote = context.create_tensor(info.element_type, shape);
                ov::Tensor zeros(info.element_type, shape);
                std::memset(zeros.data(), 0, zeros.get_byte_size());
                zeros.copy_to(remote);
                request.set_tensor(info.name, remote);
                tensors.push_back(std::move(remote));
            }
        }
        return tensors;
    }

    static void set_i32(ov::InferRequest& req, const std::string& name, const std::vector<int32_t>& values) {
        ov::Tensor t(ov::element::i32, ov::Shape{values.size()});
        std::copy(values.begin(), values.end(), t.data<int32_t>());
        req.set_tensor(name, t);
    }

    static void set_i64(ov::InferRequest& req, const std::string& name, const std::vector<int64_t>& values) {
        ov::Tensor t(ov::element::i64, ov::Shape{values.size()});
        std::copy(values.begin(), values.end(), t.data<int64_t>());
        req.set_tensor(name, t);
    }

    static void set_scalar_i32(ov::InferRequest& req, const std::string& name, int32_t value) {
        ov::Tensor t(ov::element::i32, ov::Shape{});
        *t.data<int32_t>() = value;
        req.set_tensor(name, t);
    }

    static ov::Tensor to_host(const ov::Tensor& tensor) {
        ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
        tensor.copy_to(host);
        return host;
    }

    static float max_abs_diff(const ov::Tensor& a, const ov::Tensor& b) {
        const auto host_a = to_host(a);
        const auto host_b = to_host(b);
        OPENVINO_ASSERT(host_a.get_element_type() == ov::element::f32 && host_a.get_shape() == host_b.get_shape());
        float diff = 0.0f;
        for (size_t i = 0; i < host_a.get_size(); ++i)
            diff = std::max(diff, std::abs(host_a.data<float>()[i] - host_b.data<float>()[i]));
        return diff;
    }

    static ov::Tensor run_hybrid_step(ov::InferRequest& req,
                                      const Qwen35HybridConfig& cfg,
                                      int32_t past_len,
                                      int32_t tokens,
                                      const std::vector<int32_t>& kv_block_ids,
                                      int32_t la_block_id,
                                      int32_t seed) {
        req.set_tensor("input", make_block_input(ov::Shape{static_cast<size_t>(tokens), 1, cfg.hidden}, seed));
        set_i32(req, "past_lens", {past_len});
        set_i32(req, "subsequence_begins", {0, tokens});
        set_i32(req, "block_indices", kv_block_ids);
        set_i32(req, "block_indices_begins", {0, static_cast<int32_t>(kv_block_ids.size())});
        set_scalar_i32(req, "max_context_len", past_len + tokens);
        set_i32(req, "la.block_indices", {la_block_id, la_block_id});
        set_i32(req, "la.block_indices_begins", {0, 2});
        set_i32(req, "la.past_lens", {past_len});
        set_i32(req, "la.cache_interval", {0});
        set_i64(req, "sampled_tokens_indices", {tokens - 1});
        req.infer();
        return to_host(req.get_output_tensor(0));
    }

    bool device_supports_systolic_moe() {
        if (rank_device_type() != "GPU")
            return false;
        try {
            const auto caps = core.get_property(rank_device(0), ov::device::capabilities);
            return std::find(caps.begin(), caps.end(), "HW_MATMUL") != caps.end();
        } catch (const std::exception&) {
            return false;
        }
    }

    ov::Core core;
};

TEST_P(TPHybridCacheTest, ReportsBothGroupsMatchingSingleDevice) {
    const auto cfg = hybrid_config();
    auto model = make_qwen35_hybrid_block(cfg);
    auto reference = compile_reference(model);
    auto parallel = compile_parallel(model);

    ASSERT_TRUE(ov::util::contains(parallel.get_property(ov::supported_properties), ov::plugin_managed_cache.name()));

    const auto expected_groups = device_cache_groups(reference);
    auto cache = cache_of(parallel);
    const auto actual_groups = cache.get_groups();
    ASSERT_EQ(expected_groups.size(), 2u);
    ASSERT_EQ(actual_groups.size(), 2u);

    const auto [exp_kv, exp_la] = find_hybrid_groups(expected_groups);
    const auto [act_kv, act_la] = find_hybrid_groups(actual_groups);
    ASSERT_LT(exp_kv, expected_groups.size());
    ASSERT_LT(exp_la, expected_groups.size());
    ASSERT_LT(act_kv, actual_groups.size());
    ASSERT_LT(act_la, actual_groups.size());

    auto check_group = [&](const ov::CacheGroupInfo& actual, const ov::CacheGroupInfo& expected, size_t group_idx) {
        EXPECT_EQ(actual.kind, expected.kind);
        EXPECT_EQ(actual.block_size, expected.block_size);
        EXPECT_EQ(actual.block_size_in_bytes, expected.block_size_in_bytes);
        ASSERT_EQ(actual.tensors.size(), expected.tensors.size());
        for (size_t i = 0; i < expected.tensors.size(); ++i) {
            SCOPED_TRACE(expected.tensors[i].name);
            EXPECT_EQ(actual.tensors[i].name, expected.tensors[i].name);
            EXPECT_EQ(actual.tensors[i].layer, expected.tensors[i].layer);
            EXPECT_EQ(actual.tensors[i].element_type, expected.tensors[i].element_type);
            EXPECT_EQ(actual.tensors[i].shape, expected.tensors[i].shape);
        }
        EXPECT_EQ(cache.get_num_allocated_blocks(group_idx), 0u);
    };

    check_group(actual_groups[act_kv], expected_groups[exp_kv], act_kv);
    check_group(actual_groups[act_la], expected_groups[exp_la], act_la);
    EXPECT_EQ(actual_groups[act_kv].tensors.size(), 2u);
    EXPECT_EQ(actual_groups[act_la].tensors.size(), 6u);
    EXPECT_EQ(actual_groups[act_la].block_size, 1u);
}

TEST_P(TPHybridCacheTest, AvailableMemoryTracksBothGroupsPerADR0003) {
    const auto cfg = hybrid_config();
    auto model = make_qwen35_hybrid_block(cfg);
    auto parallel = compile_parallel(model);
    auto request = parallel.create_infer_request();
    auto cache = cache_of(parallel);

    const auto groups = cache.get_groups();
    const auto [kv_idx, la_idx] = find_hybrid_groups(groups);
    ASSERT_LT(kv_idx, groups.size());
    ASSERT_LT(la_idx, groups.size());

    // ADR 0003: hybrid get_available_memory() is bounded by min_r(free_r) per rank, not cluster-multiplied.
    size_t min_rank_total = std::numeric_limits<size_t>::max();
    for (uint32_t r = 0; r < world_size(); ++r) {
        const auto mem = core.get_property(rank_device(r), ov::mp::internal::device_memory.name())
                             .as<ov::mp::internal::DeviceMemory>();
        min_rank_total = std::min<size_t>(min_rank_total, mem.total);
    }

    const size_t before = cache.get_available_memory();
    EXPECT_GT(before, 0u);
    EXPECT_LE(before, min_rank_total);

    constexpr size_t kv_blocks = 2048;
    constexpr size_t la_blocks = 2048;
    const size_t la_block_bytes = groups[la_idx].block_size_in_bytes;

    cache.allocate(kv_idx, kv_blocks, false);
    const size_t after_kv = cache.get_available_memory();
    EXPECT_LT(after_kv, before);

    cache.allocate(la_idx, la_blocks, false);
    const size_t after_both = cache.get_available_memory();
    EXPECT_LE(after_both + la_blocks * la_block_bytes, after_kv);

    cache.deallocate(la_idx);
    EXPECT_EQ(cache.get_available_memory(), after_kv);

    cache.deallocate(kv_idx);
    EXPECT_EQ(cache.get_available_memory(), before);
}

TEST_P(TPHybridCacheTest, IndependentGroupOperationsAndPortGuards) {
    const auto cfg = hybrid_config();
    auto model = make_qwen35_hybrid_block(cfg);
    auto reference_model = compile_reference(model);
    auto reference = reference_model.create_infer_request();
    auto parallel_model = compile_parallel(model);
    auto parallel = parallel_model.create_infer_request();
    auto cache = cache_of(parallel_model);

    const auto groups = cache.get_groups();
    const auto [kv_idx, la_idx] = find_hybrid_groups(groups);
    ASSERT_LT(kv_idx, groups.size());
    ASSERT_LT(la_idx, groups.size());

    // set_tensor / get_tensor rejected on EVERY cache port of BOTH groups.
    for (const auto& group : groups) {
        for (const auto& t : group.tensors) {
            ov::Tensor host(t.element_type, t.shape.get_min_shape());
            EXPECT_THROW(parallel.set_tensor(t.name, host), ov::Exception) << t.name;
            EXPECT_THROW(parallel.get_tensor(t.name), ov::Exception) << t.name;
        }
    }

    constexpr int32_t prefill_tokens = 20;
    const size_t kv_block_size = groups[kv_idx].block_size;
    const size_t needed_kv_blocks = (static_cast<size_t>(prefill_tokens) + kv_block_size) / kv_block_size;
    const auto kv_src_blocks = block_range(0, needed_kv_blocks);
    const auto kv_dst_blocks = block_range(needed_kv_blocks, needed_kv_blocks);

    // infer() must throw when 0/2 or 1/2 groups are allocated.
    EXPECT_THROW(run_hybrid_step(parallel, cfg, 0, prefill_tokens, kv_src_blocks, 0, 11), ov::Exception);

    cache.allocate(kv_idx, 2 * needed_kv_blocks, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_idx), 2 * needed_kv_blocks);
    EXPECT_EQ(cache.get_num_allocated_blocks(la_idx), 0u);
    EXPECT_THROW(run_hybrid_step(parallel, cfg, 0, prefill_tokens, kv_src_blocks, 0, 11), ov::Exception);

    cache.deallocate(kv_idx);
    cache.allocate(la_idx, 3, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_idx), 0u);
    EXPECT_EQ(cache.get_num_allocated_blocks(la_idx), 3u);
    EXPECT_THROW(run_hybrid_step(parallel, cfg, 0, prefill_tokens, kv_src_blocks, 0, 11), ov::Exception);

    // Allocate KV group independently and verify independent reallocate does not alter LA count.
    cache.allocate(kv_idx, 2 * needed_kv_blocks, true);
    cache.reallocate(kv_idx, 2 * needed_kv_blocks + 2, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_idx), 2 * needed_kv_blocks + 2);
    EXPECT_EQ(cache.get_num_allocated_blocks(la_idx), 3u);

    auto ref_cache = allocate_reference_hybrid_cache(reference_model, reference, needed_kv_blocks, 2);

    // Prefill both reference and MP into KV blocks [0..needed_kv_blocks) and LA block 0.
    const auto ref_prefill = run_hybrid_step(reference, cfg, 0, prefill_tokens, kv_src_blocks, 0, 11);
    const auto mp_prefill = run_hybrid_step(parallel, cfg, 0, prefill_tokens, kv_src_blocks, 0, 11);
    ov::test::utils::compare(ref_prefill, mp_prefill, 1e-1, 5e-2);

    // Copy both KV and LA blocks into disjoint destination slots and decode from copied slots.
    std::map<size_t, std::list<size_t>> kv_copies;
    for (size_t i = 0; i < needed_kv_blocks; ++i)
        kv_copies[i] = {needed_kv_blocks + i};
    cache.copy_blocks(kv_idx, kv_copies);
    cache.copy_blocks(la_idx, {{0, {1}}});

    const auto ref_decode = run_hybrid_step(reference, cfg, prefill_tokens, 1, kv_src_blocks, 0, 12);
    const auto mp_decode_copied = run_hybrid_step(parallel, cfg, prefill_tokens, 1, kv_dst_blocks, 1, 12);
    ov::test::utils::compare(ref_decode, mp_decode_copied, 1e-1, 5e-2);

    // Zero copied blocks on both groups: decode over zeroed slots must match decode over never-written zero slot 2.
    const auto mp_decode_fresh_zeros = run_hybrid_step(parallel, cfg, prefill_tokens, 1,
                                                       block_range(2 * needed_kv_blocks, needed_kv_blocks), 2, 12);
    EXPECT_GT(max_abs_diff(mp_decode_copied, mp_decode_fresh_zeros), 1e-3f);

    cache.zero_blocks(kv_idx, {kv_dst_blocks.begin(), kv_dst_blocks.end()});
    cache.zero_blocks(la_idx, {1});
    const auto mp_decode_after_zero = run_hybrid_step(parallel, cfg, prefill_tokens, 1, kv_dst_blocks, 1, 12);
    EXPECT_EQ(max_abs_diff(mp_decode_fresh_zeros, mp_decode_after_zero), 0.0f);

    // Out-of-bounds group/block operations throw cleanly.
    EXPECT_THROW(cache.allocate(groups.size(), 1, false), ov::Exception);
    EXPECT_THROW(cache.copy_blocks(la_idx, {{3, {0}}}), ov::Exception);
    EXPECT_THROW(cache.zero_blocks(la_idx, {3}), ov::Exception);

    // Deallocate both groups -> infer() refused again.
    cache.deallocate(kv_idx);
    cache.deallocate(la_idx);
    EXPECT_EQ(cache.get_num_allocated_blocks(kv_idx), 0u);
    EXPECT_EQ(cache.get_num_allocated_blocks(la_idx), 0u);
    EXPECT_THROW(run_hybrid_step(parallel, cfg, 0, prefill_tokens, kv_src_blocks, 0, 11), ov::Exception);
}

TEST_P(TPHybridCacheTest, MatchesSingleDeviceAcrossPrefillAndMultiStepDecode) {
    const auto cfg = hybrid_config();
    auto model = make_qwen35_hybrid_block(cfg);
    auto reference_model = compile_reference(model);
    auto reference = reference_model.create_infer_request();
    auto parallel_model = compile_parallel(model);
    auto parallel = parallel_model.create_infer_request();

    if (device_supports_systolic_moe()) {
        auto runtime = parallel_model.get_runtime_model();
        ASSERT_NE(runtime, nullptr);
        size_t fused_moe_count = 0;
        size_t fused_moe_with_shared_count = 0;
        for (const auto& op : runtime->get_ops()) {
            const auto& rt = op->get_rt_info();
            const auto it = rt.find("layerType");
            if (it != rt.end() && it->second.as<std::string>() == "moe_3gemm_fused_compressed") {
                ++fused_moe_count;
                const auto orig_it = rt.find("originalLayersNames");
                if (orig_it != rt.end() &&
                    orig_it->second.as<std::string>().find("moe_combine_add") != std::string::npos) {
                    ++fused_moe_with_shared_count;
                }
            }
        }
        EXPECT_EQ(fused_moe_count, 4u);
        EXPECT_EQ(fused_moe_with_shared_count, 4u);
    }

    auto cache = cache_of(parallel_model);
    const auto groups = cache.get_groups();
    const auto [kv_idx, la_idx] = find_hybrid_groups(groups);
    ASSERT_LT(kv_idx, groups.size());
    ASSERT_LT(la_idx, groups.size());

    constexpr int32_t prefill_tokens = 20;
    const size_t kv_block_size = groups[kv_idx].block_size;
    const size_t kv_blocks = (static_cast<size_t>(prefill_tokens) + 2 + kv_block_size - 1) / kv_block_size;
    const auto kv_ids = block_range(0, kv_blocks);

    auto ref_cache = allocate_reference_hybrid_cache(reference_model, reference, kv_blocks, 2);
    cache.allocate(kv_idx, kv_blocks, true);
    cache.allocate(la_idx, 2, true);

    // Step 0: Prefill
    {
        SCOPED_TRACE("prefill");
        const auto ref_out = run_hybrid_step(reference, cfg, 0, prefill_tokens, kv_ids, 0, 21);
        const auto mp_out = run_hybrid_step(parallel, cfg, 0, prefill_tokens, kv_ids, 0, 21);
        ov::test::utils::compare(ref_out, mp_out, 1e-1, 5e-2);
    }

    // Grow both cache groups with copy_existing=true between prefill and decode.
    cache.reallocate(kv_idx, kv_blocks + 2, true);
    cache.reallocate(la_idx, 4, true);

    // Steps 1 & 2: Multi-step autoregressive decode.
    // 4 stacked u4-compressed SwiGLU MoE layers in f16 (1024-dim split across up to 4 ranks)
    // accumulate ~0.22 max logit rounding on 1-token GEMV decode (consistent with 0.25 abs_tol in accuracy_test.cpp).
    for (int32_t step = 0; step < 2; ++step) {
        SCOPED_TRACE("decode_step_" + std::to_string(step));
        const auto ref_out = run_hybrid_step(reference, cfg, prefill_tokens + step, 1, kv_ids, 0, 22 + step);
        const auto mp_out = run_hybrid_step(parallel, cfg, prefill_tokens + step, 1, kv_ids, 0, 22 + step);
        ov::test::utils::compare(ref_out, mp_out, 2.5e-1, 5e-2);
    }
}

INSTANTIATE_TEST_SUITE_P(TP,
                         TPHybridCacheTest,
                         ::testing::Values(uint32_t{2}, uint32_t{4}),
                         [](const ::testing::TestParamInfo<uint32_t>& info) {
                             return "world" + std::to_string(info.param);
                         });

#ifdef ENABLE_MP_DEBUG_CAPS

/// Synthetic hybrid model combining:
/// - Layer 0: full attention (PagedAttentionExtension, key_cache.0 / value_cache.0) + tiled 3-GEMM MoE (gated shared expert)
/// - Layer 1: replicated linear attention (PagedCausalConv1D conv_state_table.1 + PagedGatedDeltaNet gated_delta_state_table.1)
std::shared_ptr<ov::Model> make_hybrid_pa_la_moe_model(const BlockConfig& pa_cfg) {
    ov::ParameterVector params;
    auto named_param = [&](const std::string& name, ov::element::Type et, const ov::PartialShape& shape) {
        auto p = std::make_shared<ov::op::v0::Parameter>(et, shape);
        p->set_friendly_name(name);
        p->output(0).set_names({name});
        params.push_back(p);
        return p;
    };

    const auto H = static_cast<int64_t>(pa_cfg.hidden);
    const size_t q_features = pa_cfg.num_heads * pa_cfg.head_dim;

    auto data = named_param("input", ov::element::f32, ov::PartialShape{ov::Dimension::dynamic(), 1, H});

    // Layer 0: PagedAttentionExtension (same head-layout pattern as make_paged_attention_block)
    const auto [q, k, v] = make_qkv(data, pa_cfg);
    auto reshape_2d = [&](const ov::Output<ov::Node>& x, size_t features) {
        return std::make_shared<ov::op::v1::Reshape>(
            x,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(features)}),
            false);
    };
    auto q_heads = transpose_heads(reshape_to_heads(q, pa_cfg.num_heads, pa_cfg.head_dim, pa_cfg.infer_heads));
    auto k_heads = transpose_heads(reshape_to_heads(k, pa_cfg.num_kv_heads, pa_cfg.head_dim, pa_cfg.infer_heads));
    auto v_heads = transpose_heads(reshape_to_heads(v, pa_cfg.num_kv_heads, pa_cfg.head_dim, pa_cfg.infer_heads));
    auto flatten = [](const ov::Output<ov::Node>& heads) {
        auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, -1});
        return std::make_shared<ov::op::v1::Reshape>(transpose_heads(heads), shape, /*special_zero=*/true);
    };
    auto q_2d = flatten(q_heads);
    auto k_2d = flatten(k_heads);
    auto v_2d = flatten(v_heads);

    auto key_cache = named_param("key_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4));
    auto value_cache = named_param("value_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4));
    auto past_lens = named_param("past_lens", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto subsequence_begins = named_param("subsequence_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices = named_param("block_indices", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices_begins =
        named_param("block_indices_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto max_context_len = named_param("max_context_len", ov::element::i32, ov::PartialShape{});

    auto scalar_i32 = [](int32_t value) {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, std::vector<int32_t>{value});
    };
    auto empty_i32 = []() {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    };
    auto empty_f32 = []() {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, std::vector<float>{});
    };

    const ov::OutputVector pa_args{
        q_2d,
        k_2d,
        v_2d,
        key_cache,
        value_cache,
        past_lens,
        subsequence_begins,
        block_indices,
        block_indices_begins,
        ov::op::v0::Constant::create(ov::element::f32,
                                     ov::Shape{},
                                     std::vector<float>{1.0f / std::sqrt(static_cast<float>(pa_cfg.head_dim))}),
        scalar_i32(0),
        empty_f32(),
        max_context_len,
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_f32(),
        empty_f32(),
        scalar_i32(0),
        scalar_i32(0),
        empty_f32(),
        scalar_i32(0),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, std::vector<uint8_t>{}),
        empty_i32(),
    };
    auto pa = std::make_shared<ov::op::PagedAttentionExtension>(pa_args);
    pa->set_friendly_name("paged_attention.0");
    pa->get_rt_info()["num_k_heads"] = pa_cfg.num_kv_heads;
    pa->get_rt_info()["num_v_heads"] = pa_cfg.num_kv_heads;
    pa->get_rt_info()["k_head_size"] = pa_cfg.head_dim;
    pa->get_rt_info()["v_head_size"] = pa_cfg.head_dim;

    auto key_shape = std::make_shared<ov::op::v3::ShapeOf>(k_heads, ov::element::i64);
    auto head_dim = std::make_shared<ov::op::v0::Unsqueeze>(
        std::make_shared<ov::op::v8::Gather>(
            key_shape,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0})),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
    auto restored = std::make_shared<ov::op::v1::Reshape>(
        pa->output(0),
        std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}),
                             head_dim},
            0),
        /*special_zero=*/true);
    auto pa_3d = std::make_shared<ov::op::v1::Reshape>(
        transpose_heads(restored),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 1, static_cast<int64_t>(q_features)}),
        /*special_zero=*/true);
    auto out_proj = make_projection(pa_3d, q_features, pa_cfg.hidden, pa_cfg, false, 4);
    auto after_attn_3d = std::make_shared<ov::op::v1::Add>(data, out_proj);
    auto after_attn = reshape_2d(after_attn_3d, pa_cfg.hidden);

    // Layer 0 MoE: Tiled 3-GEMM MoE with gated shared expert (2D [-1, H]).
    MoEConfig moe_cfg;
    moe_cfg.hidden = pa_cfg.hidden;
    moe_cfg.num_experts = 4;
    moe_cfg.top_k = 2;
    moe_cfg.moe_intermediate = 64;
    moe_cfg.shared_expert = true;
    moe_cfg.shared_expert_gated = true;
    moe_cfg.weights_precision = ov::element::f32;
    moe_cfg.activation_precision = ov::element::f32;
    moe_cfg.group_size = -1;
    auto moe_out = make_tiled_3gemm_moe_subgraph(after_attn, moe_cfg, "layer0_");
    auto after_moe = std::make_shared<ov::op::v1::Add>(after_attn, moe_out);

    // Layer 1: Replicated linear attention (PagedCausalConv1D + PagedGatedDeltaNet).
    const size_t la_heads = 4;
    const size_t la_k_dim = 16;
    const size_t la_v_dim = 16;
    const size_t qkv_dim = la_heads * (2 * la_k_dim + la_v_dim);
    const size_t z_dim = la_heads * la_v_dim;

    auto make_lin = [&](const ov::Output<ov::Node>& in, size_t in_dim, size_t out_dim, int32_t seed, const std::string& name) {
        auto w = make_moe_weight({out_dim, in_dim}, -1, ov::element::f32, ov::element::f32, true, seed);
        auto mm = std::make_shared<ov::op::v0::MatMul>(in, w, false, true);
        mm->set_friendly_name(name);
        return mm;
    };

    auto la_block_indices = named_param("la.block_indices", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto la_block_begins =
        named_param("la.block_indices_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto la_past_lens = named_param("la.past_lens", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto la_cache_interval = named_param("la.cache_interval", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});

    auto in_proj_qkv = make_lin(after_moe, pa_cfg.hidden, qkv_dim, 401, "la_in_proj_qkv");
    auto in_proj_a = make_lin(after_moe, pa_cfg.hidden, la_heads, 402, "la_in_proj_a");
    auto in_proj_b = make_lin(after_moe, pa_cfg.hidden, la_heads, 403, "la_in_proj_b");
    auto in_proj_z = make_lin(after_moe, pa_cfg.hidden, z_dim, 404, "la_in_proj_z");

    auto conv_state = named_param("conv_state_table.1",
                                  ov::element::dynamic,
                                  ov::PartialShape{ov::Dimension::dynamic(), static_cast<int64_t>(qkv_dim), 4});
    auto conv_w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{qkv_dim, 1, 4}, std::vector<float>(qkv_dim * 4, 0.05f));
    auto conv_b = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{qkv_dim}, std::vector<float>(qkv_dim, 0.0f));
    auto conv = std::make_shared<ov::op::internal::PagedCausalConv1D>(
        ov::OutputVector{in_proj_qkv, conv_state, conv_w, conv_b, subsequence_begins, la_block_indices, la_block_begins, la_past_lens, la_cache_interval});
    auto conv_act = std::make_shared<ov::op::v4::Swish>(conv);

    auto qkv_split = std::make_shared<ov::op::v1::VariadicSplit>(
        conv_act,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
        ov::op::v0::Constant::create(ov::element::i64,
                                     ov::Shape{3},
                                     std::vector<int64_t>{static_cast<int64_t>(la_heads * la_k_dim),
                                                          static_cast<int64_t>(la_heads * la_k_dim),
                                                          static_cast<int64_t>(la_heads * la_v_dim)}));
    auto reshape_la_3d = [&](const ov::Output<ov::Node>& t, size_t d) {
        return std::make_shared<ov::op::v1::Reshape>(
            t,
            ov::op::v0::Constant::create(ov::element::i64,
                                         ov::Shape{3},
                                         std::vector<int64_t>{-1, static_cast<int64_t>(la_heads), static_cast<int64_t>(d)}),
            false);
    };
    auto q_la = reshape_la_3d(qkv_split->output(0), la_k_dim);
    auto k_la = reshape_la_3d(qkv_split->output(1), la_k_dim);
    auto v_la = reshape_la_3d(qkv_split->output(2), la_v_dim);

    auto dt_bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{la_heads}, std::vector<float>(la_heads, 0.1f));
    auto a_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{la_heads}, std::vector<float>(la_heads, -0.5f));
    auto gate_la = std::make_shared<ov::op::v1::Multiply>(
        std::make_shared<ov::op::v4::SoftPlus>(std::make_shared<ov::op::v1::Add>(in_proj_a, dt_bias)),
        a_scale);
    auto beta_la = std::make_shared<ov::op::v0::Sigmoid>(in_proj_b);

    auto gdn_state = named_param("gated_delta_state_table.1",
                                 ov::element::dynamic,
                                 ov::PartialShape{ov::Dimension::dynamic(),
                                                  static_cast<int64_t>(la_heads),
                                                  static_cast<int64_t>(la_v_dim),
                                                  static_cast<int64_t>(la_k_dim)});
    auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
        ov::OutputVector{q_la, k_la, v_la, gdn_state, gate_la, beta_la, subsequence_begins, la_block_indices, la_block_begins, la_past_lens, la_cache_interval});
    auto gdn_flat = reshape_2d(gdn->output(0), z_dim);
    auto z_gated = std::make_shared<ov::op::v1::Multiply>(gdn_flat, std::make_shared<ov::op::v4::Swish>(in_proj_z));
    auto la_out = make_lin(z_gated, z_dim, pa_cfg.hidden, 405, "la_out_proj");
    auto out = std::make_shared<ov::op::v1::Add>(after_moe, la_out);

    return std::make_shared<ov::Model>(ov::OutputVector{out}, params, "HybridPALaMoESmoke");
}

// Single-GPU smoke test (OV_MP_TP_SHARD_ONLY=1) exercising the full MP Hybrid Cache lifecycle
// (KEY_VALUE + LINEAR_ATTENTION_STATE) on a synthetic PA + PagedCausalConv1D + PagedGatedDeltaNet + MoE model.
class ScopedShardOnlyEnv {
public:
    ScopedShardOnlyEnv() {
        if (const char* prev = std::getenv(kName)) {
            m_had_prev = true;
            m_prev = prev;
        }
#ifdef _WIN32
        _putenv_s(kName, "1");
#else
        setenv(kName, "1", 1);
#endif
    }
    ~ScopedShardOnlyEnv() {
#ifdef _WIN32
        _putenv_s(kName, m_had_prev ? m_prev.c_str() : "");
#else
        if (m_had_prev) {
            setenv(kName, m_prev.c_str(), 1);
        } else {
            unsetenv(kName);
        }
#endif
    }

private:
    static constexpr const char* kName = "OV_MP_TP_SHARD_ONLY";
    bool m_had_prev = false;
    std::string m_prev;
};

TEST(MPHybridCacheShardOnlyTest, HybridCacheLifecycleAndPrefillDecodeSmoke) {
    if (rank_devices().empty())
        GTEST_SKIP() << "need at least 1 " << rank_device_type() << " device";

    ScopedShardOnlyEnv shard_only_env;

    const std::string dev = rank_device(0);
    const std::string mp_dev = "MP:" + dev + "," + dev;

    BlockConfig pa_cfg;
    pa_cfg.hidden = 64;
    pa_cfg.num_heads = 4;
    pa_cfg.num_kv_heads = 2;
    pa_cfg.head_dim = 16;

    auto model = make_hybrid_pa_la_moe_model(pa_cfg);

    ov::Core core;
    auto compiled = core.compile_model(
        model,
        mp_dev,
        ov::AnyMap{
            tensor_parallel(),
            ov::device::properties(rank_device_type(),
                                   ov::hint::inference_precision(ov::element::f16),
                                   ov::hint::kv_cache_precision(ov::element::f16)),
        });

    ASSERT_TRUE(ov::util::contains(compiled.get_property(ov::supported_properties), ov::plugin_managed_cache.name()));
    auto cache = compiled.get_property(ov::plugin_managed_cache);
    ASSERT_TRUE(static_cast<bool>(cache));

    const auto groups = cache.get_groups();
    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[0].kind, ov::CacheKind::KEY_VALUE);
    EXPECT_GT(groups[0].block_size, 0u);
    EXPECT_GT(groups[0].block_size_in_bytes, 0u);
    EXPECT_EQ(groups[0].tensors.size(), 2u);

    EXPECT_EQ(groups[1].kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
    EXPECT_EQ(groups[1].block_size, 1u);
    EXPECT_GT(groups[1].block_size_in_bytes, 0u);
    EXPECT_EQ(groups[1].tensors.size(), 2u);

    EXPECT_GT(cache.get_available_memory(), 0u);

    auto request = compiled.create_infer_request();

    // set_tensor / get_tensor rejected on both KV and LA state ports.
    for (const auto& group : groups) {
        for (const auto& t : group.tensors) {
            ov::Tensor host(t.element_type, t.shape.get_min_shape());
            EXPECT_THROW(request.set_tensor(t.name, host), ov::Exception) << t.name;
            EXPECT_THROW(request.get_tensor(t.name), ov::Exception) << t.name;
        }
    }

    auto set_i32 = [&](const std::string& name, const std::vector<int32_t>& values) {
        ov::Tensor t(ov::element::i32, ov::Shape{values.size()});
        std::copy(values.begin(), values.end(), t.data<int32_t>());
        request.set_tensor(name, t);
    };
    auto set_scalar_i32 = [&](const std::string& name, int32_t value) {
        ov::Tensor t(ov::element::i32, ov::Shape{});
        *t.data<int32_t>() = value;
        request.set_tensor(name, t);
    };

    const size_t kv_block_size = groups[0].block_size;
    constexpr int32_t prefill_tokens = 8;
    const size_t kv_blocks = (static_cast<size_t>(prefill_tokens) + kv_block_size) / kv_block_size + 1;

    auto setup_prefill = [&]() {
        request.set_tensor("input", make_paged_block_input(pa_cfg, static_cast<size_t>(prefill_tokens), 1));
        set_i32("past_lens", {0});
        set_i32("subsequence_begins", {0, prefill_tokens});
        set_i32("block_indices", {0, 1});
        set_i32("block_indices_begins", {0, 2});
        set_scalar_i32("max_context_len", prefill_tokens);
        set_i32("la.block_indices", {0, 0});
        set_i32("la.block_indices_begins", {0, 2});
        set_i32("la.past_lens", {0});
        set_i32("la.cache_interval", {0});
    };

    auto setup_decode = [&]() {
        request.set_tensor("input", make_paged_block_input(pa_cfg, 1, 2));
        set_i32("past_lens", {prefill_tokens});
        set_i32("subsequence_begins", {0, 1});
        set_i32("block_indices", {0, 1});
        set_i32("block_indices_begins", {0, 2});
        set_scalar_i32("max_context_len", prefill_tokens + 1);
        set_i32("la.block_indices", {0, 0});
        set_i32("la.block_indices_begins", {0, 2});
        set_i32("la.past_lens", {prefill_tokens});
        set_i32("la.cache_interval", {0});
    };

    auto expect_finite_output = [&](size_t expected_tokens) {
        const auto out = request.get_output_tensor(0);
        ov::Tensor host(out.get_element_type(), out.get_shape());
        out.copy_to(host);
        ASSERT_EQ(host.get_shape(), (ov::Shape{expected_tokens, pa_cfg.hidden}));
        for (size_t i = 0; i < host.get_size(); ++i) {
            ASSERT_TRUE(std::isfinite(host.data<float>()[i])) << "non-finite output at " << i;
        }
    };

    // infer() must fail when 0/2 or 1/2 groups are allocated.
    setup_prefill();
    EXPECT_THROW(request.infer(), ov::Exception);

    cache.allocate(0, kv_blocks, true);
    EXPECT_THROW(request.infer(), ov::Exception);
    cache.deallocate(0);

    cache.allocate(1, 2, true);
    EXPECT_THROW(request.infer(), ov::Exception);

    // Allocate group 0 as well -> both groups allocated -> prefill + decode succeed cleanly!
    cache.allocate(0, kv_blocks, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(0), kv_blocks);
    EXPECT_EQ(cache.get_num_allocated_blocks(1), 2u);

    setup_prefill();
    EXPECT_NO_THROW(request.infer());
    expect_finite_output(static_cast<size_t>(prefill_tokens));

    // Exercise copy_blocks & zero_blocks on both groups before decode.
    EXPECT_NO_THROW(cache.copy_blocks(0, {{0, {1}}}));
    EXPECT_NO_THROW(cache.copy_blocks(1, {{0, {1}}}));
    EXPECT_NO_THROW(cache.zero_blocks(1, {1}));

    setup_decode();
    EXPECT_NO_THROW(request.infer());
    expect_finite_output(1);

    // deallocate() + re-allocate() lifecycle.
    cache.deallocate(0);
    cache.deallocate(1);
    EXPECT_EQ(cache.get_num_allocated_blocks(0), 0u);
    EXPECT_EQ(cache.get_num_allocated_blocks(1), 0u);
    setup_prefill();
    EXPECT_THROW(request.infer(), ov::Exception);

    cache.allocate(0, kv_blocks + 1, true);
    cache.allocate(1, 3, true);
    setup_prefill();
    EXPECT_NO_THROW(request.infer());
    expect_finite_output(static_cast<size_t>(prefill_tokens));
    setup_decode();
    EXPECT_NO_THROW(request.infer());
    expect_finite_output(1);
}


// Single-GPU (OV_MP_TP_SHARD_ONLY=1, shard_degree=4) smoke test on the 4-layer Qwen3.5 hybrid MoE model:
// 3 linear-attention layers + 1 Gated Output Attention layer (Q=32, KV=2) + 4 tiled 3-GEMM MoE + gated shared
// expert layers (u4 group_size=128, inter=1024 -> 256/rank) + lm_head with Gather before MatMul.
TEST(MPHybridCacheShardOnlyTest, Qwen35FourLayerHybridMoEShardOnlySmoke) {
    if (rank_devices().empty())
        GTEST_SKIP() << "need at least 1 " << rank_device_type() << " device";

    ScopedShardOnlyEnv shard_only_env;

    const std::string dev = rank_device(0);
    const std::string mp_dev = "MP:" + dev + "," + dev + "," + dev + "," + dev;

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

    auto model = make_qwen35_hybrid_block(cfg);

    ov::Core core;
    auto compiled = core.compile_model(
        model,
        mp_dev,
        ov::AnyMap{
            tensor_parallel(),
            ov::device::properties(rank_device_type(),
                                   ov::hint::inference_precision(ov::element::f16),
                                   ov::hint::kv_cache_precision(ov::element::f16)),
        });

    ASSERT_TRUE(ov::util::contains(compiled.get_property(ov::supported_properties), ov::plugin_managed_cache.name()));
    auto cache = compiled.get_property(ov::plugin_managed_cache);
    ASSERT_TRUE(static_cast<bool>(cache));

    const auto groups = cache.get_groups();
    ASSERT_EQ(groups.size(), 2u);
    size_t kv_group = groups.size();
    size_t la_group = groups.size();
    for (size_t i = 0; i < groups.size(); ++i) {
        if (groups[i].kind == ov::CacheKind::KEY_VALUE)
            kv_group = i;
        else if (groups[i].kind == ov::CacheKind::LINEAR_ATTENTION_STATE)
            la_group = i;
    }
    ASSERT_LT(kv_group, groups.size());
    ASSERT_LT(la_group, groups.size());
    EXPECT_EQ(groups[kv_group].tensors.size(), 2u);   // 1 full-attention layer (K + V)
    EXPECT_EQ(groups[la_group].tensors.size(), 6u);   // 3 linear-attention layers (3 conv + 3 gdn)
    EXPECT_EQ(groups[la_group].block_size, 1u);
    EXPECT_GT(groups[kv_group].block_size_in_bytes, 0u);
    EXPECT_GT(groups[la_group].block_size_in_bytes, 0u);
    EXPECT_GT(cache.get_available_memory(), 0u);

    const size_t kv_block_size = groups[kv_group].block_size;
    constexpr int32_t prefill_tokens = 8;
    const size_t kv_blocks = (static_cast<size_t>(prefill_tokens) + kv_block_size) / kv_block_size + 1;
    cache.allocate(kv_group, kv_blocks, true);
    cache.allocate(la_group, 2, true);

    auto request = compiled.create_infer_request();
    auto set_i32 = [&](const std::string& name, const std::vector<int32_t>& values) {
        ov::Tensor t(ov::element::i32, ov::Shape{values.size()});
        std::copy(values.begin(), values.end(), t.data<int32_t>());
        request.set_tensor(name, t);
    };
    auto set_i64 = [&](const std::string& name, const std::vector<int64_t>& values) {
        ov::Tensor t(ov::element::i64, ov::Shape{values.size()});
        std::copy(values.begin(), values.end(), t.data<int64_t>());
        request.set_tensor(name, t);
    };
    auto set_scalar_i32 = [&](const std::string& name, int32_t value) {
        ov::Tensor t(ov::element::i32, ov::Shape{});
        *t.data<int32_t>() = value;
        request.set_tensor(name, t);
    };

    auto check_logits = [&](size_t expected_sampled) {
        const auto out = request.get_output_tensor(0);
        ov::Tensor host(out.get_element_type(), out.get_shape());
        out.copy_to(host);
        ASSERT_EQ(host.get_shape(), (ov::Shape{expected_sampled, 1, cfg.vocab_size}));
        for (size_t i = 0; i < host.get_size(); ++i)
            ASSERT_TRUE(std::isfinite(host.data<float>()[i])) << "non-finite logit at " << i;
    };

    // Prefill (8 tokens, gather last token logits).
    request.set_tensor("input", make_block_input(ov::Shape{static_cast<size_t>(prefill_tokens), 1, cfg.hidden}, 11));
    set_i32("past_lens", {0});
    set_i32("subsequence_begins", {0, prefill_tokens});
    set_i32("block_indices", {0, 1});
    set_i32("block_indices_begins", {0, 2});
    set_scalar_i32("max_context_len", prefill_tokens);
    set_i32("la.block_indices", {0, 0});
    set_i32("la.block_indices_begins", {0, 2});
    set_i32("la.past_lens", {0});
    set_i32("la.cache_interval", {0});
    set_i64("sampled_tokens_indices", {prefill_tokens - 1});
    EXPECT_NO_THROW(request.infer());
    check_logits(1);

    // Decode (1 token, gather token 0 logits).
    request.set_tensor("input", make_block_input(ov::Shape{1, 1, cfg.hidden}, 12));
    set_i32("past_lens", {prefill_tokens});
    set_i32("subsequence_begins", {0, 1});
    set_i32("block_indices", {0, 1});
    set_i32("block_indices_begins", {0, 2});
    set_scalar_i32("max_context_len", prefill_tokens + 1);
    set_i32("la.block_indices", {0, 0});
    set_i32("la.block_indices_begins", {0, 2});
    set_i32("la.past_lens", {prefill_tokens});
    set_i32("la.cache_interval", {0});
    set_i64("sampled_tokens_indices", {0});
    EXPECT_NO_THROW(request.infer());
    check_logits(1);
}

#endif  // ENABLE_MP_DEBUG_CAPS

}  // namespace
}  // namespace ov::mp::tp::tests
