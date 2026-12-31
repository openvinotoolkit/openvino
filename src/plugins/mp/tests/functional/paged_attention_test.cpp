// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// PagedAttention on TP: the cache the plugin owns, and the numbers it
// produces.
//
// Under tensor parallelism the KV cache is split by head across the rank
// devices, so the pipeline cannot allocate it through one remote context. The
// plugin manages it instead (ov::AttentionCache), and these cases pin
// down both halves of that contract: what the facade reports and does, and
// that a model running on the resulting cache computes what a single rank
// device computes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/runtime/attention_cache.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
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

// Both sides cache the same f16 values and compute in f32: they differ by the order of the AllReduce summation only.
constexpr double tolerance = 1e-5;

class TPPagedAttentionTest : public ::testing::Test {
protected:
    /// The cache precision is pinned to f16 rather than left to the rank device,
    /// which may compress it to int8. Quantization is a step function, so the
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

    static ov::AttentionCache cache_of(const ov::CompiledModel& compiled) {
        return ov::AttentionCache::from_compiled_model(compiled);
    }

    static size_t block_size_of(const ov::AttentionCache& cache) {
        return cache.get_groups().at(kv_group).block_size;
    }

    /// The KV cache a single device reports for its compiled model: what the TP model has to look like too.
    static ov::AttentionCache::GroupInfo device_cache(const ov::CompiledModel& compiled) {
        const auto groups = compiled.get_property(ov::mp::internal::cache_groups.name())
                                .as<std::vector<ov::AttentionCache::GroupInfo>>();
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

    TestCore core;
};

/// A paged-attention block the ranks split one way or another.
struct PagedAttentionCase {
    std::string name;
    BlockConfig config;
};

std::vector<PagedAttentionCase> paged_attention_cases() {
    // One KV head: both ranks keep it and half of its query heads each. Fused projections: one weight per fused
    // projection, cut per part.
    BlockConfig one_kv_head;
    one_kv_head.num_kv_heads = 1;
    BlockConfig fused;
    fused.qkv = Fused::VARIADIC_SPLIT;
    fused.gate_up = Fused::SPLIT;
    return {{"split_kv_heads", BlockConfig{}}, {"one_kv_head", one_kv_head}, {"fused", fused}};
}

class TPPagedAttentionBlockTest : public TPPagedAttentionTest,
                                  public ::testing::WithParamInterface<PagedAttentionCase> {
public:
    static std::string name(const ::testing::TestParamInfo<PagedAttentionCase>& info) {
        return info.param.name;
    }
};

// ---------------------------------------------------------------------------
// The controller contract
// ---------------------------------------------------------------------------

TEST_F(TPPagedAttentionTest, OffersTheCacheOnlyForPagedAttentionModels) {
    const auto model = make_paged_attention_block(BlockConfig{});
    auto paged = core.compile_model(model, mp_device(world_size), tp_config());
    EXPECT_TRUE(static_cast<bool>(cache_of(paged)));

    // A stateful model keeps its cache in variables, which the pipeline never
    // allocates; advertising a managed cache there would send it down the wrong
    // path.
    BlockConfig stateful;
    stateful.stateful = true;
    auto sdpa = core.compile_model(make_transformer_block(stateful), mp_device(world_size), tp_config());
    EXPECT_FALSE(static_cast<bool>(cache_of(sdpa)));
    OV_EXPECT_THROW(std::ignore = sdpa.get_property(ov::internal::attention_cache.name()),
                    ov::Exception,
                    ::testing::HasSubstr("has no paged-attention cache to hand over"));

    // A device that manages no cache reports no internal properties at all.
    EXPECT_FALSE(static_cast<bool>(cache_of(compile_reference(model))));
}

TEST_P(TPPagedAttentionBlockTest, ReportsTheModelLevelGroup) {
    // Everything the facade reports is about the model as if it were not
    // split: the shapes and the block size are those a single device reports, so
    // the scheduler budgets the whole block and not one rank's share. One KV
    // head is kept by both ranks and still counted once.
    const auto& config = GetParam().config;
    auto reference = compile_reference(make_paged_attention_block(config));
    auto parallel = core.compile_model(make_paged_attention_block(config), mp_device(world_size), tp_config());

    const auto groups = cache_of(parallel).get_groups();
    ASSERT_EQ(groups.size(), 1u);
    const auto& group = groups[kv_group];
    const auto expected = device_cache(reference);
    EXPECT_EQ(group.kind, ov::AttentionCache::GroupInfo::Kind::KEY_VALUE);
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
    ov::AttentionCache cache;
    {
        TestCore local;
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
                             tolerance,
                             tolerance);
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

    ov::test::utils::compare(to_host(reference.get_output_tensor(0)),
                             to_host(parallel.get_output_tensor(0)),
                             tolerance,
                             tolerance);
}

TEST_P(TPPagedAttentionBlockTest, MatchesSingleDeviceAcrossTwoSteps) {
    const auto& config = GetParam().config;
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
                             tolerance,
                             tolerance);
}

INSTANTIATE_TEST_SUITE_P(TP,
                         TPPagedAttentionBlockTest,
                         ::testing::ValuesIn(paged_attention_cases()),
                         TPPagedAttentionBlockTest::name);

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

    std::vector<std::pair<size_t, size_t>> copies;
    for (size_t block = 0; block < blocks; ++block)
        copies.emplace_back(block, blocks + 1 + block);
    cache.copy_blocks(kv_group, copies);

    ov::test::utils::compare(decode(reference, config, block_range(0, blocks)),
                             decode(parallel, config, block_range(blocks + 1, blocks)),
                             tolerance,
                             tolerance);

    EXPECT_THROW(cache.copy_blocks(kv_group, {{2 * blocks + 1, 0}}), ov::Exception);
    EXPECT_THROW(cache.copy_blocks(kv_group, {{0, 2 * blocks + 1}}), ov::Exception);
}

// Blocks zeroed apart from each other, named out of order and twice, read like a zero-initialized cache, and the
// blocks between them keep what they held.
TEST_F(TPPagedAttentionTest, ZeroedBlocksMatchAZeroInitializedCache) {
    BlockConfig config;
    auto compiled = core.compile_model(make_paged_attention_block(config), mp_device(world_size), tp_config());
    auto request = compiled.create_infer_request();
    auto cache = cache_of(compiled);
    const size_t block_size = block_size_of(cache);
    const size_t blocks = (prompt_tokens + block_size) / block_size;
    const auto used = block_range(0, blocks);

    // A decode over a zero-initialized cache, as if the prefill had written zeros.
    cache.allocate(kv_group, 3 * blocks, true);
    const auto over_zeros = decode(request, config, used);

    prefill(request, config, block_size);
    const auto over_prefill = decode(request, config, used);
    // The cache matters, or the comparisons below prove nothing.
    EXPECT_GT(max_abs_diff(over_zeros, over_prefill), 1e-2f);

    // Two interleaved copies of the prefill: one is zeroed, a block at a time, and the other is kept.
    std::vector<int32_t> zeroed, kept;
    std::vector<std::pair<size_t, size_t>> copies;
    for (size_t block = 0; block < blocks; ++block) {
        zeroed.push_back(static_cast<int32_t>(blocks + 2 * block));
        kept.push_back(static_cast<int32_t>(blocks + 2 * block + 1));
        copies.emplace_back(block, zeroed.back());
        copies.emplace_back(block, kept.back());
    }
    cache.copy_blocks(kv_group, copies);
    std::vector<size_t> to_zero(zeroed.rbegin(), zeroed.rend());
    to_zero.push_back(to_zero.front());
    cache.zero_blocks(kv_group, to_zero);
    EXPECT_EQ(max_abs_diff(over_zeros, decode(request, config, zeroed)), 0.0f);
    EXPECT_EQ(max_abs_diff(over_prefill, decode(request, config, kept)), 0.0f);

    EXPECT_THROW(cache.zero_blocks(kv_group, {3 * blocks}), ov::Exception);
}

}  // namespace
}  // namespace ov::mp::tp::tests
