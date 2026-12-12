#include <gtest/gtest.h>

#include "impls/ocl_v2/sdpa/paged_attention_opt.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "test_utils.h"

namespace {
using namespace cldnn;

TEST(PagedAttentionP0, Xe2QkMultiplicationOnlyStartsAtXe2) {
    using ov::intel_gpu::ocl::use_xe2_qk_multiplication;

    EXPECT_FALSE(use_xe2_qk_multiplication(gpu_arch::xe_hpg));
    EXPECT_FALSE(use_xe2_qk_multiplication(gpu_arch::xe_hpc));
    EXPECT_TRUE(use_xe2_qk_multiplication(gpu_arch::xe2));
    EXPECT_TRUE(use_xe2_qk_multiplication(gpu_arch::xe3));
    EXPECT_TRUE(use_xe2_qk_multiplication(gpu_arch::xe3p));
}

TEST(PagedAttentionP0, HeadsPerWiNeverExceedsKvGroup) {
    using ov::intel_gpu::ocl::get_pa_heads_per_wi;

    EXPECT_EQ(get_pa_heads_per_wi(1), 1u);
    EXPECT_EQ(get_pa_heads_per_wi(2), 2u);
    EXPECT_EQ(get_pa_heads_per_wi(3), 3u);
    EXPECT_EQ(get_pa_heads_per_wi(4), 4u);
    EXPECT_EQ(get_pa_heads_per_wi(5), 3u);
    EXPECT_EQ(get_pa_heads_per_wi(6), 3u);
    EXPECT_EQ(get_pa_heads_per_wi(7), 4u);
    EXPECT_EQ(get_pa_heads_per_wi(8), 4u);
}

TEST(PagedAttentionP0, FinalizationLwsUsesWidestLegalHeadSlice) {
    using ov::intel_gpu::ocl::get_pa_finalization_lws;

    EXPECT_EQ(get_pa_finalization_lws(256, 1024), 64u);
    EXPECT_EQ(get_pa_finalization_lws(128, 1024), 64u);
    EXPECT_EQ(get_pa_finalization_lws(96, 1024), 32u);
    EXPECT_EQ(get_pa_finalization_lws(64, 1024), 64u);
    EXPECT_EQ(get_pa_finalization_lws(128, 32), 32u);
    EXPECT_EQ(get_pa_finalization_lws(48, 16), 16u);
}

TEST(PagedAttentionP0, ScalarLayoutMetadataPreservesOffsetsAndFeatureStride) {
    using ov::intel_gpu::ocl::get_pa_kv_input_meta;
    using ov::intel_gpu::ocl::get_pa_query_input_meta;

    const layout query_layout{{3, 64}, data_types::f16, format::bfyx, padding{{1, 2}, {5, 7}}};
    const layout key_layout{{3, 16}, data_types::f16, format::bfyx, padding{{0, 1}, {0, 3}}};
    const layout value_layout{{3, 24}, data_types::f16, format::bfyx, padding{{0, 2}, {0, 5}}};

    const auto query_meta = get_pa_query_input_meta(query_layout, 8, 128);
    EXPECT_EQ(query_meta[0], query_layout.get_linear_offset());
    EXPECT_EQ(query_meta[1], 8u * 128u + 2u + 7u);

    const auto kv_meta = get_pa_kv_input_meta(key_layout, value_layout, 2, 128, 96);
    EXPECT_EQ(kv_meta[0], key_layout.get_linear_offset());
    EXPECT_EQ(kv_meta[1], 2u * 128u + 1u + 3u);
    EXPECT_EQ(kv_meta[2], value_layout.get_linear_offset());
    EXPECT_EQ(kv_meta[3], 2u * 96u + 2u + 5u);
}

TEST(PagedAttentionP0, SingleSequencePastLengthOnlyReadsUsmHost) {
    using ov::intel_gpu::ocl::get_single_sequence_past_len;
    using ov::intel_gpu::ocl::PagedAttentionStage;

    auto& engine = tests::get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "USM host allocation is unavailable";
    }

    const layout one_i32{{1}, data_types::i32, format::bfyx};
    const layout two_i32{{2}, data_types::i32, format::bfyx};
    auto past_lens = engine.allocate_memory(one_i32, allocation_type::usm_host);
    auto subsequence_begins = engine.allocate_memory(two_i32, allocation_type::usm_host);
    auto multiple_past_lens = engine.allocate_memory(two_i32, allocation_type::usm_host);
    {
        mem_lock<int32_t, mem_lock_type::write> lock(past_lens, tests::get_test_stream());
        lock[0] = 37;
    }
    {
        mem_lock<int32_t, mem_lock_type::write> lock(subsequence_begins, tests::get_test_stream());
        lock[0] = 0;
        lock[1] = 1;
    }
    {
        mem_lock<int32_t, mem_lock_type::write> lock(multiple_past_lens, tests::get_test_stream());
        lock[0] = 37;
        lock[1] = 11;
    }

    EXPECT_EQ(get_single_sequence_past_len(past_lens, nullptr, PagedAttentionStage::GENERATE), 37);
    EXPECT_EQ(get_single_sequence_past_len(past_lens, subsequence_begins, PagedAttentionStage::PREFILL), 37);
    EXPECT_EQ(get_single_sequence_past_len(multiple_past_lens, subsequence_begins, PagedAttentionStage::PREFILL), -1);

    {
        mem_lock<int32_t, mem_lock_type::write> lock(subsequence_begins, tests::get_test_stream());
        lock[0] = 1;
    }
    EXPECT_EQ(get_single_sequence_past_len(past_lens, subsequence_begins, PagedAttentionStage::PREFILL), -1);

    if (engine.supports_allocation(allocation_type::usm_device)) {
        auto device_past_lens = engine.allocate_memory(one_i32, allocation_type::usm_device);
        EXPECT_EQ(get_single_sequence_past_len(device_past_lens, nullptr, PagedAttentionStage::GENERATE), -1);
    }
}
}  // namespace
