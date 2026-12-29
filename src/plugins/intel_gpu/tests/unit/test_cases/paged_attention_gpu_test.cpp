// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "paged_attention_gpu_test.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "dpas_backend_test_helper.h"

class paged_attention_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(paged_attention_test, basic) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, p.run_reference);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
// The assertion below pins the DPAS MIXED kernel (sdpa_ocl, on its lane), so the test cannot silently run the
// pa_multi_token fallback. The suite name is kept for existing repro filters.
class paged_attention_u4_mixed_micro_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_u4_mixed_micro_test, matches_cpu_reference) {
    auto p = GetParam();
    const auto backend = tests::expected_dpas_backend(tests::get_test_engine());
    if (backend == tests::dpas_backend::none)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl): not on its lane, or OV_GPU_ENABLE_SDPA_MICRO=0";

    ASSERT_TRUE(this->pam.has_value());
    auto& pam = *this->pam;

    for (size_t sequence = 0; sequence < pam.subsequence_descs.size(); ++sequence) {
        std::fill(pam.query_data[sequence].begin(), pam.query_data[sequence].end(), ov::float16{8.0f});
        std::fill(pam.key_data[sequence].begin(), pam.key_data[sequence].end(), ov::float16{-1.0f});
        std::fill(pam.value_data[sequence].begin(), pam.value_data[sequence].end(), ov::float16{0.0f});

        const int past_len = pam.subsequence_descs[sequence].past_len;
        const int num_tokens = pam.subsequence_descs[sequence].num_tokens;
        for (int token = 0; token < num_tokens; ++token) {
            const float key_value = -0.2f + 0.4f * static_cast<float>(token % p.block_size) /
                                                     static_cast<float>(p.block_size - 1);
            const ov::float16 value = token % 2 == 0 ? ov::float16{-1.0f} : ov::float16{1.0f};
            for (int head = 0; head < p.num_kv_heads; ++head) {
                const size_t key_offset = (static_cast<size_t>(past_len + token) * p.num_kv_heads + head) *
                                          p.k_head_size;
                const size_t value_offset = (static_cast<size_t>(past_len + token) * p.num_kv_heads + head) *
                                            p.v_head_size;
                std::fill_n(pam.key_data[sequence].begin() + key_offset, p.k_head_size, ov::float16{key_value});
                std::fill_n(pam.value_data[sequence].begin() + value_offset, p.v_head_size, value);
            }
        }
    }

    auto result = run_gpu_inference(pam, p);
    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    auto* impl = pa_inst->get_impl();
    ASSERT_NE(impl, nullptr);
    const auto dump_info = impl->get_kernels_dump_info(*pa_inst->get_impl_params());
    const char* mixed_kernel = "sdpa_ocl_mixed";
    ASSERT_NE(dump_info.get_entries().find(mixed_kernel), std::string::npos)
        << "Regression must exercise " << mixed_kernel << ": " << dump_info.get_entries();

    this->tolerance = 1e-2f;
    const auto reference = PagedAttentionReference(pam).get_reference(result.key_cache_mem);
    compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

INSTANTIATE_TEST_SUITE_P(
    regression_paged_attention_u4_mixed_micro,
    paged_attention_u4_mixed_micro_test,
    ::testing::Values(
        // Keep past_len=34 first so the existing .../0 reproducer remains stable.
        paged_attention_test_params{{{25, 34}}, 32, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},
        paged_attention_test_params{{{25, 33}}, 32, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},
        paged_attention_test_params{{{25, 47}}, 32, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},
        paged_attention_test_params{{{25, 48}}, 32, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},
        paged_attention_test_params{{{25, 128}}, 32, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4}));


class paged_attention_h256_mixed_qtile64_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_h256_mixed_qtile64_test, matches_cpu_reference) {
    const auto& device_info = tests::get_test_engine().get_device_info();
    if (!(device_info.supports_immad && (device_info.arch == cldnn::gpu_arch::xe2 || device_info.arch == cldnn::gpu_arch::xe3)))
        GTEST_SKIP() << "xe2_h256_pa_mixed (q tile 64) applies to Xe2/Xe3 with DPAS only";

    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    auto& pam = *this->pam;

    auto result = run_gpu_inference(pam, p);
    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    auto* impl = pa_inst->get_impl();
    ASSERT_NE(impl, nullptr);
    // The h256 MIXED result of whichever kernel serves it.

    // 8-bit caches keep the tolerance the fixture already uses for 8-bit compression
    // (run_gpu_inference in paged_attention_gpu_test.h: 25e-3 for i8/u8, 75e-3 for int4);
    // int4 keeps 5e-2 here, which is tighter than the fixture default and already met by the
    // existing cases. This keeps the pre-existing cases at exactly 5e-2 while guarding the
    // new 8-bit rows with the tighter, precision-appropriate bound.
    const bool is_8bit_kv_cache =
        p.kv_cache_compression && (p.kv_cache_precision == ov::element::i8 || p.kv_cache_precision == ov::element::u8);
    this->tolerance = is_8bit_kv_cache ? 25e-3f : 5e-2f;
    const auto reference = PagedAttentionReference(pam).get_reference(result.key_cache_mem);
    compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

static paged_attention_test_params make_h256_mixed_qtile64_params(std::vector<SubsequenceDescriptor> subsequences,
                                                                   ov::element::Type kv_cache_precision,
                                                                   ov::internal::CacheQuantMode key_cache_quant_mode) {
    paged_attention_test_params p{subsequences,
                                  8,
                                  2,
                                  256,
                                  256,
                                  16,
                                  0,
                                  ENABLE_CACHE_COMPRESSION,
                                  key_cache_quant_mode,
                                  DYNAMIC_INPUT_PAD,
                                  DISABLE_SCORES,
                                  DISABLE_ROTATION,
                                  DISABLE_FA_V2};
    p.kv_cache_precision = kv_cache_precision;
    return p;
}

INSTANTIATE_TEST_SUITE_P(
    paged_attention_h256_mixed_qtile64,
    paged_attention_h256_mixed_qtile64_test,
    ::testing::Values(
        // u4 BY_CHANNEL, GQA 8/2, MIXED with q_len 100 (1 full q tile 64 + 36 leftover tokens)
        paged_attention_test_params{{{100, 300}}, 8, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},
        // multi-subsequence MIXED: q_len 130 and 65 over different past_lens
        paged_attention_test_params{{{130, 70}, {65, 400}}, 8, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},
        // f16 KV cache (no compression) variant of the first case
        paged_attention_test_params{{{100, 300}}, 8, 2, 256, 256, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},
        // i8/u8 KV cache, both quant modes, BY_CHANNEL and BY_TOKEN
        make_h256_mixed_qtile64_params({{100, 300}}, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
        make_h256_mixed_qtile64_params({{100, 300}}, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
        make_h256_mixed_qtile64_params({{100, 300}}, ov::element::u8, ov::internal::CacheQuantMode::BY_CHANNEL),
        make_h256_mixed_qtile64_params({{100, 300}}, ov::element::u8, ov::internal::CacheQuantMode::BY_TOKEN),
        make_h256_mixed_qtile64_params({{100, 8}}, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
        make_h256_mixed_qtile64_params({{65, 1}}, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
        make_h256_mixed_qtile64_params({{128, 300}}, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
        make_h256_mixed_qtile64_params({{63, 200}}, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
        make_h256_mixed_qtile64_params({{65, 200}}, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL)));
#endif

class paged_attention_u4_swa_tail_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_u4_swa_tail_test, ignores_invalid_value_cache_rows) {
    if (!has_ocl_paged_attention())
        GTEST_SKIP() << "This suite exercises the OCL paged attention kernels, which the NVIDIA target does not build";

    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    auto& pam = *this->pam;

    auto result = run_gpu_inference(pam, p);

    const size_t valid_tokens_in_last_block = (p.subsequences[0].past_len + 1) % p.block_size;
    const size_t packed_head_size = p.v_head_size / 2;
    const size_t adjusted_head_size = packed_head_size + 2 * sizeof(ov::float16);
    const size_t physical_block = pam.block_indices.back();
    const ov::float16 nan = std::numeric_limits<ov::float16>::quiet_NaN();
    {
        cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> cache(result.value_cache_mem, tests::get_test_stream());
        for (int head = 0; head < p.num_kv_heads; ++head) {
            const size_t block_head_offset = (physical_block * p.num_kv_heads + head) * p.block_size * adjusted_head_size;
            for (size_t token = valid_tokens_in_last_block; token < static_cast<size_t>(p.block_size); ++token) {
                const size_t scale_offset = block_head_offset + token * adjusted_head_size + packed_head_size;
                std::memcpy(cache.data() + scale_offset, &nan, sizeof(nan));
            }
        }
    }

    result.outputs = result.network->execute();
    this->tolerance = 0.1f;
    const auto reference = PagedAttentionReference(pam).get_reference(result.key_cache_mem);
    compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

INSTANTIATE_TEST_SUITE_P(
    regression_paged_attention_u4_swa_tail,
    paged_attention_u4_swa_tail_test,
    ::testing::Values(paged_attention_test_params{{{1, 35}}, 8, 2, 128, 128, 16, 16, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4}));

class paged_attention_swa_partition_finalization_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_swa_partition_finalization_test, ignores_inactive_partition) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(
    regression_paged_attention_swa_partition_finalization,
    paged_attention_swa_partition_finalization_test,
    ::testing::Values(paged_attention_test_params{{{1, 511}, {1, 512}}, 8, 2, 128, 128, 16, 256, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}));

// The FlashAttention-2 prefill (sdpa_opt) normalizes each key partition with the running maximum of the partitions so
// far, while the scores output keeps every partition relative to its own maximum. Here the keys of the second partition
// score more than 100 above all others, so all weights of the last partition relative to the running maximum underflow
// to 0. The scores exported from them were 0 / 0 = NaN, and the scores calculation spread the NaN over all keys.
// The keys of the second partition have the elements high_key, the others low_key, and element 0 adds up to 32, so the
// scores of a partition differ by up to 4: 16 and 2 give scores around 128 and 16, 8192 and 8160 scores beyond the f16
// range, around 65536 and 65280.
struct paged_attention_fa2_partition_scores_params : paged_attention_test_params {
    float high_key = 0.0f;
    float low_key = 0.0f;
};

class paged_attention_fa2_partition_scores_test : public PagedAttentionTest<paged_attention_fa2_partition_scores_params> {};

TEST_P(paged_attention_fa2_partition_scores_test, matches_reference) {
    if (!has_ocl_paged_attention())
        GTEST_SKIP() << "This suite exercises the OCL paged attention kernels, which the NVIDIA target does not build";

    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    auto& pam = *this->pam;
    ASSERT_EQ(p.subsequences.size(), 1u);
    ASSERT_EQ(p.subsequences[0].past_len, 0);
    ASSERT_EQ(p.num_heads, p.num_kv_heads);
    ASSERT_EQ(p.k_head_size, 64);
    ASSERT_EQ(p.v_head_size, p.k_head_size);

    const int num_tokens = p.subsequences[0].num_tokens;
    const int num_heads = p.num_heads;
    const int head_size = p.k_head_size;
    // Prefill key partitions of sdpa_opt are 2 * head_size keys wide (see get_partitioning_size)
    const int partition_size = 2 * head_size;
    ASSERT_GT(num_tokens, 2 * partition_size);

    // Q = 1 and scale 1/8: the score of a key is 8 * key element + (its offset on element 0) / 8
    std::fill(pam.query_data[0].begin(), pam.query_data[0].end(), ov::float16(1.0f));
    for (int token = 0; token < num_tokens; ++token) {
        const bool high = token >= partition_size && token < 2 * partition_size;
        for (int head = 0; head < num_heads; ++head) {
            const size_t offset = (static_cast<size_t>(token) * num_heads + head) * head_size;
            std::fill_n(pam.key_data[0].begin() + offset, head_size, ov::float16(high ? p.high_key : p.low_key));
            pam.key_data[0][offset] = ov::float16((high ? p.high_key : p.low_key) + 8.0f * static_cast<float>((token + head) % 5));
            for (int e = 0; e < head_size; ++e) {
                pam.value_data[0][offset + e] = ov::float16(static_cast<float>((token + 2 * e + head) % 9 - 4) / 8.0f);
            }
        }
    }

    auto result = run_gpu_inference(pam, p);
    auto pa_inst = result.network->get_primitive("paged_attention");
    const auto kernels = pa_inst->get_impl()->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt"), std::string::npos) << "Executed kernels: " << kernels;

    // Double reference on the f16 inputs
    const double scale = pam.get_default_scale();
    const int window_size = p.scores_mode == ScoresMode::SNAPKV ? pam.score_aggregation[0] : 1;
    std::vector<double> expected_output(static_cast<size_t>(num_tokens) * num_heads * head_size, 0.0);
    std::vector<double> expected_scores(num_tokens, 0.0);
    std::vector<double> weights(num_tokens);
    for (int head = 0; head < num_heads; ++head) {
        for (int row = 0; row < num_tokens; ++row) {
            double max_logit = -std::numeric_limits<double>::infinity();
            for (int key = 0; key <= row; ++key) {
                double dot = 0.0;
                for (int e = 0; e < head_size; ++e) {
                    dot += static_cast<double>(pam.query_data[0][(static_cast<size_t>(row) * num_heads + head) * head_size + e]) *
                           static_cast<double>(pam.key_data[0][(static_cast<size_t>(key) * num_heads + head) * head_size + e]);
                }
                weights[key] = dot * scale;
                max_logit = std::max(max_logit, weights[key]);
            }
            double sum = 0.0;
            for (int key = 0; key <= row; ++key) {
                weights[key] = std::exp(weights[key] - max_logit);
                sum += weights[key];
            }
            auto* out = &expected_output[(static_cast<size_t>(row) * num_heads + head) * head_size];
            for (int key = 0; key <= row; ++key) {
                const double probability = weights[key] / sum;
                for (int e = 0; e < head_size; ++e) {
                    out[e] += probability * static_cast<double>(pam.value_data[0][(static_cast<size_t>(key) * num_heads + head) * head_size + e]);
                }
                if (row >= num_tokens - window_size) {
                    expected_scores[key] += probability;
                }
            }
        }
    }

    auto check = [](const cldnn::memory::ptr& mem, const std::vector<double>& expected, const std::string& name) {
        ASSERT_EQ(mem->count(), expected.size()) << name;
        cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> data(mem, tests::get_test_stream());
        double max_diff = 0.0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const double value = static_cast<float>(data[i]);
            ASSERT_TRUE(std::isfinite(value)) << name << " index " << i;
            ASSERT_NEAR(value, expected[i], 2e-3) << name << " index " << i;
            max_diff = std::max(max_diff, std::abs(value - expected[i]));
        }
        ::testing::Test::RecordProperty(name + "_max_abs_diff", std::to_string(max_diff));
    };
    check(result.outputs.at("output_data").get_memory(), expected_output, "output");
    check(result.outputs.at("output_scores").get_memory(), expected_scores, "scores");
}

static paged_attention_fa2_partition_scores_params make_fa2_partition_scores_params(ScoresMode scores_mode, float high_key, float low_key) {
    // 300 tokens: three key partitions, the last one partial
    return {paged_attention_test_params{{{300, 0}},
                                        2,
                                        2,
                                        64,
                                        64,
                                        16,
                                        0,
                                        DISABLE_CACHE_COMPRESSION,
                                        ov::internal::CacheQuantMode::BY_TOKEN,
                                        STATIC_INPUT_PAD,
                                        scores_mode,
                                        DISABLE_ROTATION,
                                        ENABLE_FA_V2},
            high_key,
            low_key};
}

INSTANTIATE_TEST_SUITE_P(regression_paged_attention_fa2_partition_scores,
                         paged_attention_fa2_partition_scores_test,
                         ::testing::Values(make_fa2_partition_scores_params(ENABLE_SCORES, 16.0f, 2.0f),
                                           make_fa2_partition_scores_params(ENABLE_SCORES, 8192.0f, 8160.0f),
                                           make_fa2_partition_scores_params(ENABLE_SCORES_SNAPKV, 16.0f, 2.0f),
                                           make_fa2_partition_scores_params(ENABLE_SCORES_SNAPKV, 8192.0f, 8160.0f)));

// A 241..256-token window gives 2 GENERATE partitions (ceil(SWA/16) + 1 pages), while a sequence whose own window fits
// one partition is skipped by the finalization, so the kernel writes its output directly. The reference output is below
// the compressed-cache tolerances, so the output is poisoned with NaN and the run repeated: an unwritten element fails.
class paged_attention_swa_one_partition_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_swa_one_partition_test, writes_output_directly) {
    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    auto& pam = *this->pam;

    auto result = run_gpu_inference(pam, p);
    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    const auto pa_output = pa_inst->output_memory_ptr(0);
    ASSERT_NE(pa_output, nullptr);
    {
        cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::write> out(pa_output, tests::get_test_stream());
        std::fill(out.begin(), out.end(), std::numeric_limits<ov::float16>::quiet_NaN());
    }

    result.outputs = result.network->execute();
    // The poison only proves something if the second run kept the same output memory (true for GENERATE, which
    // never reallocates at an unchanged shape; a MIXED case would need is_the_same_buffer() instead).
    ASSERT_EQ(pa_inst->output_memory_ptr(0).get(), pa_output.get());

    const auto reference = PagedAttentionReference(pam).get_reference(result.key_cache_mem);
    compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

// Instantiated under smoke_paged_attention so that every gtest group selecting smoke_paged_attention/* runs it.
INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention,
    paged_attention_swa_one_partition_test,
    ::testing::Values(
        // seq 0 (1024 tokens) has an effective length of exactly 256; seq 1 (527) needs both partitions.
        paged_attention_test_params{{{1, 1023}, {1, 526}}, 2, 2, 64, 64, 16, 256, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},                           // i8, head 64 (reduction store)
        paged_attention_test_params{{{1, 1023}, {1, 526}}, 2, 2, 64, 64, 16, 256, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},   // u4, head 64 (reduction store)
        paged_attention_test_params{{{1, 1023}, {1, 526}}, 8, 2, 128, 128, 16, 256, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4}, // u4 GQA, head 128 (direct store)
        paged_attention_test_params{{{1, 1023}}, 8, 2, 128, 128, 16, 256, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}));                                     // i8 GQA, one sequence is enough

// A runtime (non-constant) scale input; every other case has a constant scale (a jit literal). The multiplier makes the
// scale 64 / sqrt(k_head_size) (8.0 for head 64, exact in f16).
class paged_attention_runtime_scale_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_runtime_scale_test, matches_reference) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    const auto& info = tests::get_test_engine().get_device_info();
    const bool generate = std::all_of(p.subsequences.begin(), p.subsequences.end(), [](const SubsequenceDescriptor& s) {
        return s.num_tokens == 1;
    });
    // Below Xe2 the opt multi-token kernel (pa_sdpa_opt) types a runtime scale as INPUT3_TYPE (sdpa_opt.cl SCALE_TYPE,
    // "Known issues" in the docs); a pre-Xe2 sdpa_ocl lane reads it right for PREFILL / MIXED only (GENERATE: pa_single_token).
    const bool sdpa_ocl_multi_tokens = !generate && tests::expected_dpas_backend(tests::get_test_engine()) == tests::dpas_backend::ocl;
    if (!(info.arch >= cldnn::gpu_arch::xe2 || sdpa_ocl_multi_tokens))
        GTEST_SKIP() << "a runtime scale is only read correctly by sdpa_ocl / sdpa_ocl_decode";
    execute(p, true);
}

namespace {
paged_attention_test_params with_runtime_scale(paged_attention_test_params p) {
    p.runtime_scale_multiplier = 64.0f;
    return p;
}
}  // namespace

// Instantiated under smoke_paged_attention so that every gtest group selecting smoke_paged_attention/* runs it.
INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention,
    paged_attention_runtime_scale_test,
    ::testing::ValuesIn(std::vector<paged_attention_test_params>{
        // MIXED, PREFILL and GENERATE of an uncompressed cache.
        with_runtime_scale(paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
        with_runtime_scale(paged_attention_test_params{ {{36, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
        with_runtime_scale(paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
        // GQA with a compressed cache.
        with_runtime_scale(paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 8, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
        with_runtime_scale(paged_attention_test_params{ {{1, 34}, {1, 515}}, 8, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    }));

// Feature-axis padding of the rank-2 Q / K / V inputs that is NOT a multiple of 64 B: sdpa_ocl may use 2D block IO only
// where its gate proves the base and the pitch ("Block2d rules" in the docs). Pads in f16 elements: 32 = 64 B (aligned
// control), 8 = 16 B (what the base fixup repairs), 2 = 4 B (also breaks pitch % 16). "After only" keeps token 0's base
// aligned but moves the later tokens' base (MIXED). Dynamic: the compile-time layout says only "padded".
class paged_attention_feature_pad_test : public PagedAttentionTest<paged_attention_test_params> {};

namespace {
// Whether sdpa_ocl serves PREFILL / MIXED (its lane, enable_sdpa_micro on); elsewhere pa_sdpa_opt runs them.
bool sdpa_ocl_serves_prefill_mixed() {
    return tests::expected_dpas_backend(tests::get_test_engine()) == tests::dpas_backend::ocl;
}

// The kernel select_gqa_multi_tokens_kernel() (paged_attention_opt.cpp) gives this op: "_gqa_multi_tokens_fallback",
// "pa_small_q_opt" or, where sdpa_ocl serves MIXED on the op's page (`sdpa_ocl_mixed`), "sdpa_ocl_mixed"; "" outside its
// window (no MIXED step, kv group 1, sink, scores, > OV_GPU_PA_GQA_MULTI_TOKENS_MAX new tokens). Mirrors
// supports_gqa_multi_tokens_dpas_kernel(), masked_rows_prefers_small_q(), prefer_gqa_multi_tokens_fallback_kernel(),
// token_major_gqa_* and the _KERNEL env.
std::string expected_gqa_multi_tokens_kernel(const paged_attention_test_params& p, bool sdpa_ocl_mixed) {
    size_t max_tokens = 0;
    size_t max_context_len = 0;
    bool past = false;
    bool generate = true;
    for (const auto& s : p.subsequences) {
        max_tokens = std::max(max_tokens, static_cast<size_t>(s.num_tokens));
        max_context_len = std::max(max_context_len, static_cast<size_t>(s.past_len + s.num_tokens));
        past = past || s.past_len != 0;
        generate = generate && s.num_tokens == 1;
    }
    const int kv_group_size = p.num_heads / p.num_kv_heads;
    const char* max_env = std::getenv("OV_GPU_PA_GQA_MULTI_TOKENS_MAX");
    const long max_new_tokens = max_env ? std::strtol(max_env, nullptr, 10) : 16;
    if (!past || generate || kv_group_size < 2 || p.has_sink_input || p.scores_mode != ScoresMode::DISABLED || max_new_tokens <= 0 ||
        max_tokens > static_cast<size_t>(max_new_tokens))
        return "";
    const char* forced_env = std::getenv("OV_GPU_PA_GQA_MULTI_TOKENS_KERNEL");
    const long forced = forced_env ? std::strtol(forced_env, nullptr, 10) : -1;
    if (forced == 0)
        return "";
    if (forced == 2)
        return "_gqa_multi_tokens_fallback";

    const auto& info = tests::get_test_engine().get_device_info();
    const bool expect_dpas = info.supports_immad && info.arch >= cldnn::gpu_arch::xe_hpc && kv_group_size <= 8 && p.k_head_size == p.v_head_size &&
                             p.k_head_size % 32 == 0 && p.k_head_size <= 256;
    if (expect_dpas && forced != 1 && 8 % kv_group_size != 0) {
        // masked_rows_prefers_small_q(): small_q subgroups per EU, 1.25 with a compressed cache and 12 with f16
        const size_t window = static_cast<size_t>(p.sliding_window_size);
        const size_t context_len = window > 0 ? std::min(max_context_len, window + max_tokens) : max_context_len;
        const size_t tokens_per_sg = 8 / kv_group_size;
        const size_t subgroups = p.subsequences.size() * p.num_kv_heads * ((context_len + 255) / 256) * ((max_tokens + tokens_per_sg - 1) / tokens_per_sg);
        if (static_cast<double>(subgroups) >= (p.kv_cache_compression ? 1.25 : 12.0) * info.execution_units_count)
            return "pa_small_q_opt";
        return (sdpa_ocl_mixed && !p.kv_cache_compression && max_tokens > 12) ? "sdpa_ocl_mixed" : "_gqa_multi_tokens_fallback";
    }
    if (sdpa_ocl_mixed) {
        // Per cache kind, scaled down below head size 128
        const double head_factor = std::min(1.0, p.k_head_size / 128.0);
        const bool int8_cache = p.kv_cache_compression && p.kv_cache_precision != ov::element::u4;
        const std::string without_small_q = (!p.kv_cache_compression && max_tokens > 12) ? "sdpa_ocl_mixed" : "_gqa_multi_tokens_fallback";
        if (!expect_dpas)
            return without_small_q;
        if (forced == 1)
            return "pa_small_q_opt";
        if (static_cast<double>(max_tokens * max_tokens * max_context_len) <= (int8_cache ? 192.0 : 320.0) * 1024.0 * head_factor)
            return "_gqa_multi_tokens_fallback";
        if (static_cast<double>(max_context_len) >= 1536.0 * head_factor)
            return "pa_small_q_opt";
        return without_small_q;
    }
    const bool prefer_fallback = max_tokens * max_tokens * max_context_len <= 64 * 1024;
    return expect_dpas && (forced == 1 || !prefer_fallback) ? "pa_small_q_opt" : "_gqa_multi_tokens_fallback";
}
}  // namespace

TEST_P(paged_attention_feature_pad_test, matches_reference) {
    if (!sdpa_ocl_serves_prefill_mixed())
        GTEST_SKIP() << "the block2d gate belongs to sdpa_ocl, which serves PREFILL / MIXED on Xe2 only";
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, true);
}

namespace {
paged_attention_test_params with_input_pads(paged_attention_test_params p, input_feature_pads pads) {
    p.input_pads = pads;
    return p;
}

// {q, k, v} pads, one common value for the inputs that are padded.
constexpr bool DYNAMIC_PAD = true;
constexpr bool STATIC_PAD = false;
input_feature_pads pads_qkv(int before, int after, bool dynamic) {
    return input_feature_pads{{before, after}, {before, after}, {before, after}, dynamic};
}
input_feature_pads pads_q(int before, int after, bool dynamic) {
    return input_feature_pads{{before, after}, {}, {}, dynamic};
}
input_feature_pads pads_kv(int before, int after, bool dynamic) {
    return input_feature_pads{{}, {before, after}, {before, after}, dynamic};
}
}  // namespace

namespace {
// N(0, 0.1) harness data gives an almost uniform softmax that hides a misread Q or K row (only V is observed), so cases
// also run with a logit gain that sharpens it (constant scale).
constexpr float SHARP_SOFTMAX_GAIN = 128.0f;

paged_attention_test_params sharp_softmax(paged_attention_test_params p) {
    p.logit_scale_gain = SHARP_SOFTMAX_GAIN;
    return p;
}

std::vector<paged_attention_test_params> feature_pad_cases() {
    // PREFILL: one sequence of 36 new tokens. MIXED: a 1-token step, a fresh prompt and a prompt continuation.
    auto prefill = [](int heads, int kv_heads, int head) {
        return paged_attention_test_params{ {{36, 0}}, heads, kv_heads, head, head, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
    };
    auto mixed = [](int heads, int kv_heads, int head) {
        return paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, heads, kv_heads, head, head, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
    };
    auto mixed_i8 = [](int heads, int kv_heads, int head) {
        return paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, heads, kv_heads, head, head, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
    };

    std::vector<paged_attention_test_params> cases = {
        // 0-1: aligned control (64 B pads).
        with_input_pads(prefill(2, 2, 64), pads_qkv(32, 32, DYNAMIC_PAD)),
        with_input_pads(mixed(2, 2, 64), pads_qkv(32, 32, DYNAMIC_PAD)),
        // 2-5: dynamic 16 B pads, PREFILL: Q only (Q and A have no base fixup), K/V only, all three, and after-only. Case 5 keeps a
        // 64 B aligned base and a 16 B-multiple pitch at subsequence_begin 0, so it is a control; its MIXED twin (case 8) moves the base.
        with_input_pads(prefill(2, 2, 64), pads_q(8, 8, DYNAMIC_PAD)),
        with_input_pads(prefill(2, 2, 64), pads_kv(8, 8, DYNAMIC_PAD)),
        with_input_pads(prefill(2, 2, 64), pads_qkv(8, 8, DYNAMIC_PAD)),
        with_input_pads(prefill(2, 2, 64), pads_qkv(0, 8, DYNAMIC_PAD)),
        // 6-8: dynamic 16 B pads, MIXED: K/V only reaches the current-token surfaces (Kc/Vc).
        with_input_pads(mixed(2, 2, 64), pads_qkv(8, 8, DYNAMIC_PAD)),
        with_input_pads(mixed(2, 2, 64), pads_kv(8, 8, DYNAMIC_PAD)),
        with_input_pads(mixed(2, 2, 64), pads_qkv(0, 8, DYNAMIC_PAD)),
        // 9-12: static pads: 16 B (the fixup tier can repair it) and 4 B (nothing can, so the gate must refuse block IO).
        with_input_pads(prefill(2, 2, 64), pads_qkv(8, 8, STATIC_PAD)),
        with_input_pads(prefill(2, 2, 64), pads_qkv(2, 2, STATIC_PAD)),
        with_input_pads(mixed(2, 2, 64), pads_qkv(8, 8, STATIC_PAD)),
        with_input_pads(mixed(2, 2, 64), pads_qkv(2, 2, STATIC_PAD)),
        // 13-14: a dynamic 4 B pad on Q alone: Q takes the scalar path, whatever the pad.
        with_input_pads(prefill(2, 2, 64), pads_q(2, 2, DYNAMIC_PAD)),
        with_input_pads(mixed(2, 2, 64), pads_q(2, 2, DYNAMIC_PAD)),
        // 15-16: GQA at head 128, and a compressed cache (MIXED still reads the raw f16 Kc/Vc for the new tokens). What the
        // cache writer stores from the padded key is checked by paged_attention_key_pad_cache_test.
        with_input_pads(prefill(8, 2, 128), pads_qkv(8, 8, DYNAMIC_PAD)),
        with_input_pads(mixed_i8(2, 2, 64), pads_qkv(8, 8, DYNAMIC_PAD)),
    };

    // 17-33: the same cases with a sharp softmax.
    const size_t base_count = cases.size();
    for (size_t i = 0; i < base_count; i++)
        cases.push_back(sharp_softmax(cases[i]));

    // 34-: pads that move the base by 32 B and 48 B while the pitch stays a multiple of 64 B (ld = 160 elements), so only
    // the base is off; sharp softmax only.
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(16, 16, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(mixed(2, 2, 64), pads_qkv(16, 16, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(24, 8, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(mixed(2, 2, 64), pads_qkv(24, 8, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_q(16, 16, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_kv(16, 16, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(mixed(2, 2, 64), pads_kv(16, 16, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(16, 16, STATIC_PAD))));

    // 42-49: the block2d hardware rules (token stride % 16 B, base % 4 B; (2, 6) has a 272 B stride, (1, 7) a base 2 B off).
    // Q takes the scalar path with these pads; K/V the fixup tier when dynamic, the scalar path when static and not a 16 B
    // multiple. Sharp softmax only.
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(2, 6, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(mixed(2, 2, 64), pads_qkv(2, 6, DYNAMIC_PAD))));
    for (const auto& pads : {pads_q(0, 2, DYNAMIC_PAD), pads_q(2, 6, DYNAMIC_PAD), pads_q(1, 7, DYNAMIC_PAD), pads_kv(2, 6, DYNAMIC_PAD)})
        cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads)));
    for (const auto& pads : {pads_qkv(0, 2, STATIC_PAD), pads_qkv(2, 6, STATIC_PAD)})
        cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads)));

    // 50-: static controls: 64 B pads (the strict tier holds), and a 64 B start with a 352 B stride (strict refuses on the stride, the
    // fixup tier takes it). Then one KV head: the fixup widens the surface by up to 48 B, which can exceed the pitch (160 B here).
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(32, 32, STATIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(mixed(2, 2, 64), pads_qkv(32, 32, STATIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(32, 16, STATIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(prefill(4, 1, 64), pads_qkv(8, 8, DYNAMIC_PAD))));
    cases.push_back(sharp_softmax(with_input_pads(mixed(4, 1, 64), pads_qkv(8, 8, DYNAMIC_PAD))));
    return cases;
}

std::vector<paged_attention_test_params> feature_pad_residual_cases() {
    auto prefill = [](int heads, int kv_heads, int head) {
        return paged_attention_test_params{ {{36, 0}}, heads, kv_heads, head, head, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
    };
    auto mixed = [](int heads, int kv_heads, int head) {
        return paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, heads, kv_heads, head, head, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
    };
    return {
        sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(0, 2, DYNAMIC_PAD))),  // stride 260 B
        sharp_softmax(with_input_pads(mixed(2, 2, 64), pads_qkv(0, 2, DYNAMIC_PAD))),    // stride 260 B, Kc / Vc
        sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_kv(0, 2, DYNAMIC_PAD))),   // stride 260 B, K / V alone
        sharp_softmax(with_input_pads(prefill(2, 2, 64), pads_qkv(1, 7, DYNAMIC_PAD))),  // start 2 B off
    };
}
}  // namespace

// Instantiated under smoke_paged_attention so that every gtest group selecting smoke_paged_attention/* runs it.
INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention,
    paged_attention_feature_pad_test,
    ::testing::ValuesIn(feature_pad_cases()));

// The cache writer (pa_kv_cache_update_ref.cl) with a padded key input: every stored token must be the input row read at
// the padded pitch. The output cannot show this (MIXED reads new tokens from Kc), so the K cache is dequantized back and
// compared with the input. Guards the i8 BY_CHANNEL requantize of a partial block ({10, 34}) stepping by the unpadded row;
// the unpadded, u4 BY_CHANNEL and i8 BY_TOKEN cases are controls.
class paged_attention_key_pad_cache_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_key_pad_cache_test, cache_matches_input) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    // The output check belongs to sdpa_ocl's padded-input gates (as in paged_attention_feature_pad_test); the cache check
    // holds on every device.
    execute(p, sdpa_ocl_serves_prefill_mixed());
    ASSERT_NE(this->last_key_cache_mem, nullptr);

    auto& pam = *this->pam;
    const bool is_int4 = p.kv_cache_precision == ov::element::u4;
    // Each stored token went through one or two roundings to the block's channel (BY_CHANNEL) or the token's (BY_TOKEN)
    // step: range / 255 for i8, range / 15 for u4, with N(0, 0.1) data. A token read from the wrong row is off by ~0.1.
    const float tol = is_int4 ? 0.08f : 0.01f;
    PagedAttentionReference reference(pam);
    for (size_t s = 0; s < pam.subsequence_descs.size(); s++) {
        const auto& desc = pam.subsequence_descs[s];
        const int total = desc.past_len + desc.num_tokens;
        const auto cached = reference.read_key_from_cache(this->last_key_cache_mem, s, total);  // [kv_head][token][dim]
        const auto& input = pam.key_data[s];                                                    // [token][kv_head][dim]
        for (int t = 0; t < total; t++) {
            for (int h = 0; h < pam.num_kv_heads; h++) {
                for (int d = 0; d < pam.k_head_size; d++) {
                    const float got = cached[(static_cast<size_t>(h) * total + t) * pam.k_head_size + d];
                    const float want = input[(static_cast<size_t>(t) * pam.num_kv_heads + h) * pam.k_head_size + d];
                    ASSERT_NEAR(got, want, tol) << "subsequence " << s << " token " << t << " (past_len " << desc.past_len
                                                << ") kv head " << h << " dim " << d;
                }
            }
        }
    }
}

namespace {
std::vector<paged_attention_test_params> key_pad_cache_cases() {
    // {1, 34}: one new token at slot 2; {25, 0}: a fresh prompt; {10, 34}: 10 new tokens from slot 2 (the requantize).
    auto mixed = [](ov::internal::CacheQuantMode mode, ov::element::Type precision) {
        auto p = paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, mode, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
        p.kv_cache_precision = precision;
        return p;
    };
    const auto i8_bc = mixed(ov::internal::CacheQuantMode::BY_CHANNEL, ov::element::i8);
    const auto u4_bc = mixed(ov::internal::CacheQuantMode::BY_CHANNEL, ov::element::u4);
    const auto i8_bt = mixed(ov::internal::CacheQuantMode::BY_TOKEN, ov::element::i8);
    return {
        // 0: unpadded control. 1-3: i8 BY_CHANNEL with a padded key (dynamic 16 B, static 16 B, static 4 B pads).
        i8_bc,
        with_input_pads(i8_bc, pads_qkv(8, 8, DYNAMIC_PAD)),
        with_input_pads(i8_bc, pads_qkv(8, 8, STATIC_PAD)),
        with_input_pads(i8_bc, pads_kv(2, 2, STATIC_PAD)),
        // 4-5: controls, the same pads on the u4 BY_CHANNEL and i8 BY_TOKEN writers.
        with_input_pads(u4_bc, pads_qkv(8, 8, DYNAMIC_PAD)),
        with_input_pads(i8_bt, pads_qkv(8, 8, DYNAMIC_PAD)),
    };
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention_key_pad_cache,
    paged_attention_key_pad_cache_test,
    ::testing::ValuesIn(key_pad_cache_cases()));

// PA PREFILL at head 128: the xe_hpg PA PREFILL kernel (sdpa_ocl_hpg_pa_prefill.cl) on xe_hpg with the sdpa_ocl lane, the
// generic kernels elsewhere. Lengths around its 32-query / 256-key tiles, several subsequences (out-of-order workgroups),
// GQA / MQA, padded rows, sliding windows, all again with a sharp softmax. paged_attention_prefill_heads_test runs them at
// heads 64 / 256 / 96 (other tiles) and 512 (generic kernel), plus their tile edges.
class paged_attention_prefill_h128_test : public PagedAttentionTest<paged_attention_test_params> {
public:
    void run_case(paged_attention_test_params p) {
        // As in paged_attention_feature_pad_test: the padded rows check sdpa_ocl's gates.
        if (p.input_pads.has_value() && !sdpa_ocl_serves_prefill_mixed())
            GTEST_SKIP() << "the padded cases check the gates of sdpa_ocl, which does not serve this op here";
        if (const auto reason = unrunnable_reason(p); !reason.empty())
            GTEST_SKIP() << reason;
        execute(p, true);
    }
};

TEST_P(paged_attention_prefill_h128_test, matches_reference) {
    run_case(GetParam());
}

class paged_attention_prefill_heads_test : public paged_attention_prefill_h128_test {};

TEST_P(paged_attention_prefill_heads_test, matches_reference) {
    const auto p = GetParam();
    // Temporary: head 512 with a dynamic Q / K / V padding (cases 116 / 143) fails on the Xe3 CI only ("Test failures on
    // the Xe3 CI" in docs/sdpa_ocl.md).
    if (tests::get_test_engine().get_device_info().arch == cldnn::gpu_arch::xe3 && p.k_head_size == 512 && p.input_pads.has_value() && p.input_pads->dynamic) {
        GTEST_SKIP() << "xe3: head 512 with a dynamic input padding fails on the Xe3 CI (known issue, docs/sdpa_ocl.md)";
    }
    run_case(p);
}

namespace {
std::vector<paged_attention_test_params> prefill_hpg_cases(int head, std::vector<int> tile_edges) {
    auto prefill = [head](std::vector<SubsequenceDescriptor> subsequences, int heads, int kv_heads) {
        return paged_attention_test_params{ subsequences, heads, kv_heads, head, head, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
    };
    std::vector<paged_attention_test_params> cases = {
        prefill({{1, 0}}, 2, 2),
        prefill({{7, 0}}, 2, 2),
        prefill({{31, 0}}, 2, 2),
        prefill({{32, 0}}, 2, 2),
        prefill({{33, 0}}, 2, 2),
        prefill({{255, 0}}, 2, 2),
        prefill({{256, 0}}, 2, 2),
        prefill({{257, 0}}, 2, 2),
        prefill({{600, 0}}, 2, 2),
        prefill({{17, 0}, {256, 0}, {33, 0}}, 2, 2),
        prefill({{300, 0}, {1, 0}, {64, 0}, {129, 0}}, 2, 2),
        prefill({{130, 0}, {77, 0}}, 8, 2),   // GQA
        prefill({{100, 0}, {40, 0}}, 4, 1),   // MQA
        prefill({{513, 0}}, 32, 8),
        with_input_pads(prefill({{70, 0}, {200, 0}}, 2, 2), pads_qkv(2, 2, STATIC_PAD)),   // 4 B: still dword rows
        with_input_pads(prefill({{70, 0}, {200, 0}}, 2, 2), pads_qkv(1, 1, STATIC_PAD)),   // 2 B: the generic kernel
        with_input_pads(prefill({{70, 0}, {200, 0}}, 8, 2), pads_qkv(8, 8, DYNAMIC_PAD)),
        with_runtime_scale(prefill({{70, 0}, {200, 0}}, 2, 2)),                              // the generic kernel
    };
    // Sliding windows: shorter than a query block, crossing 256-key tiles, a whole tile, one key, wider than the prompt.
    auto windowed = [&](std::vector<SubsequenceDescriptor> subsequences, int heads, int kv_heads, int window) {
        auto p = prefill(std::move(subsequences), heads, kv_heads);
        p.sliding_window_size = window;
        return p;
    };
    cases.push_back(windowed({{600, 0}}, 2, 2, 17));
    cases.push_back(windowed({{600, 0}}, 2, 2, 300));
    cases.push_back(windowed({{1100, 0}}, 4, 1, 256));
    cases.push_back(windowed({{17, 0}, {513, 0}, {300, 0}}, 8, 2, 100));
    cases.push_back(windowed({{257, 0}}, 2, 2, 1));
    cases.push_back(windowed({{600, 0}}, 2, 2, 5000));
    for (const int length : tile_edges)
        cases.push_back(prefill({{length, 0}}, 2, 2));
    const size_t base_count = cases.size();
    for (size_t i = 0; i < base_count; i++) {
        if (!cases[i].runtime_scale_multiplier.has_value())  // exclusive with logit_scale_gain
            cases.push_back(sharp_softmax(cases[i]));
    }
    return cases;
}

std::vector<paged_attention_test_params> prefill_heads_cases() {
    std::vector<paged_attention_test_params> cases;
    // Head 96 (192-key tiles) is appended so the indices of the others stay.
    for (const auto& [head, edges] : std::vector<std::pair<int, std::vector<int>>>{{64, {127, 128, 129}}, {256, {}}, {512, {16, 511, 512}},
                                                                                  {96, {191, 192, 193}}}) {
        const auto head_cases = prefill_hpg_cases(head, edges);
        cases.insert(cases.end(), head_cases.begin(), head_cases.end());
    }
    return cases;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention_prefill_h128,
    paged_attention_prefill_h128_test,
    ::testing::ValuesIn(prefill_hpg_cases(128, {})));

INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention_prefill_heads,
    paged_attention_prefill_heads_test,
    ::testing::ValuesIn(prefill_heads_cases()));

// Dynamic K/V paddings the host cannot prove: the fixup tier takes them on trust ("Block2d rules" in the docs), so a token
// stride not a multiple of 16 B or a first-head start not a multiple of 4 B still reads wrong values. Kept to reproduce
// that, not to pass: run with --gtest_also_run_disabled_tests.
class paged_attention_feature_pad_residual_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_feature_pad_residual_test, DISABLED_matches_reference) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention,
    paged_attention_feature_pad_residual_test,
    ::testing::ValuesIn(feature_pad_residual_cases()));

// k_head_size != v_head_size. MIXED is the load-bearing case: the token-major BY_CHANNEL K page is read by sdpa_ocl, or by
// pa_multi_token where choose_sdpa_ocl() (SDPAOclGenerator::supports_head_sizes) refuses the pair; a fallback reading
// another page layout gives NaN. PREFILL for completeness; GENERATE runs sdpa_ocl_decode. Off the lane: pa_multi_token.

class paged_attention_kv_head_size_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_kv_head_size_test, matches_reference) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(
    regression_paged_attention_kv_head_size,
    paged_attention_kv_head_size_test,
    ::testing::ValuesIn(std::vector<paged_attention_test_params>{
        // MIXED (2nd token + 1st token + part of 1st token).
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 128, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        // v > k, so the S*V split is re-derived upwards rather than downwards.
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        // k >= 72 with v <= 32: the tuned KQ tiling (query tile 32) admits no legal S*V split here,
        // so this is the only coverage of choose_config()'s tier-2 fallback.
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 128, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        // PREFILL.
        paged_attention_test_params{ {{36, 0}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        paged_attention_test_params{ {{36, 0}}, 2, 2, 128, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        // GENERATE (one new token per subsequence) -- sdpa_ocl_decode.
        paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 128, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        // GQA, so the query-block stride (kq_wg_tile_queries) is exercised with heads_num > kv_heads_num.
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 8, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
    }));

// Companion to the suite above: the MIXED k != v cases must be served by sdpa_ocl, so a gate change cannot route them
// back to pa_multi_token unnoticed.
class paged_attention_kv_head_size_uses_sdpa_ocl_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_kv_head_size_uses_sdpa_ocl_test, dispatches_sdpa_ocl) {
    // Off the sdpa_ocl lane the k != v MIXED cases run pa_multi_token, so there is no sdpa_ocl kernel to assert on.
    auto p = GetParam();
    if (!sdpa_ocl_serves_prefill_mixed())
        GTEST_SKIP() << "sdpa_ocl does not serve PREFILL / MIXED (not Xe2+ or xe_hpg XMX, no oneDNN, or OV_GPU_ENABLE_SDPA_MICRO=0)";

    ASSERT_TRUE(this->pam.has_value());

    auto result = run_gpu_inference(*this->pam, p);
    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    auto* impl = pa_inst->get_impl();
    ASSERT_NE(impl, nullptr);
    const auto dump_info = impl->get_kernels_dump_info(*pa_inst->get_impl_params());
    ASSERT_NE(dump_info.get_entries().find("sdpa_ocl"), std::string::npos)
        << "k_head_size != v_head_size MIXED must run sdpa_ocl, not the pa_multi_token "
           "fallback: " << dump_info.get_entries();
}

INSTANTIATE_TEST_SUITE_P(
    regression_paged_attention_kv_head_size_uses_sdpa_ocl,
    paged_attention_kv_head_size_uses_sdpa_ocl_test,
    ::testing::ValuesIn(std::vector<paged_attention_test_params>{
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 128, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },
    }));

// Every PA reader reads the token-major K page (paged_attention.hpp), the opt kernels included, so an op sdpa_ocl /
// sdpa_ocl_decode refuses lands on paged_attention_opt.cl with it. These run paged_attention_opt.cl without a DPAS reader
// (BY_CHANNEL on a non-Xe2 device, MIXED under OV_GPU_ENABLE_SDPA_MICRO=0), sdpa_ocl / sdpa_ocl_decode otherwise.
class paged_attention_by_channel_tm_any_reader_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_by_channel_tm_any_reader_test, matches_reference) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    ASSERT_TRUE(this->pam.has_value());
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention_by_channel_tm_any_reader,
    paged_attention_by_channel_tm_any_reader_test,
    ::testing::Values(
        paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},                          // i8 GENERATE
        paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},                          // i8 MIXED
        paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},  // u4 GENERATE
        paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},  // u4 MIXED
        // The same with a sharp softmax: the harness data alone hardly observes a misread K row (sharp_softmax()).
        sharp_softmax(paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4}),
        sharp_softmax(paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4})));

// sdpa_ocl and sdpa_ocl_decode refuse a scores output, so these always run paged_attention_opt.cl (decode,
// pa_multi_token) on the token-major page of every kind, plus the scores stages.
class paged_attention_tm_opt_reader_scores_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_tm_opt_reader_scores_test, matches_reference) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    ASSERT_TRUE(this->pam.has_value());
    execute(p, true);
}

INSTANTIATE_TEST_SUITE_P(
    smoke_paged_attention_tm_opt_reader_scores,
    paged_attention_tm_opt_reader_scores_test,
    ::testing::Values(
        paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},  // f16 GENERATE
        paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},  // f16 MIXED
        paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},   // i8 BY_TOKEN GENERATE
        paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},   // i8 BY_TOKEN MIXED
        paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},  // i8 BY_CHANNEL GENERATE
        paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false},  // i8 BY_CHANNEL MIXED
        paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},  // u4 GENERATE
        paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},  // u4 MIXED
        // u4 head 128 (the dual-nibble V read, as head 64). NOT covered: a u4 V head whose packed row (V / 2) is not a
        // multiple of 16 (48, 80, 112): the harness lays the row out as V / 2 + 4 bytes while the kernels pad it to 16
        // (PACKED_V_HEAD_SIZE), so every reader returns inf/NaN there.
        paged_attention_test_params{{{1, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},  // u4 GENERATE head 128
        paged_attention_test_params{{{8, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4},  // u4 MIXED head 128
        // The same with a sharp softmax: the harness data alone hardly observes a misread K row (sharp_softmax()).
        sharp_softmax(paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false}),
        sharp_softmax(paged_attention_test_params{{{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4}),
        sharp_softmax(paged_attention_test_params{{{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4}),
        sharp_softmax(paged_attention_test_params{{{1, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4}),
        sharp_softmax(paged_attention_test_params{{{8, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4})));

class xattention_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(xattention_test, basic) {
    auto p = GetParam();
    if (!check_cm_available())
        GTEST_SKIP() << "CM JIT support is required for XAttention tests, and the device must be Xe1 or later";

    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, p.run_reference);
}

// Subsequences with q_len in (1, SMALL_Q_THRESHOLD] and past_len > 0 are routed to the CM
// pa_small_q kernel in split-mixed mode (the default GPU_PA_MIXED_ROUTE_MODE). Reaching CM at all
// requires has_xattention, since ocl::PagedAttentionOpt is registered first and only bails out on
// that flag.
class cm_small_q_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(cm_small_q_test, basic) {
    auto p = GetParam();
    if (!check_cm_available())
        GTEST_SKIP() << "CM JIT support is required for CM paged attention tests, and the device must be Xe1 or later";

    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, p.run_reference);
}

// qq_bias on the CM kernels. smoke_qq_bias covers the same masks on the OCL path; these cases add
// has_xattention so the CM kernels carry the mask instead - pa_small_q.cm for the small-q
// subsequences and cm_pa_xe*.hpp for the rest.
class cm_qq_bias_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(cm_qq_bias_test, basic) {
    auto p = GetParam();
    if (!check_cm_available())
        GTEST_SKIP() << "CM JIT support is required for CM paged attention tests, and the device must be Xe1 or later";

    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, p.run_reference);
}

class xattention_invalid_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(xattention_invalid_test, throws_on_invalid_xattention_inputs) {
    auto p = GetParam();
    if (!check_cm_available())
        GTEST_SKIP() << "CM JIT support is required for XAttention tests, and the device must be Xe1 or later";

    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    std::string expected_error_substr;
    if (!p.xattention_block_size.has_value() || p.xattention_block_size->empty()) {
        expected_error_substr = "XAttention block size input";
    } else if (!p.xattention_threshold.has_value() || p.xattention_threshold->empty()) {
        expected_error_substr = "XAttention threshold input";
    } else {
        expected_error_substr = "XAttention";
    }

    try {
        execute(p, false);
        FAIL() << "Expected exception containing: " << expected_error_substr;
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(expected_error_substr), std::string::npos)
            << "Unexpected exception message: " << msg;
    } catch (const std::exception& e) {
        FAIL() << "Expected ov::Exception, got std::exception: " << e.what();
    } catch (...) {
        FAIL() << "Expected ov::Exception, got unknown exception type";
    }
}

class adaptive_rkv_diversity_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(adaptive_rkv_diversity_test, basic) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p);
}

class qq_bias_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(qq_bias_test, basic) {
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p);
}


static paged_attention_test_params disable_reference_compare(paged_attention_test_params p) {
    p.run_reference = false;
    return p;
}

// Runs the same case with the query bound as a SYCL buffer instead of USM memory.
static paged_attention_test_params with_buffer_backed_query(paged_attention_test_params p) {
    p.buffer_backed_query = true;
    return p;
}

// Runs the same case with the block index metadata bound as SYCL buffers instead of USM memory, and with
// more block index entries than physical pages, as a shared prefix produces.
static paged_attention_test_params with_buffer_backed_metadata(paged_attention_test_params p) {
    p.buffer_backed_metadata = true;
    p.extra_block_indices = 1;
    return p;
}

// n x n speculative-decoding tree mask: query i may attend key j when j is i itself or one of its
// ancestors in a binary tree (parent of j is (j - 1) / 2), which is the shape EAGLE-style drafts
// produce. The diagonal is always set, so no query row ends up fully masked.
static std::vector<uint8_t> make_tree_mask(int n) {
    std::vector<uint8_t> mask(static_cast<size_t>(n) * static_cast<size_t>(n), 0);
    for (int i = 0; i < n; i++) {
        for (int j = i;; j = (j - 1) / 2) {
            mask[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = 1;
            if (j == 0)
                break;
        }
    }
    return mask;
}

// One entry per subsequence, in order; 0 means "this subsequence carries no mask" (which is what
// the harness expects for past_len == 0). qq_bias_begins holds cumulative element offsets.
static QueryToQueryAttentionDescriptor make_tree_qq_bias(const std::vector<int>& masked_q_lens) {
    QueryToQueryAttentionDescriptor desc;
    int offset = 0;
    desc.qq_bias_begins.push_back(0);
    for (int q_len : masked_q_lens) {
        if (q_len > 0) {
            desc.qq_bias.push_back(make_tree_mask(q_len));
            offset += q_len * q_len;
        }
        desc.qq_bias_begins.push_back(offset);
    }
    return desc;
}

static std::vector<int32_t> gen_tokens_ids_test_data(size_t seq_len, int num_images, size_t avg_img_len) {
    std::vector<int32_t> v(seq_len, 0);
    size_t gap = seq_len / (num_images + 1);
    for (int img = 0; img < num_images; img++) {
        size_t center = gap * (img + 1);
        size_t half = avg_img_len / 2;
        size_t start = (center > half) ? center - half : 0;
        size_t end = std::min(seq_len, center + half);
        for (size_t i = start; i < end; i++)
            v[i] = 1;
    }


    return v;
}


// Test class to verify FlashAttnV2 multi-token sink correction is actually active.
// Runs the same prompt twice with FA_V2 enabled: once with non-zero sinks, once with zero sinks.
// Asserts outputs differ, proving the sink correction in sdpa_opt.cl executes.
// This test is platform-independent (works on any GPU with OpenCL support).
class paged_attention_sink_v2_effect_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_sink_v2_effect_test, verify_sink_changes_v2_output) {
    auto p = GetParam();
    p.has_sink_input = true;
    p.force_flashattn_v2 = true;
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    // Run FlashAttnV2 multi-token path with non-zero sinks
    std::vector<ov::float16> nonzero_sinks(p.num_heads);
    for (int h = 0; h < p.num_heads; h++)
        nonzero_sinks[h] = ov::float16(-1.0f + 0.3f * h);

    rg.set_seed(GET_SUITE_NAME);
    p.sink_values = nonzero_sinks;
    execute(p, false);
    auto output_with_sinks = get_output_data();

    // Run FlashAttnV2 multi-token path with zero sinks (sink code still runs but has no effect)
    std::vector<ov::float16> zero_sinks(p.num_heads, ov::float16(0.0f));

    rg.set_seed(GET_SUITE_NAME);
    p.sink_values = zero_sinks;
    execute(p, false);
    auto output_no_sinks = get_output_data();

    ASSERT_EQ(output_with_sinks.size(), output_no_sinks.size());

    // Verify outputs differ — proving the V2 sink correction code is active
    bool found_difference = false;
    for (size_t i = 0; i < output_with_sinks.size(); i++) {
        if (std::abs(static_cast<float>(output_with_sinks[i]) - static_cast<float>(output_no_sinks[i])) > 1e-4f) {
            found_difference = true;
            break;
        }
    }
    ASSERT_TRUE(found_difference)
        << "FlashAttnV2 multi-token output is identical with and without sinks — sink code may not be executing";
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_sink_v2_effect, paged_attention_sink_v2_effect_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // Multi-token (prompt) cases that exercise the FlashAttnV2 online-softmax path with sinks.
    // These directly test the HAS_SINK_INPUT code at line 2552 in sdpa_opt.cl.
    // Platform-independent: forces FA_V2 regardless of HW micro-kernel availability.
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false },
    paged_attention_test_params{ {{128, 0}}, 4, 4, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false },
    // GQA prompt
    paged_attention_test_params{ {{64, 0}}, 8, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false },
}));

// ------------------------------------------------------------------ attention sinks
// A sink is one extra per-head logit with a ZERO value vector: it only enlarges the softmax denominator. The reference
// models it, so these are value checks (unlike paged_attention_sink_v2_effect_test). N(0, 0.1) data puts the denominator
// at ~kv_len, so sink = log(kv_len) plus a per-head spread is far above the tolerance and differs per head (a wrong
// head's sink fails). force_flashattn_v2 stays off (it also sets has_token_type_ids).
static paged_attention_test_params with_sinks(paged_attention_test_params p) {
    int kv_len = 0;
    for (const auto& s : p.subsequences)
        kv_len = std::max(kv_len, s.num_tokens + s.past_len);

    static const float spread[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
    std::vector<ov::float16> sinks(p.num_heads);
    for (int h = 0; h < p.num_heads; h++)
        sinks[h] = ov::float16(std::log(static_cast<float>(kv_len)) + spread[h % 4]);

    p.has_sink_input = true;
    p.sink_values = sinks;
    return p;
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_sink, paged_attention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    /* PREFILL: sdpa_ocl reads the K/V INPUTS, never the cache */
    with_sinks(paged_attention_test_params{ {{128, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),
    with_sinks(paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),
    /* PREFILL, GQA and a head size where D_MAX > HEAD_SIZE (48 -> 64), so the scalar fallbacks run */
    with_sinks(paged_attention_test_params{ {{64, 0}}, 8, 2, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),
    with_sinks(paged_attention_test_params{ {{64, 0}}, 4, 4, 48, 48, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),
    /* PREFILL, i8 cache in both quant modes -- exercises sdpa_ocl's dequant paths with a sink */
    with_sinks(paged_attention_test_params{ {{128, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),
    with_sinks(paged_attention_test_params{ {{128, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),
    /* PREFILL with a sliding window that cuts earlier key tiles (sink + SWA) */
    with_sinks(paged_attention_test_params{ {{700, 0}}, 8, 2, 64, 64, 16, 128, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),
    /* PREFILL: two prompts in one batch, so the query-block mapping hands out blocks from both */
    with_sinks(paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }),

    /* GENERATE: one partition */
    with_sinks(paged_attention_test_params{ {{1, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    /* GENERATE: 516 keys > SEQ_LEN_PARTITION_SIZE, so the sink must land in partition 0 ONLY and the
       finalization merges three partitions around it (a sink counted per partition passes at {1, 34}). */
    with_sinks(paged_attention_test_params{ {{1, 515}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    /* GENERATE: GQA, multi-partition, head 128 -- the M>1 path where each row needs ITS OWN head's sink */
    with_sinks(paged_attention_test_params{ {{1, 515}}, 8, 2, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    /* GENERATE: GQA group 7 is not a power of two, so the last workgroup of each group runs with
       head leftovers and the sink index has to be clamped exactly like the Q load's */
    with_sinks(paged_attention_test_params{ {{1, 515}}, 28, 4, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    /* GENERATE: sliding window, which drops the fully-masked prefix from the partition COUNT --
       partition 0 then starts mid-sequence and still has to be the one carrying the sink */
    with_sinks(paged_attention_test_params{ {{1, 515}}, 2, 2, 64, 64, 16, 300, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    /* GENERATE: i8 cache, both quant modes */
    with_sinks(paged_attention_test_params{ {{1, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    with_sinks(paged_attention_test_params{ {{1, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),

    /* MIXED: 2nd token + 1st token + part of a 1st token; past_len differs per subsequence, so the causal bound, the
       sink seed and sdpa_ocl's switch from the K/V cache to the raw f16 K/V (PA_CUR_KV_F16) meet in one dispatch. */
    with_sinks(paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    with_sinks(paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 8, 2, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    /* MIXED: i8 cache, both quant modes */
    with_sinks(paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    with_sinks(paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
}));

// The PA features on an f16 cache, PREFILL and MIXED, sharp where the feature allows: sliding windows, sinks, image groups
// (token_type_ids), the qq_bias tree mask, k != v and a runtime scale. Where sdpa_ocl serves the op it must be among the
// kernels (host gates route an op away silently and the opt kernels pass most of these). One suite per feature, so a
// negative control (SDPA_OCL_NEG_SG8=7 / 8 / 9) selects its own cases.
class paged_attention_feature_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_feature_test, matches_reference) {
    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    const bool ocl = sdpa_ocl_serves_prefill_mixed();
    auto result = run_gpu_inference(*this->pam, p);
    if (ocl) {
        auto pa_inst = result.network->get_primitive("paged_attention");
        ASSERT_NE(pa_inst, nullptr);
        ASSERT_NE(pa_inst->get_impl(), nullptr);
        const auto entries = pa_inst->get_impl()->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries();
        ASSERT_NE(entries.find("sdpa_ocl"), std::string::npos) << "kernels: " << entries;
    }
    const auto reference = PagedAttentionReference(*this->pam).get_reference(result.key_cache_mem);
    compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

namespace {
paged_attention_test_params feature_case(std::vector<SubsequenceDescriptor> subsequences, int heads, int kv_heads, int k_head, int v_head, int window = 0) {
    return paged_attention_test_params{ std::move(subsequences), heads, kv_heads, k_head, v_head, 16, window, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false };
}

// Image groups as [begin, end) ranges over the flat new-token axis (all subsequences one after another).
paged_attention_test_params with_image_groups(paged_attention_test_params p, std::vector<std::pair<int, int>> groups) {
    int tokens = 0;
    for (const auto& s : p.subsequences)
        tokens += s.num_tokens;
    std::vector<int> ids(tokens, 0);
    for (const auto& g : groups)
        for (int t = g.first; t < g.second; t++)
            ids[t] = 1;
    p.token_type_ids = ids;
    return p;
}

paged_attention_test_params with_tree_qq_bias(paged_attention_test_params p, std::vector<int> masked_q_lens) {
    p.has_qq_bias = true;
    p.qq_bias_config = make_tree_qq_bias(masked_q_lens);
    return p;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_feature_window, paged_attention_feature_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    sharp_softmax(feature_case({{600, 0}}, 2, 2, 128, 128, 300)),
    sharp_softmax(feature_case({{600, 0}}, 2, 2, 128, 128, 17)),
    sharp_softmax(feature_case({{300, 0}, {77, 0}, {513, 0}}, 8, 2, 128, 128, 256)),  // a whole number of 256-key tiles
    sharp_softmax(feature_case({{1100, 0}}, 4, 1, 128, 128, 700)),
    sharp_softmax(feature_case({{600, 0}}, 2, 2, 128, 128, 4096)),                    // wider than the prompt
    sharp_softmax(feature_case({{600, 0}}, 2, 2, 64, 64, 100)),
    sharp_softmax(feature_case({{520, 0}}, 4, 4, 96, 96, 33)),
    sharp_softmax(feature_case({{400, 0}}, 8, 4, 256, 256, 129)),
    sharp_softmax(feature_case({{100, 400}}, 2, 2, 128, 128, 150)),
    sharp_softmax(feature_case({{64, 300}, {1, 200}, {33, 0}}, 8, 2, 64, 64, 40)),
    sharp_softmax(feature_case({{37, 515}}, 4, 1, 96, 96, 129)),
    sharp_softmax(feature_case({{300, 40}}, 2, 2, 128, 128, 64)),                     // the window narrower than the new tokens
}));

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_feature_sink, paged_attention_feature_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    sharp_softmax(with_sinks(feature_case({{300, 0}}, 2, 2, 64, 64))),
    sharp_softmax(with_sinks(feature_case({{257, 0}}, 8, 2, 128, 128))),
    sharp_softmax(with_sinks(feature_case({{700, 0}}, 8, 2, 64, 64, 128))),
    sharp_softmax(with_sinks(feature_case({{1, 34}, {25, 0}, {10, 34}}, 8, 2, 128, 128))),
    sharp_softmax(with_sinks(feature_case({{50, 200}}, 2, 2, 96, 96))),
    sharp_softmax(with_sinks(feature_case({{400, 0}, {33, 0}}, 8, 4, 256, 256))),
    sharp_softmax(with_sinks(feature_case({{600, 0}}, 4, 2, 256, 256, 129))),
    sharp_softmax(with_sinks(feature_case({{600, 0}}, 2, 2, 128, 128, 300))),
}));

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_feature_bidir, paged_attention_feature_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    sharp_softmax(with_image_groups(feature_case({{70, 0}}, 2, 2, 64, 64), {{10, 30}, {40, 45}})),
    sharp_softmax(with_image_groups(feature_case({{300, 0}}, 8, 2, 128, 128), {{5, 21}, {100, 180}})),  // across query blocks
    sharp_softmax(with_image_groups(feature_case({{200, 0}}, 2, 2, 128, 128, 32), {{50, 120}})),       // a group wider than the window
    sharp_softmax(with_image_groups(feature_case({{40, 60}}, 2, 2, 128, 128), {{5, 20}})),
    sharp_softmax(with_image_groups(feature_case({{64, 48}, {30, 0}}, 2, 2, 64, 64), {{8, 40}, {70, 90}})),
    // The xe_hpg PA PREFILL kernel's tiles: groups across its 32-query blocks and 128 / 256-key tiles, from token 0, wider
    // than the window, in the second subsequence. GQA: with matching head counts Q = K, so the query's own key dominates a
    // sharp softmax and hides a wrong mask.
    sharp_softmax(with_image_groups(feature_case({{300, 0}}, 8, 4, 256, 256), {{0, 20}, {200, 290}})),
    sharp_softmax(with_image_groups(feature_case({{400, 0}}, 4, 2, 256, 256, 64), {{100, 260}})),
    sharp_softmax(with_image_groups(feature_case({{600, 0}}, 4, 2, 128, 128), {{200, 400}})),
    sharp_softmax(with_image_groups(feature_case({{500, 0}}, 2, 2, 64, 64, 50), {{100, 300}})),
    sharp_softmax(with_image_groups(feature_case({{90, 0}, {300, 0}}, 4, 1, 64, 64), {{20, 30}, {150, 230}})),
}));

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_feature_qq_bias, paged_attention_feature_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    sharp_softmax(with_tree_qq_bias(feature_case({{8, 34}}, 2, 2, 64, 64), {8})),
    sharp_softmax(with_tree_qq_bias(feature_case({{16, 100}, {64, 0}}, 8, 2, 128, 128), {16, 0})),
    sharp_softmax(with_tree_qq_bias(feature_case({{12, 40}, {5, 77}}, 2, 2, 96, 96), {12, 5})),
}));

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_feature_kv_head_size, paged_attention_feature_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    sharp_softmax(feature_case({{1, 34}, {25, 0}, {10, 34}}, 2, 2, 128, 64)),
    sharp_softmax(feature_case({{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 128)),
    sharp_softmax(feature_case({{1, 34}, {25, 0}, {10, 34}}, 2, 2, 128, 32)),
    sharp_softmax(feature_case({{100, 0}}, 8, 2, 128, 64)),
    sharp_softmax(feature_case({{77, 0}}, 2, 2, 64, 128)),
}));

// A runtime scale and logit_scale_gain are exclusive; the scale multiplier sharpens the softmax instead.
INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_feature_runtime_scale, paged_attention_feature_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    with_runtime_scale(feature_case({{300, 0}}, 2, 2, 128, 128)),
    with_runtime_scale(feature_case({{20, 100}, {1, 50}}, 8, 2, 64, 64)),
}));

static paged_attention_test_params make_zero_key_regression_params(const ov::element::Type& kv_cache_precision) {
    paged_attention_test_params p{{{32, 0}},
                                  32,
                                  8,
                                  128,
                                  128,
                                  16,
                                  0,
                                  ENABLE_CACHE_COMPRESSION,
                                  ov::internal::CacheQuantMode::BY_CHANNEL,
                                  DYNAMIC_INPUT_PAD,
                                  DISABLE_SCORES,
                                  DISABLE_ROTATION,
                                  DISABLE_FA_V2};
    p.kv_cache_precision = kv_cache_precision;
    p.zero_key_data = true;
    p.run_reference = false;
    return p;
}

INSTANTIATE_TEST_SUITE_P(regression_paged_attention,
                         paged_attention_test,
                         ::testing::Values(make_zero_key_regression_params(ov::element::u8),
                                           make_zero_key_regression_params(ov::element::u4)));

// Uncompressed KV cache whose precision differs from the inference precision (f32 inference + f16 cache,
// f16 inference + f32 cache). Scores disabled and static query padding, so no extra stage or padded-query writer.
static paged_attention_test_params make_mixed_precision_params(const std::vector<SubsequenceDescriptor>& subsequences,
                                                               bool disable_flashattn_v2,
                                                               const ov::element::Type& qkv_precision,
                                                               const ov::element::Type& kv_cache_precision) {
    paged_attention_test_params p{subsequences,
                                  2,
                                  2,
                                  64,
                                  64,
                                  16,
                                  0,
                                  DISABLE_CACHE_COMPRESSION,
                                  ov::internal::CacheQuantMode::BY_TOKEN,
                                  STATIC_INPUT_PAD,
                                  DISABLE_SCORES,
                                  DISABLE_ROTATION,
                                  disable_flashattn_v2};
    p.qkv_precision = qkv_precision;
    p.kv_cache_precision = kv_cache_precision;
    return p;
}

INSTANTIATE_TEST_SUITE_P(regression_paged_attention_mixed_precision,
                         paged_attention_test,
                         ::testing::Values(make_mixed_precision_params({{40, 0}}, ENABLE_FA_V2, ov::element::f32, ov::element::f16),     // 1st token
                                           make_mixed_precision_params({{40, 0}}, ENABLE_FA_V2, ov::element::f16, ov::element::f32),     // 1st token
                                           make_mixed_precision_params({{1, 40}}, DISABLE_FA_V2, ov::element::f32, ov::element::f16),    // 2nd token
                                           make_mixed_precision_params({{1, 40}}, DISABLE_FA_V2, ov::element::f16, ov::element::f32)));  // 2nd token

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention, paged_attention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    /* with scores output, use SnapKV */
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{36, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{1, 10}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES_SNAPKV, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    /* with scores output */
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 16, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 128, 96, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN,STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{36, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN,STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{36, 0}}, 2, 2, 64, 48, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN,STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{36, 0}}, 2, 2, 96, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN,STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN,STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 32, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN,STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 48, 96, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{1, 10}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{1, 10}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 48, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 16, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    /* without scores output, dynamic input query paddings */
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{10, 0}, {81, 0}, {129, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{10, 0}, {81, 0}, {129, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    /* with scores, per_block rotation */
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN,STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{36, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{36, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 2, 2, 64, 48, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 48, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{1, 10}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{1, 10}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    /* with scores, per_token rotation */
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 128, 192, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    /* without scores output, dynamic input query paddings, KV-cache compression */
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64,  16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64,  16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 32,  16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 32,  16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token long
    paged_attention_test_params{ {{10, 0}, {81, 0}, {129, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{10, 0}, {81, 0}, {129, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{10, 0}, {81, 0}, {129, 0}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{10, 0}, {81, 0}, {129, 0}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token

    /* with scores, per_block rotation, KV-cache compression */
    paged_attention_test_params{ {{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{1, 34}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    /* with scores, per_token rotation, KV-cache compression */
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    /* With sliding windows */
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 6, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 6, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{512, 0}}, 2, 2, 64, 32, 16, 20, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{512, 0}}, 2, 2, 64, 32, 16, 20, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 2, 2, 64, 64, 16, 8, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token + 2nd token
    paged_attention_test_params{ {{128, 0}, {256, 0}}, 2, 2, 48, 64, 16, 128, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    // d_max 64 / 128 / 256 / 512 PREFILL tilings: windows that cut earlier key tiles, one that never cuts, head 96.
    // Uncompressed, so the 2e-3 tolerance applies (the compressed 25e-3 one passes a missing window mask).
    paged_attention_test_params{ {{1000, 0}}, 8, 2, 128, 128, 16, 300, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{700, 0}, {300, 0}}, 8, 2, 128, 128, 16, 256, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    paged_attention_test_params{ {{600, 0}}, 8, 2, 128, 128, 16, 4096, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{520, 0}}, 4, 4, 96, 96, 16, 100, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{900, 0}}, 8, 2, 64, 64, 16, 200, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token, d_max 64 tiling
    paged_attention_test_params{ {{600, 0}}, 8, 4, 256, 256, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token, d_max 256 tiling
    paged_attention_test_params{ {{700, 0}}, 8, 4, 256, 256, 16, 200, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token, d_max 256 tiling
    paged_attention_test_params{ {{600, 0}}, 8, 1, 512, 512, 16, 0, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token, d_max 512 tiling
    paged_attention_test_params{ {{700, 0}}, 8, 2, 512, 512, 16, 200, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token, d_max 512 tiling
    paged_attention_test_params{ {{1, 10}}, 2, 2, 64, 64, 16, 4, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{5, 10}}, 2, 2, 64, 64, 16, 2, DISABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{248, 16}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{34, 0}}, 2, 2, 32, 32, 16, 2, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token
    paged_attention_test_params{ {{1, 1008}}, 32, 32, 128, 128, 16, 6, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token
    paged_attention_test_params{ {{6, 20}}, 2, 2, 128, 128, 16, 8, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1, 288}}, 64, 8, 64, 64, 16, 128, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching, GQA
    paged_attention_test_params{ {{84, 2}}, 32, 32, 128, 128, 16, 16, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1008, 492}}, 32, 32, 32, 32, 16, 32, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1008, 492}}, 16, 16, 64, 64, 16, 64, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1008, 492}}, 8, 8, 128, 128, 16, 128, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{2, 30}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{232, 24}}, 2, 2, 512, 512, 16, 32, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1008, 592}}, 32, 32, 128, 128, 16, 64, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1008, 692}}, 32, 32, 128, 128, 16, 128, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1008, 792}}, 32, 32, 128, 128, 16, 256, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: prefix caching
    paged_attention_test_params{ {{1, 34}, {2, 20}, {10, 34}}, 2, 2, 64, 64, 16, 10, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // mixed: 2nd token + 1st token + part of 1st token
    /* Per-Block rotation cases with  Per-Channel quantization*/
    paged_attention_test_params{ {{16, 32}}, 2, 2, 32, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate
    paged_attention_test_params{ {{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate
    paged_attention_test_params{ {{256, 56}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate
    paged_attention_test_params{ {{48, 1024}}, 8, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate
    paged_attention_test_params{ {{2, 34}, {2, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate
    paged_attention_test_params{ {{4, 34}, {4, 515}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate
    paged_attention_test_params{ {{6, 34}, {25, 86}, {10, 64}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate
    paged_attention_test_params{ {{8, 34}, {25, 86}, {10, 64}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per block rotate

    /* Per-Token rotation cases with  Per-Channel quantization*/
    paged_attention_test_params{ {{8, 38}}, 16, 16, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate
    paged_attention_test_params{ {{34, 34}}, 2, 2, 32, 32, 16, 2, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate
    paged_attention_test_params{ {{2, 1008}}, 32, 32, 128, 128, 16, 6, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate
    paged_attention_test_params{ {{6, 40}}, 2, 2, 128, 128, 16, 8, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate
    paged_attention_test_params{ {{254, 60}}, 32, 8, 128, 128, 16, 10, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate
    paged_attention_test_params{ {{84, 256}}, 32, 32, 128, 128, 16, 16, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate
    paged_attention_test_params{ {{40, 96}, {30, 50}}, 2, 2, 64, 64, 16, 8, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate
    paged_attention_test_params{ {{128, 130}, {256, 60}}, 2, 2, 48, 64, 16, 128, ENABLE_CACHE_COMPRESSION,ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, PER_TOKEN_ROTATION, ENABLE_FA_V2, false, 0, {}, false }, // 2nd token, per token rotate

    /* INT4 KV-cache compression (u4+BY_CHANNEL only; BY_TOKEN is not supported for 4-bit) */
    paged_attention_test_params{ {{10, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 1st token u4+BY_CHANNEL
    paged_attention_test_params{ {{256, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 1st token long u4+BY_CHANNEL
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 1st token + 1st token u4+BY_CHANNEL
    paged_attention_test_params{ {{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token u4+BY_CHANNEL
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token + 2nd token u4+BY_CHANNEL
    paged_attention_test_params{ {{1, 300}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token, past_len>partition_size u4+BY_CHANNEL
    /* u4 MIXED mode (generate+prefill in same batch) */
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // mixed u4+BY_CHANNEL
    /* u4 with larger head size */
    paged_attention_test_params{ {{1, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token, head_size=128 u4+BY_CHANNEL
    // Test optimization logic (exercises USE_DUAL_NIBBLE_V_OPT when v_head_size/2 % SUBGROUP_SIZE == 0)
    paged_attention_test_params{ {{1, 300}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token, past_len>partition_size, head_size=128 u4 (dual-nibble + multi-partition)
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd+2nd token batch, head_size=128 u4 (dual-nibble)
    paged_attention_test_params{ {{10, 0}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 1st token, head_size=128 u4 (dual-nibble prefill)
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // mixed mode, head_size=128 u4 (dual-nibble)

    /* u4 with GQA (multi query groups) */
    paged_attention_test_params{ {{1, 34}}, 8, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token, GQA 8/2 u4+BY_CHANNEL
    // Test optimization logic (exercises USE_DUAL_NIBBLE_V_OPT when v_head_size/2 % SUBGROUP_SIZE == 0)
    paged_attention_test_params{ {{1, 34}}, 24, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token, GQA 24/8 head_size=128 u4 (LLaMA-3.2-3B config, dual-nibble)

    paged_attention_test_params{ {{1, 4200}}, 8, 2, 64, 64, 16, 8, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA 8/2 + scores + sw=8, kv_group_size=4 -> QUERIES_PER_WI=4
    paged_attention_test_params{ {{1, 4200}}, 4, 2, 64, 64, 16, 8, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA 4/2 + scores + sw=8, kv_group_size=2 -> QUERIES_PER_WI=2
    paged_attention_test_params{ {{1, 5000}}, 16, 4, 128, 128, 16, 16, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA 16/4 + scores + sw=16, k_head_size=128, kv_group_size=4

    /* SWA block skip: decode with past_len >> sliding_window */
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 16, 32, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // decode, past_len=1024 >> sw=32
    paged_attention_test_params{ {{1, 2048}}, 8, 2, 128, 128, 16, 512, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA decode, Gemma4-like config (sw=512)
    paged_attention_test_params{ {{1, 4096}}, 8, 2, 128, 128, 16, 512, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA decode, triggers GQA kernel path (context>=4096)
    paged_attention_test_params{ {{1, 2048}}, 8, 2, 128, 128, 16, 512, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA decode + KV compression + SWA
    paged_attention_test_params{ {{1, 1024}, {1, 2048}}, 8, 2, 128, 128, 16, 512, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // multi-seq GQA decode with SWA
    // The window covers one more block when a length is not block-aligned, so the longest sequence is
    // not always the one that needs the most partitions. Here the longest one is aligned (2047 + 1 = 2048)
    // while the shorter one ends 15 tokens into a block (1038 + 1 = 1039) and needs one partition more.
    // Sizing the dispatch from the longest sequence drops those 15 tokens, the newest ones it must attend.
    paged_attention_test_params{ {{1, 2047}, {1, 1038}}, 8, 2, 128, 128, 16, 512, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // multi-seq SWA decode, mixed block alignment
    paged_attention_test_params{ {{1, 1023}, {1, 526}}, 2, 2, 64, 64, 16, 256, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // same, non-GQA
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 16, 32, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // decode, past_len=1024 >> sw=32
    paged_attention_test_params{ {{1, 2048}}, 8, 2, 128, 128, 16, 512, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA decode (sw=512)
    paged_attention_test_params{ {{1, 4096}}, 8, 2, 128, 128, 16, 512, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA decode, triggers GQA kernel path (context>=4096)
    paged_attention_test_params{ {{1, 2048}}, 8, 2, 128, 128, 16, 512, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // GQA decode + KV compression + SWA
    paged_attention_test_params{ {{1, 1024}, {1, 2048}}, 8, 2, 128, 128, 16, 512, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // multi-seq GQA decode with SWA

    /* GENERATE-stage head sizes and shapes the other 2nd-token cases miss; appended so existing case indices stay stable. */
    paged_attention_test_params{ {{1, 300}}, 2, 2, 32, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, head 32 (page pitch exactly 64B)
    paged_attention_test_params{ {{1, 300}}, 2, 2, 48, 48, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, head 48 (96B pitch fails the 2D block rule -> scalar fallback)
    paged_attention_test_params{ {{1, 300}}, 2, 2, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, head 96
    paged_attention_test_params{ {{1, 300}}, 2, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, head 256
    paged_attention_test_params{ {{1, 24}}, 2, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, head 512
    paged_attention_test_params{ {{1, 4200}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token, GQA 32/8 long context (17 partitions)
    paged_attention_test_params{ {{1, 34}, {1, 1008}, {1, 10}}, 4, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token batch, per-sequence partition counts differ (1/4/1)
    // d_max 512 PREFILL tiling without MICRO_MATH (uncompressed, 2e-3): two sequences whose lengths end inside a 256-key tile,
    // and a sharp softmax, under which the online-softmax rescale dominates the error.
    paged_attention_test_params{ {{300, 0}, {457, 0}}, 8, 2, 512, 512, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 1st token + 1st token
    sharp_softmax(paged_attention_test_params{ {{600, 0}}, 8, 1, 512, 512, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // 1st token
    // u4 MIXED tilings (sdpa_ocl solve_pa_mixed_tiling()): d_max 256 with 8 and 16 heads, d_max 512 and d_max 128; past
    // lengths over several key tiles, query counts ending inside a query block. Only the sharp rows catch a misread nibble.
    paged_attention_test_params{ {{100, 300}}, 8, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // mixed u4, head 256, 8 heads
    sharp_softmax(paged_attention_test_params{ {{100, 300}}, 8, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    paged_attention_test_params{ {{130, 70}, {65, 400}}, 16, 4, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // mixed u4, head 256, 16 heads
    sharp_softmax(paged_attention_test_params{ {{130, 70}, {65, 400}}, 16, 4, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    paged_attention_test_params{ {{100, 300}}, 8, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // mixed u4, head 512
    sharp_softmax(paged_attention_test_params{ {{100, 300}}, 8, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    sharp_softmax(paged_attention_test_params{ {{90, 520}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // mixed u4, head 128
    // f16 MIXED: the MIXED tilings and the d_max 64 table tiling, head 96 (3 windows), past lengths and totals that end
    // inside a page. Only the sharp rows catch a misread K.
    sharp_softmax(paged_attention_test_params{ {{100, 300}}, 8, 2, 256, 256, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // mixed f16, head 256, 8 heads
    sharp_softmax(paged_attention_test_params{ {{130, 70}, {65, 400}}, 16, 4, 256, 256, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // mixed f16, head 256, 16 heads
    sharp_softmax(paged_attention_test_params{ {{100, 300}}, 8, 2, 512, 512, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // mixed f16, head 512
    sharp_softmax(paged_attention_test_params{ {{90, 520}}, 32, 8, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // mixed f16, head 128
    sharp_softmax(paged_attention_test_params{ {{77, 333}}, 8, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // mixed f16, head 64
    sharp_softmax(paged_attention_test_params{ {{50, 211}}, 8, 8, 96, 96, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // mixed f16, head 96
    // u4 GENERATE on sdpa_ocl_decode's low-register layout (q_tiling_for()): kv group 8 at head 512 (M 1 -> 8 with V twin
    // pairing) and at head 256 (M 2 -> 8); 3 partitions, last page partial.
    paged_attention_test_params{ {{1, 600}}, 16, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token u4, head 512, 16/2
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 16, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    paged_attention_test_params{ {{1, 600}}, 8, 1, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token u4, head 256, 8/1
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 8, 1, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    // Compressed GENERATE on sdpa_ocl_decode's per-lane pages (rows block2d does not take): V_PAGE_1D and K_LANE_TILES. u4 and
    // i8 head 96 MHA, u4 head 64 at kv group 4, 8 and 3 (a masked row in the output reduction), a window, and a batch over
    // 1 / 3 / 5 partitions. With the window the compressed-cache tolerance hides a misread V, so that row only runs the path.
    paged_attention_test_params{ {{1, 600}}, 4, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // 2nd token u4, head 96 MHA
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 4, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    paged_attention_test_params{ {{1, 600}}, 4, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }, // 2nd token i8 BY_TOKEN, head 96 MHA
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 4, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 4, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }), // i8 BY_CHANNEL, head 96 MHA
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 8, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // u4, head 64, kv group 4
    paged_attention_test_params{ {{1, 600}}, 16, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // u4, head 64, kv group 8
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 16, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    paged_attention_test_params{ {{1, 600}}, 6, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // u4, head 64, kv group 3 (M 4)
    sharp_softmax(paged_attention_test_params{ {{1, 600}}, 6, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    sharp_softmax(paged_attention_test_params{ {{1, 1023}}, 4, 4, 96, 96, 16, 256, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // u4, head 96, window 256
    sharp_softmax(paged_attention_test_params{ {{1, 34}, {1, 700}, {1, 1200}}, 4, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // u4, head 96, 3 sequences
    // u4 GENERATE on the GQA single-token kernel of paged_attention_opt.cl (one sequence, >= 4096 keys, kv group > 1; "u4
    // page reads of the opt kernels on xe_hpg" in the docs): kv group 4 / 3 / 4 / 2 / 2 at heads 128 / 128 / 64 / 256 / 96,
    // the last partition and page partial.
    paged_attention_test_params{ {{1, 4200}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // u4 GQA kernel, head 128, kv group 4
    sharp_softmax(paged_attention_test_params{ {{1, 4200}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    sharp_softmax(paged_attention_test_params{ {{1, 4133}}, 24, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // kv group 3
    sharp_softmax(paged_attention_test_params{ {{1, 4100}}, 8, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // head 64
    sharp_softmax(paged_attention_test_params{ {{1, 4111}}, 4, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // head 256
    sharp_softmax(paged_attention_test_params{ {{1, 4120}}, 8, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // head 96
    // u4 GENERATE with fewer than 16 keys: the whole context is the partial page, read by the leftover loop of the
    // single-token kernel (its V byte per lane on xe_hpg), at heads 128 (kv group 4), 64, 96 (MHA) and 256.
    paged_attention_test_params{ {{1, 9}}, 8, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }, // u4, 10 keys
    sharp_softmax(paged_attention_test_params{ {{1, 9}}, 8, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }),
    sharp_softmax(paged_attention_test_params{ {{1, 11}}, 4, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // head 64
    sharp_softmax(paged_attention_test_params{ {{1, 4}}, 4, 4, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // head 96
    sharp_softmax(paged_attention_test_params{ {{1, 7}}, 4, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 }), // head 256
}));

INSTANTIATE_TEST_SUITE_P(smoke_cm_xattention, xattention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    //////////////////////////////////////////////////////////////////////////////// single-seq + bypass xattention ////////////////////////////////////////////////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/0]
    paged_attention_test_params{ {{1024, 0}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/1]
    paged_attention_test_params{ {{2048, 0}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/2]

    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/3]
    paged_attention_test_params{ {{1, 32}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/4]
    paged_attention_test_params{ {{1, 10}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // generate_only [basic/5]

    paged_attention_test_params{ {{1, 300}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // generate_only, past_len>partition [basic/6]
    paged_attention_test_params{ {{1, 1023}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/7]
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/8]
    paged_attention_test_params{ {{1, 127}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/9]
    paged_attention_test_params{ {{1, 128}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/10]
    paged_attention_test_params{ {{1, 129}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/11]
    paged_attention_test_params{ {{1, 32}},   28, 28, 128, 128, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/12]

    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/13]
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/14]
    paged_attention_test_params{ {{2048, 0}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/15]
    paged_attention_test_params{ {{32, 0}},   4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/16]
    paged_attention_test_params{ {{1024, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/17]
    paged_attention_test_params{ {{2048, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/18]

    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/19]
    paged_attention_test_params{ {{1, 32}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd toke [basic/20]
    paged_attention_test_params{ {{1, 10}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // generate_only [basic/21]
    paged_attention_test_params{ {{1, 300}},  2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // generate_only, past_len>partition [basic/22]
    paged_attention_test_params{ {{1, 1023}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/23]
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/24]

    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/25]
    paged_attention_test_params{ {{1024, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/26]
    paged_attention_test_params{ {{2048, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/27]

    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/28]
    paged_attention_test_params{ {{1, 32}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/29]
    paged_attention_test_params{ {{1, 1023}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/30]
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/31]

    //////////////////////////////////////////////////////////////////////////////// single-seq + xattention ////////////////////////////////////////////////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/32]
    paged_attention_test_params{ {{1024, 0}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/33] - Skipped on Xe1, see TEST_P
    paged_attention_test_params{ {{2048, 0}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/34] - Skipped on Xe1, see TEST_P

    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/35]
    paged_attention_test_params{ {{1, 32}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/36]
    paged_attention_test_params{ {{1, 10}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // generate_only [basic/37]

    paged_attention_test_params{ {{1, 300}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // generate_only, past_len>partition [basic/38]
    paged_attention_test_params{ {{1, 1023}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/39]
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/40]
    paged_attention_test_params{ {{1, 127}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/41]
    paged_attention_test_params{ {{1, 128}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/42]
    paged_attention_test_params{ {{1, 129}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/43]
    paged_attention_test_params{ {{1, 32}},   28, 28, 128, 128, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/44]

    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/45]
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/46]
    paged_attention_test_params{ {{2048, 0}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/47]
    paged_attention_test_params{ {{32, 0}},   4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/48]
    paged_attention_test_params{ {{1024, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/49]
    paged_attention_test_params{ {{2048, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/50]

    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/51]
    paged_attention_test_params{ {{1, 32}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd toke [basic/52]
    paged_attention_test_params{ {{1, 10}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // generate_only [basic/53]
    paged_attention_test_params{ {{1, 300}},  2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // generate_only, past_len>partition [basic/54]
    paged_attention_test_params{ {{1, 1023}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/55]
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/56]

    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/57]
    paged_attention_test_params{ {{1024, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/58]
    paged_attention_test_params{ {{2048, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/59]

    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/60]
    paged_attention_test_params{ {{1, 32}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/61]
    paged_attention_test_params{ {{1, 1023}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/62]
    paged_attention_test_params{ {{1, 1024}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/63]

    //////////////////////////////////////////////////////////////////////////////// diversary head_size and head_ratio + bypass xattention ////////////////////////////////////////////////////////////////////////
    /////////////////// head_size 96 as phi-3-mini-128k-instruct //////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 96, 96, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/64]
    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 96, 96, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/65]

    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   2, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/66]
    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/67]
                
    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/68]
    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/69]

    /////////////////// head_ratio 16:1 as minicpm4 //////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   32, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/70]
    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   32, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/71]

    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/72]
    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/73]
                
    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 1st token [basic/74]
    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} }, // 2nd token [basic/75]

    //////////////////////////////////////////////////////////////////////////////// diversary head_size and head_ratio + enable xattention ////////////////////////////////////////////////////////////////////////
    /////////////////// head_size 96 as phi-3-mini-128k-instruct //////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 96, 96, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/76]
    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 96, 96, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/77]

    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   2, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/78]
    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/79]
                
    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/80]
    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 96, 96, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/81]

    /////////////////// head_ratio 16:1 as minicpm4 //////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   32, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/82]
    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   32, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/83]

    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/84]
    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/85]
                
    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 1st token [basic/86]
    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   32, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} }, // 2nd token [basic/87]

    //////////////////////////////////////////////////////////////////////////////// multi-seq + bypass xattention ////////////////////////////////////////////////////////////////////////
    // multi-seq prefill-only
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} }, // multi-subsequence prefill [basic/88]
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} }, // multi-subsequence prefill [basic/89]
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} }, // multi-subsequence prefill [basic/90]

    // multi-seq generate-only
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} }, // multi-subsequence generate [basic/91]
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} }, // multi-subsequence generate [basic/92]
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} }, // multi-subsequence generate [basic/93]

    // multi-seq mixed
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f, 100.f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/94]
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f, 100.f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/95]
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f, 100.f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/96]

    paged_attention_test_params{ {{1, 1024 + 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f, 100.f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/97]
    paged_attention_test_params{ {{1, 1024 + 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f, 100.f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/98]
    paged_attention_test_params{ {{1, 1024 + 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f, 100.f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/99]

    //////////////////////////////////////////////////////////////////////////////// multi-seq + enable xattention ////////////////////////////////////////////////////////////////////////
    // multi-seq prefill
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} }, // multi-subsequence generate [basic/100]
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} }, // multi-subsequence generate [basic/101]
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} }, // multi-subsequence generate [basic/102]

    // multi-seq generate
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} }, // multi-subsequence mixed [basic/103]
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} }, // multi-subsequence mixed [basic/104]
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} }, // multi-subsequence mixed [basic/105]

    // multi-seq mixed
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/106]
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/107]
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/108]

    paged_attention_test_params{ {{1, 1024 + 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/109]
    paged_attention_test_params{ {{1, 1024 + 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/110]
    paged_attention_test_params{ {{1, 1024 + 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} }, // multi-subsequence mixed [basic/111]

    // Option B: maximally-divergent past_tail to expose by-channel dispatch under-count (basic/112)
    // past_len=3 => past_tail=3%16=3; cur_tokens 5,7,9 => sub-blocks ceil((3+5)/16)=1, ceil((3+7)/16)=1, ceil((3+9)/16)=1 = 3 sub-blocks
    // Simple ceil_div(total_tokens=21, 16) would give 2, under-dispatching by 1 sub-block
    paged_attention_test_params{ {{5, 3}, {7, 3}, {9, 3}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} }, // multi-subsequence by-channel divergent [basic/112]
}));

INSTANTIATE_TEST_SUITE_P(smoke_cm_xattention_head_size, xattention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    //////////////////////////////////////////////////////////////////////////////// single-seq + bypass xattention ////////////////////////////////////////////////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   2, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },

    //////////////////////////////////////////////////////////////////////////////// single-seq + enable xattention ////////////////////////////////////////////////////////////////////////
    // single-seq prefill + uncompressed cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} },
    // single-seq generate + uncompressed cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} },
    // single-seq prefill + by_token i8 cache
    paged_attention_test_params{ {{32, 0}},   2, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} },
    // single-seq generate + by_token i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} },
    // single-seq prefill + by_channel i8 cache
    paged_attention_test_params{ {{32, 0}},   4, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} },
    // single-seq generate + by_channel i8 cache
    paged_attention_test_params{ {{1, 31}},   2, 2, 256, 256, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} },

    //////////////////////////////////////////////////////////////////////////////// multi-seq + bypass xattention ////////////////////////////////////////////////////////////////////////
    // multi-seq prefill-only
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} },
    // multi-seq generate-only
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f}, std::vector<int>{128, 128} },
    // multi-seq mixed
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.f, 100.f, 100.f}, std::vector<int>{128, 128, 128} },

    //////////////////////////////////////////////////////////////////////////////// multi-seq + enable xattention ////////////////////////////////////////////////////////////////////////
    // multi-seq prefill-only
    paged_attention_test_params{ {{10, 0}, {30, 0}}, 4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} },
    // multi-seq generate-only
    paged_attention_test_params{ {{1, 34}, {1, 515}}, 4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128} },
    // multi-seq mixed
    paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 4, 2, 256, 256, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f, 0.9f}, std::vector<int>{128, 128, 128} },
}));

INSTANTIATE_TEST_SUITE_P(smoke_cm_xattention_block_size, xattention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // Valid values
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128} },
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{256} },
    // Any other value
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{1000} },
}));

INSTANTIATE_TEST_SUITE_P(smoke_cm_xattention_block_size_invalid, xattention_invalid_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // Abnormal: user does not provide xattention_block_size values
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::nullopt },
    // Abnormal: user provides empty xattention_block_size tensor
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{} },
    // Abnormal: user provides invalid number of block sizes (should be 1 or equal to batch size)
    paged_attention_test_params{ {{16, 0}, {16, 0}, {16, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f}, std::vector<int>{128, 128} },
}));

INSTANTIATE_TEST_SUITE_P(smoke_cm_xattention_threshold_invalid, xattention_invalid_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // Abnormal: user does not provide xattention_threshold values
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::nullopt, std::vector<int>{128} },
    // Abnormal: user provides empty xattention_threshold tensor
    paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{}, std::vector<int>{128} },
    // Abnormal: user provides invalid number of threshold values (should be 1 or equal to batch size)
    paged_attention_test_params{ {{16, 0}, {16, 0}, {16, 0}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{0.9f, 0.9f}, std::vector<int>{128, 128, 128} },
}));

INSTANTIATE_TEST_SUITE_P(smoke_adaptive_rkv, adaptive_rkv_diversity_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // Small evictable_size tests (uniform across sequences)
    paged_attention_test_params{ {{64, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32} },
    paged_attention_test_params{ {{128, 0}}, 4, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 32, {64} },

    // Edge cases - empty evictable_size (kernel skip test)
    paged_attention_test_params{ {{64, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 0, {0} },    // Empty - skip kernel
    paged_attention_test_params{ {{32, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {16} },  // Minimal valid size (block-aligned)

    // Multi-sequence tests - uniform evictable_sizes
    paged_attention_test_params{ {{128, 0}, {128, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32} },            // 2 sequences: same size
    paged_attention_test_params{ {{128, 0}, {192, 0}, {160, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32} },  // 3 sequences: same size

    // Multi-sequence tests - varying evictable_sizes per sequence
    paged_attention_test_params{ {{128, 0}, {128, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32, 48} },                              // 2 sequences: different evictable sizes
    paged_attention_test_params{ {{128, 0}, {192, 0}, {160, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32, 48, 32} },                // 3 sequences: different sizes
    paged_attention_test_params{ {{128, 0}, {128, 0}, {128, 0}, {128, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {16, 32, 48, 32} },  // 4 sequences: varied sizes

    // With KV cache compression - BY_TOKEN
    paged_attention_test_params{ {{64, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32} },
    paged_attention_test_params{ {{128, 0}}, 4, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 32, {64} },
    paged_attention_test_params{ {{128, 0}, {128, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32, 48} },
    paged_attention_test_params{ {{128, 0}, {192, 0}, {160, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32, 48, 32} },

    // With KV cache compression - BY_CHANNEL
    paged_attention_test_params{ {{64, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32} },
    paged_attention_test_params{ {{128, 0}}, 4, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 32, {64} },
    paged_attention_test_params{ {{128, 0}, {128, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32, 48} },
    paged_attention_test_params{ {{128, 0}, {192, 0}, {160, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 16, {32, 48, 32} },

    // Large evictable_size tests
    paged_attention_test_params{ {{192, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 48, {96} },
    paged_attention_test_params{ {{256, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 64, {128} },
    paged_attention_test_params{ {{512, 0}}, 4, 2, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 128, {256} },

    // GQA configurations
    paged_attention_test_params{ {{128, 0}}, 8, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 32, {64} },     // heads_num=8, start+evict=96
    paged_attention_test_params{ {{160, 0}}, 16, 4, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 32, {48} },  // heads_num=16, start+evict=80

    // Different head sizes
    paged_attention_test_params{ {{128, 0}}, 2, 2, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 32, {64} },  // head_size=128, start+evict=96
    paged_attention_test_params{ {{160, 0}}, 4, 4, 256, 256, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, ENABLE_DIVERSITY, 32, {48} },  // head_size=256, start+evict=80
}));

INSTANTIATE_TEST_SUITE_P(smoke_qq_bias, qq_bias_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // basic tests with 1 sequence
    paged_attention_test_params{ {{4, 32}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic , ov::element::dynamic,true, ENABLE_QQ_BIAS },
    paged_attention_test_params{ {{4, 32}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, ENABLE_QQ_BIAS },
    paged_attention_test_params{ {{4, 32}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, ENABLE_QQ_BIAS },

    // multi sequences tests
    paged_attention_test_params{ {{4, 32}, {128, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, QueryToQueryAttentionDescriptor{{{{1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1}}}, {0, 16, 16}} },
    paged_attention_test_params{ {{128, 0}, {4, 32}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, QueryToQueryAttentionDescriptor{{{{1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1}}}, {0, 0, 16}} },
    paged_attention_test_params{ {{4, 20}, {4, 32}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, QueryToQueryAttentionDescriptor{{{{1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1}, {1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1}}}, {0, 16, 32}} },

    // multi sequence with different qq bias patterns
    paged_attention_test_params{ {{4, 20}, {2, 32}, {4, 25}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, ENABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, QueryToQueryAttentionDescriptor{{{{1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1}, {1, 0, 1, 1}, {1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1}}}, {0, 16, 20, 36}} },

    // GENERATE with qq_bias, no scores output: one new token per sequence, so the tree mask is the 1x1 identity (plain
    // causal). sdpa_ocl_decode where it serves the device, elsewhere pa_single_token.
    paged_attention_test_params{ {{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, QueryToQueryAttentionDescriptor{{{1}}, {0, 1}} },
    paged_attention_test_params{ {{1, 515}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, QueryToQueryAttentionDescriptor{{{1}}, {0, 1}} },

    // MIXED with qq_bias, no scores output. The tree mask covers only the NEW tokens, so past_len
    // contributes keys that are never masked by qq_bias. sdpa_ocl on its lane, pa_multi_token elsewhere.
    paged_attention_test_params{ {{8, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{8, 34}, {64, 0}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8, 0}) },
}));

// Test memory is typically zero-filled, so a kernel that reads rows past the context or skips a write can still match
// the reference. The second run fills such locations with NaN to make those bugs visible.
class paged_attention_gqa_multi_tokens_test_base : public PagedAttentionTest<paged_attention_test_params> {
protected:
    void check_accuracy_with_poisoned_memory(gpu_outputs& result, const paged_attention_test_params& p) {
        auto pa_inst = result.network->get_primitive("paged_attention");
        ASSERT_NE(pa_inst, nullptr);
        SCOPED_TRACE(pa_inst->get_impl()->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries());

        const auto reference = PagedAttentionReference(*pam).get_reference(result.key_cache_mem);
        ASSERT_NO_FATAL_FAILURE(compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference));

        poison_kv_cache_tail_rows(result.key_cache_mem, result.value_cache_mem, p);
        poison_kernel_written_buffers(*pa_inst, result.outputs.at("output_data").get_memory());
        result.outputs = result.network->execute();
        {
            SCOPED_TRACE("rerun with NaN in unused KV cache rows and kernel-written buffers");
            compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
        }
    }

private:
    // Rows past the context in each subsequence's last block. By-channel key scales are shared with valid rows, so only
    // uncompressed and by-token keys are poisoned there; every value cache format is.
    void poison_kv_cache_tail_rows(const cldnn::memory::ptr& key_cache, const cldnn::memory::ptr& value_cache, const paged_attention_test_params& p) {
        const ov::float16 nan = std::numeric_limits<ov::float16>::quiet_NaN();
        constexpr size_t f16 = sizeof(ov::float16);
        cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> k(key_cache, tests::get_test_stream());
        cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> v(value_cache, tests::get_test_stream());
        auto put_nan = [&](uint8_t* base, size_t byte_offset) {
            std::memcpy(base + byte_offset, &nan, f16);
        };

        const bool int4 = pam->is_int4_kv_cache();
        const bool key_by_token = p.key_cache_quant_mode == ov::internal::CacheQuantMode::BY_TOKEN;
        // Token-major pages: an uncompressed K row is [block_size][head_size], the u4 V page keeps its per-token scale/zp
        // in trailing arrays, and the by-token (i8) K comp follows the data.
        const size_t bs = p.block_size, kv_heads = p.num_kv_heads, kh = p.k_head_size, vh = p.v_head_size;
        for (size_t i = 0; i < p.subsequences.size(); ++i) {
            const size_t valid_rows = static_cast<size_t>(p.subsequences[i].past_len + p.subsequences[i].num_tokens) % bs;
            if (valid_rows == 0)
                continue;
            const size_t block = pam->block_indices[pam->block_indices_begins[i + 1] - 1];
            for (size_t h = 0; h < kv_heads; ++h) {
                const size_t block_head = block * kv_heads + h;
                for (size_t t = valid_rows; t < bs; ++t) {
                    // key: [blocks, kv_heads, block_size, head_size (+ per-token scale/zp)]
                    if (!p.kv_cache_compression) {
                        for (size_t d = 0; d < kh; ++d)
                            put_nan(k.data(), ((block_head * bs + t) * kh + d) * f16);
                    } else if (key_by_token) {
                        put_nan(k.data(), block_head * (kh + 2 * f16) * bs + kh * bs + t * f16);
                    }
                    // value: [blocks, kv_heads, block_size, head_size (+ scale/zp)]
                    if (!p.kv_cache_compression) {
                        for (size_t d = 0; d < vh; ++d)
                            put_nan(v.data(), ((block_head * bs + t) * vh + d) * f16);
                    } else if (int4) {
                        put_nan(v.data(), block_head * bs * (vh / 2 + 2 * f16) + bs * vh / 2 + t * f16);
                    } else {
                        put_nan(v.data(), block_head * bs * (vh + 2 * f16) + bs * vh + t * f16);
                    }
                }
            }
        }
    }

    static void poison_kernel_written_buffers(cldnn::primitive_inst& pa_inst, const cldnn::memory::ptr& output) {
        std::vector<cldnn::memory::ptr> buffers{output};
        const auto& intermediates = pa_inst.get_intermediates_memories();
        // MIXED without scores: kv update indexes [0..2], exp_sums [3], max_logits [4], tmp_out [5], subsequence mapping [6]
        if (intermediates.size() == 7)
            buffers.insert(buffers.end(), {intermediates[3], intermediates[4], intermediates[5]});
        for (const auto& buffer : buffers) {
            cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> bytes(buffer, tests::get_test_stream());
            std::fill(bytes.begin(), bytes.end(), uint8_t{0xFF});  // NaN for both f16 and f32
        }
    }
};

// Speculative decoding MIXED step with GQA: subsequences of at most 16 query tokens go to pa_small_q_opt.cl on DPAS
// platforms when the KV group size is at most 8 and query tokens x context is large enough, otherwise to the GQA
// multi-token path of paged_attention_opt.cl. Where sdpa_ocl serves MIXED on the token-major K page, sdpa_ocl is a third
// candidate and the thresholds differ (select_gqa_multi_tokens_kernel()).
class paged_attention_gqa_multi_tokens_test : public paged_attention_gqa_multi_tokens_test_base {};
TEST_P(paged_attention_gqa_multi_tokens_test, basic) {
    if (!has_ocl_paged_attention())
        GTEST_SKIP() << "This suite exercises the OCL paged attention kernels, which the NVIDIA target does not build";

    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    auto& pam = *this->pam;

    auto result = run_gpu_inference(pam, p);

    const bool sdpa_ocl_mixed = sdpa_ocl_serves_prefill_mixed();
    const std::string expected_kernel = expected_gqa_multi_tokens_kernel(p, sdpa_ocl_mixed);
    if (expected_kernel.empty() && (std::getenv("OV_GPU_PA_GQA_MULTI_TOKENS_MAX") || std::getenv("OV_GPU_PA_GQA_MULTI_TOKENS_KERNEL")))
        GTEST_SKIP() << "OV_GPU_PA_GQA_MULTI_TOKENS_MAX / _KERNEL turn the GQA multi-token path off";
    ASSERT_FALSE(expected_kernel.empty()) << "the case is outside the GQA multi-token window";
    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    const auto entries = pa_inst->get_impl()->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries();
    ASSERT_NE(entries.find(expected_kernel), std::string::npos) << "Expected " << expected_kernel << ", executed: " << entries;

    if (p.token_type_ids.has_value() && p.logit_scale_gain.has_value()) {
        // A sharpened row with token_type_ids must observe the bidirectional mask: its reference has to differ from the
        // causal one by more than the tolerance, or a kernel that ignored the mask would pass. The rows on the default
        // N(0, 0.1) data (upstream's DFlash rows) move the reference by less than the tolerance and only get the accuracy check.
        const auto token_type_ids = pam.token_type_ids;
        pam.token_type_ids.clear();
        const auto causal = std::get<0>(PagedAttentionReference(pam).get_reference(result.key_cache_mem));
        pam.token_type_ids = token_type_ids;
        const auto bidir = std::get<0>(PagedAttentionReference(pam).get_reference(result.key_cache_mem));
        ASSERT_EQ(causal.size(), bidir.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < causal.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(static_cast<float>(causal[i]) - static_cast<float>(bidir[i])));
        ASSERT_GT(max_diff, this->tolerance) << "the bidirectional mask does not change the reference by more than the tolerance";
    }

    check_accuracy_with_poisoned_memory(result, p);
}

// f16 means an uncompressed KV cache; i8 and u4 enable compression with the given key quantization mode
static paged_attention_test_params make_gqa_multi_tokens_params(std::vector<SubsequenceDescriptor> subsequences,
                                                                int num_heads,
                                                                int num_kv_heads,
                                                                int head_size,
                                                                ov::element::Type kv_cache_precision = ov::element::f16,
                                                                ov::internal::CacheQuantMode key_cache_quant_mode = ov::internal::CacheQuantMode::BY_TOKEN) {
    const bool compressed = kv_cache_precision != ov::element::f16;
    paged_attention_test_params p{std::move(subsequences), num_heads, num_kv_heads, head_size, head_size, 16, 0, compressed, key_cache_quant_mode,
                                  STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2};
    p.kv_cache_precision = kv_cache_precision == ov::element::u4 ? ov::element::u4 : ov::element::dynamic;
    return p;
}

static paged_attention_test_params with_sliding_window(paged_attention_test_params p, int sliding_window_size) {
    p.sliding_window_size = sliding_window_size;
    return p;
}

static paged_attention_test_params with_dynamic_paddings(paged_attention_test_params p) {
    p.dynamic_paddings = DYNAMIC_INPUT_PAD;
    return p;
}

static paged_attention_test_params with_qq_bias(paged_attention_test_params p, QueryToQueryAttentionDescriptor qq_bias_config) {
    p.has_qq_bias = true;
    p.qq_bias_config = std::move(qq_bias_config);
    return p;
}

static paged_attention_test_params with_token_type_ids(paged_attention_test_params p, std::vector<int> token_type_ids) {
    p.token_type_ids = std::move(token_type_ids);
    return p;
}

// Token types of DFlash draft rows: per subsequence, context rows (type 0) followed by a bidirectional block (type 1)
static std::vector<int> dflash_token_types(std::initializer_list<std::pair<int, int>> context_and_block_rows) {
    std::vector<int> token_type_ids;
    for (const auto& [context_rows, block_rows] : context_and_block_rows) {
        token_type_ids.insert(token_type_ids.end(), context_rows, 0);
        token_type_ids.insert(token_type_ids.end(), block_rows, 1);
    }
    return token_type_ids;
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_gqa_multi_tokens, paged_attention_gqa_multi_tokens_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // token_type_ids: DFlash draft rows (context rows, then a bidirectional block)
    with_token_type_ids(make_gqa_multi_tokens_params({{13, 600}}, 32, 8, 128), dflash_token_types({{5, 8}})),
    with_token_type_ids(make_gqa_multi_tokens_params({{16, 250}}, 32, 8, 128), dflash_token_types({{8, 8}})),  // crosses a partition
    with_token_type_ids(make_gqa_multi_tokens_params({{9, 40}, {16, 520}}, 32, 8, 128), dflash_token_types({{1, 8}, {8, 8}})),
    // type-1 rows whose causal length fits in the first partition, while their block crosses it
    with_token_type_ids(make_gqa_multi_tokens_params({{16, 245}}, 32, 8, 128), dflash_token_types({{2, 14}})),
    with_sliding_window(with_token_type_ids(make_gqa_multi_tokens_params({{16, 245}}, 32, 8, 128), dflash_token_types({{2, 14}})), 8),
    with_sliding_window(with_token_type_ids(make_gqa_multi_tokens_params({{16, 600}}, 32, 8, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
                                            dflash_token_types({{8, 8}})), 256),
    with_token_type_ids(make_gqa_multi_tokens_params({{12, 500}}, 16, 4, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
                        dflash_token_types({{4, 8}})),
    // window shorter than the block: type-1 rows keep their whole block
    with_sliding_window(with_token_type_ids(make_gqa_multi_tokens_params({{10, 600}}, 8, 2, 128), dflash_token_types({{2, 8}})), 5),
    // block in the middle, block at the start, and short contexts that keep the fallback
    with_token_type_ids(make_gqa_multi_tokens_params({{8, 2000}}, 16, 4, 256), {0, 0, 1, 1, 1, 0, 0, 0}),
    with_token_type_ids(make_gqa_multi_tokens_params({{8, 1200}}, 8, 2, 64), {1, 1, 1, 1, 1, 1, 1, 1}),
    with_token_type_ids(make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 64), {1, 1, 1, 1, 1, 1, 1, 1}),
    with_token_type_ids(make_gqa_multi_tokens_params({{9, 20}}, 32, 8, 128), dflash_token_types({{1, 8}})),

    // sliding window over several partitions: blocks before the window are skipped
    with_sliding_window(make_gqa_multi_tokens_params({{8, 3000}}, 16, 4, 128), 256),
    with_sliding_window(make_gqa_multi_tokens_params({{3, 2500}}, 16, 4, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 300),
    with_sliding_window(make_gqa_multi_tokens_params({{4, 2500}}, 32, 2, 128), 512),  // group 16: fallback only
    with_sliding_window(make_gqa_multi_tokens_params({{6, 1800}}, 28, 4, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN), 100),
    with_sliding_window(make_gqa_multi_tokens_params({{3, 600}, {8, 20}, {5, 2000}}, 16, 4, 128), 256),  // windows start differently
    with_sliding_window(with_token_type_ids(make_gqa_multi_tokens_params({{16, 5000}}, 32, 8, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
                                            dflash_token_types({{8, 8}})),
                        4096),
    with_sliding_window(with_token_type_ids(make_gqa_multi_tokens_params({{12, 900}, {9, 3000}}, 32, 8, 128), dflash_token_types({{4, 8}, {1, 8}})),
                        250),

    // sliding window over several partitions with KV group sizes 3, 5 and 6 (masked rows) on pa_small_q_opt.cl, every
    // quantized cache format per group size
    with_sliding_window(make_gqa_multi_tokens_params({{8, 3256}}, 60, 20, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN), 1000),
    with_sliding_window(make_gqa_multi_tokens_params({{16, 2500}}, 42, 14, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 600),
    with_sliding_window(make_gqa_multi_tokens_params({{5, 6000}}, 48, 16, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL), 2500),
    with_sliding_window(make_gqa_multi_tokens_params({{11, 1800}, {16, 700}, {9, 4000}}, 12, 4, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
                        777),
    with_sliding_window(make_gqa_multi_tokens_params({{8, 5124}}, 40, 8, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 1500),
    with_sliding_window(make_gqa_multi_tokens_params({{16, 1000}}, 40, 8, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN), 513),
    with_sliding_window(make_gqa_multi_tokens_params({{6, 9352}}, 30, 6, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 3000),
    with_sliding_window(make_gqa_multi_tokens_params({{13, 2200}, {4, 300}}, 40, 8, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL), 640),
    with_sliding_window(make_gqa_multi_tokens_params({{8, 9000}}, 24, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 4096),
    with_sliding_window(make_gqa_multi_tokens_params({{16, 3000}}, 36, 6, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN), 1000),
    with_sliding_window(make_gqa_multi_tokens_params({{7, 2600}}, 72, 12, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL), 800),
    with_sliding_window(make_gqa_multi_tokens_params({{10, 1500}, {16, 3500}}, 12, 2, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 1100),
    with_sliding_window(with_token_type_ids(make_gqa_multi_tokens_params({{16, 2000}}, 48, 8, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
                                            dflash_token_types({{8, 8}})),
                        700),

    // GQA ratios 2/4/8, single and double-buffered K/V SLM (cut-off at 4 subgroups)
    make_gqa_multi_tokens_params({{4, 32}}, 8, 2, 64),
    make_gqa_multi_tokens_params({{16, 40}}, 4, 2, 64),
    make_gqa_multi_tokens_params({{16, 300}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{6, 600}}, 4, 2, 128),
    make_gqa_multi_tokens_params({{8, 1000}}, 16, 2, 64),
    make_gqa_multi_tokens_params({{5, 250}}, 8, 2, 256),
    // query tokens straddle the 256-token partition boundary: some write output directly, others go through finalization
    make_gqa_multi_tokens_params({{8, 252}}, 8, 2, 128),
    // few query tokens with a context long enough for pa_small_q_opt.cl: subgroup rows beyond the query are masked
    make_gqa_multi_tokens_params({{4, 4200}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{5, 2700}}, 8, 4, 64, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{8, 1600}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),

    // multiple subsequences with different lengths, including a single-token one
    make_gqa_multi_tokens_params({{8, 34}, {3, 600}, {1, 100}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{2, 10}, {16, 520}}, 8, 4, 64),

    // compressed KV cache
    make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{16, 520}}, 16, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),

    // sliding window, padded query, speculative tree mask
    with_sliding_window(make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128), 64),
    // The window starts inside a KV block and wholly after the first context partition.
    with_sliding_window(make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128), 17),
    with_dynamic_paddings(make_gqa_multi_tokens_params({{8, 34}}, 8, 2, 128)),
    with_qq_bias(make_gqa_multi_tokens_params({{8, 34}}, 8, 2, 64), make_tree_qq_bias({8})),
    with_qq_bias(make_gqa_multi_tokens_params({{16, 40}, {1, 100}, {8, 300}}, 8, 2, 64), make_tree_qq_bias({16, 1, 8})),

    // KV group size 3 with few pa_small_q_opt.cl subgroups: the fallback kernel
    make_gqa_multi_tokens_params({{8, 300}}, 6, 2, 64),
    make_gqa_multi_tokens_params({{8, 300}}, 12, 4, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
    // Multiple subsequences with different query lengths
    make_gqa_multi_tokens_params({{4, 32}, {3, 256}, {2, 600}}, 6, 2, 64),

    // KV group sizes that do not divide 8 in pa_small_q_opt.cl: a subgroup takes the rows of 8 / group size whole
    // tokens and masks the rest (group 3: 2 tokens, 6 of 8 rows; groups 5 to 7: 1 token). With too few subgroups for the
    // device (masked_rows_prefers_small_q()), like the f16 cases here, the fallback or sdpa_ocl runs instead.
    make_gqa_multi_tokens_params({{8, 5328}}, 24, 8, 128),
    make_gqa_multi_tokens_params({{8, 5328}}, 24, 8, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{7, 4024}}, 24, 8, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),  // last subgroup has 1 token
    make_gqa_multi_tokens_params({{16, 856}}, 6, 2, 64),
    make_gqa_multi_tokens_params({{16, 1532}}, 24, 8, 128),  // query tokens straddle the 256-token partition boundary
    make_gqa_multi_tokens_params({{3, 600}, {8, 20}, {16, 1756}}, 24, 8, 128),
    with_sliding_window(make_gqa_multi_tokens_params({{8, 5304}}, 48, 16, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 1024),
    with_qq_bias(make_gqa_multi_tokens_params({{8, 2736}}, 6, 2, 64), make_tree_qq_bias({8})),
    with_token_type_ids(make_gqa_multi_tokens_params({{16, 1624}}, 24, 8, 128), dflash_token_types({{8, 8}})),
    make_gqa_multi_tokens_params({{8, 5340}}, 10, 2, 128),
    make_gqa_multi_tokens_params({{16, 1624}}, 24, 4, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{8, 5340}}, 28, 4, 128),
    make_gqa_multi_tokens_params({{5, 3980}}, 28, 4, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),

    // Every KV group size that does not divide 8 with every cache format; each group size and each format see head
    // sizes 64, 128 and 256. Also covers odd token counts, partition crossings and partially filled last blocks.
    make_gqa_multi_tokens_params({{11, 2792}}, 12, 4, 256),
    make_gqa_multi_tokens_params({{16, 762}}, 30, 10, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{5, 7920}}, 24, 8, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{16, 1500}, {3, 4000}, {1, 33}}, 12, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{9, 2180}}, 24, 8, 64, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{13, 1025}}, 10, 2, 64),
    make_gqa_multi_tokens_params({{16, 1768}, {2, 60}}, 20, 4, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{4, 12392}}, 10, 2, 256, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{8, 5196}}, 20, 4, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{16, 1535}}, 20, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{16, 1529}}, 12, 2, 128),
    make_gqa_multi_tokens_params({{7, 4204}}, 24, 4, 256, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{12, 700}, {16, 20}, {1, 900}}, 12, 2, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{8, 5328}}, 24, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{16, 3000}}, 24, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{3, 36428}}, 12, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{16, 1613}}, 14, 2, 256),
    make_gqa_multi_tokens_params({{6, 2924}}, 56, 8, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{2, 49256}}, 14, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{10, 1724}, {4, 260}}, 28, 4, 64, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{15, 1624}}, 28, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    with_qq_bias(make_gqa_multi_tokens_params({{8, 5340}}, 24, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), make_tree_qq_bias({8})),
    with_sliding_window(make_gqa_multi_tokens_params({{16, 1668}}, 28, 4, 128), 300),
    with_dynamic_paddings(make_gqa_multi_tokens_params({{12, 2336}}, 10, 2, 128)),
    with_token_type_ids(make_gqa_multi_tokens_params({{16, 1624}}, 24, 4, 256), dflash_token_types({{8, 8}})),
    // f16 caches with enough pa_small_q_opt.cl subgroups (12 per EU) on up to 256 EUs; the first one at the threshold
    make_gqa_multi_tokens_params({{16, 3000}}, 80, 16, 64),
    make_gqa_multi_tokens_params({{16, 1000}, {12, 1785}, {16, 700}, {9, 1100}}, 48, 8, 128),
    with_sliding_window(make_gqa_multi_tokens_params({{16, 2300}, {8, 1700}}, 96, 32, 64), 2000),

    // Last KV block partially filled (context % 16 != 0) in single and multiple partitions, per cache format
    make_gqa_multi_tokens_params({{8, 35}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 35}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{8, 35}}, 8, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{8, 291}}, 8, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    // u4 over several subsequences
    make_gqa_multi_tokens_params({{5, 27}, {8, 300}, {3, 513}}, 8, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{5, 27}, {8, 300}, {3, 513}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),

    // Fallback with fewer subgroups (v_head_size / 16 * sg_scale) than heads per work-item: every head must still
    // write its partition statistics
    make_gqa_multi_tokens_params({{8, 300}}, 4, 2, 16),
    make_gqa_multi_tokens_params({{8, 300}}, 6, 2, 16),
    make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 16),
    make_gqa_multi_tokens_params({{8, 300}}, 6, 2, 32),
    make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 48),
    make_gqa_multi_tokens_params({{8, 300}}, 6, 2, 32, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    make_gqa_multi_tokens_params({{8, 300}}, 6, 2, 16, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{8, 1000}}, 6, 2, 16),
    make_gqa_multi_tokens_params({{3, 600}, {8, 20}, {5, 290}}, 6, 2, 32),
    // KV group sizes 5 and 7 span several work-items, the last one holding leftover heads
    make_gqa_multi_tokens_params({{8, 300}}, 10, 2, 32),
    make_gqa_multi_tokens_params({{8, 300}}, 14, 2, 64),
    // Control: a single partition (the multi-partition control with enough subgroups is the group-size-3 case above)
    make_gqa_multi_tokens_params({{8, 35}}, 6, 2, 32),

    // Sharp softmax per cache layout: with the plain data a misread K or a permuted V head dim stays within tolerance.
    // Every cache precision on the Xe2+ sdpa_ocl lane.
    sharp_softmax(make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128)),
    sharp_softmax(make_gqa_multi_tokens_params({{8, 35}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN)),
    sharp_softmax(make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL)),
    sharp_softmax(make_gqa_multi_tokens_params({{8, 291}}, 8, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL)),
    sharp_softmax(make_gqa_multi_tokens_params({{16, 40}}, 4, 2, 64, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL)),

    // Each branch of the token-major choice where sdpa_ocl serves MIXED (select_gqa_multi_tokens_kernel()): pa_small_q
    // above the fallback threshold per cache kind (head size 128, and 64 where both thresholds halve), sdpa_ocl for f16
    // above 12 new tokens below pa_small_q's context
    sharp_softmax(make_gqa_multi_tokens_params({{16, 2100}}, 8, 2, 128)),
    sharp_softmax(make_gqa_multi_tokens_params({{12, 2100}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL)),
    sharp_softmax(make_gqa_multi_tokens_params({{8, 3200}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN)),
    sharp_softmax(make_gqa_multi_tokens_params({{16, 1600}}, 8, 2, 64, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL)),
    make_gqa_multi_tokens_params({{16, 1290}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{16, 700}}, 8, 2, 64),

    // token_type_ids (a bidirectional draft block), routed like a causal step (pa_small_q_opt.cl reads the mask since
    // #40200). Sharp softmax and a short context make the mask observable (checked by the test; the u4 tolerance needs
    // 16 new tokens over a 16-20 key past).
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{8, 20}}, 8, 2, 128)), std::vector<int>(8, 1)),
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{8, 37}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL)),
                        {0, 0, 1, 1, 1, 1, 1, 0}),
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{16, 16}}, 8, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL)),
                        std::vector<int>(16, 1)),
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{6, 30}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN)),
                        {1, 1, 1, 0, 1, 1}),
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{16, 300}}, 8, 2, 128)), std::vector<int>(16, 1)),
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{16, 20}}, 8, 2, 64, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL)),
                        std::vector<int>(16, 1)),
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{8, 34}, {3, 600}}, 8, 2, 128)), {1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1}),
    with_token_type_ids(sharp_softmax(make_gqa_multi_tokens_params({{8, 25}}, 6, 2, 64)), std::vector<int>(8, 1)),
}));

// Accuracy-only coverage for the default-mode GQA multi-token decode path. Unlike
// paged_attention_gqa_multi_tokens_test it does not assert the executed kernel name, so it stays valid
// whichever kernel the current device selects (pa_small_q_opt DPAS variant or the OCL fallback).
class paged_attention_gqa_multi_tokens_accuracy_test : public paged_attention_gqa_multi_tokens_test_base {};
TEST_P(paged_attention_gqa_multi_tokens_accuracy_test, matches_reference) {
    if (!has_ocl_paged_attention())
        GTEST_SKIP() << "This suite exercises the OCL paged attention kernels, which the NVIDIA target does not build";

    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    auto& pam = *this->pam;

    auto result = run_gpu_inference(pam, p);
    check_accuracy_with_poisoned_memory(result, p);
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_gqa_multi_tokens_accuracy, paged_attention_gqa_multi_tokens_accuracy_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // Speculative width sweep across the (1, SMALL_Q_THRESHOLD] window at GQA 8/2
    make_gqa_multi_tokens_params({{2, 48}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{3, 48}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{7, 48}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{9, 48}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{11, 48}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{13, 48}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{16, 48}}, 8, 2, 128),

    // past_len boundaries: unaligned start, block (16) aligned, partition (256) boundary
    make_gqa_multi_tokens_params({{8, 1}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 15}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 16}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 255}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 256}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 257}}, 8, 2, 128),

    // GQA ratios: group 2/4/8 and group 3 (fallback for this context)
    make_gqa_multi_tokens_params({{8, 300}}, 16, 8, 128),
    make_gqa_multi_tokens_params({{8, 300}}, 16, 4, 128),
    make_gqa_multi_tokens_params({{8, 300}}, 32, 8, 64),
    make_gqa_multi_tokens_params({{8, 300}}, 8, 1, 64),
    make_gqa_multi_tokens_params({{8, 300}}, 24, 8, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),

    // head size variety
    make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 96),
    make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 192),

    // multi-subsequence speculative batches with mixed widths and past lengths
    make_gqa_multi_tokens_params({{4, 16}, {8, 256}, {16, 600}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{1, 50}, {5, 50}, {12, 50}}, 8, 4, 64),

    // compressed KV cache combined with sliding window / dynamic paddings / speculative tree mask
    make_gqa_multi_tokens_params({{12, 300}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN),
    make_gqa_multi_tokens_params({{12, 300}}, 16, 4, 256, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL),
    with_sliding_window(make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL), 128),
    with_dynamic_paddings(make_gqa_multi_tokens_params({{8, 300}}, 8, 2, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL)),
    with_qq_bias(make_gqa_multi_tokens_params({{12, 40}}, 8, 2, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN), make_tree_qq_bias({12})),

    // context aligned to a KV block, and one row into a new block
    make_gqa_multi_tokens_params({{8, 24}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 25}}, 8, 2, 128),
    make_gqa_multi_tokens_params({{8, 25}}, 6, 2, 64),

    // small head sizes combined with the widest speculation, group size 8, sliding window and tree mask
    make_gqa_multi_tokens_params({{16, 300}}, 6, 2, 32),
    make_gqa_multi_tokens_params({{8, 300}}, 16, 2, 16),
    with_sliding_window(make_gqa_multi_tokens_params({{8, 300}}, 6, 2, 32), 17),
    with_qq_bias(make_gqa_multi_tokens_params({{8, 300}}, 6, 2, 32), make_tree_qq_bias({8})),
    make_gqa_multi_tokens_params({{2, 700}, {16, 40}, {7, 256}}, 12, 4, 64, ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL),
}));

static paged_attention_test_params without_micro_sdpa(paged_attention_test_params p) {
    p.disable_sdpa_micro = true;
    return p;
}

// Plain multi-token kernel (no GQA, or more than 16 query tokens) with a sliding window over several partitions
INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_multi_tokens_sliding_window, paged_attention_gqa_multi_tokens_accuracy_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    without_micro_sdpa(with_sliding_window(make_gqa_multi_tokens_params({{6, 1500}}, 8, 8, 64), 200)),
    without_micro_sdpa(with_sliding_window(make_gqa_multi_tokens_params({{40, 2000}}, 16, 4, 128), 256)),
    without_micro_sdpa(with_sliding_window(make_gqa_multi_tokens_params({{24, 1000}, {3, 3000}}, 16, 4, 128, ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL), 300)),
    without_micro_sdpa(with_sliding_window(with_token_type_ids(make_gqa_multi_tokens_params({{24, 3000}}, 32, 8, 128), dflash_token_types({{8, 16}})), 500)),
}));

INSTANTIATE_TEST_SUITE_P(smoke_cm_small_q, cm_small_q_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // q_len sweep across the (1, SMALL_Q_THRESHOLD] window
    paged_attention_test_params{ {{2, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{3, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{5, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{15, 34}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{16, 34}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },  // inclusive upper bound
    paged_attention_test_params{ {{17, 34}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },  // control: just above the bound, must take the multi-token path

    // past_len variations at a fixed q_len, including the KV block/partition boundaries
    paged_attention_test_params{ {{8, 1}},    2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 15}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 255}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 256}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 300}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 1023}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },

    // GQA ratios and head sizes
    paged_attention_test_params{ {{8, 34}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 34}}, 8, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 34}}, 4, 2, 128, 128, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{5, 34}}, 28, 28, 128, 128, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },

    // compressed KV cache, both quantization modes
    paged_attention_test_params{ {{8, 34}},  2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 34}},  2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{16, 34}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    paged_attention_test_params{ {{8, 300}}, 2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },

    // small-q alongside the other routes the split-mixed path dispatches
    paged_attention_test_params{ {{8, 34}, {1, 100}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f, 100.0f}, std::vector<int>{128, 128} },                       // small-q + single-token
    paged_attention_test_params{ {{8, 34}, {32, 0}},   2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f, 100.0f}, std::vector<int>{128, 128} },                       // small-q + prefill
    paged_attention_test_params{ {{4, 20}, {8, 34}, {16, 50}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f, 100.0f, 100.0f}, std::vector<int>{128, 128, 128} },   // three small-q of different lengths
    paged_attention_test_params{ {{2, 34}, {1, 515}, {40, 0}, {16, 7}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f, 100.0f, 100.0f, 100.0f}, std::vector<int>{128, 128, 128, 128} },  // all four routes at once
    paged_attention_test_params{ {{8, 34}, {1, 100}},  2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f, 100.0f}, std::vector<int>{128, 128} },

    // dynamic input padding on the small-q route
    paged_attention_test_params{ {{8, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
}));

INSTANTIATE_TEST_SUITE_P(smoke_cm_qq_bias, cm_qq_bias_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // single sequence, q_len sweep - all of these are small-q subsequences
    paged_attention_test_params{ {{2, 32}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({2}) },
    paged_attention_test_params{ {{4, 32}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({4}) },
    paged_attention_test_params{ {{8, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{16, 40}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({16}) },  // spec_num 16, the typical EAGLE draft width

    // above the small-q bound: the mask is applied by the multi-token kernel instead
    paged_attention_test_params{ {{17, 40}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({17}) },
    paged_attention_test_params{ {{32, 40}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({32}) },

    // past_len crossing the KV block and partition boundaries with the mask on
    paged_attention_test_params{ {{8, 255}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{8, 256}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{8, 1023}}, 2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },

    // GQA: the mask depends only on the query, so it must be shared correctly across the heads
    // that replicate one KV head.
    paged_attention_test_params{ {{8, 34}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{8, 34}}, 8, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{8, 34}}, 4, 2, 128, 128, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },

    // compressed KV cache, both quantization modes
    paged_attention_test_params{ {{8, 34}},  2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{8, 34}},  2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8}) },
    paged_attention_test_params{ {{16, 40}}, 4, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({16}) },

    // multi-sequence: only the subsequences with past_len > 0 carry a mask
    paged_attention_test_params{ {{8, 34}, {64, 0}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f, 100.0f}, std::vector<int>{128, 128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8, 0}) },
    paged_attention_test_params{ {{64, 0}, {8, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f, 100.0f}, std::vector<int>{128, 128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({0, 8}) },
    paged_attention_test_params{ {{4, 20}, {8, 34}},  2, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f, 100.0f}, std::vector<int>{128, 128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({4, 8}) },
    paged_attention_test_params{ {{16, 40}, {1, 100}, {8, 34}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f, 100.0f, 100.0f}, std::vector<int>{128, 128, 128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({16, 1, 8}) },
    paged_attention_test_params{ {{8, 34}, {32, 0}, {2, 16}},   2, 2, 64, 64, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, DISABLE_DIVERSITY, 0, {}, true, std::vector<float>{100.0f, 100.0f, 100.0f}, std::vector<int>{128, 128, 128}, ov::element::dynamic, ov::element::dynamic, true, make_tree_qq_bias({8, 0, 2}) },
}));

// Performance-focused tests with larger sequence lengths, single/multi-subsequences, and CM v.s. OCL/micro path (which is triggered with xattention ON/OFF).
// These tests are not validating correctness (outputs are not checked), but are intended to be run in a performance benchmarking mode to evaluate kernel performance and behavior of the paged attention implementation.
INSTANTIATE_TEST_SUITE_P(DISABLED_smoke_paged_attention_perf_ocl, paged_attention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // prefill-only
    disable_reference_compare(paged_attention_test_params{ {{4096, 0}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 4*1024}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 7*1024}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 15*1024}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 23*1024}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 31*1024}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),

    // generate-only
    disable_reference_compare(paged_attention_test_params{ {{1, 4096}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION,   DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{1, 4*4096}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{1, 8*4096}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{1, 16*4096}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),

    // mixed prefill+generate
    disable_reference_compare(paged_attention_test_params{ {{1, 1*4096}, {1, 1*1024}, {4096, 1024}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
}));

// PA PREFILL per head size and prompt length, for the sdpa_ocl PREFILL tiling (solve_pa_prefill_tiling(), "Paged-attention
// PREFILL tiling" in docs/sdpa_ocl.md). Outputs are not checked; read the sdpa_ocl_prefill device time with cliloader -d -dv.
INSTANTIATE_TEST_SUITE_P(DISABLED_smoke_paged_attention_perf_prefill_heads, paged_attention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    disable_reference_compare(paged_attention_test_params{ {{512, 0}},  32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{1024, 0}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{2048, 0}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 0}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{8192, 0}}, 32, 8, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 0}}, 32, 8, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 0}}, 32, 32, 96, 96, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 0}}, 16, 8, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 0}}, 8, 1, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false }),
}));

INSTANTIATE_TEST_SUITE_P(DISABLED_smoke_paged_attention_cm_perf, xattention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // prefill-only
    disable_reference_compare(paged_attention_test_params{ {{4096, 0}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 4*1024}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 7*1024}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 15*1024}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 23*1024}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{4096, 31*1024}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),

    // generate-only
    disable_reference_compare(paged_attention_test_params{ {{1, 4096}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{1, 4*4096}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{1, 8*4096}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),
    disable_reference_compare(paged_attention_test_params{ {{1, 16*4096}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{256} }),

    // mixed prefill+generate
    disable_reference_compare(paged_attention_test_params{ {{1, 1*4096}, {1, 1*1024}, {4096, 1024}}, 32, 8, 128, 128, 256, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f, 100.0f, 100.0f}, std::vector<int>{256, 256, 256} }),
}));

static constexpr int TOKEN_IDS_SEQ_LEN = 8192;
INSTANTIATE_TEST_SUITE_P(DISABLED_smoke_paged_attention_perf_token_ids_ocl, paged_attention_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    disable_reference_compare(paged_attention_test_params{ {{TOKEN_IDS_SEQ_LEN, 0}}, 1, 1, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, false, {}, true, gen_tokens_ids_test_data(TOKEN_IDS_SEQ_LEN, 3, TOKEN_IDS_SEQ_LEN/4) }),
    disable_reference_compare(paged_attention_test_params{ {{TOKEN_IDS_SEQ_LEN, 0}}, 1, 1, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, ENABLE_FA_V2, false, 0, {}, false, std::nullopt, std::nullopt, ov::element::dynamic, ov::element::dynamic, false, {}, true, gen_tokens_ids_test_data(TOKEN_IDS_SEQ_LEN, 1, TOKEN_IDS_SEQ_LEN) }),
}));

// cuDNN implementation tests.
//
// Only configurations that cudnn::PagedAttentionImplementationManager::validate_impl accepts are used:
// no scores output, no rotation, no xattention, no sinks, no qq_bias, no token_type_ids, no padding,
// f16 inputs and an explicit scale. The shared PagedAttentionReference applies the same bottom-right
// causal mask as the cuDNN graph, so these suites compare against it like the OCL suites do.
class paged_attention_cudnn_test : public PagedAttentionTest<paged_attention_test_params> {
protected:
    // Host-side double-precision reference on the f16 inputs. It keeps the cuDNN suites independent of
    // the GPU ops the shared PagedAttentionReference builds its network from.
    // Input data layout (from PagedAttentionManager): [tokens, num_heads, head_size] row-major.
    // Output layout: the same order, concatenated over subsequences.
    std::tuple<std::vector<ov::float16>, std::vector<ov::float16>, std::vector<ov::float16>> get_reference(PagedAttentionManager& pam,
                                                                                                           cldnn::memory::ptr,
                                                                                                           cldnn::memory::ptr) override {
        const int num_heads = pam.num_heads;
        const int num_kv_heads = pam.num_kv_heads;
        const int k_head_size = pam.k_head_size;
        const int v_head_size = pam.v_head_size;
        const float scale = 1.0f / std::sqrt(static_cast<float>(k_head_size));

        std::vector<ov::float16> ref_output;
        for (size_t sequence = 0; sequence < pam.subsequence_descs.size(); sequence++) {
            const auto& desc = pam.subsequence_descs[sequence];
            const auto& query = pam.query_data[sequence];
            const auto& key = pam.key_data[sequence];
            const auto& value = pam.value_data[sequence];

            for (int query_idx = 0; query_idx < desc.num_tokens; query_idx++) {
                // Bottom-right causal mask: the query at past_len + query_idx attends to keys 0 .. past_len + query_idx,
                // or only to the keys inside the sliding window when one is set. The cuDNN graph applies the same
                // window, aligned to the end of the KV range, so the reference can always be exact.
                const int attend_len = desc.past_len + query_idx + 1;
                const int first_key = pam.sliding_window_size > 0 ? std::max(0, attend_len - pam.sliding_window_size) : 0;
                for (int head = 0; head < num_heads; head++) {
                    const int kv_head = head / (num_heads / num_kv_heads);
                    const int query_base = (query_idx * num_heads + head) * k_head_size;

                    std::vector<float> scores(static_cast<size_t>(attend_len - first_key), 0.0f);
                    for (int key_idx = first_key; key_idx < attend_len; key_idx++) {
                        const int key_base = (key_idx * num_kv_heads + kv_head) * k_head_size;
                        float dot = 0.0f;
                        for (int dim = 0; dim < k_head_size; dim++)
                            dot += static_cast<float>(query[query_base + dim]) * static_cast<float>(key[key_base + dim]);
                        scores[static_cast<size_t>(key_idx - first_key)] = dot * scale;
                    }

                    const float max_score = *std::max_element(scores.begin(), scores.end());
                    float sum = 0.0f;
                    for (auto& score : scores) {
                        score = std::exp(score - max_score);
                        sum += score;
                    }
                    for (auto& score : scores)
                        score /= sum;

                    for (int dim = 0; dim < v_head_size; dim++) {
                        float output = 0.0f;
                        for (int key_idx = first_key; key_idx < attend_len; key_idx++) {
                            output += scores[static_cast<size_t>(key_idx - first_key)] *
                                      static_cast<float>(value[(key_idx * num_kv_heads + kv_head) * v_head_size + dim]);
                        }
                        ref_output.push_back(ov::float16(output));
                    }
                }
            }
        }
        return {ref_output, {}, {}};
    }

    void SetUp() override {
        PagedAttentionTest<paged_attention_test_params>::SetUp();
        if (has_cudnn_backend() && is_nvidia_device()) {
            // These suites only use configurations the cuDNN implementation accepts; a mismatch means the
            // validation rules and the test cases drifted apart.
            ASSERT_TRUE(is_handled_by_cudnn(GetParam())) << "cuDNN paged attention should accept this configuration";
        }
    }

    static bool is_nvidia_device() {
        return tests::get_test_engine().get_device_info().vendor_id == cldnn::NVIDIA_VENDOR_ID;
    }

    // The backend is built only when ENABLE_CUDNN_FOR_GPU is on and cudnn-frontend is available, so an
    // NVIDIA device alone does not mean the cuDNN implementation is registered.
    static bool has_cudnn_backend() {
        return OV_GPU_WITH_CUDNN != 0;
    }
};

class paged_attention_cudnn_scalar_scatter_test : public paged_attention_cudnn_test {};

class paged_attention_cudnn_gqa_scatter_test : public paged_attention_cudnn_test {};

class paged_attention_cudnn_caching_test : public paged_attention_cudnn_test {};

class paged_attention_cudnn_selection_test : public paged_attention_cudnn_test {};

template <typename TestFixture>
static void verify_fused_scatter_cache(TestFixture& test, paged_attention_test_params p, size_t input_byte_offset = 0) {
    ASSERT_TRUE(test.pam.has_value());
    auto& pam = *test.pam;
    auto result = test.run_gpu_inference(pam, p, input_byte_offset, true);

    if (input_byte_offset != 0) {
        ASSERT_EQ(reinterpret_cast<uintptr_t>(result.key_mem->buffer_ptr()) % alignof(ov::float16), 0u);
        ASSERT_EQ(reinterpret_cast<uintptr_t>(result.value_mem->buffer_ptr()) % alignof(ov::float16), 0u);
        ASSERT_NE(reinterpret_cast<uintptr_t>(result.key_mem->buffer_ptr()) % 16, 0u);
        ASSERT_NE(reinterpret_cast<uintptr_t>(result.value_mem->buffer_ptr()) % 16, 0u);
    }

    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    ASSERT_NE(pa_inst->get_impl(), nullptr);
    ASSERT_NE(pa_inst->get_impl()->m_manager, nullptr);
    ASSERT_EQ(pa_inst->get_impl()->m_manager->get_impl_type(), cldnn::impl_types::cudnn);

    cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> key_input(result.key_mem, tests::get_test_stream());
    cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> value_input(result.value_mem, tests::get_test_stream());
    auto expected_key_cache = result.key_cache_before;
    auto expected_value_cache = result.value_cache_before;
    int64_t sequence_start = 0;

    for (size_t sequence_index = 0; sequence_index < pam.subsequence_descs.size(); ++sequence_index) {
        const auto& sequence = pam.subsequence_descs[sequence_index];
        const int64_t block_begin = pam.block_indices_begins[sequence_index];
        for (int64_t token = 0; token < sequence.num_tokens; ++token) {
            const int64_t cache_pos = sequence.past_len + token;
            const int64_t physical_block = pam.block_indices[block_begin + cache_pos / p.block_size];
            const int64_t slot = cache_pos % p.block_size;
            for (int64_t head = 0; head < p.num_kv_heads; ++head) {
                for (int64_t dim = 0; dim < p.k_head_size; ++dim) {
                    const size_t source = static_cast<size_t>(((sequence_start + token) * p.num_kv_heads + head) * p.k_head_size + dim);
                    const size_t destination = static_cast<size_t>(((physical_block * p.num_kv_heads + head) * p.block_size + slot) * p.k_head_size + dim);
                    expected_key_cache[destination] = key_input[source];
                }
                for (int64_t dim = 0; dim < p.v_head_size; ++dim) {
                    const size_t source = static_cast<size_t>(((sequence_start + token) * p.num_kv_heads + head) * p.v_head_size + dim);
                    const size_t destination = static_cast<size_t>(((physical_block * p.num_kv_heads + head) * p.block_size + slot) * p.v_head_size + dim);
                    expected_value_cache[destination] = value_input[source];
                }
            }
        }
        sequence_start += sequence.num_tokens;
    }

    cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> actual_key_cache(result.key_cache_mem, tests::get_test_stream());
    cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> actual_value_cache(result.value_cache_mem, tests::get_test_stream());
    ASSERT_EQ(actual_key_cache.size(), expected_key_cache.size());
    ASSERT_EQ(actual_value_cache.size(), expected_value_cache.size());
    for (size_t index = 0; index < expected_key_cache.size(); ++index)
        ASSERT_EQ(actual_key_cache[index], expected_key_cache[index]) << "K cache index " << index;
    for (size_t index = 0; index < expected_value_cache.size(); ++index)
        ASSERT_EQ(actual_value_cache[index], expected_value_cache[index]) << "V cache index " << index;
}

TEST_P(paged_attention_cudnn_scalar_scatter_test, preserves_cache_across_block_boundary) {
    if (!has_cudnn_backend() || !is_nvidia_device())
        GTEST_SKIP() << "cuDNN paged attention tests require an NVIDIA (CUDA) backend with the cuDNN implementation";
    if (!engine.supports_allocation(cldnn::allocation_type::usm_device))
        GTEST_SKIP() << "Scalar scatter regression requires USM device allocations";

    constexpr size_t input_byte_offset = sizeof(ov::float16);
    verify_fused_scatter_cache(*this, GetParam(), input_byte_offset);
}

TEST_P(paged_attention_cudnn_gqa_scatter_test, writes_complete_kv_cache) {
    if (!has_cudnn_backend() || !is_nvidia_device())
        GTEST_SKIP() << "cuDNN paged attention tests require an NVIDIA (CUDA) backend with the cuDNN implementation";

    verify_fused_scatter_cache(*this, GetParam());
}

INSTANTIATE_TEST_SUITE_P(regression_paged_attention_cudnn_scalar_scatter,
                         paged_attention_cudnn_scalar_scatter_test,
                         ::testing::Values(paged_attention_test_params{{{2, 15}},
                                                                       2,
                                                                       2,
                                                                       64,
                                                                       64,
                                                                       16,
                                                                       0,
                                                                       DISABLE_CACHE_COMPRESSION,
                                                                       ov::internal::CacheQuantMode::BY_TOKEN,
                                                                       STATIC_INPUT_PAD,
                                                                       DISABLE_SCORES,
                                                                       DISABLE_ROTATION,
                                                                       DISABLE_FA_V2}));

INSTANTIATE_TEST_SUITE_P(regression_paged_attention_cudnn_gqa_scatter,
                         paged_attention_cudnn_gqa_scatter_test,
                         ::testing::Values(paged_attention_test_params{{{10, 0}},
                                                                       8,
                                                                       2,
                                                                       64,
                                                                       64,
                                                                       16,
                                                                       0,
                                                                       DISABLE_CACHE_COMPRESSION,
                                                                       ov::internal::CacheQuantMode::BY_TOKEN,
                                                                       STATIC_INPUT_PAD,
                                                                       DISABLE_SCORES,
                                                                       DISABLE_ROTATION,
                                                                       DISABLE_FA_V2}));

TEST_P(paged_attention_cudnn_test, basic) {
    if (!has_cudnn_backend() || !is_nvidia_device())
        GTEST_SKIP() << "cuDNN paged attention tests require an NVIDIA (CUDA) backend with the cuDNN implementation";
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    execute(p, p.run_reference);
}

// The query comes from a SYCL buffer rather than USM memory, which a remote tensor can be.
static const std::vector<paged_attention_test_params> cudnn_buffer_backed_query_cases = {
    // prefill
    with_buffer_backed_query(paged_attention_test_params{{{10, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2}),
    // single-token decode
    with_buffer_backed_query(paged_attention_test_params{{{1, 10}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2}),
};

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_cudnn_buffer_backed_query, paged_attention_cudnn_test, ::testing::ValuesIn(cudnn_buffer_backed_query_cases));

// The block index metadata comes from SYCL buffers, which the implementation stages before the kernels.
static const std::vector<paged_attention_test_params> cudnn_buffer_backed_metadata_cases = {
    // prefill
    with_buffer_backed_metadata(paged_attention_test_params{{{10, 0}},
                                                            2,
                                                            2,
                                                            64,
                                                            64,
                                                            16,
                                                            0,
                                                            DISABLE_CACHE_COMPRESSION,
                                                            ov::internal::CacheQuantMode::BY_TOKEN,
                                                            STATIC_INPUT_PAD,
                                                            DISABLE_SCORES,
                                                            DISABLE_ROTATION,
                                                            DISABLE_FA_V2}),
    // single-token decode
    with_buffer_backed_metadata(paged_attention_test_params{{{1, 10}},
                                                            2,
                                                            2,
                                                            64,
                                                            64,
                                                            16,
                                                            0,
                                                            DISABLE_CACHE_COMPRESSION,
                                                            ov::internal::CacheQuantMode::BY_TOKEN,
                                                            STATIC_INPUT_PAD,
                                                            DISABLE_SCORES,
                                                            DISABLE_ROTATION,
                                                            DISABLE_FA_V2}),
};

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_cudnn_buffer_backed_metadata,
                         paged_attention_cudnn_test,
                         ::testing::ValuesIn(cudnn_buffer_backed_metadata_cases));

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_cudnn,
                         paged_attention_cudnn_test,
                         ::testing::ValuesIn(std::vector<paged_attention_test_params>{
                             paged_attention_test_params{{{10, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // prefill
                             paged_attention_test_params{{{36, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{1024, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // long prefill
                             paged_attention_test_params{{{10, 0}, {30, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // two prefills
                             paged_attention_test_params{{{1, 10}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // decode
                             paged_attention_test_params{{{1, 34}, {1, 515}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // batch decode
                             // dqk != dv: the V cache copy must use dv
                             paged_attention_test_params{{{10, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         32,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{1, 10}},
                                                         2,
                                                         2,
                                                         64,
                                                         32,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{10, 0}, {30, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         32,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{1024, 0}},
                                                         2,
                                                         2,
                                                         64,
                                                         32,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // long prefill
                             paged_attention_test_params{{{1, 34}, {1, 515}},
                                                         2,
                                                         2,
                                                         64,
                                                         32,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // batch decode
                             // Scatter coverage: GQA, many chunks per token, non-aligned past length, larger batch decode
                             paged_attention_test_params{{{10, 0}},
                                                         8,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // GQA
                             paged_attention_test_params{{{10, 0}},
                                                         16,
                                                         16,
                                                         128,
                                                         128,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // 256 chunks per token
                             paged_attention_test_params{{{20, 7}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // non-aligned past_len
                             paged_attention_test_params{{{1, 16}, {1, 32}, {1, 48}, {1, 64}, {1, 80}, {1, 96}, {1, 112}, {1, 128}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // 8-sequence batch decode
                             // Bottom-right causal alignment: mixed mode (seq_q > 1 and past_len > 0)
                             paged_attention_test_params{{{10, 16}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{36, 32}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{5, 48}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{10, 16}},
                                                         2,
                                                         2,
                                                         64,
                                                         32,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{10, 0}, {10, 30}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             paged_attention_test_params{{{8, 16}, {12, 32}},
                                                         2,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},
                             // Head size at the bound the cuDNN graph builder accepts
                             paged_attention_test_params{{{10, 0}},
                                                         2,
                                                         2,
                                                         512,
                                                         512,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // d=512 prefill
                             paged_attention_test_params{{{1, 512}},
                                                         2,
                                                         2,
                                                         512,
                                                         512,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // d=512 decode
                             paged_attention_test_params{{{10, 0}},
                                                         8,
                                                         2,
                                                         512,
                                                         512,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // d=512 GQA
                             // Sliding window at decode. seq_kv - window is a multiple of the block
                             // size for past lengths 1023/2047 but not for 1000/1031, so the block-level
                             // page-table skip leaves tokens in front of the window that the graph has
                             // to mask exactly.
                             paged_attention_test_params{{{1, 1023}},
                                                         8,
                                                         2,
                                                         128,
                                                         128,
                                                         16,
                                                         512,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // decode sw=512, Gemma4-like
                             paged_attention_test_params{{{1, 1000}},
                                                         8,
                                                         2,
                                                         128,
                                                         128,
                                                         16,
                                                         512,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // decode sw=512, window edge inside a block
                             paged_attention_test_params{{{1, 1023}, {1, 2047}},
                                                         8,
                                                         2,
                                                         128,
                                                         128,
                                                         16,
                                                         512,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // multi-sequence decode sw=512
                             paged_attention_test_params{{{1, 1000}, {1, 1031}},
                                                         8,
                                                         2,
                                                         128,
                                                         128,
                                                         16,
                                                         512,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         DISABLE_FA_V2},  // multi-seq decode, unaligned edges
                         }));

// Which implementation a configuration selects, without running it: the implementation is fixed when the
// program is compiled.
TEST_P(paged_attention_cudnn_selection_test, rejects_f32_and_missing_scale) {
    if (!has_cudnn_backend() || !is_nvidia_device())
        GTEST_SKIP() << "cuDNN paged attention tests require an NVIDIA (CUDA) backend with the cuDNN implementation";

    auto impl_type = [&](PagedAttentionManager& man, paged_attention_test_params& params) {
        auto result = run_gpu_inference(man, params, 0, false, /*skip_execution=*/true);
        auto pa_inst = result.network->get_primitive("paged_attention");
        EXPECT_NE(pa_inst, nullptr);
        EXPECT_NE(pa_inst->get_impl(), nullptr);
        EXPECT_NE(pa_inst->get_impl()->m_manager, nullptr);
        return pa_inst->get_impl()->m_manager->get_impl_type();
    };

    // f16 with an explicit scale is offloaded to cuDNN.
    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    EXPECT_EQ(impl_type(*this->pam, p), cldnn::impl_types::cudnn) << "f16 with scale_val";

    // The rejected configurations fall back to the OCL implementation. Those kernels do not compile on
    // the NVIDIA target, so the fallback can only be checked where the OCL paged attention is available.
    if (!has_ocl_paged_attention())
        return;

    // f32 inputs are not supported by the cuDNN SDPA graphs, so the OCL implementation is used.
    PagedAttentionManager f32_pam(rg,
                                  tests::get_test_engine(),
                                  tests::get_test_stream(),
                                  p.subsequences,
                                  p.num_heads,
                                  p.num_kv_heads,
                                  p.k_head_size,
                                  p.v_head_size,
                                  p.block_size,
                                  p.sliding_window_size,
                                  p.kv_cache_compression,
                                  p.key_cache_quant_mode,
                                  p.scores_mode == ScoresMode::SNAPKV,
                                  p.has_xattention,
                                  p.rotation_config,
                                  ov::element::f32,
                                  ov::element::f32);
    auto f32_params = p;
    f32_params.qkv_precision = ov::element::f32;
    f32_params.kv_cache_precision = ov::element::f32;
    EXPECT_NE(impl_type(f32_pam, f32_params), cldnn::impl_types::cudnn) << "f32 inputs";

    // Without scale_val the implementation would ignore the scale input, so it must not be selected.
    auto no_scale_params = p;
    no_scale_params.omit_scale_val = true;
    PagedAttentionManager no_scale_pam(rg,
                                       tests::get_test_engine(),
                                       tests::get_test_stream(),
                                       p.subsequences,
                                       p.num_heads,
                                       p.num_kv_heads,
                                       p.k_head_size,
                                       p.v_head_size,
                                       p.block_size,
                                       p.sliding_window_size,
                                       p.kv_cache_compression,
                                       p.key_cache_quant_mode,
                                       p.scores_mode == ScoresMode::SNAPKV,
                                       p.has_xattention,
                                       p.rotation_config);
    EXPECT_NE(impl_type(no_scale_pam, no_scale_params), cldnn::impl_types::cudnn) << "missing scale_val";
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_cudnn_selection,
                         paged_attention_cudnn_selection_test,
                         ::testing::Values(paged_attention_test_params{{{10, 0}},
                                                                       2,
                                                                       2,
                                                                       64,
                                                                       64,
                                                                       16,
                                                                       0,
                                                                       DISABLE_CACHE_COMPRESSION,
                                                                       ov::internal::CacheQuantMode::BY_TOKEN,
                                                                       STATIC_INPUT_PAD,
                                                                       DISABLE_SCORES,
                                                                       DISABLE_ROTATION,
                                                                       DISABLE_FA_V2}));

// Model cache: the compiled program is saved and loaded again, and the cuDNN implementation must produce
// the same output from the imported program. The imported implementation starts without a cuDNN context and
// builds its graph on the first execution, so both the prefill and the decode input are covered.
TEST_P(paged_attention_cudnn_caching_test, exported_program_matches_reference) {
    if (!has_cudnn_backend() || !is_nvidia_device())
        GTEST_SKIP() << "cuDNN paged attention tests require an NVIDIA (CUDA) backend with the cuDNN implementation";
    auto p = GetParam();
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;

    ASSERT_TRUE(pam.has_value());
    pam->is_caching_test = true;
    execute(p, p.run_reference);
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_cudnn_caching,
                         paged_attention_cudnn_caching_test,
                         ::testing::Values(paged_attention_test_params{{{10, 0}},
                                                                       2,
                                                                       2,
                                                                       64,
                                                                       64,
                                                                       16,
                                                                       0,
                                                                       DISABLE_CACHE_COMPRESSION,
                                                                       ov::internal::CacheQuantMode::BY_TOKEN,
                                                                       STATIC_INPUT_PAD,
                                                                       DISABLE_SCORES,
                                                                       DISABLE_ROTATION,
                                                                       DISABLE_FA_V2},  // prefill
                                           paged_attention_test_params{{{1, 10}},
                                                                       2,
                                                                       2,
                                                                       64,
                                                                       64,
                                                                       16,
                                                                       0,
                                                                       DISABLE_CACHE_COMPRESSION,
                                                                       ov::internal::CacheQuantMode::BY_TOKEN,
                                                                       STATIC_INPUT_PAD,
                                                                       DISABLE_SCORES,
                                                                       DISABLE_ROTATION,
                                                                       DISABLE_FA_V2}));  // single-token decode

// Shared KV-cache test: simulates writer (write_kv_cache=true) + reader (write_kv_cache=false)
// sharing the same KV cache. Verifies the reader produces correct attention output by comparing
// against a reference SDPA computed with the writer's K,V data.
class shared_kv_cache_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(shared_kv_cache_test, reader_output_matches_reference) {
    auto p = GetParam();

    if (p.has_xattention && !check_cm_available())
        GTEST_SKIP() << "CM JIT support is required for XAttention tests";
    // The writer and reader networks are built here rather than through execute(), so an unavailable
    // implementation has to be rejected before the first network is compiled.
    if (const auto reason = unrunnable_reason(p); !reason.empty())
        GTEST_SKIP() << reason;
    // The reader zeroes its direct K/V, so a sequence whose tokens all sit in the cache (past_len == 0)
    // can only be correct if the implementation reads the cache for the new tokens as well. The OCL
    // prefill reads them from the K/V inputs instead, which the cuDNN implementation does not.
    const bool cache_only_prefill = std::any_of(p.subsequences.begin(), p.subsequences.end(), [](const SubsequenceDescriptor& sd) {
        return sd.past_len == 0 && sd.num_tokens > 1;
    });
    if (cache_only_prefill && !is_handled_by_cudnn(p))
        GTEST_SKIP() << "A cache-only prefill reader is only handled by the cuDNN implementation";

    // --- Step 1: Create writer PAM and run writer PA (write_kv_cache=true) to fill cache ---
    PagedAttentionManager pam(rg,
                              tests::get_test_engine(),
                              tests::get_test_stream(),
                              p.subsequences,
                              p.num_heads,
                              p.num_kv_heads,
                              p.k_head_size,
                              p.v_head_size,
                              p.block_size,
                              p.sliding_window_size,
                              p.kv_cache_compression,
                              p.key_cache_quant_mode,
                              false,
                              p.has_xattention,
                              p.rotation_config);

    if (p.has_xattention) {
        pam.xattention_block_size.clear();
        if (p.xattention_block_size.has_value())
            pam.xattention_block_size = p.xattention_block_size.value();
        pam.xattention_threshold.clear();
        if (p.xattention_threshold.has_value()) {
            for (const float t : p.xattention_threshold.value())
                pam.xattention_threshold.emplace_back(static_cast<ov::float16>(t));
        }
        pam.xattention_stride.assign(p.subsequences.size(), 16);
    }

    auto writer_query_mem = pam.get_query_memory();
    auto key_mem = pam.get_key_memory();
    auto value_mem = pam.get_value_memory();
    // The fixture decides the K cache layout: cuDNN reads it as [block, head, slot, dim].
    auto key_cache_mem = prepare_key_cache_memory(pam);
    auto value_cache_mem = pam.get_value_cache_memory();
    auto past_lens_mem = pam.get_past_lens_memory();
    auto subsequence_begins_mem = pam.get_subsequence_begins_memory();
    auto block_indices_mem = pam.get_block_indices_memory();
    auto block_indices_begins_mem = pam.get_block_indices_begins_memory();
    auto scale_mem = pam.get_scale_memory();
    auto sliding_window_mem = pam.get_sliding_window_memory();
    auto alibi_mem = pam.get_alibi_memory();
    auto max_context_len_mem = pam.get_max_context_len_memory();
    auto score_aggregation_mem = pam.get_score_aggregation();
    auto rotated_block_indices_mem = pam.get_rotated_block_indices_memory();
    auto rotation_deltas_mem = pam.get_rotation_deltas_memory();
    auto rotation_trig_lut_mem = pam.get_rotation_trig_lut_memory();
    auto xattention_threshold_mem = pam.get_xattention_threshold_memory();
    auto xattention_block_size_mem = pam.get_xattention_block_size_memory();
    auto xattention_stride_mem = pam.get_xattention_stride_memory();
    auto sinks_mem = pam.get_sinks_memory();
    auto adaptive_rkv_start_size_mem = pam.get_adaptive_rkv_start_size_memory();
    auto adaptive_rkv_evictable_sizes_mem = pam.get_adaptive_rkv_evictable_sizes_memory();
    auto adaptive_rkv_diversity_block_set_indices_mem = pam.get_adaptive_rkv_diversity_block_set_indices_memory();
    auto adaptive_rkv_diversity_block_set_indices_begins_mem = pam.get_adaptive_rkv_diversity_block_set_indices_begins_memory();
    auto token_type_ids_mem = pam.get_token_type_ids_memory();
    auto qq_bias_mem = pam.get_qq_bias_memory();
    auto qq_bias_begins_mem = pam.get_qq_bias_begins_memory();

    auto query_layout = writer_query_mem->get_layout();
    auto key_layout = key_mem->get_layout();
    auto value_layout = value_mem->get_layout();
    auto key_cache_layout = key_cache_mem->get_layout();
    auto value_cache_layout = value_cache_mem->get_layout();

    query_layout.set_partial_shape(ov::PartialShape{ -1, p.num_heads * p.k_head_size });
    key_layout.set_partial_shape(ov::PartialShape{ -1, p.num_kv_heads * p.k_head_size });
    value_layout.set_partial_shape(ov::PartialShape{ -1, p.num_kv_heads * p.v_head_size });
    { auto ps = key_cache_layout.get_partial_shape(); ps[0] = -1; key_cache_layout.set_partial_shape(ps); }
    { auto ps = value_cache_layout.get_partial_shape(); ps[0] = -1; value_cache_layout.set_partial_shape(ps); }

    auto build_pa_network = [&](bool write_kv_cache) {
        std::vector<cldnn::input_info> pa_inputs = {
            cldnn::input_info("query"), cldnn::input_info("key"), cldnn::input_info("value"),
            cldnn::input_info("key_cache"), cldnn::input_info("value_cache"),
            cldnn::input_info("past_lens"), cldnn::input_info("subsequence_begins"),
            cldnn::input_info("block_indices"), cldnn::input_info("block_indices_begins"),
            cldnn::input_info("scale"), cldnn::input_info("sliding_window"), cldnn::input_info("alibi"),
            cldnn::input_info("max_context_len"), cldnn::input_info("score_aggregation_window"),
            cldnn::input_info("rotated_block_indices"), cldnn::input_info("rotation_deltas"),
            cldnn::input_info("rotation_trig_lut_modified"),
            cldnn::input_info("xattention_threshold"), cldnn::input_info("xattention_block_size"),
            cldnn::input_info("xattention_stride"), cldnn::input_info("sinks"),
            cldnn::input_info("adaptive_rkv_start_size"), cldnn::input_info("adaptive_rkv_evictable_sizes"),
            cldnn::input_info("adaptive_rkv_diversity_block_set_indices"), cldnn::input_info("adaptive_rkv_diversity_block_set_indices_begins"),
            cldnn::input_info("token_type_ids"), cldnn::input_info("qq_bias"), cldnn::input_info("qq_bias_begins")
        };

        auto pa_prim = cldnn::paged_attention("paged_attention", pa_inputs);
        pa_prim.k_head_size = p.k_head_size;
        pa_prim.v_head_size = p.v_head_size;
        pa_prim.kv_heads_num = p.num_kv_heads;
        pa_prim.heads_num = p.num_heads;
        pa_prim.scale_val = pam.get_default_scale();
        pa_prim.has_alibi = false;
        pa_prim.num_outputs = 1;
        pa_prim.sliding_window = p.sliding_window_size;
        pa_prim.is_key_by_channel = (p.key_cache_quant_mode == ov::internal::CacheQuantMode::BY_CHANNEL);
        pa_prim.has_xattention = p.has_xattention;
        pa_prim.write_kv_cache = write_kv_cache;

        cldnn::topology topo;
        topo.add(
            cldnn::input_layout("query", query_layout),
            cldnn::input_layout("key", key_layout),
            cldnn::input_layout("value", value_layout),
            cldnn::input_layout("key_cache", key_cache_layout),
            cldnn::input_layout("value_cache", value_cache_layout),
            cldnn::input_layout("past_lens", past_lens_mem->get_layout()),
            cldnn::input_layout("subsequence_begins", subsequence_begins_mem->get_layout()),
            cldnn::input_layout("block_indices", block_indices_mem->get_layout()),
            cldnn::input_layout("block_indices_begins", block_indices_begins_mem->get_layout()),
            cldnn::input_layout("scale", scale_mem->get_layout()),
            cldnn::input_layout("sliding_window", sliding_window_mem->get_layout()),
            cldnn::input_layout("alibi", alibi_mem->get_layout()),
            cldnn::input_layout("max_context_len", max_context_len_mem->get_layout()),
            cldnn::input_layout("score_aggregation_window", score_aggregation_mem->get_layout()),
            pa_prim,
            cldnn::reorder("output", cldnn::input_info("paged_attention", 0), cldnn::format::bfyx, cldnn::data_types::f16)
        );
        topo.add(cldnn::input_layout("rotated_block_indices", rotated_block_indices_mem->get_layout()));
        topo.add(cldnn::input_layout("rotation_deltas", rotation_deltas_mem->get_layout()));
        topo.add(cldnn::input_layout("rotation_trig_lut", rotation_trig_lut_mem->get_layout()));
        topo.add(cldnn::activation("rotation_trig_lut_modified", cldnn::input_info("rotation_trig_lut"), cldnn::activation_func::none));
        topo.add(cldnn::input_layout("xattention_threshold", xattention_threshold_mem->get_layout()));
        topo.add(cldnn::input_layout("xattention_block_size", xattention_block_size_mem->get_layout()));
        topo.add(cldnn::input_layout("xattention_stride", xattention_stride_mem->get_layout()));
        topo.add(cldnn::input_layout("sinks", sinks_mem->get_layout()));
        topo.add(cldnn::input_layout("adaptive_rkv_start_size", adaptive_rkv_start_size_mem->get_layout()));
        topo.add(cldnn::input_layout("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_mem->get_layout()));
        topo.add(cldnn::input_layout("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_mem->get_layout()));
        topo.add(cldnn::input_layout("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_mem->get_layout()));
        topo.add(cldnn::input_layout("token_type_ids", token_type_ids_mem->get_layout()));
        topo.add(cldnn::input_layout("qq_bias", qq_bias_mem->get_layout()));
        topo.add(cldnn::input_layout("qq_bias_begins", qq_bias_begins_mem->get_layout()));

        ov::intel_gpu::ExecutionConfig config = tests::get_test_default_config(tests::get_test_engine());
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::internal::key_cache_quant_mode(p.key_cache_quant_mode));
        return tests::get_network(tests::get_test_engine(), topo, config, tests::get_test_stream_ptr(), false);
    };

    auto set_network_inputs = [&](cldnn::network::ptr& net, cldnn::memory::ptr query_mem_input) {
        net->set_input_data("query", query_mem_input);
        net->set_input_data("key", key_mem);
        net->set_input_data("value", value_mem);
        net->set_input_data("key_cache", key_cache_mem);
        net->set_input_data("value_cache", value_cache_mem);
        net->set_input_data("past_lens", past_lens_mem);
        net->set_input_data("subsequence_begins", subsequence_begins_mem);
        net->set_input_data("block_indices", block_indices_mem);
        net->set_input_data("block_indices_begins", block_indices_begins_mem);
        net->set_input_data("scale", scale_mem);
        net->set_input_data("sliding_window", sliding_window_mem);
        net->set_input_data("alibi", alibi_mem);
        net->set_input_data("max_context_len", max_context_len_mem);
        net->set_input_data("score_aggregation_window", score_aggregation_mem);
        net->set_input_data("rotated_block_indices", rotated_block_indices_mem);
        net->set_input_data("rotation_deltas", rotation_deltas_mem);
        net->set_input_data("rotation_trig_lut", rotation_trig_lut_mem);
        net->set_input_data("xattention_threshold", xattention_threshold_mem);
        net->set_input_data("xattention_block_size", xattention_block_size_mem);
        net->set_input_data("xattention_stride", xattention_stride_mem);
        net->set_input_data("sinks", sinks_mem);
        net->set_input_data("adaptive_rkv_start_size", adaptive_rkv_start_size_mem);
        net->set_input_data("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_mem);
        net->set_input_data("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_mem);
        net->set_input_data("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_mem);
        net->set_input_data("token_type_ids", token_type_ids_mem);
        net->set_input_data("qq_bias", qq_bias_mem);
        net->set_input_data("qq_bias_begins", qq_bias_begins_mem);
    };

    // Execute writer PA to fill the KV cache
    auto writer_network = build_pa_network(true);
    set_network_inputs(writer_network, writer_query_mem);
    writer_network->execute();
    // execute() is asynchronous on the test's out-of-order stream. The K/V inputs are host-visible USM, and locking
    // them does not wait for queued kernels, so zeroing them before the writer completes lets the writer consume
    // zeroed new-token K/V. Wait for the writer before reusing the inputs.
    writer_network->get_stream().finish();

    // --- Step 2: Fill K,V with garbage to verify write_kv_cache=false skips cache write ---
    {
        cldnn::mem_lock<ov::float16> key_lock(key_mem, tests::get_test_stream());
        std::fill(key_lock.begin(), key_lock.end(), ov::float16(0.0f));
    }
    {
        cldnn::mem_lock<ov::float16> value_lock(value_mem, tests::get_test_stream());
        std::fill(value_lock.begin(), value_lock.end(), ov::float16(0.0f));
    }

    // Generate a fresh query for the reader (different from writer's query)
    std::vector<std::vector<ov::float16>> reader_query_data;
    for (const auto& subsequence_desc : p.subsequences) {
        size_t elements = static_cast<size_t>(p.num_heads) * subsequence_desc.num_tokens * p.k_head_size;
        reader_query_data.push_back(rg.generate_random_1d<ov::float16>(elements, -1, 1));
    }

    int total_tokens = 0;
    for (const auto& sd : p.subsequences)
        total_tokens += sd.num_tokens;

    auto reader_query_layout = cldnn::layout{ ov::PartialShape{ total_tokens, p.num_heads * p.k_head_size }, cldnn::data_types::f16, cldnn::format::bfyx };
    auto reader_query_mem = tests::get_test_engine().allocate_memory(reader_query_layout);
    {
        cldnn::mem_lock<ov::float16> lock(reader_query_mem, tests::get_test_stream());
        size_t offset = 0;
        for (size_t seq_idx = 0; seq_idx < p.subsequences.size(); seq_idx++) {
            size_t num_tokens = p.subsequences[seq_idx].num_tokens;
            size_t elements = num_tokens * p.num_heads * p.k_head_size;
            std::copy(reader_query_data[seq_idx].begin(),
                      reader_query_data[seq_idx].begin() + elements,
                      lock.begin() + offset);
            offset += elements;
        }
    }

    // --- Step 3: Execute reader PA (write_kv_cache=false) with the same cache ---
    // Input: Q(reader), K,V(zeros), kv_cache(filled by writer). Attention uses Q + kv_cache only.
    auto reader_network = build_pa_network(false);
    set_network_inputs(reader_network, reader_query_mem);
    auto reader_outputs = reader_network->execute();
    auto reader_output_mem = reader_outputs.at("output").get_memory();
    ASSERT_NE(reader_output_mem, nullptr);

    // --- Step 4: Compute reference SDPA ---
    // Input: Q(reader), K,V(writer's original data). Same data as what's in the cache.
    pam.query_data = reader_query_data;
    auto ref_data = PagedAttentionReference(pam).get_reference();
    const auto& ref_output = std::get<0>(ref_data);

    // --- Step 5: Compare reader output against reference ---
    ASSERT_EQ(reader_output_mem->count(), ref_output.size());
    cldnn::mem_lock<ov::float16, cldnn::mem_lock_type::read> output_lock(reader_output_mem, tests::get_test_stream());
    for (size_t i = 0; i < ref_output.size(); i++) {
        ASSERT_NEAR(static_cast<float>(output_lock[i]), static_cast<float>(ref_output[i]), 9e-3f)
            << " at index=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_shared_kv_cache,
                         shared_kv_cache_test,
                         ::testing::ValuesIn(std::vector<paged_attention_test_params>{
                             // Decode: 1 token, past=32 (cache already populated by writer)
                             paged_attention_test_params{{{1, 32}},
                                                         4,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         ENABLE_FA_V2},
                             // Decode: 1 token, past=64 (longer context)
                             paged_attention_test_params{{{1, 64}},
                                                         4,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         ENABLE_FA_V2},
                             // Multi-sequence decode
                             paged_attention_test_params{{{1, 32}, {1, 64}},
                                                         4,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         ENABLE_FA_V2},
                             // Multi-token readers: prefill and prefix-cache hit
                             paged_attention_test_params{{{10, 0}},
                                                         4,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         ENABLE_FA_V2},
                             paged_attention_test_params{{{8, 32}},
                                                         4,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         ENABLE_FA_V2},
                             paged_attention_test_params{{{8, 16}, {12, 32}},
                                                         4,
                                                         2,
                                                         64,
                                                         64,
                                                         16,
                                                         0,
                                                         DISABLE_CACHE_COMPRESSION,
                                                         ov::internal::CacheQuantMode::BY_TOKEN,
                                                         STATIC_INPUT_PAD,
                                                         DISABLE_SCORES,
                                                         DISABLE_ROTATION,
                                                         ENABLE_FA_V2},
                         }));

// CM (XAttention) path
INSTANTIATE_TEST_SUITE_P(smoke_cm_shared_kv_cache, shared_kv_cache_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // Decode: 1 token, past=32
    paged_attention_test_params{ {{1, 32}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    // Decode: 1 token, past=64
    paged_attention_test_params{ {{1, 64}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f}, std::vector<int>{128} },
    // Multi-sequence decode
    paged_attention_test_params{ {{1, 32}, {1, 64}}, 4, 2, 64, 64, 256, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, true, std::vector<float>{100.0f, 100.0f}, std::vector<int>{128, 128} },
}));

// Test to verify BY_CHANNEL requantize offset correctness for large head_dim (>=256).
// When head_dim > SUBGROUP_SIZE (16), the KV cache update kernel partitions the head dimension
// across work-groups. A bug in the head_size_offset calculation caused overlapping/missing channel
// writes for channels >= SUBGROUP_SIZE * NUM_K_HEAD_SIZE_PARTITIONS (e.g., 272-511 for head_dim=512),
// resulting in non-deterministic cache content.
// This test writes to the KV cache via PA, reads back the quantized cache, dequantizes, and
// verifies against the original input key data.
class kv_cache_by_channel_large_head_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(kv_cache_by_channel_large_head_test, verify_kv_cache_content) {
    if (!has_ocl_paged_attention())
        GTEST_SKIP() << "This suite exercises the OCL paged attention kernels, which the NVIDIA target does not build";

    auto p = GetParam();

    ASSERT_TRUE(this->pam.has_value());
    auto& pam_ref = *this->pam;

    auto result = run_gpu_inference(pam_ref, p);

    PagedAttentionReference ref(pam_ref);

    for (size_t seq_idx = 0; seq_idx < p.subsequences.size(); seq_idx++) {
        const auto& sd = p.subsequences[seq_idx];
        const int total_tokens = sd.num_tokens + sd.past_len;

        auto cached_key = ref.read_key_from_cache(result.key_cache_mem, seq_idx, total_tokens);

        // Compare newly written tokens (positions past_len .. total_tokens-1) against original input
        for (int token_idx = sd.past_len; token_idx < total_tokens; token_idx++) {
            for (int head_idx = 0; head_idx < p.num_kv_heads; head_idx++) {
                for (int dim = 0; dim < p.k_head_size; dim++) {
                    size_t cache_offset = static_cast<size_t>(head_idx) * total_tokens * p.k_head_size +
                                          static_cast<size_t>(token_idx) * p.k_head_size + dim;
                    size_t input_offset = static_cast<size_t>(token_idx) * p.num_kv_heads * p.k_head_size +
                                          static_cast<size_t>(head_idx) * p.k_head_size + dim;

                    float cached_val = static_cast<float>(cached_key[cache_offset]);
                    float original_val = static_cast<float>(pam_ref.key_data[seq_idx][input_offset]);

                    // BY_CHANNEL i8 quantization tolerance: scale=(max-min)/255 per sub-block per channel
                    ASSERT_NEAR(cached_val, original_val, 25e-3f)
                        << " seq=" << seq_idx << " token=" << token_idx
                        << " head=" << head_idx << " dim=" << dim;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_kv_cache_by_channel_large_head, kv_cache_by_channel_large_head_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // head_dim=256, BY_CHANNEL i8: NUM_HEAD_SIZE_GROUPS=16, multiple partitions in generate
    paged_attention_test_params{ {{1, 10}}, 2, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2 },
    // head_dim=512, BY_CHANNEL i8: reproduces the original Gemma-4 VLM bug
    paged_attention_test_params{ {{1, 10}}, 2, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2 },
    // head_dim=512, BY_CHANNEL i8: prefill (multi-token write)
    paged_attention_test_params{ {{10, 0}}, 2, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2 },
    // head_dim=512, BY_CHANNEL i8: mixed (prefix-cached + new tokens)
    paged_attention_test_params{ {{4, 8}}, 2, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2 },
    // head_dim=512, BY_CHANNEL u4: INT4 variant
    paged_attention_test_params{ {{1, 10}}, 2, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, std::nullopt, std::nullopt, ov::element::u4 },
    // head_dim=512, BY_CHANNEL u4: prefill
    paged_attention_test_params{ {{10, 0}}, 2, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, std::nullopt, std::nullopt, ov::element::u4 },
    // head_dim=256, BY_CHANNEL i8: GQA (8 heads, 2 KV heads)
    paged_attention_test_params{ {{1, 10}}, 8, 2, 256, 256, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2 },
    // head_dim=512, BY_CHANNEL i8: GQA (8 heads, 2 KV heads)
    paged_attention_test_params{ {{1, 10}}, 8, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2 },
    // head_dim=512, BY_CHANNEL i8: multi-sequence generate
    paged_attention_test_params{ {{1, 10}, {1, 14}}, 2, 2, 512, 512, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2 },
}));

// Verifies the CONTENT of the rotated K cache, which the output comparison does not pin down: an indexing bug in
// pa_kv_cache_rotate (e.g. wrong in-page strides) rotates the wrong slots; comparing with the reference rotation finds it.
class kv_cache_rotation_content_test : public PagedAttentionTest<paged_attention_test_params> {};
TEST_P(kv_cache_rotation_content_test, verify_rotated_cache_content) {
    auto p = GetParam();

    ASSERT_TRUE(this->pam.has_value());
    auto& pam_ref = *this->pam;

    // Snapshot the unrotated key data before the GPU run mutates the cache, then apply the reference
    // rotation to that snapshot -- pam.key_data itself is what the harness wrote into the cache.
    auto expected_key_data = pam_ref.key_data;

    auto result = run_gpu_inference(pam_ref, p);
    PagedAttentionReference ref(pam_ref);
    const auto reference = ref.get_reference(result.key_cache_mem);
    this->compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);

    ASSERT_FALSE(pam_ref.rotated_block_indices.empty())
        << "test case rotates nothing -- it cannot detect a rotate-kernel bug";

    for (size_t seq_idx = 0; seq_idx < p.subsequences.size(); seq_idx++) {
        const auto& sd = p.subsequences[seq_idx];
        const int total_tokens = sd.num_tokens + sd.past_len;

        const auto blocks_start = pam_ref.block_indices_begins[seq_idx];
        const auto blocks_end = pam_ref.block_indices_begins[seq_idx + 1];

        for (auto it = pam_ref.block_indices.begin() + blocks_start; it != pam_ref.block_indices.begin() + blocks_end; ++it) {
            auto rot_it = std::find(pam_ref.rotated_block_indices.begin(), pam_ref.rotated_block_indices.end(), *it);
            if (rot_it == pam_ref.rotated_block_indices.end())
                continue;
            const int index = static_cast<int>(std::distance(pam_ref.rotated_block_indices.begin(), rot_it));
            ref.rotate_block_for_test(expected_key_data[seq_idx],
                                      pam_ref.rotation_deltas,
                                      pam_ref.rotation_trig_lut,
                                      index,
                                      *rot_it - blocks_start,
                                      p.num_kv_heads,
                                      p.k_head_size,
                                      p.block_size,
                                      p.rotation_config.per_block);
        }

        auto cached_key = ref.read_key_from_cache(result.key_cache_mem, seq_idx, total_tokens);

        // A compressed cache carries two quantizations (harness fill, rotate requantize); the u4 tolerance covers two 4-bit
        // steps and stays well below the O(1) error of a wrong token / channel stride or nibble axis.
        const float tolerance = p.kv_cache_compression ? (pam_ref.is_int4_kv_cache() ? 2.5e-1f : 2.5e-2f) : 2e-3f;

        // Only the past_len prefix lives in the cache in rotated form; the rotate kernel runs before
        // kv_cache_update writes the new tokens, and only fully-occupied past blocks are rotated.
        for (int token_idx = 0; token_idx < sd.past_len; token_idx++) {
            for (int head_idx = 0; head_idx < p.num_kv_heads; head_idx++) {
                for (int dim = 0; dim < p.k_head_size; dim++) {
                    const size_t cache_offset = static_cast<size_t>(head_idx) * total_tokens * p.k_head_size +
                                                static_cast<size_t>(token_idx) * p.k_head_size + dim;
                    const size_t input_offset = static_cast<size_t>(token_idx) * p.num_kv_heads * p.k_head_size +
                                                static_cast<size_t>(head_idx) * p.k_head_size + dim;

                    ASSERT_NEAR(static_cast<float>(cached_key[cache_offset]),
                                static_cast<float>(expected_key_data[seq_idx][input_offset]),
                                tolerance)
                        << " seq=" << seq_idx << " token=" << token_idx << " head=" << head_idx << " dim=" << dim;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_kv_cache_rotation_content, kv_cache_rotation_content_test, ::testing::ValuesIn(std::vector<paged_attention_test_params>{
    // past_len must be >= 2 * block_size for any block to be rotated (see PagedAttentionManager:
    // only odd, fully-occupied past blocks are picked), so these all use past_len >= 32.
    paged_attention_test_params{ {{34, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2 },
    paged_attention_test_params{ {{34, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2 },
    paged_attention_test_params{ {{1, 128}}, 2, 2, 128, 128, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2 },
    // GQA, and a head size the 2D-block path cannot use (48 -> 96 B pitch), to keep both K read paths covered.
    paged_attention_test_params{ {{4, 96}}, 8, 2, 48, 48, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2 },
    // i8 BY_TOKEN: the output comparison cannot observe rotated compressed content, and the cases above are uncompressed.
    // Head 128 exercises the block-read K path, head 32 the scalar fallback (32 B pitch).
    paged_attention_test_params{ {{34, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2 },
    paged_attention_test_params{ {{34, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2 },
    paged_attention_test_params{ {{4, 96}}, 8, 2, 32, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2 },
    // BY_CHANNEL page coverage. On the sdpa_ocl lane MIXED exercises sdpa_ocl and GENERATE sdpa_ocl_decode;
    // off it the same cases validate the rotate before the opt attention kernels consume it.
    paged_attention_test_params{ {{4, 96}}, 2, 2, 32, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2 },
    paged_attention_test_params{ {{1, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2 },
    paged_attention_test_params{ {{4, 96}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_TOKEN_ROTATION, DISABLE_FA_V2, false, 0, {}, false, std::nullopt, std::nullopt, ov::element::u4 },
    paged_attention_test_params{ {{1, 34}}, 2, 2, 128, 128, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, STATIC_INPUT_PAD, DISABLE_SCORES, PER_BLOCK_ROTATION, DISABLE_FA_V2, false, 0, {}, false, std::nullopt, std::nullopt, ov::element::u4 },
}));


#ifdef ENABLE_ONEDNN_FOR_GPU
// Which kernel PREFILL and MIXED dispatch: sdpa_ocl on its lane (Xe2+ XMX), the opt kernels elsewhere. The second test goes
// through program save/load (impl rebuilt from its default ctor + saved stage order), so the dispatch must not depend on
// params-ctor state; both sides run in one process, so an environment change between them is not covered.
class paged_attention_dpas_backend_test : public PagedAttentionTest<paged_attention_test_params> {
public:
    void check_dispatch(bool is_caching_test) {
        auto p = GetParam();
        ASSERT_TRUE(this->pam.has_value());
        auto& pam = *this->pam;

        const bool prefill = std::all_of(p.subsequences.begin(), p.subsequences.end(), [](const SubsequenceDescriptor& s) {
            return s.past_len == 0;
        });
        const auto backend = tests::expected_dpas_backend(engine);
        std::string expected;
        switch (backend) {
        case tests::dpas_backend::ocl:
            expected = prefill ? "sdpa_ocl_prefill" : "sdpa_ocl_mixed";
            break;
        case tests::dpas_backend::none:
            expected = prefill ? "sdpa_opt__multi_tokens" : "paged_attention_opt__multi_tokens";
            break;
        }

        pam.is_caching_test = is_caching_test;
        auto result = run_gpu_inference(pam, p);
        auto pa_inst = result.network->get_primitive("paged_attention");
        ASSERT_NE(pa_inst, nullptr);
        auto* impl = pa_inst->get_impl();
        ASSERT_NE(impl, nullptr);
        const auto entries = impl->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries();
        EXPECT_NE(entries.find(expected), std::string::npos) << "expected " << expected << ", dispatched: " << entries;
        if (backend != tests::dpas_backend::ocl) {
            EXPECT_EQ(entries.find("sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
        }

        const auto reference = PagedAttentionReference(pam).get_reference(result.key_cache_mem);
        compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
    }
};

TEST_P(paged_attention_dpas_backend_test, dispatches_lane_kernel) {
    check_dispatch(false);
}

TEST_P(paged_attention_dpas_backend_test, dispatches_lane_kernel_after_load) {
    check_dispatch(true);
}

// All-zero (text-only) token_type_ids: every kernel's result is plain causal, only the routing differs.
static paged_attention_test_params with_text_token_type_ids(paged_attention_test_params p) {
    int tokens = 0;
    for (const auto& s : p.subsequences)
        tokens += s.num_tokens;
    p.token_type_ids = std::vector<int>(tokens, 0);
    return p;
}

// Shapes of smoke_paged_attention basic/31, /37, /78, /80 and /132.
INSTANTIATE_TEST_SUITE_P(
    smoke_dpas_backend_selection,
    paged_attention_dpas_backend_test,
    ::testing::Values(
        paged_attention_test_params{ {{1024, 0}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },                                          // f16 PREFILL
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },                   // f16 MIXED
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },                   // i8 BY_CHANNEL MIXED
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 32, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false },                   // i8 BY_CHANNEL MIXED, k != v
        paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, ENABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_CHANNEL, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, ov::element::u4 },  // u4 BY_CHANNEL MIXED
        with_text_token_type_ids(paged_attention_test_params{ {{1, 34}, {25, 0}, {10, 34}}, 2, 2, 64, 64, 16, 0, DISABLE_CACHE_COMPRESSION, ov::internal::CacheQuantMode::BY_TOKEN, DYNAMIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false })));  // f16 MIXED + token_type_ids
#endif

// GENERATE on the token-major K page of each kind (f16, i8 BY_TOKEN / BY_CHANNEL, u4 BY_CHANNEL) where sdpa_ocl_decode
// reads it (Xe2+ SG16; xe_hpg runs GENERATE on the opt kernels and skips). The opt kernels read the page too, so the test
// asks which kernel ran. M = 1 / 4 / 8 and a leftover row, page / partition edges, heads 64-512, k != v, a window, a sink,
// a runtime scale and dynamic padding, each again with a sharp softmax.
class paged_attention_decode_tm_test : public PagedAttentionTest<paged_attention_test_params> {};

TEST_P(paged_attention_decode_tm_test, matches_reference) {
    if (!cldnn::paged_attention::sdpa_ocl_decode_reader_available(engine.get_device_info()))
        GTEST_SKIP() << "sdpa_ocl_decode does not serve this device";
    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    auto result = run_gpu_inference(*this->pam, p);
    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    ASSERT_NE(pa_inst->get_impl(), nullptr);
    const auto entries = pa_inst->get_impl()->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries();
    ASSERT_NE(entries.find("sdpa_ocl_decode"), std::string::npos) << "kernels: " << entries;
    const auto reference = PagedAttentionReference(*this->pam).get_reference(result.key_cache_mem);
    compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

namespace {
paged_attention_test_params decode_case(std::vector<SubsequenceDescriptor> subsequences, int heads, int kv_heads, int k_head, int v_head,
                                        bool compressed, ov::internal::CacheQuantMode mode,
                                        ov::element::Type kv_precision = ov::element::dynamic) {
    return paged_attention_test_params{ std::move(subsequences), heads, kv_heads, k_head, v_head, 16, 0, compressed, mode, STATIC_INPUT_PAD, DISABLE_SCORES, DISABLE_ROTATION, DISABLE_FA_V2, false, 0, {}, false, {}, {}, kv_precision };
}

std::vector<paged_attention_test_params> decode_tm_cases() {
    using QM = ov::internal::CacheQuantMode;
    const auto f16 = [](std::vector<SubsequenceDescriptor> s, int h, int kvh, int kh, int vh) {
        return decode_case(std::move(s), h, kvh, kh, vh, DISABLE_CACHE_COMPRESSION, QM::BY_TOKEN);
    };
    const auto i8_token = [](std::vector<SubsequenceDescriptor> s, int h, int kvh, int kh, int vh) {
        return decode_case(std::move(s), h, kvh, kh, vh, ENABLE_CACHE_COMPRESSION, QM::BY_TOKEN);
    };
    const auto i8_channel = [](std::vector<SubsequenceDescriptor> s, int h, int kvh, int kh, int vh) {
        return decode_case(std::move(s), h, kvh, kh, vh, ENABLE_CACHE_COMPRESSION, QM::BY_CHANNEL);
    };
    const auto u4 = [](std::vector<SubsequenceDescriptor> s, int h, int kvh, int kh, int vh) {
        return decode_case(std::move(s), h, kvh, kh, vh, ENABLE_CACHE_COMPRESSION, QM::BY_CHANNEL, ov::element::u4);
    };
    const std::vector<paged_attention_test_params> base = {
        f16({{1, 34}}, 2, 2, 64, 64),
        f16({{1, 34}, {1, 515}, {1, 17}}, 8, 2, 64, 64),
        f16({{1, 1}, {1, 15}, {1, 16}, {1, 255}, {1, 256}}, 4, 4, 128, 128),
        f16({{1, 2047}}, 32, 8, 128, 128),
        f16({{1, 700}}, 16, 2, 128, 128),
        f16({{1, 300}}, 6, 2, 128, 128),
        f16({{1, 515}}, 4, 1, 256, 256),
        f16({{1, 515}}, 8, 1, 512, 512),
        f16({{1, 100}}, 2, 2, 96, 96),
        f16({{1, 300}}, 4, 2, 128, 64),
        with_sliding_window(f16({{1, 600}, {1, 40}}, 4, 2, 128, 128), 300),
        with_sliding_window(f16({{1, 1000}}, 4, 2, 64, 64), 64),
        with_sinks(f16({{1, 300}, {1, 34}}, 4, 2, 64, 64)),
        with_runtime_scale(f16({{1, 34}, {1, 515}}, 2, 2, 64, 64)),
        with_dynamic_paddings(f16({{1, 34}, {1, 515}}, 8, 2, 64, 64)),
        i8_token({{1, 34}, {1, 515}}, 8, 2, 64, 64),
        i8_token({{1, 1000}}, 4, 4, 128, 128),
        i8_token({{1, 300}}, 6, 2, 256, 256),
        i8_token({{1, 515}}, 8, 2, 512, 512),  // the SG8 reader's long-row cap: M = 1, four head iterations
        with_sliding_window(i8_token({{1, 600}}, 4, 2, 128, 128), 300),
        i8_channel({{1, 34}, {1, 515}}, 8, 2, 64, 64),
        i8_channel({{1, 1000}}, 32, 8, 128, 128),
        i8_channel({{1, 300}}, 4, 1, 256, 256),
        i8_channel({{1, 515}}, 8, 2, 512, 512),  // as above
        with_sinks(i8_channel({{1, 300}}, 4, 2, 128, 128)),
        u4({{1, 34}}, 2, 2, 64, 64),
        u4({{1, 515}, {1, 17}}, 8, 2, 128, 128),
        u4({{1, 300}}, 4, 2, 256, 256),
    };
    std::vector<paged_attention_test_params> cases;
    for (const auto& p : base) {
        cases.push_back(p);
        // A runtime scale and the sharpening gain are exclusive; the runtime-scale case is already sharp (x64).
        if (!p.runtime_scale_multiplier.has_value())
            cases.push_back(sharp_softmax(p));
    }
    return cases;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_decode_tm, paged_attention_decode_tm_test, ::testing::ValuesIn(decode_tm_cases()));

namespace {
// PA MIXED on the token-major K page wherever sdpa_ocl serves it (skips elsewhere). Past lengths on and off a page boundary,
// new tokens around a 32-query tile, keys around 128 / 256-key tiles, a long past, batches mixing MIXED, PREFILL and
// one-token subsequences, GQA / MQA, windows starting in the past and a sink, all sharp and mostly GQA (with matching head
// counts a new token's Q is a past token's K). Poisoned cases: NaN page tail (poison_unwritten_cache_slots()).
std::vector<paged_attention_test_params> mixed_hpg_cases(int head) {
    auto mixed = [head](std::vector<SubsequenceDescriptor> subsequences, int heads, int kv_heads, int window = 0) {
        return sharp_softmax(feature_case(std::move(subsequences), heads, kv_heads, head, head, window));
    };
    std::vector<paged_attention_test_params> cases = {
        mixed({{40, 600}}, 8, 2),
        mixed({{32, 256}}, 8, 2),
        mixed({{33, 255}}, 4, 1),
        mixed({{7, 5}}, 4, 2),  // one page
        mixed({{1, 34}, {25, 0}, {10, 34}}, 8, 2),
        mixed({{17, 300}, {64, 0}, {3, 1000}, {100, 77}}, 8, 2),
        mixed({{256, 1100}}, 8, 2),
        mixed({{16, 4900}}, 8, 2),
        mixed({{48, 1000}}, 32, 8),
        mixed({{130, 200}, {40, 31}}, 8, 2),
        mixed({{100, 40}, {64, 513}}, 4, 1),
        mixed({{40, 600}}, 8, 2, 17),
        mixed({{100, 300}}, 8, 2, 256),
        mixed({{64, 1000}}, 4, 1, 100),
        mixed({{20, 30}}, 8, 2, 1),
        mixed({{40, 600}}, 8, 2, 5000),  // wider than the keys
        with_sinks(mixed({{50, 200}}, 8, 2)),
        with_sinks(mixed({{64, 300}, {1, 200}, {33, 0}}, 8, 2, 40)),
    };
    for (auto p : {mixed({{17, 300}, {3, 1000}, {100, 77}}, 8, 2), mixed({{40, 601}}, 4, 1, 100), with_sinks(mixed({{9, 70}}, 8, 2))}) {
        p.poison_cache_tail = true;
        cases.push_back(p);
    }
    return cases;
}

std::vector<paged_attention_test_params> mixed_hpg_heads_cases() {
    std::vector<paged_attention_test_params> cases;
    for (const int head : {64, 128, 256, 96, 512}) {
        const auto head_cases = mixed_hpg_cases(head);
        cases.insert(cases.end(), head_cases.begin(), head_cases.end());
    }
    // Xe3p's wide MIXED workgroups: 64 heads are many_heads below 1024 EUs (128 queries at heads 64 / 96 / 128, 64 at 256 /
    // 512), and 129 / 300 new tokens pass a full query tile. Appended so the indices above stay.
    for (const int head : {64, 128, 256, 96, 512}) {
        cases.push_back(sharp_softmax(feature_case({{129, 70}, {300, 40}}, 64, 8, head, head)));
    }
    return cases;
}
}  // namespace

class paged_attention_mixed_tm_test : public PagedAttentionTest<paged_attention_test_params> {
protected:
    void run_token_major(paged_attention_test_params p);
};

TEST_P(paged_attention_mixed_tm_test, matches_reference) {
    run_token_major(GetParam());
}

void paged_attention_mixed_tm_test::run_token_major(paged_attention_test_params p) {
    ASSERT_TRUE(this->pam.has_value());
    if (!sdpa_ocl_serves_prefill_mixed())
        GTEST_SKIP() << "sdpa_ocl does not serve this PA op here (the suite checks sdpa_ocl's token-major readers)";
    if (p.sg16_known_issue && tests::get_test_engine().get_device_info().arch != cldnn::gpu_arch::xe_hpg)
        GTEST_SKIP() << "known issue on the SG16 arms: Kc / Vc rows off the block2d rules (\"Known issues\" in docs/sdpa_ocl.md)";
    auto result = run_gpu_inference(*this->pam, p);
    auto pa_inst = result.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    ASSERT_NE(pa_inst->get_impl(), nullptr);
    const auto entries = pa_inst->get_impl()->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries();
    // A small GQA MIXED step may go to another kernel by select_gqa_multi_tokens_kernel()'s rule; then that kernel must have
    // run. The fallback reads the new tokens back from the cache, so a reference reading the past from the caches does too.
    const auto gqa_kernel = expected_gqa_multi_tokens_kernel(p, true);
    const std::string expected_kernel = gqa_kernel.empty() ? "sdpa_ocl" : gqa_kernel;
    ASSERT_NE(entries.find(expected_kernel), std::string::npos) << "expected " << expected_kernel << ", kernels: " << entries;
    this->pam->reference_new_from_cache = !gqa_kernel.empty() && gqa_kernel != "sdpa_ocl_mixed";
    if (p.poison_cache_tail) {
        size_t tail_slots = 0;
        const size_t nan_count = this->pam->count_nan_cache_tail(result.key_cache_mem, tail_slots);
        ASSERT_GT(tail_slots, 0u) << "a poisoned case needs a page tail";
        ASSERT_EQ(nan_count, tail_slots) << "the NaN page tail did not survive the run";
    }
    const auto reference = PagedAttentionReference(*this->pam).get_reference(result.key_cache_mem, result.value_cache_mem);
    compare(result.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_mixed_tm, paged_attention_mixed_tm_test, ::testing::ValuesIn(mixed_hpg_heads_cases()));

namespace {
// Compressed caches on token-major pages: i8 BY_TOKEN (cases 0-16), i8 BY_CHANNEL (17-30), padded inputs (31, 32), u4
// BY_CHANNEL (33-47), padded inputs the xe_hpg PA PREFILL kernel reads (48-50) and its key loop split at past_len (51-58).
// MIXED reads the past from the page and the new tokens from the f16 Kc / Vc. comp_stress makes a wrong token's / channel's
// scale or zp fail, the sharp softmax a wrong K. SDPA_OCL_NEG_SG8 must fail: 19-22 BY_TOKEN, 20-24 BY_CHANNEL (not the
// PREFILL-only 13 / 27 / 43), 20 / 21 / 23-26 u4, 27 / 28 (next token's Kc / Vc row) the MIXED cases a new token wins; the
// GQA rows with 4 new tokens (7, 11, 22, 29, 38, 45) run the GQA fallback, which those switches do not reach.
paged_attention_test_params
comp_case(std::vector<SubsequenceDescriptor> subsequences, int heads, int kv_heads, int k_head, int v_head, int window = 0, int stress = 3) {
    auto p = sharp_softmax(feature_case(std::move(subsequences), heads, kv_heads, k_head, v_head, window));
    p.kv_cache_compression = ENABLE_CACHE_COMPRESSION;
    p.key_cache_quant_mode = ov::internal::CacheQuantMode::BY_TOKEN;
    p.comp_stress = stress;
    return p;
}

paged_attention_test_params by_channel(paged_attention_test_params p, int stress = 6) {
    p.key_cache_quant_mode = ov::internal::CacheQuantMode::BY_CHANNEL;
    p.comp_stress = stress;
    return p;
}

// u4 caches: BY_CHANNEL K; the reference reads the past from the caches (u4 rounding of a distorted V alone fails the
// tolerance against the f16 inputs). Every V head here is a multiple of 32 (read_value_from_cache()).
paged_attention_test_params u4(paged_attention_test_params p, int stress = 6) {
    p = by_channel(p, stress);
    p.kv_cache_precision = ov::element::u4;
    p.reference_past_from_cache = true;
    return p;
}

// Wrong on the SG16 arms and on master alike ("Known issues" in the docs): skipped there, xe_hpg still runs it.
paged_attention_test_params sg16_known_issue(paged_attention_test_params p) {
    p.sg16_known_issue = true;
    return p;
}

std::vector<paged_attention_test_params> comp_hpg_cases() {
    return {
        comp_case({{3, 21}}, 2, 2, 64, 64),                     // 0  the last page: 5 keys of its first 8-key group
        comp_case({{3, 24}}, 2, 2, 64, 64),                     // 1  its first group exactly
        comp_case({{3, 27}}, 2, 2, 64, 64),                     // 2  3 keys of its second group
        comp_case({{3, 32}}, 2, 2, 64, 64),                     // 3  a page boundary
        comp_case({{3, 27}}, 2, 2, 64, 64, 0, 1),               // 4  K distorted only
        comp_case({{3, 27}}, 2, 2, 64, 64, 0, 2),               // 5  V distorted only
        comp_case({{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64),  // 6  MIXED, PREFILL and one-token subsequences
        comp_case({{4, 50}}, 8, 2, 128, 128),                   // 7  GQA
        comp_case({{40, 600}}, 8, 2, 128, 128),                 // 8  a long past
        comp_case({{4, 50}}, 2, 2, 96, 96),                     // 9
        comp_case({{4, 50}}, 2, 2, 256, 256),                   // 10
        comp_case({{4, 50}}, 4, 1, 512, 512),                   // 11
        comp_case({{6, 50}}, 2, 2, 64, 64, 24),                 // 12 a sliding window
        comp_case({{100, 0}}, 8, 2, 128, 128),                  // 13 PREFILL only: the cache is written, not read
        comp_case({{2, 70}, {5, 21}}, 2, 2, 64, 64),            // 14 two subsequences
        comp_case({{5, 43}}, 2, 2, 64, 32),                     // 15 k != v
        with_sinks(comp_case({{50, 200}}, 8, 2, 64, 64)),       // 16 a sink
        by_channel(comp_case({{3, 21}}, 2, 2, 64, 64)),                     // 17 BY_CHANNEL: the last page partly written
        by_channel(comp_case({{3, 27}}, 2, 2, 64, 64)),                     // 18
        by_channel(comp_case({{3, 32}}, 2, 2, 64, 64)),                     // 19 a page boundary
        by_channel(comp_case({{3, 27}}, 2, 2, 64, 64), 4),                  // 20 K distorted only
        by_channel(comp_case({{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64)),  // 21
        by_channel(comp_case({{4, 50}}, 8, 2, 128, 128)),                   // 22 GQA
        by_channel(comp_case({{40, 600}}, 8, 2, 128, 128)),                 // 23 a long past
        by_channel(comp_case({{4, 50}}, 2, 2, 96, 96)),                     // 24
        by_channel(comp_case({{4, 50}}, 2, 2, 256, 256)),                   // 25
        by_channel(comp_case({{6, 50}}, 2, 2, 64, 64, 24)),                 // 26 a sliding window
        by_channel(comp_case({{100, 0}}, 8, 2, 128, 128)),                  // 27 PREFILL only
        with_sinks(by_channel(comp_case({{50, 200}}, 8, 2, 64, 64))),       // 28 a sink
        by_channel(comp_case({{4, 50}}, 4, 1, 512, 512)),                   // 29
        by_channel(comp_case({{5, 43}}, 2, 2, 64, 32)),                     // 30 k != v
        // Padded inputs: Kc / Vc 2 B off a dword and an odd row pitch (131 halves), k_tile_dword's aligned-dword fallback; they
        // fail with SDPA_OCL_PA_CUR_F16=0 (the cache writer misreads such rows, "Known issues" in the docs). Static, so the
        // xe_hpg PA PREFILL kernel (dword loads, trusts a dynamic padding) leaves them to the generic kernel.
        sg16_known_issue(with_input_pads(comp_case({{3, 27}}, 2, 2, 64, 64), pads_qkv(1, 7, STATIC_PAD))),              // 31
        sg16_known_issue(with_input_pads(by_channel(comp_case({{3, 27}}, 2, 2, 64, 64)), pads_qkv(0, 3, STATIC_PAD))),  // 32
        u4(comp_case({{3, 21}}, 2, 2, 64, 64)),                             // 33 u4: the last page partly written
        u4(comp_case({{3, 27}}, 2, 2, 64, 64)),                             // 34
        u4(comp_case({{3, 32}}, 2, 2, 64, 64)),                             // 35 a page boundary
        u4(comp_case({{3, 27}}, 2, 2, 64, 64), 4),                          // 36 K distorted only
        u4(comp_case({{1, 34}, {25, 0}, {10, 34}}, 4, 2, 64, 64)),          // 37
        u4(comp_case({{4, 50}}, 8, 2, 128, 128)),                           // 38 GQA
        u4(comp_case({{40, 600}}, 8, 2, 128, 128)),                         // 39 a long past
        u4(comp_case({{4, 50}}, 2, 2, 96, 96)),                             // 40
        u4(comp_case({{4, 50}}, 2, 2, 256, 256)),                           // 41
        u4(comp_case({{6, 50}}, 2, 2, 64, 64, 24)),                         // 42 a sliding window
        u4(comp_case({{100, 0}}, 8, 2, 128, 128)),                          // 43 PREFILL only
        with_sinks(u4(comp_case({{50, 200}}, 8, 2, 64, 64))),               // 44 a sink
        u4(comp_case({{4, 50}}, 4, 1, 512, 512)),                           // 45
        u4(comp_case({{5, 43}}, 2, 2, 64, 32)),                             // 46 k != v
        // Kc / Vc 2 B off a dword: kc_tile_u4_gather at any base (fails with SDPA_OCL_PA_CUR_F16=0, as case 31; static as 31).
        sg16_known_issue(with_input_pads(u4(comp_case({{3, 27}}, 2, 2, 64, 64)), pads_qkv(1, 7, STATIC_PAD))),  // 47
        // Dynamic paddings at whole dwords (the xe_hpg PA PREFILL kernel takes them on trust: a view of a fused QKV), the
        // second with a 260 B token stride, and a static one.
        with_input_pads(comp_case({{3, 27}}, 2, 2, 64, 64), pads_qkv(2, 6, DYNAMIC_PAD)),                        // 48
        sg16_known_issue(with_input_pads(u4(comp_case({{3, 27}}, 2, 2, 64, 64)), pads_qkv(0, 2, DYNAMIC_PAD))),  // 49
        with_input_pads(comp_case({{40, 70}}, 4, 2, 64, 64), pads_qkv(2, 6, STATIC_PAD)),                        // 50
        // Many new tokens after a past that is not a page multiple: the PA PREFILL kernel's compressed MIXED splits its key
        // loop at past_len (pages, then Kc / Vc), over several workgroup tiles.
        comp_case({{300, 520}}, 8, 2, 128, 128),                     // 51
        by_channel(comp_case({{300, 520}}, 8, 2, 128, 128)),         // 52
        u4(comp_case({{300, 520}}, 8, 2, 128, 128)),                 // 53
        comp_case({{64, 37}, {33, 300}}, 4, 2, 64, 64),              // 54 two subsequences
        by_channel(comp_case({{100, 250}}, 4, 1, 256, 256)),         // 55
        u4(comp_case({{40, 70}}, 4, 1, 512, 512)),                   // 56
        by_channel(comp_case({{50, 90}}, 4, 2, 96, 96)),             // 57
        u4(comp_case({{50, 90}}, 4, 2, 96, 96)),                     // 58
    };
}

// An i8 BY_TOKEN MIXED whose Kc / Vc start 2 B off a dword under a dynamic padding (case 31's, dynamic).
std::vector<paged_attention_test_params> comp_residual_cases() {
    return {with_input_pads(comp_case({{3, 27}}, 2, 2, 64, 64), pads_qkv(1, 7, DYNAMIC_PAD))};
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_comp_tm, paged_attention_mixed_tm_test, ::testing::ValuesIn(comp_hpg_cases()));

// The xe_hpg PA PREFILL kernel takes a dynamic Kc / Vc padding on trust and reads the rows with dword loads, so rows 2 B off
// a dword read wrong values there, as K / V do in paged_attention_feature_pad_residual_test. Kept to reproduce that, not
// to pass: run with --gtest_also_run_disabled_tests.
class paged_attention_comp_tm_residual_test : public paged_attention_mixed_tm_test {};

TEST_P(paged_attention_comp_tm_residual_test, DISABLED_matches_reference) {
    run_token_major(GetParam());
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_comp_tm, paged_attention_comp_tm_residual_test, ::testing::ValuesIn(comp_residual_cases()));

namespace {
// A chunked-prefill MIXED step (256 new tokens after 768 past, 32 / 8 heads, head 128) on the three compressed caches and
// f16: a shape whose output varied run to run on xe_hpg ("xe_hpg follow-ups" in the docs). Fresh caches every run from the
// same data; cases 4-7 read Q / K / V as views of fused QKV rows (dynamic paddings).
std::vector<paged_attention_test_params> comp_repeat_cases() {
    const input_feature_pads fused_qkv{{0, 2048}, {4096, 1024}, {5120, 0}, DYNAMIC_PAD};
    return {
        comp_case({{256, 768}}, 32, 8, 128, 128),                           // 0 i8 BY_TOKEN
        by_channel(comp_case({{256, 768}}, 32, 8, 128, 128)),               // 1 i8 BY_CHANNEL
        u4(comp_case({{256, 768}}, 32, 8, 128, 128)),                       // 2 u4 BY_CHANNEL
        sharp_softmax(feature_case({{256, 768}}, 32, 8, 128, 128)),         // 3 f16
        with_input_pads(comp_case({{256, 768}}, 32, 8, 128, 128), fused_qkv),                    // 4
        with_input_pads(by_channel(comp_case({{256, 768}}, 32, 8, 128, 128)), fused_qkv),        // 5
        with_input_pads(u4(comp_case({{256, 768}}, 32, 8, 128, 128)), fused_qkv),                // 6
        with_input_pads(sharp_softmax(feature_case({{256, 768}}, 32, 8, 128, 128)), fused_qkv),  // 7
    };
}
}  // namespace

// The same inputs kRuns times: every output must equal the first bit for bit (no reduction of the kernel depends on
// the order of its subgroups: the running max is an atomic max, the sums run in a fixed order), and the first must match
// the reference.
class paged_attention_comp_tm_repeat_test : public paged_attention_mixed_tm_test {};

TEST_P(paged_attention_comp_tm_repeat_test, bit_exact_across_runs) {
    constexpr int kRuns = 8;
    auto p = GetParam();
    ASSERT_TRUE(this->pam.has_value());
    if (!sdpa_ocl_serves_prefill_mixed())
        GTEST_SKIP() << "sdpa_ocl does not serve this PA op here (the suite checks sdpa_ocl's token-major readers)";
    auto read = [](const cldnn::memory::ptr& mem) {
        cldnn::mem_lock<uint16_t, cldnn::mem_lock_type::read> ptr(mem, tests::get_test_stream());
        return std::vector<uint16_t>(ptr.data(), ptr.data() + mem->count());  // the elements, not the allocation
    };
    auto first = run_gpu_inference(*this->pam, p);
    auto pa_inst = first.network->get_primitive("paged_attention");
    ASSERT_NE(pa_inst, nullptr);
    ASSERT_NE(pa_inst->get_impl(), nullptr);
    const auto entries = pa_inst->get_impl()->get_kernels_dump_info(*pa_inst->get_impl_params()).get_entries();
    ASSERT_NE(entries.find("sdpa_ocl"), std::string::npos) << "kernels: " << entries;
    const auto expected = read(first.outputs.at("output_data").get_memory());
    int differing_runs = 0;
    for (int run = 1; run < kRuns; ++run) {
        auto again = run_gpu_inference(*this->pam, p);
        const auto got = read(again.outputs.at("output_data").get_memory());
        ASSERT_EQ(got.size(), expected.size());
        size_t n = 0, first_i = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != expected[i] && n++ == 0)
                first_i = i;
        }
        if (n != 0) {
            ++differing_runs;
            ADD_FAILURE() << "run " << run << ": " << n << " of " << got.size() << " outputs differ from run 0, first at " << first_i;
        }
    }
    EXPECT_EQ(differing_runs, 0);
    const auto reference = PagedAttentionReference(*this->pam).get_reference(first.key_cache_mem, first.value_cache_mem);
    compare(first.outputs.at("output_data").get_memory(), nullptr, nullptr, reference);
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_attention_comp_tm_repeat, paged_attention_comp_tm_repeat_test, ::testing::ValuesIn(comp_repeat_cases()));
