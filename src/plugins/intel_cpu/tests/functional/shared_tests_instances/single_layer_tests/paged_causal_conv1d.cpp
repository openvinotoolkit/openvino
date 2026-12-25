// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/single_op/paged_causal_conv1d.hpp"

#include "openvino/runtime/system_conf.hpp"

namespace ov::test {

TEST_P(PagedCausalConv1DLayerTest, Inference) {
    const auto& p = GetParam();
    // On platforms without native f16/bf16 support, the CPU plugin may insert a Reorder
    // between the input Parameter and the PagedCausalConv1D node, converting conv_state_table
    // to f32. The kernel then writes updated state into this intermediate f32 buffer, but
    // the test reads back the original f16/bf16 Parameter tensor which remains stale.
    if (p.element_type == ov::element::f16 && !ov::with_cpu_x86_avx512_core_fp16())
        GTEST_SKIP() << "Platform does not natively support f16.";
    if (p.element_type == ov::element::bf16 && !ov::with_cpu_x86_bfloat16())
        GTEST_SKIP() << "Platform does not natively support bf16.";
    run();
}

// PagedCausalConv1DLayerParams fields:
//   hidden_size, kernel_size, has_bias,
//   seq_lengths_sets (multiple sets for dynamic shapes),
//   cache_intervals_sets (matching intervals),
//   element_type, target_device, dilation (defaults to 1)

std::vector<PagedCausalConv1DLayerParams> paged_conv1d_test_cases = {
    // --- Static shape tests (single seq_lengths set) ---
    // Basic: single sequence, interval=1
    {1, 3, true, {{2}}, {{1}}, ov::element::f32, "CPU"},
    // Single sequence, interval=0 (only final flush)
    {1, 3, true, {{2}}, {{0}}, ov::element::f32, "CPU"},
    // Multiple sequences
    {1, 2, true, {{2, 1}}, {{1, 1}}, ov::element::f32, "CPU"},
    // Kernel size 4 with bias
    {1, 4, true, {{3}}, {{1}}, ov::element::f32, "CPU"},
    // No bias
    {1, 2, false, {{2}}, {{2}}, ov::element::f32, "CPU"},
    // Larger hidden size
    {8, 3, true, {{3, 2}}, {{2, 3}}, ov::element::f32, "CPU"},
    {64, 4, true, {{4, 2, 3}}, {{3, 2, 5}}, ov::element::f32, "CPU"},
    // past_lens offset affecting flush schedule
    {1, 2, false, {{3}}, {{2}}, ov::element::f32, "CPU"},
    // Large sequence lengths
    {32, 4, true, {{15, 32, 33}}, {{16, 16, 16}}, ov::element::f32, "CPU"},
    {128, 3, true, {{15, 32, 33}}, {{16, 16, 16}}, ov::element::f32, "CPU"},

    // --- Dynamic shape tests (multiple seq_lengths sets per test case) ---
    // Two iterations with different token counts and sequence counts
    {1, 3, true, {{2}, {3, 1}}, {{1}, {1, 0}}, ov::element::f32, "CPU"},
    // Different number of sequences between iterations
    {8, 3, true, {{3, 2}, {5, 1, 3}}, {{2, 3}, {1, 0, 2}}, ov::element::f32, "CPU"},
    // Varying total tokens significantly
    {64, 4, true, {{4, 2}, {15, 32, 33}}, {{3, 2}, {16, 16, 16}}, ov::element::f32, "CPU"},
    // Three iterations with progressively different shapes
    {32, 3, true, {{2}, {5, 3}, {1, 1, 1, 1}}, {{1}, {2, 0}, {1, 1, 1, 1}}, ov::element::f32, "CPU"},
    // Dynamic with no bias
    {8, 4, false, {{3}, {2, 2}}, {{1}, {1, 1}}, ov::element::f32, "CPU"},
    // Per-token cache interval (speculative decoding) with sequences at least as long as the window
    {64, 4, true, {{4, 5}, {8, 3, 6}}, {{1, 1}, {1, 1, 1}}, ov::element::f32, "CPU"},
    {32, 3, true, {{3, 7}, {4, 2}}, {{1, 1}, {1, 1}}, ov::element::f32, "CPU"},
    // The last channel block (hidden_size % 64) has a scalar tail and keeps the state-based path while block 0 reads
    // the input rows: 72 on AVX-512 (8 channels), 92 on AVX2 and AVX-512 (28 channels)
    {72, 4, true, {{4, 5}, {8, 3, 6}}, {{1, 1}, {1, 1, 1}}, ov::element::f32, "CPU"},
    {92, 3, true, {{3, 7}, {4, 2}}, {{1, 1}, {1, 1}}, ov::element::f32, "CPU"},

    // --- f16 tests with dynamic shapes ---
    {1, 3, true, {{2}, {3, 1}}, {{1}, {1, 0}}, ov::element::f16, "CPU"},
    {8, 3, true, {{3, 2}, {5, 1, 3}}, {{2, 3}, {1, 0, 2}}, ov::element::f16, "CPU"},
    {64, 4, true, {{4, 2}, {15, 32, 33}}, {{3, 2}, {16, 16, 16}}, ov::element::f16, "CPU"},
    {32, 3, true, {{2}, {5, 3}, {1, 1, 1, 1}}, {{1}, {2, 0}, {1, 1, 1, 1}}, ov::element::f16, "CPU"},
    {64, 4, true, {{4, 5}, {8, 3, 6}}, {{1, 1}, {1, 1, 1}}, ov::element::f16, "CPU"},
    {72, 4, true, {{4, 5}, {8, 3, 6}}, {{1, 1}, {1, 1, 1}}, ov::element::f16, "CPU"},

    // --- bf16 tests with dynamic shapes ---
    {1, 3, true, {{2}, {3, 1}}, {{1}, {1, 0}}, ov::element::bf16, "CPU"},
    {8, 3, true, {{3, 2}, {5, 1, 3}}, {{2, 3}, {1, 0, 2}}, ov::element::bf16, "CPU"},
    {64, 4, true, {{4, 2}, {15, 32, 33}}, {{3, 2}, {16, 16, 16}}, ov::element::bf16, "CPU"},
    {32, 3, true, {{2}, {5, 3}, {1, 1, 1, 1}}, {{1}, {2, 0}, {1, 1, 1, 1}}, ov::element::bf16, "CPU"},
    {64, 4, true, {{4, 5}, {8, 3, 6}}, {{1, 1}, {1, 1, 1}}, ov::element::bf16, "CPU"},
    {72, 4, true, {{4, 5}, {8, 3, 6}}, {{1, 1}, {1, 1, 1}}, ov::element::bf16, "CPU"},
    {92, 3, true, {{3, 7}, {4, 2}}, {{1, 1}, {1, 1}}, ov::element::bf16, "CPU"},

    // --- Dilated causal conv (dilation > 1): causal_window = (kernel_size-1)*dilation+1 ---
    // Scalar path: num_taps=2, dilation=2 -> window=3
    {1, 2, true, {{3, 2}}, {{2, 3}}, ov::element::f32, "CPU", /*dilation=*/2},
    // AVX2/AVX512 fast-path num_taps=4 with PLE's ngram_size=3 dilation -> window=10
    {8, 4, true, {{4, 2, 3}}, {{3, 2, 5}}, ov::element::f32, "CPU", /*dilation=*/3},
    // AVX2/AVX512 fast-path num_taps=3, dilation=2 -> window=5, dynamic shapes
    {32, 3, true, {{2}, {5, 3}, {1, 1, 1, 1}}, {{1}, {2, 0}, {1, 1, 1, 1}}, ov::element::f32, "CPU", /*dilation=*/2},
    // Sequences at least as long as the dilated window (10 and 5), with and without a tail block
    {64, 4, true, {{10, 12}, {15, 4, 33}}, {{1, 4}, {16, 1, 0}}, ov::element::f32, "CPU", /*dilation=*/3},
    {64, 4, true, {{10, 12}, {15, 4, 33}}, {{1, 4}, {16, 1, 0}}, ov::element::f16, "CPU", /*dilation=*/3},
    {64, 4, true, {{10, 12}, {15, 4, 33}}, {{1, 4}, {16, 1, 0}}, ov::element::bf16, "CPU", /*dilation=*/3},
    {92, 3, true, {{5, 6}, {9, 3, 17}}, {{1, 0}, {4, 1, 1}}, ov::element::f32, "CPU", /*dilation=*/2},
    {92, 3, true, {{5, 6}, {9, 3, 17}}, {{1, 0}, {4, 1, 1}}, ov::element::bf16, "CPU", /*dilation=*/2},
};

INSTANTIATE_TEST_SUITE_P(smoke_PagedCausalConv1D,
                         PagedCausalConv1DLayerTest,
                         ::testing::ValuesIn(paged_conv1d_test_cases),
                         PagedCausalConv1DLayerTest::getTestCaseName);

}  // namespace ov::test
