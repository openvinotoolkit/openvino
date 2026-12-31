// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/x64/dft_uni_kernel.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>

namespace ov::intel_cpu {
namespace {

template <dnnl::impl::cpu::x64::cpu_isa_t isa>
void check_split_fft_stage() {
    constexpr size_t n_complex = 32;
    constexpr size_t stage_blocks = 2;
    constexpr size_t block_size = n_complex / stage_blocks;

    // Stage 2 of the inverse FFT uses the twiddle pairs (1, 0) and (0, 1).
    const std::array<float, 6> twiddles = {1.f, 0.f, 1.f, 0.f, 0.f, 1.f};
    std::array<float, 2 * n_complex> input{};
    input[block_size] = 1.f;      // Odd input of block 0.
    input[3 * block_size] = 1.f;  // Odd input of block 1.

    std::array<float, 2 * n_complex> expected{};
    expected[0] = 1.f;
    expected[n_complex] = -1.f;
    expected[block_size + 1] = 1.f;
    expected[n_complex + block_size + 1] = -1.f;

    jit_uni_fft_kernel_f32<isa> generated_kernel;
    generated_kernel.create_ker();
    const jit_uni_fft_kernel& kernel = generated_kernel;

    std::array<float, 2 * n_complex> batched{};
    const auto batch_args =
        make_fft_block_args(input.data(), batched.data(), twiddles.data(), n_complex, 0, stage_blocks, block_size);
    kernel(&batch_args);
    ASSERT_EQ(batched, expected);

    std::array<float, 2 * n_complex> split{};
    for (size_t block = 0; block < stage_blocks; ++block) {
        const auto split_args =
            make_fft_block_args(input.data(), split.data(), twiddles.data(), n_complex, block, 1, block_size);
        kernel(&split_args);
    }
    EXPECT_EQ(split, expected);
}

TEST(DFTJitKernel, SplitStageUsesStageTwiddles) {
    using namespace dnnl::impl::cpu::x64;
    if (mayiuse(avx512_core)) {
        check_split_fft_stage<avx512_core>();
    } else if (mayiuse(avx2)) {
        check_split_fft_stage<avx2>();
    } else {
        GTEST_SKIP() << "FFT JIT requires AVX2 or AVX-512.";
    }
}

}  // namespace
}  // namespace ov::intel_cpu
