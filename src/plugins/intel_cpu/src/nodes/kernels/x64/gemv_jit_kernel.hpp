// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

#include "emitters/plugin/x64/jit_emitter.hpp"
#include "jit_kernel_base.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::kernel {

struct jit_gemv_compile_params {
    size_t rows = 1;                                  // activation rows, 1..8
    size_t k = 0;                                     // elements per channel (and per activation row)
    size_t group_size = 0;                            // elements per scale; 0 for float weights (no scales)
    ov::element::Type weights_prc = ov::element::u4;  // f32, f16, bf16, u8, i8, u4 or i4
    ov::element::Type x_prc = ov::element::bf16;      // activations: bf16 or f32
    ov::element::Type scale_prc = ov::element::f16;   // f16, bf16 or f32; the default for float weights
    bool scales_per_tensor = false;                   // one scale for the whole matrix (then the zero point too)
    bool has_zero_points = false;                     // of the weights type; else the zero point is 0
    bool zero_points_per_tensor = false;              // one zero point for the whole matrix

    [[nodiscard]] size_t hash() const;
    bool operator==(const jit_gemv_compile_params& rhs) const;
};

// dst[r * dst_stride + j] = sum_k x[r, k] * W[j, k] for `channels` channels j, where W = (w - zero point) * scale for
// integer weights and W = w for float weights. Weights [n, k] (4-bit: first element in the low nibble), scales and
// zero points [n, k / group_size] flat; the strides are compile-time constants; the pointers address the first channel.
struct jit_gemv_call_args {
    const void* x;               // bf16 or f32 [rows, k]
    const uint8_t* weights;      // first channel
    const void* scales;          // scales of the first channel
    const uint8_t* zero_points;  // base of all zero points, or null
    float* dst;
    size_t channels;
    size_t dst_stride_bytes;
    size_t zero_point_first;  // flat element index of the zero point of the first channel and group
};

// One loop nest for every weight type: a per-type loader turns one step of the weights (32 elements for bf16
// activations, 16 for f32) into a register of bf16 or f32 values that already hold the scale, and the dot is
// vdpbf16ps or vfmadd231ps against the activations.
struct gemv_jit_kernel : public JitKernel<jit_gemv_compile_params, jit_gemv_call_args> {
    DECLARE_CPU_JIT_AUX_FUNCTIONS(gemv_jit_kernel)

    static constexpr size_t max_rows = 8;

    explicit gemv_jit_kernel(const jit_gemv_compile_params& jcp);
    ~gemv_jit_kernel() override;

    // Whether the parameters allow the kernel.
    static bool supports(const jit_gemv_compile_params& jcp);

private:
    static constexpr size_t vec_elems = 16;
    static constexpr size_t max_chunk_elems = 128;  // elements unrolled between two loop iterations
    static constexpr size_t step_elems_bf16 = 32;   // one zmm of bf16
    static constexpr size_t step_elems_f32 = 16;    // one zmm of f32
    static constexpr int nibble_spread_shift = 12;  // moves the high nibble of a byte into the second word of its dword
    static constexpr int ternlog_or_and = 0xA8;     // vpternlogd: (a | b) & c
    static constexpr uint32_t nibble_mask = 0x000F000F;
    // Vector registers above the accumulators, weights and loader state of a block.
    static constexpr int tmp0_reg = 30;
    static constexpr int tmp1_reg = 29;
    static constexpr int mask_reg = 31;
    static constexpr int iota_reg = 28;  // 4-bit weights: 0..15 as dwords, kept across the loops
    static constexpr int max_block_regs = 29;

    void generate() override;

    // Typed loads of the float weights, one emitter per (precision, count), data emitted at the end of generate().
    std::unordered_map<size_t, std::unique_ptr<jit_emitter>> m_emitters;
};

enum class gemv_activation : uint8_t {
    swish,          // z * sigmoid(z)
    sigmoid,        // sigmoid(z)
    twice_sigmoid,  // 2 * sigmoid(z)
};

struct jit_gemv_epilogue_compile_params {
    gemv_activation activation = gemv_activation::swish;
    ov::element::Type dst_prc = ov::element::f32;  // f32 or bf16

    [[nodiscard]] size_t hash() const;
    bool operator==(const jit_gemv_epilogue_compile_params& rhs) const;
};

// dst[i] = activation(scale * src[i]) for i < count. dst may be src when dst is f32.
struct jit_gemv_epilogue_call_args {
    const float* src;
    void* dst;
    size_t count;
    float scale;
};

struct gemv_epilogue_jit_kernel : public JitKernel<jit_gemv_epilogue_compile_params, jit_gemv_epilogue_call_args> {
    DECLARE_CPU_JIT_AUX_FUNCTIONS(gemv_epilogue_jit_kernel)

    explicit gemv_epilogue_jit_kernel(const jit_gemv_epilogue_compile_params& jcp);

private:
    static constexpr size_t vec_elems = 16;

    void generate() override;
};

}  // namespace ov::intel_cpu::kernel
