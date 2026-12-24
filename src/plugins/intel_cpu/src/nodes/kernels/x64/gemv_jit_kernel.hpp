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

enum class gemv_activation : uint8_t {
    swish,          // z * sigmoid(z)
    sigmoid,        // sigmoid(z)
    twice_sigmoid,  // 2 * sigmoid(z)
};

struct jit_gemv_compile_params {
    size_t rows = 1;                                  // activation rows, 1..8
    size_t k = 0;                                     // elements per channel (and per activation row)
    size_t group_size = 0;                            // elements per scale; 0 for float weights (no scales)
    ov::element::Type weights_prc = ov::element::u4;  // f32, f16, bf16, u8, i8, u4 or i4
    ov::element::Type x_prc = ov::element::bf16;      // activations: bf16 or f32
    ov::element::Type scale_prc = ov::element::f16;   // f16, bf16 or f32; the default for float weights
    ov::element::Type dst_prc = ov::element::f32;     // f32 or bf16
    gemv_activation activation = gemv_activation::swish;
    bool scales_per_tensor = false;       // one scale for the whole matrix (then the zero point too)
    bool has_zero_points = false;         // of the weights type; else the zero point is 0
    bool zero_points_per_tensor = false;  // one zero point for the whole matrix

    [[nodiscard]] size_t hash() const;
    bool operator==(const jit_gemv_compile_params& rhs) const;
};

// dot[r, j] = sum_k x[r, k] * W[j, k], then dst[r, j] = activation(scale * dot[r, j]). Weights [n, k], scales and zero
// points [n, k / group_size], all flat. The pointers address the first channel; dot and dst may alias for f32.
struct jit_gemv_call_args {
    const void* x;               // bf16 or f32 [rows, k]
    const uint8_t* weights;      // first channel
    const void* scales;          // scales of the first channel
    const uint8_t* zero_points;  // base of all zero points, or null
    float* dot;                  // f32 tile, row r at dot_stride_bytes * r
    void* dst;                   // output, row r at dst_stride_bytes * r
    size_t channels;
    size_t dot_stride_bytes;
    size_t dst_stride_bytes;
    size_t zero_point_first;  // flat element index of the zero point of the first channel and group
    float scale;              // multiplies the dot products before the activation
};

// Phase 1: a per-type loader decodes the weights with the scale applied, then vdpbf16ps or vfmadd231ps against x.
// Phase 2: the activation over the tile phase 1 wrote.
struct gemv_jit_kernel : public JitKernel<jit_gemv_compile_params, jit_gemv_call_args> {
    DECLARE_CPU_JIT_AUX_FUNCTIONS(gemv_jit_kernel)

    static constexpr size_t max_rows = 8;

    explicit gemv_jit_kernel(const jit_gemv_compile_params& jcp);
    ~gemv_jit_kernel() override;

    // Whether the host and the parameters allow the kernel.
    static bool supports(const jit_gemv_compile_params& jcp);

private:
    static constexpr size_t vec_elems = 16;
    static constexpr size_t max_chunk_elems = 128;  // elements unrolled between two loop iterations
    static constexpr size_t step_elems_bf16 = 32;   // one zmm of bf16
    static constexpr size_t step_elems_f32 = 16;    // one zmm of f32
    static constexpr int nibble_spread_shift = 12;  // moves the high nibble of a byte into the second word of its dword
    static constexpr int ternlog_or_and = 0xA8;     // vpternlogd: (a | b) & c
    static constexpr uint32_t nibble_mask = 0x000F000F;
    // Channels per block for each row count.
    static constexpr size_t channel_blocks[max_rows] = {6, 4, 4, 3, 3, 2, 2, 2};

    // Registers. Phase 1 is the dot-product blocks; phase 2 (activation) starts after it, so its names reuse phase 1
    // registers on purpose.
    // clang-format off
    static constexpr int gpr_x = Xbyak::Operand::R8;                    // activations
    static constexpr int gpr_w = Xbyak::Operand::R9;                    // weights
    static constexpr int gpr_s = Xbyak::Operand::R10;                   // scales
    static constexpr int gpr_z = Xbyak::Operand::R11;                   // zero points
    static constexpr int gpr_dot = Xbyak::Operand::R12;                 // dot tile
    static constexpr int gpr_channels = Xbyak::Operand::R13;            // channels left
    static constexpr int gpr_dot_stride = Xbyak::Operand::R14;          // tile row stride, bytes
    static constexpr int gpr_zero_point_idx = Xbyak::Operand::R15;      // zero point index
    static constexpr int gpr_group_count = Xbyak::Operand::RBX;         // groups left
    static constexpr int gpr_chunk_count = Xbyak::Operand::RBP;         // chunks left
    static constexpr int gpr_tmp = Xbyak::Operand::RAX;                 // scratch
    static constexpr int gpr_tmp2 = Xbyak::Operand::RSI;                // scratch
    static constexpr int gpr_tile_row = Xbyak::Operand::RDX;            // tile row while storing sums
    // Phase 2.
    static constexpr int gpr_dot_row = gpr_x;                           // dot row
    static constexpr int gpr_out_row = gpr_w;                           // output row
    static constexpr int gpr_count = gpr_s;                             // channels left in the row
    static constexpr int gpr_src = gpr_z;                               // dot read pointer
    static constexpr int gpr_dot_step = gpr_dot;                        // dot row stride
    static constexpr int gpr_out_step = gpr_channels;                   // output row stride
    static constexpr int gpr_all_channels = gpr_dot_stride;             // channels of the call
    static constexpr int gpr_out = gpr_zero_point_idx;                  // output write pointer
    static constexpr int gpr_rows_left = gpr_group_count;               // rows left
    static constexpr int gpr_tail_mask = gpr_tile_row;                  // tail mask bits
    static constexpr int gpr_shift = Xbyak::Operand::RCX;               // tail mask shift (cl); abi_param1 on Windows
    static constexpr int gpr_injector_table = gpr_tmp;                  // owned by the injector

    static constexpr int vreg_iota = 28;                                // 4-bit: 0..15, whole kernel
    static constexpr int vreg_tmp1 = 29;                                // scale of the group
    static constexpr int vreg_tmp0 = 30;                                // decode scratch
    static constexpr int vreg_mask = 31;                                // 4-bit: nibble mask, whole kernel
    // Phase 2.
    static constexpr int vreg_value = 0;                                // dot value
    static constexpr int vreg_scale = 1;                                // scale broadcast
    static constexpr int vreg_result = 2;                               // value before the store
    static constexpr int vreg_injector_aux_first = 3;                   // injector scratch, count from the injector

    static constexpr int opmask_tail = 1;                               // tail of the channel loop
    static constexpr int opmask_injector = 2;                           // owned by the injector
    // clang-format on

    static_assert(gpr_shift == Xbyak::Operand::RCX, "gemv_jit_kernel: the tail mask shifts by cl");
    static_assert(opmask_tail != opmask_injector, "gemv_jit_kernel: the tail mask is not the injector's");

    // Vectors of a block: accumulators, decoded weights, loader state 0 and 1. The block must stay below vreg_iota.
    struct block_vregs {
        int acc;
        int w;
        int state0;
        int state1;
    };
    static constexpr block_vregs block_layout(size_t rows, size_t ch) {
        const auto c = static_cast<int>(ch);
        const auto w = static_cast<int>(rows * ch);
        return {0, w, w + c, w + 2 * c};
    }

    void generate() override;

    // Load emitters of the float weights, keyed by precision and count.
    std::unordered_map<size_t, std::unique_ptr<jit_emitter>> m_emitters;
};

}  // namespace ov::intel_cpu::kernel
