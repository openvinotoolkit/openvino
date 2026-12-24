// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/x64/gemv_jit_kernel.hpp"

#include <xbyak/xbyak.h>

#include <common/c_types_map.hpp>
#include <common/utils.hpp>
#include <cpu/x64/cpu_isa_traits.hpp>
#include <cpu/x64/injectors/jit_uni_eltwise_injector.hpp>
#include <cpu/x64/jit_generator.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "emitters/plugin/x64/jit_load_store_emitters.hpp"
#include "jit_kernel_base.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

using namespace dnnl::impl::cpu::x64;
using namespace Xbyak;

namespace ov::intel_cpu::kernel {

namespace {

#define GET_ARG_OFF(field) offsetof(jit_gemv_call_args, field)

bool is_four_bit(const ov::element::Type& prc) {
    return ov::intel_cpu::any_of(prc, ov::element::u4, ov::element::i4);
}

bool is_eight_bit(const ov::element::Type& prc) {
    return ov::intel_cpu::any_of(prc, ov::element::u8, ov::element::i8);
}

bool is_signed(const ov::element::Type& prc) {
    return ov::intel_cpu::any_of(prc, ov::element::i4, ov::element::i8);
}

// Channels processed together for `rows` rows: they share the activation loads.
size_t channel_block(size_t rows) {
    // rows * channels accumulators of at most 16 vectors; more channels share every activation load.
    constexpr size_t kBlocks[gemv_jit_kernel::max_rows] = {6, 4, 4, 3, 3, 2, 2, 2};
    return kBlocks[rows - 1];
}

}  // namespace

size_t jit_gemv_compile_params::hash() const {
    size_t seed = 0;
    seed = dnnl::impl::hash_combine(seed, rows);
    seed = dnnl::impl::hash_combine(seed, k);
    seed = dnnl::impl::hash_combine(seed, weights_prc.hash());
    seed = dnnl::impl::hash_combine(seed, x_prc.hash());
    seed = dnnl::impl::hash_combine(seed, group_size);
    seed = dnnl::impl::hash_combine(seed, static_cast<size_t>(scales_per_tensor));
    seed = dnnl::impl::hash_combine(seed, static_cast<size_t>(has_zero_points));
    seed = dnnl::impl::hash_combine(seed, static_cast<size_t>(zero_points_per_tensor));
    seed = dnnl::impl::hash_combine(seed, scale_prc.hash());
    return seed;
}

bool jit_gemv_compile_params::operator==(const jit_gemv_compile_params& rhs) const {
    return rows == rhs.rows && k == rhs.k && weights_prc == rhs.weights_prc && x_prc == rhs.x_prc &&
           group_size == rhs.group_size && scales_per_tensor == rhs.scales_per_tensor &&
           has_zero_points == rhs.has_zero_points && zero_points_per_tensor == rhs.zero_points_per_tensor &&
           scale_prc == rhs.scale_prc;
}

gemv_jit_kernel::gemv_jit_kernel(const jit_gemv_compile_params& jcp)
    : JitKernel(jit_name(), jcp, jcp.x_prc == ov::element::bf16 ? avx512_core_bf16 : avx512_core) {}

gemv_jit_kernel::~gemv_jit_kernel() = default;

bool gemv_jit_kernel::supports(const jit_gemv_compile_params& jcp) {
    const bool integer = is_four_bit(jcp.weights_prc) || is_eight_bit(jcp.weights_prc);
    const bool floating = ov::intel_cpu::any_of(jcp.weights_prc, ov::element::f32, ov::element::f16, ov::element::bf16);
    if ((!integer && !floating) || ov::intel_cpu::none_of(jcp.x_prc, ov::element::bf16, ov::element::f32) ||
        jcp.rows < 1 || jcp.rows > max_rows || jcp.k == 0 || jcp.k % step_elems_bf16 != 0) {
        return false;
    }
    if (floating) {
        return jcp.group_size == 0 && !jcp.has_zero_points && !jcp.scales_per_tensor;
    }
    if (ov::intel_cpu::none_of(jcp.scale_prc, ov::element::f16, ov::element::bf16, ov::element::f32) ||
        jcp.group_size == 0 || jcp.group_size % step_elems_bf16 != 0) {
        return false;
    }
    if (jcp.scales_per_tensor) {
        return jcp.zero_points_per_tensor || !jcp.has_zero_points;
    }
    return jcp.k % jcp.group_size == 0;
}

void gemv_jit_kernel::generate() {
    const auto& jcp = m_jcp;
    OPENVINO_ASSERT(supports(jcp), "gemv_jit_kernel: unsupported parameters");
    OPENVINO_ASSERT(isValidIsa(m_isa), "gemv_jit_kernel: the host lacks the instruction set of the kernel");

    const size_t rows = jcp.rows;
    const bool four_bit = is_four_bit(jcp.weights_prc);
    const bool eight_bit = is_eight_bit(jcp.weights_prc);
    const bool scaled = four_bit || eight_bit;
    const bool signed_weights = is_signed(jcp.weights_prc);
    const bool bf16_x = jcp.x_prc == ov::element::bf16;
    const size_t step = bf16_x ? step_elems_bf16 : step_elems_f32;
    const size_t x_bytes = jcp.x_prc.size();
    const size_t scale_bytes = jcp.scale_prc.size();
    const auto weight_bytes = [&](size_t elems) {
        return elems * jcp.weights_prc.bitwidth() / 8;
    };

    // Loop structure: groups (one scale and zero point per channel), chunks of a group, unrolled steps of a chunk.
    const size_t groups = scaled && !jcp.scales_per_tensor ? jcp.k / jcp.group_size : 1;
    const size_t group_elems = jcp.k / groups;
    size_t chunk_elems = max_chunk_elems;
    while (group_elems % chunk_elems != 0) {
        chunk_elems /= 2;
    }
    const size_t chunks = group_elems / chunk_elems;
    const size_t steps = chunk_elems / step;

    // Strides between channels. A per-tensor scale or zero point has stride 0 and does not advance with the group.
    const size_t scale_groups = scaled && !jcp.scales_per_tensor ? jcp.k / jcp.group_size : 0;
    const size_t zero_point_groups = scaled && !jcp.zero_points_per_tensor ? jcp.k / jcp.group_size : 0;
    const size_t scale_stride = scale_groups * scale_bytes;
    const size_t group_advance = scale_groups != 0 ? 1 : 0;
    const size_t zero_point_advance = zero_point_groups != 0 ? 1 : 0;
    const size_t weight_stride = weight_bytes(jcp.k);
    const size_t x_stride = jcp.k * x_bytes;
    const size_t block = channel_block(rows);

    const Reg64 reg_x = r8;
    const Reg64 reg_w = r9;
    const Reg64 reg_s = r10;
    const Reg64 reg_z = r11;
    const Reg64 reg_dst = r12;
    const Reg64 reg_channels = r13;
    const Reg64 reg_dst_stride = r14;
    const Reg64 reg_zero_point_index = r15;
    const Reg64 reg_group_count = rbx;
    const Reg64 reg_chunk_count = rbp;
    const Reg64 reg_tmp = rax;
    const Reg64 reg_tmp2 = rsi;
    const Reg64 reg_dst_row = rdx;

    // Vector map for `ch` channels: accumulators, decoded weights, then the loader state of every channel.
    struct Map {
        int acc, w, state0, state1;
    };
    const auto map_for = [&](size_t ch) {
        Map m{};
        const auto c = static_cast<int>(ch);
        m.acc = 0;
        m.w = static_cast<int>(rows * ch);
        m.state0 = m.w + c;
        m.state1 = m.state0 + c;
        OPENVINO_ASSERT(m.state1 + (eight_bit ? c : 0) <= (four_bit ? iota_reg : max_block_regs),
                        "gemv_jit_kernel: out of vector registers");
        return m;
    };

    preamble();
    mov(reg_x, ptr[abi_param1 + GET_ARG_OFF(x)]);
    mov(reg_w, ptr[abi_param1 + GET_ARG_OFF(weights)]);
    mov(reg_s, ptr[abi_param1 + GET_ARG_OFF(scales)]);
    mov(reg_z, ptr[abi_param1 + GET_ARG_OFF(zero_points)]);
    mov(reg_dst, ptr[abi_param1 + GET_ARG_OFF(dst)]);
    mov(reg_channels, ptr[abi_param1 + GET_ARG_OFF(channels)]);
    mov(reg_dst_stride, ptr[abi_param1 + GET_ARG_OFF(dst_stride_bytes)]);
    mov(reg_zero_point_index, ptr[abi_param1 + GET_ARG_OFF(zero_point_first)]);
    Label l_iota;
    if (four_bit) {
        mov(reg_tmp.cvt32(), nibble_mask);
        vpbroadcastd(Zmm(mask_reg), reg_tmp.cvt32());
        vmovdqu32(Zmm(iota_reg), ptr[rip + l_iota]);
    }

    // Scale of channel j and the current group, broadcast to f32 in `dst`.
    const auto emit_scale = [&](const Zmm& dst, size_t j) {
        const Address s_addr = ptr[reg_s + static_cast<int>(j * scale_stride)];
        switch (jcp.scale_prc) {
        case ov::element::f16:
            vpbroadcastw(Ymm(dst.getIdx()), s_addr);
            vcvtph2ps(dst, Ymm(dst.getIdx()));
            break;
        case ov::element::bf16:
            vpbroadcastw(Ymm(dst.getIdx()), s_addr);
            vpmovzxwd(dst, Ymm(dst.getIdx()));
            vpslld(dst, dst, 16);
            break;
        default:
            vbroadcastss(dst, s_addr);
            break;
        }
    };

    // Zero point of channel j and the current group as an integer in reg_tmp2. 4-bit zero points are packed two per
    // byte in flat order, so the nibble follows the parity of the flat index.
    const auto emit_zero_point = [&](size_t j) {
        lea(reg_tmp, ptr[reg_zero_point_index + static_cast<int>(j * zero_point_groups)]);
        if (four_bit) {
            mov(reg_tmp2, reg_tmp);
            shr(reg_tmp2, 1);
            movzx(reg_tmp2.cvt32(), byte[reg_z + reg_tmp2]);
            and_(reg_tmp.cvt32(), 1);
            shl(reg_tmp.cvt32(), 2);
            shrx(reg_tmp2.cvt32(), reg_tmp2.cvt32(), reg_tmp.cvt32());
            and_(reg_tmp2.cvt32(), 0x0F);
            if (signed_weights) {
                xor_(reg_tmp2.cvt32(), 8);
                sub(reg_tmp2.cvt32(), 8);
            }
        } else if (signed_weights) {
            movsx(reg_tmp2.cvt32(), byte[reg_z + reg_tmp]);
        } else {
            movzx(reg_tmp2.cvt32(), byte[reg_z + reg_tmp]);
        }
    };

    // Loader, per channel and group. 4-bit: table[v] = (v - zero point) * scale (bf16 for bf16 activations, f32
    // otherwise). 8-bit: scale and zero point * scale.
    const auto emit_prepare_group = [&](size_t ch, const Map& m) {
        for (size_t j = 0; j < ch; j++) {
            const Zmm state0(m.state0 + static_cast<int>(j));
            const Zmm state1(m.state1 + static_cast<int>(j));
            const Zmm tmp1(tmp1_reg);
            const Zmm iota(iota_reg);
            if (four_bit) {
                emit_scale(tmp1, j);
                if (jcp.has_zero_points) {
                    emit_zero_point(j);
                    vpbroadcastd(state0, reg_tmp2.cvt32());
                    vpsubd(state0, iota, state0);
                    vcvtdq2ps(state0, state0);
                } else {
                    vcvtdq2ps(state0, iota);
                }
                vmulps(state0, state0, tmp1);
                if (bf16_x) {
                    vcvtneps2bf16(Ymm(state0.getIdx()), state0);
                }
            } else if (eight_bit) {
                emit_scale(state0, j);
                if (jcp.has_zero_points) {
                    emit_zero_point(j);
                    vpbroadcastd(state1, reg_tmp2.cvt32());
                    vcvtdq2ps(state1, state1);
                    vmulps(state1, state1, state0);
                }
            }
        }
    };

    // `count` values of `src` precision at reg_w + offset as `dst_prc` (f32, or the stored precision as it is).
    const auto emit_typed_load =
        [&](const Zmm& dst, ov::element::Type src, ov::element::Type dst_prc, int count, int offset) {
            const auto seed = load_emitter_params(src, dst_prc, count).hash();
            if (!m_emitters[seed]) {
                m_emitters[seed] = std::make_unique<jit_load_emitter>(this, avx512_core, src, dst_prc, count);
            }
            m_emitters[seed]->emit_code({static_cast<size_t>(reg_w.getIdx()), static_cast<size_t>(offset)},
                                        {static_cast<size_t>(dst.getIdx())});
        };

    // Loader, per step: the values of `step` weights of channel j in natural k order, scale applied.
    const auto emit_decode = [&](size_t j, size_t s, const Map& m) {
        const Zmm w(m.w + static_cast<int>(j));
        const Zmm tmp0(tmp0_reg);
        const auto off = static_cast<int>(j * weight_stride + weight_bytes(s * step));
        const auto bytes_addr = [&](size_t extra_bytes) {
            return ptr[reg_w + off + static_cast<int>(extra_bytes)];
        };
        const Zmm state0(m.state0 + static_cast<int>(j));
        const Zmm state1(m.state1 + static_cast<int>(j));
        // Two f32 halves of 16 values into one register of 32 bf16 (low half from the first argument).
        const auto pack_halves = [&](const Zmm& low, const Zmm& high) {
            vcvtne2ps2bf16(low, high, low);
        };
        if (four_bit) {
            const Ymm w_low(w.getIdx());
            const Ymm tmp_low(tmp0.getIdx());
            if (bf16_x) {
                vpmovzxbd(w, bytes_addr(0));
            } else {
                vpmovzxbd(w_low, bytes_addr(0));
            }
            if (bf16_x) {
                vpslld(tmp0, w, nibble_spread_shift);
                vpternlogd(w, tmp0, Zmm(mask_reg), ternlog_or_and);
            } else {
                vpslld(tmp_low, w_low, nibble_spread_shift);
                vpternlogd(w_low, tmp_low, Ymm(mask_reg), ternlog_or_and);
            }
            if (bf16_x) {
                vpermw(w, w, state0);
            } else {
                vpmovzxwd(w, w_low);
                vpermps(w, w, state0);
            }
        } else if (eight_bit) {
            const auto widen = [&](const Zmm& dst, size_t extra_bytes) {
                if (signed_weights) {
                    vpmovsxbd(dst, bytes_addr(extra_bytes));
                } else {
                    vpmovzxbd(dst, bytes_addr(extra_bytes));
                }
                vcvtdq2ps(dst, dst);
                if (jcp.has_zero_points) {
                    vfmsub213ps(dst, state0, state1);
                } else {
                    vmulps(dst, dst, state0);
                }
            };
            widen(w, 0);
            if (bf16_x) {
                widen(tmp0, vec_elems);
                pack_halves(w, tmp0);
            }
        } else {
            // Float weights: a step of `step` values, as bf16 pairs of f32 halves (bf16 activations) or as f32.
            const auto stored = jcp.weights_prc;
            const auto base = static_cast<int>(off);
            if (stored == ov::element::bf16 && bf16_x) {
                emit_typed_load(w, stored, stored, static_cast<int>(step_elems_bf16), base);
                return;
            }
            emit_typed_load(w, stored, ov::element::f32, static_cast<int>(vec_elems), base);
            if (bf16_x) {
                emit_typed_load(tmp0,
                                stored,
                                ov::element::f32,
                                static_cast<int>(vec_elems),
                                base + static_cast<int>(vec_elems * stored.size()));
                pack_halves(w, tmp0);
            }
        }
    };

    // acc (zmm) -> scalar sum stored at [reg_dst_row + 4 * j].
    const auto emit_store_sum = [&](const Zmm& acc, const Zmm& tmp, size_t j) {
        vextractf32x8(Ymm(tmp.getIdx()), acc, 1);
        vaddps(Ymm(acc.getIdx()), Ymm(acc.getIdx()), Ymm(tmp.getIdx()));
        vextractf32x4(Xmm(tmp.getIdx()), Ymm(acc.getIdx()), 1);
        vaddps(Xmm(acc.getIdx()), Xmm(acc.getIdx()), Xmm(tmp.getIdx()));
        vmovhlps(Xmm(tmp.getIdx()), Xmm(tmp.getIdx()), Xmm(acc.getIdx()));
        vaddps(Xmm(acc.getIdx()), Xmm(acc.getIdx()), Xmm(tmp.getIdx()));
        vmovshdup(Xmm(tmp.getIdx()), Xmm(acc.getIdx()));
        vaddss(Xmm(acc.getIdx()), Xmm(acc.getIdx()), Xmm(tmp.getIdx()));
        vmovss(ptr[reg_dst_row + static_cast<int>(j * sizeof(float))], Xmm(acc.getIdx()));
    };

    const auto emit_blocks = [&](size_t ch) {
        const Map m = map_for(ch);
        Label l_group;
        Label l_chunk;
        Label l_block;
        Label l_done;
        cmp(reg_channels, static_cast<int>(ch));
        jb(l_done, T_NEAR);
        L(l_block);
        for (size_t i = 0; i < rows * ch; i++) {
            vpxord(Zmm(m.acc + static_cast<int>(i)),
                   Zmm(m.acc + static_cast<int>(i)),
                   Zmm(m.acc + static_cast<int>(i)));
        }
        if (groups > 1) {
            mov(reg_group_count, groups);
            L(l_group);
        }
        emit_prepare_group(ch, m);
        if (chunks > 1) {
            mov(reg_chunk_count, chunks);
            L(l_chunk);
        }
        for (size_t s = 0; s < steps; s++) {
            for (size_t j = 0; j < ch; j++) {
                emit_decode(j, s, m);
            }
            for (size_t r = 0; r < rows; r++) {
                const auto x_offset = static_cast<int>(r * x_stride + s * step * x_bytes);
                for (size_t j = 0; j < ch; j++) {
                    const Zmm acc(m.acc + static_cast<int>(r * ch + j));
                    const Zmm w(m.w + static_cast<int>(j));
                    if (bf16_x) {
                        vdpbf16ps(acc, w, ptr[reg_x + x_offset]);
                    } else {
                        vfmadd231ps(acc, w, ptr[reg_x + x_offset]);
                    }
                }
            }
        }
        add(reg_w, static_cast<int>(weight_bytes(chunk_elems)));
        add(reg_x, static_cast<int>(chunk_elems * x_bytes));
        if (chunks > 1) {
            dec(reg_chunk_count);
            jnz(l_chunk, T_NEAR);
        }
        if (scaled) {
            add(reg_s, static_cast<int>(group_advance * scale_bytes));
            if (jcp.has_zero_points) {
                add(reg_zero_point_index, static_cast<int>(zero_point_advance));
            }
        }
        if (groups > 1) {
            dec(reg_group_count);
            jnz(l_group, T_NEAR);
        }

        mov(reg_dst_row, reg_dst);
        for (size_t r = 0; r < rows; r++) {
            for (size_t j = 0; j < ch; j++) {
                emit_store_sum(Zmm(m.acc + static_cast<int>(r * ch + j)), Zmm(tmp0_reg), j);
            }
            add(reg_dst_row, reg_dst_stride);
        }
        // Next channel block: the pointers advanced by k elements of the first channel, move them to the next channel.
        add(reg_w, static_cast<int>(ch * weight_stride) - static_cast<int>(weight_bytes(jcp.k)));
        sub(reg_x, static_cast<int>(jcp.k * x_bytes));
        if (scaled) {
            add(reg_s, static_cast<int>(ch * scale_stride) - static_cast<int>(groups * group_advance * scale_bytes));
            if (jcp.has_zero_points) {
                add(reg_zero_point_index,
                    static_cast<int>(ch * zero_point_groups) - static_cast<int>(groups * zero_point_advance));
            }
        }
        add(reg_dst, static_cast<int>(ch * sizeof(float)));
        sub(reg_channels, static_cast<int>(ch));
        cmp(reg_channels, static_cast<int>(ch));
        jae(l_block, T_NEAR);
        L(l_done);
    };

    emit_blocks(block);
    // The channels left over run with a block of their own size, keeping the independent chains.
    for (size_t rest = block - 1; rest >= 1; rest--) {
        emit_blocks(rest);
    }
    postamble();
    for (const auto& emitter : m_emitters) {
        emitter.second->emit_data();
    }

    if (four_bit) {
        align(64);
        L(l_iota);
        for (int32_t i = 0; i < static_cast<int32_t>(vec_elems); i++) {
            dd(signed_weights && i >= 8 ? i - 16 : i);
        }
    }
}

#undef GET_ARG_OFF

size_t jit_gemv_epilogue_compile_params::hash() const {
    size_t seed = 0;
    seed = dnnl::impl::hash_combine(seed, static_cast<size_t>(activation));
    seed = dnnl::impl::hash_combine(seed, dst_prc.hash());
    return seed;
}

bool jit_gemv_epilogue_compile_params::operator==(const jit_gemv_epilogue_compile_params& rhs) const {
    return activation == rhs.activation && dst_prc == rhs.dst_prc;
}

gemv_epilogue_jit_kernel::gemv_epilogue_jit_kernel(const jit_gemv_epilogue_compile_params& jcp)
    : JitKernel(jit_name(), jcp, jcp.dst_prc == ov::element::bf16 ? avx512_core_bf16 : avx512_core) {}

void gemv_epilogue_jit_kernel::generate() {
    const auto& jcp = m_jcp;
    OPENVINO_ASSERT(any_of(jcp.dst_prc, ov::element::f32, ov::element::bf16),
                    "gemv_epilogue_jit_kernel: unsupported precision");
    OPENVINO_ASSERT(isValidIsa(m_isa), "gemv_epilogue_jit_kernel: the host lacks the instruction set of the kernel");
    const bool bf16 = jcp.dst_prc == ov::element::bf16;
    const auto alg = jcp.activation == gemv_activation::swish ? dnnl::impl::alg_kind::eltwise_swish
                                                              : dnnl::impl::alg_kind::eltwise_logistic;

    const Reg64 reg_src = r8;
    const Reg64 reg_dst = r9;
    const Reg64 reg_count = r10;
    const Reg64 reg_tmp = rdx;
    const Opmask tail = k1;

    const Zmm v_val(0);
    const Zmm v_scale(1);
    const Zmm v_out(2);

    jit_uni_eltwise_injector_t<avx512_core> injector(this,
                                                     alg,
                                                     1.F,
                                                     0.F,
                                                     1.F,
                                                     dnnl::impl::data_type::f32,
                                                     true,
                                                     Reg64(Operand::RAX),
                                                     Opmask(2),
                                                     true,
                                                     false,
                                                     true,
                                                     true);

    preamble();
    mov(reg_src, ptr[abi_param1 + offsetof(jit_gemv_epilogue_call_args, src)]);
    mov(reg_dst, ptr[abi_param1 + offsetof(jit_gemv_epilogue_call_args, dst)]);
    mov(reg_count, ptr[abi_param1 + offsetof(jit_gemv_epilogue_call_args, count)]);
    vbroadcastss(v_scale, ptr[abi_param1 + offsetof(jit_gemv_epilogue_call_args, scale)]);
    injector.load_table_addr();

    Label l_loop;
    Label l_full;
    Label l_end;
    L(l_loop);
    test(reg_count, reg_count);
    jle(l_end, T_NEAR);
    mov(reg_tmp.cvt32(), 0xFFFF);
    cmp(reg_count, static_cast<int>(vec_elems));
    jae(l_full, T_NEAR);
    mov(rcx, reg_count);
    mov(reg_tmp.cvt32(), 1);
    shl(reg_tmp.cvt32(), cl);
    dec(reg_tmp.cvt32());
    L(l_full);
    kmovw(tail, reg_tmp.cvt32());

    vmovups(v_val | tail | T_z, ptr[reg_src]);
    vmulps(v_val, v_val, v_scale);
    injector.compute_vector_range(v_val.getIdx(), v_val.getIdx() + 1);
    if (jcp.activation == gemv_activation::twice_sigmoid) {
        vaddps(v_out, v_val, v_val);
    } else {
        vmovaps(v_out, v_val);
    }
    if (bf16) {
        vcvtneps2bf16(Ymm(v_val.getIdx()), v_out);
        vmovdqu16(ptr[reg_dst] | tail, Ymm(v_val.getIdx()));
        add(reg_dst, static_cast<int>(vec_elems * 2));
    } else {
        vmovups(ptr[reg_dst] | tail, v_out);
        add(reg_dst, static_cast<int>(vec_elems * sizeof(float)));
    }
    add(reg_src, static_cast<int>(vec_elems * sizeof(float)));
    sub(reg_count, static_cast<int>(vec_elems));
    jmp(l_loop, T_NEAR);
    L(l_end);
    postamble();
    injector.prepare_table();
}

}  // namespace ov::intel_cpu::kernel
