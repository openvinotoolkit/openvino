// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/x64/jit_quant_fp8_kernel.hpp"

#include <xbyak/xbyak.h>

#include <cpu/x64/cpu_isa_traits.hpp>
#include <cpu/x64/jit_generator.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"
#include "nodes/kernels/x64/jit_kernel_base.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

using namespace dnnl::impl::cpu::x64;
using namespace Xbyak;

namespace ov::intel_cpu::kernel {

namespace {

struct jit_quant_fp8_compile_params {
    ov::element::Type src_prc;
    ov::element::Type dst_prc;
    size_t group_size = 0;
    bool static_scale = false;  // fixed multiplier read from scales[0], no amax pass
};

struct jit_quant_fp8_call_args {
    const void* src;
    uint8_t* dst;
    float* scales;
    size_t num_groups;
};

#define GET_OFF(field) offsetof(jit_quant_fp8_call_args, field)

// One dense row, per group: pass 1 takes max(|x|) in the src precision (exact), pass 2 scales x by FP8_MAX / amax
// in f32, then round to odd -> vcvt[2]ps2phx -> vcvtph2hf8s / vcvtph2bf8s, so x is rounded to fp8 only once.
// Static scale: pass 1 is skipped, x is scaled by the multiplier given in scales[0].
class jit_quant_fp8_kernel : public JitKernel<jit_quant_fp8_compile_params, jit_quant_fp8_call_args> {
public:
    DECLARE_CPU_JIT_AUX_FUNCTIONS(jit_quant_fp8_kernel)

    explicit jit_quant_fp8_kernel(const jit_quant_fp8_compile_params& jcp) : JitKernel(jit_name(), jcp, avx10_2) {}

private:
    static constexpr size_t f32_lanes = 16;  // f32 per zmm
    static constexpr size_t block = 32;      // values per fp8 conversion (one zmm of f16)
    static constexpr size_t unroll = 4;

    void generate() override;
    void amax_pass();
    void convert_pass();
    // f32 view of 16 src values, zero-filled under k_tail16 when masked
    void load_f32(const Zmm& vmm, const Address& addr, bool masked);
    void scale_round_to_odd(const Zmm& vmm, const Zmm& tmp);
    void convert_store_block(const Zmm& lo, const Zmm& hi, const Zmm& tmp, size_t src_off, size_t dst_off);
    void convert_store_16(const Zmm& vmm, const Zmm& tmp, size_t src_off, size_t dst_off, bool masked);

    [[nodiscard]] bool half_src() const {
        return any_of(m_jcp.src_prc, ov::element::f16, ov::element::bf16);
    }
    void vmax_src(const Xmm& dst, const Xmm& a, const Operand& b) {
        if (m_jcp.src_prc == ov::element::f16) {
            vmaxph(dst, a, b);
        } else if (m_jcp.src_prc == ov::element::bf16) {
            vmaxbf16(dst, a, b);
        } else {
            vmaxps(dst, a, b);
        }
    }

    const Reg64 reg_src = r8;
    const Reg64 reg_dst = r9;
    const Reg64 reg_scales = r10;
    const Reg64 reg_groups = r11;
    const Reg64 reg_src_ptr = r12;
    const Reg64 reg_dst_ptr = r13;
    const Reg64 reg_cnt = r14;
    const Reg64 reg_tmp = rax;

    const Opmask k_tail16 = k1;     // convert pass, G % 16 values
    const Opmask k_tail_amax = k2;  // amax pass, G % (values per zmm) values

    const Zmm vmm_abs_mask = zmm27;
    const Zmm vmm_rto_mask = zmm28;
    const Zmm vmm_inv = zmm29;
    const Xmm xmm_fp8_max = xmm26;
    const Xmm xmm_min_amax = xmm25;
};

void jit_quant_fp8_kernel::load_f32(const Zmm& vmm, const Address& addr, bool masked) {
    const Zmm dst = masked ? (vmm | k_tail16 | T_z) : vmm;
    switch (m_jcp.src_prc) {
    case ov::element::f32:
        vmovups(dst, addr);
        break;
    case ov::element::bf16:
        vpmovzxwd(dst, addr);
        vpslld(vmm, vmm, 16);
        break;
    case ov::element::f16:
        vcvtph2ps(dst, addr);
        break;
    default:
        OPENVINO_THROW("jit_quant_fp8_kernel: unsupported src precision ", m_jcp.src_prc);
    }
}

// vmm = round_to_odd(vmm * inv) on 5 mantissa bits: (x | ((x & mask) + mask)) & ~mask with mask = 0x3ffff.
// The f32 -> f16 conversion is then exact and the f16 -> fp8 rounding equals a single rounding from f32.
void jit_quant_fp8_kernel::scale_round_to_odd(const Zmm& vmm, const Zmm& tmp) {
    vmulps(vmm, vmm, vmm_inv);
    vpandd(tmp, vmm, vmm_rto_mask);
    vpaddd(tmp, tmp, vmm_rto_mask);
    vpternlogd(vmm, tmp, vmm_rto_mask, 0x54);  // (vmm | tmp) & ~mask
}

void jit_quant_fp8_kernel::convert_store_block(const Zmm& lo,
                                               const Zmm& hi,
                                               const Zmm& tmp,
                                               size_t src_off,
                                               size_t dst_off) {
    const size_t half_bytes = f32_lanes * m_jcp.src_prc.size();
    load_f32(lo, ptr[reg_src_ptr + src_off], false);
    load_f32(hi, ptr[reg_src_ptr + src_off + half_bytes], false);
    scale_round_to_odd(lo, tmp);
    scale_round_to_odd(hi, tmp);
    // 32 f16: the second source goes to the low half
    vcvt2ps2phx(lo, hi, lo);
    const Ymm ymm_f8(lo.getIdx());
    if (m_jcp.dst_prc == ov::element::f8e4m3) {
        vcvtph2hf8s(ymm_f8, lo);
    } else {
        vcvtph2bf8s(ymm_f8, lo);
    }
    vmovdqu8(ptr[reg_dst_ptr + dst_off], ymm_f8);
}

void jit_quant_fp8_kernel::convert_store_16(const Zmm& vmm,
                                            const Zmm& tmp,
                                            size_t src_off,
                                            size_t dst_off,
                                            bool masked) {
    load_f32(vmm, ptr[reg_src_ptr + src_off], masked);
    scale_round_to_odd(vmm, tmp);
    const Ymm ymm_f16(vmm.getIdx());
    const Xmm xmm_f8(vmm.getIdx());
    vcvtps2phx(ymm_f16, vmm);
    if (m_jcp.dst_prc == ov::element::f8e4m3) {
        vcvtph2hf8s(xmm_f8, ymm_f16);
    } else {
        vcvtph2bf8s(xmm_f8, ymm_f16);
    }
    if (masked) {
        vmovdqu8(ptr[reg_dst_ptr + dst_off], xmm_f8 | k_tail16);
    } else {
        vmovdqu8(ptr[reg_dst_ptr + dst_off], xmm_f8);
    }
}

void jit_quant_fp8_kernel::amax_pass() {
    const size_t G = m_jcp.group_size;
    // values per zmm in the src format: 32 for f16 / bf16, 16 for f32
    const size_t lanes = half_src() ? 32 : 16;
    const size_t num_vec = G / lanes;
    const size_t tail = G % lanes;
    const Zmm acc[unroll] = {zmm0, zmm1, zmm2, zmm3};
    const Zmm data[unroll] = {zmm4, zmm5, zmm6, zmm7};

    auto step = [&](const Zmm& a, const Zmm& d, size_t vec_idx, bool masked) {
        const auto addr = ptr[reg_src_ptr + vec_idx * 64];
        if (masked) {
            if (half_src()) {
                vmovdqu16(d | k_tail_amax | T_z, addr);
            } else {
                vmovups(d | k_tail_amax | T_z, addr);
            }
            vpandd(d, d, vmm_abs_mask);
        } else {
            vpandd(d, vmm_abs_mask, addr);
        }
        // a NaN src is ignored (as by std::fmax): vmax returns its 2nd operand if either one is NaN, and the
        // accumulator never is
        vmax_src(a, d, a);
    };

    for (const auto& a : acc) {
        vpxord(a, a, a);
    }
    mov(reg_src_ptr, reg_src);
    if (num_vec / unroll != 0) {
        Label loop;
        mov(reg_cnt, num_vec / unroll);
        L(loop);
        for (size_t u = 0; u < unroll; u++) {
            step(acc[u], data[u], u, false);
        }
        add(reg_src_ptr, unroll * 64);
        dec(reg_cnt);
        jnz(loop, T_NEAR);
    }
    for (size_t u = 0; u < num_vec % unroll; u++) {
        step(acc[u], data[u], u, false);
    }
    if (tail != 0) {
        step(acc[num_vec % unroll], data[0], num_vec % unroll, true);
    }

    // horizontal max into lane 0 (|x| >= 0, so the zero-filled lanes never win)
    vmax_src(acc[0], acc[0], acc[1]);
    vmax_src(acc[2], acc[2], acc[3]);
    vmax_src(acc[0], acc[0], acc[2]);
    const Zmm t = data[0];
    const Ymm acc_y(acc[0].getIdx());
    const Xmm acc_x(acc[0].getIdx());
    vextracti32x8(Ymm(t.getIdx()), acc[0], 1);
    vmax_src(acc_y, acc_y, Ymm(t.getIdx()));
    vextracti32x4(Xmm(t.getIdx()), acc_y, 1);
    vmax_src(acc_x, acc_x, Xmm(t.getIdx()));
    vpshufd(Xmm(t.getIdx()), acc_x, 0x4E);
    vmax_src(acc_x, acc_x, Xmm(t.getIdx()));
    vpshufd(Xmm(t.getIdx()), acc_x, 0xB1);
    vmax_src(acc_x, acc_x, Xmm(t.getIdx()));
    if (half_src()) {
        vpsrld(Xmm(t.getIdx()), acc_x, 16);
        vmax_src(acc_x, acc_x, Xmm(t.getIdx()));
        // the max (16 bits, lane 0) as f32, exact
        if (m_jcp.src_prc == ov::element::f16) {
            vcvtsh2ss(acc_x, acc_x, acc_x);
        } else {
            vpslld(acc_x, acc_x, 16);
        }
    }

    // a = max(amax, min_amax); scale = a / FP8_MAX; inv = FP8_MAX / a
    const Xmm xmm_tmp(t.getIdx());
    vmaxss(acc_x, acc_x, xmm_min_amax);
    vdivss(xmm_tmp, acc_x, xmm_fp8_max);
    vmovss(ptr[reg_scales], xmm_tmp);
    vdivss(xmm_tmp, xmm_fp8_max, acc_x);
    vbroadcastss(vmm_inv, xmm_tmp);
}

void jit_quant_fp8_kernel::convert_pass() {
    const size_t G = m_jcp.group_size;
    const size_t num_blocks = G / block;
    const size_t rest = G % block;
    const size_t block_src_bytes = block * m_jcp.src_prc.size();
    const Zmm lo[2] = {zmm8, zmm11};
    const Zmm hi[2] = {zmm9, zmm12};
    const Zmm tmp[2] = {zmm10, zmm13};

    mov(reg_src_ptr, reg_src);
    mov(reg_dst_ptr, reg_dst);
    if (num_blocks / 2 != 0) {
        Label loop;
        mov(reg_cnt, num_blocks / 2);
        L(loop);
        for (size_t u = 0; u < 2; u++) {
            convert_store_block(lo[u], hi[u], tmp[u], u * block_src_bytes, u * block);
        }
        add(reg_src_ptr, 2 * block_src_bytes);
        add(reg_dst_ptr, 2 * block);
        dec(reg_cnt);
        jnz(loop, T_NEAR);
    }
    size_t off = 0;
    if (num_blocks % 2 != 0) {
        convert_store_block(lo[0], hi[0], tmp[0], 0, 0);
        off += block;
    }
    if (rest >= f32_lanes) {
        convert_store_16(lo[1], tmp[1], off * m_jcp.src_prc.size(), off, false);
        off += f32_lanes;
    }
    if (rest % f32_lanes != 0) {
        convert_store_16(lo[0], tmp[0], off * m_jcp.src_prc.size(), off, true);
    }
}

void jit_quant_fp8_kernel::generate() {
    const size_t G = m_jcp.group_size;

    preamble();

    mov(reg_src, ptr[abi_param1 + GET_OFF(src)]);
    mov(reg_dst, ptr[abi_param1 + GET_OFF(dst)]);
    mov(reg_scales, ptr[abi_param1 + GET_OFF(scales)]);
    mov(reg_groups, ptr[abi_param1 + GET_OFF(num_groups)]);

    mov(reg_tmp.cvt32(), half_src() ? 0x7fff7fff : 0x7fffffff);
    vpbroadcastd(vmm_abs_mask, reg_tmp.cvt32());
    mov(reg_tmp.cvt32(), 0x3ffff);
    vpbroadcastd(vmm_rto_mask, reg_tmp.cvt32());
    mov(reg_tmp.cvt32(), float2int(fp8MaxValue(m_jcp.dst_prc)));
    vmovd(xmm_fp8_max, reg_tmp.cvt32());
    mov(reg_tmp.cvt32(), float2int(fp8QuantMinAmax));
    vmovd(xmm_min_amax, reg_tmp.cvt32());
    if (const size_t tail = G % f32_lanes; tail != 0) {
        mov(reg_tmp.cvt32(), (1U << tail) - 1);
        kmovw(k_tail16, reg_tmp.cvt32());
    }
    if (const size_t tail = G % (half_src() ? 32 : 16); tail != 0) {
        mov(reg_tmp.cvt32(), (1U << tail) - 1);
        kmovd(k_tail_amax, reg_tmp.cvt32());
    }

    if (m_jcp.static_scale) {
        vbroadcastss(vmm_inv, ptr[reg_scales]);
    }

    Label group_loop;
    Label done;
    test(reg_groups, reg_groups);
    jz(done, T_NEAR);

    L(group_loop);
    {
        if (!m_jcp.static_scale) {
            amax_pass();
        }
        convert_pass();

        add(reg_src, G * m_jcp.src_prc.size());
        add(reg_dst, G);
        if (!m_jcp.static_scale) {
            add(reg_scales, sizeof(float));
        }
        dec(reg_groups);
        jnz(group_loop, T_NEAR);
    }
    L(done);

    postamble();
}

class JitQuantFp8Impl : public JitQuantFp8 {
public:
    explicit JitQuantFp8Impl(const jit_quant_fp8_compile_params& jcp) : m_kernel(jcp) {
        m_kernel.create_kernel();
    }

    void operator()(const void* src, uint8_t* dst, float* scales, size_t numGroups) const override {
        const jit_quant_fp8_call_args args{src, dst, scales, numGroups};
        m_kernel(args);
    }

private:
    jit_quant_fp8_kernel m_kernel;
};

}  // namespace

std::shared_ptr<const JitQuantFp8> createJitQuantFp8(ov::element::Type srcPrecision,
                                                     ov::element::Type dstPrecision,
                                                     size_t groupSize,
                                                     bool staticScale) {
    if (!mayiuse(avx10_2) || groupSize == 0 ||
        !any_of(srcPrecision, ov::element::f32, ov::element::bf16, ov::element::f16) ||
        !any_of(dstPrecision, ov::element::f8e4m3, ov::element::f8e5m2)) {
        return nullptr;
    }
    return std::make_shared<JitQuantFp8Impl>(
        jit_quant_fp8_compile_params{srcPrecision, dstPrecision, groupSize, staticScale});
}

}  // namespace ov::intel_cpu::kernel
