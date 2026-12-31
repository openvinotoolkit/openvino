// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <xbyak/xbyak.h>

#include <cpu/x64/cpu_isa_traits.hpp>
#include <cpu/x64/jit_generator.hpp>
#include <cstddef>
#include <cstdint>
#include <string>

#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "weight_decompression_kernel.hpp"

namespace ov::intel_cpu {

// Common x64 JIT base class (Template Method pattern) for weight decompression kernels.
// Handles all shared plumbing:
//   - ABI preamble/postamble & call-arg loading
//   - Outer N-block loop (16 elements per block) & inner K-row loop
//   - Scalar/vector scale & zero-point loading, subtraction, and multiplication
//   - f32 and bf16 (AVX512_BF16 hardware + software RNE) vector stores
//
// Subclasses only implement:
//   - weiBlockBytes() / rowBytes() / packTile()
//   - emitInitConstants() (optional, e.g. load LUT or bit masks into callee registers)
//   - emitDecode16Avx512() / emitDecode16Avx2() (decode compressed bytes into f32 vectors)
template <dnnl::impl::cpu::x64::cpu_isa_t isa>
class JitWeightDecompressionBase : public WeightDecompressionKernel, public dnnl::impl::cpu::x64::jit_generator_t {
public:
    explicit JitWeightDecompressionBase(const WeightDecompConfig& cfg, const char* name)
        : WeightDecompressionKernel(cfg),
          jit_generator_t(name) {}

    [[nodiscard]] size_t nAlignment() const override {
        return 16;
    }

    void decompress(const WeightDecompCallArgs& args) const override {
        ker_(&args);
    }

protected:
    // Must be called by the concrete subclass constructor after its members are initialized.
    void buildKernel() {
        const dnnl::impl::status_t code = jit_generator_t::create_kernel();
        OPENVINO_ASSERT(code == dnnl::impl::status::success,
                        "Could not create weight decompression kernel. Error code: ",
                        std::to_string(code),
                        ". Xbyak error code: ",
                        Xbyak::ConvertErrorToString(Xbyak::GetError()));
        ker_ = reinterpret_cast<decltype(ker_)>(const_cast<uint8_t*>(jit_ker()));
    }

    // Number of compressed bytes per 16-element N-block in one K-row (e.g., 8 for 4-bit, 4 for 2-bit, 16 for 8-bit).
    [[nodiscard]] virtual size_t weiBlockBytes() const = 0;

    // Optional hook to load codec-specific constants into SIMD registers before loops.
    // Reserved registers:
    //   AVX-512: zmm26..zmm29 are used by base (scale, zp, bf16 constants); zmm0..zmm2 are scratch/output.
    //            Subclasses may freely use zmm3..zmm25 and zmm30..zmm31 (and xmm15 for VEX masks).
    //   AVX2:    ymm7..ymm10 are used by base (scale/zp); ymm0..ymm5 are scratch/output.
    //            Subclasses may freely use ymm6 and ymm11..ymm15.
    virtual void emitInitConstants(const Xbyak::Reg64& reg_tmp) {
        (void)reg_tmp;
    }

    // Decode 16 elements at [reg_wei_cur] into zmm_out (16 f32 lanes).
    // Scratch available: zmm_tmp1 (zmm1), zmm_tmp2 (zmm2), reg_tmp.
    virtual void emitDecode16Avx512(const Xbyak::Zmm& zmm_out,
                                    const Xbyak::Reg64& reg_wei_cur,
                                    const Xbyak::Reg64& reg_tmp) {
        (void)zmm_out;
        (void)reg_wei_cur;
        (void)reg_tmp;
    }

    // Decode 16 elements at [reg_wei_cur] into ymm_out_lo (lanes 0..7) and ymm_out_hi (lanes 8..15) as f32.
    // Scratch available: ymm2, ymm3, ymm4, ymm5, reg_tmp.
    virtual void emitDecode16Avx2(const Xbyak::Ymm& ymm_out_lo,
                                  const Xbyak::Ymm& ymm_out_hi,
                                  const Xbyak::Reg64& reg_wei_cur,
                                  const Xbyak::Reg64& reg_tmp) {
        (void)ymm_out_lo;
        (void)ymm_out_hi;
        (void)reg_wei_cur;
        (void)reg_tmp;
    }

private:
    void generate() override {
        using namespace Xbyak;
        using namespace dnnl::impl::cpu::x64;

        preamble();

        const Reg64 reg_wei = r8;
        const Reg64 reg_dst = r9;
        const Reg64 reg_scales = r10;
        const Reg64 reg_zp = r11;
        const Reg64 reg_k_size = r12;
        const Reg64 reg_n_blocks = r13;
        const Reg64 reg_wei_stride = r14;
        const Reg64 reg_dst_stride = r15;
        const Reg64 reg_k_cnt = rax;
        const Reg64 reg_wei_cur = rbx;
        const Reg64 reg_dst_cur = rdx;
        const Reg64 reg_tmp = rsi;

        mov(reg_wei, ptr[abi_param1 + offsetof(WeightDecompCallArgs, wei)]);
        mov(reg_dst, ptr[abi_param1 + offsetof(WeightDecompCallArgs, dst)]);
        if (cfg_.with_scales) {
            mov(reg_scales, ptr[abi_param1 + offsetof(WeightDecompCallArgs, scales)]);
        }
        if (cfg_.with_zp) {
            mov(reg_zp, ptr[abi_param1 + offsetof(WeightDecompCallArgs, zero_points)]);
        }
        mov(reg_k_size, ptr[abi_param1 + offsetof(WeightDecompCallArgs, k_size)]);
        mov(reg_n_blocks, ptr[abi_param1 + offsetof(WeightDecompCallArgs, n_blocks)]);

        const size_t blkBytes = weiBlockBytes();
        imul(reg_wei_stride, reg_n_blocks, static_cast<int>(blkBytes));

        const size_t dstElemSize = cfg_.dst_prc == ov::element::bf16 ? sizeof(uint16_t) : sizeof(float);
        mov(reg_dst_stride, reg_n_blocks);
        shl(reg_dst_stride, dstElemSize == 2 ? 5 : 6);

        emitInitConstants(reg_tmp);

        if constexpr (isa == avx512_core) {
            generateLoopAvx512(reg_wei,
                               reg_dst,
                               reg_scales,
                               reg_zp,
                               reg_k_size,
                               reg_n_blocks,
                               reg_wei_stride,
                               reg_dst_stride,
                               reg_k_cnt,
                               reg_wei_cur,
                               reg_dst_cur,
                               reg_tmp,
                               blkBytes);
        } else {
            generateLoopAvx2(reg_wei,
                             reg_dst,
                             reg_scales,
                             reg_zp,
                             reg_k_size,
                             reg_n_blocks,
                             reg_wei_stride,
                             reg_dst_stride,
                             reg_k_cnt,
                             reg_wei_cur,
                             reg_dst_cur,
                             reg_tmp,
                             blkBytes);
        }

        postamble();
    }

    void generateLoopAvx512(const Xbyak::Reg64& reg_wei,
                            const Xbyak::Reg64& reg_dst,
                            const Xbyak::Reg64& reg_scales,
                            const Xbyak::Reg64& reg_zp,
                            const Xbyak::Reg64& reg_k_size,
                            const Xbyak::Reg64& reg_n_blocks,
                            const Xbyak::Reg64& reg_wei_stride,
                            const Xbyak::Reg64& reg_dst_stride,
                            const Xbyak::Reg64& reg_k_cnt,
                            const Xbyak::Reg64& reg_wei_cur,
                            const Xbyak::Reg64& reg_dst_cur,
                            const Xbyak::Reg64& reg_tmp,
                            size_t blkBytes) {
        using namespace Xbyak;
        using namespace dnnl::impl::cpu::x64;

        const Zmm zmm_scale = zmm29;
        const Zmm zmm_zp = zmm28;
        const Zmm zmm_bf16_bias = zmm27;
        const Zmm zmm_bf16_one = zmm26;
        const Zmm zmm_val = zmm0;
        const Ymm ymm_val = ymm0;
        const Zmm zmm_tmp = zmm2;

        const bool use_hw_bf16 = (cfg_.dst_prc == ov::element::bf16) && mayiuse(avx512_core_bf16);
        if (cfg_.dst_prc == ov::element::bf16 && !use_hw_bf16) {
            mov(reg_tmp, 0x7FFF);
            vpbroadcastd(zmm_bf16_bias, reg_tmp.cvt32());
            mov(reg_tmp, 1);
            vpbroadcastd(zmm_bf16_one, reg_tmp.cvt32());
        }

        if (cfg_.with_scales && cfg_.is_scalar_scale) {
            vbroadcastss(zmm_scale, ptr[reg_scales]);
        }
        if (cfg_.with_zp && cfg_.is_scalar_zp) {
            vbroadcastss(zmm_zp, ptr[reg_zp]);
        }

        Label loop_n, loop_k, done;
        test(reg_n_blocks, reg_n_blocks);
        jz(done, T_NEAR);
        test(reg_k_size, reg_k_size);
        jz(done, T_NEAR);

        L(loop_n);
        {
            if (cfg_.with_scales && !cfg_.is_scalar_scale) {
                vmovups(zmm_scale, ptr[reg_scales]);
            }
            if (cfg_.with_zp && !cfg_.is_scalar_zp) {
                vmovups(zmm_zp, ptr[reg_zp]);
            }

            mov(reg_wei_cur, reg_wei);
            mov(reg_dst_cur, reg_dst);
            mov(reg_k_cnt, reg_k_size);

            L(loop_k);
            {
                emitDecode16Avx512(zmm_val, reg_wei_cur, reg_tmp);

                if (cfg_.with_zp) {
                    vsubps(zmm_val, zmm_val, zmm_zp);
                }
                if (cfg_.with_scales) {
                    vmulps(zmm_val, zmm_val, zmm_scale);
                }

                if (cfg_.dst_prc == ov::element::bf16) {
                    if (use_hw_bf16) {
                        vcvtneps2bf16(ymm_val, zmm_val);
                        vmovdqu16(ptr[reg_dst_cur], ymm_val);
                    } else {
                        vpsrld(zmm_tmp, zmm_val, 16);
                        vpandd(zmm_tmp, zmm_tmp, zmm_bf16_one);
                        vpaddd(zmm_tmp, zmm_tmp, zmm_bf16_bias);
                        vpaddd(zmm_val, zmm_val, zmm_tmp);
                        vpsrld(zmm_val, zmm_val, 16);
                        vpmovdw(ymm_val, zmm_val);
                        vmovdqu16(ptr[reg_dst_cur], ymm_val);
                    }
                } else {
                    vmovups(ptr[reg_dst_cur], zmm_val);
                }

                add(reg_wei_cur, reg_wei_stride);
                add(reg_dst_cur, reg_dst_stride);
                dec(reg_k_cnt);
                jnz(loop_k, T_NEAR);
            }

            add(reg_wei, static_cast<int>(blkBytes));
            add(reg_dst, cfg_.dst_prc == ov::element::bf16 ? 32 : 64);
            if (cfg_.with_scales && !cfg_.is_scalar_scale) {
                add(reg_scales, 64);
            }
            if (cfg_.with_zp && !cfg_.is_scalar_zp) {
                add(reg_zp, 64);
            }
            dec(reg_n_blocks);
            jnz(loop_n, T_NEAR);
        }
        L(done);
    }

    void generateLoopAvx2(const Xbyak::Reg64& reg_wei,
                          const Xbyak::Reg64& reg_dst,
                          const Xbyak::Reg64& reg_scales,
                          const Xbyak::Reg64& reg_zp,
                          const Xbyak::Reg64& reg_k_size,
                          const Xbyak::Reg64& reg_n_blocks,
                          const Xbyak::Reg64& reg_wei_stride,
                          const Xbyak::Reg64& reg_dst_stride,
                          const Xbyak::Reg64& reg_k_cnt,
                          const Xbyak::Reg64& reg_wei_cur,
                          const Xbyak::Reg64& reg_dst_cur,
                          const Xbyak::Reg64& reg_tmp,
                          size_t blkBytes) {
        using namespace Xbyak;

        const Ymm ymm_scale_lo = ymm10;
        const Ymm ymm_scale_hi = ymm9;
        const Ymm ymm_zp_lo = ymm8;
        const Ymm ymm_zp_hi = ymm7;
        const Ymm ymm_lo = ymm0;
        const Ymm ymm_hi = ymm1;
        const Ymm ymm_res = ymm2;
        const Ymm ymm_bias = ymm4;
        const Ymm ymm_one = ymm5;

        if (cfg_.with_scales && cfg_.is_scalar_scale) {
            vbroadcastss(ymm_scale_lo, ptr[reg_scales]);
            vmovaps(ymm_scale_hi, ymm_scale_lo);
        }
        if (cfg_.with_zp && cfg_.is_scalar_zp) {
            vbroadcastss(ymm_zp_lo, ptr[reg_zp]);
            vmovaps(ymm_zp_hi, ymm_zp_lo);
        }

        Label loop_n, loop_k, done;
        test(reg_n_blocks, reg_n_blocks);
        jz(done, T_NEAR);
        test(reg_k_size, reg_k_size);
        jz(done, T_NEAR);

        L(loop_n);
        {
            if (cfg_.with_scales && !cfg_.is_scalar_scale) {
                vmovups(ymm_scale_lo, ptr[reg_scales]);
                vmovups(ymm_scale_hi, ptr[reg_scales + 32]);
            }
            if (cfg_.with_zp && !cfg_.is_scalar_zp) {
                vmovups(ymm_zp_lo, ptr[reg_zp]);
                vmovups(ymm_zp_hi, ptr[reg_zp + 32]);
            }

            mov(reg_wei_cur, reg_wei);
            mov(reg_dst_cur, reg_dst);
            mov(reg_k_cnt, reg_k_size);

            L(loop_k);
            {
                emitDecode16Avx2(ymm_lo, ymm_hi, reg_wei_cur, reg_tmp);

                if (cfg_.with_zp) {
                    vsubps(ymm_lo, ymm_lo, ymm_zp_lo);
                    vsubps(ymm_hi, ymm_hi, ymm_zp_hi);
                }
                if (cfg_.with_scales) {
                    vmulps(ymm_lo, ymm_lo, ymm_scale_lo);
                    vmulps(ymm_hi, ymm_hi, ymm_scale_hi);
                }

                if (cfg_.dst_prc == ov::element::bf16) {
                    mov(reg_tmp, 0x7FFF);
                    vmovd(Xmm(ymm_bias.getIdx()), reg_tmp.cvt32());
                    vpbroadcastd(ymm_bias, Xmm(ymm_bias.getIdx()));
                    mov(reg_tmp, 1);
                    vmovd(Xmm(ymm_one.getIdx()), reg_tmp.cvt32());
                    vpbroadcastd(ymm_one, Xmm(ymm_one.getIdx()));

                    vpsrld(ymm_res, ymm_lo, 16);
                    vpand(ymm_res, ymm_res, ymm_one);
                    vpaddd(ymm_res, ymm_res, ymm_bias);
                    vpaddd(ymm_lo, ymm_lo, ymm_res);
                    vpsrld(ymm_lo, ymm_lo, 16);

                    vpsrld(ymm_res, ymm_hi, 16);
                    vpand(ymm_res, ymm_res, ymm_one);
                    vpaddd(ymm_res, ymm_res, ymm_bias);
                    vpaddd(ymm_hi, ymm_hi, ymm_res);
                    vpsrld(ymm_hi, ymm_hi, 16);

                    vpackusdw(ymm_lo, ymm_lo, ymm_hi);
                    vpermq(ymm_lo, ymm_lo, 0xD8);
                    vmovdqu(ptr[reg_dst_cur], ymm_lo);
                } else {
                    vmovups(ptr[reg_dst_cur], ymm_lo);
                    vmovups(ptr[reg_dst_cur + 32], ymm_hi);
                }

                add(reg_wei_cur, reg_wei_stride);
                add(reg_dst_cur, reg_dst_stride);
                dec(reg_k_cnt);
                jnz(loop_k, T_NEAR);
            }

            add(reg_wei, static_cast<int>(blkBytes));
            add(reg_dst, cfg_.dst_prc == ov::element::bf16 ? 32 : 64);
            if (cfg_.with_scales && !cfg_.is_scalar_scale) {
                add(reg_scales, 64);
            }
            if (cfg_.with_zp && !cfg_.is_scalar_zp) {
                add(reg_zp, 64);
            }
            dec(reg_n_blocks);
            jnz(loop_n, T_NEAR);
        }
        L(done);
    }

    void (*ker_)(const WeightDecompCallArgs*) = nullptr;
};

}  // namespace ov::intel_cpu
