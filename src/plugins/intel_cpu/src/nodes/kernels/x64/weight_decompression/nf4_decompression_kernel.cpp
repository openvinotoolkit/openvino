// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nf4_decompression_kernel.hpp"

#include <xbyak/xbyak.h>

#include <cpu/x64/cpu_isa_traits.hpp>
#include <cpu/x64/jit_generator.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "jit_weight_decompression_base.hpp"
#include "openvino/core/except.hpp"
#include "weight_decompression_kernel.hpp"

using namespace dnnl::impl::cpu::x64;
using namespace Xbyak;

namespace ov::intel_cpu {

namespace {

alignas(64) constexpr float kNf4Lookup[16] = {
    -1.0F,
    -0.6961928009986877F,
    -0.5250730514526367F,
    -0.39491748809814453F,
    -0.28444138169288635F,
    -0.18477343022823334F,
    -0.09105003625154495F,
    0.0F,
    0.07958029955625534F,
    0.16093020141124725F,
    0.24611230194568634F,
    0.33791524171829224F,
    0.44070982933044434F,
    0.5626170039176941F,
    0.7229568362236023F,
    1.0F,
};

alignas(32) constexpr uint8_t kMask0fBytes[16] = {
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
    0x0F,
};

alignas(32) constexpr int32_t kMask0fDwords[8] = {0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F};
alignas(32) constexpr int32_t kMask7Dwords[8] = {7, 7, 7, 7, 7, 7, 7, 7};
alignas(32) constexpr int32_t kMask8Dwords[8] = {8, 8, 8, 8, 8, 8, 8, 8};

inline uint8_t readPlain4Bit(const uint8_t* data, size_t idx) {
    const uint8_t byte = data[idx >> 1];
    return static_cast<uint8_t>((idx & 1U) ? (byte >> 4) : (byte & 0x0FU));
}

template <cpu_isa_t isa>
class JitNf4DecompressionKernel final : public JitWeightDecompressionBase<isa> {
public:
    DECLARE_CPU_JIT_AUX_FUNCTIONS(JitNf4DecompressionKernel)

    explicit JitNf4DecompressionKernel(const WeightDecompConfig& cfg)
        : JitWeightDecompressionBase<isa>(cfg, jit_name()) {
        this->buildKernel();
    }

    [[nodiscard]] size_t rowBytes(size_t nb_stride) const override {
        return nb_stride / 2;
    }

    void packTile(const uint8_t* src,
                  uint8_t* dst,
                  size_t OC,
                  size_t IC,
                  size_t n0,
                  size_t nb,
                  size_t nb_stride,
                  bool nonTransposed) const override {
        const size_t strideBytes = rowBytes(nb_stride);
        const size_t nBlocks16 = nb_stride / 16;

        for (size_t k = 0; k < IC; ++k) {
            uint8_t* dstRow = dst + k * strideBytes;
            for (size_t b = 0; b < nBlocks16; ++b) {
                const size_t nBase = b * 16;
                uint8_t* dstBlk = dstRow + b * 8;
                for (size_t i = 0; i < 8; ++i) {
                    const size_t nLo = nBase + i;
                    const size_t nHi = nBase + i + 8;
                    uint8_t lo = 0;
                    uint8_t hi = 0;
                    if (nLo < nb) {
                        const size_t oc = n0 + nLo;
                        const size_t idx = nonTransposed ? (k * OC + oc) : (oc * IC + k);
                        lo = readPlain4Bit(src, idx);
                    }
                    if (nHi < nb) {
                        const size_t oc = n0 + nHi;
                        const size_t idx = nonTransposed ? (k * OC + oc) : (oc * IC + k);
                        hi = readPlain4Bit(src, idx);
                    }
                    dstBlk[i] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    }

protected:
    [[nodiscard]] size_t weiBlockBytes() const override {
        return 8;  // 16 NF4 elements -> 8 bytes
    }

    void emitInitConstants(const Reg64& reg_tmp) override {
        if constexpr (isa == avx512_core) {
            this->mov(reg_tmp, reinterpret_cast<size_t>(kNf4Lookup));
            this->vmovups(this->zmm31, this->ptr[reg_tmp]);
            this->mov(reg_tmp, reinterpret_cast<size_t>(kMask0fBytes));
            this->vmovdqu(this->xmm15, this->ptr[reg_tmp]);
        } else {
            this->mov(reg_tmp, reinterpret_cast<size_t>(kNf4Lookup));
            this->vmovups(this->ymm15, this->ptr[reg_tmp]);
            this->vmovups(this->ymm14, this->ptr[reg_tmp + 8 * sizeof(float)]);
            this->mov(reg_tmp, reinterpret_cast<size_t>(kMask0fDwords));
            this->vmovdqu(this->ymm13, this->ptr[reg_tmp]);
            this->mov(reg_tmp, reinterpret_cast<size_t>(kMask7Dwords));
            this->vmovdqu(this->ymm12, this->ptr[reg_tmp]);
            this->mov(reg_tmp, reinterpret_cast<size_t>(kMask8Dwords));
            this->vmovdqu(this->ymm11, this->ptr[reg_tmp]);
        }
    }

    void emitDecode16Avx512(const Zmm& zmm_out, const Reg64& reg_wei_cur, const Reg64& /*reg_tmp*/) override {
        const Xmm xmm_out(zmm_out.getIdx());
        const Xmm xmm_hi = this->xmm1;
        this->vmovq(xmm_out, this->ptr[reg_wei_cur]);
        this->vpsrlw(xmm_hi, xmm_out, 4);
        this->vpand(xmm_hi, xmm_hi, this->xmm15);
        this->vpand(xmm_out, xmm_out, this->xmm15);
        this->vpunpcklqdq(xmm_out, xmm_out, xmm_hi);
        this->vpmovzxbd(zmm_out, xmm_out);
        this->vpermd(zmm_out, zmm_out, this->zmm31);
    }

    void emitDecode16Avx2(const Ymm& ymm_out_lo,
                          const Ymm& ymm_out_hi,
                          const Reg64& reg_wei_cur,
                          const Reg64& /*reg_tmp*/) override {
        const Ymm ymm_res = this->ymm2;
        const Ymm ymm_mask = this->ymm3;

        this->vpmovzxbd(ymm_out_lo, this->qword[reg_wei_cur]);
        this->vpsrld(ymm_out_hi, ymm_out_lo, 4);
        this->vpand(ymm_out_lo, ymm_out_lo, this->ymm13);

        auto lookup8 = [&](const Ymm& v_idx) {
            this->vpcmpgtd(ymm_mask, v_idx, this->ymm12);
            this->vpermd(ymm_res, v_idx, this->ymm15);
            this->vpsubd(v_idx, v_idx, this->ymm11);
            this->vpermd(v_idx, v_idx, this->ymm14);
            this->vblendvps(v_idx, ymm_res, v_idx, ymm_mask);
        };

        lookup8(ymm_out_lo);
        lookup8(ymm_out_hi);
    }
};

}  // namespace

std::shared_ptr<WeightDecompressionKernel> createNf4DecompressionKernel(const WeightDecompConfig& cfg) {
    if (mayiuse(avx512_core)) {
        return std::make_shared<JitNf4DecompressionKernel<avx512_core>>(cfg);
    }
    if (mayiuse(avx2)) {
        return std::make_shared<JitNf4DecompressionKernel<avx2>>(cfg);
    }
    OPENVINO_THROW("NF4 decompression kernel requires at least AVX2");
}

}  // namespace ov::intel_cpu
