// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "jit_sdot_convolution.hpp"

#include <xbyak_aarch64/xbyak_aarch64_adr.h>
#include <xbyak_aarch64/xbyak_aarch64_gen.h>
#include <xbyak_aarch64/xbyak_aarch64_label.h>
#include <xbyak_aarch64/xbyak_aarch64_reg.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "cpu/jit_utils/jit_utils.hpp"
#include "openvino/core/except.hpp"

namespace ov::intel_cpu::aarch64 {

using namespace Xbyak_aarch64;

namespace {

// ARMv8.6/FEAT_I8MM Advanced SIMD encodings (Xbyak_aarch64 currently exposes only SVE forms):
// SUDOT Vd.4S, Vn.16B, Vm.4B[index] (0 <= vd, vn <= 31; 0 <= vm <= 15; 0 <= index <= 3)
// Accumulates signed(Vn) * unsigned(Vm[index]) into Vd.
inline void emitSudotLane(CodeGenerator& cg, uint32_t vd, uint32_t vn, uint32_t vm, uint32_t index) {
    OPENVINO_ASSERT(vd < 32 && vn < 32 && vm < 16 && index < 4, "Invalid SUDOT register/lane encoding");
    const uint32_t h = (index >> 1U) & 1U;
    const uint32_t l = index & 1U;
    cg.dd(0x4f00f000U | (l << 21U) | (vm << 16U) | (h << 11U) | (vn << 5U) | vd);
}

// USDOT Vd.4S, Vn.16B, Vm.16B (0 <= vd, vn, vm <= 31)
// Accumulates unsigned(Vn) * signed(Vm) into Vd.
inline void emitUsdotVec(CodeGenerator& cg, uint32_t vd, uint32_t vn, uint32_t vm) {
    OPENVINO_ASSERT(vd < 32 && vn < 32 && vm < 32, "Invalid USDOT register encoding");
    cg.dd(0x4e809c00U | (vm << 16U) | (vn << 5U) | vd);
}

// Emit 16-byte literal vector constant into the code stream after ret().
inline void emitBytes16(CodeGenerator& cg, const std::array<uint8_t, 16>& bytes) {
    for (size_t i = 0; i < 16; i += 4) {
        const uint32_t word = static_cast<uint32_t>(bytes[i + 0]) | (static_cast<uint32_t>(bytes[i + 1]) << 8U) |
                              (static_cast<uint32_t>(bytes[i + 2]) << 16U) |
                              (static_cast<uint32_t>(bytes[i + 3]) << 24U);
        cg.dd(word);
    }
}

// Emit one K4 step of Mr=4, Nr=16: 4 weight loads (v0..v3) x 4 pixels in vA (Rm < 16) -> v16..v31.
inline void emitMr4Nr16Step(CodeGenerator& cg, const XReg& wBase, int32_t wOffset, uint32_t vAIdx, bool useI8mm) {
    if (!useI8mm) {
        // Rebase unsigned activations by 128 using v5 = 0x80 mask before SDOT.
        cg.eor(VReg16B(vAIdx), VReg16B(vAIdx), cg.v5.b);
    }
    cg.ldp(cg.q0, cg.q1, ptr(wBase, wOffset));
    cg.ldp(cg.q2, cg.q3, ptr(wBase, wOffset + 32));
    for (uint32_t p = 0; p < 4; ++p) {
        for (uint32_t b = 0; b < 4; ++b) {
            const uint32_t accIdx = 16 + p * 4 + b;
            if (useI8mm) {
                emitSudotLane(cg, accIdx, b, vAIdx, p);
            } else {
                cg.sdot(VReg4S(accIdx), VReg16B(b), VReg4B(vAIdx)[p]);
            }
        }
    }
}

}  // namespace

void U8Oc16DotKernel::packWeights(const int8_t* weightsOhwi,
                                  InputLayout inputLayout,
                                  std::array<int8_t, packedWeightBytes>& packedWeights,
                                  std::array<int32_t, outputChannels>& corrections) {
    packedWeights.fill(0);
    corrections.fill(0);

    auto wAt = [weightsOhwi](size_t oc, size_t ky, size_t kx, size_t c) -> int8_t {
        return weightsOhwi[((oc * 3 + ky) * 3 + kx) * 3 + c];
    };

    for (size_t oc = 0; oc < outputChannels; ++oc) {
        int32_t sum = 0;
        for (size_t i = 0; i < filterElements; ++i) {
            sum += weightsOhwi[oc * filterElements + i];
        }
        corrections[oc] = 128 * sum;

        auto store = [&](size_t step, size_t lane, int8_t val) {
            packedWeights[step * 64 + oc * 4 + lane] = val;
        };

        if (inputLayout == InputLayout::Nspc) {
            // Each row ky contributes 9 bytes:
            //   step 2*ky + 0: bytes 0..3 = (kx=0,c=0..2), (kx=1,c=0)
            //   step 2*ky + 1: bytes 4..7 = (kx=1,c=1..2), (kx=2,c=0..1)
            //   step 6:        the 9th bytes (kx=2,c=2) for ky=0,1,2 and 0.
            for (size_t ky = 0; ky < 3; ++ky) {
                const int8_t* rowW = weightsOhwi + (oc * 3 + ky) * 9;
                for (size_t j = 0; j < 4; ++j) {
                    store(ky * 2 + 0, j, rowW[j]);
                    store(ky * 2 + 1, j, rowW[4 + j]);
                }
                store(6, ky, rowW[8]);
            }
        } else {
            // Planar NCSP order:
            //   steps 0..2 (kx=0,1,2): (ky=0,c=0), (ky=0,c=1), (ky=0,c=2), (ky=1,c=0)
            //   steps 3..5 (kx=0,1,2): (ky=1,c=1), (ky=1,c=2), (ky=2,c=0), (ky=2,c=1)
            //   step 6:                (ky=2,kx=0,c=2), (ky=2,kx=1,c=2), (ky=2,kx=2,c=2), 0
            for (size_t kx = 0; kx < 3; ++kx) {
                store(kx, 0, wAt(oc, 0, kx, 0));
                store(kx, 1, wAt(oc, 0, kx, 1));
                store(kx, 2, wAt(oc, 0, kx, 2));
                store(kx, 3, wAt(oc, 1, kx, 0));

                store(3 + kx, 0, wAt(oc, 1, kx, 1));
                store(3 + kx, 1, wAt(oc, 1, kx, 2));
                store(3 + kx, 2, wAt(oc, 2, kx, 0));
                store(3 + kx, 3, wAt(oc, 2, kx, 1));

                store(6, kx, wAt(oc, 2, kx, 2));
            }
        }
    }
}

U8Oc16DotKernel::U8Oc16DotKernel(bool useI8mm, InputLayout inputLayout) : m_inputLayout(inputLayout) {
    Label done;
    if (inputLayout == InputLayout::Nspc) {
        // Args: x0=row0, x1=row1, x2=row2, x3=packedWeights, x4=dst, x5=count4, x6=correction, x7=dstPixelStrideBytes
        cbz(x5, done);
        // Save callee-saved d8..d15 (lower 64 bits per AAPCS64).
        stp(d8, d9, pre_ptr(sp, -64));
        stp(d10, d11, ptr(sp, 16));
        stp(d12, d13, ptr(sp, 32));
        stp(d14, d15, ptr(sp, 48));

        Label tblIdx0, tblIdx1, tblTail0, tblTail1, tblTail2;
        adr(x9, tblIdx0);
        ldp(q8, q9, ptr(x9, 0));
        ldp(q10, q11, ptr(x9, 32));
        ldr(q12, ptr(x9, 64));

        if (!useI8mm) {
            movi(v5.b, 128);
            ldp(q14, q15, ptr(x6, 0));
            // Keep correction[0..7] in q14..q15; load correction[8..15] from [x6, #32] each iter.
        }

        const auto loop = L();
        if (useI8mm) {
            for (uint32_t r = 16; r < 32; ++r) {
                movi(VReg16B(r), 0);
            }
        } else {
            ldp(q18, q19, ptr(x6, 32));
            mov(v16.b16, v14.b16);
            mov(v17.b16, v15.b16);
            for (uint32_t p = 1; p < 4; ++p) {
                mov(VReg16B(16 + p * 4 + 0), v16.b16);
                mov(VReg16B(16 + p * 4 + 1), v17.b16);
                mov(VReg16B(16 + p * 4 + 2), v18.b16);
                mov(VReg16B(16 + p * 4 + 3), v19.b16);
            }
        }

        // Row 0 -> steps 0, 1 + accumulate 9th bytes into v7
        ldr(q6, ptr(x0));
        tbl(v4.b16, v6.b16, v8.b16);
        emitMr4Nr16Step(*this, x3, 0 * 64, 4, useI8mm);
        ldur(q6, ptr(x0, 2));
        tbl(v4.b16, v6.b16, v9.b16);
        emitMr4Nr16Step(*this, x3, 1 * 64, 4, useI8mm);
        tbl(v7.b16, v6.b16, v10.b16);

        // Row 1 -> steps 2, 3 + merge 9th bytes into v7
        ldr(q6, ptr(x1));
        tbl(v4.b16, v6.b16, v8.b16);
        emitMr4Nr16Step(*this, x3, 2 * 64, 4, useI8mm);
        ldur(q6, ptr(x1, 2));
        tbl(v4.b16, v6.b16, v9.b16);
        emitMr4Nr16Step(*this, x3, 3 * 64, 4, useI8mm);
        tbl(v13.b16, v6.b16, v11.b16);
        orr(v7.b16, v7.b16, v13.b16);

        // Row 2 -> steps 4, 5 + finish 9th bytes into v4 -> step 6
        ldr(q6, ptr(x2));
        tbl(v4.b16, v6.b16, v8.b16);
        emitMr4Nr16Step(*this, x3, 4 * 64, 4, useI8mm);
        ldur(q6, ptr(x2, 2));
        tbl(v4.b16, v6.b16, v9.b16);
        emitMr4Nr16Step(*this, x3, 5 * 64, 4, useI8mm);
        tbl(v13.b16, v6.b16, v12.b16);
        orr(v4.b16, v7.b16, v13.b16);
        emitMr4Nr16Step(*this, x3, 6 * 64, 4, useI8mm);

        for (uint32_t r = 16; r < 32; ++r) {
            scvtf(VReg4S(r), VReg4S(r));
        }
        for (uint32_t p = 0; p < 4; ++p) {
            stp(QReg(16 + p * 4 + 0), QReg(16 + p * 4 + 1), ptr(x4, 0));
            stp(QReg(16 + p * 4 + 2), QReg(16 + p * 4 + 3), ptr(x4, 32));
            add(x4, x4, x7);
        }

        add(x0, x0, mr * inputChannels);
        add(x1, x1, mr * inputChannels);
        add(x2, x2, mr * inputChannels);
        subs(x5, x5, 1);
        b(NE, loop);

        ldp(d14, d15, ptr(sp, 48));
        ldp(d12, d13, ptr(sp, 32));
        ldp(d10, d11, ptr(sp, 16));
        ldp(d8, d9, post_ptr(sp, 64));
        L(done);
        ret();

        align(16);
        L(tblIdx0);
        emitBytes16(*this, {0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11, 12});
        L(tblIdx1);
        emitBytes16(*this, {2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14});
        L(tblTail0);
        emitBytes16(*this, {6, 255, 255, 255, 9, 255, 255, 255, 12, 255, 255, 255, 15, 255, 255, 255});
        L(tblTail1);
        emitBytes16(*this, {255, 6, 255, 255, 255, 9, 255, 255, 255, 12, 255, 255, 255, 15, 255, 255});
        L(tblTail2);
        emitBytes16(*this, {255, 255, 6, 255, 255, 255, 9, 255, 255, 255, 12, 255, 255, 255, 15, 255});
    } else {
        // Planar NCSP direct-row kernel.
        // Args: x0=rows9, x1=packedWeights, x2=dst, x3=count4, x4=correction, x5=dstPixelStrideBytes
        cbz(x3, done);
        stp(d8, d9, pre_ptr(sp, -64));
        stp(d10, d11, ptr(sp, 16));
        stp(d12, d13, ptr(sp, 32));
        stp(d14, d15, ptr(sp, 48));

        Label tblB2;
        adr(x6, tblB2);
        ldr(q8, ptr(x6));

        // Load all 9 planar row pointers into caller-saved GPRs x7, x9..x15, x0.
        ldp(x7, x9, ptr(x0, 0));     // r0, g0
        ldp(x10, x11, ptr(x0, 16));  // b0, r1
        ldp(x12, x13, ptr(x0, 32));  // g1, b1
        ldp(x14, x15, ptr(x0, 48));  // r2, g2
        ldr(x0, ptr(x0, 64));        // b2

        if (!useI8mm) {
            movi(v5.b, 128);
            ldp(q9, q10, ptr(x4, 0));
            ldp(q11, q12, ptr(x4, 32));
        }

        mov(x6, 0);  // byte offset along planar rows

        const auto loop = L();
        if (useI8mm) {
            for (uint32_t r = 16; r < 32; ++r) {
                movi(VReg16B(r), 0);
            }
        } else {
            for (uint32_t p = 0; p < 4; ++p) {
                mov(VReg16B(16 + p * 4 + 0), v9.b16);
                mov(VReg16B(16 + p * 4 + 1), v10.b16);
                mov(VReg16B(16 + p * 4 + 2), v11.b16);
                mov(VReg16B(16 + p * 4 + 3), v12.b16);
            }
        }

        // Group A: (r0, g0, b0, r1) at kx = 0, 1, 2 -> steps 0, 1, 2
        ldr(d6, ptr(x7, x6));
        ldr(d7, ptr(x9, x6));
        ldr(d13, ptr(x10, x6));
        ldr(d14, ptr(x11, x6));
        zip1(v6.b16, v6.b16, v7.b16);
        zip1(v13.b16, v13.b16, v14.b16);
        zip1(v7.h8, v6.h8, v13.h8);
        zip2(v13.h8, v6.h8, v13.h8);
        mov(v4.b16, v7.b16);
        emitMr4Nr16Step(*this, x1, 0 * 64, 4, useI8mm);
        ext(v4.b16, v7.b16, v13.b16, 4);
        emitMr4Nr16Step(*this, x1, 1 * 64, 4, useI8mm);
        ext(v4.b16, v7.b16, v13.b16, 8);
        emitMr4Nr16Step(*this, x1, 2 * 64, 4, useI8mm);

        // Group B: (g1, b1, r2, g2) at kx = 0, 1, 2 -> steps 3, 4, 5
        ldr(d6, ptr(x12, x6));
        ldr(d7, ptr(x13, x6));
        ldr(d13, ptr(x14, x6));
        ldr(d14, ptr(x15, x6));
        zip1(v6.b16, v6.b16, v7.b16);
        zip1(v13.b16, v13.b16, v14.b16);
        zip1(v7.h8, v6.h8, v13.h8);
        zip2(v13.h8, v6.h8, v13.h8);
        mov(v4.b16, v7.b16);
        emitMr4Nr16Step(*this, x1, 3 * 64, 4, useI8mm);
        ext(v4.b16, v7.b16, v13.b16, 4);
        emitMr4Nr16Step(*this, x1, 4 * 64, 4, useI8mm);
        ext(v4.b16, v7.b16, v13.b16, 8);
        emitMr4Nr16Step(*this, x1, 5 * 64, 4, useI8mm);

        // Group C: b2 at kx = 0, 1, 2 + zero pad -> step 6
        ldr(d6, ptr(x0, x6));
        tbl(v4.b16, v6.b16, v8.b16);
        emitMr4Nr16Step(*this, x1, 6 * 64, 4, useI8mm);

        for (uint32_t r = 16; r < 32; ++r) {
            scvtf(VReg4S(r), VReg4S(r));
        }
        for (uint32_t p = 0; p < 4; ++p) {
            stp(QReg(16 + p * 4 + 0), QReg(16 + p * 4 + 1), ptr(x2, 0));
            stp(QReg(16 + p * 4 + 2), QReg(16 + p * 4 + 3), ptr(x2, 32));
            add(x2, x2, x5);
        }

        add(x6, x6, mr);
        subs(x3, x3, 1);
        b(NE, loop);

        ldp(d14, d15, ptr(sp, 48));
        ldp(d12, d13, ptr(sp, 32));
        ldp(d10, d11, ptr(sp, 16));
        ldp(d8, d9, post_ptr(sp, 64));
        L(done);
        ret();

        align(16);
        L(tblB2);
        emitBytes16(*this, {0, 1, 2, 255, 1, 2, 3, 255, 2, 3, 4, 255, 3, 4, 5, 255});
    }

    ready();
    const char* name = nullptr;
    if (inputLayout == InputLayout::Nspc) {
        name = useI8mm ? "U8Oc16DotKernel_Nspc_I8mm" : "U8Oc16DotKernel_Nspc_DotProd";
    } else {
        name = useI8mm ? "U8Oc16DotKernel_Ncsp_I8mm" : "U8Oc16DotKernel_Ncsp_DotProd";
    }
    dnnl::impl::cpu::jit_utils::register_jit_code(getCode(), getSize(), name, __FILE__);
}

void U8Oc16DotKernel::runNspc(const uint8_t* row0,
                              const uint8_t* row1,
                              const uint8_t* row2,
                              const int8_t* packedWeights,
                              float* dst,
                              size_t count4,
                              const int32_t* correction,
                              size_t dstPixelStrideBytes) const {
    OPENVINO_ASSERT(m_inputLayout == InputLayout::Nspc, "U8Oc16DotKernel::runNspc called on non-NSPC kernel");
    using Function =
        void (*)(const uint8_t*, const uint8_t*, const uint8_t*, const int8_t*, float*, size_t, const int32_t*, size_t);
    getCode<Function>()(row0, row1, row2, packedWeights, dst, count4, correction, dstPixelStrideBytes);
}

void U8Oc16DotKernel::runNcsp(const uint8_t* const* rows9,
                              const int8_t* packedWeights,
                              float* dst,
                              size_t count4,
                              const int32_t* correction,
                              size_t dstPixelStrideBytes) const {
    OPENVINO_ASSERT(m_inputLayout == InputLayout::Ncsp, "U8Oc16DotKernel::runNcsp called on non-NCSP kernel");
    using Function = void (*)(const uint8_t* const*, const int8_t*, float*, size_t, const int32_t*, size_t);
    getCode<Function>()(rows9, packedWeights, dst, count4, correction, dstPixelStrideBytes);
}

Oc1DotKernel::Oc1DotKernel(size_t channels, bool unsignedInput, bool useI8mm) : m_useI8mm(useI8mm) {
    // Args: x0=row0, x1=row1, x2=row2, x3=weights, x4=dst, x5=count4, w6=correction, s0=scale, s1=bias
    Label done;
    cbz(x5, done);
    stp(d8, d9, pre_ptr(sp, -32));
    str(d10, ptr(sp, 16));

    // Broadcast epilogue scalars once before loop.
    dup(v8.s4, w6);        // correction
    dup(v9.s4, v1.s[0]);   // bias (from s1)
    dup(v10.s4, v0.s[0]);  // scale (from s0)

    const bool rebaseWithEor = unsignedInput && !useI8mm;
    if (rebaseWithEor) {
        movi(v7.b, 128);
    }

    auto loadVec = [&](uint32_t regIdx, const XReg& base, size_t byteOff, size_t bytes) {
        if (byteOff % bytes == 0 && byteOff < bytes * 4096) {
            const auto off = static_cast<int32_t>(byteOff);
            if (bytes == 16) {
                ldr(QReg(regIdx), ptr(base, off));
            } else if (bytes == 8) {
                ldr(DReg(regIdx), ptr(base, off));
            } else {
                ldr(SReg(regIdx), ptr(base, off));
            }
        } else if (byteOff <= 255) {
            const auto off = static_cast<int32_t>(byteOff);
            if (bytes == 16) {
                ldur(QReg(regIdx), ptr(base, off));
            } else if (bytes == 8) {
                ldur(DReg(regIdx), ptr(base, off));
            } else {
                ldur(SReg(regIdx), ptr(base, off));
            }
        } else {
            add(x7, base, static_cast<uint32_t>(byteOff));
            if (bytes == 16) {
                ldr(QReg(regIdx), ptr(x7));
            } else if (bytes == 8) {
                ldr(DReg(regIdx), ptr(x7));
            } else {
                ldr(SReg(regIdx), ptr(x7));
            }
        }
    };

    auto emitDot = [&](uint32_t accIdx, uint32_t actIdx, uint32_t weiIdx) {
        if (unsignedInput && useI8mm) {
            emitUsdotVec(*this, accIdx, actIdx, weiIdx);
        } else {
            sdot(VReg4S(accIdx), VReg16B(actIdx), VReg16B(weiIdx));
        }
    };

    const auto loop = L();
    movi(v16.b, 0);
    movi(v17.b, 0);
    movi(v18.b, 0);
    movi(v19.b, 0);

    const std::array<XReg, 3> rowRegs{x0, x1, x2};
    for (size_t ky = 0; ky < 3; ++ky) {
        Label skipRow;
        const XReg& rowReg = rowRegs[ky];
        cbz(rowReg, skipRow);

        for (size_t c = 0; c < channels;) {
            const size_t remaining = channels - c;
            size_t bytes = 4;
            if (remaining >= 16) {
                bytes = 16;
            } else if (remaining >= 8) {
                bytes = 8;
            }

            // Load 3 horizontal tap weights once and share across all 4 output pixels.
            loadVec(0, x3, (ky * 3 + 0) * channels + c, bytes);
            loadVec(1, x3, (ky * 3 + 1) * channels + c, bytes);
            loadVec(2, x3, (ky * 3 + 2) * channels + c, bytes);

            // Load 6 consecutive input pixels and reuse shared taps across the 4 output pixels.
            // Note: ldr s/d zero-extends upper lanes, so upper weight bytes are 0 and contribute 0 even after eor.
            loadVec(3, rowReg, 0 * channels + c, bytes);
            if (rebaseWithEor) {
                eor(v3.b, v3.b, v7.b);
            }
            emitDot(16, 3, 0);

            loadVec(4, rowReg, 1 * channels + c, bytes);
            if (rebaseWithEor) {
                eor(v4.b, v4.b, v7.b);
            }
            emitDot(16, 4, 1);
            emitDot(17, 4, 0);

            loadVec(5, rowReg, 2 * channels + c, bytes);
            if (rebaseWithEor) {
                eor(v5.b, v5.b, v7.b);
            }
            emitDot(16, 5, 2);
            emitDot(17, 5, 1);
            emitDot(18, 5, 0);

            loadVec(3, rowReg, 3 * channels + c, bytes);
            if (rebaseWithEor) {
                eor(v3.b, v3.b, v7.b);
            }
            emitDot(17, 3, 2);
            emitDot(18, 3, 1);
            emitDot(19, 3, 0);

            loadVec(4, rowReg, 4 * channels + c, bytes);
            if (rebaseWithEor) {
                eor(v4.b, v4.b, v7.b);
            }
            emitDot(18, 4, 2);
            emitDot(19, 4, 1);

            loadVec(5, rowReg, 5 * channels + c, bytes);
            if (rebaseWithEor) {
                eor(v5.b, v5.b, v7.b);
            }
            emitDot(19, 5, 2);

            c += bytes;
        }

        add(rowReg, rowReg, static_cast<uint32_t>(mr * channels));
        L(skipRow);
    }

    // Horizontal reduce 4 accumulators into v16.4s and run 4-wide FP32 epilogue.
    addp(v16.s4, v16.s4, v17.s4);
    addp(v18.s4, v18.s4, v19.s4);
    addp(v16.s4, v16.s4, v18.s4);
    add(v16.s4, v16.s4, v8.s4);
    scvtf(v16.s4, v16.s4);
    fadd(v16.s4, v16.s4, v9.s4);
    fmul(v16.s4, v16.s4, v10.s4);
    str(q16, post_ptr(x4, static_cast<int32_t>(mr * sizeof(float))));

    subs(x5, x5, 1);
    b(NE, loop);

    ldr(d10, ptr(sp, 16));
    ldp(d8, d9, post_ptr(sp, 32));
    L(done);
    ret();
    ready();

    const char* name = "Oc1DotKernel_I8_DotProd";
    if (unsignedInput) {
        name = useI8mm ? "Oc1DotKernel_U8_I8mm" : "Oc1DotKernel_U8_DotProd";
    }
    dnnl::impl::cpu::jit_utils::register_jit_code(getCode(), getSize(), name, __FILE__);
}

void Oc1DotKernel::operator()(const int8_t* row0,
                              const int8_t* row1,
                              const int8_t* row2,
                              const int8_t* weights,
                              float* dst,
                              size_t count4,
                              int32_t correction,
                              float scale,
                              float bias) const {
    using Function =
        void (*)(const int8_t*, const int8_t*, const int8_t*, const int8_t*, float*, size_t, int32_t, float, float);
    getCode<Function>()(row0, row1, row2, weights, dst, count4, correction, scale, bias);
}

}  // namespace ov::intel_cpu::aarch64
