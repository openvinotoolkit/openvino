// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Kernels of the contiguous runs (inner == 1) of ReduceSum, ReduceMean, ReduceL1 and ReduceL2, and of ReduceProd (every
// layout, at the end of this file) for reduce_f16.cpp. No include guard: reduce_f16.cpp includes this file twice, with
// REDUCE_F16_FHM 0 in namespace base (Armv8.0: FCVTL, FCVTL2) and with REDUCE_F16_FHM 1 in namespace fhm, inside an
// "arch=armv8.2-a+fp16fml" target region (FEAT_FHM: FMLAL, FMLAL2). Both add the same values in the same lanes and
// order with the same f32 roundings: FMLAL(acc, x, 1.0) is acc + f32(x) rounded once (x * 1.0 is exact), and
// FMLAL(acc, x, x) is fma(f32(x), f32(x), acc). The results are bitwise the same with both: FMLAL flushes the f16
// subnormal inputs when FPCR.FZ16 is set (FCVTL does not), so the fhm entry points run the base FCVTL kernels in a
// thread with FPCR.FZ16 set (keepsF16Subnormals). ReduceProd differs: see kPairChains.

#if REDUCE_F16_FHM
REDUCE_F16_ALWAYS_INLINE float16x8_t f16Ones() {
    return vreinterpretq_f16_u16(vdupq_n_u16(kF16OneBits));
}
#endif

// ReduceL1 adds |x|: the sign bits are cleared before the conversion.
template <Accumulation A>
REDUCE_F16_ALWAYS_INLINE float16x8_t prepare(float16x8_t v) {
    if constexpr (A == Accumulation::AbsSum) {
        return vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(v), vdupq_n_u16(kF16SignBit)));
    } else {
        return v;
    }
}

// acc + the 4 low values of v (prepared) in f32, or their squares for ReduceL2
template <Accumulation A>
REDUCE_F16_ALWAYS_INLINE float32x4_t addLow(float32x4_t acc, float16x8_t v) {
#if REDUCE_F16_FHM
    if constexpr (A == Accumulation::SquareSum) {
        return vfmlalq_low_f16(acc, v, v);
    } else {
        return vfmlalq_low_f16(acc, v, f16Ones());
    }
#else
    const float32x4_t x = vcvt_f32_f16(vget_low_f16(v));
    if constexpr (A == Accumulation::SquareSum) {
        return vfmaq_f32(acc, x, x);
    } else {
        return vaddq_f32(acc, x);
    }
#endif
}

// acc + the 4 high values of v (prepared)
template <Accumulation A>
REDUCE_F16_ALWAYS_INLINE float32x4_t addHigh(float32x4_t acc, float16x8_t v) {
#if REDUCE_F16_FHM
    if constexpr (A == Accumulation::SquareSum) {
        return vfmlalq_high_f16(acc, v, v);
    } else {
        return vfmlalq_high_f16(acc, v, f16Ones());
    }
#else
    const float32x4_t x = vcvt_high_f32_f16(v);
    if constexpr (A == Accumulation::SquareSum) {
        return vfmaq_f32(acc, x, x);
    } else {
        return vaddq_f32(acc, x);
    }
#endif
}

// 8 values into one accumulator: the same additions per lane as two steps of 4 values
template <Accumulation A>
REDUCE_F16_ALWAYS_INLINE float32x4_t add8(float32x4_t acc, const ov::float16* p) {
    const float16x8_t v = prepare<A>(load8(p));
    return addHigh<A>(addLow<A>(acc, v), v);
}

template <Accumulation A>
REDUCE_F16_ALWAYS_INLINE float32x4_t add4(float32x4_t acc, const ov::float16* p) {
    const float16x4_t h = vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(p)));
    return addLow<A>(acc, prepare<A>(vcombine_f16(h, h)));
}

// The 16 lanes of 4 accumulators added in f64 into a pair (ReduceSum and ReduceL1): exact while the sum of their
// absolute values stays below 2^29 (see sumRunPair), so their order does not matter.
REDUCE_F16_ALWAYS_INLINE float64x2_t lanesF64(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3) {
    const float64x2_t w0 = vaddq_f64(vcvt_f64_f32(vget_low_f32(a0)), vcvt_f64_f32(vget_low_f32(a2)));
    const float64x2_t w1 = vaddq_f64(vcvt_high_f64_f32(a0), vcvt_high_f64_f32(a2));
    const float64x2_t w2 = vaddq_f64(vcvt_f64_f32(vget_low_f32(a1)), vcvt_f64_f32(vget_low_f32(a3)));
    const float64x2_t w3 = vaddq_f64(vcvt_high_f64_f32(a1), vcvt_high_f64_f32(a3));
    return vaddq_f64(vaddq_f64(w0, w2), vaddq_f64(w1, w3));
}

// sumRunPair from kWideRunMin values on: blocks of 64 values, the first 32 into acc[0..3] as sumRunPair, the
// next 32 the same way into acc[4..7] (32 lanes, each one the values of one lane of sumRunPair in one block out of
// two); a last block of 32 values into acc[0..3], then the rest as sumRunPair. 8 independent chains instead of 4 (the
// FMLAL rate on long rows: Neoverse V2 10 values per cycle instead of 7.7), half as many values per lane. Out of line
// (one call per run of 512 values or more) and with REDUCE_F16_KEEP_IN_REGISTERS: GCC 13 adds vector moves to the
// accumulator chains of some inlined copies and of the plain out-of-line loop (Neoverse V2: up to 1.5x slower).
template <Accumulation A>
REDUCE_F16_NOINLINE float64x2_t sumRunPairWide(const ov::float16* p, size_t len) {
    // Named accumulators, not an array: GCC keeps an array on the stack (a store per accumulator and block).
    float32x4_t a0 = vdupq_n_f32(0.0F);
    float32x4_t a1 = a0;
    float32x4_t a2 = a0;
    float32x4_t a3 = a0;
    float32x4_t a4 = a0;
    float32x4_t a5 = a0;
    float32x4_t a6 = a0;
    float32x4_t a7 = a0;
    size_t r = 0;
    for (; r + 64 <= len; r += 64) {
        const float16x8_t v0 = prepare<A>(load8(p + r));
        const float16x8_t v1 = prepare<A>(load8(p + r + 8));
        const float16x8_t v2 = prepare<A>(load8(p + r + 16));
        const float16x8_t v3 = prepare<A>(load8(p + r + 24));
        const float16x8_t v4 = prepare<A>(load8(p + r + 32));
        const float16x8_t v5 = prepare<A>(load8(p + r + 40));
        const float16x8_t v6 = prepare<A>(load8(p + r + 48));
        const float16x8_t v7 = prepare<A>(load8(p + r + 56));
        a0 = addLow<A>(a0, v0);
        a1 = addLow<A>(a1, v1);
        a2 = addLow<A>(a2, v2);
        a3 = addLow<A>(a3, v3);
        a4 = addLow<A>(a4, v4);
        a5 = addLow<A>(a5, v5);
        a6 = addLow<A>(a6, v6);
        a7 = addLow<A>(a7, v7);
        a0 = addHigh<A>(a0, v0);
        a1 = addHigh<A>(a1, v1);
        a2 = addHigh<A>(a2, v2);
        a3 = addHigh<A>(a3, v3);
        a4 = addHigh<A>(a4, v4);
        a5 = addHigh<A>(a5, v5);
        a6 = addHigh<A>(a6, v6);
        a7 = addHigh<A>(a7, v7);
        REDUCE_F16_KEEP_IN_REGISTERS(a0, a1, a2, a3, a4, a5, a6, a7);
    }
    if (r + 32 <= len) {
        a0 = add8<A>(a0, p + r);
        a1 = add8<A>(a1, p + r + 8);
        a2 = add8<A>(a2, p + r + 16);
        a3 = add8<A>(a3, p + r + 24);
        r += 32;
    }
    for (; r + 8 <= len; r += 8) {
        a0 = add8<A>(a0, p + r);
    }
    for (; r + 4 <= len; r += 4) {
        a0 = add4<A>(a0, p + r);
    }
    return vaddq_f64(lanesF64(a0, a1, a2, a3), lanesF64(a4, a5, a6, a7));
}

// ReduceSum and ReduceMean (A: Sum), or ReduceL1 (A: AbsSum, the absolute values: prepare clears the sign bits), of
// `len` contiguous values: an f64 pair, whose two values added, then the last len % 4 values in order (added by the
// caller), give the result.
//
// Below kWideRunMin values, 4 accumulators (16 f32 lanes): in each block of 32 values, the 8 values at offsets
// [8k, 8k + 8) go to acc[k], the 4 low ones then the 4 high ones (lane 4k + j % 4 for offset 8k + j). The rest goes to
// acc[0] by 4 values (8 at a time are the same additions). The lane partials are added in f64: the f16 values are
// multiples of 2^-24, and so are the lane partials, so their f64 sum is exact while the sum of their absolute values
// stays below 2^29, always for 8192 values or fewer (|x| < 2^16). Lane partials of opposite signs then cancel exactly,
// whatever lanes the values fall into; the lane partials themselves are f32 sums, rounded at each addition. Below 32
// values only acc[0] holds values (the other lanes would add +0).
template <Accumulation A>
REDUCE_F16_ALWAYS_INLINE float64x2_t sumRunPair(const ov::float16* p, size_t len) {
    static_assert(A != Accumulation::SquareSum, "the squares are added in f32 (squareSumLanes)");
    float32x4_t a0 = vdupq_n_f32(0.0F);
    size_t r = 0;
    if (len < 32) {
        for (; r + 8 <= len; r += 8) {
            a0 = add8<A>(a0, p + r);
        }
        for (; r + 4 <= len; r += 4) {
            a0 = add4<A>(a0, p + r);
        }
        return vaddq_f64(vcvt_f64_f32(vget_low_f32(a0)), vcvt_high_f64_f32(a0));
    }
    if (len >= kWideRunMin) {
        return sumRunPairWide<A>(p, len);
    }
    // Named accumulators, not an array: GCC would keep an array on the stack or add moves to the chains.
    float32x4_t a1 = a0;
    float32x4_t a2 = a0;
    float32x4_t a3 = a0;
    for (; r + 32 <= len; r += 32) {
        const float16x8_t v0 = prepare<A>(load8(p + r));
        const float16x8_t v1 = prepare<A>(load8(p + r + 8));
        const float16x8_t v2 = prepare<A>(load8(p + r + 16));
        const float16x8_t v3 = prepare<A>(load8(p + r + 24));
        a0 = addLow<A>(a0, v0);
        a1 = addLow<A>(a1, v1);
        a2 = addLow<A>(a2, v2);
        a3 = addLow<A>(a3, v3);
        a0 = addHigh<A>(a0, v0);
        a1 = addHigh<A>(a1, v1);
        a2 = addHigh<A>(a2, v2);
        a3 = addHigh<A>(a3, v3);
    }
    for (; r + 8 <= len; r += 8) {
        a0 = add8<A>(a0, p + r);
    }
    for (; r + 4 <= len; r += 4) {
        a0 = add4<A>(a0, p + r);
    }
    return lanesF64(a0, a1, a2, a3);
}

// ReduceL2 of `len` contiguous values: 4 f32 lanes, whose vaddvq_f32, then the squares of the last len % 4 values in
// order (added by the caller), give the result.
//
// 8 accumulators (32 lanes): vector k of a block of 32 values goes to acc[2k] (4 low values) and acc[2k + 1] (4 high
// ones); the rest by 4 values into acc[0]; then acc[k] + acc[k + 4] and ((acc[0] + acc[1]) + (acc[2] + acc[3])), in
// f32: the terms are non-negative, nothing cancels, the f32 additions add a relative error of about 2^-24. Below 32
// values only acc[0] holds values (+0 plus non-negative terms is never -0: adding the +0 lanes changes nothing).
REDUCE_F16_ALWAYS_INLINE float32x4_t squareSumLanes(const ov::float16* p, size_t len) {
    constexpr auto Q = Accumulation::SquareSum;
    float32x4_t a0 = vdupq_n_f32(0.0F);
    size_t r = 0;
    if (len < 32) {
        for (; r + 4 <= len; r += 4) {
            a0 = add4<Q>(a0, p + r);
        }
        return a0;
    }
    float32x4_t a1 = a0;
    float32x4_t a2 = a0;
    float32x4_t a3 = a0;
    float32x4_t a4 = a0;
    float32x4_t a5 = a0;
    float32x4_t a6 = a0;
    float32x4_t a7 = a0;
    for (; r + 32 <= len; r += 32) {
        const float16x8_t v0 = load8(p + r);
        const float16x8_t v1 = load8(p + r + 8);
        const float16x8_t v2 = load8(p + r + 16);
        const float16x8_t v3 = load8(p + r + 24);
        a0 = addLow<Q>(a0, v0);
        a1 = addHigh<Q>(a1, v0);
        a2 = addLow<Q>(a2, v1);
        a3 = addHigh<Q>(a3, v1);
        a4 = addLow<Q>(a4, v2);
        a5 = addHigh<Q>(a5, v2);
        a6 = addLow<Q>(a6, v3);
        a7 = addHigh<Q>(a7, v3);
    }
    for (; r + 4 <= len; r += 4) {
        a0 = add4<Q>(a0, p + r);
    }
    a0 = vaddq_f32(a0, a4);
    a1 = vaddq_f32(a1, a5);
    a2 = vaddq_f32(a2, a6);
    a3 = vaddq_f32(a3, a7);
    return vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
}

// ReduceSum (A: Sum, F: None), ReduceMean (A: Sum) or ReduceL1 (A: AbsSum, F: None) of `rows` contiguous rows of `len`
// values into dst[0, rows): 4 rows at a time, each rounded once to f16 (toF16), so the rows do not go through calls or
// f32. Out of line (one call per tile of rows): inlined together into reduceRows, GCC 13 adds vector moves to the
// accumulator chains of their loops.
template <Accumulation A, Finish F>
REDUCE_F16_NOINLINE void reduceRowsSum(const ov::float16* src, size_t len, size_t rows, ov::float16* dst) {
    const float64x2_t n = vdupq_n_f64(static_cast<double>(len));
    const float64x2_t inv = vdupq_n_f64(1.0 / static_cast<double>(len));
    const size_t body = len & ~size_t{3};
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const ov::float16* p = src + (r * len);
        // lane j of vpaddq_f64(a, b) is a[0] + a[1] (j = 0) or b[0] + b[1] (j = 1): the vaddvq_f64 of two rows
        float64x2_t lo = vpaddq_f64(sumRunPair<A>(p, len), sumRunPair<A>(p + len, len));
        float64x2_t hi = vpaddq_f64(sumRunPair<A>(p + (2 * len), len), sumRunPair<A>(p + (3 * len), len));
        for (size_t k = body; k < len; ++k) {
            lo = vaddq_f64(lo, f64Pair<A>(p[k], p[len + k]));
            hi = vaddq_f64(hi, f64Pair<A>(p[(2 * len) + k], p[(3 * len) + k]));
        }
        lo = finish<F>(lo, n, inv);
        hi = finish<F>(hi, n, inv);
        vst1_u16(reinterpret_cast<uint16_t*>(dst + r), toF16(lo, hi));
    }
    for (; r < rows; ++r) {
        const ov::float16* p = src + (r * len);
        const float64x2_t w = sumRunPair<A>(p, len);
        float64x2_t s = vpaddq_f64(w, w);
        for (size_t k = body; k < len; ++k) {
            s = vaddq_f64(s, vdupq_n_f64(termF64<A>(p[k])));
        }
        s = finish<F>(s, n, inv);
        dst[r] = f64ToF16(vgetq_lane_f64(s, 0));
    }
}

// ReduceL2 of `rows` contiguous rows of `len` values into dst[0, rows): 4 rows at a time, folded as vaddvq_f32
// ((l0 + l1) + (l2 + l3)), then the squares of the last values in order, then the square root in f64, each row rounded
// once to f16.
REDUCE_F16_NOINLINE void reduceRowsSquareSum(const ov::float16* src, size_t len, size_t rows, ov::float16* dst) {
    constexpr auto Q = Accumulation::SquareSum;
    const size_t body = len & ~size_t{3};
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const ov::float16* p = src + (r * len);
        const float32x4_t s0 = squareSumLanes(p, len);
        const float32x4_t s1 = squareSumLanes(p + len, len);
        const float32x4_t s2 = squareSumLanes(p + (2 * len), len);
        const float32x4_t s3 = squareSumLanes(p + (3 * len), len);
        float32x4_t res = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
        for (size_t k = body; k < len; ++k) {
            float32x4_t x = vdupq_n_f32(f16ToF32(bit_cast<uint16_t>(p[k])));
            x = vsetq_lane_f32(f16ToF32(bit_cast<uint16_t>(p[len + k])), x, 1);
            x = vsetq_lane_f32(f16ToF32(bit_cast<uint16_t>(p[(2 * len) + k])), x, 2);
            x = vsetq_lane_f32(f16ToF32(bit_cast<uint16_t>(p[(3 * len) + k])), x, 3);
            res = step<Q>(res, x);
        }
        vst1_u16(reinterpret_cast<uint16_t*>(dst + r),
                 toF16(vsqrtq_f64(vcvt_f64_f32(vget_low_f32(res))), vsqrtq_f64(vcvt_high_f64_f32(res))));
    }
    for (; r < rows; ++r) {
        const ov::float16* p = src + (r * len);
        float res = vaddvq_f32(squareSumLanes(p, len));
        for (size_t k = body; k < len; ++k) {
            res = step<Q>(res, f16ToF32(bit_cast<uint16_t>(p[k])));
        }
        dst[r] = finalizeL2(res);
    }
}

// Entry points (one call per tile of rows or per chunk of a run), selected once per reduceF16 call. fhm reads FPCR
// (once per call, on the thread that runs the kernels) and runs the base FCVTL kernels when this thread flushes f16
// subnormals (keepsF16Subnormals).

// `rows` contiguous rows of `len` values into dst[0, rows).
template <Accumulation A>
void reduceRows(const ov::float16* src, size_t len, size_t rows, ov::float16* dst, bool mean) {
#if REDUCE_F16_FHM
    if (!keepsF16Subnormals()) {
        base::reduceRows<A>(src, len, rows, dst, mean);
        return;
    }
#endif
    if constexpr (A == Accumulation::Sum) {
        if (!mean) {
            reduceRowsSum<A, Finish::None>(src, len, rows, dst);
        } else if (meanFinish(len) == Finish::Scale) {
            reduceRowsSum<A, Finish::Scale>(src, len, rows, dst);
        } else {
            reduceRowsSum<A, Finish::Divide>(src, len, rows, dst);
        }
    } else if constexpr (A == Accumulation::AbsSum) {
        reduceRowsSum<A, Finish::None>(src, len, rows, dst);
    } else {
        reduceRowsSquareSum(src, len, rows, dst);
    }
}

// one run of `len` contiguous values (a chunk of a split run), before the final operation and the rounding
template <Accumulation A>
Partial<A> reduceRun(const ov::float16* p, size_t len) {
#if REDUCE_F16_FHM
    if (!keepsF16Subnormals()) {
        return base::reduceRun<A>(p, len);
    }
#endif
    const size_t body = len & ~size_t{3};
    if constexpr (A == Accumulation::SquareSum) {
        float res = vaddvq_f32(squareSumLanes(p, len));
        for (size_t k = body; k < len; ++k) {
            res = step<A>(res, f16ToF32(bit_cast<uint16_t>(p[k])));
        }
        return res;
    } else {
        double res = vaddvq_f64(sumRunPair<A>(p, len));
        for (size_t k = body; k < len; ++k) {
            res += termF64<A>(p[k]);
        }
        return res;
    }
}

// ReduceProd, every layout. The values are multiplied into scaled products (prodRenormalize, reduce_f16.cpp) along
// chains, in order:
// - a contiguous run (inner == 1) of len values: lane j of accumulator k (k < 8) multiplies the values at offsets
//   32b + 4k + j of its blocks of 32 values (b < len / 32); then accumulator 0 multiplies the chunks of 4 values after
//   the last block (lane j: value j of each chunk; fhm pairs the chunks among themselves); then the accumulators are
//   merged (acc[k] * acc[k + 4], (acc[0] * acc[1]) * (acc[2] * acc[3])), the 4 lanes ((l0 * l1) * (l2 * l3)), and the
//   last len % 4 values are multiplied into the product in order (fhm pairs the first two);
// - a channel of [outer, reduced, inner] (inner > 1): its values, row after row.
// base (REDUCE_F16_FHM 0) multiplies the values of a chain one at a time: one f32 rounding per value. fhm ("pair
// chains") multiplies the exact products of the values 2i and 2i + 1 of each chain (a last odd value alone): one f32
// rounding per two values. f16 x f16 is exact in f32 (11-bit significands: 22 bits, [2^-48, 2^32)); FMLAL(-0, a, b)
// gives it (-0 keeps the sign of a zero product: +0 + -0 is +0). The same chains and merges as base with half as many
// roundings along the chains: more accurate on average (the rounding error bound of a chain of n values halves), but
// not always the same bits as base.
constexpr bool kPairChains = REDUCE_F16_FHM != 0;

REDUCE_F16_ALWAYS_INLINE float32x4_t prodLow(float16x8_t v) {
    return vcvt_f32_f16(vget_low_f16(v));
}

REDUCE_F16_ALWAYS_INLINE float32x4_t prodHigh(float16x8_t v) {
    return vcvt_high_f32_f16(v);
}

// a[j] * b[j] for the 4 low values: exact. The pairs are loaded 4 values at a time (pair4, lowHalf): with FMLAL and
// FMLAL2 on the halves of 8-value loads, GCC 13 copies each loaded vector once more (a vector op per 8 values in the
// vector pipes, which bound these kernels on Neoverse V2).
REDUCE_F16_ALWAYS_INLINE float32x4_t pairLow(float16x8_t a, float16x8_t b) {
#if REDUCE_F16_FHM
    return vfmlalq_low_f16(vdupq_n_f32(-0.0F), a, b);
#else
    return vmulq_f32(prodLow(a), prodLow(b));
#endif
}

// 4 values in the low half (pairLow does not read the high half; a 64-bit load clears it).
REDUCE_F16_ALWAYS_INLINE float16x8_t lowHalf(uint16x4_t x) {
    return vreinterpretq_f16_u16(vcombine_u16(x, vdup_n_u16(0)));
}

// a[j] * b[j] for the 4 high values: exact (8-value loads: the lane chains of one pass of 8 accumulators, where the
// copies cost less than the extra loads, measured).
REDUCE_F16_ALWAYS_INLINE float32x4_t pairHigh(float16x8_t a, float16x8_t b) {
#if REDUCE_F16_FHM
    return vfmlalq_high_f16(vdupq_n_f32(-0.0F), a, b);
#else
    return vmulq_f32(prodHigh(a), prodHigh(b));
#endif
}

// a[j] * b[j], j < 4: exact.
REDUCE_F16_ALWAYS_INLINE float32x4_t pair4(const ov::float16* a, const ov::float16* b) {
    return pairLow(lowHalf(vld1_u16(reinterpret_cast<const uint16_t*>(a))),
                   lowHalf(vld1_u16(reinterpret_cast<const uint16_t*>(b))));
}

template <int NA>
REDUCE_F16_ALWAYS_INLINE void prodRenormalizeAll(float32x4_t (&m)[NA], int32x4_t (&ne)[NA]) {
    REDUCE_F16_UNROLL(8)
    for (int k = 0; k < NA; ++k) {
        prodRenormalize(m[k], ne[k]);
    }
}

// The values of one block of 32 at q into the lane chains of NA accumulators (NA = 4: half a block).
template <int NA>
REDUCE_F16_ALWAYS_INLINE void prodMultiplyBlock(float32x4_t (&m)[NA], const ov::float16* q) {
    REDUCE_F16_UNROLL(4)
    for (int k = 0; k < NA / 2; ++k) {
        const float16x8_t v = load8(q + (8 * k));
        m[2 * k] = vmulq_f32(m[2 * k], prodLow(v));
        m[(2 * k) + 1] = vmulq_f32(m[(2 * k) + 1], prodHigh(v));
    }
}

// The exact products of the values of the blocks at q and q + 32 (two consecutive values of each lane chain) into the
// lane chains (First: they start them).
template <int NA, bool First>
REDUCE_F16_ALWAYS_INLINE void prodMultiplyPair(float32x4_t (&m)[NA], const ov::float16* q) {
    REDUCE_F16_UNROLL(4)
    for (int k = 0; k < NA / 2; ++k) {
        float32x4_t low;
        float32x4_t high;
        if constexpr (NA == 8) {
            const float16x8_t v = load8(q + (8 * k));
            const float16x8_t w = load8(q + 32 + (8 * k));
            low = pairLow(v, w);
            high = pairHigh(v, w);
        } else {
            low = pair4(q + (8 * k), q + 32 + (8 * k));
            high = pair4(q + (8 * k) + 4, q + 36 + (8 * k));
        }
        if constexpr (First) {
            m[2 * k] = low;
            m[(2 * k) + 1] = high;
        } else {
            m[2 * k] = vmulq_f32(m[2 * k], low);
            m[(2 * k) + 1] = vmulq_f32(m[(2 * k) + 1], high);
        }
    }
}

// m (j raw factors since its last renormalization) times the t4 chunks of 4 values at t, one chain (lane j: value j
// of each chunk); m ends renormalized.
REDUCE_F16_ALWAYS_INLINE void prodChunks(float32x4_t& m, int32x4_t& ne, int j, const ov::float16* t, size_t t4) {
    size_t i = 0;
    if constexpr (kPairChains) {
        for (; i + 2 <= t4; i += 2) {
            if (j > kProdMaxRaw - 2) {
                prodRenormalize(m, ne);
                j = 0;
            }
            m = vmulq_f32(m, pair4(t + (4 * i), t + (4 * i) + 4));
            j += 2;
        }
    }
    for (; i < t4; ++i) {
        if (j == kProdMaxRaw) {
            prodRenormalize(m, ne);
            j = 0;
        }
        m = vmulq_f32(m, load4(t + (4 * i)));
        ++j;
    }
    prodRenormalize(m, ne);
}

// A run of fewer than 32 values: accumulator 0 multiplies the len / 4 chunks of 4 values (the other accumulators stay
// 1: their merges are exact, skipped). j: the raw factors left in the lanes (the same for every run of this length).
REDUCE_F16_ALWAYS_INLINE ProdLanes prodShortLanes(const ov::float16* p, size_t len, int& j) {
    const size_t t4 = len / 4;
    float32x4_t m = vdupq_n_f32(1.0F);
    int32x4_t ne = vdupq_n_s32(0);
    j = 0;
    size_t i = 0;
    if constexpr (kPairChains) {
        if (t4 >= 2) {
            m = pair4(p, p + 4);  // 1 * x0 * x1: exact
            j = 2;
            i = 2;
        }
        for (; i + 2 <= t4; i += 2) {
            if (j > kProdMaxRaw - 2) {
                prodRenormalize(m, ne);
                j = 0;
            }
            m = vmulq_f32(m, pair4(p + (4 * i), p + (4 * i) + 4));
            j += 2;
        }
    }
    if (i == 0 && t4 > 0) {
        m = load4(p);  // 1 * x0: exact
        j = 1;
        i = 1;
    }
    for (; i < t4; ++i) {
        if (j == kProdMaxRaw) {
            prodRenormalize(m, ne);
            j = 0;
        }
        m = vmulq_f32(m, load4(p + (4 * i)));
        ++j;
    }
    return {.m = m, .ne = ne};
}

// A run of 32 to 63 values (one block: acc[k] holds its values 4k .. 4k + 3, raw): acc[0] multiplies the t4 chunks
// after the block (renormalized), then P_k = acc[k] * acc[k + 4] (2 raw factors, P_0 1 with chunks), A = P0 * P1, B =
// P2 * P3 (4, A 3 with chunks), renormalized, R = A * B. Raw x raw products are exact: base and fhm differ only in the
// chunks (prodChunks).
REDUCE_F16_ALWAYS_INLINE ProdLanes prodRunLanes1(const ov::float16* p, size_t t4) {
    int32x4_t e0 = vdupq_n_s32(-2 * kF32ExpBias);  // the bias of the 2 renormalizations below
    float32x4_t p0;
    if (t4 == 0) {
        p0 = pair4(p, p + 16);
    } else {
        float32x4_t m0 = load4(p);
        prodChunks(m0, e0, 1, p + 32, t4);
        p0 = vmulq_f32(m0, load4(p + 16));
    }
    float32x4_t a = vmulq_f32(p0, pair4(p + 4, p + 20));
    float32x4_t b = vmulq_f32(pair4(p + 8, p + 24), pair4(p + 12, p + 28));
    const int32x4_t ea = prodRenormalizeBiased(a);
    const int32x4_t eb = prodRenormalizeBiased(b);
    return {.m = vmulq_f32(a, b), .ne = vaddq_s32(vaddq_s32(ea, eb), e0)};
}

// A run of 64 to 95 values (two blocks), straight-line (the generic code is twice as many instructions on Neoverse
// V2): acc[k] = the values 4k .. 4k + 3 of both blocks, one exact product per lane (the same bits as two values in a
// row: x0 * x1 is exact), acc[0] times the t4 chunks after the blocks (renormalized), P_k = acc[k] * acc[k + 4] (up to
// 4 raw factors), renormalized, A = P0 * P1, B = P2 * P3, R = A * B.
REDUCE_F16_ALWAYS_INLINE ProdLanes prodRunLanes2(const ov::float16* p, size_t t4) {
    float32x4_t m[8];
    REDUCE_F16_UNROLL(8)
    for (int k = 0; k < 8; ++k) {
        m[k] = pair4(p + (4 * k), p + 32 + (4 * k));
    }
    int32x4_t e0 = vdupq_n_s32(-4 * kF32ExpBias);  // the bias of the 4 renormalizations below
    if (t4 > 0) {
        prodChunks(m[0], e0, 2, p + 64, t4);
    }
    float32x4_t pm[4];
    int32x4_t pe[4];
    REDUCE_F16_UNROLL(4)
    for (int k = 0; k < 4; ++k) {
        pm[k] = vmulq_f32(m[k], m[k + 4]);
        pe[k] = prodRenormalizeBiased(pm[k]);
    }
    return {.m = vmulq_f32(vmulq_f32(pm[0], pm[1]), vmulq_f32(pm[2], pm[3])),
            .ne = vaddq_s32(vaddq_s32(vaddq_s32(pe[0], pe[1]), vaddq_s32(pe[2], pe[3])), e0)};
}

// The lane chains of NA accumulators over nb >= 2 blocks of 32 values from p (with NA = 4, the first 16 values of each
// block, or the last 16 from p + 16). Returns the raw factors left (at most kProdMaxRaw); the exponents start at 0.
template <int NA>
REDUCE_F16_ALWAYS_INLINE int prodChains(const ov::float16* p, size_t nb, float32x4_t (&m)[NA], int32x4_t (&ne)[NA]) {
    REDUCE_F16_UNROLL(8)
    for (int k = 0; k < NA; ++k) {
        ne[k] = vdupq_n_s32(0);
    }
    size_t b = 0;
    int j = 0;
    if constexpr (kPairChains) {
        // blocks 2i and 2i + 1: 2 pairs (4 raw factors) between two renormalizations
        prodMultiplyPair<NA, true>(m, p);  // 1 * x0 * x1: exact
        b = 2;
        j = 2;
        for (; b + 2 <= nb; b += 2) {
            if (j > kProdMaxRaw - 2) {
                prodRenormalizeAll(m, ne);
                j = 0;
            }
            prodMultiplyPair<NA, false>(m, p + (32 * b));
            j += 2;
        }
        if (b < nb) {
            prodMultiplyBlock(m, p + (32 * b));  // j <= 4
            ++j;
        }
        return j;
    } else {
        static_assert(kProdMaxRaw == 5);
        REDUCE_F16_UNROLL(4)
        for (int k = 0; k < NA / 2; ++k) {
            const float16x8_t v = load8(p + (8 * k));
            m[2 * k] = prodLow(v);  // 1 * x0: exact
            m[(2 * k) + 1] = prodHigh(v);
        }
        b = 1;
        j = 1;
        const size_t firstEnd = std::min(nb, b + static_cast<size_t>(kProdMaxRaw - j));
        for (; b < firstEnd; ++b) {
            prodMultiplyBlock(m, p + (32 * b));
            ++j;
        }
        if (b < nb) {
            prodRenormalizeAll(m, ne);
            j = 0;
            for (; b + 5 <= nb; b += 5) {
                const ov::float16* q = p + (32 * b);
                prodMultiplyBlock(m, q);
                prodMultiplyBlock(m, q + 32);
                prodMultiplyBlock(m, q + 64);
                prodMultiplyBlock(m, q + 96);
                prodMultiplyBlock(m, q + 128);
                prodRenormalizeAll(m, ne);
            }
            for (; b < nb; ++b) {
                prodMultiplyBlock(m, p + (32 * b));
                ++j;
            }
        }
        return j;
    }
}

// Runs of fewer blocks of 32 values than this reduce their 8 lane chains in two passes of 4 accumulators over the same
// blocks (the second pass reads them from the L1 cache), longer ones in one pass of 8: GCC 13 spills in a pass of 8.
// Crossovers measured on Neoverse V2 (fhm: one pass from 1024 values; base: from 8192).
constexpr size_t kProdOnePassBlocks = kPairChains ? 32 : 256;

// The 4 lanes of a contiguous run of len >= 32 values before the horizontal product, with no raw factor left: the lane
// chains, the chunks after the blocks into acc[0] (which ends renormalized), then the merges, renormalized as planned
// by the raw factors left (j) in acc[1..7]: P (acc[k] * acc[k + 4]) has up to 2j, A and B 4j, R 8j, never above 5.
REDUCE_F16_ALWAYS_INLINE ProdLanes prodRunLanes(const ov::float16* p, size_t len) {
    const size_t nb = len / 32;
    const size_t t4 = (len % 32) / 4;
    if (nb == 1) {
        return prodRunLanes1(p, t4);
    }
    if (nb == 2) {
        return prodRunLanes2(p, t4);
    }
    float32x4_t m[8];
    int32x4_t ne[8];
    int j = 0;
    if (nb < kProdOnePassBlocks) {
        float32x4_t m0[4];
        float32x4_t m1[4];
        int32x4_t e0[4];
        int32x4_t e1[4];
        prodChains<4>(p, nb, m0, e0);
        j = prodChains<4>(p + 16, nb, m1, e1);
        REDUCE_F16_UNROLL(4)
        for (int k = 0; k < 4; ++k) {
            m[k] = m0[k];
            ne[k] = e0[k];
            m[k + 4] = m1[k];
            ne[k + 4] = e1[k];
        }
    } else {
        j = prodChains<8>(p, nb, m, ne);
    }
    if (t4 > 0) {
        prodChunks(m[0], ne[0], j, p + (nb * 32), t4);
    }
    if (j >= 3) {
        if (t4 == 0) {
            prodRenormalize(m[0], ne[0]);
        }
        REDUCE_F16_UNROLL(8)
        for (int k = 1; k < 8; ++k) {
            prodRenormalize(m[k], ne[k]);
        }
        j = 0;
    }
    float32x4_t pm[4];
    int32x4_t pe[4];
    REDUCE_F16_UNROLL(4)
    for (int k = 0; k < 4; ++k) {
        pm[k] = vmulq_f32(m[k], m[k + 4]);
        pe[k] = vaddq_s32(ne[k], ne[k + 4]);
    }
    if (j == 2) {
        prodRenormalizeAll(pm, pe);
        j = 0;
    }
    float32x4_t am = vmulq_f32(pm[0], pm[1]);
    float32x4_t bm = vmulq_f32(pm[2], pm[3]);
    int32x4_t ae = vaddq_s32(pe[0], pe[1]);
    int32x4_t be = vaddq_s32(pe[2], pe[3]);
    if (j == 1) {
        prodRenormalize(am, ae);
        prodRenormalize(bm, be);
    }
    return {.m = vmulq_f32(am, bm), .ne = vaddq_s32(ae, be)};
}

// The horizontal products of the lanes of 4 runs of len values ((l0 * l1) * (l2 * l3): UZP1/UZP2 + FMUL, ADDP for the
// exponents), then their last len % 4 values (a chain, gathered from the 4 runs). The lanes hold j raw factors each.
// With Always the result is renormalized, otherwise only when prodToF16 needs it (a product of renormalized lanes is
// below 2^32 in magnitude).
template <bool Always>
REDUCE_F16_ALWAYS_INLINE ProdLanes
prodHorizontal(float32x4_t (&m)[4], int32x4_t (&ne)[4], int j, const ov::float16* const (&runs)[4], size_t len) {
    if (2 * j > kProdMaxRaw) {
        prodRenormalizeAll(m, ne);
        j = 0;
    }
    float32x4_t u = vmulq_f32(vuzp1q_f32(m[0], m[1]), vuzp2q_f32(m[0], m[1]));
    float32x4_t v = vmulq_f32(vuzp1q_f32(m[2], m[3]), vuzp2q_f32(m[2], m[3]));
    int32x4_t eu = vpaddq_s32(ne[0], ne[1]);
    int32x4_t ev = vpaddq_s32(ne[2], ne[3]);
    j *= 2;
    if (2 * j > kProdMaxRaw) {
        prodRenormalize(u, eu);
        prodRenormalize(v, ev);
        j = 0;
    }
    float32x4_t w = vmulq_f32(vuzp1q_f32(u, v), vuzp2q_f32(u, v));
    int32x4_t ew = vpaddq_s32(eu, ev);
    j *= 2;
    auto gather = [&](size_t r) REDUCE_F16_LAMBDA_INLINE {
        uint16x4_t x = vdup_n_u16(0);
        x = vld1_lane_u16(reinterpret_cast<const uint16_t*>(runs[0] + r), x, 0);
        x = vld1_lane_u16(reinterpret_cast<const uint16_t*>(runs[1] + r), x, 1);
        x = vld1_lane_u16(reinterpret_cast<const uint16_t*>(runs[2] + r), x, 2);
        x = vld1_lane_u16(reinterpret_cast<const uint16_t*>(runs[3] + r), x, 3);
        return x;
    };
    const size_t ts = len % 4;
    size_t r = len - ts;
    if constexpr (kPairChains) {
        if (ts >= 2) {
            if (j > kProdMaxRaw - 2) {
                prodRenormalize(w, ew);
                j = 0;
            }
            w = vmulq_f32(w, pairLow(lowHalf(gather(r)), lowHalf(gather(r + 1))));
            j += 2;
            r += 2;
        }
    }
    for (; r < len; ++r) {
        if (j == kProdMaxRaw) {
            prodRenormalize(w, ew);
            j = 0;
        }
        w = vmulq_f32(w, vcvt_f32_f16(vreinterpret_f16_u16(gather(r))));
        ++j;
    }
    if (Always || j != 0 || ts != 0) {
        prodRenormalize(w, ew);
    }
    return {.m = w, .ne = ew};
}

// Runs of at most this many values are reduced 8 at a time by prodShortRows.
constexpr size_t kProdShortRowsMax = 8;

// Value i of 8 runs of L values from p (lane r: run r), as 8 f16 bits per vector: LD2, LD3 or LD4 de-interleave the
// runs of 2 to 4 values, two LD3 (LD4) and UZP1 / UZP2 the runs of 6 (8) values. Runs of 5 and 7 values: an 8x8
// transposition of 8-value loads, which read up to 3 values after the 8 runs.
template <size_t L>
REDUCE_F16_ALWAYS_INLINE void loadShortRows(const ov::float16* p, uint16x8_t (&x)[L]) {
    const auto* q = reinterpret_cast<const uint16_t*>(p);
    if constexpr (L == 1) {
        x[0] = vld1q_u16(q);
    } else if constexpr (L == 2) {
        const uint16x8x2_t v = vld2q_u16(q);
        x[0] = v.val[0];
        x[1] = v.val[1];
    } else if constexpr (L == 3) {
        const uint16x8x3_t v = vld3q_u16(q);
        x[0] = v.val[0];
        x[1] = v.val[1];
        x[2] = v.val[2];
    } else if constexpr (L == 4) {
        const uint16x8x4_t v = vld4q_u16(q);
        x[0] = v.val[0];
        x[1] = v.val[1];
        x[2] = v.val[2];
        x[3] = v.val[3];
    } else if constexpr (L == 6) {
        // lanes 2r and 2r + 1 of value k of an LD3 of 4 runs: values k and k + 3 of run r
        const uint16x8x3_t a = vld3q_u16(q);
        const uint16x8x3_t b = vld3q_u16(q + 24);
        REDUCE_F16_UNROLL(3)
        for (int k = 0; k < 3; ++k) {
            x[k] = vuzp1q_u16(a.val[k], b.val[k]);
            x[k + 3] = vuzp2q_u16(a.val[k], b.val[k]);
        }
    } else if constexpr (L == 8) {
        const uint16x8x4_t a = vld4q_u16(q);
        const uint16x8x4_t b = vld4q_u16(q + 32);
        REDUCE_F16_UNROLL(4)
        for (int k = 0; k < 4; ++k) {
            x[k] = vuzp1q_u16(a.val[k], b.val[k]);
            x[k + 4] = vuzp2q_u16(a.val[k], b.val[k]);
        }
    } else {
        static_assert(L == 5 || L == 7);
        uint16x8_t r[8];
        REDUCE_F16_UNROLL(8)
        for (size_t k = 0; k < 8; ++k) {
            r[k] = vld1q_u16(q + (k * L));
        }
        uint32x4_t a[8];
        REDUCE_F16_UNROLL(4)
        for (size_t k = 0; k < 8; k += 2) {
            a[k] = vreinterpretq_u32_u16(vtrn1q_u16(r[k], r[k + 1]));
            a[k + 1] = vreinterpretq_u32_u16(vtrn2q_u16(r[k], r[k + 1]));
        }
        uint64x2_t b[8];
        REDUCE_F16_UNROLL(2)
        for (size_t k = 0; k < 8; k += 4) {
            b[k] = vreinterpretq_u64_u32(vtrn1q_u32(a[k], a[k + 2]));
            b[k + 1] = vreinterpretq_u64_u32(vtrn1q_u32(a[k + 1], a[k + 3]));
            b[k + 2] = vreinterpretq_u64_u32(vtrn2q_u32(a[k], a[k + 2]));
            b[k + 3] = vreinterpretq_u64_u32(vtrn2q_u32(a[k + 1], a[k + 3]));
        }
        REDUCE_F16_UNROLL(4)
        for (size_t k = 0; k < 4; ++k) {
            x[k] = vreinterpretq_u16_u64(vtrn1q_u64(b[k], b[k + 4]));
        }
        REDUCE_F16_UNROLL(3)
        for (size_t k = 4; k < L; ++k) {
            x[k] = vreinterpretq_u16_u64(vtrn2q_u64(b[k - 4], b[k]));
        }
    }
}

// The products of the 4 low (High: high) lanes of 8 runs of L values, value i of the runs in x[i], with the
// association and the operations of prodShortLanes and prodHorizontal for runs of L values. Their renormalizations
// only scale by powers of two (exact): a node of k <= 5 factors lies in [2^-24k, 2^16k], an f32 normal, so every such
// node is the same f32 value with or without them, and so is a root of 6 to 8 values when it is an f32 normal
// (prodToF16 rounds the scaled product once: FCVTN of the same f32 value). A root out of the f32 normal range is out of
// the f16 range too: the same signed 0 or inf either way. The node of 6 values of 7, below the f32 normal range, times
// the last value (< 2^16) is below 2^-110: a signed 0 in f16 either way, as long as that node is not flushed to 0
// (0 * inf: NaN instead of inf), see prodShortRowsAny.
// - L <= 3: x0 (* x1, the pair of fhm: FMLAL) (* x2);
// - 4 <= L <= 7: ((x0 * x1) * (x2 * x3)), then x4 .. x(L - 1) one at a time (fhm: the pair x4 * x5);
// - L = 8: ((x0 * x4) * (x1 * x5)) * ((x2 * x6) * (x3 * x7)), the 4 lane chains of 2 values (fhm: pairs).
template <size_t L, bool High>
REDUCE_F16_ALWAYS_INLINE float32x4_t shortRowsProduct(const uint16x8_t (&x)[L]) {
    auto value = [&](size_t i) REDUCE_F16_LAMBDA_INLINE {
        const float16x8_t v = vreinterpretq_f16_u16(x[i]);
        return High ? prodHigh(v) : prodLow(v);
    };
    auto pair = [&](size_t i, size_t k) REDUCE_F16_LAMBDA_INLINE {
        const float16x8_t a = vreinterpretq_f16_u16(x[i]);
        const float16x8_t b = vreinterpretq_f16_u16(x[k]);
        return High ? pairHigh(a, b) : pairLow(a, b);
    };
    if constexpr (L == 1) {
        float32x4_t w = value(0);
        REDUCE_F16_OPAQUE(w);  // FCVTL then FCVTN: a signaling NaN quieted, as by the FMUL of prodHorizontal
        return w;
    } else if constexpr (L <= 3) {
        float32x4_t w = pair(0, 1);
        if constexpr (L == 3) {
            w = vmulq_f32(w, value(2));
        }
        return w;
    } else if constexpr (L == 8) {
        return vmulq_f32(vmulq_f32(pair(0, 4), pair(1, 5)), vmulq_f32(pair(2, 6), pair(3, 7)));
    } else {
        float32x4_t w = vmulq_f32(vmulq_f32(value(0), value(1)), vmulq_f32(value(2), value(3)));
        size_t i = 4;
        if constexpr (kPairChains && L >= 6) {
            w = vmulq_f32(w, pair(4, 5));
            i = 6;
        }
        for (; i < L; ++i) {
            w = vmulq_f32(w, value(i));
        }
        return w;
    }
}

// ReduceProd of runs of L values, 8 runs at a time (lane r: run r), the same bits as prodShortLanes and prodHorizontal
// (shortRowsProduct): the 8 f32 products rounded to f16 (FCVTN, FCVTN2), one 16-byte store. Returns the runs reduced
// (a multiple of 8; L = 5 and 7 keep one run after the last 8, read by their 8-value loads).
template <size_t L>
REDUCE_F16_ALWAYS_INLINE size_t prodShortRows(const ov::float16* src, size_t rows, ov::float16* dst) {
    constexpr size_t extra = (L == 5 || L == 7) ? 1 : 0;
    size_t r = 0;
    for (; r + 8 + extra <= rows; r += 8) {
        uint16x8_t x[L];
        loadShortRows<L>(src + (r * L), x);
        const float16x8_t res =
            vcvt_high_f16_f32(vcvt_f16_f32(shortRowsProduct<L, false>(x)), shortRowsProduct<L, true>(x));
        vst1q_u16(reinterpret_cast<uint16_t*>(dst + r), vreinterpretq_u16_f16(res));
    }
    return r;
}

// The runs of at most kProdShortRowsMax values reduced by prodShortRows (0 for longer runs). Runs of 7 values only
// while this thread keeps the f32 subnormals (FPCR.FZ and FIZ clear): the node of 6 values, otherwise flushed to 0.
REDUCE_F16_ALWAYS_INLINE size_t prodShortRowsAny(const ov::float16* src, size_t len, size_t rows, ov::float16* dst) {
    switch (len) {
    case 1:
        return prodShortRows<1>(src, rows, dst);
    case 2:
        return prodShortRows<2>(src, rows, dst);
    case 3:
        return prodShortRows<3>(src, rows, dst);
    case 4:
        return prodShortRows<4>(src, rows, dst);
    case 5:
        return prodShortRows<5>(src, rows, dst);
    case 6:
        return prodShortRows<6>(src, rows, dst);
    case 7:
        return keepsF32Subnormals() ? prodShortRows<7>(src, rows, dst) : 0;
    case 8:
        return prodShortRows<8>(src, rows, dst);
    default:
        return 0;
    }
}

// ReduceProd of `rows` contiguous runs of `len` values into dst[0, rows), on the calling thread. Runs of at most
// kProdShortRowsMax values 8 at a time (prodShortRows), then the others by chunks of 64 runs: the lanes of each run
// into a small buffer (independent iterations, short dependency chains), then the horizontal products, the last values
// and the conversions of 4 runs at a time (one 8-byte store; a last partial group is padded with the last run). An
// entry point (fhm: the base kernel when this thread flushes f16 subnormals).
REDUCE_F16_NOINLINE void prodRows(const ov::float16* src, size_t len, size_t rows, ov::float16* dst) {
#if REDUCE_F16_FHM
    if (!keepsF16Subnormals()) {
        base::prodRows(src, len, rows, dst);
        return;
    }
#endif
    if (len <= kProdShortRowsMax) {
        const size_t done = prodShortRowsAny(src, len, rows, dst);
        src += done * len;
        dst += done;
        rows -= done;
    }
    constexpr size_t kChunk = 64;
    alignas(16) float bufferM[(kChunk + 3) * 4];
    alignas(16) int32_t bufferE[(kChunk + 3) * 4];
    int j = 0;
    for (size_t o0 = 0; o0 < rows; o0 += kChunk) {
        const size_t n = std::min(kChunk, rows - o0);
        const ov::float16* chunk = src + (o0 * len);
        if (len < 32) {
            for (size_t i = 0; i < n; ++i) {
                const ProdLanes l = prodShortLanes(chunk + (i * len), len, j);
                vst1q_f32(bufferM + (4 * i), l.m);
                vst1q_s32(bufferE + (4 * i), l.ne);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                const ProdLanes l = prodRunLanes(chunk + (i * len), len);
                vst1q_f32(bufferM + (4 * i), l.m);
                vst1q_s32(bufferE + (4 * i), l.ne);
            }
        }
        for (size_t i = n; i % 4 != 0; ++i) {
            vst1q_f32(bufferM + (4 * i), vld1q_f32(bufferM + (4 * (n - 1))));
            vst1q_s32(bufferE + (4 * i), vld1q_s32(bufferE + (4 * (n - 1))));
        }
        for (size_t g = 0; g < n; g += 4) {
            float32x4_t m[4];
            int32x4_t ne[4];
            const ov::float16* runs[4];
            REDUCE_F16_UNROLL(4)
            for (size_t k = 0; k < 4; ++k) {
                m[k] = vld1q_f32(bufferM + (4 * (g + k)));
                ne[k] = vld1q_s32(bufferE + (4 * (g + k)));
                runs[k] = chunk + (std::min(g + k, n - 1) * len);
            }
            const ProdLanes w = prodHorizontal<false>(m, ne, j, runs, len);
            const uint16x4_t res = vreinterpret_u16_f16(prodToF16(w.m, w.ne));
            if (g + 4 <= n) {
                vst1_u16(reinterpret_cast<uint16_t*>(dst + o0 + g), res);
            } else {
                alignas(8) uint16_t tmp[4];
                vst1_u16(tmp, res);
                std::memcpy(dst + o0 + g, tmp, (n - g) * sizeof(uint16_t));
            }
        }
    }
}

// The scaled product (mo[0], eo[0]) of a contiguous run of len values at p from its 4 lanes l (j raw factors each):
// their horizontal product, then the last len % 4 values.
REDUCE_F16_ALWAYS_INLINE void prodRunStore(const ProdLanes& l,
                                           int j,
                                           const ov::float16* p,
                                           size_t len,
                                           float* mo,
                                           int32_t* eo) {
    const ov::float16* const runs[4] = {p, p, p, p};
    float32x4_t m[4] = {l.m, l.m, l.m, l.m};
    int32x4_t ne[4] = {l.ne, l.ne, l.ne, l.ne};
    const ProdLanes w = prodHorizontal<true>(m, ne, j, runs, len);
    mo[0] = vgetq_lane_f32(w.m, 0);
    eo[0] = vgetq_lane_s32(vnegq_s32(w.ne), 0);
}

// One contiguous run into its scaled product (mo[0], eo[0]).
void prodRunScaled(const ov::float16* p, size_t len, float* mo, int32_t* eo) {
    int j = 0;
    const ProdLanes l = len < 32 ? prodShortLanes(p, len, j) : prodRunLanes(p, len);
    prodRunStore(l, j, p, len, mo, eo);
}

// The results of the channel kernels: f16, or the scaled products (m, e = -ne) of a chunk or a slice of rows
// (ScaledResume: the chains continue from them).
enum class ProdOut : uint8_t { F16, Scaled, ScaledResume };

// The chains of the channels over `rows` rows from p: one row at a time (multiplyRow), or for fhm the exact products of
// two rows (multiplyPair(row): row and row + stride); renormalized every kProdMaxRaw raw factors (fhm: every 2 pairs).
// The rows are addressed from p (p + r * stride, r < rows): no pointer beyond the last row is formed.
template <typename Row, typename Pair, typename Renormalize>
REDUCE_F16_ALWAYS_INLINE void prodChannelChains(const ov::float16* p,
                                                size_t rows,
                                                size_t stride,
                                                const Row& multiplyRow,
                                                const Pair& multiplyPair,
                                                const Renormalize& renormalizeAll) {
    // rows between two renormalizations
    constexpr size_t kGroup = kPairChains ? 4 : kProdMaxRaw;
    auto group = [&](const ov::float16* q) REDUCE_F16_LAMBDA_INLINE {
        if constexpr (kPairChains) {
            multiplyPair(q);
            multiplyPair(q + (2 * stride));
        } else {
            multiplyRow(q);
            multiplyRow(q + stride);
            multiplyRow(q + (2 * stride));
            multiplyRow(q + (3 * stride));
            multiplyRow(q + (4 * stride));
        }
    };
    size_t r = 0;
    if (rows >= kGroup) {
        group(p);
        for (r = kGroup; r + kGroup <= rows; r += kGroup) {
            renormalizeAll();
            group(p + (r * stride));
        }
        if (r < rows) {
            renormalizeAll();
        }
    }
    if constexpr (kPairChains) {
        if (r + 2 <= rows) {
            multiplyPair(p + (r * stride));
            r += 2;
        }
    }
    for (; r < rows; ++r) {
        multiplyRow(p + (r * stride));
    }
}

// 4 * N adjacent channels over `rows` rows of `stride` values.
template <size_t N, ProdOut Out>
REDUCE_F16_ALWAYS_INLINE void prodColumns(const ov::float16* p,
                                          size_t rows,
                                          size_t stride,
                                          ov::float16* dst,
                                          float* mo,
                                          int32_t* eo) {
    float32x4_t m[N];
    // the exponents in a stack buffer (GCC 13 spills the accumulators with the exponents in registers, measured)
    alignas(16) int32_t eb[4 * N];
    REDUCE_F16_UNROLL(8)
    for (size_t k = 0; k < N; ++k) {
        if constexpr (Out == ProdOut::ScaledResume) {
            m[k] = vld1q_f32(mo + (4 * k));
            vst1q_s32(eb + (4 * k), vnegq_s32(vld1q_s32(eo + (4 * k))));
        } else {
            m[k] = vdupq_n_f32(1.0F);
            vst1q_s32(eb + (4 * k), vdupq_n_s32(0));
        }
    }
    auto multiplyRow = [&](const ov::float16* row) REDUCE_F16_LAMBDA_INLINE {
        if constexpr (N % 2 == 0) {
            REDUCE_F16_UNROLL(4)
            for (size_t k = 0; k < N / 2; ++k) {
                const float16x8_t v = load8(row + (8 * k));
                m[2 * k] = vmulq_f32(m[2 * k], prodLow(v));
                m[(2 * k) + 1] = vmulq_f32(m[(2 * k) + 1], prodHigh(v));
            }
        } else {
            m[0] = vmulq_f32(m[0], load4(row));
        }
    };
    auto multiplyPair = [&](const ov::float16* row) REDUCE_F16_LAMBDA_INLINE {
        if constexpr (N % 2 == 0) {
            REDUCE_F16_UNROLL(4)
            for (size_t k = 0; k < N / 2; ++k) {
                const ov::float16* next = row + stride + (8 * k);
                m[2 * k] = vmulq_f32(m[2 * k], pair4(row + (8 * k), next));
                m[(2 * k) + 1] = vmulq_f32(m[(2 * k) + 1], pair4(row + (8 * k) + 4, next + 4));
            }
        } else {
            m[0] = vmulq_f32(m[0], pair4(row, row + stride));
        }
    };
    auto renormalizeAll = [&]() REDUCE_F16_LAMBDA_INLINE {
        REDUCE_F16_UNROLL(8)
        for (size_t k = 0; k < N; ++k) {
            int32x4_t ne = vld1q_s32(eb + (4 * k));
            prodRenormalize(m[k], ne);
            vst1q_s32(eb + (4 * k), ne);
        }
    };
    prodChannelChains(p, rows, stride, multiplyRow, multiplyPair, renormalizeAll);
    REDUCE_F16_UNROLL(8)
    for (size_t k = 0; k < N; ++k) {
        int32x4_t ne = vld1q_s32(eb + (4 * k));
        prodRenormalize(m[k], ne);
        if constexpr (Out == ProdOut::F16) {
            vst1_u16(reinterpret_cast<uint16_t*>(dst + (4 * k)), vreinterpret_u16_f16(prodToF16(m[k], ne)));
        } else {
            vst1q_f32(mo + (4 * k), m[k]);
            vst1q_s32(eo + (4 * k), vnegq_s32(ne));
        }
    }
}

// Fewer than 4 adjacent channels: one vector, the lanes beyond `width` read nothing (lane loads; 1 in them) and are not
// stored.
template <ProdOut Out>
REDUCE_F16_ALWAYS_INLINE void prodColumnsScalar(const ov::float16* p,
                                                size_t rows,
                                                size_t stride,
                                                size_t width,
                                                ov::float16* dst,
                                                float* mo,
                                                int32_t* eo) {
    alignas(16) float mi[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    alignas(16) int32_t ei[4] = {0, 0, 0, 0};
    if constexpr (Out == ProdOut::ScaledResume) {
        std::copy_n(mo, width, mi);
        std::copy_n(eo, width, ei);
    }
    float32x4_t m = vld1q_f32(mi);
    int32x4_t ne = vnegq_s32(vld1q_s32(ei));
    auto load = [&](const ov::float16* row) REDUCE_F16_LAMBDA_INLINE {
        const auto* bits = reinterpret_cast<const uint16_t*>(row);
        uint16x4_t x = vdup_n_u16(kF16OneBits);
        x = vld1_lane_u16(bits, x, 0);
        if (width > 1) {
            x = vld1_lane_u16(bits + 1, x, 1);
        }
        if (width > 2) {
            x = vld1_lane_u16(bits + 2, x, 2);
        }
        return x;
    };
    auto multiplyRow = [&](const ov::float16* row) REDUCE_F16_LAMBDA_INLINE {
        m = vmulq_f32(m, vcvt_f32_f16(vreinterpret_f16_u16(load(row))));
    };
    auto multiplyPair = [&](const ov::float16* row) REDUCE_F16_LAMBDA_INLINE {
        m = vmulq_f32(m, pairLow(lowHalf(load(row)), lowHalf(load(row + stride))));
    };
    auto renormalizeAll = [&]() REDUCE_F16_LAMBDA_INLINE {
        prodRenormalize(m, ne);
    };
    prodChannelChains(p, rows, stride, multiplyRow, multiplyPair, renormalizeAll);
    prodRenormalize(m, ne);
    if constexpr (Out == ProdOut::F16) {
        alignas(8) uint16_t out[4];
        vst1_u16(out, vreinterpret_u16_f16(prodToF16(m, ne)));
        std::memcpy(dst, out, width * sizeof(uint16_t));
    } else {
        vst1q_f32(mi, m);
        vst1q_s32(ei, vnegq_s32(ne));
        std::copy_n(mi, width, mo);
        std::copy_n(ei, width, eo);
    }
}

// The channels [0, width) (width <= kBlock) of `rows` rows of `inner` (> 1) values: into dst[0, width) (F16) or the
// scaled products (m[c], e[c]).
template <ProdOut Out>
REDUCE_F16_ALWAYS_INLINE void
prodBlock(const ov::float16* src, size_t rows, size_t inner, size_t width, ov::float16* dst, float* m, int32_t* e) {
    constexpr bool f16 = Out == ProdOut::F16;
    size_t c = 0;
    if (c + 32 <= width) {
        prodColumns<8, Out>(src + c, rows, inner, f16 ? dst + c : dst, f16 ? m : m + c, f16 ? e : e + c);
        c += 32;
    }
    if (c + 16 <= width) {
        prodColumns<4, Out>(src + c, rows, inner, f16 ? dst + c : dst, f16 ? m : m + c, f16 ? e : e + c);
        c += 16;
    }
    if (c + 8 <= width) {
        prodColumns<2, Out>(src + c, rows, inner, f16 ? dst + c : dst, f16 ? m : m + c, f16 ? e : e + c);
        c += 8;
    }
    if (c + 4 <= width) {
        prodColumns<1, Out>(src + c, rows, inner, f16 ? dst + c : dst, f16 ? m : m + c, f16 ? e : e + c);
        c += 4;
    }
    if (c < width) {
        prodColumnsScalar<Out>(src + c, rows, inner, width - c, f16 ? dst + c : dst, f16 ? m : m + c, f16 ? e : e + c);
    }
}

// Entry points (one call per tile of runs or per block of channels), selected once per reduceF16 call. fhm: the base
// kernels when this thread flushes f16 subnormals (FPCR.FZ16, read once per call). A sliced reduction runs all its
// slices in one task (reduceBlockProdSliced): its kernel calls see the same FPCR.

// [rows, inner] (inner > 1), the channels [0, width) into dst[0, width).
void prodBlockF16(const ov::float16* src, size_t rows, size_t inner, size_t width, ov::float16* dst) {
#if REDUCE_F16_FHM
    if (!keepsF16Subnormals()) {
        base::prodBlockF16(src, rows, inner, width, dst);
        return;
    }
#endif
    prodBlock<ProdOut::F16>(src, rows, inner, width, dst, nullptr, nullptr);
}

// [rows, inner], the channels [0, width) (inner == 1, not with Resume: one run of `rows` values) into the scaled
// products (m[c], e[c]); with Resume, continuing from them.
template <bool Resume>
void prodBlockScaled(const ov::float16* src, size_t rows, size_t inner, size_t width, float* m, int32_t* e) {
#if REDUCE_F16_FHM
    if (!keepsF16Subnormals()) {
        base::prodBlockScaled<Resume>(src, rows, inner, width, m, e);
        return;
    }
#endif
    if constexpr (!Resume) {
        if (inner == 1) {
            prodRunScaled(src, rows, m, e);
            return;
        }
    }
    prodBlock<Resume ? ProdOut::ScaledResume : ProdOut::Scaled>(src, rows, inner, width, nullptr, m, e);
}

// The last len < 32 values at p of a contiguous run reduced in slices (reduceBlockProdSliced), after its blocks of 32
// values: their 32 lane chains (m, e), renormalized, times the chunks of 4 values into accumulator 0, then the merges,
// the horizontal product and the last len % 4 values, as prodRunLanes and prodRunScaled, into (m[0], e[0]).
void prodRunEndScaled(const ov::float16* p, size_t len, float* m, int32_t* e) {
#if REDUCE_F16_FHM
    if (!keepsF16Subnormals()) {
        base::prodRunEndScaled(p, len, m, e);
        return;
    }
#endif
    float32x4_t acc[8];
    int32x4_t ne[8];
    REDUCE_F16_UNROLL(8)
    for (int k = 0; k < 8; ++k) {
        acc[k] = vld1q_f32(m + (4 * k));
        ne[k] = vnegq_s32(vld1q_s32(e + (4 * k)));
    }
    prodChunks(acc[0], ne[0], 0, p, len / 4);
    float32x4_t pm[4];
    int32x4_t pe[4];
    REDUCE_F16_UNROLL(4)
    for (int k = 0; k < 4; ++k) {
        pm[k] = vmulq_f32(acc[k], acc[k + 4]);
        pe[k] = vaddq_s32(ne[k], ne[k + 4]);
    }
    const ProdLanes l{.m = vmulq_f32(vmulq_f32(pm[0], pm[1]), vmulq_f32(pm[2], pm[3])),
                      .ne = vaddq_s32(vaddq_s32(pe[0], pe[1]), vaddq_s32(pe[2], pe[3]))};
    prodRunStore(l, 0, p, len, m, e);
}
