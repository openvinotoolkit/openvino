// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reduce_f16.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_parallel.hpp"
#include "cpu_shape.h"
#include "cpu_types.h"
#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/reduce.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reduce_l1.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/util/arithmetic_reductions_keep_dims.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "utils/cpp/bit_cast.hpp"
#include "utils/debug_capabilities.h"

#if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#    ifndef ARM64_FPCR
#        define ARM64_FPCR ARM64_SYSREG(3, 3, 4, 4, 0)
#    endif
#endif

// Baseline ARMv8.0 Advanced SIMD intrinsics (f16 <-> f32 <-> f64 conversions, f32 and f64 arithmetic), and FEAT_FHM
// (FMLAL, FMLAL2) only in the target region of namespace fhm, run when ov::with_cpu_arm_fhm() holds. The f16
// arithmetic intrinsics (ARMv8.2-A FP16) are not used, so this file needs no specific -march.

namespace ov::intel_cpu {

namespace {

// Additive accumulation of the converted values: ReduceSum and ReduceMean add them, ReduceL1 adds their absolute values
// and ReduceL2 adds their squares. ReduceProd multiplies them as scaled products (reduceF16Prod).
enum class Accumulation : uint8_t { Sum, AbsSum, SquareSum };

// Output channels reduced by one task: 8 float32x4_t accumulators, 8 independent dependency chains.
constexpr size_t kBlock = 32;

// Smallest number of input elements worth a parallel task when the reduced axis is split (a few KB of f16).
constexpr size_t kMinChunkElements = 2048;

// floats of the `partials` buffer per f64 partial result of a chunk of rows (ReduceSum, ReduceMean, ReduceL1)
constexpr size_t kF64Floats = sizeof(double) / sizeof(float);

template <Accumulation A>
inline float32x4_t step(float32x4_t acc, float32x4_t x) {
    if constexpr (A == Accumulation::Sum) {
        return vaddq_f32(acc, x);
    } else if constexpr (A == Accumulation::AbsSum) {
        return vaddq_f32(acc, vabsq_f32(x));
    } else {
        return vfmaq_f32(acc, x, x);
    }
}

template <Accumulation A>
inline float step(float acc, float x) {
    if constexpr (A == Accumulation::Sum) {
        return acc + x;
    } else if constexpr (A == Accumulation::AbsSum) {
        return acc + std::fabs(x);
    } else {
        return std::fma(x, x, acc);
    }
}

// The kernels address the values as ov::float16 and load and store their bits as uint16_t (vld1q_u16, bit_cast):
// ov::float16 holds only its IEEE binary16 bits. The scalar conversions use lane 0 of the vector ones (FCVTL, FCVTN,
// FCVTXN), not scalar float16_t casts: float16_t is a binary16 floating-point type with GCC and clang, not necessarily
// with MSVC (an integer type would make the casts value conversions of the bits).
static_assert(std::is_standard_layout_v<ov::float16> && sizeof(ov::float16) == sizeof(uint16_t));

inline float16x8_t load8(const ov::float16* p) {
    return vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(p)));
}

inline float32x4_t load4(const ov::float16* p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(p))));
}

inline float f16ToF32(uint16_t bits) {
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))), 0);
}

// f32 -> f16, round to nearest even (FCVTN)
inline ov::float16 f32ToF16(float f) {
    return ov::float16::from_bits(vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(f))), 0));
}

// ReduceProd keeps scaled products m * 2^e: an f32 mantissa m and an exact integer exponent (int32 in the kernels, kept
// negated, ne = -e; int64 across slices and chunks of rows). The kernels (reduce_f16_kernels.inl) multiply the f32
// values into the mantissas and renormalize them (prodRenormalize: m scaled into [1, 2) by a power of two, exact) every
// few multiplications, so that every product stays f32-normal whatever the values and their grouping: the grouping
// (lanes, accumulators, chunks of rows) only changes the f32 roundings, never the range of the result, and the bits
// are those of a renormalization after every multiplication (runs of at most 8 values skip the renormalizations that
// cannot change their result, see shortRowsProduct). Zero, inf and NaN mantissas keep their value and sign
// and propagate with the IEEE semantics (0 * inf gives NaN). The result is m * 2^e rounded to f32 (inf above the f32
// range, 0 or a subnormal below it), then to f16, as ldexp and an f32 -> f16 conversion; no libm call.
//
// Exponent bound: a nonzero finite f16 value has an exponent in [-24, 15], so the exponent of a product of n values
// of one kernel call is below 24n + 2^11 in magnitude (the merges of the 32 lanes included). A kernel call reduces at
// most kProdSliceRows rows (32 times as many values, as rows of 32 values, for a contiguous run): |e| < 2^31, no int32
// overflow. Longer reductions are split into slices of kProdSliceRows rows; the accumulators carry over from slice to
// slice, only their exponents are moved into int64 (WideScaledProd) between the slices, and the partial products of
// the chunks of rows are merged in int64: the mantissas and the exponents are exactly the ones of one unsplit call. The
// exponent of a zero, inf or NaN mantissa is meaningless (each renormalization moves it by at most 128) and never read.
using WideScaledProd = reduce_f16_detail::ScaledProduct;

constexpr uint32_t kF32ExpMask = 0xFFU;
constexpr int32_t kF32ExpBias = 127;
constexpr int kF32MantissaBits = 23;
constexpr uint32_t kF32SignMantissaMask = 0x807FFFFFU;

// rows reduced by one kernel call (6 * 2^18), even: the pairs of values of the FMLAL kernels never straddle two
// slices, so the slices give the products of one unsplit call. Slicing costs time (up to 1.3x on reductions of a few
// thousand rows with 16 threads on Graviton4), so the slices are as long as the int32 bound allows: slicing only
// starts beyond 1.5 million rows (50 million values for a contiguous run).
constexpr size_t kProdSliceRows = size_t{6} << 18U;
static_assert(kProdSliceRows % 2 == 0);
// the exponent bound of one kernel call (|e| < 24n + 2^11, n = kBlock * kProdSliceRows values at most) fits in int32
static_assert((24 * kBlock * kProdSliceRows) + (1U << 11U) <= static_cast<size_t>(std::numeric_limits<int32_t>::max()));
// floats of the `partials` buffer per int64 exponent
constexpr size_t kProdExponentFloats = sizeof(int64_t) / sizeof(float);

// The merges of the slices and of the chunks of rows (scalar, once per output) keep the mantissa in [2^20, 2^21).
constexpr int32_t kProdMantissaExponent = 20;
constexpr int32_t kProdMantissaField = kF32ExpBias + kProdMantissaExponent;
constexpr uint32_t kProdMantissaBits = static_cast<uint32_t>(kProdMantissaField) << kF32MantissaBits;

// m * 2^e with the exponent of m beyond kProdMantissaExponent (when m is finite and nonzero) moved into e.
inline WideScaledProd renormalize(float m, int64_t e) {
    const auto bits = bit_cast<uint32_t>(m);
    const uint32_t field = (bits >> kF32MantissaBits) & kF32ExpMask;
    if (field == 0 || field == kF32ExpMask) {
        return {.m = m, .e = e};
    }
    return {.m = bit_cast<float>((bits & kF32SignMantissaMask) | kProdMantissaBits),
            .e = e + (static_cast<int32_t>(field) - kProdMantissaField)};
}

// a * b, renormalized (the mantissas are normal, zero, inf or NaN: their product is normal, zero, inf or NaN).
inline WideScaledProd multiply(const WideScaledProd& a, const WideScaledProd& b) {
    return renormalize(a.m * b.m, a.e + b.e);
}

// 2^k for k in [-126, 127] (an f32 normal)
inline float powerOfTwo(int32_t k) {
    return bit_cast<float>(static_cast<uint32_t>(kF32ExpBias + k) << kF32MantissaBits);
}

// m * 2^e rounded to f32: inf above the f32 range, 0 (or a subnormal) below it, as ldexp. m is normal, zero, inf or
// NaN. With m scaled into [1, 2) and e' the exponent of the result, clamped to [-252, 252] (the result is inf or 0
// beyond it either way), m * 2^h1 is exact (h1 = floor(e' / 2) in [-126, 126]: an f32 normal) and (m * 2^h1) * 2^h2
// (h2 = e' - h1) is the single rounding of m * 2^e'.
inline float toFloat(const WideScaledProd& s) {
    const auto bits = bit_cast<uint32_t>(s.m);
    const uint32_t field = (bits >> kF32MantissaBits) & kF32ExpMask;
    if (field == 0 || field == kF32ExpMask) {
        return s.m;
    }
    constexpr int64_t kMaxExponent = 252;
    const int64_t e =
        std::clamp<int64_t>(s.e, -(int64_t{1} << 40), int64_t{1} << 40) + (static_cast<int32_t>(field) - kF32ExpBias);
    const auto c = static_cast<int32_t>(std::clamp(e, -kMaxExponent, kMaxExponent));
    const int32_t h1 = c >= 0 ? c / 2 : -((1 - c) / 2);  // floor(c / 2)
    const auto m =
        bit_cast<float>((bits & kF32SignMantissaMask) | (static_cast<uint32_t>(kF32ExpBias) << kF32MantissaBits));
    return (m * powerOfTwo(h1)) * powerOfTwo(c - h1);
}

// Rows of `src` reduced by one kernel call (values when inner == 1).
constexpr size_t prodSliceRows(size_t inner, size_t sliceRows) {
    return inner == 1 ? kBlock * sliceRows : sliceRows;
}

// The result of a contiguous run: f64 for ReduceSum, ReduceMean and ReduceL1, f32 for ReduceL2.
template <Accumulation A>
using Partial = std::conditional_t<A == Accumulation::SquareSum, float, double>;

using Conversion = reduce_f16_detail::Conversion;

// Values of the contiguous rows (inner == 1) reduced by one parallel task (8 KB of f16).
constexpr size_t kRowTileElements = 4096;

// Runs of ReduceSum, ReduceMean and ReduceL1 from this length on use 8 accumulators instead of 4 (sumRunPairWide);
// crossover measured between 384 and 512 values on Neoverse V2.
constexpr size_t kWideRunMin = 512;

constexpr uint16_t kF16OneBits = 0x3C00;  // 1.0
constexpr uint16_t kF16SignBit = 0x8000;

// The row kernels run once per row inside the row loops: always inlined (GCC 13 outlines them otherwise, a call per
// row, measurable on short rows).
#if defined(__GNUC__)
#    define REDUCE_F16_ALWAYS_INLINE inline __attribute__((always_inline))
#    define REDUCE_F16_NOINLINE      __attribute__((noinline))
#else
#    define REDUCE_F16_ALWAYS_INLINE inline
#    define REDUCE_F16_NOINLINE
#endif

// Keeps 8 accumulators in their registers at the end of a loop iteration (an empty asm that reads and writes them):
// GCC 13 otherwise moves one of them between two registers in each iteration of the 8-chain FMLAL loop, a move in a
// dependency chain (measured on Neoverse V2: the 1M-value row 1.4x slower).
#if defined(__GNUC__)
#    define REDUCE_F16_KEEP_IN_REGISTERS(a0, a1, a2, a3, a4, a5, a6, a7) \
        __asm__("" : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3), "+w"(a4), "+w"(a5), "+w"(a6), "+w"(a7))
#else
#    define REDUCE_F16_KEEP_IN_REGISTERS(a0, a1, a2, a3, a4, a5, a6, a7)
#endif

// Hides the value of a vector from the compiler (an empty asm that reads and writes it): GCC folds the f32 -> f16
// conversion of an f16 -> f32 conversion to the input, which keeps a signaling NaN signaling (FCVTL quiets it).
#ifdef __GNUC__
#    define REDUCE_F16_OPAQUE(v) __asm__("" : "+w"(v))
#else
#    define REDUCE_F16_OPAQUE(v)
#endif

// x in f64 (exact), or |x| for ReduceL1 (the sign bit cleared)
template <Accumulation A>
inline double termF64(ov::float16 x) {
    auto bits = bit_cast<uint16_t>(x);
    if constexpr (A == Accumulation::AbsSum) {
        bits = static_cast<uint16_t>(bits & ~uint32_t{kF16SignBit});
    }
    return static_cast<double>(f16ToF32(bits));
}

// (termF64(a), termF64(b))
template <Accumulation A>
inline float64x2_t f64Pair(ov::float16 a, ov::float16 b) {
    return vsetq_lane_f64(termF64<A>(b), vdupq_n_f64(termF64<A>(a)), 1);
}

// 4 f64 -> 4 f16 with one rounding each: FCVTXN rounds to odd to f32, FCVTN to nearest even. Rounding to odd to
// p >= q + 2 bits, then to nearest to q bits, is the single rounding to q bits (Boldo and Melquiond, IEEE TC 2008):
// 24 >= 11 + 2. The same holds at the overflow threshold 65520 (an f16 tie): below it 65504, from it on inf.
inline uint16x4_t toF16(float64x2_t lo, float64x2_t hi) {
    return vreinterpret_u16_f16(vcvt_f16_f32(vcvtx_high_f32_f64(vcvtx_f32_f64(lo), hi)));
}

// f64 -> f16 with one rounding (lane 0 of toF16, the result of FCVT Hd, Dd), not through f32 with round to nearest
// (two roundings: 1 + 2^-11 + 2^-24 gave 1).
inline ov::float16 f64ToF16(double d) {
    const float64x2_t v = vdupq_n_f64(d);
    return ov::float16::from_bits(vget_lane_u16(toF16(v, v), 0));
}

// s / n rounded to odd: the quotient q = RN(s / n), and when it is inexact (s - q * n, exact by FMA, is neither 0 nor
// NaN) the one of the two f64 values around s / n whose last bit is 1. An odd f64 value is neither an f16 value nor
// an f16 tie, so its rounding to f16 (toF16, f64ToF16) is the one of s / n. inf and NaN give a NaN remainder: q kept.
inline float64x2_t divideToOdd(float64x2_t s, float64x2_t n) {
    const float64x2_t q = vdivq_f64(s, n);
    const float64x2_t rem = vfmsq_f64(s, q, n);
    const uint64x2_t inexact = vbicq_u64(vceqq_f64(rem, rem), vceqzq_f64(rem));
    const int64x2_t bits = vreinterpretq_s64_f64(q);
    // |q| < |s / n| when rem and q have the same sign; otherwise the value below |q| is the truncated quotient
    const uint64x2_t truncated = vcgeq_s64(veorq_s64(vreinterpretq_s64_f64(rem), bits), vdupq_n_s64(0));
    const int64x2_t below = vbslq_s64(truncated, bits, vsubq_s64(bits, vdupq_n_s64(1)));
    return vreinterpretq_f64_s64(vbslq_s64(inexact, vorrq_s64(below, vdupq_n_s64(1)), bits));
}

// Lanes of q within 2 ulps of an f16 tie. In the f16 normal range (2^-14 <= |x| < 65520, and the overflow threshold
// 65520) a tie has 11 significant bits: bit 41 of its f64 mantissa set, bits 40..0 zero (an f16 value has bits 41..0
// zero: exact means are not flagged). Below 2^-14 the subnormal ties sit at other bits: every nonzero lane is flagged.
inline uint64x2_t nearF16Tie(float64x2_t q) {
    constexpr uint64_t kTieBit = uint64_t{1} << 41U;
    const uint64x2_t offset =
        vandq_u64(vsubq_u64(vaddq_u64(vreinterpretq_u64_f64(q), vdupq_n_u64(2)), vdupq_n_u64(kTieBit)),
                  vdupq_n_u64((kTieBit << 1U) - 1));
    const uint64x2_t tiny = vbicq_u64(vcaltq_f64(q, vdupq_n_f64(0x1p-14)), vceqzq_f64(q));
    return vorrq_u64(vcleq_u64(offset, vdupq_n_u64(4)), tiny);
}

// s / n for the rounding to f16 (inv = RN(1 / n)): q = RN(s * inv) is within 2 ulps of s / n (relative error below
// 2^-52), and f16 rounds alike all the values between two consecutive ties: when no tie lies within 2 ulps of q, q
// rounds to f16 as s / n. Otherwise (rare) divideToOdd. FDIV for every row would cost about 1.5 ns per row on short
// rows (its throughput, Neoverse V2).
inline float64x2_t divideForF16(float64x2_t s, float64x2_t n, float64x2_t inv) {
    const float64x2_t q = vmulq_f64(s, inv);
    if (vmaxvq_u32(vreinterpretq_u32_u64(nearF16Tie(q))) != 0) {
        return divideToOdd(s, n);
    }
    return q;
}

// The final operation of ReduceSum (None) and ReduceMean: s * 2^-k when n = 2^k (exact: the f64 sums of f16 values are
// far above the f64 subnormal range), divideForF16 otherwise.
enum class Finish : uint8_t { None, Scale, Divide };

inline Finish meanFinish(size_t n) {
    return (n & (n - 1)) == 0 ? Finish::Scale : Finish::Divide;
}

template <Finish F>
inline float64x2_t finish(float64x2_t s, [[maybe_unused]] float64x2_t n, [[maybe_unused]] float64x2_t inv) {
    if constexpr (F == Finish::Scale) {
        return vmulq_f64(s, inv);
    } else if constexpr (F == Finish::Divide) {
        return divideForF16(s, n, inv);
    } else {
        return s;
    }
}

// ReduceL2: the square root of the f32 sum of squares in f64, rounded once to f16 (the f64 square root of an f32
// value is never within half an f64 ulp of an f16 tie unless it is exact).
inline ov::float16 finalizeL2(float res) {
    return f64ToF16(std::sqrt(static_cast<double>(res)));
}

// The FMLAL kernels need a compiler with the FEAT_FHM intrinsics in a target region: not clang < 16 without
// __ARM_FEATURE_FP16_FML (vfmlalq_low_f16 undeclared), not MSVC (no #pragma GCC target; ov::with_cpu_arm_fhm() is
// false on Windows).
#if (defined(_MSC_VER) && !defined(__clang__)) || \
    (defined(__clang__) && __clang_major__ < 16 && !defined(__ARM_FEATURE_FP16_FML))
#    define REDUCE_F16_WITH_FHM 0
#else
#    define REDUCE_F16_WITH_FHM 1
#endif

// FPCR.FZ (bit 24) flushes f32 subnormal results to zero, FPCR.FIZ (bit 0, FEAT_AFP; RES0 without it) f32 subnormal
// inputs: the ReduceProd kernel of the runs of 7 values needs neither (prodShortRowsAny). FPCR is per thread: read by
// each task that would run that kernel, once per kernel call.
constexpr uint64_t kFpcrFlushF32Subnormals = (uint64_t{1} << 24U) | uint64_t{1};

inline uint64_t readFpcr() {
    uint64_t fpcr = 0;
#if defined(_MSC_VER) && !defined(__clang__)
    fpcr = static_cast<uint64_t>(_ReadStatusReg(ARM64_FPCR));
#else
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
#endif
    return fpcr;
}

inline bool keepsF32Subnormals() {
    return (readFpcr() & kFpcrFlushF32Subnormals) == 0;
}

#if REDUCE_F16_WITH_FHM
// FPCR.FZ16 (bit 19, FEAT_FP16, implied by FEAT_FHM) flushes the f16 subnormal inputs of FMLAL, not those of FCVTL
// (the conversions ignore FZ16).
constexpr uint64_t kFpcrFlushF16Subnormals = uint64_t{1} << 19U;

inline bool keepsF16Subnormals() {
    return (readFpcr() & kFpcrFlushF16Subnormals) == 0;
}
#endif

// The vector helpers of the ReduceProd kernels (reduce_f16_kernels.inl). A nonzero finite f16 value x has 2^-24 <= |x|
// < 2^16 (one "raw factor"); the exact product of two of them lies in [2^-48, 2^32) and counts as 2 raw factors. From
// |m| in [1, 2), k raw factors give a mantissa exponent E in [-24k, 16k], and prodRenormalize needs 2^-E to be an f32
// normal: k <= kProdMaxRaw = 5 gives 2^-E in [2^-80, 2^120] (6 would need 2^144). The merges multiply products of q
// renormalized mantissas (below 2^q) and at most 5 raw factors: within [2^-120, 2^(q + 80)), normal for q <= 48 (q is
// at most 32: the 8 accumulators times the 4 lanes of a run, in the horizontal product).
constexpr uint32_t kProdExpField = 0x7F800000U;
// the bits of 2^127 (2^(127 - f) has the bits kProdScaleBase - (f << 23)) and of 1.0
constexpr uint32_t kProdScaleBase = 254U << 23U;
constexpr uint32_t kProdOneBits = 127U << 23U;
constexpr int kProdMaxRaw = 5;

// The scaled products of 4 lanes: m * 2^-ne.
struct ProdLanes {
    float32x4_t m;
    int32x4_t ne;
};

// m scaled into [1, 2) when finite and nonzero, by an FMUL with s = 2^(127 - f) (f the biased exponent field of m):
// exact. Zero (s = 2^127), inf and NaN (f = 255: s clamped to 2^127 by UMIN) keep their value and sign. ne grows by
// 127 - f (SSRA), exactly.
REDUCE_F16_ALWAYS_INLINE void prodRenormalize(float32x4_t& m, int32x4_t& ne) {
    const uint32x4_t u = vandq_u32(vreinterpretq_u32_f32(m), vdupq_n_u32(kProdExpField));
    const uint32x4_t s = vminq_u32(vsubq_u32(vdupq_n_u32(kProdScaleBase), u), vdupq_n_u32(kProdScaleBase));
    const int32x4_t d = vreinterpretq_s32_u32(vsubq_u32(vdupq_n_u32(kProdOneBits), u));  // (127 - f) << 23
    m = vmulq_f32(m, vreinterpretq_f32_u32(s));
    ne = vsraq_n_s32(ne, d, 23);
}

// prodRenormalize of a mantissa whose exponent starts at 0, in 5 ops: returns the exponent change plus 127 (254 - f,
// the bits of s shifted); the caller subtracts 127 once per renormalization.
REDUCE_F16_ALWAYS_INLINE int32x4_t prodRenormalizeBiased(float32x4_t& m) {
    const uint32x4_t u = vandq_u32(vreinterpretq_u32_f32(m), vdupq_n_u32(kProdExpField));
    const uint32x4_t s = vminq_u32(vsubq_u32(vdupq_n_u32(kProdScaleBase), u), vdupq_n_u32(kProdScaleBase));
    m = vmulq_f32(m, vreinterpretq_f32_u32(s));
    return vreinterpretq_s32_u32(vshrq_n_u32(s, kF32MantissaBits));
}

// m * 2^-ne rounded to f32 as toFloat (inf above the f32 range, 0 or a subnormal below it), then to f16 (FCVTN, round
// to nearest even). m is zero, inf, NaN or finite with |m| in [1, 2^32) (renormalized, or the horizontal product of
// renormalized lanes): with c = ne clamped to [-252, 252] (the result is inf or 0 beyond it either way), m * 2^-h1
// (h1 = c >> 1) is exact (normal; above the f32 range only when the result is) and (m * 2^-h1) * 2^-h2 (h2 = c - h1)
// rounds once.
REDUCE_F16_ALWAYS_INLINE float16x4_t prodToF16(float32x4_t m, int32x4_t ne) {
    const int32x4_t c = vmaxq_s32(vminq_s32(ne, vdupq_n_s32(252)), vdupq_n_s32(-252));
    const int32x4_t h1 = vshrq_n_s32(c, 1);
    const int32x4_t h2 = vsubq_s32(c, h1);
    const float32x4_t s1 =
        vreinterpretq_f32_s32(vshlq_n_s32(vsubq_s32(vdupq_n_s32(kF32ExpBias), h1), kF32MantissaBits));
    const float32x4_t s2 =
        vreinterpretq_f32_s32(vshlq_n_s32(vsubq_s32(vdupq_n_s32(kF32ExpBias), h2), kF32MantissaBits));
    return vcvt_f16_f32(vmulq_f32(vmulq_f32(m, s1), s2));
}

// Fully unrolls the loops over the accumulator arrays of the ReduceProd kernels (constant indices): GCC 13 otherwise
// keeps some arrays on the stack (measured on Neoverse V2: 10 to 25% slower).
#if defined(__GNUC__) && !defined(__clang__)
#    define REDUCE_F16_UNROLL(n)    _Pragma(REDUCE_F16_STRINGIFY(GCC unroll n))
#    define REDUCE_F16_STRINGIFY(x) #x
#else
#    define REDUCE_F16_UNROLL(n)
#endif

// The lambdas of the ReduceProd kernels run once per row or block: always inlined (GCC 13 stops inlining some of them
// as the file grows, a call per row: the columns 1.35x slower on Neoverse V2).
#if defined(__GNUC__)
#    define REDUCE_F16_LAMBDA_INLINE __attribute__((always_inline))
#else
#    define REDUCE_F16_LAMBDA_INLINE
#endif

namespace base {
#define REDUCE_F16_FHM 0
#include "reduce_f16_kernels.inl"
#undef REDUCE_F16_FHM
}  // namespace base

#if REDUCE_F16_WITH_FHM
// "arch=armv8.2-a+fp16fml": the spelling GCC 9 to 13 accept ("+fp16fml" alone needs GCC 13.2)
#    if defined(__clang__)
#        pragma clang attribute push(__attribute__((target("arch=armv8.2-a+fp16fml"))), apply_to = function)
#    else
#        pragma GCC push_options
#        pragma GCC target("arch=armv8.2-a+fp16fml")
#    endif
namespace fhm {
#    define REDUCE_F16_FHM 1
#    include "reduce_f16_kernels.inl"
#    undef REDUCE_F16_FHM
}  // namespace fhm
#    if defined(__clang__)
#        pragma clang attribute pop
#    else
#        pragma GCC pop_options
#    endif
#endif

#undef REDUCE_F16_ALWAYS_INLINE
#undef REDUCE_F16_NOINLINE
#undef REDUCE_F16_KEEP_IN_REGISTERS
#undef REDUCE_F16_OPAQUE
#undef REDUCE_F16_UNROLL
#undef REDUCE_F16_STRINGIFY
#undef REDUCE_F16_LAMBDA_INLINE

// The kernels of the contiguous runs with one conversion (reduce_f16_kernels.inl).
template <Accumulation A>
struct RunKernels {
    void (*rows)(const ov::float16* src, size_t len, size_t rows, ov::float16* dst, bool mean);
    Partial<A> (*run)(const ov::float16* p, size_t len);
};

template <Accumulation A>
RunKernels<A> runKernels([[maybe_unused]] Conversion conversion) {
#if REDUCE_F16_WITH_FHM
    if (conversion == Conversion::Fmlal) {
        return {&fhm::reduceRows<A>, &fhm::reduceRun<A>};
    }
#endif
    return {&base::reduceRows<A>, &base::reduceRun<A>};
}

// The ReduceProd kernels of one conversion (reduce_f16_kernels.inl).
struct ProdKernels {
    void (*rows)(const ov::float16* src, size_t len, size_t rows, ov::float16* dst);
    void (*block)(const ov::float16* src, size_t rows, size_t inner, size_t width, ov::float16* dst);
    void (*scaled)(const ov::float16* src, size_t rows, size_t inner, size_t width, float* m, int32_t* e);
    void (*scaledResume)(const ov::float16* src, size_t rows, size_t inner, size_t width, float* m, int32_t* e);
    void (*runEnd)(const ov::float16* p, size_t len, float* m, int32_t* e);
};

// FMLAL: the pair chains; otherwise FCVTL, one value at a time.
ProdKernels prodKernels([[maybe_unused]] Conversion conversion) {
#if REDUCE_F16_WITH_FHM
    if (conversion == Conversion::Fmlal) {
        return {.rows = &fhm::prodRows,
                .block = &fhm::prodBlockF16,
                .scaled = &fhm::prodBlockScaled<false>,
                .scaledResume = &fhm::prodBlockScaled<true>,
                .runEnd = &fhm::prodRunEndScaled};
    }
#endif
    return {.rows = &base::prodRows,
            .block = &base::prodBlockF16,
            .scaled = &base::prodBlockScaled<false>,
            .scaledResume = &base::prodBlockScaled<true>,
            .runEnd = &base::prodRunEndScaled};
}

bool hasFhm() {
#if REDUCE_F16_WITH_FHM
    static const bool fhm = ov::with_cpu_arm_fhm();
    return fhm;
#else
    return false;
#endif
}

// FMLAL with FEAT_FHM (FCVTL in the tasks whose thread flushes f16 subnormals), otherwise FCVTL: the same results, the
// faster conversion with FEAT_FHM (ReduceProd: the pair chains with FEAT_FHM, more accurate on average, not always the
// same bits).
Conversion selectConversion() {
    return hasFhm() ? Conversion::Fmlal : Conversion::Fcvtl;
}

// Reduces 4 * N adjacent channels over `rows` rows of `stride` elements into out[0, 4 * N).
template <Accumulation A, size_t N>
void reduceColumns(const ov::float16* p, size_t rows, size_t stride, float* out) {
    float32x4_t acc[N];
    for (auto& a : acc) {
        a = vdupq_n_f32(0.0F);
    }
    for (size_t r = 0; r < rows; ++r) {
        const ov::float16* row = p + (r * stride);
        if constexpr (N % 2 == 0) {
            for (size_t k = 0; k < N / 2; ++k) {
                const float16x8_t v = load8(row + (8 * k));
                acc[2 * k] = step<A>(acc[2 * k], vcvt_f32_f16(vget_low_f16(v)));
                acc[(2 * k) + 1] = step<A>(acc[(2 * k) + 1], vcvt_high_f32_f16(v));
            }
        } else {
            for (size_t k = 0; k < N; ++k) {
                acc[k] = step<A>(acc[k], load4(row + (4 * k)));
            }
        }
    }
    for (size_t k = 0; k < N; ++k) {
        vst1q_f32(out + (4 * k), acc[k]);
    }
}

// Reduces fewer than 4 adjacent channels.
template <Accumulation A>
void reduceColumnsScalar(const ov::float16* p, size_t rows, size_t stride, size_t width, float* out) {
    float acc[3] = {0.0F, 0.0F, 0.0F};
    for (size_t r = 0; r < rows; ++r) {
        const ov::float16* row = p + (r * stride);
        for (size_t c = 0; c < width; ++c) {
            acc[c] = step<A>(acc[c], f16ToF32(bit_cast<uint16_t>(row[c])));
        }
    }
    std::copy_n(acc, width, out);
}

// Reduces the channels [0, width) (width <= kBlock) of `rows` rows of `inner` (> 1) elements into out[0, width).
template <Accumulation A>
void reduceBlock(const ov::float16* src, size_t rows, size_t inner, size_t width, float* out) {
    size_t c = 0;
    if (c + 32 <= width) {
        reduceColumns<A, 8>(src + c, rows, inner, out + c);
        c += 32;
    }
    if (c + 16 <= width) {
        reduceColumns<A, 4>(src + c, rows, inner, out + c);
        c += 16;
    }
    if (c + 8 <= width) {
        reduceColumns<A, 2>(src + c, rows, inner, out + c);
        c += 8;
    }
    if (c + 4 <= width) {
        reduceColumns<A, 1>(src + c, rows, inner, out + c);
        c += 4;
    }
    if (c < width) {
        reduceColumnsScalar<A>(src + c, rows, inner, width - c, out + c);
    }
}

// Applies the final operation of ReduceSum (Mean: ReduceMean) to the f64 results acc[0, width) and rounds them to f16,
// once each (round to nearest even).
void finalizeStoreF64(const double* acc, size_t width, bool mean, size_t reduced, ov::float16* dst) {
    const float64x2_t n = vdupq_n_f64(static_cast<double>(reduced));
    const float64x2_t inv = vdupq_n_f64(1.0 / static_cast<double>(reduced));
    const Finish f = mean ? meanFinish(reduced) : Finish::None;
    auto apply = [&](float64x2_t s) {
        if (f == Finish::Scale) {
            return finish<Finish::Scale>(s, n, inv);
        }
        if (f == Finish::Divide) {
            return finish<Finish::Divide>(s, n, inv);
        }
        return s;
    };
    size_t c = 0;
    for (; c + 4 <= width; c += 4) {
        vst1_u16(reinterpret_cast<uint16_t*>(dst + c), toF16(apply(vld1q_f64(acc + c)), apply(vld1q_f64(acc + c + 2))));
    }
    for (; c < width; ++c) {
        dst[c] = f64ToF16(vgetq_lane_f64(apply(vdupq_n_f64(acc[c])), 0));
    }
}

// Applies the final operation of the reduction to the f32 results acc[0, width) and rounds them to f16, once each
// (round to nearest even, as the f32 -> f16 Reorder): the ReduceMean quotient and the ReduceL2 square root in f64.
void finalizeStore(const float* acc, size_t width, Algorithm algorithm, size_t reduced, ov::float16* dst) {
    if (algorithm == Algorithm::ReduceMean || algorithm == Algorithm::ReduceL2) {
        double wide[kBlock];
        for (size_t c = 0; c < width; ++c) {
            wide[c] =
                algorithm == Algorithm::ReduceL2 ? std::sqrt(static_cast<double>(acc[c])) : static_cast<double>(acc[c]);
        }
        finalizeStoreF64(wide, width, algorithm == Algorithm::ReduceMean, reduced, dst);
        return;
    }
    size_t c = 0;
    for (; c + 4 <= width; c += 4) {
        vst1_u16(reinterpret_cast<uint16_t*>(dst + c), vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(acc + c))));
    }
    for (; c < width; ++c) {
        dst[c] = f32ToF16(acc[c]);
    }
}

// Stores the exponents e[0, n) as int64 values into the float buffer `dst`.
template <typename E>
void storeExponents(const E* e, size_t n, float* dst) {
    for (size_t c = 0; c < n; ++c) {
        const int64_t wide = e[c];
        std::memcpy(dst + (c * kProdExponentFloats), &wide, sizeof(wide));
    }
}

// As kernels.scaled, for rows > prodSliceRows(inner, sliceRows), with int64 exponents: the rows are reduced in slices
// of sliceRows rows, the accumulators carry over from slice to slice (sliceM, sliceE) and the int32 exponents of each
// slice are moved into e. A contiguous run is reduced as rows of kBlock values (one lane chain each, as its
// accumulators), then its last rows % kBlock values and the products of its lanes (kernels.runEnd).
void reduceBlockProdSliced(const ProdKernels& kernels,
                           const ov::float16* src,
                           size_t rows,
                           size_t inner,
                           size_t width,
                           size_t sliceRows,
                           float* m,
                           int64_t* e) {
    OPENVINO_DEBUG_ASSERT(rows > prodSliceRows(inner, sliceRows),
                          "reduceBlockProdSliced expects more than one slice of rows");
    const bool run = inner == 1;
    const size_t outputs = run ? 1 : width;
    const size_t lanes = run ? kBlock : width;
    const size_t stride = run ? kBlock : inner;
    // rows of `stride` elements
    const size_t strideRows = run ? rows / kBlock : rows;
    float sliceM[kBlock];
    int32_t sliceE[kBlock];
    std::fill_n(e, outputs, 0);
    auto fold = [&](size_t n) {
        for (size_t c = 0; c < n; ++c) {
            e[run ? 0 : c] += sliceE[c];
            sliceE[c] = 0;
        }
    };
    kernels.scaled(src, sliceRows, stride, lanes, sliceM, sliceE);
    fold(lanes);
    for (size_t r = sliceRows; r < strideRows; r += sliceRows) {
        kernels.scaledResume(src + (r * stride), std::min(sliceRows, strideRows - r), stride, lanes, sliceM, sliceE);
        fold(lanes);
    }
    if (run) {
        kernels.runEnd(src + (strideRows * kBlock), rows % kBlock, sliceM, sliceE);
        fold(outputs);
    }
    std::copy_n(sliceM, outputs, m);
}

// ReduceProd: as reduceF16Impl, with scaled products. With rowChunks > 1, `partials` holds the mantissas of the partial
// products of the chunks (rowChunks * outer * inner floats), followed by their exponents (as many int64 values).
// sliceRows: kProdSliceRows, or fewer for the unit tests (reduceProdWithShortSlices).
void reduceF16Prod(const ov::float16* src,
                   ov::float16* dst,
                   const ReduceF16Dims& dims,
                   size_t rowChunks,
                   float* partials,
                   const CpuParallel& parallel,
                   const ProdKernels& kernels,
                   size_t sliceRows = kProdSliceRows) {
    // the pairs of values of the FMLAL kernels never straddle two slices
    OPENVINO_ASSERT(sliceRows > 0 && sliceRows <= kProdSliceRows && sliceRows % 2 == 0,
                    "Invalid ReduceProd slice: ",
                    sliceRows,
                    " rows");
    const size_t outer = dims.outer;
    const size_t reduced = dims.reduced;
    const size_t inner = dims.inner;
    const size_t blocks = (inner + kBlock - 1) / kBlock;

    if (rowChunks <= 1 && reduced <= prodSliceRows(inner, sliceRows)) {
        if (inner == 1) {
            // One task per tile of runs, one kernel call per tile, as reduceF16Impl.
            const auto threads = static_cast<size_t>(std::max(1, parallel.get_num_threads()));
            const size_t tile =
                std::max<size_t>(1, std::min(kRowTileElements / std::max<size_t>(reduced, 1), outer / threads));
            parallel.parallel_for((outer + tile - 1) / tile, [&](size_t t) {
                const size_t o0 = t * tile;
                kernels.rows(src + (o0 * reduced), reduced, std::min(tile, outer - o0), dst + o0);
            });
            return;
        }
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            kernels.block(src + (o * reduced * inner) + c0,
                          reduced,
                          inner,
                          std::min(kBlock, inner - c0),
                          dst + (o * inner) + c0);
        });
        return;
    }
    if (rowChunks <= 1) {
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            float m[kBlock];
            int64_t e[kBlock];
            reduceBlockProdSliced(kernels, src + (o * reduced * inner) + c0, reduced, inner, width, sliceRows, m, e);
            for (size_t c = 0; c < width; ++c) {
                m[c] = toFloat(WideScaledProd{.m = m[c], .e = e[c]});
            }
            finalizeStore(m, width, Algorithm::ReduceProd, reduced, dst + (o * inner) + c0);
        });
        return;
    }

    // The exponents are copied (std::memcpy) into and out of the float buffer.
    float* exponents = partials + (rowChunks * outer * inner);
    parallel.parallel_for3d(rowChunks, outer, blocks, [&](size_t t, size_t o, size_t b) {
        const size_t r0 = reduced * t / rowChunks;
        const size_t r1 = reduced * (t + 1) / rowChunks;
        const size_t c0 = b * kBlock;
        const size_t width = std::min(kBlock, inner - c0);
        const size_t offset = (((t * outer) + o) * inner) + c0;
        const ov::float16* chunk = src + (((o * reduced) + r0) * inner) + c0;
        float* chunkExponents = exponents + (offset * kProdExponentFloats);
        if (r1 - r0 <= prodSliceRows(inner, sliceRows)) {
            int32_t e[kBlock];
            kernels.scaled(chunk, r1 - r0, inner, width, partials + offset, e);
            storeExponents(e, width, chunkExponents);
        } else {
            int64_t e[kBlock];
            reduceBlockProdSliced(kernels, chunk, r1 - r0, inner, width, sliceRows, partials + offset, e);
            storeExponents(e, width, chunkExponents);
        }
    });
    parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
        const size_t c0 = b * kBlock;
        const size_t width = std::min(kBlock, inner - c0);
        WideScaledProd acc[kBlock];
        for (size_t t = 0; t < rowChunks; ++t) {
            const size_t offset = (((t * outer) + o) * inner) + c0;
            int64_t e[kBlock];
            std::memcpy(e, exponents + (offset * kProdExponentFloats), width * sizeof(int64_t));
            for (size_t c = 0; c < width; ++c) {
                const WideScaledProd partial{.m = partials[offset + c], .e = e[c]};
                acc[c] = t == 0 ? partial : multiply(acc[c], partial);
            }
        }
        float res[kBlock];
        for (size_t c = 0; c < width; ++c) {
            res[c] = toFloat(acc[c]);
        }
        finalizeStore(res, width, Algorithm::ReduceProd, reduced, dst + (o * inner) + c0);
    });
}

template <Accumulation A>
void reduceF16Impl(const ov::float16* src,
                   ov::float16* dst,
                   const ReduceF16Dims& dims,
                   Algorithm algorithm,
                   size_t rowChunks,
                   float* partials,
                   const CpuParallel& parallel,
                   const RunKernels<A>& kernels) {
    const size_t outer = dims.outer;
    const size_t reduced = dims.reduced;
    const size_t inner = dims.inner;
    const size_t blocks = (inner + kBlock - 1) / kBlock;

    if (rowChunks <= 1 && inner == 1) {
        // One task per tile of rows, one kernel call per tile (the rows are reduced inline): the task overhead is paid
        // per tile instead of per row. A tile never leaves fewer tasks than threads.
        const auto threads = static_cast<size_t>(std::max(1, parallel.get_num_threads()));
        const size_t tile =
            std::max<size_t>(1, std::min(kRowTileElements / std::max<size_t>(reduced, 1), outer / threads));
        const bool mean = algorithm == Algorithm::ReduceMean;
        parallel.parallel_for((outer + tile - 1) / tile, [&](size_t t) {
            const size_t o0 = t * tile;
            kernels.rows(src + (o0 * reduced), reduced, std::min(tile, outer - o0), dst + o0, mean);
        });
        return;
    }
    if (rowChunks <= 1) {
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            float acc[kBlock];
            reduceBlock<A>(src + (o * reduced * inner) + c0, reduced, inner, width, acc);
            finalizeStore(acc, width, algorithm, reduced, dst + (o * inner) + c0);
        });
        return;
    }

    if constexpr (A != Accumulation::SquareSum) {
        // ReduceSum, ReduceMean and ReduceL1: each chunk of rows is reduced into its own partial results, kept in f64
        // (kF64Floats floats of `partials` each, copied with std::memcpy): an f32 copy of the f64 sum of a contiguous
        // run would round it (2^24 + 1 to 2^24). The partial results are added in f64 in the order of the chunks: the
        // result only depends on rowChunks. What is exact: the f64 additions of f32 partials (the lane partials of a
        // run, the channel accumulators of a chunk) while the sum of their absolute values stays below 2^29 (multiples
        // of 2^-24, see sumRunPair), so the result is rounded once to f16; the f32 partials themselves are rounded f32
        // sums of the values of their lane or channel.
        parallel.parallel_for3d(rowChunks, outer, blocks, [&](size_t t, size_t o, size_t b) {
            const size_t r0 = reduced * t / rowChunks;
            const size_t r1 = reduced * (t + 1) / rowChunks;
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            const ov::float16* chunk = src + (((o * reduced) + r0) * inner) + c0;
            double wide[kBlock];
            if (inner == 1) {
                wide[0] = kernels.run(chunk, r1 - r0);
            } else {
                float acc[kBlock];
                reduceBlock<A>(chunk, r1 - r0, inner, width, acc);
                std::copy_n(acc, width, wide);
            }
            std::memcpy(partials + (((((t * outer) + o) * inner) + c0) * kF64Floats), wide, width * sizeof(double));
        });
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            double acc[kBlock];
            std::memcpy(acc, partials + (((o * inner) + c0) * kF64Floats), width * sizeof(double));
            for (size_t t = 1; t < rowChunks; ++t) {
                double partial[kBlock];
                std::memcpy(partial,
                            partials + (((((t * outer) + o) * inner) + c0) * kF64Floats),
                            width * sizeof(double));
                for (size_t c = 0; c < width; ++c) {
                    acc[c] += partial[c];
                }
            }
            finalizeStoreF64(acc, width, algorithm == Algorithm::ReduceMean, reduced, dst + (o * inner) + c0);
        });
    } else {
        // ReduceL2: each chunk of rows is reduced into its own f32 partial results, then the partial results are
        // combined in the order of the chunks: the result only depends on rowChunks (non-negative terms, see
        // squareSumLanes).
        parallel.parallel_for3d(rowChunks, outer, blocks, [&](size_t t, size_t o, size_t b) {
            const size_t r0 = reduced * t / rowChunks;
            const size_t r1 = reduced * (t + 1) / rowChunks;
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            const ov::float16* chunk = src + (((o * reduced) + r0) * inner) + c0;
            float* out = partials + (((t * outer) + o) * inner) + c0;
            if (inner == 1) {
                out[0] = kernels.run(chunk, r1 - r0);
            } else {
                reduceBlock<A>(chunk, r1 - r0, inner, width, out);
            }
        });
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            float acc[kBlock];
            std::copy_n(partials + (o * inner) + c0, width, acc);
            for (size_t t = 1; t < rowChunks; ++t) {
                const float* partial = partials + (((t * outer) + o) * inner) + c0;
                for (size_t c = 0; c < width; ++c) {
                    acc[c] += partial[c];
                }
            }
            finalizeStore(acc, width, algorithm, reduced, dst + (o * inner) + c0);
        });
    }
}

// An f16 ReduceL1 or ReduceL2 reaches the node on AArch64 when isReduceF16SupportedOperation holds; the others are
// decomposed (ReduceL1Decomposition, DecomposeReduceL2F16).
bool isSupportedAlgorithm(Algorithm algorithm) {
    return algorithm == Algorithm::ReduceSum || algorithm == Algorithm::ReduceMean ||
           algorithm == Algorithm::ReduceProd || algorithm == Algorithm::ReduceL1 || algorithm == Algorithm::ReduceL2;
}

// Dense layout without inner blocks (ncsp, nspc or another permutation of the axes).
bool isPermutedLayout(const MemoryDesc& desc) {
    if ((desc.getType() & MemoryDescType::Blocked) == 0U) {
        return false;
    }
    const auto* blocked = desc.as<BlockedMemoryDesc>();
    return blocked->getOrder().size() == desc.getShape().getRank();
}

bool hasDenseStrides(const BlockedMemoryDesc& desc) {
    const auto& order = desc.getOrder();
    const auto& blockDims = desc.getBlockDims();
    const auto& strides = desc.getStrides();
    size_t expected = 1;
    for (size_t i = order.size(); i-- > 0;) {
        if (blockDims[i] != 1 && strides[i] != expected) {
            return false;
        }
        expected *= blockDims[i];
    }
    return true;
}

// The single dispatch point of the conversions (one per reduceF16 call).
void reduceF16WithKernels(const ov::float16* src,
                          ov::float16* dst,
                          const ReduceF16Dims& dims,
                          Algorithm algorithm,
                          size_t rowChunks,
                          float* partials,
                          const CpuParallel& parallel,
                          Conversion conversion) {
    switch (algorithm) {
    case Algorithm::ReduceSum:
    case Algorithm::ReduceMean:
        reduceF16Impl<Accumulation::Sum>(src,
                                         dst,
                                         dims,
                                         algorithm,
                                         rowChunks,
                                         partials,
                                         parallel,
                                         runKernels<Accumulation::Sum>(conversion));
        break;
    case Algorithm::ReduceProd:
        reduceF16Prod(src, dst, dims, rowChunks, partials, parallel, prodKernels(conversion));
        break;
    case Algorithm::ReduceL1:
        reduceF16Impl<Accumulation::AbsSum>(src,
                                            dst,
                                            dims,
                                            algorithm,
                                            rowChunks,
                                            partials,
                                            parallel,
                                            runKernels<Accumulation::AbsSum>(conversion));
        break;
    case Algorithm::ReduceL2:
        reduceF16Impl<Accumulation::SquareSum>(src,
                                               dst,
                                               dims,
                                               algorithm,
                                               rowChunks,
                                               partials,
                                               parallel,
                                               runKernels<Accumulation::SquareSum>(conversion));
        break;
    default:
        OPENVINO_THROW("Unsupported f16 reduction: ", static_cast<int>(algorithm));
    }
}

}  // namespace

bool mergeReduceF16Axes(const VectorDims& srcDims,
                        const VectorDims& srcOrder,
                        const VectorDims& dstDims,
                        const VectorDims& dstOrder,
                        const std::vector<int>& axes,
                        bool keepDims,
                        ReduceF16Dims& dims) {
    const size_t rank = srcDims.size();
    if (srcOrder.size() != rank || dstOrder.size() != dstDims.size()) {
        return false;
    }
    std::vector<bool> isReduced(rank, false);
    for (const int axis : axes) {
        if (axis < 0 || std::cmp_greater_equal(axis, rank)) {
            return false;
        }
        isReduced[axis] = true;
    }

    // The source axes in memory order, without the axes of size 1.
    ReduceF16Dims merged;
    enum class Part : uint8_t { Outer, Reduced, Inner } part = Part::Outer;
    std::vector<size_t> keptAxes;
    for (const size_t axis : srcOrder) {
        if (axis >= rank) {
            return false;
        }
        const size_t dim = srcDims[axis];
        if (dim == 1) {
            continue;
        }
        if (isReduced[axis]) {
            if (part == Part::Inner) {
                return false;  // a second run of reduced axes
            }
            part = Part::Reduced;
            merged.reduced *= dim;
        } else {
            if (part == Part::Reduced) {
                part = Part::Inner;
            }
            (part == Part::Outer ? merged.outer : merged.inner) *= dim;
            keptAxes.push_back(axis);
        }
    }

    // The destination keeps the non-reduced axes in the same memory order.
    std::vector<size_t> dstAxes;
    for (const size_t axis : keptAxes) {
        size_t dstAxis = axis;
        if (!keepDims) {
            dstAxis -= static_cast<size_t>(
                std::count(isReduced.begin(), isReduced.begin() + static_cast<std::ptrdiff_t>(axis), true));
        }
        dstAxes.push_back(dstAxis);
    }
    std::vector<size_t> dstKeptAxes;
    for (const size_t axis : dstOrder) {
        if (axis >= dstDims.size()) {
            return false;
        }
        if (dstDims[axis] != 1) {
            dstKeptAxes.push_back(axis);
        }
    }
    if (dstAxes != dstKeptAxes) {
        return false;
    }

    dims = merged;
    return true;
}

size_t reduceF16PartialsSize(const ReduceF16Dims& dims, Algorithm algorithm, size_t rowChunks) {
    if (rowChunks <= 1) {
        return 0;
    }
    // ReduceProd keeps an f32 mantissa and an int64 exponent per partial product, ReduceSum, ReduceMean and ReduceL1
    // an f64 partial result, ReduceL2 an f32 one
    size_t perPartial = kF64Floats;
    if (algorithm == Algorithm::ReduceProd) {
        perPartial = 1 + kProdExponentFloats;
    } else if (algorithm == Algorithm::ReduceL2) {
        perPartial = 1;
    }
    return perPartial * rowChunks * dims.outer * dims.inner;
}

namespace reduce_f16_detail {

ScaledProduct multiplyScaledProducts(const ScaledProduct& a, const ScaledProduct& b) {
    return multiply(a, b);
}

float scaledProductToFloat(const ScaledProduct& s) {
    return toFloat(s);
}

bool isConversionSupported(Conversion conversion) {
    switch (conversion) {
    case Conversion::Fcvtl:
        return true;
    case Conversion::Fmlal:
        return hasFhm();
    }
    return false;
}

void reduceF16WithConversion(const ov::float16* src,
                             ov::float16* dst,
                             const ReduceF16Dims& dims,
                             Algorithm algorithm,
                             size_t rowChunks,
                             float* partials,
                             const CpuParallel& parallel,
                             Conversion conversion) {
    OPENVINO_ASSERT(isConversionSupported(conversion),
                    "The f16 reduction conversion ",
                    static_cast<int>(conversion),
                    " is not supported here");
    reduceF16WithKernels(src, dst, dims, algorithm, rowChunks, partials, parallel, conversion);
}

void reduceContiguousRows(Conversion conversion,
                          const ov::float16* src,
                          size_t len,
                          size_t rows,
                          Algorithm algorithm,
                          ov::float16* dst) {
    OPENVINO_ASSERT(isConversionSupported(conversion),
                    "The f16 reduction conversion ",
                    static_cast<int>(conversion),
                    " is not supported here");
    const bool mean = algorithm == Algorithm::ReduceMean;
    switch (algorithm) {
    case Algorithm::ReduceSum:
    case Algorithm::ReduceMean:
        runKernels<Accumulation::Sum>(conversion).rows(src, len, rows, dst, mean);
        break;
    case Algorithm::ReduceL1:
        runKernels<Accumulation::AbsSum>(conversion).rows(src, len, rows, dst, mean);
        break;
    case Algorithm::ReduceL2:
        runKernels<Accumulation::SquareSum>(conversion).rows(src, len, rows, dst, mean);
        break;
    case Algorithm::ReduceProd:
        prodKernels(conversion).rows(src, len, rows, dst);
        break;
    default:
        OPENVINO_THROW("Unsupported f16 reduction of contiguous rows: ", static_cast<int>(algorithm));
    }
}

void reduceProdWithShortSlices(const ov::float16* src,
                               ov::float16* dst,
                               const ReduceF16Dims& dims,
                               size_t rowChunks,
                               float* partials,
                               const CpuParallel& parallel,
                               Conversion conversion) {
    OPENVINO_ASSERT(isConversionSupported(conversion),
                    "The f16 reduction conversion ",
                    static_cast<int>(conversion),
                    " is not supported here");
    reduceF16Prod(src, dst, dims, rowChunks, partials, parallel, prodKernels(conversion), kShortProdSliceRows);
}

}  // namespace reduce_f16_detail

size_t reduceF16RowChunks(const ReduceF16Dims& dims, size_t threads) {
    const size_t blocks = (dims.inner + kBlock - 1) / kBlock;
    if (threads <= 1 || dims.outer * blocks >= threads) {
        return 1;
    }
    const size_t elements = dims.outer * dims.reduced * dims.inner;
    return std::max<size_t>(1, std::min({threads, dims.reduced, elements / kMinChunkElements}));
}

void reduceF16(const ov::float16* src,
               ov::float16* dst,
               const ReduceF16Dims& dims,
               Algorithm algorithm,
               size_t rowChunks,
               float* partials,
               const CpuParallel& parallel) {
    reduceF16WithKernels(src, dst, dims, algorithm, rowChunks, partials, parallel, selectConversion());
}

AArch64ReduceF16Executor::AArch64ReduceF16Executor(ExecutorContext::CPtr context)
    : ReduceExecutor(std::move(context)) {}

bool AArch64ReduceF16Executor::init(const ReduceAttrs& reduceAttrs,
                                    const std::vector<MemoryDescPtr>& srcDescs,
                                    const std::vector<MemoryDescPtr>& dstDescs,
                                    [[maybe_unused]] const dnnl::primitive_attr& attr) {
    if (!AArch64ReduceF16ExecutorBuilder().isSupported(reduceAttrs, srcDescs, dstDescs)) {
        return false;
    }
    const auto* src = srcDescs[0]->as<BlockedMemoryDesc>();
    const auto* dst = dstDescs[0]->as<BlockedMemoryDesc>();
    if (!srcDescs[0]->isDefined() || !dstDescs[0]->isDefined() || !hasDenseStrides(*src) || !hasDenseStrides(*dst)) {
        DEBUG_LOG("The f16 reduction needs dense source and destination tensors");
        return false;
    }
    if (!mergeReduceF16Axes(srcDescs[0]->getShape().getStaticDims(),
                            src->getOrder(),
                            dstDescs[0]->getShape().getStaticDims(),
                            dst->getOrder(),
                            reduceAttrs.axes,
                            reduceAttrs.keepDims,
                            dims)) {
        return false;
    }
    this->reduceAttrs = reduceAttrs;
    rowChunks = reduceF16RowChunks(dims, static_cast<size_t>(CpuParallel::get_num_worker_threads()));
    partials.resize(reduceF16PartialsSize(dims, reduceAttrs.operation, rowChunks));
    return true;
}

void AArch64ReduceF16Executor::exec(const std::vector<MemoryCPtr>& src,
                                    const std::vector<MemoryPtr>& dst,
                                    [[maybe_unused]] const void* post_ops_data_) {
    reduceF16(src[0]->getDataAs<const ov::float16>(),
              dst[0]->getDataAs<ov::float16>(),
              dims,
              reduceAttrs.operation,
              rowChunks,
              partials.data(),
              *context->getCpuParallel());
}

bool AArch64ReduceF16ExecutorBuilder::isSupported(const ReduceAttrs& reduceAttrs,
                                                  const std::vector<MemoryDescPtr>& srcDescs,
                                                  const std::vector<MemoryDescPtr>& dstDescs) const {
    if (!isSupportedAlgorithm(reduceAttrs.operation)) {
        DEBUG_LOG("The f16 reduction does not support the algorithm ", static_cast<int>(reduceAttrs.operation));
        return false;
    }
    if (srcDescs[0]->getPrecision() != ov::element::f16 || dstDescs[0]->getPrecision() != ov::element::f16) {
        DEBUG_LOG("The f16 reduction needs f16 source and destination tensors");
        return false;
    }
    if (!isPermutedLayout(*srcDescs[0]) || !isPermutedLayout(*dstDescs[0])) {
        DEBUG_LOG("The f16 reduction needs layouts without inner blocks");
        return false;
    }
    ReduceF16Dims dims;
    if (!mergeReduceF16Axes(srcDescs[0]->getShape().getMaxDims(),
                            srcDescs[0]->as<BlockedMemoryDesc>()->getOrder(),
                            dstDescs[0]->getShape().getMaxDims(),
                            dstDescs[0]->as<BlockedMemoryDesc>()->getOrder(),
                            reduceAttrs.axes,
                            reduceAttrs.keepDims,
                            dims)) {
        DEBUG_LOG("The reduced axes are not adjacent in memory");
        return false;
    }
    return true;
}

ReduceExecutorPtr AArch64ReduceF16ExecutorBuilder::makeExecutor(ExecutorContext::CPtr context) const {
    return std::make_shared<AArch64ReduceF16Executor>(std::move(context));
}

bool isReduceF16SupportedOperation(const std::shared_ptr<const ov::Node>& op) {
#if defined(OV_CPU_WITH_ACL)
    // The Reduce node creates its executors only with ACL (Reduce::initSupportedPrimitiveDescriptors), with the same
    // algorithm, normalized axes, scalar-as-[1] shapes and layouts as below.
    Algorithm algorithm = Algorithm::Default;
    if (ov::is_type<ov::op::v1::ReduceSum>(op)) {
        algorithm = Algorithm::ReduceSum;
    } else if (ov::is_type<ov::op::v1::ReduceMean>(op)) {
        algorithm = Algorithm::ReduceMean;
    } else if (ov::is_type<ov::op::v1::ReduceProd>(op)) {
        algorithm = Algorithm::ReduceProd;
    } else if (ov::is_type<ov::op::v4::ReduceL1>(op)) {
        algorithm = Algorithm::ReduceL1;
    } else if (ov::is_type<ov::op::v4::ReduceL2>(op)) {
        algorithm = Algorithm::ReduceL2;
    } else {
        return false;
    }
    const auto reduce = ov::as_type_ptr<const ov::op::util::ArithmeticReductionKeepDims>(op);
    const auto axes = ov::as_type_ptr<const ov::op::v0::Constant>(op->get_input_node_shared_ptr(1));
    if (!reduce || !axes || op->get_input_element_type(0) != ov::element::f16 ||
        op->get_output_element_type(0) != ov::element::f16) {
        return false;
    }
    const auto& srcPartialShape = op->get_input_partial_shape(0);
    const auto& dstPartialShape = op->get_output_partial_shape(0);
    if (srcPartialShape.rank().is_dynamic() || dstPartialShape.rank().is_dynamic()) {
        return false;
    }
    const Shape srcShape(srcPartialShape.rank().get_length() == 0 ? ov::PartialShape{1} : srcPartialShape);
    const Shape dstShape(dstPartialShape.rank().get_length() == 0 ? ov::PartialShape{1} : dstPartialShape);
    if (srcShape.isStatic() && srcShape.hasZeroDims()) {
        return false;  // the node takes the reference implementation for an empty input
    }

    ReduceAttrs attrs;
    attrs.operation = algorithm;
    attrs.keepDims = reduce->get_keep_dims();
    attrs.axes = axes->cast_vector<int>();
    for (auto& axis : attrs.axes) {
        if (axis < 0) {
            axis += static_cast<int>(srcShape.getRank());
        }
    }

    // Every layout: the graph picks the descriptor that matches the parent layout, and one the executor rejected would
    // run on f32 tensors behind a converting Reorder.
    const auto& creators = BlockedDescCreator::getCommonCreators();
    const AArch64ReduceF16ExecutorBuilder builder;
    const std::array<LayoutType, 2> layouts{LayoutType::nspc, LayoutType::ncsp};
    return std::ranges::all_of(layouts, [&](LayoutType layout) {
        const std::vector<MemoryDescPtr> srcDescs{creators.at(layout)->createSharedDesc(ov::element::f16, srcShape)};
        const std::vector<MemoryDescPtr> dstDescs{creators.at(layout)->createSharedDesc(ov::element::f16, dstShape)};
        return builder.isSupported(attrs, srcDescs, dstDescs);
    });
#else
    return false;
#endif
}

}  // namespace ov::intel_cpu
