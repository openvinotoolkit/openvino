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
#include "utils/cpp/bit_cast.hpp"
#include "utils/debug_capabilities.h"

// Only baseline ARMv8.0 Advanced SIMD intrinsics are used: the f16 <-> f32 conversions (FCVTL, FCVTL2, FCVTN) and f32
// arithmetic. The f16 arithmetic intrinsics (ARMv8.2-A FP16) are not used, so this file needs no specific -march.

namespace ov::intel_cpu {

namespace {

// Additive accumulation of the converted values: ReduceSum and ReduceMean add them, ReduceL1 adds their absolute values
// and ReduceL2 adds their squares. ReduceProd multiplies them as scaled products (reduceF16Prod).
enum class Accumulation : uint8_t { Sum, AbsSum, SquareSum };

// Output channels reduced by one task: 8 float32x4_t accumulators, 8 independent dependency chains.
constexpr size_t kBlock = 32;

// Smallest number of input elements worth a parallel task when the reduced axis is split (a few KB of f16).
constexpr size_t kMinChunkElements = 2048;

// floats of the `partials` buffer per f64 partial result of a chunk of rows (ReduceSum, ReduceMean)
constexpr size_t kF64Floats = sizeof(double) / sizeof(float);

template <Accumulation A>
constexpr float identity() {
    return 0.0F;
}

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

// f32, or f64 for the tail of a contiguous run of ReduceSum and ReduceMean (see reduceRun)
template <Accumulation A, typename T>
inline T step(T acc, T x) {
    if constexpr (A == Accumulation::Sum) {
        return acc + x;
    } else if constexpr (A == Accumulation::AbsSum) {
        return acc + std::fabs(x);
    } else {
        return std::fma(x, x, acc);
    }
}

// Combines two partial results (of disjoint sets of values).
template <Accumulation A>
inline float32x4_t combine(float32x4_t a, float32x4_t b) {
    return vaddq_f32(a, b);
}

template <Accumulation A>
inline float combine(float a, float b) {
    return a + b;
}

template <Accumulation A>
inline float horizontal(float32x4_t v) {
    return vaddvq_f32(v);
}

// The kernels address the values as ov::float16 and load and store their bits as uint16_t (vld1q_u16, bit_cast):
// ov::float16 holds only its IEEE binary16 bits, converted to float16_t by value for the conversions to f32.
static_assert(std::is_standard_layout_v<ov::float16> && sizeof(ov::float16) == sizeof(uint16_t));

inline float16x8_t load8(const ov::float16* p) {
    return vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(p)));
}

inline float32x4_t load4(const ov::float16* p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(p))));
}

inline float f16ToF32(uint16_t bits) {
    return static_cast<float>(bit_cast<float16_t>(bits));
}

// ReduceProd accumulates scaled products m * 2^e: a mantissa m (f32) and an integer exponent e (int32 in the kernels,
// int64 across slices and row chunks). The renormalization moves the exponent of m beyond kProdMantissaExponent into e
// (|m| in [2^20, 2^21)); it runs every kProdRenormInterval multiplications (see below), so the partial products do not
// overflow or underflow, whatever way the values are grouped (into lanes, accumulators or chunks of rows): as with an
// exact product, the grouping only changes the f32 roundings, never the range of the result. The scaling by a power of
// two is exact: each multiplication rounds once, as a plain f32 product. Zero, inf and NaN mantissas are kept as they
// are and propagate with the IEEE semantics (0 * inf gives NaN). The exponents add exactly; the product is m * 2^e,
// rounded to f32 (inf above the f32 range, 0 below), then to f16.
//
// The kernels keep int32 exponents. A renormalization after k factors moves e by at most 24k (see below), the identity
// starts at -20 and a merge of two partial products adds at most 21, so a partial product of n values of one kernel
// call (with the identities and merges of its 32 lanes) has |e| < 24n + 2^11. A kernel call reduces at most
// kProdSliceRows rows (6 * 2^18; 32 times as many values, as rows of 32 values, for a contiguous run): |e| < 2^31, no
// int32 overflow. Longer reductions are split into slices of kProdSliceRows rows; the accumulators carry over from
// slice to slice, only their exponents are moved into int64 (WideScaledProd) between the slices, and the partial
// products of the chunks of rows are merged in int64: the mantissas and the exponents are exactly the ones of one
// unsplit call. Only the conversion of an int64 exponent clamps it (to the int range of ldexp).
struct ScaledProd4 {
    float32x4_t m;
    int32x4_t e;
};

struct ScaledProd {
    float m;
    int32_t e;
};

using WideScaledProd = reduce_f16_detail::ScaledProduct;

constexpr uint32_t kF32ExpMask = 0xFFU;
constexpr int32_t kF32ExpBias = 127;
constexpr int kF32MantissaBits = 23;
constexpr uint32_t kF32SignMantissaMask = 0x807FFFFFU;

// Renormalizing after every multiplication is not needed. A nonzero f16 value x satisfies 2^-24 <= |x| < 2^16, so from
// |m| in [2^20, 2^21), k <= kProdRenormInterval = 6 multiplications give |m| in [2^(20 - 24k), 2^(21 + 16k)) =
// [2^-124, 2^117), inside the f32 normal range [2^-126, 2^128). No product overflows or underflows and all of them are
// normal, so the products are bitwise the ones of a renormalization after every multiplication (the scaling by a power
// of two is exact); zero, inf and NaN propagate as before. 7 multiplications are not safe with any range [2^b,
// 2^(b+1)): no overflow needs b + 1 + 7 * 16 <= 128 (b <= 15), no underflow needs b - 7 * 24 >= -126 (b >= 42). The
// identity is 2^20 * 2^-20, so the accumulators start in the range; two renormalized partial products multiply to
// [2^40, 2^42), normal too. The partial products are renormalized before they are combined and before the final ldexp.
constexpr int32_t kProdMantissaExponent = 20;
constexpr size_t kProdRenormInterval = 6;
// rows reduced by one kernel call, a multiple of kProdRenormInterval: the slices end on a renormalization. Slicing
// costs time (up to 1.3x on reductions of a few thousand rows with 16 threads on Graviton4), so the slices are as long
// as the int32 bound allows: slicing only starts beyond 1.5 million rows.
constexpr size_t kProdSliceRows = kProdRenormInterval * (size_t{1} << 18U);
static_assert(kProdSliceRows % kProdRenormInterval == 0);
// the exponent bound of one kernel call (|e| < 24n + 2^11, n = kBlock * kProdSliceRows values at most) fits in int32
static_assert((24 * kBlock * kProdSliceRows) + (1U << 11U) <= static_cast<size_t>(std::numeric_limits<int32_t>::max()));
// floats of the `partials` buffer per int64 exponent
constexpr size_t kProdExponentFloats = sizeof(int64_t) / sizeof(float);
constexpr int32_t kProdMantissaField = kF32ExpBias + kProdMantissaExponent;
constexpr uint32_t kProdMantissaBits = static_cast<uint32_t>(kProdMantissaField) << kF32MantissaBits;
constexpr float kProdIdentityMantissa = 1048576.0F;  // 2^20
static_assert(kProdIdentityMantissa == static_cast<float>(1 << kProdMantissaExponent));

// m * 2^e with the exponent of m beyond kProdMantissaExponent (when m is finite and nonzero) moved into e.
inline ScaledProd4 renormalize(float32x4_t m, int32x4_t e) {
    const uint32x4_t bits = vreinterpretq_u32_f32(m);
    const uint32x4_t field = vandq_u32(vshrq_n_u32(bits, kF32MantissaBits), vdupq_n_u32(kF32ExpMask));
    const uint32x4_t finiteNonzero = vbicq_u32(vtstq_u32(field, field), vceqq_u32(field, vdupq_n_u32(kF32ExpMask)));
    const int32x4_t shift = vsubq_s32(vreinterpretq_s32_u32(field), vdupq_n_s32(kProdMantissaField));
    const uint32x4_t scaled =
        vorrq_u32(vandq_u32(bits, vdupq_n_u32(kF32SignMantissaMask)), vdupq_n_u32(kProdMantissaBits));
    return {vreinterpretq_f32_u32(vbslq_u32(finiteNonzero, scaled, bits)),
            vaddq_s32(e, vandq_s32(shift, vreinterpretq_s32_u32(finiteNonzero)))};
}

template <typename Prod>
inline Prod renormalizeScalar(float m, decltype(Prod::e) e) {
    const auto bits = bit_cast<uint32_t>(m);
    const uint32_t field = (bits >> kF32MantissaBits) & kF32ExpMask;
    if (field == 0 || field == kF32ExpMask) {
        return {m, e};
    }
    return {bit_cast<float>((bits & kF32SignMantissaMask) | kProdMantissaBits),
            e + (static_cast<int32_t>(field) - kProdMantissaField)};
}

inline ScaledProd renormalize(float m, int32_t e) {
    return renormalizeScalar<ScaledProd>(m, e);
}

inline WideScaledProd renormalize(float m, int64_t e) {
    return renormalizeScalar<WideScaledProd>(m, e);
}

inline ScaledProd4 renormalize(const ScaledProd4& a) {
    return renormalize(a.m, a.e);
}

inline ScaledProd renormalize(const ScaledProd& a) {
    return renormalize(a.m, a.e);
}

// m * x without renormalization (at most kProdRenormInterval times in a row).
inline ScaledProd4 multiplyRaw(const ScaledProd4& a, float32x4_t x) {
    return {vmulq_f32(a.m, x), a.e};
}

inline ScaledProd multiplyRaw(const ScaledProd& a, float x) {
    return {a.m * x, a.e};
}

inline ScaledProd4 scaledProdIdentity4() {
    return {vdupq_n_f32(kProdIdentityMantissa), vdupq_n_s32(-kProdMantissaExponent)};
}

// The sum of the exponents does not overflow (see kProdSliceRows): vqaddq_s32 is the exact sum, and keeps clang from
// reassociating the exponent sums of the merges of reduceRunProd (with vaddq_s32, 4 more callee-saved registers).
inline ScaledProd4 multiply(const ScaledProd4& a, const ScaledProd4& b) {
    return renormalize(vmulq_f32(a.m, b.m), vqaddq_s32(a.e, b.e));
}

inline ScaledProd multiply(const ScaledProd& a, const ScaledProd& b) {
    return renormalize(a.m * b.m, a.e + b.e);
}

inline WideScaledProd multiply(const WideScaledProd& a, const WideScaledProd& b) {
    return renormalize(a.m * b.m, a.e + b.e);
}

inline ScaledProd lane(const ScaledProd4& v, int i) {
    alignas(16) float m[4];
    alignas(16) int32_t e[4];
    vst1q_f32(m, v.m);
    vst1q_s32(e, v.e);
    return {m[i], e[i]};
}

inline ScaledProd horizontal(const ScaledProd4& v) {
    return multiply(multiply(lane(v, 0), lane(v, 1)), multiply(lane(v, 2), lane(v, 3)));
}

// m * 2^e rounded to f32: inf above the f32 range, 0 (or a subnormal, below the f16 range) below it.
inline float toFloat(const ScaledProd& s) {
    return std::ldexp(s.m, s.e);
}

// The mantissa is renormalized (|m| < 2^21) or zero, inf or NaN, so clamping e to the int range keeps the result.
inline float toFloat(const WideScaledProd& s) {
    return std::ldexp(
        s.m,
        static_cast<int>(std::clamp<int64_t>(s.e, std::numeric_limits<int>::min(), std::numeric_limits<int>::max())));
}

// The accumulators start at 1, or with Resume at the scaled products (m[c], e[c]) left by the previous slice.
template <bool Resume, size_t N>
inline void initProd(ScaledProd4 (&acc)[N], [[maybe_unused]] const float* m, [[maybe_unused]] const int32_t* e) {
    if constexpr (Resume) {
        for (size_t k = 0; k < N; ++k) {
            acc[k] = {vld1q_f32(m + (4 * k)), vld1q_s32(e + (4 * k))};
        }
    } else {
        for (auto& a : acc) {
            a = scaledProdIdentity4();
        }
    }
}

// Reduces `len` contiguous values (inner == 1) into a scaled product. With Resume, the 8 accumulators start at the 32
// lanes (m[c], e[c]) of the previous slices (reduced as rows of 32 values by reduceColumnsProd<8>).
template <bool Resume>
ScaledProd reduceRunProd(const ov::float16* p, size_t len, const float* m, const int32_t* e) {
    ScaledProd4 acc[8];
    initProd<Resume>(acc, m, e);
    auto multiplyBlock = [&](size_t r) {
        for (size_t k = 0; k < 4; ++k) {
            const float16x8_t v = load8(p + r + (8 * k));
            acc[2 * k] = multiplyRaw(acc[2 * k], vcvt_f32_f16(vget_low_f16(v)));
            acc[(2 * k) + 1] = multiplyRaw(acc[(2 * k) + 1], vcvt_high_f32_f16(v));
        }
    };
    auto renormalizeAll = [&]() {
        for (auto& a : acc) {
            a = renormalize(a);
        }
    };
    size_t r = 0;
    for (; r + (32 * kProdRenormInterval) <= len;) {
        for (size_t s = 0; s < kProdRenormInterval; ++s, r += 32) {
            multiplyBlock(r);
        }
        renormalizeAll();
    }
    for (; r + 32 <= len; r += 32) {
        multiplyBlock(r);
    }
    renormalizeAll();
    for (size_t s = 1; r + 4 <= len; r += 4, ++s) {
        acc[0] = multiplyRaw(acc[0], load4(p + r));
        if (s % kProdRenormInterval == 0) {
            acc[0] = renormalize(acc[0]);
        }
    }
    acc[0] = renormalize(acc[0]);
    for (size_t k = 0; k < 4; ++k) {
        acc[k] = multiply(acc[k], acc[k + 4]);
    }
    ScaledProd res = horizontal(multiply(multiply(acc[0], acc[1]), multiply(acc[2], acc[3])));
    for (; r < len; ++r) {
        res = multiplyRaw(res, f16ToF32(bit_cast<uint16_t>(p[r])));  // fewer than 4 values
    }
    return renormalize(res);
}

// Reduces 4 * N adjacent channels over `rows` rows of `stride` elements into the scaled products (m[c], e[c]).
template <size_t N, bool Resume>
void reduceColumnsProd(const ov::float16* p, size_t rows, size_t stride, float* m, int32_t* e) {
    ScaledProd4 acc[N];
    initProd<Resume>(acc, m, e);
    auto multiplyRow = [&](const ov::float16* row) {
        if constexpr (N % 2 == 0) {
            for (size_t k = 0; k < N / 2; ++k) {
                const float16x8_t v = load8(row + (8 * k));
                acc[2 * k] = multiplyRaw(acc[2 * k], vcvt_f32_f16(vget_low_f16(v)));
                acc[(2 * k) + 1] = multiplyRaw(acc[(2 * k) + 1], vcvt_high_f32_f16(v));
            }
        } else {
            for (size_t k = 0; k < N; ++k) {
                acc[k] = multiplyRaw(acc[k], load4(row + (4 * k)));
            }
        }
    };
    auto renormalizeAll = [&]() {
        for (auto& a : acc) {
            a = renormalize(a);
        }
    };
    // The rows are addressed from p (p + r * stride, r < rows): no pointer beyond the last row is formed. The base of
    // each group of rows keeps the 6 multiplications between two renormalizations unrolled (clang).
    size_t r = 0;
    for (; r + kProdRenormInterval <= rows; r += kProdRenormInterval) {
        const ov::float16* group = p + (r * stride);
        for (size_t s = 0; s < kProdRenormInterval; ++s) {
            multiplyRow(group + (s * stride));
        }
        renormalizeAll();
    }
    for (; r < rows; ++r) {
        multiplyRow(p + (r * stride));
    }
    renormalizeAll();
    for (size_t k = 0; k < N; ++k) {
        vst1q_f32(m + (4 * k), acc[k].m);
        vst1q_s32(e + (4 * k), acc[k].e);
    }
}

// Reduces fewer than 4 adjacent channels into scaled products.
template <bool Resume>
void reduceColumnsScalarProd(const ov::float16* p, size_t rows, size_t stride, size_t width, float* m, int32_t* e) {
    constexpr ScaledProd identity{kProdIdentityMantissa, -kProdMantissaExponent};
    ScaledProd acc[3] = {identity, identity, identity};
    if constexpr (Resume) {
        for (size_t c = 0; c < width; ++c) {
            acc[c] = {m[c], e[c]};
        }
    }
    for (size_t r = 1; r <= rows; ++r) {
        const ov::float16* row = p + ((r - 1) * stride);
        for (size_t c = 0; c < width; ++c) {
            acc[c] = multiplyRaw(acc[c], f16ToF32(bit_cast<uint16_t>(row[c])));
            if (r % kProdRenormInterval == 0 || r == rows) {
                acc[c] = renormalize(acc[c]);
            }
        }
    }
    for (size_t c = 0; c < width; ++c) {
        m[c] = acc[c].m;
        e[c] = acc[c].e;
    }
}

// Reduces the channels [0, width) (width <= kBlock) of `rows` rows (rows <= kProdSliceRows, or rows <= kBlock *
// kProdSliceRows values when inner == 1) of `inner` elements into the scaled products (m[c], e[c]), c in [0, width).
template <bool Resume>
void reduceBlockProd(const ov::float16* src, size_t rows, size_t inner, size_t width, float* m, int32_t* e) {
    if (inner == 1) {
        const ScaledProd res = reduceRunProd<Resume>(src, rows, m, e);
        m[0] = res.m;
        e[0] = res.e;
        return;
    }
    size_t c = 0;
    if (c + 32 <= width) {
        reduceColumnsProd<8, Resume>(src + c, rows, inner, m + c, e + c);
        c += 32;
    }
    if (c + 16 <= width) {
        reduceColumnsProd<4, Resume>(src + c, rows, inner, m + c, e + c);
        c += 16;
    }
    if (c + 8 <= width) {
        reduceColumnsProd<2, Resume>(src + c, rows, inner, m + c, e + c);
        c += 8;
    }
    if (c + 4 <= width) {
        reduceColumnsProd<1, Resume>(src + c, rows, inner, m + c, e + c);
        c += 4;
    }
    if (c < width) {
        reduceColumnsScalarProd<Resume>(src + c, rows, inner, width - c, m + c, e + c);
    }
}

// Rows of `src` reduced by one kernel call (values when inner == 1).
template <size_t SliceRows>
constexpr size_t prodSliceRows(size_t inner) {
    return inner == 1 ? kBlock * SliceRows : SliceRows;
}

// As reduceBlockProd, for rows > prodSliceRows<SliceRows>(inner), with int64 exponents: the rows are reduced in slices
// of prodSliceRows<SliceRows>(inner) rows, the accumulators carry over from slice to slice (sliceM, sliceE) and the
// int32 exponents of each slice are moved into e. A contiguous run is reduced as rows of kBlock values (one lane each)
// except its last slice, which multiplies its lanes into one product.
template <size_t SliceRows>
void reduceBlockProdSliced(const ov::float16* src, size_t rows, size_t inner, size_t width, float* m, int64_t* e) {
    OPENVINO_DEBUG_ASSERT(rows > prodSliceRows<SliceRows>(inner),
                          "reduceBlockProdSliced expects more than one slice of rows");
    const bool run = inner == 1;
    // in values for a contiguous run (SliceRows rows of kBlock values), in rows of `inner` elements otherwise
    const size_t slice = prodSliceRows<SliceRows>(inner);
    const size_t outputs = run ? 1 : width;
    const size_t lanes = run ? kBlock : width;
    const size_t stride = run ? kBlock : inner;
    float sliceM[kBlock];
    int32_t sliceE[kBlock];
    std::fill_n(e, outputs, 0);
    auto fold = [&](size_t n) {
        for (size_t c = 0; c < n; ++c) {
            e[run ? 0 : c] += sliceE[c];
            sliceE[c] = 0;
        }
    };
    reduceBlockProd<false>(src, SliceRows, stride, lanes, sliceM, sliceE);
    fold(lanes);
    size_t r = slice;
    for (; rows - r > slice; r += slice) {
        reduceBlockProd<true>(src + (r * inner), SliceRows, stride, lanes, sliceM, sliceE);
        fold(lanes);
    }
    reduceBlockProd<true>(src + (r * inner), rows - r, inner, width, sliceM, sliceE);
    fold(outputs);
    std::copy_n(sliceM, outputs, m);
}

// The result of reduceRun: f64 for ReduceSum and ReduceMean, f32 for ReduceL1 and ReduceL2.
template <Accumulation A>
using Partial = std::conditional_t<A == Accumulation::Sum, double, float>;

// Reduces `len` contiguous values (inner == 1).
//
// ReduceSum and ReduceMean accumulate into 4 vectors (16 f32 lanes): in each block of 32 values, the 8 values at
// offsets [8k, 8k + 8) go to acc[k], the 4 low ones then the 4 high ones (lane (j / 8) * 4 + j % 4 for offset j). Each
// lane adds its values (about len / 16) in f32. The 16 lane partials and the last values (fewer than 4) are then
// added in f64: the f16 values are multiples of 2^-24, and so are the lane partials, so their f64 sum is exact while
// the sum of their absolute values stays below 2^29, always for 8192 values or fewer (|x| < 2^16). Lane partials of
// opposite signs then cancel exactly, whatever lanes the values fall into.
//
// ReduceL1 and ReduceL2 accumulate into 8 vectors (32 lanes) and add them in f32: their terms are non-negative, so
// nothing cancels and the f32 additions only add a relative error of about 2^-24, far below the f16 step.
//
// Always inlined: it runs once per output row, and GCC 13 outlines it (a call per row, measurable on short rows).
#if defined(__GNUC__)
#    define REDUCE_F16_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#    define REDUCE_F16_ALWAYS_INLINE inline
#endif
template <Accumulation A>
REDUCE_F16_ALWAYS_INLINE Partial<A> reduceRun(const ov::float16* p, size_t len) {
    if constexpr (A == Accumulation::Sum) {
        // Named accumulators, not an array: GCC would keep an array on the stack (stores, stack protector).
        float32x4_t acc0 = vdupq_n_f32(identity<A>());
        float32x4_t acc1 = acc0;
        float32x4_t acc2 = acc0;
        float32x4_t acc3 = acc0;
        size_t r = 0;
        for (; r + 32 <= len; r += 32) {
            const float16x8_t v0 = load8(p + r);
            const float16x8_t v1 = load8(p + r + 8);
            const float16x8_t v2 = load8(p + r + 16);
            const float16x8_t v3 = load8(p + r + 24);
            acc0 = step<A>(acc0, vcvt_f32_f16(vget_low_f16(v0)));
            acc1 = step<A>(acc1, vcvt_f32_f16(vget_low_f16(v1)));
            acc2 = step<A>(acc2, vcvt_f32_f16(vget_low_f16(v2)));
            acc3 = step<A>(acc3, vcvt_f32_f16(vget_low_f16(v3)));
            acc0 = step<A>(acc0, vcvt_high_f32_f16(v0));
            acc1 = step<A>(acc1, vcvt_high_f32_f16(v1));
            acc2 = step<A>(acc2, vcvt_high_f32_f16(v2));
            acc3 = step<A>(acc3, vcvt_high_f32_f16(v3));
        }
        for (; r + 4 <= len; r += 4) {
            acc0 = step<A>(acc0, load4(p + r));
        }
        const float64x2_t w0 = vaddq_f64(vcvt_f64_f32(vget_low_f32(acc0)), vcvt_f64_f32(vget_low_f32(acc2)));
        const float64x2_t w1 = vaddq_f64(vcvt_high_f64_f32(acc0), vcvt_high_f64_f32(acc2));
        const float64x2_t w2 = vaddq_f64(vcvt_f64_f32(vget_low_f32(acc1)), vcvt_f64_f32(vget_low_f32(acc3)));
        const float64x2_t w3 = vaddq_f64(vcvt_high_f64_f32(acc1), vcvt_high_f64_f32(acc3));
        double res = vaddvq_f64(vaddq_f64(vaddq_f64(w0, w2), vaddq_f64(w1, w3)));
        for (; r < len; ++r) {
            res = step<A>(res, static_cast<double>(f16ToF32(bit_cast<uint16_t>(p[r]))));
        }
        return res;
    } else {
        float32x4_t acc[8];
        for (auto& a : acc) {
            a = vdupq_n_f32(identity<A>());
        }
        size_t r = 0;
        for (; r + 32 <= len; r += 32) {
            for (size_t k = 0; k < 4; ++k) {
                const float16x8_t v = load8(p + r + (8 * k));
                acc[2 * k] = step<A>(acc[2 * k], vcvt_f32_f16(vget_low_f16(v)));
                acc[(2 * k) + 1] = step<A>(acc[(2 * k) + 1], vcvt_high_f32_f16(v));
            }
        }
        for (; r + 4 <= len; r += 4) {
            acc[0] = step<A>(acc[0], load4(p + r));
        }
        for (size_t k = 0; k < 4; ++k) {
            acc[k] = combine<A>(acc[k], acc[k + 4]);
        }
        float res = horizontal<A>(combine<A>(combine<A>(acc[0], acc[1]), combine<A>(acc[2], acc[3])));
        for (; r < len; ++r) {
            res = step<A>(res, f16ToF32(bit_cast<uint16_t>(p[r])));
        }
        return res;
    }
}
#undef REDUCE_F16_ALWAYS_INLINE

// Reduces 4 * N adjacent channels over `rows` rows of `stride` elements into out[0, 4 * N).
template <Accumulation A, size_t N>
void reduceColumns(const ov::float16* p, size_t rows, size_t stride, float* out) {
    float32x4_t acc[N];
    for (auto& a : acc) {
        a = vdupq_n_f32(identity<A>());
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
    float acc[3] = {identity<A>(), identity<A>(), identity<A>()};
    for (size_t r = 0; r < rows; ++r) {
        const ov::float16* row = p + (r * stride);
        for (size_t c = 0; c < width; ++c) {
            acc[c] = step<A>(acc[c], f16ToF32(bit_cast<uint16_t>(row[c])));
        }
    }
    std::copy_n(acc, width, out);
}

// Reduces the channels [0, width) (width <= kBlock) of `rows` rows of `inner` elements into out[0, width).
template <Accumulation A>
void reduceBlock(const ov::float16* src, size_t rows, size_t inner, size_t width, float* out) {
    if (inner == 1) {
        out[0] = static_cast<float>(reduceRun<A>(src, rows));
        return;
    }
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

// Applies the final operation of the reduction in f32 and rounds the results to f16 (round to nearest even, as the
// f32 -> f16 Reorder).
void finalizeStore(float* acc, size_t width, Algorithm algorithm, size_t reduced, ov::float16* dst) {
    if (algorithm == Algorithm::ReduceMean) {
        const auto divisor = static_cast<float>(reduced);
        for (size_t c = 0; c < width; ++c) {
            acc[c] /= divisor;
        }
    } else if (algorithm == Algorithm::ReduceL2) {
        for (size_t c = 0; c < width; ++c) {
            acc[c] = std::sqrt(acc[c]);
        }
    }
    size_t c = 0;
    for (; c + 4 <= width; c += 4) {
        vst1_u16(reinterpret_cast<uint16_t*>(dst + c), vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(acc + c))));
    }
    for (; c < width; ++c) {
        dst[c] = bit_cast<ov::float16>(static_cast<float16_t>(acc[c]));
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

// ReduceProd: as reduceF16Impl, with scaled products. With rowChunks > 1, `partials` holds the mantissas of the partial
// products of the chunks (rowChunks * outer * inner floats), followed by their exponents (as many int64 values).
template <size_t SliceRows = kProdSliceRows>
void reduceF16Prod(const ov::float16* src,
                   ov::float16* dst,
                   const ReduceF16Dims& dims,
                   Algorithm algorithm,
                   size_t rowChunks,
                   float* partials,
                   const CpuParallel& parallel) {
    static_assert(SliceRows > 0 && SliceRows <= kProdSliceRows && SliceRows % kProdRenormInterval == 0);
    const size_t outer = dims.outer;
    const size_t reduced = dims.reduced;
    const size_t inner = dims.inner;
    const size_t blocks = (inner + kBlock - 1) / kBlock;

    if (rowChunks <= 1 && reduced <= prodSliceRows<SliceRows>(inner)) {
        // kept separate from the sliced path below, so its code stays as before the slicing
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            float m[kBlock];
            int32_t e[kBlock];
            reduceBlockProd<false>(src + (o * reduced * inner) + c0, reduced, inner, width, m, e);
            for (size_t c = 0; c < width; ++c) {
                m[c] = toFloat(ScaledProd{m[c], e[c]});
            }
            finalizeStore(m, width, algorithm, reduced, dst + (o * inner) + c0);
        });
        return;
    }
    if (rowChunks <= 1) {
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            float m[kBlock];
            int64_t e[kBlock];
            reduceBlockProdSliced<SliceRows>(src + (o * reduced * inner) + c0, reduced, inner, width, m, e);
            for (size_t c = 0; c < width; ++c) {
                m[c] = toFloat(WideScaledProd{m[c], e[c]});
            }
            finalizeStore(m, width, algorithm, reduced, dst + (o * inner) + c0);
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
        if (r1 - r0 <= prodSliceRows<SliceRows>(inner)) {
            int32_t e[kBlock];
            reduceBlockProd<false>(chunk, r1 - r0, inner, width, partials + offset, e);
            storeExponents(e, width, chunkExponents);
        } else {
            int64_t e[kBlock];
            reduceBlockProdSliced<SliceRows>(chunk, r1 - r0, inner, width, partials + offset, e);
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
                const WideScaledProd partial{partials[offset + c], e[c]};
                acc[c] = t == 0 ? partial : multiply(acc[c], partial);
            }
        }
        float res[kBlock];
        for (size_t c = 0; c < width; ++c) {
            res[c] = toFloat(acc[c]);
        }
        finalizeStore(res, width, algorithm, reduced, dst + (o * inner) + c0);
    });
}

template <Accumulation A>
void reduceF16Impl(const ov::float16* src,
                   ov::float16* dst,
                   const ReduceF16Dims& dims,
                   Algorithm algorithm,
                   size_t rowChunks,
                   float* partials,
                   const CpuParallel& parallel) {
    const size_t outer = dims.outer;
    const size_t reduced = dims.reduced;
    const size_t inner = dims.inner;
    const size_t blocks = (inner + kBlock - 1) / kBlock;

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

    if constexpr (A == Accumulation::Sum) {
        // Each chunk of rows is reduced into its own partial results, kept in f64 (kF64Floats floats of `partials`
        // each, copied with std::memcpy): an f32 copy of the f64 sum of a contiguous run would round it (2^24 + 1 to
        // 2^24). The partial results are added in f64 in the order of the chunks: the result only depends on
        // rowChunks, and the sum is exact under the bound of reduceRun.
        parallel.parallel_for3d(rowChunks, outer, blocks, [&](size_t t, size_t o, size_t b) {
            const size_t r0 = reduced * t / rowChunks;
            const size_t r1 = reduced * (t + 1) / rowChunks;
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            const ov::float16* chunk = src + (((o * reduced) + r0) * inner) + c0;
            double wide[kBlock];
            if (inner == 1) {
                wide[0] = reduceRun<A>(chunk, r1 - r0);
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
            float res[kBlock];
            for (size_t c = 0; c < width; ++c) {
                res[c] = static_cast<float>(acc[c]);
            }
            finalizeStore(res, width, algorithm, reduced, dst + (o * inner) + c0);
        });
    } else {
        // Each chunk of rows is reduced into its own f32 partial results, then the partial results are combined in the
        // order of the chunks: the result only depends on rowChunks (non-negative terms, see reduceRun).
        parallel.parallel_for3d(rowChunks, outer, blocks, [&](size_t t, size_t o, size_t b) {
            const size_t r0 = reduced * t / rowChunks;
            const size_t r1 = reduced * (t + 1) / rowChunks;
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            reduceBlock<A>(src + (((o * reduced) + r0) * inner) + c0,
                           r1 - r0,
                           inner,
                           width,
                           partials + (((t * outer) + o) * inner) + c0);
        });
        parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
            const size_t c0 = b * kBlock;
            const size_t width = std::min(kBlock, inner - c0);
            float acc[kBlock];
            std::copy_n(partials + (o * inner) + c0, width, acc);
            for (size_t t = 1; t < rowChunks; ++t) {
                const float* partial = partials + (((t * outer) + o) * inner) + c0;
                for (size_t c = 0; c < width; ++c) {
                    acc[c] = combine<A>(acc[c], partial[c]);
                }
            }
            finalizeStore(acc, width, algorithm, reduced, dst + (o * inner) + c0);
        });
    }
}

// An f16 ReduceL2 reaches the node on AArch64 when isReduceF16SupportedOperation holds; the others are decomposed
// (DecomposeReduceL2F16). ReduceL1 is decomposed before the node (ReduceL1Decomposition); it is supported so that an
// f16 one reaching the node still accumulates in f32.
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
    // ReduceProd keeps an f32 mantissa and an int64 exponent per partial product, ReduceSum and ReduceMean an f64
    // partial result, ReduceL1 and ReduceL2 an f32 one
    size_t perPartial = 1;
    if (algorithm == Algorithm::ReduceProd) {
        perPartial = 1 + kProdExponentFloats;
    } else if (algorithm == Algorithm::ReduceSum || algorithm == Algorithm::ReduceMean) {
        perPartial = kF64Floats;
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

void reduceProdWithShortSlices(const ov::float16* src,
                               ov::float16* dst,
                               const ReduceF16Dims& dims,
                               size_t rowChunks,
                               float* partials,
                               const CpuParallel& parallel) {
    reduceF16Prod<kShortProdSliceRows>(src, dst, dims, Algorithm::ReduceProd, rowChunks, partials, parallel);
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
    switch (algorithm) {
    case Algorithm::ReduceSum:
    case Algorithm::ReduceMean:
        reduceF16Impl<Accumulation::Sum>(src, dst, dims, algorithm, rowChunks, partials, parallel);
        break;
    case Algorithm::ReduceProd:
        reduceF16Prod(src, dst, dims, algorithm, rowChunks, partials, parallel);
        break;
    case Algorithm::ReduceL1:
        reduceF16Impl<Accumulation::AbsSum>(src, dst, dims, algorithm, rowChunks, partials, parallel);
        break;
    case Algorithm::ReduceL2:
        reduceF16Impl<Accumulation::SquareSum>(src, dst, dims, algorithm, rowChunks, partials, parallel);
        break;
    default:
        OPENVINO_THROW("Unsupported f16 reduction: ", static_cast<int>(algorithm));
    }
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
    return std::all_of(layouts.begin(), layouts.end(), [&](LayoutType layout) {
        const std::vector<MemoryDescPtr> srcDescs{creators.at(layout)->createSharedDesc(ov::element::f16, srcShape)};
        const std::vector<MemoryDescPtr> dstDescs{creators.at(layout)->createSharedDesc(ov::element::f16, dstShape)};
        return builder.isSupported(attrs, srcDescs, dstDescs);
    });
#else
    return false;
#endif
}

}  // namespace ov::intel_cpu
