// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reduce_f16.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/reduce.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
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

inline float32x4_t load4(const float16_t* p) {
    return vcvt_f32_f16(vld1_f16(p));
}

// ReduceProd accumulates scaled products m * 2^e: a mantissa m (f32) and an int32 exponent e. The renormalization
// moves the exponent of m beyond kProdMantissaExponent into e (|m| in [2^20, 2^21)); it runs every kProdRenormInterval
// multiplications (see below), so the partial products do not overflow or underflow, whatever way the values are
// grouped (into lanes, accumulators or chunks of rows): as with an exact product, the grouping only changes the f32
// roundings, never the range of the result. The scaling by a power of two is exact: each multiplication rounds once,
// as a plain f32 product. Zero, inf and NaN mantissas are kept as they are and propagate with the IEEE semantics
// (0 * inf gives NaN). The exponents add with saturation; the product is m * 2^e, rounded to f32 (inf above the f32
// range, 0 below), then to f16.
struct ScaledProd4 {
    float32x4_t m;
    int32x4_t e;
};

struct ScaledProd {
    float m;
    int32_t e;
};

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
            vqaddq_s32(e, vandq_s32(shift, vreinterpretq_s32_u32(finiteNonzero)))};
}

inline int32_t addExponents(int32_t a, int32_t b) {
    const int64_t sum = static_cast<int64_t>(a) + b;
    return static_cast<int32_t>(
        std::clamp<int64_t>(sum, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
}

inline ScaledProd renormalize(float m, int32_t e) {
    const auto bits = std::bit_cast<uint32_t>(m);
    const uint32_t field = (bits >> kF32MantissaBits) & kF32ExpMask;
    if (field == 0 || field == kF32ExpMask) {
        return {m, e};
    }
    return {std::bit_cast<float>((bits & kF32SignMantissaMask) | kProdMantissaBits),
            addExponents(e, static_cast<int32_t>(field) - kProdMantissaField)};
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

inline ScaledProd4 multiply(const ScaledProd4& a, const ScaledProd4& b) {
    return renormalize(vmulq_f32(a.m, b.m), vqaddq_s32(a.e, b.e));
}

inline ScaledProd multiply(const ScaledProd& a, const ScaledProd& b) {
    return renormalize(a.m * b.m, addExponents(a.e, b.e));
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

// Reduces `len` contiguous values (inner == 1) into a scaled product.
ScaledProd reduceRunProd(const float16_t* p, size_t len) {
    ScaledProd4 acc[8];
    for (auto& a : acc) {
        a = scaledProdIdentity4();
    }
    auto multiplyBlock = [&](size_t r) {
        for (size_t k = 0; k < 4; ++k) {
            const float16x8_t v = vld1q_f16(p + r + (8 * k));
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
        res = multiplyRaw(res, static_cast<float>(p[r]));  // fewer than 4 values
    }
    return renormalize(res);
}

// Reduces 4 * N adjacent channels over `rows` rows of `stride` elements into the scaled products (m[c], e[c]).
template <size_t N>
void reduceColumnsProd(const float16_t* p, size_t rows, size_t stride, float* m, int32_t* e) {
    ScaledProd4 acc[N];
    for (auto& a : acc) {
        a = scaledProdIdentity4();
    }
    auto multiplyRow = [&](const float16_t* row) {
        if constexpr (N % 2 == 0) {
            for (size_t k = 0; k < N / 2; ++k) {
                const float16x8_t v = vld1q_f16(row + (8 * k));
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
    size_t r = 0;
    for (; r + kProdRenormInterval <= rows;) {
        for (size_t s = 0; s < kProdRenormInterval; ++s, ++r, p += stride) {
            multiplyRow(p);
        }
        renormalizeAll();
    }
    for (; r < rows; ++r, p += stride) {
        multiplyRow(p);
    }
    renormalizeAll();
    for (size_t k = 0; k < N; ++k) {
        vst1q_f32(m + (4 * k), acc[k].m);
        vst1q_s32(e + (4 * k), acc[k].e);
    }
}

// Reduces fewer than 4 adjacent channels into scaled products.
void reduceColumnsScalarProd(const float16_t* p, size_t rows, size_t stride, size_t width, float* m, int32_t* e) {
    constexpr ScaledProd identity{kProdIdentityMantissa, -kProdMantissaExponent};
    ScaledProd acc[3] = {identity, identity, identity};
    for (size_t r = 1; r <= rows; ++r, p += stride) {
        for (size_t c = 0; c < width; ++c) {
            acc[c] = multiplyRaw(acc[c], static_cast<float>(p[c]));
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

// Reduces the channels [0, width) (width <= kBlock) of `rows` rows of `inner` elements into the scaled products
// (m[c], e[c]), c in [0, width).
void reduceBlockProd(const float16_t* src, size_t rows, size_t inner, size_t width, float* m, int32_t* e) {
    if (inner == 1) {
        const ScaledProd res = reduceRunProd(src, rows);
        m[0] = res.m;
        e[0] = res.e;
        return;
    }
    size_t c = 0;
    if (c + 32 <= width) {
        reduceColumnsProd<8>(src + c, rows, inner, m + c, e + c);
        c += 32;
    }
    if (c + 16 <= width) {
        reduceColumnsProd<4>(src + c, rows, inner, m + c, e + c);
        c += 16;
    }
    if (c + 8 <= width) {
        reduceColumnsProd<2>(src + c, rows, inner, m + c, e + c);
        c += 8;
    }
    if (c + 4 <= width) {
        reduceColumnsProd<1>(src + c, rows, inner, m + c, e + c);
        c += 4;
    }
    if (c < width) {
        reduceColumnsScalarProd(src + c, rows, inner, width - c, m + c, e + c);
    }
}

// Reduces `len` contiguous values (inner == 1).
template <Accumulation A>
float reduceRun(const float16_t* p, size_t len) {
    float32x4_t acc[8];
    for (auto& a : acc) {
        a = vdupq_n_f32(identity<A>());
    }
    size_t r = 0;
    for (; r + 32 <= len; r += 32) {
        for (size_t k = 0; k < 4; ++k) {
            const float16x8_t v = vld1q_f16(p + r + (8 * k));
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
        res = step<A>(res, static_cast<float>(p[r]));
    }
    return res;
}

// Reduces 4 * N adjacent channels over `rows` rows of `stride` elements into out[0, 4 * N).
template <Accumulation A, size_t N>
void reduceColumns(const float16_t* p, size_t rows, size_t stride, float* out) {
    float32x4_t acc[N];
    for (auto& a : acc) {
        a = vdupq_n_f32(identity<A>());
    }
    for (size_t r = 0; r < rows; ++r, p += stride) {
        if constexpr (N % 2 == 0) {
            for (size_t k = 0; k < N / 2; ++k) {
                const float16x8_t v = vld1q_f16(p + (8 * k));
                acc[2 * k] = step<A>(acc[2 * k], vcvt_f32_f16(vget_low_f16(v)));
                acc[(2 * k) + 1] = step<A>(acc[(2 * k) + 1], vcvt_high_f32_f16(v));
            }
        } else {
            for (size_t k = 0; k < N; ++k) {
                acc[k] = step<A>(acc[k], load4(p + (4 * k)));
            }
        }
    }
    for (size_t k = 0; k < N; ++k) {
        vst1q_f32(out + (4 * k), acc[k]);
    }
}

// Reduces fewer than 4 adjacent channels.
template <Accumulation A>
void reduceColumnsScalar(const float16_t* p, size_t rows, size_t stride, size_t width, float* out) {
    float acc[3] = {identity<A>(), identity<A>(), identity<A>()};
    for (size_t r = 0; r < rows; ++r, p += stride) {
        for (size_t c = 0; c < width; ++c) {
            acc[c] = step<A>(acc[c], static_cast<float>(p[c]));
        }
    }
    std::copy_n(acc, width, out);
}

// Reduces the channels [0, width) (width <= kBlock) of `rows` rows of `inner` elements into out[0, width).
template <Accumulation A>
void reduceBlock(const float16_t* src, size_t rows, size_t inner, size_t width, float* out) {
    if (inner == 1) {
        out[0] = reduceRun<A>(src, rows);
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
void finalizeStore(float* acc, size_t width, Algorithm algorithm, size_t reduced, float16_t* dst) {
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
        vst1_f16(dst + c, vcvt_f16_f32(vld1q_f32(acc + c)));
    }
    for (; c < width; ++c) {
        dst[c] = static_cast<float16_t>(acc[c]);
    }
}

// ReduceProd: as reduceF16Impl, with scaled products. With rowChunks > 1, `partials` holds the mantissas of the partial
// products of the chunks (rowChunks * outer * inner floats), followed by their exponents (as many int32 values).
void reduceF16Prod(const float16_t* src,
                   float16_t* dst,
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
            float m[kBlock];
            int32_t e[kBlock];
            reduceBlockProd(src + (o * reduced * inner) + c0, reduced, inner, width, m, e);
            for (size_t c = 0; c < width; ++c) {
                m[c] = toFloat({m[c], e[c]});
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
        int32_t e[kBlock];
        reduceBlockProd(src + (((o * reduced) + r0) * inner) + c0, r1 - r0, inner, width, partials + offset, e);
        std::memcpy(exponents + offset, e, width * sizeof(int32_t));
    });
    parallel.parallel_for2d(outer, blocks, [&](size_t o, size_t b) {
        const size_t c0 = b * kBlock;
        const size_t width = std::min(kBlock, inner - c0);
        ScaledProd acc[kBlock];
        for (size_t t = 0; t < rowChunks; ++t) {
            const size_t offset = (((t * outer) + o) * inner) + c0;
            int32_t e[kBlock];
            std::memcpy(e, exponents + offset, width * sizeof(int32_t));
            for (size_t c = 0; c < width; ++c) {
                const ScaledProd partial{partials[offset + c], e[c]};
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
void reduceF16Impl(const float16_t* src,
                   float16_t* dst,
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

    // Each chunk of rows is reduced into its own f32 partial results, then the partial results are combined in the
    // order of the chunks: the result only depends on rowChunks.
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

// ReduceL1 and ReduceL2 are decomposed before the node on ARM today (ReduceL1Decomposition, ReduceL2Decomposition,
// DecomposeReduceL2F16); they are supported so that an f16 one reaching the node still accumulates in f32.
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
    // ReduceProd keeps a mantissa and an exponent per partial product
    const size_t perPartial = algorithm == Algorithm::ReduceProd ? 2 : 1;
    return perPartial * rowChunks * dims.outer * dims.inner;
}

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
    // ov::float16 holds the IEEE binary16 bits, as the AArch64 float16_t
    const auto* in = reinterpret_cast<const float16_t*>(src);
    auto* out = reinterpret_cast<float16_t*>(dst);
    switch (algorithm) {
    case Algorithm::ReduceSum:
    case Algorithm::ReduceMean:
        reduceF16Impl<Accumulation::Sum>(in, out, dims, algorithm, rowChunks, partials, parallel);
        break;
    case Algorithm::ReduceProd:
        reduceF16Prod(in, out, dims, algorithm, rowChunks, partials, parallel);
        break;
    case Algorithm::ReduceL1:
        reduceF16Impl<Accumulation::AbsSum>(in, out, dims, algorithm, rowChunks, partials, parallel);
        break;
    case Algorithm::ReduceL2:
        reduceF16Impl<Accumulation::SquareSum>(in, out, dims, algorithm, rowChunks, partials, parallel);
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

}  // namespace ov::intel_cpu
