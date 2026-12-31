// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_longrope_kv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include "openvino/runtime/make_tensor.hpp"

namespace {

namespace lr = ov::npuw::longrope;

constexpr size_t kInvFreq = 4;                   // planes per rotate_half row
constexpr size_t kRotaryNdims = kInvFreq * 2;    // rotated channels
constexpr size_t kHeadDim = kRotaryNdims + 2;    // two pass-through channels on top
constexpr size_t kHeads = 2;
constexpr size_t kSeqLen = 16;
constexpr uint32_t kSeqDim = 2;  // [batch, heads, seq, head_dim]

ov::npuw::patterns::pre_compute::LongRopeCosSin make_tables(bool has_long) {
    ov::npuw::patterns::pre_compute::LongRopeCosSin tables;
    tables.max_len = kSeqLen;
    tables.rotary_ndims = kRotaryNdims;
    tables.has_long = has_long;
    tables.inv_freq_short = {1.0f, 0.31f, 0.09f, 0.027f};
    tables.inv_freq_long = has_long ? std::vector<float>{0.7f, 0.2f, 0.05f, 0.013f} : tables.inv_freq_short;
    tables.rebuild_tables();
    return tables;
}

// A deterministic, non-degenerate raw (pre-RoPE) key cache.
std::vector<float> make_raw_keys() {
    std::vector<float> raw(kHeads * kSeqLen * kHeadDim);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.5f + 0.25f;
    }
    return raw;
}

// Rotates raw keys the way the graph does: rotate_half over the rotary channels only,
// with the f16 coefficients of the requested mode.
std::vector<float> rotate(const std::vector<float>& raw,
                          ov::npuw::patterns::pre_compute::LongRopeCosSin& tables,
                          bool is_long) {
    auto cos = tables.cos_rows(tables.max_len, is_long);
    auto sin = tables.sin_rows(tables.max_len, is_long);
    const auto* pcos = cos.data<ov::float16>();
    const auto* psin = sin.data<ov::float16>();

    std::vector<float> out = raw;
    for (size_t h = 0; h < kHeads; ++h) {
        for (size_t p = 0; p < kSeqLen; ++p) {
            float* row = out.data() + (h * kSeqLen + p) * kHeadDim;
            const float* src = raw.data() + (h * kSeqLen + p) * kHeadDim;
            for (size_t j = 0; j < kInvFreq; ++j) {
                const float c = static_cast<float>(pcos[p * kRotaryNdims + j]);
                const float s = static_cast<float>(psin[p * kRotaryNdims + j]);
                row[j] = src[j] * c - src[j + kInvFreq] * s;
                row[j + kInvFreq] = src[j + kInvFreq] * c + src[j] * s;
            }
        }
    }
    return out;
}

ov::SoPtr<ov::ITensor> as_tensor(std::vector<float>& data) {
    return ov::get_tensor_impl(
        ov::Tensor(ov::element::f32, ov::Shape{1, kHeads, kSeqLen, kHeadDim}, data.data()));
}

void expect_close(const std::vector<float>& actual, const std::vector<float>& expected, float tol) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tol) << "at element " << i;
    }
}

}  // anonymous namespace

// Re-rotating a short-mode cache must land on the same keys the graph would have
// produced had it rotated the raw keys with the long factors from the start.
TEST(LongRopeRerotate, ShortCacheBecomesLongCache) {
    auto tables = make_tables(true);
    const auto raw = make_raw_keys();
    auto cache = rotate(raw, tables, false);
    const auto expected = rotate(raw, tables, true);

    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);
    ASSERT_EQ(delta.half, kInvFreq);

    auto tensor = as_tensor(cache);
    lr::rerotate_keys(tensor, kSeqDim, kSeqLen, delta);

    expect_close(cache, expected, 2e-3f);
}

// The pass-through channels of a partial-rotary model were never rotated.
TEST(LongRopeRerotate, PassThroughChannelsUntouched) {
    auto tables = make_tables(true);
    const auto raw = make_raw_keys();
    auto cache = rotate(raw, tables, false);
    const auto before = cache;

    auto tensor = as_tensor(cache);
    lr::rerotate_keys(tensor, kSeqDim, kSeqLen, lr::make_mode_delta(tables, 0, kSeqLen, true));

    for (size_t h = 0; h < kHeads; ++h) {
        for (size_t p = 0; p < kSeqLen; ++p) {
            for (size_t d = kRotaryNdims; d < kHeadDim; ++d) {
                const size_t idx = (h * kSeqLen + p) * kHeadDim + d;
                EXPECT_FLOAT_EQ(cache[idx], before[idx]) << "at head " << h << " pos " << p << " ch " << d;
            }
        }
    }
}

// Rows beyond the cached token count belong to no position and must stay as they are.
TEST(LongRopeRerotate, RowsBeyondCachedTokensUntouched) {
    constexpr uint32_t kCached = 5;
    auto tables = make_tables(true);
    const auto raw = make_raw_keys();
    auto cache = rotate(raw, tables, false);
    const auto before = cache;

    auto tensor = as_tensor(cache);
    lr::rerotate_keys(tensor, kSeqDim, kCached, lr::make_mode_delta(tables, 0, kCached, true));

    for (size_t h = 0; h < kHeads; ++h) {
        for (size_t p = kCached; p < kSeqLen; ++p) {
            for (size_t d = 0; d < kHeadDim; ++d) {
                const size_t idx = (h * kSeqLen + p) * kHeadDim + d;
                EXPECT_FLOAT_EQ(cache[idx], before[idx]) << "at head " << h << " pos " << p;
            }
        }
    }
}

// Going long and back must return the cache to where it started.
TEST(LongRopeRerotate, RoundTripRestoresTheCache) {
    auto tables = make_tables(true);
    const auto raw = make_raw_keys();
    auto cache = rotate(raw, tables, false);
    const auto before = cache;

    auto tensor = as_tensor(cache);
    lr::rerotate_keys(tensor, kSeqDim, kSeqLen, lr::make_mode_delta(tables, 0, kSeqLen, true));
    lr::rerotate_keys(tensor, kSeqDim, kSeqLen, lr::make_mode_delta(tables, 0, kSeqLen, false));

    expect_close(cache, before, 2e-3f);
}

// Cached rows do not have to start at position zero.
TEST(LongRopeRerotate, DeltaFollowsTheFirstPositionId) {
    constexpr int64_t kFirstPos = 3;
    auto tables = make_tables(true);

    const auto from_zero = lr::make_mode_delta(tables, 0, kSeqLen, true);
    const auto shifted = lr::make_mode_delta(tables, kFirstPos, kSeqLen - kFirstPos, true);

    ASSERT_EQ(shifted.cos.size(), (kSeqLen - kFirstPos) * kInvFreq);
    for (size_t i = 0; i < shifted.cos.size(); ++i) {
        EXPECT_FLOAT_EQ(shifted.cos[i], from_zero.cos[kFirstPos * kInvFreq + i]);
        EXPECT_FLOAT_EQ(shifted.sin[i], from_zero.sin[kFirstPos * kInvFreq + i]);
    }
}

// A model whose two factor sets coincide never needs a re-rotation.
TEST(LongRopeRerotate, NoLongModeYieldsEmptyDelta) {
    auto tables = make_tables(false);
    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);
    EXPECT_EQ(delta.half, 0u);

    const auto raw = make_raw_keys();
    auto cache = rotate(raw, tables, false);
    const auto before = cache;

    auto tensor = as_tensor(cache);
    lr::rerotate_keys(tensor, kSeqDim, kSeqLen, delta);
    expect_close(cache, before, 0.0f);
}

// Positions the coefficient tables do not cover must be rejected, not silently wrapped.
TEST(LongRopeRerotate, PositionsOutsideTheTablesThrow) {
    auto tables = make_tables(true);
    EXPECT_THROW(lr::make_mode_delta(tables, 1, kSeqLen, true), ov::Exception);
}

// A quantized cache cannot be turned without its scale, and a half-turned cache is worse
// than none - so a bare integer key is refused rather than warned about and skipped.
TEST(LongRopeRerotate, QuantizedCacheWithoutScaleThrows) {
    auto tables = make_tables(true);
    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);

    std::vector<int8_t> quantized(kHeads * kSeqLen * kHeadDim, 1);
    auto tensor = ov::get_tensor_impl(
        ov::Tensor(ov::element::i8, ov::Shape{1, kHeads, kSeqLen, kHeadDim}, quantized.data()));

    EXPECT_THROW(lr::rerotate_keys(tensor, kSeqDim, kSeqLen, delta), ov::Exception);
    EXPECT_THROW(lr::check_key_tensor(tensor, kSeqDim, kSeqLen, delta), ov::Exception);
}

namespace {

// Per-row dynamic quantization of a key cache, as the graph stores it: one f32 scale and,
// if asymmetric, one zero-point per head row. Returns the dequantized values.
template <typename Q>
std::vector<float> quantize_rows(const std::vector<float>& keys,
                                 std::vector<Q>& q,
                                 std::vector<float>& scale,
                                 std::vector<Q>* zp) {
    constexpr bool is_u8 = std::is_same_v<Q, uint8_t>;
    const float qmin = is_u8 ? 0.0f : -127.0f;
    const float qmax = is_u8 ? 255.0f : 127.0f;
    const size_t rows = keys.size() / kHeadDim;
    q.resize(keys.size());
    scale.resize(rows);
    if (zp) {
        zp->resize(rows);
    }
    std::vector<float> deq(keys.size());
    for (size_t r = 0; r < rows; ++r) {
        const float* x = keys.data() + r * kHeadDim;
        float lo = 0.0f, hi = 0.0f, amax = 0.0f;
        for (size_t j = 0; j < kHeadDim; ++j) {
            lo = std::min(lo, x[j]);
            hi = std::max(hi, x[j]);
            amax = std::max(amax, std::abs(x[j]));
        }
        const float s = zp ? (hi - lo) / (qmax - qmin) : amax / qmax;
        const float z = zp ? std::clamp(std::nearbyint(qmin - lo / s), qmin, qmax) : 0.0f;
        scale[r] = s;
        if (zp) {
            (*zp)[r] = static_cast<Q>(z);
        }
        for (size_t j = 0; j < kHeadDim; ++j) {
            const float v = std::clamp(std::nearbyint(x[j] / s) + z, qmin, qmax);
            q[r * kHeadDim + j] = static_cast<Q>(v);
            deq[r * kHeadDim + j] = (v - z) * s;
        }
    }
    return deq;
}

template <typename Q>
std::vector<float> dequantize_rows(const std::vector<Q>& q, const std::vector<float>& scale, const std::vector<Q>* zp) {
    std::vector<float> deq(q.size());
    for (size_t i = 0; i < q.size(); ++i) {
        const size_t r = i / kHeadDim;
        const float z = zp ? static_cast<float>((*zp)[r]) : 0.0f;
        deq[i] = (static_cast<float>(q[i]) - z) * scale[r];
    }
    return deq;
}

// Turns a quantized short-mode cache to long mode and checks it decodes to the long-mode
// keys within one quantization step of the row, the same error the graph itself makes.
template <typename Q>
void check_quantized_rerotation(bool asymmetric) {
    const auto type = std::is_same_v<Q, uint8_t> ? ov::element::u8 : ov::element::i8;
    const ov::Shape shape{1, kHeads, kSeqLen, kHeadDim};
    const ov::Shape row_shape{1, kHeads, kSeqLen, 1};

    auto tables = make_tables(true);
    const auto raw = make_raw_keys();
    const auto short_keys = rotate(raw, tables, false);
    std::vector<Q> q, zp;
    std::vector<float> scale;
    const auto stored = quantize_rows<Q>(short_keys, q, scale, asymmetric ? &zp : nullptr);

    // What the cache holds is the dequantized short keys; turning that exactly gives the reference.
    auto expected = stored;
    auto expected_tensor = as_tensor(expected);
    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);
    lr::rerotate_keys(expected_tensor, kSeqDim, kSeqLen, delta);

    auto key = ov::get_tensor_impl(ov::Tensor(type, shape, q.data()));
    auto scale_t = ov::get_tensor_impl(ov::Tensor(ov::element::f32, row_shape, scale.data()));
    ov::SoPtr<ov::ITensor> zp_t;
    if (asymmetric) {
        zp_t = ov::get_tensor_impl(ov::Tensor(type, row_shape, zp.data()));
    }
    const auto layout = lr::check_key_tensor(key, kSeqDim, kSeqLen, delta, scale_t, zp_t);
    lr::rerotate_keys(layout, kSeqLen, delta);

    const auto actual = dequantize_rows<Q>(q, scale, asymmetric ? &zp : nullptr);
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_LE(std::abs(actual[i] - expected[i]), scale[i / kHeadDim] * 0.5f + 1e-5f) << "at element " << i;
    }
}

}  // anonymous namespace

TEST(LongRopeRerotate, QuantizedI8AsymmetricCacheBecomesLongCache) {
    check_quantized_rerotation<int8_t>(true);
}

TEST(LongRopeRerotate, QuantizedI8SymmetricCacheBecomesLongCache) {
    check_quantized_rerotation<int8_t>(false);
}

TEST(LongRopeRerotate, QuantizedU8CacheBecomesLongCache) {
    check_quantized_rerotation<uint8_t>(true);
}

// Subnormal rows give a scale that rounds to zero; turning them must not divide by it.
template <typename Q>
void check_subnormal_rerotation(bool asymmetric) {
    const auto type = std::is_same_v<Q, uint8_t> ? ov::element::u8 : ov::element::i8;
    auto tables = make_tables(true);
    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);

    std::vector<Q> q(kHeads * kSeqLen * kHeadDim, 1);
    std::vector<float> scale(kHeads * kSeqLen, std::numeric_limits<float>::denorm_min());
    std::vector<Q> zp(kHeads * kSeqLen, 0);
    auto key = ov::get_tensor_impl(ov::Tensor(type, ov::Shape{1, kHeads, kSeqLen, kHeadDim}, q.data()));
    auto scale_t = ov::get_tensor_impl(ov::Tensor(ov::element::f32, ov::Shape{1, kHeads, kSeqLen, 1}, scale.data()));
    ov::SoPtr<ov::ITensor> zp_t;
    if (asymmetric) {
        zp_t = ov::get_tensor_impl(ov::Tensor(type, ov::Shape{1, kHeads, kSeqLen, 1}, zp.data()));
    }
    const auto layout = lr::check_key_tensor(key, kSeqDim, kSeqLen, delta, scale_t, zp_t);
    lr::rerotate_keys(layout, kSeqLen, delta);

    const auto actual = dequantize_rows<Q>(q, scale, asymmetric ? &zp : nullptr);
    for (size_t i = 0; i < actual.size(); ++i) {
        ASSERT_TRUE(std::isfinite(actual[i])) << "at element " << i;
        EXPECT_LE(std::abs(actual[i]), 1e-30f) << "at element " << i;
    }
}

TEST(LongRopeRerotate, QuantizedSubnormalRowsStayFinite) {
    check_subnormal_rerotation<int8_t>(true);
    check_subnormal_rerotation<int8_t>(false);
    check_subnormal_rerotation<uint8_t>(true);
}

// u8 is only ever stored asymmetric, so a u8 key without its zero-point is refused.
TEST(LongRopeRerotate, QuantizedU8CacheWithoutZeroPointThrows) {
    auto tables = make_tables(true);
    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);

    std::vector<uint8_t> q(kHeads * kSeqLen * kHeadDim, 1);
    std::vector<float> scale(kHeads * kSeqLen, 1.0f);
    auto key = ov::get_tensor_impl(ov::Tensor(ov::element::u8, ov::Shape{1, kHeads, kSeqLen, kHeadDim}, q.data()));
    auto scale_t = ov::get_tensor_impl(ov::Tensor(ov::element::f32, ov::Shape{1, kHeads, kSeqLen, 1}, scale.data()));

    EXPECT_THROW(lr::check_key_tensor(key, kSeqDim, kSeqLen, delta, scale_t), ov::Exception);
}

// Rows are addressed from one base pointer, so anything but a canonically packed tensor
// has to be refused. A view that crops only the sequence axis is the trap: its own
// sequence stride still looks dense while every plane after the first sits elsewhere.
TEST(LongRopeRerotate, StridedTensorThrows) {
    auto tables = make_tables(true);
    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);

    ov::Tensor parent(ov::element::f32, ov::Shape{1, kHeads, kSeqLen * 2, kHeadDim});
    std::fill_n(parent.data<float>(), parent.get_size(), 0.5f);
    ov::Tensor cropped(parent,
                       ov::Coordinate{0, 0, 0, 0},
                       ov::Coordinate{1, kHeads, kSeqLen, kHeadDim});
    ASSERT_EQ(cropped.get_shape(), (ov::Shape{1, kHeads, kSeqLen, kHeadDim}));

    auto tensor = ov::get_tensor_impl(cropped);
    EXPECT_THROW(lr::rerotate_keys(tensor, kSeqDim, kSeqLen, delta), ov::Exception);
}

// An f16 cache is rewritten by the SIMD kernel in util_xarch, an f32 one by the scalar
// loop; the two must agree. A rotary width of 20 gives 10 planes per row, which covers
// both the 8-wide vector body and the 2-plane scalar tail of the SIMD path.
TEST(LongRopeRerotate, F16PathMatchesTheF32Path) {
    constexpr size_t kWideInvFreq = 10;
    constexpr size_t kWideRotary = kWideInvFreq * 2;
    constexpr size_t kWideHeadDim = kWideRotary + 4;
    const ov::Shape shape{1, kHeads, kSeqLen, kWideHeadDim};

    ov::npuw::patterns::pre_compute::LongRopeCosSin tables;
    tables.max_len = kSeqLen;
    tables.rotary_ndims = kWideRotary;
    tables.has_long = true;
    for (size_t i = 0; i < kWideInvFreq; ++i) {
        tables.inv_freq_short.push_back(1.0f / std::pow(3.0f, static_cast<float>(i)));
        tables.inv_freq_long.push_back(0.7f / std::pow(3.1f, static_cast<float>(i)));
    }
    tables.rebuild_tables();

    // Both caches start from the very same values, exactly representable in f16.
    std::vector<ov::float16> f16_cache(kHeads * kSeqLen * kWideHeadDim);
    std::vector<float> f32_cache(f16_cache.size());
    for (size_t i = 0; i < f16_cache.size(); ++i) {
        f16_cache[i] = ov::float16(std::sin(static_cast<float>(i) * 0.23f) * 1.5f);
        f32_cache[i] = static_cast<float>(f16_cache[i]);
    }
    const auto before = f16_cache;

    const auto delta = lr::make_mode_delta(tables, 0, kSeqLen, true);
    ASSERT_EQ(delta.half, kWideInvFreq);

    auto f16_tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f16, shape, f16_cache.data()));
    auto f32_tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f32, shape, f32_cache.data()));
    lr::rerotate_keys(f16_tensor, kSeqDim, kSeqLen, delta);
    lr::rerotate_keys(f32_tensor, kSeqDim, kSeqLen, delta);

    for (size_t h = 0; h < kHeads; ++h) {
        for (size_t p = 0; p < kSeqLen; ++p) {
            for (size_t d = 0; d < kWideHeadDim; ++d) {
                const size_t idx = (h * kSeqLen + p) * kWideHeadDim + d;
                if (d < kWideRotary) {
                    EXPECT_NEAR(static_cast<float>(f16_cache[idx]), f32_cache[idx], 2e-3f)
                        << "at head " << h << " pos " << p << " ch " << d;
                } else {
                    EXPECT_EQ(f16_cache[idx].to_bits(), before[idx].to_bits())
                        << "pass-through channel " << d << " was touched";
                }
            }
        }
    }
}

namespace {

// Scalar reference of the quantized re-rotation: the per-row formulas of
// DecomposeDynamicQuantize (i8) and DecomposeDynamicQuantize2 (asymmetric u8).
template <typename Q>
struct RowQuantizer {
    static constexpr bool is_u8 = std::is_same_v<Q, uint8_t>;
    static constexpr float qmin = is_u8 ? 0.0f : -127.0f;
    static constexpr float qmax = is_u8 ? 255.0f : 127.0f;

    // Returns false for a u8 row of zero range, which is left as it is.
    static bool quantize(const float* x, size_t n, Q* q, float* scale, Q* zp) {
        float lo = 0.0f, hi = 0.0f, amax = 0.0f;
        for (size_t j = 0; j < n; ++j) {
            lo = std::min(lo, x[j]);
            hi = std::max(hi, x[j]);
            amax = std::max(amax, std::abs(x[j]));
        }
        float s, mul = 1.0f, div;
        if (is_u8) {
            div = hi - lo;
            if (div == 0.0f) {
                return false;
            }
            s = div / 255.0f;
            mul = 255.0f;
        } else {
            const float range = zp ? hi - lo : amax;
            s = range == 0.0f ? 1.0f : range * (1.0f / (zp ? 254.0f : 127.0f));
            div = s;
        }
        const float z = zp ? std::clamp(std::nearbyint(qmin - lo / s), qmin, qmax) : 0.0f;
        if (zp) {
            *zp = static_cast<Q>(z);
        }
        *scale = s;
        for (size_t j = 0; j < n; ++j) {
            q[j] = static_cast<Q>(std::clamp(std::nearbyint(x[j] * mul / div) + z, qmin, qmax));
        }
        return true;
    }
};

struct QuantizedShape {
    size_t inv_freq;  // planes per row, the SIMD rotation width
    size_t head_dim;  // the SIMD (de)quantization width
};

// Checks the SIMD kernel behind rerotate_keys against the scalar reference, on random rows
// plus the rows that hit the edges of the formulas: all-zero, one-signed and an outlier.
template <typename Q>
void check_quantized_kernel(const QuantizedShape& qs, bool asymmetric) {
    constexpr size_t kH = 3;
    constexpr size_t kS = 9;
    constexpr uint32_t kTokens = 7;  // the last rows must stay as they are
    const auto type = std::is_same_v<Q, uint8_t> ? ov::element::u8 : ov::element::i8;
    const size_t rotary = qs.inv_freq * 2;
    const size_t rows = kH * kS;

    ov::npuw::patterns::pre_compute::LongRopeCosSin tables;
    tables.max_len = kS;
    tables.rotary_ndims = rotary;
    tables.has_long = true;
    for (size_t i = 0; i < qs.inv_freq; ++i) {
        const float e = static_cast<float>(i) / static_cast<float>(qs.inv_freq);
        tables.inv_freq_short.push_back(std::pow(10000.0f, -e));
        tables.inv_freq_long.push_back(std::pow(10000.0f, -e) / (1.0f + 3.0f * e));
    }
    tables.rebuild_tables();
    const auto delta = lr::make_mode_delta(tables, 0, kTokens, true);
    ASSERT_EQ(delta.half, qs.inv_freq);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    std::vector<float> keys(rows * qs.head_dim);
    for (auto& v : keys) {
        v = dist(rng);
    }
    auto row = [&](size_t r) {
        return keys.data() + r * qs.head_dim;
    };
    std::fill_n(row(0), qs.head_dim, 0.0f);
    std::transform(row(1), row(1) + qs.head_dim, row(1), [](float v) {
        return std::abs(v) + 0.5f;
    });
    std::transform(row(2), row(2) + qs.head_dim, row(2), [](float v) {
        return -std::abs(v) - 0.5f;
    });
    row(3)[qs.head_dim / 2] = 400.0f;
    row(kS + 4)[0] = -250.0f;

    std::vector<Q> q(keys.size()), zp(rows, Q{0});
    std::vector<float> scale(rows, 1.0f);
    for (size_t r = 0; r < rows; ++r) {
        RowQuantizer<Q>::quantize(row(r),
                                  qs.head_dim,
                                  q.data() + r * qs.head_dim,
                                  &scale[r],
                                  asymmetric ? &zp[r] : nullptr);
    }

    // Reference: dequantize, rotate in f32, quantize again.
    auto ref_q = q;
    auto ref_scale = scale;
    auto ref_zp = zp;
    std::vector<float> x(qs.head_dim);
    for (size_t h = 0; h < kH; ++h) {
        for (size_t t = 0; t < kTokens; ++t) {
            const size_t r = h * kS + t;
            Q* rq = ref_q.data() + r * qs.head_dim;
            const float z = asymmetric ? static_cast<float>(ref_zp[r]) : 0.0f;
            for (size_t j = 0; j < qs.head_dim; ++j) {
                x[j] = (static_cast<float>(rq[j]) - z) * ref_scale[r];
            }
            for (size_t j = 0; j < qs.inv_freq; ++j) {
                const float c = delta.cos[t * qs.inv_freq + j];
                const float s = delta.sin[t * qs.inv_freq + j];
                const float a = x[j];
                const float b = x[j + qs.inv_freq];
                x[j] = a * c - b * s;
                x[j + qs.inv_freq] = b * c + a * s;
            }
            RowQuantizer<Q>::quantize(x.data(), qs.head_dim, rq, &ref_scale[r], asymmetric ? &ref_zp[r] : nullptr);
        }
    }

    const ov::Shape shape{1, kH, kS, qs.head_dim};
    const ov::Shape row_shape{1, kH, kS, 1};
    auto key = ov::get_tensor_impl(ov::Tensor(type, shape, q.data()));
    auto scale_t = ov::get_tensor_impl(ov::Tensor(ov::element::f32, row_shape, scale.data()));
    ov::SoPtr<ov::ITensor> zp_t;
    if (asymmetric) {
        zp_t = ov::get_tensor_impl(ov::Tensor(type, row_shape, zp.data()));
    }
    lr::rerotate_keys(lr::check_key_tensor(key, kSeqDim, kTokens, delta, scale_t, zp_t), kTokens, delta);

    // The SIMD rotation may round differently from the scalar one by an ulp, which can move
    // a value across a rounding boundary: allow one code of difference and nothing more.
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(scale[r], ref_scale[r], std::abs(ref_scale[r]) * 1e-5f) << "scale of row " << r;
        EXPECT_NEAR(static_cast<int>(zp[r]), static_cast<int>(ref_zp[r]), 1) << "zero-point of row " << r;
        for (size_t j = 0; j < qs.head_dim; ++j) {
            const size_t i = r * qs.head_dim + j;
            EXPECT_NEAR(static_cast<int>(q[i]), static_cast<int>(ref_q[i]), 1) << "row " << r << " ch " << j;
        }
    }
    // Rows of the all-zero key and those beyond the cached tokens are left bit-exact.
    for (size_t r = 0; r < rows; ++r) {
        if (r != 0 && r % kS < kTokens) {
            continue;
        }
        for (size_t j = 0; j < qs.head_dim; ++j) {
            const size_t i = r * qs.head_dim + j;
            EXPECT_EQ(q[i], ref_q[i]) << "untouched row " << r << " ch " << j;
        }
    }
}

// Phi-4-mini-like partial rotary (96 of 128 channels), an odd width that exercises both
// the vector body and the scalar tails, and one narrower than a single vector.
const QuantizedShape kQuantizedShapes[] = {{48, 128}, {10, 23}, {3, 7}};

}  // anonymous namespace

TEST(LongRopeRerotate, QuantizedI8SymmetricKernelMatchesTheReference) {
    for (const auto& qs : kQuantizedShapes) {
        SCOPED_TRACE(qs.head_dim);
        check_quantized_kernel<int8_t>(qs, false);
    }
}

TEST(LongRopeRerotate, QuantizedI8AsymmetricKernelMatchesTheReference) {
    for (const auto& qs : kQuantizedShapes) {
        SCOPED_TRACE(qs.head_dim);
        check_quantized_kernel<int8_t>(qs, true);
    }
}

TEST(LongRopeRerotate, QuantizedU8KernelMatchesTheReference) {
    for (const auto& qs : kQuantizedShapes) {
        SCOPED_TRACE(qs.head_dim);
        check_quantized_kernel<uint8_t>(qs, true);
    }
}
