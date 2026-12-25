// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <cpu/x64/cpu_isa_traits.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "cache/multi_cache.h"
#include "cpu_parallel.hpp"
#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"

using namespace ov::intel_cpu;

namespace {

bool jitSupported() {
    return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx10_2);
}

MultiCachePtr runtimeCache() {
    return std::make_shared<MultiCache>(1);
}

struct Fp8Format {
    int mantissaBits;
    int bias;
    float maxValue;
    uint8_t maxCode;
};

Fp8Format fp8Format(ov::element::Type type) {
    return type == ov::element::f8e4m3 ? Fp8Format{3, 7, 448.0F, 0x7e} : Fp8Format{2, 15, 57344.0F, 0x7b};
}

// Reference f32 -> fp8: a single round-to-nearest-even, values beyond the finite range saturate to +-max.
uint8_t refF32ToFp8(float value, ov::element::Type type) {
    const auto fmt = fp8Format(type);
    const uint8_t sign = std::signbit(value) ? 0x80 : 0x00;
    const float a = std::fabs(value);
    if (a >= fmt.maxValue) {
        return sign | fmt.maxCode;
    }
    if (a == 0.0F) {
        return sign;
    }

    const int M = fmt.mantissaBits;
    const int minNormalExp = 1 - fmt.bias;
    int e = 0;
    std::frexp(a, &e);
    int exp = e - 1;  // a is in [2^exp, 2^(exp + 1))

    if (exp < minNormalExp) {
        // subnormal: an integer multiple of 2^(minNormalExp - M), 2^M rounds up to the smallest normal code
        const auto q = static_cast<uint32_t>(std::nearbyint(std::ldexp(a, M - minNormalExp)));
        return sign | static_cast<uint8_t>(q);
    }

    // scaling by a power of two is exact, nearbyint() rounds to nearest even in the default rounding mode
    auto n = static_cast<uint32_t>(std::nearbyint(std::ldexp(a, M - exp)));  // in [2^M, 2^(M + 1)]
    if (n == (1U << (M + 1))) {
        exp++;
        n = 1U << M;
    }
    return sign | static_cast<uint8_t>(((exp + fmt.bias) << M) | (n - (1U << M)));
}

// Reference quantization of dense rows, data holds values exactly representable in the src precision.
void refQuantize(const std::vector<float>& data,
                 size_t groupSize,
                 ov::element::Type type,
                 std::vector<uint8_t>& q,
                 std::vector<float>& scales) {
    const float fp8Max = fp8MaxValue(type);
    for (size_t g = 0; g < data.size() / groupSize; g++) {
        float amax = 0.0F;
        for (size_t k = 0; k < groupSize; k++) {
            amax = std::fmax(amax, std::fabs(data[g * groupSize + k]));
        }
        const float a = std::fmax(amax, fp8QuantMinAmax);
        scales[g] = a / fp8Max;
        const float inv = fp8Max / a;
        for (size_t k = 0; k < groupSize; k++) {
            q[g * groupSize + k] = refF32ToFp8(data[g * groupSize + k] * inv, type);
        }
    }
}

struct KnownValue {
    float value;
    uint8_t code;
};

// Hand-checked f32 -> fp8 results: ties to both sides, one ulp around the ties, subnormals, max and saturation.
std::vector<KnownValue> knownValues(ov::element::Type type) {
    const float inf = std::numeric_limits<float>::infinity();
    if (type == ov::element::f8e4m3) {
        return {
            {0.0F, 0x00},
            {-0.0F, 0x80},
            {0x1p-9F, 0x01},  // smallest subnormal
            {0x1p-10F, 0x00},
            {std::nextafter(0x1p-10F, inf), 0x01},
            {3 * 0x1p-10F, 0x02},
            {5 * 0x1p-10F, 0x02},
            {7 * 0x1p-9F, 0x07},  // largest subnormal
            {15 * 0x1p-10F, 0x08},
            {std::nextafter(15 * 0x1p-10F, 0.0F), 0x07},
            {0x1p-6F, 0x08},  // smallest normal
            {1.0F, 0x38},
            {1.0625F, 0x38},
            {std::nextafter(1.0625F, inf), 0x39},
            {1.1875F, 0x3a},
            {std::nextafter(1.1875F, 0.0F), 0x39},
            {416.0F, 0x7d},
            {432.0F, 0x7e},
            {std::nextafter(432.0F, 0.0F), 0x7d},
            {448.0F, 0x7e},  // max
            {std::nextafter(448.0F, inf), 0x7e},
            {464.0F, 0x7e},
            {1e9F, 0x7e},
            {-1.1875F, 0xba},
            {-448.0F, 0xfe},
            {-1e9F, 0xfe},
        };
    }
    return {
        {0x1p-16F, 0x01},  // smallest subnormal
        {0x1p-17F, 0x00},
        {std::nextafter(0x1p-17F, inf), 0x01},
        {3 * 0x1p-17F, 0x02},
        {3 * 0x1p-16F, 0x03},  // largest subnormal
        {7 * 0x1p-17F, 0x04},
        {std::nextafter(7 * 0x1p-17F, 0.0F), 0x03},
        {0x1p-14F, 0x04},  // smallest normal
        {1.0F, 0x3c},
        {1.125F, 0x3c},
        {std::nextafter(1.125F, inf), 0x3d},
        {1.375F, 0x3e},
        {std::nextafter(1.375F, 0.0F), 0x3d},
        {49152.0F, 0x7a},
        {53248.0F, 0x7a},
        {std::nextafter(53248.0F, inf), 0x7b},
        {57344.0F, 0x7b},  // max
        {std::nextafter(57344.0F, inf), 0x7b},
        {61440.0F, 0x7b},
        {1e9F, 0x7b},
        {-1.375F, 0xbe},
        {-57344.0F, 0xfb},
    };
}

// The reference only backs JitMatchesRef, so it is checked where the JIT kernel runs.
class Fp8RefConversionTest : public ::testing::TestWithParam<ov::element::Type> {};

TEST_P(Fp8RefConversionTest, MatchesKnownValues) {
    if (!jitSupported()) {
        GTEST_SKIP() << "AVX10.2 is not supported";
    }
    const auto type = GetParam();
    for (const auto& [value, code] : knownValues(type)) {
        ASSERT_EQ(static_cast<int>(refF32ToFp8(value, type)), static_cast<int>(code)) << "value " << value;
        ASSERT_EQ(static_cast<int>(refF32ToFp8(-value, type)), static_cast<int>(code ^ 0x80)) << "value " << -value;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8,
                         Fp8RefConversionTest,
                         ::testing::Values(ov::element::f8e4m3, ov::element::f8e5m2),
                         [](const ::testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

enum class DataPattern { Uniform, Zeros, Outlier, Ties, Tiny, NaN };

std::string patternName(DataPattern p) {
    switch (p) {
    case DataPattern::Uniform:
        return "uniform";
    case DataPattern::Zeros:
        return "zeros";
    case DataPattern::Outlier:
        return "outlier";
    case DataPattern::Ties:
        return "ties";
    case DataPattern::Tiny:
        return "tiny";
    case DataPattern::NaN:
        return "nan";
    }
    return "unknown";
}

// Values exactly representable in the src precision.
std::vector<float> makeData(size_t M,
                            size_t K,
                            size_t groupSize,
                            DataPattern pattern,
                            ov::element::Type srcPrecision,
                            ov::element::Type dstPrecision,
                            uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<float> data(M * K, 0.0F);
    switch (pattern) {
    case DataPattern::Uniform: {
        std::uniform_real_distribution<float> dist(-3.0F, 3.0F);
        for (auto& v : data) {
            v = dist(gen);
        }
        break;
    }
    case DataPattern::Zeros:
        break;
    case DataPattern::Outlier: {
        std::uniform_real_distribution<float> dist(-0.01F, 0.01F);
        for (auto& v : data) {
            v = dist(gen);
        }
        for (size_t i = 0; i < data.size(); i += groupSize) {
            data[i + (i / groupSize * 7) % groupSize] = (i / groupSize) % 2 ? 1000.0F : -1000.0F;
        }
        break;
    }
    case DataPattern::Ties: {
        // one FP8_MAX per group makes the quantization multiplier exactly 1, so the known values keep hitting
        // the ties of the fp8 grid
        const float fp8Max = fp8MaxValue(dstPrecision);
        std::vector<float> values;
        for (const auto& known : knownValues(dstPrecision)) {
            if (std::fabs(known.value) <= fp8Max) {
                values.push_back(known.value);
            }
        }
        std::uniform_int_distribution<size_t> pick(0, values.size() - 1);
        for (size_t i = 0; i < data.size(); i++) {
            data[i] = (i % 3) ? values[pick(gen)] : -values[pick(gen)];
        }
        for (size_t i = 0; i < data.size(); i += groupSize) {
            data[i] = fp8Max;
        }
        break;
    }
    case DataPattern::Tiny: {
        // non-zero amax below fp8QuantMinAmax: the multiplier is FP8_MAX / fp8QuantMinAmax, so the values become
        // normal fp8 values up to FP8_MAX / 10 (f16 src: the values underflow to zero, all zeros)
        std::uniform_real_distribution<float> dist(-1e-31F, 1e-31F);
        for (auto& v : data) {
            v = dist(gen);
        }
        break;
    }
    case DataPattern::NaN: {
        // one NaN per group, group g has it at position g % groupSize: with groupSize groups or more, every position
        // (every accumulator lane, the masked tail) is covered. The amax ignores NaNs, as std::fmax does.
        std::uniform_real_distribution<float> dist(-3.0F, 3.0F);
        for (auto& v : data) {
            v = dist(gen);
        }
        for (size_t i = 0; i < data.size(); i += groupSize) {
            data[i + (i / groupSize) % groupSize] = std::numeric_limits<float>::quiet_NaN();
        }
        break;
    }
    }
    for (auto& v : data) {
        if (srcPrecision == ov::element::bf16) {
            v = static_cast<float>(ov::bfloat16(v));
        } else if (srcPrecision == ov::element::f16) {
            v = static_cast<float>(ov::float16(v));
        }
    }
    return data;
}

std::vector<uint8_t> toSrcBuffer(const std::vector<float>& data, ov::element::Type srcPrecision) {
    std::vector<uint8_t> buffer(data.size() * srcPrecision.size());
    for (size_t i = 0; i < data.size(); i++) {
        if (srcPrecision == ov::element::f32) {
            std::memcpy(buffer.data() + i * 4, &data[i], 4);
        } else if (srcPrecision == ov::element::bf16) {
            const ov::bfloat16 v(data[i]);
            std::memcpy(buffer.data() + i * 2, &v, 2);
        } else {
            const ov::float16 v(data[i]);
            std::memcpy(buffer.data() + i * 2, &v, 2);
        }
    }
    return buffer;
}

struct Layout {
    size_t groups;  // groups per row
    size_t rows;
};

// readable test parameters in the gtest output
std::ostream& operator<<(std::ostream& os, const Layout& layout) {
    return os << layout.groups << " groups x " << layout.rows << " rows";
}

std::ostream& operator<<(std::ostream& os, DataPattern pattern) {
    return os << patternName(pattern);
}

using QuantParams = std::tuple<ov::element::Type,  // src precision
                               ov::element::Type,  // dst precision
                               size_t,             // group size
                               Layout,
                               DataPattern>;

class Fp8QuantizeTest : public ::testing::TestWithParam<QuantParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<QuantParams>& info) {
        const auto& [src, dst, group, layout, pattern] = info.param;
        std::ostringstream name;
        name << "src_" << src << "_dst_" << dst << "_G" << group << "_groups" << layout.groups << "_M" << layout.rows
             << "_" << patternName(pattern);
        return name.str();
    }
};

// The AVX10.2 JIT kernel must be bit exact with the reference.
TEST_P(Fp8QuantizeTest, JitMatchesRef) {
    if (!jitSupported()) {
        GTEST_SKIP() << "AVX10.2 is not supported";
    }
    const auto& [srcPrecision, dstPrecision, groupSize, layout, pattern] = GetParam();
    const size_t K = groupSize * layout.groups;
    const size_t M = layout.rows;
    const auto data = makeData(M, K, groupSize, pattern, srcPrecision, dstPrecision, static_cast<uint32_t>(K * 31 + M));
    const auto srcBuffer = toSrcBuffer(data, srcPrecision);

    std::vector<uint8_t> qRef(M * K, 0);
    std::vector<float> scalesRef(M * K / groupSize, 0.0F);
    refQuantize(data, groupSize, dstPrecision, qRef, scalesRef);

    // guard bytes after the outputs catch tail overruns
    constexpr size_t guard = 64;
    std::vector<uint8_t> qJit(M * K + guard, 0xa5);
    std::vector<float> scalesJit(M * K / groupSize + guard, -7.0F);
    const Fp8SrcQuantizer quantizer(srcPrecision, dstPrecision, groupSize, false, runtimeCache());
    quantizer.quantize(srcBuffer.data(),
                       qJit.data(),
                       scalesJit.data(),
                       M,
                       K,
                       std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC));

    for (size_t i = 0; i < scalesRef.size(); i++) {
        uint32_t refBits = 0;
        uint32_t jitBits = 0;
        std::memcpy(&refBits, &scalesRef[i], 4);
        std::memcpy(&jitBits, &scalesJit[i], 4);
        ASSERT_EQ(refBits, jitBits) << "scale " << i << ": ref " << scalesRef[i] << " jit " << scalesJit[i];
    }
    for (size_t i = 0; i < qRef.size(); i++) {
        // a NaN src stays NaN (e4m3: S.1111.111, e5m2: S.11111.xx with a non-zero mantissa)
        if (std::isnan(data[i])) {
            const int magnitude = qJit[i] & 0x7f;
            ASSERT_TRUE(dstPrecision == ov::element::f8e4m3 ? magnitude == 0x7f : magnitude > 0x7c)
                << "element " << i << ": NaN src, jit code " << static_cast<int>(qJit[i]);
            continue;
        }
        ASSERT_EQ(static_cast<int>(qRef[i]), static_cast<int>(qJit[i]))
            << "element " << i << " value " << data[i] << " scale " << scalesRef[i / groupSize];
    }
    for (size_t i = 0; i < guard; i++) {
        ASSERT_EQ(qJit[M * K + i], 0xa5) << "write past the end of the quantized data";
        ASSERT_EQ(scalesJit[scalesRef.size() + i], -7.0F) << "write past the end of the scales";
    }
}

const std::vector<ov::element::Type> srcPrecisions = {ov::element::f32, ov::element::bf16, ov::element::f16};
const std::vector<ov::element::Type> dstPrecisions = {ov::element::f8e4m3, ov::element::f8e5m2};

// Each group size takes a different mix of the JIT loops: 2 x 32 convert loop, single 32 block, 16 step, masked
// tail, and the 4x unrolled amax loop with its remainder and tail (16 f32 or 32 f16 / bf16 lanes).
INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8_Shapes,
                         Fp8QuantizeTest,
                         ::testing::Combine(::testing::ValuesIn(srcPrecisions),
                                            ::testing::ValuesIn(dstPrecisions),
                                            ::testing::Values(7, 17, 32, 100, 112, 256),
                                            ::testing::Values(Layout{1, 1}, Layout{3, 5}),
                                            ::testing::Values(DataPattern::Uniform)),
                         Fp8QuantizeTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8_Patterns,
                         Fp8QuantizeTest,
                         ::testing::Combine(::testing::ValuesIn(srcPrecisions),
                                            ::testing::ValuesIn(dstPrecisions),
                                            ::testing::Values(129),
                                            ::testing::Values(Layout{2, 3}),
                                            ::testing::Values(DataPattern::Zeros,
                                                              DataPattern::Outlier,
                                                              DataPattern::Ties,
                                                              DataPattern::Tiny)),
                         Fp8QuantizeTest::getTestCaseName);

// A NaN src at any position of a group: the 4x unrolled amax loop, its remainder and the masked tail
INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8_NaN,
                         Fp8QuantizeTest,
                         ::testing::Combine(::testing::ValuesIn(srcPrecisions),
                                            ::testing::ValuesIn(dstPrecisions),
                                            ::testing::Values(7, 32, 129, 256),
                                            ::testing::Values(Layout{256, 1}),
                                            ::testing::Values(DataPattern::NaN)),
                         Fp8QuantizeTest::getTestCaseName);

// Per-token quantization as used by the fp8 FullyConnected: one group per row.
INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8_PerToken,
                         Fp8QuantizeTest,
                         ::testing::Combine(::testing::Values(ov::element::bf16),
                                            ::testing::Values(ov::element::f8e4m3),
                                            ::testing::Values(3072),
                                            ::testing::Values(Layout{1, 32}),
                                            ::testing::Values(DataPattern::Uniform)),
                         Fp8QuantizeTest::getTestCaseName);

// Static mode: a fixed multiplier (the calibrated scale of the model), no amax and no scales written.
using StaticQuantParams = std::tuple<ov::element::Type,  // src precision
                                     ov::element::Type,  // dst precision
                                     size_t,             // K (one row)
                                     size_t,             // rows
                                     float>;             // multiplier

class Fp8StaticQuantizeTest : public ::testing::TestWithParam<StaticQuantParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<StaticQuantParams>& info) {
        const auto& [src, dst, K, rows, scale] = info.param;
        std::ostringstream name;
        name << "src_" << src << "_dst_" << dst << "_K" << K << "_M" << rows << "_scale"
             << static_cast<int>(scale * 1000);
        return name.str();
    }
};

TEST_P(Fp8StaticQuantizeTest, JitMatchesRef) {
    if (!jitSupported()) {
        GTEST_SKIP() << "AVX10.2 is not supported";
    }
    const auto& [srcPrecision, dstPrecision, K, M, scale] = GetParam();
    // uniform in [-3, 3]: with the large multipliers part of the values saturate
    const auto data =
        makeData(M, K, K, DataPattern::Uniform, srcPrecision, dstPrecision, static_cast<uint32_t>(K * 17 + M));
    const auto srcBuffer = toSrcBuffer(data, srcPrecision);

    std::vector<uint8_t> qRef(M * K, 0);
    for (size_t i = 0; i < data.size(); i++) {
        qRef[i] = refF32ToFp8(data[i] * scale, dstPrecision);
    }

    constexpr size_t guard = 64;
    std::vector<uint8_t> qJit(M * K + guard, 0xa5);
    const Fp8SrcQuantizer quantizer(srcPrecision, dstPrecision, K, true, runtimeCache());
    quantizer.quantizeStatic(srcBuffer.data(),
                             qJit.data(),
                             scale,
                             M,
                             K,
                             std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC));

    for (size_t i = 0; i < qRef.size(); i++) {
        ASSERT_EQ(static_cast<int>(qRef[i]), static_cast<int>(qJit[i])) << "element " << i << " value " << data[i];
    }
    for (size_t i = 0; i < guard; i++) {
        ASSERT_EQ(qJit[M * K + i], 0xa5) << "write past the end of the quantized data";
    }
}

// The dynamic API is rejected by a static quantizer and vice versa
TEST(Fp8StaticQuantizeModeTest, ModeMismatchThrows) {
    if (!jitSupported()) {
        GTEST_SKIP() << "AVX10.2 is not supported";
    }
    const auto parallel = std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC);
    std::vector<float> src(32, 1.0F);
    std::vector<uint8_t> q(32);
    float scale = 0.0F;
    const Fp8SrcQuantizer staticQuantizer(ov::element::f32, ov::element::f8e4m3, 32, true, runtimeCache());
    EXPECT_ANY_THROW(staticQuantizer.quantize(src.data(), q.data(), &scale, 1, 32, parallel));
    const Fp8SrcQuantizer dynamicQuantizer(ov::element::f32, ov::element::f8e4m3, 32, false, runtimeCache());
    EXPECT_ANY_THROW(dynamicQuantizer.quantizeStatic(src.data(), q.data(), 1.0F, 1, 32, parallel));
}

// K must be a multiple of the group size
TEST(Fp8QuantizeGroupTest, KNotMultipleOfGroupThrows) {
    if (!jitSupported()) {
        GTEST_SKIP() << "AVX10.2 is not supported";
    }
    const auto parallel = std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC);
    std::vector<float> src(48, 1.0F);
    std::vector<uint8_t> q(48);
    std::vector<float> scales(2);
    const Fp8SrcQuantizer quantizer(ov::element::f32, ov::element::f8e4m3, 32, false, runtimeCache());
    EXPECT_ANY_THROW(quantizer.quantize(src.data(), q.data(), scales.data(), 1, 48, parallel));
}

// K covers the convert loops and tails; the multipliers: e4m3 / e5m2 scales of LLM activations (some saturate),
// 1 / 3 (inexact), a power of two, and 1e5: x * s goes beyond the f16 range of the conversion (must saturate)
INSTANTIATE_TEST_SUITE_P(smoke_StaticQuantFp8,
                         Fp8StaticQuantizeTest,
                         ::testing::Combine(::testing::ValuesIn(srcPrecisions),
                                            ::testing::ValuesIn(dstPrecisions),
                                            ::testing::Values(7, 17, 100, 3072),
                                            ::testing::Values(1, 5),
                                            ::testing::Values(0.3333333F, 4.0F, 74.6666717F, 20000.0F, 100000.0F)),
                         Fp8StaticQuantizeTest::getTestCaseName);

}  // namespace
