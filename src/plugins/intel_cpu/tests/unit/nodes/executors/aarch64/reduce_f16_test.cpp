// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/aarch64/reduce_f16.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "gtest/gtest.h"
#include "openvino/core/type/float16.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"

namespace {

using ov::intel_cpu::Algorithm;
using ov::intel_cpu::ReduceF16Dims;
using ov::intel_cpu::VectorDims;
using ov::intel_cpu::reduce_f16_detail::Conversion;

// The CPU runs FMLAL.
bool hasFhm() {
    return ov::intel_cpu::reduce_f16_detail::isConversionSupported(Conversion::Fmlal);
}

// The conversions of reduce_f16_detail (the only list of them in this file).
constexpr std::array<Conversion, 2> kConversions{Conversion::Fcvtl, Conversion::Fmlal};

std::string conversionName(Conversion conversion) {
    return conversion == Conversion::Fmlal ? "Fmlal" : "Fcvtl";
}

// The conversions this CPU runs.
std::vector<Conversion> supportedConversions() {
    std::vector<Conversion> conversions;
    for (const auto conversion : kConversions) {
        if (ov::intel_cpu::reduce_f16_detail::isConversionSupported(conversion)) {
            conversions.push_back(conversion);
        }
    }
    return conversions;
}

// The lengths 1 to n, then `more`. Built at its final size: GCC 11 reports a false -Wstringop-overflow on a range
// insert into a full vector, from the in-place copy branch that cannot run.
std::vector<size_t> lengthsUpTo(size_t n, std::initializer_list<size_t> more) {
    std::vector<size_t> lengths(n + more.size());
    std::iota(lengths.begin(), lengths.begin() + static_cast<std::ptrdiff_t>(n), size_t{1});
    std::copy(more.begin(), more.end(), lengths.begin() + static_cast<std::ptrdiff_t>(n));
    return lengths;
}

// Reduces `rows` contiguous rows of `len` values into dst[0, rows) on the calling thread with `conversion`.
void reduceRows(Conversion conversion,
                Algorithm algorithm,
                const ov::float16* src,
                size_t len,
                size_t rows,
                ov::float16* dst) {
    ov::intel_cpu::reduce_f16_detail::reduceContiguousRows(conversion, src, len, rows, algorithm, dst);
}

// ReduceProd with slices of kShortSliceRows rows (as many rows of 32 values for a contiguous run) instead of the
// production size: the slicing of long reductions on small tensors. The only use of reduceProdWithShortSlices.
constexpr size_t kShortSliceRows = ov::intel_cpu::reduce_f16_detail::kShortProdSliceRows;
static_assert(kShortSliceRows == 6144, "the shapes of the sliced tests assume slices of 6144 rows");

std::vector<ov::float16> reduceProdSliced(const std::vector<ov::float16>& input,
                                          const ReduceF16Dims& dims,
                                          size_t rowChunks,
                                          Conversion conversion) {
    std::vector<ov::float16> output(dims.outer * dims.inner);
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, Algorithm::ReduceProd, rowChunks));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    ov::intel_cpu::reduce_f16_detail::reduceProdWithShortSlices(input.data(),
                                                                output.data(),
                                                                dims,
                                                                rowChunks,
                                                                partials.data(),
                                                                parallel,
                                                                conversion);
    return output;
}

// outer, reduced, inner
using ReduceF16Shape = std::tuple<size_t, size_t, size_t>;
using ReduceF16Params = std::tuple<ReduceF16Shape, Algorithm, size_t>;

std::string algorithmName(Algorithm algorithm) {
    switch (algorithm) {
    case Algorithm::ReduceSum:
        return "Sum";
    case Algorithm::ReduceMean:
        return "Mean";
    case Algorithm::ReduceProd:
        return "Prod";
    case Algorithm::ReduceL1:
        return "L1";
    case Algorithm::ReduceL2:
        return "L2";
    default:
        return "Unknown";
    }
}

// Inputs exact in f16. Mean and L2 read values about 11: an f16 accumulator would stop growing (a sum of values about
// 11 stalls at 32768) or overflow (a sum above 65504), although the mean and the L2 norm fit f16. Sum and L1 read
// values of both signs (L1 within [-1, 1), so that the L1 norm fits f16). Prod reads values close to 1, so that the
// long products stay in the f16 range.
std::vector<ov::float16> makeInput(size_t size, Algorithm algorithm) {
    std::mt19937 gen(static_cast<unsigned>(size));
    std::uniform_real_distribution<float> around11(10.0F, 12.0F);
    std::uniform_real_distribution<float> mixed(-12.0F, 12.0F);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    std::vector<ov::float16> input(size);
    for (auto& value : input) {
        switch (algorithm) {
        case Algorithm::ReduceMean:
        case Algorithm::ReduceL2:
            value = ov::float16(around11(gen));
            break;
        case Algorithm::ReduceProd:
            value = ov::float16(1.0F + aroundOne(gen));
            break;
        case Algorithm::ReduceL1:
            value = ov::float16(unit(gen));
            break;
        default:
            value = ov::float16(mixed(gen));
            break;
        }
    }
    return input;
}

class ReduceF16KernelTest : public testing::TestWithParam<ReduceF16Params> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceF16Params>& obj) {
        const auto& [shape, algorithm, rowChunks] = obj.param;
        const auto& [outer, reduced, inner] = shape;
        return algorithmName(algorithm) + "_O" + std::to_string(outer) + "_R" + std::to_string(reduced) + "_I" +
               std::to_string(inner) + "_chunks" + std::to_string(rowChunks);
    }
};

// The kernel is compared with a double reference, within the bound of an f32 accumulation ((n + 1) * 2^-24 of the
// sum of the absolute values of the terms, or of the product) plus one f16 rounding of the result (2^-11 relative).
TEST_P(ReduceF16KernelTest, MatchesDoubleReference) {
    const auto& [shape, algorithm, rowChunks] = GetParam();
    const auto& [outer, reduced, inner] = shape;
    const ReduceF16Dims dims{outer, reduced, inner};
    const auto input = makeInput(outer * reduced * inner, algorithm);
    std::vector<ov::float16> output(outer * inner);
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, algorithm, rowChunks));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);

    ov::intel_cpu::reduceF16(input.data(), output.data(), dims, algorithm, rowChunks, partials.data(), parallel);

    const double accumulationError = std::ldexp(static_cast<double>(reduced + 1), -24);
    const double roundingError = std::ldexp(1.0, -11);
    for (size_t o = 0; o < outer; ++o) {
        for (size_t i = 0; i < inner; ++i) {
            double ref = algorithm == Algorithm::ReduceProd ? 1.0 : 0.0;
            double magnitude = 0.0;
            for (size_t r = 0; r < reduced; ++r) {
                const auto x = static_cast<double>(static_cast<float>(input[(o * reduced + r) * inner + i]));
                switch (algorithm) {
                case Algorithm::ReduceProd:
                    ref *= x;
                    break;
                case Algorithm::ReduceL2:
                    ref += x * x;
                    magnitude += x * x;
                    break;
                case Algorithm::ReduceL1:
                    ref += std::fabs(x);
                    magnitude += std::fabs(x);
                    break;
                default:
                    ref += x;
                    magnitude += std::fabs(x);
                    break;
                }
            }
            double tolerance = 0.0;
            if (algorithm == Algorithm::ReduceProd) {
                tolerance = (accumulationError + roundingError) * std::fabs(ref);
            } else if (algorithm == Algorithm::ReduceL2) {
                // the square root halves the relative error of the sum of squares
                ref = std::sqrt(ref);
                tolerance = (accumulationError + roundingError) * ref;
            } else {
                if (algorithm == Algorithm::ReduceMean) {
                    ref /= static_cast<double>(reduced);
                    magnitude /= static_cast<double>(reduced);
                }
                tolerance = accumulationError * magnitude + roundingError * std::fabs(ref);
            }
            // smallest f16 subnormal: the rounding of a result close to 0
            tolerance += std::ldexp(1.0, -24);
            const auto actual = static_cast<double>(static_cast<float>(output[o * inner + i]));
            ASSERT_TRUE(std::isfinite(actual)) << "o=" << o << " i=" << i << " ref=" << ref;
            ASSERT_NEAR(actual, ref, tolerance) << "o=" << o << " i=" << i;
        }
    }
}

std::vector<ReduceF16Shape> kernelShapes() {
    std::vector<ReduceF16Shape> shapes;
    for (const size_t outer : {1, 3}) {
        // odd and vector-sized inner extents, up to the reduction over the 112x112 spatial axes of an SE block
        for (const size_t reduced : {1, 7, 49, 12544, 65536}) {
            for (const size_t inner : {1, 2, 3, 7, 8, 9, 15, 16, 17, 33}) {
                shapes.emplace_back(outer, reduced, inner);
            }
        }
        // the 7x7 spatial axes of an SE block with 1152 channels (nspc), and an odd channel count
        for (const size_t reduced : {1, 7, 49}) {
            for (const size_t inner : {1152, 1153}) {
                shapes.emplace_back(outer, reduced, inner);
            }
        }
    }
    // a second column kernel after the 32-channel one (scalar for 33, 4 channels for 36), on the last of 2 rows
    shapes.emplace_back(1, 2, 33);
    shapes.emplace_back(1, 2, 36);
    return shapes;
}

// 1: each output reduced by one task. 3 and 16: the reduced axis split into chunks combined afterwards (16 chunks
// leave some chunks empty when the reduced axis is shorter).
INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel,
                         ReduceF16KernelTest,
                         testing::Combine(testing::ValuesIn(kernelShapes()),
                                          testing::Values(Algorithm::ReduceSum,
                                                          Algorithm::ReduceMean,
                                                          Algorithm::ReduceProd,
                                                          Algorithm::ReduceL1,
                                                          Algorithm::ReduceL2),
                                          testing::Values(1, 3, 16)),
                         ReduceF16KernelTest::getTestCaseName);

// The reduced axis is split only when the outputs give fewer tasks than threads.
// A sum above the f16 range gives inf, and a NaN in a row gives NaN, with and without splitting the rows.
class ReduceF16SpecialValuesTest : public testing::TestWithParam<size_t> {};

TEST_P(ReduceF16SpecialValuesTest, OverflowAndNaN) {
    const size_t rowChunks = GetParam();
    constexpr size_t reduced = 64;
    constexpr size_t inner = 3;
    // column 0: 64 * 16384 overflows f16; column 1: one NaN; column 2: 64 * 1 = 64 (finite)
    std::vector<ov::float16> input(reduced * inner);
    for (size_t r = 0; r < reduced; ++r) {
        input[(r * inner) + 0] = ov::float16(16384.0F);
        input[(r * inner) + 1] = ov::float16(r == reduced / 2 ? std::numeric_limits<float>::quiet_NaN() : 1.0F);
        input[(r * inner) + 2] = ov::float16(1.0F);
    }
    std::vector<ov::float16> output(inner);
    const ReduceF16Dims dims{1, reduced, inner};
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, Algorithm::ReduceSum, rowChunks));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);

    ov::intel_cpu::reduceF16(input.data(),
                             output.data(),
                             dims,
                             Algorithm::ReduceSum,
                             rowChunks,
                             partials.data(),
                             parallel);

    EXPECT_TRUE(std::isinf(static_cast<float>(output[0])) && static_cast<float>(output[0]) > 0.0F);
    EXPECT_TRUE(std::isnan(static_cast<float>(output[1])));
    EXPECT_EQ(static_cast<float>(output[2]), 64.0F);
}

// The same through the f64 merges of the lanes of contiguous runs and of the chunks of rows: 4 runs of 67 values (the
// last 3 in the scalar tail).
TEST_P(ReduceF16SpecialValuesTest, ContiguousRunsOverflowAndNaN) {
    const size_t rowChunks = GetParam();
    constexpr size_t outer = 4;
    constexpr size_t reduced = 67;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    // run 0: 67 * 16384 overflows f16; run 1: one NaN; run 2: one inf; run 3: inf and -inf (in the scalar tail)
    std::vector<ov::float16> input(outer * reduced, ov::float16(1.0F));
    std::fill_n(input.begin(), reduced, ov::float16(16384.0F));
    input[reduced + 33] = ov::float16(nan);
    input[(2 * reduced) + 5] = ov::float16(inf);
    input[3 * reduced] = ov::float16(inf);
    input[(4 * reduced) - 1] = ov::float16(-inf);
    std::vector<ov::float16> output(outer);
    const ReduceF16Dims dims{outer, reduced, 1};
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, Algorithm::ReduceSum, rowChunks));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);

    ov::intel_cpu::reduceF16(input.data(),
                             output.data(),
                             dims,
                             Algorithm::ReduceSum,
                             rowChunks,
                             partials.data(),
                             parallel);

    EXPECT_EQ(static_cast<float>(output[0]), inf);
    EXPECT_TRUE(std::isnan(static_cast<float>(output[1])));
    EXPECT_EQ(static_cast<float>(output[2]), inf);
    EXPECT_TRUE(std::isnan(static_cast<float>(output[3])));
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel, ReduceF16SpecialValuesTest, testing::Values(1, 4));

// The layout assumption of the structure-coupled cases below (SumMergeTest, the ExactOutput cases with fixed offsets):
// the contiguous kernels (reduce_f16_kernels.inl) read blocks of kLaneBlock values, each value of a block in one f32
// lane of one accumulator; their comments name the lanes. Their expected results are exact whatever the layout: the
// layout only decides which values meet in an f32 lane, i.e. how hard the case is.
constexpr size_t kLaneBlock = 32;

// The partial sums of the lanes of a contiguous run and of the chunks of rows are added in f64: large partial sums
// of opposite signs cancel exactly, whatever lanes and chunks the values fall into. [1, 32768] over the last axis.
using ReduceF16SumMergeParams = std::tuple<Algorithm, size_t>;

class ReduceF16SumMergeTest : public testing::TestWithParam<ReduceF16SumMergeParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceF16SumMergeParams>& obj) {
        const auto& [algorithm, rowChunks] = obj.param;
        return algorithmName(algorithm) + "_chunks" + std::to_string(rowChunks);
    }

protected:
    static constexpr size_t kReduced = 32768;
    static constexpr size_t kBlocks = kReduced / kLaneBlock;

    // The result for the input `input` of kReduced values, whose exact sum is 1.
    static float reduceToOne(const std::vector<ov::float16>& input, Algorithm algorithm, size_t rowChunks) {
        const ReduceF16Dims dims{1, kReduced, 1};
        std::vector<ov::float16> output(1);
        std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, algorithm, rowChunks));
        ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
        ov::intel_cpu::reduceF16(input.data(), output.data(), dims, algorithm, rowChunks, partials.data(), parallel);
        return static_cast<float>(output[0]);
    }

    // 1 for ReduceSum, 1 / 32768 = 2^-15 (an f16 subnormal) for ReduceMean
    static float expected(Algorithm algorithm) {
        return algorithm == Algorithm::ReduceMean ? std::ldexp(1.0F, -15) : 1.0F;
    }
};

// Large lane partials of opposite signs: in each block of 32 values, 32768 at offset 0 and -32768 at offset 8; 1 at
// offset 16 of the last block.
TEST_P(ReduceF16SumMergeTest, LargePartialsOfOppositeSigns) {
    const auto& [algorithm, rowChunks] = GetParam();
    std::vector<ov::float16> input(kReduced, ov::float16(0.0F));
    for (size_t b = 0; b < kBlocks; ++b) {
        input[kLaneBlock * b] = ov::float16(32768.0F);
        input[(kLaneBlock * b) + 8] = ov::float16(-32768.0F);
    }
    input[kReduced - 16] = ov::float16(1.0F);
    EXPECT_EQ(reduceToOne(input, algorithm, rowChunks), expected(algorithm));
}

// In each block of 32 values, 32768 at offsets 0 and 16 and -32768 at offsets 24 and 28; 1 at offset 8 of the last
// block. From 512 values on the blocks alternate between accumulators 0 to 3 and 4 to 7, and offsets 0, 8, 16 and
// 24, 28 go to lane 0 of accumulators k and k + 4: with one chunk, lane partials of 2^24 (accumulators 0, 2, 4, 6),
// -2^25 (3 and 7) and 1 (5). An f32 merge that adds the 1 to a large partial before they cancel (1 + 2^24 is 2^24 and
// 1 - 2^25 is -2^25 in f32) gives 0.
TEST_P(ReduceF16SumMergeTest, OppositeLanePartials) {
    const auto& [algorithm, rowChunks] = GetParam();
    std::vector<ov::float16> input(kReduced, ov::float16(0.0F));
    for (size_t b = 0; b < kBlocks; ++b) {
        input[kLaneBlock * b] = ov::float16(32768.0F);
        input[(kLaneBlock * b) + 16] = ov::float16(32768.0F);
        input[(kLaneBlock * b) + 24] = ov::float16(-32768.0F);
        input[(kLaneBlock * b) + 28] = ov::float16(-32768.0F);
    }
    input[kReduced - 24] = ov::float16(1.0F);
    EXPECT_EQ(reduceToOne(input, algorithm, rowChunks), expected(algorithm));
}

// First half: 512 values 32768 and a 1 (2^24 + 1, not an f32 value), second half: 512 values -32768. With 2 chunks,
// the partial result of the first chunk keeps the 1 only in f64.
TEST_P(ReduceF16SumMergeTest, CancellationAcrossChunks) {
    const auto& [algorithm, rowChunks] = GetParam();
    std::vector<ov::float16> input(kReduced, ov::float16(0.0F));
    for (size_t b = 0; b < kBlocks / 2; ++b) {
        input[kLaneBlock * b] = ov::float16(32768.0F);
        input[(kReduced / 2) + (kLaneBlock * b) + 8] = ov::float16(-32768.0F);
    }
    input[16] = ov::float16(1.0F);
    EXPECT_EQ(reduceToOne(input, algorithm, rowChunks), expected(algorithm));
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel,
                         ReduceF16SumMergeTest,
                         testing::Combine(testing::Values(Algorithm::ReduceSum, Algorithm::ReduceMean),
                                          testing::Values(1, 2, 3, 16)),
                         ReduceF16SumMergeTest::getTestCaseName);

constexpr uint16_t kF16Inf = 0x7C00;
constexpr uint16_t kF16SignBit = 0x8000;

std::string hexBits(uint32_t bits) {
    std::ostringstream s;
    s << "0x" << std::hex << bits;
    return s.str();
}

bool isInfOrNaN(uint32_t bits) {
    return (bits & kF16Inf) == kF16Inf;
}

bool isNaN(uint32_t bits) {
    return isInfOrNaN(bits) && (bits & 0x3FFU) != 0;
}

// The same f16 result: the same bits, or NaN in both (the payload depends on the order of the operands).
bool sameResult(ov::float16 a, ov::float16 b) {
    return a.to_bits() == b.to_bits() || (isNaN(a.to_bits()) && isNaN(b.to_bits()));
}

// Expects the same results (bits, or NaN in both) from two ways of reducing; false after a failure.
bool expectSameResults(const std::vector<ov::float16>& actual,
                       const std::vector<ov::float16>& expected,
                       const std::string& what) {
    size_t mismatches = 0;
    for (size_t j = 0; j < actual.size(); ++j) {
        if (!sameResult(actual[j], expected[j]) && mismatches++ == 0) {
            ADD_FAILURE() << what << ": output " << j << " gives " << hexBits(actual[j].to_bits()) << ", expected "
                          << hexBits(expected[j].to_bits());
        }
    }
    EXPECT_EQ(mismatches, 0U) << what;
    return mismatches == 0;
}

// f32 -> f16 bits, round to nearest even (FCVTN)
uint16_t f32ToF16Bits(float f) {
    return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(f))), 0);
}

// The value of the f16 `bits` in units of 2^-25, so that the midpoints are integers too; kF16Inf gives 65536, the next
// step above 65504.
int64_t f16Units(uint32_t bits) {
    const uint32_t exponent = bits >> 10U;
    const uint32_t mantissa = bits & 0x3FFU;
    return exponent == 0 ? int64_t{2} * mantissa : static_cast<int64_t>(mantissa | 0x400U) << exponent;
}

// num * 2^-24 / den (den > 0) rounded once to the nearest f16, ties to even, inf from 65520 on. Integer comparisons
// only: exact while 4 * |num| and 2^42 * den stay in int64.
uint16_t exactToF16(int64_t num, int64_t den) {
    const uint16_t sign = num < 0 ? kF16SignBit : 0;
    const int64_t x = 2 * (num < 0 ? -num : num);  // |num * 2^-24| * den in units of 2^-25
    uint32_t lo = 0;                               // f16Units(lo) * den <= x < f16Units(hi) * den
    uint32_t hi = kF16Inf;
    if (x >= f16Units(hi) * den) {
        return sign | kF16Inf;
    }
    while (hi - lo > 1) {
        const uint32_t mid = (lo + hi) / 2;
        if (f16Units(mid) * den <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const int64_t twice = 2 * x;
    const int64_t midpoint = (f16Units(lo) + f16Units(hi)) * den;
    const uint32_t bits = twice < midpoint ? lo : (twice > midpoint ? hi : ((lo & 1U) != 0 ? hi : lo));
    return static_cast<uint16_t>(sign | bits);
}

// v * 2^e (v >= 0 finite, any exponent e) rounded once to the nearest f16, ties to even, inf from 65520 on, with the
// sign `negative`. v is scaled to the f16 step of its binade and rounded to an integer (exact in f64).
uint16_t roundToF16(bool negative, double v, int64_t e) {
    const uint16_t sign = negative ? kF16SignBit : 0;
    int exponent = 0;
    const double m = 2.0 * std::frexp(v, &exponent);  // [1, 2), or 0
    e += exponent - 1;
    if (m == 0.0 || e < -26) {  // below 2^-25: 0
        return sign;
    }
    if (e > 15) {
        return sign | kF16Inf;
    }
    const auto binade = static_cast<int>(std::max<int64_t>(e, -14));
    // the value in f16 steps of the binade (2^(binade - 10)), rounded to nearest even (the default rounding mode)
    auto steps = static_cast<uint32_t>(std::nearbyint(std::ldexp(m, static_cast<int>(e) - binade + 10)));
    if (e < -14) {
        return static_cast<uint16_t>(sign | steps);  // a subnormal (or 2^-14 after rounding)
    }
    auto biased = static_cast<uint32_t>(binade + 15);
    if (steps == 2048) {
        steps = 1024;
        ++biased;
    }
    return biased > 30 ? static_cast<uint16_t>(sign | kF16Inf)
                       : static_cast<uint16_t>(sign | (biased << 10U) | (steps - 1024));
}

// A finite f16 value in units of 2^-24 (exact: the f16 values are multiples of 2^-24).
int64_t units24(ov::float16 x) {
    return static_cast<int64_t>(std::ldexp(static_cast<double>(static_cast<float>(x)), 24));
}

// ReduceSum, ReduceMean or ReduceL1 of each of the `rows` rows of `len` values, exact, rounded once to f16.
std::vector<uint16_t> exactRowResults(const std::vector<ov::float16>& input,
                                      size_t len,
                                      size_t rows,
                                      Algorithm algorithm) {
    std::vector<uint16_t> results(rows);
    for (size_t o = 0; o < rows; ++o) {
        int64_t sum = 0;
        for (size_t r = 0; r < len; ++r) {
            const int64_t u = units24(input[(o * len) + r]);
            sum += algorithm == Algorithm::ReduceL1 && u < 0 ? -u : u;
        }
        results[o] = exactToF16(sum, algorithm == Algorithm::ReduceMean ? static_cast<int64_t>(len) : 1);
    }
    return results;
}

// Values k * 2^exponent, k uniform in [-kMax, kMax] with kMax <= 2047 and len * kMax < 2^24: exact in f16, and every
// partial sum of a row (any lanes, any chunks of rows) is a multiple of 2^exponent below 2^24 * 2^exponent in
// magnitude, exact in f32. The kernels then return the exact result rounded once.
std::vector<ov::float16> exactlySummableInput(size_t size, size_t len, int exponent, unsigned seed) {
    const auto kMax = static_cast<int>(std::min<size_t>(2047, ((size_t{1} << 24U) - 1) / len));
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> k(-kMax, kMax);
    std::vector<ov::float16> input(size);
    for (auto& value : input) {
        value = ov::float16(std::ldexp(static_cast<float>(k(gen)), exponent));
    }
    return input;
}

// `rows` contiguous rows of `len` values reduced by reduceF16 (one chunk of rows) and with each conversion the CPU
// runs.
std::vector<std::pair<std::string, std::vector<ov::float16>>> reduceRowsEveryWay(const std::vector<ov::float16>& input,
                                                                                 size_t len,
                                                                                 size_t rows,
                                                                                 Algorithm algorithm) {
    std::vector<std::pair<std::string, std::vector<ov::float16>>> outputs;
    const ReduceF16Dims dims{rows, len, 1};
    std::vector<ov::float16> output(rows);
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, algorithm, 1));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    ov::intel_cpu::reduceF16(input.data(), output.data(), dims, algorithm, 1, partials.data(), parallel);
    outputs.emplace_back("reduceF16", output);
    for (const auto conversion : supportedConversions()) {
        reduceRows(conversion, algorithm, input.data(), len, rows, output.data());
        outputs.emplace_back(conversionName(conversion), output);
    }
    return outputs;
}

// Expects the f16 bits `expected` of each row from every way of reducing the rows; false after a failure.
bool expectEveryWay(const std::vector<ov::float16>& input,
                    size_t len,
                    size_t rows,
                    Algorithm algorithm,
                    const std::vector<uint16_t>& expected,
                    const std::string& what = {}) {
    bool ok = true;
    for (const auto& [name, output] : reduceRowsEveryWay(input, len, rows, algorithm)) {
        for (size_t o = 0; o < rows; ++o) {
            if (output[o].to_bits() != expected[o]) {
                ADD_FAILURE() << what << " " << algorithmName(algorithm) << " len=" << len << " rows=" << rows << " "
                              << name << ": row " << o << " gives " << hexBits(output[o].to_bits()) << ", expected "
                              << hexBits(expected[o]);
                ok = false;
                break;
            }
        }
    }
    return ok;
}

// `rows` copies of a row of `len` zeros with the f16 `values` at their offsets.
std::vector<ov::float16> rowsWith(size_t len, size_t rows, const std::vector<std::pair<size_t, uint16_t>>& values) {
    std::vector<ov::float16> input(len * rows, ov::float16(0.0F));
    for (size_t o = 0; o < rows; ++o) {
        for (const auto& [offset, bits] : values) {
            input[(o * len) + offset] = ov::float16::from_bits(bits);
        }
    }
    return input;
}

// Values of opposite signs in different lanes cancel exactly: 65504, 2^-10 and -65504 at offsets 0, 8 and 16 of [1, 32]
// (lane 0 of the accumulators 0, 1 and 2) sum to 2^-10. Accumulated in f16 (the ACL f16 kernel), 65504 + 2^-10 is
// 65504 and the sum is 0. 3 rows: two reduced together, and a last one.
TEST(ReduceF16ExactOutputTest, CancellationAcrossLanes) {
    const auto input = rowsWith(32, 3, {{0, 0x7BFF}, {8, 0x1400}, {16, 0xFBFF}});
    EXPECT_TRUE(expectEveryWay(input, 32, 3, Algorithm::ReduceSum, std::vector<uint16_t>(3, 0x1400)));   // 2^-10
    EXPECT_TRUE(expectEveryWay(input, 32, 3, Algorithm::ReduceMean, std::vector<uint16_t>(3, 0x0200)));  // 2^-15
}

// The same without a layout: 32768, 2^-8 and -32768 at every triple of distinct offsets of rows of 64 values. Every
// partial sum, in any lanes and any order, is exact in f32 (32768 + 2^-8 needs 24 bits): the sum is 2^-8, the mean
// 2^-14.
TEST(ReduceF16ExactOutputTest, CancellationAtEveryOffset) {
    constexpr size_t len = 64;
    std::vector<ov::float16> input;
    for (size_t a = 0; a < len; ++a) {
        for (size_t b = 0; b < len; ++b) {
            for (size_t c = 0; c < len; ++c) {
                if (a == b || a == c || b == c) {
                    continue;
                }
                const size_t row = input.size();
                input.resize(row + len, ov::float16(0.0F));
                input[row + a] = ov::float16(32768.0F);
                input[row + b] = ov::float16(std::ldexp(1.0F, -8));
                input[row + c] = ov::float16(-32768.0F);
            }
        }
    }
    const size_t rows = input.size() / len;
    EXPECT_TRUE(expectEveryWay(input, len, rows, Algorithm::ReduceSum, std::vector<uint16_t>(rows, 0x1C00)));
    EXPECT_TRUE(expectEveryWay(input, len, rows, Algorithm::ReduceMean, std::vector<uint16_t>(rows, 0x0400)));
}

// One rounding from the f64 sum to f16: 1 + 2^-11 + 2^-24 (offsets 0, 8 and 16) is above the midpoint 1 + 2^-11 and
// rounds to 1 + 2^-10. Rounded to f32 first it is the midpoint (2^-24 is half an f32 step, the tie goes to even), which
// rounds to 1 (0x3C00). The mean, 2^-5 * (1 + 2^-11 + 2^-24), rounds to 2^-5 * (1 + 2^-10) the same way. 3 and 5 rows
// (groups of rows and a last one).
TEST(ReduceF16ExactOutputTest, NoDoubleRounding) {
    for (const size_t rows : {3, 5}) {
        const auto input = rowsWith(32, rows, {{0, 0x3C00}, {8, 0x1000}, {16, 0x0001}});
        EXPECT_TRUE(expectEveryWay(input, 32, rows, Algorithm::ReduceSum, std::vector<uint16_t>(rows, 0x3C01)));
        EXPECT_TRUE(expectEveryWay(input, 32, rows, Algorithm::ReduceMean, std::vector<uint16_t>(rows, 0x2801)));
        EXPECT_TRUE(expectEveryWay(input, 32, rows, Algorithm::ReduceL1, std::vector<uint16_t>(rows, 0x3C01)));
    }
}

// The same when the row is split into chunks of rows: 1, 2^-11 and 2^-24 far apart in one row of 12291 values, in
// different chunks or (one chunk) in different accumulators.
TEST(ReduceF16ExactOutputTest, NoDoubleRoundingAcrossChunks) {
    constexpr size_t len = 12291;
    const auto input = rowsWith(len, 1, {{0, 0x3C00}, {4104, 0x1000}, {8209, 0x0001}});
    const ReduceF16Dims dims{1, len, 1};
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    for (const auto algorithm : {Algorithm::ReduceSum, Algorithm::ReduceMean}) {
        const auto expected = exactRowResults(input, len, 1, algorithm);
        if (algorithm == Algorithm::ReduceSum) {
            ASSERT_EQ(expected[0], 0x3C01);
        }
        for (const size_t rowChunks : {1, 2, 3, 4, 16}) {
            std::vector<ov::float16> output(1);
            std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, algorithm, rowChunks));
            ov::intel_cpu::reduceF16(input.data(),
                                     output.data(),
                                     dims,
                                     algorithm,
                                     rowChunks,
                                     partials.data(),
                                     parallel);
            EXPECT_EQ(hexBits(output[0].to_bits()), hexBits(expected[0]))
                << algorithmName(algorithm) << " rowChunks=" << rowChunks;
        }
    }
}

// The overflow midpoint: 65504 + 15.9921875 + 0.007568359375 = 65519.999755859375, below 65520 (the midpoint between
// 65504 and inf), rounds to 65504. Rounded to f32 first, it is 65520: inf. The mean (/ 32), 2047.49999..., rounds to
// 2047, where 65520 / 32 = 2047.5 ties to 2048. Exactly 65520 (65504 + 16): inf and the tie 2048. Offsets 0, 1, 2:
// three f32 lanes. 5 rows: 4 at a time, then a last one.
TEST(ReduceF16ExactOutputTest, OverflowMidpoint) {
    struct Case {
        std::vector<std::pair<size_t, uint16_t>> values;
        uint16_t sum;
        uint16_t mean;
        uint16_t l1;
    };
    const std::array<Case, 4> cases{{{{{0, 0x7BFF}, {1, 0x4BFF}, {2, 0x1FC0}}, 0x7BFF, 0x67FF, 0x7BFF},
                                     {{{0, 0xFBFF}, {1, 0xCBFF}, {2, 0x9FC0}}, 0xFBFF, 0xE7FF, 0x7BFF},
                                     {{{0, 0x7BFF}, {1, 0x4C00}}, 0x7C00, 0x6800, 0x7C00},
                                     {{{0, 0xFBFF}, {1, 0xCC00}}, 0xFC00, 0xE800, 0x7C00}}};
    constexpr size_t len = 32;
    constexpr size_t rows = 5;
    for (const auto& c : cases) {
        const auto input = rowsWith(len, rows, c.values);
        for (const auto& [algorithm, bits] : {std::pair{Algorithm::ReduceSum, c.sum},
                                              std::pair{Algorithm::ReduceMean, c.mean},
                                              std::pair{Algorithm::ReduceL1, c.l1}}) {
            // the exact result rounded once
            ASSERT_EQ(hexBits(exactRowResults(input, len, 1, algorithm)[0]), hexBits(bits));
            EXPECT_TRUE(expectEveryWay(input, len, rows, algorithm, std::vector<uint16_t>(rows, bits)));
        }
    }
}

// Reduces one row with each conversion this CPU runs and each number of chunks of rows; expects `expected`.
void expectEveryConversionAndChunks(const std::vector<ov::float16>& input, Algorithm algorithm, uint16_t expected) {
    const ReduceF16Dims dims{1, input.size(), 1};
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    for (const auto conversion : supportedConversions()) {
        for (const size_t rowChunks : {1, 2, 3, 4, 16}) {
            std::vector<ov::float16> output(1);
            std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, algorithm, rowChunks));
            ov::intel_cpu::reduce_f16_detail::reduceF16WithConversion(input.data(),
                                                                      output.data(),
                                                                      dims,
                                                                      algorithm,
                                                                      rowChunks,
                                                                      partials.data(),
                                                                      parallel,
                                                                      conversion);
            EXPECT_EQ(hexBits(output[0].to_bits()), hexBits(expected))
                << algorithmName(algorithm) << " " << conversionName(conversion) << " rowChunks=" << rowChunks;
        }
    }
}

// The same values far apart in one row of 12291: in different chunks of rows, or (one chunk) different f32 lanes.
TEST(ReduceF16ExactOutputTest, OverflowMidpointAcrossChunks) {
    constexpr size_t len = 12291;
    for (const uint16_t sign : {0x0000, 0x8000}) {
        const auto s = [sign](uint16_t bits) {
            return static_cast<uint16_t>(sign | bits);
        };
        const auto input = rowsWith(len, 1, {{0, s(0x7BFF)}, {4104, s(0x4BFF)}, {8209, s(0x1FC0)}});
        ASSERT_EQ(hexBits(exactRowResults(input, len, 1, Algorithm::ReduceSum)[0]), hexBits(s(0x7BFF)));
        for (const auto algorithm : {Algorithm::ReduceSum, Algorithm::ReduceMean}) {
            SCOPED_TRACE("sign=" + hexBits(sign));
            expectEveryConversionAndChunks(input, algorithm, exactRowResults(input, len, 1, algorithm)[0]);
        }
    }
}

// The same for ReduceL1 (also with mixed signs): 65504 with any chunks of rows.
TEST(ReduceF16ExactOutputTest, OverflowMidpointL1AcrossChunks) {
    constexpr size_t len = 12291;
    for (const uint16_t sign : {0x0000, 0x8000}) {
        const auto s = [sign](uint16_t bits) {
            return static_cast<uint16_t>(sign | bits);
        };
        const auto input = rowsWith(len, 1, {{0, s(0x7BFF)}, {4104, 0x4BFF}, {8209, s(0x1FC0)}});
        ASSERT_EQ(hexBits(exactRowResults(input, len, 1, Algorithm::ReduceL1)[0]), hexBits(0x7BFF));
        SCOPED_TRACE("sign=" + hexBits(sign));
        expectEveryConversionAndChunks(input, Algorithm::ReduceL1, 0x7BFF);
    }
}

// ReduceL1 is exact when the f32 lane partials are: they are merged in f64 and rounded once (as ReduceSum). The rows
// hold 32 adjacent values 64 (at most 9 of them in an f32 lane of any strided layout of 4 lanes or more: 576), the rest
// of an odd integer t (values up to 32, adjacent), and values that move the sum by 2^-14 from t, a tie between two f16
// values (the f16 step is 2 from 2048 on). Every value is a multiple of 2^-14 and every lane partial stays below 2^10:
// exact in f32 (the premise). The row total (above 2^11) is not, and rounded to f32 first it is the tie, which goes to
// even: only the exact sum rounded once gives `exactRowResults`. Signs are random (ReduceL1 adds |x|).
std::vector<uint16_t> nearTieRow(uint32_t t, bool above) {
    std::vector<uint16_t> values(32, 0x5400);  // 64
    uint32_t integer = above ? t : t - 1;
    for (; integer >= 32; integer -= 32) {
        values.push_back(0x5000);  // 32
    }
    if (integer != 0) {
        values.push_back(ov::float16(static_cast<float>(integer)).to_bits());
    }
    if (above) {
        values.push_back(0x0400);  // t + 2^-14
    } else {
        values.push_back(0x3BFF);  // 1 - 2^-11 = 1 - 8 * 2^-14
        values.push_back(0x0F00);  // 7 * 2^-14: t - 2^-14
    }
    return values;
}

// Rows of `len` values: row o holds rowValues[o] (at most len values) from offset (o * 31) % len on, cyclically, with
// random signs. 31 is prime to every length used: over len rows, the small values meet every offset (the body and the
// len % 4 tail).
std::vector<ov::float16> rotatedRows(const std::vector<std::vector<uint16_t>>& rowValues,
                                     size_t len,
                                     std::mt19937& gen) {
    std::vector<ov::float16> input(rowValues.size() * len, ov::float16(0.0F));
    for (size_t o = 0; o < rowValues.size(); ++o) {
        if (rowValues[o].size() > len) {
            ADD_FAILURE() << rowValues[o].size() << " values in rows of " << len;
        }
        for (size_t k = 0; k < rowValues[o].size(); ++k) {
            const auto sign = static_cast<uint16_t>((gen() & 1U) != 0 ? 0x8000 : 0);
            input[(o * len) + (((o * 31) + k) % len)] = ov::float16::from_bits(rowValues[o][k] | sign);
        }
    }
    return input;
}

// Rows whose f32 total (the exact total rounded to f32) rounds to f16 differently than the exact total.
size_t rowsDoubleRoundingChanges(const std::vector<ov::float16>& input,
                                 size_t len,
                                 const std::vector<uint16_t>& exact) {
    size_t changes = 0;
    for (size_t o = 0; o < exact.size(); ++o) {
        int64_t sum = 0;
        for (size_t r = 0; r < len; ++r) {
            sum += std::abs(units24(input[(o * len) + r]));
        }
        changes += f32ToF16Bits(std::ldexp(static_cast<float>(sum), -24)) != exact[o] ? 1 : 0;
    }
    return changes;
}

TEST(ReduceF16ExactOutputTest, L1NearF16Ties) {
    // 2049 + 2^-14 rounds to 2050 (0x6801), 2049 in f32 to 2048; 2051 - 2^-14 to 2050, 2051 in f32 to 2052
    const std::vector<std::vector<uint16_t>> fixed{nearTieRow(2049 - 2048, true), nearTieRow(2051 - 2048, false)};
    std::mt19937 gen(37);
    for (const size_t len : {35, 36, 37, 38, 65, 66, 67, 129}) {
        for (const size_t rows : {size_t{4}, size_t{5}, size_t{63}, size_t{64}, size_t{65}, size_t{67}, len + 1}) {
            for (const auto& values : fixed) {
                const auto input = rotatedRows(std::vector<std::vector<uint16_t>>(rows, values), len, gen);
                const auto expected = exactRowResults(input, len, rows, Algorithm::ReduceL1);
                ASSERT_EQ(expected, std::vector<uint16_t>(rows, 0x6801)) << "len=" << len;
                ASSERT_EQ(rowsDoubleRoundingChanges(input, len, expected), rows) << "len=" << len;
                ASSERT_TRUE(expectEveryWay(input, len, rows, Algorithm::ReduceL1, expected));
            }
        }
    }
    // in one long row (12291 values: 12288 + a tail of 3), the 64s 385 values apart, the small values in the tail
    constexpr size_t len = 12291;
    for (const auto& values : fixed) {
        std::vector<ov::float16> input(len, ov::float16(0.0F));
        for (size_t k = 0; k < values.size(); ++k) {
            const size_t offset = k < 32 ? 385 * k : len - (values.size() - k);
            input[offset] = ov::float16::from_bits(values[k]);
        }
        ASSERT_EQ(exactRowResults(input, len, 1, Algorithm::ReduceL1)[0], 0x6801);
        expectEveryConversionAndChunks(input, Algorithm::ReduceL1, 0x6801);
    }
}

// ReduceL2 of values k * 2^e with len * k^2 < 2^24: every square and every partial sum of squares (any lanes, any
// chunks of rows) is exact in f32, and the result is sqrt(S) * 2^e rounded once, S the sum of the k^2. sqrt(S) is an
// f16 midpoint or at least 2^-24 (relative) away from one, so its f64 square root rounds to f16 as the exact one.
std::vector<uint16_t> exactL2Results(const std::vector<ov::float16>& input, size_t len, int exponent) {
    std::vector<uint16_t> results(input.size() / len);
    for (size_t o = 0; o < results.size(); ++o) {
        double s = 0.0;
        for (size_t r = 0; r < len; ++r) {
            const double k = std::ldexp(static_cast<double>(static_cast<float>(input[(o * len) + r])), -exponent);
            s += k * k;  // integers below 2^24: exact
        }
        results[o] = roundToF16(false, std::sqrt(s), exponent);
    }
    return results;
}

// Values k * 2^exponent with len * k^2 < 2^24 (k at most 2047), random signs.
std::vector<ov::float16> exactSquaresInput(size_t size, size_t len, int exponent, std::mt19937& gen) {
    const auto kMax = static_cast<int>(
        std::min(2047.0,
                 std::floor(std::sqrt(static_cast<double>((size_t{1} << 24U) - 1) / static_cast<double>(len)))));
    std::uniform_int_distribution<int> k(-kMax, kMax);
    std::vector<ov::float16> input(size);
    for (auto& value : input) {
        value = ov::float16(std::ldexp(static_cast<float>(k(gen)), exponent));
    }
    return input;
}

TEST(ReduceF16ExactOutputTest, L2ExactSquareSums) {
    std::mt19937 gen(43);
    for (const int exponent : {-24, -10, 0}) {
        const auto lengths = lengthsUpTo(33, {64, 100, 511, 1000});
        for (const size_t len : lengths) {
            for (const size_t rows : {1, 4, 5, 9}) {
                const auto input = exactSquaresInput(rows * len, len, exponent, gen);
                ASSERT_TRUE(expectEveryWay(input,
                                           len,
                                           rows,
                                           Algorithm::ReduceL2,
                                           exactL2Results(input, len, exponent),
                                           "exponent=" + std::to_string(exponent)));
            }
        }
        // one long row, also in chunks of rows
        const auto row = exactSquaresInput(12291, 12291, exponent, gen);
        SCOPED_TRACE("exponent=" + std::to_string(exponent));
        expectEveryConversionAndChunks(row, Algorithm::ReduceL2, exactL2Results(row, row.size(), exponent)[0]);
    }
}

// ReduceMean rounds the exact quotient once. Each row sums to n * m + 2^-24 or n * m - 2^-24, m the midpoint between an
// f16 value a and the next one, so the mean is just above or below m and rounds to the neighbor with an odd mantissa.
// In f32, the sum loses the 2^-24 (n * m >= 2048, where the f32 step is 2^-12), the quotient is m, and the tie goes to
// the even neighbor.
TEST(ReduceF16MeanTest, RoundsTheExactQuotientOnce) {
    for (const size_t n : {3, 5, 7, 9, 31, 33, 37, 100, 1000}) {
        // a: the smallest f16 with an even mantissa and n * a >= 2048; rows: m between a and a + 1 (+ 2^-24), m between
        // a + 1 and a + 2 (- 2^-24), and the first row negated. Expected: a + 1 (odd), a + 1 and -(a + 1).
        auto a = ov::float16(2048.0F / static_cast<float>(n)).to_bits();
        while (static_cast<double>(static_cast<float>(ov::float16::from_bits(a))) * static_cast<double>(n) < 2048.0 ||
               (a & 1U) != 0) {
            ++a;
        }
        const auto value = [](uint32_t bits) {
            return static_cast<double>(static_cast<float>(ov::float16::from_bits(static_cast<uint16_t>(bits))));
        };
        std::vector<ov::float16> input(3 * n, ov::float16(0.0F));
        const std::array<std::pair<uint32_t, bool>, 3> rows{{{a, false}, {a + 1U, false}, {a, true}}};
        for (size_t o = 0; o < rows.size(); ++o) {
            const auto& [low, negated] = rows[o];
            const double total = static_cast<double>(n) * ((value(low) + value(low + 1)) / 2);  // exact
            const auto large = ov::float16(static_cast<float>(total));
            const double rest = total - static_cast<double>(static_cast<float>(large));
            const auto small = ov::float16(static_cast<float>(rest));
            ASSERT_EQ(static_cast<double>(static_cast<float>(small)), rest) << "n=" << n;
            const uint16_t sign = negated ? kF16SignBit : 0;
            const uint16_t tiny = o == 1 ? 0x8001 : 0x0001;  // -2^-24 or 2^-24
            ov::float16* row = input.data() + (o * n);
            row[0] = ov::float16::from_bits(large.to_bits() ^ sign);
            row[n / 2] = ov::float16::from_bits(small.to_bits() ^ sign);
            row[n - 1] = ov::float16::from_bits(tiny ^ sign);
            // the f32 sum and quotient give the even neighbor
            const float f32Mean = static_cast<float>(total) / static_cast<float>(n);
            ASSERT_NE(ov::float16(f32Mean).to_bits(), static_cast<uint16_t>(a + 1U)) << "n=" << n;
        }
        const std::vector<uint16_t> expected{static_cast<uint16_t>(a + 1U),
                                             static_cast<uint16_t>(a + 1U),
                                             static_cast<uint16_t>((a + 1U) | kF16SignBit)};
        ASSERT_EQ(exactRowResults(input, n, 3, Algorithm::ReduceMean), expected) << "n=" << n;
        EXPECT_TRUE(expectEveryWay(input, n, 3, Algorithm::ReduceMean, expected, "n=" + std::to_string(n)));
    }
}

// Exactly summable rows (exactlySummableInput) with values multiples of 2^-24 (subnormals), 2^-10 and 1: the exact
// result rounded once, for rows shorter than 32 values (reduced two at a time) and around 32, 1 to 9 rows (an odd last
// row).
TEST(ReduceF16ExactOutputTest, ShortRows) {
    unsigned seed = 1;
    for (const auto algorithm : {Algorithm::ReduceSum, Algorithm::ReduceMean, Algorithm::ReduceL1}) {
        for (const int exponent : {-24, -10, 0}) {
            for (size_t len = 1; len <= 33; ++len) {
                for (size_t rows = 1; rows <= 9; ++rows) {
                    const auto input = exactlySummableInput(rows * len, len, exponent, seed++);
                    ASSERT_TRUE(expectEveryWay(input,
                                               len,
                                               rows,
                                               algorithm,
                                               exactRowResults(input, len, rows, algorithm),
                                               "exponent=" + std::to_string(exponent)));
                }
            }
        }
    }
}

// The same for long rows: around the switch at 512 values, with tails, up to 65541 values.
TEST(ReduceF16ExactOutputTest, LongRows) {
    unsigned seed = 1;
    for (const auto algorithm : {Algorithm::ReduceSum, Algorithm::ReduceMean, Algorithm::ReduceL1}) {
        for (const int exponent : {-24, -10, 0}) {
            for (const size_t len : {511, 512, 513, 1000, 4099, 8229, 65541}) {
                for (const size_t rows : {1, 2, 3}) {
                    const auto input = exactlySummableInput(rows * len, len, exponent, seed++);
                    ASSERT_TRUE(expectEveryWay(input,
                                               len,
                                               rows,
                                               algorithm,
                                               exactRowResults(input, len, rows, algorithm),
                                               "exponent=" + std::to_string(exponent)));
                }
            }
        }
    }
}

// The same with the rows split into chunks reduced in parallel and merged (rowChunks > 1): one row of 2^20 + 3 values,
// and 2 rows of 300007.
TEST(ReduceF16ExactOutputTest, ChunksOfRows) {
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    unsigned seed = 1;
    for (const auto& [outer, len] : std::vector<std::pair<size_t, size_t>>{{1, (size_t{1} << 20U) + 3}, {2, 300007}}) {
        for (const int exponent : {-24, -10, 0}) {
            const auto input = exactlySummableInput(outer * len, len, exponent, seed++);
            for (const auto algorithm : {Algorithm::ReduceSum, Algorithm::ReduceMean, Algorithm::ReduceL1}) {
                const auto expected = exactRowResults(input, len, outer, algorithm);
                const ReduceF16Dims dims{outer, len, 1};
                for (const size_t rowChunks : {2, 3, 16}) {
                    std::vector<ov::float16> output(outer);
                    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, algorithm, rowChunks));
                    ov::intel_cpu::reduceF16(input.data(),
                                             output.data(),
                                             dims,
                                             algorithm,
                                             rowChunks,
                                             partials.data(),
                                             parallel);
                    for (size_t o = 0; o < outer; ++o) {
                        EXPECT_EQ(hexBits(output[o].to_bits()), hexBits(expected[o]))
                            << algorithmName(algorithm) << " outer=" << outer << " len=" << len
                            << " exponent=" << exponent << " rowChunks=" << rowChunks << " o=" << o;
                    }
                }
            }
        }
    }
}

// reduceF16 with `conversion` and one chunk of rows.
std::vector<ov::float16> reduceWithConversion(const std::vector<ov::float16>& input,
                                              const ReduceF16Dims& dims,
                                              Algorithm algorithm,
                                              Conversion conversion) {
    std::vector<ov::float16> output(dims.outer * dims.inner);
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    ov::intel_cpu::reduce_f16_detail::reduceF16WithConversion(input.data(),
                                                              output.data(),
                                                              dims,
                                                              algorithm,
                                                              1,
                                                              nullptr,
                                                              parallel,
                                                              conversion);
    return output;
}

// Every f16 value x converts exactly with every conversion: the mean of k copies of x is x (k * x is exact in f32, and
// so is every partial sum), for rows of 8 values (one vector), 32 (one block) and 33 (a block and a tail). Zeros give
// a zero (of either sign), infs themselves, NaNs a NaN.
TEST(ReduceF16ExactOutputTest, EveryValueMeanOfCopies) {
    for (const auto conversion : supportedConversions()) {
        for (const size_t k : {8, 32, 33}) {
            std::vector<ov::float16> input(size_t{65536} * k);
            for (size_t x = 0; x < 65536; ++x) {
                std::fill_n(input.begin() + static_cast<std::ptrdiff_t>(x * k),
                            k,
                            ov::float16::from_bits(static_cast<uint16_t>(x)));
            }
            const auto output =
                reduceWithConversion(input, ReduceF16Dims{65536, k, 1}, Algorithm::ReduceMean, conversion);
            size_t mismatches = 0;
            for (uint32_t x = 0; x < 65536; ++x) {
                const uint16_t bits = output[x].to_bits();
                const bool ok = isNaN(x) ? isNaN(bits) : ((x & 0x7FFFU) == 0 ? (bits & 0x7FFFU) == 0 : bits == x);
                if (!ok && mismatches++ == 0) {
                    ADD_FAILURE() << conversionName(conversion) << " k=" << k << ": " << hexBits(x) << " gives "
                                  << hexBits(bits);
                }
            }
            EXPECT_EQ(mismatches, 0U) << conversionName(conversion) << " k=" << k;
        }
    }
}

// Every inf and NaN is caught at every offset of a block of 32 values (and in the tail of 33) among large finite
// values (65504 and -65504 alternately): the sum is that inf, or NaN.
TEST(ReduceF16ExactOutputTest, InfAndNaNAtEveryOffset) {
    std::vector<uint16_t> specials;
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        if (isInfOrNaN(bits)) {
            specials.push_back(static_cast<uint16_t>(bits));
        }
    }
    for (const size_t len : {32, 33}) {
        std::vector<ov::float16> input(specials.size() * len * len);
        for (size_t s = 0; s < specials.size(); ++s) {
            for (size_t offset = 0; offset < len; ++offset) {
                ov::float16* row = input.data() + (((s * len) + offset) * len);
                for (size_t r = 0; r < len; ++r) {
                    row[r] = ov::float16::from_bits(r % 2 == 0 ? 0x7BFF : 0xFBFF);
                }
                row[offset] = ov::float16::from_bits(specials[s]);
            }
        }
        for (const auto conversion : supportedConversions()) {
            const auto output = reduceWithConversion(input,
                                                     ReduceF16Dims{specials.size() * len, len, 1},
                                                     Algorithm::ReduceSum,
                                                     conversion);
            size_t mismatches = 0;
            for (size_t o = 0; o < output.size(); ++o) {
                const uint16_t special = specials[o / len];
                const bool ok = isNaN(special) ? isNaN(output[o].to_bits()) : output[o].to_bits() == special;
                if (!ok && mismatches++ == 0) {
                    ADD_FAILURE() << conversionName(conversion) << " len=" << len << ": " << hexBits(special)
                                  << " at offset " << o % len << " gives " << hexBits(output[o].to_bits());
                }
            }
            EXPECT_EQ(mismatches, 0U) << conversionName(conversion) << " len=" << len;
        }
    }
}

// The conversions give the same results as FCVTL (Fcvtl): the same bits, or NaN in both.
using ReduceF16PathParams = std::tuple<Algorithm, Conversion>;

class ReduceF16PathTest : public testing::TestWithParam<ReduceF16PathParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceF16PathParams>& obj) {
        const auto& [algorithm, conversion] = obj.param;
        return algorithmName(algorithm) + "_" + conversionName(conversion);
    }

protected:
    void SetUp() override {
        if (std::get<1>(GetParam()) == Conversion::Fmlal && !hasFhm()) {
            GTEST_SKIP() << "the CPU has no FEAT_FHM: FMLAL cannot run";
        }
    }

    // Rows of `len` values reduced with FCVTL and with the conversion under test.
    void expectSameAsFcvtl(const std::vector<ov::float16>& input, size_t len, const std::string& what) const {
        const auto& [algorithm, conversion] = GetParam();
        const size_t rows = input.size() / len;
        std::vector<ov::float16> expected(rows);
        std::vector<ov::float16> actual(rows);
        reduceRows(Conversion::Fcvtl, algorithm, input.data(), len, rows, expected.data());
        reduceRows(conversion, algorithm, input.data(), len, rows, actual.data());
        size_t mismatches = 0;
        for (size_t o = 0; o < rows; ++o) {
            if (sameResult(actual[o], expected[o]) || mismatches++ != 0) {
                continue;
            }
            std::ostringstream row;
            for (size_t r = 0; r < len; ++r) {
                row << " " << hexBits(input[(o * len) + r].to_bits());
            }
            ADD_FAILURE() << what << " len=" << len << ": row " << o << " gives " << hexBits(actual[o].to_bits())
                          << ", FCVTL " << hexBits(expected[o].to_bits()) << "; values" << row.str();
        }
        EXPECT_EQ(mismatches, 0U) << what << " len=" << len;
    }
};

// Every f16 value at every offset of rows of 37, 67 and 100 values: the rows are the windows of a cyclic sequence of
// the 65536 values. In bit order, neighbors have close magnitudes and one sign (inf and NaN at the end of each sign);
// in magnitude order with the two signs of each magnitude next to each other, they cancel.
TEST_P(ReduceF16PathTest, SlidingWindowsOverEveryValue) {
    std::mt19937 gen(3);
    for (const bool pairedSigns : {false, true}) {
        std::vector<uint16_t> sequence(65536);
        std::iota(sequence.begin(), sequence.end(), uint16_t{0});
        if (pairedSigns) {
            for (uint32_t m = 0; m < 0x8000; ++m) {
                const bool negativeFirst = (gen() & 1U) != 0;
                sequence[2 * m] = static_cast<uint16_t>(negativeFirst ? m | kF16SignBit : m);
                sequence[(2 * m) + 1] = static_cast<uint16_t>(negativeFirst ? m : m | kF16SignBit);
            }
        }
        for (const size_t len : {37, 67, 100}) {
            std::vector<ov::float16> rows(sequence.size() * len);
            for (size_t s = 0; s < sequence.size(); ++s) {
                for (size_t j = 0; j < len; ++j) {
                    rows[(s * len) + j] = ov::float16::from_bits(sequence[(s + j) % sequence.size()]);
                }
            }
            expectSameAsFcvtl(rows, len, pairedSigns ? "magnitude order" : "bit order");
        }
    }
}

enum class RowKind : uint8_t { Normal, Subnormal, LargeAndSubnormal, AnyBits, OneInfOrNaN, Count };

// A row of random f16 values of the kind `kind`.
void fillRow(ov::float16* row, size_t len, RowKind kind, std::mt19937& gen) {
    std::uniform_int_distribution<uint32_t> bits(0, 0xFFFF);
    std::uniform_int_distribution<uint32_t> normalExponent(8, 22);  // 2^-7 .. 2^7
    std::uniform_int_distribution<uint32_t> largeExponent(28, 30);  // 2^13 .. 65504
    for (size_t r = 0; r < len; ++r) {
        const uint32_t b = bits(gen);
        const uint32_t signAndMantissa = b & 0x83FFU;
        uint32_t value = b;
        switch (kind) {
        case RowKind::Subnormal:
            value = signAndMantissa;
            break;
        case RowKind::LargeAndSubnormal:
            value = (b & 0x4000U) != 0 ? signAndMantissa | (largeExponent(gen) << 10U) : signAndMantissa;
            break;
        case RowKind::AnyBits:
            break;
        default:
            value = signAndMantissa | (normalExponent(gen) << 10U);
            break;
        }
        row[r] = ov::float16::from_bits(static_cast<uint16_t>(value));
    }
    if (kind == RowKind::OneInfOrNaN) {
        // inf, -inf, a quiet NaN, a signaling NaN, a negative NaN
        constexpr std::array<uint16_t, 5> specials{0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFFFF};
        row[std::uniform_int_distribution<size_t>(0, len - 1)(gen)] =
            ov::float16::from_bits(specials[std::uniform_int_distribution<size_t>(0, specials.size() - 1)(gen)]);
    }
}

// Random rows of 1 to 2048 values (rows reduced two at a time, blocks of 32 values, the switch at 512 values, tails):
// normal values, subnormals, large values and subnormals, any bits, normal values and one inf or NaN.
TEST_P(ReduceF16PathTest, RandomRows) {
    std::mt19937 gen(5);
    auto lengths = lengthsUpTo(80, {95,  96,  97,  127, 128,  129,  255,  256,  257,  383,  384, 385,
                                    511, 512, 513, 515, 1000, 1023, 1024, 1025, 1531, 2047, 2048});
    std::uniform_int_distribution<size_t> anyLength(1, 2048);
    for (size_t i = 0; i < 32; ++i) {
        lengths.push_back(anyLength(gen));
    }
    constexpr auto kinds = static_cast<size_t>(RowKind::Count);
    constexpr size_t rows = 3 * kinds;
    for (const size_t len : lengths) {
        std::vector<ov::float16> input(rows * len);
        for (size_t o = 0; o < rows; ++o) {
            fillRow(input.data() + (o * len), len, static_cast<RowKind>(o % kinds), gen);
        }
        expectSameAsFcvtl(input, len, "random rows");
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel,
                         ReduceF16PathTest,
                         testing::Combine(testing::Values(Algorithm::ReduceSum,
                                                          Algorithm::ReduceMean,
                                                          Algorithm::ReduceL1,
                                                          Algorithm::ReduceL2),
                                          testing::Values(Conversion::Fmlal)),
                         ReduceF16PathTest::getTestCaseName);

// ReduceL1 is ReduceSum of |x| (the same lanes and merge), bit for bit, with every conversion, layout and chunks of
// rows: random rows of every kind (fillRow), contiguous runs of 1 to 2048 values and channels; NaN in both.
TEST(ReduceF16L1Test, EqualsSumOfAbsoluteValues) {
    std::mt19937 gen(29);
    std::vector<ReduceF16Dims> shapes;
    for (size_t len = 1; len <= 80; ++len) {
        shapes.push_back(ReduceF16Dims{15, len, 1});
    }
    for (const size_t len : {127, 128, 129, 511, 512, 513, 1000, 2047, 2048}) {
        shapes.push_back(ReduceF16Dims{15, len, 1});
    }
    for (const size_t reduced : {1, 2, 7, 33, 300}) {
        for (const size_t inner : {2, 3, 4, 8, 33, 36, 64}) {
            shapes.push_back(ReduceF16Dims{3, reduced, inner});
        }
    }
    shapes.push_back(ReduceF16Dims{1, 12291, 1});
    shapes.push_back(ReduceF16Dims{2, 3001, 3});
    constexpr auto kinds = static_cast<size_t>(RowKind::Count);
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    for (const auto& dims : shapes) {
        // one kind per output: the values of output j are input[(o * reduced + r) * inner + i]
        std::vector<ov::float16> input(dims.outer * dims.reduced * dims.inner);
        std::vector<ov::float16> row(dims.reduced);
        for (size_t j = 0; j < dims.outer * dims.inner; ++j) {
            fillRow(row.data(), row.size(), static_cast<RowKind>(j % kinds), gen);
            for (size_t r = 0; r < dims.reduced; ++r) {
                input[((((j / dims.inner) * dims.reduced) + r) * dims.inner) + (j % dims.inner)] = row[r];
            }
        }
        std::vector<ov::float16> magnitudes(input.size());
        std::transform(input.begin(), input.end(), magnitudes.begin(), [](ov::float16 x) {
            return ov::float16::from_bits(static_cast<uint16_t>(x.to_bits() & 0x7FFFU));
        });
        for (const auto conversion : supportedConversions()) {
            for (const size_t rowChunks : {1, 3, 16}) {
                const auto reduce = [&](const std::vector<ov::float16>& src, Algorithm algorithm) {
                    std::vector<ov::float16> output(dims.outer * dims.inner);
                    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, algorithm, rowChunks));
                    ov::intel_cpu::reduce_f16_detail::reduceF16WithConversion(src.data(),
                                                                              output.data(),
                                                                              dims,
                                                                              algorithm,
                                                                              rowChunks,
                                                                              partials.data(),
                                                                              parallel,
                                                                              conversion);
                    return output;
                };
                ASSERT_TRUE(expectSameResults(reduce(input, Algorithm::ReduceL1),
                                              reduce(magnitudes, Algorithm::ReduceSum),
                                              conversionName(conversion) + " [" + std::to_string(dims.outer) + ", " +
                                                  std::to_string(dims.reduced) + ", " + std::to_string(dims.inner) +
                                                  "] chunks " + std::to_string(rowChunks)));
            }
            if (dims.inner == 1) {  // the rows on the calling thread
                std::vector<ov::float16> l1(dims.outer);
                std::vector<ov::float16> sum(dims.outer);
                reduceRows(conversion, Algorithm::ReduceL1, input.data(), dims.reduced, dims.outer, l1.data());
                reduceRows(conversion, Algorithm::ReduceSum, magnitudes.data(), dims.reduced, dims.outer, sum.data());
                ASSERT_TRUE(expectSameResults(l1,
                                              sum,
                                              conversionName(conversion) + " rows of " + std::to_string(dims.reduced)));
            }
        }
    }
}

// The ReduceProd oracles, independent of how the kernels group the multiplications (lanes, accumulators, chunks of
// rows, slices). The kernels multiply in f32 and renormalize (exactly) so that the partial products stay f32-normal:
// n factors take n - 1 multiplications in any tree, each rounded once (relative error below 2^-24; the FMLAL products
// of two f16 values are exact). The f16 result r is RN16(P * (1 + t)), P the exact product, |t| <= gamma =
// (1 + 2^-24)^(n - 1) - 1, so RN16(|P| (1 - gamma)) <= |r| <= RN16(|P| (1 + gamma)), with the sign of P (RN16 is
// monotonic).
struct ProdExpectation {
    bool nan = false;  // any NaN
    uint16_t lo = 0;   // otherwise lo <= r <= hi in magnitude, with the sign of lo
    uint16_t hi = 0;
};

// f16 bits -> f32 (FCVTL, exact)
float f16Value(uint16_t bits) {
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))), 0);
}

// The product of the f16 `factors` with the IEEE rules (NaN with a NaN factor or 0 * inf, otherwise inf or 0 with
// the sign of the product), or the bounds of its f16 result. The finite nonzero product is m * 2^e in f64 with an
// exact exponent (frexp after each multiplication), within n * 2^-53 of P; the bounds also cover that. exactFactors:
// the factors of exactProdRow, whose products are exact in f32 and in f64: the exact product rounded once.
ProdExpectation prodExpectation(const std::vector<uint16_t>& factors, bool exactFactors) {
    bool negative = false;
    bool zero = false;
    bool inf = false;
    bool nan = false;
    double m = 1.0;
    int64_t e = 0;
    for (const uint16_t bits : factors) {
        negative = negative != ((bits & kF16SignBit) != 0);
        if (isNaN(bits)) {
            nan = true;
        } else if (isInfOrNaN(bits)) {
            inf = true;
        } else if ((bits & 0x7FFFU) == 0) {
            zero = true;
        } else {
            int exponent = 0;
            m = 2.0 * std::frexp(m * std::fabs(static_cast<double>(f16Value(bits))), &exponent);
            e += exponent - 1;
        }
    }
    ProdExpectation p;
    if (nan || (zero && inf)) {
        p.nan = true;
        return p;
    }
    if (zero || inf) {
        p.lo = static_cast<uint16_t>((negative ? kF16SignBit : 0) | (inf ? kF16Inf : 0));
        p.hi = p.lo;
        return p;
    }
    const auto n = static_cast<double>(factors.size());
    const double gamma =
        exactFactors ? 0.0 : std::expm1((n - 1) * std::log1p(std::ldexp(1.0, -24))) + (n * std::ldexp(1.0, -52));
    p.lo = roundToF16(negative, m * (1.0 - gamma), e);
    p.hi = roundToF16(negative, m * (1.0 + gamma), e);
    return p;
}

bool meets(uint16_t r, const ProdExpectation& p) {
    if (p.nan) {
        return isNaN(r);
    }
    const uint32_t magnitude = r & 0x7FFFU;
    return (r & kF16SignBit) == (p.lo & kF16SignBit) && magnitude >= (p.lo & 0x7FFFU) && magnitude <= (p.hi & 0x7FFFU);
}

// The factors of output j of [outer, reduced, inner].
std::vector<uint16_t> factorsOf(const std::vector<ov::float16>& input, const ReduceF16Dims& dims, size_t j) {
    const size_t o = j / dims.inner;
    const size_t i = j % dims.inner;
    std::vector<uint16_t> factors(dims.reduced);
    for (size_t r = 0; r < dims.reduced; ++r) {
        factors[r] = input[(((o * dims.reduced) + r) * dims.inner) + i].to_bits();
    }
    return factors;
}

// Expects every ReduceProd output of [outer, reduced, inner] to meet the prodExpectation of its factors; false after a
// failure.
bool expectProd(const std::vector<ov::float16>& input,
                const ReduceF16Dims& dims,
                const std::vector<ov::float16>& output,
                bool exactFactors,
                const std::string& what) {
    size_t mismatches = 0;
    for (size_t j = 0; j < output.size(); ++j) {
        const auto factors = factorsOf(input, dims, j);
        const auto p = prodExpectation(factors, exactFactors);
        if (meets(output[j].to_bits(), p) || mismatches++ != 0) {
            continue;
        }
        std::ostringstream shown;
        for (size_t r = 0; r < std::min<size_t>(factors.size(), 8); ++r) {
            shown << " " << hexBits(factors[r]);
        }
        ADD_FAILURE() << what << " [" << dims.outer << ", " << dims.reduced << ", " << dims.inner << "]: output " << j
                      << " (" << shown.str() << (factors.size() > 8 ? " ..." : "") << " ) gives "
                      << hexBits(output[j].to_bits()) << ", expected "
                      << (p.nan ? std::string("NaN") : hexBits(p.lo) + " to " + hexBits(p.hi));
    }
    EXPECT_EQ(mismatches, 0U) << what;
    return mismatches == 0;
}

// A random row of `len` factors whose products are exact in f32 under any grouping: +-2^k, +-3 * 2^k and, in about
// half the rows, one +-2047 * 2^k (odd parts below 3^7 * 2047 < 2^24 for len <= 8). Exponents mostly in [-6, 6], a
// fifth of them anywhere in the f16 range.
std::vector<uint16_t> exactProdRow(size_t len, std::mt19937& gen) {
    std::uniform_int_distribution<int> kind(0, 9);
    std::uniform_int_distribution<int> near(-6, 6);
    std::uniform_int_distribution<int> anywhere(-24, 14);
    std::uniform_int_distribution<size_t> position(0, 2 * len - 1);
    const size_t large = position(gen);  // >= len: no 2047 * 2^k in this row
    std::vector<uint16_t> row(len);
    for (size_t r = 0; r < len; ++r) {
        const int k = kind(gen) < 2 ? anywhere(gen) : near(gen);
        float value = std::ldexp(1.0F, k);
        if (r == large) {
            value = std::ldexp(2047.0F, std::min(k, 5) - 10);  // 2047 * 2^(k - 10): from 2^-24 * 2047 to 65504
        } else if (kind(gen) < 4) {
            value = std::ldexp(3.0F, std::min(k, 14) - 1);  // 3 * 2^(k - 1): 1.5 * 2^k, up to 49152
        }
        row[r] = static_cast<uint16_t>(ov::float16(value).to_bits() | ((gen() & 1U) != 0 ? kF16SignBit : 0));
    }
    return row;
}

// GCC and clang only: FPCR is read and written with MRS and MSR in inline assembly, which MSVC does not support on
// ARM64 (https://learn.microsoft.com/en-us/cpp/assembler/inline/inline-assembler).
#if defined(__aarch64__) && !defined(_MSC_VER)
// Sets the FPCR bits `Bits` on this thread, restored on destruction.
template <uint64_t Bits>
class SetFpcrBits {
public:
    SetFpcrBits() : saved(read()) {
        write(saved | Bits);
    }
    ~SetFpcrBits() {
        write(saved);
    }
    SetFpcrBits(const SetFpcrBits&) = delete;
    SetFpcrBits& operator=(const SetFpcrBits&) = delete;
    SetFpcrBits(SetFpcrBits&&) = delete;
    SetFpcrBits& operator=(SetFpcrBits&&) = delete;

private:
    static uint64_t read() {
        uint64_t fpcr = 0;
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
        return fpcr;
    }
    static void write(uint64_t fpcr) {
        __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr) : "memory");
    }
    uint64_t saved;
};

// FPCR.FZ (bit 24): f32 and f64 subnormals flushed to zero.
using FlushToZero = SetFpcrBits<uint64_t{1} << 24U>;
// FPCR.FZ16 (bit 19): f16 subnormals flushed to zero by the f16 arithmetic (FMLAL), not by the conversions (FCVTL).
using FlushF16ToZero = SetFpcrBits<uint64_t{1} << 19U>;

// FMLAL needs a compiler with the FEAT_FHM intrinsics in a target region (as reduce_f16.cpp): not clang < 16 without
// __ARM_FEATURE_FP16_FML.
#    if defined(__clang__) && __clang_major__ < 16 && !defined(__ARM_FEATURE_FP16_FML)
#        define REDUCE_F16_TEST_FMLAL 0
#    else
#        define REDUCE_F16_TEST_FMLAL 1
// Lane 0 of FMLAL(+0, a, b) on the calling thread (FEAT_FHM): a * b in f32, the f16 subnormal inputs flushed to zero
// under FPCR.FZ16. The operands go through volatile copies: a product of constants would be folded at compile time.
__attribute__((target("arch=armv8.2-a+fp16fml"))) float fmlalProduct(uint16_t a, uint16_t b) {
    const volatile uint16_t x = a;
    const volatile uint16_t y = b;
    const float32x4_t product = vfmlalq_low_f16(vdupq_n_f32(0.0F),
                                                vreinterpretq_f16_u16(vdupq_n_u16(x)),
                                                vreinterpretq_f16_u16(vdupq_n_u16(y)));
    return vgetq_lane_f32(product, 0);
}
#    endif

// ReduceProd rows of exact factors around the f16 subnormals: subnormal powers of two (2^-15 to 2^-24) and powers of
// two from 2^13 to 2^15, each chosen to keep the running product within the f16 range, random signs; the first factor
// k * 2^-24 (k odd) and, from 3 values on, the middle one 2047 * 2^t. Every grouping gives the exact product rounded
// once (odd part below 2^21).
std::vector<ov::float16> subnormalProdRows(size_t len, size_t rows, std::mt19937& gen) {
    std::uniform_int_distribution<int> subnormal(15, 24);
    std::uniform_int_distribution<int> large(13, 15);
    std::uniform_int_distribution<uint32_t> odd(1, 511);
    std::uniform_int_distribution<int> scale(-10, 5);
    std::vector<ov::float16> input(rows * len);
    for (size_t o = 0; o < rows; ++o) {
        double log2Product = 0.0;
        for (size_t r = 0; r < len; ++r) {
            float value = log2Product >= 0.0 ? std::ldexp(1.0F, -subnormal(gen)) : std::ldexp(1.0F, large(gen));
            if (r == 0) {
                value = std::ldexp(static_cast<float>((2 * odd(gen)) + 1), -24);
            } else if (len >= 3 && r == len / 2) {
                value = std::ldexp(2047.0F, scale(gen) - 10);
            }
            log2Product += std::log2(value);
            input[(o * len) + r] = ov::float16((gen() & 1U) != 0 ? -value : value);
        }
    }
    return input;
}

// Under FPCR.FZ16 FMLAL flushes the f16 subnormal inputs to zero, FCVTL does not: the FMLAL entry points run the FCVTL
// kernels instead. The other reductions of rows of subnormals give the results of FCVTL; ReduceProd of rows of exact
// factors (subnormalProdRows) gives the exact products. The kernels run on this thread (reduceContiguousRows), which
// sets FZ16.
TEST(ReduceF16FlushToZeroTest, DispatchFallsBackFromFmlalUnderFz16) {
    if (!hasFhm()) {
        GTEST_SKIP() << "the CPU has no FEAT_FHM: FMLAL cannot run";
    }
#    if REDUCE_F16_TEST_FMLAL
    constexpr uint16_t kF16MinSubnormal = 0x0001;  // 2^-24
    constexpr uint16_t kF16One = 0x3C00;
    ASSERT_EQ(fmlalProduct(kF16MinSubnormal, kF16One), std::ldexp(1.0F, -24));
    {
        FlushF16ToZero fz16;
        ASSERT_EQ(fmlalProduct(kF16MinSubnormal, kF16One), 0.0F) << "FPCR.FZ16 has no effect on FMLAL";
    }
#    endif
    std::mt19937 gen(19);
    for (const auto algorithm : {Algorithm::ReduceSum,
                                 Algorithm::ReduceMean,
                                 Algorithm::ReduceL1,
                                 Algorithm::ReduceL2,
                                 Algorithm::ReduceProd}) {
        for (const size_t len : {1, 2, 3, 4, 7, 8, 17, 31, 32, 33, 64, 100, 600}) {
            constexpr size_t rows = 9;
            std::vector<ov::float16> input(rows * len);
            if (algorithm == Algorithm::ReduceProd) {
                input = subnormalProdRows(len, rows, gen);
            } else {
                for (size_t o = 0; o < rows; ++o) {
                    fillRow(input.data() + (o * len), len, RowKind::Subnormal, gen);
                }
            }
            std::vector<ov::float16> expected(rows);
            reduceRows(Conversion::Fcvtl, algorithm, input.data(), len, rows, expected.data());
            std::vector<ov::float16> withFz16(rows);
            {
                FlushF16ToZero fz16;
                reduceRows(Conversion::Fmlal, algorithm, input.data(), len, rows, withFz16.data());
            }
            const std::string what = algorithmName(algorithm) + " len=" + std::to_string(len) + " (FZ16)";
            if (algorithm == Algorithm::ReduceProd) {
                expectProd(input, ReduceF16Dims{rows, len, 1}, expected, true, what + " Fcvtl");
                expectProd(input, ReduceF16Dims{rows, len, 1}, withFz16, true, what);
                continue;
            }
            for (size_t o = 0; o < rows; ++o) {
                EXPECT_EQ(hexBits(withFz16[o].to_bits()), hexBits(expected[o].to_bits())) << what << " row " << o;
            }
        }
    }
    // 2^-24 * 2^15 * 2^15 = 64: FMLAL under FZ16 would give 0 (2^-24 * 2^15 flushed)
    const std::vector<ov::float16> prod{ov::float16::from_bits(0x0001),
                                        ov::float16::from_bits(0x7800),
                                        ov::float16::from_bits(0x7800)};
    ov::float16 res;
    {
        FlushF16ToZero fz16;
        reduceRows(Conversion::Fmlal, Algorithm::ReduceProd, prod.data(), prod.size(), 1, &res);
    }
    EXPECT_EQ(static_cast<float>(res), 64.0F);
}

// Under FPCR.FZ, short ReduceProd rows whose first values multiply to less than the f32 normal range (six 2^-24:
// 2^-144): a nonzero finite product times inf is inf (not 0 * inf = NaN) and a product below the f16 range is 0, with
// the sign of the product (IEEE). The last factor at every offset; each row fills 8 adjacent rows of the batch, then
// one row of ones: groups of 8 rows of one pattern whatever the batching.
TEST(ReduceF16FlushToZeroTest, ProdShortRowsKeepTheRangeUnderFz) {
    struct Case {
        std::vector<uint16_t> factors;
        uint16_t expected;
    };
    const std::vector<uint16_t> tiny6(6, 0x0001);  // 2^-24
    const auto with = [](std::vector<uint16_t> factors, std::vector<uint16_t> more) {
        factors.insert(factors.end(), more.begin(), more.end());
        return factors;
    };
    const std::array<Case, 4> cases{{
        {with(tiny6, {0x7C00}), 0x7C00},                                             // 2^-144 * inf = inf
        {with(tiny6, {0x7800}), 0x0000},                                             // 2^-144 * 2^15 = 2^-129: +0
        {with({0x8001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001}, {0x7C00}), 0xFC00},  // -inf
        {with(tiny6, {0x0001, 0x7C00}), 0x7C00},                                     // 8 values: 2^-168 * inf = inf
    }};
    for (const auto& c : cases) {
        const size_t len = c.factors.size();
        std::vector<ov::float16> input;
        for (size_t offset = 0; offset < len; ++offset) {
            std::vector<uint16_t> row(c.factors.begin(), c.factors.end() - 1);
            row.insert(row.begin() + static_cast<std::ptrdiff_t>(offset), c.factors.back());
            for (size_t copy = 0; copy < 8; ++copy) {
                for (const uint16_t bits : row) {
                    input.push_back(ov::float16::from_bits(bits));
                }
            }
        }
        input.insert(input.end(), len, ov::float16(1.0F));
        const size_t rows = input.size() / len;
        for (const auto conversion : supportedConversions()) {
            std::vector<ov::float16> output(rows);
            {
                FlushToZero fz;
                volatile float f32Subnormal = std::numeric_limits<float>::denorm_min();
                ASSERT_EQ(f32Subnormal + 0.0F, 0.0F) << "FPCR.FZ has no effect";
                reduceRows(conversion, Algorithm::ReduceProd, input.data(), len, rows, output.data());
            }
            for (size_t o = 0; o + 1 < rows; ++o) {
                EXPECT_EQ(hexBits(output[o].to_bits()), hexBits(c.expected))
                    << conversionName(conversion) << " len=" << len << " row " << o;
            }
            EXPECT_EQ(hexBits(output[rows - 1].to_bits()), hexBits(0x3C00));
        }
    }
}
#endif

std::vector<ov::float16> reduceProd(const std::vector<ov::float16>& input,
                                    const ReduceF16Dims& dims,
                                    size_t rowChunks,
                                    Conversion conversion) {
    std::vector<ov::float16> output(dims.outer * dims.inner);
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, Algorithm::ReduceProd, rowChunks));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    ov::intel_cpu::reduce_f16_detail::reduceF16WithConversion(input.data(),
                                                              output.data(),
                                                              dims,
                                                              Algorithm::ReduceProd,
                                                              rowChunks,
                                                              partials.data(),
                                                              parallel,
                                                              conversion);
    return output;
}

// The range of the product does not depend on the grouping of the values (the lanes of the contiguous kernel, the
// chunks of rows): the partial products of a grouping may leave the f32 range although the product is exact in f16.
class ReduceF16ProdGroupingTest : public testing::TestWithParam<size_t> {};

TEST_P(ReduceF16ProdGroupingTest, ContiguousRunOfPartialProductsOutOfF32Range) {
    const size_t rowChunks = GetParam();
    // [1, 640] over the last axis: each block of 32 values holds 256 at offset 0 and 1/256 at offset 8 (1 elsewhere),
    // a plain f32 product per lane of 32 lanes would reach 256^20 = 2^160 (inf) in one lane and 2^-160 (0) in another.
    // [1, 2560]: the same within each of 4 chunks of rows.
    for (const auto conversion : supportedConversions()) {
        for (const size_t reduced : {640, 2560}) {
            std::vector<ov::float16> input(reduced, ov::float16(1.0F));
            for (size_t r = 0; r < reduced; r += 32) {
                input[r] = ov::float16(256.0F);
                input[r + 8] = ov::float16(1.0F / 256);
            }
            EXPECT_EQ(static_cast<float>(reduceProd(input, ReduceF16Dims{1, reduced, 1}, rowChunks, conversion)[0]),
                      1.0F)
                << "reduced=" << reduced << " " << conversionName(conversion);
        }
    }
}

TEST_P(ReduceF16ProdGroupingTest, ChunksOfRowsWithPartialProductsOutOfF32Range) {
    const size_t rowChunks = GetParam();
    // 80 rows: rows [0, 20) hold 256 (2^160 in total), rows [20, 40) hold 1/256 (2^-160 in total), the others 1. With 4
    // chunks, the partial products of chunks 0 and 1 leave the f32 range; with 1 chunk, the running product does.
    constexpr size_t reduced = 80;
    for (const auto conversion : supportedConversions()) {
        for (const size_t inner : {3, 4, 8, 16, 32, 33}) {
            std::vector<ov::float16> input(reduced * inner, ov::float16(1.0F));
            for (size_t r = 0; r < 40; ++r) {
                for (size_t i = 0; i < inner; ++i) {
                    input[(r * inner) + i] = ov::float16(r < 20 ? 256.0F : 1.0F / 256);
                }
            }
            const auto output = reduceProd(input, ReduceF16Dims{1, reduced, inner}, rowChunks, conversion);
            for (size_t i = 0; i < inner; ++i) {
                EXPECT_EQ(static_cast<float>(output[i]), 1.0F)
                    << "inner=" << inner << " i=" << i << " " << conversionName(conversion);
            }
        }
    }
}

// Products above the f16 range give inf (with the sign of the product), products below it give 0, a zero factor gives
// 0 (even after partial products above the f32 range), a NaN factor or inf * 0 gives NaN.
TEST_P(ReduceF16ProdGroupingTest, OverflowUnderflowZeroAndNaN) {
    const size_t rowChunks = GetParam();
    constexpr size_t reduced = 256;
    constexpr size_t columns = 6;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    auto value = [&](size_t r, size_t c) {
        switch (c) {
        case 0:
            return 2.0F;  // 2^256
        case 1:
            return 0.5F;  // 2^-256
        case 2:
            return r == reduced - 1 ? 0.0F : 256.0F;  // 0 after 256^255
        case 3:
            return r == reduced / 2 ? nan : 1.0F;
        case 4:
            return r == 0 ? -1.0F : 2.0F;  // -2^255
        default:
            return r == 0 ? inf : (r == reduced - 1 ? 0.0F : 1.0F);  // inf * 0
        }
    };
    auto check = [&](const std::vector<ov::float16>& output, const std::string& layout) {
        const auto out = [&](size_t c) {
            return static_cast<float>(output[c]);
        };
        EXPECT_EQ(out(0), inf) << layout;
        EXPECT_EQ(out(1), 0.0F) << layout;
        EXPECT_EQ(out(2), 0.0F) << layout;
        EXPECT_TRUE(std::isnan(out(3))) << layout;
        EXPECT_EQ(out(4), -inf) << layout;
        EXPECT_TRUE(std::isnan(out(5))) << layout;
    };
    // the columns as channels (inner = 6) and as contiguous runs (outer = 6, inner = 1)
    std::vector<ov::float16> channels(reduced * columns);
    std::vector<ov::float16> runs(reduced * columns);
    for (size_t r = 0; r < reduced; ++r) {
        for (size_t c = 0; c < columns; ++c) {
            channels[(r * columns) + c] = ov::float16(value(r, c));
            runs[(c * reduced) + r] = ov::float16(value(r, c));
        }
    }
    for (const auto conversion : supportedConversions()) {
        check(reduceProd(channels, ReduceF16Dims{1, reduced, columns}, rowChunks, conversion),
              "channels " + conversionName(conversion));
        check(reduceProd(runs, ReduceF16Dims{columns, reduced, 1}, rowChunks, conversion),
              "runs " + conversionName(conversion));
    }
}

// Reductions longer than a slice (6144 rows here) are split into slices whose exponents are summed in int64. With
// 1 and 4 chunks of rows, the run and the channels below cross several slices; 63 channels (32 + 16 + 8 + 4 + 3) cover
// every column kernel. Half the values 2, then half 0.5, give 1 exactly.
TEST_P(ReduceF16ProdGroupingTest, LongReductionsAcrossSlices) {
    const size_t rowChunks = GetParam();
    constexpr size_t half = size_t{1} << 20;
    std::vector<ov::float16> run(2 * half, ov::float16(0.5F));
    std::fill_n(run.begin(), half, ov::float16(2.0F));
    constexpr size_t rows = size_t{1} << 16;
    constexpr size_t inner = 63;
    std::vector<ov::float16> channels(rows * inner, ov::float16(0.5F));
    std::fill_n(channels.begin(), rows / 2 * inner, ov::float16(2.0F));
    for (const auto conversion : supportedConversions()) {
        EXPECT_EQ(static_cast<float>(reduceProdSliced(run, ReduceF16Dims{1, run.size(), 1}, rowChunks, conversion)[0]),
                  1.0F)
            << conversionName(conversion);
        const auto output = reduceProdSliced(channels, ReduceF16Dims{1, rows, inner}, rowChunks, conversion);
        for (size_t i = 0; i < inner; ++i) {
            EXPECT_EQ(static_cast<float>(output[i]), 1.0F) << "i=" << i << " " << conversionName(conversion);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel, ReduceF16ProdGroupingTest, testing::Values(1, 4));

// Random f16 factors of the kind `kind`: around 1 (0 and 1: the f32 roundings show in the f16 result), magnitudes from
// 2^-7 to 2^7, large values and subnormals (the ends of the f16 range), around 1 with a few zeros, infs, NaNs and
// extreme values, any bits.
ov::float16 prodFactor(size_t kind, std::mt19937& gen) {
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    std::uniform_int_distribution<uint32_t> bits(0, 0xFFFF);
    const uint32_t b = bits(gen);
    switch (kind % 6) {
    case 2:
        return ov::float16::from_bits(static_cast<uint16_t>((b & 0x83FFU) | ((8 + (b % 15)) << 10U)));
    case 3:
        return ov::float16::from_bits(
            static_cast<uint16_t>((b & 0x4000U) != 0 ? (b & 0x83FFU) | ((28 + (b % 3)) << 10U) : b & 0x83FFU));
    case 4:
        if (b % 512 == 0) {
            constexpr std::array<uint16_t, 8> specials{0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x7BFF, 0x0001, 0xFBFF};
            return ov::float16::from_bits(specials[(b >> 9U) % specials.size()]);
        }
        return ov::float16(1.0F + aroundOne(gen));
    case 5:
        return ov::float16::from_bits(static_cast<uint16_t>(b));
    default:
        return ov::float16(1.0F + aroundOne(gen));
    }
}

// ReduceProd: Fcvtl multiplies the values of each chain of multiplications one at a time, Fmlal (FEAT_FHM) the exact
// products of two consecutive values: the same chains, not always the same bits. Every result is checked against the
// exact product (prodExpectation), never against a grouping of the multiplications.
class ReduceF16ProdConversionTest : public testing::TestWithParam<Conversion> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<Conversion>& obj) {
        return conversionName(obj.param);
    }

protected:
    void SetUp() override {
        if (GetParam() == Conversion::Fmlal && !hasFhm()) {
            GTEST_SKIP() << "the CPU has no FEAT_FHM: FMLAL cannot run";
        }
    }
};

// Random factors, of one kind per output (prodFactor): within the bounds of the exact product on every path of the
// kernels: contiguous runs (rows of 1 to 63 values, 64 or more, the blocks of 32 values, the chunks after the blocks,
// the last values, groups of runs), channels (8, 4, 2, 1 vectors and fewer than 4 channels, odd and even numbers of
// rows), chunks of rows, and slices (6144 rows here).
class ReduceF16ProdBoundTest : public ReduceF16ProdConversionTest {
protected:
    static std::vector<ov::float16> makeFactors(const ReduceF16Dims& dims, std::mt19937& gen) {
        std::vector<ov::float16> input(dims.outer * dims.reduced * dims.inner);
        for (size_t o = 0; o < dims.outer; ++o) {
            for (size_t r = 0; r < dims.reduced; ++r) {
                for (size_t i = 0; i < dims.inner; ++i) {
                    input[(((o * dims.reduced) + r) * dims.inner) + i] = prodFactor((o * dims.inner) + i, gen);
                }
            }
        }
        return input;
    }

    void expectBounds(const ReduceF16Dims& dims, size_t rowChunks, std::mt19937& gen) const {
        const auto input = makeFactors(dims, gen);
        expectProd(input,
                   dims,
                   reduceProd(input, dims, rowChunks, GetParam()),
                   false,
                   "chunks " + std::to_string(rowChunks));
    }
};

TEST_P(ReduceF16ProdBoundTest, ContiguousRuns) {
    std::mt19937 gen(17);
    const auto lengths =
        lengthsUpTo(140, {159, 160, 161, 191, 255, 256, 257, 383, 1023, 1024, 1025, 1052, 2047, 8192, 8221});
    const std::array<size_t, 7> outers{1, 2, 3, 5, 9, 63, 65};
    for (size_t l = 0; l < lengths.size(); ++l) {
        const size_t outer = lengths[l] > 2048 ? 2 : outers[l % outers.size()];
        expectBounds(ReduceF16Dims{outer, lengths[l], 1}, 1, gen);
    }
    // chunks of a run
    for (const size_t rowChunks : {2, 3, 16}) {
        expectBounds(ReduceF16Dims{1, 3001, 1}, rowChunks, gen);
        expectBounds(ReduceF16Dims{2, 517, 1}, rowChunks, gen);
    }
}

TEST_P(ReduceF16ProdBoundTest, Channels) {
    std::mt19937 gen(19);
    for (const size_t reduced : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 64, 65, 101}) {
        for (const size_t inner : {2, 3, 4, 5, 8, 12, 16, 20, 24, 28, 32, 33, 35, 36, 63, 64, 100}) {
            expectBounds(ReduceF16Dims{2, reduced, inner}, 1, gen);
        }
    }
    for (const size_t rowChunks : {2, 3, 16}) {
        expectBounds(ReduceF16Dims{1, 301, 63}, rowChunks, gen);
    }
}

// Slices of 6144 rows give the products of one unsliced call (the slices end after an even number of rows or blocks:
// the pairs keep their place), also within chunks of rows longer than a slice; and they meet the bounds.
TEST_P(ReduceF16ProdBoundTest, SlicedEqualsUnsliced) {
    std::mt19937 gen(23);
    for (const size_t rowChunks : {1, 2}) {
        for (const auto& dims : {ReduceF16Dims{1, (2 * 196608) + 37, 1},
                                 ReduceF16Dims{2, 196609, 1},
                                 ReduceF16Dims{1, (2 * kShortSliceRows) + 3, 35},
                                 ReduceF16Dims{2, kShortSliceRows + 1, 63}}) {
            const auto input = makeFactors(dims, gen);
            const auto sliced = reduceProdSliced(input, dims, rowChunks, GetParam());
            const std::string what = "[" + std::to_string(dims.outer) + ", " + std::to_string(dims.reduced) + ", " +
                                     std::to_string(dims.inner) + "] chunks " + std::to_string(rowChunks);
            expectSameResults(sliced, reduceProd(input, dims, rowChunks, GetParam()), what);
            expectProd(input, dims, sliced, false, what);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel,
                         ReduceF16ProdBoundTest,
                         testing::ValuesIn(kConversions),
                         ReduceF16ProdBoundTest::getTestCaseName);

// Short contiguous rows (1 to 8 values), many of them (the kernels take groups of 8 rows, then the rows left), through
// reduceF16 (tiles of rows on several threads) and on the calling thread.
class ReduceF16ProdShortRowsTest : public ReduceF16ProdConversionTest {
protected:
    // Zeros of both signs, subnormals, the smallest normal, the largest f16, infs, quiet and signaling NaNs of both
    // signs, +-1, and normal values of odd mantissas.
    static constexpr std::array<uint16_t, 19> kSpecials{0x0000,
                                                        0x8000,
                                                        0x0001,
                                                        0x8001,
                                                        0x03FF,
                                                        0x83FF,
                                                        0x0400,
                                                        0x7BFF,
                                                        0xFBFF,
                                                        0x7C00,
                                                        0xFC00,
                                                        0x7E00,
                                                        0xFE00,
                                                        0x7C01,
                                                        0x3C00,
                                                        0xBC00,
                                                        0x5BFF,
                                                        0x3555,
                                                        0xB001};

    // The rows of `len` values meet prodExpectation, and each row gives the same result alone (one row: no group of
    // rows) as in the batch, on the calling thread and through reduceF16: the result of a row does not depend on its
    // neighbors or its place in the batch.
    void expectRows(const std::vector<ov::float16>& input,
                    size_t len,
                    bool exactFactors,
                    const std::string& what) const {
        const size_t rows = input.size() / len;
        const ReduceF16Dims dims{rows, len, 1};
        std::vector<ov::float16> callingThread(rows);
        reduceRows(GetParam(), Algorithm::ReduceProd, input.data(), len, rows, callingThread.data());
        std::vector<ov::float16> alone(rows);
        for (size_t o = 0; o < rows; ++o) {
            reduceRows(GetParam(), Algorithm::ReduceProd, input.data() + (o * len), len, 1, alone.data() + o);
        }
        const std::string shape = " len=" + std::to_string(len) + " rows=" + std::to_string(rows);
        expectProd(input, dims, alone, exactFactors, what + " alone" + shape);
        expectSameResults(callingThread, alone, what + " calling thread vs alone" + shape);
        expectSameResults(reduceProd(input, dims, 1, GetParam()), alone, what + " reduceF16 vs alone" + shape);
    }
};

// len 1: every f16 value is its own product, NaNs quieted (FCVTL, FCVTN keep the payload).
TEST_P(ReduceF16ProdShortRowsTest, EveryValueAlone) {
    std::vector<ov::float16> input(size_t{1} << 16U);
    for (size_t b = 0; b < input.size(); ++b) {
        input[b] = ov::float16::from_bits(static_cast<uint16_t>(b));
    }
    for (const size_t rows : {input.size(), size_t{37}}) {
        const std::vector<ov::float16> part(input.begin(), input.begin() + static_cast<std::ptrdiff_t>(rows));
        const ReduceF16Dims dims{rows, 1, 1};
        std::vector<ov::float16> callingThread(rows);
        reduceRows(GetParam(), Algorithm::ReduceProd, part.data(), 1, rows, callingThread.data());
        for (const auto& [name, output] : {std::pair{"reduceF16", reduceProd(part, dims, 1, GetParam())},
                                           std::pair{"calling thread", callingThread}}) {
            size_t mismatches = 0;
            for (size_t o = 0; o < rows; ++o) {
                const uint16_t bits = part[o].to_bits();
                const uint16_t expected = isNaN(bits) ? bits | 0x0200U : bits;
                if (output[o].to_bits() != expected && mismatches++ == 0) {
                    ADD_FAILURE() << name << " rows=" << rows << ": " << hexBits(bits) << " gives "
                                  << hexBits(output[o].to_bits()) << ", expected " << hexBits(expected);
                }
            }
            EXPECT_EQ(mismatches, 0U) << name << " rows=" << rows;
        }
    }
}

// len 2 to 4: every combination of the special values (19^len rows, an odd number).
TEST_P(ReduceF16ProdShortRowsTest, EverySpecialCombination) {
    for (size_t len = 2; len <= 4; ++len) {
        size_t rows = 1;
        for (size_t r = 0; r < len; ++r) {
            rows *= kSpecials.size();
        }
        std::vector<ov::float16> input(rows * len);
        for (size_t o = 0; o < rows; ++o) {
            for (size_t r = 0, k = o; r < len; ++r, k /= kSpecials.size()) {
                input[(o * len) + r] = ov::float16::from_bits(kSpecials[k % kSpecials.size()]);
            }
        }
        expectRows(input, len, false, "specials");
    }
}

// len 1 to 8, 1 to 133 rows: random factors of one kind per row (prodFactor), a quarter of them special values.
TEST_P(ReduceF16ProdShortRowsTest, RandomRows) {
    std::mt19937 gen(31);
    std::uniform_int_distribution<size_t> pick(0, kSpecials.size() - 1);
    std::bernoulli_distribution special(0.25);
    for (size_t len = 1; len <= 8; ++len) {
        for (const size_t rows : {1, 7, 8, 9, 15, 16, 17, 37, 64, 65, 133}) {
            std::vector<ov::float16> input(rows * len);
            for (size_t o = 0; o < rows; ++o) {
                for (size_t r = 0; r < len; ++r) {
                    input[(o * len) + r] =
                        special(gen) ? ov::float16::from_bits(kSpecials[pick(gen)]) : prodFactor(o, gen);
                }
            }
            expectRows(input, len, false, "random");
        }
    }
}

// len 1 to 8: rows of exact factors (exactProdRow), whose partial products are exact in f32 in any grouping: the exact
// product rounded once, the same with every conversion.
TEST_P(ReduceF16ProdShortRowsTest, ExactRows) {
    std::mt19937 gen(47);
    for (size_t len = 1; len <= 8; ++len) {
        for (const size_t rows : {8, 9, 17, 64, 65}) {
            std::vector<ov::float16> input;
            for (size_t o = 0; o < rows; ++o) {
                for (const uint16_t bits : exactProdRow(len, gen)) {
                    input.push_back(ov::float16::from_bits(bits));
                }
            }
            expectRows(input, len, true, "exact");
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel,
                         ReduceF16ProdShortRowsTest,
                         testing::ValuesIn(kConversions),
                         ReduceF16ProdShortRowsTest::getTestCaseName);

// Long chains whose running products leave the f32 range: the kernels renormalize the scaled products every few
// multiplications, so the result keeps its range, also with factors at the ends of the f16 range (65504, 2^-24) on
// both sides of the renormalizations. The values are in lane 0 of a contiguous run (1 in the other lanes) and in each
// channel; one chunk of rows.
class ReduceF16ProdRenormalizationTest : public ReduceF16ProdConversionTest {
protected:
    // `values` in lane 0 of a run and in each channel of [1, n, inner]: each result meets prodExpectation.
    void expectRunAndChannels(const std::vector<float>& values, bool exactFactors, const std::string& what) const {
        const size_t reduced = values.size();
        std::vector<ov::float16> run(32 * reduced, ov::float16(1.0F));
        for (size_t r = 0; r < reduced; ++r) {
            run[32 * r] = ov::float16(values[r]);
        }
        const ReduceF16Dims runDims{1, run.size(), 1};
        expectProd(run, runDims, reduceProd(run, runDims, 1, GetParam()), exactFactors, what + " run");
        for (const size_t inner : {3, 4, 8, 16, 32, 35}) {
            std::vector<ov::float16> channels(reduced * inner);
            for (size_t r = 0; r < reduced; ++r) {
                std::fill_n(channels.begin() + static_cast<std::ptrdiff_t>(r * inner), inner, ov::float16(values[r]));
            }
            const ReduceF16Dims dims{1, reduced, inner};
            expectProd(channels, dims, reduceProd(channels, dims, 1, GetParam()), exactFactors, what + " channels");
        }
    }
};

// Exact factors (powers of two and small odd parts: every partial product exact in f32), so every grouping gives the
// exact product rounded once; and values around 1, within the bounds.
TEST_P(ReduceF16ProdRenormalizationTest, ExactBeyondTheF32Range) {
    const float tiny = std::ldexp(1.0F, -24);  // smallest f16 subnormal
    // 1.5 * 49152^8 = 3^9 * 2^111 is above the f32 range, then 2^-120 brings the product back to 3^9 * 2^-9 (about 38)
    std::vector<float> large(16, 1.0F);
    large[0] = 1.5F;
    std::fill(large.begin() + 8, large.end(), 49152.0F);
    large.insert(large.end(), 5, tiny);
    // large and small factors alternate (2^15 * 2^-16 = 2^-1), then the product comes back: 65504 * 2^-4 = 4094
    std::vector<float> alternating;
    for (size_t i = 0; i < 16; ++i) {
        alternating.push_back(32768.0F);
        alternating.push_back(std::ldexp(1.0F, -16));
    }
    alternating.insert(alternating.end(),
                       {tiny, 65504.0F, 32768.0F, std::ldexp(1.0F, -8), 32768.0F, 32768.0F, tiny, 256.0F, 32768.0F});
    // 65504 = (2 - 2^-10) * 2^15, then 15 factors 2^-24 (up to 5 of them, or 2 pairs, between two renormalizations) and
    // 24 factors 2^15: the product is 65504. From a mantissa in [1, 2), 6 factors 2^-24 would underflow (2^-144): the
    // subnormal product would lose bits of the mantissa.
    std::vector<float> small(6, 1.0F);
    small[0] = 65504.0F;
    small.insert(small.end(), 15, tiny);
    small.insert(small.end(), 24, 32768.0F);
    for (const auto& [name, values] :
         {std::pair{"large", large}, std::pair{"alternating", alternating}, std::pair{"small", small}}) {
        std::vector<uint16_t> bits;
        for (const float value : values) {
            bits.push_back(ov::float16(value).to_bits());
        }
        const auto expected = prodExpectation(bits, true);
        ASSERT_TRUE(!expected.nan && expected.lo != 0 && expected.lo != kF16Inf) << name;
        expectRunAndChannels(values, true, name);
    }
    // values around 1 (the f32 roundings show)
    std::mt19937 gen(29);
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    std::vector<float> rounded(301);
    for (auto& value : rounded) {
        value = static_cast<float>(ov::float16(1.0F + aroundOne(gen)));
    }
    expectRunAndChannels(rounded, false, "around 1");
}

// Values around 1 of one chunk of rows across 4 slices: the accumulators carry over from slice to slice, the products
// are those of one unsliced call. The run holds the values in lane 0 (1 in the other lanes, and in the 5 values after
// the last block of 32); each channel holds its own values.
TEST_P(ReduceF16ProdRenormalizationTest, SlicedEqualsUnslicedAcrossSlices) {
    const auto conversion = GetParam();
    constexpr size_t rows = (3 * kShortSliceRows) + 7;
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    const auto value = [&]() {
        return ov::float16(1.0F + aroundOne(gen));
    };
    std::vector<ov::float16> run((32 * rows) + 5, ov::float16(1.0F));
    for (size_t r = 0; r < rows; ++r) {
        run[32 * r] = value();
    }
    constexpr size_t inner = 63;
    std::vector<ov::float16> channels(rows * inner);
    for (auto& v : channels) {
        v = value();
    }
    for (const auto& [input, dims] :
         {std::pair{run, ReduceF16Dims{1, run.size(), 1}}, std::pair{channels, ReduceF16Dims{1, rows, inner}}}) {
        const auto sliced = reduceProdSliced(input, dims, 1, conversion);
        expectSameResults(sliced, reduceProd(input, dims, 1, conversion), "inner=" + std::to_string(dims.inner));
        expectProd(input, dims, sliced, false, "inner=" + std::to_string(dims.inner));
    }
}

// The same at the slice boundaries: 6144 rows (one kernel call), 6145 (a last slice of 1 row), 2 * 6144 (two full
// slices), with 2 outputs along the outer axis for the offset of the second one; runs of 196608 values (one kernel
// call) and 196609 (a last slice of 1 value).
TEST_P(ReduceF16ProdRenormalizationTest, SlicedEqualsUnslicedAtSliceBoundaries) {
    const auto conversion = GetParam();
    std::mt19937 gen(11);
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    constexpr size_t inner = 35;
    std::vector<std::pair<std::vector<ov::float16>, ReduceF16Dims>> cases;
    for (const auto& [outer, rows] : std::vector<std::pair<size_t, size_t>>{{1, kShortSliceRows},
                                                                            {1, kShortSliceRows + 1},
                                                                            {1, 2 * kShortSliceRows},
                                                                            {2, kShortSliceRows + 1}}) {
        cases.emplace_back(std::vector<ov::float16>(outer * rows * inner), ReduceF16Dims{outer, rows, inner});
    }
    for (const size_t length : {32 * kShortSliceRows, (32 * kShortSliceRows) + 1}) {
        cases.emplace_back(std::vector<ov::float16>(length), ReduceF16Dims{1, length, 1});
    }
    for (auto& [input, dims] : cases) {
        for (auto& v : input) {
            v = ov::float16(1.0F + aroundOne(gen));
        }
        const auto sliced = reduceProdSliced(input, dims, 1, conversion);
        const std::string what = "outer=" + std::to_string(dims.outer) + " rows=" + std::to_string(dims.reduced) +
                                 " inner=" + std::to_string(dims.inner);
        expectSameResults(sliced, reduceProd(input, dims, 1, conversion), what);
        expectProd(input, dims, sliced, false, what);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel,
                         ReduceF16ProdRenormalizationTest,
                         testing::ValuesIn(kConversions),
                         ReduceF16ProdRenormalizationTest::getTestCaseName);

// The errors against the exact products (f64: products of 128 factors within 128 * 2^-53 of the exact ones, far
// below the f16 steps) of the f16 results of Fmlal (pair chains) and Fcvtl (one value at a time) where they differ:
// the outputs where both give the same bits have the same error, so the totals over all outputs differ by these only.
struct ProdErrors {
    size_t different = 0;         // outputs with different results
    size_t pairsNotNearest = 0;   // the Fmlal result is not the f16 value nearest to the exact product
    size_t singleNotNearest = 0;  // the Fcvtl result is not
    double pairsRelative = 0;
    double singleRelative = 0;
};

ProdErrors prodErrors(const std::vector<ov::float16>& input, const ReduceF16Dims& dims) {
    const auto pairs = reduceProd(input, dims, 1, Conversion::Fmlal);
    const auto single = reduceProd(input, dims, 1, Conversion::Fcvtl);
    const auto value = [](uint32_t bits) {
        return static_cast<double>(f16Value(static_cast<uint16_t>(bits)));
    };
    ProdErrors errors;
    for (size_t j = 0; j < pairs.size(); ++j) {
        if (pairs[j].to_bits() == single[j].to_bits()) {
            continue;
        }
        ++errors.different;
        double exact = 1.0;
        for (const uint16_t bits : factorsOf(input, dims, j)) {
            exact *= value(bits);
        }
        // positive finite results within the normal f16 range: their neighbors are the bits + 1 and - 1
        const auto error = [&](uint32_t bits) {
            return std::fabs(value(bits) - exact);
        };
        const auto notNearest = [&](uint32_t bits) {
            return error(bits + 1) < error(bits) || error(bits - 1) < error(bits);
        };
        errors.pairsNotNearest += notNearest(pairs[j].to_bits()) ? 1 : 0;
        errors.singleNotNearest += notNearest(single[j].to_bits()) ? 1 : 0;
        errors.pairsRelative += error(pairs[j].to_bits()) / exact;
        errors.singleRelative += error(single[j].to_bits()) / exact;
    }
    return errors;
}

// Pair chains (Fmlal) round half as often along the chains: against the exact products, their f16 results are at least
// as accurate in total as one value at a time (Fcvtl, the results of the CPUs without FEAT_FHM), in relative error and
// in results that are not the nearest f16 value. Factors around 1, channels of 8 rows and contiguous runs of 128 values
// (2M and 128K products): the f32 rounding errors change the f16 result of 1 to 3 products in 10^4, about 200 here,
// counted together (the runs alone give too few for a comparison: the merges of their 32 lanes round the same).
TEST(ReduceF16ProdAccuracyTest, PairChainsAreAtLeastAsAccurate) {
    if (!hasFhm()) {
        GTEST_SKIP() << "the CPU has no FEAT_FHM: FMLAL cannot run";
    }
    std::mt19937 gen(31);
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    ProdErrors total;
    for (const auto& dims : {ReduceF16Dims{1, 8, size_t{1} << 21}, ReduceF16Dims{size_t{1} << 17, 128, 1}}) {
        std::vector<ov::float16> input(dims.outer * dims.reduced * dims.inner);
        for (auto& value : input) {
            value = ov::float16(1.0F + aroundOne(gen));
        }
        const auto errors = prodErrors(input, dims);
        const std::string shape =
            std::to_string(dims.outer) + "x" + std::to_string(dims.reduced) + "x" + std::to_string(dims.inner);
        RecordProperty(shape + "_different", std::to_string(errors.different));
        RecordProperty(shape + "_FmlalNotNearest", std::to_string(errors.pairsNotNearest));
        RecordProperty(shape + "_FcvtlNotNearest", std::to_string(errors.singleNotNearest));
        total.different += errors.different;
        total.pairsNotNearest += errors.pairsNotNearest;
        total.singleNotNearest += errors.singleNotNearest;
        total.pairsRelative += errors.pairsRelative;
        total.singleRelative += errors.singleRelative;
    }
    EXPECT_GT(total.different, 0U);
    EXPECT_LE(total.pairsNotNearest, total.singleNotNearest);
    EXPECT_LE(total.pairsRelative, total.singleRelative);
}

using ov::intel_cpu::reduce_f16_detail::multiplyScaledProducts;
using ov::intel_cpu::reduce_f16_detail::ScaledProduct;
using ov::intel_cpu::reduce_f16_detail::scaledProductToFloat;

// 2^x as a renormalized scaled product (mantissa 2^20).
ScaledProduct powerOfTwo(int64_t x) {
    return {1048576.0F, x - 20};
}

// The exponents of the scaled products are not saturated: a running product beyond 2^(2^31) (e.g. 153391694 factors
// 2^14 in a column of a dense [306783388, 2] tensor) comes back to 1 with as many factors 2^-14, and so do partial
// products of chunks of rows beyond the int32 range.
TEST(ReduceF16ProdExponentTest, CancellationBeyondInt32) {
    const int64_t big = int64_t{1} << 31;  // above INT32_MAX
    ScaledProduct running = multiplyScaledProducts(powerOfTwo(big), powerOfTwo(big));
    EXPECT_EQ(running.e, (2 * big) - 20);
    running = multiplyScaledProducts(running, powerOfTwo(-big));
    running = multiplyScaledProducts(running, powerOfTwo(-big));
    EXPECT_EQ(scaledProductToFloat(running), 1.0F);
    // two halves of 153391694 factors 2^14 (153391694 * 14 = 2147483716 > INT32_MAX), then of as many 2^-14
    constexpr int64_t halfExponent = 153391694 / 2 * 14;
    const ScaledProduct up = multiplyScaledProducts(powerOfTwo(halfExponent), powerOfTwo(halfExponent));
    const ScaledProduct down = multiplyScaledProducts(powerOfTwo(-halfExponent), powerOfTwo(-halfExponent));
    EXPECT_EQ(scaledProductToFloat(multiplyScaledProducts(up, down)), 1.0F);
    // a partial product -1.5 * 2^(2^40) of a chunk of rows, merged with 2^(-2^40)
    const ScaledProduct partial{-1.5F * 1048576.0F, (int64_t{1} << 40) - 20};
    EXPECT_EQ(scaledProductToFloat(multiplyScaledProducts(partial, powerOfTwo(-(int64_t{1} << 40)))), -1.5F);
}

// Only the final conversion clamps the exponent: out of the int range, the result is still inf or 0 with its sign.
TEST(ReduceF16ProdExponentTest, FinalConversionOutOfRange) {
    const float inf = std::numeric_limits<float>::infinity();
    for (const int64_t e :
         {int64_t{1} << 31, int64_t{1} << 32, int64_t{1} << 40, std::numeric_limits<int64_t>::max()}) {
        EXPECT_EQ(scaledProductToFloat({1048576.0F, e}), inf) << e;
        EXPECT_EQ(scaledProductToFloat({-1048576.0F, e}), -inf) << e;
        const float small = scaledProductToFloat({1048576.0F, -e});
        EXPECT_EQ(small, 0.0F) << e;
        EXPECT_FALSE(std::signbit(small)) << e;
        const float negativeSmall = scaledProductToFloat({-1048576.0F, -e});
        EXPECT_EQ(negativeSmall, 0.0F) << e;
        EXPECT_TRUE(std::signbit(negativeSmall)) << e;
    }
    EXPECT_EQ(scaledProductToFloat({1.5F * 1048576.0F, 107}), std::ldexp(1.5F, 127));
    EXPECT_EQ(scaledProductToFloat({1048576.0F, -169}), std::ldexp(1.0F, -149));
}

TEST(ReduceF16RowChunksTest, SplitsTheReducedAxisOnlyWithoutEnoughOutputs) {
    // [1, 32, 112, 112] nspc over the spatial axes: 32 channels are one task
    EXPECT_EQ(ov::intel_cpu::reduceF16RowChunks(ReduceF16Dims{1, 12544, 32}, 16), 16U);
    // [1, 1152, 7, 7] nspc over the spatial axes: 36 tasks of 32 channels
    EXPECT_EQ(ov::intel_cpu::reduceF16RowChunks(ReduceF16Dims{1, 49, 1152}, 16), 1U);
    // [1, 32, 112, 112] ncsp over the spatial axes: 32 contiguous runs
    EXPECT_EQ(ov::intel_cpu::reduceF16RowChunks(ReduceF16Dims{32, 12544, 1}, 16), 1U);
    // one long contiguous run
    EXPECT_EQ(ov::intel_cpu::reduceF16RowChunks(ReduceF16Dims{1, 65536, 1}, 16), 16U);
    // a single thread
    EXPECT_EQ(ov::intel_cpu::reduceF16RowChunks(ReduceF16Dims{1, 65536, 1}, 1), 1U);
    // too little work to split
    EXPECT_EQ(ov::intel_cpu::reduceF16RowChunks(ReduceF16Dims{1, 7, 3}, 16), 1U);
}

struct MergeCase {
    VectorDims srcDims;
    VectorDims srcOrder;
    VectorDims dstDims;
    VectorDims dstOrder;
    std::vector<int> axes;
    bool keepDims;
    bool merged;
    ReduceF16Dims dims;
};

void checkMerge(const MergeCase& c) {
    ReduceF16Dims dims{0, 0, 0};
    ASSERT_EQ(ov::intel_cpu::mergeReduceF16Axes(c.srcDims, c.srcOrder, c.dstDims, c.dstOrder, c.axes, c.keepDims, dims),
              c.merged);
    if (c.merged) {
        EXPECT_EQ(dims.outer, c.dims.outer);
        EXPECT_EQ(dims.reduced, c.dims.reduced);
        EXPECT_EQ(dims.inner, c.dims.inner);
    }
}

const VectorDims ncsp4{0, 1, 2, 3};
const VectorDims nspc4{0, 2, 3, 1};

TEST(ReduceF16MergeAxesTest, SpatialAxesNcsp) {
    checkMerge({{1, 32, 112, 112}, ncsp4, {1, 32, 1, 1}, ncsp4, {2, 3}, true, true, {32, 12544, 1}});
}

TEST(ReduceF16MergeAxesTest, SpatialAxesNspc) {
    checkMerge({{2, 1152, 7, 7}, nspc4, {2, 1152, 1, 1}, nspc4, {2, 3}, true, true, {2, 49, 1152}});
}

TEST(ReduceF16MergeAxesTest, SingleAxis) {
    checkMerge({{2, 3, 4, 5}, ncsp4, {2, 3, 1, 5}, ncsp4, {2}, true, true, {6, 4, 5}});
    checkMerge({{2, 3, 4, 5}, nspc4, {2, 1, 4, 5}, nspc4, {1}, true, true, {40, 3, 1}});
}

TEST(ReduceF16MergeAxesTest, AxesNotAdjacentInMemory) {
    checkMerge({{2, 3, 4, 5}, ncsp4, {2, 1, 4, 1}, ncsp4, {1, 3}, true, false, {}});
    checkMerge({{2, 3, 4, 5}, nspc4, {2, 3, 1, 1}, nspc4, {0, 2}, true, false, {}});
}

TEST(ReduceF16MergeAxesTest, AxesAdjacentInNspcOnly) {
    // W and C are adjacent in nspc memory
    checkMerge({{2, 3, 4, 5}, nspc4, {2, 1, 4, 1}, nspc4, {1, 3}, true, true, {8, 15, 1}});
}

TEST(ReduceF16MergeAxesTest, AxesOfSizeOneTakeNoRoom) {
    // ncsp {1, 3} with H = 1: the reduced axes are adjacent in memory
    checkMerge({{2, 3, 1, 5}, ncsp4, {2, 1, 1, 1}, ncsp4, {1, 3}, true, true, {2, 15, 1}});
}

TEST(ReduceF16MergeAxesTest, NoKeepDims) {
    checkMerge({{2, 3, 4}, {0, 1, 2}, {2, 4}, {0, 1}, {1}, false, true, {2, 3, 4}});
    // nspc source with a planar [N, C] destination: the order of N and C is kept
    checkMerge({{2, 3, 4, 5}, nspc4, {2, 3}, {0, 1}, {2, 3}, false, true, {2, 20, 3}});
    // nspc source with a planar [N, C, W] destination: C and W are swapped, the destination is not [outer, inner]
    checkMerge({{2, 3, 4, 5}, nspc4, {2, 3, 5}, {0, 1, 2}, {2}, false, false, {}});
}

TEST(ReduceF16MergeAxesTest, EmptyAxesReduceNothing) {
    checkMerge({{2, 3, 4, 5}, ncsp4, {2, 3, 4, 5}, ncsp4, {}, true, true, {120, 1, 1}});
}

TEST(ReduceF16MergeAxesTest, InvalidAxis) {
    checkMerge({{2, 3, 4, 5}, ncsp4, {2, 3, 4, 5}, ncsp4, {4}, true, false, {}});
}

}  // namespace
