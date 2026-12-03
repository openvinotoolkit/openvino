// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/aarch64/reduce_f16.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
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

// The partial sums of the 16 lanes of a contiguous run and of the chunks of rows are added in f64: large partial sums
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

// The reported case: in each block of 32 values, 32768 at offset 0 and -32768 at offset 8; 1 at offset 16 of the last
// block.
TEST_P(ReduceF16SumMergeTest, ReportedPattern) {
    const auto& [algorithm, rowChunks] = GetParam();
    std::vector<ov::float16> input(kReduced, ov::float16(0.0F));
    for (size_t b = 0; b < kReduced / 32; ++b) {
        input[32 * b] = ov::float16(32768.0F);
        input[(32 * b) + 8] = ov::float16(-32768.0F);
    }
    input[kReduced - 16] = ov::float16(1.0F);
    EXPECT_EQ(reduceToOne(input, algorithm, rowChunks), expected(algorithm));
}

// In each block of 32 values, 32768 at offsets 0 and 16 and -32768 at offsets 24 and 28; 1 at offset 8 of the last
// block. Offsets 0, 8, 16 and 24, 28 go to lane 0 of the 4 accumulators (lanes 0, 4, 8, 12): with one chunk, lane
// partials of 2^25, 1, 2^25 and -2^26 (2^24, 1, 2^24 and -2^25 in the last of 2 chunks, 0 in the first). An f32 merge
// adding two pairs of accumulators first absorbs the 1 whatever the pairs: 1 + 2^25 or 1 - 2^26 (with one chunk), and
// 1 + 2^24 or 1 - 2^25 (with 2), round in f32 to the large term, and the result is 0.
TEST_P(ReduceF16SumMergeTest, OppositeLanePartials) {
    const auto& [algorithm, rowChunks] = GetParam();
    std::vector<ov::float16> input(kReduced, ov::float16(0.0F));
    for (size_t b = 0; b < kReduced / 32; ++b) {
        input[32 * b] = ov::float16(32768.0F);
        input[(32 * b) + 16] = ov::float16(32768.0F);
        input[(32 * b) + 24] = ov::float16(-32768.0F);
        input[(32 * b) + 28] = ov::float16(-32768.0F);
    }
    input[kReduced - 24] = ov::float16(1.0F);
    EXPECT_EQ(reduceToOne(input, algorithm, rowChunks), expected(algorithm));
}

// First half: 512 values 32768 and a 1 (2^24 + 1, not an f32 value), second half: 512 values -32768. With 2 chunks,
// the partial result of the first chunk keeps the 1 only in f64.
TEST_P(ReduceF16SumMergeTest, CancellationAcrossChunks) {
    const auto& [algorithm, rowChunks] = GetParam();
    std::vector<ov::float16> input(kReduced, ov::float16(0.0F));
    for (size_t b = 0; b < kReduced / 64; ++b) {
        input[32 * b] = ov::float16(32768.0F);
        input[(kReduced / 2) + (32 * b) + 8] = ov::float16(-32768.0F);
    }
    input[16] = ov::float16(1.0F);
    EXPECT_EQ(reduceToOne(input, algorithm, rowChunks), expected(algorithm));
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel,
                         ReduceF16SumMergeTest,
                         testing::Combine(testing::Values(Algorithm::ReduceSum, Algorithm::ReduceMean),
                                          testing::Values(1, 2, 3, 16)),
                         ReduceF16SumMergeTest::getTestCaseName);

std::vector<ov::float16> reduceProd(const std::vector<ov::float16>& input,
                                    const ReduceF16Dims& dims,
                                    size_t rowChunks) {
    std::vector<ov::float16> output(dims.outer * dims.inner);
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, Algorithm::ReduceProd, rowChunks));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    ov::intel_cpu::reduceF16(input.data(),
                             output.data(),
                             dims,
                             Algorithm::ReduceProd,
                             rowChunks,
                             partials.data(),
                             parallel);
    return output;
}

// The slicing of long ReduceProd reductions, on small tensors: slices of kShortProdSliceRows = 6144 rows (6144 rows of
// 32 values, 196608 values, for a contiguous run) instead of 6 * 2^18.
static_assert(ov::intel_cpu::reduce_f16_detail::kShortProdSliceRows == 6144);

std::vector<ov::float16> reduceProdSliced(const std::vector<ov::float16>& input,
                                          const ReduceF16Dims& dims,
                                          size_t rowChunks) {
    std::vector<ov::float16> output(dims.outer * dims.inner);
    std::vector<float> partials(ov::intel_cpu::reduceF16PartialsSize(dims, Algorithm::ReduceProd, rowChunks));
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);
    ov::intel_cpu::reduce_f16_detail::reduceProdWithShortSlices(input.data(),
                                                                output.data(),
                                                                dims,
                                                                rowChunks,
                                                                partials.data(),
                                                                parallel);
    return output;
}

// The product does not depend on the grouping of the values (the lanes of the contiguous kernel, the chunks of rows):
// the partial products of a grouping may leave the f32 range although the product is exact in f16.
class ReduceF16ProdGroupingTest : public testing::TestWithParam<size_t> {};

TEST_P(ReduceF16ProdGroupingTest, ContiguousRunOfPartialProductsOutOfF32Range) {
    const size_t rowChunks = GetParam();
    // [1, 640] over the last axis: each block of 32 values holds 256 at offset 0 and 1/256 at offset 8 (1 elsewhere),
    // a plain f32 product per lane of 32 lanes would reach 256^20 = 2^160 (inf) in one lane and 2^-160 (0) in another.
    // [1, 2560]: the same within each of 4 chunks of rows.
    for (const size_t reduced : {640, 2560}) {
        std::vector<ov::float16> input(reduced, ov::float16(1.0F));
        for (size_t r = 0; r < reduced; r += 32) {
            input[r] = ov::float16(256.0F);
            input[r + 8] = ov::float16(1.0F / 256);
        }
        EXPECT_EQ(static_cast<float>(reduceProd(input, ReduceF16Dims{1, reduced, 1}, rowChunks)[0]), 1.0F)
            << "reduced=" << reduced;
    }
}

TEST_P(ReduceF16ProdGroupingTest, ChunksOfRowsWithPartialProductsOutOfF32Range) {
    const size_t rowChunks = GetParam();
    // 80 rows: rows [0, 20) hold 256 (2^160 in total), rows [20, 40) hold 1/256 (2^-160 in total), the others 1. With 4
    // chunks, the partial products of chunks 0 and 1 leave the f32 range; with 1 chunk, the running product does.
    constexpr size_t reduced = 80;
    for (const size_t inner : {3, 4, 8, 16, 32, 33}) {
        std::vector<ov::float16> input(reduced * inner, ov::float16(1.0F));
        for (size_t r = 0; r < 40; ++r) {
            for (size_t i = 0; i < inner; ++i) {
                input[(r * inner) + i] = ov::float16(r < 20 ? 256.0F : 1.0F / 256);
            }
        }
        const auto output = reduceProd(input, ReduceF16Dims{1, reduced, inner}, rowChunks);
        for (size_t i = 0; i < inner; ++i) {
            EXPECT_EQ(static_cast<float>(output[i]), 1.0F) << "inner=" << inner << " i=" << i;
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
    check(reduceProd(channels, ReduceF16Dims{1, reduced, columns}, rowChunks), "channels");
    check(reduceProd(runs, ReduceF16Dims{columns, reduced, 1}, rowChunks), "runs");
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel, ReduceF16ProdGroupingTest, testing::Values(1, 4));

// Product of the values in order, as a scaled product renormalized after each multiplication.
float sequentialScaledProduct(const std::vector<float>& values) {
    float m = 1.0F;
    int e = 0;
    for (const float x : values) {
        m *= x;
        if (std::isfinite(m) && m != 0.0F) {
            int exponent = 0;
            m = 2.0F * std::frexp(m, &exponent);  // [1, 2)
            e += exponent - 1;
        }
    }
    return std::ldexp(m, e);
}

// The kernel renormalizes the scaled products every few multiplications only: the products are bitwise the ones of a
// renormalization after each multiplication, also with factors at the ends of the f16 range (65504, 2^-24) on both
// sides of the renormalizations. One chunk of rows: the products of one channel (or lane) are taken in order.
TEST(ReduceF16ProdRenormalizationTest, MatchesRenormalizationAfterEachMultiplication) {
    const float tiny = std::ldexp(1.0F, -24);  // smallest f16 subnormal
    std::vector<std::vector<float>> sequences;
    // 1.875 * 61440^8 = 1.875^9 * 2^120 is above the f32 range, then 2^-120 brings the product back to 1.875^9 (about
    // 285)
    std::vector<float> large(16, 1.0F);
    large[0] = 1.875F;
    std::fill(large.begin() + 8, large.end(), 61440.0F);
    large.insert(large.end(), 5, tiny);
    sequences.push_back(large);
    // large and small factors alternate (65504 * 2^-16 = 1 - 2^-11), the product stays about 1
    std::vector<float> alternating;
    for (size_t i = 0; i < 16; ++i) {
        alternating.push_back(65504.0F);
        alternating.push_back(std::ldexp(1.0F, -16));
    }
    alternating.insert(alternating.end(), {tiny, 65504.0F, 65504.0F, std::ldexp(1.0F, -8), 65504.0F, tiny, 256.0F});
    sequences.push_back(alternating);
    // 65504 = (2 - 2^-10) * 2^15, then 15 factors 2^-24 (6 or 7 of them between two renormalizations, after the
    // renormalizations every 6 or 7 multiplications from the first value) and 24 factors 2^15: the product is 65504.
    // From a mantissa in [1, 2), 6 factors 2^-24 underflow (2^-144); from [2^20, 2^21), 7 factors 2^-24 do (2^-148):
    // the subnormal product loses bits of the mantissa.
    std::vector<float> small(6, 1.0F);
    small[0] = 65504.0F;
    small.insert(small.end(), 15, tiny);
    small.insert(small.end(), 24, 32768.0F);
    sequences.push_back(small);

    for (size_t s = 0; s < sequences.size(); ++s) {
        const auto& values = sequences[s];
        const size_t reduced = values.size();
        const uint16_t expected = ov::float16(sequentialScaledProduct(values)).to_bits();
        ASSERT_TRUE(std::isfinite(static_cast<float>(ov::float16::from_bits(expected))));
        // the values in lane 0 of a contiguous run (1 in the other lanes)
        std::vector<ov::float16> run(32 * reduced, ov::float16(1.0F));
        for (size_t r = 0; r < reduced; ++r) {
            run[32 * r] = ov::float16(values[r]);
        }
        EXPECT_EQ(reduceProd(run, ReduceF16Dims{1, run.size(), 1}, 1)[0].to_bits(), expected) << "run, sequence " << s;
        // the values in each channel
        for (const size_t inner : {3, 4, 8, 16, 32, 35}) {
            std::vector<ov::float16> channels(reduced * inner);
            for (size_t r = 0; r < reduced; ++r) {
                std::fill_n(channels.begin() + static_cast<std::ptrdiff_t>(r * inner), inner, ov::float16(values[r]));
            }
            const auto output = reduceProd(channels, ReduceF16Dims{1, reduced, inner}, 1);
            for (size_t i = 0; i < inner; ++i) {
                EXPECT_EQ(output[i].to_bits(), expected) << "sequence " << s << " inner=" << inner << " i=" << i;
            }
        }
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
    EXPECT_EQ(static_cast<float>(reduceProdSliced(run, ReduceF16Dims{1, run.size(), 1}, rowChunks)[0]), 1.0F);
    constexpr size_t rows = size_t{1} << 16;
    constexpr size_t inner = 63;
    std::vector<ov::float16> channels(rows * inner, ov::float16(0.5F));
    std::fill_n(channels.begin(), rows / 2 * inner, ov::float16(2.0F));
    const auto output = reduceProdSliced(channels, ReduceF16Dims{1, rows, inner}, rowChunks);
    for (size_t i = 0; i < inner; ++i) {
        EXPECT_EQ(static_cast<float>(output[i]), 1.0F) << "i=" << i;
    }
}

// The accumulators carry over from slice to slice: across 4 slices, the products are bitwise the ones of a
// renormalization after each multiplication, in order (one chunk of rows). The run holds the values in lane 0 (1 in
// the other lanes, and in the 5 values after the last block of 32); each channel holds its own values.
TEST(ReduceF16ProdRenormalizationTest, MatchesRenormalizationAfterEachMultiplicationAcrossSlices) {
    constexpr size_t rows = (3 * 6144) + 7;
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    auto sequence = [&]() {
        std::vector<float> values(rows);
        for (auto& value : values) {
            value = static_cast<float>(ov::float16(1.0F + aroundOne(gen)));
        }
        return values;
    };
    const auto lane = sequence();
    std::vector<ov::float16> run((32 * rows) + 5, ov::float16(1.0F));
    for (size_t r = 0; r < rows; ++r) {
        run[32 * r] = ov::float16(lane[r]);
    }
    EXPECT_EQ(reduceProdSliced(run, ReduceF16Dims{1, run.size(), 1}, 1)[0].to_bits(),
              ov::float16(sequentialScaledProduct(lane)).to_bits());
    constexpr size_t inner = 63;
    std::vector<ov::float16> channels(rows * inner);
    std::vector<uint16_t> expected(inner);
    for (size_t i = 0; i < inner; ++i) {
        const auto values = sequence();
        for (size_t r = 0; r < rows; ++r) {
            channels[(r * inner) + i] = ov::float16(values[r]);
        }
        expected[i] = ov::float16(sequentialScaledProduct(values)).to_bits();
    }
    const auto output = reduceProdSliced(channels, ReduceF16Dims{1, rows, inner}, 1);
    for (size_t i = 0; i < inner; ++i) {
        EXPECT_EQ(output[i].to_bits(), expected[i]) << "i=" << i;
    }
}

// The same at the slice boundaries: 6144 rows (one kernel call), 6145 (a last slice of 1 row), 2 * 6144 (two full
// slices), with 2 outputs along the outer axis for the offset of the second one; runs of 196608 values (one kernel
// call) and 196609 (a last slice of 1 value, 0.5: an exact factor, whatever the order).
TEST(ReduceF16ProdRenormalizationTest, MatchesRenormalizationAfterEachMultiplicationAtSliceBoundaries) {
    std::mt19937 gen(11);
    std::uniform_real_distribution<float> aroundOne(-1.0F / 64, 1.0F / 64);
    auto sequence = [&](size_t n) {
        std::vector<float> values(n);
        for (auto& value : values) {
            value = static_cast<float>(ov::float16(1.0F + aroundOne(gen)));
        }
        return values;
    };
    constexpr size_t inner = 35;
    for (const auto& [outer, rows] :
         std::vector<std::pair<size_t, size_t>>{{1, 6144}, {1, 6145}, {1, 2 * 6144}, {2, 6145}}) {
        std::vector<ov::float16> channels(outer * rows * inner);
        std::vector<uint16_t> expected(outer * inner);
        for (size_t o = 0; o < outer; ++o) {
            for (size_t i = 0; i < inner; ++i) {
                const auto values = sequence(rows);
                for (size_t r = 0; r < rows; ++r) {
                    channels[(((o * rows) + r) * inner) + i] = ov::float16(values[r]);
                }
                expected[(o * inner) + i] = ov::float16(sequentialScaledProduct(values)).to_bits();
            }
        }
        const auto output = reduceProdSliced(channels, ReduceF16Dims{outer, rows, inner}, 1);
        for (size_t j = 0; j < outer * inner; ++j) {
            EXPECT_EQ(output[j].to_bits(), expected[j]) << "outer=" << outer << " rows=" << rows << " j=" << j;
        }
    }
    for (const size_t length : {size_t{196608}, size_t{196609}}) {
        auto lane = sequence(196608 / 32);
        std::vector<ov::float16> run(length, ov::float16(1.0F));
        for (size_t r = 0; r < lane.size(); ++r) {
            run[32 * r] = ov::float16(lane[r]);
        }
        if (length > 196608) {
            run.back() = ov::float16(0.5F);
            lane.push_back(0.5F);
        }
        EXPECT_EQ(reduceProdSliced(run, ReduceF16Dims{1, length, 1}, 1)[0].to_bits(),
                  ov::float16(sequentialScaledProduct(lane)).to_bits())
            << "length=" << length;
    }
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
