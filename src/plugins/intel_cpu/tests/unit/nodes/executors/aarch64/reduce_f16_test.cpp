// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/aarch64/reduce_f16.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <tuple>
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
    std::vector<float> partials(rowChunks * outer * inner);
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
    std::vector<float> partials(rowChunks * inner);
    ov::intel_cpu::CpuParallel parallel(ov::intel_cpu::TbbPartitioner::STATIC);

    ov::intel_cpu::reduceF16(input.data(),
                             output.data(),
                             ReduceF16Dims{1, reduced, inner},
                             Algorithm::ReduceSum,
                             rowChunks,
                             partials.data(),
                             parallel);

    EXPECT_TRUE(std::isinf(static_cast<float>(output[0])) && static_cast<float>(output[0]) > 0.0F);
    EXPECT_TRUE(std::isnan(static_cast<float>(output[1])));
    EXPECT_EQ(static_cast<float>(output[2]), 64.0F);
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Kernel, ReduceF16SpecialValuesTest, testing::Values(1, 4));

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
