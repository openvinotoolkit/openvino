// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "cpu_memory.h"
#include "cpu_parallel.hpp"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/kleidiai/kleidiai_common.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "utils/arm_isa_support.h"
#include "utils/precision_support.h"


using namespace ov::intel_cpu;
using namespace ov::intel_cpu::kai_common;

namespace kaiUnitTests {


template <typename Type>
std::vector<Type> make_random_matrix(size_t rows, size_t cols, uint32_t seed = 42, float lo = -1.0f, float hi = 1.0f) {
    static_assert(std::is_same_v<Type, float> || std::is_same_v<Type, ov::float16> || std::is_same_v<Type, int8_t>,
                  "make_random_matrix supports float, ov::float16 and int8_t");

    std::vector<Type> data(rows * cols);
    std::mt19937 gen(seed);

    if constexpr (std::is_same_v<Type, int8_t>) {
        // uniform_int_distribution is undefined for char types, so draw an int and narrow it.
        std::uniform_int_distribution<int> dist(-128, 127);
        for (auto& v : data) {
            v = static_cast<int8_t>(dist(gen));
        }
    } else {
        // Small range keeps f16 accumulations from overflowing (f16 max is 65504).
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& v : data) {
            v = static_cast<Type>(dist(gen));
        }
    }
    return data;
}

// Random 4-bit values in [lo, hi], one value per element (not packed).
std::vector<int> make_random_nibbles(size_t count, int lo, int hi, uint32_t seed) {
    std::vector<int> data(count);
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    for (auto& v : data) {
        v = dist(gen);
    }
    return data;
}

// OpenVINO i4/u4 storage: two values per byte, element 2*i in the low nibble, 2*i+1 in the high nibble.
std::vector<uint8_t> pack_nibbles(const std::vector<int>& values) {
    std::vector<uint8_t> packed((values.size() + 1) / 2, 0);
    for (size_t i = 0; i < values.size(); ++i) {
        const auto nibble = static_cast<uint8_t>(values[i] & 0x0F);
        packed[i / 2] |= (i % 2) ? static_cast<uint8_t>(nibble << 4) : nibble;
    }
    return packed;
}

// One FullyConnected memory configuration. The factory must pick exactly one kernel for it.
struct MemoryFormat {
    ov::element::Type srcPrc;
    ov::element::Type weiPrc;
    bool grouped;     // groupwise scales [N, K / group] instead of per-channel scales [N, 1]
    bool asym;        // u4 zero-points with the same shape as the scales
    bool transposed;  // weights stored as KxN (FCAttrs::weightsNonTransposed)

    std::string getDescAsString() const {
        std::string result;

        result += srcPrc.to_string();
        result += "_";
        result += weiPrc.to_string();
        result += grouped ?  "_GROUP" : "_CHANNEL";
        result += asym ? "_ASYM" : "_SYM";
        result += transposed ? "_KxN" : "_NxK";
        return result;
    }
};

const std::vector<MemoryFormat> kMemoryFormats = {
    // F32
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::f32, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::f32, .grouped = false, .asym = false, .transposed = true},

    // F16
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::f16, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::f16, .grouped = false, .asym = false, .transposed = true},

    // I8
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = true},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = true},

    // I4 per-channel
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = true},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = true},

    // I4 groupwise
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = true},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = true},

    // U4 asymmetric groupwise
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::u4, .grouped = true, .asym = true, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::u4, .grouped = true, .asym = true, .transposed = false},
};

struct ShapeInfo {
    size_t M, N, K, groupSize;
};

// Covers single-row (decode), M/N tails that are not multiples of the kernel's m_step/n_step, and several group sizes.
const std::vector<ShapeInfo> kShapes = {
    {1, 64, 128, 32},  // GEMV
    {4, 64, 128, 32},  // GEMM
    {17, 72, 256, 64}, // GEMM
};

FCConfig makeConfig(const MemoryArgs& memory, bool transposed, bool quantized_weights) {
    FCConfig config;
    config.attrs.weightsNonTransposed = transposed;
    if (quantized_weights) {
        // Dynamic quantization kernels are only considered when no custom group size is requested.
        config.attrs.dynamicQuantizationGroupSize = std::numeric_limits<uint64_t>::max();
    }
    for (const auto& [arg, mem] : memory) {
        config.descs[arg] = mem->getDescPtr();
    }
    return config;
}

using KaiKernelTestParams = std::tuple<MemoryFormat, ShapeInfo, bool>;

class KaiKernelTest : public ::testing::TestWithParam<KaiKernelTestParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<KaiKernelTestParams>& obj) {
        const auto& [format, shape, hasBias] = obj.param;
        return std::string(format.getDescAsString()) + "_M" + std::to_string(shape.M) + "_N" + std::to_string(shape.N) + "_K" +
               std::to_string(shape.K) + "_G" + std::to_string(shape.groupSize) + (hasBias ? "_bias" : "_nobias");
    }

protected:
    dnnl::engine eng{dnnl::engine::kind::cpu, 0};
    CpuParallelPtr cpuParallel = std::make_shared<CpuParallel>(TbbPartitioner::STATIC);

    MemoryArgs memory;
    // Dequantized weights in NxK layout, as the kernel is expected to see them.
    std::vector<float> weightsRef;
    std::vector<float> bias;

    MemoryPtr makeMemory(ov::element::Type precision, const VectorDims& dims, const void* src, size_t bytes) {
        auto mem = std::make_shared<Memory>(eng, std::make_shared<CpuBlockedMemoryDesc>(precision, Shape(dims)));
        std::memcpy(mem->getData(), src, bytes);
        return mem;
    }

    MemoryPtr makeBuffer(size_t bytes) {
        // Some kernels need no packed LHS; keep at least one byte so the memory is always allocated.
        auto memSize = std::max<size_t>(bytes, 1);
        auto mem = std::make_shared<Memory>(eng,
                                            std::make_shared<CpuBlockedMemoryDesc>(ov::element::i8,
                                                                                   Shape({memSize})));
        std::memset(mem->getData(), 0, memSize);
        return mem;
    }

    void SetUp() override {
        const auto& [format, shape, hasBias] = GetParam();
        const bool quantized_weights = !format.weiPrc.is_real();
        // Quantized kernels run the DOTPROD GEMV kernel and switch to I8MM GEMM only when available.
        if (quantized_weights && !hasArmISASupport(ArmISA::DOTPROD)) {
            GTEST_SKIP() << "Quantized KleidiAI kernels require Arm DOTPROD";
        }
        if (format.srcPrc == ov::element::f16 && !hasHardwareSupport(ov::element::f16)) {
            GTEST_SKIP() << "f16 KleidiAI kernels require Arm FP16 arithmetic";
        }
        createWeights(format, shape, hasBias);
    }

    void createWeights(const MemoryFormat& format, const ShapeInfo& shape, bool hasBias) {
        const size_t N = shape.N, K = shape.K;
        const size_t numGroups = format.grouped ? K / shape.groupSize : 1;
        const bool transposed = format.transposed;

        // Index into a weight tensor stored either NxK (default) or KxN (transposed).
        const auto wIdx = [&](size_t n, size_t k) {
            return transposed ? k * N + n : n * K + k;
        };

        const VectorDims weiDims = transposed ? VectorDims{K, N} : VectorDims{N, K};
        weightsRef.assign(N * K, 0.0f);

        if (format.weiPrc == ov::element::f32) {
            auto w = make_random_matrix<float>(K, N, 1);
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    weightsRef[n * K + k] = w[wIdx(n, k)];
                }
            }
            memory[ARG_WEI] = makeMemory(ov::element::f32, weiDims, w.data(), w.size() * sizeof(float));

        } else if (format.weiPrc == ov::element::f16) {
            auto w = make_random_matrix<ov::float16>(K, N, 1);
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    weightsRef[n * K + k] = static_cast<float>(w[wIdx(n, k)]);
                }
            }
            memory[ARG_WEI] = makeMemory(ov::element::f16, weiDims, w.data(), w.size() * sizeof(ov::float16));

        } else if (format.weiPrc == ov::element::i8) {
            // INT8 symmetric
            auto w = make_random_matrix<int8_t>(K, N, 1);
            auto scales = make_random_matrix<float>(1, N, 2, 0.001f, 0.01f);
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    weightsRef[n * K + k] = static_cast<float>(w[wIdx(n, k)]) * scales[n];
                }
            }
            memory[ARG_WEI] = makeMemory(ov::element::i8, weiDims, w.data(), w.size());
            memory[ARG_WEI | ARG_ATTR_SCALES] = makeMemory(ov::element::f32, {N, 1}, scales.data(), N * sizeof(float));

        } else if (!format.asym) {
            // INT4 symmetric
            auto q = make_random_nibbles(N * K, -8, 7, 1);
            auto scales = make_random_matrix<float>(N, numGroups, 2, 0.01f, 0.1f);
            // Scales are logically [N, numGroups]; for grouped KxN weights the data is stored group-major.
            const auto sIdx = [&](size_t n, size_t g) {
                return (transposed && format.grouped) ? g * N + n : n * numGroups + g;
            };
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    float s = scales[sIdx(n, k * numGroups / K)];
                    if (format.grouped && format.srcPrc == ov::element::f32) {
                        // The f32 group kernel stores scales as bf16; the f16 one keeps them in f32.
                        s = static_cast<float>(ov::bfloat16(s));
                    }
                    weightsRef[n * K + k] = static_cast<float>(q[wIdx(n, k)]) * s;
                }
            }
            auto packed = pack_nibbles(q);
            memory[ARG_WEI] = makeMemory(ov::element::i4, weiDims, packed.data(), packed.size());
            memory[ARG_WEI | ARG_ATTR_SCALES] =
                makeMemory(ov::element::f32, {N, numGroups}, scales.data(), scales.size() * sizeof(float));

        } else {
            auto q = make_random_nibbles(N * K, 0, 15, 1);
            auto zp = make_random_nibbles(N * numGroups, 0, 15, 3);
            auto scales = make_random_matrix<float>(N, numGroups, 2, 0.01f, 0.1f);
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    const size_t g = n * numGroups + k / shape.groupSize;
                    weightsRef[n * K + k] = static_cast<float>(q[n * K + k] - zp[g]) * scales[g];
                }
            }
            auto packedW = pack_nibbles(q);
            auto packedZp = pack_nibbles(zp);
            memory[ARG_WEI] = makeMemory(ov::element::u4, {N, K}, packedW.data(), packedW.size());
            memory[ARG_WEI | ARG_ATTR_SCALES] =
                makeMemory(ov::element::f32, {N, numGroups}, scales.data(), scales.size() * sizeof(float));
            memory[ARG_WEI | ARG_ATTR_ZERO_POINTS] =
                makeMemory(ov::element::u4, {N, numGroups}, packedZp.data(), packedZp.size());
        }

        bias.assign(N, 0.0f);
        if (hasBias) {
            bias = make_random_matrix<float>(1, N, 4);
            memory[ARG_BIAS] = makeMemory(ov::element::f32, {N}, bias.data(), N * sizeof(float));
        } else {
            memory[ARG_BIAS] = std::make_shared<StaticMemory>(eng, MemoryDescUtils::makeEmptyDesc(), nullptr);
        }
    }

    // Random activations for M rows. Returns the source memory and fills `src` with the (rounded) f32 values.
    MemoryPtr createSource(const MemoryFormat& format, size_t M, size_t K, std::vector<float>& src) {
        src.resize(M * K);
        if (format.srcPrc == ov::element::f16) {
            auto srcF16 = make_random_matrix<ov::float16>(M, K, 5);
            std::transform(srcF16.begin(), srcF16.end(), src.begin(), [](ov::float16 v) {
                return static_cast<float>(v);
            });
            return makeMemory(format.srcPrc, {M, K}, srcF16.data(), srcF16.size() * sizeof(ov::float16));
        }
        src = make_random_matrix<float>(M, K, 5);
        return makeMemory(format.srcPrc, {M, K}, src.data(), src.size() * sizeof(float));
    }

    float readOutput(const MemoryFormat& format, const MemoryPtr& dst, size_t i) {
        return format.srcPrc == ov::element::f16 ? static_cast<float>(dst->getDataAs<ov::float16>()[i])
                                                 : dst->getDataAs<float>()[i];
    }

    // Selects the kernel through the factory, checks it is the expected one and packs the weights.
    std::unique_ptr<uKernelBase> createKernel(const MemoryFormat& format,
                                              size_t N,
                                              size_t K,
                                              MemoryPtr& rhsPackedMem,
                                              MemoryPtr& lhsPackedMem) {
        const auto config = makeConfig(memory, format.transposed, !format.weiPrc.is_real());
        kaiFactory factory;
        auto constructor = factory.getKernelBuilder(config, K);
        if (!constructor) {
            ADD_FAILURE() << "kaiFactory::getKernel returned no kernel for " << format.getDescAsString();
            return nullptr;
        }
        std::unique_ptr<uKernelBase> ukernel = constructor(N, K, memory, rhsPackedMem, lhsPackedMem);
        if (!ukernel) {
            ADD_FAILURE() << "Kernel constructor returned nullptr";
            return nullptr;
        }

        std::cout << "[ KERNEL   ] " << format.getDescAsString() << " -> " << static_cast<int>(ukernel->getKernelTag()) << std::endl;

        rhsPackedMem = makeBuffer(ukernel->get_RHSPackedSize());
        ukernel->packWeights(memory, format.transposed);
        return ukernel;
    }
};

TEST_P(KaiKernelTest, MatchesReference) {
    const auto& [format, shape, hasBias] = GetParam();
    const size_t M = shape.M, N = shape.N, K = shape.K;

    std::vector<float> src;
    memory[ARG_SRC] = createSource(format, M, K, src);

    MemoryPtr rhsPackedMem;
    MemoryPtr lhsPackedMem;
    auto ukernel = createKernel(format, N, K, rhsPackedMem, lhsPackedMem);
    ASSERT_NE(ukernel, nullptr);

    const size_t dstBytes = M * N * format.srcPrc.size();
    auto dstMem = makeBuffer(dstBytes);
    const size_t lhsPackedSize = ukernel->get_LHSPackedSize(M);
    lhsPackedMem = makeBuffer(lhsPackedSize);

    // The kernel reads src / dst from the memory arguments it was created with
    memory[ARG_DST] = dstMem;
    ukernel->execute(cpuParallel, M);

    const bool quantizedLhs = !format.weiPrc.is_real();
    const bool f16 = format.srcPrc == ov::element::f16;
    // Unit roundoff of f16 (2^-11)
    constexpr double f16Roundoff = 1.0 / 2048.0;
    size_t mismatches = 0;
    for (size_t m = 0; m < M; ++m) {
        float rowAbsMax = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            rowAbsMax = std::max(rowAbsMax, std::abs(src[m * K + k]));
        }
        for (size_t n = 0; n < N; ++n) {
            double ref = bias[n];
            double absSum = 0.0;
            double absProductSum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                ref += static_cast<double>(src[m * K + k]) * weightsRef[n * K + k];
                absSum += std::abs(weightsRef[n * K + k]);
                absProductSum += std::abs(static_cast<double>(src[m * K + k]) * weightsRef[n * K + k]);
            }
            const float out = readOutput(format, dstMem, m * N + n);

            // Dynamic int8 quantization of the LHS introduces at most one quantization step (|x|max / 127) of
            // error per activation, which is amplified by the sum of |weights| along K.
            double tol = 1e-4 * (absSum + 1.0);
            if (quantizedLhs) {
                tol += (rowAbsMax / 127.0) * absSum;
            }
            if (f16) {
                tol += 2e-3 * std::abs(ref);
                if (!quantizedLhs) {
                    // The f16 float kernel also accumulates in f16: K roundings of a partial sum bounded by
                    // sum |x * w|, which add up like a random walk.
                    tol += std::sqrt(static_cast<double>(K)) * f16Roundoff * absProductSum;
                }
            }
            if (!(std::abs(out - ref) <= tol)) {
                if (mismatches++ < 10) {
                    ADD_FAILURE() << "Mismatch at [" << m << ", " << n << "]: got " << out << ", expected " << ref
                                  << " (tolerance " << tol << ")";
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0U) << "out of " << M * N << " output elements";
}

INSTANTIATE_TEST_SUITE_P(smoke_KaiKernels,
                         KaiKernelTest,
                         ::testing::Combine(::testing::ValuesIn(kMemoryFormats),
                                            ::testing::ValuesIn(kShapes),
                                            ::testing::Values(true, false)),
                         KaiKernelTest::getTestCaseName);

}  // namespace kaiUnitTests
