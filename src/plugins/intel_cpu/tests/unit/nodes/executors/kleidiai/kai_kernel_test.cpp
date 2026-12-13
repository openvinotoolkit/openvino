// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "cpu_memory.h"
#include "cpu_parallel.hpp"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/kleidiai/kleidiai_common.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/tensor.hpp"
#include "utils/arm_isa_support.h"
#include "utils/precision_support.h"

using namespace ov::intel_cpu;
using namespace ov::intel_cpu::kai_common;

namespace kaiUnitTests {

using ov::test::utils::create_and_fill_tensor;
using ov::test::utils::create_and_fill_tensor_real_distribution;
using ov::test::utils::InputGenerateData;

// Values of a tensor as f32, with i4/u4 unpacked.
static std::vector<float> toFloat(const ov::Tensor& tensor) {
    return ov::op::v0::Constant(tensor).cast_vector<float>();
}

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
        result += grouped ? "_GROUP" : "_CHANNEL";
        result += asym ? "_ASYM" : "_SYM";
        result += transposed ? "_KxN" : "_NxK";
        return result;
    }
};

const std::vector<MemoryFormat> kMemoryFormats = {
    // F32
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::f32, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::f32, .grouped = false, .asym = false, .transposed = true},
    // I8
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = true},
    // I4 per-channel
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = true},
    // I4 groupwise
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = true},
    // U4 asymmetric groupwise
    {.srcPrc = ov::element::f32, .weiPrc = ov::element::u4, .grouped = true, .asym = true, .transposed = false},
#if !defined(_MSC_VER)
    // f16 activations. MSVC builds only the KleidiAI assembly kernels, which do not include the f16 ones.
    // F16
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::f16, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::f16, .grouped = false, .asym = false, .transposed = true},
    // I8
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i8, .grouped = false, .asym = false, .transposed = true},
    // I4 per-channel
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = false, .asym = false, .transposed = true},
    // I4 groupwise
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = false},
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::i4, .grouped = true, .asym = false, .transposed = true},
    // U4 asymmetric groupwise
    {.srcPrc = ov::element::f16, .weiPrc = ov::element::u4, .grouped = true, .asym = true, .transposed = false},
#endif
};

struct ShapeInfo {
    size_t M, N, K, groupSize;
};

const std::vector<ShapeInfo> kShapes = {
    {1, 64, 128, 32},   // GEMV
    {4, 64, 128, 32},   // GEMM
    {17, 72, 128, 64},  // GEMM
};

// Odd K and N = 3 exercise the packing tails. 4-bit weights need an even K (FullyConnected keeps odd rows on the
// decompression path), so these shapes run with f32, f16 and i8 weights only.
const std::vector<ShapeInfo> kTailShapes = {
    {1, 3, 77, 77},     // GEMV
    {17, 3, 77, 77},    // GEMM
    {1, 3, 513, 513},   // GEMV
    {17, 3, 513, 513},  // GEMM
};

static std::vector<MemoryFormat> anyKFormats() {
    std::vector<MemoryFormat> formats;
    std::copy_if(kMemoryFormats.begin(), kMemoryFormats.end(), std::back_inserter(formats), [](const auto& format) {
        return format.weiPrc.bitwidth() >= 8;
    });
    return formats;
}

// Abs thresholds for K <= 128, at least twice the largest error measured with the I8MM and the DotProd-only kernels.
// The error grows with the number of accumulated products, so a larger K scales them up.
static double absThreshold(const MemoryFormat& format, size_t K) {
    const bool f16 = format.srcPrc == ov::element::f16;
    const double kScale = std::max(1.0, static_cast<double>(K) / 128.0);
    switch (format.weiPrc) {
    case ov::element::f32:
        return 2e-6 * kScale;
    case ov::element::f16:
        return 0.1 * kScale;
    case ov::element::i8:
        return (f16 ? 0.2 : 0.09) * kScale;
    case ov::element::i4:
        return (f16 ? 0.01 : 0.006) * kScale;
    case ov::element::u4:
        return 0.007 * kScale;
    default:
        OPENVINO_THROW("No threshold for ", format.getDescAsString());
    }
}

static FCConfig makeConfig(const MemoryArgs& memory, bool transposed, bool quantized_weights) {
    FCConfig config;
    config.attrs.weightsNonTransposed = transposed;
    if (quantized_weights) {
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
        return std::string(format.getDescAsString()) + "_M" + std::to_string(shape.M) + "_N" + std::to_string(shape.N) +
               "_K" + std::to_string(shape.K) + "_G" + std::to_string(shape.groupSize) +
               (hasBias ? "_bias" : "_nobias");
    }

protected:
    dnnl::engine eng{dnnl::engine::kind::cpu, 0};
    CpuParallelPtr cpuParallel = std::make_shared<CpuParallel>(TbbPartitioner::STATIC);

    MemoryArgs memory;
    // Dequantized weights in NxK layout, as the kernel is expected to see them.
    std::vector<float> weightsRef;
    std::vector<float> bias;

    MemoryPtr makeMemory(const ov::Tensor& tensor) {
        const VectorDims dims(tensor.get_shape().begin(), tensor.get_shape().end());
        auto mem =
            std::make_shared<Memory>(eng,
                                     std::make_shared<CpuBlockedMemoryDesc>(tensor.get_element_type(), Shape(dims)));
        std::memcpy(mem->getData(), tensor.data(), tensor.get_byte_size());
        return mem;
    }

    MemoryPtr makeBuffer(size_t bytes) {
        auto memSize = std::max<size_t>(bytes, 1);
        auto mem =
            std::make_shared<Memory>(eng, std::make_shared<CpuBlockedMemoryDesc>(ov::element::i8, Shape({memSize})));
        std::memset(mem->getData(), 0, memSize);
        return mem;
    }

    void SetUp() override {
        const auto& [format, shape, hasBias] = GetParam();
        const bool quantized_weights = !format.weiPrc.is_real();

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

        const auto wIdx = [&](size_t n, size_t k) {
            return transposed ? k * N + n : n * K + k;
        };

        const ov::Shape weiShape = transposed ? ov::Shape{K, N} : ov::Shape{N, K};
        weightsRef.assign(N * K, 0.0f);

        // i8 and i4 weights cover their whole signed range, so the packers see negative values too. u4 weights and
        // zero points are integers in [1, 15], as in initMatMulDecompressionSubgraph. Scales are in [0.001, 0.01].

        if (format.weiPrc.is_real()) {
            const auto weights = create_and_fill_tensor_real_distribution(format.weiPrc, weiShape, -1.0f, 1.0f, 1);
            const auto w = toFloat(weights);
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    weightsRef[n * K + k] = w[wIdx(n, k)];
                }
            }
            memory[ARG_WEI] = makeMemory(weights);

        } else if (format.weiPrc == ov::element::i8) {
            // INT8 symmetric, [-127, 127]
            const auto weights = create_and_fill_tensor(ov::element::i8, weiShape, InputGenerateData(-127, 255, 1, 1));
            const auto scales = create_and_fill_tensor_real_distribution(ov::element::f32, {N, 1}, 0.001f, 0.01f, 2);
            const auto w = toFloat(weights);
            const auto s = toFloat(scales);
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    weightsRef[n * K + k] = w[wIdx(n, k)] * s[n];
                }
            }
            memory[ARG_WEI] = makeMemory(weights);
            memory[ARG_WEI | ARG_ATTR_SCALES] = makeMemory(scales);

        } else if (!format.asym) {
            // INT4 symmetric, [-8, 7]
            const auto weights = create_and_fill_tensor(ov::element::i4, weiShape, InputGenerateData(-8, 16, 1, 1));
            const auto scales =
                create_and_fill_tensor_real_distribution(ov::element::f32, {N, numGroups}, 0.001f, 0.01f, 2);
            const auto w = toFloat(weights);
            const auto s = toFloat(scales);
            const auto sIdx = [&](size_t n, size_t g) {
                return (transposed && format.grouped) ? g * N + n : n * numGroups + g;
            };
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    float scale = s[sIdx(n, k * numGroups / K)];
                    if (format.grouped && format.srcPrc == ov::element::f32) {
                        scale = static_cast<float>(ov::bfloat16(scale));
                    }
                    weightsRef[n * K + k] = w[wIdx(n, k)] * scale;
                }
            }
            memory[ARG_WEI] = makeMemory(weights);
            memory[ARG_WEI | ARG_ATTR_SCALES] = makeMemory(scales);

        } else {
            // INT4 asymmetric
            const auto weights = create_and_fill_tensor(ov::element::u4, {N, K}, InputGenerateData(1, 15, 1, 1));
            const auto zeroPoints =
                create_and_fill_tensor(ov::element::u4, {N, numGroups}, InputGenerateData(1, 15, 1, 3));
            const auto scales =
                create_and_fill_tensor_real_distribution(ov::element::f32, {N, numGroups}, 0.001f, 0.01f, 2);
            const auto w = toFloat(weights);
            const auto zp = toFloat(zeroPoints);
            const auto s = toFloat(scales);
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; ++k) {
                    const size_t g = n * numGroups + k / shape.groupSize;
                    weightsRef[n * K + k] = (w[n * K + k] - zp[g]) * s[g];
                }
            }
            memory[ARG_WEI] = makeMemory(weights);
            memory[ARG_WEI | ARG_ATTR_SCALES] = makeMemory(scales);
            memory[ARG_WEI | ARG_ATTR_ZERO_POINTS] = makeMemory(zeroPoints);
        }

        bias.assign(N, 0.0f);
        if (hasBias) {
            const auto biasTensor = create_and_fill_tensor_real_distribution(ov::element::f32, {N}, -1.0f, 1.0f, 4);
            bias = toFloat(biasTensor);
            memory[ARG_BIAS] = makeMemory(biasTensor);
        } else {
            memory[ARG_BIAS] = std::make_shared<StaticMemory>(eng, MemoryDescUtils::makeEmptyDesc(), nullptr);
        }
    }

    MemoryPtr createSource(const MemoryFormat& format, size_t M, size_t K, std::vector<float>& src) {
        const ov::Shape srcShape{M, K};
        // Activations for quantized weights are drawn as in the GroupedMatMul tests: [-1, 1) in steps of 1/128.
        const auto tensor = format.weiPrc.is_real()
                                ? create_and_fill_tensor_real_distribution(format.srcPrc, srcShape, -1.0f, 1.0f, 5)
                                : create_and_fill_tensor(format.srcPrc, srcShape, InputGenerateData(-1, 2, 128, 5));
        src = toFloat(tensor);
        return makeMemory(tensor);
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

        std::cout << "[ KERNEL   ] " << format.getDescAsString() << " -> " << static_cast<int>(ukernel->getKernelTag())
                  << std::endl;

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

    memory[ARG_DST] = dstMem;
    ukernel->execute(cpuParallel, M);

    ov::Tensor refTensor(ov::element::f64, ov::Shape{M, N});
    auto* ref = refTensor.data<double>();
    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            double acc = bias[n];
            for (size_t k = 0; k < K; ++k) {
                acc += static_cast<double>(src[m * K + k]) * weightsRef[n * K + k];
            }
            ref[m * N + n] = acc;
        }
    }

    const ov::Tensor outTensor(format.srcPrc, ov::Shape{M, N}, dstMem->getData());
    OV_ASSERT_NO_THROW(ov::test::utils::compare(refTensor, outTensor, absThreshold(format, K)));

    // The GEMV runs only for single rows. With f32 activations and i8 weights, LHS quantization is per row and the
    // GEMV shares the RHS packing and the epilogue with the GEMM, so each row on its own matches the batch bit for bit.
    if (M > 1 && format.srcPrc == ov::element::f32 && format.weiPrc == ov::element::i8) {
        const auto* batch = dstMem->getDataAs<const float>();
        for (size_t m = 0; m < M; ++m) {
            ov::Tensor rowTensor(ov::element::f32, ov::Shape{1, K});
            std::copy_n(src.begin() + m * K, K, rowTensor.data<float>());
            memory[ARG_SRC] = makeMemory(rowTensor);
            memory[ARG_DST] = makeBuffer(N * sizeof(float));
            lhsPackedMem = makeBuffer(ukernel->get_LHSPackedSize(1));
            ukernel->execute(cpuParallel, 1);
            EXPECT_EQ(std::memcmp(memory[ARG_DST]->getData(), batch + m * N, N * sizeof(float)), 0)
                << "GEMV result for row " << m << " differs from the batched GEMM";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_KaiKernels,
                         KaiKernelTest,
                         ::testing::Combine(::testing::ValuesIn(kMemoryFormats),
                                            ::testing::ValuesIn(kShapes),
                                            ::testing::Values(true, false)),
                         KaiKernelTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_KaiKernels_Tails,
                         KaiKernelTest,
                         ::testing::Combine(::testing::ValuesIn(anyKFormats()),
                                            ::testing::ValuesIn(kTailShapes),
                                            ::testing::Values(true, false)),
                         KaiKernelTest::getTestCaseName);

}  // namespace kaiUnitTests
