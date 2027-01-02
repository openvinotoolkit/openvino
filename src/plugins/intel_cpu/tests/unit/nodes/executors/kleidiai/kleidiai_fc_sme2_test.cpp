// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"

#if defined(__linux__)
#    include <sys/prctl.h>
#    ifndef PR_SME_SET_VL
#        define PR_SME_SET_VL 63
#    endif
#    ifndef PR_SME_GET_VL
#        define PR_SME_GET_VL 64
#    endif
#    ifndef PR_SME_VL_LEN_MASK
#        define PR_SME_VL_LEN_MASK 0xffff
#    endif
#endif

#include "openvino/runtime/system_conf.hpp"

#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
#    include "utils/arm_isa_support.h"
#endif

TEST(KleidiAIFCRegression, SME2CapabilityDetectionIsConsistent) {
    EXPECT_NO_THROW((void)ov::with_cpu_arm_sme2());
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    EXPECT_EQ(ov::with_cpu_arm_sme2(), ov::intel_cpu::hasArmISASupport(ov::intel_cpu::ArmISA::SME2));
#endif
}

#if defined(OV_CPU_WITH_KLEIDIAI)

#    include <oneapi/dnnl/dnnl.hpp>

#    include "cpu_memory.h"
#    include "cpu_parallel.hpp"
#    include "dnnl_scratch_pad.h"
#    include "graph_context.h"
#    include "memory_desc/cpu_blocked_memory_desc.h"
#    include "memory_desc/empty_memory_desc.h"
#    include "nodes/executors/executor.hpp"
#    include "nodes/executors/executor_factory.hpp"
#    include "nodes/executors/fullyconnected_config.hpp"
#    include "nodes/executors/kleidiai/kleidiai_mm.hpp"
#    include "nodes/executors/memory_arguments.hpp"
#    include "weights_cache.hpp"

#    if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
TEST(KleidiAIFCRegression, SME2LhsPackingNeedsNoBufferForAtMostOneRow) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

    ov::intel_cpu::MemoryPtr lhsPackedMemory;
    ov::intel_cpu::kai_common::uKernel<ov::intel_cpu::kai_common::KAIKernelTag::F32_SME2_MOPA> kernel(17,
                                                                                                      64,
                                                                                                      lhsPackedMemory);
    EXPECT_EQ(kernel.getLHSPackedSize(0), 0U);
    EXPECT_EQ(kernel.getLHSPackedSize(1), 0U);
}

TEST(KleidiAIFCRegression, DefaultFP32ImplementationPrioritizesKleidiAIOverACL) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

    ov::intel_cpu::FCAttrs attrs;
    ov::intel_cpu::MemoryDescArgs descs;
    descs[ARG_SRC] =
        std::make_shared<ov::intel_cpu::CpuBlockedMemoryDesc>(ov::element::f32, ov::intel_cpu::Shape({2, 64}));
    descs[ARG_WEI] =
        std::make_shared<ov::intel_cpu::CpuBlockedMemoryDesc>(ov::element::f32, ov::intel_cpu::Shape({17, 64}));
    descs[ARG_BIAS] = std::make_shared<ov::intel_cpu::EmptyMemoryDesc>();
    descs[ARG_DST] =
        std::make_shared<ov::intel_cpu::CpuBlockedMemoryDesc>(ov::element::f32, ov::intel_cpu::Shape({2, 17}));

    const auto& implementations = ov::intel_cpu::getImplementations<ov::intel_cpu::FCAttrs>();
    const ov::intel_cpu::FCConfig config{descs, attrs};
    const auto findImplementation = [&](const char* name) {
        return std::find_if(implementations.begin(), implementations.end(), [&](const auto& implementation) {
            return std::string_view(implementation.name()) == name;
        });
    };
    const auto kleidiai = findImplementation("fullyconnected_kleidiai_sme2");
    const auto acl = findImplementation("fullyconnected_acl");
    if (acl == implementations.end()) {
        GTEST_SKIP() << "ACL FullyConnected implementation is not enabled";
    }
    ASSERT_NE(kleidiai, implementations.end());
    EXPECT_TRUE(kleidiai->supports(config, {}));
    EXPECT_TRUE(acl->supports(config, {}));
    const auto firstSuitable = std::find_if(implementations.begin(), implementations.end(), [&](const auto& impl) {
        return impl.supports(config, {});
    });
    ASSERT_NE(firstSuitable, implementations.end());
    EXPECT_EQ(firstSuitable, kleidiai);
    EXPECT_LT(std::distance(implementations.begin(), kleidiai), std::distance(implementations.begin(), acl));
}
#    endif

namespace ov::intel_cpu::test {
namespace {

struct KleidiAIFCMatMulCase {
    size_t m;
    size_t n;
    size_t k;
    bool weightsNonTransposed;
    bool hasBias;
};

using ShapeSequence = std::vector<size_t>;

MemoryDescPtr makeKleidiAIFCDesc(const ov::element::Type& precision, const ShapeSequence& dims) {
    return std::make_shared<CpuBlockedMemoryDesc>(precision, Shape(dims));
}

MemoryPtr makeKleidiAIFCMemory(const dnnl::engine& engine, MemoryDescPtr desc) {
    return std::make_shared<Memory>(engine, std::move(desc));
}

float kleidiAIFCInputValue(size_t m, size_t k) {
    return static_cast<float>(static_cast<int>((m * 13 + k * 7) % 19) - 9) * 0.03125F;
}

float kleidiAIFCWeightValue(size_t n, size_t k) {
    return static_cast<float>(static_cast<int>((n * 5 + k * 11) % 17) - 8) * 0.015625F;
}

float kleidiAIFCBiasValue(size_t n) {
    return static_cast<float>(static_cast<int>(n % 7) - 3) * 0.0625F;
}

template <typename ParamT>
class KleidiAIFCFixture : public ::testing::TestWithParam<ParamT> {
protected:
    KleidiAIFCFixture()
        : engine(dnnl::engine::kind::cpu, 0),
          cpuParallel(std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC)),
          graphContext(std::make_shared<GraphContext>(Config{},
                                                      std::make_shared<WeightsSharing>(),
                                                      false,
                                                      nullptr,
                                                      cpuParallel)),
          executorContext(std::make_shared<ExecutorContext>(graphContext, std::vector<impl_desc_type>{})) {
        scratchPad = graphContext->getScratchPad();
    }

    MemoryArgs makeArgs(size_t m, size_t n, size_t k, bool hasBias, const MemoryPtr& weights, const MemoryPtr& bias)
        const {
        MemoryArgs memory;
        memory[ARG_SRC] = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {m, k}));
        memory[ARG_WEI] = weights;
        memory[ARG_BIAS] = bias;
        memory[ARG_DST] = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {m, n}));

        auto* src = memory.at(ARG_SRC)->template getDataAs<float>();
        for (size_t row = 0; row < m; ++row) {
            for (size_t col = 0; col < k; ++col) {
                src[row * k + col] = kleidiAIFCInputValue(row, col);
            }
        }
        if (hasBias) {
            auto* biasData = bias->template getDataAs<float>();
            for (size_t col = 0; col < n; ++col) {
                biasData[col] = kleidiAIFCBiasValue(col);
            }
        }
        return memory;
    }

    void runAndCompare(const KleidiAIFCMatMulCase& testCase, const ShapeSequence& mValues) {
        const auto weightsDesc = makeKleidiAIFCDesc(ov::element::f32, {testCase.n, testCase.k});
        auto weights = makeKleidiAIFCMemory(engine, weightsDesc);
        auto* weightData = weights->template getDataAs<float>();
        for (size_t n = 0; n < testCase.n; ++n) {
            for (size_t k = 0; k < testCase.k; ++k) {
                const size_t offset = testCase.weightsNonTransposed ? k * testCase.n + n : n * testCase.k + k;
                weightData[offset] = kleidiAIFCWeightValue(n, k);
            }
        }

        auto bias = testCase.hasBias ? makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {testCase.n}))
                                     : makeKleidiAIFCMemory(engine, std::make_shared<EmptyMemoryDesc>());
        if (testCase.hasBias) {
            auto* biasData = bias->template getDataAs<float>();
            for (size_t n = 0; n < testCase.n; ++n) {
                biasData[n] = kleidiAIFCBiasValue(n);
            }
        }

        FCAttrs attrs;
        attrs.weightsNonTransposed = testCase.weightsNonTransposed;
        auto memory = makeArgs(mValues.front(), testCase.n, testCase.k, testCase.hasBias, weights, bias);
        MatMulKleidiAIExecutor executor(attrs, memory, executorContext);

        for (const auto m : mValues) {
            memory = makeArgs(m, testCase.n, testCase.k, testCase.hasBias, weights, bias);
            ASSERT_TRUE(executor.update(memory));
            executor.execute(memory);

            const auto* actual = memory.at(ARG_DST)->template getDataAs<float>();
            for (size_t row = 0; row < m; ++row) {
                for (size_t col = 0; col < testCase.n; ++col) {
                    float reference = testCase.hasBias ? kleidiAIFCBiasValue(col) : 0.0F;
                    for (size_t reduction = 0; reduction < testCase.k; ++reduction) {
                        reference += kleidiAIFCInputValue(row, reduction) * kleidiAIFCWeightValue(col, reduction);
                    }
                    ASSERT_NEAR(actual[row * testCase.n + col], reference, 1.0e-4F)
                        << "m=" << m << ", n=" << col << ", row=" << row
                        << ", weightsNonTransposed=" << testCase.weightsNonTransposed
                        << ", hasBias=" << testCase.hasBias;
                }
            }
        }
    }

    dnnl::engine engine;
    std::shared_ptr<CpuParallel> cpuParallel;
    GraphContext::Ptr graphContext;
    ExecutorContext::CPtr executorContext;
    DnnlScratchPadPtr scratchPad;
};

class KleidiAIFCSharedWeightsCacheTest : public KleidiAIFCFixture<bool> {};

TEST_F(KleidiAIFCSharedWeightsCacheTest, SharedWeightsRemainCorrectForUnfusedAndFusedReluFC) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

    const auto& implementations = getImplementations<FCAttrs>();
    const auto findImpl = [&](const char* name) {
        return std::find_if(implementations.begin(), implementations.end(), [&](const auto& impl) {
            return std::string_view(impl.name()) == name;
        });
    };
    const auto kleidiaiSme2 = findImpl("fullyconnected_kleidiai_sme2");
    const auto kleidiaiLegacy = findImpl("fullyconnected_kleidiai");
    const auto acl = findImpl("fullyconnected_acl");
    if (acl == implementations.end()) {
        GTEST_SKIP() << "ACL FullyConnected implementation is not enabled";
    }
    ASSERT_NE(kleidiaiSme2, implementations.end());
    ASSERT_NE(kleidiaiLegacy, implementations.end());

    constexpr size_t m = 2, n = 17, k = 64;
    MemoryDescArgs descs;
    descs[ARG_SRC] = makeKleidiAIFCDesc(ov::element::f32, {m, k});
    descs[ARG_WEI] = makeKleidiAIFCDesc(ov::element::f32, {n, k});
    descs[ARG_BIAS] = std::make_shared<EmptyMemoryDesc>();
    descs[ARG_DST] = makeKleidiAIFCDesc(ov::element::f32, {m, n});

    FCAttrs unfusedAttrs;
    const FCConfig unfusedConfig{descs, unfusedAttrs};
    const auto firstUnfused = std::find_if(implementations.begin(), implementations.end(), [&](const auto& impl) {
        return impl.supports(unfusedConfig, {});
    });
    ASSERT_NE(firstUnfused, implementations.end());
    EXPECT_EQ(firstUnfused, kleidiaiSme2);

    FCAttrs fusedReluAttrs;
    fusedReluAttrs.postOps.emplace_back(ActivationPostOp{ActivationPostOp::Type::relu, 0.0F, 0.0F, 0.0F});
    const FCConfig fusedConfig{descs, fusedReluAttrs};
    EXPECT_FALSE(kleidiaiSme2->supports(fusedConfig, {}));
    EXPECT_FALSE(kleidiaiLegacy->supports(fusedConfig, {}));
    const auto firstFused = std::find_if(implementations.begin(), implementations.end(), [&](const auto& impl) {
        return impl.supports(fusedConfig, {});
    });
    ASSERT_NE(firstFused, implementations.end());
    EXPECT_EQ(firstFused, acl);

    std::vector<float> sharedConstWeights(n * k);
    for (size_t row = 0; row < n; ++row) {
        const float sign = (row % 2 == 0) ? 1.0F : -1.0F;
        for (size_t reduction = 0; reduction < k; ++reduction) {
            sharedConstWeights[row * k + reduction] = sign * kleidiAIFCWeightValue(row, reduction);
        }
    }
    auto in0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{m, k});
    auto in1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{m, k});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{n, k}, sharedConstWeights);
    auto mm0 = std::make_shared<ov::op::v0::MatMul>(in0, weights, false, true);
    mm0->set_friendly_name("unfused_mm");
    auto mm1 = std::make_shared<ov::op::v0::MatMul>(in1, weights, false, true);
    mm1->set_friendly_name("fused_mm");
    auto relu = std::make_shared<ov::op::v0::Relu>(mm1);
    relu->set_friendly_name("fused_relu");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{mm0, relu}, ov::ParameterVector{in0, in1});

    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32));
    const auto rtModel = compiled.get_runtime_model();
    ASSERT_NE(rtModel, nullptr);

    bool verifiedSme2 = false, verifiedAcl = false;
    for (const auto& op : rtModel->get_ordered_ops()) {
        const auto& info = op->get_rt_info();
        const auto layer = info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
        EXPECT_NE(layer, "Eltwise");
        EXPECT_NE(layer, "Relu");
        if (layer != "FullyConnected") {
            continue;
        }
        const auto impl = info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        const auto names = info.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>();
        if (names.find("unfused_mm") != std::string::npos) {
            EXPECT_EQ(impl, "kleidiai_f32");
            verifiedSme2 = true;
        } else if (names.find("fused_mm") != std::string::npos || names.find("fused_relu") != std::string::npos) {
            EXPECT_EQ(impl, "acl_f32");
            verifiedAcl = true;
        }
    }
    EXPECT_TRUE(verifiedSme2);
    EXPECT_TRUE(verifiedAcl);

    auto req = compiled.create_infer_request();
    ov::Tensor t0(ov::element::f32, ov::Shape{m, k}), t1(ov::element::f32, ov::Shape{m, k});
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < k; ++col) {
            const float val = kleidiAIFCInputValue(row, col);
            t0.data<float>()[row * k + col] = val;
            t1.data<float>()[row * k + col] = val;
        }
    }
    req.set_input_tensor(0, t0);
    req.set_input_tensor(1, t1);
    req.infer();

    const auto* out0 = req.get_output_tensor(0).data<const float>();
    const auto* out1 = req.get_output_tensor(1).data<const float>();
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
            float expected = 0.0F;
            for (size_t reduction = 0; reduction < k; ++reduction) {
                expected += kleidiAIFCInputValue(row, reduction) * sharedConstWeights[col * k + reduction];
            }
            EXPECT_NEAR(out0[row * n + col], expected, 1.0e-4F);
            EXPECT_NEAR(out1[row * n + col], std::max(expected, 0.0F), 1.0e-4F);
        }
    }
}

#    if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
class KleidiAIFCLegacyFallbackTest : public KleidiAIFCFixture<bool> {};

TEST_F(KleidiAIFCLegacyFallbackTest, SelectsLegacyNeonForRankFiveActivations) {
    if (ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "Test requires the non-SME2 KleidiAI path";
    }
    if (!hasArmISASupport(ArmISA::ASIMD)) {
        GTEST_SKIP() << "ASIMD is not available";
    }

    constexpr size_t n = 17;
    constexpr size_t k = 64;
    constexpr size_t m = 24;
    auto weights = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {n, k}));
    auto* weightData = weights->template getDataAs<float>();
    for (size_t col = 0; col < n; ++col) {
        for (size_t reduction = 0; reduction < k; ++reduction) {
            weightData[col * k + reduction] = kleidiAIFCWeightValue(col, reduction);
        }
    }
    auto source = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {2, 2, 2, 3, k}));
    auto destination = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {2, 2, 2, 3, n}));
    auto bias = makeKleidiAIFCMemory(engine, std::make_shared<EmptyMemoryDesc>());
    auto* sourceData = source->template getDataAs<float>();
    for (size_t row = 0; row < m; ++row) {
        for (size_t reduction = 0; reduction < k; ++reduction) {
            sourceData[row * k + reduction] = kleidiAIFCInputValue(row, reduction);
        }
    }

    FCAttrs attrs;
    MemoryDescArgs descs;
    descs[ARG_SRC] = source->getDescPtr();
    descs[ARG_WEI] = weights->getDescPtr();
    descs[ARG_BIAS] = bias->getDescPtr();
    descs[ARG_DST] = destination->getDescPtr();
    const FCConfig config{descs, attrs};
    const auto& implementations = getImplementations<FCAttrs>();
    const auto firstSuitable = std::find_if(implementations.begin(), implementations.end(), [&](const auto& impl) {
        return impl.supports(config, {});
    });
    ASSERT_NE(firstSuitable, implementations.end());
    EXPECT_STREQ(firstSuitable->name(), "fullyconnected_kleidiai");

    MemoryArgs memory;
    memory[ARG_SRC] = source;
    memory[ARG_WEI] = weights;
    memory[ARG_BIAS] = bias;
    memory[ARG_DST] = destination;
    MatMulKleidiAIExecutor executor(attrs, memory, executorContext);
    ASSERT_TRUE(executor.update(memory));
    executor.execute(memory);

    const auto* actual = destination->template getDataAs<float>();
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
            float expected = 0.0F;
            for (size_t reduction = 0; reduction < k; ++reduction) {
                expected += kleidiAIFCInputValue(row, reduction) * kleidiAIFCWeightValue(col, reduction);
            }
            EXPECT_NEAR(actual[row * n + col], expected, 1.0e-4F);
        }
    }
}

class KleidiAIFCInfinityTest : public KleidiAIFCFixture<bool> {};

TEST_F(KleidiAIFCInfinityTest, SME2F32PreservesInfiniteOutputsForGemvAndGemm) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

    constexpr size_t n = 17;
    constexpr size_t k = 64;
    const float positiveInfinity = std::numeric_limits<float>::infinity();
    const float negativeInfinity = -positiveInfinity;
    auto weights = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {n, k}));
    std::fill_n(weights->template getDataAs<float>(), n * k, 0.0F);
    auto bias = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {n}));
    std::fill_n(bias->template getDataAs<float>(), n, 0.0F);

    const auto makeInfinityArgs = [&](size_t m) {
        auto memory = makeArgs(m, n, k, true, weights, bias);
        auto* biasData = bias->template getDataAs<float>();
        biasData[0] = positiveInfinity;
        biasData[1] = negativeInfinity;
        return memory;
    };

    FCAttrs attrs;
    auto memory = makeInfinityArgs(1);
    MatMulKleidiAIExecutor executor(attrs, memory, executorContext);
    for (const size_t m : {1, 2}) {
        SCOPED_TRACE(::testing::Message() << "M=" << m);
        memory = makeInfinityArgs(m);
        ASSERT_TRUE(executor.update(memory));
        executor.execute(memory);

        const auto* actual = memory.at(ARG_DST)->template getDataAs<float>();
        for (size_t row = 0; row < m; ++row) {
            EXPECT_EQ(actual[row * n], positiveInfinity);
            EXPECT_EQ(actual[row * n + 1], negativeInfinity);
        }
    }
}

enum class KleidiAIFCNanSource {
    Activation,
    Weights,
    Bias,
    InfinityTimesZero,
    InfinityCancellation,
    FiniteOverflowCancellation
};

class KleidiAIFCNanPropagationTest : public KleidiAIFCFixture<bool> {};

TEST_F(KleidiAIFCNanPropagationTest, PreservesNaNsForGemvAndGemm) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

    constexpr size_t n = 17;
    constexpr size_t k = 64;
    constexpr size_t nanWeightK = 5;
    constexpr size_t nanWeightN = 3;
    constexpr size_t nanBiasN = 7;
    const float quietNan = std::numeric_limits<float>::quiet_NaN();

    for (const size_t m : {1, 2}) {
        for (const auto nanSource : {KleidiAIFCNanSource::Activation,
                                     KleidiAIFCNanSource::Weights,
                                     KleidiAIFCNanSource::Bias,
                                     KleidiAIFCNanSource::InfinityTimesZero,
                                     KleidiAIFCNanSource::InfinityCancellation,
                                     KleidiAIFCNanSource::FiniteOverflowCancellation}) {
            SCOPED_TRACE(::testing::Message() << "M=" << m << ", nanSource=" << static_cast<int>(nanSource));
            auto weights = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {k, n}));
            auto* weightData = weights->template getDataAs<float>();
            for (size_t reduction = 0; reduction < k; ++reduction) {
                for (size_t col = 0; col < n; ++col) {
                    weightData[reduction * n + col] = kleidiAIFCWeightValue(col, reduction);
                }
            }
            auto bias = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {n}));
            auto* biasData = bias->template getDataAs<float>();
            for (size_t col = 0; col < n; ++col) {
                biasData[col] = kleidiAIFCBiasValue(col);
            }
            auto srcMemory = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {m, k}));
            auto* src = srcMemory->template getDataAs<float>();
            for (size_t row = 0; row < m; ++row) {
                for (size_t reduction = 0; reduction < k; ++reduction) {
                    src[row * k + reduction] = kleidiAIFCInputValue(row, reduction);
                }
            }

            if (nanSource == KleidiAIFCNanSource::Activation) {
                src[2] = quietNan;
            } else if (nanSource == KleidiAIFCNanSource::Weights) {
                weightData[nanWeightK * n + nanWeightN] = quietNan;
            } else if (nanSource == KleidiAIFCNanSource::Bias) {
                biasData[nanBiasN] = quietNan;
            } else if (nanSource == KleidiAIFCNanSource::InfinityTimesZero) {
                src[0] = std::numeric_limits<float>::infinity();
                weightData[0] = 0.0F;
            } else if (nanSource == KleidiAIFCNanSource::InfinityCancellation) {
                src[0] = std::numeric_limits<float>::infinity();
                src[1] = std::numeric_limits<float>::infinity();
                weightData[0] = 1.0F;
                weightData[n] = -1.0F;
            } else {
                src[0] = 1.0e38F;
                src[1] = 1.0e38F;
                weightData[0] = 10.0F;
                weightData[n] = -10.0F;
            }

            MemoryPtr lhsPackedMemory;
            kai_common::uKernel<kai_common::KAIKernelTag::F32_SME2_MOPA> kernel(n, k, lhsPackedMemory);
            auto rhsPackedMemory =
                makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::u8, {kernel.get_rhsPackedSize()}));
            kernel.packData(false, weights, bias, true, nullptr, rhsPackedMemory);
            if (m > 1) {
                const size_t lhsPackedSize = kernel.getLHSPackedSize(m);
                ASSERT_GT(lhsPackedSize, 0U);
                lhsPackedMemory = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::u8, {lhsPackedSize}));
            }
            auto dstMemory = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {m, n}));
            kernel.execute(cpuParallel, m, k, dstMemory, srcMemory);

            const auto* actual = dstMemory->template getDataAs<float>();
            for (size_t row = 0; row < m; ++row) {
                for (size_t col = 0; col < n; ++col) {
                    const bool shouldBeNan = (nanSource == KleidiAIFCNanSource::Activation && row == 0) ||
                                             (nanSource == KleidiAIFCNanSource::Weights && col == nanWeightN) ||
                                             (nanSource == KleidiAIFCNanSource::Bias && col == nanBiasN);
                    float expected = biasData[col];
                    float magnitude = std::abs(biasData[col]);
                    for (size_t reduction = 0; reduction < k; ++reduction) {
                        // Keep multiply and add separate so FP_CONTRACT does not fuse overflow terms into FMA.
                        const float product = src[row * k + reduction] * weightData[reduction * n + col];
                        expected += product;
                        magnitude += std::abs(product);
                    }
                    const float value = actual[row * n + col];
                    if (shouldBeNan || std::isnan(expected)) {
                        EXPECT_TRUE(std::isnan(value));
                    } else if (!std::isfinite(expected)) {
                        EXPECT_EQ(value, expected);
                    } else {
                        // The SME2 kernel fuses multiply and add, so finite values can differ by rounding.
                        EXPECT_TRUE(std::isfinite(value));
                        const float tolerance =
                            static_cast<float>(k) * std::numeric_limits<float>::epsilon() * magnitude;
                        EXPECT_NEAR(value, expected, tolerance);
                    }
                }
            }
        }
    }
}
#    endif

#    if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
class KleidiAIFCSvlConsistencyTest : public KleidiAIFCFixture<bool> {};

TEST_F(KleidiAIFCSvlConsistencyTest, PreservesResultsAndCallerSvlAfterChangingSvl) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

#        if defined(__linux__)
    const int packingSvlResult = ::prctl(PR_SME_GET_VL, 0, 0, 0, 0);
    ASSERT_GE(packingSvlResult, 0) << "Unable to query SME streaming vector length";
    const auto packingSvlControl = static_cast<unsigned long>(packingSvlResult);
    const size_t packingSvl = packingSvlControl & PR_SME_VL_LEN_MASK;

    constexpr size_t n = 257;
    constexpr size_t k = 64;
    auto weights = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {n, k}));
    auto* weightData = weights->template getDataAs<float>();
    for (size_t col = 0; col < n; ++col) {
        for (size_t reduction = 0; reduction < k; ++reduction) {
            weightData[col * k + reduction] = kleidiAIFCWeightValue(col, reduction);
        }
    }
    auto bias = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {n}));
    for (size_t col = 0; col < n; ++col) {
        bias->template getDataAs<float>()[col] = kleidiAIFCBiasValue(col);
    }

    const auto makeExactArgs = [&](size_t m) {
        auto memory = makeArgs(m, n, k, true, weights, bias);
        return memory;
    };

    FCAttrs attrs;
    auto memory = makeExactArgs(1);
    MatMulKleidiAIExecutor executor(attrs, memory, executorContext);
    struct RestoreCallerSvl {
        unsigned long svl;
        ~RestoreCallerSvl() {
            static_cast<void>(::prctl(PR_SME_SET_VL, svl, 0, 0, 0));
        }
    } restoreCallerSvl{packingSvlControl};

    size_t customSvl = 0;
    for (size_t requestedSvl = 16; requestedSvl <= 256; requestedSvl += 16) {
        if (requestedSvl == packingSvl) {
            continue;
        }
        const auto requestedSvlControl = static_cast<unsigned long>(requestedSvl) |
                                         (packingSvlControl & ~static_cast<unsigned long>(PR_SME_VL_LEN_MASK));
        static_cast<void>(::prctl(PR_SME_SET_VL, requestedSvlControl, 0, 0, 0));
        const int activeSvlResult = ::prctl(PR_SME_GET_VL, 0, 0, 0, 0);
        if (activeSvlResult >= 0) {
            const size_t activeSvl = static_cast<size_t>(activeSvlResult) & PR_SME_VL_LEN_MASK;
            if (activeSvl != packingSvl) {
                customSvl = activeSvl;
                break;
            }
        }
        static_cast<void>(::prctl(PR_SME_SET_VL, packingSvlControl, 0, 0, 0));
    }
    if (customSvl == 0) {
        GTEST_SKIP() << "Only one SME streaming vector length is supported";
    }

    for (const size_t m : {1, 2}) {
        SCOPED_TRACE(::testing::Message() << "M=" << m);
        memory = makeExactArgs(m);
        ASSERT_TRUE(executor.update(memory));
        executor.execute(memory);

        const int activeSvlResult = ::prctl(PR_SME_GET_VL, 0, 0, 0, 0);
        ASSERT_GE(activeSvlResult, 0);
        EXPECT_EQ(static_cast<size_t>(activeSvlResult) & PR_SME_VL_LEN_MASK, customSvl);

        const auto* actual = memory.at(ARG_DST)->template getDataAs<float>();
        for (size_t row = 0; row < m; ++row) {
            for (size_t col = 0; col < n; ++col) {
                float expected = kleidiAIFCBiasValue(col);
                for (size_t reduction = 0; reduction < k; ++reduction) {
                    expected += kleidiAIFCInputValue(row, reduction) * kleidiAIFCWeightValue(col, reduction);
                }
                EXPECT_NEAR(actual[row * n + col], expected, 1.0e-4F);
            }
        }
    }
#        else
    GTEST_SKIP() << "Per-thread SME SVL switching is Linux-specific";
#        endif
}
#    endif

#    if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
class KleidiAIFCNonuniformSme2Test : public KleidiAIFCFixture<bool> {};

TEST_F(KleidiAIFCNonuniformSme2Test, SupportsBothSourceLayoutsForGemvAndGemm) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

    constexpr size_t n = 257;
    constexpr size_t k = 64;
    for (const bool weightsNonTransposed : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "weightsNonTransposed=" << weightsNonTransposed);
        runAndCompare(KleidiAIFCMatMulCase{1, n, k, weightsNonTransposed, true}, {1});
        runAndCompare(KleidiAIFCMatMulCase{2, n, k, weightsNonTransposed, true}, {2});
    }
}

class KleidiAIFCTemporaryLhsScratchTest : public KleidiAIFCFixture<bool> {};

TEST_F(KleidiAIFCTemporaryLhsScratchTest, UsesTemporaryLhsScratchWhenBufferIsUnavailable) {
    if (!ov::with_cpu_arm_sme2()) {
        GTEST_SKIP() << "SME2 is not available";
    }

    constexpr size_t m = 2;
    constexpr size_t n = 17;
    constexpr size_t k = 64;
    auto weights = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {k, n}));
    auto* weightData = weights->template getDataAs<float>();
    for (size_t reduction = 0; reduction < k; ++reduction) {
        for (size_t col = 0; col < n; ++col) {
            weightData[reduction * n + col] = kleidiAIFCWeightValue(col, reduction);
        }
    }
    auto bias = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {n}));
    for (size_t col = 0; col < n; ++col) {
        bias->template getDataAs<float>()[col] = kleidiAIFCBiasValue(col);
    }

    MemoryPtr lhsPackedMemory;
    kai_common::uKernel<kai_common::KAIKernelTag::F32_SME2_MOPA> kernel(n, k, lhsPackedMemory);
    auto rhsPackedMemory =
        makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::u8, {kernel.get_rhsPackedSize()}));
    kernel.packData(false, weights, bias, true, nullptr, rhsPackedMemory);

    auto srcMemory = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {m, k}));
    auto dstMemory = makeKleidiAIFCMemory(engine, makeKleidiAIFCDesc(ov::element::f32, {m, n}));
    auto* src = srcMemory->template getDataAs<float>();
    for (size_t row = 0; row < m; ++row) {
        for (size_t reduction = 0; reduction < k; ++reduction) {
            src[row * k + reduction] = kleidiAIFCInputValue(row, reduction);
        }
    }

    kernel.execute(cpuParallel, m, k, dstMemory, srcMemory);
    const auto* actual = dstMemory->template getDataAs<float>();
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
            float expected = kleidiAIFCBiasValue(col);
            for (size_t reduction = 0; reduction < k; ++reduction) {
                expected += kleidiAIFCInputValue(row, reduction) * kleidiAIFCWeightValue(col, reduction);
            }
            EXPECT_NEAR(actual[row * n + col], expected, 1.0e-4F) << "row=" << row << ", col=" << col;
        }
    }
}
#    endif

class KleidiAIFCLayoutSupportTest : public ::testing::TestWithParam<bool> {};

TEST_P(KleidiAIFCLayoutSupportTest, SupportsFP32Weights) {
#    if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    const bool weightsNonTransposed = GetParam();
    FCConfig config;
    config.attrs.weightsNonTransposed = weightsNonTransposed;
    config.descs[ARG_WEI] =
        std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32,
                                               weightsNonTransposed ? Shape({64, 17}) : Shape({17, 64}));
    EXPECT_EQ(MatMulKleidiAIExecutor::supports(config), hasArmISASupport(ArmISA::ASIMD));

    FCAttrs attrs;
    attrs.weightsNonTransposed = weightsNonTransposed;
    MemoryDescArgs descs;
    descs[ARG_SRC] = std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32, Shape({2, 64}));
    descs[ARG_WEI] = config.descs[ARG_WEI];
    descs[ARG_BIAS] = std::make_shared<EmptyMemoryDesc>();
    descs[ARG_DST] = std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32, Shape({2, 17}));
    const FCConfig executorConfig{descs, attrs};
    const auto& implementations = getImplementations<FCAttrs>();
    const auto firstSuitable = std::find_if(implementations.begin(), implementations.end(), [&](const auto& impl) {
        return impl.supports(executorConfig, {});
    });
    ASSERT_NE(firstSuitable, implementations.end());
    const auto hasSuitableImplementation = [&](const char* name) {
        const auto impl = std::find_if(implementations.begin(), implementations.end(), [&](const auto& item) {
            return std::string_view(item.name()) == name;
        });
        return impl != implementations.end() && impl->supports(executorConfig, {});
    };
    if (ov::with_cpu_arm_sme2()) {
        EXPECT_STREQ(firstSuitable->name(), "fullyconnected_kleidiai_sme2");
    } else if (hasArmISASupport(ArmISA::ASIMD)) {
        EXPECT_FALSE(hasSuitableImplementation("fullyconnected_kleidiai_sme2"));
        EXPECT_STREQ(firstSuitable->name(), "fullyconnected_acl");
    }
#    else
    GTEST_SKIP() << "KleidiAI FP32 executor is ARM-only";
#    endif
}

INSTANTIATE_TEST_SUITE_P(smoke_KleidiAIFC, KleidiAIFCLayoutSupportTest, ::testing::Bool());

class KleidiAIFCShapeTest : public KleidiAIFCFixture<KleidiAIFCMatMulCase> {};

TEST_P(KleidiAIFCShapeTest, MatchesFP32Reference) {
    const auto testCase = GetParam();
    runAndCompare(testCase, {testCase.m});
}

INSTANTIATE_TEST_SUITE_P(smoke_KleidiAIFC,
                         KleidiAIFCShapeTest,
                         ::testing::Values(KleidiAIFCMatMulCase{1, 17, 64, false, false},
                                           KleidiAIFCMatMulCase{1, 17, 64, false, true},
                                           KleidiAIFCMatMulCase{1, 17, 64, true, false},
                                           KleidiAIFCMatMulCase{1, 17, 64, true, true},
                                           KleidiAIFCMatMulCase{32, 64, 64, false, false},
                                           KleidiAIFCMatMulCase{32, 64, 64, false, true},
                                           KleidiAIFCMatMulCase{32, 64, 64, true, false},
                                           KleidiAIFCMatMulCase{32, 64, 64, true, true},
                                           KleidiAIFCMatMulCase{37, 17, 65, false, false},
                                           KleidiAIFCMatMulCase{37, 17, 65, false, true},
                                           KleidiAIFCMatMulCase{37, 17, 65, true, false},
                                           KleidiAIFCMatMulCase{37, 17, 65, true, true}));

class KleidiAIFCDynamicShapeTest : public KleidiAIFCFixture<bool> {};

TEST_P(KleidiAIFCDynamicShapeTest, UpdatesAndExecutesAcrossMChanges) {
    const bool weightsNonTransposed = GetParam();
    for (const bool hasBias : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "weightsNonTransposed=" << weightsNonTransposed << ", hasBias=" << hasBias);
        runAndCompare(KleidiAIFCMatMulCase{1, 17, 65, weightsNonTransposed, hasBias}, {1, 37, 1, 64});
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_KleidiAIFC, KleidiAIFCDynamicShapeTest, ::testing::Bool());

}  // namespace
}  // namespace ov::intel_cpu::test

#endif  // OV_CPU_WITH_KLEIDIAI
