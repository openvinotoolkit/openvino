// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/dnnl/dnnl_matmul_primitive.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "config.h"
#include "cpu_memory.h"
#include "cpu_shape.h"
#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "weights_cache.hpp"

// The column-major src copy exists only with ACL (useColMajorSrc in dnnl_matmul_primitive.cpp).
#if defined(OV_CPU_WITH_ACL)
using namespace ov::intel_cpu;
using dnnl::memory;

namespace {

// Decode query-key product of grouped-query attention: Q [1, Hk, G, 1, D] x K^T, with the key stored [1, Hk, 1, S, D].
// The output is the same with and without the column-major copy of Q, so this checks the layout the oneDNN primitive
// created at run time reads.
struct DecodeQKCase {
    std::string name;
    ov::element::Type precision;
    VectorDims src, wei;
    // src the primitive reads, after the batch fold: [Hk, G, D] (rank 5 when not folded)
    memory::dims primitiveSrcDims, primitiveSrcStrides;
};

void PrintTo(const DecodeQKCase& c, std::ostream* os) {
    *os << c.name;
}

memory::dims denseStrides(const memory::dims& dims) {
    memory::dims strides(dims.size(), 1);
    for (size_t i = dims.size() - 1; i > 0; --i) {
        strides[i - 1] = strides[i] * dims[i];
    }
    return strides;
}

// Same dims and the same strides on the dims that address memory (a size-1 dim's stride is never used).
void expectLayout(const memory::desc& actual, const memory::dims& dims, const memory::dims& strides) {
    ASSERT_EQ(actual.get_dims(), dims);
    const auto actualStrides = actual.get_strides();
    for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] != 1) {
            EXPECT_EQ(actualStrides[i], strides[i]) << "dim " << i;
        }
    }
}

// By default, ACL, then the reference GEMM (reported as jit_gemm) and the reference matmul (ref_any). No leading
// "unknown": createPrimitiveDesc would then take the first implementation oneDNN offers (brg:sve_512 on SVE512 hosts)
// instead of ranking them by this list.
std::shared_ptr<ExecutorContext> makeContext(const GraphContext::CPtr& graphContext,
                                             std::vector<impl_desc_type> priorities = {impl_desc_type::gemm_acl,
                                                                                       impl_desc_type::jit_gemm,
                                                                                       impl_desc_type::ref_any}) {
    return std::make_shared<ExecutorContext>(graphContext, std::move(priorities));
}

MemoryArgs makeMemoryArgs(const GraphContext::CPtr& graphContext,
                          const ov::element::Type& precision,
                          const Shape& src,
                          const Shape& wei,
                          const Shape& dst) {
    const auto engine = graphContext->getEngine();
    return {
        {ARG_SRC, std::make_shared<Memory>(engine, CpuBlockedMemoryDesc(precision, src))},
        {ARG_WEI, std::make_shared<Memory>(engine, CpuBlockedMemoryDesc(precision, wei))},
        {ARG_DST, std::make_shared<Memory>(engine, CpuBlockedMemoryDesc(precision, dst))},
        {ARG_BIAS, MemoryDescUtils::makeEmptyMemory(graphContext)},
    };
}

class DnnlMatMulPrimitiveDecodeQKTest : public ::testing::TestWithParam<DecodeQKCase> {};

TEST_P(DnnlMatMulPrimitiveDecodeQKTest, SrcLayout) {
    const auto& c = GetParam();
    if (c.precision == ov::element::f16 && !ov::with_cpu_neon_fp16()) {
        GTEST_SKIP() << "Host has no f16 vector arithmetic.";
    }
    const auto graphContext = std::make_shared<GraphContext>(Config{}, std::make_shared<WeightsSharing>(), false);
    const auto context = makeContext(graphContext);
    auto dst = c.src;
    dst.back() = c.wei[c.wei.size() - 2];
    const auto memory = makeMemoryArgs(graphContext, c.precision, Shape(c.src), Shape(c.wei), Shape(dst));
    MatMulAttrs attrs;
    attrs.transposeB = true;

    const auto shapeAgnosticData = DnnlMatMulPrimitive::createShapeAgnosticData(attrs, memory, context, false);
    const auto primitive = DnnlMatMulPrimitive::create(memory, attrs, context, shapeAgnosticData);

    // ACL must run the folded cases: the reference matmul would pass the layout checks below too
    if (c.primitiveSrcDims.size() == 3) {
        EXPECT_EQ(primitive->implType(), impl_desc_type::gemm_acl);
    }
    // callers bind src as it is
    expectLayout(primitive->srcDesc()->getDnnlDesc(), c.primitiveSrcDims, denseStrides(c.primitiveSrcDims));
    expectLayout(primitive->primitiveSrcDesc(), c.primitiveSrcDims, c.primitiveSrcStrides);
}

// clang-format off
const std::vector<DecodeQKCase> cases = {
    // M * (N + K) <= N * K, and f16 also N * K >= 65536: the primitive reads a column-major copy of Q
    {"f32_column_major", ov::element::f32, {1, 2, 4, 1, 128}, {1, 2, 1, 256, 128},
     {2, 4, 128}, {4 * 128, 1, 4}},
    {"f16_column_major", ov::element::f16, {1, 2, 4, 1, 128}, {1, 2, 1, 512, 128},
     {2, 4, 128}, {4 * 128, 1, 4}},
    // the copy would not pay off: the primitive reads Q as it is
    {"f16_small_key", ov::element::f16, {1, 2, 4, 1, 128}, {1, 2, 1, 256, 128},
     {2, 4, 128}, {4 * 128, 128, 1}},
    {"f32_many_rows", ov::element::f32, {1, 2, 8, 1, 16}, {1, 2, 1, 8, 16},
     {2, 8, 16}, {8 * 16, 16, 1}},
    // f32 with 2 to 4 rows and no copy is not folded, and keeps its original rank-5 src
    {"f32_not_folded", ov::element::f32, {1, 2, 4, 1, 16}, {1, 2, 1, 4, 16},
     {1, 2, 4, 1, 16}, {2 * 4 * 16, 4 * 16, 16, 16, 1}},
    // an f16 product below 8192 multiply-adds (here 6144) is not folded either
    {"f16_tiny_not_folded", ov::element::f16, {1, 2, 4, 1, 32}, {1, 2, 1, 24, 32},
     {1, 2, 4, 1, 32}, {2 * 4 * 32, 4 * 32, 32, 32, 1}},
};
// clang-format on

INSTANTIATE_TEST_SUITE_P(smoke_DnnlMatMulPrimitive,
                         DnnlMatMulPrimitiveDecodeQKTest,
                         ::testing::ValuesIn(cases),
                         [](const ::testing::TestParamInfo<DecodeQKCase>& info) {
                             return info.param.name;
                         });

// With dynamic shapes, the implementation type is chosen on dummy shapes: the dummy group of 4 rows is not folded
// (f32, 2 to 4 rows), so the reference GEMM (jit_gemm) is chosen. The runtime group of 8 rows folds and must run ACL.
TEST(smoke_DnnlMatMulPrimitive, ImplementationFollowsRuntimeFold) {
    const auto graphContext = std::make_shared<GraphContext>(Config{}, std::make_shared<WeightsSharing>(), false);
    const auto context = makeContext(graphContext);
    const auto precision = ov::element::f32;
    const Shape wei(VectorDims{1, 2, 1, 4, 16});
    MatMulAttrs attrs;
    attrs.transposeB = true;

    const auto dynamicMemory = makeMemoryArgs(graphContext,
                                              precision,
                                              Shape(ov::PartialShape{1, 2, {4, 8}, 1, 16}),
                                              wei,
                                              Shape(ov::PartialShape{1, 2, {4, 8}, 1, 4}));
    const auto shapeAgnosticData = DnnlMatMulPrimitive::createShapeAgnosticData(attrs, dynamicMemory, context, false);
    // the setup: the dummy shape is not folded and runs the reference GEMM (reported as jit_gemm)
    ASSERT_FALSE(shapeAgnosticData->m_batchFolded);
    ASSERT_EQ(shapeAgnosticData->m_implType, impl_desc_type::jit_gemm);

    const auto memory = makeMemoryArgs(graphContext,
                                       precision,
                                       Shape(VectorDims{1, 2, 8, 1, 16}),
                                       wei,
                                       Shape(VectorDims{1, 2, 8, 1, 4}));
    const auto primitive = DnnlMatMulPrimitive::create(memory, attrs, context, shapeAgnosticData);

    EXPECT_EQ(primitive->implType(), impl_desc_type::gemm_acl);
}

// Both runtime problems fold while their dummies did not, so both implementations are chosen by the node's
// priorities. The runtime cache both nodes share must not hand the second one the primitive built for the first.
TEST(smoke_DnnlMatMulPrimitive, RuntimeCacheKeepsPriorities) {
    Config config;
    config.rtCacheCapacity = 16;  // 0 by default with ACL, which disables the cache
    const auto graphContext = std::make_shared<GraphContext>(config, std::make_shared<WeightsSharing>(), false);
    const auto precision = ov::element::f32;
    const Shape wei(VectorDims{1, 2, 1, 4, 16});
    MatMulAttrs attrs;
    attrs.transposeB = true;
    const auto dynamicMemory = makeMemoryArgs(graphContext,
                                              precision,
                                              Shape(ov::PartialShape{1, 2, {4, 8}, 1, 16}),
                                              wei,
                                              Shape(ov::PartialShape{1, 2, {4, 8}, 1, 4}));
    const auto memory = makeMemoryArgs(graphContext,
                                       precision,
                                       Shape(VectorDims{1, 2, 8, 1, 16}),
                                       wei,
                                       Shape(VectorDims{1, 2, 8, 1, 4}));
    const auto implTypeFor = [&](std::vector<impl_desc_type> priorities) {
        const auto context = makeContext(graphContext, std::move(priorities));
        const auto shapeAgnosticData =
            DnnlMatMulPrimitive::createShapeAgnosticData(attrs, dynamicMemory, context, false);
        EXPECT_FALSE(shapeAgnosticData->m_batchFolded);  // so the runtime fold re-chooses by priorities
        return DnnlMatMulPrimitive::create(memory, attrs, context, shapeAgnosticData)->implType();
    };

    EXPECT_EQ(implTypeFor({impl_desc_type::gemm_acl, impl_desc_type::jit_gemm}), impl_desc_type::gemm_acl);
    EXPECT_EQ(implTypeFor({impl_desc_type::jit_gemm}), impl_desc_type::jit_gemm);
}

}  // namespace
#endif  // OV_CPU_WITH_ACL
