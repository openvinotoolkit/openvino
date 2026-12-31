// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_shape.h"
#include "graph_context.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/dnnl/dnnl_executor.hpp"
#include "nodes/executors/dnnl/dnnl_matmul_primitive.hpp"
#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/implementation_utils.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "weights_cache.hpp"

namespace ov::intel_cpu {
namespace {

using MatMulDnnlExecutor =
    DnnlExecutor<DnnlMatMulPrimitive,
                 MatMulAttrs,
                 DnnlShapeAgnosticData,
                 DefaultInstantiator<DnnlMatMulPrimitive, MatMulAttrs, DnnlShapeAgnosticData>>;

MemoryArgs makeMatMulMemory(const GraphContext::CPtr& graph,
                            const ov::PartialShape& srcShape,
                            const ov::PartialShape& weiShape,
                            const ov::PartialShape& dstShape,
                            ov::element::Type precision = ov::element::f32) {
    const auto& engine = graph->getEngine();
    const auto makeMem = [&](const ov::PartialShape& ps) -> MemoryPtr {
        return std::make_shared<Memory>(engine, std::make_shared<CpuBlockedMemoryDesc>(precision, Shape(ps)));
    };
    return {
        {ARG_SRC, makeMem(srcShape)},
        {ARG_WEI, makeMem(weiShape)},
        {ARG_BIAS, MemoryDescUtils::makeEmptyMemory(graph)},
        {ARG_DST, makeMem(dstShape)},
    };
}

const std::vector<impl_desc_type>& testImplPriorities() {
    static const std::vector<impl_desc_type> priorities = {
        impl_desc_type::unknown,
        impl_desc_type::gemm_acl,
        impl_desc_type::gemm_kleidiai,
        impl_desc_type::brgemm_avx512_amx,
        impl_desc_type::brgemm_avx512,
        impl_desc_type::brgemm_avx2,
        impl_desc_type::jit_gemm,
        impl_desc_type::gemm_blas,
        impl_desc_type::gemm_any,
        impl_desc_type::ref_any,
    };
    return priorities;
}

class MatMulDynamicImplTypeTest
    : public ::testing::TestWithParam<std::pair<ov::PartialShape, ov::PartialShape>> {};

TEST_P(MatMulDynamicImplTypeTest, ReportsExecutedImplTypeAfterUpdate) {
    const auto& [dynSrcShape, dynWeiShape] = GetParam();
    const ov::PartialShape dynDstShape = {dynSrcShape[0], dynSrcShape[1], dynSrcShape[2], dynWeiShape[3]};

    Config conf;
    conf.rtCacheCapacity = 100;
    const auto graph = std::make_shared<GraphContext>(conf, std::make_shared<WeightsSharing>(), false);
    const auto context = std::make_shared<ExecutorContext>(
        graph,
        testImplPriorities(),
        std::make_shared<std::unordered_map<std::string, MemoryPtr>>());
    const MatMulAttrs attrs{};

    const auto dynMemory = makeMatMulMemory(graph, dynSrcShape, dynWeiShape, dynDstShape);
    auto dynExecutor = std::make_shared<MatMulDnnlExecutor>(attrs, dynMemory, context, false);

    const ov::PartialShape concreteSrcShape{2, 4, 64, 64};
    const ov::PartialShape concreteWeiShape{2, 1, 64, 256};
    const ov::PartialShape concreteDstShape{2, 4, 64, 256};
    const auto concreteMemory = makeMatMulMemory(graph, concreteSrcShape, concreteWeiShape, concreteDstShape);

    ASSERT_TRUE(dynExecutor->update(concreteMemory));

    auto staticExecutor = std::make_shared<MatMulDnnlExecutor>(attrs, concreteMemory, context, false);
    ASSERT_TRUE(staticExecutor->update(concreteMemory));

    EXPECT_NE(dynExecutor->implType(), impl_desc_type::undef);
    EXPECT_EQ(dynExecutor->implType(), staticExecutor->implType());
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    MatMulDynamicImplTypeTest,
    ::testing::Values(
        std::make_pair(ov::PartialShape{-1, -1, -1, -1}, ov::PartialShape{-1, -1, -1, -1}),
        std::make_pair(ov::PartialShape{2, 4, -1, -1}, ov::PartialShape{2, 1, -1, 256})));

TEST(MatMulDynamicImplTypeStaticBroadcastTest, ShapeAgnosticDataPreservesStaticBroadcastBatchDim) {
    Config conf;
    conf.rtCacheCapacity = 100;
    const auto graph = std::make_shared<GraphContext>(conf, std::make_shared<WeightsSharing>(), false);
    const auto context = std::make_shared<ExecutorContext>(
        graph,
        testImplPriorities(),
        std::make_shared<std::unordered_map<std::string, MemoryPtr>>());
    const MatMulAttrs attrs{};

    const auto dynMemory = makeMatMulMemory(graph, {2, 4, -1, -1}, {2, 1, -1, 256}, {2, 4, -1, 256});
    const auto dynData = DnnlMatMulPrimitive::createShapeAgnosticData(attrs, dynMemory, context, false);

    const auto staticDummyMemory = makeMatMulMemory(graph, {2, 4, 32, 32}, {2, 1, 32, 256}, {2, 4, 32, 256});
    const auto staticData = DnnlMatMulPrimitive::createShapeAgnosticData(attrs, staticDummyMemory, context, false);

    EXPECT_NE(dynData->m_implType, impl_desc_type::undef);
    EXPECT_EQ(dynData->m_implType, staticData->m_implType);
}

TEST(MatMulDynamicImplTypeStaticBroadcastTest, ShapeAgnosticDataRespectsBoundedBroadcastBatchDimWithFp16) {
    Config conf;
    conf.rtCacheCapacity = 100;
    conf.inferencePrecision = ov::element::f16;
    const auto graph = std::make_shared<GraphContext>(conf, std::make_shared<WeightsSharing>(), false);
    const auto context = std::make_shared<ExecutorContext>(
        graph,
        testImplPriorities(),
        std::make_shared<std::unordered_map<std::string, MemoryPtr>>());
    const MatMulAttrs attrs{};

    const ov::PartialShape dynSrcShape{2, 4, 32, 32};
    const ov::PartialShape dynWeiShape{ov::Dimension(0, 1), 1, 32, 16};
    const ov::PartialShape dynDstShape{2, 4, 32, 16};
    const auto dynMemory = makeMatMulMemory(graph, dynSrcShape, dynWeiShape, dynDstShape, ov::element::f16);
    const auto dynData = DnnlMatMulPrimitive::createShapeAgnosticData(attrs, dynMemory, context, false);

    const ov::PartialShape concreteWeiShape{1, 1, 32, 16};
    const auto concreteMemory =
        makeMatMulMemory(graph, dynSrcShape, concreteWeiShape, dynDstShape, ov::element::f16);
    const auto staticData = DnnlMatMulPrimitive::createShapeAgnosticData(attrs, concreteMemory, context, false);

    EXPECT_NE(dynData->m_implType, impl_desc_type::undef);
    EXPECT_EQ(dynData->m_implType, staticData->m_implType);

    auto dynExecutor = std::make_shared<MatMulDnnlExecutor>(attrs, dynMemory, context, false);
    ASSERT_TRUE(dynExecutor->update(concreteMemory));
    EXPECT_NE(dynExecutor->implType(), impl_desc_type::undef);
    EXPECT_EQ(dynExecutor->implType(), staticData->m_implType);
}

}  // namespace
}  // namespace ov::intel_cpu
