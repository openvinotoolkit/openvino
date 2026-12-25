// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <node.h>

#if defined(__linux__)
#    include <atomic>
#endif
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "edge.h"
#include "graph_context.h"
#include "kernels/x64/gather_uni_kernel.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::node {

class Gather : public Node {
public:
    Gather(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    void getSupportedDescriptors() override {};
    void initSupportedPrimitiveDescriptors() override;
    void createPrimitive() override;
    void execute(const dnnl::stream& strm) override;
    bool created() const override;
    bool neverExecute() const override;
    bool isExecutable() const override;
    void resolveInPlaceEdges(Edge::LOOK look) override;

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;
    static ov::element::TypeVector getSupportedCompressedWeightsTypes();

    struct threadExecParams {
        std::vector<int> specIdxInBytes;
        std::vector<int> permIdxMask;
        std::vector<int> srcBeforeAxisDiff;
        std::vector<int> idxBatchSumInBytes;
        std::vector<int> dataBeforeAxisSumInBytes;

        std::vector<int> afterAxIdxInBytes;
        std::vector<int> specIdxDiff;
        std::vector<int> beforeAxPermMask;
        std::vector<int> afterAxPermMask;
        size_t betweenBatchAndAxisIter = 0;
        size_t specIdxAndAfterAxIterB = 0;

        uint64_t workAmount = 0;
        uint64_t dstStart = 0;
    };

    template <typename OUT_TYPE, typename IN_TYPE, typename SCALE_TYPE>
    void execCompressed8Bit();
    static int8_t get_i4(const uint8_t* src, size_t idx);
    static int8_t get_u4(const uint8_t* src, size_t idx);
    static int8_t get_u3(const uint8_t* src, size_t idx);
    template <typename OUT_TYPE, int8_t getLowBit(const uint8_t*, size_t), typename SCALE_TYPE>
    void execCompressedLowBit();
    bool canFuse(const NodePtr& node) const override;

protected:
    void executeDynamicImpl(const dnnl::stream& strm) override;
    bool needPrepareParams() const override;
    void prepareParams() override;

private:
    void initShortParams(threadExecParams& p, uint64_t start);
    void execReference();

    bool canOptimize1DCase = false;
    void exec1DCase();

    bool compressed = false;
    void execCompressed();

    bool isDataShapeStat = false;
    bool isIdxShapeStat = false;
    bool isAxisInputConst = false;

    bool reverseIndexing = false;

    ov::element::Type dataPrecision;
    ov::element::Type outPrecision;
    uint64_t dataTypeSize = 1LU;
    uint64_t outTypeSize = 1LU;
    static constexpr uint64_t idxTypeSize = sizeof(int);

    int axis = 0;
    int axisDim = 0;
    int batchDims = 0;
    int dataSrcRank = 1;
    uint64_t specIndicesSize = 0LU;
    uint64_t beforeBatchSize = 0LU;
    uint64_t beforeAxisSize = 0LU;
    uint64_t betweenBatchAndAxisSize = 0LU;
    uint64_t afterAxisSize = 0LU;
    uint64_t afterAxisSizeInBytes = 0LU;
    uint64_t afterAxisSizeInBytesOut = 0LU;
    uint64_t axisAndAfterAxisSizeInBytes = 0LU;
    uint64_t axisAndAfterAxisSize = 0LU;
    uint64_t srcAfterBatchSizeInBytes = 0LU;
    uint64_t srcAfterBatchSize = 0LU;
    uint64_t specIdxAndAfterAxSizeB = 0LU;
    uint64_t specIdxAndAfterAxSizeBOut = 0LU;
    uint64_t specIdxAndAfterAxSize = 0LU;
    uint64_t totalWork = 0LU;

    std::vector<threadExecParams> execParamsPerThread;
    std::vector<int> constIndices;

    static constexpr size_t GATHER_DATA = 0;
    static constexpr size_t GATHER_INDICES = 1;
    static constexpr size_t GATHER_AXIS = 2;
    static constexpr size_t GATHER_SCALE = 3;
    static constexpr size_t GATHER_ZP = 4;

    bool have_zp = false;
    bool have_scalar_zp = false;
    bool have_scalar_scale = false;
    size_t zp_group_size = 1U;
    size_t scale_group_size = 1U;
    size_t m_threads_num = 0LU;
#if defined(__linux__)
    std::atomic<const void*> m_advisedDataPtr{nullptr};
    std::atomic<const void*> m_advisedScalePtr{nullptr};
#endif

    std::shared_ptr<jitGatherKernelBase> jitKernel;
};

}  // namespace ov::intel_cpu::node
