// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/dnnl/dnnl_fp8_matmul_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_executor.hpp"
#include "nodes/executors/dnnl/dnnl_matmul_primitive.hpp"
#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/implementation_utils.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

namespace {

// children of the context's scratchpad, the nested matmul executor uses the pad's own block
enum ScratchPadChild : uint8_t { kPadQuantizedSrc = 0, kPadSrcScales = 1 };

// the weights memory of the FC is [OC, IC] (weightsNonTransposed only changes its layout)
size_t weightsIC(const MemoryArgs& memory) {
    return memory.at(ARG_WEI)->getDescPtr()->getShape().getStaticDims().back();
}

}  // namespace

DnnlFp8MatMulExecutor::DnnlFp8MatMulExecutor(const MatMulAttrs& attrs,
                                             const SrcQuantization& quantization,
                                             const MemoryArgs& memory,
                                             const ExecutorContext::CPtr& context)
    : m_context(context),
      m_quantization(quantization),
      // the static quantization has one multiplier for the whole row
      m_quantizer(memory.at(ARG_SRC)->getPrecision(),
                  quantization.type,
                  quantization.groupSize != 0 ? quantization.groupSize : weightsIC(memory),
                  quantization.groupSize == 0,
                  context->getRuntimeCache()),
      m_K(weightsIC(memory)),
      m_dstRank(memory.at(ARG_DST)->getShape().getRank()),
      m_qsrcPad(context->getScratchPad()->child(kPadQuantizedSrc)),
      m_srcScalesPad(context->getScratchPad()->child(kPadSrcScales)) {
    OPENVINO_ASSERT(any_of(quantization.type, ov::element::f8e4m3, ov::element::f8e5m2),
                    "DnnlFp8MatMulExecutor: unsupported quantized src type ",
                    quantization.type);
    OPENVINO_ASSERT(isStatic() == DnnlMatMulPrimitive::useSrcCommonScale(attrs) &&
                        isStatic() != DnnlMatMulPrimitive::useSrcGroupScales(attrs),
                    "DnnlFp8MatMulExecutor: the matmul src scales don't match the src quantization");
    OPENVINO_ASSERT(isStatic() || attrs.dynamicQuantizationGroupSize == quantization.groupSize,
                    "DnnlFp8MatMulExecutor: the matmul src scale groups don't match the src quantization");

    // the nested matmul sees a fp8 src of the node src shape
    const auto& srcDesc = memory.at(ARG_SRC)->getDescPtr();
    m_qsrc = m_qsrcPad->createScratchPadMem(srcDesc->cloneWithNewPrecision(quantization.type));
    m_matmulArgs = memory;
    m_matmulArgs[ARG_SRC] = m_qsrc;
    m_matmul =
        std::make_shared<DnnlExecutor<DnnlMatMulPrimitive,
                                      MatMulAttrs,
                                      DnnlShapeAgnosticData,
                                      DefaultInstantiator<DnnlMatMulPrimitive, MatMulAttrs, DnnlShapeAgnosticData>>>(
            attrs,
            m_matmulArgs,
            context,
            false);
}

bool DnnlFp8MatMulExecutor::update(const MemoryArgs& memory) {
    const auto& srcDims = memory.at(ARG_SRC)->getShape().getStaticDims();
    OPENVINO_ASSERT(!srcDims.empty() && srcDims.back() == m_K,
                    "DnnlFp8MatMulExecutor: the src innermost dim must be IC (",
                    m_K,
                    ")");
    m_M = 1;
    for (size_t i = 0; i + 1 < srcDims.size(); i++) {
        m_M *= srcDims[i];
    }

    // dense [M, K] fp8 src, rewritten on every execution
    m_qsrc =
        m_qsrcPad->createScratchPadMem(std::make_shared<CpuBlockedMemoryDesc>(m_quantization.type, Shape(srcDims)));
    m_matmulArgs = memory;
    m_matmulArgs[ARG_SRC] = m_qsrc;

    if (!isStatic()) {
        // one scale per (row, K group): the src dims with K / groupSize, extended to the rank of the matmul problem
        // (the src scales mask of the primitive covers all its dims)
        const size_t rank = std::max({srcDims.size(), size_t{2}, m_dstRank});
        VectorDims scaleDims(rank - srcDims.size(), 1);
        scaleDims.insert(scaleDims.end(), srcDims.begin(), srcDims.end());
        scaleDims.back() = m_K / m_quantization.groupSize;
        m_srcScales = m_srcScalesPad->createScratchPadMem(
            std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32, Shape(scaleDims)));
        m_matmulArgs[ARG_SRC | ARG_ATTR_SCALES] = m_srcScales;
    }

    return m_matmul->update(m_matmulArgs);
}

void DnnlFp8MatMulExecutor::execute(const MemoryArgs& memory) {
    // the scratchpad blocks may have been re-allocated since update(): the pointers are read here
    auto* qsrc = static_cast<uint8_t*>(m_qsrc->getData());
    const auto& cpuParallel = m_context->getCpuParallel();
    if (isStatic()) {
        m_quantizer.quantizeStatic(memory.at(ARG_SRC)->getData(), qsrc, m_quantization.scale, m_M, m_K, cpuParallel);
    } else {
        m_quantizer.quantize(memory.at(ARG_SRC)->getData(),
                             qsrc,
                             static_cast<float*>(m_srcScales->getData()),
                             m_M,
                             m_K,
                             cpuParallel);
    }
    m_matmul->execute(m_matmulArgs);
}

impl_desc_type DnnlFp8MatMulExecutor::implType() const {
    return m_matmul->implType();
}

void DnnlFp8MatMulExecutor::moveMemToNumaNode(int numaNodeID) {
    m_matmul->moveMemToNumaNode(numaNodeID);
}

}  // namespace ov::intel_cpu
