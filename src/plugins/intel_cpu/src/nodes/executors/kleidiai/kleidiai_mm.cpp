// Copyright (C) 2018-2026 Intel Corporation
// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include "kleidiai_mm.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "kleidiai_common.hpp"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/acl/acl_fullyconnected_utils.hpp"
#include "nodes/executors/debug_messages.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/implementation_utils.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/arm_isa_support.h"
#include "utils/cpu_utils.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

using namespace executor;
using namespace ov::element;

template <typename T>
static std::vector<T> normalizeDimsTo2D(const std::vector<T>& dims) {
    return {std::accumulate(dims.begin(), dims.end() - 1, static_cast<T>(1), std::multiplies<T>()),
            dims[dims.size() - 1]};
}

static bool useDynamicQuantizationImpl(const FCAttrs& attrs, const MemoryDescPtr& weightDesc) {
    if (attrs.dynamicQuantizationGroupSize != std::numeric_limits<uint64_t>::max()) {
        return false;
    }

    if (!hasArmISASupport(ArmISA::DOTPROD) && !hasArmISASupport(ArmISA::I8MM)) {
        return false;
    }

    return weightDesc->getPrecision() == element::i8 || weightDesc->getPrecision() == element::i4 ||
           weightDesc->getPrecision() == element::u4;
}

bool MatMulKleidiAIExecutor::supports(const FCConfig& config) {
    VERIFY(hasArmISASupport(ArmISA::DOTPROD), UNSUPPORTED_ISA);

    // ASYM INT4 groupwise kernel is N×K only (no K×N variant)
    const auto& weiPrec = config.descs.at(ARG_WEI)->getPrecision();
    if (weiPrec == element::u4 && config.attrs.weightsNonTransposed) {
        return false;
    }

    return any_of(weiPrec, element::f32, element::f16) ||
           useDynamicQuantizationImpl(config.attrs, config.descs.at(ARG_WEI));
}

MatMulKleidiAIExecutor::MatMulKleidiAIExecutor(const FCAttrs& attrs,
                                               const MemoryArgs& memory,
                                               const ExecutorContext::CPtr& context)
    : executorContext(context) {
    kaiMemory = memory;
    auto srcMem = kaiMemory.at(ARG_SRC);
    auto weiMem = kaiMemory.at(ARG_WEI);
    auto weiDims = weiMem->getDesc().getShape().getDims();
    auto N = weiDims[0];
    auto K = weiDims[1];

    const auto createPackedMemory = [&](size_t size, const element::Type& precision) {
        auto desc = std::make_shared<CpuBlockedMemoryDesc>(precision, Shape({size}));
        rhsPackedMem = std::make_shared<Memory>(context->getEngine(), desc);
    };

    FCConfig fcConfig;
    fcConfig.attrs = attrs;
    fcConfig.descs = memoryDescsFromMemory(kaiMemory);

    if (weiMem->getDescPtr()->getPrecision() == ov::element::i8 && !attrs.weightsNonTransposed) {
        const auto srcDesc = MemoryDescUtils::convertToDnnlMemoryDesc(weiMem->getDescPtr());
        const auto dstDesc = acl_fc_executor::makeTransposedWeightDescriptor(srcDesc, srcDesc);
        kaiMemory.at(ARG_WEI) = acl_fc_executor::reorderData(srcDesc, dstDesc, memory.at(ARG_WEI), context);
        fcConfig.attrs.weightsNonTransposed = true;
    }

    kai_common::kaiFactory kernel_factory;
    const auto createKernel = kernel_factory.getKernelBuilder(fcConfig, K);
    OPENVINO_ASSERT(createKernel, "Unsupported KleidiAI kernel configuration");
    _kernel = createKernel(N, K, kaiMemory, rhsPackedMem, lhsPackedMem);
    createPackedMemory(_kernel->get_RHSPackedSize(), i8);
    _kernel->packWeights(kaiMemory, fcConfig.attrs.weightsNonTransposed);

    scratchPad = context->getScratchPad();
}

bool MatMulKleidiAIExecutor::update(const MemoryArgs& memory) {
    const auto& weiDesc = memory.at(ARG_WEI)->getDescPtr();
    const auto& dstDesc = memory.at(ARG_DST)->getDescPtr();
    const auto& wgtDims = weiDesc->getShape().getStaticDims();
    // Weights are transposed by MatMulConstTransposesExtraction
    // K is the IC of weight
    // the weight is reshaped to [-1, K] in ConvertMatMulToFC
    OPENVINO_ASSERT(wgtDims.size() == 2, "Weights Shape must be 2D");
    K = wgtDims[1];
    N = wgtDims[0];

    const auto& outDims = dstDesc->getShape().getStaticDims();
    if (outDims.size() > 2) {
        M = std::accumulate(outDims.begin(), outDims.end() - 1, 1, std::multiplies<>());
    } else {
        M = outDims[0];
    }
    const size_t lhsPackedSize = _kernel->get_LHSPackedSize(M);
    if (lhsPackedSize > 0) {
        auto lhsPackedDesc = std::make_shared<CpuBlockedMemoryDesc>(i8, Shape({rnd_up(lhsPackedSize, 64)}));
        lhsPackedMem = scratchPad->createScratchPadMem(lhsPackedDesc);
    }
    return true;
}

void MatMulKleidiAIExecutor::execute(const MemoryArgs& memory) {
    const auto& srcMem = memory.at(ARG_SRC);
    const auto srcDims = normalizeDimsTo2D(srcMem->getDesc().getShape().getDims());
    kaiMemory[ARG_SRC] = srcMem;
    kaiMemory[ARG_DST] = memory.at(ARG_DST);
    _kernel->execute(executorContext->getCpuParallel(), srcDims[0]);
}

void MatMulKleidiAIExecutor::moveMemToNumaNode([[maybe_unused]] int numaNodeID) {
    OPENVINO_THROW_NOT_IMPLEMENTED("'moveMemToNumaNode' is not implemented by the executor");
}

}  // namespace ov::intel_cpu
