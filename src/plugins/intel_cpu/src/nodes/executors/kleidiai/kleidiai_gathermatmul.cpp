// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include "kleidiai_gathermatmul.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_shape.h"
#include "cpu_types.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/common/offset_helper.hpp"
#include "nodes/executors/debug_messages.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/gathermatmul_config.hpp"
#include "nodes/executors/implementation_utils.hpp"
#include "nodes/executors/kleidiai/kleidiai_common.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/arm_isa_support.h"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

namespace {

constexpr size_t cacheLineSize = 64;

template <typename Args>
typename Args::mapped_type findArg(const Args& args, int id) {
    const auto it = args.find(id);
    return it == args.end() ? nullptr : it->second;
}

bool isEmptyDesc(const MemoryDescPtr& desc) {
    return desc == nullptr || desc->empty();
}

// [E, d0, d1, ...] -> [d0, d1, ...]: removes the gather axis; src and dst may still be dynamic.
MemoryDescPtr dropFirstDim(const MemoryDescPtr& desc) {
    if (isEmptyDesc(desc)) {
        return MemoryDescUtils::makeEmptyDesc();
    }
    const auto& minDims = desc->getShape().getMinDims();
    const auto& maxDims = desc->getShape().getMaxDims();
    return std::make_shared<CpuBlockedMemoryDesc>(
        desc->getPrecision(),
        Shape(VectorDims(minDims.begin() + 1, minDims.end()), VectorDims(maxDims.begin() + 1, maxDims.end())));
}

// View (no copy) of expert `e` of a dense [E, ...] constant; an empty memory for an absent input.
MemoryPtr innerView(const dnnl::engine& engine, const MemoryPtr& mem, size_t e) {
    if (mem == nullptr || isEmptyDesc(mem->getDescPtr())) {
        return std::make_shared<Memory>(engine, MemoryDescUtils::makeEmptyDesc());
    }
    const auto desc = dropFirstDim(mem->getDescPtr());
    const size_t expertBytes = desc->getShape().getElementsCount() * desc->getPrecision().bitwidth() / 8;
    return std::make_shared<Memory>(engine, desc, mem->getDataAs<uint8_t>() + e * expertBytes);
}

// One expert as the 2-D FullyConnected problem [M, K] x [N, K]^T that the kleidiai_common kernels implement.
FCConfig makeInnerConfig(const MemoryDescArgs& descs) {
    FCConfig config;
    config.descs[ARG_SRC] = dropFirstDim(findArg(descs, ARG_SRC));
    config.descs[ARG_WEI] = dropFirstDim(findArg(descs, ARG_WEI));
    config.descs[ARG_BIAS] = dropFirstDim(findArg(descs, ARG_BIAS));
    config.descs[ARG_WEI | ARG_ATTR_SCALES] = dropFirstDim(findArg(descs, ARG_SRC_3));
    config.descs[ARG_WEI | ARG_ATTR_ZERO_POINTS] = dropFirstDim(findArg(descs, ARG_SRC_4));
    config.descs[ARG_DST] = dropFirstDim(findArg(descs, ARG_DST));
    return config;
}

}  // namespace

bool GatherMatMulKleidiAIExecutor::supports(const GatherMatmulConfig& config) {
    const auto& weiDesc = config.descs.at(ARG_WEI);
    VERIFY(weiDesc->getShape().isStatic() && weiDesc->getShape().getRank() == 3, UNSUPPORTED_WEI_RANK);
    VERIFY(weiDesc->getPrecision().is_real() || hasArmISASupport(ArmISA::DOTPROD), UNSUPPORTED_ISA);
    const auto idxDesc = findArg(config.descs, ARG_SRC_1);
    VERIFY(idxDesc && idxDesc->getPrecision() == ov::element::i32, UNSUPPORTED_SRC_PRECISIONS);

    const auto& weiDims = weiDesc->getShape().getStaticDims();
    const size_t E = weiDims[0];
    const size_t N = weiDims[1];
    // Bias is sliced per expert into [N]; scales / zero-points into [N] or [N, G].
    const auto biasDesc = findArg(config.descs, ARG_BIAS);
    if (!isEmptyDesc(biasDesc)) {
        const auto& shape = biasDesc->getShape();
        VERIFY(shape.isStatic() && shape.getStaticDims()[0] == E && shape.getElementsCount() == E * N,
               UNSUPPORTED_BIAS_PRECISIONS);
    }
    for (const int id : {ARG_SRC_3, ARG_SRC_4}) {
        const auto desc = findArg(config.descs, id);
        if (isEmptyDesc(desc)) {
            continue;
        }
        const auto& shape = desc->getShape();
        VERIFY(
            shape.isStatic() && shape.getRank() >= 2 && shape.getStaticDims()[0] == E && shape.getStaticDims()[1] == N,
            UNSUPPORTED_PER_CHANNEL_QUANTIZATION);
    }
    // A kernel must exist for one expert's source / weights / quantization combination.
    VERIFY(kai_common::kaiFactory().getKernelBuilder(makeInnerConfig(config.descs), weiDims[2]) != nullptr,
           UNSUPPORTED_BY_EXECUTOR);
    return true;
}

GatherMatMulKleidiAIExecutor::GatherMatMulKleidiAIExecutor([[maybe_unused]] const GatherMatmulAttrs& attrs,
                                                           const MemoryArgs& memory,
                                                           const ExecutorContext::CPtr& context)
    : m_context(context) {
    const auto& engine = context->getEngine();
    const auto& weiMem = memory.at(ARG_WEI);
    const auto& weiDims = weiMem->getStaticDims();
    OPENVINO_ASSERT(weiDims.size() == 3 && weiDims[0] > 0, "GatherMatmul KleidiAI executor expects [E, N, K] weights");
    weightDim = {.gatherDims = weiDims[0], .N = weiDims[1], .K = weiDims[2]};

    const FCConfig innerConfig = makeInnerConfig(memoryDescsFromMemory(memory));
    const auto createKernel = kai_common::kaiFactory().getKernelBuilder(innerConfig, weightDim.K);
    OPENVINO_ASSERT(createKernel, "Unsupported KleidiAI kernel configuration for GatherMatmul");

    parallelWork.innerArgs.resize(weightDim.gatherDims);
    parallelWork.lhs_scratch.resize(weightDim.gatherDims);
    parallelWork.kernels.reserve(weightDim.gatherDims);
    packedWeights.innerView.resize(weightDim.gatherDims);
    std::vector<size_t> rhsOffset(weightDim.gatherDims + 1, 0);
    for (size_t gather_axis_index = 0; gather_axis_index < weightDim.gatherDims; gather_axis_index++) {
        auto& args = parallelWork.innerArgs[gather_axis_index];
        args[ARG_WEI] = innerView(engine, weiMem, gather_axis_index);
        args[ARG_BIAS] = innerView(engine, findArg(memory, ARG_BIAS), gather_axis_index);
        args[ARG_WEI | ARG_ATTR_SCALES] = innerView(engine, findArg(memory, ARG_SRC_3), gather_axis_index);
        args[ARG_WEI | ARG_ATTR_ZERO_POINTS] = innerView(engine, findArg(memory, ARG_SRC_4), gather_axis_index);
        const auto& kernel = parallelWork.kernels.emplace_back(createKernel(weightDim.N,
                                                                            weightDim.K,
                                                                            args,
                                                                            packedWeights.innerView[gather_axis_index],
                                                                            parallelWork.lhs_scratch[gather_axis_index]));
        rhsOffset[gather_axis_index + 1] =
            rhsOffset[gather_axis_index] + rnd_up(kernel->getRHSPackedSize(), cacheLineSize);
    }

    packedWeights.buffer =
        std::make_shared<Memory>(engine,
                                 std::make_shared<CpuBlockedMemoryDesc>(ov::element::i8, Shape({rhsOffset.back()})));
    auto* rhsBase = packedWeights.buffer->getDataAs<uint8_t>();
    for (size_t gather_axis_index = 0; gather_axis_index < weightDim.gatherDims; gather_axis_index++) {
        const auto desc = std::make_shared<CpuBlockedMemoryDesc>(
            ov::element::i8,
            Shape({parallelWork.kernels[gather_axis_index]->getRHSPackedSize()}));
        packedWeights.innerView[gather_axis_index] =
            std::make_shared<Memory>(engine, desc, rhsBase + rhsOffset[gather_axis_index]);
    }
    context->getCpuParallel()->parallel_for(weightDim.gatherDims, [&](size_t gather_axis_index) {
        parallelWork.kernels[gather_axis_index]->packWeights(parallelWork.innerArgs[gather_axis_index],
                                                             weightDim.isTransposed);
    });

    auto& kernel = *parallelWork.kernels.front();
    // Either GEMM or GEMV kernel is selected
    scratchpad.blockRows = std::max(kernel.getMStep(1), kernel.getMStep(2));
    const size_t lhsSize = std::max(kernel.getLHSPackedSize(1), kernel.getLHSPackedSize(scratchpad.blockRows));
    if (lhsSize != 0) {
        scratchpad.lhsDesc = std::make_shared<CpuBlockedMemoryDesc>(ov::element::i8, Shape({lhsSize}));
    }
    scratchpad.srcDesc = std::make_shared<CpuBlockedMemoryDesc>(memory.at(ARG_SRC)->getPrecision(),
                                                                Shape({scratchpad.blockRows, weightDim.K}));
    scratchpad.dstDesc = std::make_shared<CpuBlockedMemoryDesc>(memory.at(ARG_DST)->getPrecision(),
                                                                Shape({scratchpad.blockRows, weightDim.N}));
    scratchpad.slotSize = rnd_up(lhsSize, cacheLineSize) +
                          rnd_up(scratchpad.srcDesc->getCurrentMemSize(), cacheLineSize) +
                          rnd_up(scratchpad.dstDesc->getCurrentMemSize(), cacheLineSize);
}

void GatherMatMulKleidiAIExecutor::createSlotViews() {
    const auto& engine = m_context->getEngine();
    auto* base = scratchpad.memory->getDataAs<uint8_t>();
    const size_t srcOffset = scratchpad.lhsDesc ? rnd_up(scratchpad.lhsDesc->getCurrentMemSize(), cacheLineSize) : 0;
    const size_t dstOffset = srcOffset + rnd_up(scratchpad.srcDesc->getCurrentMemSize(), cacheLineSize);
    for (size_t slot = 0; slot < scratchpad.src.size(); slot++) {
        auto* slotBase = base + slot * scratchpad.slotSize;
        if (scratchpad.lhsDesc) {
            scratchpad.lhs[slot] = std::make_shared<Memory>(engine, scratchpad.lhsDesc, slotBase);
        }
        scratchpad.src[slot] = std::make_shared<Memory>(engine, scratchpad.srcDesc, slotBase + srcOffset);
        scratchpad.dst[slot] = std::make_shared<Memory>(engine, scratchpad.dstDesc, slotBase + dstOffset);
    }
    scratchpad.base = base;
}

bool GatherMatMulKleidiAIExecutor::update(const MemoryArgs& memory) {
    // At most one slot per expert and per row: M * B rows go to at most M * B experts.
    const auto& indexShape = memory.at(ARG_SRC_1)->getStaticDims();
    const size_t numSlots = std::min(weightDim.gatherDims, indexShape[0] * indexShape[1]);
    scratchpad.memory = m_context->getScratchPad()->createScratchPadMem(
        std::make_shared<CpuBlockedMemoryDesc>(ov::element::u8, Shape({numSlots * scratchpad.slotSize})));
    scratchpad.lhs.resize(numSlots);
    scratchpad.src.resize(numSlots);
    scratchpad.dst.resize(numSlots);
    scratchpad.base = nullptr;  // the slot views are created by the next execute()
    return true;
}

void GatherMatMulKleidiAIExecutor::execute(const MemoryArgs& memory) {
    const auto& cpu_parallel = m_context->getCpuParallel();
    const auto& srcMem = memory.at(ARG_SRC);
    const auto& indexMem = memory.at(ARG_SRC_1);
    const auto& dstMem = memory.at(ARG_DST);

    const auto& indexShape = indexMem->getStaticDims();
    const size_t M = indexShape[0];
    const size_t indices_size = indexShape[1];

    auto src_offset = OffsetHelper::createOffsetHelper(srcMem);
    auto dst_offset = OffsetHelper::createOffsetHelper(dstMem);
    auto index_offset = OffsetHelper::createOffsetHelper(indexMem);

    // (m, i) of the rows of every expert; an expert gets at most one row per m.
    std::vector<std::pair<int32_t, int32_t>> gather_idx_map(weightDim.gatherDims * M);
    std::vector<size_t> elements_per_gather_indx(weightDim.gatherDims, 0);
    std::vector<size_t> valid_gather_indices;  // experts that got rows
    for (size_t m = 0; m < M; m++) {
        const auto* gather_ids = static_cast<const int32_t*>(index_offset(m));
        for (size_t i = 0; i < indices_size; i++) {
            const int32_t gather_axis_index = gather_ids[i];
            OPENVINO_ASSERT(gather_axis_index >= 0 && static_cast<size_t>(gather_axis_index) < weightDim.gatherDims &&
                                elements_per_gather_indx[gather_axis_index] < M,
                            "Invalid gather_id ",
                            gather_axis_index,
                            " for m ",
                            m);
            auto& index = elements_per_gather_indx[gather_axis_index];
            if (index == 0) {
                valid_gather_indices.push_back(gather_axis_index);
            }
            gather_idx_map[gather_axis_index * M + index] = {static_cast<int32_t>(m), static_cast<int32_t>(i)};
            index++;
        }
    }

    if (valid_gather_indices.empty()) {
        return;
    }
    if (scratchpad.memory->getData() != scratchpad.base) {
        createSlotViews();
    }

    const size_t src_row_size = weightDim.K * srcMem->getPrecision().size();
    const size_t dst_row_size = weightDim.N * dstMem->getPrecision().size();
    cpu_parallel->parallel_for(valid_gather_indices.size(), [&](size_t v) {
        const size_t gather_axis_index = valid_gather_indices[v];
        const size_t num_valid_rows = elements_per_gather_indx[gather_axis_index];
        const auto* gather_idx = gather_idx_map.data() + gather_axis_index * M;
        parallelWork.lhs_scratch[gather_axis_index] = scratchpad.lhs[v];
        auto& args = parallelWork.innerArgs[gather_axis_index];
        args[ARG_SRC] = scratchpad.src[v];
        args[ARG_DST] = scratchpad.dst[v];
        auto* input_ptr = args[ARG_SRC]->getDataAs<uint8_t>();
        const auto* output_ptr = args[ARG_DST]->getDataAs<const uint8_t>();

        // Blocks of up to blockRows rows; a single row runs the GEMV micro-kernel.
        for (size_t first = 0; first < num_valid_rows; first += scratchpad.blockRows) {
            const size_t num_rows = std::min(scratchpad.blockRows, num_valid_rows - first);
            for (size_t r = 0; r < num_rows; r++) {
                const auto [row_id, batch_index] = gather_idx[first + r];
                std::memcpy(input_ptr + r * src_row_size, src_offset(batch_index, row_id), src_row_size);
            }
            parallelWork.kernels[gather_axis_index]->execute(cpu_parallel, num_rows);
            for (size_t r = 0; r < num_rows; r++) {
                const auto [row_id, batch_index] = gather_idx[first + r];
                std::memcpy(dst_offset(batch_index, row_id), output_ptr + r * dst_row_size, dst_row_size);
            }
        }
    });
}

}  // namespace ov::intel_cpu
