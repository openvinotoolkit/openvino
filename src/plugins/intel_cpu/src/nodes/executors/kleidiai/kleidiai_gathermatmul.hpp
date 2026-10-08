// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "cpu_memory.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/gathermatmul_config.hpp"
#include "nodes/executors/kleidiai/kleidiai_common.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"

namespace ov::intel_cpu {

// Fused GatherMatmul (MoE expert GEMM) on the KleidiAI micro-kernels of kleidiai_common.
//
//   src [Bs, M, K] (Bs == 1 or B), wei [E, N, K], idx [M, B]  ->  dst [B, M, N]
//   dst[b, m, :] = src[b, m, :] x wei[idx[m, b]]^T (+ bias[idx[m, b]])
//
// Every gather axis index (expert) has its own kernel, which packs the expert/inner weights once in the constructor.
class GatherMatMulKleidiAIExecutor : public Executor {
public:
    static bool supports(const GatherMatmulConfig& config);

    GatherMatMulKleidiAIExecutor(const GatherMatmulAttrs& attrs,
                                 const MemoryArgs& memory,
                                 const ExecutorContext::CPtr& context);

    bool update(const MemoryArgs& memory) override;
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::kleidiai;
    }

private:
    struct ExpertDims {
        size_t gatherDims = 0;
        size_t N = 0;
        size_t K = 0;
        bool isTransposed = false;  // kleidiai kernel flag for KxN weights
    };

    struct PackedWeights {
        MemoryPtr buffer;
        std::vector<MemoryPtr> innerView;
    };
    
    /*
    innerArgs : holds views (modified by update()) for SRC(after gathering) and DST(to be scattered) in Scratchpad.
    lhs_scratch : holds views for lhspacking in scratchpad
    kernels : the corresponding kai kernel used for matrix multiplication
    */
    struct ParallelWork {
        std::vector<MemoryArgs> innerArgs;
        std::vector<MemoryPtr> lhs_scratch;
        std::vector<std::unique_ptr<kai_common::uKernelBase>> kernels;
    };

    // Scratchpad with one slot per expert that gets rows: [packed LHS | src rows | dst rows] for a block of up to
    // blockRows rows. The scratchpad is shared between nodes and moves when another node grows it, so the slot views
    // are tied to the address they were created for.
    struct Scratchpad {
        MemoryPtr memory;
        MemoryDescPtr lhsDesc;  // nullptr when the kernel packs no LHS
        MemoryDescPtr srcDesc;
        MemoryDescPtr dstDesc;
        size_t blockRows = 0;  // m_step of the multi-row micro-kernel
        size_t slotSize = 0;
        std::vector<MemoryPtr> lhs;  // views of every slot
        std::vector<MemoryPtr> src;
        std::vector<MemoryPtr> dst;
        const void* base = nullptr;
    };

    void createSlotViews();

    ExecutorContext::CPtr m_context;
    ExpertDims weightDim;
    PackedWeights packedWeights;
    ParallelWork parallelWork;
    Scratchpad scratchpad;
};

}  // namespace ov::intel_cpu
