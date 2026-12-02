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
    struct WeightDims {
        size_t gatherDims = 0;
        size_t N = 0;
        size_t K = 0;
        bool isTransposed = false;  // kleidiai kernel flag for KxN weights
    };

    struct PackedWeights {
        MemoryPtr buffer;
        std::vector<MemoryPtr> innerView;
    };

    struct ParallelWorkItem {
        std::vector<MemoryArgs> innerArgs;
        std::vector<MemoryPtr> lhs_scratch;
        std::vector<std::unique_ptr<kai_common::uKernelBase>> kernels;

        void resize(size_t gatherDims) {
            innerArgs.resize(gatherDims);
            lhs_scratch.resize(gatherDims);
            kernels.reserve(gatherDims);
        }
    };

    struct Scratchpad {
        MemoryPtr memory;
        MemoryDescPtr lhsDesc;
        MemoryDescPtr srcDesc;
        MemoryDescPtr dstDesc;
        size_t blockRows = 0;
        size_t slotSize = 0;
        std::vector<MemoryPtr> lhs;
        std::vector<MemoryPtr> src;
        std::vector<MemoryPtr> dst;
    };

    void createSlotViews();

    ExecutorContext::CPtr m_context;
    WeightDims weightDim;
    PackedWeights packedWeights;
    ParallelWorkItem workItem;
    Scratchpad scratchpad;
};

}  // namespace ov::intel_cpu
