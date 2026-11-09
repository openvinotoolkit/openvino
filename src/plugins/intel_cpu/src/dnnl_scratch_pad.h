// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_control.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

class DnnlScratchPad {
    MemoryBlockPtr blockPtr;
    MemoryBlockWithReuse* baseBlockPtr = nullptr;
    dnnl::engine eng;
    std::shared_ptr<IAuxiliaryMemoryControl> memoryControl;
    int numaNode;
    std::vector<std::shared_ptr<DnnlScratchPad>> children;

public:
    explicit DnnlScratchPad(dnnl::engine eng,
                            const std::shared_ptr<IAuxiliaryMemoryControl>& memoryControl,
                            int numa_node = -1)
        : eng(std::move(eng)),
          memoryControl(memoryControl),
          numaNode(numa_node) {
        OPENVINO_ASSERT(memoryControl, "Scratchpad requires an auxiliary memory control interface");
        auto baseMemoryBlock = std::make_unique<MemoryBlockWithReuse>(numa_node);
        baseBlockPtr = baseMemoryBlock.get();
        blockPtr = std::make_shared<DnnlMemoryBlock>(std::move(baseMemoryBlock));
        memoryControl->registerMemoryBlock(blockPtr);
    }

    MemoryPtr createScratchPadMem(const MemoryDescPtr& md) {
        return std::make_shared<Memory>(eng, md, blockPtr);
    }

    std::shared_ptr<DnnlScratchPad> child(size_t idx) {
        if (idx >= children.size()) {
            children.resize(idx + 1);
        }
        if (!children[idx]) {
            children[idx] = std::make_shared<DnnlScratchPad>(eng, memoryControl, numaNode);
        }
        return children[idx];
    }

    [[nodiscard]] size_t size() const {
        size_t total = baseBlockPtr ? baseBlockPtr->size() : 0;
        for (const auto& childPad : children) {
            total += childPad ? childPad->size() : 0;
        }
        return total;
    }
};

using DnnlScratchPadPtr = std::shared_ptr<DnnlScratchPad>;

}  // namespace ov::intel_cpu
