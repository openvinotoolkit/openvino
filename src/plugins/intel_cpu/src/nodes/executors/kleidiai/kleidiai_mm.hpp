// Copyright (C) 2018-2026 Intel Corporation
// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <arm_compute/core/Types.h>
#include <arm_compute/runtime/NEON/functions/NEActivationLayer.h>
#include <arm_compute/runtime/Tensor.h>

#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <optional>

#include "arm_neon.h"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "kleidiai_common.hpp"
#include "nodes/executors/acl/acl_fullyconnected_utils.hpp"
#include "nodes/executors/fullyconnected_config.hpp"

namespace ov::intel_cpu {
class MatMulKleidiAIExecutor : public Executor {
public:
    MatMulKleidiAIExecutor(const FCAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context);

    void execute(const MemoryArgs& memory) override;

    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::kleidiai;
    }

    bool update(const MemoryArgs& memory) override;

    static bool supports(const FCConfig& config);

    // Activations that can be fused into the executor as a post-op
    static bool isSupportedActivation(Algorithm algorithm);

    void moveMemToNumaNode(int numaNodeID) override;

private:
    static bool isGroupQuantizationEnabled(const MemoryArgs& memory);
    DnnlScratchPadPtr scratchPad;
    MemoryArgs kaiMemory;
    MemoryPtr rhsPackedMem;
    MemoryPtr lhsPackedMem;
    size_t M = 0UL, N = 0UL, K = 0UL;
    ExecutorContext::CPtr executorContext;
    std::unique_ptr<kai_common::uKernelBase> _kernel;
    // Fused activation, applied in place on the output after the matmul
    std::optional<arm_compute::ActivationLayerInfo> activationInfo;
    arm_compute::Tensor dstTensor;
    std::unique_ptr<arm_compute::NEActivationLayer> activation;
};

using MatMulKleidiAIExecutorPtr = std::shared_ptr<MatMulKleidiAIExecutor>;

}  // namespace ov::intel_cpu
