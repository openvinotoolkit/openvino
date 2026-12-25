// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "arm_compute/core/TensorInfo.h"
#include "arm_compute/core/Types.h"
#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_config.hpp"
#include "nodes/executors/pooling.hpp"

namespace arm_compute {
class IFunction;
class Tensor;
}  // namespace arm_compute

namespace ov::intel_cpu {

class AclPoolingExecutor final : public Executor {
public:
    explicit AclPoolingExecutor(std::shared_ptr<const PoolingRuntimeParams> runtime);
    ~AclPoolingExecutor() override;

    bool update(const MemoryArgs& memory) override;
    void execute(const MemoryArgs& memory) override;

    // This executor has no graph scratchpad or NUMA-owned memory to migrate.
    void moveMemToNumaNode(int /*numaID*/) override {}

    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::acl;
    }

    static bool supports(const executor::Config<PoolingExecutorAttrs>& config);

    static bool isSupported(const PoolingAttrs& poolingAttrs,
                            const std::vector<MemoryDescPtr>& srcDescs,
                            const std::vector<MemoryDescPtr>& dstDescs);

    static bool isSupported(const arm_compute::TensorInfo& srcTensorInfo,
                            const arm_compute::TensorInfo& dstTensorInfo,
                            const PoolingAttrs& poolingAttrs,
                            size_t srcDimsSize,
                            size_t dstDescsSize,
                            arm_compute::DataLayout dataLayout,
                            const VectorDims* indDims,
                            arm_compute::PoolingLayerInfo* pool_info,
                            arm_compute::Pooling3dLayerInfo* pool3d_info,
                            bool ignoreOutShapeErrors = false);

private:
    const std::shared_ptr<const PoolingRuntimeParams> m_runtime;
    // ACL retains tensor addresses. Destroy the function before the tensors it references.
    std::unique_ptr<arm_compute::Tensor> m_srcTensor;
    std::unique_ptr<arm_compute::Tensor> m_dstTensor;
    std::unique_ptr<arm_compute::Tensor> m_indTensor;
    std::unique_ptr<arm_compute::IFunction> m_ifunc;
};

}  // namespace ov::intel_cpu
