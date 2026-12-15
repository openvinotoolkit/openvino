// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

#include "arm_compute/runtime/NEON/NEFunctions.h"
#include "cpu_memory.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"

namespace ov::intel_cpu {

enum ACLArgs : uint8_t {
    ACL_SRC_0,
    ACL_SRC_0_ZERO_POINTS,
    ACL_SRC_1,
    ACL_SRC_2,
    ACL_BIAS,
    ACL_WEI,
    ACL_DST,
    ACL_DST_ZERO_POINTS,
    ACL_DST_DEQ_SCALE,
    COUNT_OF_ARGS
};

using ACLFunction = std::unique_ptr<arm_compute::IFunction>;
using ACLShapes = std::array<arm_compute::TensorShape, ACLArgs::COUNT_OF_ARGS>;
using ACLInfos = std::array<std::shared_ptr<arm_compute::TensorInfo>, ACLArgs::COUNT_OF_ARGS>;
using ACLTensors = std::array<std::shared_ptr<arm_compute::Tensor>, ACLArgs::COUNT_OF_ARGS>;

struct ACLTensorAttrs {
    bool hasLayoutTypeNHWC = false;
    size_t maxDimsShape = arm_compute::MAX_DIMS;
    std::array<bool, ACLArgs::COUNT_OF_ARGS> memoryUsageIndicator{};
};

class ACLCommonExecutor : public Executor {
public:
    explicit ACLCommonExecutor(bool isDynamic = false);
    virtual void updateTensorsShapes(ACLShapes& aclMemoryShapes) = 0;
    virtual arm_compute::Status validateTensorsInfo(const ACLInfos& aclMemoryInfos) = 0;
    // Return nullptr when update only prepares tensor metadata.
    virtual ACLFunction configureFunction(const ACLTensors& aclMemoryTensors) = 0;
    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::acl;
    }
    void execute(const MemoryArgs& memory) override;
    bool update(const MemoryArgs& memory) override;
    void update(MemoryUpdate mode) override;
    arm_compute::TensorInfo& getTensorInfo(ACLArgs index) {
        return *aclMemoryInfos[index].get();
    }
    ~ACLCommonExecutor() override;

protected:
    ACLTensorAttrs aclTensorAttrs;
    virtual std::shared_ptr<arm_compute::TensorInfo> initTensorInfo(const arm_compute::TensorShape& tensorShape,
                                                                    const arm_compute::DataType& dataType,
                                                                    const arm_compute::DataLayout& dataLayout);

private:
    struct TensorMemory {
        int arg;
        arm_compute::Tensor* tensor;
        MemoryPtr memory;
    };

    const bool m_isDynamic;
    ACLTensors aclMemoryTensors;
    ACLInfos aclMemoryInfos;
    std::vector<TensorMemory> m_tensorMemory;
    ACLFunction iFunction = nullptr;
};

using ACLCommonExecutorPtr = std::shared_ptr<ACLCommonExecutor>;

}  // namespace ov::intel_cpu
