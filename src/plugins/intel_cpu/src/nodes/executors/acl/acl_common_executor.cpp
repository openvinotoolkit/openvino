// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "acl_common_executor.hpp"

#include <arm_compute/core/CoreTypes.h>
#include <arm_compute/core/TensorInfo.h>
#include <arm_compute/core/TensorShape.h>
#include <arm_compute/runtime/Tensor.h>

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>

#include "acl_utils.hpp"
#include "cpu_memory.h"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/except.hpp"
#include "utils/debug_capabilities.h"

namespace ov::intel_cpu {

namespace {

class MemoryBlockTensor final : public arm_compute::Tensor {
public:
    void set_memory_block(MemoryBlockPtr memoryBlock) {
        OPENVINO_ASSERT(memoryBlock, "ACL tensor requires a memory block");
        m_memoryBlock = std::move(memoryBlock);
        info()->set_is_resizable(false);
    }

    uint8_t* buffer() const override {
        if (m_memoryBlock) {
            return static_cast<uint8_t*>(m_memoryBlock->getRawPtr());
        }
        return arm_compute::Tensor::buffer();
    }

private:
    MemoryBlockPtr m_memoryBlock;
};

}  // namespace

static const std::unordered_map<int, ACLArgs> argConvert = {{ARG_SRC_0, ACL_SRC_0},
                                                            {ARG_SRC_1, ACL_SRC_1},
                                                            {ARG_SRC_2, ACL_SRC_2},
                                                            {ARG_BIAS, ACL_BIAS},
                                                            {ARG_WEI, ACL_WEI},
                                                            {ARG_DST, ACL_DST},
                                                            {ARG_DST_DEQ_SCALE, ACL_DST_DEQ_SCALE},
                                                            {ARG_ATTR_ZERO_POINTS | ARG_SRC_0, ACL_SRC_0_ZERO_POINTS},
                                                            {ARG_ATTR_ZERO_POINTS | ARG_DST, ACL_DST_ZERO_POINTS}};

using ACLTypes = std::array<arm_compute::DataType, ACLArgs::COUNT_OF_ARGS>;
using ACLLayouts = std::array<arm_compute::DataLayout, ACLArgs::COUNT_OF_ARGS>;

static void initACLTensorParams(const MemoryPtr& memoryPtr,
                                const ACLTensorAttrs& attrs,
                                arm_compute::TensorShape& tensorShape,
                                arm_compute::DataType& dataType,
                                arm_compute::DataLayout& dataLayout) {
    dataType = precisionToAclDataType(memoryPtr->getPrecision());
    dataLayout = getAclDataLayoutByMemoryDesc(memoryPtr->getDescPtr());
    if (dataType != arm_compute::DataType::UNKNOWN) {
        auto collapsed_dims = collapse_dims_to_max_rank(memoryPtr->getStaticDims(), attrs.maxDimsShape);
        tensorShape = shapeCast(collapsed_dims);
        if (attrs.hasLayoutTypeNHWC) {
            changeLayoutToNH_C({&tensorShape});
        }
    }
}

std::shared_ptr<arm_compute::TensorInfo> ACLCommonExecutor::initTensorInfo(const arm_compute::TensorShape& tensorShape,
                                                                           const arm_compute::DataType& dataType,
                                                                           const arm_compute::DataLayout& dataLayout) {
    const auto quantizedDataType = convertToQuantizedType(dataType);
    std::shared_ptr<arm_compute::TensorInfo> aclMemoryInfo = nullptr;
    if (quantizedDataType != arm_compute::DataType::UNKNOWN) {
        aclMemoryInfo = std::make_shared<arm_compute::TensorInfo>(tensorShape, 1, quantizedDataType, dataLayout);
    }
    return aclMemoryInfo;
}

static std::shared_ptr<arm_compute::Tensor> initTensor(const std::shared_ptr<arm_compute::TensorInfo>& aclMemoryInfo) {
    std::shared_ptr<arm_compute::Tensor> aclMemory = nullptr;
    if (aclMemoryInfo) {
        aclMemory = std::make_shared<MemoryBlockTensor>();
        aclMemory->allocator()->init(*aclMemoryInfo);
    }
    return aclMemory;
}

bool ACLCommonExecutor::update(const MemoryArgs& memory) {
    // Initialize ACL tensors params
    ACLShapes aclMemoryShapes;
    ACLTypes aclDataType{};
    ACLLayouts aclDataLayout{};
    for (const auto& [arg, cpuMemory] : memory) {
        if (cpuMemory->getSize() == 0) {
            continue;
        }
        const ACLArgs index = argConvert.at(arg);
        initACLTensorParams(cpuMemory,
                            aclTensorAttrs,
                            aclMemoryShapes[index],
                            aclDataType[index],
                            aclDataLayout[index]);
    }

    // Update ACL tensors shapes
    updateTensorsShapes(aclMemoryShapes);

    // Initialize arm_compute::TensorInfo objects
    for (int i = 0; i < ACLArgs::COUNT_OF_ARGS; i++) {
        aclMemoryInfos[i] = initTensorInfo(aclMemoryShapes[i], aclDataType[i], aclDataLayout[i]);
    }

    // Validate arm_compute::TensorInfo objects for specific ACL function
    auto tensorsInfoValidateStatus = validateTensorsInfo(aclMemoryInfos);
    if (!tensorsInfoValidateStatus) {
        DEBUG_LOG("ACL operator validation failed: ", tensorsInfoValidateStatus.error_description());
        return false;
    }

    // Destroy the previous function before replacing the tensors it uses.
    iFunction.reset();
    for (int i = 0; i < ACLArgs::COUNT_OF_ARGS; i++) {
        aclMemoryTensors[i] = initTensor(aclMemoryInfos[i]);
        aclTensorAttrs.memoryUsageIndicator[i] = static_cast<bool>(aclMemoryTensors[i]);
    }

    configureThreadSafe([&] {
        iFunction = configureFunction(aclMemoryTensors);
    });
    // Keep the memory block so the tensor follows buffer replacement and reallocation.
    for (const auto& [arg, cpuMemory] : memory) {
        const auto index = argConvert.at(arg);
        if (aclTensorAttrs.memoryUsageIndicator[index]) {
            auto& tensor = static_cast<MemoryBlockTensor&>(*aclMemoryTensors[index]);
            tensor.set_memory_block(cpuMemory->getMemoryBlock());
        }
    }
    return true;
}

void ACLCommonExecutor::execute([[maybe_unused]] const MemoryArgs& memory) {
    iFunction->run();
}

}  // namespace ov::intel_cpu
