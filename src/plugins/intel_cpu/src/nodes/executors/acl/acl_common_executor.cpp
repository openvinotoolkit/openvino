// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "acl_common_executor.hpp"

#include <arm_compute/core/CoreTypes.h>
#include <arm_compute/core/TensorInfo.h>
#include <arm_compute/core/TensorShape.h>
#include <arm_compute/runtime/Tensor.h>

#include <array>
#include <memory>
#include <unordered_map>

#include "acl_utils.hpp"
#include "cpu_memory.h"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/except.hpp"
#include "utils/debug_capabilities.h"

namespace ov::intel_cpu {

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
        aclMemory = std::make_shared<arm_compute::Tensor>();
        aclMemory->allocator()->init(*aclMemoryInfo);
    }
    return aclMemory;
}

ACLCommonExecutor::ACLCommonExecutor(bool isDynamic) : m_isDynamic(isDynamic) {}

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
    m_tensorMemory.clear();
    iFunction.reset();
    for (int i = 0; i < ACLArgs::COUNT_OF_ARGS; i++) {
        aclMemoryTensors[i] = initTensor(aclMemoryInfos[i]);
        aclTensorAttrs.memoryUsageIndicator[i] = static_cast<bool>(aclMemoryTensors[i]);
    }

    configureThreadSafe([&] {
        iFunction = configureFunction(aclMemoryTensors);
    });
    if (iFunction) {
        for (const auto& [arg, cpuMemory] : memory) {
            const auto index = argConvert.at(arg);
            if (aclTensorAttrs.memoryUsageIndicator[index]) {
                m_tensorMemory.push_back({arg, aclMemoryTensors[index].get(), cpuMemory});
            }
        }
        // Shape inference can resize shared buffers while dynamic parameters are updated.
        if (!m_isDynamic) {
            update(MemoryUpdate{});
        }
    }
    return true;
}

void ACLCommonExecutor::update([[maybe_unused]] MemoryUpdate mode) {
    OPENVINO_ASSERT(iFunction, "ACLCommonExecutor: function is not configured");
    for (const auto& [arg, tensor, cpuMemory] : m_tensorMemory) {
        if (auto* data = cpuMemory->getData(); data != tensor->buffer()) {
            const auto status = tensor->allocator()->import_memory(data);
            OPENVINO_ASSERT(status,
                            "ACLCommonExecutor: Failed to import argument ",
                            arg,
                            ": ",
                            status.error_description());
        }
    }
}

void ACLCommonExecutor::execute([[maybe_unused]] const MemoryArgs& memory) {
    iFunction->run();
}

ACLCommonExecutor::~ACLCommonExecutor() {
    for (int i = 0; i < ACLArgs::COUNT_OF_ARGS; i++) {
        if (aclTensorAttrs.memoryUsageIndicator[i]) {
            aclMemoryTensors[i]->allocator()->free();
        }
    }
}

}  // namespace ov::intel_cpu
