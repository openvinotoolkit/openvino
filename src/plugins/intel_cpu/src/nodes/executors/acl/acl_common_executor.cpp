// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "acl_common_executor.hpp"

#include <arm_compute/core/CoreTypes.h>
#include <arm_compute/core/TensorInfo.h>
#include <arm_compute/core/TensorShape.h>
#include <arm_compute/runtime/Tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>

#include "acl_utils.hpp"
#include "cpu_memory.h"
#include "memory_desc/cpu_memory_desc.h"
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

static void initACLTensorParams(const MemoryDescCPtr& desc,
                                const ACLTensorAttrs& attrs,
                                arm_compute::TensorShape& tensorShape,
                                arm_compute::DataType& dataType,
                                arm_compute::DataLayout& dataLayout) {
    dataType = precisionToAclDataType(desc->getPrecision());
    dataLayout = getAclDataLayoutByMemoryDesc(desc);
    if (dataType != arm_compute::DataType::UNKNOWN) {
        auto collapsed_dims = collapse_dims_to_max_rank(desc->getShape().getStaticDims(), attrs.maxDimsShape);
        tensorShape = shapeCast(collapsed_dims);
        if (attrs.hasLayoutTypeNHWC) {
            changeLayoutToNH_C({&tensorShape});
        }
    }
}

static std::shared_ptr<arm_compute::TensorInfo> initTensorInfo(const arm_compute::TensorShape& tensorShape,
                                                               arm_compute::DataType dataType,
                                                               arm_compute::DataLayout dataLayout) {
    const auto quantizedDataType = convertToQuantizedType(dataType);
    std::shared_ptr<arm_compute::TensorInfo> aclMemoryInfo = nullptr;
    if (quantizedDataType != arm_compute::DataType::UNKNOWN) {
        aclMemoryInfo = std::make_shared<arm_compute::TensorInfo>(tensorShape, 1, quantizedDataType, dataLayout);
    }
    return aclMemoryInfo;
}

ACLInfos make_acl_tensor_infos(const ACLDescs& descs,
                               const ACLTensorAttrs& attrs,
                               const std::function<void(ACLShapes&)>& updateShapes) {
    ACLShapes shapes;
    ACLTypes dataTypes{};
    ACLLayouts dataLayouts{};
    for (size_t i = 0; i < descs.size(); ++i) {
        if (descs[i]) {
            initACLTensorParams(descs[i], attrs, shapes[i], dataTypes[i], dataLayouts[i]);
        }
    }

    updateShapes(shapes);

    ACLInfos infos;
    for (size_t i = 0; i < infos.size(); ++i) {
        infos[i] = initTensorInfo(shapes[i], dataTypes[i], dataLayouts[i]);
    }
    return infos;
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
    ACLDescs descs;
    for (const auto& [arg, cpuMemory] : memory) {
        if (cpuMemory->getSize() != 0) {
            descs[argConvert.at(arg)] = cpuMemory->getDescPtr();
        }
    }
    const auto infos = make_acl_tensor_infos(descs, aclTensorAttrs, [this](ACLShapes& shapes) {
        updateTensorsShapes(shapes);
    });

    const auto tensorsInfoValidateStatus = validateTensorsInfo(infos);
    if (!tensorsInfoValidateStatus) {
        DEBUG_LOG("ACL operator validation failed: ", tensorsInfoValidateStatus.error_description());
        return false;
    }

    ACLTensors tensors;
    for (size_t i = 0; i < tensors.size(); ++i) {
        tensors[i] = initTensor(infos[i]);
        aclTensorAttrs.memoryUsageIndicator[i] = static_cast<bool>(tensors[i]);
    }

    // Release the previous workspace before configuring a replacement.
    iFunction.reset();
    ACLFunction function;
    configureThreadSafe([&] {
        function = configureFunction(tensors);
    });
    OPENVINO_ASSERT(function, "ACL operator configuration did not create an executable function");

    // Keep the memory block so the tensor follows buffer replacement and reallocation.
    for (const auto& [arg, cpuMemory] : memory) {
        const auto index = argConvert.at(arg);
        if (aclTensorAttrs.memoryUsageIndicator[index]) {
            auto& tensor = static_cast<MemoryBlockTensor&>(*tensors[index]);
            tensor.set_memory_block(cpuMemory->getMemoryBlock());
        }
    }

    // Replace the previous configuration after all tensors are ready.
    iFunction = std::move(function);
    aclMemoryTensors = std::move(tensors);
    return true;
}

void ACLCommonExecutor::execute([[maybe_unused]] const MemoryArgs& memory) {
    iFunction->run();
}

}  // namespace ov::intel_cpu
