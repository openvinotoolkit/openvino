// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <arm_compute/function_info/ActivationLayerInfo.h>
#include <arm_compute/runtime/NEON/functions/NEActivationLayer.h>

#include <memory>
#include <vector>

#include "acl_common_executor.hpp"
#include "acl_fullyconnected_utils.hpp"
#include "nodes/executors/fullyconnected_config.hpp"

namespace ov::intel_cpu {

class ACLLowpFullyConnectedExecutor : public ACLCommonExecutor {
public:
    ACLLowpFullyConnectedExecutor(const FCAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context);

    static bool supports(const FCConfig& config);

    void updateTensorsShapes(ACLShapes& aclMemoryShapes) override;

    arm_compute::Status validateTensorsInfo(const ACLInfos& aclMemoryInfos) override;

    void execute(const MemoryArgs& memory) override;

    ACLFunction configureFunction(const ACLTensors& aclMemoryTensors) override;

    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::gemm_acl;
    }

private:
    arm_compute::GEMMInfo gemmInfo;
    arm_compute::WeightFormat expectedWeightFormat = arm_compute::WeightFormat::UNSPECIFIED;
    arm_compute::TensorInfo weiTensorInfo;

    MemoryCPtr packedWeights;
    ACLFCAttrs aclfcAttrs;
    std::vector<float> dequantizationScales;

    std::vector<float> fqInputScale;
    std::vector<float> fqInputShift;
    bool hasQuantizedDst = false;
    bool scaleDstPerChannel = false;
    arm_compute::ActivationLayerInfo postScaleActivationInfo;
    std::unique_ptr<arm_compute::NEActivationLayer> postScaleActivation;
};

using ACLLowpFullyConnectedExecutorPtr = std::shared_ptr<ACLLowpFullyConnectedExecutor>;

}  // namespace ov::intel_cpu
