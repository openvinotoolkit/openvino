// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "acl_utils.hpp"
#include "arm_compute/runtime/NEON/NEFunctions.h"
#include "nodes/executors/deconv.hpp"
#include "src/cpu/CpuTypes.h"
#include "utils/debug_capabilities.h"

namespace ov::intel_cpu {

struct ACLDeconvTensorInfo {
    arm_compute::TensorInfo srcTensorInfo;
    arm_compute::TensorInfo weiTensorInfo;
    arm_compute::TensorInfo biasTensorInfo;
    arm_compute::TensorInfo dstTensorInfo;
    arm_compute::PadStrideInfo deconv_info;
    // if set, ACL writes into a scratch tensor of aclDstDims, which starts at (offsetH, offsetW) of the real output
    bool useScratch;
    VectorDims aclDstDims;
    ptrdiff_t offsetH;
    ptrdiff_t offsetW;
};

ACLDeconvTensorInfo getACLDeconvTensorInfo(const DeconvAttrs& deconvAttrs,
                                           const std::vector<MemoryDescPtr>& srcDescs,
                                           const std::vector<MemoryDescPtr>& dstDescs);

class AclDeconvExecutor : public DeconvExecutor {
public:
    explicit AclDeconvExecutor(ExecutorContext::CPtr context);
    bool init(const DeconvAttrs& deconvAttrs,
              const std::vector<MemoryDescPtr>& srcDescs,
              const std::vector<MemoryDescPtr>& dstDescs,
              const dnnl::primitive_attr& attr) override;
    void exec(const std::vector<MemoryCPtr>& src,
              const std::vector<MemoryPtr>& dst,
              const void* post_ops_data_) override;

    [[nodiscard]] impl_desc_type getImplType() const override {
        return implType;
    }

private:
    void copyFromScratch(const std::vector<MemoryCPtr>& src, const MemoryPtr& dst) const;

    DeconvAttrs deconvAttrs;
    impl_desc_type implType = impl_desc_type::gemm_acl;

    std::vector<uint8_t> scratch;
    VectorDims scratchDims;
    ptrdiff_t offsetH = 0;
    ptrdiff_t offsetW = 0;

    arm_compute::Tensor srcTensor;
    arm_compute::Tensor weiTensor;
    arm_compute::Tensor biasTensor;
    arm_compute::Tensor dstTensor;
    std::unique_ptr<arm_compute::NEDeconvolutionLayer> deconv = nullptr;
};

class AclDeconvExecutorBuilder : public DeconvExecutorBuilder {
public:
    static bool customIsSupported(const DeconvAttrs& deconvAttrs,
                                  const std::vector<MemoryDescPtr>& srcDescs,
                                  const std::vector<MemoryDescPtr>& dstDescs);

    [[nodiscard]] bool isSupported(const DeconvAttrs& deconvAttrs,
                                   const std::vector<MemoryDescPtr>& srcDescs,
                                   const std::vector<MemoryDescPtr>& dstDescs) const override {
        return customIsSupported(deconvAttrs, srcDescs, dstDescs);
    }

    [[nodiscard]] DeconvExecutorPtr makeExecutor(const ExecutorContext::CPtr context) const override {
        return std::make_shared<AclDeconvExecutor>(context);
    }
};

}  // namespace ov::intel_cpu
