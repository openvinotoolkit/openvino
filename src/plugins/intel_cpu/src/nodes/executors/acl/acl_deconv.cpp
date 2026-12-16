// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "acl_deconv.hpp"

#include <arm_compute/core/CoreTypes.h>
#include <arm_compute/core/Error.h>
#include <arm_compute/core/TensorInfo.h>
#include <arm_compute/core/TensorShape.h>
#include <arm_compute/core/Utils.h>
#include <arm_compute/runtime/NEON/functions/NEDeconvolutionLayer.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <string>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/acl/acl_utils.hpp"
#include "nodes/executors/debug_messages.hpp"
#include "nodes/executors/deconv.hpp"
#include "nodes/executors/executor.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

using namespace arm_compute;

ACLDeconvTensorInfo getACLDeconvTensorInfo(const DeconvAttrs& deconvAttrs,
                                           const std::vector<MemoryDescPtr>& srcDescs,
                                           const std::vector<MemoryDescPtr>& dstDescs) {
    auto pad_l = deconvAttrs.paddingL.size() > 1 ? deconvAttrs.paddingL.at(1) : deconvAttrs.paddingL.at(0);
    auto pad_r = deconvAttrs.paddingR.size() > 1 ? deconvAttrs.paddingR.at(1) : deconvAttrs.paddingR.at(0);
    auto pad_t = deconvAttrs.paddingL.at(0);
    auto pad_b = deconvAttrs.paddingR.at(0);

    unsigned int stride_x = (deconvAttrs.stride.size() > 1) ? deconvAttrs.stride.at(1) : deconvAttrs.stride.at(0);
    unsigned int stride_y = deconvAttrs.stride.at(0);

    auto srcDims = srcDescs[0]->getShape().getDims();
    auto weiDims = srcDescs[1]->getShape().getDims();
    auto dstDims = dstDescs[0]->getShape().getDims();

    // ACL only takes pads in [0, kernel - 1]. A custom output shape can give pads outside of this range, so ACL gets
    // the clamped pads and writes into a scratch tensor, which exec() then crops or extends into the real output.
    auto clampPad = [](ptrdiff_t pad, size_t kernel) {
        return std::clamp(pad, ptrdiff_t{0}, static_cast<ptrdiff_t>(kernel) - 1);
    };
    const auto acl_pad_l = clampPad(pad_l, weiDims[3]);
    const auto acl_pad_r = clampPad(pad_r, weiDims[3]);
    const auto acl_pad_t = clampPad(pad_t, weiDims[2]);
    const auto acl_pad_b = clampPad(pad_b, weiDims[2]);
    auto deconv_info = PadStrideInfo(stride_x,
                                     stride_y,
                                     static_cast<unsigned int>(acl_pad_l),
                                     static_cast<unsigned int>(acl_pad_r),
                                     static_cast<unsigned int>(acl_pad_t),
                                     static_cast<unsigned int>(acl_pad_b),
                                     DimensionRoundingType::FLOOR);

    const bool useScratch = acl_pad_l != pad_l || acl_pad_r != pad_r || acl_pad_t != pad_t || acl_pad_b != pad_b;
    auto aclDstDims = dstDims;
    aclDstDims[2] = static_cast<ptrdiff_t>(dstDims[2]) + pad_t + pad_b - acl_pad_t - acl_pad_b;
    aclDstDims[3] = static_cast<ptrdiff_t>(dstDims[3]) + pad_l + pad_r - acl_pad_l - acl_pad_r;

    std::swap(weiDims[0], weiDims[1]);
    arm_compute::TensorShape srcVecDims = shapeCast(srcDims);
    arm_compute::TensorShape weiVecDims = shapeCast(weiDims);
    arm_compute::TensorShape dstVecDims = shapeCast(aclDstDims);
    arm_compute::TensorShape biasVecDims;
    if (deconvAttrs.withBiasesParam) {
        // bias is the last input, it comes after 'output_shape' if there is one
        biasVecDims = shapeCast(srcDescs.back()->getShape().getDims());
    }
    if (srcDescs[0]->hasLayoutType(LayoutType::nspc)) {
        if (deconvAttrs.withBiasesParam) {
            changeLayoutToNH_C({&srcVecDims, &weiVecDims, &dstVecDims, &biasVecDims});
        } else {
            changeLayoutToNH_C({&srcVecDims, &weiVecDims, &dstVecDims});
        }
    }

    auto srcLayout = getAclDataLayoutByMemoryDesc(srcDescs[0]);
    auto weiLayout = getAclDataLayoutByMemoryDesc(srcDescs[1]);
    auto dstLayout = getAclDataLayoutByMemoryDesc(dstDescs[0]);

    if (srcLayout == arm_compute::DataLayout::NHWC && weiLayout == arm_compute::DataLayout::NCHW) {
        weiLayout = arm_compute::DataLayout::NHWC;
    }

    TensorInfo srcTensorInfo =
        TensorInfo(srcVecDims, 1, precisionToAclDataType(srcDescs[0]->getPrecision()), srcLayout);
    TensorInfo weiTensorInfo =
        TensorInfo(weiVecDims, 1, precisionToAclDataType(srcDescs[1]->getPrecision()), weiLayout);
    TensorInfo dstTensorInfo =
        TensorInfo(dstVecDims, 1, precisionToAclDataType(dstDescs[0]->getPrecision()), dstLayout);
    TensorInfo biasTensorInfo;
    if (deconvAttrs.withBiasesParam) {
        biasTensorInfo = TensorInfo(biasVecDims,
                                    1,
                                    precisionToAclDataType(srcDescs.back()->getPrecision()),
                                    getAclDataLayoutByMemoryDesc(srcDescs.back()));
    }

    return ACLDeconvTensorInfo{srcTensorInfo,
                               weiTensorInfo,
                               biasTensorInfo,
                               dstTensorInfo,
                               deconv_info,
                               useScratch,
                               std::move(aclDstDims),
                               acl_pad_t - pad_t,
                               acl_pad_l - pad_l};
}

AclDeconvExecutor::AclDeconvExecutor(ExecutorContext::CPtr context) : DeconvExecutor(std::move(context)) {}

bool AclDeconvExecutor::init(const DeconvAttrs& deconvAttrs,
                             const std::vector<MemoryDescPtr>& srcDescs,
                             const std::vector<MemoryDescPtr>& dstDescs,
                             [[maybe_unused]] const dnnl::primitive_attr& attr) {
    this->deconvAttrs = deconvAttrs;
    ACLDeconvTensorInfo aclDeconvTensorInfo = getACLDeconvTensorInfo(deconvAttrs, srcDescs, dstDescs);
    TensorInfo srcTensorInfo = aclDeconvTensorInfo.srcTensorInfo;
    TensorInfo weiTensorInfo = aclDeconvTensorInfo.weiTensorInfo;
    TensorInfo biasTensorInfo = aclDeconvTensorInfo.biasTensorInfo;
    TensorInfo dstTensorInfo = aclDeconvTensorInfo.dstTensorInfo;
    PadStrideInfo deconv_info = aclDeconvTensorInfo.deconv_info;
    if (!AclDeconvExecutorBuilder::customIsSupported(deconvAttrs, srcDescs, dstDescs)) {
        return false;
    }

    scratch.resize(aclDeconvTensorInfo.useScratch ? dstTensorInfo.total_size() : 0);
    scratchDims = aclDeconvTensorInfo.aclDstDims;
    offsetH = aclDeconvTensorInfo.offsetH;
    offsetW = aclDeconvTensorInfo.offsetW;

    srcTensor.allocator()->init(srcTensorInfo);
    weiTensor.allocator()->init(weiTensorInfo);
    dstTensor.allocator()->init(dstTensorInfo);
    if (deconvAttrs.withBiasesParam) {
        biasTensor.allocator()->init(biasTensorInfo);
    }

    deconv = std::make_unique<arm_compute::NEDeconvolutionLayer>();
    configureThreadSafe([&] {
        deconv->configure(&srcTensor,
                          &weiTensor,
                          deconvAttrs.withBiasesParam ? &biasTensor : nullptr,
                          &dstTensor,
                          deconv_info,
                          deconvAttrs.aclFastMath);
    });
    return true;
}

template <typename T>
static void transpose_weights(const MemoryCPtr& srcMemPtr, MemoryPtr& newSrcMemPtr, bool isNCHW) {
    const auto src_data = srcMemPtr->getDataAs<T>();
    const auto new_src_data = newSrcMemPtr->getDataAs<T>();

    const auto DIM0 = static_cast<int>(srcMemPtr->getStaticDims()[0]);
    const auto DIM1 = static_cast<int>(srcMemPtr->getStaticDims()[1]);
    const auto DIM2 = static_cast<int>(srcMemPtr->getStaticDims()[2]);
    const auto DIM3 = static_cast<int>(srcMemPtr->getStaticDims()[3]);

    // 0123 -> 1023
    if (isNCHW) {
        parallel_for3d(DIM0, DIM1, DIM2, [&](const int dim0, const int dim1, const int dim2) {
            for (int dim3 = 0; dim3 < DIM3; ++dim3) {
                const int src_off = dim0 * DIM1 * DIM2 * DIM3 + dim1 * DIM2 * DIM3 + dim2 * DIM3 + dim3;
                const int dst_off = dim1 * DIM0 * DIM2 * DIM3 + dim0 * DIM2 * DIM3 + dim2 * DIM3 + dim3;
                new_src_data[dst_off] = src_data[src_off];
            }
        });
        // 0231 -> 1230
    } else {
        parallel_for3d(DIM0, DIM1, DIM2, [&](const int dim0, const int dim1, const int dim2) {
            for (int dim3 = 0; dim3 < DIM3; ++dim3) {
                const int src_off = dim0 * DIM1 * DIM2 * DIM3 + dim1 * DIM2 * DIM3 + dim2 * DIM3 + dim3;
                const int dst_off = dim1 * DIM2 * DIM3 * DIM0 + dim2 * DIM3 * DIM0 + dim3 * DIM0 + dim0;
                new_src_data[dst_off] = src_data[src_off];
            }
        });
    }
}

static MemoryPtr prepareWeightMemory(const std::vector<MemoryCPtr>& src, const ExecutorContext::CPtr context) {
    DEBUG_LOG("ACLDeconvExecutor: prepack weights");
    const auto C = src[1]->getStaticDims()[1];
    const auto N = src[1]->getStaticDims()[0];

    auto create = [&]() {
        MemoryPtr newWei = std::make_shared<Memory>(context->getEngine(), src[1]->getDesc());
        if (src[0]->getDescPtr()->getPrecision() == element::Type_t::f16) {
            transpose_weights<ov::float16>(src[1], newWei, src[0]->getDescPtr()->hasLayoutType(LayoutType::ncsp));
        }
        if (src[0]->getDescPtr()->getPrecision() == element::Type_t::f32) {
            transpose_weights<float>(src[1], newWei, src[0]->getDescPtr()->hasLayoutType(LayoutType::ncsp));
        }
        return newWei;
    };

    auto weightCache = context->getWeightsCache();
    if (weightCache != nullptr) {
        std::string format = "deconv_acl_" + std::to_string(N) + "_" + std::to_string(C);
        const std::string string_hash = format + "_" + std::to_string(src[1]->getSize()) + "_" +
                                        std::to_string(reinterpret_cast<uint64_t>(src[1]->getData()));
        DEBUG_LOG("ACLDeconvExecutor: findOrCreate, string_hash: ", string_hash);
        return static_cast<MemoryPtr>(*weightCache->findOrCreate(string_hash, create));
    }

    DEBUG_LOG("ACLDeconvExecutor: Weights cache is not available");
    return create();
}

// Copies the ACL output into dst at (offsetH, offsetW). Whatever falls outside of dst is dropped, and the part of dst
// that ACL did not produce is filled with the bias, or with zeros if there is none.
void AclDeconvExecutor::copyFromScratch(const std::vector<MemoryCPtr>& src, const MemoryPtr& dst) const {
    const auto& dims = dst->getStaticDims();
    const auto C = dims[1];
    const auto H = dims[2];
    const auto W = static_cast<ptrdiff_t>(dims[3]);
    const auto srcH = static_cast<ptrdiff_t>(scratchDims[2]);
    const auto srcW = static_cast<ptrdiff_t>(scratchDims[3]);

    const bool isNCHW = dst->getDescPtr()->hasLayoutType(LayoutType::ncsp);
    const auto elemSize = dst->getDescPtr()->getPrecision().size();
    const auto pixelSize = static_cast<ptrdiff_t>(isNCHW ? elemSize : C * elemSize);
    const auto planes = isNCHW ? dims[0] * C : dims[0];

    auto* dstData = dst->getDataAs<uint8_t>();
    const auto* biasData = deconvAttrs.withBiasesParam ? src.back()->getDataAs<const uint8_t>() : nullptr;

    parallel_for2d(planes, H, [&](const size_t plane, const size_t h) {
        auto* row = dstData + static_cast<ptrdiff_t>(plane * H + h) * W * pixelSize;
        auto fill = [&](ptrdiff_t from, ptrdiff_t to) {
            if (biasData == nullptr) {
                std::memset(row + from * pixelSize, 0, (to - from) * pixelSize);
                return;
            }
            const auto* value = biasData + (isNCHW ? (plane % C) * elemSize : 0);
            for (auto w = from; w < to; ++w) {
                std::memcpy(row + w * pixelSize, value, pixelSize);
            }
        };

        const auto srcRow = static_cast<ptrdiff_t>(h) - offsetH;
        if (srcRow < 0 || srcRow >= srcH) {
            fill(0, W);
            return;
        }
        const auto begin = std::clamp(offsetW, ptrdiff_t{0}, W);
        const auto end = std::clamp(offsetW + srcW, begin, W);
        if (begin == end) {
            fill(0, W);
            return;
        }
        const auto* srcData =
            scratch.data() + ((static_cast<ptrdiff_t>(plane) * srcH + srcRow) * srcW + begin - offsetW) * pixelSize;
        fill(0, begin);
        std::memcpy(row + begin * pixelSize, srcData, (end - begin) * pixelSize);
        fill(end, W);
    });
}

void AclDeconvExecutor::exec(const std::vector<MemoryCPtr>& src,
                             const std::vector<MemoryPtr>& dst,
                             [[maybe_unused]] const void* post_ops_data_) {
    // TODO: Remove transpose from exec
    auto newWei = prepareWeightMemory(src, context);

    srcTensor.allocator()->import_memory(src[0]->getData());
    weiTensor.allocator()->import_memory(newWei->getData());
    dstTensor.allocator()->import_memory(scratch.empty() ? dst[0]->getData() : static_cast<void*>(scratch.data()));
    if (deconvAttrs.withBiasesParam) {
        biasTensor.allocator()->import_memory(src.back()->getData());
    }
    deconv->run();
    if (!scratch.empty()) {
        copyFromScratch(src, dst[0]);
    }

    srcTensor.allocator()->free();
    dstTensor.allocator()->free();
    weiTensor.allocator()->free();
    if (deconvAttrs.withBiasesParam) {
        biasTensor.allocator()->free();
    }
}

bool AclDeconvExecutorBuilder::customIsSupported(const DeconvAttrs& deconvAttrs,
                                                 const std::vector<MemoryDescPtr>& srcDescs,
                                                 const std::vector<MemoryDescPtr>& dstDescs) {
    VERIFY(aclSupported({srcDescs[0], dstDescs[0]}), UNSUPPORTED_ACL_COMMON_PRECONDITION);
    if (srcDescs[0]->getShape().getDims().size() != 4 || dstDescs[0]->getShape().getDims().size() != 4 ||
        srcDescs[1]->getShape().getDims().size() != 4) {
        DEBUG_LOG("AclDeconvExecutor only supports 4D tensors:",
                  " src[0]=",
                  srcDescs[0]->getShape().getDims().size(),
                  " src[1]=",
                  srcDescs[1]->getShape().getDims().size(),
                  " dst[0]=",
                  dstDescs[0]->getShape().getDims().size());
        return false;
    }

    if (!any_of(srcDescs[0]->getPrecision(), ov::element::f16, ov::element::f32) ||
        srcDescs[0]->getPrecision() != srcDescs[1]->getPrecision() ||
        srcDescs[1]->getPrecision() != dstDescs[0]->getPrecision()) {
        DEBUG_LOG("AclDeconvExecutor does not support precisions:",
                  " src[0]=",
                  srcDescs[0]->getPrecision(),
                  " src[1]=",
                  srcDescs[1]->getPrecision(),
                  " dst[0]=",
                  dstDescs[0]->getPrecision());
        return false;
    }

    if (deconvAttrs.withBiasesParam && srcDescs.back()->getPrecision() != srcDescs[0]->getPrecision()) {
        DEBUG_LOG("AclDeconvExecutor does not support precisions:", " bias=", srcDescs.back()->getPrecision());
        return false;
    }

    if ((!srcDescs[0]->hasLayoutType(LayoutType::ncsp) || !srcDescs[1]->hasLayoutType(LayoutType::ncsp) ||
         !dstDescs[0]->hasLayoutType(LayoutType::ncsp)) &&
        (!srcDescs[0]->hasLayoutType(LayoutType::nspc) ||
         // Check weights as ncsp because we remove reorder and will transform ncsp -> nspc in exec() function
         !srcDescs[1]->hasLayoutType(LayoutType::ncsp) || !dstDescs[0]->hasLayoutType(LayoutType::nspc))) {
        DEBUG_LOG("AclDeconvExecutor does not support layouts:",
                  " src[0]=",
                  srcDescs[0]->serializeFormat(),
                  " src[1]=",
                  srcDescs[1]->serializeFormat(),
                  " dst=",
                  dstDescs[0]->serializeFormat());
        return false;
    }

    if (deconvAttrs.withBiasesParam && !(srcDescs.back()->hasLayoutType(LayoutType::ncsp)) &&
        !(srcDescs.back()->hasLayoutType(LayoutType::nspc))) {
        DEBUG_LOG("AclDeconvExecutor does not support layouts:",
                  " src[0]=",
                  srcDescs[0]->serializeFormat(),
                  " src[1]=",
                  srcDescs[1]->serializeFormat(),
                  " bias=",
                  srcDescs.back()->serializeFormat(),
                  " dst=",
                  dstDescs[0]->serializeFormat());
        return false;
    }

    ACLDeconvTensorInfo aclDeconvTensorInfo = getACLDeconvTensorInfo(deconvAttrs, srcDescs, dstDescs);
    auto srcTensorInfo = aclDeconvTensorInfo.srcTensorInfo;
    auto weiTensorInfo = aclDeconvTensorInfo.weiTensorInfo;
    auto biasTensorInfo = aclDeconvTensorInfo.biasTensorInfo;
    auto dstTensorInfo = aclDeconvTensorInfo.dstTensorInfo;
    auto deconv_info = aclDeconvTensorInfo.deconv_info;

    unsigned int dilation_x =
        (deconvAttrs.dilation.size() > 1) ? deconvAttrs.dilation.at(1) : deconvAttrs.dilation.at(0);
    unsigned int dilation_y = deconvAttrs.dilation.at(0);
    if (none_of(dilation_x, static_cast<unsigned int>(0), static_cast<unsigned int>(1)) ||
        none_of(dilation_y, static_cast<unsigned int>(0), static_cast<unsigned int>(1))) {
        return false;
    }

    try {
        arm_compute::Status status =
            arm_compute::NEDeconvolutionLayer::validate(&srcTensorInfo,
                                                        &weiTensorInfo,
                                                        deconvAttrs.withBiasesParam ? &biasTensorInfo : nullptr,
                                                        &dstTensorInfo,
                                                        deconv_info,
                                                        deconvAttrs.aclFastMath);
        if (!status) {
            DEBUG_LOG("NEDeconvolutionLayer validation failed: ", status.error_description());
            return false;
        }
    } catch (...) {
        // Catch for ACL issue: https://github.com/ARM-software/ComputeLibrary/issues/1061
        DEBUG_LOG("NEDeconvolutionLayer validation failed with exception");
        return false;
    }

    return true;
}

}  // namespace ov::intel_cpu
