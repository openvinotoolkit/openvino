// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "acl_pooling.hpp"

#include <arm_compute/core/CoreTypes.h>
#include <arm_compute/core/Error.h>
#include <arm_compute/core/QuantizationInfo.h>
#include <arm_compute/core/TensorInfo.h>
#include <arm_compute/core/Types.h>
#include <arm_compute/runtime/IFunction.h>
#include <arm_compute/runtime/NEON/functions/NEPooling3dLayer.h>
#include <arm_compute/runtime/NEON/functions/NEPoolingLayer.h>
#include <arm_compute/runtime/Tensor.h>

#include <algorithm>
#include <any>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "acl_utils.hpp"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/common/common_utils.hpp"
#include "nodes/executors/executor_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/pooling.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "post_ops.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

using namespace arm_compute;

AclPoolingExecutor::AclPoolingExecutor(std::shared_ptr<const PoolingRuntimeParams> runtime)
    : m_runtime(std::move(runtime)) {}

AclPoolingExecutor::~AclPoolingExecutor() = default;

bool AclPoolingExecutor::supports(const executor::Config<PoolingExecutorAttrs>& config) {
    const auto& descs = config.descs;
    const auto& runtime = *config.attrs.runtime;
    if (runtime.requestedImpl != impl_desc_type::undef || !descs.contains(ARG_SRC) || !descs.contains(ARG_DST) ||
        descs.at(ARG_SRC)->getType() == MemoryDescType::DnnlBlocked) {
        return false;
    }

    std::vector<MemoryDescPtr> outputs{descs.at(ARG_DST)};
    if (const auto it = descs.find(poolingIndicesArg); it != descs.end()) {
        outputs.push_back(it->second);
    }
    return isSupported(runtime.attrs, {descs.at(ARG_SRC)}, outputs);
}

bool AclPoolingExecutor::isSupported(const PoolingAttrs& poolingAttrs,
                                     const std::vector<MemoryDescPtr>& srcDescs,
                                     const std::vector<MemoryDescPtr>& dstDescs) {
    if (!aclSupported({srcDescs[0], dstDescs[0]})) {
        DEBUG_LOG("ACL common preconditions are not met");
        return false;
    }
    auto isSupportedPrecision = [](const ov::element::Type precision) {
        return any_of(precision, ov::element::f32, ov::element::f16, ov::element::u8, ov::element::i8);
    };
    const bool hasSecondSrc = srcDescs.size() == 2U;
    const bool isSrc0PrecisionSupported = isSupportedPrecision(srcDescs[0]->getPrecision());
    const bool isSrc1PrecisionSupported = !hasSecondSrc || isSupportedPrecision(srcDescs[1]->getPrecision());
    const bool isDst0PrecisionSupported = isSupportedPrecision(dstDescs[0]->getPrecision());

    if (!isSrc0PrecisionSupported || !isSrc1PrecisionSupported || !isDst0PrecisionSupported) {
        if (hasSecondSrc) {
            DEBUG_LOG("AclPoolingExecutor does not support precisions:",
                      " src[0]=",
                      srcDescs[0]->getPrecision(),
                      " src[1]=",
                      srcDescs[1]->getPrecision(),
                      " dst[0]=",
                      dstDescs[0]->getPrecision());
        } else {
            DEBUG_LOG("AclPoolingExecutor does not support precisions:",
                      " src[0]=",
                      srcDescs[0]->getPrecision(),
                      " dst[0]=",
                      dstDescs[0]->getPrecision());
        }
        return false;
    }

    if (dstDescs.size() == 2U && none_of(dstDescs[1]->getPrecision(), ov::element::u32, ov::element::i32)) {
        DEBUG_LOG("AclPoolingExecutor supports U32 as indices precisions only. ",
                  "Passed indices precision: ",
                  dstDescs[1]->getPrecision());
        return false;
    }

    if (srcDescs[0]->getShape().getRank() < 5) {
        if ((!srcDescs[0]->hasLayoutType(LayoutType::ncsp) || !dstDescs[0]->hasLayoutType(LayoutType::ncsp)) &&
            (!srcDescs[0]->hasLayoutType(LayoutType::nspc) || !dstDescs[0]->hasLayoutType(LayoutType::nspc))) {
            DEBUG_LOG("NEPoolingLayer does not support layouts:",
                      " src=",
                      srcDescs[0]->serializeFormat(),
                      " dst=",
                      dstDescs[0]->serializeFormat());
            return false;
        }
        if (srcDescs.size() == 2U &&
            (!srcDescs[0]->hasLayoutType(LayoutType::ncsp) || !srcDescs[1]->hasLayoutType(LayoutType::ncsp) ||
             !dstDescs[0]->hasLayoutType(LayoutType::ncsp)) &&
            (!srcDescs[0]->hasLayoutType(LayoutType::nspc) || !srcDescs[1]->hasLayoutType(LayoutType::nspc) ||
             !dstDescs[0]->hasLayoutType(LayoutType::nspc))) {
            DEBUG_LOG("NEPoolingLayer does not support layouts:",
                      " src[0]=",
                      srcDescs[0]->serializeFormat(),
                      " src[1]=",
                      srcDescs[1]->serializeFormat(),
                      " dst=",
                      dstDescs[0]->serializeFormat());
            return false;
        }
    } else {
        if ((!srcDescs[0]->hasLayoutType(LayoutType::nspc) || !dstDescs[0]->hasLayoutType(LayoutType::nspc)) &&
            (!srcDescs[0]->hasLayoutType(LayoutType::nspc) || !dstDescs[0]->hasLayoutType(LayoutType::nspc))) {
            DEBUG_LOG("Pooling3dLayer does not support layouts:",
                      " src=",
                      srcDescs[0]->serializeFormat(),
                      " dst=",
                      dstDescs[0]->serializeFormat());
            return false;
        }
    }
    if (poolingAttrs.postOps.size() > 1U ||
        (poolingAttrs.postOps.size() == 1U && !std::any_cast<FakeQuantizePostOp>(poolingAttrs.postOps.data()))) {
        DEBUG_LOG("AclPoolingExecutor supports only one post op of type FakeQuantize.");
        return false;
    }

    return true;
}

bool AclPoolingExecutor::isSupported(const TensorInfo& srcTensorInfo,
                                     const TensorInfo& dstTensorInfo,
                                     const PoolingAttrs& poolingAttrs,
                                     size_t srcDimsSize,
                                     size_t dstDescsSize,
                                     DataLayout dataLayout,
                                     const VectorDims* indDims,
                                     PoolingLayerInfo* pool_info,
                                     Pooling3dLayerInfo* pool3d_info,
                                     bool ignoreOutShapeErrors) {
    unsigned int pad_left =
        (poolingAttrs.data_pad_begin.size() >= 2U) ? poolingAttrs.data_pad_begin[1] : poolingAttrs.data_pad_begin[0];
    unsigned int pad_right =
        (poolingAttrs.data_pad_end.size() >= 2U) ? poolingAttrs.data_pad_end[1] : poolingAttrs.data_pad_end[0];
    unsigned int pad_top = (poolingAttrs.data_pad_begin.size() >= 2U) ? poolingAttrs.data_pad_begin[0] : 0;
    unsigned int pad_bottom = (poolingAttrs.data_pad_end.size() >= 2U) ? poolingAttrs.data_pad_end[0] : 0;
    unsigned int kernel_w = (poolingAttrs.kernel.size() >= 2U) ? poolingAttrs.kernel[1] : poolingAttrs.kernel[0];
    unsigned int kernel_h = (poolingAttrs.kernel.size() >= 2U) ? poolingAttrs.kernel[0] : 1;
    unsigned int stride_x = (poolingAttrs.stride.size() >= 2U) ? poolingAttrs.stride[1] : poolingAttrs.stride[0];
    unsigned int stride_y = (poolingAttrs.stride.size() >= 2U) ? poolingAttrs.stride[0] : 1;

    const auto poolTypeOpt = [&]() -> std::optional<PoolingType> {
        if (poolingAttrs.algorithm == Algorithm::PoolingMax) {
            return PoolingType::MAX;
        }
        if (poolingAttrs.algorithm == Algorithm::PoolingAvg) {
            return PoolingType::AVG;
        }
        DEBUG_LOG("Unknown pooling algorithm: ", static_cast<int>(poolingAttrs.algorithm));
        return std::nullopt;
    }();
    if (!poolTypeOpt) {
        return false;
    }
    const auto pool_type = poolTypeOpt.value();
    const bool exclude_padding =
        (pool_type == PoolingType::MAX) ? (poolingAttrs.pad_type != op::PadType::EXPLICIT) : poolingAttrs.exclude_pad;

    // ACL pooling has no dilation parameter, so a dilated pooling would silently be computed without dilation.
    if (std::any_of(poolingAttrs.dilation.begin(), poolingAttrs.dilation.end(), [](const ptrdiff_t d) {
            return d != 1;
        })) {
        DEBUG_LOG("ACL pooling does not support dilation. ACL executor will not be created.");
        return false;
    }

    // The combination of parameters: NCHW + CEIL gives an accuracy problem in AvgPool.
    // One workaround is to disable the ACL executor for these parameters.
    // Then OneDNN will run this case in ACL backend as reorder -> NHWC -> reorder
    if (pool_type == PoolingType::AVG && dataLayout == arm_compute::DataLayout::NCHW &&
        poolingAttrs.rounding == op::RoundingType::CEIL) {
        DEBUG_LOG("NCHW + CEIL gives an accuracy problem in ACL AvgPool. ACL executor will not be created.");
        return false;
    }
    const auto roundOpt = [&]() -> std::optional<DimensionRoundingType> {
        switch (poolingAttrs.rounding) {
        case op::RoundingType::FLOOR:
            return DimensionRoundingType::FLOOR;
        case op::RoundingType::CEIL:
        case op::RoundingType::CEIL_TORCH:
            return DimensionRoundingType::CEIL;
        default:
            DEBUG_LOG("Unknown rounding type: ", poolingAttrs.rounding);
            return std::nullopt;
        }
    }();
    if (!roundOpt) {
        return false;
    }
    const auto round = roundOpt.value();

    if (srcDimsSize == 5) {
        if (dstDescsSize > 1) {
            DEBUG_LOG("NEPooling3dLayer does not support indices");
            return false;
        }
        unsigned int kernel_d = poolingAttrs.kernel[2];
        unsigned int stride_z = poolingAttrs.stride[2];
        unsigned int pad_front = poolingAttrs.data_pad_begin[2];
        unsigned int pad_back = poolingAttrs.data_pad_end[2];
        pool3d_info->pool_type = pool_type;
        pool3d_info->exclude_padding = exclude_padding;
        pool3d_info->pool_size = arm_compute::Size3D(kernel_w, kernel_h, kernel_d);
        pool3d_info->stride = arm_compute::Size3D(stride_x, stride_y, stride_z);
        pool3d_info->padding = arm_compute::Padding3D(pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_back);
        pool3d_info->round_type = round;
        arm_compute::Status s = arm_compute::NEPooling3dLayer::validate(&srcTensorInfo, &dstTensorInfo, *pool3d_info);
        if (!s) {
            DEBUG_LOG("NEPooling3dLayer validation failed: ", s.error_description());
            return false;
        }

    } else {
        pool_info->data_layout = dataLayout;
        pool_info->pool_size = arm_compute::Size2D(kernel_w, kernel_h);
        pool_info->pad_stride_info =
            arm_compute::PadStrideInfo(stride_x, stride_y, pad_left, pad_right, pad_top, pad_bottom, round);
        pool_info->pool_type = pool_type;
        pool_info->exclude_padding = exclude_padding;
        if (dstDescsSize > 1) {
            auto indShape = shapeCast(*indDims);
            if (dataLayout == arm_compute::DataLayout::NHWC) {
                changeLayoutToNH_C({&indShape});
            }
            // U32 is specified since this is the only data type supported by ACL
            TensorInfo indTensorInfo = TensorInfo(indShape, 1, arm_compute::DataType::U32, dataLayout);
            arm_compute::Status s =
                arm_compute::NEPoolingLayer::validate(&srcTensorInfo, &dstTensorInfo, *pool_info, &indTensorInfo);
            if (!s) {
                DEBUG_LOG("NEPoolingLayer validation with indices failed: ", s.error_description());
                if (ignoreOutShapeErrors &&
                    s.error_description().find("Tensors have different shapes") != std::string::npos) {
                    DEBUG_LOG("Ignore shape error because the flag ignoreOutShapeErrors is set");
                    return true;
                }
                return false;
            }
        } else {
            arm_compute::Status s = arm_compute::NEPoolingLayer::validate(&srcTensorInfo, &dstTensorInfo, *pool_info);
            if (!s) {
                DEBUG_LOG("NEPoolingLayer validation without indices failed: ", s.error_description());
                if (ignoreOutShapeErrors &&
                    s.error_description().find("Tensors have different shapes") != std::string::npos) {
                    DEBUG_LOG("Ignore shape error because the flag ignoreOutShapeErrors is set");
                    return true;
                }
                return false;
            }
        }
    }
    return true;
}

bool AclPoolingExecutor::update(const MemoryArgs& memory) {
    const auto& poolingAttrs = m_runtime->attrs;
    const auto srcDesc = memory.at(ARG_SRC)->getDescPtr();
    const auto dstDesc = memory.at(ARG_DST)->getDescPtr();
    const auto indices = memory.find(poolingIndicesArg);
    const auto indDesc = indices == memory.end() ? nullptr : indices->second->getDescPtr();
    const size_t dstDescsSize = indDesc ? 2U : 1U;

    auto srcDims = srcDesc->getShape().getStaticDims();
    auto dstDims = dstDesc->getShape().getStaticDims();

    auto srcShape = shapeCast(srcDims);
    auto dstShape = shapeCast(dstDims);
    if (srcDesc->hasLayoutType(LayoutType::nspc) && dstDesc->hasLayoutType(LayoutType::nspc)) {
        changeLayoutToNH_C({&srcShape, &dstShape});
    }

    TensorInfo srcTensorInfo = TensorInfo(srcShape,
                                          1,
                                          convertToQuantizedType(precisionToAclDataType(srcDesc->getPrecision())),
                                          getAclDataLayoutByMemoryDesc(srcDesc));
    TensorInfo dstTensorInfo = TensorInfo(dstShape,
                                          1,
                                          convertToQuantizedType(precisionToAclDataType(dstDesc->getPrecision())),
                                          getAclDataLayoutByMemoryDesc(dstDesc));

    if (any_of(srcDesc->getPrecision(), ov::element::u8, ov::element::i8) ||
        any_of(dstDesc->getPrecision(), ov::element::u8, ov::element::i8)) {
        std::vector<float> fqInputScale;
        std::vector<float> fqInputShift;

        if (poolingAttrs.postOps.size() == 1) {
            if (const auto* const fq = std::any_cast<FakeQuantizePostOp>(poolingAttrs.postOps.data())) {
                fqInputScale = fq->inputScale();
                fqInputShift = fq->inputShift();
                // Pooling::canFuse fuses only such FakeQuantize: the destination has a single scale and zero point.
                OPENVINO_ASSERT(canFoldFakeQuantizeOutputShift(fq->outputScale(), fq->outputShift()),
                                "AclPoolingExecutor: FakeQuantize output scale/shift cannot be folded");
                foldFakeQuantizeOutputShift(fqInputShift, fq->outputScale(), fq->outputShift());
            } else {
                OPENVINO_THROW("AclPoolingExecutor: the executor supports FakeQuantize post op only");
            }
        } else if (poolingAttrs.postOps.size() > 1) {
            OPENVINO_THROW("AclPoolingExecutor: ACL does not support more than 1 post op");
        }

        srcTensorInfo.set_quantization_info(arm_compute::QuantizationInfo(1.0F));
        dstTensorInfo.set_quantization_info(
            getDstQuantizationInfo(fqInputScale, fqInputShift, dstDesc->getPrecision()));
    }

    auto srcTensor = std::make_unique<arm_compute::Tensor>();
    auto dstTensor = std::make_unique<arm_compute::Tensor>();
    std::unique_ptr<arm_compute::Tensor> indTensor;
    std::unique_ptr<IFunction> ifunc;
    srcTensor->allocator()->init(srcTensorInfo);
    dstTensor->allocator()->init(dstTensorInfo);

    std::function<std::unique_ptr<IFunction>(void)> exec_func;
    if (srcDims.size() == 5U) {
        if (dstDescsSize == 1U) {
            Pooling3dLayerInfo pool_info;
            if (!isSupported(srcTensorInfo,
                             dstTensorInfo,
                             poolingAttrs,
                             srcDims.size(),
                             dstDescsSize,
                             getAclDataLayoutByMemoryDesc(srcDesc),
                             nullptr,
                             nullptr,
                             &pool_info)) {
                return false;
            }
            exec_func = [&srcTensor, &dstTensor, pool_info]() -> std::unique_ptr<IFunction> {
                auto acl_op = std::make_unique<arm_compute::NEPooling3dLayer>();
                acl_op->configure(srcTensor.get(), dstTensor.get(), pool_info);
                return acl_op;
            };
        }
    } else {
        arm_compute::PoolingLayerInfo pool_info;
        if (dstDescsSize > 1U) {
            if (!isSupported(srcTensorInfo,
                             dstTensorInfo,
                             poolingAttrs,
                             srcDims.size(),
                             dstDescsSize,
                             getAclDataLayoutByMemoryDesc(srcDesc),
                             &indDesc->getShape().getStaticDims(),
                             &pool_info,
                             nullptr)) {
                return false;
            }
            auto indDims = indDesc->getShape().getStaticDims();
            auto indShape = shapeCast(indDims);
            if (dstTensorInfo.data_layout() == arm_compute::DataLayout::NHWC) {
                changeLayoutToNH_C({&indShape});
            }
            // U32 is specified since this is the only data type supported by ACL
            TensorInfo indTensorInfo =
                TensorInfo(indShape, 1, arm_compute::DataType::U32, getAclDataLayoutByMemoryDesc(indDesc));
            indTensor = std::make_unique<arm_compute::Tensor>();
            indTensor->allocator()->init(indTensorInfo);
            exec_func = [&srcTensor, &dstTensor, &indTensor, pool_info]() -> std::unique_ptr<IFunction> {
                auto acl_op = std::make_unique<arm_compute::NEPoolingLayer>();
                acl_op->configure(srcTensor.get(), dstTensor.get(), pool_info, indTensor.get());
                return acl_op;
            };
        } else {
            if (!isSupported(srcTensorInfo,
                             dstTensorInfo,
                             poolingAttrs,
                             srcDims.size(),
                             dstDescsSize,
                             getAclDataLayoutByMemoryDesc(srcDesc),
                             nullptr,
                             &pool_info,
                             nullptr)) {
                return false;
            }
            exec_func = [&srcTensor, &dstTensor, pool_info]() -> std::unique_ptr<IFunction> {
                auto acl_op = std::make_unique<arm_compute::NEPoolingLayer>();
                acl_op->configure(srcTensor.get(), dstTensor.get(), pool_info);
                return acl_op;
            };
        }
    }
    configureThreadSafe([&] {
        ifunc = exec_func();
    });
    // Publish only after validation and configuration succeed; retire the old function first.
    m_ifunc.reset();
    m_srcTensor = std::move(srcTensor);
    m_dstTensor = std::move(dstTensor);
    m_indTensor = std::move(indTensor);
    m_ifunc = std::move(ifunc);
    return true;
}

void AclPoolingExecutor::execute(const MemoryArgs& memory) {
    // ACL imports the current data handles on every invocation, including same-shape rebinding.
    const auto& src = *memory.at(ARG_SRC);
    const auto& dst = *memory.at(ARG_DST);
    const auto indices = memory.find(poolingIndicesArg);
    const auto* ind = indices == memory.end() ? nullptr : indices->second.get();
    m_srcTensor->allocator()->import_memory(src.getData());
    m_dstTensor->allocator()->import_memory(dst.getData());
    if (ind) {
        m_indTensor->allocator()->import_memory(ind->getData());
    }

    m_ifunc->run();

    m_srcTensor->allocator()->free();
    m_dstTensor->allocator()->free();
    if (ind) {
        m_indTensor->allocator()->free();
    }
}

}  // namespace ov::intel_cpu
