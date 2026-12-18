// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pooling.h"

#include <memory_desc/cpu_memory_desc_utils.h>
#include <oneapi/dnnl/dnnl_types.h>

#include <algorithm>
#include <common/utils.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <utility>
#include <vector>

#include "common/primitive_attr.hpp"
#include "common/primitive_hashing.hpp"
#include "common/primitive_hashing_utils.hpp"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "fake_quantize.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "node.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/common/dnnl_executor.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/pooling_list.hpp"
#include "nodes/node_config.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/op/util/max_pool_base.hpp"
#include "post_ops.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/general_utils.h"

// to access and change C pooling primitive desc internal padding field

#if defined(OV_CPU_WITH_ACL)
#    include <arm_compute/core/CoreTypes.h>
#    include <arm_compute/core/TensorInfo.h>
#    include <arm_compute/core/Types.h>

#    include "executors/acl/acl_utils.hpp"
#    include "nodes/executors/acl/acl_pooling.hpp"
#    include "nodes/executors/common/common_utils.hpp"
#    include "utils/debug_capabilities.h"
#endif

using namespace dnnl;

namespace ov::intel_cpu::node {
namespace {

#if defined(OV_CPU_WITH_ACL)
bool needsF32AvgPool(const PoolingAttrs& attrs, const ov::element::Type& srcPrecision) {
    // ACL CPU pooling ignores fp_mixed_precision and sums FP16 in FP16. Promote large 2D windows;
    // keep the existing small-window paths (up to the common 3x3 window area).
    constexpr ptrdiff_t smallWindowArea = 9;
    return attrs.algorithm == Algorithm::PoolingAvg && srcPrecision == ov::element::f16 && attrs.kernel.size() == 2 &&
           attrs.kernel[0] > 0 && attrs.kernel[1] > 0 && attrs.kernel[0] > smallWindowArea / attrs.kernel[1];
}

struct AvgPoolWindow {
    ptrdiff_t start;
    ptrdiff_t begin;
    ptrdiff_t end;
    ptrdiff_t divisor;
};

AvgPoolWindow getAvgPoolWindow(const PoolingAttrs& attrs, size_t axis, size_t output, size_t input) {
    const auto start = static_cast<ptrdiff_t>(output) * attrs.stride[axis] - attrs.data_pad_begin[axis];
    const auto dilation = attrs.dilation[axis];
    const auto kernel = attrs.kernel[axis];
    const auto inputEnd = static_cast<ptrdiff_t>(input);
    // Convert an exclusive coordinate limit to a kernel tap index, clamped to the window.
    const auto tapAtOrAfter = [&](ptrdiff_t limit) {
        return limit > start ? std::min(kernel, 1 + (limit - start - 1) / dilation) : 0;
    };
    return {start,
            tapAtOrAfter(0),
            tapAtOrAfter(inputEnd),
            tapAtOrAfter(inputEnd + attrs.data_pad_end[axis])};
}
#endif

struct PoolingKey {
    DnnlMemoryDescCPtr inp;
    DnnlMemoryDescCPtr out;
    std::vector<ptrdiff_t> stride;
    std::vector<ptrdiff_t> kernel;
    /// Effective padding. Used to define correct output shape by oneDNN
    /// reshape formula: (iw - kernel + pad_l + pad_r) / strides[i - 2] + 1
    /// should be passed into pooling desc constructor.
    std::vector<ptrdiff_t> effective_pad_begin;
    std::vector<ptrdiff_t> effective_pad_end;
    /// Effective dilation. Used to define correct dilation for OneDNN.
    /// For OneDNN default dilation is vector of zero
    std::vector<ptrdiff_t> effective_dilation;
    std::vector<ptrdiff_t> data_pad_end;
    dnnl::primitive_attr attr;
    dnnl::algorithm alg;
    impl_desc_type implType;

    [[nodiscard]] size_t hash() const {
        using namespace dnnl::impl;
        using namespace dnnl::impl::primitive_hashing;
        size_t seed = 0;
        seed = hash_combine(seed, get_md_hash(*inp->getDnnlDesc().get()));
        seed = get_vector_hash(seed, stride);
        seed = get_vector_hash(seed, kernel);
        seed = get_vector_hash(seed, effective_pad_begin);
        seed = get_vector_hash(seed, effective_pad_end);
        seed = get_vector_hash(seed, effective_dilation);
        seed = get_vector_hash(seed, data_pad_end);
        seed = hash_combine(seed, get_md_hash(*out->getDnnlDesc().get()));
        seed = hash_combine(seed, get_attr_hash(*attr.get()));
        seed = hash_combine(seed, alg);
        seed = hash_combine(seed, implType);
        return seed;
    }

    bool operator==(const PoolingKey& rhs) const {
        bool result = true;
        if (inp != rhs.inp) {
            result = result && inp && rhs.inp && (inp->getDnnlDesc() == rhs.inp->getDnnlDesc());
        }

        if (out != rhs.out) {
            result = result && out && rhs.out && (out->getDnnlDesc() == rhs.out->getDnnlDesc());
        }

        result = result && stride == rhs.stride && kernel == rhs.kernel &&
                 effective_pad_begin == rhs.effective_pad_begin && effective_pad_end == rhs.effective_pad_end &&
                 effective_dilation == rhs.effective_dilation && data_pad_end == rhs.data_pad_end &&
                 *attr.get() == *rhs.attr.get() && alg == rhs.alg && implType == rhs.implType;
        return result;
    }
};

dnnl::pooling_forward::primitive_desc createDescriptorHelper(const dnnl::engine& engine,
                                                             const dnnl::memory::desc& in_candidate,
                                                             const dnnl::memory::desc& out_candidate,
                                                             const dnnl::algorithm alg,
                                                             const std::vector<ptrdiff_t>& stride,
                                                             const std::vector<ptrdiff_t>& kernel,
                                                             const std::vector<ptrdiff_t>& effective_pad_begin,
                                                             const std::vector<ptrdiff_t>& effective_pad_end,
                                                             const std::vector<ptrdiff_t>& effective_dilation,
                                                             const dnnl::primitive_attr& attr) {
    OPENVINO_ASSERT(alg != dnnl::algorithm::undef, "Unsupported pooling type");

    auto convert = [](std::vector<ptrdiff_t> orig_dims) {
        return memory::dims(orig_dims.begin(), orig_dims.end());
    };

    auto desc = dnnl::pooling_forward::primitive_desc(engine,
                                                      prop_kind::forward_inference,
                                                      alg,
                                                      in_candidate,
                                                      out_candidate,
                                                      convert(stride),
                                                      convert(kernel),
                                                      convert(effective_dilation),
                                                      convert(effective_pad_begin),
                                                      convert(effective_pad_end),
                                                      attr,
                                                      true);

    // @ TODO Since oneDNN 3.0 for primitives it is impossible to udpate internal fields of the particular primitive
    // if (alg == dnnl::algorithm::pooling_avg_include_padding) {
    // In case of AVG including paddings the norm coeff should be calculated
    // with tacking into account original pads. So we need to restore
    // original values for end paddings.
    //
    // WA. Because onednn uses different formula to calculate AVG norm coeff
    //     in compare with Caffe. In onednn coeff is always 1/(KH*KW)
    //
    // for (int i = 0; i < data_pad_end.size(); i++) {
    //     if (data_pad_end[i] != effective_pad_end[i]) {
    //         auto pooling_pd = static_cast<dnnl::impl::pooling_pd_t*>(desc_ptr->get());;
    //         pooling_pd->desc()->padding[1][i] = static_cast<ptrdiff_t>(data_pad_end[i]);
    //     }
    // }
    // }

    return desc;
}

}  // namespace

bool Pooling::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        if (ov::is_type_any_of<const ov::op::v8::MaxPool, const ov::op::v14::MaxPool>(op)) {
            if (!op->get_output_target_inputs(1).empty()) {
                errorMessage = "MaxPool from opset8 and opset14 is supported only with one output";
                return false;
            }
        } else if (!ov::is_type_any_of<const ov::op::v1::MaxPool,
                                       const ov::op::v8::MaxPool,
                                       const ov::op::v14::MaxPool,
                                       const ov::op::v1::AvgPool,
                                       const ov::op::v14::AvgPool,
                                       const ov::op::v16::AvgPool>(op)) {
            errorMessage = "Supported ops are MaxPool-1, MaxPool-8, MaxPool-14, AvgPool-1 AvgPool-14 and AvgPool-16";
            return false;
        }
#if defined(OV_CPU_WITH_ACL)
        if (ov::is_type_any_of<const ov::op::v8::MaxPool, const ov::op::v14::MaxPool>(op)) {
            if (ov::as_type_ptr<const ov::op::util::MaxPoolBase>(op)->get_kernel() != ov::Shape(2, 2)) {
                errorMessage =
                    "Pooling indices returning source tensor coordinates is only supported for pool size 2x2";
                return false;
            }
        }
#endif
    } catch (...) {
        return false;
    }
    return true;
}

Pooling::Pooling(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }

    auto get_attributes = [](std::vector<ptrdiff_t>& internal_attribute,
                             const std::vector<size_t>& external_attribute) {
        for (uint64_t i : external_attribute) {
            internal_attribute.push_back(static_cast<ptrdiff_t>(i));
        }
    };

    if (auto maxPoolOpBase = ov::as_type_ptr<const ov::op::util::MaxPoolBase>(op)) {
        algorithm = Algorithm::PoolingMax;
        poolingAttrs.exclude_pad = false;
        poolingAttrs.rounding = maxPoolOpBase->get_rounding_type();
        poolingAttrs.pad_type = maxPoolOpBase->get_auto_pad();
        get_attributes(poolingAttrs.stride, maxPoolOpBase->get_strides());
        get_attributes(poolingAttrs.kernel, maxPoolOpBase->get_kernel());
        get_attributes(poolingAttrs.data_pad_begin, maxPoolOpBase->get_pads_begin());
        get_attributes(poolingAttrs.data_pad_end, maxPoolOpBase->get_pads_end());
        poolingAttrs.auto_pad =
            (any_of(poolingAttrs.pad_type, ov::op::PadType::SAME_LOWER, ov::op::PadType::SAME_UPPER));
    }

    if (auto maxPoolOp_v14 = ov::as_type_ptr<const ov::op::v14::MaxPool>(op)) {
        isNotMaxPool1 = true;
        get_attributes(poolingAttrs.dilation, maxPoolOp_v14->get_dilations());
    } else if (auto maxPoolOp_v8 = ov::as_type_ptr<const ov::op::v8::MaxPool>(op)) {
        isNotMaxPool1 = true;
        get_attributes(poolingAttrs.dilation, maxPoolOp_v8->get_dilations());
    } else if (auto maxPoolOp_v1 = ov::as_type_ptr<const ov::op::v1::MaxPool>(op)) {
        poolingAttrs.dilation.resize(poolingAttrs.kernel.size(), 1);
    } else if (auto avgPoolOpBase = ov::as_type_ptr<const ov::op::util::AvgPoolBase>(op)) {
        algorithm = Algorithm::PoolingAvg;
        poolingAttrs.exclude_pad = avgPoolOpBase->get_exclude_pad();
        poolingAttrs.rounding = avgPoolOpBase->get_rounding_type();
        get_attributes(poolingAttrs.kernel, avgPoolOpBase->get_kernel());
        get_attributes(poolingAttrs.stride, avgPoolOpBase->get_strides());
        if (auto avgPoolV16 = ov::as_type_ptr<const ov::op::v16::AvgPool>(op)) {
            get_attributes(poolingAttrs.dilation, avgPoolV16->get_dilations());
        } else {
            poolingAttrs.dilation.resize(poolingAttrs.kernel.size(), 1);
        }
        get_attributes(poolingAttrs.data_pad_begin, avgPoolOpBase->get_pads_begin());
        get_attributes(poolingAttrs.data_pad_end, avgPoolOpBase->get_pads_end());
        poolingAttrs.auto_pad =
            (any_of(avgPoolOpBase->get_auto_pad(), ov::op::PadType::SAME_LOWER, ov::op::PadType::SAME_UPPER));
    }
    poolingAttrs.algorithm = algorithm;
}

std::vector<memory::format_tag> Pooling::getAvailableFormatsForDims(const Shape& dims) const {
    switch (dims.getRank()) {
    case 0:
    case 1:
        return {memory::format_tag::x};
    case 2:
        return {memory::format_tag::nc};
    case 3:
        return {memory::format_tag::nCw8c,
                memory::format_tag::nCw16c,
                memory::format_tag::nwc,
                memory::format_tag::ncw};
    case 4:
        return {memory::format_tag::nChw8c,
                memory::format_tag::nChw16c,
                memory::format_tag::nhwc,
                memory::format_tag::nchw};
    case 5:
        return {memory::format_tag::nCdhw8c,
                memory::format_tag::nCdhw16c,
                memory::format_tag::ndhwc,
                memory::format_tag::ncdhw};
    default:
        return {memory::format_tag::any};
    }
}

void Pooling::initEffectiveAttributes(const Shape& inShape, const Shape& outShape) {
    poolingAttrs.effective_pad_begin = poolingAttrs.data_pad_begin;
    poolingAttrs.effective_pad_end.resize(poolingAttrs.data_pad_end.size());
    poolingAttrs.effective_dilation.resize(poolingAttrs.dilation.size(), 0);

    const auto& inDims = inShape.getStaticDims();
    const auto& outDims = outShape.getStaticDims();

    for (size_t i = 0; i < poolingAttrs.effective_pad_end.size(); i++) {
        auto krn = static_cast<int>(poolingAttrs.kernel[i]);
        auto dil = static_cast<int>(poolingAttrs.dilation[i]);
        auto src = static_cast<int>(inDims[2 + i]);
        auto dst = static_cast<int>(outDims[2 + i]);

        poolingAttrs.effective_pad_end[i] =
            (dst - 1) * poolingAttrs.stride[i] - (src - (1 + (krn - 1) * dil) + poolingAttrs.data_pad_begin[i]);
        poolingAttrs.effective_dilation[i] = dil - 1;
    }
}

Shape Pooling::getInputShapeForSelection() const {
    const auto& parentShape = getInputShapeAtPort(0);
    if (!isDynamicNode()) {
        return parentShape;
    }
    const auto dummyShape = MemoryDescUtils::makeDummyShape(parentShape);
    const auto& origDims = parentShape.getDims();
    const auto& origMaxDims = parentShape.getMaxDims();

    auto inDims = dummyShape.getStaticDims();
    for (size_t i = 0; i < inDims.size() - 2; i++) {
        if (origDims[i + 2] == Shape::UNDEFINED_DIM) {
            inDims[i + 2] = std::min<Dim>(origMaxDims[i + 2], std::max<Dim>(inDims[i + 2], poolingAttrs.kernel[i]));
        }
    }
    return Shape(inDims);
}

#if defined(OV_CPU_WITH_ACL)
bool Pooling::isSupportedByAcl(const Shape& srcShape,
                              const ov::element::Type& srcPrecision,
                              const ov::element::Type& dstPrecision) const {
    const auto& childShape = getOutputShapeAtPort(0);
    // WA: we may specify any layout here (NCHW or NHWC) since both are supported by ACL
    arm_compute::DataLayout dataLayout =
        (srcShape.getDims().size() == 5) ? arm_compute::DataLayout::NDHWC : arm_compute::DataLayout::NCHW;
    arm_compute::TensorInfo srcTensorInfo =
        arm_compute::TensorInfo(shapeCast(srcShape.getDims()),
                                1,
                                convertToQuantizedType(precisionToAclDataType(srcPrecision)),
                                dataLayout);
    arm_compute::TensorInfo dstTensorInfo = arm_compute::TensorInfo(
        shapeCast(isDynamicNode() ? MemoryDescUtils::makeDummyShape(childShape).getDims() : childShape.getDims()),
        1,
        convertToQuantizedType(precisionToAclDataType(dstPrecision)),
        dataLayout);
    arm_compute::Pooling3dLayerInfo pool3d_info;
    arm_compute::PoolingLayerInfo pool_info;
    VectorDims indDims;
    if (getOriginalOutputsNumber() > 1) {
        if (isDynamicNode()) {
            indDims = MemoryDescUtils::makeDummyShape(getOutputShapeAtPort(1)).getDims();
        } else {
            indDims = getOutputShapeAtPort(1).getDims();
        }
    }

    bool supported = AclPoolingExecutor::isSupported(srcTensorInfo,
                                                     dstTensorInfo,
                                                     poolingAttrs,
                                                     srcShape.getDims().size(),
                                                     getOriginalOutputsNumber(),
                                                     dataLayout,
                                                     &indDims,
                                                     &pool_info,
                                                     &pool3d_info,
                                                     isDynamicNode());
    // FIXME: 5D tensors case is not assigned to ACL because there is no way to check layout here
    // NEPooling3dLayer supports NDHWC only
    if (srcShape.getDims().size() == 5) {
        supported = false;
        DEBUG_LOG("FIXME: 5D tensors case is not assigned to ACL because there is no way to check layout in "
                  "getSupportedDescriptors()");
    }
    return supported;
}
#endif

void Pooling::getSupportedDescriptors() {
    if (!descs.empty()) {
        return;
    }

    CPU_NODE_ASSERT(getParentEdges().size() == 1, "Incorrect number of input edges");
    CPU_NODE_ASSERT(!getChildEdges().empty(), "Incorrect number of output edges");

    ov::element::Type inputPrecision = getOriginalInputPrecisionAtPort(0);
    ov::element::Type outputPrecision = getOriginalOutputPrecisionAtPort(0);

    const auto& parentShape = getInputShapeAtPort(0);
    const auto& childShape = getOutputShapeAtPort(0);
    const size_t inputRank = getInputShapeAtPort(0).getRank();

    inShape = getInputShapeForSelection();

#if defined(OV_CPU_WITH_ACL)
    if (needsF32AvgPool(poolingAttrs, inputPrecision)) {
        // Use the original ACL padding for include-pad CEIL_TORCH. oneDNN's effective right/bottom
        // padding can extend the last window's divisor beyond the actual padded input.
        if (poolingAttrs.rounding == op::RoundingType::CEIL_TORCH && !poolingAttrs.exclude_pad) {
            // ACL implements CEIL, not CEIL_TORCH. For dynamic shapes, require each last window to start
            // inside the input plus begin padding for any concrete input size.
            const bool hasStableRounding =
                !isDynamicNode() || (!poolingAttrs.auto_pad &&
                                     poolingAttrs.data_pad_end[0] <= poolingAttrs.kernel[0] - poolingAttrs.stride[0] &&
                                     poolingAttrs.data_pad_end[1] <= poolingAttrs.kernel[1] - poolingAttrs.stride[1]);
            useACL = hasStableRounding && isSupportedByAcl(inShape, inputPrecision, outputPrecision) &&
                     isSupportedByAcl(inShape, ov::element::f32, ov::element::f32);
            // Do not configure ACL on a dummy shape when its CEIL output can differ at runtime.
            // The FP32 reference path uses the actual output shape and retains the original padding.
            useCeilTorchReference = !useACL;
        }
        // oneDNN can also dispatch to ACL. Use FP32 descriptors so that even that path accumulates in FP32.
        // The graph inserts any required reorders around this node; the model's inference hint is unchanged.
        inputPrecision = ov::element::f32;
        outputPrecision = ov::element::f32;
        // AvgPool-16 may leave the default dilations unspecified; oneDNN needs a value for each axis.
        if (!useACL && poolingAttrs.dilation.empty()) {
            poolingAttrs.dilation.resize(poolingAttrs.kernel.size(), 1);
        }
        if (useCeilTorchReference) {
            return;
        }
    } else {
        useACL = isSupportedByAcl(inShape,
                                  inputPrecision,
                                  fusedWith.empty() ? outputPrecision
                                                    : fusedWith.back()->getOriginalOutputPrecisionAtPort(0));
    }
#endif
    if (useACL) {
        return;
    }

    // WA: LPT transformation has WA which allows average pooling has I8/U8 output precision instead of FP32,
    // so we explicitly set output precision as FP32
    if (none_of(outputPrecision, ov::element::i8, ov::element::bf16, ov::element::f16)) {
        if (getAlgorithm() == Algorithm::PoolingMax) {
            // oneDNN supports only equal precisions for input and output
            outputPrecision = inputPrecision;
        } else if (getAlgorithm() == Algorithm::PoolingAvg) {
            outputPrecision = ov::element::f32;
        }
    }
    if (any_of(inputPrecision, ov::element::bf16, ov::element::f16)) {
        outputPrecision = inputPrecision;
    }

    if (!fusedWith.empty()) {
        outputPrecision = fusedWith.back()->getOriginalOutputPrecisionAtPort(0);
    }

    auto inputDataType = DnnlExtensionUtils::ElementTypeToDataType(inputPrecision);
    auto outputDataType = DnnlExtensionUtils::ElementTypeToDataType(outputPrecision);

    CPU_NODE_ASSERT((inputRank >= 3) && (inputRank <= 5),
                    "Unsupported mode. Only 3D, 4D and 5D blobs are supported as input.");

    initEffectiveAttributes(inShape, MemoryDescUtils::makeDummyShape(childShape));

    if (any_of(inputPrecision, ov::element::i8, ov::element::u8)) {
        //  We have to extend i8i8_pooling_fwd_t from oneDNN to support BF16 output data type
        if (any_of(outputDataType, memory::data_type::bf16, memory::data_type::f16)) {
            outputDataType = memory::data_type::f32;
        }
        // i8 layers supports only ndhwc and nhwc layouts
        auto [in_candidate, out_candidate] = [&]() {
            std::shared_ptr<DnnlBlockedMemoryDesc> in_candidate;
            std::shared_ptr<DnnlBlockedMemoryDesc> out_candidate;
            if (inputRank == 3) {
                in_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(parentShape, inputDataType, memory::format_tag::nwc);
                out_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(childShape, outputDataType, memory::format_tag::nwc);
            } else if (inputRank == 4) {
                in_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(parentShape, inputDataType, memory::format_tag::nhwc);
                out_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(childShape, outputDataType, memory::format_tag::nhwc);
            } else {
                in_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(parentShape, inputDataType, memory::format_tag::ndhwc);
                out_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(childShape, outputDataType, memory::format_tag::ndhwc);
            }
            return std::make_pair(in_candidate, out_candidate);
        }();
        createDescriptor({in_candidate}, {out_candidate});
    } else if ((any_of(inputRank, 3U, 4U, 5U)) && parentShape.getDims()[1] == 1) {
        // WA. We should force planar layout since it provides better performance
        auto [in_candidate, out_candidate] = [&]() {
            std::shared_ptr<DnnlBlockedMemoryDesc> in_candidate;
            std::shared_ptr<DnnlBlockedMemoryDesc> out_candidate;
            if (inputRank == 3) {
                in_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(parentShape, inputDataType, memory::format_tag::ncw);
                out_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(childShape, outputDataType, memory::format_tag::ncw);
            } else if (inputRank == 4) {
                in_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(parentShape, inputDataType, memory::format_tag::nchw);
                out_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(childShape, outputDataType, memory::format_tag::nchw);
            } else {
                in_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(parentShape, inputDataType, memory::format_tag::ncdhw);
                out_candidate =
                    std::make_shared<DnnlBlockedMemoryDesc>(childShape, outputDataType, memory::format_tag::ncdhw);
            }
            return std::make_pair(in_candidate, out_candidate);
        }();
        createDescriptor({in_candidate}, {out_candidate});
    } else {
        if (none_of(inputDataType, memory::data_type::bf16, memory::data_type::f16)) {
            inputDataType = memory::data_type::f32;
            outputDataType = memory::data_type::f32;
        }
        // It doesn't support any format
        for (auto format : getAvailableFormatsForDims(getInputShapeAtPort(0))) {
            const auto in_candidate = std::make_shared<DnnlBlockedMemoryDesc>(parentShape, inputDataType, format);
            const auto out_candidate = std::make_shared<DnnlBlockedMemoryDesc>(childShape, outputDataType, format);
            createDescriptor({in_candidate}, {out_candidate});
        }
    }
}

void Pooling::prepareParams() {
#if defined(OV_CPU_WITH_ACL)
    if (useCeilTorchReference) {
        if (isDynamicNode() && poolingAttrs.auto_pad) {
            poolingAttrs.data_pad_begin = shapeInference->get_pads_begin();
            poolingAttrs.data_pad_end = shapeInference->get_pads_end();
        }
        return;
    }
#endif

    auto* selected_pd = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected_pd, "did not set preferable primitive descriptor");

    AttrPtr attr;
    if (isDynamicNode()) {
        if (!pAttr) {
            pAttr = initPrimitiveAttr();
        }
        attr = pAttr;
    } else {
        attr = initPrimitiveAttr();
    }
    if (isDynamicNode()) {
        if (poolingAttrs.auto_pad) {
            poolingAttrs.data_pad_begin = shapeInference->get_pads_begin();
            poolingAttrs.data_pad_end = shapeInference->get_pads_end();
        }
    }
    poolingAttrs.postOps = getPostOps(fusedWith, ov::element::dynamic);

    if (useACL) {
        auto dstMemPtr = getDstMemoryAtPort(0);
        auto srcMemPtr = getSrcMemoryAtPort(0);
        CPU_NODE_ASSERT(dstMemPtr && dstMemPtr->isDefined(), "Destination memory is undefined.");
        CPU_NODE_ASSERT(srcMemPtr && srcMemPtr->isDefined(), "Input memory is undefined.");

        std::vector<MemoryDescPtr> srcMemoryDescs;
        for (size_t i = 0; i < getOriginalInputsNumber(); i++) {
            srcMemoryDescs.push_back(getSrcMemoryAtPort(i)->getDescPtr());
        }
        std::vector<MemoryDescPtr> dstMemoryDescs;
        for (size_t i = 0; i < getOriginalOutputsNumber(); i++) {
            dstMemoryDescs.push_back(getDstMemoryAtPort(i)->getDescPtr());
        }

        execPtr = selected_pd->getExecutorFactoryAs<PoolingExecutorFactory>()->makeExecutor(poolingAttrs,
                                                                                            srcMemoryDescs,
                                                                                            dstMemoryDescs,
                                                                                            *attr);
        selected_pd->setImplementationType(execPtr->getImplType());
    } else {
        auto inDesc = getParentEdgeAt(0)->getMemory().getDescWithType<DnnlMemoryDesc>();
        auto outDesc = getChildEdgeAt(0)->getMemory().getDescWithType<DnnlMemoryDesc>();

        if (isDynamicNode()) {
            initEffectiveAttributes(inDesc->getShape(), outDesc->getShape());
        }

        dnnl::algorithm alg = getPoolingAlgorithm();
        PoolingKey key = {inDesc,
                          outDesc,
                          poolingAttrs.stride,
                          poolingAttrs.kernel,
                          poolingAttrs.effective_pad_begin,
                          poolingAttrs.effective_pad_end,
                          poolingAttrs.effective_dilation,
                          poolingAttrs.data_pad_end,
                          *attr,
                          alg,
                          selected_pd->getImplementationType()};
        auto engine = getEngine();
        auto builder = [&engine](const PoolingKey& key) -> executorPtr {
            auto prim_desc = createDescriptorHelper(engine,
                                                    key.inp->getDnnlDesc(),
                                                    key.out->getDnnlDesc(),
                                                    key.alg,
                                                    key.stride,
                                                    key.kernel,
                                                    key.effective_pad_begin,
                                                    key.effective_pad_end,
                                                    key.effective_dilation,
                                                    key.attr);

            auto first_desc = dnnl::pooling_forward::primitive_desc(prim_desc.get());
            const bool found = DnnlExtensionUtils::find_implementation(prim_desc, key.implType);

            if (found) {
                return std::make_shared<DnnlExecutorLegacy>(prim_desc);
            }

            // use the first available
            return std::make_shared<DnnlExecutorLegacy>(first_desc);
        };

        auto cache = context->getParamsCache();
        auto result = cache->getOrCreate(key, builder);

        dnnlExecPtr = result.first;

        CPU_NODE_ASSERT(dnnlExecPtr, "Primitive descriptor was not found.");

        auto scratchpadMem = getScratchPadMem(dnnlExecPtr->getScratchPadDesc());
        primArgs[DNNL_ARG_SCRATCHPAD] = scratchpadMem->getPrimitive();
        primArgs[DNNL_ARG_SRC] = getSrcMemoryAtPort(0)->getPrimitive();
        primArgs[DNNL_ARG_DST] = getDstMemoryAtPort(0)->getPrimitive();

        Node::appendPostOpArgs(*attr, primArgs, postOpsArgs);

#ifdef CPU_DEBUG_CAPS
        const auto* pd = dnnlExecPtr->getPrimitiveDesc();
        DEBUG_LOG("verbose##", getName(), "##", DnnlExtensionUtils::query_pd_info(pd), "\n");
#endif
    }
}

void Pooling::execute(const dnnl::stream& strm) {
#if defined(OV_CPU_WITH_ACL)
    if (useCeilTorchReference) {
        executeCeilTorchReference();
        return;
    }
#endif
    if (dnnlExecPtr) {
        dnnlExecPtr->exec(primArgs, strm);
    } else if (execPtr) {
        std::vector<MemoryCPtr> srcMemory;
        for (size_t i = 0; i < getOriginalInputsNumber(); i++) {
            srcMemory.push_back(getSrcMemoryAtPort(i));
        }
        std::vector<MemoryPtr> dstMemory;
        for (size_t i = 0; i < getOriginalOutputsNumber(); i++) {
            dstMemory.push_back(getDstMemoryAtPort(i));
        }

        execPtr->exec(srcMemory, dstMemory, postOpsArgs);
    } else {
        CPU_NODE_THROW("doesn't have an initialized executor");
    }
}

#if defined(OV_CPU_WITH_ACL)
void Pooling::executeCeilTorchReference() {
    const auto& in = getSrcMemoryAtPort(0)->getStaticDims();
    const auto& out = getDstMemoryAtPort(0)->getStaticDims();
    const auto* src = getSrcDataAtPortAs<const float>(0);
    auto* dst = getDstDataAtPortAs<float>(0);
    const auto& cpuParallel = context->getCpuParallel();

    cpuParallel->parallel_for3d(out[0], out[1], out[2], [&](size_t n, size_t c, size_t h) {
        const auto y = getAvgPoolWindow(poolingAttrs, 0, h, in[2]);
        const auto channel = n * out[1] + c;
        const auto* srcPlane = src + channel * in[2] * in[3];
        auto* dstRow = dst + (channel * out[2] + h) * out[3];
        for (size_t w = 0; w < out[3]; ++w) {
            const auto x = getAvgPoolWindow(poolingAttrs, 1, w, in[3]);
            float sum = 0;
            for (auto ky = y.begin; ky < y.end; ++ky) {
                const auto* srcRow = srcPlane + (y.start + ky * poolingAttrs.dilation[0]) * in[3];
                for (auto kx = x.begin; kx < x.end; ++kx) {
                    sum += srcRow[x.start + kx * poolingAttrs.dilation[1]];
                }
            }
            // Include taps in the explicit padded extent, not the implicit extension used for ceil rounding.
            const auto divisor = static_cast<float>(y.divisor) * static_cast<float>(x.divisor);
            dstRow[w] = divisor != 0 ? sum / divisor : 0.F;
        }
    });
}
#endif

void Pooling::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool Pooling::created() const {
    return getType() == Type::Pooling;
}

bool Pooling::canFuse(const NodePtr& node) const {
    // The oneDNN reference pooling applies a FakeQuantize fused into an average pooling twice, so the FakeQuantize
    // stays a separate node when the pooling runs on it. A dilated pooling always does, because the x64 jit pooling
    // does not support dilation.
    if (std::any_of(poolingAttrs.dilation.begin(), poolingAttrs.dilation.end(), [](const ptrdiff_t d) {
            return d != 1;
        })) {
        return false;
    }
#if defined(OV_CPU_WITH_ACL)
    // Keep FakeQuantize separate when promoting AvgPool or when the ACL executor cannot handle the fused node.
    const auto srcPrecision = getOriginalInputPrecisionAtPort(0);
    if (needsF32AvgPool(poolingAttrs, srcPrecision) ||
        !isSupportedByAcl(getInputShapeForSelection(), srcPrecision, node->getOriginalOutputPrecisionAtPort(0))) {
        return false;
    }
    // ACL int8 pooling takes a single destination scale and zero point, so only a per-tensor FakeQuantize whose
    // output scale/shift folds into them can be fused (see AclPoolingExecutor::init).
    if (const auto* fq = dynamic_cast<const FakeQuantize*>(node.get())) {
        if (fq->getBroadcastingPolicy() != FakeQuantize::BroadcastingPolicy::PerTensor ||
            !canFoldFakeQuantizeOutputShift(fq->getOutputScale(), fq->getOutputShift())) {
            return false;
        }
    }
#endif
    return node->getType() == Type::FakeQuantize && node->getAlgorithm() != Algorithm::FQBinarization;
}

dnnl::algorithm Pooling::getPoolingAlgorithm() const {
    if (algorithm == Algorithm::PoolingAvg) {
        bool not_zero_l = false;
        for (auto lr : poolingAttrs.data_pad_begin) {
            if (lr) {
                not_zero_l = true;
                break;
            }
        }
        bool not_zero_r = false;
        for (auto pr : poolingAttrs.data_pad_end) {
            if (pr) {
                not_zero_r = true;
                break;
            }
        }
        if (!poolingAttrs.exclude_pad && (not_zero_l || not_zero_r)) {
            return dnnl::algorithm::pooling_avg_include_padding;
        }
        return dnnl::algorithm::pooling_avg_exclude_padding;
    }
    if (algorithm == Algorithm::PoolingMax) {
        return dnnl::algorithm::pooling_max;
    }
    return dnnl::algorithm::undef;
}

dnnl::pooling_forward::primitive_desc Pooling::createDescriptorInternal(const dnnl::memory::desc& in_candidate,
                                                                        const dnnl::memory::desc& out_candidate,
                                                                        const dnnl::algorithm alg) {
    auto attr = initPrimitiveAttr();

    return createDescriptorHelper(getEngine(),
                                  in_candidate,
                                  out_candidate,
                                  alg,
                                  poolingAttrs.stride,
                                  poolingAttrs.kernel,
                                  poolingAttrs.effective_pad_begin,
                                  poolingAttrs.effective_pad_end,
                                  poolingAttrs.effective_dilation,
                                  *attr);
}

void Pooling::createDescriptor(const std::vector<MemoryDescPtr>& inputDesc,
                               const std::vector<MemoryDescPtr>& outputDesc) {
    auto inDesc = inputDesc[0]->isDefined() ? inputDesc[0] : inputDesc[0]->cloneWithNewDims(inShape.getStaticDims());
    auto dnnlInDesc = MemoryDescUtils::convertToDnnlMemoryDesc(inDesc);
    auto in_candidate = dnnlInDesc->getDnnlDesc();

    auto outDesc = outputDesc[0];
    if (!outDesc->isDefined()) {
        auto outDims = shapeInferGeneric({Shape(inDesc->getShape().getStaticDims())});
        outDesc = outDesc->cloneWithNewDims(outDims[0]);
        if (poolingAttrs.auto_pad) {
            poolingAttrs.data_pad_begin = shapeInference->get_pads_begin();
            poolingAttrs.data_pad_end = shapeInference->get_pads_end();
        }
        initEffectiveAttributes(inDesc->getShape(), outDesc->getShape());
    }
    auto dnnlOutDesc = MemoryDescUtils::convertToDnnlBlockedMemoryDesc(*outDesc);
    const auto& out_candidate = dnnlOutDesc.getDnnlDesc();

    auto desc = createDescriptorInternal(in_candidate, out_candidate, getPoolingAlgorithm());

    if (desc) {
        descs.emplace_back(desc);
    }
}

void Pooling::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

#if defined(OV_CPU_WITH_ACL)
    if (useCeilTorchReference) {
        addSupportedPrimDesc({{LayoutType::ncsp, ov::element::f32, false, -1}},
                             {{LayoutType::ncsp, ov::element::f32, false, -1}},
                             impl_desc_type::ref_any);
        return;
    }
#endif

    if (useACL) {
#if defined(OV_CPU_WITH_ACL)
        const bool promoteAvgPool = needsF32AvgPool(poolingAttrs, getOriginalInputPrecisionAtPort(0));
#else
        constexpr bool promoteAvgPool = false;
#endif
        const auto& creatorsMap = BlockedDescCreator::getCommonCreators();
        auto pushDesc = [&](LayoutType format) {
            NodeConfig config;
            config.inConfs.resize(getParentEdges().size());
            config.outConfs.resize(getOriginalOutputsNumber());

            std::vector<MemoryDescPtr> srcMemoryDescs;
            for (size_t i = 0; i < config.inConfs.size(); i++) {
                const auto inputPrecision = promoteAvgPool ? ov::element::f32 : getOriginalInputPrecisionAtPort(i);
                config.inConfs[i].setMemDesc(
                    creatorsMap.at(format)->createSharedDesc(inputPrecision, getInputShapeAtPort(i)));
                srcMemoryDescs.push_back(config.inConfs[i].getMemDesc());
            }
            std::vector<MemoryDescPtr> dstMemoryDescs;
            for (size_t i = 0; i < config.outConfs.size(); i++) {
                auto outputPrecision = (i == 0 && !fusedWith.empty())
                                           ? fusedWith.back()->getOriginalOutputPrecisionAtPort(0)
                                           : getOriginalOutputPrecisionAtPort(i);
                if (promoteAvgPool) {
                    outputPrecision = ov::element::f32;
                }
                config.outConfs[i].setMemDesc(
                    creatorsMap.at(format)->createSharedDesc(outputPrecision, getOutputShapeAtPort(i)));
                dstMemoryDescs.push_back(config.outConfs[i].getMemDesc());
            }

            auto factory =
                std::make_shared<PoolingExecutorFactory>(poolingAttrs,
                                                         srcMemoryDescs,
                                                         dstMemoryDescs,
                                                         std::make_shared<ExecutorContext>(context, getImplPriority()));
            supportedPrimitiveDescriptors.emplace_back(config, impl_desc_type::undef, factory);
        };

        pushDesc(LayoutType::ncsp);
        pushDesc(LayoutType::nspc);

        return;
    }

    auto addSupportedPrimitiveDescriptor = [&](const dnnl::primitive_desc& prim_desc) {
        std::vector<PortConfig> inConfs;
        std::vector<PortConfig> outConfs;
        const int inPlaceOutPort = canBeInPlace() ? 0 : -1;

        for (size_t i = 0; i < descInputNumbers(); i++) {
            auto desc = getSrcMemDesc(prim_desc, i);
            inConfs.emplace_back(desc);
        }

        for (size_t i = 0; i < descOutputNumbers(); i++) {
            auto desc = getDstMemDesc(prim_desc, i);
            // PortConfig in{desc, inPlaceOutPort};
            outConfs.emplace_back(desc, BlockedMemoryDesc::FULL_MASK, inPlaceOutPort);
        }

        // CPU plugin doesn't support second output of MaxPool-8, but anyway we should have out config for second port
        // as stub
        if (isNotMaxPool1) {
            const auto& creatorsMap = BlockedDescCreator::getCommonCreators();
            const auto outputPrecision = outConfs.front().getMemDesc()->getPrecision();
            auto desc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(outputPrecision, getOutputShapeAtPort(1));

            outConfs.emplace_back(desc);
        }

        const NodeConfig config(inConfs, outConfs);
        const impl_desc_type impl_type = parse_impl_name(prim_desc.impl_info_str());

        supportedPrimitiveDescriptors.emplace_back(config, impl_type);
    };
#ifdef CPU_DEBUG_CAPS
    {
        if (!customImplPriorities.empty()) {
            DEBUG_LOG("#",
                      getName(),
                      " customImplPriorities [",
                      0,
                      "/",
                      customImplPriorities.size(),
                      "]: ",
                      impl_type_to_string(customImplPriorities[0]));
        }
    }
#endif
    for (auto& desc : descs) {
        auto first_desc = dnnl::primitive_desc(DnnlExtensionUtils::clone_primitive_desc(desc.get()));
        const bool first_match = customImplPriorities.empty();
        DEBUG_LOG("#",
                  getName(),
                  ", itpd.impl_info_str(): ",
                  desc.impl_info_str(),
                  ", parsed imp_type: ",
                  impl_type_to_string(parse_impl_name(desc.impl_info_str())),
                  ", first_match: ",
                  first_match ? "true" : "false");
        DnnlExtensionUtils::for_each_implementation(
            desc,
            first_match,
            [&](impl_desc_type implType) {
                return contains(getImplPriority(), implType);
            },
            [&](dnnl::primitive_desc& desc) {
                addSupportedPrimitiveDescriptor(desc);
            });

        // fallback. if none of the primitive types is present in the priority list just add first implementation
        // @todo this fallback is not necessary if primitive priority list is filled correctly
        if (supportedPrimitiveDescriptors.empty()) {
            addSupportedPrimitiveDescriptor(first_desc);
        }
    }
}

void Pooling::initDescriptor(const NodeConfig& config) {
    if (useACL) {
        return;
    }

    Node::initDescriptor(config);
}

Node::AttrPtr Pooling::initPrimitiveAttr() {
    auto attr = std::make_shared<dnnl::primitive_attr>(dnnl::primitive_attr());

    setPostOps(*attr);

    (*attr).set_scratchpad_mode(dnnl::scratchpad_mode::user);

    return attr;
}

void Pooling::setPostOps(dnnl::primitive_attr& attr) {
    dnnl::post_ops ops;

    for (auto& node : fusedWith) {
        int channelAxis = 1;

        auto* fakeQuantizeNode = dynamic_cast<FakeQuantize*>(node.get());
        if (fakeQuantizeNode) {
            fakeQuantizeNode->appendPostOps(ops, {}, postOpsArgs, channelAxis);
            continue;
        }

        CPU_NODE_THROW("Fusing of ",
                       NameFromType(node->getType()),
                       " operation to ",
                       NameFromType(this->getType()),
                       " node is not implemented");
    }

    attr.set_post_ops(ops);
}

}  // namespace ov::intel_cpu::node
