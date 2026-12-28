// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pooling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "fake_quantize.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "node.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/executors/dnnl/dnnl_pooling.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_factory.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/pooling.hpp"
#include "nodes/node_config.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/op/util/max_pool_base.hpp"
#include "post_ops.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

#if defined(OV_CPU_WITH_ACL)
#    include <arm_compute/core/CoreTypes.h>
#    include <arm_compute/core/TensorInfo.h>
#    include <arm_compute/core/Types.h>

#    include "nodes/executors/acl/acl_pooling.hpp"
#    include "nodes/executors/acl/acl_utils.hpp"
#    include "nodes/executors/common/common_utils.hpp"
#endif

namespace ov::intel_cpu::node {

Shape Pooling::selectionInput() const {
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
bool Pooling::supportsAclProposal(const Shape& srcShape,
                                  const ov::element::Type& srcPrecision,
                                  const ov::element::Type& dstPrecision) const {
    const auto& childShape = outputShapes[0];
    const bool dynamic = isDynamicNode();
    // WA: we may specify any layout here (NCHW or NHWC) since both are supported by ACL
    arm_compute::DataLayout dataLayout =
        (srcShape.getDims().size() == 5) ? arm_compute::DataLayout::NDHWC : arm_compute::DataLayout::NCHW;
    arm_compute::TensorInfo srcTensorInfo =
        arm_compute::TensorInfo(shapeCast(srcShape.getDims()),
                                1,
                                convertToQuantizedType(precisionToAclDataType(srcPrecision)),
                                dataLayout);
    arm_compute::TensorInfo dstTensorInfo = arm_compute::TensorInfo(
        shapeCast(dynamic ? MemoryDescUtils::makeDummyShape(childShape).getDims() : childShape.getDims()),
        1,
        convertToQuantizedType(precisionToAclDataType(dstPrecision)),
        dataLayout);
    arm_compute::Pooling3dLayerInfo pool3d_info;
    arm_compute::PoolingLayerInfo pool_info;
    VectorDims indDims;
    if (outputShapes.size() > 1) {
        if (dynamic) {
            indDims = MemoryDescUtils::makeDummyShape(outputShapes[1]).getDims();
        } else {
            indDims = outputShapes[1].getDims();
        }
    }

    bool supported = AclPoolingExecutor::isSupported(srcTensorInfo,
                                                     dstTensorInfo,
                                                     poolingAttrs,
                                                     srcShape.getDims().size(),
                                                     outputShapes.size(),
                                                     dataLayout,
                                                     &indDims,
                                                     &pool_info,
                                                     &pool3d_info,
                                                     dynamic);
    // FIXME: 5D tensors case is not assigned to ACL because there is no way to check layout here
    // NEPooling3dLayer supports NDHWC only
    if (srcShape.getDims().size() == 5) {
        supported = false;
        DEBUG_LOG("FIXME: 5D tensors case is not assigned to ACL because there is no way to check layout in "
                  "getSupportedDescriptors()");
    }
    return supported;
}

Pooling::PoolingDescriptor Pooling::blockedProposal(LayoutType layout,
                                                    ov::element::Type src,
                                                    ov::element::Type dst,
                                                    impl_desc_type requested) const {
    const auto& creator = BlockedDescCreator::getCommonCreators().at(layout);
    NodeConfig config;
    config.inConfs.emplace_back(creator->createSharedDesc(src, getInputShapeAtPort(0)));
    for (size_t i = 0; i < outputShapes.size(); ++i) {
        config.outConfs.emplace_back(
            creator->createSharedDesc(i == 0 ? dst : getOriginalOutputPrecisions()[i], outputShapes[i]));
    }
    return {std::move(config), requested};
}

bool Pooling::promoteAvgPool(const PoolingAttrs& attrs, const ov::element::Type& srcPrecision) {
    // ACL CPU pooling ignores fp_mixed_precision and sums FP16 in FP16. Promote large 2D windows;
    // keep the existing small-window paths (up to the common 3x3 window area).
    constexpr ptrdiff_t smallWindowArea = 9;
    return attrs.algorithm == Algorithm::PoolingAvg && srcPrecision == ov::element::f16 && attrs.kernel.size() == 2 &&
           attrs.kernel[0] > 0 && attrs.kernel[1] > 0 && attrs.kernel[0] > smallWindowArea / attrs.kernel[1];
}
#endif

bool Pooling::supportsPoolingIndicesKernel([[maybe_unused]] const ov::Shape& kernel) {
#if defined(OV_CPU_WITH_ACL)
    return kernel == ov::Shape{2, 2};
#else
    return true;
#endif
}

bool Pooling::canFusePooling([[maybe_unused]] ov::element::Type dstType,
                             [[maybe_unused]] bool perTensor,
                             [[maybe_unused]] const std::vector<float>& outputScale,
                             [[maybe_unused]] const std::vector<float>& outputShift) const {
    // Dilated pooling is not supported by the x64 JIT; its oneDNN reference path applies AvgPool FQ twice.
    const bool unitDilation = std::all_of(poolingAttrs.dilation.begin(), poolingAttrs.dilation.end(), [](ptrdiff_t d) {
        return d == 1;
    });
#if defined(OV_CPU_WITH_ACL)
    const auto srcPrecision = getOriginalInputPrecisionAtPort(0);
    return unitDilation && !promoteAvgPool(poolingAttrs, srcPrecision) &&
           supportsAclProposal(selectionInput(), srcPrecision, dstType) && perTensor &&
           canFoldFakeQuantizeOutputShift(outputScale, outputShift);
#else
    return unitDilation;
#endif
}

std::vector<Pooling::PoolingDescriptor> Pooling::discoverPoolingDescriptors() {
    const auto dummyInput = selectionInput();
    auto src = getOriginalInputPrecisionAtPort(0);
    auto dst = getOriginalOutputPrecisions().front();
    const auto fusedPrecision =
        fusedWith.empty() ? ov::element::dynamic : fusedWith.back()->getOriginalOutputPrecisionAtPort(0);
#if defined(OV_CPU_WITH_ACL)
    const auto aclProposals = [this](ov::element::Type srcType, ov::element::Type dstType) {
        return std::vector<PoolingDescriptor>{
            blockedProposal(LayoutType::ncsp, srcType, dstType, impl_desc_type::undef),
            blockedProposal(LayoutType::nspc, srcType, dstType, impl_desc_type::undef)};
    };
    const auto& attrs = poolingAttrs;
    if (promoteAvgPool(attrs, src)) {
        if (attrs.rounding == op::RoundingType::CEIL_TORCH && !attrs.exclude_pad) {
            // Direct ACL implements CEIL. A dynamic shape needs the guarantee for every concrete input;
            // validation with only a dummy shape could give a different divisor at runtime.
            const bool stable =
                !isDynamicNode() || (!attrs.auto_pad && attrs.data_pad_end[0] <= attrs.kernel[0] - attrs.stride[0] &&
                                     attrs.data_pad_end[1] <= attrs.kernel[1] - attrs.stride[1]);
            if (stable && supportsAclProposal(dummyInput, src, dst) &&
                supportsAclProposal(dummyInput, ov::element::f32, ov::element::f32)) {
                return aclProposals(ov::element::f32, ov::element::f32);
            }
            return {blockedProposal(LayoutType::ncsp, ov::element::f32, ov::element::f32, impl_desc_type::ref_any)};
        }
        // oneDNN may itself select ACL. Negotiating FP32 here also protects that path.
        src = dst = ov::element::f32;
    } else if (const auto aclDst = fusedPrecision == ov::element::dynamic ? dst : fusedPrecision;
               supportsAclProposal(dummyInput, src, aclDst)) {
        return aclProposals(src, aclDst);
    }
#endif
    return discoverDnnl(dummyInput, src, dst, fusedPrecision);
}

const Pooling::PoolingDescriptor& Pooling::findPoolingDescriptor(const NodeConfig& selected) const {
    const auto samePorts = [](const auto& lhs, const auto& rhs) {
        return lhs.size() == rhs.size() &&
               std::equal(lhs.begin(), lhs.end(), rhs.begin(), [](const auto& a, const auto& b) {
                   return a.getPortDesc() == b.getPortDesc();
               });
    };
    const auto found = std::find_if(poolingDescriptors.begin(), poolingDescriptors.end(), [&](const auto& descriptor) {
        return samePorts(descriptor.config.inConfs, selected.inConfs) &&
               samePorts(descriptor.config.outConfs, selected.outConfs);
    });
    OPENVINO_ASSERT(found != poolingDescriptors.end(), "Lost selected Pooling descriptor identity");
    return *found;
}

bool Pooling::isDnnlDescriptor(const MemoryDesc& src) {
    return src.getType() == MemoryDescType::DnnlBlocked;
}

MemoryDescArgs Pooling::graphDescriptors(const NodeConfig& config) {
    return {{ARG_SRC, config.inConfs.front().getMemDesc()}, {ARG_DST, config.outConfs.front().getMemDesc()}};
}

void Pooling::setEffectiveAttributes(PoolingAttrs& attrs, const Shape& inShape, const Shape& outShape) {
    attrs.effective_pad_begin = attrs.data_pad_begin;
    attrs.effective_pad_end.resize(attrs.data_pad_end.size());
    attrs.effective_dilation.resize(attrs.dilation.size(), 0);

    const auto& inDims = inShape.getStaticDims();
    const auto& outDims = outShape.getStaticDims();

    for (size_t i = 0; i < attrs.effective_pad_end.size(); i++) {
        auto krn = static_cast<int>(attrs.kernel[i]);
        auto dil = static_cast<int>(attrs.dilation[i]);
        auto src = static_cast<int>(inDims[2 + i]);
        auto dst = static_cast<int>(outDims[2 + i]);

        attrs.effective_pad_end[i] =
            (dst - 1) * attrs.stride[i] - (src - (1 + (krn - 1) * dil) + attrs.data_pad_begin[i]);
        attrs.effective_dilation[i] = dil - 1;
    }
}

dnnl::algorithm Pooling::poolingAlgorithm(const PoolingAttrs& attrs) {
    if (attrs.algorithm == Algorithm::PoolingMax) {
        return dnnl::algorithm::pooling_max;
    }
    const auto nonzero = [](const auto& pads) {
        return std::any_of(pads.begin(), pads.end(), [](ptrdiff_t pad) {
            return pad != 0;
        });
    };
    return !attrs.exclude_pad && (nonzero(attrs.data_pad_begin) || nonzero(attrs.data_pad_end))
               ? dnnl::algorithm::pooling_avg_include_padding
               : dnnl::algorithm::pooling_avg_exclude_padding;
}

// Dynamic output descriptors require shape inference and that pass's actual pads.
dnnl::pooling_forward::primitive_desc Pooling::makeDnnlDescriptor(const MemoryDescArgs& descs,
                                                                  const Shape& dummyInput,
                                                                  PoolingAttrs attrs) {
    auto src = descs.at(ARG_SRC);
    if (!src->isDefined()) {
        src = src->cloneWithNewDims(dummyInput.getStaticDims());
    }
    auto dst = descs.at(ARG_DST);
    if (!dst->isDefined()) {
        const auto dstShape = inferPoolingShape(src->getShape(), attrs);
        dst = dst->cloneWithNewDims(dstShape.getStaticDims());
        setEffectiveAttributes(attrs, src->getShape(), dstShape);
    }
    return createDnnlPoolingDescriptor(poolingContext->getEngine(),
                                       MemoryDescUtils::convertToDnnlMemoryDesc(src)->getDnnlDesc(),
                                       MemoryDescUtils::convertToDnnlBlockedMemoryDesc(*dst).getDnnlDesc(),
                                       poolingAlgorithm(attrs),
                                       attrs.stride,
                                       attrs.kernel,
                                       attrs.effective_pad_begin,
                                       attrs.effective_pad_end,
                                       attrs.effective_dilation,
                                       *initPrimitiveAttr());
}

void Pooling::normalizeDilation([[maybe_unused]] PoolingAttrs& attrs) const {
#if defined(OV_CPU_WITH_ACL)
    if (attrs.dilation.empty() && promoteAvgPool(attrs, getOriginalInputPrecisionAtPort(0))) {
        attrs.dilation.resize(attrs.kernel.size(), 1);
    }
#endif
}

PoolingAttrs Pooling::dnnlDiscoveryAttrs(const Shape& dummyInput) const {
    auto result = poolingAttrs;
    normalizeDilation(result);
    setEffectiveAttributes(result, dummyInput, MemoryDescUtils::makeDummyShape(outputShapes.front()));
    return result;
}

std::vector<Pooling::PoolingDescriptor> Pooling::discoverDnnl(const Shape& dummyInput,
                                                              ov::element::Type src,
                                                              ov::element::Type dst,
                                                              ov::element::Type fusedPrecision) {
    if (none_of(dst, ov::element::i8, ov::element::bf16, ov::element::f16)) {
        dst = poolingAttrs.algorithm == Algorithm::PoolingMax ? src : ov::element::f32;
    }
    if (any_of(src, ov::element::bf16, ov::element::f16)) {
        dst = src;
    }
    if (fusedPrecision != ov::element::dynamic) {
        dst = fusedPrecision;
    }

    using Format = dnnl::memory::format_tag;
    using DataType = dnnl::memory::data_type;
    auto srcType = DnnlExtensionUtils::ElementTypeToDataType(src);
    auto dstType = DnnlExtensionUtils::ElementTypeToDataType(dst);
    const auto& inputShape = getInputShapeAtPort(0);
    const auto rank = inputShape.getRank();
    OPENVINO_ASSERT(rank >= 3 && rank <= 5, "Unsupported mode. Only 3D, 4D and 5D blobs are supported as input.");
    static constexpr Format layouts[][4] = {
        {Format::nCw8c, Format::nCw16c, Format::nwc, Format::ncw},
        {Format::nChw8c, Format::nChw16c, Format::nhwc, Format::nchw},
        {Format::nCdhw8c, Format::nCdhw16c, Format::ndhwc, Format::ncdhw},
    };
    const auto& formats = layouts[rank - 3];
    const auto* begin = std::begin(formats);
    const auto* end = std::end(formats);
    if (any_of(src, ov::element::i8, ov::element::u8)) {
        if (any_of(dstType, DataType::bf16, DataType::f16)) {
            dstType = DataType::f32;
        }
        begin += 2;
        end = begin + 1;
    } else if (inputShape.getDims()[1] == 1) {
        begin += 3;
    } else if (none_of(srcType, DataType::bf16, DataType::f16)) {
        srcType = dstType = DataType::f32;
    }

    const auto effective = dnnlDiscoveryAttrs(dummyInput);
    std::vector<PoolingDescriptor> descriptors;
    const auto add = [&](const dnnl::primitive_desc& pd) {
        const auto portDesc = [](const dnnl::memory::desc& desc, const Shape& shape) -> MemoryDescPtr {
            if (shape.isDynamic()) {
                return DnnlExtensionUtils::makeUndefinedDesc(desc, shape);
            }
            return DnnlExtensionUtils::makeDescriptor(desc);
        };
        NodeConfig config;
        config.inConfs.emplace_back(portDesc(pd.src_desc(), inputShape));
        config.outConfs.emplace_back(portDesc(pd.dst_desc(), outputShapes.front()));
        // Keep an allocated graph stub for unused MaxPool indices, not a oneDNN executor argument.
        if (outputShapes.size() > 1) {
            const auto precision = config.outConfs.front().getMemDesc()->getPrecision();
            config.outConfs.emplace_back(BlockedDescCreator::getCommonCreators()
                                             .at(LayoutType::ncsp)
                                             ->createSharedDesc(precision, outputShapes[1]));
        }
        descriptors.push_back({std::move(config), parse_impl_name(pd.impl_info_str())});
    };
    const bool firstMatch = customImplPriorities.empty();
    const auto& implPriorities = poolingContext->getImplPriorities();
#ifdef CPU_DEBUG_CAPS
    if (!firstMatch) {
        DEBUG_LOG("#",
                  getName(),
                  " customImplPriorities [",
                  0,
                  "/",
                  implPriorities.size(),
                  "]: ",
                  impl_type_to_string(implPriorities.front()));
    }
#endif
    for (const auto* it = begin; it != end; ++it) {
        MemoryDescArgs seed{{ARG_SRC, std::make_shared<DnnlBlockedMemoryDesc>(inputShape, srcType, *it)},
                            {ARG_DST, std::make_shared<DnnlBlockedMemoryDesc>(outputShapes.front(), dstType, *it)}};
        dnnl::primitive_desc pd = makeDnnlDescriptor(seed, dummyInput, effective);
        if (!pd) {
            continue;
        }
        auto first = dnnl::primitive_desc(DnnlExtensionUtils::clone_primitive_desc(pd.get()));
        DEBUG_LOG("#",
                  getName(),
                  ", itpd.impl_info_str(): ",
                  pd.impl_info_str(),
                  ", parsed imp_type: ",
                  impl_type_to_string(parse_impl_name(pd.impl_info_str())),
                  ", first_match: ",
                  firstMatch ? "true" : "false");
        DnnlExtensionUtils::for_each_implementation(
            pd,
            firstMatch,
            [&](impl_desc_type impl) {
                return contains(implPriorities, impl);
            },
            add);
        // The draft adds the first PD only if no proposal has been accepted so far, not once per layout.
        if (descriptors.empty()) {
            add(first);
        }
    }
    return descriptors;
}

std::optional<NodeConfig> Pooling::finalizePoolingDescriptor(const NodeConfig& current, const NodeConfig& proposed) {
    const auto& descriptor = *selectedDescriptor;
    if (isDnnlDescriptor(*descriptor.config.inConfs.front().getMemDesc())) {
        const auto dummyInput = selectionInput();
        dnnl::primitive_desc pd =
            makeDnnlDescriptor(graphDescriptors(proposed), dummyInput, dnnlDiscoveryAttrs(dummyInput));
        if (pd && DnnlExtensionUtils::find_implementation(pd, descriptor.requestedImpl)) {
            return proposed;
        }
        // Restore the exact selected ports with full masks for the data ports, leaving the stub untouched.
        auto result = current;
        result.inConfs.front().inPlace(-1);
        result.outConfs.front().inPlace(-1);
        result.inConfs.front().setMemDesc(result.inConfs.front().getMemDesc());
        result.outConfs.front().setMemDesc(result.outConfs.front().getMemDesc());
        return result;
    }
    // Direct ACL keeps its published ports. Reference checks graph consistency without relaxing its masks.
    if (descriptor.requestedImpl != impl_desc_type::ref_any || current.inConfs.size() != proposed.inConfs.size() ||
        current.outConfs.size() != proposed.outConfs.size()) {
        return std::nullopt;
    }
    const auto check = [&](const auto& lhs, const auto& rhs, const char* port) {
        for (size_t i = 0; i < lhs.size(); ++i) {
            OPENVINO_ASSERT(lhs[i].getPortDesc()->isCompatible(*rhs[i].getPortDesc()),
                            "Incorrect descriptor for node: ",
                            getName(),
                            " on ",
                            i,
                            " ",
                            port,
                            " port");
        }
    };
    check(current.inConfs, proposed.inConfs, "input");
    check(current.outConfs, proposed.outConfs, "output");
    return proposed;
}

impl_desc_type Pooling::preparePoolingExecutor(MemoryArgs memory) {
    const auto& descriptor = *selectedDescriptor;
    const auto makeAttr = [this] {
        if (!isDynamicNode()) {
            return *initPrimitiveAttr();
        }
        if (!pAttr) {
            pAttr = initPrimitiveAttr();
        }
        return *pAttr;
    };
    if (!runtimeParams) {
        runtimeParams = std::make_shared<PoolingRuntimeParams>();
#ifdef CPU_DEBUG_CAPS
        runtimeParams->nodeName = getName();
#endif
    }
    runtimeParams->attrs = poolingAttrs;
    runtimeParams->requestedImpl = descriptor.requestedImpl;
    const auto dnnl = isDnnlDescriptor(*descriptor.config.inConfs.front().getMemDesc());
    if (dnnl) {
        normalizeDilation(runtimeParams->attrs);
        if (isDynamicNode()) {
            setEffectiveAttributes(runtimeParams->attrs,
                                   memory.at(ARG_SRC)->getShape(),
                                   memory.at(ARG_DST)->getShape());
        } else {
            runtimeParams->attrs = dnnlDiscoveryAttrs(getInputShapeAtPort(0));
        }
        runtimeParams->dnnlAlgorithm = poolingAlgorithm(runtimeParams->attrs);
        runtimeParams->dnnlAttr = makeAttr();
        memory.insert(postOpsArgs.begin(), postOpsArgs.end());
    } else if (descriptor.requestedImpl == impl_desc_type::undef) {
        runtimeParams->dnnlAttr = makeAttr();
        if (descriptor.config.outConfs.size() > 1) {
            const auto edges = getChildEdgesAtPort(1);
            CPU_NODE_ASSERT(!edges.empty(), "Missing Pooling output edge at port ", 1);
            memory.emplace(poolingIndicesArg, edges.front()->getMemoryPtr());
        }
    } else {
        OPENVINO_ASSERT(poolingAttrs.postOps.empty(), "Reference Pooling does not support fused operations");
        normalizeDilation(runtimeParams->attrs);
    }

    if (!executor) {
        // Use the published descriptors for eligibility: graph finalization can replace a oneDNN
        // input descriptor with a compatible CPU descriptor. Only allocated memories go to update.
        auto descriptors = graphDescriptors(descriptor.config);
        if (memory.count(poolingIndicesArg)) {
            descriptors.emplace(poolingIndicesArg, descriptor.config.outConfs[1].getMemDesc());
        }
        // Registry predicates are disjoint for the published graph proposals. The shared factory does not need
        // an implementation name or a runtime fallback across incompatible allocated descriptors.
        ExecutorFactory<PoolingExecutorAttrs> factory({runtimeParams, dnnl ? context->getScratchPad() : nullptr},
                                                      poolingContext,
                                                      descriptors);
        executor = factory.make(memory);
    }
    OPENVINO_ASSERT(executor && executor->update(memory), "Supported Pooling executor is not found for ", getName());
    memoryArgs = std::move(memory);
    // Retain the requested graph tag for oneDNN; its debug line reports the actual PD (including fallback).
    return dnnl ? descriptor.requestedImpl : executor->implType();
}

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
        if (const auto maxPool = ov::as_type_ptr<const ov::op::util::MaxPoolBase>(op);
            op->get_output_size() > 1 && maxPool && !supportsPoolingIndicesKernel(maxPool->get_kernel())) {
            errorMessage = "Pooling indices returning source tensor coordinates is only supported for pool size 2x2";
            return false;
        }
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
        get_attributes(poolingAttrs.dilation, maxPoolOp_v14->get_dilations());
    } else if (auto maxPoolOp_v8 = ov::as_type_ptr<const ov::op::v8::MaxPool>(op)) {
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

Shape Pooling::inferPoolingShape(const Shape& input, PoolingAttrs& attrs) {
    auto output = shapeInferGeneric({input});
    if (attrs.auto_pad) {
        attrs.data_pad_begin = shapeInference->get_pads_begin();
        attrs.data_pad_end = shapeInference->get_pads_end();
    }
    return Shape(output.front());
}

void Pooling::getSupportedDescriptors() {
    CPU_NODE_ASSERT(getParentEdges().size() == 1, "Incorrect number of input edges");
    CPU_NODE_ASSERT(!getChildEdges().empty(), "Incorrect number of output edges");
}

void Pooling::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }
    poolingContext = std::make_shared<ExecutorContext>(context, getImplPriority());
    poolingDescriptors = discoverPoolingDescriptors();
    for (const auto& descriptor : poolingDescriptors) {
        supportedPrimitiveDescriptors.emplace_back(descriptor.config, descriptor.requestedImpl);
    }
}

void Pooling::selectOptimalPrimitiveDescriptor() {
    Node::selectOptimalPrimitiveDescriptor();
    const auto* selected = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected, "did not set preferable primitive descriptor");
    selectedDescriptor = &findPoolingDescriptor(selected->getConfig());
}

void Pooling::initDescriptor(const NodeConfig& config) {
    auto* selected = getSelectedPrimitiveDescriptor();
    if (selected) {
        if (auto finalized = finalizePoolingDescriptor(selected->getConfig(), config)) {
            selected->setConfig(*finalized);
        }
    }
}

void Pooling::prepareParams() {
    auto* selected = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected && selectedDescriptor, "did not set preferable primitive descriptor");
    if (isDynamicNode() && poolingAttrs.auto_pad) {
        poolingAttrs.data_pad_begin = shapeInference->get_pads_begin();
        poolingAttrs.data_pad_end = shapeInference->get_pads_end();
    }
    poolingAttrs.postOps = getPostOps(fusedWith, ov::element::dynamic);
    const auto src = getSrcMemoryAtPort(0);
    const auto dst = getDstMemoryAtPort(0);
    CPU_NODE_ASSERT(src && src->isDefined(), "Input memory is undefined.");
    CPU_NODE_ASSERT(dst && dst->isDefined(), "Destination memory is undefined.");
    const auto impl = preparePoolingExecutor({{ARG_SRC, src}, {ARG_DST, dst}});
    selected->setImplementationType(impl);
}

void Pooling::toNumaNodeImpl(int numaNodeID) {
    if (executor) {
        executor->moveMemToNumaNode(numaNodeID);
    }
}

void Pooling::execute([[maybe_unused]] const dnnl::stream& strm) {
    CPU_NODE_ASSERT(executor, "doesn't have an initialized executor");
    executor->execute(memoryArgs);
}

void Pooling::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool Pooling::created() const {
    return getType() == Type::Pooling;
}

bool Pooling::canFuse(const NodePtr& node) const {
    if (node->getType() != Type::FakeQuantize || node->getAlgorithm() == Algorithm::FQBinarization) {
        return false;
    }
    const auto* fq = dynamic_cast<const FakeQuantize*>(node.get());
    if (!fq) {
        return false;
    }
    return canFusePooling(node->getOriginalOutputPrecisionAtPort(0),
                          fq->getBroadcastingPolicy() == FakeQuantize::BroadcastingPolicy::PerTensor,
                          fq->getOutputScale(),
                          fq->getOutputShift());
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
