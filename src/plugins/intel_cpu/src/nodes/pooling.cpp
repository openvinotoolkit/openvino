// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pooling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "fake_quantize.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "node.h"
#include "openvino/core/except.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/op/util/max_pool_base.hpp"
#include "post_ops.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/general_utils.h"

#if defined(OV_CPU_WITH_ACL)
#    include "nodes/common/blocked_desc_creator.h"
#    include "nodes/executors/acl/acl_pooling.hpp"
#    include "nodes/executors/acl/acl_utils.hpp"
#    include "nodes/executors/common/common_utils.hpp"
#    include "utils/debug_capabilities.h"
#endif

namespace ov::intel_cpu {

Shape pooling_detail::selectionInput(const PoolingAttrs& attrs, const PoolingPorts& ports) {
    const auto& parentShape = ports.inputShape;
    if (!ports.dynamic) {
        return parentShape;
    }
    const auto dummyShape = MemoryDescUtils::makeDummyShape(parentShape);
    const auto& origDims = parentShape.getDims();
    const auto& origMaxDims = parentShape.getMaxDims();

    auto inDims = dummyShape.getStaticDims();
    for (size_t i = 0; i < inDims.size() - 2; i++) {
        if (origDims[i + 2] == Shape::UNDEFINED_DIM) {
            inDims[i + 2] = std::min<Dim>(origMaxDims[i + 2], std::max<Dim>(inDims[i + 2], attrs.kernel[i]));
        }
    }
    return Shape(inDims);
}

#if defined(OV_CPU_WITH_ACL)
namespace {

bool supportsAclProposal(const PoolingAttrs& attrs,
                         const PoolingPorts& ports,
                         const Shape& srcShape,
                         const ov::element::Type& srcPrecision,
                         const ov::element::Type& dstPrecision) {
    const auto& childShape = ports.outputShapes[0];
    // WA: we may specify any layout here (NCHW or NHWC) since both are supported by ACL
    arm_compute::DataLayout dataLayout =
        (srcShape.getDims().size() == 5) ? arm_compute::DataLayout::NDHWC : arm_compute::DataLayout::NCHW;
    arm_compute::TensorInfo srcTensorInfo =
        arm_compute::TensorInfo(shapeCast(srcShape.getDims()),
                                1,
                                convertToQuantizedType(precisionToAclDataType(srcPrecision)),
                                dataLayout);
    arm_compute::TensorInfo dstTensorInfo = arm_compute::TensorInfo(
        shapeCast(ports.dynamic ? MemoryDescUtils::makeDummyShape(childShape).getDims() : childShape.getDims()),
        1,
        convertToQuantizedType(precisionToAclDataType(dstPrecision)),
        dataLayout);
    arm_compute::Pooling3dLayerInfo pool3d_info;
    arm_compute::PoolingLayerInfo pool_info;
    VectorDims indDims;
    if (ports.outputShapes.size() > 1) {
        if (ports.dynamic) {
            indDims = MemoryDescUtils::makeDummyShape(ports.outputShapes[1]).getDims();
        } else {
            indDims = ports.outputShapes[1].getDims();
        }
    }

    bool supported = AclPoolingExecutor::isSupported(srcTensorInfo,
                                                     dstTensorInfo,
                                                     attrs,
                                                     srcShape.getDims().size(),
                                                     ports.outputShapes.size(),
                                                     dataLayout,
                                                     &indDims,
                                                     &pool_info,
                                                     &pool3d_info,
                                                     ports.dynamic);
    // FIXME: 5D tensors case is not assigned to ACL because there is no way to check layout here
    // NEPooling3dLayer supports NDHWC only
    if (srcShape.getDims().size() == 5) {
        supported = false;
        DEBUG_LOG("FIXME: 5D tensors case is not assigned to ACL because there is no way to check layout in "
                  "getSupportedDescriptors()");
    }
    return supported;
}

std::vector<MemoryDescPtr> aclOutputDescs(const MemoryDescArgs& descs) {
    auto outputs = std::vector<MemoryDescPtr>{descs.at(ARG_DST)};
    if (const auto it = descs.find(poolingIndicesArg); it != descs.end()) {
        outputs.push_back(it->second);
    }
    return outputs;
}

PoolingDescriptor blockedProposal(const PoolingPorts& ports,
                                  LayoutType layout,
                                  ov::element::Type src,
                                  ov::element::Type dst,
                                  impl_desc_type requested) {
    const auto& creator = BlockedDescCreator::getCommonCreators().at(layout);
    NodeConfig config;
    config.inConfs.emplace_back(creator->createSharedDesc(src, ports.inputShape));
    for (size_t i = 0; i < ports.outputShapes.size(); ++i) {
        config.outConfs.emplace_back(
            creator->createSharedDesc(i == 0 ? dst : ports.outputPrecisions[i], ports.outputShapes[i]));
    }
    return {std::move(config), requested};
}

}  // namespace

bool pooling_detail::supportsAcl(const executor::Config<PoolingExecutorAttrs>& config) {
    return config.attrs.runtime->requestedImpl == impl_desc_type::undef && config.descs.count(ARG_SRC) &&
           config.descs.count(ARG_DST) && !isDnnlDescriptor(*config.descs.at(ARG_SRC)) &&
           AclPoolingExecutor::isSupported(config.attrs.runtime->attrs,
                                           {config.descs.at(ARG_SRC)},
                                           aclOutputDescs(config.descs));
}

bool pooling_detail::promoteAvgPool(const PoolingAttrs& attrs, const ov::element::Type& srcPrecision) {
    // ACL CPU pooling ignores fp_mixed_precision and sums FP16 in FP16. Promote large 2D windows;
    // keep the existing small-window paths (up to the common 3x3 window area).
    constexpr ptrdiff_t smallWindowArea = 9;
    return attrs.algorithm == Algorithm::PoolingAvg && srcPrecision == ov::element::f16 && attrs.kernel.size() == 2 &&
           attrs.kernel[0] > 0 && attrs.kernel[1] > 0 && attrs.kernel[0] > smallWindowArea / attrs.kernel[1];
}
#endif

bool canFusePooling(const PoolingAttrs& attrs,
                    [[maybe_unused]] const PoolingPorts& ports,
                    [[maybe_unused]] ov::element::Type dstType,
                    [[maybe_unused]] bool perTensor,
                    [[maybe_unused]] const std::vector<float>& outputScale,
                    [[maybe_unused]] const std::vector<float>& outputShift) {
    // Dilated pooling is not supported by the x64 JIT; its oneDNN reference path applies AvgPool FQ twice.
    if (std::any_of(attrs.dilation.begin(), attrs.dilation.end(), [](ptrdiff_t d) {
            return d != 1;
        })) {
        return false;
    }
#if defined(OV_CPU_WITH_ACL)
    return !pooling_detail::promoteAvgPool(attrs, ports.inputPrecision) &&
           supportsAclProposal(attrs,
                               ports,
                               pooling_detail::selectionInput(attrs, ports),
                               ports.inputPrecision,
                               dstType) &&
           perTensor && canFoldFakeQuantizeOutputShift(outputScale, outputShift);
#else
    return true;
#endif
}

std::vector<PoolingDescriptor> discoverPoolingDescriptors(const PoolingAttrs& attrs,
                                                          const PoolingPorts& ports,
                                                          const ExecutorContext::CPtr& context,
                                                          ov::element::Type fusedPrecision,
                                                          bool firstMatch,
                                                          const std::string& name,
                                                          const PoolingShapeInfer& infer,
                                                          const PoolingPostOpsAttr& makeAttr) {
    const auto dummyInput = pooling_detail::selectionInput(attrs, ports);
    auto src = ports.inputPrecision;
    auto dst = ports.outputPrecisions.front();
#if defined(OV_CPU_WITH_ACL)
    const auto aclProposals = [&](ov::element::Type srcType, ov::element::Type dstType) {
        return std::vector<PoolingDescriptor>{
            blockedProposal(ports, LayoutType::ncsp, srcType, dstType, impl_desc_type::undef),
            blockedProposal(ports, LayoutType::nspc, srcType, dstType, impl_desc_type::undef)};
    };
    if (pooling_detail::promoteAvgPool(attrs, src)) {
        if (attrs.rounding == op::RoundingType::CEIL_TORCH && !attrs.exclude_pad) {
            // Direct ACL implements CEIL. A dynamic shape needs the guarantee for every concrete input;
            // validation with only a dummy shape could give a different divisor at runtime.
            const bool stable =
                !ports.dynamic || (!attrs.auto_pad && attrs.data_pad_end[0] <= attrs.kernel[0] - attrs.stride[0] &&
                                   attrs.data_pad_end[1] <= attrs.kernel[1] - attrs.stride[1]);
            if (stable && supportsAclProposal(attrs, ports, dummyInput, src, dst) &&
                supportsAclProposal(attrs, ports, dummyInput, ov::element::f32, ov::element::f32)) {
                return aclProposals(ov::element::f32, ov::element::f32);
            }
            return {
                blockedProposal(ports, LayoutType::ncsp, ov::element::f32, ov::element::f32, impl_desc_type::ref_any)};
        }
        // oneDNN may itself select ACL. Negotiating FP32 here also protects that path.
        src = dst = ov::element::f32;
    } else if (const auto aclDst = fusedPrecision == ov::element::dynamic ? dst : fusedPrecision;
               supportsAclProposal(attrs, ports, dummyInput, src, aclDst)) {
        return aclProposals(src, aclDst);
    }
#endif
    return pooling_detail::discoverDnnl(attrs,
                                       ports,
                                       dummyInput,
                                       src,
                                       dst,
                                       fusedPrecision,
                                       *context,
                                       firstMatch,
                                       name,
                                       infer,
                                       makeAttr);
}

const PoolingDescriptor& findPoolingDescriptor(const std::vector<PoolingDescriptor>& descriptors,
                                               const NodeConfig& selected) {
    const auto samePorts = [](const auto& lhs, const auto& rhs) {
        return lhs.size() == rhs.size() &&
               std::equal(lhs.begin(), lhs.end(), rhs.begin(), [](const auto& a, const auto& b) {
                   return a.getPortDesc() == b.getPortDesc();
               });
    };
    const auto found = std::find_if(descriptors.begin(), descriptors.end(), [&](const auto& descriptor) {
        return samePorts(descriptor.config.inConfs, selected.inConfs) &&
               samePorts(descriptor.config.outConfs, selected.outConfs);
    });
    OPENVINO_ASSERT(found != descriptors.end(), "Lost selected Pooling descriptor identity");
    return *found;
}

}  // namespace ov::intel_cpu

namespace ov::intel_cpu::node {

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

PoolingPorts Pooling::getPoolingPorts() const {
    return {getInputShapeAtPort(0),
            outputShapes,
            getOriginalInputPrecisionAtPort(0),
            getOriginalOutputPrecisions(),
            isDynamicNode()};
}

PoolingShapeInfer Pooling::getPoolingShapeInfer() {
    return [this](const Shape& input, PoolingAttrs& attrs) {
        auto output = shapeInferGeneric({input});
        if (attrs.auto_pad) {
            attrs.data_pad_begin = shapeInference->get_pads_begin();
            attrs.data_pad_end = shapeInference->get_pads_end();
        }
        return Shape(output.front());
    };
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
    poolingDescriptors = discoverPoolingDescriptors(
        poolingAttrs,
        getPoolingPorts(),
        poolingContext,
        fusedWith.empty() ? ov::element::dynamic : fusedWith.back()->getOriginalOutputPrecisionAtPort(0),
        customImplPriorities.empty(),
        getName(),
        getPoolingShapeInfer(),
        [this] {
            return *initPrimitiveAttr();
        });
    for (const auto& descriptor : poolingDescriptors) {
        supportedPrimitiveDescriptors.emplace_back(descriptor.config, descriptor.requestedImpl);
    }
}

void Pooling::selectOptimalPrimitiveDescriptor() {
    Node::selectOptimalPrimitiveDescriptor();
    const auto* selected = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected, "did not set preferable primitive descriptor");
    selectedDescriptor = &findPoolingDescriptor(poolingDescriptors, selected->getConfig());
}

void Pooling::initDescriptor(const NodeConfig& config) {
    auto* selected = getSelectedPrimitiveDescriptor();
    if (selected) {
        if (auto finalized = finalizePoolingDescriptor(
                *selectedDescriptor,
                selected->getConfig(),
                config,
                poolingAttrs,
                getPoolingPorts(),
                poolingContext,
                getPoolingShapeInfer(),
                [this] {
                    return *initPrimitiveAttr();
                },
                getName())) {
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
    const auto impl = preparePoolingExecutor(
        *selectedDescriptor,
        getPoolingPorts(),
        poolingAttrs,
        poolingContext,
        context,
        getName(),
        [this] {
            if (!isDynamicNode()) {
                return *initPrimitiveAttr();
            }
            if (!pAttr) {
                pAttr = initPrimitiveAttr();
            }
            return *pAttr;
        },
        [this](size_t port) {
            const auto edges = getChildEdgesAtPort(port);
            CPU_NODE_ASSERT(!edges.empty(), "Missing Pooling output edge at port ", port);
            return edges.front()->getMemoryPtr();
        },
        postOpsArgs,
        {{ARG_SRC, src}, {ARG_DST, dst}},
        runtimeParams,
        executor,
        memoryArgs);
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
    return canFusePooling(poolingAttrs,
                          getPoolingPorts(),
                          node->getOriginalOutputPrecisionAtPort(0),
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
