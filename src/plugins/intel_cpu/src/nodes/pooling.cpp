// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pooling.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "fake_quantize.h"
#include "node.h"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/op/util/max_pool_base.hpp"
#include "post_ops.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/general_utils.h"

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
