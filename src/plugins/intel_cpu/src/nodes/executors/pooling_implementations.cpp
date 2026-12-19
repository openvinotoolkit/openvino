// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <iterator>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <utility>
#include <vector>

#include "dnnl_extension_utils.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/executors/dnnl/dnnl_pooling.hpp"
#include "nodes/executors/executor_factory.hpp"
#include "nodes/executors/executor_implementation.hpp"
#include "nodes/executors/implementations.hpp"
#include "nodes/executors/pooling_descriptors.hpp"
#include "nodes/executors/ref/ref_pooling.hpp"
#include "utils/arch_macros.h"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

#if defined(OV_CPU_WITH_ACL)
#    include "nodes/executors/acl/acl_pooling.hpp"
#    include "nodes/executors/common/common_utils.hpp"
#endif

namespace ov::intel_cpu {
namespace {

using Config = executor::Config<PoolingExecutorAttrs>;

MemoryDescArgs graphDescriptors(const NodeConfig& config) {
    return {{ARG_SRC, config.inConfs.front().getMemDesc()}, {ARG_DST, config.outConfs.front().getMemDesc()}};
}

bool isDnnlDescriptor(const MemoryDesc& src) {
    return src.getType() == MemoryDescType::DnnlBlocked;
}

bool supportsDnnl(const Config& config) {
    // Keep shape-agnostic oneDNN from pruning the planar FP32 reference family.
    return config.descs.count(ARG_SRC) && config.descs.count(ARG_DST) && !config.descs.count(poolingIndicesArg) &&
           isDnnlDescriptor(*config.descs.at(ARG_SRC)) && isDnnlDescriptor(*config.descs.at(ARG_DST));
}

Shape selectionInput(const PoolingAttrs& attrs, const PoolingPorts& ports) {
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
bool promoteAvgPool(const PoolingAttrs& attrs, const ov::element::Type& srcPrecision) {
    // ACL CPU pooling ignores fp_mixed_precision and sums FP16 in FP16. Promote large 2D windows;
    // keep the existing small-window paths (up to the common 3x3 window area).
    constexpr ptrdiff_t smallWindowArea = 9;
    return attrs.algorithm == Algorithm::PoolingAvg && srcPrecision == ov::element::f16 && attrs.kernel.size() == 2 &&
           attrs.kernel[0] > 0 && attrs.kernel[1] > 0 && attrs.kernel[0] > smallWindowArea / attrs.kernel[1];
}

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

bool supportsAcl(const Config& config) {
    return config.attrs.runtime->requestedImpl == impl_desc_type::undef && config.descs.count(ARG_SRC) &&
           config.descs.count(ARG_DST) && !isDnnlDescriptor(*config.descs.at(ARG_SRC)) &&
           AclPoolingExecutorBuilder{}.isSupported(config.attrs.runtime->attrs,
                                                   {config.descs.at(ARG_SRC)},
                                                   aclOutputDescs(config.descs));
}

class AclPoolingRuntimeExecutor final : public Executor {
public:
    AclPoolingRuntimeExecutor(std::shared_ptr<const PoolingRuntimeParams> runtime, ExecutorContext::CPtr context)
        : m_runtime(std::move(runtime)),
          m_context(std::move(context)) {}

    bool update(const MemoryArgs& memory) override {
        auto kernel = std::make_unique<AclPoolingExecutor>(m_context);
        const auto src = memory.at(ARG_SRC);
        std::vector<MemoryDescPtr> dstDescs{memory.at(ARG_DST)->getDescPtr()};
        if (const auto it = memory.find(poolingIndicesArg); it != memory.end()) {
            dstDescs.push_back(it->second->getDescPtr());
        }
        if (!kernel->init(m_runtime->attrs, {src->getDescPtr()}, dstDescs, m_runtime->dnnlAttr)) {
            return false;
        }
        m_kernel = std::move(kernel);
        return true;
    }

    void execute(const MemoryArgs& memory) override {
        // ACL imports the current data handles on every invocation, including same-shape rebinding.
        const auto indices = memory.find(poolingIndicesArg);
        m_kernel->execute(*memory.at(ARG_SRC),
                          *memory.at(ARG_DST),
                          indices == memory.end() ? nullptr : indices->second.get());
    }

    // This executor has no graph scratchpad or NUMA-owned memory to migrate.
    void moveMemToNumaNode(int) override {}

    [[nodiscard]] impl_desc_type implType() const override {
        return m_kernel->getImplType();
    }

private:
    const std::shared_ptr<const PoolingRuntimeParams> m_runtime;
    const ExecutorContext::CPtr m_context;
    std::unique_ptr<AclPoolingExecutor> m_kernel;
};
#endif

void setEffectiveAttributes(PoolingAttrs& poolingAttrs, const Shape& inShape, const Shape& outShape) {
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

dnnl::algorithm poolingAlgorithm(const PoolingAttrs& attrs) {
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
auto makeDnnlDescriptor(const dnnl::engine& engine,
                        const MemoryDescArgs& descs,
                        const Shape& dummyInput,
                        PoolingAttrs attrs,
                        const PoolingShapeInfer& infer,
                        const PoolingPostOpsAttr& makeAttr) {
    auto src = descs.at(ARG_SRC);
    if (!src->isDefined()) {
        src = src->cloneWithNewDims(dummyInput.getStaticDims());
    }
    auto dst = descs.at(ARG_DST);
    if (!dst->isDefined()) {
        const auto dstShape = infer(src->getShape(), attrs);
        dst = dst->cloneWithNewDims(dstShape.getStaticDims());
        setEffectiveAttributes(attrs, src->getShape(), dstShape);
    }
    return createDnnlPoolingDescriptor(engine,
                                       MemoryDescUtils::convertToDnnlMemoryDesc(src)->getDnnlDesc(),
                                       MemoryDescUtils::convertToDnnlBlockedMemoryDesc(*dst).getDnnlDesc(),
                                       poolingAlgorithm(attrs),
                                       attrs.stride,
                                       attrs.kernel,
                                       attrs.effective_pad_begin,
                                       attrs.effective_pad_end,
                                       attrs.effective_dilation,
                                       makeAttr());
}

void normalizeDilation([[maybe_unused]] PoolingAttrs& attrs, [[maybe_unused]] const PoolingPorts& ports) {
#if defined(OV_CPU_WITH_ACL)
    if (attrs.dilation.empty() && promoteAvgPool(attrs, ports.inputPrecision)) {
        attrs.dilation.resize(attrs.kernel.size(), 1);
    }
#endif
}

PoolingAttrs dnnlDiscoveryAttrs(const PoolingAttrs& attrs, const PoolingPorts& ports, const Shape& dummyInput) {
    auto result = attrs;
    normalizeDilation(result, ports);
    setEffectiveAttributes(result, dummyInput, MemoryDescUtils::makeDummyShape(ports.outputShapes.front()));
    return result;
}

std::vector<PoolingDescriptor> discoverDnnl(const PoolingAttrs& attrs,
                                            const PoolingPorts& ports,
                                            const Shape& dummyInput,
                                            ov::element::Type src,
                                            ov::element::Type dst,
                                            ov::element::Type fusedPrecision,
                                            const ExecutorContext& context,
                                            bool firstMatch,
                                            [[maybe_unused]] const std::string& name,
                                            const PoolingShapeInfer& infer,
                                            const PoolingPostOpsAttr& makeAttr) {
    if (none_of(dst, ov::element::i8, ov::element::bf16, ov::element::f16)) {
        dst = attrs.algorithm == Algorithm::PoolingMax ? src : ov::element::f32;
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
    const auto rank = ports.inputShape.getRank();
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
    } else if (ports.inputShape.getDims()[1] == 1) {
        begin += 3;
    } else if (none_of(srcType, DataType::bf16, DataType::f16)) {
        srcType = dstType = DataType::f32;
    }

    const auto effective = dnnlDiscoveryAttrs(attrs, ports, dummyInput);
    std::vector<PoolingDescriptor> descriptors;
    const auto add = [&](const dnnl::primitive_desc& pd) {
        const auto portDesc = [](const dnnl::memory::desc& desc, const Shape& shape) -> MemoryDescPtr {
            if (shape.isDynamic()) {
                return DnnlExtensionUtils::makeUndefinedDesc(desc, shape);
            }
            return DnnlExtensionUtils::makeDescriptor(desc);
        };
        NodeConfig config;
        config.inConfs.emplace_back(portDesc(pd.src_desc(), ports.inputShape));
        config.outConfs.emplace_back(portDesc(pd.dst_desc(), ports.outputShapes.front()));
        // Keep an allocated graph stub for unused MaxPool indices, not a oneDNN executor argument.
        if (ports.outputShapes.size() > 1) {
            const auto precision = config.outConfs.front().getMemDesc()->getPrecision();
            config.outConfs.emplace_back(BlockedDescCreator::getCommonCreators()
                                             .at(LayoutType::ncsp)
                                             ->createSharedDesc(precision, ports.outputShapes[1]));
        }
        descriptors.push_back({std::move(config), parse_impl_name(pd.impl_info_str())});
    };
#ifdef CPU_DEBUG_CAPS
    if (!firstMatch) {
        const auto& customImplPriorities = context.getImplPriorities();
        DEBUG_LOG("#",
                  name,
                  " customImplPriorities [",
                  0,
                  "/",
                  customImplPriorities.size(),
                  "]: ",
                  impl_type_to_string(customImplPriorities.front()));
    }
#endif
    for (auto it = begin; it != end; ++it) {
        MemoryDescArgs seed{
            {ARG_SRC, std::make_shared<DnnlBlockedMemoryDesc>(ports.inputShape, srcType, *it)},
            {ARG_DST, std::make_shared<DnnlBlockedMemoryDesc>(ports.outputShapes.front(), dstType, *it)}};
        dnnl::primitive_desc pd = makeDnnlDescriptor(context.getEngine(), seed, dummyInput, effective, infer, makeAttr);
        if (!pd) {
            continue;
        }
        auto first = dnnl::primitive_desc(DnnlExtensionUtils::clone_primitive_desc(pd.get()));
        DEBUG_LOG("#",
                  name,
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
                return contains(context.getImplPriorities(), impl);
            },
            add);
        // The draft adds the first PD only if no proposal has been accepted so far, not once per layout.
        if (descriptors.empty()) {
            add(first);
        }
    }
    return descriptors;
}

#if defined(OV_CPU_WITH_ACL)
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
#endif

}  // namespace

template <>
const std::vector<ExecutorImplementation<PoolingExecutorAttrs>>& getImplementations() {
    static const std::vector<ExecutorImplementation<PoolingExecutorAttrs>> implementations = {
        OV_CPU_INSTANCE_ACL("pooling_acl",
                            ExecutorType::Acl,
                            OperationType::Pooling,
                            supportsAcl,
                            nullptr,
                            nullptr,
                            [](const PoolingExecutorAttrs& attrs, const MemoryArgs&, const ExecutorContext::CPtr& ctx) {
                                return std::make_shared<AclPoolingRuntimeExecutor>(attrs.runtime, ctx);
                            })
            OV_CPU_INSTANCE_DNNL(
                "pooling_dnnl",
                ExecutorType::Dnnl,
                OperationType::Pooling,
                supportsDnnl,
                nullptr,
                nullptr,
                [](const PoolingExecutorAttrs& attrs, const MemoryArgs&, const ExecutorContext::CPtr& ctx) {
                    return makeDnnlPoolingExecutor(attrs, ctx);
                }) OV_CPU_INSTANCE_COMMON("pooling_ref",
                                          ExecutorType::Reference,
                                          OperationType::Pooling,
                                          supportsRefPooling,
                                          nullptr,
                                          nullptr,
                                          makeRefPoolingExecutor)};
    return implementations;
}

bool supportsPoolingIndicesKernel([[maybe_unused]] const ov::Shape& kernel) {
#if defined(OV_CPU_WITH_ACL)
    return kernel == ov::Shape{2, 2};
#else
    return true;
#endif
}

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
    return !promoteAvgPool(attrs, ports.inputPrecision) &&
           supportsAclProposal(attrs, ports, selectionInput(attrs, ports), ports.inputPrecision, dstType) &&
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
    const auto dummyInput = selectionInput(attrs, ports);
    auto src = ports.inputPrecision;
    auto dst = ports.outputPrecisions.front();
#if defined(OV_CPU_WITH_ACL)
    const auto aclProposals = [&](ov::element::Type srcType, ov::element::Type dstType) {
        return std::vector<PoolingDescriptor>{
            blockedProposal(ports, LayoutType::ncsp, srcType, dstType, impl_desc_type::undef),
            blockedProposal(ports, LayoutType::nspc, srcType, dstType, impl_desc_type::undef)};
    };
    if (promoteAvgPool(attrs, src)) {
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
    return discoverDnnl(attrs, ports, dummyInput, src, dst, fusedPrecision, *context, firstMatch, name, infer, makeAttr);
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

std::optional<NodeConfig> finalizePoolingDescriptor(const PoolingDescriptor& descriptor,
                                                    const NodeConfig& current,
                                                    const NodeConfig& proposed,
                                                    const PoolingAttrs& attrs,
                                                    const PoolingPorts& ports,
                                                    const ExecutorContext::CPtr& context,
                                                    const PoolingShapeInfer& infer,
                                                    const PoolingPostOpsAttr& makeAttr,
                                                    const std::string& name) {
    if (isDnnlDescriptor(*descriptor.config.inConfs.front().getMemDesc())) {
        const auto dummyInput = selectionInput(attrs, ports);
        auto pd = makeDnnlDescriptor(context->getEngine(),
                                     graphDescriptors(proposed),
                                     dummyInput,
                                     dnnlDiscoveryAttrs(attrs, ports, dummyInput),
                                     infer,
                                     makeAttr);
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
                            name,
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

impl_desc_type preparePoolingExecutor(const PoolingDescriptor& descriptor,
                                      const PoolingPorts& ports,
                                      const PoolingAttrs& attrs,
                                      const ExecutorContext::CPtr& context,
                                      const GraphContext::CPtr& graph,
                                      const std::string& name,
                                      const PoolingPostOpsAttr& makeAttr,
                                      const std::function<MemoryPtr(size_t)>& getOutput,
                                      const MemoryArgs& postOpsArgs,
                                      MemoryArgs memory,
                                      std::shared_ptr<PoolingRuntimeParams>& runtime,
                                      ExecutorPtr& executor,
                                      MemoryArgs& executionArgs) {
    if (!runtime) {
        runtime = std::make_shared<PoolingRuntimeParams>();
#ifdef CPU_DEBUG_CAPS
        runtime->nodeName = name;
#endif
    }
    runtime->attrs = attrs;
    runtime->requestedImpl = descriptor.requestedImpl;
    const auto dnnl = isDnnlDescriptor(*descriptor.config.inConfs.front().getMemDesc());
    if (dnnl) {
        normalizeDilation(runtime->attrs, ports);
        if (ports.dynamic) {
            setEffectiveAttributes(runtime->attrs, memory.at(ARG_SRC)->getShape(), memory.at(ARG_DST)->getShape());
        } else {
            runtime->attrs = dnnlDiscoveryAttrs(attrs, ports, ports.inputShape);
        }
        runtime->dnnlAlgorithm = poolingAlgorithm(runtime->attrs);
        runtime->dnnlAttr = makeAttr();
        memory.insert(postOpsArgs.begin(), postOpsArgs.end());
    } else if (descriptor.requestedImpl == impl_desc_type::undef) {
        runtime->dnnlAttr = makeAttr();
        if (descriptor.config.outConfs.size() > 1) {
            memory.emplace(poolingIndicesArg, getOutput(1));
        }
    } else {
        OPENVINO_ASSERT(attrs.postOps.empty(), "Reference Pooling does not support fused operations");
        normalizeDilation(runtime->attrs, ports);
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
        ExecutorFactory<PoolingExecutorAttrs> factory({runtime, dnnl ? graph->getScratchPad() : nullptr},
                                                      context,
                                                      descriptors);
        executor = factory.make(memory);
    }
    OPENVINO_ASSERT(executor && executor->update(memory), "Supported Pooling executor is not found for ", name);
    executionArgs = std::move(memory);
    // Retain the requested graph tag for oneDNN; its debug line reports the actual PD (including fallback).
    return dnnl ? descriptor.requestedImpl : executor->implType();
}

}  // namespace ov::intel_cpu
