// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <optional>
#include <string>
#include <vector>

#include "cpu_shape.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "nodes/executors/pooling.hpp"
#include "nodes/node_config.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/node.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::node {

class Pooling : public Node {
public:
    Pooling(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    void getSupportedDescriptors() override;
    void initSupportedPrimitiveDescriptors() override;
    void selectOptimalPrimitiveDescriptor() override;
    void initDescriptor(const NodeConfig& config) override;
    bool created() const override;
    bool canFuse(const NodePtr& node) const override;
    bool canBeInPlace() const override {
        return false;
    }

    void prepareParams() override;
    void execute(const dnnl::stream& strm) override;
    void executeDynamicImpl(const dnnl::stream& strm) override;

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;

protected:
    AttrPtr initPrimitiveAttr() override;
    void toNumaNodeImpl(int numaNodeID) override;

private:
    // Graph copies retain the PortDesc objects until finalization, even when graph filtering compacts its list.
    struct PoolingDescriptor {
        NodeConfig config;
        impl_desc_type requestedImpl = impl_desc_type::undef;
    };

    static bool supportsPoolingIndicesKernel(const ov::Shape& kernel);
    bool canFusePooling(ov::element::Type dstType,
                        bool perTensor,
                        const std::vector<float>& outputScale,
                        const std::vector<float>& outputShift) const;
    Shape selectionInput() const;
#if defined(OV_CPU_WITH_ACL)
    bool supportsAclProposal(const Shape& srcShape,
                             const ov::element::Type& srcPrecision,
                             const ov::element::Type& dstPrecision) const;
    PoolingDescriptor blockedProposal(LayoutType layout,
                                      ov::element::Type src,
                                      ov::element::Type dst,
                                      impl_desc_type requested) const;
    static bool promoteAvgPool(const PoolingAttrs& attrs, const ov::element::Type& srcPrecision);
#endif

    std::vector<PoolingDescriptor> discoverPoolingDescriptors();
    std::vector<PoolingDescriptor> discoverDnnl(const Shape& dummyInput,
                                                ov::element::Type src,
                                                ov::element::Type dst,
                                                ov::element::Type fusedPrecision);
    const PoolingDescriptor& findPoolingDescriptor(const NodeConfig& selected) const;
    std::optional<NodeConfig> finalizePoolingDescriptor(const NodeConfig& current, const NodeConfig& proposed);
    impl_desc_type preparePoolingExecutor(MemoryArgs memory);

    static bool isDnnlDescriptor(const MemoryDesc& src);
    static MemoryDescArgs graphDescriptors(const NodeConfig& config);
    static void setEffectiveAttributes(PoolingAttrs& attrs, const Shape& inShape, const Shape& outShape);
    static dnnl::algorithm poolingAlgorithm(const PoolingAttrs& attrs);
    void normalizeDilation(PoolingAttrs& attrs) const;
    PoolingAttrs dnnlDiscoveryAttrs(const Shape& dummyInput) const;
    dnnl::pooling_forward::primitive_desc makeDnnlDescriptor(const MemoryDescArgs& descs,
                                                             const Shape& dummyInput,
                                                             PoolingAttrs attrs);
    Shape inferPoolingShape(const Shape& input, PoolingAttrs& attrs);
    void setPostOps(dnnl::primitive_attr& attr);

    PoolingAttrs poolingAttrs;
    std::vector<PoolingDescriptor> poolingDescriptors;
    const PoolingDescriptor* selectedDescriptor = nullptr;
    ExecutorContext::CPtr poolingContext;
    std::shared_ptr<PoolingRuntimeParams> runtimeParams;
    ExecutorPtr executor;
    MemoryArgs memoryArgs;
    AttrPtr pAttr;
};

}  // namespace ov::intel_cpu::node
