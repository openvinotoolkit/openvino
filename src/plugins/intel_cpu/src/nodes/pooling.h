// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cpu_shape.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "nodes/executors/pooling_descriptors.hpp"
#include "nodes/node_config.h"
#include "oneapi/dnnl/dnnl.hpp"
#include "openvino/core/node.hpp"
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
    void setPostOps(dnnl::primitive_attr& attr);

    PoolingPorts getPoolingPorts() const;
    PoolingShapeInfer getPoolingShapeInfer();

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
