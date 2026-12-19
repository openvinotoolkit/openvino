// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "cpu_shape.h"
#include "nodes/executors/pooling.hpp"
#include "nodes/node_config.h"
#include "openvino/core/shape.hpp"

#if defined(OV_CPU_WITH_ACL)
#    include "nodes/executors/executor_config.hpp"
#endif

namespace ov::intel_cpu {

struct PoolingPorts {
    const Shape& inputShape;
    const std::vector<Shape>& outputShapes;
    ov::element::Type inputPrecision;
    const std::vector<ov::element::Type>& outputPrecisions;
    bool dynamic;
};

// Graph copies retain the PortDesc objects until finalization, even when graph filtering compacts its list.
struct PoolingDescriptor {
    NodeConfig config;
    impl_desc_type requestedImpl;
};

using PoolingShapeInfer = std::function<Shape(const Shape&, PoolingAttrs&)>;
using PoolingPostOpsAttr = std::function<dnnl::primitive_attr()>;

bool supportsPoolingIndicesKernel(const ov::Shape& kernel);
bool canFusePooling(const PoolingAttrs& attrs,
                    const PoolingPorts& ports,
                    ov::element::Type dstType,
                    bool perTensor,
                    const std::vector<float>& outputScale,
                    const std::vector<float>& outputShift);

std::vector<PoolingDescriptor> discoverPoolingDescriptors(const PoolingAttrs& attrs,
                                                          const PoolingPorts& ports,
                                                          const ExecutorContext::CPtr& context,
                                                          ov::element::Type fusedPrecision,
                                                          bool firstMatch,
                                                          const std::string& name,
                                                          const PoolingShapeInfer& infer,
                                                          const PoolingPostOpsAttr& makeAttr);

const PoolingDescriptor& findPoolingDescriptor(const std::vector<PoolingDescriptor>& descriptors,
                                               const NodeConfig& selected);

std::optional<NodeConfig> finalizePoolingDescriptor(const PoolingDescriptor& descriptor,
                                                    const NodeConfig& current,
                                                    const NodeConfig& proposed,
                                                    const PoolingAttrs& attrs,
                                                    const PoolingPorts& ports,
                                                    const ExecutorContext::CPtr& context,
                                                    const PoolingShapeInfer& infer,
                                                    const PoolingPostOpsAttr& makeAttr,
                                                    const std::string& name);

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
                                      MemoryArgs& executionArgs);

// Pooling-only helpers shared by the node and the executor registry.
namespace pooling_detail {

bool isDnnlDescriptor(const MemoryDesc& src);
Shape selectionInput(const PoolingAttrs& attrs, const PoolingPorts& ports);

std::vector<PoolingDescriptor> discoverDnnl(const PoolingAttrs& attrs,
                                            const PoolingPorts& ports,
                                            const Shape& dummyInput,
                                            ov::element::Type src,
                                            ov::element::Type dst,
                                            ov::element::Type fusedPrecision,
                                            const ExecutorContext& context,
                                            bool firstMatch,
                                            const std::string& name,
                                            const PoolingShapeInfer& infer,
                                            const PoolingPostOpsAttr& makeAttr);

#if defined(OV_CPU_WITH_ACL)
bool supportsAcl(const executor::Config<PoolingExecutorAttrs>& config);
bool promoteAvgPool(const PoolingAttrs& attrs, const ov::element::Type& srcPrecision);
#endif

}  // namespace pooling_detail

}  // namespace ov::intel_cpu
