// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <vector>

#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_pooling.hpp"
#include "nodes/executors/executor_config.hpp"
#include "nodes/executors/executor_implementation.hpp"
#include "nodes/executors/implementations.hpp"
#include "nodes/executors/pooling.hpp"
#include "nodes/executors/ref/ref_pooling.hpp"
#include "utils/arch_macros.h"

#if defined(OV_CPU_WITH_ACL)
#    include "nodes/executors/acl/acl_pooling.hpp"
#endif

namespace ov::intel_cpu {

namespace {

using Config = executor::Config<PoolingExecutorAttrs>;

bool isDnnlDescriptor(const MemoryDesc& src) {
    return src.getType() == MemoryDescType::DnnlBlocked;
}

bool supportsDnnl(const Config& config) {
    // Keep shape-agnostic oneDNN from pruning the planar FP32 reference family.
    return config.descs.count(ARG_SRC) && config.descs.count(ARG_DST) && !config.descs.count(poolingIndicesArg) &&
           isDnnlDescriptor(*config.descs.at(ARG_SRC)) && isDnnlDescriptor(*config.descs.at(ARG_DST));
}

#if defined(OV_CPU_WITH_ACL)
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
           AclPoolingExecutor::isSupported(config.attrs.runtime->attrs,
                                           {config.descs.at(ARG_SRC)},
                                           aclOutputDescs(config.descs));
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
                            [](const PoolingExecutorAttrs& attrs, const MemoryArgs&, const ExecutorContext::CPtr&) {
                                return std::make_shared<AclPoolingExecutor>(attrs.runtime);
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

}  // namespace ov::intel_cpu
