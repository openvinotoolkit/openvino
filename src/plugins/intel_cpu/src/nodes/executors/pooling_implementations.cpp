// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <utility>
#include <vector>

#include "nodes/executors/dnnl/dnnl_pooling.hpp"
#include "nodes/executors/executor_implementation.hpp"
#include "nodes/executors/implementations.hpp"
#include "nodes/executors/ref/ref_pooling.hpp"
#include "utils/arch_macros.h"

#if defined(OV_CPU_WITH_ACL)
#    include "nodes/executors/acl/acl_pooling.hpp"
#endif

namespace ov::intel_cpu {
namespace {

using Config = executor::Config<PoolingExecutorAttrs>;

bool supportsDnnl(const Config& config) {
    return config.descs.count(ARG_SRC) && config.descs.count(ARG_DST) && !config.descs.count(poolingIndicesArg);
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
    return config.descs.count(ARG_SRC) && config.descs.count(ARG_DST) &&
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
        std::vector<MemoryPtr> dst{memory.at(ARG_DST)};
        if (const auto it = memory.find(poolingIndicesArg); it != memory.end()) {
            dst.push_back(it->second);
        }
        std::vector<MemoryDescPtr> dstDescs;
        dstDescs.reserve(dst.size());
        for (const auto& output : dst) {
            dstDescs.push_back(output->getDescPtr());
        }
        if (!kernel->init(m_runtime->attrs, {src->getDescPtr()}, dstDescs, m_runtime->dnnlAttr)) {
            return false;
        }
        m_src = {src};
        m_dst = std::move(dst);
        m_kernel = std::move(kernel);
        return true;
    }

    void execute() override {
        // ACL imports the current data handles on every invocation, including same-shape rebinding.
        m_kernel->exec(m_src, m_dst, {});
    }

    [[nodiscard]] impl_desc_type implType() const override {
        return m_kernel->getImplType();
    }

private:
    const std::shared_ptr<const PoolingRuntimeParams> m_runtime;
    const ExecutorContext::CPtr m_context;
    std::unique_ptr<AclPoolingExecutor> m_kernel;
    std::vector<MemoryCPtr> m_src;
    std::vector<MemoryPtr> m_dst;
};
#endif

}  // namespace

template <>
const std::vector<ExecutorImplementation<PoolingExecutorAttrs>>& getImplementations() {
    static const std::vector<ExecutorImplementation<PoolingExecutorAttrs>> implementations = {
        OV_CPU_INSTANCE_ACL(poolingAclExecutorName,
                            ExecutorType::Acl,
                            OperationType::Pooling,
                            supportsAcl,
                            nullptr,
                            nullptr,
                            [](const PoolingExecutorAttrs& attrs, const MemoryArgs&, const ExecutorContext::CPtr& ctx) {
                                return std::make_shared<AclPoolingRuntimeExecutor>(attrs.runtime, ctx);
                            })
            OV_CPU_INSTANCE_DNNL(
                poolingDnnlExecutorName,
                ExecutorType::Dnnl,
                OperationType::Pooling,
                supportsDnnl,
                nullptr,
                nullptr,
                [](const PoolingExecutorAttrs& attrs, const MemoryArgs&, const ExecutorContext::CPtr& ctx) {
                    return makeDnnlPoolingExecutor(attrs, ctx);
                }) OV_CPU_INSTANCE_COMMON(poolingRefExecutorName,
                                          ExecutorType::Reference,
                                          OperationType::Pooling,
                                          supportsRefPooling,
                                          nullptr,
                                          nullptr,
                                          makeRefPoolingExecutor)};
    return implementations;
}

}  // namespace ov::intel_cpu
