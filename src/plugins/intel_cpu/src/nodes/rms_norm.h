// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "graph_context.h"
#include "node.h"
#include "openvino/core/node.hpp"
#include "utils/cpu_capabilities.hpp"

namespace ov::intel_cpu::node {

class RMSNorm : public Node {
public:
    RMSNorm(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    void getSupportedDescriptors() override {}
    [[nodiscard]] bool created() const override {
        return getType() == Type::RMS;
    }
    [[nodiscard]] bool needPrepareParams() const override {
        return false;
    }
    void executeDynamicImpl(const dnnl::stream& strm) override {
        execute(strm);
    }
    void initSupportedPrimitiveDescriptors() override;
    void execute(const dnnl::stream& strm) override;
    void createPrimitive() override;
    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;
    static Capabilities requiredCapabilities(const std::shared_ptr<const ov::Node>& op);

private:
    struct Executor {
        virtual void execute(const std::vector<MemoryPtr>& inputs,
                             MemoryPtr output,
                             const CpuParallelPtr& cpu_parallel) = 0;
        virtual ~Executor() = default;
    };

    std::shared_ptr<Executor> m_executor;
    struct RMSNormExecutor;
    friend struct RMSNormKey;

    float m_eps = 0.0F;
};

}  // namespace ov::intel_cpu::node
