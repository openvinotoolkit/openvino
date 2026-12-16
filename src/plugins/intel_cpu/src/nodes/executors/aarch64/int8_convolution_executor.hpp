// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"

namespace ov::intel_cpu::aarch64 {

class Int8ConvolutionExecutor : public Executor {
public:
    struct KernelRunner;

    Int8ConvolutionExecutor(const ConvAttrs& attrs, const MemoryArgs& memory, const ExecutorContext::CPtr& context);
    ~Int8ConvolutionExecutor() override;

    static bool supports(const ConvConfig& config);
    static bool supportsU8Oc16Geometry(const VectorDims& input, const VectorDims& weights, const VectorDims& output);

    bool update(const MemoryArgs& /*memory*/) override {
        return true;
    }
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::jit_asimd;
    }

private:
    std::unique_ptr<KernelRunner> m_runner;
};

}  // namespace ov::intel_cpu::aarch64
