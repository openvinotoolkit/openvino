// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "nodes/executors/common/philox_uniform_executor.hpp"
#include "nodes/executors/common/philox_uniform_executor_base.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_implementation.hpp"
#include "nodes/executors/implementation_utils.hpp"
#include "nodes/executors/implementations.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "utils/arch_macros.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include "nodes/executors/memory_arguments.hpp"
#    include "nodes/executors/x64/philox_uniform_jit_executor.hpp"
#endif

namespace ov::intel_cpu {

// clang-format off
template <>
const std::vector<ExecutorImplementation<PhiloxUniformAttrs>>& getImplementations() {
    static const std::vector<ExecutorImplementation<PhiloxUniformAttrs>> implementations {
        OV_CPU_INSTANCE_X64(
            "philox_uniform_jit_executor",
            ExecutorType::Jit,
            OperationType::PhiloxUniform,
            [](const PhiloxUniformConfig& config) -> bool {
                return PhiloxUniformExecutorBase::supports(config);
            },
            HasNoOptimalConfig<PhiloxUniformAttrs>{},
            // The kernel can fail to compile for a precision: the executor then rejects update() and the common
            // implementation takes over.
            [](const PhiloxUniformAttrs&, const MemoryArgs&) -> bool {
                return true;
            },
            CreateDefault<PhiloxUniformJitExecutor, PhiloxUniformAttrs>{}
        )
        OV_CPU_INSTANCE_COMMON(
            "philox_uniform_common_executor",
            ExecutorType::Common,
            OperationType::PhiloxUniform,
            [](const PhiloxUniformConfig& config) -> bool {
                return PhiloxUniformExecutorBase::supports(config);
            },
            HasNoOptimalConfig<PhiloxUniformAttrs>{},
            AcceptsAnyShape<PhiloxUniformAttrs>,
            CreateDefault<PhiloxUniformExecutor, PhiloxUniformAttrs>{}
        )
    };

    return implementations;
}
// clang-format on

}  // namespace ov::intel_cpu
