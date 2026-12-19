// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>

#include "nodes/executors/common/philox_uniform_executor_base.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "onednn/iml_type_mapper.h"

namespace ov::intel_cpu {

// Scalar implementation, available on every architecture.
class PhiloxUniformExecutor final : public PhiloxUniformExecutorBase {
public:
    PhiloxUniformExecutor(const PhiloxUniformAttrs& attrs, const MemoryArgs& memory, ExecutorContext::CPtr context);

    [[nodiscard]] impl_desc_type implType() const override;

private:
    [[nodiscard]] size_t blockElements() const override;

    void generate(size_t ithr,
                  const ThreadParams& params,
                  uint8_t* dst,
                  const void* min,
                  const void* range,
                  uint64_t n,
                  uint64_t counter) const override;
};

}  // namespace ov::intel_cpu
