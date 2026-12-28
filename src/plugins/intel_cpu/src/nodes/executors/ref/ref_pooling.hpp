// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "nodes/executors/executor_implementation.hpp"
#include "nodes/executors/pooling.hpp"

namespace ov::intel_cpu {

bool supportsRefPooling(const executor::Config<PoolingExecutorAttrs>& config);
ExecutorPtr makeRefPoolingExecutor(const PoolingExecutorAttrs& attrs,
                                   const MemoryArgs& memory,
                                   const ExecutorContext::CPtr& context);

}  // namespace ov::intel_cpu
