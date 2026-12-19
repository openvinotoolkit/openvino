// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <oneapi/dnnl/dnnl.hpp>
#include <vector>

#include "nodes/executors/pooling.hpp"

namespace ov::intel_cpu {

dnnl::pooling_forward::primitive_desc createDnnlPoolingDescriptor(const dnnl::engine& engine,
                                                                  const dnnl::memory::desc& src,
                                                                  const dnnl::memory::desc& dst,
                                                                  dnnl::algorithm algorithm,
                                                                  const std::vector<ptrdiff_t>& stride,
                                                                  const std::vector<ptrdiff_t>& kernel,
                                                                  const std::vector<ptrdiff_t>& padBegin,
                                                                  const std::vector<ptrdiff_t>& padEnd,
                                                                  const std::vector<ptrdiff_t>& dilation,
                                                                  const dnnl::primitive_attr& attr);

ExecutorPtr makeDnnlPoolingExecutor(const PoolingExecutorAttrs& attrs, const ExecutorContext::CPtr& context);

}  // namespace ov::intel_cpu
