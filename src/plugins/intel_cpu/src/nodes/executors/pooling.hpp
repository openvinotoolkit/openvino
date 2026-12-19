// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "executor.hpp"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/op/util/attr_types.hpp"
#include "post_ops.hpp"

namespace ov::intel_cpu {

struct PoolingAttrs {
    bool exclude_pad = false;
    bool auto_pad = false;

    op::PadType pad_type = op::PadType::EXPLICIT;
    Algorithm algorithm = Algorithm::PoolingMax;

    op::RoundingType rounding = op::RoundingType::FLOOR;

    std::vector<ptrdiff_t> stride;
    std::vector<ptrdiff_t> kernel;
    std::vector<ptrdiff_t> dilation;

    std::vector<ptrdiff_t> data_pad_begin;
    std::vector<ptrdiff_t> data_pad_end;

    /// Effective padding. Used to define correct output shape by oneDNN
    /// reshape formula: (iw - kernel + pad_l + pad_r) / strides[i - 2] + 1
    /// should be passed into pooling desc constructor.
    std::vector<ptrdiff_t> effective_pad_begin;
    std::vector<ptrdiff_t> effective_pad_end;

    /// Effective dilation. Used to define correct dilation for OneDNN.
    /// For OneDNN default dilation is vector of zero
    std::vector<ptrdiff_t> effective_dilation;

    PostOps postOps;
};

// The node refreshes this snapshot before update(), after shape inference and memory allocation.
struct PoolingRuntimeParams {
    PoolingAttrs attrs;
    dnnl::primitive_attr dnnlAttr;
    dnnl::algorithm dnnlAlgorithm = dnnl::algorithm::undef;
    impl_desc_type requestedImpl = impl_desc_type::undef;
#ifdef CPU_DEBUG_CAPS
    std::string nodeName;
#endif
};

struct PoolingExecutorAttrs {
    std::shared_ptr<const PoolingRuntimeParams> runtime;
    DnnlScratchPadPtr scratchPad;
};

inline constexpr char poolingAclExecutorName[] = "pooling_acl";
inline constexpr char poolingDnnlExecutorName[] = "pooling_dnnl";
inline constexpr char poolingRefExecutorName[] = "pooling_ref";
inline constexpr int poolingIndicesArg = ARG_DST + 1;

class PoolingExecutor {
public:
    explicit PoolingExecutor(ExecutorContext::CPtr context);
    virtual bool init(const PoolingAttrs& poolingAttrs,
                      const std::vector<MemoryDescPtr>& srcDescs,
                      const std::vector<MemoryDescPtr>& dstDescs,
                      const dnnl::primitive_attr& attr) = 0;

    virtual void exec(const std::vector<MemoryCPtr>& src,
                      const std::vector<MemoryPtr>& dst,
                      std::unordered_map<int, MemoryPtr> postOpsArgs) = 0;
    virtual ~PoolingExecutor() = default;

    [[nodiscard]] virtual impl_desc_type getImplType() const = 0;

protected:
    PoolingAttrs poolingAttrs;
    const ExecutorContext::CPtr context;
};

using PoolingExecutorPtr = std::shared_ptr<PoolingExecutor>;
using PoolingExecutorCPtr = std::shared_ptr<const PoolingExecutor>;

class PoolingExecutorBuilder {
public:
    virtual ~PoolingExecutorBuilder() = default;
    [[nodiscard]] virtual bool isSupported(const PoolingAttrs& poolingAttrs,
                                           const std::vector<MemoryDescPtr>& srcDescs,
                                           const std::vector<MemoryDescPtr>& dstDescs) const = 0;
    [[nodiscard]] virtual PoolingExecutorPtr makeExecutor(ExecutorContext::CPtr context) const = 0;
};

using PoolingExecutorBuilderPtr = std::shared_ptr<PoolingExecutorBuilder>;
using PoolingExecutorBuilderCPtr = std::shared_ptr<const PoolingExecutorBuilder>;

}  // namespace ov::intel_cpu
