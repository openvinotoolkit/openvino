// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_pooling.hpp"

#include <oneapi/dnnl/dnnl_types.h>

#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/primitive_attr.hpp"
#include "common/primitive_hashing.hpp"
#include "common/primitive_hashing_utils.hpp"
#include "common/utils.hpp"
#include "cpu_memory.h"
#include "dnnl_extension_utils.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/pooling.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "thread_pool_imp.hpp"
#include "utils/debug_capabilities.h"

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
                                                                  const dnnl::primitive_attr& attr) {
    OPENVINO_ASSERT(algorithm != dnnl::algorithm::undef, "Unsupported pooling type");
    auto convert = [](const std::vector<ptrdiff_t>& dims) {
        return dnnl::memory::dims(dims.begin(), dims.end());
    };
    // oneDNN requires effective padding to produce the selected destination shape.
    return {engine,
            dnnl::prop_kind::forward_inference,
            algorithm,
            src,
            dst,
            convert(stride),
            convert(kernel),
            convert(dilation),
            convert(padBegin),
            convert(padEnd),
            attr,
            true};
}

namespace {

struct PoolingKey {
    DnnlMemoryDescCPtr inp;
    DnnlMemoryDescCPtr out;
    std::vector<ptrdiff_t> stride;
    std::vector<ptrdiff_t> kernel;
    std::vector<ptrdiff_t> effectivePadBegin;
    std::vector<ptrdiff_t> effectivePadEnd;
    std::vector<ptrdiff_t> effectiveDilation;
    std::vector<ptrdiff_t> dataPadEnd;
    dnnl::primitive_attr attr;
    dnnl::algorithm algorithm;
    impl_desc_type implType;

    [[nodiscard]] size_t hash() const {
        using namespace dnnl::impl;
        using namespace dnnl::impl::primitive_hashing;
        size_t seed = 0;
        seed = hash_combine(seed, get_md_hash(*inp->getDnnlDesc().get()));
        seed = get_vector_hash(seed, stride);
        seed = get_vector_hash(seed, kernel);
        seed = get_vector_hash(seed, effectivePadBegin);
        seed = get_vector_hash(seed, effectivePadEnd);
        seed = get_vector_hash(seed, effectiveDilation);
        seed = get_vector_hash(seed, dataPadEnd);
        seed = hash_combine(seed, get_md_hash(*out->getDnnlDesc().get()));
        seed = hash_combine(seed, get_attr_hash(*attr.get()));
        seed = hash_combine(seed, algorithm);
        return hash_combine(seed, implType);
    }

    bool operator==(const PoolingKey& rhs) const {
        return (inp == rhs.inp || inp->getDnnlDesc() == rhs.inp->getDnnlDesc()) &&
               (out == rhs.out || out->getDnnlDesc() == rhs.out->getDnnlDesc()) && stride == rhs.stride &&
               kernel == rhs.kernel && effectivePadBegin == rhs.effectivePadBegin &&
               effectivePadEnd == rhs.effectivePadEnd && effectiveDilation == rhs.effectiveDilation &&
               dataPadEnd == rhs.dataPadEnd && *attr.get() == *rhs.attr.get() && algorithm == rhs.algorithm &&
               implType == rhs.implType;
    }
};

// Cache only the primitive and metadata. Stream, scratchpad and bindings belong to the executor instance.
struct PoolingPrimitive {
    explicit PoolingPrimitive(const dnnl::pooling_forward::primitive_desc& pd)
        : primitive(pd),
          scratchPadDesc(DnnlExtensionUtils::makeDescriptor(pd.scratchpad_desc())),
          implType(parse_impl_name(pd.impl_info_str())) {}

    dnnl::pooling_forward primitive;
    MemoryDescPtr scratchPadDesc;
    impl_desc_type implType;
};

class DnnlPoolingExecutor final : public Executor {
public:
    DnnlPoolingExecutor(PoolingExecutorAttrs attrs, ExecutorContext::CPtr context)
        : m_attrs(std::move(attrs)),
          m_context(std::move(context)),
          m_stream(make_stream(m_context->getEngine(), m_context->getThreadPool())) {}

    bool update(const MemoryArgs& memory) override {
        const auto& params = *m_attrs.runtime;
        const auto& attrs = params.attrs;
        const auto srcDesc = memory.at(ARG_SRC)->getDescWithType<DnnlMemoryDesc>();
        const auto dstDesc = memory.at(ARG_DST)->getDescWithType<DnnlMemoryDesc>();
        const PoolingKey key{srcDesc,
                             dstDesc,
                             attrs.stride,
                             attrs.kernel,
                             attrs.effective_pad_begin,
                             attrs.effective_pad_end,
                             attrs.effective_dilation,
                             attrs.data_pad_end,
                             params.dnnlAttr,
                             params.dnnlAlgorithm,
                             params.requestedImpl};
        const auto& engine = m_context->getEngine();
        m_primitive = m_context->getRuntimeCache()
                          ->getOrCreate(key,
                                        [&engine](const PoolingKey& key) {
                                            auto pd = createDnnlPoolingDescriptor(engine,
                                                                                  key.inp->getDnnlDesc(),
                                                                                  key.out->getDnnlDesc(),
                                                                                  key.algorithm,
                                                                                  key.stride,
                                                                                  key.kernel,
                                                                                  key.effectivePadBegin,
                                                                                  key.effectivePadEnd,
                                                                                  key.effectiveDilation,
                                                                                  key.attr);
                                            auto first = dnnl::pooling_forward::primitive_desc(pd.get());
                                            return std::make_shared<const PoolingPrimitive>(
                                                DnnlExtensionUtils::find_implementation(pd, key.implType) ? pd : first);
                                        })
                          .first;
        if (!m_scratchPad || !m_scratchPad->getDesc().isCompatible(*m_primitive->scratchPadDesc)) {
            m_scratchPad = m_attrs.scratchPad->createScratchPadMem(m_primitive->scratchPadDesc);
        }

        m_args.clear();
        for (const auto& [arg, mem] : memory) {
            auto dnnlArg = arg;
            if (arg == ARG_SRC) {
                dnnlArg = DNNL_ARG_SRC;
            } else if (arg == ARG_DST) {
                dnnlArg = DNNL_ARG_DST;
            }
            m_args.emplace(dnnlArg, mem->getPrimitive());
        }
        m_args.emplace(DNNL_ARG_SCRATCHPAD, m_scratchPad->getPrimitive());
#ifdef CPU_DEBUG_CAPS
        // Report the cached primitive actually bound to this node, including first-PD fallback.
        DEBUG_LOG("verbose##",
                  params.nodeName,
                  "##",
                  DnnlExtensionUtils::query_pd_info(m_primitive->primitive.get_primitive_desc()),
                  "\n");
#endif
        return true;
    }

    void execute(const MemoryArgs& /*memory*/) override {
        // IMemory updates the data handles of these bound oneDNN memories when buffers are rebound.
        m_primitive->primitive.execute(m_stream, m_args);
    }

    [[nodiscard]] impl_desc_type implType() const override {
        return m_primitive->implType;
    }

    void moveMemToNumaNode(int numaId) override {
        if (m_numaId == numaId) {
            return;
        }
        // Match Node's prior policy: rebind from the graph's scratchpad on a NUMA transition.
        if (m_scratchPad) {
            m_scratchPad = m_attrs.scratchPad->createScratchPadMem(m_scratchPad->getDescPtr());
            m_args[DNNL_ARG_SCRATCHPAD] = m_scratchPad->getPrimitive();
        }
        m_numaId = numaId;
    }

private:
    const PoolingExecutorAttrs m_attrs;
    const ExecutorContext::CPtr m_context;
    const dnnl::stream m_stream;
    std::shared_ptr<const PoolingPrimitive> m_primitive;
    MemoryPtr m_scratchPad;
    std::unordered_map<int, dnnl::memory> m_args;
    int m_numaId = -1;
};

}  // namespace

ExecutorPtr makeDnnlPoolingExecutor(const PoolingExecutorAttrs& attrs, const ExecutorContext::CPtr& context) {
    return std::make_shared<DnnlPoolingExecutor>(attrs, context);
}

}  // namespace ov::intel_cpu
