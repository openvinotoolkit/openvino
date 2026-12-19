// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "graph_context.h"

#include <algorithm>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <utility>

#include "cache/multi_cache.h"
#include "config.h"
#include "cpu_parallel.hpp"
#include "dnnl_scratch_pad.h"
#include "memory_control.hpp"
#include "nodes/memory.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/runtime/threading/cpu_streams_executor.hpp"
#include "openvino/runtime/threading/istreams_executor.hpp"
#include "sub_memory_manager.hpp"
#include "weights_cache.hpp"

namespace ov::intel_cpu {

GraphContext::GraphContext(Config config,
                           WeightsSharing::Ptr w_cache,
                           bool isGraphQuantized,
                           ov::threading::IStreamsExecutor::Ptr streamExecutor,
                           std::shared_ptr<CpuParallel> cpuParallel,
                           std::shared_ptr<SubMemoryManager> sub_memory_manager)
    : m_config(std::move(config)),
      m_weightsCache(std::move(w_cache)),
      m_rtParamsCache(std::make_shared<MultiCache>(m_config.rtCacheCapacity)),
      m_snippetsParamsCache(std::make_shared<MultiCache>(m_config.snippetsCacheCapacity)),
      m_isGraphQuantizedFlag(isGraphQuantized),
      m_streamExecutor(std::move(streamExecutor)),
      m_cpuParallel(std::move(cpuParallel)),
      m_subMemoryManager(std::move(sub_memory_manager)),

      m_memoryStatesRegister(std::make_shared<node::MemoryStatesRegister>()),
      m_auxiliaryNetworkMemoryControl(std::make_shared<NetworkMemoryControl>()),
      m_memoryControl(m_auxiliaryNetworkMemoryControl->createMemoryControlUnit("main")) {
    int numaNodeId = 0;
    if (m_streamExecutor) {
        m_cpuStreamExecutor = std::dynamic_pointer_cast<ov::threading::CPUStreamsExecutor>(m_streamExecutor);
        // a negative id means the stream is not bound to a NUMA node
        numaNodeId = m_cpuStreamExecutor ? m_cpuStreamExecutor->get_numa_node_id() : 0;
        m_numaNodeId = std::max(0, numaNodeId);
        auto nNumaNodes = get_num_numa_nodes();
        if (m_numNumaNodes < nNumaNodes) {
            m_numNumaNodes = nNumaNodes;
        }
    }
    // primitive/executors can be shared across sub-stream
    // but scratch pad cannot be shared.
    int numaNum = std::max(m_numaNodeId + 1, m_numNumaNodes);
    const bool cpu_numa_binding = m_config.streamExecutorConfig.get_cpu_numa_binding();
    for (int i = 0; i < numaNum; i++) {
        m_rtScratchPads.push_back(std::make_shared<DnnlScratchPad>(getEngine(), cpu_numa_binding ? i : -1));
    }

    if (!m_cpuParallel) {
        m_cpuParallel = std::make_shared<CpuParallel>(m_config.tbbPartitioner);
    }
}

const dnnl::engine& GraphContext::getEngine() {
    static const dnnl::engine eng(dnnl::engine::kind::cpu, 0);
    return eng;
}

}  // namespace ov::intel_cpu
