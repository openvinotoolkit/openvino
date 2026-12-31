// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "cudnn_sdpa_graph.hpp"

namespace cldnn {

class engine;

namespace cudnn {

/// @brief Per-CUDA-context cuDNN state shared by every cuDNN implementation of the plugin.
///
/// cuDNN plans belong to the context they were built in, and a handle must not be used from two
/// threads at the same time. One object per context owns one handle and one graph cache, and the
/// same mutex guards both, so both rules hold by construction. Implementations and the device
/// callables hold a shared_ptr: the object is destroyed by the last user, so plans are released while
/// their context is still alive instead of at process exit.
class cudnn_context : public std::enable_shared_from_this<cudnn_context> {
public:
    static std::shared_ptr<cudnn_context> get(const engine& eng);

    ~cudnn_context();

    cudnn_context(const cudnn_context&) = delete;
    cudnn_context& operator=(const cudnn_context&) = delete;

    CUcontext cu_context() const {
        return m_cu_ctx;
    }

    /// @brief Host-side prepare: returns the cached graph for desc, building it on a miss.
    /// Builds run under the owning CUDA context; a build failure throws.
    std::shared_ptr<const cached_graph> get_or_build(const sdpa_graph_desc& desc);

    /// @brief Graph execution for the device callable: sets the stream and runs the plan under the
    /// mutex that also guards the handle.
    void execute(cudaStream_t stream, const cached_graph& graph, std::unordered_map<int64_t, void*>& variant_pack, void* workspace);

    /// @brief Checks that a native command runs in the context the handle and plans belong to, and
    /// reports the comparison once. Work submitted to another context would use the wrong plan.
    void check_native_context(CUcontext ctx);

    /// @brief Maximum number of graphs cached per CUDA context. A long-lived model produces a distinct
    /// decode descriptor per KV bucket and per batch/head shape, so the least recently used plans that
    /// no prepared step holds are released under the owning context. When every cached plan is held, a
    /// new graph is returned without being cached.
    static constexpr size_t max_cached_graphs = 64;

private:
    struct cached_entry {
        std::shared_ptr<const cached_graph> graph;
        uint64_t last_use = 0;
    };

    explicit cudnn_context(CUcontext ctx);

    void ensure_handle();

    /// @brief Makes room for one entry; returns false when every cached plan is held by a prepared step.
    bool evict_locked();

    CUcontext m_cu_ctx = nullptr;
    cudnnHandle_t m_handle = nullptr;
    std::mutex m_mutex;
    std::unordered_map<sdpa_graph_desc, cached_entry, sdpa_graph_desc_hash> m_cache;
    uint64_t m_use_counter = 0;
    std::atomic<bool> m_native_context_checked{false};
};

}  // namespace cudnn
}  // namespace cldnn
