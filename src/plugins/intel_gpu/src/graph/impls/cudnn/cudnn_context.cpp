// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "cudnn_context.hpp"

// The CUDA interop header warns that it is deprecated in recent DPC++ releases, but the context it
// exposes is the only one that is guaranteed to match the queue the plugin submits on. The warning is
// a #warning directive, which the target silences with -Wno-#warnings.
#include <sycl/backend/cuda.hpp>
#include <sycl/sycl.hpp>

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "sycl/sycl_engine.hpp"

namespace cldnn {
namespace cudnn {

namespace {

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<CUcontext, std::weak_ptr<cudnn_context>>& registry() {
    static std::unordered_map<CUcontext, std::weak_ptr<cudnn_context>> r;
    return r;
}

}  // namespace

cudnn_context::cudnn_context(CUcontext ctx) : m_cu_ctx(ctx) {}

cudnn_context::~cudnn_context() {
    try {
        {
            std::lock_guard<std::mutex> lock(registry_mutex());
            auto it = registry().find(m_cu_ctx);
            if (it != registry().end() && it->second.expired()) {
                registry().erase(it);
            }
        }

        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_handle == nullptr && m_cache.empty()) {
            return;
        }
        // Plans are released under the owning context. cuDNN waits for the device work of a plan when it
        // is destroyed, so work that is still in flight does not make this unsafe.
        cu_context_guard guard(m_cu_ctx);
        m_cache.clear();
        if (m_handle != nullptr) {
            (void)cudnnDestroy(m_handle);
            m_handle = nullptr;
        }
    } catch (const std::exception& e) {
        GPU_DEBUG_LOG << "[cudnn_context] release failed: " << e.what() << std::endl;
    } catch (...) {
        GPU_DEBUG_LOG << "[cudnn_context] release failed with an unknown exception" << std::endl;
    }
}

std::shared_ptr<cudnn_context> cudnn_context::get(const engine& eng) {
    const auto* sycl_eng = dynamic_cast<const sycl::sycl_engine*>(&eng);
    OPENVINO_ASSERT(sycl_eng != nullptr, "[GPU] cuDNN implementations require the SYCL runtime");

    // The queue of the SYCL context is the only stream our work is ordered on, so the context of that
    // context is the one every cuDNN handle and plan has to belong to.
    const auto& sycl_ctx = sycl_eng->get_sycl_context();
#if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    CUcontext cu_ctx = ::sycl::get_native<::sycl::backend::ext_oneapi_cuda>(sycl_ctx);
#if defined(__clang__)
#    pragma clang diagnostic pop
#endif
    OPENVINO_ASSERT(cu_ctx != nullptr, "[GPU] Failed to get the CUDA context of the SYCL context");

    std::lock_guard<std::mutex> lock(registry_mutex());
    auto& slot = registry()[cu_ctx];
    auto res = slot.lock();
    if (!res) {
        res = std::shared_ptr<cudnn_context>(new cudnn_context(cu_ctx));
        slot = res;
        GPU_DEBUG_LOG << "[cudnn_context] created for CUDA context " << static_cast<void*>(cu_ctx) << std::endl;
    }
    return res;
}

void cudnn_context::ensure_handle() {
    if (m_handle != nullptr) {
        return;
    }
    cu_context_guard guard(m_cu_ctx);
    OV_CUDNN_CHECK(cudnnCreate(&m_handle));
    // Graph builds run on the default stream of the context; execution sets the stream per call.
    OV_CUDNN_CHECK(cudnnSetStream(m_handle, nullptr));
}

std::shared_ptr<const cached_graph> cudnn_context::get_or_build(const sdpa_graph_desc& desc) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_cache.find(desc);
    if (it != m_cache.end()) {
        it->second.last_use = ++m_use_counter;
        return it->second.graph;
    }

    // Plans are built and released under the owning context: cuDNN frees a plan's device resources
    // when the plan is destroyed, so eviction runs inside the same guard.
    cu_context_guard guard(m_cu_ctx);
    ensure_handle();
    auto graph = build_sdpa_graph(desc, m_handle);
    GPU_DEBUG_LOG << "[cudnn_context] built graph salt=" << desc.hash() << " q=" << desc.q << " k=" << desc.k << " v=" << desc.v << " o=" << desc.o
                  << " mask=" << static_cast<int>(desc.mask) << " sliding_window=" << desc.sliding_window << " workspace=" << graph->workspace_bytes
                  << std::endl;
    if (!evict_locked()) {
        // Every cached plan is held by a prepared step, so this one is handed out uncached to keep the bound.
        // Its last holder may be on any thread: the release takes the mutex and the owning context like an
        // eviction, and keeps this object, whose handle built the plan, alive until then.
        GPU_DEBUG_LOG << "[cudnn_context] cache full of held graphs, not caching salt=" << desc.hash() << std::endl;
        const cached_graph* raw = graph.get();
        return std::shared_ptr<const cached_graph>(raw, [self = shared_from_this(), graph = std::move(graph)](const cached_graph*) mutable {
            try {
                std::lock_guard<std::mutex> lock(self->m_mutex);
                cu_context_guard guard(self->m_cu_ctx);
                graph.reset();
            } catch (...) {
                // A deleter must not throw; the plan is then released when the capture goes away.
            }
        });
    }
    auto& entry = m_cache[desc];
    entry.graph = std::move(graph);
    entry.last_use = ++m_use_counter;
    return entry.graph;
}

bool cudnn_context::evict_locked() {
    // Only host-side holders are visible here: the runtime may drop a submitted callable, and its plan
    // reference, right after the enqueue. Device work stays valid because releasing a plan waits for it.
    while (m_cache.size() >= max_cached_graphs) {
        auto victim = m_cache.end();
        for (auto it = m_cache.begin(); it != m_cache.end(); ++it) {
            // The cache itself holds one reference; more means a step prepared on the host still holds the plan.
            if (it->second.graph.use_count() > 1) {
                continue;
            }
            if (victim == m_cache.end() || it->second.last_use < victim->second.last_use) {
                victim = it;
            }
        }
        if (victim == m_cache.end()) {
            return false;
        }
        GPU_DEBUG_LOG << "[cudnn_context] evict graph salt=" << victim->first.hash() << std::endl;
        m_cache.erase(victim);
    }
    return true;
}

void cudnn_context::execute(cudaStream_t stream, const cached_graph& graph, std::unordered_map<int64_t, void*>& variant_pack, void* workspace) {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_handle();
    OV_CUDNN_CHECK(cudnnSetStream(m_handle, stream));
    OV_CUDNN_FE_CHECK(graph.graph->execute(m_handle, variant_pack, workspace));
}

void cudnn_context::check_native_context(CUcontext ctx) {
    if (m_native_context_checked.exchange(true)) {
        return;
    }
    // The plan runs on the stream of the native command, so it has to belong to the context that owns
    // the handle and the plans. A mismatch would execute the plan in another context.
    const bool matches = ctx == m_cu_ctx;
    GPU_DEBUG_LOG << "[cudnn_context] native command context " << static_cast<void*>(ctx) << (matches ? " matches " : " differs from ") << "the cuDNN context "
                  << static_cast<void*>(m_cu_ctx) << std::endl;
    OPENVINO_ASSERT(matches, "[GPU] The native command runs in a different CUDA context than the cuDNN handle");
}

}  // namespace cudnn
}  // namespace cldnn
