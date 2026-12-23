// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "intel_npu/utils/zero/zero_mem_types.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu {

class IContext;
class ZeroMem;

/**
 * @brief Per-context registry of tracked Level Zero memory objects.
 * @details Stores weak references to imported and allocated ZeroMem instances together with the synchronization
 * primitives used to serialize pool updates and coordinate pool entry removal with re-import attempts.
 * The pool is owned by the context, so it is global for a given Level Zero context. Only ZeroContext can allocate or
 * import memory through it, everybody else must use IContext.
 */
struct ZeroMemPool {
    void clear() {
        std::scoped_lock lock(mem_pool_mutex, mem_pool_deleter_mutex);
        if (!notify_mem_pool.empty()) {
            OPENVINO_THROW("Zero memory notification pool is not empty during pool cleanup");
        }
        mem_pool.clear();
    }

    // Tracks Level Zero allocations and imported memory by allocation ID without extending their lifetime.
    std::unordered_map<uint64_t, std::weak_ptr<ZeroMem>> mem_pool;
    // Signals completion of asynchronous pool entry removal before a standard allocation is imported again.
    std::unordered_map<uint64_t, std::promise<void>> notify_mem_pool;
    // Serializes pool lookups and mutations.
    std::mutex mem_pool_mutex;
    // Coordinates custom deleters with standard-allocation import paths.
    std::mutex mem_pool_deleter_mutex;

private:
    friend class ZeroContext;

    // The operations behind the memory allocations of IContext, see icontext.hpp for their description. They either
    // allocate or import memory in the level zero context, and add an entry into this pool for the tracking ID that
    // corresponds to that allocation. The returned memory keeps the context alive, this pool must be owned by that
    // context.
    std::shared_ptr<ZeroMem> allocate_memory(const std::shared_ptr<IContext>& context,
                                             const size_t bytes,
                                             const size_t alignment,
                                             const bool is_input,
                                             const AllocationInfo& info);

    std::shared_ptr<ZeroMem> import_shared_memory(const std::shared_ptr<IContext>& context,
                                                  const bool is_import_supported,
                                                  const void* data,
                                                  const size_t bytes,
                                                  const AllocationInfo& info);

    std::shared_ptr<ZeroMem> import_standard_allocation_memory(const std::shared_ptr<IContext>& context,
                                                               const bool is_import_supported,
                                                               const void* data,
                                                               const size_t bytes,
                                                               const bool is_input,
                                                               const AllocationInfo& info);

    // Imports a standard allocation which is not yet known by the level zero context, the caller must hold
    // mem_pool_mutex
    std::shared_ptr<ZeroMem> import_standard_allocation(const std::shared_ptr<IContext>& context,
                                                        const bool is_import_supported,
                                                        const void* data,
                                                        const size_t bytes,
                                                        const bool is_input,
                                                        const AllocationInfo& info);

    void update_pool(const std::shared_ptr<ZeroMem>& zero_memory);

    void delete_pool_entry(ZeroMem* zero_memory);
};

}  // namespace intel_npu
