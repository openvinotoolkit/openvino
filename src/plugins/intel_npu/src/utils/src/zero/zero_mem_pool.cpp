// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_mem_pool.hpp"

#ifdef NPU_PLUGIN_DEVELOPER_BUILD
#    include <cstdlib>
#endif

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {

std::shared_ptr<ZeroMem> ZeroMemPool::allocate_memory(const std::shared_ptr<IContext>& context,
                                                      const size_t bytes,
                                                      const size_t alignment,
                                                      const bool is_input,
                                                      const AllocationInfo& info) {
    auto zero_memory =
        std::shared_ptr<ZeroMem>(new ZeroMem(context, bytes, alignment, is_input, info), [context, this](ZeroMem* ptr) {
            delete_pool_entry(ptr);
        });

    std::lock_guard<std::mutex> lock(mem_pool_mutex);
    {
        // lock the deleter_lock only for this scope
        std::lock_guard<std::mutex> deleter_lock(mem_pool_deleter_mutex);
        update_pool(zero_memory);
    }

    return zero_memory;
}

std::shared_ptr<ZeroMem> ZeroMemPool::import_shared_memory(const std::shared_ptr<IContext>& context,
                                                           const bool is_import_supported,
                                                           const void* data,
                                                           const size_t bytes,
                                                           const AllocationInfo& info) {
    auto zero_memory =
        std::shared_ptr<ZeroMem>(new ZeroMem(context, is_import_supported, data, bytes, false, false, info),
                                 [context, this](ZeroMem* ptr) {
                                     delete_pool_entry(ptr);
                                 });

    std::lock_guard<std::mutex> lock(mem_pool_mutex);
    {
        // lock the deleter_lock only for this scope
        std::lock_guard<std::mutex> deleter_lock(mem_pool_deleter_mutex);
        update_pool(zero_memory);
    }

    return zero_memory;
}

std::shared_ptr<ZeroMem> ZeroMemPool::import_standard_allocation_memory(const std::shared_ptr<IContext>& context,
                                                                        const bool is_import_supported,
                                                                        const void* data,
                                                                        const size_t bytes,
                                                                        const bool is_input,
                                                                        const AllocationInfo& info) {
    bool out_of_bounds = false;
    {
        std::lock_guard<std::mutex> lock(mem_pool_mutex);
        std::unique_lock<std::mutex> deleter_lock(mem_pool_deleter_mutex);

        auto memory_id =
            zeroUtils::get_l0_context_memory_allocation_id(static_cast<ze_context_handle_t>(context->getHandle()),
                                                           data);
        if (memory_id == 0) {
            // try to import memory if it isn't part of the same zero context
            return import_standard_allocation(context, is_import_supported, data, bytes, is_input, info);
        }

        auto& zero_mem_pool = mem_pool;
        auto& notify_zero_mem_pool = notify_mem_pool;

        if (zero_mem_pool.find(memory_id) != zero_mem_pool.end()) {
            // found one weak pointer in the pool; check it if it's valid
            auto obj = zero_mem_pool.at(memory_id).lock();
            if (obj) {
                auto user_addr_end = static_cast<uint8_t*>(const_cast<void*>(data)) + bytes;
                auto host_addr_end = static_cast<uint8_t*>(obj->data()) + obj->size();
                if (user_addr_end <= host_addr_end) {
                    return obj;
                }
                deleter_lock.unlock();
                obj.reset();
                out_of_bounds = true;
            } else {
                // shared_ptr counter is 0, we can not lock memory; wait until the deleter frees the memory
                std::shared_future<void> done_future = notify_zero_mem_pool[memory_id].get_future().share();
                // allow (any) deleter to be executed. it will remove the pool entry and deallocate the level zero
                // memory
                deleter_lock.unlock();
                // waiting for the corresponding deleter to be executed
                done_future.wait();
                deleter_lock.lock();
                notify_zero_mem_pool.erase(memory_id);

                // import again memory after make sure it is destroyed
                return import_standard_allocation(context, is_import_supported, data, bytes, is_input, info);
            }
        }
    }
    if (out_of_bounds) {
        throw ZeroMemException("Tensor memory range is out of bounds of the allocated host memory");
    }

    throw ZeroMemException("Unexpected error");
}

std::shared_ptr<ZeroMem> ZeroMemPool::import_standard_allocation(const std::shared_ptr<IContext>& context,
                                                                 const bool is_import_supported,
                                                                 const void* data,
                                                                 const size_t bytes,
                                                                 const bool is_input,
                                                                 const AllocationInfo& info) {
    auto zero_memory =
        std::shared_ptr<ZeroMem>(new ZeroMem(context, is_import_supported, data, bytes, is_input, true, info),
                                 [context, this](ZeroMem* ptr) {
                                     auto memory_id = ptr->id();
                                     auto& notify_zero_mem_pool = notify_mem_pool;
                                     delete_pool_entry(ptr);

                                     std::unique_lock<std::mutex> deleter_lock(mem_pool_deleter_mutex);
                                     if (notify_zero_mem_pool.find(memory_id) != notify_zero_mem_pool.end()) {
                                         notify_zero_mem_pool.at(memory_id).set_value();
                                     }
                                 });

    update_pool(zero_memory);
    return zero_memory;
}

void ZeroMemPool::update_pool(const std::shared_ptr<ZeroMem>& zero_memory) {
    auto& zero_mem_pool = mem_pool;
    auto pair = std::make_pair(zero_memory->id(), zero_memory);

#ifdef NPU_PLUGIN_DEVELOPER_BUILD
    if (zero_mem_pool.find(zero_memory->id()) != zero_mem_pool.end()) {
        if (zero_mem_pool.at(zero_memory->id()).lock()) {
            // Abort instead of throw: this is a programming-error invariant violation.
            // Throwing here could cause a deadlock if the caller holds
            // _zero_mem_pool_deleter_mutex, because stack unwinding would destroy
            // zero_memory whose custom deleter re-acquires the same mutex.
            Logger log("ZeroMemPool", Logger::global().level());
            log.error("Memory exists, at this point id shall not be used!");
            std::abort();
        }
    }
#endif

    zero_mem_pool.emplace(pair);
}

void ZeroMemPool::delete_pool_entry(ZeroMem* zero_memory) {
    auto& zero_mem_pool = mem_pool;
    std::unique_lock<std::mutex> deleter_lock(mem_pool_deleter_mutex);
    zero_mem_pool.erase(zero_memory->id());
    delete zero_memory;
}

}  // namespace intel_npu
