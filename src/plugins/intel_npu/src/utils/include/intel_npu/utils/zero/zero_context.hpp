// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

/**
 * @brief A level zero context created on the NPU driver, together with the options set on it and the registry of the
 * memory allocated on it.
 * @details The context is destroyed together with this object, or earlier through destroy().
 */
class ZeroContext final : public IContext, public std::enable_shared_from_this<ZeroContext> {
public:
    /**
     * @param driver The driver the context is created on. It gives the graph extension table.
     * @param contextExtTable The table of the context extension, used to set the options of the context.
     */
    ZeroContext(const std::shared_ptr<IDriver>& driver,
                const std::shared_ptr<ze_context_npu_dditable_ext_curr_t>& contextExtTable);

    ZeroContext(const ZeroContext&) = delete;
    ZeroContext& operator=(const ZeroContext&) = delete;

    ~ZeroContext();

    void* getHandle() const override {
        return _context.load();
    }
    std::shared_ptr<IDriver> getDriver() const override {
        return _driver;
    }

    /**
     * @brief The memory allocated by the driver on the DDR, queried on this context.
     */
    uint64_t getAllocMemSize() const override;

    /**
     * @brief The biggest allocation the driver accepts on this context.
     */
    uint64_t getTotalMemSize() const override;

    void setOptions(const uint32_t options) override;
    void clearOptions(const uint32_t options) override;

    /**
     * @brief The memory allocations of IContext, with the same default values. The object must be owned by a
     * std::shared_ptr, the returned memory shares the ownership of the context.
     */
    std::shared_ptr<ZeroMem> allocateMemory(const size_t bytes,
                                            const size_t alignment,
                                            const bool is_input = false,
                                            const AllocationInfo& info = {}) override;
    std::shared_ptr<ZeroMem> importSharedMemory(const bool is_import_supported,
                                                const void* data,
                                                const size_t bytes,
                                                const AllocationInfo& info = {}) override;
    std::shared_ptr<ZeroMem> importStandardAllocation(const bool is_import_supported,
                                                      const void* data,
                                                      const size_t bytes,
                                                      const bool is_input = false,
                                                      const AllocationInfo& info = {}) override;

    /**
     * @brief The registry of the memory allocated on this context, exposed so that the tests can check what is
     * registered.
     */
    ZeroMemPool& getZeroMemPool() {
        return _zero_mem_pool;
    }

    /**
     * @brief Clears the memory pool and destroys the level zero context. Does nothing if it is already destroyed.
     */
    void destroy();

private:
    void setProperties();
    void destroyLocked();

    std::shared_ptr<IDriver> _driver;
    std::shared_ptr<ze_context_npu_dditable_ext_curr_t> _context_ext_table;

    std::atomic<ze_context_handle_t> _context{nullptr};
    uint32_t _context_options = 0;

    // Per-context global registry for ZeroMem tracking.
    // The pool object lives in the context, while all create/import/look-up operations
    // are performed by the pool itself, which also synchronizes updates and cleanup.
    ZeroMemPool _zero_mem_pool;

    std::mutex _mutex;

    Logger _log;
};

}  // namespace intel_npu
