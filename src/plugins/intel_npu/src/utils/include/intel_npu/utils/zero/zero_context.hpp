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
class ZeroContext final : public IContext {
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
     * @brief The registry of the memory allocated on the context. The allocations are made and tracked through the
     * zero_mem helpers, this is exposed so that they can reach the registry.
     */
    inline ZeroMemPool& getZeroMemPool() {
        return _zero_mem_pool;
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
    // are performed through zero_mem helper APIs, which also synchronize updates and cleanup.
    ZeroMemPool _zero_mem_pool;

    std::mutex _mutex;

    Logger _log;
};

}  // namespace intel_npu
