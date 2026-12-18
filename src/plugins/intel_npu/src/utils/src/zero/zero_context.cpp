// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_context.hpp"

#include <ze_context_npu_ext.h>

#include "intel_npu/utils/zero/iext_tables.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {

ZeroContext::ZeroContext(const std::shared_ptr<IDriver>& driver,
                         const std::shared_ptr<ze_context_npu_dditable_ext_curr_t>& contextExtTable)
    : _driver(driver),
      _context_ext_table(contextExtTable),
      _log("NPUZeroContext", Logger::global().level()) {
    _log.debug("Initialize");
    OPENVINO_ASSERT(_driver != nullptr, "The driver of the level zero context is null");
    OPENVINO_ASSERT(_context_ext_table != nullptr, "The context extension table of the level zero context is null");

    // Create context - share between the compiler and the backend
    ze_context_desc_t context_desc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, 0, 0};
    ze_context_handle_t ctx = nullptr;
    const auto driver_handle = static_cast<ze_driver_handle_t>(_driver->getHandle());
    THROW_ON_FAIL_FOR_LEVELZERO("zeContextCreate", zeContextCreate(driver_handle, &context_desc, &ctx));
    _context.store(ctx);
    _log.debug("Initialize complete");
}

uint64_t ZeroContext::getAllocMemSize() const {
    const auto graph_table = _driver->getExtTables()->getGraphExt();
    const uint32_t graph_ext_version = graph_table->version();
    // pfnQueryContextMemory was only added to the graph extension in version 1.5; calling it on an older driver
    // would invoke an unimplemented/null function pointer.
    if (graph_ext_version < ZE_MAKE_VERSION(1, 5)) {
        return 0;
    }

    ze_graph_memory_query_t query{};
    ze_result_t result = graph_table->pfnQueryContextMemory(_context.load(), ZE_GRAPH_QUERY_MEMORY_DDR, &query);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnQueryContextMemory", result, *graph_table);

    return query.allocated;
}

#define LEGACY_MAX_MEM_ALLOC_SIZE_BYTES (2147483648)  // 2GB in base-2

// Both the total DDR budget and whether it is a real aggregate budget depend only on the driver's graph_extension
// version and a single driver query, neither of which change for the lifetime of a context: computed once, on the
// first call, and cached for all later callers (every ZeroMem allocation queries this).
void ZeroContext::cacheTotalMemSize() const {
    std::call_once(_total_mem_size_once, [this]() {
        // For drivers with graph_extension < 1.9 we report fixed 2GB max allocation size (old drivers don't support
        // more). For drivers with graph_extension > 1.9 we report the value they return
        const auto graph_table = _driver->getExtTables()->getGraphExt();
        // For drivers with graph_extension < 1.9 we report fixed 2GB max allocation size (old drivers don't support
        // more) For drivers with graph_extension > 1.9 we report the value they return
        const uint32_t graph_ext_version = graph_table->version();

        // pfnQueryContextMemory was only added to the graph extension in version 1.5; calling it on an older driver
        // would invoke an unimplemented/null function pointer, so skip straight to the legacy fallback.
        if (graph_ext_version < ZE_MAKE_VERSION(1, 5)) {
            _cached_total_mem_size = LEGACY_MAX_MEM_ALLOC_SIZE_BYTES;
            _cached_is_total_mem_size_aggregate_budget = false;
            return;
        }

        ze_graph_memory_query_t query{};
        ze_result_t result = graph_table->pfnQueryContextMemory(_context.load(), ZE_GRAPH_QUERY_MEMORY_DDR, &query);
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnQueryContextMemory", result, *graph_table);

        if (graph_ext_version >= ZE_MAKE_VERSION(1, 9)) {
            // we are safe here, can return the value directly from driver
            _cached_total_mem_size = query.total;
            _cached_is_total_mem_size_aggregate_budget = true;
            return;
        }
#if defined(_WIN32) || defined(__CYGWIN__)
        // Special case for windows drivers with graph_extension v 1.8
        if (graph_ext_version == ZE_MAKE_VERSION(1, 8)) {
            // query here returns total system memory in KB, which we need to
            // divide by 2 (OS limitation) and convert to bytes
            _cached_total_mem_size = (query.total << 9);
            _cached_is_total_mem_size_aggregate_budget = true;
            return;
        }
#endif

        // Default for older drivers: return 2GB
        _cached_total_mem_size = LEGACY_MAX_MEM_ALLOC_SIZE_BYTES;
        _cached_is_total_mem_size_aggregate_budget = false;
    });
}

uint64_t ZeroContext::getTotalMemSize() const {
    cacheTotalMemSize();
    return _cached_total_mem_size;
}

bool ZeroContext::isTotalMemSizeAggregateBudget() const {
    cacheTotalMemSize();
    return _cached_is_total_mem_size_aggregate_budget;
}

void ZeroContext::setProperties() {
    ze_context_properties_npu_ext_t context_properties_npu_ext = {ZE_STRUCTURE_TYPE_CONTEXT_PROPERTIES_NPU_EXT,
                                                                  nullptr,
                                                                  _context_options};
    THROW_ON_FAIL_FOR_LEVELZERO("pfnSetProperties",
                                _context_ext_table->pfnSetProperties(_context.load(), &context_properties_npu_ext));
}

void ZeroContext::clearOptions(const uint32_t options) {
    std::lock_guard<std::mutex> lock(_mutex);
    _context_options &= ~options;
    setProperties();
}

void ZeroContext::setOptions(const uint32_t options) {
    std::lock_guard<std::mutex> lock(_mutex);
    _context_options |= options;
    setProperties();
}

void ZeroContext::destroy() {
    std::lock_guard<std::mutex> lock(_mutex);
    destroyLocked();
}

void ZeroContext::destroyLocked() {
    _zero_mem_pool.clear();

    if (!_context.load()) {
        return;
    }

    _log.debug("Performing zeContextDestroy");
    auto result = zeContextDestroy(_context.load());
    if (result == ZE_RESULT_SUCCESS) {
        _context.store(nullptr);
        _log.debug("zeContextDestroy succeeded");
    } else if (result == ZE_RESULT_ERROR_UNINITIALIZED) {
        _context.store(nullptr);
        _log.warning("zeContextDestroy failed to destroy the context; Level zero context was already destroyed");
    } else {
        _log.error("zeContextDestroy failed %#X", uint64_t(result));
    }
}

ZeroContext::~ZeroContext() {
    try {
        destroy();
    } catch (const std::exception& e) {
        _log.error("Exception during context destruction: %s", e.what());
    } catch (...) {
        _log.error("Unknown exception during context destruction");
    }
}

}  // namespace intel_npu
