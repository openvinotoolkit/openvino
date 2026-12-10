// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_context.hpp"

#include <ze_context_npu_ext.h>

#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {

ZeroContext::ZeroContext(const std::shared_ptr<ZeroDriver>& driver)
    : _log("NPUZeroContext", Logger::global().level()),
      _driver(driver) {
    OPENVINO_ASSERT(_driver != nullptr, "The driver of the level zero context is null");

    // Create context - share between the compiler and the backend
    ze_context_desc_t context_desc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, 0, 0};
    ze_context_handle_t ctx = nullptr;
    THROW_ON_FAIL_FOR_LEVELZERO("zeContextCreate", zeContextCreate(_driver->getDriver(), &context_desc, &ctx));
    _context.store(ctx);
    _log.debug("Initialize complete");
}

void ZeroContext::setProperties() {
    ze_context_properties_npu_ext_t context_properties_npu_ext = {ZE_STRUCTURE_TYPE_CONTEXT_PROPERTIES_NPU_EXT,
                                                                  nullptr,
                                                                  _context_options};
    THROW_ON_FAIL_FOR_LEVELZERO(
        "pfnSetProperties",
        _driver->getContextDdiTable().pfnSetProperties(_context.load(), &context_properties_npu_ext));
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
    std::lock_guard<std::mutex> lock(_mutex);
    try {
        destroyLocked();
    } catch (const std::exception& e) {
        _log.error("Exception during context destruction: %s", e.what());
    } catch (...) {
        _log.error("Unknown exception during context destruction");
    }
}

}  // namespace intel_npu
