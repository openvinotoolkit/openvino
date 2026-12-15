// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

namespace intel_npu {

/**
 * @brief What the plugin asks from the NPU driver, without any level zero type.
 * @details The handle is the native level zero handle behind a plain pointer. The versions are the ones negotiated
 * between the plugin and the driver, an extension that is not supported has the version 0.
 */
class IDriver {
public:
    virtual void* getHandle() const = 0;

    virtual uint32_t getApiVersion() const = 0;
    virtual uint32_t getDriverVersion() const = 0;

    virtual uint32_t getMutableCommandListExtVersion() const = 0;
    virtual bool isCommandQueueExtSupported() const = 0;
    virtual bool isLUIDExtSupported() const = 0;
    virtual bool isContextExtSupported() const = 0;
    virtual bool isCommandQueueSetPrioritySupported() const = 0;
    virtual bool isCommandQueueQosSupported() const = 0;
    virtual bool isExternalMemoryMappingSupported() const = 0;

protected:
    virtual ~IDriver() = default;
};

}  // namespace intel_npu
