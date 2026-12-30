// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>

namespace intel_npu {

class IExtTables;

/**
 * @brief The NPU driver, described without any level zero type.
 * @details The handle is the native level zero handle behind a plain pointer. The versions are the ones negotiated
 * with the driver, an extension that is not supported has the version 0.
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
    // The command queue can be created with the device sync option, so the inferences of a queue run one after another
    virtual bool isCommandQueueDeviceSyncSupported() const = 0;
    virtual bool isExternalMemoryMappingSupported() const = 0;

    /**
     * @brief The extension tables of the driver. They are described by their own interface, which is the only place
     * where the level zero types are needed, so this header stays free of them.
     */
    virtual std::shared_ptr<IExtTables> getExtTables() const = 0;

protected:
    virtual ~IDriver() = default;
};

}  // namespace intel_npu
