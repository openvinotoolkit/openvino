// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>

#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/zero_mem_types.hpp"

namespace intel_npu {

class ZeroMem;

/**
 * @brief A level zero context on an NPU driver, described without any level zero type.
 * @details The handle is the native level zero handle behind a plain pointer. It is null once the context is destroyed.
 */
class IContext {
public:
    virtual void* getHandle() const = 0;

    /**
     * @brief The driver this context was created on, it stays alive as long as the context is used.
     */
    virtual std::shared_ptr<IDriver> getDriver() const = 0;

    /**
     * @brief The memory allocated by the driver on the DDR, queried on this context.
     */
    virtual uint64_t getAllocMemSize() const = 0;

    /**
     * @brief The biggest allocation the driver accepts on this context.
     */
    virtual uint64_t getTotalMemSize() const = 0;

    virtual void setOptions(const uint32_t options) = 0;
    virtual void clearOptions(const uint32_t options) = 0;

    /**
     * @brief Returns a new memory region allocated in this context and registers it.
     * @param bytes Size in bytes of the memory that must be allocated.
     * @param alignment Alignment needed for the memory; it must be a multiple of the standard page size.
     * @param is_input Memory is used only as input or not.
     * @param info What the memory is used for and its optional name, only reported in the logs.
     * @return The memory, which keeps the context alive.
     */
    virtual std::shared_ptr<ZeroMem> allocateMemory(const size_t bytes,
                                                    const size_t alignment,
                                                    const bool is_input = false,
                                                    const AllocationInfo& info = {}) = 0;

    /**
     * @brief Returns an imported shared memory (DMA-BUF on Linux, NT handle on Windows) and registers it.
     * @param is_import_supported Tells if the device can import shared memory handles.
     * @param data Memory to be imported.
     * @param bytes Size in bytes of the memory.
     * @param info What the memory is used for and its optional name, only reported in the logs.
     * @return The memory, which keeps the context alive.
     */
    virtual std::shared_ptr<ZeroMem> importSharedMemory(const bool is_import_supported,
                                                        const void* data,
                                                        const size_t bytes,
                                                        const AllocationInfo& info = {}) = 0;

    /**
     * @brief Returns the already registered memory which contains the range [data, data + bytes]. If the range is not
     * part of this context, the standard allocation is imported, registered and returned.
     * @param is_import_supported Tells if the device can import standard allocations.
     * @param data User memory to be checked.
     * @param bytes Size in bytes of the memory.
     * @param is_input Memory is used only as input or not.
     * @param info What the memory is used for and its optional name, only reported in the logs. It is ignored when the
     * memory is already registered, the existing memory is returned with the purpose and the name it was created with.
     * @return The memory, which keeps the context alive.
     */
    virtual std::shared_ptr<ZeroMem> importStandardAllocation(const bool is_import_supported,
                                                              const void* data,
                                                              const size_t bytes,
                                                              const bool is_input = false,
                                                              const AllocationInfo& info = {}) = 0;

protected:
    virtual ~IContext() = default;
};

}  // namespace intel_npu
