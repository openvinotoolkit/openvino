// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/zero_mem_types.hpp"

namespace intel_npu {

struct ZeroMemPool;

class ZeroMem final {
public:
    ZeroMem() = delete;

    /**
     * @brief Return allocated memory
     */
    void* data();

    /**
     * @brief Return size of the allocated memory
     */
    size_t size();

private:
    friend struct ZeroMemPool;

    /**
     * @brief Allocates a new memory region in the given level zero context.
     * @param context The context the memory is allocated in, it is kept to outlive the memory.
     * @param bytes Size in bytes of the memory that must be allocated.
     * @param alignment Alignment needed for the memory; it must be a multiple of the standard page size
     * @param is_input Optimize reads from this buffer. Specific level zero flags will be used for allocation in case
     * the buffer is intended to be used as an input.
     * @param info What the memory is used for and its optional name, only reported in the logs.
     */
    ZeroMem(const std::shared_ptr<IContext>& context,
            const size_t bytes,
            const size_t alignment,
            const bool is_input,
            const AllocationInfo& info = {});

    /**
     * @brief Imports an already allocated memory into the given level zero context.
     * @param context The context the memory is imported into, it is kept to outlive the memory.
     * @param is_import_supported Tells if the device can import this kind of memory, the standard allocations or the
     * shared handles, depending on standard_allocation.
     * @param data Memory to be imported
     * @param bytes Size in bytes of the memory that must be allocated.
     * @param is_input Optimize reads from this buffer. Specific level zero flags will be used for allocation in case
     * the buffer is intended to be used as an input.
     * @param standard_allocation If a CPU standard allocation is shared it must be set to true. Otherwise it will try
     * to import DMA-BUF (on Linux) or WIN32 (on Windows) memory.
     * @param info What the memory is used for and its optional name, only reported in the logs.
     */
    ZeroMem(const std::shared_ptr<IContext>& context,
            const bool is_import_supported,
            const void* data,
            const size_t bytes,
            const bool is_input,
            const bool standard_allocation,
            const AllocationInfo& info = {});

    /**
     * @brief Return memory id of the allocated memory
     */
    uint64_t id();

    void log_allocation() const;

    ~ZeroMem();

    std::shared_ptr<IContext> _context;
    Logger _logger;

    void* _ptr = nullptr;
    size_t _size = 0;
    uint64_t _id = 0;
    memory_purpose _purpose = memory_purpose::unknown;
    std::string _name;
    const char* _alloc_type = "unknown";
};

/**
 * @brief Default Zero Memory exception for the cases when we can not import a memory from the given tensor and must
 * fallback on allocating a new zero memory and do memcpy
 */
class ZeroMemException final : public std::runtime_error {
public:
    explicit ZeroMemException(const std::string& msg) : std::runtime_error(msg) {}
};
}  // namespace intel_npu
