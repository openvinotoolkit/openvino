// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_mem_types.hpp"

namespace intel_npu {

namespace zero_mem {
class ZeroMemPoolManager;
}  // namespace zero_mem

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
    friend class zero_mem::ZeroMemPoolManager;

    /**
     * @brief Allocates a new memory region in the level zero context provided through init_structs.
     * @param init_structs Holder for the level zero structures.
     * @param bytes Size in bytes of the memory that must be allocated.
     * @param alignment Alignment needed for the memory; it must be a multiple of the standard page size
     * @param is_input Optimize reads from this buffer. Specific level zero flags will be used for allocation in case
     * the buffer is intended to be used as an input.
     * @param info What the memory is used for and its optional name, only reported in the logs.
     */
    ZeroMem(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
            const size_t bytes,
            const size_t alignment,
            const bool is_input,
            const AllocationInfo& info = {});

    /**
     * @brief Imports an already allocated memory in the level zero context provided through init_structs.
     * @param init_structs Holder for the level zero structures.
     * @param data Memory to be imported
     * @param bytes Size in bytes of the memory that must be allocated.
     * @param is_input Optimize reads from this buffer. Specific level zero flags will be used for allocation in case
     * the buffer is intended to be used as an input.
     * @param standard_allocation If a CPU standard allocation is shared it must be set to true. Otherwise it will try
     * to import DMA-BUF (on Linux) or WIN32 (on Windows) memory.
     * @param info What the memory is used for and its optional name, only reported in the logs.
     */
    ZeroMem(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
            const void* data,
            const size_t bytes,
            const bool is_input,
            const bool standard_allocation,
            const AllocationInfo& info = {});

    /**
     * @brief Return memory id of the allocated memory
     */
    uint64_t id();

    // The memory pool calls the log functions without holding its locks: the user log callback must never run under
    // them, it could allocate or free memory and deadlock. is_input is only reported for the memory allocated by this
    // class, it is not known for the imported memory.
    void log_allocation(const std::optional<bool> is_input = std::nullopt) const;
    void log_free() const;

    ~ZeroMem();

    std::shared_ptr<ZeroInitStructsHolder> _init_structs;
    Logger _logger;

    void* _ptr = nullptr;
    size_t _size = 0;
    uint64_t _id = 0;
    memory_purpose _purpose = memory_purpose::unknown;
    AllocationName _name;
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
