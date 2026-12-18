// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_mem.hpp"

#include <limits>

#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"

namespace {
// Rounds "bytes" up to the next multiple of "alignment". Must run before the driver-limit check below: computing
// (bytes + alignment - 1) can overflow for a request close to SIZE_MAX, silently wrapping to a small value that
// would then pass that check and reach the driver as the wrapped size instead of being rejected.
size_t round_up_to_alignment(const size_t bytes, const size_t alignment) {
    if (bytes == 0) {
        return alignment;
    }

    OPENVINO_ASSERT(bytes <= std::numeric_limits<size_t>::max() - (alignment - 1),
                    "Cannot allocate ",
                    bytes,
                    " bytes: rounding up to the ",
                    alignment,
                    "-byte alignment overflows");

    return (bytes + alignment - 1) & ~(alignment - 1);
}
}  // namespace

namespace intel_npu {

ZeroMem::ZeroMem(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                 const size_t bytes,
                 const size_t alignment,
                 const bool is_input)
    : _init_structs(init_structs),
      _logger("ZeHostMem", Logger::global().level()),
      _size(round_up_to_alignment(bytes, alignment)) {
    // Fail with an actionable message before asking the driver to allocate memory it cannot provide, instead of
    // surfacing an opaque ZE_RESULT_ERROR_OUT_OF_(HOST|DEVICE)_MEMORY once the call has already been made.
    // Some drivers report 0 when the underlying RAM query fails, rather than a genuine zero-byte device limit. In
    // that case the limit is unavailable, not exceeded by every request: skip this check and leave it to
    // zeMemAllocHost to determine actual availability.
    const uint64_t maxAllocSize = _init_structs->getMaxMemAllocSize();
    OPENVINO_ASSERT(maxAllocSize == 0 || _size <= maxAllocSize,
                    "Cannot allocate ",
                    _size,
                    " bytes: exceeds the driver's maximum single allocation size of ",
                    maxAllocSize,
                    " bytes");

    // Some drivers only report a hardcoded single-allocation limit here, not a real aggregate context budget; in
    // that case subtracting allocMemSize would incorrectly reject valid requests (e.g. a request that fits within
    // the limit on its own, submitted after other allocations already consumed part of it), so leave it to
    // zeMemAllocHost to determine actual availability. Check this first: on such drivers getTotalMemSize() and
    // getAllocMemSize() would still issue a live driver query whose result is then discarded, so querying them is
    // skipped entirely rather than risking an allocation failure from a value that is never used.
    if (_init_structs->isTotalMemSizeAggregateBudget()) {
        const uint64_t totalMemSize = _init_structs->getTotalMemSize();
        const uint64_t allocMemSize = _init_structs->getAllocMemSize();
        _logger.debug(
            "ZeroMem::ZeroMem - requested size: %zu bytes, totalMemSize: %llu bytes, allocMemSize: %llu bytes",
            _size,
            totalMemSize,
            allocMemSize);

        const uint64_t remainingMemSize = totalMemSize > allocMemSize ? totalMemSize - allocMemSize : 0;
        OPENVINO_ASSERT(_size <= remainingMemSize,
                        "Cannot allocate ",
                        _size,
                        " bytes: only ",
                        remainingMemSize,
                        " bytes remain available out of a total of ",
                        totalMemSize,
                        " bytes in the level zero context");
    }

    uint32_t zero_memory_flag = 0;
    if (is_input) {
        zero_memory_flag = ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED;
    }

    ze_host_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, zero_memory_flag};
    THROW_ON_FAIL_FOR_LEVELZERO("zeMemAllocHost",
                                zeMemAllocHost(_init_structs->getContext(), &desc, _size, alignment, &_ptr));

    _id = zeroUtils::get_l0_context_memory_allocation_id(_init_structs->getContext(), _ptr);
    OPENVINO_ASSERT(_id != 0, "Failed to get memory allocation id of the allocated memory");
}

ZeroMem::ZeroMem(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                 const void* data,
                 const size_t bytes,
                 const bool is_input,
                 const bool standard_allocation)
    : _init_structs(init_structs),
      _logger("ZeHostMem", Logger::global().level()),
      _size(bytes) {
    if (standard_allocation) {
        if (!_init_structs->isExternalMemoryStandardAllocationSupported()) {
            throw ZeroMemException("Importing standard allocation is not supported with this driver version");
        }

        if (!utils::memory_and_size_aligned_to_standard_page_size(data, _size)) {
            throw ZeroMemException(
                "Importing standard allocation is not supported if memory is not aligned to standard page size");
        }

        // Reject the import only when the region genuinely overlaps a previously imported
        // allocation. Probe the last valid byte (data + _size - 1) so that a buffer whose end
        // merely abuts an adjacent allocation is still importable. Other cases are handled by
        // the driver.
        if (_size > 0 && zeroUtils::get_l0_context_memory_allocation_id(
                             _init_structs->getContext(),
                             static_cast<void*>(static_cast<uint8_t*>(const_cast<void*>(data)) + _size - 1)) > 0) {
            throw ZeroMemException("Can not import a memory which is part of an existing allocation");
        }

        uint32_t zero_memory_flag = 0;
        if (is_input) {
            zero_memory_flag = ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED;
        }
        ze_external_memmap_sysmem_ext_desc_t memory_import = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC,
                                                              nullptr,
                                                              const_cast<void*>(data),
                                                              _size};
        ze_host_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &memory_import, zero_memory_flag};
        auto result = zeMemAllocHost(_init_structs->getContext(), &desc, _size, utils::STANDARD_PAGE_SIZE, &_ptr);

        if (result != ZE_RESULT_SUCCESS) {
            throw ZeroMemException("Importing memory failed with result " + ze_result_to_string(result) + " - " +
                                   ze_result_to_description(result).c_str());
        }
    } else {
        OPENVINO_ASSERT(_init_structs->isExternalMemoryFdWin32Supported(),
                        "Remote tensor functionality is not supported with this driver version");

        OPENVINO_ASSERT(data != nullptr, "Data pointer for importing memory can't be null");
#ifdef _WIN32
        ze_external_memory_import_win32_handle_t memory_import = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_WIN32,
                                                                  nullptr,
                                                                  ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32,
                                                                  const_cast<void*>(data),
                                                                  nullptr};
#else
        ze_external_memory_import_fd_t memory_import = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD,
                                                        nullptr,
                                                        ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
                                                        static_cast<int>(reinterpret_cast<intptr_t>(data))};
#endif
        ze_host_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &memory_import, 0};
        THROW_ON_FAIL_FOR_LEVELZERO(
            "zeMemAllocHost",
            zeMemAllocHost(_init_structs->getContext(), &desc, _size, utils::STANDARD_PAGE_SIZE, &_ptr));
    }

    _id = zeroUtils::get_l0_context_memory_allocation_id(_init_structs->getContext(), _ptr);
    OPENVINO_ASSERT(_id != 0, "Failed to get memory allocation id of the imported memory");
}

void* ZeroMem::data() {
    return _ptr;
}

size_t ZeroMem::size() {
    return _size;
}

uint64_t ZeroMem::id() {
    return _id;
}

ZeroMem::~ZeroMem() {
    auto ze_context = _init_structs->getContext();
    if (ze_context == nullptr) {
        _logger.warning("Context is null while trying to free memory with id %llu. Memory might be already freed.",
                        _id);
        return;
    }

    auto result = zeMemFree(ze_context, _ptr);
    if (ZE_RESULT_SUCCESS != result) {
        _logger.error("L0 zeMemFree result: %s, code %#X - %s",
                      ze_result_to_string(result).c_str(),
                      uint64_t(result),
                      ze_result_to_description(result).c_str());
    }
}

}  // namespace intel_npu
