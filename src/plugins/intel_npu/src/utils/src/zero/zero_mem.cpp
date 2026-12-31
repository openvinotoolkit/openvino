// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_mem.hpp"

#include <limits>

#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_mem_types.hpp"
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
                 const bool is_input,
                 const AllocationInfo& info)
    : _init_structs(init_structs),
      _logger("ZeHostMem", Logger::global().level()),
      _size(round_up_to_alignment(bytes, alignment)),
      _purpose(info.purpose),
      _name(info.name),
      _alloc_type("host") {
    uint32_t zero_memory_flag = 0;
    if (is_input) {
        zero_memory_flag = ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED;
    }

    ze_host_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, zero_memory_flag};
    const ze_result_t result = zeMemAllocHost(_init_structs->getContext(), &desc, _size, alignment, &_ptr);
    if (ZE_RESULT_SUCCESS != result) {
        OPENVINO_THROW("L0 zeMemAllocHost result: ",
                       ze_result_to_string(result),
                       ", code 0x",
                       std::hex,
                       uint64_t(result),
                       std::dec,
                       " - ",
                       ze_result_to_description(result),
                       ". Requested allocation size: ",
                       _size,
                       " bytes, alignment: ",
                       alignment,
                       " bytes");
    }

    _id = zeroUtils::get_l0_context_memory_allocation_id(_init_structs->getContext(), _ptr);
    OPENVINO_ASSERT(_id != 0, "Failed to get memory allocation id of the allocated memory");
    log_allocation();
}

ZeroMem::ZeroMem(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                 const void* data,
                 const size_t bytes,
                 const bool is_input,
                 const bool standard_allocation,
                 const AllocationInfo& info)
    : _init_structs(init_structs),
      _logger("ZeHostMem", Logger::global().level()),
      _size(bytes),
      _purpose(info.purpose),
      _name(info.name),
      _alloc_type(standard_allocation ? "standard_import" : "shared_import") {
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
    log_allocation();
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

void ZeroMem::log_allocation() const {
    _logger.info("alloc id=%llu size=%zu purpose=%s name=\"%s\" ptr=%p type=%s",
                 static_cast<unsigned long long>(_id),
                 _size,
                 memory_purpose_to_string(_purpose),
                 _name.c_str(),
                 _ptr,
                 _alloc_type);
}

ZeroMem::~ZeroMem() {
    _logger.info("free id=%llu size=%zu purpose=%s name=\"%s\" ptr=%p type=%s",
                 static_cast<unsigned long long>(_id),
                 _size,
                 memory_purpose_to_string(_purpose),
                 _name.c_str(),
                 _ptr,
                 _alloc_type);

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
