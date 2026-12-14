// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <set>
#include <stdexcept>

namespace cldnn {

MemoryTracker::MemoryTracker(engine* engine, void* buffer_ptr, size_t buffer_size, allocation_type alloc_type)
    : m_engine(engine)
    , m_buffer_ptr(buffer_ptr)
    , m_buffer_size(buffer_size)
    , m_alloc_type(alloc_type) {
    if (m_engine) {
        m_engine->add_memory_used(m_buffer_size, m_alloc_type);
        GPU_DEBUG_TRACE_DETAIL << "Allocate " << m_buffer_size << " bytes of " << m_alloc_type << " allocation type ptr = " << m_buffer_ptr
                      << " (current=" << m_engine->get_used_device_memory(m_alloc_type) << ";"
                      << " max=" << m_engine->get_max_used_device_memory(m_alloc_type) << ")" << std::endl;
    }
}

MemoryTracker::~MemoryTracker() {
    if (m_engine) {
        try {
            m_engine->subtract_memory_used(m_buffer_size, m_alloc_type);
        } catch (...) {}
        GPU_DEBUG_TRACE_DETAIL << "Free " << m_buffer_size << " bytes of " << m_alloc_type << " allocation type ptr = " << m_buffer_ptr
                      << " (current=" << m_engine->get_used_device_memory(m_alloc_type) << ";"
                      << " max=" << m_engine->get_max_used_device_memory(m_alloc_type) << ")" << std::endl;
    }
}

memory::memory(engine* engine, const layout& layout, allocation_type type, std::shared_ptr<MemoryTracker> mem_tracker)
    : _engine(engine), _layout(layout), _bytes_count(_layout.bytes_count()), m_mem_tracker(mem_tracker), _type(type) {
}

void upload_through_staging(stream& stream, memory& dst, const void* src, size_t size, memory::ptr& staging) {
    constexpr size_t max_staging_bytes = 64 * 1024 * 1024;
    const size_t staging_bytes = std::min(size, max_staging_bytes);
    if (!staging || staging->size() < staging_bytes) {
        const layout staging_layout{ov::PartialShape{static_cast<int64_t>(staging_bytes)}, data_types::u8, format::bfyx};
        staging = dst.get_engine()->allocate_memory(staging_layout, allocation_type::usm_host, false);
    }
    const auto* bytes = static_cast<const char*>(src);
    for (size_t offset = 0; offset < size;) {
        const size_t n = std::min(staging->size(), size - offset);
        std::memcpy(staging->buffer_ptr(), bytes + offset, n);
        dst.copy_from(stream, *staging, 0, offset, n, true);
        offset += n;
    }
}

bool surfaces_lock::is_lock_needed(const shared_mem_type& mem_type) {
    return mem_type == shared_mem_type::shared_mem_vasurface ||
           mem_type == shared_mem_type::shared_mem_dxbuffer ||
           mem_type == shared_mem_type::shared_mem_image;
}

}  // namespace cldnn
