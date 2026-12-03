// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/aligned_buffer.hpp"

#include <algorithm>
#include <memory>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/util/memory.hpp"
#include "openvino/util/mmap_object.hpp"

namespace ov {
IBufferDescriptor::~IBufferDescriptor() = default;

AlignedBuffer::AlignedBuffer() : m_aligned_buffer(nullptr), m_byte_size(0) {}

AlignedBuffer::AlignedBuffer(size_t byte_size, size_t alignment) : m_byte_size(std::max<size_t>(1, byte_size)) {
    m_aligned_buffer = static_cast<char*>(util::aligned_alloc(m_byte_size, alignment));
    OPENVINO_ASSERT(m_aligned_buffer, "Failed to allocate ", m_byte_size, " bytes (alignment: ", alignment, ")");
}

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other)
    : m_aligned_buffer(std::exchange(other.m_aligned_buffer, nullptr)),
      m_byte_size(std::exchange(other.m_byte_size, 0)) {}

AlignedBuffer::~AlignedBuffer() {
    util::aligned_free(m_aligned_buffer);  // safe with nullptr
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) {
    if (this != &other) {
        util::aligned_free(m_aligned_buffer);
        m_aligned_buffer = std::exchange(other.m_aligned_buffer, nullptr);
        m_byte_size = std::exchange(other.m_byte_size, 0);
    }
    return *this;
}

AttributeAdapter<std::shared_ptr<ov::AlignedBuffer>>::AttributeAdapter(std::shared_ptr<ov::AlignedBuffer>& value)
    : DirectValueAccessor<std::shared_ptr<ov::AlignedBuffer>>(value) {}

AttributeAdapter<std::shared_ptr<AlignedBuffer>>::~AttributeAdapter() = default;

std::shared_ptr<IBufferDescriptor> AlignedBuffer::get_descriptor() const {
    return nullptr;
}

void AlignedBuffer::hint_evict() noexcept {}

void AlignedBuffer::hint_evict(size_t offset, size_t size) noexcept {}

void AlignedBuffer::hint_evict_full_pages() noexcept {
    if (const auto descriptor = get_descriptor()) {
        hint_evict_full_pages(descriptor->get_offset(), m_byte_size);
    }
}

void AlignedBuffer::hint_evict_full_pages(size_t source_offset, size_t size) noexcept {
    if (const auto descriptor = get_descriptor()) {
        const auto page = static_cast<size_t>(util::get_system_page_size());
        // The source buffer begins get_offset() bytes before this one.
        const auto begin = reinterpret_cast<uintptr_t>(m_aligned_buffer) - descriptor->get_offset() + source_offset;
        const auto head = (page - begin % page) % page;
        if (head < size) {
            if (const auto length = (size - head) / page * page; length != 0) {
                hint_evict(source_offset + head, length);
            }
        }
    }
}

void AlignedBuffer::invoke_evict(AlignedBuffer& buffer, size_t offset, size_t size) noexcept {
    buffer.hint_evict(offset, size);
}

void AlignedBuffer::hint_prefetch() const {}

void AlignedBuffer::invoke_hint_prefetch(const AlignedBuffer& buffer) {
    buffer.hint_prefetch();
}

util::PrefetchToken AlignedBuffer::hint_prefetch_async() const noexcept {
    return {};
}

util::PrefetchToken AlignedBuffer::hint_prefetch_async(size_t, size_t) const noexcept {
    return {};
}

util::PrefetchToken AlignedBuffer::invoke_hint_prefetch_async(const AlignedBuffer& buffer,
                                                              size_t offset,
                                                              size_t size) noexcept {
    return buffer.hint_prefetch_async(offset, size);
}
}  // namespace ov
