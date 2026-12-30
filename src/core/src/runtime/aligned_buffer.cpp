// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/aligned_buffer.hpp"

#include <algorithm>
#include <memory>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/util/memory.hpp"

namespace ov {
IBufferDescriptor::~IBufferDescriptor() = default;

AlignedBuffer::AlignedBuffer() : m_aligned_buffer(nullptr), m_byte_size(0) {}

AlignedBuffer::AlignedBuffer(size_t byte_size, size_t alignment) : m_byte_size(std::max<size_t>(1, byte_size)) {
    m_aligned_buffer = static_cast<std::byte*>(util::aligned_alloc(m_byte_size, alignment));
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

AttributeAdapter<std::shared_ptr<util::IMutableBuffer>>::AttributeAdapter(std::shared_ptr<util::IMutableBuffer>& value)
    : DirectValueAccessor<std::shared_ptr<util::IMutableBuffer>>(value) {}

AttributeAdapter<std::shared_ptr<util::IMutableBuffer>>::~AttributeAdapter() = default;

std::shared_ptr<IBufferDescriptor> AlignedBuffer::get_descriptor() const {
    return nullptr;
}

const util::MemoryProperties& AlignedBuffer::get_properties() const noexcept {
    static const util::MemoryProperties instance{};
    return instance;
}

void AlignedBuffer::hint_evict(size_t, size_t) noexcept {}

util::PrefetchToken AlignedBuffer::hint_prefetch(size_t, size_t) noexcept {
    return {};
}
}  // namespace ov
