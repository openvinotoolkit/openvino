// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/util/math_util.hpp"
#include "openvino/util/mmap_object.hpp"

namespace ov {
OPENVINO_API std::shared_ptr<IBufferDescriptor>
create_base_descriptor(size_t id, size_t offset, const std::shared_ptr<ov::AlignedBuffer>& source_buffer);

namespace detail {
OPENVINO_API std::shared_ptr<IBufferDescriptor> create_mmap_descriptor(const std::shared_ptr<ov::MappedMemory>& mmap);
}  // namespace detail

template <typename T>
class SharedBufferBase : public ov::AlignedBuffer {
public:
    std::shared_ptr<IBufferDescriptor> get_descriptor() const override {
        return m_descriptor;
    }

    const util::MemoryProperties& get_properties() const noexcept override {
        return m_properties;
    }

    std::optional<uint64_t> get_id() const noexcept override {
        return m_id;
    }

    virtual ~SharedBufferBase() {
        m_aligned_buffer = nullptr;
        m_byte_size = 0;
    }

    void hint_evict(size_t offset = 0, size_t size = std::dynamic_extent) noexcept override {
        if constexpr (is_buffer_ptr_v<T>) {
            if (m_shared_object) {
                // std::dynamic_extent is the rest of this buffer, not of the shared object
                const auto region_size =
                    size == std::dynamic_extent ? m_byte_size - std::min(offset, m_byte_size) : size;
                const auto region_offset = source_offset(m_shared_object, m_aligned_buffer) + offset;
                m_shared_object->hint_evict(region_offset, region_size);
            }
        }
    }

    util::PrefetchToken hint_prefetch(size_t offset = 0, size_t size = std::dynamic_extent) noexcept override {
        if constexpr (is_buffer_ptr_v<T>) {
            if (m_shared_object) {
                const auto region_size =
                    size == std::dynamic_extent ? m_byte_size - std::min(offset, m_byte_size) : size;
                const auto region_offset = source_offset(m_shared_object, m_aligned_buffer) + offset;
                return m_shared_object->hint_prefetch(region_offset, region_size);
            }
        }
        return {};
    }

protected:
    // Shared object implementing the common util::IBuffer interface (MappedMemory, AlignedBuffer, ...).
    template <typename U>
    struct is_buffer_ptr : std::false_type {};
    template <typename U>
    struct is_buffer_ptr<std::shared_ptr<U>> : std::is_base_of<util::IBuffer, U> {};
    template <typename U>
    static constexpr bool is_buffer_ptr_v = is_buffer_ptr<U>::value;

    // Source ID when not given by a descriptor.
    static std::optional<uint64_t> source_id(const T& object) noexcept {
        if constexpr (is_buffer_ptr_v<T>) {
            if (object) {
                return object->get_id();
            }
        }
        return std::nullopt;
    }

    // Offset of data in the shared object.
    static size_t source_offset(const T& object, const std::byte* data) noexcept {
        if constexpr (is_buffer_ptr_v<T>) {
            if (object && data >= object->data()) {
                return static_cast<size_t>(data - object->data());
            }
        }
        return 0;
    }

    // Offset of data in the allocation identified by the ID of the shared object.
    static size_t allocation_offset(const T& object, const std::byte* data) noexcept {
        if constexpr (is_buffer_ptr_v<T>) {
            if (object && data >= object->data() && data <= object->data() + object->size()) {
                return object->get_properties().offset + static_cast<size_t>(data - object->data());
            }
        }
        return 0;
    }

    // protected to not create SharedBufferBase directly
    SharedBufferBase(std::byte* data,
                     size_t size,
                     const T& shared_object,
                     const std::shared_ptr<IBufferDescriptor>& descriptor)
        : m_shared_object{shared_object},
          m_source_buffer{descriptor ? descriptor->get_source_buffer() : nullptr},
          m_descriptor{[&] {
              if (descriptor) {
                  uintptr_t offset{};
                  if (m_source_buffer) {
                      const auto src_start = reinterpret_cast<uintptr_t>(m_source_buffer->get_ptr());
                      const auto src_end = src_start + static_cast<uintptr_t>(m_source_buffer->size());
                      const auto current = reinterpret_cast<uintptr_t>(data);
                      const auto data_in_src_range = (current >= src_start) &&
                                                     !ov::util::add_overflow(current, size, offset) &&
                                                     (offset <= src_end);
                      OPENVINO_ASSERT(data_in_src_range, "SharedBuffer data range is outside source buffer range");
                      offset = current - src_start;
                  }
                  return create_base_descriptor(descriptor->get_id(), offset, m_source_buffer);
              } else {
                  return std::shared_ptr<IBufferDescriptor>{};
              }
          }()},
          m_properties{m_descriptor ? m_descriptor->get_offset() : allocation_offset(shared_object, data)},
          m_id{descriptor ? std::optional<uint64_t>{descriptor->get_id()} : std::nullopt} {
        m_aligned_buffer = data;
        m_byte_size = size;
    }

    SharedBufferBase(std::byte* data, size_t size, const T& shared_object)
        : m_shared_object{shared_object},
          m_source_buffer{},
          m_descriptor{},
          m_properties{allocation_offset(shared_object, data)},
          m_id{source_id(shared_object)} {
        m_aligned_buffer = data;
        m_byte_size = size;
    }

    // Owns the underlying data and keeps it alive for the lifetime of this buffer
    T m_shared_object;
    // Points to the root AlignedBuffer used for offset calculation and
    // accessible externally via get_descriptor()->get_source_buffer();
    // may or may not reference the same data as m_shared_object
    std::shared_ptr<ov::AlignedBuffer> m_source_buffer;
    std::shared_ptr<IBufferDescriptor> m_descriptor;
    util::MemoryProperties m_properties;
    std::optional<uint64_t> m_id;
};

template <typename T>
class SharedBuffer : public SharedBufferBase<T> {
    static std::shared_ptr<IBufferDescriptor> get_or_make_descriptor(const T& shared_object) {
        if constexpr (std::is_same_v<T, std::shared_ptr<ov::MappedMemory>>) {
            return detail::create_mmap_descriptor(shared_object);
        } else if constexpr (SharedBufferBase<T>::template is_buffer_ptr_v<T>) {
            if (auto mapped = std::dynamic_pointer_cast<ov::MappedMemory>(shared_object)) {
                return detail::create_mmap_descriptor(mapped);
            } else if (auto aligned = std::dynamic_pointer_cast<ov::AlignedBuffer>(shared_object)) {
                return aligned->get_descriptor();
            } else {
                return nullptr;
            }
        } else {
            return nullptr;
        }
    }

public:
    SharedBuffer(std::byte* data,
                 size_t size,
                 const T& shared_object,
                 const std::shared_ptr<IBufferDescriptor>& descriptor)
        : SharedBufferBase<T>(data, size, shared_object, descriptor) {}

    SharedBuffer(std::byte* data, size_t size, const T& shared_object)
        : SharedBuffer(data, size, shared_object, get_or_make_descriptor(shared_object)) {
        this->m_id = SharedBufferBase<T>::source_id(shared_object);
    }

    SharedBuffer(char* data, size_t size, const T& shared_object, const std::shared_ptr<IBufferDescriptor>& descriptor)
        : SharedBuffer(reinterpret_cast<std::byte*>(data), size, shared_object, descriptor) {}

    SharedBuffer(char* data, size_t size, const T& shared_object)
        : SharedBuffer(reinterpret_cast<std::byte*>(data), size, shared_object) {}
};

/// \brief SharedStreamBuffer class to store pointer to pre-allocated buffer and provide streambuf interface.
///  Can return ptr to shared memory and its size
class SharedStreamBuffer : public std::streambuf {
public:
    SharedStreamBuffer(const char* data, size_t size) : m_data(data), m_size(size), m_offset(0) {}
    explicit SharedStreamBuffer(const void* data, size_t size)
        : SharedStreamBuffer(reinterpret_cast<const char*>(data), size) {}

protected:
    // override std::streambuf methods
    std::streamsize xsgetn(char* s, std::streamsize count) override {
        auto real_count = std::min<std::streamsize>(m_size - m_offset, count);
        std::memcpy(s, m_data + m_offset, real_count);
        m_offset += real_count;
        return real_count;
    }

    int_type underflow() override {
        return (m_size == m_offset) ? traits_type::eof() : traits_type::to_int_type(*(m_data + m_offset));
    }

    int_type uflow() override {
        return (m_size == m_offset) ? traits_type::eof() : traits_type::to_int_type(*(m_data + m_offset++));
    }

    std::streamsize showmanyc() override {
        return m_size - m_offset;
    }

    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
        return seekoff(pos, std::ios_base::beg, which);
    }

    pos_type seekoff(off_type off,
                     std::ios_base::seekdir dir,
                     std::ios_base::openmode which = std::ios_base::in) override {
        if (which != std::ios_base::in) {
            return pos_type(off_type(-1));
        }

        size_t new_offset;
        switch (dir) {
        case std::ios_base::beg:
            new_offset = off;
            break;
        case std::ios_base::cur:
            new_offset = m_offset + off;
            break;
        case std::ios_base::end:
            new_offset = m_size + off;
            break;
        default:
            return pos_type(off_type(-1));
        }

        // Check bounds
        if (new_offset > m_size) {
            return pos_type(off_type(-1));
        }

        m_offset = new_offset;
        return pos_type(m_offset);
    }

    const char* m_data;
    const size_t m_size;
    size_t m_offset;
};
}  // namespace ov
