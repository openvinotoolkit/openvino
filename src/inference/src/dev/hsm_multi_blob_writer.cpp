// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_multi_blob_writer.hpp"

#include <algorithm>
#include <array>
#include <cstring>

#include "openvino/core/except.hpp"
#include "openvino/util/memory.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

namespace {

constexpr auto alignment = ov::util::min_page_alignment;

std::streampos to_streampos(size_t position) {
    return std::streampos(static_cast<std::streamoff>(position));
}

}  // namespace

MultiBlobWriter::MultiBlobWriter(Destination destination) noexcept
    : m_destination{destination},
      m_buffer_used{0},
      m_writer{},
      m_writer_start{0} {}

std::optional<MultiBlobWriter> MultiBlobWriter::open(std::ostream& stream) {
    if (!stream || stream.tellp() == std::streampos(-1)) {
        return std::nullopt;
    } else {
        return MultiBlobWriter{&stream};
    }
}

std::optional<MultiBlobWriter> MultiBlobWriter::open(std::span<std::byte> dst) {
    if (dst.data() == nullptr) {
        return std::nullopt;
    } else {
        return MultiBlobWriter{dst};
    }
}

bool MultiBlobWriter::is_shared_context_section(DeviceId, SectionTagReserved) noexcept {
    // shortcut: accepts any section until the shared-context tags are defined, then restrict to them.
    return true;
}

size_t MultiBlobWriter::start_blob() {
    if (auto* stream = std::get_if<std::ostream*>(&m_destination)) {
        const auto position = (*stream)->tellp();
        if (position == std::streampos(-1)) {
            return 0;  // a failed stream; its state tells the caller
        }
        static constexpr std::array<char, alignment> zeros{};
        const auto offset = static_cast<size_t>(std::streamoff(position));
        const auto start = ov::util::align_size_up(offset, alignment);
        (*stream)->write(zeros.data(), static_cast<std::streamsize>(start - offset));
        return start;
    } else {
        const auto buffer = std::get<std::span<std::byte>>(m_destination);
        const auto start = ov::util::align_size_up_overflow(m_buffer_used, alignment);
        OPENVINO_ASSERT(start && *start <= buffer.size(), "HSM multi-blob writer: no room left in the buffer");
        std::ranges::fill(buffer.subspan(m_buffer_used, *start - m_buffer_used), std::byte{0});
        m_buffer_used = *start;
        return *start;
    }
}

DeferredWriter& MultiBlobWriter::writer() {
    if (!m_writer) {
        m_writer_start = start_blob();
        if (auto* stream = std::get_if<std::ostream*>(&m_destination)) {
            m_writer = DeferredWriter::open(**stream);
        } else {
            const auto rest = std::get<std::span<std::byte>>(m_destination).subspan(m_writer_start);
            m_writer = DeferredWriter::open(rest.data(), rest.size());
        }
        OPENVINO_ASSERT(m_writer, "HSM multi-blob writer: can't start a shared-context blob");
    }
    return *m_writer;
}

bool MultiBlobWriter::add_section(DeviceId device,
                                  SectionTagReserved tag,
                                  ov::util::MemoryView payload,
                                  SectionAlignment align) {
    return is_shared_context_section(device, tag) && writer().add_section(device, tag, payload, align);
}

bool MultiBlobWriter::add_section(DeviceId device,
                                  SectionTagReserved tag,
                                  size_t size,
                                  SectionEncoderPtr encoder,
                                  SectionAlignment align) {
    return is_shared_context_section(device, tag) && writer().add_section(device, tag, size, std::move(encoder), align);
}

bool MultiBlobWriter::add_section(DeviceId device,
                                  SectionTagReserved tag,
                                  SectionEncoderPtr encoder,
                                  SectionAlignment align) {
    return is_shared_context_section(device, tag) && writer().add_section(device, tag, std::move(encoder), align);
}

std::error_code MultiBlobWriter::finalize() {
    if (!m_writer) {
        return {};
    }
    const auto result = m_writer->finalize();
    m_writer.reset();
    if (!result) {
        // DeferredWriter always writes a model blob's magic; this one is a shared context.
        const auto& magic = BlobMagic::multi.value;
        if (auto* stream = std::get_if<std::ostream*>(&m_destination)) {
            const auto end = (*stream)->tellp();
            (*stream)->seekp(to_streampos(m_writer_start));
            (*stream)->write(reinterpret_cast<const char*>(magic.data()), static_cast<std::streamsize>(magic.size()));
            (*stream)->seekp(end);
        } else {
            auto* container = std::get<std::span<std::byte>>(m_destination).data() + m_writer_start;
            std::memcpy(container, magic.data(), magic.size());
            m_buffer_used = m_writer_start + static_cast<size_t>(Header::view(container).container_size);
        }
    }
    return result;
}

std::ostream& MultiBlobWriter::next_stream() {
    OPENVINO_ASSERT(!m_writer, "HSM multi-blob writer: finalize() the shared-context blob first");
    auto* stream = std::get_if<std::ostream*>(&m_destination);
    OPENVINO_ASSERT(stream, "HSM multi-blob writer: opened on a buffer, use next_buffer()");
    start_blob();
    return **stream;
}

std::span<std::byte> MultiBlobWriter::next_buffer(size_t size) {
    OPENVINO_ASSERT(!m_writer, "HSM multi-blob writer: finalize() the shared-context blob first");
    auto* buffer = std::get_if<std::span<std::byte>>(&m_destination);
    OPENVINO_ASSERT(buffer, "HSM multi-blob writer: opened on a stream, use next_stream()");
    const auto start = start_blob();
    OPENVINO_ASSERT(size <= buffer->size() - start,
                    "HSM multi-blob writer: a blob of ",
                    size,
                    " bytes doesn't fit the rest of the buffer");
    m_buffer_used = start + size;
    return buffer->subspan(start, size);
}

}  // namespace v1
}  // namespace ov::runtime::hsm
