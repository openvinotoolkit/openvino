// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_multi_blob_writer.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/util/memory.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

namespace {

constexpr auto alignment = ov::util::min_page_alignment;
constexpr std::array<char, alignment> zeros{};

std::streampos to_streampos(size_t position) {
    return std::streampos(static_cast<std::streamoff>(position));
}

}  // namespace

MultiBlobWriter::MultiBlobWriter(Destination destination) noexcept
    : m_destination{destination},
      m_buffer_used{0},
      m_writer{},
      m_writer_start{0},
      m_blob_start{} {}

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

std::optional<size_t> MultiBlobWriter::start_blob() {
    if (auto* stream = std::get_if<std::ostream*>(&m_destination)) {
        const auto position = (*stream)->tellp();
        if (position == std::streampos(-1)) {
            return std::nullopt;  // a failed stream; its state tells the caller
        }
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

void MultiBlobWriter::rollback(size_t start) noexcept {
    try {
        if (auto* stream = std::get_if<std::ostream*>(&m_destination)) {
            auto& out = **stream;
            out.clear();  // the blob failed, possibly the stream itself; zero-filling may still succeed
            out.seekp(0, std::ios::end);
            // the end may lie before `start`, e.g. after a failed padding write or a seek past the end
            if (const auto end = std::streamoff(out.tellp()); end > static_cast<std::streamoff>(start)) {
                out.seekp(to_streampos(start));
                for (auto left = static_cast<size_t>(end) - start; left > 0 && out;) {
                    const auto chunk = std::min(left, zeros.size());
                    out.write(zeros.data(), static_cast<std::streamsize>(chunk));
                    left -= chunk;
                }
            }
            out.seekp(to_streampos(start));
        } else {
            std::ranges::fill(std::get<std::span<std::byte>>(m_destination).subspan(start), std::byte{0});
            m_buffer_used = start;
        }
    } catch (...) {
        // a stream with exceptions enabled failed again; its state tells the caller
    }
}

DeferredWriter& MultiBlobWriter::writer() {
    if (!m_writer) {
        const auto start = start_blob();
        OPENVINO_ASSERT(start, "HSM multi-blob writer: can't start a shared-context blob");
        m_writer_start = *start;
        m_blob_start.reset();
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
    std::error_code result;
    try {
        result = m_writer->finalize();
        m_writer.reset();
        if (!result) {
            // DeferredWriter always writes a model blob's magic; this one is a shared context.
            const auto& magic = BlobMagic::multi.value;
            if (auto* stream = std::get_if<std::ostream*>(&m_destination)) {
                auto& out = **stream;
                const auto end = out.tellp();
                const auto target = to_streampos(m_writer_start);
                out.seekp(target);
                out.write(reinterpret_cast<const char*>(magic.data()), static_cast<std::streamsize>(magic.size()));
                out.flush();
                // an append-mode stream writes the magic at the end instead
                if (out.tellp() != target + static_cast<std::streamoff>(magic.size()) || !out.seekp(end)) {
                    result = make_error_code(WriteErrc::write_failed);
                }
            } else {
                auto* container = std::get<std::span<std::byte>>(m_destination).data() + m_writer_start;
                std::memcpy(container, magic.data(), magic.size());
                m_buffer_used = m_writer_start + static_cast<size_t>(Header::view(container).container_size);
            }
        }
    } catch (...) {
        m_writer.reset();
        rollback(m_writer_start);
        throw;
    }
    if (result) {
        rollback(m_writer_start);
    }
    return result;
}

std::ostream& MultiBlobWriter::begin_model_blob() {
    OPENVINO_ASSERT(!m_writer, "HSM multi-blob writer: finalize() the shared-context blob first");
    auto* stream = std::get_if<std::ostream*>(&m_destination);
    OPENVINO_ASSERT(stream, "HSM multi-blob writer: opened on a buffer, use reserve_model_blob()");
    m_blob_start.reset();  // a failed hand-out must not leave the previous blob as the discard() target
    m_blob_start = start_blob();
    return **stream;
}

std::span<std::byte> MultiBlobWriter::reserve_model_blob(size_t size) {
    OPENVINO_ASSERT(!m_writer, "HSM multi-blob writer: finalize() the shared-context blob first");
    auto* buffer = std::get_if<std::span<std::byte>>(&m_destination);
    OPENVINO_ASSERT(buffer, "HSM multi-blob writer: opened on a stream, use begin_model_blob()");
    m_blob_start.reset();  // a failed hand-out must not leave the previous blob as the discard() target
    const auto start = *start_blob();
    OPENVINO_ASSERT(size <= buffer->size() - start,
                    "HSM multi-blob writer: a blob of ",
                    size,
                    " bytes doesn't fit the rest of the buffer");
    m_buffer_used = start + size;
    m_blob_start = start;
    return buffer->subspan(start, size);
}

void MultiBlobWriter::discard() {
    if (const auto start = std::exchange(m_blob_start, std::nullopt)) {
        rollback(*start);
    }
}

}  // namespace v1
}  // namespace ov::runtime::hsm
