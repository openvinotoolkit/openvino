// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_multi_blob_writer.hpp"

#include <array>
#include <limits>
#include <system_error>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/util/memory.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

namespace {

// Never std::ios::app: it sends every write to the end, so a blob writer couldn't patch its header.
constexpr auto stream_mode = std::ios::binary | std::ios::in | std::ios::out;

}  // namespace

MultiBlobWriter::MultiBlobWriter(std::filesystem::path path, bool created)
    : m_path{std::move(path)},
      m_created{created},
      m_buffer_used{false},
      m_stream{},
      m_map{} {}

MultiBlobWriter::MultiBlobWriter(MultiBlobWriter&& other) noexcept
    : m_path{std::move(other.m_path)},
      m_created{std::exchange(other.m_created, false)},
      m_buffer_used{other.m_buffer_used},
      m_stream{std::move(other.m_stream)},
      m_map{std::move(other.m_map)} {}

MultiBlobWriter& MultiBlobWriter::operator=(MultiBlobWriter&& other) noexcept {
    if (this != &other) {
        close();
        m_path = std::move(other.m_path);
        m_created = std::exchange(other.m_created, false);
        m_buffer_used = other.m_buffer_used;
        m_stream = std::move(other.m_stream);
        m_map = std::move(other.m_map);
    }
    return *this;
}

MultiBlobWriter::~MultiBlobWriter() {
    close();
}

void MultiBlobWriter::close() noexcept {
    m_map.reset();
    m_stream.reset();
    if (std::exchange(m_created, false)) {
        std::error_code ec;
        if (std::filesystem::file_size(m_path, ec) == 0 && !ec) {
            std::filesystem::remove(m_path, ec);
        }
    }
}

std::optional<MultiBlobWriter> MultiBlobWriter::open(const std::filesystem::path& path) {
    std::error_code ec;
    if (const auto parent = path.parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
    const auto existed = !ec && std::filesystem::exists(path, ec);
    if (ec || (!existed && !std::ofstream{path, std::ios::binary})) {
        return std::nullopt;
    } else if (!std::fstream{path, stream_mode}) {
        if (!existed) {
            std::filesystem::remove(path, ec);
        }
        return std::nullopt;
    } else {
        return MultiBlobWriter{path, !existed};
    }
}

std::ostream& MultiBlobWriter::next_stream() {
    OPENVINO_ASSERT(!m_buffer_used, "HSM multi-blob writer: next_stream() can't follow next_buffer()");
    if (!m_stream) {
        m_stream = std::make_unique<std::fstream>(m_path, stream_mode);
    }
    m_stream->seekp(0, std::ios::end);
    if (const auto end = m_stream->tellp(); end != std::streampos(-1)) {
        static constexpr std::array<char, ov::util::min_page_alignment> zeros{};
        const auto end_offset = static_cast<size_t>(std::streamoff(end));
        const auto padding = ov::util::align_size_up(end_offset, ov::util::min_page_alignment) - end_offset;
        m_stream->write(zeros.data(), static_cast<std::streamsize>(padding));
    }
    return *m_stream;
}

std::span<std::byte> MultiBlobWriter::next_buffer(size_t size) {
    OPENVINO_ASSERT(!m_stream, "HSM multi-blob writer: next_buffer() can't follow next_stream()");
    m_buffer_used = true;
    m_map.reset();  // a mapped file can't be resized on Windows

    std::error_code ec;
    const auto file_size = std::filesystem::file_size(m_path, ec);
    OPENVINO_ASSERT(!ec, "HSM multi-blob writer: can't get the size of ", m_path, ": ", ec.message());
    OPENVINO_ASSERT(file_size <= std::numeric_limits<size_t>::max(),
                    "HSM multi-blob writer: file size exceeds the addressable range: ",
                    m_path);
    const auto end = static_cast<size_t>(file_size);
    const auto start = ov::util::align_size_up_overflow(end, ov::util::min_page_alignment);
    OPENVINO_ASSERT(start && size <= std::numeric_limits<size_t>::max() - *start,
                    "HSM multi-blob writer: a blob of ",
                    size,
                    " bytes doesn't fit after ",
                    end,
                    " bytes");
    std::filesystem::resize_file(m_path, *start + size, ec);
    OPENVINO_ASSERT(!ec, "HSM multi-blob writer: can't grow ", m_path, ": ", ec.message());

    if (size == 0) {
        return {};
    } else {
        m_map = ov::load_mmap_object(m_path, *start, size, ov::MmapMode::READ_WRITE);
        return {m_map->data(), size};
    }
}

}  // namespace v1
}  // namespace ov::runtime::hsm
