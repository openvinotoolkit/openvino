// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_multi_blob_reader.hpp"

#include "openvino/util/memory.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

namespace {

// Offsets are relative to the first container; every container starts at a min_page_alignment boundary.
template <typename ReadHeader, typename OpenContext>
std::optional<std::vector<Reader>> scan(uint64_t size, ReadHeader read_header, OpenContext open_context) {
    constexpr uint64_t alignment = ov::util::min_page_alignment;
    std::vector<Reader> contexts;
    for (uint64_t offset = 0; size - offset >= sizeof(Header);) {
        const auto header = read_header(offset);
        if (!header || !is_recognized_header(*header)) {
            break;
        }
        if (header->magic == BlobMagic::multi) {
            auto context = open_context(offset);
            if (!context) {
                return std::nullopt;
            }
            contexts.push_back(std::move(*context));
        }
        const auto rest = size - offset;
        const auto padding = (alignment - header->container_size % alignment) % alignment;
        if (header->container_size > rest || padding >= rest - header->container_size) {
            break;
        }
        offset += header->container_size + padding;
    }
    return contexts;
}

}  // namespace

std::optional<MultiBlobReader> MultiBlobReader::open(std::istream& stream) {
    const auto start = stream.tellg();
    if (!stream || start == std::streampos(-1) || !stream.seekg(0, std::ios::end)) {
        return std::nullopt;
    }
    const auto end = stream.tellg();
    if (end == std::streampos(-1)) {
        return std::nullopt;
    }

    auto contexts = scan(
        static_cast<uint64_t>(end - start),
        [&](uint64_t offset) -> std::optional<Header> {
            Header header{};
            stream.seekg(start + static_cast<std::streamoff>(offset));
            return stream.read(reinterpret_cast<char*>(&header), sizeof(header)) ? std::optional(header) : std::nullopt;
        },
        [&](uint64_t offset) {
            stream.seekg(start + static_cast<std::streamoff>(offset));
            return Reader::open(stream);
        });
    // A failed stream here is an I/O error, not the end of the data: the bytes were known to exist.
    return contexts && stream ? std::optional(MultiBlobReader{std::move(*contexts)}) : std::nullopt;
}

std::optional<MultiBlobReader> MultiBlobReader::open(const std::byte* data, size_t size) {
    if (data == nullptr && size != 0) {
        return std::nullopt;
    }
    auto contexts = scan(
        size,
        [&](uint64_t offset) -> std::optional<Header> {
            return Header::view(data + static_cast<size_t>(offset));
        },
        [&](uint64_t offset) {
            return Reader::open(data + static_cast<size_t>(offset), size - static_cast<size_t>(offset));
        });
    return contexts ? std::optional(MultiBlobReader{std::move(*contexts)}) : std::nullopt;
}

std::optional<MultiBlobReader> MultiBlobReader::open(const uint8_t* data, size_t size) {
    return open(reinterpret_cast<const std::byte*>(data), size);
}

size_t MultiBlobReader::read_sections(const std::vector<ISectionReaderHandler*>& handlers) const {
    size_t handled = 0;
    for (const auto& context : m_contexts) {
        handled += context.read_sections(handlers);
    }
    return handled;
}

}  // namespace v1
}  // namespace ov::runtime::hsm
