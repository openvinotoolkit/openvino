// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <ostream>
#include <span>

#include "openvino/runtime/common.hpp"
#include "openvino/runtime/hsm_format.hpp"
#include "openvino/util/mmap_object.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

/**
 * @brief Owns one multi-blob file and hands out places to write blobs to, each starting at an
 * `ov::util::min_page_alignment`
 * boundary. The caller (e.g. a DeferredWriter) does the writing.
 * @note It doesn't check what is written, doesn't write the shared-context blob, and takes no file lock.
 * One instance uses either #next_stream() or #next_buffer(), never both - create a new instance to switch.
 */
class OPENVINO_RUNTIME_API MultiBlobWriter final {
public:
    /**
     * @brief Opens @p path for adding blobs: an existing file is extended, a missing one (and its missing parent
     * directories) is created.
     * @return std::nullopt if the file can't be opened or created.
     */
    static std::optional<MultiBlobWriter> open(const std::filesystem::path& path);

    /// Removes the file if this writer created it and it is still empty.
    ~MultiBlobWriter();

    MultiBlobWriter(const MultiBlobWriter&) = delete;
    MultiBlobWriter& operator=(const MultiBlobWriter&) = delete;
    MultiBlobWriter(MultiBlobWriter&& other) noexcept;
    MultiBlobWriter& operator=(MultiBlobWriter&& other) noexcept;

    /**
     * @brief Starts a new blob and returns the stream to write it to.
     * Every call starts a new blob: the end of the file is zero-padded to the next page-alignment boundary and
     * the stream is positioned there. Write exactly one blob per call; the last blob is not padded.
     * @return A seekable stream owned by this writer; write errors are left in its state.
     * @throw ov::Exception if #next_buffer() was already used on this writer.
     */
    std::ostream& next_stream();

    /**
     * @brief Starts a new blob of exactly @p size bytes and returns a writable mapping of it.
     * Every call starts a new blob: the file grows to the next page-alignment boundary (zero-filled) plus
     * @p size. The last blob is not padded.
     * @return The mapped bytes; valid until the next call or the writer's destruction.
     * @throw ov::Exception if #next_stream() was already used on this writer, or the file can't be grown.
     * @throw std::runtime_error if the new part of the file can't be mapped.
     */
    std::span<std::byte> next_buffer(size_t size);

private:
    MultiBlobWriter(std::filesystem::path path, bool created);

    void close() noexcept;

    std::filesystem::path m_path;
    bool m_created;                           // this writer created the file, so it may remove it
    bool m_buffer_used;                       // next_buffer() was used
    std::unique_ptr<std::fstream> m_stream;   // set once next_stream() is used; heap keeps its address on move
    std::shared_ptr<ov::MappedMemory> m_map;  // the current next_buffer() mapping
};

}  // namespace v1
}  // namespace ov::runtime::hsm
