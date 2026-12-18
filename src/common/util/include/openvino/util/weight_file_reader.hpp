// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief A header file for reading byte ranges of a weights file into host memory.
 * @file weight_file_reader.hpp
 */

#pragma once

#include <cstddef>
#include <filesystem>

#include "openvino/util/file_util.hpp"

namespace ov::util {

class WeightReadQueue;

/**
 * @brief Reads byte ranges of a weights file into caller-owned host memory.
 *
 * Reads end in host memory; copying to device memory is the caller's responsibility.
 * One reader may be shared by several threads.
 */
class WeightFileReader {
public:
    enum class Mode {
        BUFFERED,  ///< Reads through the OS page cache.
        DIRECT     ///< Bypasses the page cache (O_DIRECT, macOS F_NOCACHE, Windows FILE_FLAG_NO_BUFFERING).
    };

    /** @brief Default O_DIRECT alignment of the file offset, length and staging buffer. */
    static constexpr size_t direct_alignment = 4096;

    /**
     * @brief Opens @p path for reading.
     * @throws std::runtime_error If the file cannot be opened in @p mode, or @p mode is unsupported on this platform.
     */
    WeightFileReader(const std::filesystem::path& path, Mode mode);
    ~WeightFileReader();

    WeightFileReader(const WeightFileReader&) = delete;
    WeightFileReader& operator=(const WeightFileReader&) = delete;

    Mode mode() const noexcept {
        return m_mode;
    }

    size_t size() const noexcept {
        return m_size;
    }

    /**
     * @brief Reads @p bytes starting at file offset @p offset into @p dst.
     *
     * In DIRECT mode a read whose @p dst, @p bytes and @p offset are multiples of direct_alignment goes
     * straight into @p dst. Any other read is done on the enclosing aligned range in a per-thread staging
     * buffer and the requested bytes are copied to @p dst, so they need no alignment.
     *
     * @throws std::out_of_range   If the range lies outside the file.
     * @throws std::runtime_error  If the read fails or returns fewer bytes than requested.
     */
    void read(void* dst, size_t bytes, size_t offset) const;

    /** @brief Size of a buffer that read_in_place() of @p bytes at @p offset can use. */
    size_t in_place_capacity(size_t offset, size_t bytes) const noexcept;

    /**
     * @brief Reads @p bytes at file offset @p offset into @p buffer, without a staging copy where possible.
     *
     * In DIRECT mode, with @p buffer aligned to direct_alignment, the enclosing range of whole blocks is read
     * straight into @p buffer. Otherwise the bytes are read as by read() to the start of @p buffer.
     *
     * @param buffer At least in_place_capacity() bytes.
     * @return Where the bytes asked for start in @p buffer.
     * @throws std::out_of_range   If the range lies outside the file.
     * @throws std::runtime_error  If the read fails.
     */
    size_t read_in_place(void* buffer, size_t bytes, size_t offset) const;

private:
    friend class WeightReadQueue;

    struct Range {
        size_t offset;
        size_t bytes;
        size_t prefix;  // where the bytes asked for start within the range
    };

    // The range read_in_place() reads into `buffer`
    Range widened(size_t offset, size_t bytes, const void* buffer) const noexcept;

    std::filesystem::path m_path;
    Mode m_mode;
    FileHandle m_handle = invalid_handle;
    size_t m_size = 0;
};

}  // namespace ov::util
