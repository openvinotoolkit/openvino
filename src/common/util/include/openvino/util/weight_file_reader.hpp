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
        DIRECT     ///< Bypasses the page cache (Linux O_DIRECT); requires filesystem support.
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
     * In DIRECT mode the enclosing aligned range is read into a per-thread staging buffer and the
     * requested bytes are copied to @p dst, so @p dst, @p bytes and @p offset need no alignment.
     *
     * @throws std::out_of_range   If the range lies outside the file.
     * @throws std::runtime_error  If the read fails or returns fewer bytes than requested.
     */
    void read(void* dst, size_t bytes, size_t offset) const;

private:
    std::filesystem::path m_path;
    Mode m_mode;
    FileHandle m_handle = invalid_handle;
    size_t m_size = 0;
};

}  // namespace ov::util
