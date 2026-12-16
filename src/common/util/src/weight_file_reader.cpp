// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/util/weight_file_reader.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

#include "openvino/util/parallel_io.hpp"

#ifdef __linux__
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace ov::util {
namespace {

#ifdef __linux__
struct AlignedFree {
    void operator()(char* ptr) const noexcept {
        std::free(ptr);
    }
};

// Grows to the largest request seen by the calling thread and lives until the thread exits.
char* direct_staging(size_t bytes) {
    thread_local std::unique_ptr<char, AlignedFree> buffer;
    thread_local size_t capacity = 0;
    if (capacity < bytes) {
        void* raw = nullptr;
        if (::posix_memalign(&raw, WeightFileReader::direct_alignment, bytes) != 0) {
            throw std::bad_alloc();
        }
        buffer.reset(static_cast<char*>(raw));
        capacity = bytes;
    }
    return buffer.get();
}
#endif

}  // namespace

WeightFileReader::WeightFileReader(const std::filesystem::path& path, Mode mode) : m_path(path), m_mode(mode) {
    if (mode == Mode::BUFFERED) {
        std::streamoff size = 0;
        get_file_handle_and_size(path, 0, m_handle, size);
        m_size = static_cast<size_t>(size);
        return;
    }
#ifdef __linux__
    m_handle = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (m_handle == -1) {
        throw std::runtime_error("Cannot open file with O_DIRECT: " + path_to_string(path) + ": " +
                                 std::strerror(errno));
    }
    struct stat info = {};
    if (::fstat(m_handle, &info) != 0) {
        const int error = errno;
        ::close(m_handle);
        m_handle = invalid_handle;
        throw std::runtime_error("Cannot stat file: " + path_to_string(path) + ": " + std::strerror(error));
    }
    m_size = static_cast<size_t>(info.st_size);
#else
    throw std::runtime_error("Direct weight file reads are not supported on this platform: " + path_to_string(path));
#endif
}

WeightFileReader::~WeightFileReader() {
    close_file_handle(m_handle);
}

void WeightFileReader::read(void* dst, size_t bytes, size_t offset) const {
    if (offset > m_size || bytes > m_size - offset) {
        throw std::out_of_range("Weight read [" + std::to_string(offset) + ", +" + std::to_string(bytes) +
                                ") is outside file of " + std::to_string(m_size) + " bytes: " + path_to_string(m_path));
    }
    if (bytes == 0) {
        return;
    }
    if (m_mode == Mode::BUFFERED) {
        if (!positional_read(m_handle, static_cast<char*>(dst), bytes, offset)) {
            throw std::runtime_error("Failed to read " + std::to_string(bytes) + " bytes at offset " +
                                     std::to_string(offset) + " from " + path_to_string(m_path));
        }
        return;
    }
#ifdef __linux__
    const size_t aligned_offset = offset - offset % direct_alignment;
    const size_t prefix = offset - aligned_offset;
    const size_t needed = prefix + bytes;
    const size_t span = (needed + direct_alignment - 1) / direct_alignment * direct_alignment;
    char* staging = direct_staging(span);
    size_t done = 0;
    while (done < needed) {
        const ssize_t count = ::pread(m_handle, staging + done, span - done, static_cast<off_t>(aligned_offset + done));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            throw std::runtime_error("Direct read failed at offset " + std::to_string(aligned_offset + done) + " of " +
                                     path_to_string(m_path) +
                                     (count < 0 ? std::string(": ") + std::strerror(errno) : ": short read"));
        }
        done += static_cast<size_t>(count);
        // A partial block before the end would leave the next O_DIRECT request unaligned
        if (done < needed && done % direct_alignment != 0) {
            throw std::runtime_error("Direct read returned an unaligned partial block from " + path_to_string(m_path));
        }
    }
    std::memcpy(dst, staging + prefix, bytes);
#endif
}

}  // namespace ov::util
