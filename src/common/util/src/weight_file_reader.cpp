// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/util/weight_file_reader.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#include "openvino/util/memory.hpp"
#include "openvino/util/parallel_io.hpp"

#ifdef _WIN32
// clang-format off
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
// clang-format on
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace ov::util {
namespace {

struct AlignedFree {
    void operator()(char* ptr) const noexcept {
        aligned_free(ptr);
    }
};

// Grows to the largest request seen by the calling thread and lives until the thread exits.
char* direct_staging(size_t bytes) {
    thread_local std::unique_ptr<char, AlignedFree> buffer;
    thread_local size_t capacity = 0;
    if (capacity < bytes) {
        auto* raw = static_cast<char*>(aligned_alloc(bytes, WeightFileReader::direct_alignment));
        if (raw == nullptr) {
            throw std::bad_alloc();
        }
        buffer.reset(raw);
        capacity = bytes;
    }
    return buffer.get();
}

std::string last_error() {
#ifdef _WIN32
    return "error " + std::to_string(GetLastError());
#else
    return std::strerror(errno);
#endif
}

FileHandle open_for_mode(const std::filesystem::path& path, WeightFileReader::Mode mode) {
#ifdef _WIN32
    // Overlapped, so that threads sharing the handle read concurrently instead of one after another
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
    if (mode == WeightFileReader::Mode::DIRECT) {
        flags |= FILE_FLAG_NO_BUFFERING;
    }
    return CreateFileW(path.native().c_str(),
                       GENERIC_READ,
                       FILE_SHARE_READ | FILE_SHARE_WRITE,
                       nullptr,
                       OPEN_EXISTING,
                       flags,
                       nullptr);
#elif defined(O_DIRECT) || defined(F_NOCACHE)
    return open_file(path, mode == WeightFileReader::Mode::DIRECT ? FileMode::READ | FileMode::DIRECT : FileMode::READ);
#else
    if (mode == WeightFileReader::Mode::DIRECT) {
        errno = ENOTSUP;
        return invalid_handle;
    }
    return open_file(path, FileMode::READ);
#endif
}

// Reads up to `bytes` at `offset`, returning how many arrived (0 at the end of the file), or nothing if
// `dst` is memory the kernel cannot DMA into, such as USM host memory of a GPU driver.
std::optional<size_t> read_some(FileHandle handle,
                                char* dst,
                                size_t bytes,
                                size_t offset,
                                const std::filesystem::path& path) {
#ifdef _WIN32
    struct Event {
        HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() {
            if (handle != nullptr) {
                CloseHandle(handle);
            }
        }
    };
    thread_local Event event;
    if (event.handle == nullptr) {
        throw std::runtime_error("Cannot create a read completion event: " + last_error());
    }
    // Stays a multiple of direct_alignment, as unbuffered reads need
    constexpr size_t max_request = size_t{1} << 30;
    OVERLAPPED overlapped = {};
    overlapped.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
    overlapped.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(offset) >> 32);
    overlapped.hEvent = event.handle;
    DWORD count = 0;
    const auto request = static_cast<DWORD>(std::min(bytes, max_request));
    if ((!ReadFile(handle, dst, request, nullptr, &overlapped) && GetLastError() != ERROR_IO_PENDING) ||
        !GetOverlappedResult(handle, &overlapped, &count, TRUE)) {
        const DWORD error = GetLastError();
        if (error == ERROR_HANDLE_EOF) {
            return 0;
        }
        if (error == ERROR_INVALID_USER_BUFFER || error == ERROR_NOACCESS) {
            return std::nullopt;
        }
        throw std::runtime_error("Read failed at offset " + std::to_string(offset) + " of " + path_to_string(path) +
                                 ": error " + std::to_string(error));
    }
    return static_cast<size_t>(count);
#else
    for (;;) {
        const ssize_t count = ::pread(handle, dst, bytes, static_cast<off_t>(offset));
        if (count >= 0) {
            return static_cast<size_t>(count);
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EFAULT) {
            return std::nullopt;
        }
        throw std::runtime_error("Read failed at offset " + std::to_string(offset) + " of " + path_to_string(path) +
                                 ": " + std::strerror(errno));
    }
#endif
}

}  // namespace

WeightFileReader::WeightFileReader(const std::filesystem::path& path, Mode mode) : m_path(path), m_mode(mode) {
    m_handle = open_for_mode(path, mode);
    if (m_handle == invalid_handle) {
        throw std::runtime_error(std::string("Cannot open file ") +
                                 (mode == Mode::DIRECT ? "for direct reads: " : "for reading: ") +
                                 path_to_string(path) + ": " + last_error());
    }
    std::error_code error;
    m_size = static_cast<size_t>(std::filesystem::file_size(path, error));
    if (error) {
        close_file_handle(m_handle);
        m_handle = invalid_handle;
        throw std::runtime_error("Cannot get the size of " + path_to_string(path) + ": " + error.message());
    }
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
    // Reads until `needed` bytes are in, asking for up to `span`; false if `buffer` cannot be a DMA target
    const auto read_blocks = [this](char* buffer, size_t needed, size_t span, size_t start) {
        size_t done = 0;
        while (done < needed) {
            const auto count = read_some(m_handle, buffer + done, span - done, start + done, m_path);
            if (!count) {
                return false;
            }
            if (*count == 0) {
                throw std::runtime_error("Short read at offset " + std::to_string(start + done) + " of " +
                                         path_to_string(m_path));
            }
            done += *count;
            // A partial block before the end would leave the next direct request unaligned
            if (m_mode == Mode::DIRECT && done < needed && done % direct_alignment != 0) {
                throw std::runtime_error("Direct read returned an unaligned partial block from " +
                                         path_to_string(m_path));
            }
        }
        return true;
    };
    if (m_mode == Mode::BUFFERED) {
        if (!read_blocks(static_cast<char*>(dst), bytes, bytes, offset)) {
            throw std::runtime_error("Read into an inaccessible buffer from " + path_to_string(m_path));
        }
        return;
    }
    const auto aligned = [](size_t value) {
        return value % direct_alignment == 0;
    };
    if (aligned(offset) && aligned(bytes) && aligned(reinterpret_cast<uintptr_t>(dst)) &&
        read_blocks(static_cast<char*>(dst), bytes, bytes, offset)) {
        return;
    }
    const size_t aligned_offset = offset - offset % direct_alignment;
    const size_t prefix = offset - aligned_offset;
    const size_t needed = prefix + bytes;
    const size_t span = (needed + direct_alignment - 1) / direct_alignment * direct_alignment;
    char* staging = direct_staging(span);
    if (!read_blocks(staging, needed, span, aligned_offset)) {
        throw std::runtime_error("Direct read into the staging buffer failed: " + path_to_string(m_path));
    }
    std::memcpy(dst, staging + prefix, bytes);
}

WeightFileReader::Range WeightFileReader::widened(size_t offset, size_t bytes, const void* buffer) const noexcept {
    const auto address = reinterpret_cast<uintptr_t>(buffer);
    if (m_mode == Mode::BUFFERED || address % direct_alignment != 0) {
        return {offset, bytes, 0};
    }
    const size_t begin = offset - offset % direct_alignment;
    const size_t end = (offset + bytes + direct_alignment - 1) / direct_alignment * direct_alignment;
    if (end > m_size) {
        return {offset, bytes, 0};
    }
    return {begin, end - begin, offset - begin};
}

size_t WeightFileReader::in_place_capacity(size_t offset, size_t bytes) const noexcept {
    if (m_mode == Mode::BUFFERED) {
        return bytes;
    }
    const size_t begin = offset - offset % direct_alignment;
    return (offset + bytes + direct_alignment - 1) / direct_alignment * direct_alignment - begin;
}

size_t WeightFileReader::read_in_place(void* buffer, size_t bytes, size_t offset) const {
    const auto range = widened(offset, bytes, buffer);
    read(buffer, range.bytes, range.offset);
    return range.prefix;
}

}  // namespace ov::util
