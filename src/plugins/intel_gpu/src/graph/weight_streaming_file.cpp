// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_streaming_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#endif

#include "data_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "program_node.h"

namespace cldnn::weight_streaming {

// Like ov::wsh::Extension::hint_evict: model pages that were read once leave the working set and stay reclaimable.
void release_pages(const void* ptr, size_t bytes) {
#ifdef _WIN32
    constexpr uintptr_t page = 4096;
    const auto begin = reinterpret_cast<uintptr_t>(ptr) & ~(page - 1);
    const auto end = (reinterpret_cast<uintptr_t>(ptr) + bytes + page - 1) & ~(page - 1);
    ::VirtualUnlock(reinterpret_cast<void*>(begin), end - begin);
#else
    (void)ptr;
    (void)bytes;
#endif
}

#ifdef _WIN32
// Units are written once to an unbuffered file and read back for every pass with overlapped I/O that bypasses the page
// cache. Reads straight into host slots wait until the compute queue no longer reads the slot. Reads into pinned staging
// run ahead in unit order, into the next pass too, and a staging buffer is copied to its device slot once the slot is free.
// The reader thread sets the user event the host waits for before the unit's first kernel.
struct state::file_source {
    static constexpr size_t chunk = 4 * 1024 * 1024;
    // Two units keep the SSD busy while the third is copied to the device.
    static constexpr size_t staging_count = 3;

    struct job {
        size_t unit;
        size_t slot;
        event::ptr slot_free;
        event::ptr ready;
    };

    HANDLE handle = INVALID_HANDLE_VALUE;
    // A read of `bytes` (sector multiple) at `offset` of `file` into the slot at `slot_offset`; at least `need` must arrive.
    struct read_op {
        HANDLE file;
        uint64_t offset;
        size_t slot_offset;
        size_t bytes;
        size_t need;
    };
    std::vector<std::vector<read_op>> reads;  // per unit
    // A small constant of an imported blob, copied from the blob into the slot instead of being read from the file.
    struct copy_op {
        const char* source;
        size_t slot_offset;
        size_t size;
    };
    std::vector<std::vector<copy_op>> copies;            // per unit
    std::deque<std::vector<char>> small_data;            // the bytes that the copies refer to
    std::vector<size_t> sizes;                           // bytes of each unit, padded to the sector alignment
    std::vector<std::vector<state::segment>> host_tier;  // per unit: pinned host copies, empty when the unit is in the file
    std::vector<memory::ptr> slots;
    std::vector<memory::ptr> staging;  // empty when the reads go straight into the slots
    stream::ptr copy_stream;
    std::vector<std::vector<OVERLAPPED>> io;  // per staging buffer (or slot), per read
    std::vector<std::vector<HANDLE>> io_events;
    char* export_buffer = nullptr;  // sector-aligned copy of one unit for export
    size_t export_unit = SIZE_MAX;
    std::map<std::filesystem::path, HANDLE> blob_files;  // imported blobs that units are read from

    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    std::deque<job> queue;
    bool stop = false;
    std::string error;
    std::thread worker;

    ~file_source() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        wake.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        for (auto& events : io_events) {
            for (auto e : events) {
                CloseHandle(e);
            }
        }
        if (export_buffer != nullptr) {
            VirtualFree(export_buffer, 0, MEM_RELEASE);
        }
        for (const auto& [path, blob] : blob_files) {
            CloseHandle(blob);
        }
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
        }
    }

    void fail(const std::string& message) {
        std::lock_guard<std::mutex> lock(mutex);
        if (error.empty()) {
            error = message;
        }
    }

    void post(job j) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            OPENVINO_ASSERT(error.empty(), "[GPU] Weight streaming read failed: ", error);
            queue.push_back(std::move(j));
        }
        wake.notify_all();
    }

    void wait_ready(const event::ptr& ready) {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&] {
            return ready->is_set();
        });
        OPENVINO_ASSERT(error.empty(), "[GPU] Weight streaming read failed: ", error);
    }

    void mark_ready(const event::ptr& ready) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            ready->set();
        }
        done.notify_all();
    }

    char* target(size_t index) const {
        return static_cast<char*>((staging.empty() ? slots[index] : staging[index])->buffer_ptr());
    }

    bool issue(const job& j) {
        return issue(j.unit, j.slot);
    }

    // Starts the reads of `unit` into staging (or slot) `index`.
    bool issue(size_t unit, size_t index) {
        if (!host_tier[unit].empty()) {
            return true;
        }
        char* dst = target(index);
        const auto& ops = reads[unit];
        for (size_t i = 0; i < ops.size(); ++i) {
            auto& o = io[index][i];
            o = {};
            o.Offset = static_cast<DWORD>(ops[i].offset);
            o.OffsetHigh = static_cast<DWORD>(ops[i].offset >> 32);
            o.hEvent = io_events[index][i];
            if (!ReadFile(ops[i].file, dst + ops[i].slot_offset, static_cast<DWORD>(ops[i].bytes), nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
                fail("ReadFile error " + std::to_string(GetLastError()));
                for (size_t k = 0; k < i; ++k) {
                    DWORD ignored = 0;
                    GetOverlappedResult(ops[k].file, &io[index][k], &ignored, TRUE);
                }
                return false;
            }
        }
        return true;
    }

    // Waits for every read of `unit` into `index`, so that none is still writing into the buffer after an error.
    bool finish(size_t unit, size_t index) {
        if (!host_tier[unit].empty()) {
            return true;
        }
        const auto& ops = reads[unit];
        bool ok = true;
        for (size_t i = 0; i < ops.size(); ++i) {
            DWORD got = 0;
            if (!GetOverlappedResult(ops[i].file, &io[index][i], &got, TRUE) || got < ops[i].need) {
                fail("read error " + std::to_string(GetLastError()));
                ok = false;
            }
        }
        return ok;
    }

    bool complete(const job& j) {
        return complete(j, j.slot);
    }

    // Copies `j.unit`, read into `index`, to its device slot once the slot is free (or only waits for the reads when they went
    // straight into the slot).
    bool complete(const job& j, size_t index) {
        if (!host_tier[j.unit].empty()) {
            if (j.slot_free) {
                j.slot_free->wait();
            }
            for (const auto& segment : host_tier[j.unit]) {
                slots[j.slot]->copy_from(*copy_stream, *segment.host, 0, segment.offset, segment.host->size(), false);
            }
            copy_stream->finish();
            return true;
        }
        if (!finish(j.unit, index)) {
            return false;
        }
        char* dst = target(index);
        for (const auto& c : copies[j.unit]) {
            std::memcpy(dst + c.slot_offset, c.source, c.size);
        }
        if (!staging.empty()) {
            if (j.slot_free) {
                j.slot_free->wait();
            }
            slots[j.slot]->copy_from(*copy_stream, *staging[index], 0, 0, sizes[j.unit], true);
        }
        return true;
    }

    // Blocking read of a whole unit into `dst` (sector aligned, at least sizes[unit] bytes), independent of the reader.
    void read_unit(size_t unit, char* dst) {
        const auto& ops = reads[unit];
        std::vector<OVERLAPPED> o(ops.size());
        std::vector<HANDLE> events(ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            events[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            o[i].Offset = static_cast<DWORD>(ops[i].offset);
            o[i].OffsetHigh = static_cast<DWORD>(ops[i].offset >> 32);
            o[i].hEvent = events[i];
            const bool started =
                ReadFile(ops[i].file, dst + ops[i].slot_offset, static_cast<DWORD>(ops[i].bytes), nullptr, &o[i]) || GetLastError() == ERROR_IO_PENDING;
            OPENVINO_ASSERT(started, "[GPU] Weight streaming read failed: error ", GetLastError());
        }
        for (size_t i = 0; i < ops.size(); ++i) {
            DWORD got = 0;
            for (const auto& c : copies[unit]) {
                std::memcpy(dst + c.slot_offset, c.source, c.size);
            }
            const bool ok = GetOverlappedResult(ops[i].file, &o[i], &got, TRUE) && got >= ops[i].need;
            CloseHandle(events[i]);
            OPENVINO_ASSERT(ok, "[GPU] Weight streaming read failed: error ", GetLastError());
        }
    }

    // Bytes of one streamed constant, read from the file; the unit stays cached for the next constants of the same unit.
    const char* exported_bytes(size_t unit, size_t offset) {
        if (export_buffer == nullptr) {
            const size_t largest = *std::max_element(sizes.begin(), sizes.end());
            export_buffer = static_cast<char*>(VirtualAlloc(nullptr, largest, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            OPENVINO_ASSERT(export_buffer != nullptr, "[GPU] Weight streaming cannot allocate the export buffer");
        }
        if (export_unit != unit) {
            read_unit(unit, export_buffer);
            export_unit = unit;
        }
        return export_buffer + offset;
    }

    // Reads ahead in unit order, wrapping into the next pass, while staging buffers are free; posts only gate the copies.
    void run_ahead() {
        struct ahead {
            size_t unit, buffer;
            bool ok;
        };
        std::deque<ahead> reading;
        size_t next_unit = SIZE_MAX;
        size_t next_buffer = 0;
        auto drain = [&] {
            for (const auto& a : reading) {
                if (a.ok) {
                    finish(a.unit, a.buffer);
                }
            }
            reading.clear();
        };
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            wake.wait(lock, [&] {
                return stop || !queue.empty() || (next_unit != SIZE_MAX && reading.size() < staging.size());
            });
            if (stop) {
                break;
            }
            // First pass, or a pass that did not run to the end: restart the reads at the posted unit.
            if (!queue.empty() && (reading.empty() ? next_unit : reading.front().unit) != queue.front().unit) {
                lock.unlock();
                drain();
                lock.lock();
                next_unit = queue.front().unit;
            }
            while (next_unit != SIZE_MAX && reading.size() < staging.size()) {
                const size_t unit = next_unit;
                const size_t buffer = next_buffer;
                const bool healthy = error.empty();
                lock.unlock();
                const bool ok = healthy && issue(unit, buffer);
                lock.lock();
                reading.push_back({unit, buffer, ok});
                next_unit = (unit + 1) % reads.size();
                next_buffer = (buffer + 1) % staging.size();
            }
            if (queue.empty()) {
                continue;
            }
            // A post that arrived while reads were issued is checked against the reads at the top of the loop.
            if (reading.front().unit != queue.front().unit) {
                continue;
            }
            job j = std::move(queue.front());
            queue.pop_front();
            const auto a = reading.front();
            reading.pop_front();
            lock.unlock();
            if (a.ok) {
                complete(j, a.buffer);
            }
            // Set even after an error so that nothing waits forever; the error is reported to the host.
            mark_ready(j.ready);
            lock.lock();
        }
        // Reads that were issued must finish before the buffers and the OVERLAPPED structures go away.
        lock.unlock();
        drain();
    }

    void run() {
        if (!staging.empty()) {
            run_ahead();
            return;
        }
        std::deque<job> in_flight;
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            wake.wait(lock, [&] {
                return stop || !queue.empty() || !in_flight.empty();
            });
            if (stop) {
                break;
            }
            // Keep a read going for every slot whose previous unit has finished computing.
            while (!queue.empty() && in_flight.size() < slots.size()) {
                auto& next = queue.front();
                if (next.slot_free && !next.slot_free->is_set()) {
                    if (!in_flight.empty()) {
                        break;
                    }
                    auto slot_free = next.slot_free;
                    lock.unlock();
                    slot_free->wait();
                    lock.lock();
                }
                job j = std::move(queue.front());
                queue.pop_front();
                const bool healthy = error.empty();
                lock.unlock();
                const bool ok = healthy && issue(j);
                lock.lock();
                if (!ok) {
                    j.ready->set();
                    done.notify_all();
                    continue;
                }
                in_flight.push_back(std::move(j));
            }
            if (in_flight.empty()) {
                continue;
            }
            job j = std::move(in_flight.front());
            in_flight.pop_front();
            lock.unlock();
            complete(j);
            // Set even after an error so that nothing waits forever; the error is reported to the host.
            mark_ready(j.ready);
            lock.lock();
        }
        // Reads that were issued must finish before the slots and the OVERLAPPED structures go away.
        lock.unlock();
        for (const auto& pending : in_flight) {
            complete(pending);
        }
    }
};

// Writes every unit to a new file in `dir` that is deleted when it is closed, and releases the host copies. With a device
// slot, units worth up to `host_budget` bytes, spread evenly over the order, stay in pinned host memory instead.
std::shared_ptr<state::file_source> make_file_source(program& p, state& s, const std::string& dir, bool direct, size_t slot_bytes, uint64_t host_budget) {
    constexpr size_t sector = 4096;
    std::error_code directory_error;
    OPENVINO_ASSERT(std::filesystem::is_directory(dir, directory_error), "[GPU] GPU_WEIGHTS_STREAMING_SSD_DIR '", dir, "' is not an existing directory");
    auto file = std::make_shared<state::file_source>();
    static std::atomic<unsigned> counter{0};
    const std::string path = (std::filesystem::path(dir) / ("ov_gpu_weight_streaming_" + std::to_string(GetCurrentProcessId()) + "_" +
                                                            std::to_string(counter++) + "_" + std::to_string(std::random_device{}()) + ".bin"))
                                 .string();
    // CREATE_NEW: never reuse or follow something that already exists at this path.
    file->handle = CreateFileA(path.c_str(),
                               GENERIC_READ | GENERIC_WRITE,
                               0,
                               nullptr,
                               CREATE_NEW,
                               FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE,
                               nullptr);
    OPENVINO_ASSERT(file->handle != INVALID_HANDLE_VALUE, "[GPU] Weight streaming cannot create ", path, ": error ", GetLastError());

    const auto write_start = std::chrono::steady_clock::now();
    size_t streamed = 0;
    for (const auto& unit : s.units) {
        streamed += unit.bytes;
    }
    const double host_share = direct || streamed == 0 ? 0.0 : std::min(1.0, static_cast<double>(host_budget) / streamed);
    double credit = 0;
    size_t host_bytes = 0;
    size_t blob_bytes = 0;
    uint64_t position = 0;
    std::vector<size_t> file_units;
    std::vector<uint64_t> file_offset(s.units.size());
    // Reads of a unit whose constants are all sector-aligned in an imported blob file; false if any of them is not. Small
    // constants (scales, zero points) lie far from the weights in the blob, so they are kept in memory instead of costing a
    // scattered read each, which also lets the blob mapping go: a mapped file makes direct reads of it slower.
    constexpr size_t small_constant_bytes = 1024 * 1024;
    auto blob_reads = [&](const state::unit& unit, std::vector<state::file_source::read_op>& ops, std::vector<state::file_source::copy_op>& copies) {
        for (const auto& segment : unit.segments) {
            const auto* in_blob = dynamic_cast<const blob_file_memory*>(segment.host.get());
            if (in_blob == nullptr || in_blob->file_offset % sector != 0) {
                return false;
            }
            const size_t size = segment.host->size();
            if (size < small_constant_bytes) {
                const char* mapped = static_cast<const char*>(segment.host->lock(p.get_stream(), mem_lock_type::read));
                segment.host->unlock(p.get_stream());
                auto& owned = file->small_data.emplace_back(size);
                std::memcpy(owned.data(), mapped, size);
                copies.push_back({owned.data(), segment.offset, size});
                continue;
            }
            auto& blob = file->blob_files[*in_blob->file];
            if (blob == nullptr) {
                blob = CreateFileW(in_blob->file->c_str(),
                                   GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr,
                                   OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                                   nullptr);
                OPENVINO_ASSERT(blob != INVALID_HANDLE_VALUE, "[GPU] Weight streaming cannot open ", in_blob->file->string(), ": error ", GetLastError());
            }
            const size_t padded = (size + sector - 1) / sector * sector;
            for (size_t offset = 0; offset < padded; offset += state::file_source::chunk) {
                const size_t n = std::min(state::file_source::chunk, padded - offset);
                ops.push_back({blob, in_blob->file_offset + offset, segment.offset + offset, n, std::min(n, size - std::min(size, offset))});
            }
        }
        return true;
    };
    // Host tier units are written too: an export reads every unit back from the file.
    for (size_t u = 0; u < s.units.size(); ++u) {
        auto& unit = s.units[u];
        const size_t bytes = (unit.bytes + sector - 1) / sector * sector;
        file->sizes.push_back(bytes);
        file->host_tier.emplace_back();
        credit += host_share * unit.bytes;
        if (credit >= unit.bytes && host_bytes + unit.bytes <= host_budget) {
            credit -= unit.bytes;
            host_bytes += unit.bytes;
            for (const auto& segment : unit.segments) {
                auto host = segment.host->get_allocation_type() == allocation_type::usm_host
                                ? segment.host
                                : materialize(p.get_engine(), p.get_stream(), *segment.host, allocation_type::usm_host);
                file->host_tier.back().push_back({host, segment.offset});
            }
        }
        std::vector<state::file_source::read_op> blob_ops;
        std::vector<state::file_source::copy_op> blob_copies;
        if (blob_reads(unit, blob_ops, blob_copies)) {
            file->reads.push_back(std::move(blob_ops));
            file->copies.push_back(std::move(blob_copies));
            blob_bytes += unit.bytes;
            unit.segments.clear();
            continue;
        }
        file->copies.emplace_back();
        file_offset[u] = position;
        std::vector<state::file_source::read_op> ops;
        for (size_t offset = 0; offset < bytes; offset += state::file_source::chunk) {
            const size_t n = std::min(state::file_source::chunk, bytes - offset);
            ops.push_back({file->handle, position + offset, offset, n, n});
        }
        file->reads.push_back(std::move(ops));
        file_units.push_back(u);
        position += bytes;
    }

    ULARGE_INTEGER available{};
    if (GetDiskFreeSpaceExA(dir.c_str(), &available, nullptr, nullptr)) {
        OPENVINO_ASSERT(available.QuadPart >= position,
                        "[GPU] Weight streaming needs ",
                        position,
                        " bytes in GPU_WEIGHTS_STREAMING_SSD_DIR '",
                        dir,
                        "', only ",
                        available.QuadPart,
                        " bytes are free");
    }

    // NTFS serializes writes that extend a file, so one writer thread drains the buffers while the next units are
    // gathered. Gathering copies in parallel pieces, which keeps several page faults on the model file in flight.
    constexpr size_t buffers = 3;
    constexpr size_t prefetch_ahead = 2;
    constexpr size_t piece = 1024 * 1024;
    std::array<char*, buffers> buffer{};
    for (auto& b : buffer) {
        b = static_cast<char*>(VirtualAlloc(nullptr, slot_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        OPENVINO_ASSERT(b != nullptr, "[GPU] Weight streaming cannot allocate the write buffer");
    }
    struct write_job {
        size_t buffer;
        uint64_t offset;
        size_t bytes;
    };
    std::mutex write_mutex;
    std::condition_variable write_cv;
    std::deque<write_job> write_jobs;
    std::array<bool, buffers> busy{};
    bool gathering = true;
    DWORD write_error = 0;
    std::thread writer([&] {
        HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        std::unique_lock<std::mutex> lock(write_mutex);
        while (true) {
            write_cv.wait(lock, [&] {
                return !write_jobs.empty() || !gathering;
            });
            if (write_jobs.empty()) {
                break;
            }
            const auto job = write_jobs.front();
            write_jobs.pop_front();
            lock.unlock();
            OVERLAPPED o{};
            o.Offset = static_cast<DWORD>(job.offset);
            o.OffsetHigh = static_cast<DWORD>(job.offset >> 32);
            o.hEvent = event;
            DWORD written = 0;
            const bool ok = (WriteFile(file->handle, buffer[job.buffer], static_cast<DWORD>(job.bytes), nullptr, &o) || GetLastError() == ERROR_IO_PENDING) &&
                            GetOverlappedResult(file->handle, &o, &written, TRUE) && written == job.bytes;
            lock.lock();
            if (!ok && write_error == 0) {
                write_error = GetLastError() != 0 ? GetLastError() : ERROR_WRITE_FAULT;
            }
            busy[job.buffer] = false;
            write_cv.notify_all();
        }
        CloseHandle(event);
    });
    auto prefetch = [&](size_t u) {
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        for (const auto& segment : s.units[u].segments) {
            if (is_host_view(*segment.host)) {
                ranges.push_back({segment.host->lock(p.get_stream(), mem_lock_type::read), segment.host->size()});
                segment.host->unlock(p.get_stream());
            }
        }
        if (!ranges.empty()) {
            PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
        }
    };
    double gather_ms = 0;
    for (size_t i = 0; i < std::min(prefetch_ahead, file_units.size()); ++i) {
        prefetch(file_units[i]);
    }
    for (size_t i = 0; i < file_units.size(); ++i) {
        const size_t u = file_units[i];
        auto& unit = s.units[u];
        if (i + prefetch_ahead < file_units.size()) {
            prefetch(file_units[i + prefetch_ahead]);
        }
        const size_t b = i % buffers;
        {
            std::unique_lock<std::mutex> lock(write_mutex);
            write_cv.wait(lock, [&] {
                return !busy[b];
            });
            if (write_error != 0) {
                break;
            }
        }
        const auto gather_start = std::chrono::steady_clock::now();
        const size_t bytes = file->sizes[u];
        size_t filled = 0;
        for (const auto& segment : unit.segments) {
            std::memset(buffer[b] + filled, 0, segment.offset - filled);
            mem_lock<char, mem_lock_type::read> lock(segment.host, p.get_stream());
            const char* src = lock.data();
            char* dst = buffer[b] + segment.offset;
            const size_t size = segment.host->size();
            ov::parallel_for((size + piece - 1) / piece, [&](size_t c) {
                std::memcpy(dst + c * piece, src + c * piece, std::min(piece, size - c * piece));
            });
            if (is_host_view(*segment.host)) {
                release_pages(src, size);
            }
            filled = segment.offset + size;
        }
        std::memset(buffer[b] + filled, 0, bytes - filled);
        gather_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gather_start).count();
        unit.segments.clear();
        {
            std::lock_guard<std::mutex> lock(write_mutex);
            busy[b] = true;
            write_jobs.push_back({b, file_offset[u], bytes});
        }
        write_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(write_mutex);
        gathering = false;
    }
    write_cv.notify_all();
    writer.join();
    for (auto b : buffer) {
        VirtualFree(b, 0, MEM_RELEASE);
    }
    OPENVINO_ASSERT(write_error == 0,
                    "[GPU] Weight streaming cannot write ",
                    path,
                    ": error ",
                    write_error,
                    write_error == ERROR_DISK_FULL || write_error == ERROR_HANDLE_DISK_FULL ? " (disk full)" : "");
    s.host_sources.clear();
    s.reads_blob_file = blob_bytes > 0;
    if (p.get_config().get_weights_streaming_verbose()) {
        const auto write_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - write_start).count();
        std::cerr << "[GPU] weight streaming tiers: host_units="
                  << std::count_if(file->host_tier.begin(),
                                   file->host_tier.end(),
                                   [](const auto& v) {
                                       return !v.empty();
                                   })
                  << " host_bytes=" << host_bytes << " blob_bytes=" << blob_bytes << " file_bytes=" << position
                  << " write_ms=" << static_cast<int64_t>(write_ms) << " gather_ms=" << static_cast<int64_t>(gather_ms) << std::endl;
    }

    file->slots = s.slots;
    auto& engine = p.get_engine();
    if (!direct) {
        const layout staging_layout{ov::PartialShape{static_cast<int64_t>(slot_bytes)}, data_types::u8, format::bfyx};
        for (size_t i = 0; i < state::file_source::staging_count; ++i) {
            file->staging.push_back(engine.allocate_memory(staging_layout, allocation_type::usm_host, false));
        }
        ExecutionConfig copy_config;
        copy_config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        file->copy_stream = engine.create_stream(copy_config);
    }
    size_t max_reads = 0;
    for (const auto& ops : file->reads) {
        max_reads = std::max(max_reads, ops.size());
    }
    const size_t io_buffers = std::max(s.slots.size(), file->staging.size());
    file->io.assign(io_buffers, std::vector<OVERLAPPED>(max_reads));
    file->io_events.assign(io_buffers, std::vector<HANDLE>(max_reads));
    for (auto& events : file->io_events) {
        for (auto& e : events) {
            e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        }
    }
    file->worker = std::thread([raw = file.get()] {
        raw->run();
    });
    return file;
}

namespace {
// Setting an OpenCL user event from the reader thread can block while the host thread is in a blocking driver call.
struct host_event : event {
    void wait_impl() override {
        OPENVINO_THROW("[GPU] Weight streaming: a read is waited for through the file source");
    }
    void set_impl() override {}
    bool is_set_impl() override {
        return false;
    }
};

// Querying an OpenCL marker from the reader thread blocks for the whole tail of a pass on iGPU (lm_head, output wait).
struct flag_event : event {
    flag_event(memory::ptr flag, uint8_t generation)
        : flag(std::move(flag)),
          byte(static_cast<const volatile uint8_t*>(this->flag->buffer_ptr())),
          generation(generation) {}
    void wait_impl() override {
        while (!is_set_impl()) {
            std::this_thread::yield();
        }
    }
    void set_impl() override {}
    bool is_set_impl() override {
        return *byte == generation;
    }
    memory::ptr flag;
    const volatile uint8_t* byte;
    uint8_t generation;
};
}  // namespace

event::ptr make_flag_event(memory::ptr flag, uint8_t generation) {
    return std::make_shared<flag_event>(std::move(flag), generation);
}

event::ptr make_ready_event(stream&) {
    return std::make_shared<host_event>();
}

void post_unit(state::file_source& file, size_t unit, size_t slot, event::ptr slot_free, event::ptr ready) {
    file.post({unit, slot, std::move(slot_free), std::move(ready)});
}

void wait_unit(state::file_source& file, const event::ptr& ready) {
    file.wait_ready(ready);
}

const char* file_exported_bytes(state::file_source& file, size_t unit, size_t offset) {
    return file.exported_bytes(unit, offset);
}
#else
std::shared_ptr<state::file_source> make_file_source(program&, state&, const std::string&, bool, size_t, uint64_t) {
    OPENVINO_THROW("[GPU] Weight streaming from a file is only implemented on Windows");
}

event::ptr make_ready_event(stream& compute) {
    return compute.create_user_event(false);
}

event::ptr make_flag_event(memory::ptr, uint8_t) {
    return nullptr;
}

void post_unit(state::file_source&, size_t, size_t, event::ptr, event::ptr) {}

void wait_unit(state::file_source&, const event::ptr&) {}

const char* file_exported_bytes(state::file_source&, size_t, size_t) {
    return nullptr;
}
#endif

}  // namespace cldnn::weight_streaming