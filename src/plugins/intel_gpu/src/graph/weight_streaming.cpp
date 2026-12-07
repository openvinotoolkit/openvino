// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_streaming.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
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

namespace {

using data_node = typed_program_node<data>;

constexpr size_t slot_alignment = 4096;

// Like ov::wsh::Extension::hint_evict: model pages that were read once leave the working set and stay reclaimable.
void release_pages(const void* ptr, size_t bytes) {
#ifdef _WIN32
    constexpr uintptr_t page = 4096;
    const auto begin = reinterpret_cast<uintptr_t>(ptr) & ~(page - 1);
    const auto end = (reinterpret_cast<uintptr_t>(ptr) + bytes + page - 1) & ~(page - 1);
    ::VirtualUnlock(reinterpret_cast<void*>(begin), end - begin);
#endif
}

// Data node that only this consumer reads and that is not needed on the host, i.e. a candidate for a streamed module.
data_node* exclusive_constant(program_node* dep) {
    if (!dep->is_type<data>() || dep->get_users().size() != 1 || dep->is_shape_infer_dep() || dep->need_lockable_memory()) {
        return nullptr;
    }
    auto& node = dep->as<data>();
    const auto mem = node.get_attached_memory_ptr();
    return mem && mem->size() > 0 ? &node : nullptr;
}

// Integrated GPUs keep constants in host-visible memory by default; with a budget they take the discrete GPU placement.
bool streams_on_integrated(engine& engine, const ExecutionConfig& config) {
    return requested(config) && engine.get_device_info().dev_type == device_type::integrated_gpu && engine.supports_allocation(allocation_type::usm_device);
}

// A model matched by weights_streaming_host_model_match has all larger constants in host memory and reads them in place,
// so its decoder layers must not be taken for streamed modules.
bool reads_constants_from_host(program& p) {
    if (p.get_config().get_weights_streaming_host_model_match().empty()) {
        return false;
    }
    bool host = false;
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>()) {
            continue;
        }
        const auto mem = node->as<data>().get_attached_memory_ptr();
        if (!mem || mem->size() < min_host_model_constant_bytes) {
            continue;
        }
        if (mem->get_allocation_type() == allocation_type::usm_device) {
            return false;
        }
        host = host || mem->get_allocation_type() == allocation_type::usm_host || is_host_view(*mem);
    }
    return host;
}

}  // namespace

#ifdef _WIN32
// Units are written once to an unbuffered file and read back for every pass with overlapped I/O that bypasses the page
// cache. A reader thread fills the slots in unit order: it waits until the slot is no longer read by the compute queue,
// reads the unit (straight into the slot, or into pinned staging that is then copied to a device slot) and sets the user
// event the compute queue waits for.
struct state::file_source {
    static constexpr size_t chunk = 4 * 1024 * 1024;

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
    std::vector<std::vector<read_op>> reads;             // per unit
    std::vector<size_t> sizes;                           // bytes of each unit, padded to the sector alignment
    std::vector<std::vector<state::segment>> host_tier;  // per unit: pinned host copies, empty when the unit is in the file
    std::vector<memory::ptr> slots;
    std::vector<memory::ptr> staging;  // empty when the reads go straight into the slots
    stream::ptr copy_stream;
    std::vector<std::vector<OVERLAPPED>> io;  // per slot, per read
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

    char* target(size_t slot) const {
        return static_cast<char*>((staging.empty() ? slots[slot] : staging[slot])->buffer_ptr());
    }

    bool issue(const job& j) {
        if (!host_tier[j.unit].empty()) {
            return true;
        }
        char* dst = target(j.slot);
        const auto& ops = reads[j.unit];
        for (size_t i = 0; i < ops.size(); ++i) {
            auto& o = io[j.slot][i];
            o = {};
            o.Offset = static_cast<DWORD>(ops[i].offset);
            o.OffsetHigh = static_cast<DWORD>(ops[i].offset >> 32);
            o.hEvent = io_events[j.slot][i];
            if (!ReadFile(ops[i].file, dst + ops[i].slot_offset, static_cast<DWORD>(ops[i].bytes), nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
                fail("ReadFile error " + std::to_string(GetLastError()));
                for (size_t k = 0; k < i; ++k) {
                    DWORD ignored = 0;
                    GetOverlappedResult(ops[k].file, &io[j.slot][k], &ignored, TRUE);
                }
                return false;
            }
        }
        return true;
    }

    bool complete(const job& j) {
        if (!host_tier[j.unit].empty()) {
            for (const auto& segment : host_tier[j.unit]) {
                slots[j.slot]->copy_from(*copy_stream, *segment.host, 0, segment.offset, segment.host->size(), false);
            }
            copy_stream->finish();
            return true;
        }
        // Every read is waited for, so that none is still writing into the slot after an error.
        const auto& ops = reads[j.unit];
        bool ok = true;
        for (size_t i = 0; i < ops.size(); ++i) {
            DWORD got = 0;
            if (!GetOverlappedResult(ops[i].file, &io[j.slot][i], &got, TRUE) || got < ops[i].need) {
                fail("read error " + std::to_string(GetLastError()));
                ok = false;
            }
        }
        if (!ok) {
            return false;
        }
        if (!staging.empty()) {
            slots[j.slot]->copy_from(*copy_stream, *staging[j.slot], 0, 0, sizes[j.unit], true);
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

    void run() {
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
    }
};

namespace {

// Writes every unit to a new file in `dir` that is deleted when it is closed, and releases the host copies. With a device
// slot, units worth up to `host_budget` bytes, spread evenly over the order, stay in pinned host memory instead.
std::shared_ptr<state::file_source> make_file_source(program& p, state& s, const std::string& dir, bool direct, size_t slot_bytes, uint64_t host_budget) {
    constexpr size_t sector = 4096;
    std::error_code directory_error;
    OPENVINO_ASSERT(std::filesystem::is_directory(dir, directory_error), "[GPU] GPU_WEIGHTS_STREAMING_SSD_DIR '", dir, "' is not an existing directory");
    auto file = std::make_shared<state::file_source>();
    static std::atomic<unsigned> counter{0};
    const std::string path =
        (std::filesystem::path(dir) / ("ov_gpu_weight_streaming_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(counter++) + ".bin")).string();
    file->handle = CreateFileA(path.c_str(),
                               GENERIC_READ | GENERIC_WRITE,
                               0,
                               nullptr,
                               CREATE_ALWAYS,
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
    // Reads of a unit whose constants are all sector-aligned in an imported blob file; empty if any of them is not.
    auto blob_reads = [&](const state::unit& unit) {
        std::vector<state::file_source::read_op> ops;
        for (const auto& segment : unit.segments) {
            const auto* in_blob = dynamic_cast<const blob_file_memory*>(segment.host.get());
            if (in_blob == nullptr || in_blob->file_offset % sector != 0) {
                return std::vector<state::file_source::read_op>{};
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
            const size_t size = segment.host->size();
            const size_t padded = (size + sector - 1) / sector * sector;
            for (size_t offset = 0; offset < padded; offset += state::file_source::chunk) {
                const size_t n = std::min(state::file_source::chunk, padded - offset);
                ops.push_back({blob, in_blob->file_offset + offset, segment.offset + offset, n, std::min(n, size - std::min(size, offset))});
            }
        }
        return ops;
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
        if (auto ops = blob_reads(unit); !ops.empty()) {
            file->reads.push_back(std::move(ops));
            blob_bytes += unit.bytes;
            unit.segments.clear();
            continue;
        }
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
        for (size_t i = 0; i < s.slots.size(); ++i) {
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
    file->io.assign(s.slots.size(), std::vector<OVERLAPPED>(max_reads));
    file->io_events.assign(s.slots.size(), std::vector<HANDLE>(max_reads));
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

}  // namespace
#else
struct state::file_source {
    struct job {
        size_t unit;
        size_t slot;
        event::ptr slot_free;
        event::ptr ready;
    };
    void post(job) {}
    void wait_ready(const event::ptr&) {}
    const char* exported_bytes(size_t, size_t) {
        return nullptr;
    }
};

namespace {

std::shared_ptr<state::file_source> make_file_source(program&, state&, const std::string&, bool, size_t, uint64_t) {
    OPENVINO_THROW("[GPU] Weight streaming from a file is only implemented on Windows");
}

}  // namespace
#endif

bool is_supported(engine& engine, const ExecutionConfig& config) {
    if (engine.type() != engine_types::ocl) {
        return false;
    }
    const bool discrete = engine.get_device_info().dev_type == device_type::discrete_gpu && engine.keeps_constants_in_device_memory();
    return discrete || streams_on_integrated(engine, config);
}

bool device_constants(engine& engine, const ExecutionConfig& config) {
    return engine.keeps_constants_in_device_memory() || (engine.type() == engine_types::ocl && streams_on_integrated(engine, config));
}

selection select_modules(const std::vector<candidate>& eligible, size_t total, uint64_t budget) {
    selection best;
    const size_t target = budget - budget / 100;
    std::set<size_t> size_limits;
    for (const auto& unit : eligible) {
        size_limits.insert(unit.bytes);
    }
    size_t best_copy = SIZE_MAX;
    size_t min_estimate = SIZE_MAX;
    for (const size_t limit : size_limits) {
        std::vector<const candidate*> pool;
        size_t pool_bytes = 0;
        for (const auto& unit : eligible) {
            if (unit.bytes <= limit) {
                pool.push_back(&unit);
                pool_bytes += unit.bytes;
            }
        }
        // Streaming the whole pool leaves the least on the device for this slot size.
        min_estimate = std::min(min_estimate, device_bytes_with(total, pool_bytes, limit, pool.size()));
        for (size_t count = 1; count <= pool.size(); ++count) {
            size_t streamed = 0;
            size_t largest = 0;
            for (size_t i = 0; i < count; ++i) {
                const auto& unit = *pool[i * pool.size() / count];
                streamed += unit.bytes;
                largest = std::max(largest, unit.bytes);
            }
            const size_t estimate = device_bytes_with(total, streamed, largest, count);
            if (estimate > target) {
                continue;
            }
            if (streamed < best_copy) {
                best_copy = streamed;
                best.streamed_bytes = streamed;
                best.slot_bytes = largest;
                best.device_bytes = estimate;
                best.modules.clear();
                for (size_t i = 0; i < count; ++i) {
                    best.modules.insert(pool[i * pool.size() / count]->key);
                }
            }
            break;
        }
    }
    if (min_estimate != SIZE_MAX) {
        best.min_budget = min_estimate + min_estimate / 99;
        while (best.min_budget - best.min_budget / 100 < min_estimate) {
            ++best.min_budget;
        }
    }
    return best;
}

size_t min_budget(const std::vector<candidate>& eligible, size_t total) {
    return eligible.empty() ? total : select_modules(eligible, total, std::numeric_limits<uint64_t>::max()).min_budget;
}

uint64_t resolve_budget(const ExecutionConfig& config, const std::vector<candidate>& eligible, size_t total) {
    const uint64_t bytes = config.get_weights_streaming_budget();
    const uint32_t percent = config.get_weights_streaming_budget_percent();
    OPENVINO_ASSERT(bytes == 0 || percent == 100,
                    "[GPU] ",
                    ov::intel_gpu::weights_streaming_budget.name(),
                    " and ",
                    ov::intel_gpu::weights_streaming_budget_percent.name(),
                    " cannot be set together");
    if (percent == 100) {
        return bytes;
    }
    size_t streamable = 0;
    for (const auto& unit : eligible) {
        streamable += unit.bytes;
    }
    const uint64_t budget = total - streamable + streamable * percent / 100;
    return std::max<uint64_t>(budget, min_budget(eligible, total));
}

std::set<std::string> streamed_modules(program& p) {
    std::set<std::string> modules;
    if (!is_supported(p.get_engine(), p.get_config()) || reads_constants_from_host(p)) {
        return modules;
    }
    for (auto* node : p.get_processing_order()) {
        auto* data = exclusive_constant(node);
        if (data == nullptr) {
            continue;
        }
        const auto& mem = *data->get_attached_memory_ptr();
        if (mem.get_allocation_type() != allocation_type::usm_host && !is_host_view(mem)) {
            continue;
        }
        for (const auto* user : data->get_users()) {
            if (const auto key = module_key(user->id()); !key.empty()) {
                modules.insert(key);
            }
        }
    }
    return modules;
}

memory::ptr materialize(engine& engine, stream& stream, memory& source, allocation_type type) {
    auto mem = engine.allocate_memory(source.get_layout(), type, false);
    const void* bytes = source.lock(stream, mem_lock_type::read);
    mem->copy_from(stream, bytes, 0, 0, source.size(), true);
    if (is_host_view(source)) {
        release_pages(bytes, source.size());
    }
    source.unlock(stream);
    return mem;
}

namespace {

void pack_modules(program& p);

// Host views that pack_modules() did not write to the file get device memory, or lockable memory when read on the host.
void materialize_host_views(program& p) {
    auto& engine = p.get_engine();
    const bool device = device_constants(engine, p.get_config());
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>()) {
            continue;
        }
        auto& constant = node->as<data>();
        const auto mem = constant.get_attached_memory_ptr();
        if (!mem || !is_host_view(*mem)) {
            continue;
        }
        const bool host_read = node->is_shape_infer_dep() || node->need_lockable_memory();
        const auto type = device && !host_read ? allocation_type::usm_device : engine.get_lockable_preferred_memory_allocation_type(false);
        constant.attach_memory(materialize(engine, p.get_stream(), *mem, type), false);
        const_cast<memory::ptr&>(constant.get_primitive()->mem).reset();
    }
}

}  // namespace

void pack(program& p) {
    pack_modules(p);
    materialize_host_views(p);
}

namespace {

void pack_modules(program& p) {
    auto& engine = p.get_engine();
    if (p.get_weight_streaming() || !is_supported(engine, p.get_config()) || reads_constants_from_host(p)) {
        return;
    }

    struct entry {
        data_node* node;
        memory::ptr mem;
    };
    std::map<std::string, std::vector<entry>> by_module;
    std::vector<std::string> module_order;
    std::set<std::string> host_modules;
    std::set<data_node*> visited;
    for (auto* consumer : p.get_processing_order()) {
        const auto key = module_key(consumer->id());
        if (key.empty()) {
            continue;
        }
        for (const auto& dep : consumer->get_dependencies()) {
            auto* data = exclusive_constant(dep.first);
            if (data == nullptr || !visited.insert(data).second) {
                continue;
            }
            auto memory = data->get_attached_memory_ptr();
            // Imported blobs may hold constants as sub-buffers of the mapped cache file; anything not on the device is a host source.
            const bool host = memory->get_allocation_type() != allocation_type::usm_device;
            auto& entries = by_module[key];
            if (entries.empty()) {
                module_order.push_back(key);
            }
            if (host) {
                host_modules.insert(key);
            }
            entries.push_back({data, std::move(memory)});
        }
    }

    const auto& config = p.get_config();
    const bool verbose = config.get_weights_streaming_verbose();

    std::map<std::string, size_t> module_bytes;
    std::vector<candidate> eligible;
    size_t total = 0;
    size_t streamable = 0;
    for (const auto& key : module_order) {
        size_t bytes = 0;
        for (const auto& e : by_module[key]) {
            bytes = (bytes + slot_alignment - 1) / slot_alignment * slot_alignment;
            bytes += e.mem->size();
        }
        module_bytes[key] = bytes;
        total += bytes;
        if (bytes >= min_unit_bytes) {
            eligible.push_back({key, bytes});
            streamable += bytes;
        }
    }
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>() || visited.count(&node->as<data>()) != 0) {
            continue;
        }
        const auto mem = node->as<data>().get_attached_memory_ptr();
        if (mem && (mem->get_allocation_type() == allocation_type::usm_device || is_host_view(*mem))) {
            total += mem->size();
        }
    }
    p.set_weight_streaming_sizes(streamable, min_budget(eligible, total));
    const uint64_t budget = resolve_budget(config, eligible, total);

    // A blob is reused with any budget and a percentage applies to the actual sizes, so the modules are chosen again.
    std::set<std::string> streamed_keys = host_modules;
    if (budget != 0 && (p.is_loaded_from_cache() || config.get_weights_streaming_budget() == 0)) {
        size_t current_streamed = 0;
        size_t current_largest = 0;
        for (const auto& key : host_modules) {
            current_streamed += module_bytes[key];
            current_largest = std::max(current_largest, module_bytes[key]);
        }
        if (total <= budget) {
            streamed_keys.clear();
        } else if (!eligible.empty()) {
            const auto best = select_modules(eligible, total, budget);
            OPENVINO_ASSERT(!best.modules.empty(),
                            "[GPU] ",
                            ov::intel_gpu::weights_streaming_budget.name(),
                            " of ",
                            budget,
                            " bytes is too small for the ",
                            total,
                            " bytes of constants, even streaming all ",
                            eligible.size(),
                            " modules needs a budget of at least ",
                            best.min_budget,
                            " bytes");
            const bool current_fits = !host_modules.empty() && device_bytes_with(total, current_streamed, current_largest, host_modules.size()) <= budget;
            if (!current_fits || current_streamed > best.streamed_bytes) {
                streamed_keys = best.modules;
            }
        }
        if (verbose) {
            std::cerr << "[GPU] weight streaming replan: constants=" << total << " budget=" << budget << " blob_units=" << host_modules.size()
                      << " streamed_units=" << streamed_keys.size() << std::endl;
        }
    }

    // Modules that are not streamed under the current budget go to device memory.
    bool moved = false;
    for (const auto& key : host_modules) {
        if (streamed_keys.count(key) != 0) {
            continue;
        }
        for (auto& e : by_module[key]) {
            if (is_host_view(*e.mem)) {
                e.mem = materialize(engine, p.get_stream(), *e.mem, allocation_type::usm_device);
                e.node->attach_memory(e.mem, false);
                const_cast<memory::ptr&>(e.node->get_primitive()->mem).reset();
                continue;
            }
            if (e.mem->get_allocation_type() != allocation_type::usm_host) {
                continue;
            }
            auto device = engine.allocate_memory(e.mem->get_layout(), allocation_type::usm_device, false);
            device->copy_from(p.get_stream(), *e.mem, 0, 0, e.mem->size(), false);
            e.node->attach_memory(device, false);
            const_cast<memory::ptr&>(e.node->get_primitive()->mem).reset();
            e.mem = device;
            moved = true;
        }
    }
    if (moved) {
        p.get_stream().finish();
    }

    auto streaming = std::make_shared<state>();
    std::vector<std::vector<entry>> modules;
    for (const auto& key : module_order) {
        if (streamed_keys.count(key) == 0) {
            continue;
        }
        modules.push_back(std::move(by_module[key]));
        streaming->units.push_back({key, {}, 0});
    }
    if (modules.empty()) {
        return;
    }

    OPENVINO_ASSERT(config.get_num_streams() == 1 && !config.get_record_replay(), "[GPU] Weight streaming requires one stream and no record/replay");

    // With weights_streaming_ssd_dir the units are read from a file there for every pass. Integrated GPUs (or
    // weights_streaming_ssd_direct) read into three host slots that the kernels use in place; discrete GPUs read
    // into pinned staging and copy to two device slots.
    const auto& ssd_dir = config.get_weights_streaming_ssd_dir();
    const char* file_dir = ssd_dir.empty() ? nullptr : ssd_dir.c_str();
    const bool direct = file_dir != nullptr && (engine.get_device_info().dev_type == device_type::integrated_gpu || config.get_weights_streaming_ssd_direct());

    std::vector<std::vector<size_t>> offsets(modules.size());
    size_t slot_bytes = 0;
    size_t streamed_bytes = 0;
    for (size_t u = 0; u < modules.size(); ++u) {
        auto& unit = streaming->units[u];
        for (auto& e : modules[u]) {
            unit.bytes = (unit.bytes + slot_alignment - 1) / slot_alignment * slot_alignment;
            offsets[u].push_back(unit.bytes);
            unit.bytes += e.mem->size();

            // Constants that are not in host memory yet get a host copy, so that the slot holds the only device copy.
            // The file is written from any memory, and the copies would only raise the peak.
            auto source = e.mem;
            if (file_dir == nullptr && source->get_allocation_type() != allocation_type::usm_host) {
                source = engine.allocate_memory(source->get_layout(), allocation_type::usm_host, false);
                source->copy_from(p.get_stream(), *e.mem, 0, 0, e.mem->size(), true);
            }
            unit.segments.push_back({source, offsets[u].back()});
            streaming->host_sources[e.node->id()] = source;
            streaming->unit_of_constant[e.node->id()] = u;
            streaming->offset_of_constant[e.node->id()] = offsets[u].back();
        }
        slot_bytes = std::max(slot_bytes, unit.bytes);
        streamed_bytes += unit.bytes;
    }
    p.get_stream().finish();

    size_t slot_count = modules.size() > 1 ? 2 : 1;
    if (file_dir != nullptr) {
        slot_bytes = (slot_bytes + slot_alignment - 1) / slot_alignment * slot_alignment;
        slot_count = std::min<size_t>(modules.size(), direct ? 3 : 2);
    }
    const layout slot_layout{ov::PartialShape{static_cast<int64_t>(slot_bytes)}, data_types::u8, format::bfyx};
    for (size_t i = 0; i < slot_count; ++i) {
        streaming->slots.push_back(engine.allocate_memory(slot_layout, direct ? allocation_type::usm_host : allocation_type::usm_device, false));
    }
    if (slot_count == 2 && file_dir == nullptr) {
        ExecutionConfig copy_config;
        copy_config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        streaming->copy_stream = engine.create_stream(copy_config);
    }

    // Binding to the slots drops the device copies; the state keeps the slots and the host sources alive.
    for (size_t u = 0; u < modules.size(); ++u) {
        for (size_t i = 0; i < modules[u].size(); ++i) {
            auto& e = modules[u][i];
            auto view = engine.create_subbuffer(*streaming->slots[u % slot_count], e.mem->get_layout(), offsets[u][i]);
            streaming->views.push_back(view);
            e.node->attach_memory(memory::ptr(streaming, view.get()), false);
            const_cast<memory::ptr&>(e.node->get_primitive()->mem).reset();
        }
    }
    modules.clear();
    if (file_dir != nullptr) {
        streaming->file = make_file_source(p, *streaming, file_dir, direct, slot_bytes, config.get_weights_streaming_host_budget());
    }

    size_t resident_bytes = 0;
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>() || streaming->unit_of_constant.count(node->id()) != 0) {
            continue;
        }
        const auto mem = node->as<data>().get_attached_memory_ptr();
        if (mem && mem->get_allocation_type() == allocation_type::usm_device) {
            resident_bytes += mem->size();
        }
    }
    const size_t device_bytes = resident_bytes + (direct ? 0 : slot_bytes * slot_count);
    if (verbose) {
        std::cerr << "[GPU] weight streaming packed: units=" << streaming->units.size() << " streamed_bytes=" << streamed_bytes << " slots=" << slot_count
                  << " slot_bytes=" << slot_bytes << " resident_bytes=" << resident_bytes << " device_bytes=" << device_bytes << " budget=" << budget
                  << " source="
                  << (file_dir == nullptr ? "host"
                      : direct            ? "file->host slots"
                                          : "file->staging->device slots")
                  << std::endl;
    }
    OPENVINO_ASSERT(budget == 0 || device_bytes <= budget,
                    "[GPU] Weight streaming needs ",
                    device_bytes,
                    " bytes of device memory for the constants, more than the budget of ",
                    budget);
    p.set_weight_streaming(std::move(streaming));
}

}  // namespace

memory::ptr state::export_source(const std::string& id, const layout& layout, engine& engine) {
    if (const auto it = host_sources.find(id); it != host_sources.end()) {
        return it->second;
    }
    const auto unit = unit_of_constant.find(id);
    if (!file || unit == unit_of_constant.end()) {
        return nullptr;
    }
    auto mem = engine.allocate_memory(layout, allocation_type::usm_host, false);
    const auto* src = file->exported_bytes(unit->second, offset_of_constant.at(id));
    OPENVINO_ASSERT(src != nullptr, "[GPU] Weight streaming: no exported bytes for constant ", id);
    std::memcpy(mem->buffer_ptr(), src, mem->size());
    return mem;
}

void state::prepare(const std::vector<exec_node>& exec_order) {
    last_use.resize(slots.size());
    ready.resize(slots.size());
    std::map<size_t, std::string> last_user;
    std::vector<bool> seen(units.size(), false);
    std::optional<size_t> current;
    for (const auto& node : exec_order) {
        std::optional<size_t> unit;
        for (const auto& dep : node.dependencies) {
            const auto it = unit_of_constant.find(dep);
            if (it == unit_of_constant.end()) {
                continue;
            }
            OPENVINO_ASSERT(!unit || *unit == it->second, "[GPU] Weight streaming: node ", node.id, " uses constants of two streamed modules");
            unit = it->second;
        }
        if (!unit) {
            continue;
        }
        last_user[*unit] = node.id;
        if (unit == current) {
            continue;
        }
        // Slots are reused in order, so each module has to run as one contiguous block, in the order of the units.
        OPENVINO_ASSERT(!seen[*unit] && std::count(seen.begin(), seen.end(), true) == static_cast<std::ptrdiff_t>(*unit),
                        "[GPU] Weight streaming: module ",
                        units[*unit].key,
                        " is not executed as one block in order at node ",
                        node.id);
        seen[*unit] = true;
        triggers[node.id] = *unit;
        current = unit;
    }
    OPENVINO_ASSERT(std::all_of(seen.begin(),
                                seen.end(),
                                [](bool v) {
                                    return v;
                                }),
                    "[GPU] Weight streaming: not all streamed modules are used by the execution order");
    for (const auto& [unit, id] : last_user) {
        finals[id] = unit;
    }
}

event::ptr state::upload(size_t unit_index, memory& slot, stream& target) const {
    // The queue is in-order, so the event of the last copy covers the earlier ones.
    event::ptr last;
    for (const auto& s : units[unit_index].segments) {
        last = slot.copy_from(target, *s.host, 0, s.offset, s.host->size(), false);
    }
    return last;
}

void state::submit(size_t unit_index, stream& compute) {
    const auto slot = unit_index % slots.size();
    compute.flush();
    if (file) {
        ready[slot] = compute.create_user_event(false);
        file->post({unit_index, slot, last_use[slot], ready[slot]});
        return;
    }
    if (last_use[slot]) {
        copy_stream->enqueue_barrier({last_use[slot]});
    }
    ready[slot] = upload(unit_index, *slots[slot], *copy_stream);
    OPENVINO_ASSERT(ready[slot], "[GPU] Weight streaming copy returned no event");
    copy_stream->flush();
}

void state::begin_pass(stream& compute) {
    OPENVINO_ASSERT(compute.get_queue_type() == QueueTypes::in_order, "[GPU] Weight streaming requires an in-order queue");
    if (asynchronous()) {
        for (size_t u = 0; u < std::min(slots.size(), units.size()); ++u) {
            submit(u, compute);
        }
    }
}

void state::before_exec(const std::string& node_id, stream& compute) {
    const auto it = triggers.find(node_id);
    if (it == triggers.end()) {
        return;
    }
    if (file) {
        // The host waits instead of the queue: kernels queued behind an unset user event make the driver hold memory.
        file->wait_ready(ready[it->second % slots.size()]);
    } else if (copy_stream) {
        compute.enqueue_barrier({ready[it->second % slots.size()]});
    } else {
        // The in-order compute queue puts the copy after the previous kernels.
        upload(it->second, *slots[0], compute);
    }
}

void state::after_exec(const std::string& node_id, stream& compute) {
    if (!asynchronous()) {
        return;
    }
    const auto it = finals.find(node_id);
    if (it == finals.end()) {
        return;
    }
    const auto unit_index = it->second;
    const auto slot = unit_index % slots.size();
    last_use[slot] = compute.enqueue_marker({}, true);
    OPENVINO_ASSERT(last_use[slot], "[GPU] Weight streaming: no compute marker");
    if (unit_index + slots.size() < units.size()) {
        submit(unit_index + slots.size(), compute);
    }
}

}  // namespace cldnn::weight_streaming
