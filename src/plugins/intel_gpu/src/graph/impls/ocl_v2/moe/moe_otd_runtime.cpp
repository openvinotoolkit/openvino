// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>

#include "intel_gpu/runtime/debug_configuration.hpp"

#ifdef __linux__
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace ov::intel_gpu::ocl::moe_otd {

namespace {
size_t env_size(const char* name, size_t fallback) {
    const auto* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const auto parsed = std::strtoull(value, &end, 10);
    OPENVINO_ASSERT(end && *end == '\0', "Invalid ", name, " value '", value, "'; expected a non-negative integer");
    return static_cast<size_t>(parsed);
}
}  // namespace

bool optimized_load() {
    static const bool optimized = [] {
        const auto* value = std::getenv("MOE_OTD_LOAD");
        if (value == nullptr || *value == '\0' || std::strcmp(value, "default") == 0) {
            return false;
        }
        OPENVINO_ASSERT(std::strcmp(value, "optimized") == 0, "Unsupported MOE_OTD_LOAD value '", value, "'; expected default or optimized");
        GPU_DEBUG_INFO << "OTD load: optimized, weight I/O " << (weight_io_mode() == ov::util::WeightFileReader::Mode::DIRECT ? "direct" : "buffered")
                       << ", read queue " << read_queue_depth() << ", staging " << (host_ptr_staging() ? "host_ptr" : "usm") << std::endl;
        return true;
    }();
    return optimized;
}

ov::util::WeightFileReader::Mode weight_io_mode() {
    static const auto mode = [] {
        const auto* value = std::getenv("MOE_OTD_WEIGHT_IO");
        if (value == nullptr || *value == '\0' || std::strcmp(value, "buffered") == 0) {
            return ov::util::WeightFileReader::Mode::BUFFERED;
        }
        OPENVINO_ASSERT(std::strcmp(value, "direct") == 0, "Unsupported MOE_OTD_WEIGHT_IO value '", value, "'; expected buffered or direct");
        return ov::util::WeightFileReader::Mode::DIRECT;
    }();
    return mode;
}

size_t read_queue_depth() {
    static const size_t depth = env_size("MOE_OTD_READ_QUEUE", 8);
    return depth;
}

bool host_ptr_staging() {
    static const bool host_ptr = [] {
        const auto* value = std::getenv("MOE_OTD_STAGING");
        if (value == nullptr || *value == '\0' || std::strcmp(value, "usm") == 0) {
            return false;
        }
        OPENVINO_ASSERT(std::strcmp(value, "host_ptr") == 0, "Unsupported MOE_OTD_STAGING value '", value, "'; expected usm or host_ptr");
        return true;
    }();
    return host_ptr;
}

void OtdPerfCounters::dump() const {
    const auto hits = gpu_hits.load(std::memory_order_relaxed);
    const auto misses = gpu_misses.load(std::memory_order_relaxed);
    const auto total = hits + misses;
    const auto loads = tensor_load_count.load(std::memory_order_relaxed);
    GPU_DEBUG_INFO << "[OTD_PERF] gpu_hits=" << hits << ", gpu_misses=" << misses << ", gpu_hit_rate=" << (total > 0 ? 100.0 * hits / total : 0.0) << "%"
                   << ", tensor_loads=" << loads << ", avg_disk_io_us=" << (loads > 0 ? disk_io_ns.load(std::memory_order_relaxed) / 1000 / loads : 0)
                   << ", avg_gpu_copy_us=" << (loads > 0 ? gpu_copy_ns.load(std::memory_order_relaxed) / 1000 / loads : 0)
                   << ", total_disk_io_ms=" << disk_io_ns.load(std::memory_order_relaxed) / 1000000
                   << ", total_gpu_copy_ms=" << gpu_copy_ns.load(std::memory_order_relaxed) / 1000000
                   << ", batched_fallbacks=" << batched_fallbacks.load(std::memory_order_relaxed)
                   << ", grouped_fallbacks=" << grouped_fallbacks.load(std::memory_order_relaxed)
                   << ", created_onednn_kernels=" << created_onednn_kernels.load(std::memory_order_relaxed) << std::endl;
}

OtdPerfCounters* get_perf_counters() {
    static bool enabled = std::getenv("MOE_OTD_PERF_LOG") != nullptr;
    if (!enabled) {
        return nullptr;
    }

    static OtdPerfCounters counters;
    static bool registered = [] {
        std::atexit([] {
            counters.dump();
        });
        return true;
    }();
    (void)registered;
    return &counters;
}

bool load_trace_enabled() {
    static const bool enabled = [] {
        const auto* path = std::getenv("MOE_OTD_LOAD_TRACE");
        return path != nullptr && *path != '\0';
    }();
    return enabled;
}

void load_trace(const LoadTraceRow& row) {
    static std::mutex mutex;
    static std::ofstream output;
    static const auto start = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex);
    if (!output.is_open()) {
        output.open(std::getenv("MOE_OTD_LOAD_TRACE"), std::ios::trunc);
        OPENVINO_ASSERT(output.is_open(), "Cannot open MOE_OTD_LOAD_TRACE file ", std::getenv("MOE_OTD_LOAD_TRACE"));
        output << "time_us,layer,call,requested,hits,misses,bytes,cached_bytes,load_us,read_us\n";
    }
    const auto now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    output << now << ',' << row.layer << ',' << row.call << ',' << row.requested << ',' << row.hits << ',' << row.misses << ',' << row.bytes << ','
           << row.cached_bytes << ',' << row.load_ns / 1000 << ',' << row.read_ns / 1000 << '\n';
}

int64_t page_cache_bytes(const std::filesystem::path& path, size_t offset, size_t size) {
#ifdef __linux__
    struct Mapping {
        void* addr = MAP_FAILED;
        size_t size = 0;
    };
    static std::mutex mutex;
    static std::map<std::filesystem::path, Mapping> mappings;
    std::lock_guard<std::mutex> lock(mutex);
    auto [it, inserted] = mappings.try_emplace(path);
    auto& mapping = it->second;
    if (inserted) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st {};
        // mincore reports page cache residency only of files the process owns or may write
        if (fd >= 0 && ::fstat(fd, &st) == 0 && st.st_size > 0 && (st.st_uid == ::geteuid() || ::access(path.c_str(), W_OK) == 0)) {
            mapping.size = static_cast<size_t>(st.st_size);
            mapping.addr = ::mmap(nullptr, mapping.size, PROT_READ, MAP_SHARED, fd, 0);
        }
        if (fd >= 0) {
            ::close(fd);
        }
    }
    if (mapping.addr == MAP_FAILED || size == 0 || offset >= mapping.size) {
        return -1;
    }
    const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const size_t begin = offset / page * page;
    const size_t end = std::min(offset + size, mapping.size);
    std::vector<unsigned char> resident((end - begin + page - 1) / page);
    if (::mincore(static_cast<char*>(mapping.addr) + begin, end - begin, resident.data()) != 0) {
        return -1;
    }
    int64_t bytes = 0;
    for (size_t i = 0; i < resident.size(); i++) {
        if (resident[i] & 1) {
            const size_t page_begin = begin + i * page;
            bytes += static_cast<int64_t>(std::min(page_begin + page, end) - std::max(page_begin, offset));
        }
    }
    return bytes;
#else
    (void)path;
    (void)offset;
    (void)size;
    return -1;
#endif
}

void fill_weights_memory(cldnn::stream& exec_stream,
                         ParallelWeightReader& weight_reader,
                         const std::vector<SlicedTensor>& tensors,
                         size_t index,
                         size_t slot,
                         uint64_t* read_ns) {
    auto* perf = get_perf_counters();
    // Sources and slots outlive the device copies
    const bool blocking = exec_stream.get_queue_type() != cldnn::QueueTypes::in_order;
    std::vector<uint8_t> payload;

    for (const auto& tensor : tensors) {
        if (tensor.source) {
            tensor.slots->copy_from(exec_stream, *tensor.source, index * tensor.slice_size, slot * tensor.slice_size, tensor.slice_size, blocking);
            continue;
        }
        const size_t weight_file_size = weight_reader.file_size();
        const size_t src_offset = tensor.file_offset + (index * tensor.slice_size);
        OPENVINO_ASSERT(src_offset <= weight_file_size && tensor.slice_size <= weight_file_size - src_offset,
                        "Read range out of file: src_offset=",
                        src_offset,
                        ", slice_size=",
                        tensor.slice_size,
                        ", file_size=",
                        weight_file_size,
                        ", index=",
                        index);
        payload.resize(tensor.slice_size);
        const auto t0 = std::chrono::steady_clock::now();
        weight_reader.read(reinterpret_cast<char*>(payload.data()), tensor.slice_size, src_offset);
        const auto t1 = std::chrono::steady_clock::now();
        if (read_ns) {
            *read_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }
        tensor.slots->copy_from(exec_stream, payload.data(), 0, slot * tensor.slice_size, tensor.slice_size, true);
        if (perf) {
            const auto t2 = std::chrono::steady_clock::now();
            perf->disk_io_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()), std::memory_order_relaxed);
            perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()),
                                        std::memory_order_relaxed);
            perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

namespace {
// Room for a slice in a staging chunk; with host_ptr_staging() it fits the whole blocks an in-place read covers
// and keeps the next slice aligned
size_t staging_slot(size_t slice_size) {
    if (!host_ptr_staging()) {
        return slice_size;
    }
    constexpr size_t alignment = ov::util::WeightFileReader::direct_alignment;
    return (slice_size + alignment - 1) / alignment * alignment + alignment;
}

size_t staging_bytes(const std::vector<SlicedTensor>& tensors) {
    size_t bytes = 0;
    for (const auto& tensor : tensors) {
        if (!tensor.source) {
            bytes += staging_slot(tensor.slice_size);
        }
    }
    return bytes;
}
}  // namespace

ExpertLoader::~ExpertLoader() {
    finish_reads(_prefetched);
}

void ExpertLoader::finish_reads(std::deque<Pending>& pending) noexcept {
    for (auto& item : pending) {
        for (auto& read : item.reads) {
            try {
                read.wait();
            } catch (...) {
            }
        }
        _pool->release(item.chunk, nullptr);
    }
    pending.clear();
}

void ExpertLoader::drop_prefetched() noexcept {
    cancel_reads(_prefetched);
    finish_reads(_prefetched);
}

void ExpertLoader::cancel_reads(const std::deque<Pending>& pending) noexcept {
    for (const auto& item : pending) {
        for (const auto& read : item.reads) {
            read.cancel();
        }
    }
}

ExpertLoader::Pending ExpertLoader::start(const std::vector<SlicedTensor>& tensors, size_t index, bool urgent) {
    if (!_pool) {
        _pool = StagingPool::shared(*tensors.front().slots->get_engine(), staging_bytes(tensors));
    }
    Pending pending{index, _pool->reserve(), {}, {}};
    try {
        auto* const chunk = _pool->data(pending.chunk);
        size_t place = 0;
        for (const auto& tensor : tensors) {
            if (tensor.source) {
                continue;
            }
            const size_t file_size = _reader.file_size();
            const size_t offset = tensor.file_offset + index * tensor.slice_size;
            OPENVINO_ASSERT(offset <= file_size && tensor.slice_size <= file_size - offset,
                            "Read range out of file: src_offset=",
                            offset,
                            ", slice_size=",
                            tensor.slice_size,
                            ", file_size=",
                            file_size,
                            ", index=",
                            index);
            auto* dst = reinterpret_cast<char*>(chunk + place);
            if (host_ptr_staging()) {
                OPENVINO_ASSERT(_reader.in_place_capacity(tensor.slice_size, offset) <= staging_slot(tensor.slice_size),
                                "In-place read exceeds its staging slot");
                auto read = _reader.submit_in_place(dst, tensor.slice_size, offset, urgent);
                pending.reads.push_back(std::move(read.handle));
                pending.offsets.push_back(place + read.prefix);
            } else {
                pending.reads.push_back(_reader.submit(dst, tensor.slice_size, offset, urgent));
                pending.offsets.push_back(place);
            }
            place += staging_slot(tensor.slice_size);
        }
    } catch (...) {
        std::deque<Pending> failed;
        failed.push_back(std::move(pending));
        finish_reads(failed);
        throw;
    }
    return pending;
}

void ExpertLoader::prefetch(const std::vector<SlicedTensor>& tensors, size_t index) {
    const bool known = std::any_of(_prefetched.begin(), _prefetched.end(), [&](const Pending& p) {
        return p.index == index;
    });
    if (!known && staging_bytes(tensors) > 0) {
        if (_prefetched.size() >= max_prefetched) {
            std::deque<Pending> oldest;
            oldest.push_back(std::move(_prefetched.front()));
            _prefetched.pop_front();
            cancel_reads(oldest);
            finish_reads(oldest);
        }
        _prefetched.push_back(start(tensors, index, false));
    }
}

uint64_t ExpertLoader::load(cldnn::stream& stream, const std::vector<SlicedTensor>& tensors, const std::vector<std::pair<size_t, size_t>>& loads) {
    auto* perf = get_perf_counters();
    uint64_t read_wait_ns = 0;
    const bool blocking = stream.get_queue_type() != cldnn::QueueTypes::in_order;
    const bool staged = staging_bytes(tensors) > 0;
    std::deque<Pending> inflight;
    size_t uploaded = 0;
    // Uploads the oldest load in flight once its reads completed
    const auto upload_next = [&] {
        const auto [index, slot] = loads[uploaded];
        const auto t0 = std::chrono::steady_clock::now();
        if (staged) {
            for (auto& read : inflight.front().reads) {
                read.wait();
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        read_wait_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        size_t staged_slice = 0;
        cldnn::event::ptr upload;
        for (const auto& tensor : tensors) {
            const size_t dst_offset = slot * tensor.slice_size;
            if (tensor.source) {
                tensor.slots->copy_from(stream, *tensor.source, index * tensor.slice_size, dst_offset, tensor.slice_size, blocking);
                continue;
            }
            const auto& pending = inflight.front();
            const size_t src_offset = pending.offsets[staged_slice++];
            if (host_ptr_staging()) {
                // Buffer to USM copies read the registered pages directly; a raw pointer to them would be staged again
                upload = tensor.slots->copy_from(stream, _pool->memory(pending.chunk), src_offset, dst_offset, tensor.slice_size, blocking);
            } else {
                upload = tensor.slots->copy_from(stream, _pool->data(pending.chunk) + src_offset, 0, dst_offset, tensor.slice_size, blocking);
            }
        }
        if (staged) {
            _pool->release(inflight.front().chunk, blocking ? nullptr : upload);
            inflight.pop_front();
        }
        ++uploaded;
        if (perf) {
            const auto t2 = std::chrono::steady_clock::now();
            perf->disk_io_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()), std::memory_order_relaxed);
            perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()),
                                        std::memory_order_relaxed);
            perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
        }
    };
    try {
        for (const auto& [index, slot] : loads) {
            if (!staged) {
                continue;
            }
            if (inflight.size() >= max_inflight) {
                upload_next();
            }
            const auto it = std::find_if(_prefetched.begin(), _prefetched.end(), [&](const Pending& p) {
                return p.index == index;
            });
            if (it != _prefetched.end()) {
                inflight.push_back(std::move(*it));
                _prefetched.erase(it);
            } else {
                inflight.push_back(start(tensors, index, true));
            }
        }
        while (uploaded < loads.size()) {
            upload_next();
        }
    } catch (...) {
        // Reads still write into the staging chunks
        finish_reads(inflight);
        throw;
    }
    return read_wait_ns;
}

std::shared_ptr<StagingPool> StagingPool::shared(cldnn::engine& engine, size_t chunk_bytes) {
    static std::mutex registry_mutex;
    static std::map<std::pair<const cldnn::engine*, size_t>, std::weak_ptr<StagingPool>> registry;
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto& entry = registry[{&engine, chunk_bytes}];
    auto pool = entry.lock();
    if (!pool) {
        pool = std::make_shared<StagingPool>(engine, chunk_bytes);
        entry = pool;
    }
    return pool;
}

StagingPool::~StagingPool() {
    // Uploads still read the chunks
    for (auto& chunk : _chunks) {
        if (chunk->upload) {
            try {
                chunk->upload->wait();
            } catch (...) {
            }
        }
    }
}

size_t StagingPool::reserve() {
    size_t index = 0;
    cldnn::event::ptr upload;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        index = _chunks.size();
        for (size_t i = 0; i < _chunks.size(); ++i) {
            const size_t candidate = (_cursor + i) % _chunks.size();
            if (!_chunks[candidate]->reserved) {
                index = candidate;
                break;
            }
        }
        // Waiting for a reserved chunk could block on a reservation of a layer this thread runs later
        if (index == _chunks.size()) {
            auto chunk = std::make_unique<Chunk>();
            if (host_ptr_staging()) {
                constexpr size_t alignment = ov::util::WeightFileReader::direct_alignment;
                const size_t bytes = (_chunk_bytes + alignment - 1) / alignment * alignment;
                chunk->pinned = static_cast<uint8_t*>(ov::util::aligned_alloc(bytes, alignment));
                OPENVINO_ASSERT(chunk->pinned, "Failed to allocate ", bytes, " bytes of staging memory");
                const cldnn::layout layout({1, 1, 1, static_cast<ov::Dimension::value_type>(bytes)}, ov::element::u8, cldnn::format::bfyx);
                chunk->memory = _engine.create_hostbuffer(chunk->pinned, bytes, cldnn::allocation_type::cl_mem, layout);
            } else if (_engine.supports_allocation(cldnn::allocation_type::usm_host)) {
                const cldnn::layout layout({1, 1, 1, static_cast<ov::Dimension::value_type>(_chunk_bytes)}, ov::element::u8, cldnn::format::bfyx);
                chunk->memory = _engine.allocate_memory(layout, cldnn::allocation_type::usm_host, false);
            } else {
                chunk->host.resize(_chunk_bytes);
            }
            _chunks.push_back(std::move(chunk));
        }
        _chunks[index]->reserved = true;
        upload = std::move(_chunks[index]->upload);
        _cursor = index + 1;
    }
    if (upload) {
        upload->wait();
    }
    return index;
}

void StagingPool::release(size_t chunk, cldnn::event::ptr upload) {
    std::lock_guard<std::mutex> lock(_mutex);
    _chunks[chunk]->upload = std::move(upload);
    _chunks[chunk]->reserved = false;
}

uint8_t* StagingPool::data(size_t chunk) {
    std::lock_guard<std::mutex> lock(_mutex);
    auto& entry = *_chunks[chunk];
    if (entry.pinned) {
        return entry.pinned;
    }
    return entry.memory ? static_cast<uint8_t*>(entry.memory->buffer_ptr()) : entry.host.data();
}

const cldnn::memory& StagingPool::memory(size_t chunk) {
    std::lock_guard<std::mutex> lock(_mutex);
    return *_chunks[chunk]->memory;
}

}  // namespace ov::intel_gpu::ocl::moe_otd
