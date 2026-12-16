// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "intel_gpu/runtime/debug_configuration.hpp"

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
                       << ", read queue " << read_queue_depth() << std::endl;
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

void fill_weights_memory(cldnn::stream& exec_stream, ParallelWeightReader& weight_reader, const std::vector<SlicedTensor>& tensors, size_t index, size_t slot) {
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
size_t staging_bytes(const std::vector<SlicedTensor>& tensors) {
    size_t bytes = 0;
    for (const auto& tensor : tensors) {
        if (!tensor.source) {
            bytes += tensor.slice_size;
        }
    }
    return bytes;
}
}  // namespace

ExpertLoader::~ExpertLoader() {
    finish_reads(_prefetched);
    // Uploads still read the staging chunks
    for (auto& chunk : _chunks) {
        if (chunk.upload) {
            try {
                chunk.upload->wait();
            } catch (...) {
            }
        }
    }
}

void ExpertLoader::finish_reads(std::vector<Pending>& pending) noexcept {
    for (auto& item : pending) {
        for (auto& read : item.reads) {
            try {
                read.wait();
            } catch (...) {
            }
        }
        _chunks[item.chunk].reserved = false;
    }
    pending.clear();
}

size_t ExpertLoader::take_chunk(const std::vector<SlicedTensor>& tensors) {
    const size_t bytes = staging_bytes(tensors);
    size_t index = _chunks.size();
    for (size_t i = 0; i < _chunks.size(); ++i) {
        const size_t candidate = (_cursor + i) % _chunks.size();
        if (!_chunks[candidate].reserved) {
            index = candidate;
            break;
        }
    }
    if (index == _chunks.size()) {
        Chunk chunk;
        auto& engine = *tensors.front().slots->get_engine();
        if (engine.supports_allocation(cldnn::allocation_type::usm_host)) {
            const cldnn::layout layout({1, 1, 1, static_cast<ov::Dimension::value_type>(bytes)}, ov::element::u8, cldnn::format::bfyx);
            chunk.memory = engine.allocate_memory(layout, cldnn::allocation_type::usm_host, false);
        } else {
            chunk.host.resize(bytes);
        }
        _chunks.push_back(std::move(chunk));
    }
    auto& chunk = _chunks[index];
    OPENVINO_ASSERT((chunk.memory ? chunk.memory->size() : chunk.host.size()) >= bytes, "OTD staging chunk is too small");
    if (chunk.upload) {
        chunk.upload->wait();
        chunk.upload.reset();
    }
    chunk.reserved = true;
    _cursor = index + 1;
    return index;
}

ExpertLoader::Pending ExpertLoader::start(const std::vector<SlicedTensor>& tensors, size_t index, bool urgent) {
    Pending pending{index, take_chunk(tensors), {}};
    try {
        auto* dst = _chunks[pending.chunk].data();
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
            pending.reads.push_back(_reader.submit(reinterpret_cast<char*>(dst), tensor.slice_size, offset, urgent));
            dst += tensor.slice_size;
        }
    } catch (...) {
        std::vector<Pending> failed{std::move(pending)};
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
        // Drops the oldest read-ahead, which an acquisition that hit the cache never consumed
        if (_prefetched.size() >= max_prefetched) {
            std::vector<Pending> stale;
            stale.push_back(std::move(_prefetched.front()));
            _prefetched.erase(_prefetched.begin());
            finish_reads(stale);
        }
        _prefetched.push_back(start(tensors, index, false));
    }
}

void ExpertLoader::load(cldnn::stream& stream, const std::vector<SlicedTensor>& tensors, const std::vector<std::pair<size_t, size_t>>& loads) {
    auto* perf = get_perf_counters();
    const bool blocking = stream.get_queue_type() != cldnn::QueueTypes::in_order;
    const bool staged = staging_bytes(tensors) > 0;
    std::vector<Pending> work;
    work.reserve(loads.size());
    try {
        for (const auto& [index, slot] : loads) {
            if (!staged) {
                continue;
            }
            const auto it = std::find_if(_prefetched.begin(), _prefetched.end(), [&](const Pending& p) {
                return p.index == index;
            });
            if (it != _prefetched.end()) {
                work.push_back(std::move(*it));
                _prefetched.erase(it);
            } else {
                work.push_back(start(tensors, index, true));
            }
        }
        for (size_t i = 0; i < loads.size(); ++i) {
            const auto [index, slot] = loads[i];
            const auto t0 = std::chrono::steady_clock::now();
            if (staged) {
                for (auto& read : work[i].reads) {
                    read.wait();
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            size_t chunk_offset = 0;
            for (const auto& tensor : tensors) {
                const size_t dst_offset = slot * tensor.slice_size;
                if (tensor.source) {
                    tensor.slots->copy_from(stream, *tensor.source, index * tensor.slice_size, dst_offset, tensor.slice_size, blocking);
                    continue;
                }
                auto& chunk = _chunks[work[i].chunk];
                chunk.upload = tensor.slots->copy_from(stream, chunk.data() + chunk_offset, 0, dst_offset, tensor.slice_size, blocking);
                chunk_offset += tensor.slice_size;
            }
            if (staged) {
                auto& chunk = _chunks[work[i].chunk];
                if (blocking) {
                    chunk.upload.reset();
                }
                chunk.reserved = false;
                work[i].reads.clear();
            }
            if (perf) {
                const auto t2 = std::chrono::steady_clock::now();
                perf->disk_io_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()),
                                           std::memory_order_relaxed);
                perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()),
                                            std::memory_order_relaxed);
                perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } catch (...) {
        // Reads still write into the staging chunks
        finish_reads(work);
        throw;
    }
}

}  // namespace ov::intel_gpu::ocl::moe_otd
