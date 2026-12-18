// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "lru_cache.hpp"
#include "openvino/util/log.hpp"
#include "openvino/util/memory.hpp"
#include "openvino/util/parallel_io.hpp"
#include "openvino/util/weight_file_reader.hpp"
#include "openvino/util/weight_read_queue.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

// Lightweight perf counters for OTD profiling.
// Enabled by setting MOE_OTD_PERF_LOG=1 environment variable.
// Counters are printed to stderr on process exit.
struct OtdPerfCounters {
    std::atomic<uint64_t> gpu_hits{0};
    std::atomic<uint64_t> gpu_misses{0};
    std::atomic<uint64_t> disk_io_ns{0};
    std::atomic<uint64_t> gpu_copy_ns{0};
    std::atomic<uint64_t> tensor_load_count{0};
    std::atomic<uint64_t> batched_fallbacks{0};
    std::atomic<uint64_t> grouped_fallbacks{0};
    std::atomic<uint64_t> created_onednn_kernels{0};

    void dump() const;
};

OtdPerfCounters* get_perf_counters();
// MOE_OTD_LOAD=default (unset) | optimized. Optimized loads experts through ExpertLoader and reads the file through
// ov::util::WeightFileReader, tuned by MOE_OTD_WEIGHT_IO and MOE_OTD_READ_QUEUE, which the default mode ignores.
bool optimized_load();
// MOE_OTD_WEIGHT_IO=buffered (unset) | direct
ov::util::WeightFileReader::Mode weight_io_mode();
// MOE_OTD_READ_QUEUE=<concurrent reads>, 8 when unset; 0 reads on the calling thread
size_t read_queue_depth();
// MOE_OTD_STAGING=usm (unset) | host_ptr. host_ptr stages optimized loads in page-aligned host memory registered
// with the GPU, so direct reads land in it without a copy and the upload reads it as a buffer.
bool host_ptr_staging();
// Experts whose reads the per-expert loop starts while an earlier one computes, in optimized mode
constexpr size_t read_ahead_experts = 2;

// One expert acquisition of an offloaded MoE layer, written by MOE_OTD_LOAD_TRACE=<csv path>
struct LoadTraceRow {
    const std::string& layer;
    const char* call;  // "batch" (try_acquire_simultaneous), "fallback" (batch over capacity) or "one" (acquire_one)
    size_t requested;
    size_t hits;
    size_t misses;
    size_t bytes;          // read from the weights file
    int64_t cached_bytes;  // of `bytes` in the page cache before the reads were submitted, -1: unknown
    uint64_t load_ns;      // whole acquisition
    uint64_t read_ns;      // spent waiting for file reads
};
bool load_trace_enabled();
void load_trace(const LoadTraceRow& row);
// Bytes of the file range in the page cache, -1 when that can't be queried
int64_t page_cache_bytes(const std::filesystem::path& path, size_t offset, size_t size);

class ParallelWeightReader {
public:
    explicit ParallelWeightReader(const std::filesystem::path& weights_path) : _weights_path(weights_path) {}

    ~ParallelWeightReader() {
        if (_opened && !_reader && !_queue) {
            ov::util::close_file_handle(_shared_handle);
        }
    }

    ParallelWeightReader(const ParallelWeightReader&) = delete;
    ParallelWeightReader& operator=(const ParallelWeightReader&) = delete;

    const std::filesystem::path& path() const {
        return _weights_path;
    }

    size_t file_size() {
        ensure_open();
        return _file_size;
    }

    void read(char* dst, size_t size, size_t file_offset) {
        ensure_open();
        if (_queue) {
            _queue->submit(dst, size, file_offset, ov::util::WeightReadQueue::Priority::URGENT).wait();
            return;
        }
        if (_reader) {
            _reader->read(dst, size, file_offset);
            return;
        }
        if (!ov::util::positional_read(_shared_handle, dst, size, file_offset)) {
            OPENVINO_THROW("Failed to read enough bytes from OTD weight file");
        }
    }

    /// Without a queue the read completes before returning; @p dst must outlive the returned handle.
    ov::util::WeightReadQueue::Handle submit(char* dst, size_t size, size_t file_offset, bool urgent) {
        ensure_open();
        if (_queue) {
            return _queue->submit(dst, size, file_offset, urgent ? ov::util::WeightReadQueue::Priority::URGENT : ov::util::WeightReadQueue::Priority::NORMAL);
        }
        read(dst, size, file_offset);
        return {};
    }

    /// Room submit_in_place() of @p size bytes at @p file_offset may use.
    size_t in_place_capacity(size_t size, size_t file_offset) {
        ensure_open();
        if (_queue) {
            return _queue->in_place_capacity(file_offset, size);
        }
        return _reader ? _reader->in_place_capacity(file_offset, size) : size;
    }

    /// As submit(), but direct reads may land in place in @p buffer; the bytes start at the returned prefix.
    ov::util::WeightReadQueue::InPlace submit_in_place(char* buffer, size_t size, size_t file_offset, bool urgent) {
        ensure_open();
        if (_queue) {
            return _queue->submit_in_place(buffer,
                                           size,
                                           file_offset,
                                           urgent ? ov::util::WeightReadQueue::Priority::URGENT : ov::util::WeightReadQueue::Priority::NORMAL);
        }
        if (_reader) {
            return {{}, _reader->read_in_place(buffer, size, file_offset)};
        }
        read(buffer, size, file_offset);
        return {{}, 0};
    }

private:
    void ensure_open() {
        std::call_once(_open_once, [this] {
            if (!optimized_load()) {
                std::streamoff file_size = 0;
                ov::util::get_file_handle_and_size(_weights_path, 0, _shared_handle, file_size);
                _file_size = static_cast<size_t>(file_size);
            } else {
                try {
                    open_reader(weight_io_mode());
                } catch (const std::runtime_error& error) {
                    if (weight_io_mode() != ov::util::WeightFileReader::Mode::DIRECT) {
                        throw;
                    }
                    // Same bytes through the page cache, e.g. on filesystems without direct I/O such as tmpfs
                    OPENVINO_WARN("[GPU] MoE offload reads ", _weights_path, " buffered: ", error.what());
                    open_reader(ov::util::WeightFileReader::Mode::BUFFERED);
                }
            }
            _opened = true;
        });
    }

    void open_reader(ov::util::WeightFileReader::Mode mode) {
        if (const auto depth = read_queue_depth()) {
            ov::util::WeightReadQueue::Options options;
            options.mode = mode;
            options.max_inflight = depth;
            _queue = ov::util::WeightReadQueue::shared(_weights_path, options);
            _file_size = _queue->size();
        } else {
            _reader = std::make_unique<ov::util::WeightFileReader>(_weights_path, mode);
            _file_size = _reader->size();
        }
    }

    std::filesystem::path _weights_path;
    std::once_flag _open_once;
    std::unique_ptr<ov::util::WeightFileReader> _reader;
    std::shared_ptr<ov::util::WeightReadQueue> _queue;
    ov::FileHandle _shared_handle{};
    size_t _file_size = 0;
    bool _opened = false;
};

// A constant sliced along its outer dimension (e.g. one slice per expert) whose slices are loaded on demand into a slot buffer
struct SlicedTensor {
    cldnn::memory::ptr slots;   // slice `i` of the buffer holds the slice loaded into slot `i`
    size_t slice_size = 0;      // bytes
    cldnn::memory::ptr source;  // device-resident tensor with every slice; null: the slices are read from the weights file
    size_t file_offset = 0;     // of slice 0 in the weights file, used without `source`
};

/// Loads slice `index` of each tensor into slot `slot` of its slot buffer.
/// Slices are read from the weights file as stored, or copied on the device from `source`. The file reads are complete on return;
/// the device copies are not waited for on an in-order queue, where the kernels that read the slots are enqueued after them.
void fill_weights_memory(cldnn::stream& exec_stream,
                         ParallelWeightReader& weight_reader,
                         const std::vector<SlicedTensor>& tensors,
                         size_t index,
                         size_t slot,
                         uint64_t* read_ns = nullptr);

/// Host staging chunks of one size, shared by the expert loaders of every layer on an engine.
/// A free chunk is reused once its last upload completed; a new one is allocated only while all are reserved,
/// so the pool stays as small as the reservations the loaders hold at once.
class StagingPool {
public:
    static std::shared_ptr<StagingPool> shared(cldnn::engine& engine, size_t chunk_bytes);

    StagingPool(cldnn::engine& engine, size_t chunk_bytes) : _engine(engine), _chunk_bytes(chunk_bytes) {}
    ~StagingPool();

    StagingPool(const StagingPool&) = delete;
    StagingPool& operator=(const StagingPool&) = delete;

    /// Reserves a chunk whose previous upload completed.
    size_t reserve();
    /// Releases a reserved chunk; `upload`, when set, must complete before the chunk is reused.
    void release(size_t chunk, cldnn::event::ptr upload);
    uint8_t* data(size_t chunk);
    /// The GPU memory of a host_ptr_staging() chunk.
    const cldnn::memory& memory(size_t chunk);

private:
    struct Chunk {
        Chunk() = default;
        Chunk(const Chunk&) = delete;
        Chunk& operator=(const Chunk&) = delete;
        ~Chunk() {
            // The buffer is released before the host memory it uses
            memory.reset();
            ov::util::aligned_free(pinned);
        }

        cldnn::memory::ptr memory;  // USM host, when the engine supports it, or a buffer over `pinned`
        uint8_t* pinned = nullptr;  // page-aligned host memory registered with the GPU, with host_ptr_staging()
        std::vector<uint8_t> host;
        cldnn::event::ptr upload;
        bool reserved = false;
    };

    cldnn::engine& _engine;
    size_t _chunk_bytes;
    std::mutex _mutex;
    std::vector<std::unique_ptr<Chunk>> _chunks;
    size_t _cursor = 0;
};

/// Loads expert slices into slot buffers. File slices are read into StagingPool chunks and uploaded from there.
/// On an in-order stream uploads are not waited for, since the kernels enqueued later read the slots after them.
/// On other streams every copy is waited for.
class ExpertLoader {
public:
    explicit ExpertLoader(ParallelWeightReader& reader) : _reader(reader) {}
    ~ExpertLoader();

    ExpertLoader(const ExpertLoader&) = delete;
    ExpertLoader& operator=(const ExpertLoader&) = delete;

    /// Starts reading slice `index` of the file-backed tensors, so that a later load() of it only uploads.
    void prefetch(const std::vector<SlicedTensor>& tensors, size_t index);

    /// Loads slice `index` of each tensor into slot `slot` of its slot buffer for every {index, slot} pair.
    /// The reads of up to max_inflight pairs overlap; the uploads follow in order. Returns the time spent waiting for reads.
    uint64_t load(cldnn::stream& stream, const std::vector<SlicedTensor>& tensors, const std::vector<std::pair<size_t, size_t>>& loads);

    /// Finishes and drops the read-aheads no load() consumed, releasing their staging chunks.
    void drop_prefetched() noexcept;

private:
    struct Pending {
        size_t index;
        size_t chunk;
        std::vector<ov::util::WeightReadQueue::Handle> reads;
        std::vector<size_t> offsets;  // where each file-backed slice starts in the chunk
    };

    Pending start(const std::vector<SlicedTensor>& tensors, size_t index, bool urgent);
    // Unconsumed read-aheads skip the pieces not yet read
    static void cancel_reads(const std::deque<Pending>& pending) noexcept;
    void finish_reads(std::deque<Pending>& pending) noexcept;

    static constexpr size_t max_prefetched = 4;
    static constexpr size_t max_inflight = 8;

    ParallelWeightReader& _reader;
    std::shared_ptr<StagingPool> _pool;
    std::deque<Pending> _prefetched;
};

}  // namespace ov::intel_gpu::ocl::moe_otd