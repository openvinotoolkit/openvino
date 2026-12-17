// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <array>
#include <chrono>
#include <cstdlib>

#include "intel_gpu/runtime/debug_configuration.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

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

namespace {

size_t checked_file_offset(ParallelWeightReader& reader, const SlicedTensor& tensor, size_t index) {
    const auto file_size = reader.file_size();
    OPENVINO_ASSERT(tensor.file_offset <= file_size && tensor.slice_size != 0 && index < (file_size - tensor.file_offset) / tensor.slice_size,
                    "Read range out of OTD weight file for expert ",
                    index);
    return tensor.file_offset + index * tensor.slice_size;
}

}  // namespace

void fill_weights_memory(cldnn::stream& exec_stream, ParallelWeightReader& weight_reader, const std::vector<SlicedTensor>& tensors, size_t index, size_t slot) {
    auto* perf = get_perf_counters();
    // Sources and slots outlive the device copies
    const bool blocking = exec_stream.get_queue_type() != cldnn::QueueTypes::in_order;
    cldnn::memory::ptr staging;

    for (const auto& tensor : tensors) {
        if (tensor.source) {
            tensor.slots->copy_from(exec_stream, *tensor.source, index * tensor.slice_size, slot * tensor.slice_size, tensor.slice_size, blocking);
            continue;
        }
        const auto src_offset = checked_file_offset(weight_reader, tensor, index);
        const auto dst_offset = slot * tensor.slice_size;
        auto& engine = *tensor.slots->get_engine();
        std::chrono::nanoseconds read_time{};
        std::chrono::nanoseconds copy_time{};
        if (tensor.slots->get_allocation_type() == cldnn::allocation_type::usm_host &&
            engine.get_device_info().dev_type == cldnn::device_type::integrated_gpu) {
            const auto start = std::chrono::steady_clock::now();
            weight_reader.read(static_cast<char*>(tensor.slots->buffer_ptr()) + dst_offset, tensor.slice_size, src_offset);
            read_time = std::chrono::steady_clock::now() - start;
        } else {
            if (!staging || staging->get_engine() != &engine || staging->size() < tensor.slice_size) {
                const auto type = engine.supports_allocation(cldnn::allocation_type::usm_host) ? cldnn::allocation_type::usm_host
                                                                                               : engine.get_lockable_preferred_memory_allocation_type();
                const cldnn::layout layout{ov::Shape{1, 1, 1, tensor.slice_size}, cldnn::data_types::u8, cldnn::format::bfyx};
                staging = engine.allocate_memory(layout, type, false);
            }
            cldnn::mem_lock<char, cldnn::mem_lock_type::write> payload(staging, exec_stream);
            const auto start = std::chrono::steady_clock::now();
            weight_reader.read(payload.data(), tensor.slice_size, src_offset);
            const auto read_done = std::chrono::steady_clock::now();
            tensor.slots->copy_from(exec_stream, payload.data(), 0, dst_offset, tensor.slice_size, true);
            read_time = read_done - start;
            copy_time = std::chrono::steady_clock::now() - read_done;
        }
        if (perf) {
            perf->disk_io_ns.fetch_add(static_cast<uint64_t>(read_time.count()), std::memory_order_relaxed);
            perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(copy_time.count()), std::memory_order_relaxed);
            perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

}  // namespace ov::intel_gpu::ocl::moe_otd
