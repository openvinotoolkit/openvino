// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <array>
#include <chrono>
#include <cstdio>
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

    static const char* const kind[4] = {"gmm decode", "gmm prefill", "moe decode", "moe prefill"};
    const auto us = [](uint64_t ns, uint64_t n) {
        return n ? static_cast<double>(ns) / 1000.0 / static_cast<double>(n) : 0.0;
    };
    for (size_t i = 0; i < 4; i++) {
        const auto& s = calls[i];
        const uint64_t calls = s.calls.load(), experts = s.experts.load(), misses = s.misses.load();
        if (calls == 0) {
            continue;
        }
        const uint64_t hit_calls = s.hit_calls.load(), miss_calls = s.miss_calls.load();
        std::fprintf(stderr,
                     "[OTD_STATS] %s: calls=%llu expert_lookups=%llu misses=%llu expert_hit_rate=%.2f%% calls_without_miss=%.2f%%\n",
                     kind[i],
                     static_cast<unsigned long long>(calls),
                     static_cast<unsigned long long>(experts),
                     static_cast<unsigned long long>(misses),
                     experts ? 100.0 * static_cast<double>(experts - misses) / static_cast<double>(experts) : 0.0,
                     100.0 * static_cast<double>(hit_calls) / static_cast<double>(calls));
        std::fprintf(stderr,
                     "[OTD_STATS] %s: call without miss: n=%llu avg_call_us=%.1f avg_lease_us=%.1f | call with miss: n=%llu avg_call_us=%.1f avg_lease_us=%.1f "
                     "avg_misses=%.2f\n",
                     kind[i],
                     static_cast<unsigned long long>(hit_calls),
                     us(s.hit_call_ns.load(), hit_calls),
                     us(s.hit_lease_ns.load(), hit_calls),
                     static_cast<unsigned long long>(miss_calls),
                     us(s.miss_call_ns.load(), miss_calls),
                     us(s.miss_lease_ns.load(), miss_calls),
                     miss_calls ? static_cast<double>(misses) / static_cast<double>(miss_calls) : 0.0);
        std::fprintf(stderr,
                     "[OTD_STATS] %s: extra call time per miss=%.1f us (call with miss minus call without miss, per miss) | misses per call: 0=%llu 1=%llu 2=%llu "
                     "3-4=%llu 5-8=%llu 9+=%llu\n",
                     kind[i],
                     misses ? (us(s.miss_call_ns.load(), miss_calls) - us(s.hit_call_ns.load(), hit_calls)) * static_cast<double>(miss_calls) /
                                  static_cast<double>(misses)
                            : 0.0,
                     static_cast<unsigned long long>(s.misses_per_call[0].load()),
                     static_cast<unsigned long long>(s.misses_per_call[1].load()),
                     static_cast<unsigned long long>(s.misses_per_call[2].load()),
                     static_cast<unsigned long long>(s.misses_per_call[3].load()),
                     static_cast<unsigned long long>(s.misses_per_call[4].load()),
                     static_cast<unsigned long long>(s.misses_per_call[5].load()));
    }
    if (loads) {
        std::fprintf(stderr,
                     "[OTD_STATS] per loaded weight tensor: avg_disk_read_us=%.1f avg_device_copy_us=%.1f (loads=%llu)\n",
                     us(disk_io_ns.load(), loads),
                     us(gpu_copy_ns.load(), loads),
                     static_cast<unsigned long long>(loads));
    }
}

void OtdPerfCounters::reset() {
    for (auto* counter : {&gpu_hits, &gpu_misses, &disk_io_ns, &gpu_copy_ns, &tensor_load_count}) {
        *counter = 0;
    }
    for (auto& s : calls) {
        for (auto* counter : {&s.calls, &s.experts, &s.misses, &s.hit_calls, &s.hit_call_ns, &s.hit_lease_ns, &s.miss_calls, &s.miss_call_ns, &s.miss_lease_ns}) {
            *counter = 0;
        }
        for (auto& bucket : s.misses_per_call) {
            bucket = 0;
        }
    }
}

void OtdPerfCounters::record_call(bool moe, bool prefill, uint64_t experts, uint64_t misses, uint64_t lease_ns, uint64_t call_ns) {
    static const bool per_run = [] {
        const char* value = std::getenv("MOE_OTD_PERF_LOG");
        return value && std::string(value) == "2";
    }();
    if (per_run) {
        if (prefill && saw_decode.exchange(false)) {
            std::fprintf(stderr, "[OTD_STATS] ---- end of a run ----\n");
            dump();
            reset();
        }
        saw_decode = saw_decode || !prefill;
    }
    auto& s = calls[moe * 2 + prefill];
    s.calls++;
    s.experts += experts;
    s.misses += misses;
    if (misses == 0) {
        s.hit_calls++;
        s.hit_call_ns += call_ns;
        s.hit_lease_ns += lease_ns;
    } else {
        s.miss_calls++;
        s.miss_call_ns += call_ns;
        s.miss_lease_ns += lease_ns;
    }
    s.misses_per_call[misses < 3 ? misses : misses <= 4 ? 3 : misses <= 8 ? 4 : 5]++;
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
    // Kept between the loads: a fresh buffer is zero-filled and page-faulted for every miss
    thread_local std::vector<uint8_t> payload;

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

}  // namespace ov::intel_gpu::ocl::moe_otd
