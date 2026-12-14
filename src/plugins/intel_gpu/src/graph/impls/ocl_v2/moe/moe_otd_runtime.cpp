// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

#include "intel_gpu/runtime/debug_configuration.hpp"
#ifdef OV_GPU_WITH_OCL_RT
#    include "runtime/ocl/ocl_event.hpp"
#    include "runtime/ocl/ocl_memory.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif

namespace ov::intel_gpu::ocl::moe_otd {

namespace {

bool can_read_weights_directly(const cldnn::memory& slots) {
    static const bool enabled = [] {
        const auto* value = std::getenv("MOE_LES_IGPU_DIRECT_READ");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled && slots.get_allocation_type() == cldnn::allocation_type::usm_host &&
           slots.get_engine()->get_device_info().dev_type == cldnn::device_type::integrated_gpu;
}

cldnn::memory::ptr allocate_weight_staging(cldnn::engine& engine, size_t bytes) {
    const auto type = engine.supports_allocation(cldnn::allocation_type::usm_host) ? cldnn::allocation_type::usm_host
                                                                                   : engine.get_lockable_preferred_memory_allocation_type();
    return engine.allocate_memory(cldnn::layout{cldnn::data_types::u8, cldnn::format::bfyx, {1, 1, 1, static_cast<int64_t>(bytes)}}, type, false);
}

}  // namespace

#ifdef OV_GPU_WITH_OCL_RT
cl::CommandQueue create_copy_queue(cldnn::stream& compute_stream) {
    const auto& queue = dynamic_cast<cldnn::ocl::ocl_stream&>(compute_stream).get_cl_queue();
    const auto properties = queue.getInfo<CL_QUEUE_PROPERTIES>() & CL_QUEUE_PROFILING_ENABLE;
    return cl::CommandQueue(queue.getInfo<CL_QUEUE_CONTEXT>(), queue.getInfo<CL_QUEUE_DEVICE>(), properties);
}

std::vector<cl::Event> copy_dependencies(cldnn::stream& producer, const std::vector<cldnn::event::ptr>& events) {
    std::vector<cl::Event> dependencies;
    bool needs_marker = events.empty();
    const auto collect = [&](const auto& self, const cldnn::event::ptr& event) -> void {
        if (const auto* group = dynamic_cast<const cldnn::ocl::ocl_events*>(event.get())) {
            for (const auto& member : group->get_events()) {
                self(self, member);
            }
        } else if (auto* native = dynamic_cast<cldnn::ocl::ocl_base_event*>(event.get()); native && native->get()()) {
            dependencies.push_back(native->get());
        } else {
            needs_marker = true;
        }
    };
    for (const auto& event : events) {
        collect(collect, event);
    }
    if (needs_marker || dependencies.empty()) {
        const auto marker = producer.enqueue_marker({}, true);
        dependencies.push_back(static_cast<cldnn::ocl::ocl_event&>(*marker).get());
    }
    producer.flush();
    return dependencies;
}

#endif

bool les_trace_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("MOE_LES_TRACE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool les_prediction_compare_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("OV_GPU_LES_PREDICT_COMPARE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

uint64_t les_device_time(cldnn::stream& stream) {
#ifdef OV_GPU_WITH_OCL_RT
    auto* native = dynamic_cast<cldnn::ocl::ocl_stream*>(&stream);
    OPENVINO_ASSERT(native, "LES tracing requires an OpenCL stream");
    auto* queue = native->get_cl_queue().get();
    cl_device_id device = nullptr;
    OPENVINO_ASSERT(clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr) == CL_SUCCESS, "LES trace cannot query queue device");
    cl_ulong device_time = 0;
    cl_ulong host_time = 0;
    OPENVINO_ASSERT(clGetDeviceAndHostTimer(device, &device_time, &host_time) == CL_SUCCESS, "LES trace requires device/host timer support");
    return device_time;
#else
    OPENVINO_THROW("LES tracing requires the OpenCL runtime");
#endif
}

void les_trace_interval(const char* kind, uint64_t start, uint64_t end) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    GPU_DEBUG_INFO << "[LES_TRACE] {\"kind\":\"" << kind << "\",\"start_ns\":" << start << ",\"end_ns\":" << end << "}" << std::endl;
}

void OtdPerfCounters::dump() const {
    const auto* enabled = std::getenv("MOE_OTD_PERF_LOG");
    if (!enabled || std::strcmp(enabled, "1") != 0) {
        return;
    }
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
                   << ", created_onednn_kernels=" << created_onednn_kernels.load(std::memory_order_relaxed)
                   << ", les_upload_chunks=" << les_upload_chunks.load(std::memory_order_relaxed)
                   << ", les_upload_bytes=" << les_upload_bytes.load(std::memory_order_relaxed)
                   << ", les_upload_read_ms=" << les_upload_read_ns.load(std::memory_order_relaxed) / 1000000
                   << ", les_waves=" << les_waves.load(std::memory_order_relaxed) << ", les_ready_pairs=" << les_ready_pairs.load(std::memory_order_relaxed)
                   << ", les_missing_pairs=" << les_missing_pairs.load(std::memory_order_relaxed)
                   << ", les_shared_pairs=" << les_shared_pairs.load(std::memory_order_relaxed)
                   << ", les_prediction_matches=" << les_prediction_matches.load(std::memory_order_relaxed)
                   << ", les_prediction_pairs=" << les_prediction_pairs.load(std::memory_order_relaxed)
                   << ", les_proxy_weight_initializations=" << les_proxy_weight_initializations.load(std::memory_order_relaxed)
                   << ", les_proxy_fc_ns=" << les_proxy_fc_ns.load(std::memory_order_relaxed)
                   << ", les_proxy_topk_ns=" << les_proxy_topk_ns.load(std::memory_order_relaxed)
                   << ", les_proxy_submit_ns=" << les_proxy_submit_ns.load(std::memory_order_relaxed) << std::endl;
}

OtdPerfCounters* get_perf_counters() {
    static const bool enabled = [] {
        const auto* value = std::getenv("MOE_OTD_PERF_LOG");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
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

void fill_weights_memory(cldnn::stream& exec_stream,
                         ParallelWeightReader& weight_reader,
                         const std::vector<SlicedTensor>& tensors,
                         size_t index,
                         size_t slot,
                         cldnn::memory::ptr& staging) {
    auto* perf = get_perf_counters();
    // Sources and slots outlive the device copies
    const bool blocking = exec_stream.get_queue_type() != cldnn::QueueTypes::in_order;
    bool stream_finished = false;

    for (const auto& tensor : tensors) {
        if (tensor.slice_size == 0) {
            continue;
        }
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
        OPENVINO_ASSERT(slot < tensor.slots->size() / tensor.slice_size, "OTD upload outside physical slot buffer");
        const size_t dst_offset = slot * tensor.slice_size;
        std::chrono::nanoseconds read_time{};
        std::chrono::nanoseconds copy_time{};
        if (can_read_weights_directly(*tensor.slots)) {
            if (!stream_finished) {
                exec_stream.finish();
                stream_finished = true;
            }
            const auto start = std::chrono::steady_clock::now();
            weight_reader.read(static_cast<char*>(tensor.slots->buffer_ptr()) + dst_offset, tensor.slice_size, src_offset);
            read_time = std::chrono::steady_clock::now() - start;
        } else {
            const auto chunk_size = std::min(tensor.slice_size, LookaheadStagingPool::chunk_bytes);
            if (!staging || staging->size() < chunk_size) {
                staging = allocate_weight_staging(*tensor.slots->get_engine(), chunk_size);
            }
            cldnn::mem_lock<char, cldnn::mem_lock_type::write> payload(staging, exec_stream);
            for (size_t offset = 0; offset < tensor.slice_size;) {
                const auto bytes = std::min(chunk_size, tensor.slice_size - offset);
                const auto start = std::chrono::steady_clock::now();
                weight_reader.read(payload.data(), bytes, src_offset + offset);
                const auto read_done = std::chrono::steady_clock::now();
                tensor.slots->copy_from(exec_stream, payload.data(), 0, dst_offset + offset, bytes, true);
                read_time += read_done - start;
                copy_time += std::chrono::steady_clock::now() - read_done;
                offset += bytes;
            }
        }
        if (perf) {
            perf->disk_io_ns.fetch_add(static_cast<uint64_t>(read_time.count()), std::memory_order_relaxed);
            perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(copy_time.count()), std::memory_order_relaxed);
            perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

std::vector<cldnn::event::ptr> fill_weights_memory_async(cldnn::stream& transfer_stream,
                                                         ParallelWeightReader& weight_reader,
                                                         const std::vector<SlicedTensor>& tensors,
                                                         const std::vector<uint32_t>& experts,
                                                         const std::vector<size_t>& slots,
                                                         uint64_t* uploaded_bytes,
                                                         LookaheadStagingPool* staging_pool,
                                                         bool defer_completion,
                                                         const cl::CommandQueue* copy_queue) {
    OPENVINO_ASSERT(!defer_completion || staging_pool != nullptr, "Deferred LES uploads require persistent staging");
    constexpr size_t chunk_bytes = LookaheadStagingPool::chunk_bytes;
    struct ReadPlan {
        cldnn::memory::ptr memory;
        cldnn::memory::ptr source_memory;
        size_t source;
        size_t destination;
        size_t bytes;
    };
    OPENVINO_ASSERT(experts.size() == slots.size(), "Invalid LES upload plan");
    std::vector<ReadPlan> plans;
    for (size_t index = 0; index < experts.size(); ++index) {
        for (const auto& tensor : tensors) {
            const auto& memory = tensor.slots;
            const auto bytes = tensor.slice_size;
            if (bytes == 0) {
                continue;
            }
            const auto file_size = tensor.source ? tensor.source->size() : weight_reader.file_size();
            const auto base = tensor.source ? 0 : tensor.file_offset;
            OPENVINO_ASSERT(base <= file_size && experts[index] < (file_size - base) / bytes, "LES source offset overflow");
            const auto source = base + experts[index] * bytes;
            OPENVINO_ASSERT(slots[index] < memory->size() / bytes, "LES upload outside physical slot buffer");
            plans.push_back({memory, tensor.source, source, slots[index] * bytes, bytes});
        }
    }
    LookaheadStagingPool local_pool;
    auto& pool = staging_pool != nullptr ? *staging_pool : local_pool;
    auto& staging = pool.chunks;
    std::vector<cldnn::event::ptr> events;
    std::vector<cldnn::event::ptr> device_uploads;
    auto& cursor = pool.cursor;
    std::exception_ptr error;
    auto* perf = get_perf_counters();
    bool stream_finished = false;
    const auto read = [&](char* destination, size_t bytes, size_t source) {
        const auto read_start = les_trace_enabled() ? les_device_time(transfer_stream) : 0;
        const auto host_read_start = perf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        weight_reader.read(destination, bytes, source);
        if (perf) {
            perf->les_upload_read_ns.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - host_read_start).count()),
                std::memory_order_relaxed);
        }
        if (les_trace_enabled()) {
            les_trace_interval("read", read_start, les_device_time(transfer_stream));
        }
    };
    const auto flush = [&] {
#ifdef OV_GPU_WITH_OCL_RT
        if (copy_queue != nullptr) {
            copy_queue->flush();
            return;
        }
#endif
        transfer_stream.flush();
    };
    const auto copy = [&](const ReadPlan& plan, const void* host, size_t source, size_t destination, size_t bytes) -> cldnn::event::ptr {
#ifdef OV_GPU_WITH_OCL_RT
        if (copy_queue != nullptr) {
            const auto& usm = dynamic_cast<const cldnn::ocl::ocl_stream&>(transfer_stream).get_usm_helper();
            const auto* src_buffer = dynamic_cast<const cldnn::ocl::gpu_buffer*>(plan.source_memory.get());
            const auto* dst_buffer = dynamic_cast<const cldnn::ocl::gpu_buffer*>(plan.memory.get());
            cl::Event completion;
            if (src_buffer && dst_buffer) {
                copy_queue->enqueueCopyBuffer(src_buffer->get_buffer(), dst_buffer->get_buffer(), source, destination, bytes, nullptr, &completion);
            } else if (src_buffer) {
                auto* dst = static_cast<uint8_t*>(plan.memory->buffer_ptr()) + destination;
                if (plan.memory->get_allocation_type() == cldnn::allocation_type::usm_device) {
                    std::vector<uint8_t> bridge(bytes);
                    copy_queue->enqueueReadBuffer(src_buffer->get_buffer(), CL_TRUE, source, bytes, bridge.data());
                    usm.enqueue_memcpy(*copy_queue, dst, bridge.data(), bytes, true, nullptr, &completion);
                } else {
                    copy_queue->enqueueReadBuffer(src_buffer->get_buffer(), CL_FALSE, source, bytes, dst, nullptr, &completion);
                }
            } else {
                const auto* src = plan.source_memory ? static_cast<const uint8_t*>(plan.source_memory->buffer_ptr()) + source : host;
                if (dst_buffer) {
                    if (plan.source_memory && plan.source_memory->get_allocation_type() == cldnn::allocation_type::usm_device) {
                        std::vector<uint8_t> bridge(bytes);
                        usm.enqueue_memcpy(*copy_queue, bridge.data(), src, bytes, true);
                        copy_queue->enqueueWriteBuffer(dst_buffer->get_buffer(), CL_TRUE, destination, bytes, bridge.data(), nullptr, &completion);
                    } else {
                        copy_queue->enqueueWriteBuffer(dst_buffer->get_buffer(), CL_FALSE, destination, bytes, src, nullptr, &completion);
                    }
                } else {
                    auto* dst = static_cast<uint8_t*>(plan.memory->buffer_ptr()) + destination;
                    usm.enqueue_memcpy(*copy_queue, dst, src, bytes, false, nullptr, &completion);
                }
            }
            return std::make_shared<cldnn::ocl::ocl_event>(completion);
        }
#endif
        return plan.source_memory ? plan.memory->copy_from(transfer_stream, *plan.source_memory, source, destination, bytes, false)
                                  : plan.memory->copy_from(transfer_stream, host, source, destination, bytes, false);
    };
    try {
        for (const auto& plan : plans) {
            if (plan.source_memory) {
                auto& upload = device_uploads.emplace_back();
                upload = copy(plan, nullptr, plan.source, plan.destination, plan.bytes);
                events.push_back(upload);
                if (uploaded_bytes) {
                    *uploaded_bytes += plan.bytes;
                }
                flush();
                continue;
            }
            if (can_read_weights_directly(*plan.memory)) {
                if (copy_queue == nullptr && !stream_finished) {
                    transfer_stream.finish();
                    stream_finished = true;
                }
                read(static_cast<char*>(plan.memory->buffer_ptr()) + plan.destination, plan.bytes, plan.source);
                if (uploaded_bytes) {
                    *uploaded_bytes += plan.bytes;
                }
                if (perf) {
                    perf->les_upload_bytes.fetch_add(plan.bytes, std::memory_order_relaxed);
                }
                continue;
            }
            for (size_t offset = 0; offset < plan.bytes;) {
                auto& buffer = staging[cursor++ % staging.size()];
                if (buffer.upload) {
                    buffer.upload->wait();
                    buffer.upload.reset();
                }
                auto bytes = std::min(chunk_bytes, plan.bytes - offset);
                if (!buffer.memory) {
                    buffer.memory = allocate_weight_staging(*plan.memory->get_engine(), chunk_bytes);
                }
                cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> payload(buffer.memory, transfer_stream);
                read(reinterpret_cast<char*>(payload.data()), bytes, plan.source + offset);
                buffer.upload = copy(plan, payload.data(), 0, plan.destination + offset, bytes);
                OPENVINO_ASSERT(buffer.upload, "LES upload did not return a completion event");
                events.push_back(buffer.upload);
                if (uploaded_bytes) {
                    *uploaded_bytes += bytes;
                }
                flush();
                if (perf) {
                    perf->les_upload_chunks.fetch_add(1, std::memory_order_relaxed);
                    perf->les_upload_bytes.fetch_add(bytes, std::memory_order_relaxed);
                }
                offset += bytes;
            }
        }
    } catch (...) {
        error = std::current_exception();
    }
    if (defer_completion && !error) {
        return events;
    }
    for (auto& buffer : staging) {
        if (buffer.upload) {
            try {
                buffer.upload->wait();
                buffer.upload.reset();
            } catch (...) {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
    }
    for (const auto& event : device_uploads) {
        try {
            if (event) {
                event->wait();
            }
        } catch (...) {
            if (!error) {
                error = std::current_exception();
            }
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return events;
}

}  // namespace ov::intel_gpu::ocl::moe_otd
