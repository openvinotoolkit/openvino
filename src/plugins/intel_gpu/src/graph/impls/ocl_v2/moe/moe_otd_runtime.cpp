// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <iterator>
#include <mutex>
#include <string_view>
#include <thread>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/parallel.hpp"
#include "runtime/ocl/ocl_engine.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

static void fill_weights_memory_batch_impl(cldnn::stream& exec_stream,
                                           ParallelWeightReader& weight_reader,
                                           const std::vector<SlicedTensor>& tensors,
                                           const std::vector<std::pair<size_t, size_t>>& misses,
                                           bool use_copy_stream);

}  // namespace ov::intel_gpu::ocl::moe_otd

namespace cldnn {

class SplitWeightLoader {
public:
    explicit SplitWeightLoader(cldnn::stream::ptr stream)
        : _stream(std::move(stream)),
          _worker([this] {
              run();
          }) {}

    ~SplitWeightLoader() {
        {
            std::lock_guard<std::mutex> guard(_mutex);
            _stop = true;
        }
        _wake.notify_one();
        _worker.join();
    }

    std::future<void> submit(ov::intel_gpu::ocl::moe_otd::ParallelWeightReader& reader,
                             const std::vector<ov::intel_gpu::ocl::moe_otd::SlicedTensor>& tensors,
                             const std::vector<std::pair<size_t, size_t>>& misses) {
        std::packaged_task<void()> task([&] {
            std::exception_ptr error;
            try {
                ov::intel_gpu::ocl::moe_otd::fill_weights_memory_batch_impl(*_stream, reader, tensors, misses, true);
            } catch (...) {
                error = std::current_exception();
            }
            try {
                _stream->finish();
            } catch (...) {
                if (!error) {
                    throw;
                }
            }
            if (error) {
                std::rethrow_exception(error);
            }
        });
        auto done = task.get_future();
        {
            std::lock_guard<std::mutex> guard(_mutex);
            OPENVINO_ASSERT(!_task.valid(), "A split MoE upload is already pending");
            _task = std::move(task);
        }
        _wake.notify_one();
        return done;
    }

private:
    void run() {
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(_mutex);
                _wake.wait(lock, [&] {
                    return _stop || _task.valid();
                });
                if (!_task.valid()) {
                    return;
                }
                task = std::move(_task);
            }
            task();
        }
    }

    cldnn::stream::ptr _stream;
    std::mutex _mutex;
    std::condition_variable _wake;
    std::packaged_task<void()> _task;
    bool _stop = false;
    std::thread _worker;
};

}  // namespace cldnn

namespace ov::intel_gpu::ocl::moe_otd {

static cldnn::stream::ptr create_split_copy_stream(cldnn::network& network) {
#if CL_TARGET_OPENCL_VERSION >= 200
    auto* engine = dynamic_cast<cldnn::ocl::ocl_engine*>(&network.get_engine());
    if (!engine || !engine->get_device_info().supports_queue_families) {
        return {};
    }
    const auto& device = engine->get_cl_device();
    const auto& context = engine->get_cl_context();
    const auto families = device.getInfo<CL_DEVICE_QUEUE_FAMILY_PROPERTIES_INTEL>();
    constexpr auto required = CL_QUEUE_CAPABILITY_TRANSFER_BUFFER_INTEL | CL_QUEUE_CAPABILITY_CREATE_SINGLE_QUEUE_EVENTS_INTEL;
    for (size_t family = 0; family < families.size(); ++family) {
        const auto capabilities = families[family].capabilities;
        if (families[family].count == 0 || (capabilities & required) != required || (capabilities & CL_QUEUE_CAPABILITY_KERNEL_INTEL) != 0) {
            continue;
        }
        const cl_queue_properties properties[] = {CL_QUEUE_FAMILY_INTEL, static_cast<cl_queue_properties>(family), CL_QUEUE_INDEX_INTEL, 0, 0};
        cl_int status = CL_SUCCESS;
        cl::CommandQueue queue(clCreateCommandQueueWithProperties(context.get(), device.get(), properties, &status));
        if (status == CL_SUCCESS) {
            auto stream = engine->create_stream(network.get_config(), queue.get());
            constexpr size_t probe_bytes = 64;
            const cldnn::layout layout{ov::Shape{1, 1, 1, probe_bytes}, cldnn::data_types::u8, cldnn::format::bfyx};
            auto host = engine->allocate_memory(layout, cldnn::allocation_type::usm_host, false);
            auto device_memory = engine->allocate_memory(layout, cldnn::allocation_type::usm_device, false);
            device_memory->copy_from(*stream, *host, 0, 0, probe_bytes, false)->wait();
            return stream;
        }
    }
#else
    (void)network;
#endif
    return {};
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

namespace {

int expert_worker_count() {
    static const int workers = [] {
        const auto* env = std::getenv("MOE_EXPERT_WORKERS");
        if (!env) {
            return 4;
        }
        const std::string_view value(env);
        int count = 0;
        const auto* const end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, count);
        OPENVINO_ASSERT(result.ec == std::errc{} && result.ptr == end && count > 0, "MOE_EXPERT_WORKERS must be a positive integer");
        return count;
    }();
    return workers;
}

bool can_read_directly(const SlicedTensor& tensor) {
    return tensor.slots->get_allocation_type() == cldnn::allocation_type::usm_host &&
           tensor.slots->get_engine()->get_device_info().dev_type == cldnn::device_type::integrated_gpu;
}

bool can_stage(const SlicedTensor& tensor) {
    const auto* engine = tensor.slots->get_engine();
    return tensor.slots->get_allocation_type() == cldnn::allocation_type::usm_device &&
           engine->get_device_info().dev_type == cldnn::device_type::discrete_gpu && engine->runtime_type() == cldnn::runtime_types::ocl &&
           engine->supports_allocation(cldnn::allocation_type::usm_host);
}

bool is_attached_host_memory(const cldnn::memory& memory) {
    return dynamic_cast<const cldnn::simple_attached_memory*>(&memory) != nullptr;
}

bool is_host_accessible(const cldnn::memory& memory) {
    return memory.get_allocation_type() == cldnn::allocation_type::usm_host || is_attached_host_memory(memory);
}

void copy_resident_slice(cldnn::stream& stream, const SlicedTensor& tensor, size_t index, size_t slot, std::mutex* queue_mutex) {
    if (tensor.slice_size == 0) {
        return;
    }
    OPENVINO_ASSERT(index < tensor.source->size() / tensor.slice_size && slot < tensor.slots->size() / tensor.slice_size,
                    "Resident MoE slice exceeds its source or slot buffer");
    const auto src_offset = index * tensor.slice_size;
    const auto dst_offset = slot * tensor.slice_size;
    const auto host_pointer = [&](const cldnn::memory::ptr& memory) {
        return static_cast<char*>(is_attached_host_memory(*memory) ? memory->lock(stream, cldnn::mem_lock_type::read_write) : memory->buffer_ptr());
    };
    if (is_host_accessible(*tensor.source) && is_host_accessible(*tensor.slots)) {
        std::memcpy(host_pointer(tensor.slots) + dst_offset, host_pointer(tensor.source) + src_offset, tensor.slice_size);
        return;
    }

    const bool blocking = stream.get_queue_type() != cldnn::QueueTypes::in_order;
    const auto enqueue = [&] {
        if (is_attached_host_memory(*tensor.source)) {
            tensor.slots->copy_from(stream, host_pointer(tensor.source), src_offset, dst_offset, tensor.slice_size, blocking);
        } else {
            tensor.slots->copy_from(stream, *tensor.source, src_offset, dst_offset, tensor.slice_size, blocking);
        }
    };
    if (queue_mutex) {
        std::lock_guard<std::mutex> guard(*queue_mutex);
        enqueue();
    } else {
        enqueue();
    }
}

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
        if (can_read_directly(tensor)) {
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

static void fill_weights_memory_batch_impl(cldnn::stream& exec_stream,
                                           ParallelWeightReader& weight_reader,
                                           const std::vector<SlicedTensor>& tensors,
                                           const std::vector<std::pair<size_t, size_t>>& misses,
                                           bool use_copy_stream) {
    std::vector<SlicedTensor> file_tensors;
    std::vector<const SlicedTensor*> resident_tensors;
    for (const auto& tensor : tensors) {
        if (tensor.source) {
            resident_tensors.push_back(&tensor);
        } else {
            file_tensors.push_back(tensor);
        }
    }

    std::mutex queue_mutex;
    const auto resident_task_count = misses.size() * resident_tensors.size();
    const auto resident_workers = static_cast<int>(std::min(resident_task_count, static_cast<size_t>(expert_worker_count())));
    const auto copy_resident_batch = [&] {
        if (resident_workers == 0) {
            return;
        }
        ov::parallel_nt(resident_workers, [&](int worker, int worker_count) {
            for (size_t task = worker; task < resident_task_count; task += worker_count) {
                const auto& [index, slot] = misses[task / resident_tensors.size()];
                copy_resident_slice(exec_stream, *resident_tensors[task % resident_tensors.size()], index, slot, &queue_mutex);
            }
        });
        if (std::any_of(resident_tensors.begin(), resident_tensors.end(), [](const SlicedTensor* tensor) {
                return !is_host_accessible(*tensor->source) || !is_host_accessible(*tensor->slots);
            })) {
            exec_stream.flush();
        }
    };

    const auto load_serially = [&] {
        if (use_copy_stream) {
            copy_resident_batch();
        }
        for (const auto& [index, slot] : misses) {
            fill_weights_memory(exec_stream, weight_reader, file_tensors, index, slot);
        }
    };
    if (!use_copy_stream) {
        copy_resident_batch();
    }
    const auto task_count = misses.size() * file_tensors.size();
    const auto workers = static_cast<int>(std::min(task_count, static_cast<size_t>(expert_worker_count())));
    cldnn::engine* staging_engine = nullptr;
    size_t staging_bytes = 0;
    const auto can_use_worker = [&](const SlicedTensor& tensor) {
        if (can_read_directly(tensor)) {
            return true;
        }
        auto* engine = tensor.slots->get_engine();
        if (!can_stage(tensor) || (staging_engine && staging_engine != engine)) {
            return false;
        }
        staging_engine = engine;
        staging_bytes = std::max(staging_bytes, tensor.slice_size);
        return true;
    };
    const bool parallel_reads = workers >= (use_copy_stream ? 1 : 2) && std::all_of(file_tensors.begin(), file_tensors.end(), can_use_worker);
    if (!parallel_reads) {
        load_serially();
        return;
    }

    std::vector<std::array<cldnn::memory::ptr, 2>> staging;
    if (staging_bytes != 0) {
        const cldnn::layout layout{ov::Shape{1, 1, 1, staging_bytes}, cldnn::data_types::u8, cldnn::format::bfyx};
        staging.resize(workers);
        const auto allocate_staging = [&] {
            return staging_engine->allocate_memory(layout, cldnn::allocation_type::usm_host, false);
        };
        try {
            for (auto& buffers : staging) {
                buffers[0] = allocate_staging();
            }
        } catch (const ov::Exception&) {
            staging.clear();
            load_serially();
            return;
        }
        const auto workers_with_next_task = std::min(task_count - workers, static_cast<size_t>(workers));
        try {
            for (size_t worker = 0; worker < workers_with_next_task; ++worker) {
                staging[worker][1] = allocate_staging();
            }
        } catch (const ov::Exception&) {
            for (auto& buffers : staging) {
                buffers[1].reset();
            }
        }
    }

    std::vector<std::vector<const SlicedTensor*>> slices_by_weight(file_tensors.size());
    if (use_copy_stream) {
        for (const auto* slice : resident_tensors) {
            const auto weight = std::find_if(file_tensors.begin(), file_tensors.end(), [&](const SlicedTensor& tensor) {
                return tensor.projection == slice->projection;
            });
            if (weight == file_tensors.end()) {
                load_serially();
                return;
            }
            slices_by_weight[std::distance(file_tensors.begin(), weight)].push_back(slice);
        }
    }

    auto* perf = get_perf_counters();
    weight_reader.prepare_workers(workers);
    std::vector<std::exception_ptr> errors(workers);
    ov::parallel_nt(workers, [&](int worker, int worker_count) {
        std::array<cldnn::event::ptr, 2> uploads{};
        size_t buffer = 0;
        const auto wait_for_upload = [&](size_t pending_buffer) {
            auto& upload = uploads[pending_buffer];
            if (upload) {
                const auto start = std::chrono::steady_clock::now();
                upload->wait();
                upload.reset();
                if (perf) {
                    perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>((std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
                }
            }
        };
        try {
            auto& reader = weight_reader.worker(worker);
            for (size_t task = worker; task < task_count; task += worker_count) {
                const auto& [index, slot] = misses[task / file_tensors.size()];
                const auto weight = task % file_tensors.size();
                const auto& tensor = file_tensors[weight];
                if (use_copy_stream) {
                    const auto& slices = slices_by_weight[weight];
                    for (const auto* slice : slices) {
                        copy_resident_slice(exec_stream, *slice, index, slot, nullptr);
                    }
                    if (!slices.empty()) {
                        exec_stream.flush();
                    }
                }
                const auto src_offset = checked_file_offset(reader, tensor, index);
                const auto dst_offset = slot * tensor.slice_size;
                const bool direct = can_read_directly(tensor);
                if (!direct) {
                    wait_for_upload(buffer);
                }
                auto* destination =
                    direct ? static_cast<char*>(tensor.slots->buffer_ptr()) + dst_offset : static_cast<char*>(staging[worker][buffer]->buffer_ptr());
                const auto start = std::chrono::steady_clock::now();
                reader.read(destination, tensor.slice_size, src_offset);
                const auto read_done = std::chrono::steady_clock::now();
                if (!direct) {
                    if (use_copy_stream) {
                        uploads[buffer] = tensor.slots->copy_from(exec_stream, *staging[worker][buffer], 0, dst_offset, tensor.slice_size, false);
                    } else {
                        std::lock_guard<std::mutex> lock(queue_mutex);
                        uploads[buffer] = tensor.slots->copy_from(exec_stream, *staging[worker][buffer], 0, dst_offset, tensor.slice_size, false);
                    }
                    if (staging[worker][1]) {
                        buffer ^= 1;
                    }
                }
                if (perf) {
                    perf->disk_io_ns.fetch_add(static_cast<uint64_t>((read_done - start).count()), std::memory_order_relaxed);
                    if (!direct) {
                        perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>((std::chrono::steady_clock::now() - read_done).count()), std::memory_order_relaxed);
                    }
                    perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
                }
            }
        } catch (...) {
            errors[worker] = std::current_exception();
        }
        for (size_t pending_buffer = 0; pending_buffer < uploads.size(); ++pending_buffer) {
            try {
                wait_for_upload(pending_buffer);
            } catch (...) {
                if (!errors[worker]) {
                    errors[worker] = std::current_exception();
                }
            }
        }
    });
    for (const auto& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

void fill_weights_memory_batch(cldnn::stream& exec_stream,
                               ParallelWeightReader& weight_reader,
                               const std::vector<SlicedTensor>& tensors,
                               const std::vector<std::pair<size_t, size_t>>& misses) {
    fill_weights_memory_batch_impl(exec_stream, weight_reader, tensors, misses, false);
}

void fill_split_weights(cldnn::network* network,
                        cldnn::stream& exec_stream,
                        ParallelWeightReader& weight_reader,
                        const std::vector<SlicedTensor>& tensors,
                        const std::vector<std::pair<size_t, size_t>>& misses) {
    if (network &&
        std::any_of(tensors.begin(),
                    tensors.end(),
                    [](const SlicedTensor& tensor) {
                        return !tensor.source;
                    }) &&
        std::all_of(tensors.begin(), tensors.end(), [](const SlicedTensor& tensor) {
            if (!tensor.source) {
                return can_stage(tensor);
            }
            const auto slot_type = tensor.slots->get_allocation_type();
            return (slot_type == cldnn::allocation_type::usm_host || slot_type == cldnn::allocation_type::usm_device) &&
                   (is_host_accessible(*tensor.source) || tensor.source->get_allocation_type() == cldnn::allocation_type::usm_device);
        })) {
        if (auto* loader = network->get_moe_split_weight_loader()) {
            loader->submit(weight_reader, tensors, misses).get();
            return;
        }
    }
    fill_weights_memory_batch(exec_stream, weight_reader, tensors, misses);
}

}  // namespace ov::intel_gpu::ocl::moe_otd

cldnn::SplitWeightLoader* cldnn::network::get_moe_split_weight_loader() {
    using namespace ov::intel_gpu::ocl::moe_otd;
    if (!_moe_split_weight_loader_initialized) {
        cldnn::stream::ptr stream;
        try {
            stream = create_split_copy_stream(*this);
        } catch (const ov::Exception& error) {
            GPU_DEBUG_INFO << "Split MoE transfer queue unavailable: " << error.what() << '\n';
        } catch (const cl::Error& error) {
            GPU_DEBUG_INFO << "Split MoE transfer queue unavailable: " << error.what() << '\n';
        }
        if (stream) {
            _moe_split_weight_loader = std::make_shared<SplitWeightLoader>(std::move(stream));
        }
        _moe_split_weight_loader_initialized = true;
    }
    return _moe_split_weight_loader.get();
}
