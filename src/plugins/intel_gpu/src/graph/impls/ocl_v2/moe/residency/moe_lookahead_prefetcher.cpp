// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_lookahead_prefetcher.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <iterator>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>

#include "../expert_weight_providers.hpp"
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "runtime/ocl/ocl_event.hpp"
#include "runtime/ocl/ocl_memory.hpp"
#include "runtime/ocl/ocl_stream.hpp"

namespace ov::intel_gpu::ocl::moe {
namespace {

class ReadyEvent final : public cldnn::ocl::ocl_event {
public:
    explicit ReadyEvent(const cl::Context& context) : ocl_event(cl::UserEvent(context)) {}
    ~ReadyEvent() override {
        if (!m_terminal.exchange(true)) {
            clSetUserEventStatus(get().get(), CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
        }
    }

    void signal(cl_int status) {
        if (!m_terminal.exchange(true)) {
            OPENVINO_ASSERT(clSetUserEventStatus(get().get(), status) == CL_SUCCESS, "Cannot signal lookahead completion event");
        }
    }

private:
    std::atomic<bool> m_terminal{false};
};

cl_event native_event(const cldnn::event::ptr& event) {
    auto native = std::dynamic_pointer_cast<cldnn::ocl::ocl_base_event>(event);
    OPENVINO_ASSERT(native && native->get().get(), "Lookahead requires a native OpenCL event");
    return native->get().get();
}

cl_int event_status(const cldnn::event::ptr& event) {
    if (!event) {
        return CL_COMPLETE;
    }
    cl_int status = CL_QUEUED;
    OPENVINO_ASSERT(clGetEventInfo(native_event(event), CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr) == CL_SUCCESS,
                    "Cannot query lookahead event status");
    return status;
}

void signal(const cldnn::event::ptr& event, cl_int status) {
    auto ready = std::dynamic_pointer_cast<ReadyEvent>(event);
    OPENVINO_ASSERT(ready, "Lookahead slot does not own a completion bridge");
    ready->signal(status);
}

void consume(PrefetchTask& task) {
    if (task.consumed) {
        task.consumed->store(true, std::memory_order_release);
    }
}

}  // namespace

size_t expert_worker_count() {
    const auto* value = std::getenv("MOE_EXPERT_WORKERS");
    if (!value) {
        return 4;
    }
    if (std::string_view(value) == "1") {
        return 1;
    }
    if (std::string_view(value) == "4") {
        return 4;
    }
    OPENVINO_ASSERT(std::string_view(value) == "8", "MOE_EXPERT_WORKERS must be 1, 4 or 8");
    return 8;
}

struct ExpertPrefetcher::State {
    struct Wakeup {
        std::mutex mutex;
        std::condition_variable cv;
        std::mutex notification_mutex;
        std::condition_variable notification_cv;
        uint64_t revision = 0;

        void notify() {
            {
                std::lock_guard<std::mutex> lock(notification_mutex);
                ++revision;
            }
            notification_cv.notify_all();
            cv.notify_all();
        }
    };
    struct Binding {
        std::shared_ptr<LRUCache> cache;
        cldnn::MOECompressed::Config config;
        std::vector<moe_otd::SlicedTensor> tensors;
        std::unique_ptr<moe_otd::ParallelWeightReader> reader;
        std::filesystem::path weights_path;
    };
    struct Batch {
        Batch(size_t count, cldnn::event::ptr event) : remaining(count), ready(std::move(event)) {}

        std::atomic<size_t> remaining;
        cldnn::event::ptr ready;
    };
    struct Job {
        std::shared_ptr<Binding> binding;
        LRUCache::Load load;
        std::shared_ptr<Batch> batch;
        uint64_t generation = 0;
        uint32_t layer = 0;
    };
    struct Worker {
        moe_otd::LookaheadStagingPool staging;
        std::filesystem::path weights_path;
        std::unique_ptr<moe_otd::ParallelWeightReader> reader;
        std::thread thread;
    };
    struct PendingUpload {
        Job job;
        std::vector<cldnn::event::ptr> events;
    };

    State(cldnn::engine& engine, cldnn::stream& stream)
        : context(dynamic_cast<cldnn::ocl::ocl_engine&>(engine).get_cl_context()),
          compute_stream(stream),
          copy_queue(moe_otd::create_copy_queue(stream)) {
        workers.resize(expert_worker_count());
        for (auto& worker : workers) {
            for (auto& chunk : worker.staging.chunks) {
                chunk.memory = engine.allocate_memory(
                    cldnn::layout{cldnn::data_types::u8, cldnn::format::bfyx, {1, 1, 1, static_cast<int32_t>(moe_otd::LookaheadStagingPool::chunk_bytes)}},
                    cldnn::allocation_type::usm_host,
                    false);
            }
        }
        try {
            for (auto& worker : workers) {
                worker.thread = std::thread([this, &worker] {
                    run(worker);
                });
            }
        } catch (...) {
            stop_workers();
            throw;
        }
    }

    ~State() {
        stop_workers();
        try {
            copy_queue.finish();
        } catch (const std::exception& exception) {
            GPU_DEBUG_INFO << "Lookahead DMA teardown failed: " << exception.what() << std::endl;
        }
    }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lock(wakeup->mutex);
            stop = true;
            discard_locked();
        }
        fail_abandoned();
        wakeup->notify();
        for (auto& worker : workers) {
            if (worker.thread.joinable()) {
                worker.thread.join();
            }
        }
    }

    void watch(const cldnn::event::ptr& event) {
        if (!event) {
            return;
        }
        auto callback_data = std::make_unique<std::shared_ptr<Wakeup>>(wakeup);
        auto* callback_ptr = callback_data.release();
        const auto result = clSetEventCallback(
            native_event(event),
            CL_COMPLETE,
            [](cl_event, cl_int, void* data) {
                std::unique_ptr<std::shared_ptr<Wakeup>> notification(static_cast<std::shared_ptr<Wakeup>*>(data));
                auto target = *notification;
                target->notify();
            },
            callback_ptr);
        if (result != CL_SUCCESS) {
            delete callback_ptr;
            OPENVINO_THROW("Cannot subscribe to lookahead event: ", result);
        }
    }

    static void finish(Job& job, cl_int status) {
        if (job.binding->cache) {
            if (status == CL_COMPLETE) {
                job.binding->cache->complete_load(job.load);
            } else {
                job.binding->cache->fail_load(job.load);
            }
            signal(job.load.ready_event, status);
        }
        if (job.batch && (status != CL_COMPLETE || --job.batch->remaining == 0)) {
            signal(job.batch->ready, status);
        }
    }

    void discard_locked() {
        for (auto& task : predictions) {
            consume(task);
        }
        predictions.clear();
        for (auto& job : demand) {
            abandoned.push_back(std::move(job));
        }
        demand.clear();
        for (auto& job : speculative) {
            job.binding->cache->cancel_load(job.load);
            abandoned.push_back(std::move(job));
        }
        speculative.clear();
        std::lock_guard<std::mutex> completion_lock(completion_mutex);
        completion_closed = true;
        for (const auto& weak : ready_events) {
            if (auto event = weak.lock()) {
                abandoned_events.push_back(std::move(event));
            }
        }
        ready_events.clear();
    }

    void fail_abandoned() {
        std::vector<Job> jobs;
        std::vector<cldnn::event::ptr> events;
        {
            std::lock_guard<std::mutex> lock(wakeup->mutex);
            jobs.swap(abandoned);
            events.swap(abandoned_events);
        }
        for (auto& job : jobs) {
            finish(job, CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
        }
        for (const auto& event : events) {
            signal(event, CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
        }
    }

    cldnn::event::ptr make_ready_event() {
        std::lock_guard<std::mutex> lock(completion_mutex);
        OPENVINO_ASSERT(!completion_closed, "Lookahead completion registry is closed");
        auto event = std::make_shared<ReadyEvent>(context);
        ready_events.erase(std::remove_if(ready_events.begin(),
                                          ready_events.end(),
                                          [](const auto& weak) {
                                              return weak.expired();
                                          }),
                           ready_events.end());
        ready_events.push_back(event);
        return event;
    }

    void expire_locked() {
        bool changed = false;
        for (auto task = predictions.begin(); task != predictions.end();) {
            if (task->generation != generation || task->target_layer_idx <= cursor) {
                consume(*task);
                task = predictions.erase(task);
                changed = true;
            } else {
                ++task;
            }
        }
        for (auto job = speculative.begin(); job != speculative.end();) {
            if (job->generation != generation || job->layer <= cursor) {
                if (job->binding->cache->cancel_load(job->load)) {
                    abandoned.push_back(*job);
                } else {
                    demand.push_back(*job);
                }
                job = speculative.erase(job);
                changed = true;
            } else {
                ++job;
            }
        }
        if (changed) {
            wakeup->notify();
        }
    }

    void cancel_uploads(std::vector<PendingUpload>& pending) {
        for (auto& upload : pending) {
            for (const auto& event : upload.events) {
                try {
                    event->wait();
                } catch (const std::exception&) {
                }
            }
            finish(upload.job, CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
        }
        {
            std::lock_guard<std::mutex> lock(wakeup->mutex);
            active -= pending.size();
            pending.clear();
        }
        wakeup->notify();
    }

    void run(Worker& worker) noexcept {
        while (run_epoch(worker)) {
        }
    }

    bool run_epoch(Worker& worker) noexcept {
        constexpr size_t max_pending = 2;
        std::vector<PendingUpload> pending;
        bool running_job = false;
        try {
            if (pipeline_uploads) {
                pending.reserve(max_pending);
            }
            for (;;) {
                std::optional<Job> selected;
                std::optional<size_t> completed;
                std::optional<PrefetchTask> prediction;
                std::shared_ptr<Binding> binding;
                {
                    std::unique_lock<std::mutex> lock(wakeup->mutex);
                    for (;;) {
                        uint64_t observed;
                        {
                            std::lock_guard<std::mutex> notification(wakeup->notification_mutex);
                            observed = wakeup->revision;
                        }
                        if (stop) {
                            lock.unlock();
                            cancel_uploads(pending);
                            return false;
                        }
                        if (cancelled) {
                            lock.unlock();
                            cancel_uploads(pending);
                            lock.lock();
                            wakeup->cv.wait(lock, [&] {
                                return stop || !cancelled;
                            });
                            continue;
                        }
                        expire_locked();
                        if (!abandoned.empty()) {
                            ++active;
                            break;
                        }
                        std::vector<cldnn::event::ptr> dependencies;
                        for (const auto& job : demand) {
                            dependencies.push_back(job.load.last_use_event);
                        }
                        for (const auto& job : speculative) {
                            dependencies.push_back(job.load.last_use_event);
                        }
                        for (const auto& task : predictions) {
                            dependencies.push_back(task.prediction_ready_event);
                        }
                        for (const auto& upload : pending) {
                            dependencies.insert(dependencies.end(), upload.events.begin(), upload.events.end());
                        }
                        lock.unlock();
                        std::unordered_map<const cldnn::event*, int32_t> statuses;
                        for (const auto& event : dependencies) {
                            statuses.emplace(event.get(), event_status(event));
                        }
                        lock.lock();
                        if (stop || cancelled) {
                            continue;
                        }
                        expire_locked();
                        if (!abandoned.empty()) {
                            ++active;
                            break;
                        }
                        const auto terminal = [&](const cldnn::event::ptr& event) {
                            const auto found = statuses.find(event.get());
                            return found != statuses.end() && found->second <= CL_COMPLETE;
                        };
                        const auto done = std::find_if(pending.begin(), pending.end(), [&](const PendingUpload& upload) {
                            return std::all_of(upload.events.begin(), upload.events.end(), terminal);
                        });
                        if (done != pending.end()) {
                            completed = static_cast<size_t>(done - pending.begin());
                            break;
                        }
                        auto eligible = [&](const Job& job) {
                            return pending.size() < max_pending && terminal(job.load.last_use_event);
                        };
                        auto urgent = std::find_if(demand.begin(), demand.end(), eligible);
                        if (urgent != demand.end()) {
                            selected = *urgent;
                            demand.erase(urgent);
                            ++active;
                            break;
                        }
                        auto hint = std::find_if(predictions.begin(), predictions.end(), [&](const PrefetchTask& task) {
                            return terminal(task.prediction_ready_event);
                        });
                        if (hint != predictions.end()) {
                            prediction = *hint;
                            predictions.erase(hint);
                            auto provider = prediction->target_provider.lock();
                            auto found = bindings.find(provider.get());
                            if (provider && found != bindings.end()) {
                                binding = found->second;
                            }
                            ++active;
                            break;
                        }
                        auto hint_load = std::find_if(speculative.begin(), speculative.end(), eligible);
                        if (hint_load != speculative.end() && demand.empty()) {
                            selected = *hint_load;
                            speculative.erase(hint_load);
                            ++active;
                            break;
                        }
                        std::unique_lock<std::mutex> notification(wakeup->notification_mutex);
                        if (observed != wakeup->revision) {
                            continue;
                        }
                        lock.unlock();
                        wakeup->notification_cv.wait(notification, [&] {
                            return observed != wakeup->revision;
                        });
                        notification.unlock();
                        lock.lock();
                    }
                }
                running_job = true;
                fail_abandoned();
                if (completed) {
                    auto upload = std::move(pending[*completed]);
                    pending.erase(pending.begin() + *completed);
                    const auto succeeded = std::all_of(upload.events.begin(), upload.events.end(), [](const auto& event) {
                        return event_status(event) == CL_COMPLETE;
                    });
                    finish(upload.job, succeeded ? CL_COMPLETE : CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
                    OPENVINO_ASSERT(succeeded, "Lookahead expert upload failed");
                } else if (selected) {
                    try {
                        OPENVINO_ASSERT(event_status(selected->load.last_use_event) == CL_COMPLETE, "Lookahead consumer event failed");
                        auto& source = *selected->binding;
                        if (source.cache) {
                            OPENVINO_ASSERT(source.cache->start_load(selected->load), "Lookahead slot reservation is stale");
                        } else if (!worker.reader || worker.weights_path != source.weights_path) {
                            worker.reader = std::make_unique<moe_otd::ParallelWeightReader>(source.weights_path);
                            worker.weights_path = source.weights_path;
                        }
                        auto events = moe_otd::fill_weights_memory_async(compute_stream,
                                                                         source.cache ? *source.reader : *worker.reader,
                                                                         source.tensors,
                                                                         {selected->load.expert_id},
                                                                         {selected->load.slot},
                                                                         nullptr,
                                                                         &worker.staging,
                                                                         pipeline_uploads,
                                                                         &copy_queue);
                        if (pipeline_uploads) {
                            pending.push_back({*selected, std::move(events)});
                            running_job = false;
                            for (const auto& event : pending.back().events) {
                                watch(event);
                            }
                        } else {
                            finish(*selected, CL_COMPLETE);
                        }
                    } catch (...) {
                        if (running_job) {
                            finish(*selected, CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
                        }
                        throw;
                    }
                } else if (prediction) {
                    std::vector<uint32_t> experts;
                    try {
                        OPENVINO_ASSERT(event_status(prediction->prediction_ready_event) == CL_COMPLETE, "Lookahead prediction event failed");
                        if (binding) {
                            const auto count = prediction->predicted_count;
                            OPENVINO_ASSERT(count > 0, "Empty lookahead prediction");
                            if (prediction->cpu_indices) {
                                OPENVINO_ASSERT(prediction->cpu_indices->size() == count, "Invalid prediction CPU buffer size");
                                experts = *prediction->cpu_indices;
                            } else {
                                OPENVINO_ASSERT(prediction->prediction_event_mem && prediction->prediction_event_mem->count() >= count,
                                                "Invalid lookahead prediction buffer");
                                experts.resize(count);
                                if (prediction->prediction_event_mem->get_allocation_type() == cldnn::allocation_type::usm_host) {
                                    cldnn::mem_lock<uint32_t, cldnn::mem_lock_type::read> indices(prediction->prediction_event_mem, compute_stream);
                                    std::copy_n(indices.data(), count, experts.begin());
                                } else {
                                    const auto& indices = *prediction->prediction_event_mem;
                                    const auto bytes = count * sizeof(uint32_t);
                                    cl::Event readback;
                                    if (const auto* buffer = dynamic_cast<const cldnn::ocl::gpu_buffer*>(&indices)) {
                                        copy_queue.enqueueReadBuffer(buffer->get_buffer(), CL_FALSE, 0, bytes, experts.data(), nullptr, &readback);
                                    } else {
                                        const auto& usm = dynamic_cast<const cldnn::ocl::ocl_stream&>(compute_stream).get_usm_helper();
                                        usm.enqueue_memcpy(copy_queue, experts.data(), indices.buffer_ptr(), bytes, false, nullptr, &readback);
                                    }
                                    readback.wait();
                                }
                            }
                        }
                        consume(*prediction);
                    } catch (...) {
                        consume(*prediction);
                        throw;
                    }
                    for (auto expert : experts) {
                        OPENVINO_ASSERT(expert < static_cast<uint32_t>(binding->config.num_expert), "Invalid predicted expert ID");
                        std::optional<LRUCache::Load> load;
                        {
                            std::lock_guard<std::mutex> lock(wakeup->mutex);
                            if (stop || cancelled || prediction->generation != generation || prediction->target_layer_idx <= cursor) {
                                break;
                            }
                            load = binding->cache->reserve_speculative(
                                expert,
                                binding->config.top_k,
                                [this] {
                                    return make_ready_event();
                                },
                                experts);
                            if (load) {
                                speculative.push_back({binding, *load, {}, prediction->generation, prediction->target_layer_idx});
                            }
                        }
                        if (load) {
                            watch(load->last_use_event);
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lock(wakeup->mutex);
                    if (running_job) {
                        --active;
                    }
                    running_job = false;
                }
                wakeup->notify();
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(wakeup->mutex);
                if (!error) {
                    error = std::current_exception();
                }
                cancelled = true;
                if (!running_job) {
                    ++active;
                }
                discard_locked();
            }
            fail_abandoned();
            cancel_uploads(pending);
            {
                std::lock_guard<std::mutex> lock(wakeup->mutex);
                --active;
            }
            wakeup->notify();
            return true;
        }
    }

    std::shared_ptr<Wakeup> wakeup = std::make_shared<Wakeup>();
    static constexpr bool pipeline_uploads = false;
    cl::Context context;
    cldnn::stream& compute_stream;
    const cl::CommandQueue copy_queue;
    std::unordered_map<OffloadExpertWeightProvider*, std::shared_ptr<Binding>> bindings;
    std::deque<Job> demand;
    std::deque<Job> speculative;
    std::vector<Job> abandoned;
    std::vector<std::weak_ptr<cldnn::event>> ready_events;
    std::mutex completion_mutex;
    bool completion_closed = false;
    std::vector<cldnn::event::ptr> abandoned_events;
    std::deque<PrefetchTask> predictions;
    uint64_t generation = 0;
    uint32_t cursor = 0;
    bool stop = false;
    bool cancelled = false;
    bool recovery_requested = false;
    size_t active = 0;
    std::exception_ptr error;
    std::vector<Worker> workers;
};

ExpertPrefetcher::ExpertPrefetcher(cldnn::engine& engine, [[maybe_unused]] const cldnn::ExecutionConfig& config)
    : ExpertPrefetcher(engine, engine.get_service_stream()) {}

ExpertPrefetcher::ExpertPrefetcher(cldnn::engine& engine, cldnn::stream& compute_stream) : m_state(std::make_unique<State>(engine, compute_stream)) {}

ExpertPrefetcher::~ExpertPrefetcher() = default;

const cl::CommandQueue& ExpertPrefetcher::get_copy_queue() const {
    return m_state->copy_queue;
}

void ExpertPrefetcher::bind(const std::shared_ptr<OffloadExpertWeightProvider>& provider) {
    OPENVINO_ASSERT(provider && provider->_resident, "Lookahead provider must be bound to partial buffers");
    std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
    if (m_state->bindings.count(provider.get()) == 0) {
        auto binding = std::make_shared<State::Binding>();
        binding->cache = provider->_cache;
        binding->config = provider->_config;
        binding->tensors = provider->_load_tensors;
        binding->reader = std::make_unique<moe_otd::ParallelWeightReader>(provider->_weights_path);
        m_state->bindings.emplace(provider.get(), std::move(binding));
    }
}

cldnn::event::ptr ExpertPrefetcher::make_ready_event() {
    return m_state->make_ready_event();
}

void ExpertPrefetcher::submit_prefetch(PrefetchTask task) {
    rethrow_if_failed();
    m_state->watch(task.prediction_ready_event);
    {
        std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
        OPENVINO_ASSERT(!m_state->stop && !m_state->cancelled, "Lookahead prefetcher is unavailable");
        m_state->predictions.push_back(std::move(task));
    }
    m_state->wakeup->notify();
}

cldnn::event::ptr ExpertPrefetcher::demand_async(OffloadExpertWeightProvider& provider, const std::vector<uint32_t>& missing_ids) {
    rethrow_if_failed();
    if (missing_ids.empty()) {
        return {};
    }
    auto batch = std::make_shared<State::Batch>(missing_ids.size(), make_ready_event());
    std::vector<LRUCache::Load> loads;
    for (auto expert : missing_ids) {
        auto load = provider.cache().get_pending_load(expert);
        OPENVINO_ASSERT(load, "Demand expert was not reserved atomically");
        m_state->watch(load->last_use_event);
        loads.push_back(*load);
    }
    {
        std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
        OPENVINO_ASSERT(!m_state->stop && !m_state->cancelled, "Lookahead prefetcher is unavailable");
        auto binding = m_state->bindings.at(&provider);
        for (const auto& load : loads) {
            m_state->demand.push_back({binding, load, batch});
        }
    }
    m_state->wakeup->notify();
    return batch->ready;
}

void ExpertPrefetcher::load_demand(OffloadExpertWeightProvider& provider, const std::vector<std::pair<uint32_t, size_t>>& misses) {
    if (misses.empty()) {
        return;
    }
    auto binding = std::make_shared<State::Binding>();
    binding->tensors = provider._load_tensors;
    binding->weights_path = provider._weights_path;
    auto batch = std::make_shared<State::Batch>(misses.size(), make_ready_event());
    try {
        {
            std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
            OPENVINO_ASSERT(!m_state->stop && !m_state->cancelled, "Expert upload workers are unavailable");
            for (const auto& [expert, slot] : misses) {
                m_state->demand.push_back({binding, {expert, slot, 0, {}, {}}, batch});
            }
        }
        m_state->wakeup->notify();
        batch->ready->wait();
        OPENVINO_ASSERT(event_status(batch->ready) == CL_COMPLETE, "Demand expert upload failed");
    } catch (...) {
        cancel_all();
        {
            std::unique_lock<std::mutex> lock(m_state->wakeup->mutex);
            m_state->wakeup->cv.wait(lock, [&] {
                return m_state->active == 0;
            });
            m_state->copy_queue.finish();
            for (auto& worker : m_state->workers) {
                for (auto& chunk : worker.staging.chunks) {
                    chunk.upload.reset();
                }
            }
        }
        rethrow_if_failed();
        throw;
    }
}

void ExpertPrefetcher::promote(OffloadExpertWeightProvider& provider, const std::vector<uint32_t>& topk_ids) {
    std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
    const auto binding = m_state->bindings.at(&provider);
    for (auto job = m_state->speculative.begin(); job != m_state->speculative.end();) {
        if (job->binding == binding && std::find(topk_ids.begin(), topk_ids.end(), job->load.expert_id) != topk_ids.end()) {
            m_state->demand.push_back(*job);
            job = m_state->speculative.erase(job);
        } else {
            ++job;
        }
    }
    m_state->wakeup->notify();
}

void ExpertPrefetcher::advance(uint64_t generation, uint32_t layer_idx) {
    std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
    m_state->generation = generation;
    m_state->cursor = layer_idx;
    m_state->wakeup->notify();
}

void ExpertPrefetcher::rethrow_if_failed() const {
    std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
    if (m_state->error) {
        std::rethrow_exception(m_state->error);
    }
}

void ExpertPrefetcher::cancel_all() {
    {
        std::lock_guard<std::mutex> lock(m_state->wakeup->mutex);
        m_state->recovery_requested = true;
        m_state->cancelled = true;
        m_state->discard_locked();
    }
    m_state->fail_abandoned();
    m_state->wakeup->notify();
}

bool ExpertPrefetcher::recover(cldnn::stream& compute_stream) {
    std::unique_lock<std::mutex> lock(m_state->wakeup->mutex);
    if (!m_state->recovery_requested) {
        return false;
    }
    m_state->wakeup->cv.wait(lock, [&] {
        return m_state->active == 0;
    });
    compute_stream.finish();
    for (const auto& entry : m_state->bindings) {
        entry.second->cache->reset();
    }
    {
        std::lock_guard<std::mutex> completion_lock(m_state->completion_mutex);
        m_state->completion_closed = false;
    }
    m_state->error = nullptr;
    m_state->cancelled = false;
    m_state->recovery_requested = false;
    m_state->wakeup->notify();
    return true;
}

void ExpertPrefetcher::drain() {
    std::unique_lock<std::mutex> lock(m_state->wakeup->mutex);
    m_state->wakeup->cv.wait(lock, [&] {
        return m_state->stop || m_state->cancelled ||
               (m_state->active == 0 && m_state->abandoned.empty() && m_state->demand.empty() && m_state->speculative.empty() && m_state->predictions.empty());
    });
    if (m_state->error) {
        std::rethrow_exception(m_state->error);
    }
    OPENVINO_ASSERT(!m_state->stop && !m_state->cancelled, "Lookahead prefetcher is unavailable");
}

}  // namespace ov::intel_gpu::ocl::moe