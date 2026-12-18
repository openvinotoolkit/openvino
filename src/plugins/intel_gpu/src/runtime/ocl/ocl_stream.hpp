// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "ocl_base_event.hpp"
#include "ocl_common.hpp"
#include "ocl_device_clock.hpp"
#include "ocl_engine.hpp"

#include <memory>
#include <vector>

namespace cldnn {
namespace ocl {

// Event that does not have an underlying OpenCL event object.
// It is always in signaled state; mirrors ze_empty_event.
struct ocl_empty_event : public ocl_base_event {
public:
    ocl_empty_event() : ocl_base_event(0) { _set = true; }

    cl::Event& get() override { return _empty_cl_event; }
    void wait_impl() override {}
    void set_impl() override {}
    bool is_set_impl() override { return true; }
    void reset() override {}

private:
    cl::Event _empty_cl_event;
};

class ocl_stream : public stream {
public:
    const ocl_queue_type& get_cl_queue() const { return _command_queue; }

    ocl_stream(const ocl_engine& engine, const ExecutionConfig& config);
    ocl_stream(const ocl_engine &engine, const ExecutionConfig& config, void *handle);
    ocl_stream(ocl_stream&& other)
        : stream(other.m_queue_type, other.m_sync_method)
        , _engine(other._engine)
        , _command_queue(other._command_queue)
        , _queue_counter(other._queue_counter.load())
        , _last_barrier(other._last_barrier.load())
        , _last_barrier_ev(other._last_barrier_ev)
        , _device_clock(other._device_clock)
        , _empty_event(other._empty_event) {}

    ~ocl_stream() override = default;

    void flush() const override;
    void finish() const override;
    void wait() override;

    // OCL kernels get their arguments in set_arguments(), so enqueue-time arguments are not used
    bool needs_kernel_args_at_enqueue() const override { return false; }

    void set_arguments(kernel& kernel, const kernel_arguments_desc& args_desc, const kernel_arguments_data& args) override;
    event::ptr enqueue_kernel(kernel& kernel,
                              const kernel_arguments_desc& args_desc,
                              const kernel_arguments_data& args,
                              std::vector<event::ptr> const& deps,
                              bool is_output = false) override;
    event::ptr enqueue_marker(std::vector<event::ptr> const& deps, bool is_output) override;
    event::ptr group_events(std::vector<event::ptr> const& deps) override;
    void wait_for_events(const std::vector<event::ptr>& events) override;
    void enqueue_barrier(const std::vector<event::ptr>& deps) override;
    event::ptr create_user_event(bool set) override;
    event::ptr create_base_event() override;
    std::unique_ptr<surfaces_lock> create_surfaces_lock(const std::vector<memory::ptr> &mem) const override;

    const cl::UsmHelper& get_usm_helper() const { return _engine.get_usm_helper(); }

    static QueueTypes detect_queue_type(void* queue_handle);

#ifdef ENABLE_ONEDNN_FOR_GPU
    dnnl::stream& get_onednn_stream() override;
#endif

private:
    void sync_events(std::vector<event::ptr> const& deps, bool is_output = false);

    const ocl_engine& _engine;
    ocl_queue_type _command_queue;
    std::atomic<uint64_t> _queue_counter{0};
    std::atomic<uint64_t> _last_barrier{0};
    cl::Event _last_barrier_ev;
    // Non-null only when profiling is enabled; shared with user events, which may
    // outlive the stream.
    std::shared_ptr<device_clock_sync> _device_clock;
    // Pre-allocated always-set event returned by the SyncMethods::none enqueue fast path
    event::ptr _empty_event;

#ifdef ENABLE_ONEDNN_FOR_GPU
    std::shared_ptr<dnnl::stream> _onednn_stream = nullptr;
#endif
};

}  // namespace ocl
}  // namespace cldnn
