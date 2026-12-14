// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "ze_common.hpp"
#include "ze_resource.hpp"
#include "ze_engine.hpp"
#include "ze_event.hpp"
#include "ze_command_list.hpp"
#include "ze_base_event_factory.hpp"


namespace cldnn {
namespace ze {
class ze_command_recorder;

class ze_stream : public stream {
public:
    ze_stream(const ze_engine& engine, const ExecutionConfig& config);
    ze_stream(const ze_engine& engine, const ExecutionConfig& config, ze_command_list_resource cmd_list);
    ze_stream(const ze_stream& other) = delete;
    ~ze_stream() override;

    void flush() const override;
    void finish() const override;
    void wait() override;
    void set_arguments(kernel& kernel, const kernel_arguments_desc& args_desc, const kernel_arguments_data& args) override;
    event::ptr enqueue_kernel(kernel& kernel,
                              const kernel_arguments_desc& args_desc,
                              const kernel_arguments_data& args,
                              std::vector<event::ptr> const& deps,
                              bool is_output = false) override;
    event::ptr enqueue_marker(std::vector<event::ptr> const& deps, bool is_output) override;
    event::ptr group_events(std::vector<event::ptr> const& deps) override;
    void wait_for_events(const std::vector<event::ptr>& events) override;
    void enqueue_barrier(const std::vector<event::ptr>& deps = {}) override;
    event::ptr create_user_event(bool set) override;
    event::ptr create_base_event() override;
    std::unique_ptr<surfaces_lock> create_surfaces_lock(const std::vector<memory::ptr> &mem) const override;
    ze_context_resource get_context() const;
#ifdef ENABLE_ONEDNN_FOR_GPU
    dnnl::stream& get_onednn_stream() override;
#endif
    command_recorder::ptr get_recorder() const override;

    /// @brief Get the current command list.
    /// @return Recorded command list if recording is in progress, otherwise the immediate command list.
    ze_command_list_resource get_command_list() const;

    bool is_profiling_enabled() const { return m_ev_factory->is_profiling_enabled(); }
    const ze_engine& get_engine() const { return _engine; }
    ze_command_list_resource get_immediate_command_list() const { return m_imm_cmd_list; }
private:
    void sync_events(std::vector<event::ptr> const& deps);

    const ze_engine& _engine;
    ze_command_list_resource m_imm_cmd_list;
    mutable std::atomic<uint64_t> m_queue_counter{0};
    std::atomic<uint64_t> m_last_barrier{0};
    std::shared_ptr<ze_base_event_factory> m_ev_factory;
    std::shared_ptr<ze_base_event_factory> m_user_ev_factory;
#ifdef ENABLE_ONEDNN_FOR_GPU
    std::shared_ptr<dnnl::stream> _onednn_stream;
#endif
    std::shared_ptr<command_recorder> m_recorder;
};


inline ze_bool_t command_list_check_if_immediate(ze_command_list_resource cmd_list) {
    ze_bool_t is_immediate = false;
    OV_ZE_EXPECT(ze::zeCommandListIsImmediate(cmd_list.handle(), &is_immediate));
    return is_immediate;
}

}  // namespace ze
}  // namespace cldnn
