// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifdef OV_GPU_WITH_ZE_RT

#    include "tp_recording.hpp"

#    include "openvino/core/except.hpp"

namespace ov::intel_gpu::ocl {

using cldnn::ze::mp::ze_api;

namespace {

// Bound on the way to the call rendezvous: the peers may already wait there for this rank.
cldnn::ze::mp::GroupState::RecordingResources take_resources(const cldnn::ze::mp::Channel& channel) {
    try {
        return channel.group()->take_recording_resources(channel.rank());
    } catch (const std::exception& e) {
        channel.group()->abort_all("[GPU][TP] rank " + std::to_string(channel.rank()) + " could not create its collective command lists: " + e.what());
        throw;
    }
}

}  // namespace

TPRecording::~TPRecording() {
    if (!m_group) {
        return;
    }
    // A list or event the device may still touch must not be destroyed; one
    // that does not finish within the timeout is leaked instead.
    bool idle = !m_queued || m_group->wait_queue(m_rank);
    for (uint32_t p = 0; p < 2; ++p) {
        auto& s = m_splices[p];
        if (s.in_flight.load(std::memory_order_acquire) && ze_api()->zeEventHostSynchronize(s.done, m_group->timeout_ns()) != ZE_RESULT_SUCCESS) {
            idle = false;
        }
        m_group->untrack(m_rank, &s);
    }
    if (idle) {
        cldnn::ze::mp::GroupState::destroy_recording_resources(m_res);
    } else {
        m_group->keep_device_state();
    }
}

void TPRecording::bind(const cldnn::ze::mp::Channel& channel, bool allreduce) {
    if (m_group) {
        OPENVINO_ASSERT(m_group == channel.group() && m_rank == channel.rank(), "[GPU][TP] a collective recording cannot move to another channel");
        return;
    }
    m_res = take_resources(channel);
    m_splices = std::make_unique<cldnn::ze::mp::Splice[]>(2);
    m_group = channel.group();
    m_rank = channel.rank();
    for (uint32_t p = 0; p < 2; ++p) {
        m_splices[p].done = m_res.done[p];
        m_splices[p].allreduce = allreduce;
        m_group->track(&m_splices[p]);
    }
}

void TPRecording::reset(uint32_t parity, bool timed) {
    auto& st = m_group->stats();
    const bool measure = timed && m_group->options().profiling_host;
    {
        cldnn::ze::mp::ScopedTime drain(measure, st.rec_drain_ns);
        m_group->drain(m_rank, "draining the rank's own queue to re-record");
    }
    cldnn::ze::mp::ScopedTime reset(measure, st.rec_reset_ns);
    OV_ZE_EXPECT(ze_api()->zeCommandListReset(m_res.lists[parity]));
}

void TPRecording::splice_into(ze_command_list_handle_t model_queue, uint32_t parity) {
    // Up before the driver call, so a block inside it still looks outstanding to the watchdog.
    m_splices[parity].in_flight.store(1, std::memory_order_release);
    try {
        OV_ZE_EXPECT(ze_api()->zeCommandListImmediateAppendCommandListsExp(model_queue, 1, &m_res.lists[parity], m_splices[parity].done, 0, nullptr));
    } catch (...) {
        // Nothing was queued, so `done` will never be signaled for the destructor to wait on.
        m_splices[parity].in_flight.store(0, std::memory_order_release);
        throw;
    }
    m_group->handed_over(m_rank, &m_splices[parity]);
}

void TPRecording::execute(uint32_t parity, const char* what) {
    // A host timeout does not stop the device: until the queue is seen drained, teardown waits for it.
    m_queued = true;
    m_group->execute_and_wait(m_rank, m_res.lists[parity], what);
    m_queued = false;
}

}  // namespace ov::intel_gpu::ocl

#endif  // OV_GPU_WITH_ZE_RT
