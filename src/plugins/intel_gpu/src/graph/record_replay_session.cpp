// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/graph/record_replay_session.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/command_list.hpp"
#include "intel_gpu/runtime/command_recorder.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"

#include "primitive_inst.h"

namespace cldnn {

record_replay_session::record_replay_session(stream& s)
    : _stream(s), _recorder(*s.get_recorder()),
    _cmd_list(_recorder.create_command_list()) {}

void record_replay_session::begin_recording(const std::vector<std::shared_ptr<event>>& deps) {
    if (!deps.empty()) {
        // Ensure dependencies complete before recording
        _stream.enqueue_barrier(deps);
    }
    if (_cmd_list->get_status() != command_list_status::open) {
        _cmd_list->reset();
    }
    _recorder.start_recording(_cmd_list);
    GPU_DEBUG_TRACE_DETAIL << "[REC] Started recording command list" << std::endl;
}

void record_replay_session::end_recording() {
    auto finished = _recorder.stop_recording();
    _valid = (finished == _cmd_list);
    GPU_DEBUG_TRACE_DETAIL << "[REC] Command list recording " << (_valid ? "succeeded" : "failed") << std::endl;
}

bool record_replay_session::replay(const std::vector<std::shared_ptr<event>>& deps, const std::list<std::shared_ptr<primitive_inst>>& primitives) {
    if (!_valid) {
        return false;
    }
    if (!deps.empty()) {
        // Ensure dependencies complete before replaying
        _stream.enqueue_barrier(deps);
    }
    _cmd_list->wait();
    for (const auto& inst : primitives) {
        inst->reset_out_event();
    }
    _cmd_list->enqueue();
    GPU_DEBUG_TRACE_DETAIL << "[REC] Enqueued recorded command list" << std::endl;

    return true;
}

dynamic_replay_session::dynamic_replay_session(stream& s) : _stream(s), _recorder(*s.get_recorder()) {}

void dynamic_replay_session::start_recording() {
    OPENVINO_ASSERT(!_in_segment, "[GPU] Dynamic replay: recording started inside a segment");
    _valid = false;
    _fragmented = false;
    _recording_failed = false;
    _segments.clear();
}

void dynamic_replay_session::begin_segment(size_t pos) {
    OPENVINO_ASSERT(!_in_segment, "[GPU] Dynamic replay: nested segment");
    const size_t idx = _segments.size();
    if (idx == _cmd_lists.size()) {
        _cmd_lists.push_back(_recorder.create_command_list());
    }
    auto& cmd_list = _cmd_lists[idx];
    if (cmd_list->get_status() != command_list_status::open) {
        // Waits for its previous submission
        cmd_list->reset();
    }
    _recorder.start_recording(cmd_list);
    _segments.push_back({pos, pos, cmd_list});
    _in_segment = true;
}

void dynamic_replay_session::end_segment(size_t pos) {
    OPENVINO_ASSERT(_in_segment, "[GPU] Dynamic replay: no segment to end");
    _in_segment = false;
    auto& seg = _segments.back();
    seg.end = pos;
    // stop_recording() closes and submits the list. Anything that synchronized with the stream in between (finish())
    // already submitted it and ended the recording, so the list misses the commands enqueued afterwards.
    auto finished = _recorder.stop_recording();
    if (finished != seg.cmd_list) {
        _recording_failed = true;
    }
}

void dynamic_replay_session::finish_recording(size_t exec_order_size) {
    if (_in_segment) {
        end_segment(exec_order_size);
    }
    size_t recorded_prims = 0;
    for (const auto& seg : _segments) {
        recorded_prims += seg.end - seg.begin;
    }
    // Each submitted command list costs a driver call and a batch buffer jump on the GPU, which short segments do not
    // pay back
    _fragmented = _segments.size() >= min_fragmented_segments && recorded_prims < min_prims_per_segment * _segments.size();
    _valid = !_recording_failed && !_segments.empty() && recorded_prims >= min_prims_per_segment * _segments.size();
    GPU_DEBUG_TRACE_DETAIL << "[REC] Dynamic replay recording " << (_valid ? "succeeded" : "failed") << ", " << _segments.size() << " segments, "
                           << recorded_prims << " primitives" << std::endl;
}

void dynamic_replay_session::replay(const segment& seg) {
    // A command list is submitted again only after its previous submission completed
    seg.cmd_list->enqueue();
}

}  // namespace cldnn
