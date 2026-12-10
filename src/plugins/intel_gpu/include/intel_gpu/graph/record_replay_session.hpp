// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/runtime/debug_configuration.hpp"

#include <memory>
#include <list>
#include <vector>

namespace cldnn {

class stream;
class command_recorder;
class command_list;
class primitive_inst;
struct event;

/// @brief Manages the record and replay of GPU command streams for a network execution session.
class record_replay_session {
public:
    using ptr = std::shared_ptr<record_replay_session>;
    explicit record_replay_session(stream& s);

    /// @brief Start recording commands on the associated stream.
    /// @param deps Events that must complete before recorded commands are executed.
    /// @note Events from deps are not added to the command list.
    /// @note For each begin_recording() there must be corresponding call to end_recording().
    void begin_recording(const std::vector<std::shared_ptr<event>>& deps);

    /// @brief Ends the current recording session and executes recorded commands.
    void end_recording();

    /// @brief Attempt to replay previously recorded command list.
    /// @param deps Events that must complete before commands are replayed.
    /// @param primitives A list of primitives to replay. Must be the same as the list used for the recording.
    /// @return True if replay was successful, false otherwise.
    bool replay(const std::vector<std::shared_ptr<event>>& deps,
                const std::list<std::shared_ptr<primitive_inst>>& primitives);

    /// @brief Invalidates the recorded command list.
    void invalidate() {
        _valid = false;
        GPU_DEBUG_TRACE_DETAIL << "[REC] Recorded command list was invalidated";
    }

private:
    stream& _stream;
    command_recorder& _recorder;
    std::shared_ptr<command_list> _cmd_list;
    bool _valid = false;
};

/// @brief Record and replay of the stable parts of a dynamic network execution.
/// @details In a dynamic network that runs the same shapes again (e.g. an LLM decode step) most primitives reuse their
/// previous preparation (primitive_inst::can_skip_prepare()) and enqueue exactly the same commands as before. Each
/// maximal run of such primitives in the execution order is recorded into its own command list while it executes; the
/// primitives in between run as usual. Later executions verify that every primitive of a run still skips prepare and
/// submit its command list instead of executing the primitives one by one.
class dynamic_replay_session {
public:
    using ptr = std::shared_ptr<dynamic_replay_session>;
    /// @brief A run [begin, end) of execution order positions and the commands they enqueued
    struct segment {
        size_t begin = 0;
        size_t end = 0;
        std::shared_ptr<command_list> cmd_list;
    };

    explicit dynamic_replay_session(stream& s);

    /// @brief Whether the segments of the last recording can be replayed
    bool valid() const { return _valid; }
    /// @brief Whether the last recording was rejected for consisting of many short segments
    bool fragmented() const { return _fragmented; }
    void invalidate() { _valid = false; }
    const std::vector<segment>& segments() const { return _segments; }

    /// @brief Starts a new recording of the next execution; the previous segments are dropped
    void start_recording();
    /// @brief Starts recording the commands of a run that begins at position pos
    void begin_segment(size_t pos);
    bool in_segment() const { return _in_segment; }
    /// @brief Ends the current run before position pos and submits its commands
    void end_segment(size_t pos);
    /// @brief Ends the recording; the segments become valid if every run was recorded completely
    void finish_recording(size_t exec_order_size);

    /// @brief Submits the recorded commands of a segment
    void replay(const segment& seg);

private:
    // A recording is replayed only if its segments hold this many primitives on average
    static constexpr size_t min_prims_per_segment = 16;
    // A recording with fewer segments that is rejected is not fragmented, just made before the shapes settled
    static constexpr size_t min_fragmented_segments = 32;

    stream& _stream;
    command_recorder& _recorder;
    std::vector<segment> _segments;
    // Command lists of previous recordings, reused by the next one
    std::vector<std::shared_ptr<command_list>> _cmd_lists;
    bool _valid = false;
    bool _fragmented = false;
    bool _in_segment = false;
    bool _recording_failed = false;
};

}  // namespace cldnn
