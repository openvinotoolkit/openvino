// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "ze/mp/rank_communicator.hpp"

namespace ov::intel_gpu::ocl {

/// The command lists of one collective on one rank, one per call parity, and
/// their hand-over to the device. Belongs to one primitive instance: a copy
/// starts empty and binds on its own first use.
class TPRecording {
public:
    TPRecording() = default;
    TPRecording(const TPRecording& /*unused*/) : TPRecording() {}
    TPRecording& operator=(const TPRecording&) = delete;
    ~TPRecording();

    /// Takes over lists and completion events the group made for this rank on
    /// first use, and registers the events with it.
    void bind(const cldnn::ze::mp::Channel& channel, bool allreduce);

    cldnn::ze::mp::GroupState& group() const {
        return *m_group;
    }
    uint32_t rank() const {
        return m_rank;
    }
    ze_command_list_handle_t list(uint32_t parity) const {
        return m_res.lists[parity];
    }
    cldnn::ze::mp::Splice& splice(uint32_t parity) const {
        return m_splices[parity];
    }

    /// Clears list(parity) for re-recording. Its previous splice must have
    /// been consumed: resetting a list the device still runs is undefined.
    /// `timed` books the time into the AllReduce record breakdown.
    void reset(uint32_t parity, bool timed);

    /// Appends list(parity) to the model queue, signalling its splice on completion.
    void splice_into(ze_command_list_handle_t model_queue, uint32_t parity);

    /// Runs list(parity) on the rank's own queue and waits for it: the synchronous fallback.
    void execute(uint32_t parity, const char* what);

private:
    cldnn::ze::mp::GroupStatePtr m_group;  // null until bound
    uint32_t m_rank{0};
    cldnn::ze::mp::GroupState::RecordingResources m_res;
    std::unique_ptr<cldnn::ze::mp::Splice[]> m_splices;
    bool m_queued{false};  // the rank's own queue may still run a list of this recording
};

}  // namespace ov::intel_gpu::ocl
