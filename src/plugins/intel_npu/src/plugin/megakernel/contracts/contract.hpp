// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "megakernel/device/graph_device.hpp"
#include "megakernel/manifest/manifest.hpp"

namespace intel_npu::megakernel {

using Allocate = std::function<void*(std::uint64_t bytes)>;  // zeroed device memory

// What a step is asked to run on: the token ids (Manifest::hasIds) and a block of rows per Manifest::inputs entry (in
// its order and dtype), `n` rows each.
struct StepInput {
    StepInput(const std::uint32_t* ids) : tokens(ids) {}
    // The input from its token `first` on.
    StepInput from(std::size_t first, const Manifest& m) const {
        StepInput input(tokens ? tokens + first : nullptr);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            input.rows.push_back(rows[i] ? rows[i] + first * m.inputs.at(i).rowBytes : nullptr);
        }
        return input;
    }
    const std::uint32_t* tokens = nullptr;
    std::vector<const std::uint8_t*> rows;
};

// How a session's kernels find their memory and how a step is asked for and read back. The session owns when it
// launches and what it does when a launch fails; the contract owns the state beside the package's weights (the KV
// cache, its page directories, any other state) and the buffers the host reads or writes. One implementation per launch
// layout of the manifest: PerBufferContract (version 2, one parameter per buffer), ArenaContract (version 3, four launch
// addresses).
class Contract {
public:
    virtual ~Contract() = default;

    // The kernels a session launches, in the order of Manifest::kernels().
    virtual std::size_t kernelCount() const = 0;
    virtual const std::shared_ptr<GraphKernel>& compiled(std::size_t kernel) const = 0;
    // Whether the state still holds what the first `pos` tokens left in it, after the session went on to a later
    // position. A paged state does: the pages below `pos` stay as they are. A ring does while no later position
    // overwrote the window before `pos` (`ringHigh`: the furthest position written). Any other state (a recurrent one)
    // does not.
    virtual bool stateHolds(std::size_t pos, std::size_t ringHigh) const = 0;
    // A new conversation: the KV pages and every other state are zeroed.
    virtual void reset() = 0;
    // pipeline.long_rope: the kernels read the long table (on) or the one of the weights (off).
    virtual void useLongRope(bool on) = 0;
    // Throws when a step of `n` tokens cannot be asked of `kernel`; changes nothing.
    virtual void validate(std::size_t kernel, std::size_t n) const = 0;
    // Asks `kernel` for a step of `n` tokens at `pos`: adds the KV pages the step needs and writes the inputs and the
    // step's fields. `wantLogits`: the kernel writes the logits of the last token.
    virtual void prepare(std::size_t kernel,
                         const StepInput& input,
                         std::size_t n,
                         std::size_t pos,
                         bool wantLogits) = 0;
    // Runs the prepared step of `kernel` on `launch` (a launch of compiled(kernel)).
    virtual void launch(std::size_t kernel, GraphLaunch& launch) = 0;
    // Before the launch of a kernel: every SHAVE's status is marked as not written.
    virtual void armStatus(std::size_t kernel) = 0;
    // After the launch: throws when a SHAVE did not report success.
    virtual void verifyStatus(std::size_t kernel) const = 0;
    // The first `count` logits the launch of `kernel` wrote (at most logitsRows; f32, final: the kernel applied any
    // soft cap); throws when one is not finite.
    virtual void readLogits(std::size_t kernel, float* logits, std::size_t count) const = 0;
};

// The parts of the step protocol both launch layouts share: the status area of a launch (a slot of status.slot_bytes
// per SHAVE) and the logits buffer.
namespace step_protocol {

void armStatus(const Manifest& m, std::uint32_t* status);
void verifyStatus(const Manifest& m, const std::uint32_t* status, const std::string& kernel);
void readLogits(const Manifest& m, const float* written, float* logits, std::size_t count, const std::string& kernel);
// Contract::stateHolds of a state of these rings, plus a state that cannot be rewound when `unrewindable`.
bool stateHolds(const std::vector<KvRing>& rings, bool unrewindable, std::size_t pos, std::size_t ringHigh);

}  // namespace step_protocol

}  // namespace intel_npu::megakernel
