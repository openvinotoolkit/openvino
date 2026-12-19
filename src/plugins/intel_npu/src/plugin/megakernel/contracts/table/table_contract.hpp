// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "megakernel/contracts/kernel_contract.hpp"
#include "megakernel/contracts/table/kv_directory.hpp"
#include "megakernel/contracts/table/kv_pool.hpp"
#include "megakernel/device/graph_device.hpp"
#include "megakernel/logits_epilogue.hpp"
#include "megakernel/manifest/manifest.hpp"
#include "megakernel/package/package.hpp"
#include "megakernel/step_planner.hpp"

namespace intel_npu::megakernel {

// The kernel contract of the whole-model megakernels: the weights and the state of every layer are addressed through
// a layer table (a row per layer; one table, or one per layer kind), every other parameter is a named buffer. A step
// of the model is one launch of the decode kernel (one token) or of the prefill kernel (several), told its position and
// tokens by config words and a token buffer, and reporting by a status area per SHAVE and by a logits buffer. This file
// is the only place that knows how such a kernel finds its memory and how a step is asked for and read back; what a
// session allocates, when it launches and what it does when a launch fails is the session's.

// A kernel with its parameters wired: the config block, the parameters in manifest order, the status area last.
struct BoundKernel {
    const KernelDesc* desc = nullptr;
    std::shared_ptr<GraphKernel> compiled;
    std::uint8_t* config = nullptr;
    std::uint32_t* status = nullptr;
    std::vector<void*> params;  // the config block first
    // Writes a config field by its bind name; nothing when the kernel has no such field.
    void set(const char* bind, std::uint32_t value) const;
};

// What a session needs of the contract. The contract owns the state the layer table points at beside the package's
// weights: the KV cache and its page directory, and any other per-layer state, zero at the start.
class TableContract final : public KernelContract {
public:
    TableContract(Package& package, const Allocate& allocate);

    // The kernels a session launches.
    std::size_t kernelCount() const override {
        return m_kernels.size();
    }
    const BoundKernel& kernel(std::size_t index) const {
        return m_kernels[index];
    }
    const std::shared_ptr<GraphKernel>& compiled(std::size_t kernel) const override {
        return m_kernels[kernel].compiled;
    }
    const std::vector<void*>& params(std::size_t kernel) const override {
        return m_kernels[kernel].params;
    }
    // Whether the state still holds what the first `pos` tokens left in it, after the session went on to a later
    // position. A paged state does: the pages below `pos` stay as they are. A ring does while no later position
    // overwrote the window before `pos` (`ringHigh`: the furthest position written). Any other state (a recurrent one)
    // does not. `ringHigh` is the session's.
    bool stateHolds(std::size_t pos, std::size_t ringHigh) const override;
    // A new conversation: the KV pages and every other state are zeroed.
    void reset() override;
    // pipeline.long_rope: the kernels read the long table (on) or the one of the weights (off).
    void useLongRope(bool on) override;

    // Throws when a step of `n` tokens cannot be asked of `kernel`; changes nothing.
    void validate(std::size_t kernel, std::size_t n) const override;
    // The most tokens one step takes: the prefill kernel's token or embeddings buffer.
    std::size_t maxStepTokens() const override;
    // Asks `kernel` for a step of `n` tokens at `pos`: adds the KV pages the step needs and writes the token or
    // embeddings buffer and the config words. `wantLogits`: the kernel writes the logits of the last token.
    void prepare(std::size_t kernel, const StepInput& input, std::size_t n, std::size_t pos, bool wantLogits) override;
    // Before the launch of a kernel: every SHAVE's status is marked as not written.
    void armStatus(std::size_t kernel) override;
    // After the launch: throws when a SHAVE did not report success.
    void verifyStatus(std::size_t kernel) const override;
    // The first `count` logits the launch of `kernel` wrote (at most logitsRows), as floats, soft-capped when the
    // package says so; throws when one is not finite.
    void readLogits(std::size_t kernel, float* logits, std::size_t count) const override;

private:
    Package& m_package;
    std::unique_ptr<PageDirectory> m_directory;                 // how the kernels find the pages of m_kv
    std::unique_ptr<KvPool> m_kv;                               // null when the model has no paged state
    std::vector<std::pair<void*, std::uint64_t>> m_flatStates;  // the states that are not paged: memory and bytes
    bool m_flatStateWithoutRing = false;    // a state that is not paged and is no ring: it cannot be rewound
    std::map<std::string, KvRing> m_rings;  // the states that are rings, by column name
    void* m_ones = nullptr;                 // f16 1.0, for the kernels' `ones` parameters
    std::map<std::string, void*> m_io;      // the session's buffers the host reads or writes: tokens, logits
    std::vector<BoundKernel> m_kernels;
    struct RopeSlot {
        std::size_t kernel;  // index in m_kernels
        std::size_t slot;    // index in its params
        void* shortTable;
    };
    std::vector<RopeSlot> m_ropeSlots;  // where the kernels take the table pipeline.long_rope replaces
    LogitsEpilogue m_epilogue;
};

}  // namespace intel_npu::megakernel
