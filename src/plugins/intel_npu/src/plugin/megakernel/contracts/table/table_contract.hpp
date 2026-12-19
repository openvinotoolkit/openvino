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

#include "megakernel/contracts/table/kv_directory.hpp"
#include "megakernel/contracts/table/kv_pool.hpp"
#include "megakernel/graph_device.hpp"
#include "megakernel/manifest.hpp"
#include "megakernel/package.hpp"

namespace intel_npu::megakernel {

// The kernel contract of the whole-model megakernels: the weights and the state of every layer are addressed through
// a layer table (a row per layer; one table, or one per layer kind), every other parameter is a named buffer. A step
// of the model is one launch of the decode kernel (one token) or of the prefill kernel (several), told its position and
// tokens by config words and a token buffer, and reporting by a status area per SHAVE and by a logits buffer. This file
// is the only place that knows how such a kernel finds its memory and how a step is asked for and read back; what a
// session allocates, when it launches and what it does when a launch fails is the session's.

using Allocate = std::function<void*(std::uint64_t bytes)>;  // zeroed device memory

// What a step is asked to run on: token ids, or (Manifest::embedWidth > 0) the f16 bits of one embedding row of that
// width per token.
struct StepInput {
    StepInput(const std::uint32_t* ids) : tokens(ids) {}
    static StepInput embeddings(const std::uint16_t* rows) {
        StepInput input(nullptr);
        input.embeds = rows;
        return input;
    }
    // The input from its token `first` on; `width`: the elements of an embedding row.
    StepInput from(std::size_t first, std::size_t width) const {
        StepInput input(tokens ? tokens + first : nullptr);
        input.embeds = embeds ? embeds + first * width : nullptr;
        return input;
    }
    const std::uint32_t* tokens = nullptr;
    const std::uint16_t* embeds = nullptr;
};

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
class TableContract final {
public:
    TableContract(Package& package, const Allocate& allocate);

    // The kernels a session launches.
    std::size_t kernelCount() const {
        return m_kernels.size();
    }
    const BoundKernel& kernel(std::size_t index) const {
        return m_kernels[index];
    }
    // Whether the state still holds what the first `pos` tokens left in it, after the session went on to a later
    // position. A paged state does: the pages below `pos` stay as they are. A ring does while no later position
    // overwrote the window before `pos` (`ringHigh`: the furthest position written). Any other state (a recurrent one)
    // does not. `ringHigh` is the session's.
    bool stateHolds(std::size_t pos, std::size_t ringHigh) const;
    // A new conversation: the KV pages and every other state are zeroed.
    void reset();
    // pipeline.long_rope: the kernels read the long table (on) or the one of the weights (off).
    void useLongRope(bool on);

    // The prefill kernel only fills the state: the last token of a step that has the logits goes through decode.
    bool prefillKvOnly() const;

    // Throws when a step of `n` tokens cannot be asked for; changes nothing.
    void validate(std::size_t n) const;
    // The most tokens one step takes: the prefill kernel's token or embeddings buffer.
    std::size_t maxStepTokens() const;
    // Asks for a step of `n` tokens at `pos`: adds the KV pages the step needs, writes the token or embeddings buffer and
    // the config words, and returns the kernel to launch. `wantLogits`: the kernel writes the logits of the last token.
    std::size_t prepare(const StepInput& input, std::size_t n, std::size_t pos, bool wantLogits);
    // Before the launch of a kernel: every SHAVE's status is marked as not written.
    void armStatus(std::size_t kernel);
    // After the launch: throws when a SHAVE did not report success.
    void verifyStatus(std::size_t kernel) const;
    // The logits the launch of `kernel` wrote, as floats (logitsRows of them, soft-capped when the package says so);
    // throws when one is not finite.
    void readLogits(std::size_t kernel, float* logits) const;

private:
    static constexpr std::size_t kDecode = 0;
    static constexpr std::size_t kPrefill = 1;
    static constexpr std::size_t kDecodeAlt = 2;
    static std::size_t kernelFor(std::size_t n) {
        return n == 1 ? kDecode : kPrefill;
    }
    // A decode step at a position from decode_alt.from on runs the alternative decode kernel.
    std::size_t kernelFor(std::size_t n, std::size_t pos) const {
        const auto& alt = m_package.manifest().decodeAlt;
        return n == 1 && alt && pos >= alt->from ? kDecodeAlt : kernelFor(n);
    }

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
    // The soft-capped value of every f16 bit pattern, when the logits are f16 and soft-capped: one lookup per logit
    // instead of a tanh (a vocabulary is up to 262144 logits per token). Empty otherwise.
    std::vector<float> m_softcapOfHalf;
};

}  // namespace intel_npu::megakernel
