// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "megakernel/manifest/manifest.hpp"

// What the pipeline of a model.json asks of the launches, with no knowledge of how a kernel finds its memory: how a
// step is cut into launches, which kernel a launch takes and what the long-rope switch needs the session to remember.
// Pure functions and plain state, so it is tested on the host and holds for any kernel contract.

namespace intel_npu::megakernel {

// A step of `n` tokens that asks for the logits of its last token, cut into launches.
struct StepPlan {
    struct Part {
        std::size_t first = 0;  // the token the launch starts at
        std::size_t count = 0;
        bool logits = false;  // the launch writes the logits of its last token
    };
    std::array<Part, 2> parts;
    std::size_t size = 0;
};

// A request of `n` tokens cut into launches of at most `chunk` tokens (a launch of tens of seconds hangs the device):
// calls `launch(first, count, last)` for each; only the `last` one is the step that may have the logits.
template <class Launch>
void forEachChunk(std::size_t n, std::size_t chunk, Launch&& launch) {
    for (std::size_t first = 0; first < n; first += chunk) {
        const std::size_t count = n - first < chunk ? n - first : chunk;
        launch(first, count, first + count == n);
    }
}

// One launch, or (pipeline.prefill_kv_only: the prefill kernel only fills the state and returns no logits, whether or
// not the layers share a KV cache) the first n - 1 tokens through the prefill kernel and the last one, which has the
// logits, through decode.
StepPlan planStep(std::size_t n, bool wantLogits, bool prefillKvOnly);

// The kernel a launch of `n` tokens at `pos` takes: decode for one token (the alternative decode kernel from
// pipeline.decode_alt.from on), else prefill.
std::size_t pickKernel(const Manifest& m, std::size_t n, std::size_t pos);

// pipeline.long_rope. The keys are cached after RoPE, so a sequence that gets longer than long_rope.from needs the long
// table from its first position: when its length is known up front the table is switched before the first token, else
// (a conversation that grows past it) the tokens held are run again with the long table. This keeps the tokens held
// for that, and whether the long table is in use.
class LongRopeTracker final {
public:
    explicit LongRopeTracker(const Manifest& m)
        : m_from(m.longRope ? m.longRope->from : 0),
          m_enabled(bool(m.longRope)) {}

    bool enabled() const {
        return m_enabled;
    }
    bool active() const {
        return m_active;
    }
    // The sequence will be `end` tokens long: whether the session has to switch to the long table now.
    bool needsSwitch(std::size_t end) const {
        return m_enabled && !m_active && end > m_from;
    }
    // The session switched; the tokens it replays are tokens().
    void enter() {
        m_active = true;
    }
    // A new conversation: the short table again, no tokens.
    void reset() {
        m_active = false;
        m_history.clear();
    }
    // The sequence goes back to its first `pos` tokens.
    void truncate(std::size_t pos) {
        if (m_enabled) {
            m_history.resize(pos);
        }
    }
    // `n` tokens were added to the sequence.
    void append(const std::uint32_t* tokens, std::size_t n) {
        if (m_enabled) {
            m_history.insert(m_history.end(), tokens, tokens + n);
        }
    }
    const std::uint32_t* tokens() const {
        return m_history.data();
    }

private:
    std::size_t m_from;
    bool m_enabled;
    bool m_active = false;
    std::vector<std::uint32_t> m_history;
};

}  // namespace intel_npu::megakernel
