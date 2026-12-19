// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "megakernel/contracts/kernel_contract.hpp"
#include "megakernel/device/graph_device.hpp"
#include "megakernel/package/package.hpp"
#include "megakernel/step_planner.hpp"

namespace intel_npu::megakernel {

// One conversation on a package: its state (the contract's), its position. It launches the kernels
// the contract (contracts/kernel_contract.hpp) asks for, one at a time under the package's lock, and takes itself
// out of use when a launch fails.
class Session final {
public:
    explicit Session(std::shared_ptr<Package> package);
    // With the contract `factory` builds (a test uses one of its own).
    Session(std::shared_ptr<Package> package, const ContractFactory& factory);
    ~Session();  // the launches first, then the memory they use
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    const Manifest& manifest() const {
        return m_package->manifest();
    }
    // The number of tokens the session holds.
    std::size_t position() const {
        return m_position;
    }
    // A session can go back to a position it holds only while the contract says the state still holds what the tokens
    // before it left.
    bool canRewindTo(std::size_t pos) const {
        return pos == m_position || (pos < m_position && m_contract->stateHolds(pos, m_ringHigh));
    }
    // The most tokens one fill or eval takes.
    std::size_t maxStepTokens() const {
        return m_contract->maxStepTokens();
    }
    void seek(std::size_t pos);
    // A new conversation: position 0, the KV pages zeroed.
    void reset();
    // For pipeline.long_rope: the sequence will be `end` tokens long. The keys are cached after RoPE, so a sequence
    // that gets longer than long_rope.from needs the long table from its first position: when it is known up front the
    // table is switched before the first token, else (a conversation that grows past it) the tokens held are run again.
    void expectLength(std::size_t end);

    // `n` tokens at `pos0` that a request brings, whose input `input(first, count)` gives for the launch of tokens
    // [first, first + count): goes back to `pos0` when the session is further on, cuts the tokens into launches of
    // maxStepTokens(), and writes the first `count` logits of the last token to `logits`.
    using InputAt = std::function<StepInput(std::size_t first, std::size_t count)>;
    void process(const InputAt& input, std::size_t n, std::size_t pos0, float* logits, std::size_t count);

    // `n` tokens at `pos`, which must be the position of the session; the state only, no logits.
    void fill(const StepInput& input, std::size_t n, std::size_t pos);
    // The same, and the first `count` logits of the last token in `logits` (the model's vocabulary, which may be fewer
    // than the kernel writes). A package whose prefill kernel only fills the state takes the last token through decode.
    static constexpr std::size_t kAllLogits = static_cast<std::size_t>(-1);
    void eval(const StepInput& input, std::size_t n, std::size_t pos, float* logits, std::size_t count = kAllLogits);

private:
    void* allocate(std::uint64_t bytes);
    void ensureUsable() const;
    void check(const StepInput& input, std::size_t n, std::size_t pos) const;
    void evaluate(const StepInput& input, std::size_t n, std::size_t pos, float* logits, std::size_t count);
    void enterLongRope();
    void run(std::size_t kernel);

    std::shared_ptr<Package> m_package;
    std::vector<void*> m_allocations;
    std::unique_ptr<KernelContract> m_contract;
    std::vector<std::unique_ptr<GraphLaunch>> m_launches;  // one per kernel of the contract
    std::size_t m_position = 0;
    std::size_t m_ringHigh = 0;  // the furthest position written since the reset (a seek leaves it)
    bool m_failed = false;       // a launch failed after the state moved on: the session must be reset
    LongRopeTracker m_longRope;  // pipeline.long_rope: the table in use and the tokens held
};

}  // namespace intel_npu::megakernel
