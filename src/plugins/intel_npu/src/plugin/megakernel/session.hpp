// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "megakernel/contracts/table/table_contract.hpp"
#include "megakernel/graph_device.hpp"
#include "megakernel/package.hpp"

namespace intel_npu::megakernel {

// One conversation on a package: its state (the contract's), its position. It launches the kernels
// the contract (contracts/table/table_contract.hpp) asks for, one at a time under the package's lock, and takes itself
// out of use when a launch fails.
class Session final {
public:
    explicit Session(std::shared_ptr<Package> package);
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

    // `n` tokens at `pos`, which must be the position of the session; the state only, no logits.
    void fill(const std::uint32_t* tokens, std::size_t n, std::size_t pos);
    // The same, and the logits of the last token (vocab floats) in `logits`. A package whose prefill kernel only fills
    // the state takes the last token through decode.
    void eval(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits);

private:
    void* allocate(std::uint64_t bytes);
    void check(const std::uint32_t* tokens, std::size_t n, std::size_t pos) const;
    void evaluate(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits);
    void run(std::size_t kernel);

    std::shared_ptr<Package> m_package;
    std::vector<void*> m_allocations;
    std::unique_ptr<TableContract> m_contract;
    std::vector<std::unique_ptr<GraphLaunch>> m_launches;  // one per kernel of the contract
    std::size_t m_position = 0;
    std::size_t m_ringHigh = 0;  // the furthest position written since the reset (a seek leaves it)
    bool m_failed = false;       // a launch failed after the state moved on: the session must be reset
};

}  // namespace intel_npu::megakernel
