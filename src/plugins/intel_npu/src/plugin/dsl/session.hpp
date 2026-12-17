// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "dsl/graph_launcher.hpp"
#include "dsl/kv_pages.hpp"
#include "dsl/package.hpp"
#include "dsl/table_contract.hpp"

namespace intel_npu::dsl {

// One conversation on a package: its KV cache, the layer table and the buffers of its kernels, its position, and the
// choice of the kernel a call runs (a prefill for several tokens, a decode step for one).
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
    // A session can go back to any position it holds: the KV pages below it stay as they are.
    bool canRewindTo(std::size_t pos) const {
        return pos <= m_position;
    }
    void seek(std::size_t pos);
    // A new conversation: position 0, the KV pages zeroed.
    void reset();

    // `n` tokens at `pos`, which must be the position of the session; the state only, no logits.
    void fill(const std::uint32_t* tokens, std::size_t n, std::size_t pos);
    // The same, and the logits of the last token (vocab floats) in `logits`.
    void eval(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits);

private:
    struct Call {
        BoundKernel kernel;
        std::shared_ptr<GraphKernel> compiled;
        std::unique_ptr<GraphLaunch> launch;
    };

    void* allocate(std::uint64_t bytes);
    void check(const std::uint32_t* tokens, std::size_t n, std::size_t pos) const;
    void evaluate(const std::uint32_t* tokens, std::size_t n, std::size_t pos, float* logits);
    void run(Call& call);
    void publishLogits(float* logits);

    std::shared_ptr<Package> m_package;
    std::vector<void*> m_allocations;
    std::map<std::string, void*> m_io;
    std::unique_ptr<KvPages> m_kv;
    Call m_decode;
    Call m_prefill;
    std::size_t m_position = 0;
    bool m_failed = false;  // a launch failed after the state moved on: the session must be reset
};

}  // namespace intel_npu::dsl
