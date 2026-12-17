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

#include "megakernel/graph_launcher.hpp"
#include "megakernel/manifest.hpp"
#include "megakernel/package.hpp"

namespace intel_npu::megakernel {

// The kernel contract of the whole-model megakernels: the weights and the state of every layer are addressed through
// one layer table (a row per layer), every other parameter is a named buffer. A step of the model is one launch of the
// decode kernel (one token) or of the prefill kernel (several), told its position and tokens by config words and a token
// buffer, and reporting by a status area per SHAVE and by a logits buffer. This file is the only place that knows how
// such a kernel finds its memory and how a step is asked for and read back; what a session allocates, when it launches
// and what it does when a launch fails is the session's.

using Allocate = std::function<void*(std::uint64_t bytes)>;  // zeroed device memory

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

// What a session needs of the contract. stateAt[layer][column] is the session's memory of every state column of every
// layer, which the layer table points at beside the package's weights.
class TableContract final {
public:
    TableContract(Package& package, const std::vector<std::vector<void*>>& stateAt, const Allocate& allocate);

    // The kernels a session launches.
    std::size_t kernelCount() const {
        return m_kernels.size();
    }
    const BoundKernel& kernel(std::size_t index) const {
        return m_kernels[index];
    }

    // Throws when a step of `n` tokens cannot be asked for; changes nothing.
    void validate(std::size_t n) const;
    // Asks for a step of `n` tokens at `pos`: writes the token buffer and the config words, and returns the kernel to
    // launch. `wantLogits`: the kernel writes the logits of the last token.
    std::size_t prepare(const std::uint32_t* tokens, std::size_t n, std::size_t pos, bool wantLogits);
    // Before the launch of a kernel: every SHAVE's status is marked as not written.
    void armStatus(std::size_t kernel);
    // After the launch: throws when a SHAVE did not report success.
    void verifyStatus(std::size_t kernel) const;
    // The logits of the last step as floats (vocab of them); throws when one is not finite.
    void readLogits(float* logits) const;

private:
    static constexpr std::size_t kDecode = 0;
    static constexpr std::size_t kPrefill = 1;
    static std::size_t kernelFor(std::size_t n) {
        return n == 1 ? kDecode : kPrefill;
    }

    Package& m_package;
    std::map<std::string, void*> m_io;  // the session's buffers the host reads or writes: tokens, logits
    std::vector<BoundKernel> m_kernels;
};

}  // namespace intel_npu::megakernel
