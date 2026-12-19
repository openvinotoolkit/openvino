// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "megakernel/device/graph_device.hpp"

namespace intel_npu::megakernel {

class Package;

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

// What the session needs of a kernel contract: how a kernel finds its memory, how a step is asked for and how it is
// read back. The contract owns the state the kernels address beside the package's weights (zero at the start); the
// session owns when to launch, the position and what to do when a launch fails. Kernel indices are those of
// Manifest::kernels() (the kernel indices of manifest.hpp).
class KernelContract {
public:
    virtual ~KernelContract() = default;

    virtual std::size_t kernelCount() const = 0;
    virtual const std::shared_ptr<GraphKernel>& compiled(std::size_t kernel) const = 0;
    // The parameters of the next launch of `kernel`, as `prepare` left them.
    virtual const std::vector<void*>& params(std::size_t kernel) const = 0;

    // Whether the state still holds what the first `pos` tokens left in it, after the session went on to a later
    // position. `ringHigh` is the furthest position the session wrote.
    virtual bool stateHolds(std::size_t pos, std::size_t ringHigh) const = 0;
    // A new conversation: the state is zeroed.
    virtual void reset() = 0;
    // pipeline.long_rope: the kernels read the long table (on) or the one of the weights (off).
    virtual void useLongRope(bool on) = 0;

    // Throws when a step of `n` tokens cannot be asked of `kernel`; changes nothing.
    virtual void validate(std::size_t kernel, std::size_t n) const = 0;
    // The most tokens one step takes.
    virtual std::size_t maxStepTokens() const = 0;
    // Asks `kernel` for a step of `n` tokens at `pos`. `wantLogits`: the kernel writes the logits of the last token.
    virtual void prepare(std::size_t kernel,
                         const StepInput& input,
                         std::size_t n,
                         std::size_t pos,
                         bool wantLogits) = 0;
    // Before the launch of a kernel.
    virtual void armStatus(std::size_t kernel) = 0;
    // After the launch: throws when the kernel did not report success.
    virtual void verifyStatus(std::size_t kernel) const = 0;
    // The first `count` logits the launch of `kernel` wrote, as floats; throws when one is not finite.
    virtual void readLogits(std::size_t kernel, float* logits, std::size_t count) const = 0;
};

// Builds the contract of a package; `allocate` gives it zeroed device memory that lives as long as the session.
using ContractFactory = std::function<std::unique_ptr<KernelContract>(Package& package, const Allocate& allocate)>;

}  // namespace intel_npu::megakernel
