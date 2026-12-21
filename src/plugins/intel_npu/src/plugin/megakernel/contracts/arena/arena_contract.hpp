// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "megakernel/contracts/contract.hpp"
#include "megakernel/contracts/table/kv_directory.hpp"
#include "megakernel/contracts/table/kv_pool.hpp"
#include "megakernel/package/package.hpp"

namespace intel_npu::megakernel {

// The contract of a version-3 manifest (launch layout 3): a launch is four addresses, the kernel's Bind and the Scratch arena (both
// the package's), the session's State and Io; the step (position, token count, want_logits) is written to the Io region step.
// The session's memory is these two arenas, plus a buffer per model input that the region `inputs` of Io points at:
// sized by the request, it grows when a request brings more tokens than it holds, so that a request of any length is
// one launch. The tables live in the package: their weight words are device addresses, their state words offsets in State.
class ArenaContract final : public Contract {
public:
    ArenaContract(Package& package, const Allocate& allocate);
    ~ArenaContract() override;  // releases the input buffers
    ArenaContract(const ArenaContract&) = delete;
    ArenaContract& operator=(const ArenaContract&) = delete;

    std::size_t kernelCount() const override {
        return m_kernels.size();
    }
    const std::shared_ptr<GraphKernel>& compiled(std::size_t kernel) const override {
        return m_kernels[kernel];
    }
    bool stateHolds(std::size_t pos, std::size_t ringHigh) const override;
    void reset() override;
    void useLongRope(bool on) override;
    void validate(std::size_t kernel, std::size_t n) const override;
    void prepare(std::size_t kernel, const StepInput& input, std::size_t n, std::size_t pos, bool wantLogits) override;
    void launch(std::size_t kernel, GraphLaunch& launch) override;
    void armStatus(std::size_t kernel) override;
    void verifyStatus(std::size_t kernel) const override;
    void readLogits(std::size_t kernel, float* logits, std::size_t count) const override;

    // The session's arenas, the capacity (bytes) of the buffer of input `i` of Arenas::inputs, the parameters of the prepared launch.
    std::uint8_t* state() const {
        return m_state;
    }
    std::uint8_t* io() const {
        return m_io;
    }
    std::uint64_t inputCapacity(std::size_t i) const {
        return m_inputs.at(i).second;
    }
    const std::vector<void*>& params() const {
        return m_params;
    }

private:
    void writeSlot(std::uint64_t offset, const void* target);
    void writeStep(const char* field, std::uint32_t value);
    void growInput(std::size_t i, std::uint64_t bytes);

    Package& m_package;
    std::vector<std::shared_ptr<GraphKernel>> m_kernels;
    std::uint8_t* m_state = nullptr;
    std::uint8_t* m_io = nullptr;
    std::unique_ptr<PageDirectory> m_directory;
    std::unique_ptr<KvPool> m_kv;
    std::vector<std::pair<std::uint8_t*, std::uint64_t>> m_flatStates;  // in State
    bool m_flatStateWithoutRing = false;
    std::vector<KvRing> m_rings;
    std::vector<std::pair<void*, std::uint64_t>> m_inputs;  // per Arenas::inputs: buffer and capacity
    std::vector<void*> m_params;                            // the four addresses of the prepared launch
};

}  // namespace intel_npu::megakernel
