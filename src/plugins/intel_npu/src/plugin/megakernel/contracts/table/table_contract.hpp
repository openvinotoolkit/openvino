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

#include "megakernel/contracts/contract.hpp"
#include "megakernel/contracts/table/kv_directory.hpp"
#include "megakernel/contracts/table/kv_pool.hpp"
#include "megakernel/device/graph_device.hpp"
#include "megakernel/manifest/manifest.hpp"
#include "megakernel/package/package.hpp"
#include "megakernel/step_planner.hpp"

namespace intel_npu::megakernel {

// The kernel contract of the whole-model megakernels: the weights and the state of every layer are addressed through
// tables whose words the manifest gives (the addresses of its resources among them), every other parameter is a named
// buffer. A step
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

// The contract of a version-2 manifest. The contract owns the state the tables point at beside the package's weights:
// the KV cache and its page directories, and any other state, zero at the start.
class TableContract final : public Contract {
public:
    TableContract(Package& package, const Allocate& allocate);

    std::size_t kernelCount() const override {
        return m_kernels.size();
    }
    const BoundKernel& kernel(std::size_t index) const {
        return m_kernels[index];
    }
    const std::shared_ptr<GraphKernel>& compiled(std::size_t kernel) const override {
        return m_kernels[kernel].compiled;
    }
    const std::vector<void*>& params(std::size_t kernel) const {
        return m_kernels[kernel].params;
    }
    bool stateHolds(std::size_t pos, std::size_t ringHigh) const override;
    void reset() override;
    void useLongRope(bool on) override;
    void validate(std::size_t kernel, std::size_t n) const override;
    // Writes the token or input buffers and the config words.
    void prepare(std::size_t kernel, const StepInput& input, std::size_t n, std::size_t pos, bool wantLogits) override;
    void launch(std::size_t kernel, GraphLaunch& launch) override {
        launch.run(params(kernel));
    }
    void armStatus(std::size_t kernel) override;
    void verifyStatus(std::size_t kernel) const override;
    void readLogits(std::size_t kernel, float* logits, std::size_t count) const override;

private:
    Package& m_package;
    std::unique_ptr<PageDirectory> m_directory;                 // how the kernels find the pages of m_kv
    std::unique_ptr<KvPool> m_kv;                               // null when the model has no paged state
    std::vector<std::pair<void*, std::uint64_t>> m_flatStates;  // the states that are not paged: memory and bytes
    bool m_flatStateWithoutRing = false;  // a state that is not paged and is no ring: it cannot be rewound
    std::vector<KvRing> m_rings;          // the states that are rings
    std::map<std::string, void*> m_io;    // the session's buffers the host reads or writes: tokens, logits
    std::vector<BoundKernel> m_kernels;
    struct RopeSlot {
        std::size_t kernel;  // index in m_kernels
        std::size_t slot;    // index in its params
        void* shortTable;
    };
    std::vector<RopeSlot> m_ropeSlots;  // where the kernels take the table pipeline.long_rope replaces
};

}  // namespace intel_npu::megakernel
