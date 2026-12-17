// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "dsl/manifest.hpp"
#include "dsl/package.hpp"

namespace intel_npu::dsl {

// The kernel contract of the npu_dsl whole-model kernels: the weights and the state of every layer are addressed through
// one layer table (a row per layer), every other parameter is a named buffer. This file is the only place that knows
// how such a kernel finds its memory; what a session allocates and when is the session's.

using Allocate = std::function<void*(std::uint64_t bytes)>;  // zeroed device memory

// A kernel with its parameters wired: the config block, the parameters in manifest order, the status area last.
struct BoundKernel {
    const KernelDesc* desc = nullptr;
    std::uint8_t* config = nullptr;
    std::uint32_t* status = nullptr;
    std::vector<void*> params;  // the config block first
    // Writes a config field by its bind name; nothing when the kernel has no such field.
    void set(const char* bind, std::uint32_t value) const;
};

// The layer table: per layer a row of the kind id and the device address (low word, high word) of every column of the
// layer's kind (the weights are the package's, the state is the session's: stateAt[layer][column]).
std::uint32_t* buildLayerTable(Package& package,
                               const std::vector<std::vector<void*>>& stateAt,
                               const Allocate& allocate);

// Wires the parameters of `kernel` to the package's weights and scratch, the session's table and io buffers.
BoundKernel bindKernel(Package& package,
                       const KernelDesc& kernel,
                       std::uint32_t* table,
                       const std::map<std::string, void*>& io,
                       const Allocate& allocate);

}  // namespace intel_npu::dsl
