// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "npudsl_device_ops.h"
// clang-format off
// iplugin.hpp before icore.hpp: the two include each other and ov::ICore is declared on iplugin's path
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icore.hpp"
// clang-format on

namespace intel_npu::dsl {

struct DeviceSpec {
    std::string deviceKey;  // the platform's device id: the model's device_key
    std::size_t tiles = 0;  // the geometry every kernel is launched on (the model's)
    std::size_t shavesPerTile = 0;
    std::uint64_t scratchBytes = 0;      // CMX each kernel is given (the model's target.cmx_budget_bytes)
    std::uint32_t compilerBarriers = 0;  // max-compiler-barriers=N for the NPU compiler; 0: not passed
    ov::ICore* core = nullptr;           // the plugin's core: kernel graphs are compiled through it
};

// The NPU as the model runner sees it (npudsl_device_ops.h): shared memory with the NPU's view of it, and every kernel
// launched as an ExternalKernel graph compiled by the NPU compiler (graph_launcher.hpp).
class DslDevice final {
public:
    explicit DslDevice(DeviceSpec spec);
    ~DslDevice();
    DslDevice(const DslDevice&) = delete;
    DslDevice& operator=(const DslDevice&) = delete;

    // The table the runner is created with (npudsl_runner_options::device_ctx); valid while this object lives.
    const npudsl_device_ops& ops() const {
        return m_ops;
    }

    class Impl;

private:
    std::unique_ptr<Impl> m_impl;
    npudsl_device_ops m_ops{};
};

}  // namespace intel_npu::dsl
