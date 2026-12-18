// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// clang-format off
// iplugin.hpp before icore.hpp: the two include each other and ov::ICore is declared on iplugin's path
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icore.hpp"
// clang-format on

namespace intel_npu::megakernel {

struct GraphSpec {
    std::string deviceKey;  // the platform's device id, for messages
    std::size_t tiles = 0;  // the geometry every kernel is launched on
    std::size_t shavesPerTile = 0;
    std::uint64_t scratchBytes = 0;      // CMX each kernel is given (the <Scratch location="CMX"> of its XML)
    std::uint32_t compilerBarriers = 0;  // max-compiler-barriers=N for the NPU compiler; 0: the option is not passed
    bool usesDpu = true;
    ov::ICore* core = nullptr;  // the plugin's core: graphs are compiled through it; a device that is not the NPU needs none
};

// One launch context of a kernel. Not shared between threads.
class GraphLaunch {
public:
    virtual ~GraphLaunch() = default;
    // Runs the kernel with these parameters (allocations of the device) and waits for it.
    virtual void run(const std::vector<void*>& params) = 0;
};

// A compiled kernel; immutable. Launches of it are made with createLaunch().
class GraphKernel {
public:
    virtual ~GraphKernel() = default;
    virtual const std::string& name() const = 0;
    virtual std::unique_ptr<GraphLaunch> createLaunch() = 0;
};

// The device as the megakernels use it: memory the device can address, and kernels. The NPU is one implementation
// (npuDeviceFactory); the Package, Session and the kernel contract know only this interface.
class GraphDevice {
public:
    virtual ~GraphDevice() = default;
    GraphDevice() = default;
    GraphDevice(const GraphDevice&) = delete;
    GraphDevice& operator=(const GraphDevice&) = delete;

    // Host memory the device can read and write. Freed by release() or with the device.
    virtual void* allocate(std::size_t bytes) = 0;
    virtual void release(void* ptr) = 0;
    // The address the device uses for a pointer into an allocation; throws when there is none.
    virtual std::uint64_t deviceAddress(const void* ptr) const = 0;

    virtual std::shared_ptr<GraphKernel> createKernel(const std::string& name,
                                                      const std::uint8_t* elf,
                                                      std::size_t size) = 0;

    // The most parameters a launch can pass to a kernel.
    virtual std::size_t maxParameters() const = 0;

    virtual const GraphSpec& spec() const = 0;
};

// The device a manifest asks for, by its geometry and CMX budget.
using DeviceFactory = std::function<std::unique_ptr<GraphDevice>(const GraphSpec&)>;

// The NPU: each kernel is compiled once into a one-op ExternalKernel graph by the NPU compiler, through `core`.
DeviceFactory npuDeviceFactory(ov::ICore* core);

}  // namespace intel_npu::megakernel
