// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// clang-format off
// iplugin.hpp before icore.hpp: the two include each other and ov::ICore is declared on iplugin's path
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icore.hpp"
// clang-format on

namespace intel_npu::dsl {

struct GraphSpec {
    std::string deviceKey;  // the platform's device id, for messages
    std::size_t tiles = 0;  // the geometry every kernel is launched on
    std::size_t shavesPerTile = 0;
    std::uint64_t scratchBytes = 0;      // CMX each kernel is given (the <Scratch location="CMX"> of its XML)
    std::uint32_t compilerBarriers = 0;  // max-compiler-barriers=N for the NPU compiler; 0: the option is not passed
    bool usesDpu = true;
    ov::ICore* core = nullptr;  // the plugin's core: graphs are compiled through it
};

class GraphKernel;
class GraphLaunch;

// The NPU as the DSL kernels use it: memory the device can address, and kernels each compiled once into a one-op
// ExternalKernel graph by the NPU compiler.
class GraphDevice final {
public:
    explicit GraphDevice(GraphSpec spec);
    ~GraphDevice();
    GraphDevice(const GraphDevice&) = delete;
    GraphDevice& operator=(const GraphDevice&) = delete;

    // Host memory the NPU can read and write. Freed by release() or with the device.
    void* allocate(std::size_t bytes);
    void release(void* ptr);
    // The address the NPU uses for a pointer into an allocation; throws when there is none.
    std::uint64_t deviceAddress(const void* ptr) const;

    std::shared_ptr<GraphKernel> createKernel(const std::string& name, const std::uint8_t* elf, std::size_t size);

    const GraphSpec& spec() const;

    class Impl;
    Impl& impl() const {
        return *m_impl;
    }

private:
    std::unique_ptr<Impl> m_impl;
};

// A compiled kernel; immutable. Launches of it are made with GraphLaunch.
class GraphKernel final {
public:
    ~GraphKernel();
    const std::string& name() const;

    class Impl;
    explicit GraphKernel(std::unique_ptr<Impl> impl);
    Impl& impl() const {
        return *m_impl;
    }

private:
    std::unique_ptr<Impl> m_impl;
};

// One launch context of a kernel: its control block, runtime memory and infer request. Not shared between threads.
class GraphLaunch final {
public:
    GraphLaunch(GraphDevice& device, std::shared_ptr<GraphKernel> kernel);
    ~GraphLaunch();
    GraphLaunch(const GraphLaunch&) = delete;
    GraphLaunch& operator=(const GraphLaunch&) = delete;

    // Runs the kernel with these parameters (allocations of the device) and waits for it.
    void run(const std::vector<void*>& params);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace intel_npu::dsl
