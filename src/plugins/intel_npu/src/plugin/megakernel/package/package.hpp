// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "megakernel/device/graph_device.hpp"
#include "megakernel/manifest/manifest.hpp"

namespace intel_npu::megakernel {

// A model package loaded on the device: the manifest, the device, the compiled decode and
// prefill kernels, the weights and the scratch the kernels share. Shared by the infer requests of a compiled model;
// what is a conversation's own (KV cache, token buffers, position) belongs to the request.
class Package final {
public:
    // Reads the model.json in `directory`, creates the device with `makeDevice` (npuDeviceFactory for the NPU),
    // compiles the kernels and loads the weights.
    Package(const std::filesystem::path& directory, const DeviceFactory& makeDevice);
    Package(const Package&) = delete;
    Package& operator=(const Package&) = delete;

    const Manifest& manifest() const {
        return m_manifest;
    }
    GraphDevice& device() {
        return *m_device;
    }
    // The compiled kernels, in the order of Manifest::kernels() (decode, prefill, decode_alt if any).
    std::size_t kernelCount() const {
        return m_kernels.size();
    }
    const std::shared_ptr<GraphKernel>& kernel(std::size_t index) const {
        return m_kernels[index];
    }
    // The memory of Manifest::weights[index].
    std::uint8_t* weight(std::size_t index) const;
    // A global weight by name.
    std::uint8_t* global(const std::string& name) const;
    // The long table of pipeline.long_rope; null without it.
    void* longRopeTable() const {
        return m_longRope;
    }
    void* scratch(const std::string& name) const;
    // Version 3: the Bind of kernel `index` (u64 words) and the Scratch arena the kernels share.
    void* bind(std::size_t index) const {
        return m_binds.at(index);
    }
    void* scratchArena() const {
        return m_scratchArena;
    }
    // Device memory, zeroed.
    void* allocateZeroed(std::uint64_t bytes);

    // The launches of all requests take turns: the scratch is shared and nothing in it outlives a launch.
    std::mutex& launchMutex() {
        return m_launchMutex;
    }
    // Set when a launch ended with its completion unknown: the device may still be writing the shared memory, so no
    // request may launch again.
    std::atomic<bool>& unsafe() {
        return m_unsafe;
    }

private:
    void bindArenas();  // version 3: the Scratch arena, the consts, the tables, the Bind of each kernel

    Manifest m_manifest;
    std::unique_ptr<GraphDevice> m_device;  // before the kernels: they are compiled on it
    std::vector<std::shared_ptr<GraphKernel>> m_kernels;
    std::vector<std::uint8_t*> m_weightPointers;  // per Manifest::weights entry
    std::map<std::string, std::uint8_t*> m_globals;
    std::map<std::string, void*> m_scratch;
    void* m_scratchArena = nullptr;
    std::map<std::string, void*> m_tables;  // version 3
    std::vector<void*> m_binds;             // version 3, per kernel
    void* m_longRope = nullptr;
    std::mutex m_launchMutex;
    std::atomic<bool> m_unsafe{false};
};

}  // namespace intel_npu::megakernel
