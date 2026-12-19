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
    const std::shared_ptr<GraphKernel>& decodeKernel() const {
        return m_decode;
    }
    const std::shared_ptr<GraphKernel>& prefillKernel() const {
        return m_prefill;
    }
    // Null unless the manifest has pipeline.decode_alt.
    const std::shared_ptr<GraphKernel>& decodeAltKernel() const {
        return m_decodeAlt;
    }
    // A weight of a layer (layer < 0: a global).
    std::uint8_t* weight(int layer, const std::string& name) const;
    // The long table of pipeline.long_rope; null without it.
    void* longRopeTable() const {
        return m_longRope;
    }
    void* scratch(const std::string& name) const;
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

    // The most tokens one prefill launch takes: a launch of tens of seconds hangs the device, so a long prompt is several
    // launches whatever the kernel's buffer holds.
    static constexpr std::size_t kDefaultPrefillChunk = 4096;
    std::size_t prefillChunk() const {
        return m_prefillChunk;
    }
    void setPrefillChunk(std::size_t tokens) {
        m_prefillChunk = tokens;
    }

private:
    void loadWeights(const std::filesystem::path& directory);

    std::size_t m_prefillChunk = kDefaultPrefillChunk;
    Manifest m_manifest;
    std::unique_ptr<GraphDevice> m_device;  // before the kernels: they are compiled on it
    std::shared_ptr<GraphKernel> m_decode;
    std::shared_ptr<GraphKernel> m_prefill;
    std::shared_ptr<GraphKernel> m_decodeAlt;
    std::map<std::pair<int, std::string>, std::uint8_t*> m_weights;
    std::vector<std::uint8_t*> m_weightPointers;  // per Manifest::weights entry
    std::map<std::string, void*> m_scratch;
    void* m_longRope = nullptr;
    std::mutex m_launchMutex;
    std::atomic<bool> m_unsafe{false};
};

}  // namespace intel_npu::megakernel
