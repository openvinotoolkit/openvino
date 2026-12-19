// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/package/package.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <vector>

#include "megakernel/package/package_files.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kWeightAlignment = 4096;

std::uint64_t alignUp(std::uint64_t n, std::uint64_t a) {
    return (n + a - 1) / a * a;
}

Manifest readManifest(const fs::path& directory) {
    OPENVINO_ASSERT(fs::is_directory(directory), "Megakernel: ", directory.string(), " is not a package directory");
    return parseManifest(readText(directory / "model.json"));
}

GraphSpec specOf(const Manifest& m) {
    GraphSpec spec;
    spec.deviceKey = m.deviceKey;
    spec.tiles = m.tiles;
    spec.shavesPerTile = m.shavesPerTile;
    spec.scratchBytes = m.cmxBudgetBytes;
    spec.compilerBarriers = m.firstKernelBarrier;
    return spec;
}

std::vector<std::uint8_t> readKernel(const fs::path& directory, const Manifest& m, const KernelDesc& kernel) {
    const auto path = directory / ("npu" + m.deviceKey + "_" + kernel.name + ".elf");
    std::ifstream in(path, std::ios::binary);
    OPENVINO_ASSERT(in.good(), "Megakernel: no kernel file ", path.string());
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    OPENVINO_ASSERT(!bytes.empty(), "Megakernel: kernel file ", path.string(), " is empty");
    return bytes;
}

}  // namespace

Package::Package(const fs::path& directory, const DeviceFactory& makeDevice)
    : m_manifest(readManifest(directory)),
      m_device(makeDevice(specOf(m_manifest))) {
    OPENVINO_ASSERT(m_device, "Megakernel: no device");
    const auto& m = m_manifest;
    // Every kernel exists before gigabytes of weights are allocated.
    const auto elf = [&](const KernelDesc& kernel) {
        OPENVINO_ASSERT(kernel.launchParameters() <= m_device->maxParameters(),
                        "Megakernel: the ",
                        kernel.name,
                        " kernel is launched with ",
                        kernel.launchParameters(),
                        " parameters, the device takes at most ",
                        m_device->maxParameters());
        const auto bytes = readKernel(directory, m, kernel);
        return m_device->createKernel(kernel.name, bytes.data(), bytes.size());
    };
    for (const auto* kernel : m.kernels()) {
        m_kernels.push_back(elf(*kernel));
    }

    // One arena per scope (the globals, then each layer); every weight is 4 KiB aligned within it.
    std::vector<std::uint64_t> offsets(m.weights.size());
    std::vector<int> scopes;
    std::vector<std::uint64_t> arenaBytes;
    for (std::size_t i = 0; i < m.weights.size(); ++i) {
        if (scopes.empty() || scopes.back() != m.weights[i].layer) {
            scopes.push_back(m.weights[i].layer);
            arenaBytes.push_back(0);
        }
        offsets[i] = arenaBytes.back();
        arenaBytes.back() = alignUp(arenaBytes.back() + m.weights[i].bytes, kWeightAlignment);
    }
    m_weightPointers.assign(m.weights.size(), nullptr);
    std::size_t w = 0;
    for (std::size_t s = 0; s < scopes.size(); ++s) {
        auto* base = static_cast<std::uint8_t*>(m_device->allocate(arenaBytes[s]));
        for (; w < m.weights.size() && m.weights[w].layer == scopes[s]; ++w) {
            m_weightPointers[w] = base + offsets[w];
            if (m.weights[w].layer < 0) {
                m_globals[m.weights[w].name] = m_weightPointers[w];
            }
        }
    }
    loadWeightFiles(directory, m, m_weightPointers);
    if (m.longRope) {
        const auto& lr = *m.longRope;
        const auto bytes = m.globals.at(lr.table);
        std::error_code ec;
        const auto size = fs::file_size(directory / lr.file, ec);
        OPENVINO_ASSERT(!ec, "Megakernel: missing package file ", (directory / lr.file).string());
        OPENVINO_ASSERT(size == bytes,
                        "Megakernel: ",
                        (directory / lr.file).string(),
                        ": ",
                        size,
                        " B, the table ",
                        lr.table,
                        " is ",
                        bytes);
        m_longRope = allocateZeroed(bytes);
        readAt(directory / lr.file, 0, bytes, m_longRope);
    }

    std::map<std::string, std::uint64_t> scratchBytes;
    for (const auto* kernel : m.kernels()) {
        for (const auto& p : kernel->params) {
            if (p.role == ParamRole::Scratch) {
                scratchBytes[p.name] = std::max(scratchBytes[p.name], p.bytes);
            }
        }
    }
    for (const auto& s : scratchBytes) {
        m_scratch[s.first] = allocateZeroed(s.second);
    }
}

std::uint8_t* Package::weight(std::size_t index) const {
    OPENVINO_ASSERT(index < m_weightPointers.size(), "Megakernel: no weight ", index);
    return m_weightPointers[index];
}

std::uint8_t* Package::global(const std::string& name) const {
    const auto it = m_globals.find(name);
    OPENVINO_ASSERT(it != m_globals.end(), "Megakernel: no global ", name);
    return it->second;
}

void* Package::scratch(const std::string& name) const {
    const auto it = m_scratch.find(name);
    OPENVINO_ASSERT(it != m_scratch.end(), "Megakernel: no scratch ", name);
    return it->second;
}

void* Package::allocateZeroed(std::uint64_t bytes) {
    void* p = m_device->allocate(static_cast<std::size_t>(bytes));
    std::memset(p, 0, static_cast<std::size_t>(bytes));
    return p;
}

}  // namespace intel_npu::megakernel
