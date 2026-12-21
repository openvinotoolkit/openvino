// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/package/package.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <vector>

#include "megakernel/contracts/arena/launch_words.hpp"
#include "megakernel/device/launch_abi.hpp"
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

bool contains(const std::vector<std::uint8_t>& bytes, const std::string& text) {
    return std::search(bytes.begin(), bytes.end(), text.begin(), text.end()) != bytes.end();
}

// The kernel is built for the manifest's launch: a version-3 kernel carries the launch ABI compiler_list_v2 and the layout
// signature of its Bind (npudsl-layout:<kernel>:<16 hex digits>), a version-2 kernel does not take six launch words.
void checkLayout(const Manifest& m, const KernelDesc& kernel, const std::vector<std::uint8_t>& bytes) {
    if (m.version != 3) {
        OPENVINO_ASSERT(!contains(bytes, launch_abi::kTagV2),
                        "Megakernel: kernel ",
                        kernel.name,
                        " is built for launch layout 3, the package's model.json is version ",
                        m.version);
        return;
    }
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(kernel.layout));
    const std::string tag = "npudsl-layout:" + kernel.name + ":" + hex;
    OPENVINO_ASSERT(contains(bytes, launch_abi::kTagV2),
                    "Megakernel: kernel ",
                    kernel.name,
                    " is not built for the launch ABI compiler_list_v2 (model.json version 3)");
    OPENVINO_ASSERT(contains(bytes, tag),
                    "Megakernel: kernel ",
                    kernel.name,
                    " does not carry ",
                    tag,
                    ": its Bind differs from the package's model.json");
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
        checkLayout(m, kernel, bytes);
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

    if (m.version == 3) {
        bindArenas();
        return;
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

void Package::bindArenas() {
    const auto& m = m_manifest;
    const auto& a = *m.arenas;
    const auto address = [this](const void* p) {
        const auto at = m_device->deviceAddress(p);
        OPENVINO_ASSERT(at % 8 == 0, "Megakernel: a Bind address must be 8-byte aligned");
        return at;
    };
    m_scratchArena = allocateZeroed(std::max<std::uint64_t>(a.scratchBytes, 64));
    std::vector<void*> consts(m.resources.size(), nullptr);
    for (std::size_t r = 0; r < m.resources.size(); ++r) {
        if (m.resources[r].type == ResourceType::Const) {
            auto* half = static_cast<std::uint16_t*>(allocateZeroed(m.resources[r].bytes));
            std::fill(half, half + m.resources[r].bytes / 2, m.resources[r].fill);
            consts[r] = half;
        }
    }
    // A table: zero, the constant words, a weight's device address at each abs word, a state's offset in the session's
    // State at each state word (the kernel adds the State it is launched with).
    for (const auto& t : m.tables) {
        auto* words = static_cast<std::uint32_t*>(allocateZeroed(std::uint64_t(t.second.words) * 4));
        for (const auto& w : t.second.init) {
            words[w.first] = w.second;
        }
        const auto put = [words](std::uint32_t word, std::uint64_t value) {
            words[word] = static_cast<std::uint32_t>(value);
            words[word + 1] = static_cast<std::uint32_t>(value >> 32);
        };
        for (const auto& w : t.second.addresses) {
            put(w.first, m_device->deviceAddress(weight(m.resources[w.second].weight)));
        }
        for (const auto& w : t.second.stateRelocs) {
            put(w.first, a.statePlace[w.second]);
        }
        m_tables[t.first] = words;
    }
    for (const auto* kernel : m.kernels()) {
        auto* words = static_cast<std::uint64_t*>(allocateZeroed((kernel->bind.size() + 1) * 8));
        words[0] = kernel->layout;
        for (std::size_t i = 0; i < kernel->bind.size(); ++i) {
            const auto& b = kernel->bind[i];
            std::uint64_t at = 0;
            if (b.tag == BindTag::Abs) {
                at = !b.table.empty()    ? address(m_tables.at(b.table))
                     : !b.global.empty() ? address(global(b.global))
                                         : address(consts.at(b.resource));
            }
            words[i + 1] = launch_words::bindWord(b, at);
        }
        m_binds.push_back(words);
    }
}

}  // namespace intel_npu::megakernel
