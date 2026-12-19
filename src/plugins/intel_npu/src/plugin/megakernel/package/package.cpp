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

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kWeightAlignment = 4096;
constexpr std::uint64_t kSmallFileLimit = 16u << 20;

std::uint64_t alignUp(std::uint64_t n, std::uint64_t a) {
    return (n + a - 1) / a * a;
}

std::string readText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    OPENVINO_ASSERT(in.good(), "Megakernel: cannot open ", path.string());
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    OPENVINO_ASSERT(text.size() <= kSmallFileLimit,
                    "Megakernel: ",
                    path.string(),
                    " is larger than ",
                    kSmallFileLimit,
                    " B");
    return text;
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

void readAt(const fs::path& path, std::uint64_t offset, std::uint64_t bytes, void* dst) {
    std::ifstream in(path, std::ios::binary);
    OPENVINO_ASSERT(in.good(), "Megakernel: cannot open ", path.string());
    in.seekg(static_cast<std::streamoff>(offset));
    constexpr std::uint64_t chunk = 64ull << 20;
    auto* out = static_cast<std::uint8_t*>(dst);
    for (std::uint64_t done = 0; done < bytes; done += chunk) {
        const auto count = static_cast<std::streamsize>(std::min(chunk, bytes - done));
        in.read(reinterpret_cast<char*>(out + done), count);
        OPENVINO_ASSERT(in.gcount() == count, "Megakernel: ", path.string(), ": short read");
    }
}

std::uint64_t number(const std::string& s) {
    OPENVINO_ASSERT(!s.empty() && s.size() <= 20 && s.find_first_not_of("0123456789") == std::string::npos,
                    "Megakernel: invalid integer in the package index: ",
                    s);
    std::uint64_t n = 0;
    for (const char c : s) {
        const auto digit = static_cast<unsigned>(c - '0');
        OPENVINO_ASSERT(n <= (std::numeric_limits<std::uint64_t>::max() - digit) / 10,
                        "Megakernel: integer overflow in the package index: ",
                        s);
        n = n * 10 + digit;
    }
    return n;
}

// The file that names the kind of every layer: a line is `<kind>`, or `<layer> <kind> <kv source layer>`. It has to say
// what the manifest says, or the weight files were made for another model.
void checkLayerKinds(const fs::path& directory, const Manifest& m) {
    if (m.package.kinds.empty()) {
        return;
    }
    const auto& file = m.package.kinds;
    std::istringstream in(readText(directory / file));
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    while (!lines.empty() && lines.back().find_first_not_of(" \t") == std::string::npos) {
        lines.pop_back();
    }
    OPENVINO_ASSERT(lines.size() == m.layers.size(),
                    "Megakernel: ",
                    file,
                    ": ",
                    lines.size(),
                    " layers, the model has ",
                    m.layers.size());
    for (std::size_t i = 0; i < lines.size(); ++i) {
        std::istringstream row(lines[i]);
        std::vector<std::string> fields;
        for (std::string word; row >> word;) {
            fields.push_back(word);
        }
        OPENVINO_ASSERT(fields.size() == 1 || fields.size() == 3,
                        "Megakernel: ",
                        file,
                        ": layer ",
                        i,
                        ": expected `<kind>` or `<layer> <kind> <kv source>`");
        const auto& kind = fields.size() == 1 ? fields[0] : fields[1];
        if (fields.size() == 3) {
            OPENVINO_ASSERT(number(fields[0]) == i && number(fields[2]) == m.kvSource[i],
                            "Megakernel: ",
                            file,
                            ": layer ",
                            i,
                            " is numbered ",
                            fields[0],
                            " and takes its KV state from layer ",
                            fields[2],
                            ", the model expects ",
                            m.kvSource[i]);
        }
        const auto& expected = m.layerKinds[m.layers[i]].tag();
        OPENVINO_ASSERT(kind == expected,
                        "Megakernel: ",
                        file,
                        ": layer ",
                        i,
                        " is ",
                        kind,
                        ", the model expects ",
                        expected);
    }
}

}  // namespace

Package::Package(const fs::path& directory, const DeviceFactory& makeDevice)
    : m_manifest(readManifest(directory)),
      m_device(makeDevice(specOf(m_manifest))) {
    OPENVINO_ASSERT(m_device, "Megakernel: no device");
    const auto& m = m_manifest;
    checkLayerKinds(directory, m);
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
    m_decode = elf(m.decode);
    m_prefill = elf(m.prefill);
    if (m.decodeAlt) {
        m_decodeAlt = elf(m.decodeAlt->kernel);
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
            m_weights[{m.weights[w].layer, m.weights[w].name}] = m_weightPointers[w];
        }
    }
    loadWeights(directory);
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

std::uint8_t* Package::weight(int layer, const std::string& name) const {
    const auto it = m_weights.find({layer, name});
    OPENVINO_ASSERT(it != m_weights.end(), "Megakernel: no weight ", name, " for layer ", layer);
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

void Package::loadWeights(const fs::path& directory) {
    const auto& m = m_manifest;
    const auto& package = m.package;
    const auto sizeOf = [&](const std::string& file) {
        std::error_code ec;
        const auto size = fs::file_size(directory / file, ec);
        OPENVINO_ASSERT(!ec, "Megakernel: missing package file ", (directory / file).string());
        return static_cast<std::uint64_t>(size);
    };

    // expected[file][tensor] = the weight
    std::map<std::string, std::map<std::string, std::size_t>> expected;
    for (std::size_t i = 0; i < m.weights.size(); ++i) {
        const auto& w = m.weights[i];
        expected[w.layer < 0 ? package.globals : package.layers[static_cast<std::size_t>(w.layer)]][w.name] = i;
    }
    struct Entry {
        std::size_t weight;
        std::uint64_t offset;
    };
    std::map<std::string, std::vector<Entry>> found;
    std::istringstream index(readText(directory / package.index));
    for (std::string line; std::getline(index, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.find_first_not_of(" \t") == std::string::npos) {
            continue;
        }
        std::istringstream row(line);
        std::string file, name, offsetText, bytesText, extra;
        OPENVINO_ASSERT((row >> file >> name >> offsetText >> bytesText) && !(row >> extra),
                        "Megakernel: malformed index row: ",
                        line);
        const auto ef = expected.find(file);
        OPENVINO_ASSERT(ef != expected.end(), "Megakernel: the index names an unexpected file: ", file);
        const auto et = ef->second.find(name);
        OPENVINO_ASSERT(et != ef->second.end(), "Megakernel: ", file, ": unexpected or duplicate tensor ", name);
        const auto& w = m.weights[et->second];
        const auto offset = number(offsetText);
        OPENVINO_ASSERT(number(bytesText) == w.bytes,
                        "Megakernel: ",
                        file,
                        ":",
                        name,
                        " is ",
                        bytesText,
                        " B, the kernels read ",
                        w.bytes);
        OPENVINO_ASSERT(offset % package.alignment == 0,
                        "Megakernel: ",
                        file,
                        ":",
                        name,
                        " is not ",
                        package.alignment,
                        "-byte aligned");
        found[file].push_back({et->second, offset});
        ef->second.erase(et);
    }
    for (const auto& f : expected) {
        OPENVINO_ASSERT(f.second.empty(), "Megakernel: ", f.first, ": missing tensor ", f.second.begin()->first);
    }
    for (auto& f : found) {
        auto& entries = f.second;
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return a.offset < b.offset;
        });
        std::uint64_t end = 0;
        for (const auto& e : entries) {
            OPENVINO_ASSERT(e.offset >= end, "Megakernel: ", f.first, ": overlapping tensors");
            end = e.offset + m.weights[e.weight].bytes;
        }
        OPENVINO_ASSERT(sizeOf(f.first) == end,
                        "Megakernel: ",
                        f.first,
                        ": size ",
                        sizeOf(f.first),
                        " B, the index ends at ",
                        end);
        for (const auto& e : entries) {
            readAt(directory / f.first, e.offset, m.weights[e.weight].bytes, m_weightPointers[e.weight]);
        }
    }
}

}  // namespace intel_npu::megakernel
