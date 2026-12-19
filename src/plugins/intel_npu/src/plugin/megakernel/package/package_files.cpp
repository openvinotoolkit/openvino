// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/package/package_files.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

namespace fs = std::filesystem;

namespace {

constexpr std::uint64_t kSmallFileLimit = 16u << 20;

}  // namespace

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

std::uint64_t parseIndexNumber(const std::string& s) {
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

void loadWeightFiles(const fs::path& directory, const Manifest& m, const std::vector<std::uint8_t*>& weightPointers) {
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
        const auto offset = parseIndexNumber(offsetText);
        OPENVINO_ASSERT(parseIndexNumber(bytesText) == w.bytes,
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
            readAt(directory / f.first, e.offset, m.weights[e.weight].bytes, weightPointers[e.weight]);
        }
    }
}

}  // namespace intel_npu::megakernel
