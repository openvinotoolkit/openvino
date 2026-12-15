// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/package_files.hpp"

#include <cstring>
#include <set>
#include <vector>

#include "openvino/core/except.hpp"

namespace intel_npu::dsl {

namespace {

constexpr char kMagic[8] = {'N', 'P', 'U', 'D', 'S', 'L', 0, 0};
constexpr std::uint32_t kBundleVersion = 1;

template <class T>
T read(const std::byte* base, std::uint64_t at) {
    T v;
    std::memcpy(&v, base + at, sizeof(T));
    return v;
}

}  // namespace

std::shared_ptr<PackageFiles> PackageFiles::open(const std::filesystem::path& path, const std::string& package) {
    std::shared_ptr<PackageFiles> files(new PackageFiles());
    if (std::filesystem::is_directory(path)) {
        files->m_dir = path;
        files->m_label = path.string();
        return files;
    }
    OPENVINO_ASSERT(std::filesystem::is_regular_file(path), "DSL: ", path.string(), " is neither a package directory nor a bundle file");
    files->m_bundle = ov::load_mmap_object(path);
    const auto* base = files->m_bundle->data();
    const std::uint64_t size = files->m_bundle->size();
    OPENVINO_ASSERT(size >= 16 && std::memcmp(base, kMagic, sizeof(kMagic)) == 0, "DSL: ", path.string(), " is not an NPUDSL bundle");
    OPENVINO_ASSERT(read<std::uint32_t>(base, 8) == kBundleVersion, "DSL: ", path.string(), " is a bundle of another version");

    struct Entry {
        std::string name;
        std::uint64_t offset, bytes;
    };
    std::vector<Entry> entries;
    std::set<std::string> packages;
    const std::uint32_t count = read<std::uint32_t>(base, 12);
    std::uint64_t at = 16;
    for (std::uint32_t i = 0; i < count; ++i) {
        OPENVINO_ASSERT(at + 20 <= size, "DSL: ", path.string(), ": the file table is cut short");
        Entry e;
        e.offset = read<std::uint64_t>(base, at);
        e.bytes = read<std::uint64_t>(base, at + 8);
        const std::uint32_t nameBytes = read<std::uint32_t>(base, at + 16);
        OPENVINO_ASSERT(nameBytes <= size - at - 20 && e.offset <= size && e.bytes <= size - e.offset,
                        "DSL: ",
                        path.string(),
                        ": a file entry lies outside the bundle");
        e.name.assign(reinterpret_cast<const char*>(base + at + 20), nameBytes);
        at = (at + 20 + nameBytes + 7) / 8 * 8;
        if (const auto slash = e.name.find('/'); slash != std::string::npos) {
            packages.insert(e.name.substr(0, slash));
        }
        entries.push_back(std::move(e));
    }

    std::string selected = package;
    if (selected.empty()) {
        OPENVINO_ASSERT(packages.size() == 1,
                        "DSL: the bundle ",
                        path.string(),
                        " holds ",
                        packages.size(),
                        " packages: name one with DSL_MODEL");
        selected = *packages.begin();
    }
    OPENVINO_ASSERT(packages.count(selected) == 1, "DSL: the bundle ", path.string(), " has no package '", selected, "'");
    const std::string prefix = selected + "/";
    for (const auto& e : entries) {
        if (e.name.compare(0, prefix.size(), prefix) == 0) {
            files->m_entries[e.name.substr(prefix.size())] = {e.offset, e.bytes};
        }
    }
    files->m_label = path.string() + ":" + selected;
    return files;
}

bool PackageFiles::find(const std::string& name, const void*& data, std::uint64_t& bytes) {
    if (m_bundle) {
        const auto it = m_entries.find(name);
        if (it == m_entries.end()) {
            return false;
        }
        data = m_bundle->data() + it->second.first;
        bytes = it->second.second;
        return true;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_mapped.find(name);
    if (it == m_mapped.end()) {
        const auto file = m_dir / name;
        if (!std::filesystem::is_regular_file(file)) {
            return false;
        }
        it = m_mapped.emplace(name, ov::load_mmap_object(file)).first;
    }
    data = it->second->data();
    bytes = it->second->size();
    return true;
}

}  // namespace intel_npu::dsl
