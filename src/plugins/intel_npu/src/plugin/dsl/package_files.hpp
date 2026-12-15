// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "openvino/util/mmap_object.hpp"

namespace intel_npu::dsl {

// The files of one model package (model.json, kernel ELFs and blobs, weights), read from a package directory or from an NPUDSL bundle
// (npudsl_host.h: "NPUDSL\0\0", a file table, `<package>/<file>` entries). Files are mapped, never copied.
class PackageFiles final {
public:
    // `path` is a directory or a bundle file. `package` selects one package of a bundle (empty: the only one).
    static std::shared_ptr<PackageFiles> open(const std::filesystem::path& path, const std::string& package);

    // The whole file, valid while this object lives; false when the package has no such file.
    bool find(const std::string& name, const void*& data, std::uint64_t& bytes);

    const std::string& label() const {
        return m_label;
    }

private:
    PackageFiles() = default;

    std::string m_label;
    std::filesystem::path m_dir;                                       // directory package
    std::shared_ptr<ov::MappedMemory> m_bundle;                        // bundle
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> m_entries;  // bundle: file -> offset, bytes
    std::mutex m_mutex;
    std::map<std::string, std::shared_ptr<ov::MappedMemory>> m_mapped;  // directory: files mapped so far
};

}  // namespace intel_npu::dsl
