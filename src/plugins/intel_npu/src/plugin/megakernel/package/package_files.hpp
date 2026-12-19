// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "megakernel/manifest/manifest.hpp"

namespace intel_npu::megakernel {

// A small text file of a package (model.json, the index, the kinds file); refuses one over 16 MiB.
std::string readText(const std::filesystem::path& path);

// `bytes` bytes of `path` from `offset` into `dst`.
void readAt(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t bytes, void* dst);

// An unsigned decimal of the package's text files; throws on anything else.
std::uint64_t parseIndexNumber(const std::string& s);

// Reads the weight files of `directory` named by the manifest's package section into the device memory of each weight
// (`weightPointers[i]` for `Manifest::weights[i]`), after checking the index against the weights the kernels read.
void loadWeightFiles(const std::filesystem::path& directory,
                     const Manifest& m,
                     const std::vector<std::uint8_t*>& weightPointers);

}  // namespace intel_npu::megakernel
