// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>

#include "megakernel/manifest/manifest.hpp"

namespace intel_npu::megakernel {

// Checks the package's kinds file (package.kinds, if the manifest names one) against the manifest's layers.
void checkLayerKinds(const std::filesystem::path& directory, const Manifest& m);

}  // namespace intel_npu::megakernel
