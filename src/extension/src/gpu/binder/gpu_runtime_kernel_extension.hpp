// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

#include "openvino/runtime/extension/gpu_extension_api.hpp"

// The GPU adapter layer of the runtime extension library: the framework that binds what a release of the extension
// ships to the GPU plugin. It contains no operation, kernel provider or pass and, deliberately, no version conditional
// at all: the SPI the library is built against is the one of the OpenVINO it is built for (the SPI carries
// ArgKind::INOUT and GpuExtension, see AGENTS.md R9).

namespace ov::op::extension::gpu {

/// @brief The GpuExtension exported by the runtime extension library: registers its kernel providers and passes.
class GpuRuntimeKernelExtension final : public ov::intel_gpu::ext::GpuExtension {
public:
    const char* content_hash() const noexcept override;
    bool bind(ov::intel_gpu::ext::IGpuExtensionRegistry& registry, std::string& error) const override;
};

}  // namespace ov::op::extension::gpu
