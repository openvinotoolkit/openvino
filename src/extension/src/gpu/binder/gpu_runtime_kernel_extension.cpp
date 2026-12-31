// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include "embedded_kernels.hpp"

namespace ov::op::extension::gpu {

using namespace ov::intel_gpu::ext;

// PR #30 ships the framework only: no operation of the library has a GPU provider or a plugin-side pass yet. An
// operation added by a later PR registers its provider and its passes in GpuRuntimeKernelExtension::bind() below (see
// docs/add_new_op.md), and its own sources are then covered by kernels::sources_hash (embed_kernels.py --hash-dir), so
// no file needs to be listed here.

const char* GpuRuntimeKernelExtension::content_hash() const noexcept {
    // Every file under src/ and include/ feeds sources_hash (see embed_kernels.py --hash-dir), so the passes and the
    // providers of a later release are covered as well; with no kernel the hash still exists and is non-empty.
    return kernels::sources_hash;
}

bool GpuRuntimeKernelExtension::bind(IGpuExtensionRegistry& /*registry*/, std::string& /*error*/) const {
    return true;
}

}  // namespace ov::op::extension::gpu
