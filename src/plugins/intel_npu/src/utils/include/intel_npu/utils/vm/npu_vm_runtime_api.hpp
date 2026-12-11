// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

#include "vm_runtime/npu_vm_runtime.hpp"

namespace intel_npu {

// Lazily loads openvino_intel_npu_vm_runtime on first dynamic-model use and resolves its single
// exported C++ factory entry point (`create_npu_vm_runtime`). Static models never load the library.
class NPUVMRuntimeApi {
public:
    explicit NPUVMRuntimeApi(std::string_view libName = "openvino_intel_npu_vm_runtime");
    NPUVMRuntimeApi(const NPUVMRuntimeApi&) = delete;
    NPUVMRuntimeApi(NPUVMRuntimeApi&&) = delete;
    NPUVMRuntimeApi& operator=(const NPUVMRuntimeApi&) = delete;
    NPUVMRuntimeApi& operator=(NPUVMRuntimeApi&&) = delete;
    ~NPUVMRuntimeApi() = default;

    // Must be called before the first getInstance() invocation.
    // Re-initialization with the same library is a no-op after the singleton has been created.
    // Throws only if re-initialized with a different library after creation.
    static void initialize(std::string_view libName);

    // Inspects the blob header to verify it is an NPUByte blob and selects "openvino_intel_npu_vm_runtime".
    static void initializeFromBlob(const void* data, size_t size);

    static const std::shared_ptr<NPUVMRuntimeApi>& getInstance();

    // Creates a VM runtime instance whose lifetime keeps the loaded shared library alive.
    static std::shared_ptr<vm::IRuntime> createRuntime(vm::Span<const uint8_t> blob,
                                                       const vm::RuntimeConfig& config = {});

    std::shared_ptr<vm::IRuntime> create(vm::Span<const uint8_t> blob, const vm::RuntimeConfig& config = {}) const;

private:
    std::shared_ptr<void> _lib;
    vm::CreateRuntimeFn _createRuntime = nullptr;
};

}  // namespace intel_npu
