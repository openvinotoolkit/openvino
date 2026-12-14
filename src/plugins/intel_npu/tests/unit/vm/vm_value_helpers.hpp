// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include "vm_runtime/virtual_machine.h"

namespace intel_npu::vm {

inline npu_vm_value makeI64(int64_t v) {
    npu_vm_value val{};
    val.i64 = v;
    return val;
}

inline npu_vm_value makeF32(float v) {
    npu_vm_value val{};
    val.f32 = v;
    return val;
}

inline npu_vm_value makeF64(double v) {
    npu_vm_value val{};
    val.f64 = v;
    return val;
}

inline npu_vm_value makeBuffer(uint8_t* data, uint32_t size) {
    npu_vm_value val{};
    val.buffer.data = data;
    val.buffer.size = size;
    return val;
}

// Destroys a VM runtime MemRef when it leaves scope, so a failing assertion does not leak it
class MemRefGuard {
public:
    explicit MemRefGuard(npu_vm_runtime_mem_ref_handle_t& memRef) : _memRef(memRef) {}
    MemRefGuard(const MemRefGuard&) = delete;
    MemRefGuard& operator=(const MemRefGuard&) = delete;
    ~MemRefGuard() {
        if (_memRef != nullptr) {
            EXPECT_EQ(npuVMRuntimeDestroyMemRef(_memRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
        }
    }

private:
    npu_vm_runtime_mem_ref_handle_t& _memRef;
};

}  // namespace intel_npu::vm
