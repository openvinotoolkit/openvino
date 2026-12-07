// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "buffer.hpp"
#include "buffer_metadata.hpp"
#include "function.hpp"
#include "vm_runtime/npu_vm_runtime.hpp"

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace intel_npu::vm {

std::optional<BufferHandle> extractMemRef(MemRef* handle, BufferManager& bufferManager,
                                          std::unordered_map<BufferHandle, BufferMetadata>& metadata,
                                          Permission permission, const FuncParamResType& type,
                                          const std::vector<uint16_t>& typeByteSizes);

}  // namespace intel_npu::vm

using npu_vm_runtime_mem_ref = intel_npu::vm::MemRef;
