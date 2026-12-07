// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <ze_graph_ext.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "openvino/runtime/tensor.hpp"

namespace intel_npu {
class CommandQueue;
class Event;
class Fence;
class ZeroInitStructsHolder;
namespace vm {
struct MemRef {
    enum class DirtyFlag : uint32_t {
        NONE = 0,
        BUFFER_PTR = 0x01,
        OFFSET = 0x02,
        SIZES = 0x04,
        STRIDES = 0x08,
        ALL = 0xFF
    };

    const void* basePtr = nullptr;
    const void* data = nullptr;
    int64_t offset = 0;
    int64_t dimsCount = 0;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    uint32_t dirtyFlags = static_cast<uint32_t>(DirtyFlag::NONE);

    explicit MemRef(int64_t dims): dimsCount(dims), sizes(dims, 0), strides(dims, 0) {}

    void resetDirtyBits() {
        dirtyFlags = static_cast<uint32_t>(DirtyFlag::NONE);
    }
};
}  // namespace vm
}  // namespace intel_npu

struct _npu_vm_runtime_handle_t;
struct _npu_vm_runtime_execution_context_t;

using npu_vm_runtime_handle_t = std::shared_ptr<_npu_vm_runtime_handle_t>;
using npu_vm_runtime_mem_ref_handle_t = std::shared_ptr<intel_npu::vm::MemRef>;
using npu_vm_runtime_execution_context_handle_t = std::shared_ptr<_npu_vm_runtime_execution_context_t>;

enum npu_vm_runtime_version_t : uint32_t {
    NPU_VM_RUNTIME_VERSION_1_0 = ZE_MAKE_VERSION(1, 0),
    NPU_VM_RUNTIME_VERSION_1_1 = ZE_MAKE_VERSION(1, 1),
    NPU_VM_RUNTIME_VERSION_2_0 = ZE_MAKE_VERSION(2, 0),
    NPU_VM_RUNTIME_VERSION_CURRENT = NPU_VM_RUNTIME_VERSION_2_0,
};

enum npu_vm_runtime_result_t : uint32_t {
    NPU_VM_RUNTIME_RESULT_SUCCESS = 0,
    NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER = 0x80000001,
    NPU_VM_RUNTIME_RESULT_ERROR_UNSUPPORTED_DIM_COUNT = 0x80000002,
    NPU_VM_RUNTIME_RESULT_ERROR_UNSUPPORTED_VERSION = 0x80000003,
    NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE = 0x80000004,
    NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN = 0x8ffffffe,
};

struct npu_vm_runtime_properties_t {
    uint32_t numOfSubGraphs = 0;
    uint32_t numOfGraphArgs = 0;
};

using npu_vm_runtime_config_type_t = uint64_t;
using npu_vm_runtime_config_value_t = uint64_t;

/// @brief Runtime configuration descriptor.
/// @details Each descriptor carries one typed uint64 value. pNext links additional
///          descriptors and is only valid for the duration of the API call. Descriptor
///          chains must be ordered by increasing type value during pNext traversal.
///          Unknown and invalid descriptor types must be ignored, but still participate
///          in numeric ordering. Runtime implementations may stop scanning once the
///          current descriptor type is greater than the requested type. Descriptor
///          types should be unique. If the same type appears more than once, the first
///          descriptor reached by pNext traversal takes precedence.
struct npu_vm_runtime_config_desc_t {
    npu_vm_runtime_config_type_t type = 0;
    npu_vm_runtime_config_value_t value = 0;
    const npu_vm_runtime_config_desc_t* pNext = nullptr;
};

#define NPU_VM_RUNTIME_CONFIG_TYPE_INVALID 0ULL
#define NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY 2ULL
#define NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE 3ULL
#define NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS 4ULL

// The runtime keeps a shared ov::Tensor copy, so bytecode storage remains alive for the module lifetime.
using npu_vm_runtime_blob_desc_t = ov::Tensor;

// The execution context retains both wrappers. Level Zero handles and DDI tables are obtained internally and are never
// passed across the plugin/runtime interface.
struct npu_vm_runtime_create_execution_context_params_t {
    std::shared_ptr<intel_npu::ZeroInitStructsHolder> initStructs;
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
};

struct npu_vm_runtime_predict_output_shape_params_t2 {
    std::vector<npu_vm_runtime_mem_ref_handle_t> inputs;
    std::vector<npu_vm_runtime_mem_ref_handle_t> outputs;
    npu_vm_runtime_execution_context_handle_t executionContext;
};

struct npu_vm_runtime_execute_params2_t {
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    const npu_vm_runtime_config_desc_t* pConfig = nullptr;
    std::vector<npu_vm_runtime_mem_ref_handle_t> inputs;
    std::vector<npu_vm_runtime_mem_ref_handle_t> outputs;
    npu_vm_runtime_execution_context_handle_t executionContext;
};

npu_vm_runtime_result_t npuVMRuntimeGetAPIVersion(npu_vm_runtime_version_t& version);

npu_vm_runtime_result_t npuVMRuntimeCreate2(const npu_vm_runtime_blob_desc_t& blob,
                                            const npu_vm_runtime_config_desc_t* config,
                                            npu_vm_runtime_handle_t& runtime,
                                            npu_vm_runtime_properties_t& properties);

npu_vm_runtime_result_t npuVMRuntimeGetMetadata(const npu_vm_runtime_handle_t& runtime,
                                                uint32_t argIndex,
                                                ze_graph_argument_properties_3_t& graphArgumentProperties,
                                                ze_graph_argument_metadata_t& graphArgumentMetadata,
                                                std::vector<int64_t>& upperBound);

/// @brief Creates a MemRef with the requested rank. Rank 0 describes one element and has no sizes or strides.
/// @return A shared MemRef, or nullptr if dimsCount is negative.
npu_vm_runtime_mem_ref_handle_t npuVMRuntimeCreateMemRef(int64_t dimsCount);

npu_vm_runtime_result_t npuVMRuntimeCreateExecutionContext2(
        const npu_vm_runtime_handle_t& runtime,
        const npu_vm_runtime_create_execution_context_params_t& params,
        npu_vm_runtime_execution_context_handle_t& executionContext);

npu_vm_runtime_result_t npuVMRuntimePredictOutputShape2(
        const npu_vm_runtime_handle_t& runtime,
        npu_vm_runtime_predict_output_shape_params_t2& params);

npu_vm_runtime_result_t npuVMRuntimeExecute2(const npu_vm_runtime_handle_t& runtime,
                                             npu_vm_runtime_execute_params2_t& params);

npu_vm_runtime_result_t npuVMRuntimeHostSync(const npu_vm_runtime_handle_t& runtime,
                                             npu_vm_runtime_execute_params2_t& params);