// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>

namespace intel_npu {
class CommandQueue;
class IContext;
class IDevice;

namespace vm {
struct NetworkMetadata;
}  // namespace vm
}  // namespace intel_npu

extern "C" {

///////////////////////////////////////////////////////////////////////////////
#ifndef NPU_VM_RUNTIME_APICALL
#if defined(_WIN32)
/// @brief Calling convention for all API functions
#define NPU_VM_RUNTIME_APICALL __cdecl
#else
#define NPU_VM_RUNTIME_APICALL
#endif  // defined(_WIN32)
#endif  // NPU_VM_RUNTIME_APICALL

///////////////////////////////////////////////////////////////////////////////
#ifndef NPU_VM_RUNTIME_APIEXPORT
#if defined(_WIN32)
/// @brief Windows-specific dllexport storage-class attribute
#define NPU_VM_RUNTIME_APIEXPORT __declspec(dllexport)
#else
#define NPU_VM_RUNTIME_APIEXPORT
#endif  // defined(_WIN32)
#endif  // NPU_VM_RUNTIME_APIEXPORT

///////////////////////////////////////////////////////////////////////////////
#ifndef NPU_VM_RUNTIME_MAKE_VERSION
/// @brief Generates generic API versions
#define NPU_VM_RUNTIME_MAKE_VERSION(_major, _minor) ((_major << 16) | (_minor & 0x0000ffff))
#endif  // NPU_VM_RUNTIME_MAKE_VERSION

///////////////////////////////////////////////////////////////////////////////
#ifndef NPU_VM_RUNTIME_MAJOR_VERSION
/// @brief Extracts API major version
#define NPU_VM_RUNTIME_MAJOR_VERSION(_ver) (_ver >> 16)
#endif  // NPU_VM_RUNTIME_MAJOR_VERSION

///////////////////////////////////////////////////////////////////////////////
#ifndef NPU_VM_RUNTIME_MINOR_VERSION
/// @brief Extracts API minor version
#define NPU_VM_RUNTIME_MINOR_VERSION(_ver) (_ver & 0x0000ffff)
#endif  // NPU_VM_RUNTIME_MINOR_VERSION

///////////////////////////////////////////////////////////////////////////////
/// @brief Supported versions
///
/// @details
///     - VM runtime versions contain major and minor attributes, use
///       ::NPU_VM_RUNTIME_MAJOR_VERSION and ::NPU_VM_RUNTIME_MINOR_VERSION
typedef enum _npu_vm_runtime_version_t {
    NPU_VM_RUNTIME_VERSION_1_0 = NPU_VM_RUNTIME_MAKE_VERSION(1, 0),  ///< version 1.0
    NPU_VM_RUNTIME_VERSION_1_1 = NPU_VM_RUNTIME_MAKE_VERSION(1, 1),  ///< version 1.1
    NPU_VM_RUNTIME_VERSION_2_0 = NPU_VM_RUNTIME_MAKE_VERSION(2, 0),  ///< version 2.0
    NPU_VM_RUNTIME_VERSION_CURRENT = NPU_VM_RUNTIME_VERSION_2_0,     ///< latest known version
    NPU_VM_RUNTIME_VERSION_FORCE_UINT32 = 0x7fffffff,
} npu_vm_runtime_version_t;

///////////////////////////////////////////////////////////////////////////////
/// @brief NPU VM runtime handle
typedef struct _npu_vm_runtime_handle_t* npu_vm_runtime_handle_t;

//////////////////////////////////////////////////////////////////////////////
/// @brief NPU VM runtime MemRef handle
typedef struct _npu_vm_runtime_mem_ref_handle_t* npu_vm_runtime_mem_ref_handle_t;

//////////////////////////////////////////////////////////////////////////////
/// @brief NPU VM runtime execution context handle
typedef struct _npu_vm_runtime_execution_context_handle_t* npu_vm_runtime_execution_context_handle_t;

///////////////////////////////////////////////////////////////////////////////
/// @brief Defined Return/Error codes
typedef enum _npu_vm_runtime_result_t {
    NPU_VM_RUNTIME_RESULT_SUCCESS = 0,
    NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER = 0x80000001,
    NPU_VM_RUNTIME_RESULT_ERROR_UNSUPPORTED_DIM_COUNT = 0x80000002,
    NPU_VM_RUNTIME_RESULT_ERROR_UNSUPPORTED_VERSION = 0x80000003,
    NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE = 0x80000004,
    NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN = 0x8ffffffe,
    NPU_VM_RUNTIME_RESULT_FORCE_UINT32 = 0x8fffffff,
} npu_vm_runtime_result_t;

///////////////////////////////////////////////////////////////////////////////
/// @brief Blob descriptor
/// @details The runtime does not copy the buffer. The handle created from it reads the bytecode and the kernel
///          binaries in place, so the buffer must stay valid and unmodified until npuVMRuntimeDestroy returns.
typedef struct _npu_vm_runtime_blob_desc_t {
    size_t inputSize;       ///< [in] Size of input buffer in bytes
    const uint8_t* pInput;  ///< [in] Pointer to input buffer, borrowed for the lifetime of the runtime handle
} npu_vm_runtime_blob_desc_t;

///////////////////////////////////////////////////////////////////////////////
/// @brief Runtime properties
typedef struct _npu_vm_runtime_properties_t {
    uint32_t numOfSubGraphs;
    uint32_t numOfGraphArgs;
} npu_vm_runtime_properties_t;

///////////////////////////////////////////////////////////////////////////////
/// @brief Returns the API version
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeGetAPIVersion(
        npu_vm_runtime_version_t* pVersion  ///< [out] pointer to version information
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Init VM runtime instance and return handle
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeCreate(
        const npu_vm_runtime_blob_desc_t* desc,   ///< [in] pointer to graph descriptor
        npu_vm_runtime_handle_t* phRuntime,       ///< [out] pointer to handle of VM runtime object created
        npu_vm_runtime_properties_t* pProperties  ///< [out] pointer to properties of the runtime
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Destroy VM runtime instance
/// @pre Destroy all execution contexts first. No other thread may use hRuntime during destruction.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeDestroy(
        npu_vm_runtime_handle_t hRuntime  ///< [in][release] handle of VM runtime object to destroy
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Get metadata from VM runtime instance
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeGetMetadata(
        npu_vm_runtime_handle_t hRuntime,          ///< [in] handle of VM runtime object
        intel_npu::vm::NetworkMetadata& metadata   ///< [out] network metadata parsed from the blob
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Create MemRef handle
/// @details dimsCount 0 creates a rank-0 MemRef. It describes one element and has no sizes or strides.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeCreateMemRef(int64_t dimsCount,                           ///< [in] value of tensor rank
                         npu_vm_runtime_mem_ref_handle_t* phMemRef);  ///< [out] handle of VM runtime MemRef object

///////////////////////////////////////////////////////////////////////////////
/// @brief Destroy MemRef handle
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeDestroyMemRef(npu_vm_runtime_mem_ref_handle_t hMemRef);  ///< [out] handle of VM runtime MemRef object

///////////////////////////////////////////////////////////////////////////////
/// @brief Set new value to MemRef
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeSetMemRef(npu_vm_runtime_mem_ref_handle_t hMemRef,  ///< [in] handle of VM runtime MemRef object
                      const void* basePtr,                      ///< [in] pointer to basePtr
                      const void* data,                         ///< [in] pointer to data
                      int64_t offset,                           ///< [in] offset in MemRef
                      int64_t* pSizes,                          ///< [in] pointer to tensor sizes
                      int64_t* pStrides,                        ///< [in] pointer to tensor strides
                      int64_t dimsCount);                       ///< [in] value of tensor rank

///////////////////////////////////////////////////////////////////////////////
/// @brief Read the values of a MemRef
/// @details pSizes and pStrides receive dimsCount values each. They may be null for a rank-0 MemRef, which has no sizes
/// or strides to copy out.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeParseMemRef(npu_vm_runtime_mem_ref_handle_t hMemRef,  ///< [in] handle of VM runtime MemRef object
                        const void** pBasePtr,                    ///< [out] pointer to basePtr
                        const void** pData,                       ///< [out] pointer to data
                        int64_t* pOffset,                         ///< [out] offset in MemRef
                        int64_t* pSizes,                          ///< [out] pointer to tensor sizes
                        int64_t* pStrides,                        ///< [out] pointer to tensor strides
                        int64_t* pDimsCount);                     ///< [out] value of tensor rank

///////////////////////////////////////////////////////////////////////////////
/// @brief Destroy an execution context. Other contexts on the same runtime may keep running.
/// @pre Wait for pending inference with npuVMRuntimeHostSync. No other thread may use this context during destruction.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeDestroyExecutionContext(
        npu_vm_runtime_execution_context_handle_t
                phExecutionHandle  ///< [in][release] handle of execution context object to destroy
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Version 1.1

///////////////////////////////////////////////////////////////////////////////
/// @brief Predict output shape params 2
typedef struct _npu_vm_runtime_predict_output_shape_params_t2 {
    npu_vm_runtime_mem_ref_handle_t* pInputs;
    uint32_t numOfInputs;
    npu_vm_runtime_mem_ref_handle_t* pOutputs;
    uint32_t numOfOutputs;
    npu_vm_runtime_execution_context_handle_t executionContext;
} npu_vm_runtime_predict_output_shape_params_t2;

///////////////////////////////////////////////////////////////////////////////
/// @brief Predict output shape based on input shape
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimePredictOutputShape2(
        npu_vm_runtime_handle_t hRuntime,                       ///< [in] handle of VM runtime object
        npu_vm_runtime_predict_output_shape_params_t2* pParams  ///< [in] pointer to predict output shape parameters
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Version 2.0

///////////////////////////////////////////////////////////////////////////////
/// @brief Runtime configuration descriptor type.
typedef uint64_t npu_vm_runtime_config_type_t;

/// @brief Runtime configuration descriptor value.
typedef uint64_t npu_vm_runtime_config_value_t;

///////////////////////////////////////////////////////////////////////////////
/// @brief Runtime configuration descriptor.
/// @details Each descriptor carries one typed uint64 value. pNext links additional
///          descriptors and is only valid for the duration of the API call. Descriptor
///          chains must be ordered by increasing type value during pNext traversal.
///          Unknown and invalid descriptor types must be ignored, but still participate
///          in numeric ordering. Runtime implementations may stop scanning once the
///          current descriptor type is greater than the requested type. Descriptor
///          types should be unique. If the same type appears more than once, the first
///          descriptor reached by pNext traversal takes precedence.
typedef struct _npu_vm_runtime_config_desc_t {
    npu_vm_runtime_config_type_t type;
    npu_vm_runtime_config_value_t value;
    const struct _npu_vm_runtime_config_desc_t* pNext;
} npu_vm_runtime_config_desc_t;

#define NPU_VM_RUNTIME_CONFIG_TYPE_INVALID 0ULL
#define NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY 2ULL
#define NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE 3ULL
#define NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS 4ULL

///////////////////////////////////////////////////////////////////////////////
/// @brief Init VM runtime instance with initial runtime configuration and return handle (v2.0)
/// @details Use this instead of npuVMRuntimeCreate when the VM runtime API version is 2.0 or later.
///          Runtime configuration descriptors provide initial runtime configuration for graph creation.
///          Shared command queue usage is selected by passing a non-null commandQueue handle
///          in v2 execution-context creation and execute parameters, not by a config descriptor.
///          Updated queue configuration can still be provided per call through npuVMRuntimeExecute2::pConfig.
///          As with npuVMRuntimeCreate, the handle borrows desc->pInput without copying it. Keep the buffer alive
///          until npuVMRuntimeDestroy.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeCreate2(
        const npu_vm_runtime_blob_desc_t* desc,  ///< [in] pointer to graph descriptor
        const npu_vm_runtime_config_desc_t*
                pConfig,                     ///< [in][optional] pointer to initial runtime configuration descriptors
        npu_vm_runtime_handle_t* phRuntime,  ///< [out] pointer to handle of VM runtime object created
        npu_vm_runtime_properties_t* pProperties  ///< [out] pointer to properties of the runtime
);

}  // extern "C"

///////////////////////////////////////////////////////////////////////////////
/// @brief Init VM runtime execution context with Level Zero objects (v2.0)
struct npu_vm_runtime_create_execution_context_params_t {
    /// @brief Context and device must belong to the same driver instance.
    std::shared_ptr<intel_npu::IContext> context;
    std::shared_ptr<intel_npu::IDevice> device;

    /// @brief Initial Level Zero command queue. Used by interpreter to create a fence for host synchronization.
    ///        Later npuVMRuntimeExecute2 calls may provide a different commandQueue.
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
};

///////////////////////////////////////////////////////////////////////////////
/// @brief Execute parameters for npuVMRuntimeExecute2
/// @details Plugin provides a shared Level Zero commandQueue.
///          The interpreter creates and owns all internal command lists
///          based on current pConfig descriptors, storing them inside executionContext.
///          pConfig provides current per-execute runtime configuration and is valid
///          only for this call. A non-null commandQueue provides the plugin-selected
///          shared command queue; a null commandQueue lets the runtime manage queue usage.
///          If commandQueue differs from the one currently stored in executionContext,
///          runtime updates queue-dependent internal objects as needed.
///          Plugin never creates or manages command lists directly in this path.
struct npu_vm_runtime_execute_params2_t {
    /// @brief Command queue for submitting command lists or configuring internal command lists.
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;

    /// @brief Runtime configuration descriptor chain.
    const npu_vm_runtime_config_desc_t* pConfig = nullptr;

    /// @brief Input tensor MemRef handles.
    npu_vm_runtime_mem_ref_handle_t* pInputs = nullptr;
    uint32_t numOfInputs = 0;

    /// @brief Output tensor MemRef handles.
    npu_vm_runtime_mem_ref_handle_t* pOutputs = nullptr;
    uint32_t numOfOutputs = 0;

    /// @brief Execution context. Interpreter stores its command lists created in vm_runtime here
    ///        and reuses them across Execute2 calls.
    npu_vm_runtime_execution_context_handle_t executionContext = nullptr;
};

extern "C" {

///////////////////////////////////////////////////////////////////////////////
/// @brief Create an execution context (v2.0)
/// @details The first successful call binds hRuntime to the context and device objects.
///          Subsequent calls with a different context or device return
///          NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE without modifying state.
///          Binding and internal queue creation commit only on success, so
///          after failure callers may retry or destroy hRuntime. On device/context
///          loss, destroy all execution contexts and hRuntime, then recreate hRuntime.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeCreateExecutionContext2(
        npu_vm_runtime_handle_t hRuntime,  ///< [in] handle of VM runtime object
        npu_vm_runtime_create_execution_context_params_t*
                pParams,  ///< [in] pointer to execution context creation parameters
        npu_vm_runtime_execution_context_handle_t*
                phExecutionHandle  ///< [out] pointer to handle of VM runtime execution context created
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Execute VM runtime (v2.0)
/// @details Replaces the removed npuVMRuntimeExecute + npuVMRuntimeUpdateMutableCommandList.
///          On the first call per executionContext, interpreter lazily creates
///          its internal command list based on pConfig descriptors and stores it in
///          executionContext.
///
/// @note Do not overlap calls on the same execution context. Wait for npuVMRuntimeHostSync to succeed
///       before reusing the context or rebinding its queue.
///       Different contexts on the same runtime may run concurrently with separate parameters, MemRefs
///       and writable buffers. Do not change a queue's workload type while another context is using it.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeExecute2(
        npu_vm_runtime_handle_t hRuntime,          ///< [in] handle of VM runtime object
        npu_vm_runtime_execute_params2_t* pParams  ///< [in] pointer to v2 execution parameters
);

///////////////////////////////////////////////////////////////////////////////
/// @brief Block host until the inference associated with pParams completes (v2.0)
/// @details The interpreter internally calls zeEventHostSynchronize or
///          zeFenceHostSynchronize depending on which primitive is stored in
///          pParams->executionContext. Other pParams fields are ignored by this call.
///          Read outputs only after this call succeeds.
/// @pre Call after npuVMRuntimeExecute2 succeeds. Do not use this context concurrently.
NPU_VM_RUNTIME_APIEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeHostSync(
        npu_vm_runtime_handle_t hRuntime,          ///< [in] handle of VM runtime object
        npu_vm_runtime_execute_params2_t* pParams  ///< [in] pointer to v2 execution parameters
);

}  // extern "C"
