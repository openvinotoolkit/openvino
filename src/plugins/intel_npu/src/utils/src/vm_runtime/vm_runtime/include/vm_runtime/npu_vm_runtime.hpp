// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <level_zero/ze_api.h>
#include <ze_command_queue_npu_ext.h>

#include <cstdint>
#include <memory>
#include <optional>

#include "npu_bytecode_utils/network_description.hpp"
#include "npu_bytecode_utils/span.hpp"
#include "vm_runtime/mem_ref.hpp"
#include "ze_graph_ext.h"

namespace intel_npu::vm {

// Initial configuration passed when creating a VM runtime instance.
struct RuntimeConfig {
    ze_command_queue_priority_t queuePriority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_command_queue_workload_type_t workloadType = ZE_WORKLOAD_TYPE_DEFAULT;
    uint32_t queueOptions = 0;
};

// Optional per-execute queue configuration updates (applied when the runtime manages its internal command queue).
struct QueueConfigUpdate {
    std::optional<ze_command_queue_priority_t> queuePriority;
    std::optional<ze_command_queue_workload_type_t> workloadType;
};

// Level Zero handles passed when creating an execution context.
struct ExecutionContextConfig {
    ze_context_handle_t context = nullptr;
    ze_device_handle_t device = nullptr;
    // Non-null to use a plugin-managed shared command queue; nullptr to let the runtime manage internal queues.
    ze_command_queue_handle_t commandQueue = nullptr;
    ze_graph_dditable_ext_t* graphDdiTableExt = nullptr;
    ze_command_queue_npu_dditable_ext_t* commandQueueDdiTableExt = nullptr;
};

// Per-inference-request VM execution context interface implemented inside openvino_intel_npu_vm_runtime.
class IExecutionContext {
public:
    virtual ~IExecutionContext() = default;

    // Predicts output shapes from the input MemRefs and writes predicted sizes/strides into outputs.
    virtual void predictOutputShape(Span<MemRef> inputs, Span<MemRef> outputs) = 0;

    // Executes the model on the provided shared commandQueue (or the runtime's internal queue when nullptr).
    // On success after host code execution, resets dirty bits on all input and output MemRefs.
    virtual void execute(Span<MemRef> inputs,
                         Span<MemRef> outputs,
                         ze_command_queue_handle_t commandQueue = nullptr,
                         const QueueConfigUpdate& queueConfig = {}) = 0;

    // Blocks the host until the most recent inference submitted on this context completes.
    virtual void hostSync() = 0;
};

// Model-level VM runtime interface implemented inside openvino_intel_npu_vm_runtime.
// Owns the parsed bytecode module and any runtime-managed internal Level Zero command queues.
class IRuntime {
public:
    virtual ~IRuntime() = default;

    virtual const std::optional<NetworkMetadata>& metadata() const noexcept = 0;
    virtual uint32_t numSubGraphs() const noexcept = 0;
    virtual uint32_t numGraphArgs() const noexcept = 0;

    virtual std::shared_ptr<IExecutionContext> createExecutionContext(const ExecutionContextConfig& config) = 0;
};

// Single exported factory entry point resolved via dynamic loading (dlopen / LoadLibrary).
// Returning void with a shared_ptr out-parameter avoids MSVC C4190 under /WX while keeping
// the entire plugin-to-runtime contract in C++ virtual interfaces (same pattern as OV plugins).
// The blob buffer is borrowed for the lifetime of the returned IRuntime and must stay valid until it is destroyed.
using CreateRuntimeFn = void (*)(Span<const uint8_t> blob, const RuntimeConfig& config, std::shared_ptr<IRuntime>& out);
inline constexpr const char* CREATE_RUNTIME_SYMBOL = "create_npu_vm_runtime";

}  // namespace intel_npu::vm
