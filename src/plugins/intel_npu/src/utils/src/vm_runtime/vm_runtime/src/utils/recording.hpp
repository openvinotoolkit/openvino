#pragma once

#include "npu_bytecode_utils/logger.hpp"
#include "parameters.hpp"
#include "vm_runtime/virtual_machine.h"

namespace intel_npu::vm {
inline bool recordingRequired(bool reusable, const npu_vm_runtime_execute_params2_t& params) {
    const auto dirty = [](auto handles, uint32_t count) {
        for (uint32_t index = 0; handles && index < count; ++index) {
            const auto* descriptor = reinterpret_cast<const MemRef*>(handles[index]);
            if (descriptor && descriptor->dirtyFlags != static_cast<uint32_t>(MemRef::DirtyFlag::NONE)) {
                return true;
            }
        }
        return false;
    };
    return !reusable || dirty(params.pInputs, params.numOfInputs) || dirty(params.pOutputs, params.numOfOutputs);
}

template <typename Reset, typename Record, typename Replay>
npu_vm_runtime_result_t executeCommandLists(npu_vm_runtime_execute_params2_t& params, bool recording, bool internalQueue,
                                            Reset reset, Record record, Replay replay) {
    auto result = NPU_VM_RUNTIME_RESULT_SUCCESS;
    if (recording) {
        if (reset() != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Failed to reset engine state before inference");
            result = NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        } else if (record() != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Inference failed for the given parameters");
            result = NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
    } else if (replay() != NPU_VM_SUCCESS) {
        NPU_VM_LOG_ERROR("Failed to submit recorded command lists for the given parameters");
        result = NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    if (internalQueue) {
        params.commandQueue = nullptr;
    }
    if (recording && result == NPU_VM_RUNTIME_RESULT_SUCCESS) {
        for (uint32_t index = 0; index < params.numOfInputs; ++index) {
            reinterpret_cast<MemRef*>(params.pInputs[index])->resetDirtyBits();
        }
        for (uint32_t index = 0; index < params.numOfOutputs; ++index) {
            reinterpret_cast<MemRef*>(params.pOutputs[index])->resetDirtyBits();
        }
    }
    return result;
}
}  // namespace intel_npu::vm