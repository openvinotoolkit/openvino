// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>

#include "intel_npu/utils/network_metadata.hpp"
#include "intel_npu/utils/vm/mem_ref_type.hpp"
#include "intel_npu/utils/vm/npu_vm_runtime_utils.hpp"
#include "zero_pipeline.hpp"

namespace intel_npu {

// VM runtime execution context owner. The handle is created lazily and shared between
// shape prediction (infer request) and execution (pipeline) so the same context is reused.
struct VMExecutionContext {
    npu_vm_runtime_execution_context_handle_t _handle = nullptr;
    // Shared queues the VM runtime may still hold a fence on. Released only after the handle is destroyed.
    std::vector<std::shared_ptr<CommandQueue>> _referencedCommandQueues;
    // The command queue descriptor that was actually in effect when the handle was created (and, in non-shared
    // queue mode, baked into the VM runtime's own internal command queue). A later DynamicPipeline must diff its
    // first push() against this value rather than the graph's current descriptor, since a priority/workload change
    // made after this context already existed (e.g. between a rejected first inference and the pipeline's
    // construction) would otherwise go undetected and never reach the already-created internal queue.
    std::optional<CommandQueueDesc> _appliedCommandQueueDesc;

    VMExecutionContext() = default;
    VMExecutionContext(const VMExecutionContext&) = delete;
    VMExecutionContext& operator=(const VMExecutionContext&) = delete;
    VMExecutionContext(VMExecutionContext&&) = delete;
    VMExecutionContext& operator=(VMExecutionContext&&) = delete;
    ~VMExecutionContext();

    // commandQueue is nullptr when the VM runtime owns its internal queue (shared common queue disabled).
    // commandQueueDesc is the descriptor that is actually applied when this call creates the handle; it is recorded
    // and has no effect on calls that find the handle already created (see appliedCommandQueueDesc()).
    npu_vm_runtime_execution_context_handle_t ensure(npu_vm_runtime_handle_t vmRuntime,
                                                     ze_context_handle_t ctx,
                                                     ze_device_handle_t device,
                                                     const std::shared_ptr<CommandQueue>& commandQueue,
                                                     const CommandQueueDesc& commandQueueDesc,
                                                     ze_graph_dditable_ext_t* graphDdiTableExt,
                                                     ze_command_queue_npu_dditable_ext_t* queueDdiTableExt);
    npu_vm_runtime_execution_context_handle_t handle() const {
        return _handle;
    }
    // Valid once the handle has been created (i.e. after the first ensure() call).
    const std::optional<CommandQueueDesc>& appliedCommandQueueDesc() const {
        return _appliedCommandQueueDesc;
    }
};

struct DynamicArguments {
    std::vector<MemRefType> _inputsMemRef;
    std::vector<MemRefType> _outputsMemRef;
    // These handles need be stored to ensure the memory they reference remains valid when we call HostSync function
    std::vector<npu_vm_runtime_mem_ref_handle_t> _inputMemRefHandles;
    std::vector<npu_vm_runtime_mem_ref_handle_t> _outputMemRefHandles;
    npu_vm_runtime_execute_params2_t _executeParams2 = {};

    DynamicArguments() = default;
    DynamicArguments(const DynamicArguments&) = delete;
    DynamicArguments& operator=(const DynamicArguments&) = delete;
    DynamicArguments(DynamicArguments&&) = delete;
    DynamicArguments& operator=(DynamicArguments&&) = delete;
    ~DynamicArguments() = default;

    void setArgumentProperties(uint32_t argi,
                               const void* argv,
                               const ov::Shape& shapes,
                               const std::vector<size_t>& strides);
};

class DynamicPipeline final : public IPipeline {
    struct PipelinedCommandLists {
        std::shared_ptr<DynamicArguments> _arguments = std::make_shared<DynamicArguments>();

        PipelinedCommandLists() = default;

        // Use metadata to initialize, which will later be updated again by setArgumentProperties
        void initArguments(const NetworkMetadata& metadata) {
            _arguments->_inputsMemRef.resize(metadata.inputs.size());
            auto& inputs = _arguments->_inputsMemRef;
            for (size_t i = 0; i < inputs.size(); ++i) {
                // Use size as placeholder of stride
                // For now, only considering the usage and subsequent comparison of shape, and strides
                const auto& shape = metadata.inputs[i].shapeFromCompiler.get_shape();
                inputs[i].setSize(shape);
                inputs[i].updateStride();
            }

            _arguments->_outputsMemRef.resize(metadata.outputs.size());
            auto& outputs = _arguments->_outputsMemRef;
            for (size_t i = 0; i < outputs.size(); ++i) {
                const auto& shape = metadata.outputs[i].shapeFromCompiler.get_shape();
                outputs[i].setSize(shape);
                outputs[i].updateStride();
            }
        }

        DynamicArguments& getArguments() {
            return *_arguments;
        }

        void updateMutableCommandList(uint32_t arg_index,
                                      const void* arg_value,
                                      const ov::Strides& strides,
                                      const ov::Shape& shapes) {
            // The strides are already divided by element size
            if (arg_index < _arguments->_inputsMemRef.size()) {
                _arguments->_inputsMemRef[arg_index].setArg(arg_value);
                _arguments->_inputsMemRef[arg_index].setSize(shapes);
                _arguments->_inputsMemRef[arg_index].setStrides(strides);
            } else {
                size_t output_index = static_cast<size_t>(arg_index) - _arguments->_inputsMemRef.size();
                if (output_index < _arguments->_outputsMemRef.size()) {
                    _arguments->_outputsMemRef[output_index].setArg(arg_value);
                    _arguments->_outputsMemRef[output_index].setSize(shapes);
                    _arguments->_outputsMemRef[output_index].setStrides(strides);
                }
            }
        }
    };

public:
    DynamicPipeline(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                    const std::shared_ptr<IGraph>& graph,
                    const Config& config,
                    const std::vector<std::vector<std::shared_ptr<ZeroTensor>>>& input_tensors,
                    const std::vector<std::shared_ptr<ZeroTensor>>& output_tensors,
                    std::shared_ptr<VMExecutionContext> executionContext);

    DynamicPipeline(const DynamicPipeline&) = delete;
    DynamicPipeline& operator=(const DynamicPipeline&) = delete;
    ~DynamicPipeline() override = default;

    void push() override;
    void pull() override;
    void reset() const override;
    void update_graph_arguments(uint32_t index,
                                const std::shared_ptr<ZeroTensor>& tensor,
                                const std::shared_ptr<ov::ITensor>& userTensor = nullptr) override;
    void update_graph_arguments(uint32_t index,
                                const std::shared_ptr<ZeroTensor>& tensor,
                                size_t batch_index,
                                const std::shared_ptr<ov::ITensor>& userTensor = nullptr) override;

    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

private:
    void execute_vm_runtime(npu_vm_runtime_handle_t vmRuntime,
                            DynamicArguments& args,
                            ze_command_queue_handle_t commandQueue,
                            const npu_vm_runtime_config_desc_t* pConfig);
    const npu_vm_runtime_config_desc_t* update_runtime_config(const CommandQueueDesc& previousCommandQueueDesc,
                                                              const CommandQueueDesc& currentCommandQueueDesc);

    // VM execution context shared with the infer request, which may create it before this pipeline exists.
    std::shared_ptr<VMExecutionContext> _executionContext;
    npu_vm_runtime_version_t _apiVersion = NPU_VM_RUNTIME_VERSION_2_0;
    NpuVMRuntimeConfigChain _runtimeConfigChain;
    CommandQueueDesc _runtime_config_command_queue_desc;
    bool _runtime_config_command_queue_desc_valid = false;
    std::unique_ptr<PipelinedCommandLists> _command_list_group;
};

// Predicts VM runtime output shapes for the given input/output tensors. A nullptr tensor entry falls back to the
// metadata max shape. Pass the execution context owned by the ZeroDynamicInferRequest (created lazily, before the
// pipeline exists, and later handed over to it), so the VM reuses it.
std::vector<ov::Shape> predict_vm_output_shapes(npu_vm_runtime_handle_t vmRuntime,
                                                npu_vm_runtime_execution_context_handle_t executionContext,
                                                const NetworkMetadata& metadata,
                                                const std::vector<std::shared_ptr<ov::ITensor>>& inputTensors,
                                                const std::vector<std::shared_ptr<ov::ITensor>>& outputTensors,
                                                const Logger& logger);

}  // namespace intel_npu
