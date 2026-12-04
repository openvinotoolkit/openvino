// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_npu/common/icompiled_model.hpp"
#include "intel_npu/common/igraph.hpp"
#include "intel_npu/utils/network_metadata.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "npu_tensor.hpp"
#include "openvino/runtime/iinfer_request.hpp"
#include "zero_pipeline.hpp"

namespace intel_npu {

constexpr bool INPUT = true;
constexpr bool OUTPUT = false;

std::optional<size_t> determine_dynamic_batch_size(const IODescriptor& desc,
                                                   const ov::PartialShape& ioShape,
                                                   const std::shared_ptr<ov::ITensor>& tensor,
                                                   const std::optional<size_t> batchSize);

/**
 * @brief What the pipeline needs to know about a tensor: its memory (the memory handle for a remote tensor) and its layout.
 * @param withData Leave the address out when only the shape and the strides of the tensor are of interest.
 */
PipelineTensor make_pipeline_tensor(const std::shared_ptr<ov::ITensor>& tensor, bool withData = true);
/**
 * @brief The same, nothing for a tensor that is not there.
 */
std::optional<PipelineTensor> make_optional_pipeline_tensor(const std::shared_ptr<ov::ITensor>& tensor);

class NpuInferRequest : public ov::IInferRequest {
public:
    explicit NpuInferRequest(const std::shared_ptr<ZeroContext>& initStructs,
                             const std::shared_ptr<const ICompiledModel>& compiledModel,
                             const Config& config);

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    std::vector<ov::SoPtr<ov::ITensor>> get_tensors(const ov::Output<const ov::Node>& port) const override;
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override;
    void set_tensors(const ov::Output<const ov::Node>& port,
                     const std::vector<ov::SoPtr<ov::ITensor>>& tensors) override;

    void infer() override;
    virtual void infer_async();
    virtual void get_result();

    const std::vector<ov::Output<const ov::Node>>& get_inputs() const override;
    const std::vector<ov::Output<const ov::Node>>& get_outputs() const override;

    const std::shared_ptr<const ov::ICompiledModel>& get_compiled_model() const override;

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;

protected:
    /**
     * @see ov::ISyncInferRequest
     */
    struct FoundPort {
        size_t idx;
        enum class Type { NOT_FOUND = 0, INPUT, OUTPUT } type;

        bool found() const {
            return type != Type::NOT_FOUND;
        }
        bool is_input() const {
            return type == Type::INPUT;
        }
        bool is_output() const {
            return !is_input();
        }
    };

    /**
     * @brief Finds input or output port
     * @return structure which contains index of Input/Output or report that port wasn't found
     * @see ov::ISyncInferRequest
     */
    NpuInferRequest::FoundPort find_port(const ov::Output<const ov::Node>& port) const;

    void setup_pipeline();
    virtual void create_pipeline_impl();
    // The tensors of the request as the pipeline wants them: their memory and their layout
    std::vector<std::vector<PipelineTensor>> get_pipeline_input_tensors() const;
    std::vector<PipelineTensor> get_pipeline_output_tensors() const;

    /**
     * @brief Allocates a tensor on host and stores the reference inside multiple attributes.
     * @param index The index which the allocated tensor shall use.
     * @param isInput Determines the containers in which the newly allocated tensors will be stored.
     * @param batchSize If provided, the value of the shape on the 0th axis is overridden with this value.
     * @return Pointer towards the allocated tensor
     */
    virtual std::shared_ptr<NpuTensor> allocate_tensor(
        const size_t index,
        const bool isInput,
        const std::optional<std::size_t>& batchSize = std::nullopt) const;

    void initialize_states();
    void add_state(const IODescriptor& descriptor, size_t tensorIndex) const;

    void update_pipeline_if_memory_changed();
    void update_states_if_memory_changed();

    virtual void sync_zero_tensor_with_graph(const NpuInferRequest::FoundPort& foundPort,
                                             const ov::SoPtr<ov::ITensor>& tensor);
    virtual void sync_zero_tensors_with_graph(const NpuInferRequest::FoundPort& foundPort,
                                              const std::vector<ov::SoPtr<ov::ITensor>>& tensors,
                                              const std::optional<size_t>& batchSize = std::nullopt);

    /**
     * @brief Updates the batch size of this request based on the batch size candidate deduced from a user tensor.
     * Sets the "batch changed" flag if a new pipeline needs to be created; the flag is only cleared once the pipeline
     * is rebuilt. It does not check that the other inputs have the same batch size: that is validated when running.
     *
     * @param batchSizeCandidate Batch size deduced from the new tensor(s)
     * @param tensorSizeChanged Whether the new tensor(s) have a different size than the previous ones
     */
    void update_dynamic_batch_size(const size_t batchSizeCandidate, const bool tensorSizeChanged);

    /**
     * @brief Called before running. The inputs decide the batch size of the request, so this:
     * 1. Throws if the inputs with a dynamic batch do not have the same batch size.
     * 2. Reconciles the batch size of the request with the one of the inputs.
     * 3. Syncs (through set_tensor) the inputs that were reshaped, or whose Level Zero tensor has another batch size,
     *    since the last set_tensor call.
     */
    void update_batch_size_from_user_inputs();

    /**
     * @brief Checks that the Level Zero tensor of an input (if any) already has the given batch size. Inputs with a
     * related shape tensor are always considered matching, since their Level Zero tensor is kept at the max shape.
     *
     * @param inputIndex Index of the input
     * @param batchSize Batch size the Level Zero tensor is expected to have
     */
    bool is_level_zero_input_batch_matching(size_t inputIndex, size_t batchSize) const;

    /**
     * @brief Checks that the output tensors set by the user have the batch size decided by the inputs. Outputs never
     * decide the batch size, they are only validated against it. Throws if one of them does not match.
     */
    void validate_output_batch_sizes() const;

    /**
     * @brief Synchronizes the output tensors set by the user that were reshaped (e.g. shrunk to the batch size of the
     * inputs after being rejected by validate_output_batch_sizes) without being set again. Their Level Zero tensor and
     * the arguments of the pipeline would otherwise keep using the previous shape. Must be called after
     * validate_output_batch_sizes.
     */
    void sync_reshaped_user_outputs();

    virtual void prepare_inputs();
    virtual void prepare_outputs();

    /**
     * @brief Basic checks for input/output tensor
     *
     * @param port Input/Output port
     * @param tensor Input/Output tensor
     */
    void check_tensor(const ov::Output<const ov::Node>& port,
                      const ov::SoPtr<ov::ITensor>& tensor,
                      const bool supportStrides) const;

    /**
     * @brief Basic checks for input tensors
     *
     * @param port Input port
     * @param tensors Input tensors
     */
    void check_batched_tensors(const ov::Output<const ov::Node>& port,
                               const std::vector<ov::SoPtr<ov::ITensor>>& tensors,
                               const bool supportStrides) const;

    bool is_batched_input(size_t idx) const;

    /**
     * @brief Check that all tensors are valid. Throws an exception if it's not.
     */
    void check_tensors() const override;

    ov::SoPtr<ov::ITensor>& get_user_input(size_t index) const;
    std::vector<ov::SoPtr<ov::ITensor>>& get_user_inputs(size_t index) const;

    std::shared_ptr<NpuTensor>& get_level_zero_input(size_t index, size_t tensorNo = 0) const;
    std::vector<std::shared_ptr<NpuTensor>>& get_level_zero_inputs(size_t index) const;

    /**
     * @brief Gives the pipeline the memory of an argument, and optionally the tensor of the user whose shape and
     * strides are the ones to use.
     */
    void update_pipeline_arguments(uint32_t index,
                                   const std::shared_ptr<NpuTensor>& levelZeroTensor,
                                   const std::shared_ptr<ov::ITensor>& userTensor = nullptr);
    void update_pipeline_arguments(uint32_t index,
                                   const std::shared_ptr<NpuTensor>& levelZeroTensor,
                                   size_t batchIndex,
                                   const std::shared_ptr<ov::ITensor>& userTensor = nullptr);

    void check_network_precision(const ov::element::Type_t precision) const;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

    const std::shared_ptr<ZeroContext> _initStructs;

    // This is intel_npu::ICompiledModel pointer, but need to use OV base class because
    // ov::IInferRequest::get_compiled_model returns a reference to shared_ptr!
    std::shared_ptr<const ov::ICompiledModel> _compiledModel;

    const std::shared_ptr<IGraph> _graph;
    NetworkMetadata _metadata;
    const Config _config;

    // In case set_tensors is called, we receive a vector with N tensors otherwise only 1 tensor is needed
    mutable std::vector<std::vector<ov::SoPtr<ov::ITensor>>> _userInputTensors;
    mutable std::vector<ov::SoPtr<ov::ITensor>> _userOutputTensors;

    mutable std::vector<ov::SoPtr<ov::IVariableState>> _variableStates;

    // A copy of each tensor is needed to maintain the original L0 memory allocation in case the user provides another
    // memory area for the tensor.
    mutable std::vector<std::vector<std::shared_ptr<NpuTensor>>> _levelZeroInputTensors;
    mutable std::vector<std::shared_ptr<NpuTensor>> _levelZeroOutputTensors;

    std::unique_ptr<IPipeline> _pipeline;
    bool _pipelineIsCreated = false;
    bool _dynamicBatchValueChanged = false;
    // Batch size this request works with. It is per request on purpose: the graph is shared by all the requests of a
    // compiled model, so the graph batch size cannot be updated by one request without affecting the others. The
    // initial value is the one reported by the graph (e.g. the batch detected while compiling the model).
    std::optional<size_t> _batchSize;
    // Indices of the inputs that have a dynamic batch size (empty for dynamic graphs)
    std::vector<size_t> _dynamicBatchInputs;
    // Indices of the outputs that follow the batch size of the inputs (empty for dynamic graphs)
    std::vector<size_t> _dynamicBatchOutputs;

    Logger _logger;

    /**
     * @see ov::ISyncInferRequest
     */
    mutable std::unordered_map<size_t, NpuInferRequest::FoundPort> _cachedPorts;

    /**
     * @see ov::ISyncInferRequest
     */
    mutable std::mutex _cacheMutex;
};

}  //  namespace intel_npu
