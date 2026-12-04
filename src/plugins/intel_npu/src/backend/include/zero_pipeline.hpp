// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "intel_npu/common/igraph.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/runtime/profiling_info.hpp"
#include "zero_profiling.hpp"

namespace intel_npu {

// Index of the only tensor of an input that was not set with set_tensors
constexpr std::size_t SINGLE_TENSOR = 0;

/**
 * @brief What a pipeline needs to know about a tensor: where its memory is and how it is laid out.
 * @details The inference request makes it from its tensors, so the pipeline does not depend on the tensor classes.
 */
struct PipelineTensor {
    // Address of the data, in the memory the driver sees
    void* data = nullptr;
    // Size of the data in bytes
    std::size_t byteSize = 0;
    std::vector<std::size_t> shape;
    // Strides in elements, as the tensor reports them. Empty when they cannot be computed for the element type.
    std::vector<std::size_t> elementStrides;
    // Stride in bytes of the first dimension, 0 when the tensor has no strides
    std::size_t firstDimByteStride = 0;
    bool isContinuous = true;

    /**
     * @brief The strides have to be given to the driver: the tensor has them and it is not contiguous.
     */
    bool needsStrides() const {
        return !elementStrides.empty() && !isContinuous;
    }
};

/**
 * @brief What an inference request needs to run a model: set the arguments, push the work, wait for the result.
 * @details The level zero pipelines also share the context, the graph, the command queue and its sync objects.
 */
class IPipeline {
public:
    IPipeline(const std::shared_ptr<ZeroContext>& init_structs,
              const std::shared_ptr<IGraph>& graph,
              size_t batch_size,
              const Config& config,
              const char* logName);

    IPipeline(const IPipeline&) = delete;
    IPipeline& operator=(const IPipeline&) = delete;
    IPipeline(IPipeline&&) = delete;
    IPipeline& operator=(IPipeline&&) = delete;

    virtual void push() = 0;
    virtual void pull() = 0;
    virtual void reset() const = 0;

    /**
     * @param tensor The tensor that holds the memory of the argument
     * @param userTensor The tensor of the user, when its shape and strides are the ones to use
     */
    virtual void update_graph_arguments(uint32_t index,
                                        const PipelineTensor& tensor,
                                        const std::optional<PipelineTensor>& userTensor = std::nullopt) = 0;
    virtual void update_graph_arguments(uint32_t index,
                                        const PipelineTensor& tensor,
                                        size_t batch_index,
                                        const std::optional<PipelineTensor>& userTensor = std::nullopt) = 0;

    virtual std::vector<ov::ProfilingInfo> get_profiling_info() const = 0;

    /**
     * @brief Predicts the shapes of the outputs for the given inputs. A tensor that is not set falls back to the
     * maximum shape known by the graph. Only pipelines that run models with dynamic shapes can do it.
     */
    virtual std::vector<ov::Shape> predict_output_shapes(const std::vector<std::optional<PipelineTensor>>&,
                                                         const std::vector<std::optional<PipelineTensor>>&) {
        OPENVINO_THROW("predict_output_shapes is not supported by this pipeline");
    }

    virtual ~IPipeline() = default;

protected:
    std::shared_ptr<ZeroContext> _init_structs;
    std::shared_ptr<IGraph> _graph;
    const Config _config;

    /**
     * @brief Indicates how many command lists will be used inside the pipeline.
     * @details Leveraging multiple command lists implies distributing the input/output buffers accross the batch axis
     * between these lists.
     *
     * If batching is handled on compiler's side then a single command list shall be used, we don't do any
     * specific operation inside the plugin in this case.
     */
    size_t _batch_size;

    std::shared_ptr<CommandQueue> _command_queue = nullptr;
    std::vector<std::unique_ptr<Fence>> _fences;
    std::shared_ptr<EventPool> _event_pool;
    std::vector<std::shared_ptr<Event>> _events;
    bool _sync_output_with_fences = true;
    uint32_t _extension_version;
    bool _run_inferences_sequentially = false;
    const uint32_t _pipeline_unique_id_per_graph;

    Logger _logger;
};

class Pipeline final : public IPipeline {
public:
    Pipeline(const std::shared_ptr<ZeroContext>& init_structs,
             const std::shared_ptr<IGraph>& graph,
             const Config& config,
             const std::vector<std::vector<PipelineTensor>>& input_tensors,
             const std::vector<PipelineTensor>& output_tensors,
             size_t batch_size = 1);

    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    ~Pipeline() override = default;

    void push() override;
    void pull() override;
    void reset() const override;

    void update_graph_arguments(uint32_t index,
                                const PipelineTensor& tensor,
                                const std::optional<PipelineTensor>& userTensor = std::nullopt) override;
    void update_graph_arguments(uint32_t index,
                                const PipelineTensor& tensor,
                                size_t batch_index,
                                const std::optional<PipelineTensor>& userTensor = std::nullopt) override;

    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

private:
    void configure_profiling();

    std::unique_ptr<zeroProfiling::ProfilingQuery> _profiling_query;
    std::shared_ptr<zeroProfiling::NpuInferProfiling> _npu_profiling;
    std::vector<std::unique_ptr<CommandList>> _command_lists;
};

}  // namespace intel_npu
