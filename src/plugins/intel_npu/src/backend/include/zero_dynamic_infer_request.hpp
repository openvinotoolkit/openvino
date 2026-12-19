// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_npu/utils/zero/zero_utils.hpp"
#include "zero_dynamic_pipeline.hpp"
#include "zero_infer_request.hpp"

namespace intel_npu {

class ZeroDynamicInferRequest final : public ZeroInferRequest {
public:
    explicit ZeroDynamicInferRequest(const std::shared_ptr<ZeroInitStructsHolder>& initStructs,
                                     const std::shared_ptr<const ICompiledModel>& compiledModel,
                                     const Config& config);

    void infer_async() override;

protected:
    void create_pipeline_impl() override;

    // Base class's setup_pipeline() allocates outputs that are not yet allocated using this override, which
    // picks the shape already predicted by infer_async() (predict_output_shapes() runs before setup_pipeline()),
    // instead of the compiler's max shape.
    std::shared_ptr<ZeroTensor> allocate_tensor(
        const size_t index,
        const bool isInput,
        const std::optional<std::size_t>& batchSize = std::nullopt) const override;

    void sync_zero_tensor_with_graph(const ZeroInferRequest::FoundPort& foundPort,
                                     const ov::SoPtr<ov::ITensor>& tensor) override;
    void sync_zero_tensors_with_graph(const ZeroInferRequest::FoundPort& foundPort,
                                      const std::vector<ov::SoPtr<ov::ITensor>>& tensors,
                                      const std::optional<size_t>& batchSize = std::nullopt) override;

    // Overrides the base allocation-only implementation to also resize Level Zero output buffers to the
    // predicted shapes (merging the former update_tensor step) and refresh the graph arguments in one pass.
    void prepare_outputs() override;

    // Predicts the real output shapes via the lazily created VM execution context (independent of the pipeline).
    // Called from infer_async(), before setup_pipeline()/create_pipeline_impl(), so allocate_tensor() above can use
    // the predicted shape right away.
    void predict_output_shapes(std::vector<ov::Shape>& predictedShapes);
    void check_tensor_and_predicted_shapes(const std::vector<ov::Shape>& predictedShapes);

    bool _isTensorChanged = false;

private:
    npu_vm_runtime_execution_context_handle_t ensure_execution_context();

    // Allocates a default (zero-initialized) Level Zero buffer for every regular input that was left at its
    // default, i.e. never set via set_tensor()/set_tensors(). Must run before predict_output_shapes(), since that
    // call builds its input list from every port, including ones the user never set, and the VM runtime rejects a
    // null buffer for any of them. The base class's setup_pipeline() would otherwise allocate these lazily, but it
    // only runs afterwards, inside prepare_inputs(). Does not create the pipeline, and copies no data since there
    // is nothing to copy for a default input yet.
    void allocate_default_inputs();

    // Created on the first shape prediction, before the pipeline exists, and then handed over to the pipeline.
    std::shared_ptr<VMExecutionContext> _executionContext = std::make_shared<VMExecutionContext>();

    // Predicted output shapes for the current inference. Filled by predict_output_shapes(), consumed by
    // check_tensor_and_predicted_shapes() and prepare_outputs().
    std::vector<ov::Shape> _predictedShapes;
};

}  //  namespace intel_npu
