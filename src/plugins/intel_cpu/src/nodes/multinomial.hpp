// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "cpu_types.h"
#include "graph_context.h"
#include "node.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_factory.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::node {

class Multinomial : public Node {
public:
    Multinomial(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    void getSupportedDescriptors() override;
    void initSupportedPrimitiveDescriptors() override;

    [[nodiscard]] bool created() const override;

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;

    [[nodiscard]] bool needPrepareParams() const override;
    void prepareParams() override;

    void createPrimitive() override;

    [[nodiscard]] bool neverExecute() const override;
    [[nodiscard]] bool isExecutable() const override;
    void execute(const dnnl::stream& strm) override;
    void executeDynamicImpl(const dnnl::stream& strm) override;
    [[nodiscard]] bool canBeInPlace() const override {
        return false;
    }

protected:
    [[nodiscard]] bool needShapeInfer() const override;

private:
    /// Multinomial params
    bool m_with_replacement = false;
    bool m_log_probs = false;
    uint64_t m_global_seed = 0;
    uint64_t m_op_seed = 0;

    /// Shape inference
    static constexpr size_t PROBS_PORT = 0LU;
    static constexpr size_t NUM_SAMPLES_PORT = 1LU;
    static constexpr size_t OUTPUT_PORT = 0LU;
    bool m_const_inputs[2] = {false, false};
    bool m_const_batch = false;
    VectorDims m_output_shape;

    /// General algorithm variables
    ov::element::Type m_probs_precision;
    ov::element::Type m_num_samples_precision;
    ov::element::Type m_output_precision;

    size_t m_probs_count = 0;
    size_t m_batches_count = 0;
    size_t m_samples_count = 0;
    size_t m_samples_probs_count = 0;
    size_t m_input_elements_count = 0;
    size_t m_output_elements_count = 0;
    size_t m_batches_samples_probs_count = 0;

    ExecutorFactoryPtr<PhiloxUniformAttrs> m_philox_factory;
    ExecutorPtr m_philox_executor;
    MemoryArgs m_philox_memory;
    // uniform samples in [0, 1) of the probs precision
    MemoryPtr m_samples_memory;
    // Uniform samples in [0, 1)
    PhiloxScalar m_min_val = {};
    PhiloxScalar m_range_val = {};

    template <typename P>
    void execute_probs_type();

    template <typename P, typename O>
    void execute_convert_type();
};

}  // namespace ov::intel_cpu::node
