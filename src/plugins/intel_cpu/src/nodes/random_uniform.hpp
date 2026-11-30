// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <node.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <random>
#include <string>
#include <utility>

#include "cpu_types.h"
#include "graph_context.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_factory.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "nodes/kernels/x64/jit_kernel_base.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"

namespace ov::intel_cpu::node {

class RandomUniform : public Node {
public:
    union OutputType {
        double f64;
        float f32;
        float16 f16;
        bfloat16 bf16;
        int64_t i64;
        int32_t i32;
        uint32_t u32;
        uint16_t u16;
    };

    RandomUniform(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    void getSupportedDescriptors() override;

    void initSupportedPrimitiveDescriptors() override;

    [[nodiscard]] bool needPrepareParams() const override;

    void prepareParams() override;

    void execute(const dnnl::stream& strm) override;

    void executeDynamicImpl(const dnnl::stream& strm) override;

    [[nodiscard]] bool neverExecute() const override;
    [[nodiscard]] bool isExecutable() const override;

    void createPrimitive() override;

    [[nodiscard]] bool created() const override;

    [[nodiscard]] bool canBeInPlace() const override {
        return false;
    }

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;

    [[nodiscard]] std::string getPrimitiveDescriptorType() const override;

protected:
    [[nodiscard]] bool needShapeInfer() const override;

private:
    void evalRange();

    void initEdgeValues(OutputType& dst, const void* src, const element::Type& output_type);

    void prepareGeneratorKernel();

    enum PortIndex : uint8_t { SHAPE = 0, MIN_VAL, MAX_VAL };
    enum AlgorithmType : uint8_t { STL = 0, PHILOX, MERSENNE_TWISTER };

    bool m_const_inputs[3] = {false, false, false};

    ov::element::Type m_output_prc;
    uint64_t m_global_seed = 0LU;
    uint64_t m_op_seed = 0LU;

    VectorDims m_out_shape;
    uint64_t m_output_elements_count = 1LU;
    OutputType m_min_val = {};
    OutputType m_max_val = {};
    OutputType m_range_val = {};
    AlgorithmType m_algo = STL;

    /////////////////////////////////////////////////////////////////////////////////

    ///// PARALLELISM /////

    std::shared_ptr<kernel::JitKernelBase> m_jit_kernel;

    struct MersenneTwisterThreadParams {
        uint64_t src_start_idx = 0LU;
        uint64_t dst_start_idx = 0LU;
        uint64_t state_accesses_count = 0LU;
    };

    int32_t m_threads_num = 0;

    std::vector<MersenneTwisterThreadParams> m_mersenne_twister_thread_params;

    /////////////////////////////////////////////////////////////////////////////////

    ///// PHILOX /////

    ExecutorFactoryPtr<PhiloxUniformAttrs> m_philox_factory;
    ExecutorPtr m_philox_executor;
    MemoryArgs m_philox_memory;

    /////////////////////////////////////////////////////////////////////////////////

    ///// MERSENNE TWISTER /////

    // PyTorch reduces the execution time when generating 64-bit numbers when the range is below max value of uint32_t
    // To reduce variable use, value of 'true' denotes the case in which for every uint32_t a single random value is
    // generated for any dtype. Therefore, value of 'false' occurs only when dtype is int64 AND the range is above
    // uint32_t.
    bool m_mersenne_twister_optimization_enabled = true;

    int32_t m_uint_storage_capacity_per_thread = 1;

    void prepareMersenneTwisterParams();

    void computeMersenneTwister(void* out, size_t output_elements_count);

    /////////////////////////////////////////////////////////////////////////////////

    ///// STL /////

    std::default_random_engine m_generator;

    template <typename T, typename DISTR_TYPE>
    void generateData(DISTR_TYPE distribution, void* out, size_t work_amount);

    void computeStl(void* out, size_t work_amount);
};

}  // namespace ov::intel_cpu::node
