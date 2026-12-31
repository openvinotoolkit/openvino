// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "philox_uniform_executor_base.hpp"

#include <cstdint>
#include <random>
#include <utility>

#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

namespace {

// Output elements number threshold to execute on one thread.
constexpr uint64_t PHILOX_PARALLEL_EXECUTION_THRESHOLD = 1000LU;

// Determines how many sequence elements of RNG sequence are skipped between runs.
// 256 is chosen for parity with Tensorflow.
constexpr uint64_t SKIP_CONST = 256LU;

// Philox algorithm returns 4 elements of RNG sequence per each invocation
constexpr uint64_t PHILOX_GROUP_SIZE = 4LU;

}  // namespace

bool PhiloxUniformExecutorBase::supports(const PhiloxUniformConfig& config) {
    return any_of(config.descs.at(ARG_PHILOX_OUT)->getPrecision(),
                  ov::element::f32,
                  ov::element::f16,
                  ov::element::bf16,
                  ov::element::i32,
                  ov::element::i64);
}

PhiloxUniformExecutorBase::PhiloxUniformExecutorBase(const PhiloxUniformAttrs& attrs,
                                                     const MemoryArgs& memory,
                                                     ExecutorContext::CPtr context)
    : m_context(std::move(context)),
      m_out_prc(memory.at(ARG_PHILOX_OUT)->getPrecision()),
      m_global_seed(attrs.global_seed),
      m_op_seed(attrs.op_seed),
      m_continue_sequence(attrs.continue_sequence) {
    // When both seed values are equal to zero the generated sequence should be non-deterministic.
    if (all_of(0LU, m_global_seed, m_op_seed)) {
        m_global_seed = std::random_device{}();
    }
}

bool PhiloxUniformExecutorBase::update(const MemoryArgs& memory) {
    m_output_elements_count = memory.at(ARG_PHILOX_OUT)->getShape().getElementsCount();
    m_skip_count = m_output_elements_count * SKIP_CONST;

    if (m_output_elements_count < PHILOX_PARALLEL_EXECUTION_THRESHOLD) {
        m_threads_num = 1;
    } else {
        m_threads_num = m_context->getCpuParallel()->get_num_worker_threads();
    }
    m_thread_params.resize(m_threads_num);

    const auto block_elements = blockElements();
    parallel_nt(m_threads_num, [&](const int ithr, const int nthr) {
        auto& params = m_thread_params[ithr];

        const auto blocks_num = (m_output_elements_count + block_elements - 1) / block_elements;
        const auto blocks_per_thr = (blocks_num + nthr - 1) / nthr;

        uint64_t start = ithr * blocks_per_thr * block_elements;
        uint64_t end = (ithr + 1) * blocks_per_thr * block_elements;

        if (end > m_output_elements_count) {
            end = m_output_elements_count;
        }
        if (start > end) {
            start = end;
        }
        params.work_amount = end - start;
        params.n_shift = start / PHILOX_GROUP_SIZE;
        params.dst_shift = start * m_out_prc.size();
        params.step = m_out_prc.size() > 4 ? 2 : 4;
    });
    return true;
}

void PhiloxUniformExecutorBase::execute(const MemoryArgs& memory) {
    const auto* min = memory.at(ARG_PHILOX_MIN)->getData();
    const auto* range = memory.at(ARG_PHILOX_RANGE)->getData();
    auto* dst = static_cast<uint8_t*>(memory.at(ARG_PHILOX_OUT)->getData());

    const auto start_state = m_continue_sequence ? m_state : std::pair<uint64_t, uint64_t>{0LU, 0LU};
    uint64_t n_state = start_state.first;
    uint64_t counter_state = start_state.second;
    const uint64_t counter = counter_state > 0 ? counter_state : m_op_seed;

    parallel_nt(m_threads_num, [&](const int ithr, [[maybe_unused]] const int nthr) {
        const auto& params = m_thread_params[ithr];
        if (params.work_amount == 0LU) {
            return;
        }
        generate(ithr, params, dst + params.dst_shift, min, range, n_state + params.n_shift, counter);
    });

    // Calculate counter values for next run.
    n_state += m_skip_count;
    if (n_state < m_skip_count) {
        counter_state++;
    }
    if (m_continue_sequence) {
        m_state = {n_state, counter_state};
    }
}

}  // namespace ov::intel_cpu
