// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "inverse.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <utility>
#include <vector>

#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/inverse.hpp"
#include "shape_inference/shape_inference_cpu.hpp"

namespace ov::intel_cpu::node {

namespace {

// Starting a parallel region costs more than processing a matrix smaller than this
constexpr size_t PARALLEL_SIDE_THRESHOLD = 128;
constexpr size_t COLUMNS_BLOCK = 32;

// Runs sequentially when cpu_parallel is nullptr
template <typename F>
void for_each_index(const CpuParallel* cpu_parallel, size_t count, const F& func) {
    if (cpu_parallel) {
        cpu_parallel->parallel_for(count, func);
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        func(i);
    }
}

}  // namespace

Inverse::Inverse(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }

    auto inverse_op = as_type_ptr<op::v14::Inverse>(op);
    m_adjoint = inverse_op->get_adjoint();

    constant = ConstantType::StrictNoConst;

    m_const_input = is_type<op::v0::Constant>(op->get_input_node_ptr(INPUT_PORT));
}

bool Inverse::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        if (op->get_type_info() != op::v14::Inverse::get_type_info_static()) {
            errorMessage = "Only Inverse operation from the opset14 is supported by the CPU plugin.";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

void Inverse::getSupportedDescriptors() {
    CPU_NODE_ASSERT(getParentEdges().size() == 1, "has incorrect number of input edges.");
    CPU_NODE_ASSERT(!getChildEdges().empty(), "has incorrect number of output edges.");
}

void Inverse::initSupportedPrimitiveDescriptors() {
    m_input_precision = getOriginalInputPrecisionAtPort(INPUT_PORT);
    if (m_input_precision != ov::element::f32) {
        m_input_precision = ov::element::f32;
    }

    addSupportedPrimDesc({{LayoutType::ncsp, m_input_precision, m_const_input}},
                         {{LayoutType::ncsp, m_input_precision}},
                         ref_any);
}

void Inverse::prepareParams() {
    const auto& input_shape = getParentEdgeAt(INPUT_PORT)->getMemory().getStaticDims();

    CPU_NODE_ASSERT(input_shape.size() >= 2,
                    "has incompatible 'data' shape ",
                    PartialShape(input_shape),
                    ". Only tensors of rank at least 2 are allowed.");

    m_side = input_shape.back();
    m_side_squared = m_side * m_side;
    m_batches_count = 1;

    for (size_t i = 0; i < input_shape.size() - 2; ++i) {
        m_batches_count = m_batches_count * input_shape[i];
    }
}

bool Inverse::created() const {
    return getType() == Type::Inverse;
}

void Inverse::execute([[maybe_unused]] const dnnl::stream& strm) {
    inverse();
}

void Inverse::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

void Inverse::inverse() {
    const auto* data = getSrcDataAtPortAs<const float>(INPUT_PORT);
    auto* output = getDstDataAtPortAs<float>(OUTPUT_PORT);

    // Threads work either on different matrices or inside of a matrix, never both, to avoid nested parallel regions
    const auto cpu_parallel = context->getCpuParallel();
    const auto threads_count = static_cast<size_t>(cpu_parallel->get_num_worker_threads());
    const bool split_matrix = m_side >= PARALLEL_SIDE_THRESHOLD && m_batches_count < threads_count;

    const auto* matrix_parallel = split_matrix ? cpu_parallel.get() : nullptr;

    const auto process_batches = [&](size_t start, size_t end) {
        std::vector<float> LU(m_side_squared);
        std::vector<size_t> P(m_side);
        for (size_t b = start; b < end; ++b) {
            lu_decomposition(data + b * m_side_squared, LU, P, matrix_parallel);
            lu_solve(output + b * m_side_squared, LU, P, matrix_parallel);
        }
    };

    if (split_matrix) {
        process_batches(0, m_batches_count);
        return;
    }

    parallel_nt(static_cast<int>(std::min(m_batches_count, threads_count)), [&](const int ithr, const int nthr) {
        size_t start = 0;
        size_t end = 0;
        splitter(m_batches_count, nthr, ithr, start, end);
        if (start < end) {
            process_batches(start, end);
        }
    });
}

void Inverse::lu_decomposition(const float* data,
                               std::vector<float>& LU,
                               std::vector<size_t>& P,
                               const CpuParallel* cpu_parallel) const {
    // L (unit diagonal is implied) and U share one buffer
    if (!m_adjoint) {
        std::copy_n(data, m_side_squared, LU.begin());
    } else {
        for (size_t i = 0; i < m_side; ++i) {
            for (size_t j = 0; j < m_side; ++j) {
                LU[j * m_side + i] = data[i * m_side + j];
            }
        }
    }
    std::iota(P.begin(), P.end(), size_t{0});

    for (size_t k = 0; k + 1 < m_side; ++k) {
        // Partial Pivoting
        auto pivot_row = k;
        for (size_t i = k + 1; i < m_side; ++i) {
            if (std::abs(LU[i * m_side + k]) > std::abs(LU[pivot_row * m_side + k])) {
                pivot_row = i;
            }
        }

        float* k_row = LU.data() + k * m_side;
        if (pivot_row != k) {
            std::swap(P[k], P[pivot_row]);
            std::swap_ranges(k_row, k_row + m_side, LU.data() + pivot_row * m_side);
        }

        for_each_index(cpu_parallel, m_side - k - 1, [&](size_t i) {
            float* row = LU.data() + (i + k + 1) * m_side;
            const float factor = row[k] / k_row[k];
            row[k] = factor;
            for (size_t j = k + 1; j < m_side; ++j) {
                row[j] = row[j] - factor * k_row[j];
            }
        });
    }
}

void Inverse::lu_solve(float* output,
                       const std::vector<float>& LU,
                       const std::vector<size_t>& P,
                       const CpuParallel* cpu_parallel) const {
    // Right-hand sides are solved together in independent blocks of columns, which keeps memory accesses contiguous
    const size_t blocks_count = (m_side + COLUMNS_BLOCK - 1) / COLUMNS_BLOCK;

    for_each_index(cpu_parallel, blocks_count, [&](size_t block_idx) {
        const size_t begin = block_idx * COLUMNS_BLOCK;
        const size_t end = std::min(begin + COLUMNS_BLOCK, m_side);

        // Forward substitution: Ly = Pb
        for (size_t i = 0; i < m_side; ++i) {
            float* y = output + i * m_side;
            std::fill(y + begin, y + end, 0.0F);
            if (P[i] >= begin && P[i] < end) {
                y[P[i]] = 1.0F;
            }
            for (size_t j = 0; j < i; ++j) {
                const float factor = LU[i * m_side + j];
                const float* y_prev = output + j * m_side;
                for (size_t c = begin; c < end; ++c) {
                    y[c] = y[c] - factor * y_prev[c];
                }
            }
        }

        // Backward substitution: Ux = y
        for (size_t i = m_side; i-- > 0;) {
            float* x = output + i * m_side;
            for (size_t j = i + 1; j < m_side; ++j) {
                const float factor = LU[i * m_side + j];
                const float* x_next = output + j * m_side;
                for (size_t c = begin; c < end; ++c) {
                    x[c] = x[c] - factor * x_next[c];
                }
            }
            const float diagonal = LU[i * m_side + i];
            for (size_t c = begin; c < end; ++c) {
                x[c] = x[c] / diagonal;
            }
        }
    });
}

}  // namespace ov::intel_cpu::node
