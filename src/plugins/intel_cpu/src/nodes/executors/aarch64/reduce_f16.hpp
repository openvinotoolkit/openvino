// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <oneapi/dnnl/dnnl.hpp>
#include <vector>

#include "cpu_memory.h"
#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/reduce.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/float16.hpp"

namespace ov::intel_cpu {

// A reduction over one run of axes that are adjacent in memory, as a dense [outer, reduced, inner] tensor reduced to
// a dense [outer, inner] tensor.
struct ReduceF16Dims {
    size_t outer = 1;
    size_t reduced = 1;
    size_t inner = 1;
};

// Merges the reduced axes into ReduceF16Dims. srcDims and dstDims are the static dims, or the upper bounds of dynamic
// dims, of the source and destination; srcOrder and dstOrder are the orders of their dense blocked layouts. Axes of
// size 1 take no room in memory and are skipped. Returns false when the reduced axes do not form one run in the memory
// order of the source, or when the destination does not keep the order of the non-reduced axes of the source: the
// kernel addresses the source as [outer, reduced, inner] and the destination as [outer, inner].
bool mergeReduceF16Axes(const VectorDims& srcDims,
                        const VectorDims& srcOrder,
                        const VectorDims& dstDims,
                        const VectorDims& dstOrder,
                        const std::vector<int>& axes,
                        bool keepDims,
                        ReduceF16Dims& dims);

// Number of contiguous slices of the reduced axis that are reduced in parallel (1: each output is reduced by one task).
size_t reduceF16RowChunks(const ReduceF16Dims& dims, size_t threads);

// Number of floats of the `partials` buffer of reduceF16: 0 when rowChunks <= 1, rowChunks * outer * inner (three times
// as many for ReduceProd, which keeps an f32 mantissa and an int64 exponent per partial product) otherwise.
size_t reduceF16PartialsSize(const ReduceF16Dims& dims, Algorithm algorithm, size_t rowChunks);

// Reduces src [outer, reduced, inner] into dst [outer, inner] with the ReduceSum, ReduceMean, ReduceProd, ReduceL1 or
// ReduceL2 algorithm. The f16 values are converted to f32 (exactly), accumulated in f32 (ReduceProd as scaled products,
// an f32 mantissa and an exact integer exponent, independent of the grouping of the values) and rounded once to f16.
// `partials` holds reduceF16PartialsSize(dims, algorithm, rowChunks) floats.
void reduceF16(const ov::float16* src,
               ov::float16* dst,
               const ReduceF16Dims& dims,
               Algorithm algorithm,
               size_t rowChunks,
               float* partials,
               const CpuParallel& parallel);

namespace reduce_f16_detail {

// A ReduceProd partial product m * 2^e as merged across slices of rows and chunks of rows, exposed for the unit tests.
struct ScaledProduct {
    float m;
    int64_t e;
};

// a * b, renormalized.
ScaledProduct multiplyScaledProducts(const ScaledProduct& a, const ScaledProduct& b);

// m * 2^e rounded to f32: inf above the f32 range, 0 (or a subnormal) below it.
float scaledProductToFloat(const ScaledProduct& s);

// ReduceProd with slices of kShortProdSliceRows rows (as many rows of 32 values for a contiguous run) instead of
// 6 * 2^18: exercises the slicing of long reductions on small tensors.
constexpr size_t kShortProdSliceRows = 6144;

void reduceProdWithShortSlices(const ov::float16* src,
                               ov::float16* dst,
                               const ReduceF16Dims& dims,
                               size_t rowChunks,
                               float* partials,
                               const CpuParallel& parallel);

}  // namespace reduce_f16_detail

// Reduces f16 tensors in f32 for the reductions that accumulate (the ACL f16 kernels accumulate in f16).
class AArch64ReduceF16Executor : public ReduceExecutor {
public:
    explicit AArch64ReduceF16Executor(ExecutorContext::CPtr context);

    bool init(const ReduceAttrs& reduceAttrs,
              const std::vector<MemoryDescPtr>& srcDescs,
              const std::vector<MemoryDescPtr>& dstDescs,
              const dnnl::primitive_attr& attr) override;
    void exec(const std::vector<MemoryCPtr>& src,
              const std::vector<MemoryPtr>& dst,
              const void* post_ops_data_) override;

    [[nodiscard]] impl_desc_type getImplType() const override {
        return impl_desc_type::asimd;
    }

private:
    ReduceF16Dims dims;
    size_t rowChunks = 1;
    std::vector<float> partials;
};

class AArch64ReduceF16ExecutorBuilder : public ReduceExecutorBuilder {
public:
    [[nodiscard]] bool isSupported(const ReduceAttrs& reduceAttrs,
                                   const std::vector<MemoryDescPtr>& srcDescs,
                                   const std::vector<MemoryDescPtr>& dstDescs) const override;

    [[nodiscard]] ReduceExecutorPtr makeExecutor(ExecutorContext::CPtr context) const override;
};

}  // namespace ov::intel_cpu
