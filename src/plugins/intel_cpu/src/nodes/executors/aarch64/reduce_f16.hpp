// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <vector>

#include "cpu_memory.h"
#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/reduce.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/node.hpp"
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

// Number of floats of the `partials` buffer of reduceF16: 0 when rowChunks <= 1, otherwise rowChunks * outer * inner
// times 2 for ReduceSum, ReduceMean and ReduceL1 (an f64 partial result per chunk and output), 1 for ReduceL2 (an f32
// one) and 3 for ReduceProd (an f32 mantissa and an int64 exponent per partial product).
size_t reduceF16PartialsSize(const ReduceF16Dims& dims, Algorithm algorithm, size_t rowChunks);

// Reduces src [outer, reduced, inner] into dst [outer, inner] with the ReduceSum, ReduceMean, ReduceProd, ReduceL1 or
// ReduceL2 algorithm. The f16 values are converted to f32 (exactly) and accumulated in f32 (ReduceL1: their absolute
// values, ReduceL2: their squares), the partial results of the lanes of a contiguous run and of the chunks of rows are
// added in f64 for ReduceSum, ReduceMean and ReduceL1 and in f32 for ReduceL2 (non-negative terms; ReduceProd: scaled
// products, an f32 mantissa and an exact integer exponent, whose range does not depend on the grouping of the values),
// and the result is rounded once to f16 (ReduceMean: the quotient in f64, ReduceL2: the square root in f64). ReduceL1
// gives bitwise the ReduceSum of the absolute values. The results do not depend on the CPU features, except for
// ReduceProd: with FEAT_FHM (and FPCR.FZ16 clear) it multiplies the exact products of two values at a time (half as
// many f32 roundings), otherwise one value at a time (see Conversion).
// `partials` holds reduceF16PartialsSize(dims, algorithm, rowChunks) floats.
void reduceF16(const ov::float16* src,
               ov::float16* dst,
               const ReduceF16Dims& dims,
               Algorithm algorithm,
               size_t rowChunks,
               float* partials,
               const CpuParallel& parallel);

namespace reduce_f16_detail {

// The conversions of the f16 values of the contiguous runs (inner == 1) of ReduceSum, ReduceMean, ReduceL1 and
// ReduceL2. They give bitwise the same results; reduceF16 runs Fmlal when isConversionSupported accepts it, otherwise
// Fcvtl. ReduceProd (every layout): Fmlal multiplies the exact products of two consecutive values of each chain of
// multiplications (one f32 rounding per two values), Fcvtl one value at a time (one rounding per value): the same
// chains, not always the same bits, the Fmlal results more accurate on average.
enum class Conversion : uint8_t {
    Fcvtl,  // FCVTL, FCVTL2 (Armv8.0)
    Fmlal,  // FMLAL, FMLAL2 (FEAT_FHM; Fcvtl in a thread with FPCR.FZ16 set)
};

// True when this CPU and this build can run the conversion.
bool isConversionSupported(Conversion conversion);

// reduceF16 with the given conversion, which isConversionSupported must accept.
void reduceF16WithConversion(const ov::float16* src,
                             ov::float16* dst,
                             const ReduceF16Dims& dims,
                             Algorithm algorithm,
                             size_t rowChunks,
                             float* partials,
                             const CpuParallel& parallel,
                             Conversion conversion);

// ReduceSum, ReduceMean, ReduceProd, ReduceL1 or ReduceL2 of `rows` contiguous rows of `len` values into dst[0, rows),
// on the calling thread, with the given conversion (isConversionSupported must accept it).
void reduceContiguousRows(Conversion conversion,
                          const ov::float16* src,
                          size_t len,
                          size_t rows,
                          Algorithm algorithm,
                          ov::float16* dst);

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
// 6 * 2^18, with the given conversion (isConversionSupported must accept it): exercises the slicing of long reductions
// on small tensors (the same kernels and slicing code as reduceF16, only the slice length differs).
constexpr size_t kShortProdSliceRows = 6144;

void reduceProdWithShortSlices(const ov::float16* src,
                               ov::float16* dst,
                               const ReduceF16Dims& dims,
                               size_t rowChunks,
                               float* partials,
                               const CpuParallel& parallel,
                               Conversion conversion);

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

// True when the Reduce node built from `op` (an f16 ReduceSum, ReduceMean, ReduceProd, ReduceL1 or ReduceL2 with
// constant axes and a static rank) gets AArch64ReduceF16Executor in every layout it offers to the executors (ncsp and
// nspc, see Reduce::initSupportedPrimitiveDescriptors): the reduced axes are one run in memory in both layouts, for
// the upper bounds of the dims. The transformations keep such a reduction whole (one f32 accumulation, one rounding to
// f16) instead of splitting or decomposing it.
bool isReduceF16SupportedOperation(const std::shared_ptr<const ov::Node>& op);

}  // namespace ov::intel_cpu
