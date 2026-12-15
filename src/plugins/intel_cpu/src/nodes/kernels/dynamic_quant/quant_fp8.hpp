// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cache/multi_cache.h"
#include "cpu_parallel.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

namespace kernel {
// Quantization kernel interface, implemented by the AVX10.2 JIT kernel (nodes/kernels/x64/jit_quant_fp8_kernel.hpp).
// Defined here, not in the x64 header, so that the arch-neutral Fp8SrcQuantizer code is the same on every platform.
class JitQuantFp8 {
public:
    virtual ~JitQuantFp8() = default;
    // Quantizes numGroups consecutive groups of one dense row from src to dst. Dynamic: also writes one scale
    // per group to scales. Static: reads the multiplier from scales[0], does not write scales.
    virtual void operator()(const void* src, uint8_t* dst, float* scales, size_t numGroups) const = 0;
};
}  // namespace kernel

// Dynamic, symmetric, scale-only quantization of activations to fp8, grouped along the innermost (K) dimension.
// It feeds the native f8 x f8 oneDNN matmul used by the fp8 FullyConnected path. For every row m and group g:
//   amax  = max(|x|) over the group
//   a     = max(amax, fp8QuantMinAmax)
//   scale = a / FP8_MAX               (written to scales[m * K / group_size + g])
//   q     = fp8_rne_satfinite(x * (FP8_MAX / a))
// FP8_MAX is 448 for f8e4m3 and 57344 for f8e5m2.
// Static mode (staticScale = true): no amax, a fixed multiplier s calibrated offline (the scale of the model's static
// fp8 activation quantization) is used for every element: q = fp8_rne_satfinite(x * s), no scales are written.
constexpr float fp8QuantMinAmax = 1e-30F;

float fp8MaxValue(ov::element::Type fp8Type);

class Fp8SrcQuantizer {
public:
    // srcPrecision: f32 / bf16 / f16, dstPrecision: f8e4m3 / f8e5m2.
    // Runs the AVX10.2 JIT kernel, so the CPU must support AVX10.2 (as the native fp8 matmul does). The kernel is
    // taken from (or added to) the runtime cache.
    Fp8SrcQuantizer(ov::element::Type srcPrecision,
                    ov::element::Type dstPrecision,
                    size_t groupSize,
                    bool staticScale,
                    const MultiCachePtr& runtimeCache);

    // Dynamic mode. src: [M, K] dense, dst: [M, K] dense, scales: [M, K / groupSize] dense.
    void quantize(const void* src, uint8_t* dst, float* scales, size_t M, size_t K, const CpuParallelPtr& cpuParallel)
        const;

    // Static mode. src: [M, K] dense, dst: [M, K] dense, q = fp8_rne_satfinite(src * scale).
    void quantizeStatic(const void* src,
                        uint8_t* dst,
                        float scale,
                        size_t M,
                        size_t K,
                        const CpuParallelPtr& cpuParallel) const;

    [[nodiscard]] ov::element::Type srcPrecision() const {
        return m_srcPrecision;
    }

private:
    // quantizes M rows of K; the scales of row m are at scales + m * rowScaleStride (0: one shared multiplier)
    void run(const void* src,
             uint8_t* dst,
             float* scales,
             size_t rowScaleStride,
             size_t M,
             size_t K,
             const CpuParallelPtr& cpuParallel) const;

    ov::element::Type m_srcPrecision;
    size_t m_groupSize;
    bool m_staticScale;
    std::shared_ptr<const kernel::JitQuantFp8> m_jit;
};

}  // namespace ov::intel_cpu
