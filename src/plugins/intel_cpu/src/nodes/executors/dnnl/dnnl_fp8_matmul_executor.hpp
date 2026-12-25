// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "cpu_memory.h"
#include "dnnl_scratch_pad.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

/// Native f8 x f8 FullyConnected (AMX-FP8) with a f32 / bf16 / f16 src (x86-64). Before every execution the src is
/// quantized to fp8 by the JIT kernel (Fp8SrcQuantizer), then the fp8 matmul runs on it through a nested
/// DnnlExecutor<DnnlMatMulPrimitive>, which handles the weights, bias, post-ops and the primitive scratchpad.
///  - Dynamic: one scale per (row, group of groupSize elements along K), computed at runtime and passed to the matmul
///    as its src scales (ARG_SRC | ARG_ATTR_SCALES).
///  - Static: the scale of the model (q = fp8(src * scale)), the matmul has the constant src scale
///    attrs.fp8SrcScale.
/// Scratchpad: the quantized src and the src scales are in children of the context's pad, the nested executor uses
/// the pad's own block (see DnnlScratchPad).
class DnnlFp8MatMulExecutor : public Executor {
public:
    struct SrcQuantization {
        ov::element::Type type;  // f8e4m3 / f8e5m2
        size_t groupSize = 0;    // Dynamic: K elements per scale. 0: static
        float scale = 0.0F;      // Static: the quantization multiplier
    };

    // attrs: the nested matmul (FC semantic, fp8SrcScale set for the static quantization), memory: the node memory
    DnnlFp8MatMulExecutor(const MatMulAttrs& attrs,
                          const SrcQuantization& quantization,
                          const MemoryArgs& memory,
                          const ExecutorContext::CPtr& context);

    bool update(const MemoryArgs& memory) override;
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override;
    void moveMemToNumaNode(int numaNodeID) override;

private:
    [[nodiscard]] bool isStatic() const {
        return m_quantization.groupSize == 0;
    }

    ExecutorContext::CPtr m_context;
    SrcQuantization m_quantization;
    Fp8SrcQuantizer m_quantizer;
    size_t m_K = 0;
    size_t m_M = 0;
    size_t m_dstRank = 0;

    DnnlScratchPadPtr m_qsrcPad;
    DnnlScratchPadPtr m_srcScalesPad;
    MemoryPtr m_qsrc;
    MemoryPtr m_srcScales;  // dynamic only
    // the node memory with the quantized src (and its scales), passed to the nested executor
    MemoryArgs m_matmulArgs;
    ExecutorPtr m_matmul;
};

}  // namespace ov::intel_cpu
