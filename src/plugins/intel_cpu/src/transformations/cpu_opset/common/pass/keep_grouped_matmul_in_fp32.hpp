// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Keeps GroupedMatMul in fp32 when the CPU plugin infers in f16 (ARM).
 *
 *  GroupedMatMul lowers to the internal GatherMatmul op. On ARM its only executor is KleidiAI,
 *  which runs f32 activations and outputs (weights may be i8/i4/f32) and, unlike the x86 DNNL
 *  executor, has no f16 -> f32 fallback config. So at the default f16 inference precision the
 *  lowered GatherMatmul is handed f16 descriptors, every implementation is rejected, and
 *  ExecutorFactory aborts with "No suitable implementations found" (seen on IBM Granite 4.0
 *  hybrid MoE models exported via torch._grouped_mm, which land GroupedMatMul in the IR).
 *
 *  This marks each GroupedMatMul with ov::disable_conversion(node, f16). AlignMixedFP32FP16Types,
 *  which runs before the f16 ConvertPrecision, honors the mark and keeps exactly this op in fp32,
 *  inserting Converts at its boundary; the matmul then runs on the KleidiAI f32 kernel while the
 *  rest of the graph stays f16. It is the automatic, op-scoped equivalent of the whole-model
 *  INFERENCE_PRECISION_HINT=f32 workaround. Registered only on ARM, where the crash occurs; x86
 *  DNNL already falls back to f32 on its own.
 */
class KeepGroupedMatMulInFP32 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("KeepGroupedMatMulInFP32");
    KeepGroupedMatMulInFP32();
};

}  // namespace ov::intel_cpu
