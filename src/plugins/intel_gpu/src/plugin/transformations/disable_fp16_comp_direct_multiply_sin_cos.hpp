// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/**
 * @brief Keeps a shared trigonometric phase calculation in FP32. Rounding the
 *        phase to FP16 before Sin/Cos causes unacceptable accuracy loss.
 *
 *  Before                              After
 *  ------                              -----
 *  input_0 (FP16) --\                  input_0 (FP32) --\
 *                    Multiply (FP16)                       Multiply (FP32)
 *  input_1 (FP16) --/       |          input_1 (FP32) --/       |
 *                         +-+-+                               +-+-+
 *                         |   |                               |   |
 *                        Sin Cos                             Sin Cos
 *                     (FP16) (FP16)                       (FP32) (FP32)
 *
 * Only disable_fp16_compression rt_info is added; the graph topology is unchanged.
 * Must run after MarkSugraphsToKeepInMixedPrecision and before AlignMixedFP32FP16Types: the marks then
 * don't propagate to the consumers of Sin/Cos. Consumers kept in FP32 read Sin/Cos directly, the others
 * stay in FP16 behind the Converts that AlignMixedFP32FP16Types inserts.
 */
class DisableFP16CompForDirectMultiplySinCos : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DisableFP16CompForDirectMultiplySinCos");
    DisableFP16CompForDirectMultiplySinCos();
};

}  // namespace ov::intel_gpu
