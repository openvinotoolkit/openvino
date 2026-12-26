// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief Keeps the LTX-Video RoPE angles (Multiply -> [Add] -> [Transpose] -> [Reshape] -> Sin/Cos) in f32 under f16
 * inference: they reach ~1.6e4 rad, which f16 quantizes in steps larger than 2*pi.
 *
 * Besides the matched chain, marks the floating-point paths computing its position grid and frequencies, as the
 * f16 rounding of a grid value is also multiplied by the frequency. Skips the match if these paths depend on
 * activations. Only marks the nodes, so it must run right before ConvertPrecision, e.g. between
 * MarkSugraphsToKeepInMixedPrecision and AlignMixedFP32FP16Types.
 */
class TRANSFORMATIONS_API DisableFP16CompForLtxVideoRopePattern : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DisableFP16CompForLtxVideoRopePattern");
    DisableFP16CompForLtxVideoRopePattern();
};

}  // namespace pass
}  // namespace ov
