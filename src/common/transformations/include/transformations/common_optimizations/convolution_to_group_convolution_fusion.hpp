// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief ConvolutionToGroupConvolutionFusion transformation replaces following graph:
 *                    Split (or VariadicSplit)
 *                  /       \
 *                Conv ... Conv
 *                  \       /
 *                   \     /
 *                    Concat
 *
 * to GroupConvolution
 *
 * The rewrite is applied only when it keeps the Concat output:
 *  - the Split (or VariadicSplit with equal constant lengths, ignoring a length of -1) is on axis 1;
 *  - Convolution i consumes Split output i and feeds Concat input i, for every Split output;
 *  - the Convolutions have the same strides, pads, dilations and auto_pad, and weights of the same static shape;
 *  - the Concat is on axis 1, where GroupConvolution stacks the group outputs.
 */
class TRANSFORMATIONS_API ConvolutionToGroupConvolutionFusion : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvolutionToGroupConvolutionFusion");
    ConvolutionToGroupConvolutionFusion();
};

}  // namespace pass
}  // namespace ov
