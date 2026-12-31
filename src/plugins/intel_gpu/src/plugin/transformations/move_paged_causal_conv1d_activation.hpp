// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// @brief Moves an element-wise activation that follows a PagedCausalConv1D up through the dimension insertion after it.
///
/// The paged convolution replaces the Slice of the original GroupConvolution with an Unsqueeze, so the activation (SiLU in
/// the linear attention layers) reads the Unsqueeze and not the convolution. The graph optimizer can fuse an activation into
/// the convolution kernel only when it directly follows it, and the Unsqueeze is still a separate node at that point.
///
///     PagedCausalConv1D -> Unsqueeze/Reshape -> Activation   =>   PagedCausalConv1D -> Activation -> Unsqueeze/Reshape
///
/// An element-wise unary op commutes with a pure dimension insertion. Applies when the data movement only inserts unit
/// dimensions, the activation has no other input (e.g. no Swish beta), and the convolution and the data movement have no
/// other consumer.
class MovePagedCausalConv1DActivationUp : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MovePagedCausalConv1DActivationUp");
    MovePagedCausalConv1DActivationUp();
};

}  // namespace ov::intel_gpu
