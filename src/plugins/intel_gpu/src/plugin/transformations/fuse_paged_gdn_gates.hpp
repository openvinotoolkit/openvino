// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// @brief Folds the gate and beta activations of a PagedGatedDeltaNet into the op (PagedGatedDeltaNetGated).
///
/// In decode the two activations are separate kernel launches of a few dozen elements each; the GDN kernels compute them
/// from the raw projections instead.
///
///       a   gate_bias                                    a   b   gate_bias  gate_scale
///       |  /                                             |   |       |       |
///      Add                     b                     [Reshape] [Reshape] |   |
///       |                      |                          \   |  /   /
///    SoftPlus  gate_scale   Sigmoid          =>     PagedGatedDeltaNetGated
///         \   /                |                  (q, k, v, state, a, b, ..., gate_bias, gate_scale)
///        Multiply              |
///           |                  |
///       [Reshape]          [Reshape]
///             \           /
///           PagedGatedDeltaNet (gate, beta)
///
/// Applies when:
///  - Add, SoftPlus, Multiply, Sigmoid and the Reshapes have no other consumer (they are removed);
///  - gate_bias and gate_scale are constants with one value per value head (the kernels index them by head);
///  - a and b have the GDN's floating-point type (the kernels read them as the gate / beta inputs).
class FusePagedGatedDeltaNetGates : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FusePagedGatedDeltaNetGates");
    FusePagedGatedDeltaNetGates();
};

}  // namespace ov::intel_gpu
