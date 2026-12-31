// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// @brief Folds the gated RMS norm after a PagedGatedDeltaNetGated into the op.
///
/// In decode the norm and the sigmoid gate are two more kernel launches (and a copy of z) on a few dozen rows; the op applies
/// the norm to its output in a stage of its own instead, and reads z from the projection it is a view of.
///
///                                       gamma                    z
///     PagedGatedDeltaNetGated              |                     |
///             |                            |                [Reshape]...
///        [Reshape]                         |                     |
///             \                           /                  Sigmoid
///              \                         /                     /
///                       RMS                                   /
///                         \                                  /
///                                    Multiply
///                          =>
///     PagedGatedDeltaNetGated (..., norm_gamma, z) [-> Reshape]
///
/// Applies when:
///  - the op has no fused norm yet, and the op, the RMS, the Reshapes and the Sigmoid have no other consumer (they are
///    removed);
///  - gamma is a constant with one value per element of a head, and the norm runs over the head: the RMS input is the op's
///    output viewed as rows of one head;
///  - z has the op's floating-point type, [tokens, 1, heads * head size] (or [tokens, heads * head size]), and the gate
///    operand of the Multiply is rows of one head, with the Reshapes before or after the Sigmoid;
///  - the Multiply does not broadcast: row r of the norm output is gated by row r of z;
///  - the head size is a multiple of 16 (a subgroup of the norm stage takes a row).
class FusePagedGatedDeltaNetNorm : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FusePagedGatedDeltaNetNorm");
    FusePagedGatedDeltaNetNorm();
};

}  // namespace ov::intel_gpu
