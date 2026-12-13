// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// @brief Merges a GatedResidual WRITE whose R' feeds a READ into one WRITE_READ node.
///
/// Saves the WRITE dispatch: in decode the READ's DOWN_PROJ applies R' = R + S * Y to its own tiles; the other routes run the
/// WRITE as the first stage of the same primitive.
///
///      R   Y   S                                    R  weights...  Y   S
///       \  |  /                                      \     |      /   /
///    GatedResidual (WRITE)          =>          GatedResidual (WRITE_READ)
///        |         \                             |      [|]        |
///        R'     other consumers                mixed [write gate]  R' -> other consumers
///        |
///    GatedResidual (READ, weights...)
///        |      [|]
///      mixed [write gate]
///
/// Applies when the WRITE and the READ have the same branch count, hidden size and residual type (the fused kernels
/// index both with one geometry). The WRITE's other consumers take R' from the fused node.
class FuseGatedResidualWriteRead : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseGatedResidualWriteRead");
    FuseGatedResidualWriteRead();
};

}  // namespace ov::intel_gpu
