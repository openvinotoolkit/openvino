// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

inline constexpr const char* SCATTER_UNIFORM_INDICES_KEY = "scatter_uniform_indices";

/// \brief Marks ScatterElementsUpdate (v12, with reduction != none) nodes whose indices tensor
///        is constant along every non-scatter axis.
///
/// The GPU plugin reads SCATTER_UNIFORM_INDICES_KEY from rt_info during primitive creation so
/// the row-reduce kernel can inspect a single index per slice along the scatter axis instead of
/// running global atomic reductions.
///
/// Matched subgraph:
///
///   src (static rank, extent 1 along every non-scatter axis mapped into the output)
///     │
///   Broadcast (NUMPY / BIDIRECTIONAL) or Tile (static rank > 0)
///     │
///   Convert (optional)
///     │
///     ▼ (port 1: indices)
///   ScatterElementsUpdate (v12, reduction != none, constant axis)
///
/// Conditions:
///  - Both the Broadcast/Tile source and output have static rank (dimensions may be dynamic).
///  - Every non-scatter dimension of the indices output either is statically 1 or is right-aligned
///    from a missing or unit source dimension.
class MarkUniformScatterIndices : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_gpu::MarkUniformScatterIndices");
    MarkUniformScatterIndices();
};

}  // namespace ov::intel_gpu
