// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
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
///   Broadcast (NUMPY / BIDIRECTIONAL / PDPD / EXPLICIT) or Tile (static rank > 0)
///     │
///   Convert (optional)
///     │
///     ▼ (port 1: indices)
///   ScatterElementsUpdate (v12, reduction != none, constant axis)
///
/// Conditions:
///  - Both the Broadcast/Tile source and output have static rank (dimensions may be dynamic).
///  - Every non-scatter dimension of the indices output either is statically 1, is broadcast from
///    a missing/unit source dimension (for Broadcast), or has unit extent in the source (for Tile).
class MarkUniformScatterIndices : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("ov::intel_gpu::MarkUniformScatterIndices");
    MarkUniformScatterIndices();
};

class MarkUniformScatterIndicesAlignedBroadcast : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_gpu::MarkUniformScatterIndicesAlignedBroadcast");
    MarkUniformScatterIndicesAlignedBroadcast();
};

class MarkUniformScatterIndicesExplicitBroadcast : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_gpu::MarkUniformScatterIndicesExplicitBroadcast");
    MarkUniformScatterIndicesExplicitBroadcast();
};

class MarkUniformScatterIndicesTile : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_gpu::MarkUniformScatterIndicesTile");
    MarkUniformScatterIndicesTile();
};

}  // namespace ov::intel_gpu
