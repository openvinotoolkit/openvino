// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/// Merges a VariadicSplit piece that is split again into one VariadicSplit; the other pieces of the parent split keep their
/// consumers:
///
///     x -> VariadicSplit(.., [a, b, c]) -> out1 -> VariadicSplit(.., [b1, b2])
///  => x -> VariadicSplit(.., [a, b1, b2, c])
///
/// The horizontal FC fusion produces such chains when one of the fused projections is split again (e.g. the indexer
/// query / key projection next to Q, K and V). Every piece of the merged split is a single in-place crop of the fused
/// projection output, instead of a crop of a crop that has to be copied.
///
/// Applies when:
///  - x has a static rank, and both splits have constant, non-negative lengths along the same axis;
///  - the nested split is the only consumer of the piece, which the merged split no longer produces.
class FlattenVariadicSplit : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FlattenVariadicSplit");
    FlattenVariadicSplit();
};

}  // namespace ov::intel_gpu
