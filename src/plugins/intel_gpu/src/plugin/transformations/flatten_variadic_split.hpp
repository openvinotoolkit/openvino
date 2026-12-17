// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/// Merges a VariadicSplit piece whose only consumer is another VariadicSplit along the same axis (constant, non-negative
/// lengths) into one VariadicSplit; the other pieces of the parent split keep their consumers:
///
///     x -> VariadicSplit(.., [a, b, c]) -> out1 -> VariadicSplit(.., [b1, b2])
///  => x -> VariadicSplit(.., [a, b1, b2, c])
///
/// The horizontal FC fusion produces such chains when one of the fused projections is split again (e.g. the indexer
/// query / key projection next to Q, K and V). Every piece of the merged split is a single in-place crop of the fused
/// projection output, instead of a crop of a crop that has to be copied.
class FlattenVariadicSplit : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FlattenVariadicSplit");
    FlattenVariadicSplit();
};

}  // namespace ov::intel_gpu
