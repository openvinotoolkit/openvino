// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::frontend::gguf::pass {

// GGML ARGSORT may compute all indices even when consumers need only one common prefix.
// Before: TopK(data, max_k) -> indices -> Slice(0:k). After: TopK(data, k) -> indices.
class FuseArgsortTopK : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::gguf::pass::FuseArgsortTopK")
    FuseArgsortTopK();
};

// GGML convolution lowers to IM2COL plus MUL_MAT; this replaces the matching valid-padded unfold and MatMul.
// Before: Pad -> ExtractImagePatches -> Transpose -> Reshape -> Transpose -> Reshape ->
//         Convert? -> Reshape? -> Convert? -> Reshape? -> Convert? -> MatMul.
// After: Convolution -> Reshape -> [Convert].
// The fusion requires the translator's layout constants, zero batch/channel padding, static channels and kernel,
// last-dimension-preserving reshapes, transpose_b=true, transpose_a=false, and singleton MatMul batch dimensions.
class FuseIm2colMatMulToConvolution : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("ov::frontend::gguf::pass::FuseIm2colMatMulToConvolution")
    FuseIm2colMatMulToConvolution();
};

}  // namespace ov::frontend::gguf::pass
