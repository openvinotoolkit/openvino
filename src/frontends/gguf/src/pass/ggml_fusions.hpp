// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::frontend::gguf::pass {

// ggml_argsort_top_k is a full ARGSORT whose indices are only read through a VIEW of their first k
// entries. When every consumer of the TopK indices is such a prefix Slice, TopK computes only k.
class FuseArgsortTopK : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::gguf::pass::FuseArgsortTopK")
    FuseArgsortTopK();
};

// ggml_conv_1d/ggml_conv_2d lower to IM2COL followed by MUL_MAT with the [OC, IC*KH*KW] kernel.
// Replaces the unfold (Pad, ExtractImagePatches, layout changes) and MatMul with one Convolution.
class FuseIm2colMatMulToConvolution : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::gguf::pass::FuseIm2colMatMulToConvolution")
    FuseIm2colMatMulToConvolution();
};

}  // namespace ov::frontend::gguf::pass
