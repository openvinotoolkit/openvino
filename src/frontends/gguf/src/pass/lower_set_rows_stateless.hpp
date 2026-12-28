// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

#include "openvino/pass/matcher_pass.hpp"

namespace ov::frontend::gguf {
namespace pass {

// Default lowering of the internal SetRows op into the stateless (llama.cpp-faithful) form:
//   SetRows(data, indices, dst) -> ScatterUpdate(dst, indices, data)
// i.e. the rows are scattered into the passed-in destination tensor, which stays a graph
// input/output. Applies to every SetRows (KV cache, MoE routing, etc.) identically. Runs in the
// frontend's normalization stage so a plain convert() yields a runnable stateless model. A caller
// wanting stateful execution registers an alternative lowering via DecoderTransformationExtension
// (which runs first and consumes the KV-cache SetRows ops before this pass sees them).
//
// A lowered write into a model Parameter is a KV cache write. Its output Reshape carries
// kv_cache_write_key() in rt_info, so GGUFMakeStateful can still make it stateful after conversion.
class LowerSetRowsStateless : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::gguf::pass::LowerSetRowsStateless")
    LowerSetRowsStateless();
};

inline const std::string& kv_cache_write_key() {
    static const std::string key = "gguf_kv_cache_write";
    return key;
}

// rt_info key translate_set_rows puts on a SetRows whose decoder declared "whole_token_write": the indices
// address whole tokens of a [1, ctx, n_heads_kv, head_size] cache (one index per token), not the flattened
// context/head rows. Only then does LowerSetRowsStateless emit the in-place per-token ScatterUpdate; a dynamic
// context axis alone does not establish that interpretation.
inline const std::string& set_rows_whole_token_key() {
    static const std::string key = "gguf_set_rows_whole_token";
    return key;
}

}  // namespace pass
}  // namespace ov::frontend::gguf
