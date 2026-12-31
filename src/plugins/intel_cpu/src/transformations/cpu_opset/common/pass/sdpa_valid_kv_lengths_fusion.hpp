// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/// \brief Fuses v13::ScaledDotProductAttention with marked valid-KV-row Select guards into
/// ScaledDotProductAttentionWithKVCache (non-fuse_concat valid-length mode).
class SDPAValidKVLengthsFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("SDPAValidKVLengthsFusion");
    SDPAValidKVLengthsFusion();
};

}  // namespace ov::intel_cpu
