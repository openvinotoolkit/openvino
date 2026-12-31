// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {

// BGM→MOE passes (GatherMatmul graph → MOE op, used by GPU)
class TRANSFORMATIONS_API Convert2GatherMatmulMoeBlockToMoeOp;
class TRANSFORMATIONS_API Convert3GatherMatmulMoeBlockToMoeOp;
class TRANSFORMATIONS_API MoeOpFusion;

}  // namespace ov::pass

// BGM→MOE passes — convert post-BGM graph (GatherMatmul + compact routing) to MOE op.
// When BGMCompressed nodes are present, produces MOECompressed instead of MOE.
class ov::pass::Convert2GatherMatmulMoeBlockToMoeOp : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("Convert2GatherMatmulMoeBlockToMoeOp");
    Convert2GatherMatmulMoeBlockToMoeOp();
};

class ov::pass::Convert3GatherMatmulMoeBlockToMoeOp : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("Convert3GatherMatmulMoeBlockToMoeOp");
    // group_size_alignment: weight scale groups that are not a multiple of it keep GatherMatmul. The default 32 is what
    // the fused GPU MoE kernels need (e.g. not GGUF Q3_K's 16-weight groups).
    // allow_mixed_group_size: allow per-channel projections (num_groups == 1) to coexist with a single grouped
    // group_size in the same MoE layer (e.g. NNCF ratio < 1.0 producing per-channel u8 + grouped u4).
    explicit Convert3GatherMatmulMoeBlockToMoeOp(size_t group_size_alignment = 32, bool allow_mixed_group_size = false);
};

class ov::pass::MoeOpFusion : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("MoeOpFusion");
    explicit MoeOpFusion(size_t group_size_alignment = 32, bool allow_mixed_group_size = false) {
        add_matcher<ov::pass::Convert2GatherMatmulMoeBlockToMoeOp>();
        add_matcher<ov::pass::Convert3GatherMatmulMoeBlockToMoeOp>(group_size_alignment, allow_mixed_group_size);
    }
};
