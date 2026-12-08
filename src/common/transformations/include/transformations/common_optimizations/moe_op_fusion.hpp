// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>

#include "openvino/core/node_output.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {

// Values captured by the two-GEMM matcher for constraints involving multiple nodes.
struct Moe2GemmFusionMatch {
    ov::Output<ov::Node> clamped_slice;
    ov::Output<ov::Node> swish_slice;
    ov::Output<ov::Node> clamp;
    ov::Output<ov::Node> minimum;
    ov::Output<ov::Node> gate_up_zero_point;
    ov::Output<ov::Node> down_zero_point;
    bool compressed = false;
};

// Unset predicates leave the existing matcher behavior unchanged.
struct Moe2GemmFusionPredicates {
    using ValuePredicate = std::function<bool(const ov::Output<ov::Node>&)>;
    ValuePredicate slice;
    ValuePredicate clamp;
    ValuePredicate offset;
    ValuePredicate minimum;
    ValuePredicate beta;
    ValuePredicate routing_reshape;
    ValuePredicate routing_unsqueeze;
    ValuePredicate reduction;
    std::function<bool(const Moe2GemmFusionMatch&)> matched;
};

struct Moe3GemmFusionPredicates {
    using ValuePredicate = Moe2GemmFusionPredicates::ValuePredicate;
    ValuePredicate bias;
    ValuePredicate routing_transpose;
    ValuePredicate routing_unsqueeze;
    ValuePredicate reduction;
    bool preserve_routing_slice = false;
};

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
    explicit Convert2GatherMatmulMoeBlockToMoeOp(std::shared_ptr<const Moe2GemmFusionPredicates> predicates);
};

class ov::pass::Convert3GatherMatmulMoeBlockToMoeOp : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("Convert3GatherMatmulMoeBlockToMoeOp");
    // group_size_alignment: weight scale groups that are not a multiple of it keep GatherMatmul. The default 32 is what
    // the fused GPU MoE kernels need (e.g. not GGUF Q3_K's 16-weight groups).
    explicit Convert3GatherMatmulMoeBlockToMoeOp(size_t group_size_alignment = 32);
    Convert3GatherMatmulMoeBlockToMoeOp(size_t group_size_alignment,
                                        std::shared_ptr<const Moe3GemmFusionPredicates> predicates);
};

class ov::pass::MoeOpFusion : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("MoeOpFusion");
    explicit MoeOpFusion(size_t group_size_alignment = 32) {
        add_matcher<ov::pass::Convert2GatherMatmulMoeBlockToMoeOp>();
        add_matcher<ov::pass::Convert3GatherMatmulMoeBlockToMoeOp>(group_size_alignment);
    }
};
