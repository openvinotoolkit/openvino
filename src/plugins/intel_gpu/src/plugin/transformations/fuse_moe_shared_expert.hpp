// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "ov_ops/moe_compressed.hpp"

namespace ov::intel_gpu {

/// Fuse shared expert subgraph (gate/up/down MatMuls + optional sigmoid gating)
/// into the MOE node as additional inputs, absorbing the surrounding Add.
///
/// Before:
///   Add(MOE(hidden, routing, topk, gate, up, down),
///       Reshape?(Mul?(Sigmoid(MatMul(x, gate_gate)), MatMul(Mul(Swish(MatMul(x, sh_gate)), MatMul(x, sh_up)), sh_down))))
///
/// After:
///   MOE(hidden, routing, topk, gate, up, down, sh_gate, sh_up, sh_down, gate_gate)
///
/// This pass should run BEFORE ConvertMOEToMOECompressed so that the compressed
/// conversion pass handles weight extraction uniformly for all MOE weight inputs.
class FuseMOEBaseSharedExpert : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseMOEBaseSharedExpert");
    FuseMOEBaseSharedExpert();
};

/// Same fusion for MOECompressed (group-compressed experts), whose fused form has 22 inputs: the shared expert
/// decompression chains are replaced by their compressed constants ([1, N, groups, group_size] weights,
/// [1, N, groups, 1] scale / zp) and the gate_gate weight becomes a dequantized f16 [hidden] vector.
/// The shared expert must have the same intermediate size and group size as the routed experts and must be gated by
/// a sigmoid (the kernels always apply it). The Convert / Reshape between the MOE and the Add stay in the graph.
class FuseMOECompressedSharedExpert : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseMOECompressedSharedExpert");
    FuseMOECompressedSharedExpert();
};

class FuseMOESharedExpert : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("FuseMOESharedExpert");
    FuseMOESharedExpert();
};

}  // namespace ov::intel_gpu
