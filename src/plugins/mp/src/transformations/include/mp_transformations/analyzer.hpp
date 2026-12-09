// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "openvino/pass/pass.hpp"

namespace ov {
namespace mp {
namespace tp {

struct TPAnalyzerConfig {
    uint32_t world_size = 2;
    /// Split the vocabulary projection and gather it into rank 0.
    bool shard_lm_head = true;
    /// File to write the verifier's sharding states to; empty: none.
    std::string dump_sharding_states;
};

/// What the analysis found, for the plugin's log.
struct TPAnalysisReport {
    size_t attention_blocks = 0;
    size_t mlp_blocks = 0;
    bool lm_head = false;
    /// Device memory each rank adds for its cut copy of an LM head weight shared with another
    /// reader (a tied embedding, which stays whole); 0 when the LM head has the weight to itself.
    size_t lm_head_copy_bytes = 0;
    /// Linear layers no block pass claimed; they stay whole on every rank.
    std::vector<std::string> unclaimed;
    size_t unclaimed_bytes = 0;
    /// Geometry of the first attention block.
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t intermediate_size = 0;
    /// Variables split along the KV-head axis.
    std::vector<std::string> sharded_variables;
    /// Consecutive ranks sharing one KV head: world_size / num_kv_heads with fewer KV heads than ranks.
    uint32_t kv_replicas = 1;
};

using TPAnalysisReportPtr = std::shared_ptr<TPAnalysisReport>;

/// Numbers every node carrying a non-NONE ProjectionRole in graph order, so every rank model and
/// compilation of the model assign deterministic collective ids.
void number_collectives(const ov::Model& model);

/// Pass 1 of tensor parallelism: decides how every rank cuts the model, without cutting it.
///
/// Runs the block passes below, numbers the collectives in graph order (so every rank model and every
/// compilation of the model get the same ids), lists the linear layers no block claimed (they stay whole
/// on every rank) and has TPShardingVerifier prove the annotations. TPWeightShardingPass and
/// TPInsertCollectives then cut each rank's model from the annotated one.
///
/// The pass only annotates, but for one rewrite: a node of a weight chain or a shape constant that has
/// other readers is copied for the reader that is cut, so the others keep it whole (a tied embedding
/// next to the LM head).
///
/// Throws when the model has no attention or no MLP block, a block is recognized only partly, or the
/// verifier cannot prove the annotations.
class TPLayerAnalyzer : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("TPLayerAnalyzer");
    explicit TPLayerAnalyzer(const TPAnalyzerConfig& config, TPAnalysisReportPtr report = nullptr);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    TPAnalyzerConfig m_config;
    TPAnalysisReportPtr m_report;
};

/// Base of the block passes. Each recognizes one kind of block and annotates every one it finds:
/// tp_role on the projections (column- or row-parallel, and the collective that follows) and tp_shard
/// on what each rank cuts -- weight chains, column-parallel biases, shape constants sized by the split,
/// KV-cache variables, head counts kept in rt_info.
///
/// The annotations reach well past the node a block is found by, hence model passes rather than
/// matcher passes. They visit the top-level graph only: a block inside a Loop or If body runs whole on
/// every rank. run_on_model returns true when it annotated a block.
class TPBlockPass : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("TPBlockPass");
    TPBlockPass(const TPAnalyzerConfig& config, TPAnalysisReportPtr report)
        : m_config(config),
          m_report(std::move(report)) {}

protected:
    TPAnalyzerConfig m_config;
    TPAnalysisReportPtr m_report;
};

/// Attention through PagedAttentionExtension, split by heads:
///
///          +- Q proj - Reshape [.., H, D] -+
///     x ---+- K proj - Reshape [.., K, D] -+- .. - PagedAttention - .. - Reshape [.., H*D] - O proj - y
///          +- V proj - Reshape [.., K, D] -+
///
///     Q, K, V proj   column-parallel by heads; or one QKV proj, split into the three along its
///                    features, every rank taking its heads of each
///     O proj         row-parallel, then TPAllReduce
///     Reshapes       the rank's heads (its features in front of O proj)
///     rt_info        num_k_heads / num_v_heads of the op: the rank's KV heads
///
/// Every rank gets whole query groups next to their KV heads; with fewer KV heads than ranks, a share
/// of one group next to a copy of its KV head. Throws when the projections or the head layout are not
/// found, or the ranks do not divide the heads evenly.
class TPPagedAttentionBlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPPagedAttentionBlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/// Attention through ScaledDotProductAttention, the KV cache in variables. The projections and head
/// Reshapes as in TPPagedAttentionBlock, and further:
///
///     ReadValue(init) - [Gather(beam_idx)] - Concat(past, new) -+- Assign
///                                                               +- [GQA broadcast to H heads] - SDPA
///
///     variables, init       cut along the KV-head axis
///     GQA broadcast         the rank's query heads in its Reshape, and with fewer KV heads than ranks
///                           the rank's share of the group in the expansion
///
/// Throws as TPPagedAttentionBlock does, and when a grouped-query model has no KV broadcast to re-shape.
class TPStatefulSDPABlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPStatefulSDPABlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/// Tiled 3-GEMM MoE block (Expert-Intermediate TP + Combined MoE AllReduce):
///
///     Tile -> Reshape([E, -1, H]) -+- gate (3D) - act -+
///                                  +- up   (3D) -------+ * - down (3D) - [Reshape] - * router - ReduceSum
///
///     gate, up           column-parallel along the expert intermediate dimension
///     down               row-parallel with Collective::NONE (Partial sum)
///     router             REPLICATED (Collective::NONE)
///     shared_expert      optional attached gated MLP co-sharded along its intermediate dimension
///                        (gate/up column-parallel, down row-parallel with Collective::NONE,
///                        optional sigmoid gate REPLICATED)
///     AllReduce anchor   Add(routed, shared) when shared_expert is present (Combined MoE AllReduce),
///                        or ReduceSum (or its Squeeze when keep_dims=true) otherwise
///
/// Must run before TPGatedMLPBlock so an attached shared expert is not claimed separately.
class TPTiled3GemmMoEBlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPTiled3GemmMoEBlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/// Replicated linear-attention block in hybrid models (PagedGatedDeltaNet, PagedCausalConv1D,
/// PagedSelectiveSSM, and stateful Loop/GroupConvolution linear-attention blocks). Tags surrounding
/// projections (in_proj_*, out_proj) REPLICATED with Collective::NONE so TPAnalysisReport::unclaimed
/// reports only genuinely unrecognized linear layers.
class TPReplicatedLinearAttentionBlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPReplicatedLinearAttentionBlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/// Gated MLP, y = down(act(gate(x)) * up(x)):
///
///     x -+- gate - [+ bias] - act -+
///        |                         * - down - y
///        +- up --- [+ bias] -------+
///
///     gate, up    column-parallel along the intermediate dimension
///     down        row-parallel, then TPAllReduce
///
/// The intermediate dimension is cut in whole quantization groups of all three weights. Projections
/// another block claimed are left to it. Throws when the ranks do not divide the intermediate dimension.
class TPGatedMLPBlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPGatedMLPBlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/// Gated MLP with one gate_up projection, y = down(act(gate) * up), gate and up the two parts its output
/// is split into along the features:
///
///     x - gate_up - split -+- act -+
///                          |       * - down - y
///                          +-------+
///
///     gate_up     column-parallel, every rank taking its share of either part
///     split       the rank's part sizes
///     down        row-parallel, then TPAllReduce
///
/// Cut and checked as TPGatedMLPBlock.
class TPFusedGateUpMLPBlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPFusedGateUpMLPBlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/// Dense MLP, y = down(act(up(x))):
///
///     x - up - [+ bias] - act - down - y
///
///     up          column-parallel along the intermediate dimension
///     down        row-parallel, then TPAllReduce
///
/// Cut and checked as TPGatedMLPBlock.
class TPDenseMLPBlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPDenseMLPBlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

/// The vocabulary projection in front of a Result, split by vocabulary and gathered into rank 0:
///
///     x - lm_head - [Convert] - Result
///
///     lm_head     column-parallel by vocabulary entries, then TPGather along the last axis
///
/// Left whole, without an error, when it has a bias or a second reader, the ranks do not divide the
/// vocabulary, or its weight cannot be cut at compile time. A weight shared with another reader (a tied
/// embedding) stays whole for that reader, and the projection gets a cut copy of it
/// (TPAnalysisReport::lm_head_copy_bytes). TPLayerAnalyzer runs it with TPAnalyzerConfig::shard_lm_head.
class TPVocabParallelBlock : public TPBlockPass {
public:
    OPENVINO_RTTI("TPVocabParallelBlock", "0", TPBlockPass);
    using TPBlockPass::TPBlockPass;
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace tp
}  // namespace mp
}  // namespace ov
