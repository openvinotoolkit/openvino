// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/analyzer.hpp"

#include <fstream>
#include <unordered_set>

#include "block_utils.hpp"
#include "itt.hpp"
#include "mp_transformations/verifier.hpp"
#include "openvino/core/bound_evaluation_util.hpp"
#include "openvino/core/descriptor_tensor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/util/symbolic_info.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/utils/utils.hpp"

namespace ov {
namespace mp {
namespace tp {

namespace {

bool is_const_one(const ov::Output<ov::Node>& out) {
    if (!out.get_element_type().is_integral())
        return false;
    const auto [lo, hi] = ov::util::evaluate_both_bounds(out);
    if (!lo || !hi)
        return false;
    const auto vlo = ov::op::v0::Constant(lo).cast_vector<int64_t>();
    const auto vhi = ov::op::v0::Constant(hi).cast_vector<int64_t>();
    return vlo.size() == 1 && vhi.size() == 1 && vlo[0] == 1 && vhi[0] == 1;
}

/// Non-mutating symbolic shape propagation so dynamic shape-preserving subgraphs (such as
/// paged-attention MoE blocks doing `Reshape({-1, H}) -> Tile({E, 1}) -> Reshape({E, -1, H}) -> Reshape({B, -1, H})`)
/// retain static dimensions (e.g. `S = 1`) through to attention blocks and `TPShardingVerifier`.
void propagate_symbolic_shapes(ov::Model& model) {
    for (const auto& op : model.get_ordered_ops()) {
        op->invalidate_values();
        for (auto& output : op->outputs())
            ov::skip_invalidation(output);
        op->revalidate_and_infer_types();

        // Exact identity 1: integral Multiply(x, 1) or Multiply(1, x) preserves value symbol.
        if (const auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(op)) {
            if (mul->get_output_element_type(0).is_integral()) {
                for (size_t i = 0; i < 2; ++i) {
                    if (is_const_one(mul->input_value(1 - i))) {
                        const auto syms = mul->input_value(i).get_tensor().get_value_symbol();
                        if (!syms.empty() && syms[0] != nullptr)
                            mul->get_output_tensor(0).set_value_symbol(syms);
                    }
                }
            }
        }

        // Exact identity 2: Tile([S, H], {E, 1}) -> Reshape({E, -1, H}) preserves symbol S on dim[1]
        // when E > 0 and the trailing dimension H is unchanged.
        if (const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(op)) {
            if (const auto tile = ov::as_type_ptr<ov::op::v0::Tile>(reshape->get_input_node_shared_ptr(0))) {
                const auto repeats = ov::as_type_ptr<ov::op::v0::Constant>(tile->get_input_node_shared_ptr(1));
                const auto target = ov::as_type_ptr<ov::op::v0::Constant>(reshape->get_input_node_shared_ptr(1));
                const auto& tile_in = tile->get_input_partial_shape(0);
                auto out_ps = reshape->get_output_partial_shape(0);
                if (repeats && target && tile_in.rank().is_static() && tile_in.size() == 2 &&
                    out_ps.rank().is_static() && out_ps.size() == 3) {
                    const auto rep = repeats->cast_vector<int64_t>();
                    const auto tgt = target->cast_vector<int64_t>();
                    const bool same_trailing =
                        (tile_in[1].is_static() && out_ps[2].is_static() &&
                         tile_in[1].get_length() == out_ps[2].get_length()) ||
                        (tile_in[1].has_symbol() && out_ps[2].has_symbol() &&
                         ov::symbol::are_equal(tile_in[1].get_symbol(), out_ps[2].get_symbol()));
                    if (rep.size() == 2 && tgt.size() == 3 && rep[0] > 0 && rep[1] == 1 && tgt[0] == rep[0] &&
                        tgt[1] == -1 && same_trailing && tile_in[0].has_symbol() && out_ps[1].is_dynamic()) {
                        out_ps[1].set_symbol(tile_in[0].get_symbol());
                        reshape->set_output_type(0, reshape->get_output_element_type(0), out_ps);
                    }
                }
            }
        }

        for (auto& output : op->outputs()) {
            auto shape = output.get_partial_shape();
            if (shape.rank().is_static()) {
                for (auto& d : shape) {
                    if (d.is_static() && d.has_symbol())
                        d.set_symbol(nullptr);
                    else if (!d.is_static() && !d.has_symbol())
                        d.set_symbol(std::make_shared<ov::Symbol>());
                }
                ov::descriptor::set_tensor_type(output.get_tensor(), output.get_element_type(), shape);
            }
        }
    }
}

/// Removes SkipInvalidation markers placed during analysis and invalidates cached tensor bounds
/// so subsequent clones and rank weight-sharding rewrites re-evaluate shape expressions freshly.
void clear_symbolic_invalidation_state(const std::shared_ptr<ov::Model>& model) {
    ov::remove_skip_invalidation_rti(model, /*outermost_model=*/false);
    for (const auto& op : model->get_ops()) {
        op->invalidate_values();
    }
}

size_t weight_bytes(const std::shared_ptr<ov::Node>& matmul) {
    size_t bytes = 0;
    std::unordered_set<ov::Node*> visited;
    ov::op::util::visit_path(
        matmul->get_input_node_ptr(1),
        visited,
        [&](ov::Node* node) {
            if (const auto* c = ov::as_type<ov::op::v0::Constant>(node))
                bytes += c->get_byte_size();
        },
        [](ov::Node*) {
            return false;
        });
    return bytes;
}

}  // namespace

// In graph order, so the same model is numbered the same every time.
void number_collectives(const ov::Model& model) {
    uint64_t next = 0;
    for (const auto& node : model.get_ordered_ops()) {
        auto& rt_info = node->get_rt_info();
        const auto it = rt_info.find(ProjectionRole::get_type_info_static());
        if (it == rt_info.end())
            continue;
        auto role = it->second.as<ProjectionRole>();
        if (role.collective == Collective::NONE)
            continue;
        role.collective_id = next++;
        it->second = role;
    }
}

TPLayerAnalyzer::TPLayerAnalyzer(const TPAnalyzerConfig& config, TPAnalysisReportPtr report)
    : m_config(config),
      m_report(report ? std::move(report) : std::make_shared<TPAnalysisReport>()) {}

bool TPLayerAnalyzer::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(TPLayerAnalyzer);
    OV_ITT_SCOPED_TASK_BASE(itt::domains::tp_transforms, "TPLayerAnalyzer");
    OPENVINO_ASSERT(m_config.world_size >= 2, "[MP][TP] the analysis needs at least 2 ranks");

    propagate_symbolic_shapes(*model);
    struct SkipInvalidationCleanup {
        const std::shared_ptr<ov::Model>& model;
        ~SkipInvalidationCleanup() {
            clear_symbolic_invalidation_state(model);
        }
    } cleanup_skip_invalidation{model};

    ov::pass::Manager manager("TPLayerAnalyzer");
    manager.set_per_pass_validation(false);
    manager.register_pass<TPPagedAttentionBlock>(m_config, m_report);
    manager.register_pass<TPStatefulSDPABlock>(m_config, m_report);
    manager.register_pass<TPTiled3GemmMoEBlock>(m_config, m_report);
    manager.register_pass<TPGatedMLPBlock>(m_config, m_report);
    manager.register_pass<TPFusedGateUpMLPBlock>(m_config, m_report);
    manager.register_pass<TPDenseMLPBlock>(m_config, m_report);
    if (m_config.shard_lm_head)
        manager.register_pass<TPVocabParallelBlock>(m_config, m_report);
    manager.register_pass<TPReplicatedLinearAttentionBlock>(m_config, m_report);
    {
        OV_ITT_SCOPED_TASK_BASE(itt::domains::tp_transforms, "TPBlockPasses");
        manager.run_passes(model);
    }

    OPENVINO_ASSERT(m_report->attention_blocks > 0,
                    "[MP][TP] Could not identify transformer layers for TP: the model contains neither "
                    "PagedAttentionExtension nor ScaledDotProductAttention with recognizable projections. "
                    "Model may not be supported.");
    OPENVINO_ASSERT(m_report->mlp_blocks > 0, "[MP][TP] Could not locate an MLP block. Model may not be supported.");
    number_collectives(*model);

    for (const auto& node : model->get_ordered_ops()) {
        if (blocks::is_linear_layer(node.get()) && get_role(*node) == nullptr) {
            m_report->unclaimed.push_back(node->get_friendly_name());
            m_report->unclaimed_bytes += weight_bytes(node);
        }
    }

    std::ofstream dump;
    if (!m_config.dump_sharding_states.empty()) {
        dump.open(m_config.dump_sharding_states);
        OPENVINO_ASSERT(dump, "[MP][TP] Cannot write the sharding states to '", m_config.dump_sharding_states, "'");
        dump << "# Sharding states of '" << model->get_friendly_name() << "' on " << m_config.world_size << " ranks\n"
             << "# Blocks: " << m_report->attention_blocks << " attention, " << m_report->mlp_blocks << " MLP, LM head "
             << (m_report->lm_head ? "split" : "whole") << "\n";
        for (const auto& name : m_report->unclaimed)
            dump << "# Whole on every rank, claimed by no block pass: " << name << "\n";
    }
    TPShardingVerifier(m_config.world_size, dump.is_open() ? &dump : nullptr).run_on_model(model);
    return true;
}

}  // namespace tp
}  // namespace mp
}  // namespace ov
