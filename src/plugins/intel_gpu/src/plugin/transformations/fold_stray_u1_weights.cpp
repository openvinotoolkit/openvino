// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fold_stray_u1_weights.hpp"

#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/rt_info/dequantization_node.hpp"
#include "transformations/rt_info/disable_constant_folding.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"

namespace ov::intel_gpu {

bool FoldStrayU1Weights::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(FoldStrayU1Weights);
    bool changed = false;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto sub_graph_node = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
            if (sub_graph_node->get_transformations_allowed()) {
                for (size_t i = 0; i < sub_graph_node->get_internal_subgraphs_size(); ++i) {
                    changed |= run_on_model(sub_graph_node->get_function(i));
                }
            }
            continue;
        }
        const auto c = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (!c || c->get_element_type() != ov::element::u1) {
            continue;
        }
        bool expert = false;
        for (const auto& in : c->output(0).get_target_inputs()) {
            expert |= ov::is_type<ov::op::internal::GatherMatmulCompressed>(in.get_node()) && in.get_index() == 1;
        }
        // An expert reads the u1 bits themselves; the other branches of a shared constant still have to fold.
        if (!expert) {
            ov::disable_keep_const_precision(c);
            changed = true;
        }
        std::vector<ov::Node*> frontier{c.get()};
        for (int depth = 0; depth < 6 && !frontier.empty(); ++depth) {
            std::vector<ov::Node*> next;
            for (auto* n : frontier) {
                for (const auto& in : n->output(0).get_target_inputs()) {
                    auto* user = in.get_node();
                    if (!ov::is_type<ov::op::v0::Convert>(user) && !ov::is_type<ov::op::v1::Subtract>(user) && !ov::is_type<ov::op::v1::Multiply>(user) &&
                        !ov::is_type<ov::op::v1::Reshape>(user)) {
                        continue;
                    }
                    const auto sp = user->shared_from_this();
                    ov::enable_constant_folding(sp);
                    ov::unmark_dequantization_node(sp);
                    ov::unmark_as_decompression(sp);
                    next.push_back(user);
                    changed = true;
                }
            }
            frontier = std::move(next);
        }
    }
    return changed;
}

}  // namespace ov::intel_gpu
