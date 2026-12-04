// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"

#include <cstddef>
#include <memory>
#include <set>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "transformations/op_conversions/convert_fc_to_compressed.hpp"
#include "transformations/pattern_blocks/compressed_weights_block.hpp"

ov::pass::ConvertGatherMatmulToGatherMatmulCompressed::ConvertGatherMatmulToGatherMatmulCompressed(
    const std::vector<ov::element::Type>& supported_activation_types,
    const std::vector<ov::element::Type>& supported_weights_types,
    const SupportsPredicate& supports_config,
    bool convert_u4zp_to_u8) {
    using namespace ov::pass::pattern;
    using ov::op::internal::GatherMatmul;
    using ov::op::internal::GatherMatmulCompressed;

    auto activation = any_input(type_matches_any(supported_activation_types));
    auto weights_block =
        std::make_shared<ov::pass::pattern::op::CompressedWeightsBlock>(supported_weights_types, std::set<size_t>{3});
    auto indices = any_input();
    auto bias = any_input();
    auto gather_matmul = wrap_type<GatherMatmul>({activation, weights_block, indices, bias});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto bgm = ov::as_type_ptr<GatherMatmul>(pattern_map.at(gather_matmul).get_node_shared_ptr());
        if (!bgm || transformation_callback(bgm)) {
            return false;
        }

        bool has_transpose = weights_block->get_anchor("transpose", pattern_map).has_value();
        const auto& weights_shape = bgm->get_input_shape(1);
        // GatherMatmulCompressed needs [n_experts, N, K] weights, so keep the expert axis even for a single expert.
        bool batched_weights = weights_shape.size() == 3;
        auto scale_shape = weights_block->get_anchor("mul_const", pattern_map).value().get_shape();
        bool grouped = scale_shape.size() == weights_shape.size() + 1;

        // process_compressed_weights() folds the trailing [n_groups, group_size] axes of every decompression
        // constant into one axis. Skip graphs where that fold is impossible or changes the broadcast semantics.
        const size_t final_rank = batched_weights ? 3 : 2;
        const auto& wei_const_shape = weights_block->get_anchor("weights", pattern_map).value().get_shape();
        auto can_fold = [&](const ov::Shape& shape) {
            if (ov::shape_size(shape) == 1) {
                return true;
            }
            // A lower-rank constant broadcasts right-aligned against the grouped weights; folding would lose that.
            if (grouped && shape.size() != wei_const_shape.size()) {
                return false;
            }
            if (shape.size() <= final_rank) {
                return true;
            }
            if (shape.size() != final_rank + 1) {
                return false;
            }
            if (!grouped) {
                return true;
            }
            const size_t groups_axis = shape.size() - (has_transpose ? 3 : 2);
            return shape[groups_axis + 1] == 1 || shape[groups_axis] == wei_const_shape[groups_axis];
        };
        const auto zp_const = weights_block->get_anchor("sub_const", pattern_map);
        if (!can_fold(wei_const_shape) || !can_fold(scale_shape) || (zp_const && !can_fold(zp_const->get_shape()))) {
            return false;
        }

        ov::NodeVector result_nodes;
        const auto [bgm_input_b, bgm_input_scale, bgm_input_zp] =
            ov::pass::ConvertFullyConnectedToFullyConnectedCompressed::process_compressed_weights(weights_block,
                                                                                                  pattern_map,
                                                                                                  convert_u4zp_to_u8,
                                                                                                  has_transpose,
                                                                                                  grouped,
                                                                                                  batched_weights,
                                                                                                  result_nodes);

        // A Reshape that regroups experts or channels, or weights broadcast across experts, match the pattern too;
        // the folded weights must have exactly the original [n_experts, N, K] shape.
        if (bgm_input_b->get_output_shape(0) != weights_shape) {
            return false;
        }

        auto new_bgm = std::make_shared<GatherMatmulCompressed>(pattern_map.at(activation),
                                                                bgm_input_b,
                                                                pattern_map.at(indices),
                                                                pattern_map.at(bias),
                                                                bgm_input_scale,
                                                                bgm_input_zp);

        const size_t IC = *(weights_shape.rbegin());
        const size_t OC = *(weights_shape.rbegin() + 1);
        size_t G = 1;
        if (grouped) {
            G = has_transpose ? *(scale_shape.rbegin() + 2) : *(scale_shape.rbegin() + 1);
        }
        if (supports_config && !supports_config(new_bgm, IC, OC, G)) {
            return false;
        }

        result_nodes.push_back(new_bgm);
        new_bgm->set_friendly_name(bgm->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), result_nodes);
        ov::replace_node(bgm, new_bgm);
        return true;
    };

    auto m = std::make_shared<Matcher>(gather_matmul, "ConvertGatherMatmulToGatherMatmulCompressed");
    this->register_matcher(m, callback);
}
