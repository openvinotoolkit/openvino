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
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "transformations/op_conversions/convert_fc_to_compressed.hpp"
#include "transformations/pattern_blocks/compressed_weights_block.hpp"
#include "transformations/utils/utils.hpp"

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
        bool batched_weights = weights_shape.size() == 3 && weights_shape[0] > 1;
        auto scale_shape = weights_block->get_anchor("mul_const", pattern_map).value().get_shape();
        bool grouped = scale_shape.size() == weights_shape.size() + 1;

        ov::NodeVector result_nodes;
        const auto [bgm_input_b, bgm_input_scale, bgm_input_zp] =
            ov::pass::ConvertFullyConnectedToFullyConnectedCompressed::process_compressed_weights(weights_block,
                                                                                                  pattern_map,
                                                                                                  convert_u4zp_to_u8,
                                                                                                  has_transpose,
                                                                                                  grouped,
                                                                                                  batched_weights,
                                                                                                  result_nodes);

        auto zp_for_bgm = bgm_input_zp;
        if (bgm_input_b->get_output_element_type(0) == ov::element::u3 &&
            zp_for_bgm->get_output_element_type(0) == ov::element::u3 &&
            ov::shape_size(zp_for_bgm->get_output_shape(0)) == 1) {
            // oneDNN stores a common u3 zero point as one byte, without expanding it per group.
            zp_for_bgm = ov::op::util::make_try_fold<ov::op::v0::Convert>(zp_for_bgm, ov::element::u8);
            result_nodes.push_back(zp_for_bgm);
        }

        auto new_bgm = std::make_shared<GatherMatmulCompressed>(pattern_map.at(activation),
                                                                bgm_input_b,
                                                                pattern_map.at(indices),
                                                                pattern_map.at(bias),
                                                                bgm_input_scale,
                                                                zp_for_bgm);

        const size_t IC = *(weights_shape.rbegin());
        const size_t OC = *(weights_shape.rbegin() + 1);
        const size_t group_size = ov::pass::ConvertFullyConnectedToFullyConnectedCompressed::get_ic_group_size(
            IC,
            bgm_input_scale->get_output_shape(0));
        if (supports_config && !supports_config(new_bgm, IC, OC, group_size)) {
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
