// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/reduce_l2_decomposition.hpp"

#include <memory>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

using ov::pass::pattern::Matcher;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace v5 = ov::op::v5;
ov::pass::ReduceL2Decomposition::ReduceL2Decomposition() {
    MATCHER_SCOPE(ReduceL2Decomposition);
    // decomposes ReduceL2 operations into sqrt(ReduceSum(x * x))
    auto reduce_l2 = ov::pass::pattern::wrap_type<v4::ReduceL2>();

    matcher_pass_callback callback = [=, this](Matcher& m) {
        auto& pattern_to_output = m.get_pattern_value_map();
        auto reduce_l2_node = ov::as_type_ptr<v4::ReduceL2>(pattern_to_output.at(reduce_l2).get_node_shared_ptr());

        if (reduce_l2_node == nullptr || transformation_callback(reduce_l2_node)) {
            return false;
        }

        // The squares and their sum can be out of the range of an integer type although the norm is not (20 * 20 does
        // not fit u8), so integer inputs are computed in f32. The norm is rounded, as by Sqrt of an integer type.
        auto data = reduce_l2_node->input_value(0);
        const auto data_type = data.get_element_type();
        const bool compute_in_f32 = data_type.is_integral_number();
        ov::NodeVector new_nodes;
        if (compute_in_f32) {
            data = std::make_shared<v0::Convert>(data, ov::element::f32);
            new_nodes.push_back(data.get_node_shared_ptr());
        }

        auto const_2 = v0::Constant::create(data.get_element_type(), Shape{}, {2.0f});
        auto square = std::make_shared<v1::Power>(data, const_2);
        auto reduce_sum =
            register_new_node<v1::ReduceSum>(square, reduce_l2_node->input_value(1), reduce_l2_node->get_keep_dims());
        std::shared_ptr<ov::Node> result = std::make_shared<v0::Sqrt>(reduce_sum);
        new_nodes.insert(new_nodes.end(), {result, reduce_sum, square, const_2});
        if (compute_in_f32) {
            const auto round = std::make_shared<v5::Round>(result, v5::Round::RoundMode::HALF_AWAY_FROM_ZERO);
            result = std::make_shared<v0::Convert>(round, data_type);
            new_nodes.insert(new_nodes.end(), {round, result});
        }
        result->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::NodeVector rt_info_from_nodes{reduce_l2_node};
        const auto reduce_l2_input_1 = reduce_l2_node->input_value(1).get_node();
        if (ov::op::util::is_constant(reduce_l2_input_1))
            rt_info_from_nodes.emplace_back(reduce_l2_input_1->shared_from_this());
        ov::copy_runtime_info(rt_info_from_nodes, new_nodes);
        ov::replace_node(m.get_match_root(), result);
        return true;
    };

    auto m = std::make_shared<Matcher>(reduce_l2, matcher_name);
    register_matcher(m, callback);
}
