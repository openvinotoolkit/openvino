// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_moe_scatter_reduce.hpp"

#include <memory>

#include "intel_gpu/op/moe_scatter_reduce.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"

namespace ov::intel_gpu {
using namespace ov::pass::pattern;
using namespace ov::op;

FuseMoEScatterReduce::FuseMoEScatterReduce() {
    auto row_lut_m = any_input(rank_equals(1) && type_matches_any({ov::element::i32, ov::element::i64}));
    auto data_m = any_input(has_static_dim(1) && shape_matches("[?, H]"));
    auto rows_m = wrap_type<v7::Gather, v8::Gather>({data_m, row_lut_m, 0}, consumers_count(1), {{"batch_dims", 0}});

    auto weights_m = any_input(has_static_dim(1) && shape_matches("[?, K]"));
    auto flat_weights_m = wrap_type<v1::Reshape>({weights_m, any_input()}, rank_equals(1) && consumers_count(1));
    auto col_weights_m = wrap_type<v0::Unsqueeze>({flat_weights_m, any_input()}, shape_matches("[?, 1]") && consumers_count(1));
    // MoEScatterReduce takes a weight per row, while for K = 1 the Multiply can also broadcast one weight to all the rows
    auto weight_per_row = [](PatternSymbolMap& symbols, const Output<Node>& output) {
        if (symbols.at("K") != PatternSymbolValue(int64_t{1})) {
            return true;
        }
        const auto& rows = output.get_node()->get_input_partial_shape(0)[0];
        const auto& weights = output.get_node()->get_input_partial_shape(1)[0];
        return (rows.is_static() && rows == weights) || ov::symbol::are_equal(rows.get_symbol(), weights.get_symbol());
    };
    auto weighted_m = wrap_type<v1::Multiply>({rows_m, col_weights_m}, consumers_count(1) && weight_per_row);
    auto split_m = wrap_type<v1::Reshape>({weighted_m, any_input()}, shape_matches("[?, K, H]") && consumers_count(1));
    auto reduces_axis_1 = [](const Output<Node>& output) {
        const auto reduce = ov::as_type_ptr<v1::ReduceSum>(output.get_node_shared_ptr());
        return reduce->reduction_axes_constant() && reduce->get_reduction_axes() == ov::AxisSet{1};
    };
    auto reduce_m = wrap_type<v1::ReduceSum>({split_m, wrap_type<v0::Constant>()}, reduces_axis_1, {{"keep_dims", false}});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto reduce = m.get_match_root();
        if (transformation_callback(reduce)) {
            return false;
        }
        const auto& pm = m.get_pattern_value_map();
        auto combine = std::make_shared<ov::intel_gpu::op::MoEScatterReduce>(pm.at(data_m), pm.at(weights_m), pm.at(row_lut_m));
        combine->set_friendly_name(reduce->get_friendly_name());
        ov::copy_runtime_info({pm.at(rows_m).get_node_shared_ptr(), pm.at(weighted_m).get_node_shared_ptr(), pm.at(split_m).get_node_shared_ptr(), reduce},
                              combine);
        ov::replace_node(reduce, combine);
        return true;
    };

    auto m = std::make_shared<Matcher>(reduce_m, "FuseMoEScatterReduce");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
