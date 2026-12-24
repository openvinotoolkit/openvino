// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mark_uniform_scatter_indices.hpp"

#include <cstdint>
#include <memory>

#include "openvino/core/except.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
namespace {

bool are_non_scatter_dims_unit(const ov::PartialShape& src_shape, const ov::PartialShape& dst_shape, int64_t axis) {
    const int64_t src_rank = src_shape.rank().get_length();
    const int64_t dst_rank = dst_shape.rank().get_length();
    OPENVINO_ASSERT(src_rank <= dst_rank, "MarkUniformScatterIndices: producer output rank must not be smaller than source rank");
    const int64_t offset = dst_rank - src_rank;
    for (int64_t d = offset; d < dst_rank; ++d) {
        if (d != axis && dst_shape[d] != 1 && src_shape[d - offset] != 1) {
            return false;
        }
    }
    return true;
}

}  // namespace

MarkUniformScatterIndices::MarkUniformScatterIndices() {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;

    auto src_m = any_input(has_static_rank());
    const auto broadcast_mode_m = attrs_match({{"mode", "numpy"}}) || attrs_match({{"mode", "bidirectional"}});
    auto broadcast_v3_m = wrap_type<ov::op::v3::Broadcast>({src_m, any_input()}, rank_more_than(0) && broadcast_mode_m);
    auto broadcast_v1_m = wrap_type<ov::op::v1::Broadcast>({src_m, any_input(), any_input()}, rank_more_than(0) && attrs_match({{"mode", "numpy"}}));
    auto tile_m = wrap_type<ov::op::v0::Tile>({src_m, any_input()}, rank_more_than(0));
    auto producer_m = broadcast_v3_m | broadcast_v1_m | tile_m;
    auto indices_m = optional<ov::op::v0::Convert>({producer_m});
    auto data_m = any_input(has_static_rank());
    auto axis_m = wrap_type<ov::op::v0::Constant>({}, shape_matches("[]") || shape_matches("[1]"));
    const auto has_reduction = attrs_match({{"reduction", "sum"}}) || attrs_match({{"reduction", "prod"}}) || attrs_match({{"reduction", "min"}}) ||
                               attrs_match({{"reduction", "max"}}) || attrs_match({{"reduction", "mean"}});
    auto scatter_m = wrap_type<ov::op::v12::ScatterElementsUpdate>({data_m, indices_m, any_input(), axis_m}, has_reduction);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto scatter = pattern_map.at(scatter_m).get_node_shared_ptr();
        if (transformation_callback(scatter)) {
            return false;
        }

        const auto axis_const = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(axis_m).get_node_shared_ptr());
        OPENVINO_ASSERT(axis_const, "MarkUniformScatterIndices: matched axis is expected to be v0::Constant");
        const auto axis_values = axis_const->cast_vector<int64_t>();
        OPENVINO_ASSERT(axis_values.size() == 1, "MarkUniformScatterIndices: axis constant must have 1 element");
        const int64_t axis = ov::util::try_normalize_axis(axis_values[0], pattern_map.at(data_m).get_partial_shape().rank(), *scatter);

        const auto& src_shape = pattern_map.at(src_m).get_partial_shape();
        const auto& dst_shape = pattern_map.at(producer_m).get_partial_shape();
        if (!are_non_scatter_dims_unit(src_shape, dst_shape, axis)) {
            return false;
        }

        scatter->get_rt_info()[SCATTER_UNIFORM_INDICES_KEY] = true;
        return false;
    };

    register_matcher(std::make_shared<Matcher>(scatter_m, "MarkUniformScatterIndices"), callback);
}

}  // namespace ov::intel_gpu
