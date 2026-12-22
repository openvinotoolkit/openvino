// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convert_index_copy_to_scatter_update.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::npuw::bagel {

ConvertIndexCopyToScatterUpdate::ConvertIndexCopyToScatterUpdate() {
    using namespace ov::pass::pattern;

    auto data_m = any_input();
    auto index_m = any_input(rank_equals(1));
    auto axes_m = wrap_type<ov::op::v0::Constant>();
    auto bcast_m = wrap_type<ov::op::v1::Broadcast>({index_m, any_input(), axes_m});
    auto updates_m = any_input();
    auto axis_m = wrap_type<ov::op::v0::Constant>();
    auto seu_m = wrap_type<ov::op::v12::ScatterElementsUpdate>({data_m, bcast_m, updates_m, axis_m});

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto seu =
            ov::as_type_ptr<ov::op::v12::ScatterElementsUpdate>(pattern_map.at(seu_m).get_node_shared_ptr());
        const auto bcast = ov::as_type_ptr<ov::op::v1::Broadcast>(pattern_map.at(bcast_m).get_node_shared_ptr());
        const auto axes = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(axes_m).get_node_shared_ptr());
        const auto axis = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(axis_m).get_node_shared_ptr());
        if (!seu || !bcast || !axes || !axis) {
            return false;
        }
        if (seu->get_reduction() != ov::op::v12::ScatterElementsUpdate::Reduction::NONE ||
            axis->cast_vector<int64_t>() != std::vector<int64_t>{0} ||
            bcast->get_broadcast_spec().m_type != ov::op::AutoBroadcastType::NONE ||
            axes->cast_vector<int64_t>() != std::vector<int64_t>{0}) {
            return false;
        }

        const auto index = pattern_map.at(index_m);
        const auto& data_shape = seu->get_input_partial_shape(0);
        if (data_shape.rank().is_dynamic() || data_shape.size() < 2) {
            return false;
        }
        // Explicit Broadcast may expand a singleton index to several rows, which ScatterUpdate can't express:
        // only rewrite once the index provably holds one entry per update row
        const auto& updates_shape = seu->get_input_partial_shape(2);
        const auto& index_len = index.get_partial_shape()[0];
        if (updates_shape.rank() != data_shape.rank() || index_len.is_dynamic() || updates_shape[0].is_dynamic() ||
            index_len != updates_shape[0] ||
            !std::equal(data_shape.begin() + 1, data_shape.end(), updates_shape.begin() + 1)) {
            return false;
        }

        // Rows are flattened to 2D so every rank maps to the same [N, M] row scatter
        std::vector<int64_t> row_shape{0};
        std::vector<int64_t> full_shape{0};
        int64_t row = 1;
        for (std::size_t d = 1; d < data_shape.size(); ++d) {
            if (data_shape[d].is_dynamic()) {
                return false;
            }
            row *= data_shape[d].get_length();
            full_shape.push_back(data_shape[d].get_length());
        }
        row_shape.push_back(row);

        const auto flat = [&](const ov::Output<ov::Node>& value, const std::vector<int64_t>& shape) {
            const auto target = ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape);
            return std::make_shared<ov::op::v1::Reshape>(value, target, true)->output(0);
        };
        const auto zero = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
        const auto scatter = std::make_shared<ov::op::v3::ScatterUpdate>(flat(seu->input_value(0), row_shape),
                                                                         index,
                                                                         flat(seu->input_value(2), row_shape),
                                                                         zero);
        const auto result = flat(scatter, full_shape).get_node_shared_ptr();
        result->set_friendly_name(seu->get_friendly_name());
        ov::copy_runtime_info(
            seu,
            {scatter->get_input_node_shared_ptr(0), scatter->get_input_node_shared_ptr(2), scatter, result});
        ov::replace_node(seu, result);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(seu_m, "ConvertIndexCopyToScatterUpdate"), callback);
}

}  // namespace ov::npuw::bagel
