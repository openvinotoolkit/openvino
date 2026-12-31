// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convert_index_copy_to_scatter_update.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::npuw::bagel {

ConvertIndexCopyToScatterUpdate::ConvertIndexCopyToScatterUpdate() {
    MATCHER_SCOPE(ConvertIndexCopyToScatterUpdate);
    using namespace ov::pass::pattern;

    const auto is_integral = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            return out.get_element_type().is_integral_number();
        },
        "is_integral_number");

    auto data_m = any_input(rank_more_than(1));
    auto index_m = any_input(rank_equals(1) && has_static_dim(0) && is_integral);
    auto axes_m = wrap_type<ov::op::v0::Constant>(value_matches("0"));
    auto bcast_m = wrap_type<ov::op::v1::Broadcast>({index_m, any_input(), axes_m}, attrs_match({{"mode", "none"}}));
    auto updates_m = any_input(rank_more_than(1) && has_static_dim(0));
    auto axis_m = wrap_type<ov::op::v0::Constant>(value_matches("0"));
    auto seu_m = wrap_type<ov::op::v12::ScatterElementsUpdate>({data_m, bcast_m, updates_m, axis_m},
                                                               attrs_match({{"reduction", "none"}}));

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto seu =
            ov::as_type_ptr<ov::op::v12::ScatterElementsUpdate>(pattern_map.at(seu_m).get_node_shared_ptr());
        OPENVINO_ASSERT(seu, "ConvertIndexCopyToScatterUpdate: matched node is expected to be ScatterElementsUpdate");
        if (transformation_callback(seu)) {
            return false;
        }

        const auto index = pattern_map.at(index_m);
        const auto& data_shape = seu->get_input_partial_shape(0);
        // Explicit Broadcast may expand a singleton index to several rows, which ScatterUpdate can't express:
        // only rewrite once the index provably holds one entry per update row
        const auto& updates_shape = seu->get_input_partial_shape(2);
        if (updates_shape.rank() != data_shape.rank() || index.get_partial_shape()[0] != updates_shape[0] ||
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

        // ScatterElementsUpdate-12 allows negative indices ([-N, -1] -> [0, N - 1]), while
        // ScatterUpdate-3 forbids negative indices. Normalize signed indices against axis-0 length.
        const auto idx_type = index.get_element_type();
        ov::Output<ov::Node> normalized_index = index;
        ov::NodeVector extra_nodes;
        if (idx_type.is_signed()) {
            if (const auto idx_const = ov::as_type_ptr<ov::op::v0::Constant>(index.get_node_shared_ptr())) {
                const auto values = idx_const->cast_vector<int64_t>();
                if (std::any_of(values.begin(), values.end(), [](int64_t v) {
                        return v < 0;
                    })) {
                    if (data_shape[0].is_dynamic()) {
                        return false;
                    }
                    const int64_t axis0_len = data_shape[0].get_length();
                    std::vector<int64_t> norm_values;
                    norm_values.reserve(values.size());
                    for (int64_t v : values) {
                        if (v < -axis0_len) {
                            return false;
                        }
                        norm_values.push_back(v < 0 ? v + axis0_len : v);
                    }
                    const auto norm_const =
                        ov::op::v0::Constant::create(ov::element::i64, idx_const->get_shape(), norm_values);
                    extra_nodes.push_back(norm_const);
                    normalized_index = norm_const;
                }
            } else {
                if (data_shape[0].is_dynamic()) {
                    return false;
                }
                const int64_t axis0_len = data_shape[0].get_length();
                if (idx_type.bitwidth() < 64) {
                    const int64_t max_val = (int64_t{1} << (idx_type.bitwidth() - 1)) - 1;
                    if (axis0_len > max_val) {
                        return false;
                    }
                }
                const auto zero_idx = ov::op::v0::Constant::create(idx_type, {}, {0});
                const auto dim0 = ov::op::v0::Constant::create(idx_type, {}, {axis0_len});
                const auto is_neg = std::make_shared<ov::op::v1::Less>(index, zero_idx);
                const auto shifted = std::make_shared<ov::op::v1::Add>(index, dim0);
                const auto select = std::make_shared<ov::op::v1::Select>(is_neg, shifted, index);
                extra_nodes.insert(extra_nodes.end(), {zero_idx, dim0, is_neg, shifted, select});
                normalized_index = select;
            }
        }

        const auto flat = [&](const ov::Output<ov::Node>& value, const std::vector<int64_t>& shape) {
            const auto target = ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape);
            return std::make_shared<ov::op::v1::Reshape>(value, target, true)->output(0);
        };
        const auto zero = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
        const auto scatter = std::make_shared<ov::op::v3::ScatterUpdate>(flat(seu->input_value(0), row_shape),
                                                                         normalized_index,
                                                                         flat(seu->input_value(2), row_shape),
                                                                         zero);
        const auto result = flat(scatter, full_shape).get_node_shared_ptr();
        result->set_friendly_name(seu->get_friendly_name());
        extra_nodes.insert(
            extra_nodes.end(),
            {scatter->get_input_node_shared_ptr(0), scatter->get_input_node_shared_ptr(2), scatter, result});
        ov::copy_runtime_info(seu, extra_nodes);
        ov::replace_node(seu, result);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(seu_m, matcher_name), callback);
}

}  // namespace ov::npuw::bagel
