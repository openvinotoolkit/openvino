// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "optimize_subsequent_reshapes.hpp"

#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

bool has_single_dynamic_dim(const ov::PartialShape& shape) {
    if (shape.rank().is_dynamic()) {
        return false;
    }

    if (shape.size() <= 1) {
        return false;
    }

    auto dynamic_dims = 0;
    for (size_t i = 0; i < shape.size(); i++) {
        dynamic_dims += shape[i].is_dynamic() ? 1 : 0;
    }

    return dynamic_dims == 1;
}

}  // namespace

OptimizeSubsequentReshapes::OptimizeSubsequentReshapes() {
    using namespace ov::pass::pattern;

    auto single_dynamic_dim = [](const Output<Node>& output) {
        return has_single_dynamic_dim(output.get_partial_shape());
    };

    auto first_reshape_data = any_input(single_dynamic_dim);
    auto first_reshape_pattern = any_input();
    auto first_reshape = wrap_type<ov::op::v1::Reshape>({ first_reshape_data, first_reshape_pattern });

    auto second_reshape_pattern = any_input();
    auto second_reshape = wrap_type<ov::op::v1::Reshape>({ first_reshape, second_reshape_pattern });

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto first_reshape_node = ov::as_type_ptr<ov::op::v1::Reshape>(pattern_map.at(first_reshape).get_node_shared_ptr());
        auto second_reshape_node = ov::as_type_ptr<ov::op::v1::Reshape>(pattern_map.at(second_reshape).get_node_shared_ptr());
        if (!first_reshape_node || !second_reshape_node || transformation_callback(second_reshape_node)) {
            return false;
        }

        auto is_shape_subgraph_only_for_second_pattern = [&](ov::Node* shape_of_node) {
            constexpr size_t max_bfs_nodes = 16;
            std::vector<ov::Node*> queue{shape_of_node};
            std::unordered_set<ov::Node*> visited{shape_of_node};

            for (size_t head = 0; head < queue.size(); ++head) {
                ov::Node* cur = queue[head];
                if (ov::is_type<ov::op::v0::Result>(cur)) {
                    return false;
                }
                bool has_consumer = false;
                for (const auto& out : cur->outputs()) {
                    for (const auto& next_in : out.get_target_inputs()) {
                        has_consumer = true;
                        ov::Node* next_node = next_in.get_node();
                        if (next_node == second_reshape_node.get()) {
                            if (next_in.get_index() != 1) {
                                return false;
                            }
                            continue;
                        }
                        if (ov::is_type<ov::op::v0::Result>(next_node) || next_node->get_output_size() == 0) {
                            return false;
                        }
                        if (visited.insert(next_node).second) {
                            if (visited.size() > max_bfs_nodes) {
                                return false;
                            }
                            queue.push_back(next_node);
                        }
                    }
                }
                if (!has_consumer) {
                    return false;
                }
            }
            return true;
        };

        for (const auto& target_input : first_reshape_node->output(0).get_target_inputs()) {
            ov::Node* target_node = target_input.get_node();
            if (target_node == second_reshape_node.get() && target_input.get_index() == 0) {
                continue;
            }
            if ((ov::is_type<ov::op::v3::ShapeOf>(target_node) || ov::is_type<ov::op::v0::ShapeOf>(target_node)) &&
                is_shape_subgraph_only_for_second_pattern(target_node)) {
                continue;
            }
            return false;
        }

        const auto first_input_out = first_reshape_node->input_value(0);
        const auto& input_ps = first_input_out.get_partial_shape();
        if (!has_single_dynamic_dim(input_ps)) {
            return false;
        }

        auto checked_mul = [](int64_t a, int64_t b, int64_t& out) -> bool {
            if (a <= 0 || b <= 0) {
                return false;
            }
            if (a > std::numeric_limits<int64_t>::max() / b) {
                return false;
            }
            out = a * b;
            return true;
        };

        auto static_dims_product = [&](const ov::PartialShape& ps) -> int64_t {
            int64_t total_dims = 1;
            for (const auto& dim : ps) {
                if (dim.is_static()) {
                    if (!checked_mul(total_dims, dim.get_length(), total_dims)) {
                        return -1;
                    }
                }
            }
            return total_dims;
        };

        const int64_t p0 = static_dims_product(input_ps);
        if (p0 <= 0) {
            return false;
        }

        enum class DimKind {
            Static,
            DynamicD,
            MinusOne
        };

        struct ResolvedDim {
            DimKind kind = DimKind::Static;
            int64_t val = 0;
        };

        std::vector<ResolvedDim> input_dims;
        input_dims.reserve(input_ps.size());
        size_t d_in = 0;
        for (size_t i = 0; i < input_ps.size(); ++i) {
            if (input_ps[i].is_dynamic()) {
                d_in = i;
                input_dims.push_back({DimKind::DynamicD, 0});
            } else {
                input_dims.push_back({DimKind::Static, input_ps[i].get_length()});
            }
        }
        const auto dyn_symbol = input_ps[d_in].get_symbol();

        auto strip_converts = [](ov::Output<ov::Node> out) {
            while (ov::is_type<ov::op::v0::Convert>(out.get_node()) &&
                   out.get_element_type().is_integral_number() &&
                   out.get_node()->get_input_element_type(0).is_integral_number()) {
                out = out.get_node()->input_value(0);
            }
            return out;
        };

        auto append_constant_pattern_vals = [](const ov::op::v0::Constant* const_op,
                                               bool special_zero,
                                               const std::vector<ResolvedDim>& cur_src_dims,
                                               std::vector<ResolvedDim>& out_dims) -> bool {
            if (!const_op || !const_op->get_element_type().is_integral_number()) {
                return false;
            }
            const auto vals = const_op->cast_vector<int64_t>();
            for (int64_t v : vals) {
                const size_t out_idx = out_dims.size();
                if (v == 0 && special_zero) {
                    if (out_idx >= cur_src_dims.size()) {
                        return false;
                    }
                    out_dims.push_back(cur_src_dims[out_idx]);
                } else if (v == -1) {
                    out_dims.push_back({DimKind::MinusOne, 0});
                } else if (v > 0) {
                    out_dims.push_back({DimKind::Static, v});
                } else {
                    return false;
                }
            }
            return true;
        };

        auto append_gather_shape_vals = [&](const ov::op::util::GatherBase* gather_op,
                                            bool allow_scalar,
                                            bool special_zero,
                                            const ov::Output<ov::Node>& cur_reshape_src_out,
                                            const std::vector<ResolvedDim>& cur_src_dims,
                                            std::vector<ResolvedDim>& out_dims) -> bool {
            if (!gather_op || gather_op->get_batch_dims() != 0) {
                return false;
            }

            const auto axis_out = strip_converts(gather_op->input_value(2));
            const auto* axis_const = ov::as_type<ov::op::v0::Constant>(axis_out.get_node());
            if (!axis_const || !axis_const->get_element_type().is_integral_number()) {
                return false;
            }
            const auto axis_vals = axis_const->cast_vector<int64_t>();
            if (axis_vals.size() != 1 || (axis_vals[0] != 0 && axis_vals[0] != -1)) {
                return false;
            }

            const auto idx_out = strip_converts(gather_op->input_value(1));
            const auto* idx_const = ov::as_type<ov::op::v0::Constant>(idx_out.get_node());
            if (!idx_const || !idx_const->get_element_type().is_integral_number()) {
                return false;
            }
            const auto& idx_shape = idx_const->get_shape();
            if (!(idx_shape.size() == 1 || (allow_scalar && idx_shape.empty()))) {
                return false;
            }
            const auto indices = idx_const->cast_vector<int64_t>();

            const auto data_out = strip_converts(gather_op->input_value(0));
            const ov::Node* shape_of_node = data_out.get_node();
            if (!ov::is_type<ov::op::v3::ShapeOf>(shape_of_node) && !ov::is_type<ov::op::v0::ShapeOf>(shape_of_node)) {
                return false;
            }

            const auto shape_src_out = shape_of_node->input_value(0);
            const auto& shape_src_ps = shape_src_out.get_partial_shape();
            if (shape_src_ps.rank().is_dynamic() || shape_src_ps.size() == 0) {
                return false;
            }

            const int64_t src_rank = static_cast<int64_t>(shape_src_ps.size());
            for (int64_t raw_idx : indices) {
                if (raw_idx < 0 && ov::is_type<ov::op::v1::Gather>(gather_op)) {
                    return false;
                }
                const int64_t idx = raw_idx < 0 ? raw_idx + src_rank : raw_idx;
                if (idx < 0 || idx >= src_rank) {
                    return false;
                }
                const size_t uidx = static_cast<size_t>(idx);
                ResolvedDim resolved{};
                if (shape_src_out == cur_reshape_src_out) {
                    if (uidx >= cur_src_dims.size()) {
                        return false;
                    }
                    resolved = cur_src_dims[uidx];
                } else if (shape_src_out == first_input_out) {
                    if (uidx >= input_dims.size()) {
                        return false;
                    }
                    resolved = input_dims[uidx];
                } else if (shape_src_ps[uidx].is_static()) {
                    const int64_t len = shape_src_ps[uidx].get_length();
                    if (len <= 0) {
                        return false;
                    }
                    resolved = {DimKind::Static, len};
                } else if (dyn_symbol != nullptr && ov::symbol::are_equal(shape_src_ps[uidx].get_symbol(), dyn_symbol)) {
                    resolved = {DimKind::DynamicD, 0};
                } else {
                    return false;
                }

                const size_t out_idx = out_dims.size();
                if (special_zero && resolved.kind == DimKind::DynamicD &&
                    (out_idx >= cur_src_dims.size() || cur_src_dims[out_idx].kind != DimKind::DynamicD)) {
                    return false;
                }
                out_dims.push_back(resolved);
            }
            return true;
        };

        auto resolve_reshape_dims = [&](const ov::op::v1::Reshape* reshape_op,
                                        const std::vector<ResolvedDim>& cur_src_dims,
                                        std::vector<ResolvedDim>& out_dims) -> bool {
            const auto& out_ps = reshape_op->get_output_partial_shape(0);
            if (out_ps.rank().is_dynamic() || out_ps.size() <= 1) {
                return false;
            }

            if (has_single_dynamic_dim(out_ps)) {
                if (static_dims_product(out_ps) != p0) {
                    return false;
                }
                out_dims.clear();
                out_dims.reserve(out_ps.size());
                for (const auto& dim : out_ps) {
                    if (dim.is_dynamic()) {
                        out_dims.push_back({DimKind::DynamicD, 0});
                    } else {
                        out_dims.push_back({DimKind::Static, dim.get_length()});
                    }
                }
                return true;
            }

            out_dims.clear();
            const auto pattern_out = strip_converts(reshape_op->input_value(1));
            const bool special_zero = reshape_op->get_special_zero();
            const auto cur_reshape_src_out = reshape_op->input_value(0);

            if (const auto* const_op = ov::as_type<ov::op::v0::Constant>(pattern_out.get_node())) {
                if (!append_constant_pattern_vals(const_op, special_zero, cur_src_dims, out_dims)) {
                    return false;
                }
            } else if (const auto* concat_op = ov::as_type<ov::op::v0::Concat>(pattern_out.get_node())) {
                const auto& concat_ps = concat_op->get_output_partial_shape(0);
                if (concat_ps.rank().is_dynamic() || concat_ps.size() != 1 ||
                    (concat_op->get_axis() != 0 && concat_op->get_axis() != -1)) {
                    return false;
                }
                for (size_t i = 0; i < concat_op->get_input_size(); ++i) {
                    const auto part_out = strip_converts(concat_op->input_value(i));
                    if (const auto* part_const = ov::as_type<ov::op::v0::Constant>(part_out.get_node())) {
                        if (!append_constant_pattern_vals(part_const, special_zero, cur_src_dims, out_dims)) {
                            return false;
                        }
                    } else if (const auto* gather_op = ov::as_type<ov::op::util::GatherBase>(part_out.get_node())) {
                        if (!append_gather_shape_vals(gather_op, false, special_zero, cur_reshape_src_out, cur_src_dims, out_dims)) {
                            return false;
                        }
                    } else if (const auto* unsqueeze_op = ov::as_type<ov::op::v0::Unsqueeze>(part_out.get_node())) {
                        const auto& unsq_ps = unsqueeze_op->get_output_partial_shape(0);
                        if (!unsq_ps.is_static() || unsq_ps.to_shape() != ov::Shape{1}) {
                            return false;
                        }
                        const auto unsq_in = strip_converts(unsqueeze_op->input_value(0));
                        if (const auto* scalar_const = ov::as_type<ov::op::v0::Constant>(unsq_in.get_node())) {
                            if (!scalar_const->get_shape().empty() ||
                                !append_constant_pattern_vals(scalar_const, special_zero, cur_src_dims, out_dims)) {
                                return false;
                            }
                        } else if (const auto* scalar_gather = ov::as_type<ov::op::util::GatherBase>(unsq_in.get_node())) {
                            if (!append_gather_shape_vals(scalar_gather, true, special_zero, cur_reshape_src_out, cur_src_dims, out_dims)) {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
            } else {
                return false;
            }

            if (out_dims.size() != out_ps.size()) {
                return false;
            }

            size_t dyn_count = 0;
            size_t minus_one_count = 0;
            size_t minus_one_idx = 0;
            int64_t static_prod = 1;
            for (size_t i = 0; i < out_dims.size(); ++i) {
                if (out_dims[i].kind == DimKind::DynamicD) {
                    ++dyn_count;
                } else if (out_dims[i].kind == DimKind::MinusOne) {
                    ++minus_one_count;
                    minus_one_idx = i;
                } else {
                    if (!checked_mul(static_prod, out_dims[i].val, static_prod)) {
                        return false;
                    }
                }
            }

            if (dyn_count != 1 || minus_one_count > 1) {
                return false;
            }

            if (minus_one_count == 1) {
                if (p0 % static_prod != 0) {
                    return false;
                }
                out_dims[minus_one_idx] = {DimKind::Static, p0 / static_prod};
            } else if (static_prod != p0) {
                return false;
            }

            for (size_t i = 0; i < out_dims.size(); ++i) {
                if (out_dims[i].kind == DimKind::Static && !out_ps[i].compatible(out_dims[i].val)) {
                    return false;
                }
            }
            return true;
        };

        std::vector<ResolvedDim> r1_dims;
        if (!resolve_reshape_dims(first_reshape_node.get(), input_dims, r1_dims)) {
            return false;
        }

        std::vector<ResolvedDim> r2_dims;
        if (!resolve_reshape_dims(second_reshape_node.get(), r1_dims, r2_dims)) {
            return false;
        }

        std::vector<int32_t> new_pattern;
        new_pattern.reserve(r2_dims.size());
        for (const auto& dim : r2_dims) {
            if (dim.kind == DimKind::DynamicD) {
                new_pattern.push_back(-1);
            } else {
                if (dim.val <= 0 || dim.val > std::numeric_limits<int32_t>::max()) {
                    return false;
                }
                new_pattern.push_back(static_cast<int32_t>(dim.val));
            }
        }

        auto new_pattern_const = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{new_pattern.size()}, new_pattern);
        auto new_reshape = std::make_shared<ov::op::v1::Reshape>(first_input_out, new_pattern_const, false);
        new_reshape->set_friendly_name(second_reshape_node->get_friendly_name());

        ov::replace_node(second_reshape_node, new_reshape);
        copy_runtime_info({first_reshape_node, second_reshape_node}, {new_pattern_const, new_reshape});
        register_new_node(new_reshape);

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(second_reshape, "OptimizeSubsequentReshapes");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
