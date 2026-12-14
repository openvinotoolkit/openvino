// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convert_stridedslices_to_variadicsplit.hpp"

#include <algorithm>
#include <unordered_set>
#include <vector>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

ConvertStridedSlicesToVariadicSplit::ConvertStridedSlicesToVariadicSplit() {
    using namespace ov::pass::pattern;

    auto fc_predicate = [](const ov::Output<ov::Node>& output) -> bool {
        const auto fc = ov::as_type_ptr<op::FullyConnectedCompressed>(output.get_node_shared_ptr());
        if (!fc) {
            return false;
        }
        const auto& target_inputs = output.get_target_inputs();
        if (target_inputs.size() < 2) {
            return false;
        }
        std::unordered_set<const ov::Node*> seen_users;
        seen_users.reserve(target_inputs.size());
        for (const auto& target_in : target_inputs) {
            const auto* user = target_in.get_node();
            if (target_in.get_index() != 0 || (!ov::is_type<ov::op::v1::StridedSlice>(user) && !ov::is_type<ov::op::v8::Slice>(user)) ||
                !seen_users.insert(user).second) {
                return false;
            }
        }
        return true;
    };

    auto fully_connected_compressed_m = wrap_type<op::FullyConnectedCompressed>(fc_predicate);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        auto fc = ov::as_type_ptr<op::FullyConnectedCompressed>(m.get_match_root());
        if (!fc) {
            return false;
        }

        const auto& fc_ps = fc->get_output_partial_shape(0);
        if (!fc_ps.rank().is_static() || fc_ps.rank().get_length() < 1 || !fc_ps[fc_ps.rank().get_length() - 1].is_static()) {
            return false;
        }
        const int64_t rank = fc_ps.rank().get_length();
        const int64_t total_length = fc_ps[rank - 1].get_length();
        if (total_length <= 0) {
            return false;
        }

        struct SliceInfo {
            int64_t begin;
            int64_t end;
            int64_t split_len;
            std::shared_ptr<ov::Node> node;
        };

        auto clamp_bound = [total_length](int64_t v) -> int64_t {
            if (v < 0) {
                return v <= -total_length ? 0 : v + total_length;
            }
            return std::min<int64_t>(v, total_length);
        };

        auto all_zero = [](const std::vector<int64_t>& mask) -> bool {
            return std::all_of(mask.begin(), mask.end(), [](int64_t v) {
                return v == 0;
            });
        };

        const auto& target_inputs = fc->output(0).get_target_inputs();
        if (target_inputs.size() < 2) {
            return false;
        }

        std::vector<SliceInfo> slices;
        slices.reserve(target_inputs.size());
        for (const auto& target_in : target_inputs) {
            auto slice_node = target_in.get_node()->shared_from_this();
            const auto& input_ps = slice_node->get_input_partial_shape(0);
            const auto& output_ps = slice_node->get_output_partial_shape(0);
            if (!input_ps.rank().is_static() || !output_ps.rank().is_static() || input_ps.rank().get_length() != rank ||
                output_ps.rank().get_length() != rank || !output_ps[rank - 1].is_static()) {
                return false;
            }

            const int64_t split_len = output_ps[rank - 1].get_length();
            if (split_len <= 0) {
                return false;
            }

            int64_t begin = 0;
            int64_t end = 0;
            if (const auto ss = ov::as_type_ptr<ov::op::v1::StridedSlice>(slice_node)) {
                if (!all_zero(ss->get_shrink_axis_mask()) || !all_zero(ss->get_new_axis_mask()) || !all_zero(ss->get_ellipsis_mask())) {
                    return false;
                }
                if (ss->get_input_size() == 4 && !ov::op::util::is_constant_and_all_values_equal_int(ss->input_value(3), 1)) {
                    return false;
                }

                const auto begin_c = ov::util::get_constant_from_source(ss->input_value(1));
                const auto end_c = ov::util::get_constant_from_source(ss->input_value(2));
                if (!begin_c || !end_c) {
                    return false;
                }
                const auto begin_vals = begin_c->cast_vector<int64_t>();
                const auto end_vals = end_c->cast_vector<int64_t>();
                const auto& begin_mask = ss->get_begin_mask();
                const auto& end_mask = ss->get_end_mask();
                const auto urank = static_cast<size_t>(rank);
                if (begin_vals.size() != urank || end_vals.size() != urank || begin_mask.size() != urank || end_mask.size() != urank) {
                    return false;
                }
                for (size_t i = 0; i + 1 < urank; ++i) {
                    if (begin_mask[i] == 0 || end_mask[i] == 0) {
                        return false;
                    }
                }

                begin = (begin_mask.back() != 0) ? 0 : clamp_bound(begin_vals.back());
                end = (end_mask.back() != 0) ? total_length : clamp_bound(end_vals.back());
            } else if (const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(slice_node)) {
                const auto start_c = ov::util::get_constant_from_source(slice->input_value(1));
                const auto stop_c = ov::util::get_constant_from_source(slice->input_value(2));
                const auto step_c = ov::util::get_constant_from_source(slice->input_value(3));
                if (!start_c || !stop_c || !step_c) {
                    return false;
                }
                const auto starts = start_c->cast_vector<int64_t>();
                const auto stops = stop_c->cast_vector<int64_t>();
                const auto steps = step_c->cast_vector<int64_t>();
                if (starts.size() != 1 || stops.size() != 1 || steps.size() != 1 || steps[0] != 1) {
                    return false;
                }
                int64_t axis = 0;
                if (slice->get_input_size() == 5) {
                    const auto axes_c = ov::util::get_constant_from_source(slice->input_value(4));
                    if (!axes_c) {
                        return false;
                    }
                    const auto axes = axes_c->cast_vector<int64_t>();
                    if (axes.size() != 1) {
                        return false;
                    }
                    axis = axes[0] < 0 ? axes[0] + rank : axes[0];
                }
                if (axis != rank - 1) {
                    return false;
                }

                begin = clamp_bound(starts[0]);
                end = clamp_bound(stops[0]);
            } else {
                return false;
            }

            if ((end - begin) != split_len) {
                return false;
            }
            slices.push_back({begin, end, split_len, std::move(slice_node)});
        }

        std::sort(slices.begin(), slices.end(), [](const SliceInfo& a, const SliceInfo& b) {
            return a.begin < b.begin;
        });

        if (slices.front().begin != 0 || slices.back().end != total_length) {
            return false;
        }
        for (size_t i = 1; i < slices.size(); ++i) {
            if (slices[i].begin != slices[i - 1].end) {
                return false;
            }
        }

        std::vector<int64_t> split_lengths;
        ov::NodeVector slice_nodes;
        split_lengths.reserve(slices.size());
        slice_nodes.reserve(slices.size());
        for (const auto& s : slices) {
            split_lengths.push_back(s.split_len);
            slice_nodes.push_back(s.node);
        }

        auto name = fc->get_friendly_name() + "_split";
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {rank - 1});
        auto split_lengths_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{slices.size()}, split_lengths);
        auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(fc, axis_const, split_lengths_const);
        variadic_split->set_friendly_name(name);
        ov::copy_runtime_info(slice_nodes, variadic_split);

        for (size_t i = 0; i < slices.size(); ++i) {
            slices[i].node->output(0).replace(variadic_split->output(i));
            slices[i].node->clear_control_dependencies();
        }

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(fully_connected_compressed_m, "ConvertStridedSlicesToVariadicSplit");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
