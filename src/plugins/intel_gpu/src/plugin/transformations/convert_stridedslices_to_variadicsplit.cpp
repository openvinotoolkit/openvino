// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convert_stridedslices_to_variadicsplit.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <vector>

#include "intel_gpu/op/fully_connected.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

ConvertStridedSlicesToVariadicSplit::ConvertStridedSlicesToVariadicSplit() {
    using namespace ov::pass::pattern;

    constexpr size_t min_slices_to_fuse = 2;
    constexpr size_t max_slices_to_fuse = 8;

    auto fc_predicate = [](const ov::Output<ov::Node>& output) -> bool {
        const auto& out_ps = output.get_partial_shape();
        if (out_ps.rank().is_dynamic() || out_ps.rank().get_length() < 1) {
            return false;
        }
        size_t slice_count = 0;
        for (const auto& target_input : output.get_target_inputs()) {
            auto* user = target_input.get_node();
            if (ov::is_type<ov::op::util::ShapeOfBase>(user)) {
                continue;
            }
            if (target_input.get_index() == 0 && ov::is_type<ov::op::v1::StridedSlice>(user)) {
                ++slice_count;
                continue;
            }
            return false;
        }
        return slice_count >= min_slices_to_fuse && slice_count <= max_slices_to_fuse;
    };

    // Matches both op::FullyConnected and op::FullyConnectedCompressed (subclass) regardless of optional inputs.
    auto fully_connected_m = wrap_type<op::FullyConnected>(fc_predicate);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto fc = m.get_match_root();
        if (transformation_callback(fc)) {
            return false;
        }

        const auto src_output = fc->output(0);
        const auto& in_ps = src_output.get_partial_shape();
        if (in_ps.rank().is_dynamic() || in_ps.rank().get_length() < 1) {
            return false;
        }
        const size_t rank = static_cast<size_t>(in_ps.rank().get_length());

        std::vector<std::shared_ptr<ov::op::v1::StridedSlice>> raw_slices;
        for (const auto& target_input : src_output.get_target_inputs()) {
            auto* user = target_input.get_node();
            if (ov::is_type<ov::op::util::ShapeOfBase>(user)) {
                continue;
            }
            auto ss = ov::as_type_ptr<ov::op::v1::StridedSlice>(user->shared_from_this());
            if (!ss || target_input.get_index() != 0) {
                return false;
            }
            raw_slices.push_back(std::move(ss));
        }

        if (raw_slices.size() < min_slices_to_fuse || raw_slices.size() > max_slices_to_fuse) {
            return false;
        }

        auto is_mask_all_zeros = [](const std::vector<int64_t>& mask) -> bool {
            return std::all_of(mask.begin(), mask.end(), [](int64_t v) { return v == 0; });
        };

        struct SliceSegment {
            std::shared_ptr<ov::op::v1::StridedSlice> node;
            int64_t begin;
            int64_t end;
        };

        std::vector<SliceSegment> segments;
        segments.reserve(raw_slices.size());
        std::optional<size_t> common_split_axis;

        for (const auto& ss : raw_slices) {
            if (!is_mask_all_zeros(ss->get_shrink_axis_mask()) ||
                !is_mask_all_zeros(ss->get_new_axis_mask()) ||
                !is_mask_all_zeros(ss->get_ellipsis_mask())) {
                return false;
            }

            const auto& out_ps = ss->get_output_partial_shape(0);
            if (out_ps.rank().is_dynamic() || static_cast<size_t>(out_ps.rank().get_length()) != rank) {
                return false;
            }

            if (ss->get_input_size() >= 4 && !ov::op::util::is_constant_and_all_values_equal_int(ss->input_value(3), 1)) {
                return false;
            }

            const auto begin_const = ov::util::get_constant_from_source(ss->input_value(1));
            const auto end_const = ov::util::get_constant_from_source(ss->input_value(2));
            if (!begin_const || !end_const) {
                return false;
            }

            const auto begin_vals = begin_const->cast_vector<int64_t>();
            const auto end_vals = end_const->cast_vector<int64_t>();
            if (begin_vals.empty() || begin_vals.size() != end_vals.size() || begin_vals.size() > rank) {
                return false;
            }

            const auto end_et = ss->get_input_element_type(2);
            const int64_t end_max_sentinel = (end_et == ov::element::i32)
                                                 ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                                                 : std::numeric_limits<int64_t>::max();

            const auto& begin_mask = ss->get_begin_mask();
            const auto& end_mask = ss->get_end_mask();

            std::optional<size_t> slice_axis;
            int64_t seg_begin = 0;
            int64_t seg_end = 0;

            for (size_t d = 0; d < rank; ++d) {
                const bool b_masked = (d >= begin_vals.size()) || (d < begin_mask.size() && begin_mask[d] != 0);
                const bool e_masked = (d >= end_vals.size()) || (d < end_mask.size() && end_mask[d] != 0);

                const bool is_full_begin = b_masked || (begin_vals[d] == 0);
                const bool is_max_end = !e_masked &&
                                        (end_vals[d] == end_max_sentinel ||
                                         end_vals[d] == static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
                const bool is_full_static_end = !e_masked && in_ps[d].is_static() && (end_vals[d] >= in_ps[d].get_length());
                const bool is_full_end = e_masked || is_max_end || is_full_static_end;

                if (is_full_begin && is_full_end) {
                    continue;
                }

                // Reject multi-axis slicing or slicing along a dynamic dimension.
                if (slice_axis.has_value() || !in_ps[d].is_static()) {
                    return false;
                }

                const int64_t dim_len = in_ps[d].get_length();
                if (dim_len <= 0) {
                    return false;
                }

                int64_t b = b_masked ? 0 : begin_vals[d];
                if (b < 0) {
                    b += dim_len;
                }
                b = std::clamp<int64_t>(b, 0, dim_len);

                int64_t e = (e_masked || is_max_end) ? dim_len : end_vals[d];
                if (e < 0) {
                    e += dim_len;
                }
                e = std::clamp<int64_t>(e, 0, dim_len);

                if (e <= b || (e - b) >= dim_len) {
                    return false;
                }
                if (!out_ps[d].is_static() || out_ps[d].get_length() != (e - b)) {
                    return false;
                }

                slice_axis = d;
                seg_begin = b;
                seg_end = e;
            }

            if (!slice_axis.has_value()) {
                return false;
            }
            if (!common_split_axis.has_value()) {
                common_split_axis = slice_axis;
            } else if (*common_split_axis != *slice_axis) {
                return false;
            }

            segments.push_back({ss, seg_begin, seg_end});
        }

        if (!common_split_axis.has_value()) {
            return false;
        }

        // Sort StridedSlice consumers by ascending start offset so VariadicSplit outputs map to the right port.
        std::sort(segments.begin(), segments.end(), [](const SliceSegment& lhs, const SliceSegment& rhs) {
            return lhs.begin < rhs.begin;
        });

        const int64_t total_length = in_ps[*common_split_axis].get_length();
        int64_t expected_begin = 0;
        std::vector<int64_t> split_lengths;
        split_lengths.reserve(segments.size());
        for (const auto& seg : segments) {
            if (seg.begin != expected_begin || seg.end <= seg.begin) {
                return false;
            }
            split_lengths.push_back(seg.end - seg.begin);
            expected_begin = seg.end;
        }
        if (expected_begin != total_length) {
            return false;
        }

        const int64_t axis_val = static_cast<int64_t>(*common_split_axis);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {axis_val});
        auto split_lengths_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{split_lengths.size()}, split_lengths);
        auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(src_output, axis_const, split_lengths_const);
        variadic_split->set_friendly_name(fc->get_friendly_name() + "_split");

        ov::NodeVector strided_slice_nodes;
        strided_slice_nodes.reserve(segments.size());
        for (const auto& seg : segments) {
            strided_slice_nodes.push_back(seg.node);
        }
        ov::copy_runtime_info(strided_slice_nodes, variadic_split);
        register_new_node(variadic_split);

        for (size_t i = 0; i < segments.size(); ++i) {
            segments[i].node->output(0).replace(variadic_split->output(i));
            segments[i].node->clear_control_dependencies();
        }

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(fully_connected_m, "ConvertStridedSlicesToVariadicSplit");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
