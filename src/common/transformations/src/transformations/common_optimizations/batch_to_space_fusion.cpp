// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/batch_to_space_fusion.hpp"

#include <algorithm>
#include <memory>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/batch_to_space.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/depth_to_space.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;

namespace ov::pass {

BatchToSpaceFusion::BatchToSpaceFusion() {
    MATCHER_SCOPE(BatchToSpaceFusion);
    // BatchToSpace crops have no equivalent of the StridedSlice masks. An unset mask may be empty or all zeros, so
    // attrs_match, which compares exact values, cannot express this.
    auto has_no_masks = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            const auto slice = ov::as_type_ptr<v1::StridedSlice>(output.get_node_shared_ptr());
            if (!slice)
                return false;
            for (const auto& mask : {slice->get_begin_mask(),
                                     slice->get_end_mask(),
                                     slice->get_new_axis_mask(),
                                     slice->get_shrink_axis_mask(),
                                     slice->get_ellipsis_mask()}) {
                if (std::any_of(mask.begin(), mask.end(), [](int64_t v) {
                        return v != 0;
                    }))
                    return false;
            }
            return true;
        },
        "has_no_masks");

    auto data_pattern = pattern::any_input(pattern::has_static_shape() && pattern::rank_equals(4));
    auto reshape_before_pattern =
        pattern::wrap_type<v1::Reshape>({data_pattern, pattern::wrap_type<v0::Constant>()}, pattern::rank_equals(4));
    auto trans_before_pattern = pattern::wrap_type<v1::Transpose>(
        {data_pattern, pattern::wrap_type<v0::Constant>(pattern::value_matches("1, 0, 2, 3"))},
        pattern::rank_equals(4));
    auto reshape_or_transpose_before_pattern =
        std::make_shared<pattern::op::Or>(OutputVector{reshape_before_pattern, trans_before_pattern});
    auto depth_to_space_pattern = pattern::wrap_type<v0::DepthToSpace>({reshape_or_transpose_before_pattern});
    auto starts_pattern = pattern::wrap_type<v0::Constant>(pattern::value_matches("?, ?, ?, ?"));
    auto ends_pattern = pattern::wrap_type<v0::Constant>(pattern::value_matches("?, ?, ?, ?"));
    auto strides_pattern = pattern::wrap_type<v0::Constant>(pattern::value_matches("1, 1, 1, 1"));
    auto slice_pattern =
        pattern::wrap_type<v1::StridedSlice>({depth_to_space_pattern, starts_pattern, ends_pattern, strides_pattern},
                                             has_no_masks);
    auto reshape_after_pattern =
        pattern::wrap_type<v1::Reshape>({slice_pattern, pattern::wrap_type<v0::Constant>()}, pattern::rank_equals(4));
    auto trans_after_pattern = pattern::wrap_type<v1::Transpose>(
        {slice_pattern, pattern::wrap_type<v0::Constant>(pattern::value_matches("1, 0, 2, 3"))},
        pattern::rank_equals(4));
    auto reshape_or_transpose_after_pattern =
        std::make_shared<pattern::op::Or>(OutputVector{reshape_after_pattern, trans_after_pattern});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto get_reshape_or_transpose = [&pattern_map](
                                            const std::shared_ptr<Node>& reshape_pattern,
                                            const std::shared_ptr<Node>& trans_pattern) -> std::shared_ptr<Node> {
            if (pattern_map.count(reshape_pattern))
                return pattern_map.at(reshape_pattern).get_node_shared_ptr();
            if (pattern_map.count(trans_pattern))
                return pattern_map.at(trans_pattern).get_node_shared_ptr();
            return nullptr;
        };
        // The pattern only accepts a Transpose with perm = [1, 0, 2, 3]. A Reshape is equivalent to it only when it
        // swaps the sizes of the two leading dimensions and one of them is 1, so that no element moves.
        auto check_input_output_shape = [](const std::shared_ptr<Node>& node) -> bool {
            if (!ov::is_type<v1::Reshape>(node))
                return true;
            const auto& input_shape = node->get_input_shape(0);
            const auto& output_shape = node->get_output_shape(0);
            return input_shape[0] == output_shape[1] && input_shape[1] == output_shape[0] &&
                   input_shape[2] == output_shape[2] && input_shape[3] == output_shape[3] &&
                   (input_shape[0] == 1 || input_shape[1] == 1);
        };

        std::shared_ptr<Node> reshape_or_trans_before =
            get_reshape_or_transpose(reshape_before_pattern, trans_before_pattern);
        if (!reshape_or_trans_before)
            return false;
        if (!check_input_output_shape(reshape_or_trans_before))
            return false;
        std::shared_ptr<Node> reshape_or_trans_after =
            get_reshape_or_transpose(reshape_after_pattern, trans_after_pattern);
        if (!reshape_or_trans_after)
            return false;
        if (!check_input_output_shape(reshape_or_trans_after))
            return false;

        auto depth_to_space =
            ov::as_type_ptr<v0::DepthToSpace>(pattern_map.at(depth_to_space_pattern).get_node_shared_ptr());
        if (!depth_to_space)
            return false;
        if (depth_to_space->get_mode() != v0::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST)
            return false;
        const auto& dts_shape = depth_to_space->get_shape();
        if (dts_shape.size() != 4)
            return false;
        auto block_size = static_cast<int64_t>(depth_to_space->get_block_size());
        auto block_shape =
            v0::Constant::create(element::i64, Shape{4}, std::vector<int64_t>{1, 1, block_size, block_size});
        auto starts = ov::as_type_ptr<v0::Constant>(pattern_map.at(starts_pattern).get_node_shared_ptr());
        if (!starts)
            return false;
        auto ends = ov::as_type_ptr<v0::Constant>(pattern_map.at(ends_pattern).get_node_shared_ptr());
        if (!ends)
            return false;
        const auto starts_value = starts->cast_vector<int64_t>();
        const auto ends_value = ends->cast_vector<int64_t>();

        // The slice runs on the DepthToSpace output [C, N / block^2, H * block, W * block], while the crops run on
        // the BatchToSpace output [N / block^2, C, H * block, W * block]. Dimensions 0 and 1 are swapped between
        // the two, and BatchToSpace cannot crop its batch dimension, so the slice must keep both of them whole.
        // Only the spatial dimensions, which line up in both layouts, may be cropped:
        //   crops_begin[i] = begin[i], crops_end[i] = dim[i] - end[i], with a negative end[i] counted from dim[i].
        std::vector<int64_t> crops_begin_value(4, 0);
        std::vector<int64_t> crops_end_value(4, 0);
        for (size_t i = 0; i < 4; i++) {
            const auto dim = static_cast<int64_t>(dts_shape[i]);
            const auto begin = starts_value[i];
            auto end = ends_value[i];
            if (begin < 0)
                return false;
            if (end < 0) {
                // e.g. ends[i] == -2 means cropping i-th dimension by 2 from the back
                if (end < -dim)
                    return false;
                end += dim;
            } else if (end > dim) {
                end = dim;
            }
            if (begin >= end)
                return false;
            if (i < 2) {
                if (begin != 0 || end != dim)
                    return false;
                continue;
            }
            crops_begin_value[i] = begin;
            crops_end_value[i] = dim - end;
        }

        auto crops_begin = v0::Constant::create(element::i64, Shape{4}, crops_begin_value);
        auto crops_end = v0::Constant::create(element::i64, Shape{4}, crops_end_value);
        auto batch_to_space =
            std::make_shared<v1::BatchToSpace>(pattern_map.at(data_pattern), block_shape, crops_begin, crops_end);
        // The fused node must produce exactly the shape of the subgraph it replaces.
        if (batch_to_space->get_output_partial_shape(0) != reshape_or_trans_after->get_output_partial_shape(0))
            return false;
        register_new_node(batch_to_space);
        batch_to_space->set_friendly_name(reshape_or_trans_after->get_friendly_name());

        copy_runtime_info({reshape_or_trans_before,
                           depth_to_space,
                           pattern_map.at(slice_pattern).get_node_shared_ptr(),
                           reshape_or_trans_after},
                          batch_to_space);
        replace_node(reshape_or_trans_after, batch_to_space);

        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(reshape_or_transpose_after_pattern, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::pass
