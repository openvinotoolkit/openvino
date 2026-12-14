// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_rms_rope.hpp"

#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/sink.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

bool is_supported_fp_type(const ov::element::Type& type) {
    return type == ov::element::f16 || type == ov::element::bf16 || type == ov::element::f32;
}

bool is_dead_node(const ov::Node* node, size_t depth = 0) {
    if (!node || node->get_output_size() == 0 || ov::is_type<ov::op::v0::Result>(node) || ov::is_type<ov::op::Sink>(node)) {
        return false;
    }
    for (size_t output_idx = 0; output_idx < node->get_output_size(); ++output_idx) {
        for (const auto& target : node->output(output_idx).get_target_inputs()) {
            if (depth >= 4 || !is_dead_node(target.get_node(), depth + 1)) {
                return false;
            }
        }
    }
    return true;
}

bool has_single_live_target_input(const ov::Output<ov::Node>& output, const ov::Node* expected_consumer = nullptr) {
    size_t live_inputs = 0;
    for (const auto& target : output.get_target_inputs()) {
        const auto* consumer = target.get_node();
        if (consumer != expected_consumer && is_dead_node(consumer)) {
            continue;
        }
        if (expected_consumer != nullptr && consumer != expected_consumer) {
            return false;
        }
        ++live_inputs;
    }
    return live_inputs == 1;
}

bool originates_from_constant(const ov::Output<ov::Node>& value) {
    const ov::Node* current = value.get_node();
    for (size_t depth = 0; current != nullptr && depth < 6; ++depth) {
        if (ov::is_type<ov::op::v0::Constant>(current)) {
            return true;
        }
        if ((ov::is_type<ov::op::v0::Convert>(current) || ov::is_type<ov::op::v1::Reshape>(current) ||
             ov::is_type<ov::op::v0::Squeeze>(current) || ov::is_type<ov::op::v0::Unsqueeze>(current) ||
             ov::is_type<ov::op::v1::Transpose>(current)) &&
            current->get_input_size() >= 1) {
            current = current->get_input_node_ptr(0);
            continue;
        }
        break;
    }
    return false;
}

bool is_zero_offset_unit_step_prefix_slice(const std::shared_ptr<ov::Node>& slice_node, int64_t target_axis) {
    if (!slice_node ||
        (!ov::is_type<ov::op::v8::Slice>(slice_node) && !ov::is_type<ov::op::v1::StridedSlice>(slice_node)) ||
        slice_node->get_input_size() < 1) {
        return false;
    }
    const auto& input_shape = slice_node->get_input_partial_shape(0);
    if (!input_shape.rank().is_static()) {
        return false;
    }
    const int64_t rank = input_shape.rank().get_length();
    if (target_axis < 0 || target_axis >= rank) {
        return false;
    }

    auto clamp_bound = [](int64_t value, int64_t dimension) -> int64_t {
        if (value < 0) {
            return value <= -dimension ? 0 : value + dimension;
        }
        return std::min<int64_t>(value, dimension);
    };

    if (const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(slice_node)) {
        if (slice->get_input_size() < 4 || slice->get_input_size() > 5) {
            return false;
        }
        const auto start_constant = ov::util::get_constant_from_source(slice->input_value(1));
        const auto step_constant = ov::util::get_constant_from_source(slice->input_value(3));
        if (!start_constant || !step_constant) {
            return false;
        }
        const auto starts = start_constant->cast_vector<int64_t>();
        const auto steps = step_constant->cast_vector<int64_t>();
        if (starts.empty() || starts.size() != steps.size()) {
            return false;
        }

        std::vector<int64_t> axes;
        if (slice->get_input_size() == 5) {
            const auto axes_constant = ov::util::get_constant_from_source(slice->input_value(4));
            if (!axes_constant) {
                return false;
            }
            axes = axes_constant->cast_vector<int64_t>();
            if (axes.size() != starts.size()) {
                return false;
            }
        } else {
            axes.resize(starts.size());
            std::iota(axes.begin(), axes.end(), int64_t{0});
        }

        const auto stop_constant = ov::util::get_constant_from_source(slice->input_value(2));
        std::vector<int64_t> stops;
        if (stop_constant) {
            stops = stop_constant->cast_vector<int64_t>();
            if (stops.size() != starts.size()) {
                return false;
            }
        }
        const int64_t max_integer = slice->get_input_element_type(2) == ov::element::i32
                                       ? std::numeric_limits<int32_t>::max()
                                       : std::numeric_limits<int64_t>::max();

        for (size_t index = 0; index < axes.size(); ++index) {
            const int64_t axis = axes[index] < 0 ? axes[index] + rank : axes[index];
            if (axis < 0 || axis >= rank || steps[index] != 1) {
                return false;
            }
            if (axis == target_axis) {
                if (starts[index] != 0 || (stop_constant && stops[index] < 0)) {
                    return false;
                }
                continue;
            }
            if (!stop_constant) {
                return false;
            }
            if (starts[index] == 0 && stops[index] >= max_integer) {
                continue;
            }
            if (!input_shape[axis].is_static()) {
                return false;
            }
            const int64_t dimension = input_shape[axis].get_length();
            if (clamp_bound(starts[index], dimension) != 0 || clamp_bound(stops[index], dimension) != dimension) {
                return false;
            }
        }
        return true;
    }

    if (const auto strided_slice = ov::as_type_ptr<ov::op::v1::StridedSlice>(slice_node)) {
        if (strided_slice->get_input_size() < 3 || strided_slice->get_input_size() > 4) {
            return false;
        }
        auto all_zero = [](const std::vector<int64_t>& mask) {
            return std::all_of(mask.begin(), mask.end(), [](int64_t value) { return value == 0; });
        };
        if (!all_zero(strided_slice->get_shrink_axis_mask()) ||
            !all_zero(strided_slice->get_new_axis_mask()) ||
            !all_zero(strided_slice->get_ellipsis_mask())) {
            return false;
        }
        if (strided_slice->get_input_size() == 4 &&
            !ov::op::util::is_constant_and_all_values_equal_int(strided_slice->input_value(3), 1)) {
            return false;
        }

        const auto begin_constant = ov::util::get_constant_from_source(strided_slice->input_value(1));
        if (!begin_constant) {
            return false;
        }
        const auto begins = begin_constant->cast_vector<int64_t>();
        const auto end_constant = ov::util::get_constant_from_source(strided_slice->input_value(2));
        std::vector<int64_t> ends;
        if (end_constant) {
            ends = end_constant->cast_vector<int64_t>();
        }
        const auto& begin_mask = strided_slice->get_begin_mask();
        const auto& end_mask = strided_slice->get_end_mask();
        const size_t sliced_count = std::max(begins.size(), ends.size());
        if (static_cast<int64_t>(sliced_count) > rank) {
            return false;
        }
        const int64_t max_integer = strided_slice->get_input_element_type(2) == ov::element::i32
                                       ? std::numeric_limits<int32_t>::max()
                                       : std::numeric_limits<int64_t>::max();

        for (size_t index = 0; index < sliced_count; ++index) {
            const bool begin_ignored = index >= begins.size() ||
                                       (index < begin_mask.size() && begin_mask[index] != 0);
            const bool end_ignored = (index < end_mask.size() && end_mask[index] != 0) ||
                                     (end_constant && index >= ends.size());
            if (static_cast<int64_t>(index) == target_axis) {
                if (!begin_ignored && begins[index] != 0) {
                    return false;
                }
                if (!end_ignored && end_constant && index < ends.size() && ends[index] < 0) {
                    return false;
                }
                continue;
            }
            const bool starts_at_zero = begin_ignored || begins[index] == 0;
            if (!starts_at_zero &&
                (!input_shape[index].is_static() || clamp_bound(begins[index], input_shape[index].get_length()) != 0)) {
                return false;
            }
            if (!end_ignored) {
                if (!end_constant || index >= ends.size()) {
                    return false;
                }
                if (ends[index] < max_integer &&
                    (!input_shape[index].is_static() ||
                     clamp_bound(ends[index], input_shape[index].get_length()) != input_shape[index].get_length())) {
                    return false;
                }
            }
        }
        return true;
    }

    return false;
}

bool feeds_rope_or_rotary_multiply(const std::shared_ptr<ov::Node>& gather_node, bool table_is_constant) {
    if (!gather_node || gather_node->get_output_size() < 1) {
        return false;
    }
    std::deque<std::pair<const ov::Node*, size_t>> worklist{{gather_node.get(), 0}};
    std::unordered_set<const ov::Node*> visited{gather_node.get()};
    while (!worklist.empty()) {
        const auto [current, depth] = worklist.front();
        worklist.pop_front();
        if (current->get_output_size() < 1) {
            continue;
        }
        for (const auto& target_input : current->output(0).get_target_inputs()) {
            const auto* consumer = target_input.get_node();
            if (ov::is_type<ov::op::internal::RoPE>(consumer)) {
                return true;
            }
            if (table_is_constant && ov::is_type<ov::op::v1::Multiply>(consumer)) {
                return true;
            }
            if (depth < 6 && consumer->get_output_size() == 1 &&
                (ov::is_type<ov::op::v0::Unsqueeze>(consumer) ||
                 ov::is_type<ov::op::v0::Squeeze>(consumer) ||
                 ov::is_type<ov::op::v1::Reshape>(consumer) ||
                 ov::is_type<ov::op::v1::Transpose>(consumer) ||
                 ov::is_type<ov::op::v0::Convert>(consumer) ||
                 ov::is_type<ov::op::v1::Broadcast>(consumer) ||
                 ov::is_type<ov::op::v3::Broadcast>(consumer) ||
                 ov::is_type<ov::op::v0::Tile>(consumer)) &&
                visited.insert(consumer).second) {
                worklist.emplace_back(consumer, depth + 1);
            }
        }
    }
    return false;
}

struct ExtractedGatherCosSin {
    std::shared_ptr<ov::op::v0::Constant> constant_table;
    ov::Output<ov::Node> position_ids;
    ov::NodeVector chain_nodes;
    bool preserves_2d_position_axes = false;
};

bool extract_rope_gather_branch(const ov::Output<ov::Node>& branch_output,
                                size_t expected_last_dimension,
                                ExtractedGatherCosSin& output_info) {
    const auto target_type = branch_output.get_element_type();
    if (!is_supported_fp_type(target_type)) {
        return false;
    }

    const auto& branch_shape = branch_output.get_partial_shape();
    if (!branch_shape.rank().is_static() || branch_shape.size() != 4 ||
        !branch_shape[1].is_static() || branch_shape[1].get_length() != 1 ||
        !branch_shape[3].is_static() ||
        static_cast<size_t>(branch_shape[3].get_length()) != expected_last_dimension) {
        return false;
    }

    auto static_prefix_product = [](const ov::PartialShape& shape, int64_t& product_output) -> bool {
        if (!shape.rank().is_static() || shape.size() < 1) {
            return false;
        }
        int64_t product = 1;
        for (size_t index = 0; index + 1 < shape.size(); ++index) {
            if (!shape[index].is_static()) {
                return false;
            }
            product *= shape[index].get_length();
        }
        product_output = product;
        return true;
    };

    ov::NodeVector chain;
    ov::Output<ov::Node> current = branch_output;
    bool only_axis1_unsqueeze_and_convert = true;
    size_t axis1_unsqueeze_count = 0;
    size_t shape_operation_count = 0;

    while (chain.size() < 6) {
        const auto current_node = current.get_node_shared_ptr();
        if (!current_node || ov::as_type_ptr<ov::op::util::GatherBase>(current_node)) {
            break;
        }

        if (auto convert = ov::as_type_ptr<ov::op::v0::Convert>(current_node)) {
            if (convert->get_input_size() != 1 || convert->get_output_size() < 1 ||
                !is_supported_fp_type(convert->get_input_element_type(0))) {
                return false;
            }
            const auto& input_shape = convert->get_input_partial_shape(0);
            if (!input_shape.rank().is_static() || input_shape.size() < 2 ||
                !input_shape[input_shape.size() - 1].is_static() ||
                static_cast<size_t>(input_shape[input_shape.size() - 1].get_length()) != expected_last_dimension) {
                return false;
            }
            chain.push_back(convert);
            current = convert->input_value(0);
        } else if (auto unsqueeze = ov::as_type_ptr<ov::op::v0::Unsqueeze>(current_node)) {
            if (++shape_operation_count > 4 || unsqueeze->get_input_size() != 2 || unsqueeze->get_output_size() < 1) {
                return false;
            }
            const auto axes_constant = ov::util::get_constant_from_source(unsqueeze->input_value(1));
            if (!axes_constant) {
                return false;
            }
            const auto axes = axes_constant->cast_vector<int64_t>();
            const auto& input_shape = unsqueeze->get_input_partial_shape(0);
            const auto& output_shape = unsqueeze->get_output_partial_shape(0);
            if (axes.empty() || !input_shape.rank().is_static() || !output_shape.rank().is_static() ||
                input_shape.size() < 2 || output_shape.size() < 3 ||
                !input_shape[input_shape.size() - 1].is_static() ||
                static_cast<size_t>(input_shape[input_shape.size() - 1].get_length()) != expected_last_dimension ||
                !output_shape[output_shape.size() - 1].is_static() ||
                static_cast<size_t>(output_shape[output_shape.size() - 1].get_length()) != expected_last_dimension) {
                return false;
            }
            const int64_t output_rank = static_cast<int64_t>(output_shape.size());
            for (int64_t axis : axes) {
                const int64_t normalized_axis = axis < 0 ? axis + output_rank : axis;
                if (normalized_axis < 0 || normalized_axis >= output_rank - 1) {
                    return false;
                }
            }
            const int64_t first_axis = axes[0] < 0 ? axes[0] + output_rank : axes[0];
            if (input_shape.size() == 3 && output_shape.size() == 4 && axes.size() == 1 && first_axis == 1) {
                ++axis1_unsqueeze_count;
            } else {
                only_axis1_unsqueeze_and_convert = false;
            }
            chain.push_back(unsqueeze);
            current = unsqueeze->input_value(0);
        } else if (auto squeeze = ov::as_type_ptr<ov::op::v0::Squeeze>(current_node)) {
            if (++shape_operation_count > 4 || squeeze->get_input_size() != 2 || squeeze->get_output_size() < 1) {
                return false;
            }
            only_axis1_unsqueeze_and_convert = false;
            const auto axes_constant = ov::util::get_constant_from_source(squeeze->input_value(1));
            if (!axes_constant) {
                return false;
            }
            const auto axes = axes_constant->cast_vector<int64_t>();
            const auto& input_shape = squeeze->get_input_partial_shape(0);
            const auto& output_shape = squeeze->get_output_partial_shape(0);
            if (axes.empty() || !input_shape.rank().is_static() || !output_shape.rank().is_static() ||
                input_shape.size() < 3 || output_shape.size() < 2 ||
                !input_shape[input_shape.size() - 1].is_static() ||
                static_cast<size_t>(input_shape[input_shape.size() - 1].get_length()) != expected_last_dimension ||
                !output_shape[output_shape.size() - 1].is_static() ||
                static_cast<size_t>(output_shape[output_shape.size() - 1].get_length()) != expected_last_dimension) {
                return false;
            }
            const int64_t input_rank = static_cast<int64_t>(input_shape.size());
            for (int64_t axis : axes) {
                const int64_t normalized_axis = axis < 0 ? axis + input_rank : axis;
                if (normalized_axis < 0 || normalized_axis >= input_rank - 1 ||
                    !input_shape[normalized_axis].is_static() || input_shape[normalized_axis].get_length() != 1) {
                    return false;
                }
            }
            chain.push_back(squeeze);
            current = squeeze->input_value(0);
        } else if (auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(current_node)) {
            if (++shape_operation_count > 4 || reshape->get_input_size() != 2 || reshape->get_output_size() < 1) {
                return false;
            }
            only_axis1_unsqueeze_and_convert = false;
            const auto& input_shape = reshape->get_input_partial_shape(0);
            const auto& output_shape = reshape->get_output_partial_shape(0);
            if (!input_shape.rank().is_static() || !output_shape.rank().is_static() ||
                input_shape.size() < 2 || output_shape.size() < 2 ||
                !input_shape[input_shape.size() - 1].is_static() ||
                static_cast<size_t>(input_shape[input_shape.size() - 1].get_length()) != expected_last_dimension ||
                !output_shape[output_shape.size() - 1].is_static() ||
                static_cast<size_t>(output_shape[output_shape.size() - 1].get_length()) != expected_last_dimension) {
                return false;
            }
            int64_t input_product = 0;
            int64_t output_product = 0;
            if (static_prefix_product(input_shape, input_product) &&
                static_prefix_product(output_shape, output_product) && input_product != output_product) {
                return false;
            }
            chain.push_back(reshape);
            current = reshape->input_value(0);
        } else {
            return false;
        }
    }

    auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(current.get_node_shared_ptr());
    if (!gather || gather->get_input_size() < 3 || gather->get_batch_dims() != 0) {
        return false;
    }
    const auto axis_constant = ov::util::get_constant_from_source(gather->input_value(2));
    if (!axis_constant) {
        return false;
    }
    const auto axis_values = axis_constant->cast_vector<int64_t>();
    const auto& table_shape = gather->get_input_partial_shape(0);
    if (axis_values.size() != 1 || !table_shape.rank().is_static() || table_shape.size() != 2) {
        return false;
    }
    const int64_t gather_axis = axis_values[0] < 0 ? axis_values[0] + 2 : axis_values[0];
    if (gather_axis != 0) {
        return false;
    }

    const auto position_ids = gather->input_value(1);
    const auto& position_shape = position_ids.get_partial_shape();
    const auto position_type = position_ids.get_element_type();
    if (!position_shape.rank().is_static() || (position_shape.size() != 1 && position_shape.size() != 2) ||
        (position_type != ov::element::i32 && position_type != ov::element::i64)) {
        return false;
    }

    if (branch_shape[0].is_static() && branch_shape[2].is_static()) {
        bool all_positions_static = true;
        int64_t position_product = 1;
        for (size_t index = 0; index < position_shape.size(); ++index) {
            if (!position_shape[index].is_static()) {
                all_positions_static = false;
                break;
            }
            position_product *= position_shape[index].get_length();
        }
        if (all_positions_static &&
            position_product != branch_shape[0].get_length() * branch_shape[2].get_length()) {
            return false;
        }
    }

    ov::Output<ov::Node> table_source = gather->input_value(0);
    auto table_constant = ov::as_type_ptr<ov::op::v0::Constant>(table_source.get_node_shared_ptr());
    if (!table_constant) {
        table_constant = ov::util::get_constant_from_source(table_source);
    }
    if (!table_constant) {
        return false;
    }
    const auto& constant_shape = table_constant->get_shape();
    if (constant_shape.size() != 2 || constant_shape[0] == 0 || constant_shape[1] != expected_last_dimension) {
        return false;
    }
    if (table_constant->get_element_type() != target_type) {
        table_constant = ov::util::get_constant_from_source(
            std::make_shared<ov::op::v0::Convert>(table_constant, target_type));
        if (!table_constant) {
            return false;
        }
    }

    chain.push_back(gather);
    output_info.constant_table = std::move(table_constant);
    output_info.position_ids = position_ids;
    output_info.chain_nodes = std::move(chain);
    output_info.preserves_2d_position_axes =
        position_shape.size() == 2 && only_axis1_unsqueeze_and_convert && axis1_unsqueeze_count == 1;
    return true;
}

}  // namespace

bool FuseRMSRoPE::run_on_model(const std::shared_ptr<ov::Model>& model) {
    size_t fused = 0;

    for (const auto& node : model->get_ordered_ops()) {
        auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(node);
        if (!rope || rope->get_input_size() != 3 || rope->get_output_size() < 1) {
            continue;
        }

        const auto& config = rope->get_config();
        const auto input_type = rope->get_input_element_type(0);
        if (config.gather_position_arg_id != 0 || config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.is_interleaved || config.input_interleaved || config.output_trans0213 || config.support_2d_rope ||
            config.support_3d_rope || config.slice_start != 0 || config.slice_stop != 0 ||
            (input_type != ov::element::f16 && input_type != ov::element::bf16) ||
            rope->get_output_element_type(0) != input_type) {
            continue;
        }

        const auto cos_type = rope->get_input_element_type(1);
        const auto sin_type = rope->get_input_element_type(2);
        if (cos_type != sin_type || (cos_type != input_type && cos_type != ov::element::f32)) {
            continue;
        }

        const auto& rope_shape = rope->get_input_partial_shape(0);
        if (rope_shape.rank().is_dynamic() || rope_shape.rank().get_length() != 4 || !rope_shape[3].is_static()) {
            continue;
        }
        const auto head_size = static_cast<size_t>(rope_shape[3].get_length());
        if (config.rotary_ndims == 0 || config.rotary_ndims > head_size || head_size > 4096 ||
            head_size % 32 != 0 || config.rotary_ndims % 32 != 0) {
            continue;
        }

        const auto producer = rope->get_input_node_shared_ptr(0);
        if (!producer) {
            continue;
        }
        auto rms = ov::as_type_ptr<ov::op::internal::RMS>(producer);
        std::shared_ptr<ov::Node> view;
        if (!rms) {
            if ((!ov::is_type<ov::op::v1::Reshape>(producer) && !ov::is_type<ov::op::v1::Transpose>(producer)) ||
                producer->get_input_size() < 1 || producer->get_output_size() < 1 ||
                !has_single_live_target_input(producer->output(0), rope.get())) {
                continue;
            }
            if (auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(producer)) {
                if (transpose->get_input_size() != 2) {
                    continue;
                }
                const auto order = ov::util::get_constant_from_source(transpose->input_value(1));
                if (!order) {
                    continue;
                }
                const auto order_values = order->cast_vector<int64_t>();
                if (order_values.size() != 4 || order_values[3] != 3) {
                    continue;
                }
            }
            view = producer;
            rms = ov::as_type_ptr<ov::op::internal::RMS>(view->get_input_node_shared_ptr(0));
        }

        if (!rms || rms->get_input_size() < 1 || rms->get_output_size() < 1 ||
            !has_single_live_target_input(rms->output(0), view ? view.get() : rope.get()) ||
            rms->get_input_element_type(0) != input_type || rms->get_output_element_type(0) != input_type) {
            continue;
        }

        const auto& rms_input_shape = rms->get_input_partial_shape(0);
        if (!rms_input_shape.rank().is_static() || rms_input_shape.rank().get_length() < 1) {
            continue;
        }
        const int64_t rms_rank = rms_input_shape.rank().get_length();
        const int64_t rms_axis = rms->get_axis() < 0 ? rms->get_axis() + rms_rank : rms->get_axis();
        if (rms_axis != rms_rank - 1 || !rms_input_shape[rms_rank - 1].is_static() ||
            static_cast<size_t>(rms_input_shape[rms_rank - 1].get_length()) != head_size) {
            continue;
        }

        const bool has_gamma = rms->get_elementwise_affine();
        if (has_gamma) {
            if (rms->get_input_size() != 2 || !is_supported_fp_type(rms->get_input_element_type(1))) {
                continue;
            }
            const auto& gamma_shape = rms->get_input_partial_shape(1);
            if (!gamma_shape.is_static()) {
                continue;
            }
            const auto gamma_shape_values = gamma_shape.to_shape();
            if (ov::shape_size(gamma_shape_values) != head_size ||
                (!gamma_shape_values.empty() && gamma_shape_values.back() != head_size)) {
                continue;
            }
        } else if (rms->get_input_size() != 1) {
            continue;
        }

        const ov::Output<ov::Node> rope_data = view ? view->output(0) : rms->input_value(0);
        ov::OutputVector inputs{rope_data, rope->input_value(1), rope->input_value(2)};
        if (has_gamma) {
            inputs.push_back(rms->input_value(1));
        }
        auto fused_rope = std::make_shared<ov::op::internal::RoPE>(inputs, config);
        fused_rope->set_friendly_name(rope->get_friendly_name());
        if (view) {
            ov::copy_runtime_info({rms, view, rope}, fused_rope);
            view->input(0).replace_source_output(rms->input_value(0));
        } else {
            ov::copy_runtime_info({rms, rope}, fused_rope);
        }
        fused_rope->get_rt_info()[fuse_rms_rope_epsilon_key] = static_cast<float>(rms->get_epsilon());

        ov::replace_node(rope, fused_rope);
        ++fused;
        GPU_DEBUG_TRACE_DETAIL << "[rms_rope] fused into " << fused_rope->get_friendly_name() << std::endl;
    }

    GPU_DEBUG_TRACE << "[rms_rope] fused " << fused << " RMSNorm + RoPE pairs" << std::endl;
    return fused > 0;
}

FoldPrefixSliceBeforeGather::FoldPrefixSliceBeforeGather(bool require_const_table) {
    using namespace ov::pass::pattern;

    auto gather_pattern = wrap_type<ov::op::util::GatherBase>({any_input(), any_input(), any_input()});
    ov::matcher_pass_callback callback = [this, require_const_table](Matcher& matcher) {
        auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(matcher.get_match_root());
        if (!gather || gather->get_input_size() < 3 || transformation_callback(gather) || gather->get_batch_dims() != 0) {
            return false;
        }

        const auto axis_constant = ov::util::get_constant_from_source(gather->input_value(2));
        if (!axis_constant) {
            return false;
        }
        const auto axis_values = axis_constant->cast_vector<int64_t>();
        const auto& gather_input_shape = gather->get_input_partial_shape(0);
        if (axis_values.size() != 1 || !gather_input_shape.rank().is_static() || gather_input_shape.size() < 1) {
            return false;
        }
        const int64_t gather_rank = gather_input_shape.rank().get_length();
        const int64_t gather_axis = axis_values[0] < 0 ? axis_values[0] + gather_rank : axis_values[0];
        if (gather_axis != 0) {
            return false;
        }

        auto producer = gather->get_input_node_shared_ptr(0);
        if (!producer) {
            return false;
        }
        if (is_zero_offset_unit_step_prefix_slice(producer, 0)) {
            const auto table = producer->input_value(0);
            const bool table_is_constant = originates_from_constant(table);
            if (require_const_table && !table_is_constant) {
                return false;
            }
            bool indices_non_negative = false;
            if (const auto index_constant = ov::util::get_constant_from_source(gather->input_value(1))) {
                const auto index_values = index_constant->cast_vector<int64_t>();
                indices_non_negative = std::all_of(index_values.begin(), index_values.end(), [](int64_t value) {
                    return value >= 0;
                });
            }
            if (!indices_non_negative && !feeds_rope_or_rotary_multiply(gather, table_is_constant)) {
                return false;
            }
            gather->input(0).replace_source_output(table);
            gather->validate_and_infer_types();
            return true;
        }

        if ((ov::is_type<ov::op::v1::Reshape>(producer) || ov::is_type<ov::op::v0::Squeeze>(producer)) &&
            producer->get_input_size() >= 1 && producer->get_output_size() == 1 &&
            has_single_live_target_input(producer->output(0), gather.get()) &&
            gather_input_shape.size() == 2 && gather_input_shape[1].is_static()) {
            auto slice_4d = producer->get_input_node_shared_ptr(0);
            if (is_zero_offset_unit_step_prefix_slice(slice_4d, 2)) {
                const auto table_4d = slice_4d->input_value(0);
                const auto& table_shape = table_4d.get_partial_shape();
                if (table_shape.is_static() && table_shape.size() == 4 &&
                    table_shape[0].get_length() == 1 && table_shape[1].get_length() == 1 &&
                    table_shape[3] == gather_input_shape[1]) {
                    const bool table_is_constant = originates_from_constant(table_4d);
                    if ((require_const_table && !table_is_constant) ||
                        !feeds_rope_or_rotary_multiply(gather, table_is_constant)) {
                        return false;
                    }
                    auto shape_2d = ov::op::v0::Constant::create(
                        ov::element::i64,
                        ov::Shape{2},
                        {table_shape[2].get_length(), table_shape[3].get_length()});
                    auto reshaped_table = std::make_shared<ov::op::v1::Reshape>(table_4d, shape_2d, false);
                    ov::copy_runtime_info({slice_4d, producer}, reshaped_table);
                    gather->input(0).replace_source_output(reshaped_table->output(0));
                    gather->validate_and_infer_types();
                    return true;
                }
            }
        }

        return false;
    };

    register_matcher(std::make_shared<Matcher>(gather_pattern, "FoldPrefixSliceBeforeGather"), callback);
}

TransposeRoPEMatcher::TransposeRoPEMatcher() {
    using namespace ov::pass::pattern;

    auto rope_pattern = wrap_type<ov::op::internal::RoPE>();
    ov::matcher_pass_callback callback = [this](Matcher& matcher) {
        auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(matcher.get_match_root());
        if (!rope || (rope->get_input_size() != 3 && rope->get_input_size() != 4) || transformation_callback(rope)) {
            return false;
        }

        const auto& config = rope->get_config();
        if (config.input_trans0213 || config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.is_interleaved || config.input_interleaved || config.support_2d_rope ||
            config.support_3d_rope || config.slice_start != 0 || config.slice_stop != 0) {
            return false;
        }
        const auto& input_shape = rope->get_input_partial_shape(0);
        if (!input_shape.rank().is_static() || input_shape.size() != 4) {
            return false;
        }

        auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(rope->get_input_node_shared_ptr(0));
        if (!transpose || transpose->get_input_size() != 2 || transpose->get_output_size() != 1 ||
            !has_single_live_target_input(transpose->output(0), rope.get())) {
            return false;
        }
        const auto order_constant = ov::util::get_constant_from_source(transpose->input_value(1));
        if (!order_constant || order_constant->cast_vector<int64_t>() != std::vector<int64_t>{0, 2, 1, 3}) {
            return false;
        }

        auto new_config = config;
        new_config.input_trans0213 = true;
        auto new_inputs = rope->input_values();
        new_inputs[0] = transpose->input_value(0);
        auto new_rope = std::make_shared<ov::op::internal::RoPE>(new_inputs, new_config);
        new_rope->set_friendly_name(rope->get_friendly_name());
        ov::copy_runtime_info({transpose, rope}, new_rope);
        const auto epsilon = rope->get_rt_info().find(fuse_rms_rope_epsilon_key);
        if (epsilon != rope->get_rt_info().end()) {
            new_rope->get_rt_info()[fuse_rms_rope_epsilon_key] = epsilon->second;
        }
        ov::replace_node(rope, new_rope);
        register_new_node(new_rope);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(rope_pattern, "TransposeRoPEMatcher"), callback);
}

FuseRoPEGatherCosSin::FuseRoPEGatherCosSin() {
    using namespace ov::pass::pattern;

    auto rope_pattern = wrap_type<ov::op::internal::RoPE>();
    ov::matcher_pass_callback callback = [this](Matcher& matcher) {
        auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(matcher.get_match_root());
        if (!rope || rope->get_input_size() != 3 || transformation_callback(rope)) {
            return false;
        }
        const auto& config = rope->get_config();
        if (config.gather_position_arg_id != 0 ||
            rope->get_rt_info().count(fuse_rms_rope_epsilon_key) > 0 ||
            config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.is_interleaved || config.output_trans0213 || config.support_2d_rope ||
            config.support_3d_rope || config.rotary_ndims == 0) {
            return false;
        }

        const auto& cos_shape = rope->get_input_partial_shape(1);
        const auto& sin_shape = rope->get_input_partial_shape(2);
        if (!cos_shape.rank().is_static() || !sin_shape.rank().is_static() ||
            cos_shape.size() != 4 || sin_shape.size() != 4 ||
            !cos_shape[1].is_static() || cos_shape[1].get_length() != 1 ||
            !sin_shape[1].is_static() || sin_shape[1].get_length() != 1 ||
            !cos_shape[3].is_static() || cos_shape[3] != sin_shape[3] ||
            !cos_shape[0].compatible(sin_shape[0]) || !cos_shape[2].compatible(sin_shape[2])) {
            return false;
        }
        const bool cos_batch_is_one = cos_shape[0].is_static() && cos_shape[0].get_length() == 1;
        const bool sin_batch_is_one = sin_shape[0].is_static() && sin_shape[0].get_length() == 1;
        const bool cos_sequence_is_one = cos_shape[2].is_static() && cos_shape[2].get_length() == 1;
        const bool sin_sequence_is_one = sin_shape[2].is_static() && sin_shape[2].get_length() == 1;
        if (cos_batch_is_one != sin_batch_is_one || cos_sequence_is_one != sin_sequence_is_one) {
            return false;
        }
        const auto table_dimension = static_cast<size_t>(cos_shape[3].get_length());
        if (table_dimension != config.rotary_ndims && table_dimension != config.rotary_ndims / 2) {
            return false;
        }

        ExtractedGatherCosSin cos_info;
        ExtractedGatherCosSin sin_info;
        if (!extract_rope_gather_branch(rope->input_value(1), table_dimension, cos_info) ||
            !extract_rope_gather_branch(rope->input_value(2), table_dimension, sin_info) ||
            cos_info.position_ids != sin_info.position_ids ||
            cos_info.constant_table->get_element_type() != sin_info.constant_table->get_element_type() ||
            cos_info.constant_table->get_shape() != sin_info.constant_table->get_shape()) {
            return false;
        }

        auto get_or_create_position_reshape = [&](const ov::Output<ov::Node>& source,
                                                   const std::vector<int64_t>& pattern) -> ov::Output<ov::Node> {
            for (const auto& target_input : source.get_target_inputs()) {
                if (auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(target_input.get_node()->shared_from_this())) {
                    if (target_input.get_index() == 0 && reshape->get_input_size() == 2 &&
                        !reshape->get_special_zero()) {
                        if (auto pattern_constant = ov::util::get_constant_from_source(reshape->input_value(1))) {
                            if (pattern_constant->cast_vector<int64_t>() == pattern) {
                                return reshape->output(0);
                            }
                        }
                    }
                }
            }
            auto pattern_constant = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, pattern);
            auto reshape = std::make_shared<ov::op::v1::Reshape>(source, pattern_constant, false);
            ov::copy_runtime_info(rope, {pattern_constant, reshape});
            register_new_node(reshape);
            return reshape->output(0);
        };

        const auto& position_shape = cos_info.position_ids.get_partial_shape();
        const auto& batch_dimension = cos_shape[0];
        const auto& sequence_dimension = cos_shape[2];
        ov::Output<ov::Node> aligned_position_ids;
        if (cos_sequence_is_one) {
            if (position_shape.size() == 2 && position_shape[1].is_static() &&
                position_shape[1].get_length() == 1 && position_shape[0].compatible(batch_dimension)) {
                aligned_position_ids = cos_info.position_ids;
            } else {
                aligned_position_ids = get_or_create_position_reshape(cos_info.position_ids, {-1, 1});
            }
        } else if (cos_batch_is_one) {
            if (position_shape.size() == 2 && position_shape[0].is_static() &&
                position_shape[0].get_length() == 1 && position_shape[1].compatible(sequence_dimension)) {
                aligned_position_ids = cos_info.position_ids;
            } else {
                aligned_position_ids = get_or_create_position_reshape(cos_info.position_ids, {1, -1});
            }
        } else if (position_shape.size() == 2 &&
                   ((batch_dimension.is_static() && sequence_dimension.is_static() &&
                     position_shape[0] == batch_dimension && position_shape[1] == sequence_dimension) ||
                    (cos_info.preserves_2d_position_axes && sin_info.preserves_2d_position_axes))) {
            aligned_position_ids = cos_info.position_ids;
        } else {
            return false;
        }

        auto new_config = config;
        new_config.gather_position_arg_id = 3;
        if (table_dimension == config.rotary_ndims / 2) {
            new_config.cos_sin_ndims = table_dimension;
        }
        ov::OutputVector new_inputs{
            rope->input_value(0), cos_info.constant_table, sin_info.constant_table, aligned_position_ids};
        auto new_rope = std::make_shared<ov::op::internal::RoPE>(new_inputs, new_config);
        new_rope->set_friendly_name(rope->get_friendly_name());

        ov::NodeVector runtime_sources = cos_info.chain_nodes;
        runtime_sources.insert(runtime_sources.end(), sin_info.chain_nodes.begin(), sin_info.chain_nodes.end());
        runtime_sources.push_back(rope);
        ov::copy_runtime_info(runtime_sources, new_rope);
        const auto epsilon = rope->get_rt_info().find(fuse_rms_rope_epsilon_key);
        if (epsilon != rope->get_rt_info().end()) {
            new_rope->get_rt_info()[fuse_rms_rope_epsilon_key] = epsilon->second;
        }
        ov::replace_node(rope, new_rope);
        register_new_node(new_rope);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(rope_pattern, "FuseRoPEGatherCosSin"), callback);
}

CommuteReshapeBeforeUnaryActivation::CommuteReshapeBeforeUnaryActivation() {
    using namespace ov::pass::pattern;

    auto activation_pattern = wrap_type<ov::op::v4::Swish,
                                        ov::op::v0::Sigmoid,
                                        ov::op::v0::Relu,
                                        ov::op::v0::Tanh,
                                        ov::op::v0::Gelu,
                                        ov::op::v7::Gelu>();
    ov::matcher_pass_callback callback = [this](Matcher& matcher) {
        auto activation = matcher.get_match_root();
        if (!activation || activation->get_input_size() < 1 || activation->get_output_size() != 1 ||
            transformation_callback(activation)) {
            return false;
        }

        if (ov::is_type<ov::op::v4::Swish>(activation)) {
            if (activation->get_input_size() != 1 && activation->get_input_size() != 2) {
                return false;
            }
            if (activation->get_input_size() == 2) {
                const auto beta = ov::as_type_ptr<ov::op::v0::Constant>(activation->get_input_node_shared_ptr(1));
                if (!beta || ov::shape_size(beta->get_shape()) != 1) {
                    return false;
                }
            }
        } else if (activation->get_input_size() != 1) {
            return false;
        }

        auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(activation->get_input_node_shared_ptr(0));
        if (!reshape || reshape->get_input_size() != 2 || reshape->get_output_size() != 1 ||
            reshape->output(0).get_target_inputs().size() != 1) {
            return false;
        }

        auto source = reshape->input_value(0);
        auto source_node = source.get_node_shared_ptr();
        if (!source_node || source.get_target_inputs().size() != 1 || !is_supported_fp_type(source.get_element_type()) ||
            activation->get_output_element_type(0) != source.get_element_type()) {
            return false;
        }

        bool matmul_producer = ov::is_type<ov::op::v0::MatMul>(source_node);
        if (!matmul_producer && ov::is_type<ov::op::v1::Add>(source_node) && source_node->get_input_size() == 2) {
            const auto first = source_node->input_value(0);
            const auto second = source_node->input_value(1);
            matmul_producer =
                (ov::is_type<ov::op::v0::MatMul>(first.get_node()) &&
                 first.get_target_inputs().size() == 1 && originates_from_constant(second)) ||
                (ov::is_type<ov::op::v0::MatMul>(second.get_node()) &&
                 second.get_target_inputs().size() == 1 && originates_from_constant(first));
        }
        if (!matmul_producer) {
            return false;
        }

        ov::OutputVector activation_inputs = activation->input_values();
        activation_inputs[0] = source;
        auto new_activation = activation->clone_with_new_inputs(activation_inputs);
        new_activation->set_friendly_name(activation->get_friendly_name() + "_act");
        auto new_reshape = std::make_shared<ov::op::v1::Reshape>(
            new_activation->output(0), reshape->input_value(1), reshape->get_special_zero());
        if (new_reshape->get_output_partial_shape(0) != activation->get_output_partial_shape(0) ||
            new_reshape->get_output_element_type(0) != activation->get_output_element_type(0)) {
            return false;
        }

        new_reshape->set_friendly_name(activation->get_friendly_name());
        ov::copy_runtime_info({reshape, activation}, {new_activation, new_reshape});
        ov::replace_node(activation, new_reshape);
        register_new_node(new_activation);
        register_new_node(new_reshape);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(activation_pattern, "CommuteReshapeBeforeUnaryActivation"), callback);
}

CollapseConsecutiveReshapes::CollapseConsecutiveReshapes() {
    using namespace ov::pass::pattern;

    auto first_pattern_constant = wrap_type<ov::op::v0::Constant>();
    auto first_reshape = wrap_type<ov::op::v1::Reshape>({any_input(), first_pattern_constant});
    auto second_pattern_constant = wrap_type<ov::op::v0::Constant>();
    auto second_reshape = wrap_type<ov::op::v1::Reshape>({first_reshape, second_pattern_constant});

    ov::matcher_pass_callback callback = [this](Matcher& matcher) {
        auto outer_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(matcher.get_match_root());
        if (!outer_reshape || outer_reshape->get_input_size() != 2 ||
            outer_reshape->get_output_size() != 1 || transformation_callback(outer_reshape)) {
            return false;
        }
        auto inner_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(outer_reshape->get_input_node_shared_ptr(0));
        if (!inner_reshape || inner_reshape->get_input_size() != 2 || inner_reshape->get_output_size() != 1 ||
            !has_single_live_target_input(inner_reshape->output(0), outer_reshape.get())) {
            return false;
        }

        const auto inner_constant = ov::as_type_ptr<ov::op::v0::Constant>(inner_reshape->get_input_node_shared_ptr(1));
        const auto outer_constant = ov::as_type_ptr<ov::op::v0::Constant>(outer_reshape->get_input_node_shared_ptr(1));
        if (!inner_constant || !outer_constant) {
            return false;
        }

        auto source = inner_reshape->input_value(0);
        const auto& source_shape = source.get_partial_shape();
        const auto& inner_shape = inner_reshape->get_output_partial_shape(0);
        const auto& outer_shape = outer_reshape->get_output_partial_shape(0);
        if (!source_shape.rank().is_static() || !inner_shape.rank().is_static() || !outer_shape.rank().is_static() ||
            (!source_shape.is_static() && outer_shape.is_static())) {
            return false;
        }

        const auto inner_pattern = inner_constant->cast_vector<int64_t>();
        const auto outer_pattern = outer_constant->cast_vector<int64_t>();
        if (inner_pattern.size() != inner_shape.size() || outer_pattern.size() != outer_shape.size()) {
            return false;
        }

        const bool inner_special_zero = inner_reshape->get_special_zero();
        const bool outer_special_zero = outer_reshape->get_special_zero();
        std::vector<int64_t> new_pattern = outer_pattern;
        bool use_special_zero = false;
        for (size_t index = 0; index < outer_pattern.size(); ++index) {
            if (!outer_special_zero || outer_pattern[index] != 0) {
                continue;
            }
            if (inner_shape[index].is_static()) {
                new_pattern[index] = inner_shape[index].get_length();
            } else if (inner_special_zero && index < inner_pattern.size() && inner_pattern[index] == 0 &&
                       index < source_shape.size()) {
                new_pattern[index] = 0;
                use_special_zero = true;
            } else {
                return false;
            }
        }

        if (source_shape.size() == outer_shape.size()) {
            size_t source_dynamic_count = 0;
            size_t outer_dynamic_count = 0;
            for (size_t index = 0; index < source_shape.size(); ++index) {
                source_dynamic_count += source_shape[index].is_dynamic();
                outer_dynamic_count += outer_shape[index].is_dynamic();
            }
            bool same_shape = true;
            for (size_t index = 0; index < source_shape.size(); ++index) {
                if (source_shape[index].is_static() && outer_shape[index].is_static()) {
                    if (source_shape[index].get_length() != outer_shape[index].get_length()) {
                        same_shape = false;
                        break;
                    }
                } else if (use_special_zero && new_pattern[index] == 0) {
                    continue;
                } else if (!(source_shape[index].is_dynamic() && outer_shape[index].is_dynamic() &&
                             source_dynamic_count == 1 && outer_dynamic_count == 1)) {
                    same_shape = false;
                    break;
                }
            }
            if (same_shape && source_shape == outer_shape) {
                const auto old_names = outer_reshape->output(0).get_names();
                outer_reshape->output(0).replace(source);
                if (!old_names.empty()) {
                    source.add_names(old_names);
                }
                return true;
            }
        }

        auto new_constant = ov::op::v0::Constant::create(
            outer_constant->get_element_type(), ov::Shape{new_pattern.size()}, new_pattern);
        auto replacement = std::make_shared<ov::op::v1::Reshape>(source, new_constant, use_special_zero);
        if (replacement->get_output_partial_shape(0) != outer_shape) {
            return false;
        }
        replacement->set_friendly_name(outer_reshape->get_friendly_name());
        ov::copy_runtime_info({inner_reshape, outer_reshape}, replacement);
        ov::replace_node(outer_reshape, replacement);
        register_new_node(replacement);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(second_reshape, "CollapseConsecutiveReshapes"), callback);
}

bool FoldScalarConstantGather::run_on_model(const std::shared_ptr<ov::Model>& model) {
    struct GatherEntry {
        std::shared_ptr<ov::op::util::GatherBase> node;
        int64_t index = 0;
    };
    using GroupKey = std::tuple<ov::Node*, size_t, int64_t, bool>;
    std::map<GroupKey, std::vector<GatherEntry>> groups;
    std::vector<GroupKey> group_order;

    for (const auto& operation : model->get_ordered_ops()) {
        auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(operation);
        if (!gather || gather->get_input_size() < 3 || gather->get_output_size() != 1 ||
            transformation_callback(gather) || gather->get_batch_dims() != 0) {
            continue;
        }

        const auto data_output = gather->input_value(0);
        if (originates_from_constant(data_output)) {
            continue;
        }
        const auto data_type = data_output.get_element_type();
        if (!is_supported_fp_type(data_type) || gather->get_output_element_type(0) != data_type) {
            continue;
        }

        const auto& data_shape = data_output.get_partial_shape();
        if (!data_shape.rank().is_static() || data_shape.size() < 3) {
            continue;
        }
        const int64_t rank = data_shape.rank().get_length();
        const auto axis_constant = ov::util::get_constant_from_source(gather->input_value(2));
        if (!axis_constant) {
            continue;
        }
        const auto axis_values = axis_constant->cast_vector<int64_t>();
        if (axis_values.size() != 1) {
            continue;
        }
        const int64_t normalized_axis = axis_values[0] < 0 ? axis_values[0] + rank : axis_values[0];
        if (normalized_axis < 1 || normalized_axis >= rank || !data_shape[normalized_axis].is_static()) {
            continue;
        }
        const int64_t axis_dimension = data_shape[normalized_axis].get_length();
        if (axis_dimension <= 1) {
            continue;
        }

        const auto index_constant = ov::as_type_ptr<ov::op::v0::Constant>(gather->get_input_node_shared_ptr(1));
        if (!index_constant) {
            continue;
        }
        const auto& index_shape = index_constant->get_shape();
        if (index_shape.size() > 1 || (index_shape.size() == 1 && index_shape[0] != 1)) {
            continue;
        }
        const bool squeeze_axis = index_shape.empty();
        if (squeeze_axis && normalized_axis + 1 >= rank) {
            continue;
        }

        bool static_tail = true;
        int64_t tail_size = 1;
        for (int64_t dimension = normalized_axis + 1; dimension < rank; ++dimension) {
            if (!data_shape[dimension].is_static() || data_shape[dimension].get_length() <= 0) {
                static_tail = false;
                break;
            }
            tail_size *= data_shape[dimension].get_length();
        }
        if (!static_tail || tail_size <= 0) {
            continue;
        }

        const auto index_values = index_constant->cast_vector<int64_t>();
        if (index_values.size() != 1) {
            continue;
        }
        int64_t index_value = index_values[0];
        if (index_value < 0) {
            index_value += axis_dimension;
        }
        if (index_value < 0 || index_value >= axis_dimension) {
            continue;
        }

        GroupKey key{data_output.get_node(), data_output.get_index(), normalized_axis, squeeze_axis};
        if (groups.find(key) == groups.end()) {
            group_order.push_back(key);
        }
        groups[key].push_back({gather, index_value});
    }

    size_t replaced = 0;
    for (const auto& key : group_order) {
        const auto& entries = groups.at(key);
        if (entries.empty()) {
            continue;
        }
        const auto [data_node, data_port, normalized_axis, squeeze_axis] = key;
        const ov::Output<ov::Node> data_output = data_node->output(data_port);
        const auto& data_shape = data_output.get_partial_shape();
        const int64_t rank = data_shape.rank().get_length();
        const int64_t axis_dimension = data_shape[normalized_axis].get_length();

        int64_t tail_size = 1;
        std::vector<int64_t> tail_dimensions;
        for (int64_t dimension = normalized_axis + 1; dimension < rank; ++dimension) {
            const int64_t length = data_shape[dimension].get_length();
            tail_size *= length;
            tail_dimensions.push_back(length);
        }

        ov::Output<ov::Node> split_input = data_output;
        int64_t piece_unit = 1;
        std::shared_ptr<ov::Node> shared_flat_reshape;
        if (squeeze_axis) {
            std::vector<int64_t> flat_pattern(static_cast<size_t>(normalized_axis), 0);
            flat_pattern.push_back(axis_dimension * tail_size);
            auto flat_constant = ov::op::v0::Constant::create(
                ov::element::i64, ov::Shape{flat_pattern.size()}, flat_pattern);
            shared_flat_reshape = std::make_shared<ov::op::v1::Reshape>(data_output, flat_constant, true);
            ov::copy_runtime_info(entries.front().node, shared_flat_reshape);
            split_input = shared_flat_reshape->output(0);
            piece_unit = tail_size;
        }

        const bool use_shared_split = entries.size() >= 2 && axis_dimension <= 128;
        std::shared_ptr<ov::op::v1::Split> shared_split;
        if (use_shared_split) {
            auto axis_constant = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {normalized_axis});
            shared_split = std::make_shared<ov::op::v1::Split>(
                split_input, axis_constant, static_cast<size_t>(axis_dimension));
            ov::NodeVector runtime_sources;
            runtime_sources.reserve(entries.size());
            for (const auto& entry : entries) {
                runtime_sources.push_back(entry.node);
            }
            ov::copy_runtime_info(runtime_sources, shared_split);
        }

        for (const auto& entry : entries) {
            const auto& gather = entry.node;
            const int64_t index = entry.index;
            ov::Output<ov::Node> sliced_output;
            if (use_shared_split) {
                sliced_output = shared_split->output(static_cast<size_t>(index));
            } else {
                auto axis_constant = ov::op::v0::Constant::create(
                    ov::element::i64, ov::Shape{}, {normalized_axis});
                std::vector<int64_t> split_lengths;
                size_t output_port = 0;
                if (index == 0) {
                    split_lengths = {piece_unit, (axis_dimension - 1) * piece_unit};
                } else if (index == axis_dimension - 1) {
                    split_lengths = {(axis_dimension - 1) * piece_unit, piece_unit};
                    output_port = 1;
                } else {
                    split_lengths = {index * piece_unit,
                                      piece_unit,
                                      (axis_dimension - 1 - index) * piece_unit};
                    output_port = 1;
                }
                auto lengths_constant = ov::op::v0::Constant::create(
                    ov::element::i64, ov::Shape{split_lengths.size()}, split_lengths);
                auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(
                    split_input, axis_constant, lengths_constant);
                ov::copy_runtime_info(gather, variadic_split);
                sliced_output = variadic_split->output(output_port);
            }

            if (squeeze_axis && tail_dimensions.size() > 1) {
                std::vector<int64_t> unflattened_pattern(static_cast<size_t>(normalized_axis), 0);
                unflattened_pattern.insert(
                    unflattened_pattern.end(), tail_dimensions.begin(), tail_dimensions.end());
                auto unflattened_constant = ov::op::v0::Constant::create(
                    ov::element::i64, ov::Shape{unflattened_pattern.size()}, unflattened_pattern);
                auto unflattened = std::make_shared<ov::op::v1::Reshape>(
                    sliced_output, unflattened_constant, true);
                ov::copy_runtime_info(gather, unflattened);
                sliced_output = unflattened->output(0);
            }

            if (sliced_output.get_partial_shape() != gather->get_output_partial_shape(0) ||
                sliced_output.get_element_type() != gather->get_output_element_type(0)) {
                continue;
            }
            if (sliced_output.get_node()->get_output_size() == 1) {
                const auto& consumers = gather->output(0).get_target_inputs();
                const bool feeds_result = std::any_of(
                    consumers.begin(), consumers.end(), [](const ov::Input<ov::Node>& input) {
                        return ov::is_type<ov::op::v0::Result>(input.get_node());
                    });
                if (feeds_result) {
                    sliced_output.get_node()->set_friendly_name(gather->get_friendly_name());
                }
            }
            const auto old_names = gather->output(0).get_names();
            gather->output(0).replace(sliced_output);
            if (!old_names.empty()) {
                sliced_output.add_names(old_names);
            }
            ov::copy_runtime_info({sliced_output.get_node_shared_ptr(), gather},
                                  sliced_output.get_node_shared_ptr());
            ++replaced;
        }
    }

    GPU_DEBUG_TRACE << "[scalar_gather] folded " << replaced << " scalar-constant Gather ops" << std::endl;
    return replaced > 0;
}

}  // namespace ov::intel_gpu
