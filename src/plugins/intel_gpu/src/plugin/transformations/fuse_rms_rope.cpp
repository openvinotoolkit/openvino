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

bool is_supported_fp_type(const ov::element::Type& et) {
    return et == ov::element::f16 || et == ov::element::bf16 || et == ov::element::f32;
}

// A node detached by an earlier graph pass (e.g. ov::replace_node) may stay alive in C++ scope
// via a caller-held shared_ptr, keeping its inputs registered on upstream outputs' target_inputs.
bool is_dead_node(const ov::Node* node, size_t depth = 0) {
    if (!node || node->get_output_size() == 0 || ov::is_type<ov::op::v0::Result>(node) || ov::is_type<ov::op::Sink>(node)) {
        return false;
    }
    for (size_t out_idx = 0; out_idx < node->get_output_size(); ++out_idx) {
        for (const auto& ti : node->output(out_idx).get_target_inputs()) {
            if (depth >= 4 || !is_dead_node(ti.get_node(), depth + 1)) {
                return false;
            }
        }
    }
    return true;
}

bool has_single_live_target_input(const ov::Output<ov::Node>& out, const ov::Node* expected_consumer = nullptr) {
    size_t live_inputs = 0;
    for (const auto& ti : out.get_target_inputs()) {
        const auto* consumer = ti.get_node();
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

bool originates_from_constant(const ov::Output<ov::Node>& val) {
    const ov::Node* cur = val.get_node();
    for (size_t depth = 0; cur != nullptr && depth < 6; ++depth) {
        if (ov::is_type<ov::op::v0::Constant>(cur)) {
            return true;
        }
        if ((ov::is_type<ov::op::v0::Convert>(cur) ||
             ov::is_type<ov::op::v1::Reshape>(cur) ||
             ov::is_type<ov::op::v0::Squeeze>(cur) ||
             ov::is_type<ov::op::v0::Unsqueeze>(cur) ||
             ov::is_type<ov::op::v1::Transpose>(cur)) &&
            cur->get_input_size() >= 1) {
            cur = cur->get_input_node_ptr(0);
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
    const auto& in_ps = slice_node->get_input_partial_shape(0);
    if (!in_ps.rank().is_static()) {
        return false;
    }
    const int64_t rank = in_ps.rank().get_length();
    if (target_axis < 0 || target_axis >= rank) {
        return false;
    }

    auto clamp_bound = [](int64_t v, int64_t dim_len) -> int64_t {
        if (v < 0) {
            return v <= -dim_len ? 0 : v + dim_len;
        }
        return std::min<int64_t>(v, dim_len);
    };

    if (const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(slice_node)) {
        if (slice->get_input_size() < 4 || slice->get_input_size() > 5) {
            return false;
        }
        const auto start_c = ov::util::get_constant_from_source(slice->input_value(1));
        const auto step_c = ov::util::get_constant_from_source(slice->input_value(3));
        if (!start_c || !step_c) {
            return false;
        }
        const auto starts = start_c->cast_vector<int64_t>();
        const auto steps = step_c->cast_vector<int64_t>();
        if (starts.empty() || starts.size() != steps.size()) {
            return false;
        }

        std::vector<int64_t> axes;
        if (slice->get_input_size() == 5) {
            const auto axes_c = ov::util::get_constant_from_source(slice->input_value(4));
            if (!axes_c) {
                return false;
            }
            axes = axes_c->cast_vector<int64_t>();
            if (axes.size() != starts.size()) {
                return false;
            }
        } else {
            axes.resize(starts.size());
            std::iota(axes.begin(), axes.end(), int64_t{0});
        }

        const auto stop_c = ov::util::get_constant_from_source(slice->input_value(2));
        std::vector<int64_t> stops;
        if (stop_c) {
            stops = stop_c->cast_vector<int64_t>();
            if (stops.size() != starts.size()) {
                return false;
            }
        }
        const int64_t max_int = slice->get_input_element_type(2) == ov::element::i32
                                    ? std::numeric_limits<int32_t>::max()
                                    : std::numeric_limits<int64_t>::max();

        for (size_t i = 0; i < axes.size(); ++i) {
            const int64_t axis = axes[i] < 0 ? axes[i] + rank : axes[i];
            if (axis < 0 || axis >= rank || steps[i] != 1) {
                return false;
            }
            if (axis == target_axis) {
                if (starts[i] != 0) {
                    return false;
                }
                if (stop_c && stops[i] < 0) {
                    return false;
                }
                continue;
            }
            if (!stop_c) {
                return false;
            }
            if (starts[i] == 0 && stops[i] >= max_int) {
                continue;
            }
            if (!in_ps[axis].is_static()) {
                return false;
            }
            const int64_t dim_len = in_ps[axis].get_length();
            if (clamp_bound(starts[i], dim_len) != 0 || clamp_bound(stops[i], dim_len) != dim_len) {
                return false;
            }
        }
        return true;
    }

    if (const auto ss = ov::as_type_ptr<ov::op::v1::StridedSlice>(slice_node)) {
        if (ss->get_input_size() < 3 || ss->get_input_size() > 4) {
            return false;
        }
        auto all_zero = [](const std::vector<int64_t>& mask) {
            return std::all_of(mask.begin(), mask.end(), [](int64_t v) {
                return v == 0;
            });
        };
        if (!all_zero(ss->get_shrink_axis_mask()) || !all_zero(ss->get_new_axis_mask()) || !all_zero(ss->get_ellipsis_mask())) {
            return false;
        }
        if (ss->get_input_size() == 4 && !ov::op::util::is_constant_and_all_values_equal_int(ss->input_value(3), 1)) {
            return false;
        }

        const auto begin_c = ov::util::get_constant_from_source(ss->input_value(1));
        if (!begin_c) {
            return false;
        }
        const auto begins = begin_c->cast_vector<int64_t>();
        const auto end_c = ov::util::get_constant_from_source(ss->input_value(2));
        std::vector<int64_t> ends;
        if (end_c) {
            ends = end_c->cast_vector<int64_t>();
        }
        const auto& begin_mask = ss->get_begin_mask();
        const auto& end_mask = ss->get_end_mask();
        const size_t num_sliced = std::max(begins.size(), ends.size());
        if (static_cast<int64_t>(num_sliced) > rank) {
            return false;
        }
        const int64_t max_int = ss->get_input_element_type(2) == ov::element::i32
                                    ? std::numeric_limits<int32_t>::max()
                                    : std::numeric_limits<int64_t>::max();

        for (size_t i = 0; i < num_sliced; ++i) {
            const bool b_ignored = (i >= begins.size()) || (i < begin_mask.size() && begin_mask[i] != 0);
            const bool e_ignored = (i < end_mask.size() && end_mask[i] != 0) || (end_c && i >= ends.size());
            if (static_cast<int64_t>(i) == target_axis) {
                if (!b_ignored && begins[i] != 0) {
                    return false;
                }
                if (!e_ignored && end_c && i < ends.size() && ends[i] < 0) {
                    return false;
                }
                continue;
            }
            const bool start_is_zero = b_ignored || begins[i] == 0;
            if (!start_is_zero) {
                if (!in_ps[i].is_static() || clamp_bound(begins[i], in_ps[i].get_length()) != 0) {
                    return false;
                }
            }
            if (!e_ignored) {
                if (!end_c || i >= ends.size()) {
                    return false;
                }
                if (ends[i] < max_int) {
                    if (!in_ps[i].is_static() || clamp_bound(ends[i], in_ps[i].get_length()) != in_ps[i].get_length()) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    return false;
}

bool feeds_rope_or_rotary_multiply(const std::shared_ptr<ov::Node>& gather_node, bool table_is_const) {
    if (!gather_node || gather_node->get_output_size() < 1) {
        return false;
    }
    std::deque<std::pair<const ov::Node*, size_t>> q{{gather_node.get(), 0}};
    std::unordered_set<const ov::Node*> visited{gather_node.get()};
    while (!q.empty()) {
        const auto [cur, depth] = q.front();
        q.pop_front();
        if (cur->get_output_size() < 1) {
            continue;
        }
        for (const auto& target_in : cur->output(0).get_target_inputs()) {
            const auto* user = target_in.get_node();
            if (ov::is_type<ov::op::internal::RoPE>(user)) {
                return true;
            }
            if (table_is_const && ov::is_type<ov::op::v1::Multiply>(user)) {
                return true;
            }
            if (depth < 6 && user->get_output_size() == 1 &&
                (ov::is_type<ov::op::v0::Unsqueeze>(user) ||
                 ov::is_type<ov::op::v0::Squeeze>(user) ||
                 ov::is_type<ov::op::v1::Reshape>(user) ||
                 ov::is_type<ov::op::v1::Transpose>(user) ||
                 ov::is_type<ov::op::v0::Convert>(user) ||
                 ov::is_type<ov::op::v1::Broadcast>(user) ||
                 ov::is_type<ov::op::v3::Broadcast>(user) ||
                 ov::is_type<ov::op::v0::Tile>(user)) &&
                visited.insert(user).second) {
                q.emplace_back(user, depth + 1);
            }
        }
    }
    return false;
}

struct ExtractedGatherCosSin {
    std::shared_ptr<ov::op::v0::Constant> const_table;
    ov::Output<ov::Node> pos_ids;
    ov::NodeVector chain_nodes;
    bool preserves_2d_pos_axes = false;
};

bool extract_rope_gather_branch(const ov::Output<ov::Node>& branch_out,
                                size_t expected_last_dim,
                                ExtractedGatherCosSin& out_info) {
    const auto target_et = branch_out.get_element_type();
    if (!is_supported_fp_type(target_et)) {
        return false;
    }

    const auto& branch_ps = branch_out.get_partial_shape();
    if (!branch_ps.rank().is_static() || branch_ps.size() != 4 ||
        !branch_ps[1].is_static() || branch_ps[1].get_length() != 1 ||
        !branch_ps[3].is_static() || static_cast<size_t>(branch_ps[3].get_length()) != expected_last_dim) {
        return false;
    }

    auto static_prefix_product = [](const ov::PartialShape& ps, int64_t& prod_out) -> bool {
        if (!ps.rank().is_static() || ps.size() < 1) {
            return false;
        }
        int64_t prod = 1;
        for (size_t i = 0; i + 1 < ps.size(); ++i) {
            if (!ps[i].is_static()) {
                return false;
            }
            prod *= ps[i].get_length();
        }
        prod_out = prod;
        return true;
    };

    ov::NodeVector chain;
    ov::Output<ov::Node> cur = branch_out;
    bool only_unsq_axis1_and_cvt = true;
    size_t unsq_axis1_count = 0;
    size_t shape_op_count = 0;

    // Walk 1..4 shape/type ops (Convert, Unsqueeze, Squeeze, Reshape) between Gather and RoPE's 4D cos/sin input,
    // ensuring every op preserves the trailing D == expected_last_dim slice and row-major token ordering.
    while (chain.size() < 6) {
        const auto cur_node = cur.get_node_shared_ptr();
        if (!cur_node || ov::as_type_ptr<ov::op::util::GatherBase>(cur_node)) {
            break;
        }

        if (auto cvt = ov::as_type_ptr<ov::op::v0::Convert>(cur_node)) {
            if (cvt->get_input_size() != 1 || cvt->get_output_size() < 1 ||
                !is_supported_fp_type(cvt->get_input_element_type(0))) {
                return false;
            }
            const auto& in_ps = cvt->get_input_partial_shape(0);
            if (!in_ps.rank().is_static() || in_ps.size() < 2 ||
                !in_ps[in_ps.size() - 1].is_static() ||
                static_cast<size_t>(in_ps[in_ps.size() - 1].get_length()) != expected_last_dim) {
                return false;
            }
            chain.push_back(cvt);
            cur = cvt->input_value(0);
        } else if (auto unsq = ov::as_type_ptr<ov::op::v0::Unsqueeze>(cur_node)) {
            if (++shape_op_count > 4 || unsq->get_input_size() != 2 || unsq->get_output_size() < 1) {
                return false;
            }
            const auto axes_c = ov::util::get_constant_from_source(unsq->input_value(1));
            if (!axes_c) {
                return false;
            }
            const auto axes = axes_c->cast_vector<int64_t>();
            const auto& in_ps = unsq->get_input_partial_shape(0);
            const auto& out_ps = unsq->get_output_partial_shape(0);
            if (axes.empty() || !in_ps.rank().is_static() || !out_ps.rank().is_static() ||
                in_ps.size() < 2 || out_ps.size() < 3 ||
                !in_ps[in_ps.size() - 1].is_static() ||
                static_cast<size_t>(in_ps[in_ps.size() - 1].get_length()) != expected_last_dim ||
                !out_ps[out_ps.size() - 1].is_static() ||
                static_cast<size_t>(out_ps[out_ps.size() - 1].get_length()) != expected_last_dim) {
                return false;
            }
            const int64_t out_rank = static_cast<int64_t>(out_ps.size());
            for (int64_t ax : axes) {
                const int64_t norm_ax = ax < 0 ? ax + out_rank : ax;
                if (norm_ax < 0 || norm_ax >= out_rank - 1) {
                    return false;
                }
            }
            const int64_t first_norm_ax = axes[0] < 0 ? axes[0] + out_rank : axes[0];
            if (in_ps.size() == 3 && out_ps.size() == 4 && axes.size() == 1 && first_norm_ax == 1) {
                ++unsq_axis1_count;
            } else {
                only_unsq_axis1_and_cvt = false;
            }
            chain.push_back(unsq);
            cur = unsq->input_value(0);
        } else if (auto sq = ov::as_type_ptr<ov::op::v0::Squeeze>(cur_node)) {
            if (++shape_op_count > 4 || sq->get_input_size() != 2 || sq->get_output_size() < 1) {
                return false;
            }
            only_unsq_axis1_and_cvt = false;
            const auto axes_c = ov::util::get_constant_from_source(sq->input_value(1));
            if (!axes_c) {
                return false;
            }
            const auto axes = axes_c->cast_vector<int64_t>();
            const auto& in_ps = sq->get_input_partial_shape(0);
            const auto& out_ps = sq->get_output_partial_shape(0);
            if (axes.empty() || !in_ps.rank().is_static() || !out_ps.rank().is_static() ||
                in_ps.size() < 3 || out_ps.size() < 2 ||
                !in_ps[in_ps.size() - 1].is_static() ||
                static_cast<size_t>(in_ps[in_ps.size() - 1].get_length()) != expected_last_dim ||
                !out_ps[out_ps.size() - 1].is_static() ||
                static_cast<size_t>(out_ps[out_ps.size() - 1].get_length()) != expected_last_dim) {
                return false;
            }
            const int64_t in_rank = static_cast<int64_t>(in_ps.size());
            for (int64_t ax : axes) {
                const int64_t norm_ax = ax < 0 ? ax + in_rank : ax;
                if (norm_ax < 0 || norm_ax >= in_rank - 1 ||
                    !in_ps[norm_ax].is_static() || in_ps[norm_ax].get_length() != 1) {
                    return false;
                }
            }
            chain.push_back(sq);
            cur = sq->input_value(0);
        } else if (auto resh = ov::as_type_ptr<ov::op::v1::Reshape>(cur_node)) {
            if (++shape_op_count > 4 || resh->get_input_size() != 2 || resh->get_output_size() < 1) {
                return false;
            }
            only_unsq_axis1_and_cvt = false;
            const auto& in_ps = resh->get_input_partial_shape(0);
            const auto& out_ps = resh->get_output_partial_shape(0);
            if (!in_ps.rank().is_static() || !out_ps.rank().is_static() ||
                in_ps.size() < 2 || out_ps.size() < 2 ||
                !in_ps[in_ps.size() - 1].is_static() ||
                static_cast<size_t>(in_ps[in_ps.size() - 1].get_length()) != expected_last_dim ||
                !out_ps[out_ps.size() - 1].is_static() ||
                static_cast<size_t>(out_ps[out_ps.size() - 1].get_length()) != expected_last_dim) {
                return false;
            }
            int64_t in_prod = 0;
            int64_t out_prod = 0;
            if (static_prefix_product(in_ps, in_prod) && static_prefix_product(out_ps, out_prod) &&
                in_prod != out_prod) {
                return false;
            }
            chain.push_back(resh);
            cur = resh->input_value(0);
        } else {
            return false;
        }
    }

    auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(cur.get_node_shared_ptr());
    if (!gather || gather->get_input_size() < 3 || gather->get_batch_dims() != 0) {
        return false;
    }
    const auto axis_c = ov::util::get_constant_from_source(gather->input_value(2));
    if (!axis_c) {
        return false;
    }
    const auto axis_vals = axis_c->cast_vector<int64_t>();
    const auto& tbl_ps = gather->get_input_partial_shape(0);
    if (axis_vals.size() != 1 || !tbl_ps.rank().is_static() || tbl_ps.size() != 2) {
        return false;
    }
    const int64_t gather_axis = axis_vals[0] < 0 ? axis_vals[0] + 2 : axis_vals[0];
    if (gather_axis != 0) {
        return false;
    }

    const auto pos_ids = gather->input_value(1);
    const auto& pos_ps = pos_ids.get_partial_shape();
    const auto pos_et = pos_ids.get_element_type();
    if (!pos_ps.rank().is_static() || (pos_ps.size() != 1 && pos_ps.size() != 2) ||
        (pos_et != ov::element::i32 && pos_et != ov::element::i64)) {
        return false;
    }

    if (branch_ps[0].is_static() && branch_ps[2].is_static()) {
        bool pos_all_static = true;
        int64_t pos_prod = 1;
        for (size_t i = 0; i < pos_ps.size(); ++i) {
            if (!pos_ps[i].is_static()) {
                pos_all_static = false;
                break;
            }
            pos_prod *= pos_ps[i].get_length();
        }
        if (pos_all_static && pos_prod != branch_ps[0].get_length() * branch_ps[2].get_length()) {
            return false;
        }
    }

    ov::Output<ov::Node> tbl_src = gather->input_value(0);
    std::shared_ptr<ov::op::v0::Constant> tbl_const = ov::as_type_ptr<ov::op::v0::Constant>(tbl_src.get_node_shared_ptr());
    if (!tbl_const) {
        tbl_const = ov::util::get_constant_from_source(tbl_src);
    }
    if (!tbl_const) {
        return false;
    }
    const auto& tbl_shape = tbl_const->get_shape();
    if (tbl_shape.size() != 2 || tbl_shape[0] == 0 || tbl_shape[1] != expected_last_dim) {
        return false;
    }

    if (tbl_const->get_element_type() != target_et) {
        auto converted = ov::util::get_constant_from_source(std::make_shared<ov::op::v0::Convert>(tbl_const, target_et));
        if (!converted) {
            return false;
        }
        tbl_const = converted;
    }

    chain.push_back(gather);
    out_info.const_table = std::move(tbl_const);
    out_info.pos_ids = pos_ids;
    out_info.chain_nodes = std::move(chain);
    out_info.preserves_2d_pos_axes = (pos_ps.size() == 2 && only_unsq_axis1_and_cvt && unsq_axis1_count == 1);
    return true;
}

void copy_rope_rt_info_preserving_rms_eps(const ov::NodeVector& from,
                                          const std::shared_ptr<ov::op::internal::RoPE>& old_rope,
                                          const std::shared_ptr<ov::op::internal::RoPE>& new_rope) {
    ov::copy_runtime_info(from, new_rope);
    const auto eps_it = old_rope->get_rt_info().find(fuse_rms_rope_epsilon_key);
    if (eps_it != old_rope->get_rt_info().end()) {
        new_rope->get_rt_info()[fuse_rms_rope_epsilon_key] = eps_it->second;
    }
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
        const auto in0_et = rope->get_input_element_type(0);
        if (config.gather_position_arg_id != 0 || config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.is_interleaved || config.input_interleaved || config.output_trans0213 || config.support_2d_rope || config.support_3d_rope ||
            config.slice_start != 0 || config.slice_stop != 0 ||
            (in0_et != ov::element::f16 && in0_et != ov::element::bf16) ||
            rope->get_output_element_type(0) != in0_et) {
            continue;
        }

        const auto cos_et = rope->get_input_element_type(1);
        const auto sin_et = rope->get_input_element_type(2);
        if (cos_et != sin_et || (cos_et != in0_et && cos_et != ov::element::f32)) {
            continue;
        }

        const auto& rope_shape = rope->get_input_partial_shape(0);
        if (rope_shape.rank().is_dynamic() || rope_shape.rank().get_length() != 4 || !rope_shape[3].is_static()) {
            continue;
        }
        const auto head_size = static_cast<size_t>(rope_shape[3].get_length());
        if (config.rotary_ndims == 0 || config.rotary_ndims > head_size || head_size > 4096 ||
            (head_size % 32) != 0 || (config.rotary_ndims % 32) != 0) {
            continue;
        }

        // The RMSNorm either feeds RoPE directly (transpose already absorbed) or through a single view.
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
            if (auto tr = ov::as_type_ptr<ov::op::v1::Transpose>(producer)) {
                if (tr->get_input_size() != 2) {
                    continue;
                }
                const auto order_c = ov::util::get_constant_from_source(tr->input_value(1));
                if (!order_c) {
                    continue;
                }
                const auto order = order_c->cast_vector<int64_t>();
                if (order.size() != 4 || order[3] != 3) {
                    continue;
                }
            }
            view = producer;
            rms = ov::as_type_ptr<ov::op::internal::RMS>(view->get_input_node_shared_ptr(0));
        }

        if (!rms || rms->get_input_size() < 1 || rms->get_output_size() < 1 ||
            !has_single_live_target_input(rms->output(0), view ? view.get() : rope.get()) ||
            rms->get_input_element_type(0) != in0_et || rms->get_output_element_type(0) != in0_et) {
            continue;
        }

        const auto& rms_in_ps = rms->get_input_partial_shape(0);
        if (!rms_in_ps.rank().is_static() || rms_in_ps.rank().get_length() < 1) {
            continue;
        }
        const int64_t rms_rank = rms_in_ps.rank().get_length();
        const int64_t rms_axis = rms->get_axis() < 0 ? rms->get_axis() + rms_rank : rms->get_axis();
        if (rms_axis != rms_rank - 1 || !rms_in_ps[rms_rank - 1].is_static() ||
            static_cast<size_t>(rms_in_ps[rms_rank - 1].get_length()) != head_size) {
            continue;
        }

        const bool has_gamma = rms->get_elementwise_affine();
        if (has_gamma) {
            if (rms->get_input_size() != 2 || !is_supported_fp_type(rms->get_input_element_type(1))) {
                continue;
            }
            const auto& gamma_ps = rms->get_input_partial_shape(1);
            if (!gamma_ps.is_static()) {
                continue;
            }
            const auto gamma_shape = gamma_ps.to_shape();
            if (ov::shape_size(gamma_shape) != head_size || (!gamma_shape.empty() && gamma_shape.back() != head_size)) {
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

    auto gather_m = wrap_type<ov::op::util::GatherBase>({any_input(), any_input(), any_input()});

    ov::matcher_pass_callback callback = [this, require_const_table](Matcher& m) {
        auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(m.get_match_root());
        if (!gather || gather->get_input_size() < 3 || transformation_callback(gather) || gather->get_batch_dims() != 0) {
            return false;
        }

        const auto axis_c = ov::util::get_constant_from_source(gather->input_value(2));
        if (!axis_c) {
            return false;
        }
        const auto axis_vals = axis_c->cast_vector<int64_t>();
        const auto& gather_in_ps = gather->get_input_partial_shape(0);
        if (axis_vals.size() != 1 || !gather_in_ps.rank().is_static() || gather_in_ps.size() < 1) {
            return false;
        }
        const int64_t gather_rank = gather_in_ps.rank().get_length();
        const int64_t gather_axis = axis_vals[0] < 0 ? axis_vals[0] + gather_rank : axis_vals[0];
        if (gather_axis != 0) {
            return false;
        }

        auto producer = gather->get_input_node_shared_ptr(0);
        if (!producer) {
            return false;
        }
        if (is_zero_offset_unit_step_prefix_slice(producer, 0)) {
            const auto table = producer->input_value(0);
            const bool table_is_const = originates_from_constant(table);
            if (require_const_table && !table_is_const) {
                return false;
            }
            bool indices_non_neg = false;
            if (const auto idx_c = ov::util::get_constant_from_source(gather->input_value(1))) {
                const auto idx_vals = idx_c->cast_vector<int64_t>();
                indices_non_neg = std::all_of(idx_vals.begin(), idx_vals.end(), [](int64_t v) {
                    return v >= 0;
                });
            }
            if (!indices_non_neg && !feeds_rope_or_rotary_multiply(gather, table_is_const)) {
                return false;
            }
            gather->input(0).replace_source_output(table);
            gather->validate_and_infer_types();
            return true;
        }

        // Also handle 4D [1, 1, max_seq, D] -> Slice(axis=2, start=0, step=1) -> Reshape/Squeeze([?, D]) -> Gather(axis=0)
        if ((ov::is_type<ov::op::v1::Reshape>(producer) || ov::is_type<ov::op::v0::Squeeze>(producer)) &&
            producer->get_input_size() >= 1 && producer->get_output_size() == 1 &&
            has_single_live_target_input(producer->output(0), gather.get()) &&
            gather_in_ps.size() == 2 && gather_in_ps[1].is_static()) {
            auto slice_4d = producer->get_input_node_shared_ptr(0);
            if (is_zero_offset_unit_step_prefix_slice(slice_4d, 2)) {
                const auto table_4d = slice_4d->input_value(0);
                const auto& t4_ps = table_4d.get_partial_shape();
                if (t4_ps.is_static() && t4_ps.size() == 4 &&
                    t4_ps[0].get_length() == 1 && t4_ps[1].get_length() == 1 &&
                    t4_ps[3] == gather_in_ps[1]) {
                    const bool table_is_const = originates_from_constant(table_4d);
                    if (require_const_table && !table_is_const) {
                        return false;
                    }
                    if (!feeds_rope_or_rotary_multiply(gather, table_is_const)) {
                        return false;
                    }
                    auto shape_2d = ov::op::v0::Constant::create(
                        ov::element::i64, ov::Shape{2}, {t4_ps[2].get_length(), t4_ps[3].get_length()});
                    auto reshaped_tbl = std::make_shared<ov::op::v1::Reshape>(table_4d, shape_2d, false);
                    ov::copy_runtime_info({slice_4d, producer}, reshaped_tbl);
                    gather->input(0).replace_source_output(reshaped_tbl->output(0));
                    gather->validate_and_infer_types();
                    return true;
                }
            }
        }

        return false;
    };

    register_matcher(std::make_shared<Matcher>(gather_m, "FoldPrefixSliceBeforeGather"), callback);
}

TransposeRoPEMatcher::TransposeRoPEMatcher() {
    using namespace ov::pass::pattern;

    auto root_m = wrap_type<ov::op::internal::RoPE>();

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(m.get_match_root());
        if (!rope || (rope->get_input_size() != 3 && rope->get_input_size() != 4) || transformation_callback(rope)) {
            return false;
        }

        const auto& config = rope->get_config();
        if (config.input_trans0213 || config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.is_interleaved || config.input_interleaved || config.support_2d_rope || config.support_3d_rope ||
            config.slice_start != 0 || config.slice_stop != 0) {
            return false;
        }

        const auto& in_ps = rope->get_input_partial_shape(0);
        if (!in_ps.rank().is_static() || in_ps.size() != 4) {
            return false;
        }

        auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(rope->get_input_node_shared_ptr(0));
        if (!transpose || transpose->get_input_size() != 2 || transpose->get_output_size() != 1 ||
            !has_single_live_target_input(transpose->output(0), rope.get())) {
            return false;
        }

        const auto order_c = ov::util::get_constant_from_source(transpose->input_value(1));
        if (!order_c) {
            return false;
        }
        const auto order = order_c->cast_vector<int64_t>();
        if (order != std::vector<int64_t>{0, 2, 1, 3}) {
            return false;
        }

        auto new_config = config;
        new_config.input_trans0213 = true;
        auto new_inputs = rope->input_values();
        new_inputs[0] = transpose->input_value(0);

        auto new_rope = std::make_shared<ov::op::internal::RoPE>(new_inputs, new_config);
        new_rope->set_friendly_name(rope->get_friendly_name());
        copy_rope_rt_info_preserving_rms_eps({transpose, rope}, rope, new_rope);
        ov::replace_node(rope, new_rope);
        register_new_node(new_rope);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(root_m, "TransposeRoPEMatcher"), callback);
}

FuseRoPEGatherCosSin::FuseRoPEGatherCosSin() {
    using namespace ov::pass::pattern;

    auto rope_m = wrap_type<ov::op::internal::RoPE>();

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(m.get_match_root());
        if (!rope || rope->get_input_size() != 3 || transformation_callback(rope)) {
            return false;
        }

        const auto& config = rope->get_config();
        if (config.gather_position_arg_id != 0 ||
            rope->get_rt_info().count(fuse_rms_rope_epsilon_key) > 0 ||
            config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.is_interleaved || config.output_trans0213 ||
            config.support_2d_rope || config.support_3d_rope || config.rotary_ndims == 0) {
            return false;
        }

        const auto& cos_ps = rope->get_input_partial_shape(1);
        const auto& sin_ps = rope->get_input_partial_shape(2);
        if (!cos_ps.rank().is_static() || !sin_ps.rank().is_static() || cos_ps.size() != 4 || sin_ps.size() != 4 ||
            !cos_ps[1].is_static() || cos_ps[1].get_length() != 1 ||
            !sin_ps[1].is_static() || sin_ps[1].get_length() != 1 ||
            !cos_ps[3].is_static() || cos_ps[3] != sin_ps[3] ||
            !cos_ps[0].compatible(sin_ps[0]) || !cos_ps[2].compatible(sin_ps[2])) {
            return false;
        }
        const bool cos_c0_is_one = cos_ps[0].is_static() && cos_ps[0].get_length() == 1;
        const bool sin_c0_is_one = sin_ps[0].is_static() && sin_ps[0].get_length() == 1;
        const bool cos_c2_is_one = cos_ps[2].is_static() && cos_ps[2].get_length() == 1;
        const bool sin_c2_is_one = sin_ps[2].is_static() && sin_ps[2].get_length() == 1;
        if (cos_c0_is_one != sin_c0_is_one || cos_c2_is_one != sin_c2_is_one) {
            return false;
        }
        const auto table_dim = static_cast<size_t>(cos_ps[3].get_length());
        if (table_dim != config.rotary_ndims && table_dim != config.rotary_ndims / 2) {
            return false;
        }

        ExtractedGatherCosSin cos_info;
        ExtractedGatherCosSin sin_info;
        if (!extract_rope_gather_branch(rope->input_value(1), table_dim, cos_info) ||
            !extract_rope_gather_branch(rope->input_value(2), table_dim, sin_info)) {
            return false;
        }

        if (cos_info.pos_ids != sin_info.pos_ids ||
            cos_info.const_table->get_element_type() != sin_info.const_table->get_element_type() ||
            cos_info.const_table->get_shape() != sin_info.const_table->get_shape()) {
            return false;
        }

        auto get_or_create_2d_pos_reshape = [&](const ov::Output<ov::Node>& src,
                                                const std::vector<int64_t>& pattern) -> ov::Output<ov::Node> {
            for (const auto& ti : src.get_target_inputs()) {
                if (auto existing = ov::as_type_ptr<ov::op::v1::Reshape>(ti.get_node()->shared_from_this())) {
                    if (ti.get_index() == 0 && existing->get_input_size() == 2 && !existing->get_special_zero()) {
                        if (auto pat_c = ov::util::get_constant_from_source(existing->input_value(1))) {
                            if (pat_c->cast_vector<int64_t>() == pattern) {
                                return existing->output(0);
                            }
                        }
                    }
                }
            }
            auto pat_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, pattern);
            auto resh = std::make_shared<ov::op::v1::Reshape>(src, pat_const, false);
            ov::copy_runtime_info(rope, {pat_const, resh});
            register_new_node(resh);
            return resh->output(0);
        };

        // Align INPUT3 (GATHER_RANK == 2: [G0, G1], indexed by b along G0 and p along G1 in rope_opt.cl)
        // with RoPE's 4D cos/sin [C0, 1, C2, D] so PA flattened-token [S, 1, 1, D] with pos_ids [1, S]
        // becomes [S, 1] instead of broadcasting position 0 across all tokens.
        const auto& pos_ps = cos_info.pos_ids.get_partial_shape();
        const auto& c0 = cos_ps[0];
        const auto& c2 = cos_ps[2];
        ov::Output<ov::Node> aligned_pos_ids;
        if (cos_c2_is_one) {
            if (pos_ps.size() == 2 && pos_ps[1].is_static() && pos_ps[1].get_length() == 1 && pos_ps[0].compatible(c0)) {
                aligned_pos_ids = cos_info.pos_ids;
            } else {
                aligned_pos_ids = get_or_create_2d_pos_reshape(cos_info.pos_ids, {-1, 1});
            }
        } else if (cos_c0_is_one) {
            if (pos_ps.size() == 2 && pos_ps[0].is_static() && pos_ps[0].get_length() == 1 && pos_ps[1].compatible(c2)) {
                aligned_pos_ids = cos_info.pos_ids;
            } else {
                aligned_pos_ids = get_or_create_2d_pos_reshape(cos_info.pos_ids, {1, -1});
            }
        } else if (pos_ps.size() == 2 &&
                   ((c0.is_static() && c2.is_static() && pos_ps[0] == c0 && pos_ps[1] == c2) ||
                    (cos_info.preserves_2d_pos_axes && sin_info.preserves_2d_pos_axes))) {
            aligned_pos_ids = cos_info.pos_ids;
        } else {
            return false;
        }

        auto new_config = config;
        new_config.gather_position_arg_id = 3;
        if (table_dim == config.rotary_ndims / 2) {
            new_config.cos_sin_ndims = table_dim;
        }

        ov::OutputVector new_inputs{rope->input_value(0), cos_info.const_table, sin_info.const_table, aligned_pos_ids};
        auto new_rope = std::make_shared<ov::op::internal::RoPE>(new_inputs, new_config);
        new_rope->set_friendly_name(rope->get_friendly_name());

        ov::NodeVector rt_sources = cos_info.chain_nodes;
        rt_sources.insert(rt_sources.end(), sin_info.chain_nodes.begin(), sin_info.chain_nodes.end());
        rt_sources.push_back(rope);
        copy_rope_rt_info_preserving_rms_eps(rt_sources, rope, new_rope);
        ov::replace_node(rope, new_rope);
        register_new_node(new_rope);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(rope_m, "FuseRoPEGatherCosSin"), callback);
}

CommuteReshapeBeforeUnaryActivation::CommuteReshapeBeforeUnaryActivation() {
    using namespace ov::pass::pattern;

    auto act_m = wrap_type<ov::op::v4::Swish,
                           ov::op::v0::Sigmoid,
                           ov::op::v0::Relu,
                           ov::op::v0::Tanh,
                           ov::op::v0::Gelu,
                           ov::op::v7::Gelu>();

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        auto act = m.get_match_root();
        if (!act || act->get_input_size() < 1 || act->get_output_size() != 1 || transformation_callback(act)) {
            return false;
        }

        if (ov::is_type<ov::op::v4::Swish>(act)) {
            if (act->get_input_size() != 1 && act->get_input_size() != 2) {
                return false;
            }
            if (act->get_input_size() == 2) {
                const auto beta = ov::as_type_ptr<ov::op::v0::Constant>(act->get_input_node_shared_ptr(1));
                if (!beta || ov::shape_size(beta->get_shape()) != 1) {
                    return false;
                }
            }
        } else if (act->get_input_size() != 1) {
            return false;
        }

        auto r = ov::as_type_ptr<ov::op::v1::Reshape>(act->get_input_node_shared_ptr(0));
        if (!r || r->get_input_size() != 2 || r->get_output_size() != 1 ||
            r->output(0).get_target_inputs().size() != 1) {
            return false;
        }

        auto x = r->input_value(0);
        auto x_node = x.get_node_shared_ptr();
        if (!x_node || x.get_target_inputs().size() != 1 ||
            !is_supported_fp_type(x.get_element_type()) ||
            act->get_output_element_type(0) != x.get_element_type()) {
            return false;
        }

        bool is_fusable_matmul_producer = false;
        if (ov::is_type<ov::op::v0::MatMul>(x_node)) {
            is_fusable_matmul_producer = true;
        } else if (ov::is_type<ov::op::v1::Add>(x_node) && x_node->get_input_size() == 2) {
            const auto in0 = x_node->input_value(0);
            const auto in1 = x_node->input_value(1);
            if (ov::is_type<ov::op::v0::MatMul>(in0.get_node()) && in0.get_target_inputs().size() == 1 &&
                originates_from_constant(in1)) {
                is_fusable_matmul_producer = true;
            } else if (ov::is_type<ov::op::v0::MatMul>(in1.get_node()) && in1.get_target_inputs().size() == 1 &&
                       originates_from_constant(in0)) {
                is_fusable_matmul_producer = true;
            }
        }
        if (!is_fusable_matmul_producer) {
            return false;
        }

        ov::OutputVector new_act_inputs = act->input_values();
        new_act_inputs[0] = x;
        auto new_act = act->clone_with_new_inputs(new_act_inputs);
        new_act->set_friendly_name(act->get_friendly_name() + "_act");

        auto new_reshape = std::make_shared<ov::op::v1::Reshape>(new_act->output(0), r->input_value(1), r->get_special_zero());
        if (new_reshape->get_output_partial_shape(0) != act->get_output_partial_shape(0) ||
            new_reshape->get_output_element_type(0) != act->get_output_element_type(0)) {
            return false;
        }

        new_reshape->set_friendly_name(act->get_friendly_name());
        ov::copy_runtime_info({r, act}, {new_act, new_reshape});
        ov::replace_node(act, new_reshape);
        register_new_node(new_act);
        register_new_node(new_reshape);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(act_m, "CommuteReshapeBeforeUnaryActivation"), callback);
}

CollapseConsecutiveReshapes::CollapseConsecutiveReshapes() {
    using namespace ov::pass::pattern;

    auto p1_m = wrap_type<ov::op::v0::Constant>();
    auto r1_m = wrap_type<ov::op::v1::Reshape>({any_input(), p1_m});
    auto p2_m = wrap_type<ov::op::v0::Constant>();
    auto r2_m = wrap_type<ov::op::v1::Reshape>({r1_m, p2_m});

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        auto r2 = ov::as_type_ptr<ov::op::v1::Reshape>(m.get_match_root());
        if (!r2 || r2->get_input_size() != 2 || r2->get_output_size() != 1 || transformation_callback(r2)) {
            return false;
        }
        auto r1 = ov::as_type_ptr<ov::op::v1::Reshape>(r2->get_input_node_shared_ptr(0));
        if (!r1 || r1->get_input_size() != 2 || r1->get_output_size() != 1 ||
            !has_single_live_target_input(r1->output(0), r2.get())) {
            return false;
        }

        const auto c1 = ov::as_type_ptr<ov::op::v0::Constant>(r1->get_input_node_shared_ptr(1));
        const auto c2 = ov::as_type_ptr<ov::op::v0::Constant>(r2->get_input_node_shared_ptr(1));
        if (!c1 || !c2) {
            return false;
        }

        auto x = r1->input_value(0);
        const auto& x_ps = x.get_partial_shape();
        const auto& r1_ps = r1->get_output_partial_shape(0);
        const auto& r2_ps = r2->get_output_partial_shape(0);
        if (!x_ps.rank().is_static() || !r1_ps.rank().is_static() || !r2_ps.rank().is_static()) {
            return false;
        }
        if (!x_ps.is_static() && r2_ps.is_static()) {
            return false;
        }

        const auto p1 = c1->cast_vector<int64_t>();
        const auto p2 = c2->cast_vector<int64_t>();
        if (p1.size() != r1_ps.size() || p2.size() != r2_ps.size()) {
            return false;
        }

        const bool sz1 = r1->get_special_zero();
        const bool sz2 = r2->get_special_zero();
        std::vector<int64_t> p_new = p2;
        bool need_sz = false;

        for (size_t i = 0; i < p2.size(); ++i) {
            if (sz2 && p2[i] == 0) {
                if (r1_ps[i].is_static()) {
                    p_new[i] = r1_ps[i].get_length();
                } else if (sz1 && i < p1.size() && p1[i] == 0 && i < x_ps.size()) {
                    p_new[i] = 0;
                    need_sz = true;
                } else {
                    return false;
                }
            }
        }

        // If x and r2 are provably the exact same runtime shape, eliminate both reshapes completely.
        if (x_ps.size() == r2_ps.size()) {
            size_t x_dyn_cnt = 0;
            size_t r2_dyn_cnt = 0;
            for (size_t d = 0; d < x_ps.size(); ++d) {
                if (x_ps[d].is_dynamic()) {
                    ++x_dyn_cnt;
                }
                if (r2_ps[d].is_dynamic()) {
                    ++r2_dyn_cnt;
                }
            }
            bool exact_same_shape = true;
            for (size_t d = 0; d < x_ps.size(); ++d) {
                if (x_ps[d].is_static() && r2_ps[d].is_static()) {
                    if (x_ps[d].get_length() != r2_ps[d].get_length()) {
                        exact_same_shape = false;
                        break;
                    }
                } else if (need_sz && p_new[d] == 0) {
                    continue;
                } else if (x_ps[d].is_dynamic() && r2_ps[d].is_dynamic() && x_dyn_cnt == 1 && r2_dyn_cnt == 1) {
                    continue;
                } else {
                    exact_same_shape = false;
                    break;
                }
            }
            if (exact_same_shape && x_ps == r2_ps) {
                const auto old_names = r2->output(0).get_names();
                r2->output(0).replace(x);
                if (!old_names.empty()) {
                    x.add_names(old_names);
                }
                return true;
            }
        }

        auto new_const = ov::op::v0::Constant::create(c2->get_element_type(), ov::Shape{p_new.size()}, p_new);
        auto new_reshape = std::make_shared<ov::op::v1::Reshape>(x, new_const, need_sz);
        if (new_reshape->get_output_partial_shape(0) != r2_ps) {
            return false;
        }
        new_reshape->set_friendly_name(r2->get_friendly_name());
        ov::copy_runtime_info({r1, r2}, new_reshape);
        ov::replace_node(r2, new_reshape);
        register_new_node(new_reshape);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(r2_m, "CollapseConsecutiveReshapes"), callback);
}

bool FoldScalarConstantGather::run_on_model(const std::shared_ptr<ov::Model>& model) {
    struct GatherEntry {
        std::shared_ptr<ov::op::util::GatherBase> node;
        int64_t idx = 0;
    };
    using GroupKey = std::tuple<ov::Node*, size_t, int64_t, bool>;
    std::map<GroupKey, std::vector<GatherEntry>> groups;
    std::vector<GroupKey> group_order;

    for (const auto& op : model->get_ordered_ops()) {
        auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(op);
        if (!gather || gather->get_input_size() < 3 || gather->get_output_size() != 1 ||
            transformation_callback(gather) || gather->get_batch_dims() != 0) {
            continue;
        }

        const auto data_out = gather->input_value(0);
        if (originates_from_constant(data_out)) {
            continue;
        }
        const auto data_et = data_out.get_element_type();
        if (!is_supported_fp_type(data_et) || gather->get_output_element_type(0) != data_et) {
            continue;
        }

        const auto& data_ps = data_out.get_partial_shape();
        if (!data_ps.rank().is_static() || data_ps.size() < 3) {
            continue;
        }
        const int64_t rank = data_ps.rank().get_length();

        const auto axis_c = ov::util::get_constant_from_source(gather->input_value(2));
        if (!axis_c) {
            continue;
        }
        const auto axis_vals = axis_c->cast_vector<int64_t>();
        if (axis_vals.size() != 1) {
            continue;
        }
        const int64_t norm_axis = axis_vals[0] < 0 ? axis_vals[0] + rank : axis_vals[0];
        if (norm_axis < 1 || norm_axis >= rank || !data_ps[norm_axis].is_static()) {
            continue;
        }
        const int64_t d_axis = data_ps[norm_axis].get_length();
        if (d_axis <= 1) {
            continue;
        }

        const auto idx_c = ov::as_type_ptr<ov::op::v0::Constant>(gather->get_input_node_shared_ptr(1));
        if (!idx_c) {
            continue;
        }
        const auto& idx_shape = idx_c->get_shape();
        if (idx_shape.size() > 1 || (idx_shape.size() == 1 && idx_shape[0] != 1)) {
            continue;
        }
        const bool squeeze_axis = idx_shape.empty();
        if (squeeze_axis && norm_axis + 1 >= rank) {
            continue;
        }

        bool tail_static = true;
        int64_t d_tail = 1;
        for (int64_t k = norm_axis + 1; k < rank; ++k) {
            if (!data_ps[k].is_static() || data_ps[k].get_length() <= 0) {
                tail_static = false;
                break;
            }
            d_tail *= data_ps[k].get_length();
        }
        if (!tail_static || d_tail <= 0) {
            continue;
        }

        const auto idx_vals = idx_c->cast_vector<int64_t>();
        if (idx_vals.size() != 1) {
            continue;
        }
        int64_t idx_val = idx_vals[0];
        if (idx_val < 0) {
            idx_val += d_axis;
        }
        if (idx_val < 0 || idx_val >= d_axis) {
            continue;
        }

        GroupKey key{data_out.get_node(), data_out.get_index(), norm_axis, squeeze_axis};
        if (groups.find(key) == groups.end()) {
            group_order.push_back(key);
        }
        groups[key].push_back({gather, idx_val});
    }

    size_t replaced = 0;
    for (const auto& key : group_order) {
        const auto& entries = groups.at(key);
        if (entries.empty()) {
            continue;
        }
        const auto [data_node_ptr, data_port, norm_axis, squeeze_axis] = key;
        const ov::Output<ov::Node> data_out = data_node_ptr->output(data_port);
        const auto& data_ps = data_out.get_partial_shape();
        const int64_t rank = data_ps.rank().get_length();
        const int64_t d_axis = data_ps[norm_axis].get_length();

        int64_t d_tail = 1;
        std::vector<int64_t> tail_dims;
        for (int64_t k = norm_axis + 1; k < rank; ++k) {
            const int64_t len = data_ps[k].get_length();
            d_tail *= len;
            tail_dims.push_back(len);
        }

        ov::Output<ov::Node> split_input = data_out;
        int64_t piece_unit = 1;
        std::shared_ptr<ov::Node> shared_flat_reshape;
        if (squeeze_axis) {
            // Merge [norm_axis .. rank-1] -> D_axis * D_tail so cropping along norm_axis (= last axis of flat)
            // directly yields contiguous slices with exact row stride D_axis * D_tail for any dynamic outer dims!
            std::vector<int64_t> flat_pattern(static_cast<size_t>(norm_axis), 0);
            flat_pattern.push_back(d_axis * d_tail);
            auto flat_c = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{flat_pattern.size()}, flat_pattern);
            shared_flat_reshape = std::make_shared<ov::op::v1::Reshape>(data_out, flat_c, true);
            ov::copy_runtime_info(entries.front().node, shared_flat_reshape);
            split_input = shared_flat_reshape->output(0);
            piece_unit = d_tail;
        }

        const bool use_shared_split = (entries.size() >= 2 && d_axis <= 128);
        std::shared_ptr<ov::op::v1::Split> shared_split;
        if (use_shared_split) {
            auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {norm_axis});
            shared_split = std::make_shared<ov::op::v1::Split>(split_input, axis_const, static_cast<size_t>(d_axis));
            ov::NodeVector rt_from;
            rt_from.reserve(entries.size());
            for (const auto& e : entries) {
                rt_from.push_back(e.node);
            }
            ov::copy_runtime_info(rt_from, shared_split);
        }

        for (const auto& entry : entries) {
            const auto& gather = entry.node;
            const int64_t idx = entry.idx;
            ov::Output<ov::Node> sliced_out;

            if (use_shared_split) {
                sliced_out = shared_split->output(static_cast<size_t>(idx));
            } else {
                auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {norm_axis});
                std::vector<int64_t> split_lens;
                size_t out_port = 0;
                if (idx == 0) {
                    split_lens = {piece_unit, (d_axis - 1) * piece_unit};
                    out_port = 0;
                } else if (idx == d_axis - 1) {
                    split_lens = {(d_axis - 1) * piece_unit, piece_unit};
                    out_port = 1;
                } else {
                    split_lens = {idx * piece_unit, piece_unit, (d_axis - 1 - idx) * piece_unit};
                    out_port = 1;
                }
                auto lens_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{split_lens.size()}, split_lens);
                auto vsplit = std::make_shared<ov::op::v1::VariadicSplit>(split_input, axis_const, lens_const);
                ov::copy_runtime_info(gather, vsplit);
                sliced_out = vsplit->output(out_port);
            }

            if (squeeze_axis && tail_dims.size() > 1) {
                std::vector<int64_t> unflat_pattern(static_cast<size_t>(norm_axis), 0);
                unflat_pattern.insert(unflat_pattern.end(), tail_dims.begin(), tail_dims.end());
                auto unflat_c = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{unflat_pattern.size()}, unflat_pattern);
                auto unflat = std::make_shared<ov::op::v1::Reshape>(sliced_out, unflat_c, true);
                ov::copy_runtime_info(gather, unflat);
                sliced_out = unflat->output(0);
            }

            if (sliced_out.get_partial_shape() != gather->get_output_partial_shape(0) ||
                sliced_out.get_element_type() != gather->get_output_element_type(0)) {
                continue;
            }

            if (sliced_out.get_node()->get_output_size() == 1) {
                const auto& consumers = gather->output(0).get_target_inputs();
                const bool feeds_result = std::any_of(consumers.begin(), consumers.end(), [](const ov::Input<ov::Node>& in) {
                    return ov::is_type<ov::op::v0::Result>(in.get_node());
                });
                if (feeds_result) {
                    sliced_out.get_node()->set_friendly_name(gather->get_friendly_name());
                }
            }
            const auto old_names = gather->output(0).get_names();
            gather->output(0).replace(sliced_out);
            if (!old_names.empty()) {
                sliced_out.add_names(old_names);
            }
            ov::copy_runtime_info({sliced_out.get_node_shared_ptr(), gather}, sliced_out.get_node_shared_ptr());
            ++replaced;
        }
    }

    GPU_DEBUG_TRACE << "[scalar_gather] folded " << replaced << " scalar-constant Gather ops" << std::endl;
    return replaced > 0;
}

}  // namespace ov::intel_gpu
