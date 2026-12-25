// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "propagate_slice.hpp"

#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "../llm_compiled_model_utils.hpp"
#include "../logging.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::npuw {

std::optional<std::size_t> find_propagated_original_query_length(const std::shared_ptr<ov::Node>& matmul2_node) {
    if (!matmul2_node) {
        return std::nullopt;
    }
    const auto& rt_info = matmul2_node->get_rt_info();
    if (!rt_info.count(NPUW_ORIGINAL_QUERY_LENGTH_RT_KEY)) {
        return std::nullopt;
    }
    try {
        return rt_info.at(NPUW_ORIGINAL_QUERY_LENGTH_RT_KEY).as<std::size_t>();
    } catch (...) {
        LOG_WARN("Failed to read " << NPUW_ORIGINAL_QUERY_LENGTH_RT_KEY << " from rt_info");
        return std::nullopt;
    }
}

std::size_t resolve_original_query_length(std::size_t fallback_length, const std::shared_ptr<ov::Node>& matmul2_node) {
    const auto propagated_query_length = find_propagated_original_query_length(matmul2_node);
    if (propagated_query_length) {
        LOG_INFO("PropagateSliceUp detected: original query length="
                 << *propagated_query_length << " (shape-derived fallback was " << fallback_length << ")");
        return *propagated_query_length;
    }
    LOG_DEBUG("No PropagateSliceUp rt_info found, using shape-derived query length: " << fallback_length);
    return fallback_length;
}

}  // namespace ov::npuw

namespace {

using namespace ov::pass::pattern;

// Wraps a matcher callback to trace (rule name, matched Slice root) whenever it fires, via the
// standard NPUW logging channel (LOG_DEBUG, enabled with OPENVINO_NPUW_LOG_LEVEL=DEBUG), so the
// exact sequence of rewrites within a single GraphRewrite fixpoint can be reconstructed.
static std::function<bool(Matcher&)> with_debug_trace(const char* rule_name, std::function<bool(Matcher&)> cb) {
    return [rule_name, cb](Matcher& m) {
        bool matched = cb(m);
        if (matched) {
            auto root = m.get_match_root();
            LOG_DEBUG("PropagateSliceUp[" << rule_name << "] matched Slice root '" << root->get_friendly_name() << "' ("
                                          << root->get_type_name() << ")");
        }
        return matched;
    };
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Returns true when the Slice actually reduces the tensor on its sliced axis
// (i.e. output size < input size) and all shapes are static.
static bool is_reducing_slice(const std::shared_ptr<ov::op::v8::Slice>& slice) {
    const auto& in_shape = slice->get_input_partial_shape(0);
    const auto& out_shape = slice->get_output_partial_shape(0);
    if (in_shape.is_dynamic() || out_shape.is_dynamic()) {
        return false;
    }
    // At least one dimension must be strictly smaller.
    for (size_t i = 0; i < in_shape.size(); ++i) {
        if (out_shape[i].get_length() < in_shape[i].get_length()) {
            return true;
        }
    }
    return false;
}

// Extract the full axis -> (start, stop, step) mapping of a (possibly multi-axis) Slice.
// Returns false if the Slice's start/stop/step/axes inputs aren't foldable constants, or if
// their sizes are inconsistent.
static bool get_slice_all_axis_params(const std::shared_ptr<ov::op::v8::Slice>& slice,
                                      std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>>& out_params) {
    auto axes_const = std::dynamic_pointer_cast<ov::op::v0::Constant>(slice->input_value(4).get_node_shared_ptr());
    auto start_const = std::dynamic_pointer_cast<ov::op::v0::Constant>(slice->input_value(1).get_node_shared_ptr());
    auto stop_const = std::dynamic_pointer_cast<ov::op::v0::Constant>(slice->input_value(2).get_node_shared_ptr());
    auto step_const = std::dynamic_pointer_cast<ov::op::v0::Constant>(slice->input_value(3).get_node_shared_ptr());
    if (!axes_const || !start_const || !stop_const || !step_const) {
        return false;
    }

    auto axes = axes_const->cast_vector<int64_t>();
    auto starts = start_const->cast_vector<int64_t>();
    auto stops = stop_const->cast_vector<int64_t>();
    auto steps = step_const->cast_vector<int64_t>();
    if (axes.size() != starts.size() || axes.size() != stops.size() || axes.size() != steps.size()) {
        return false;
    }

    out_params.clear();
    const size_t rank = slice->get_input_shape(0).size();
    for (size_t i = 0; i < axes.size(); ++i) {
        out_params[static_cast<int64_t>(ov::util::normalize_axis(axes[i], static_cast<int64_t>(rank)))] = {starts[i],
                                                                                                           stops[i],
                                                                                                           steps[i]};
    }
    return true;
}

// Returns true when (start, stop, step) is an identity range on an axis of size `dim`, i.e. it
// keeps every element in its original order (step=1, effective start=0, effective stop>=dim). A
// non-identity range on a same-size axis (e.g. a negative-step reversal, or a reordering) has a
// real effect that single-axis rebuilding (get_slice_axis_params + create_slice_with_params)
// would silently drop. `start` only resolves to 0 when it's literally 0 or negative enough to
// wrap around to (or past) index 0 (start <= -dim); a small negative start like -1 wraps to
// dim-1, which is NOT the beginning of the axis.
static bool is_identity_range(int64_t start, int64_t stop, int64_t step, int64_t dim) {
    bool start_is_zero = (start == 0) || (start <= -dim);
    return step == 1 && start_is_zero && stop >= dim;
}

// Returns the single axis that is sliced (where output dim < input dim), or -1 if the Slice is
// not safely treatable as single-axis: zero or more than one axis reduced, dynamic shapes, or any
// *other* axis named in the Slice's own axes/start/stop/step constants has a non-identity range
// (e.g. a same-size reversal) that would be silently dropped when a rule rebuilds only this axis.
static int64_t get_single_sliced_axis(const std::shared_ptr<ov::op::v8::Slice>& slice) {
    const auto& in_shape = slice->get_input_partial_shape(0);
    const auto& out_shape = slice->get_output_partial_shape(0);
    if (in_shape.is_dynamic() || out_shape.is_dynamic()) {
        return -1;
    }

    int64_t axis = -1;
    for (size_t i = 0; i < in_shape.size(); ++i) {
        if (out_shape[i].get_length() < in_shape[i].get_length()) {
            if (axis != -1) {
                return -1;  // more than one axis sliced
            }
            axis = static_cast<int64_t>(i);
        }
    }
    if (axis == -1) {
        return -1;
    }

    std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> all_params;
    if (!get_slice_all_axis_params(slice, all_params)) {
        return -1;  // can't verify the other axes are identity -> reject conservatively
    }
    const auto& in_shape_static = slice->get_input_shape(0);
    for (const auto& [other_axis, params] : all_params) {
        if (other_axis == axis) {
            continue;
        }
        auto [start, stop, step] = params;
        if (!is_identity_range(start, stop, step, static_cast<int64_t>(in_shape_static[other_axis]))) {
            return -1;  // non-identity op on a non-reducing axis - unsafe to treat as single-axis
        }
    }
    return axis;
}

// Returns the consumers of a node's output, excluding ones that are themselves already
// disconnected from the rest of the model (no consumers of their own). Such stale edges are
// left behind by rules that redirect a Slice's consumers via replace_node() without touching
// the Slice's own inputs; treating them as live would make a rule refire on them forever.
static std::vector<ov::Input<ov::Node>> get_live_consumers(const std::shared_ptr<ov::Node>& node,
                                                           size_t output_index = 0) {
    std::vector<ov::Input<ov::Node>> live;
    for (const auto& input : node->get_output_target_inputs(output_index)) {
        auto consumer = input.get_node();
        // A node is "dead" only if none of its outputs have any consumers left.
        bool has_any_consumer = false;
        for (size_t o = 0; o < consumer->get_output_size(); ++o) {
            if (!consumer->get_output_target_inputs(o).empty()) {
                has_any_consumer = true;
                break;
            }
        }
        if (has_any_consumer || ov::op::util::is_output(consumer)) {
            live.push_back(input);
        }
    }
    return live;
}

// Returns true when the parent op has exactly one live consumer (the Slice).
static bool single_consumer(const std::shared_ptr<ov::Node>& parent) {
    for (size_t p = 0; p < parent->get_output_size(); ++p) {
        if (get_live_consumers(parent, p).size() != 1) {
            return false;
        }
    }
    return true;
}

// Returns the sliced axis when propagation through `parent` is safe (the Slice actually
// reduces the tensor, operates on a single axis, and `parent` has no other consumers -
// otherwise moving the Slice upstream would change other users' inputs), or -1 otherwise.
static int64_t get_propagation_axis(const std::shared_ptr<ov::op::v8::Slice>& slice,
                                    const std::shared_ptr<ov::Node>& parent) {
    if (!single_consumer(parent)) {
        return -1;
    }
    return get_single_sliced_axis(slice);
}

// Extract the start/stop/step params that a (possibly multi-axis) Slice applies to a specific
// axis of its own input/output (axis positions and rank are unaffected by Slice itself).
// Returns false if the Slice's params aren't foldable constants or don't cover that axis.
// Delegates to get_slice_all_axis_params() to avoid duplicating constant-extraction logic.
static bool get_slice_axis_params(const std::shared_ptr<ov::op::v8::Slice>& slice_node,
                                  int64_t axis,
                                  int64_t& start,
                                  int64_t& stop,
                                  int64_t& step) {
    std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> all_params;
    if (!get_slice_all_axis_params(slice_node, all_params)) {
        return false;
    }
    auto it = all_params.find(axis);
    if (it == all_params.end()) {
        return false;
    }
    std::tie(start, stop, step) = it->second;
    return true;
}

// Clone a Slice onto a new data input, keeping start/stop/step/axes constants.
static std::shared_ptr<ov::op::v8::Slice> clone_slice(const std::shared_ptr<ov::op::v8::Slice>& orig,
                                                      const ov::Output<ov::Node>& new_data) {
    auto new_slice = std::make_shared<ov::op::v8::Slice>(new_data,
                                                         orig->input_value(1),
                                                         orig->input_value(2),
                                                         orig->input_value(3),
                                                         orig->input_value(4));
    new_slice->validate_and_infer_types();
    return new_slice;
}

// Create a new Slice with explicit parameters (for cases where we don't have an original Slice to extract from).
static std::shared_ptr<ov::op::v8::Slice> create_slice_with_params(const ov::Output<ov::Node>& data,
                                                                   int64_t axis,
                                                                   int64_t start,
                                                                   int64_t stop,
                                                                   int64_t step) {
    auto start_const = ov::op::v0::Constant::create(ov::element::i64, {1}, {start});
    auto stop_const = ov::op::v0::Constant::create(ov::element::i64, {1}, {stop});
    auto step_const = ov::op::v0::Constant::create(ov::element::i64, {1}, {step});
    auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {1}, {axis});

    auto new_slice = std::make_shared<ov::op::v8::Slice>(data, start_const, stop_const, step_const, axes_const);
    new_slice->validate_and_infer_types();
    return new_slice;
}

static bool is_logits_selection_indices(const ov::Output<ov::Node>& output) {
    const auto parameter = ov::as_type_ptr<ov::op::v0::Parameter>(output.get_node_shared_ptr());
    return parameter && parameter->output(0).get_names().count(ov::npuw::util::kLogitsSelectionIndicesParamName) > 0;
}

static std::optional<int64_t> get_logits_selection_axis(const std::shared_ptr<ov::op::v8::Gather>& gather) {
    if (!is_logits_selection_indices(gather->input_value(1))) {
        return std::nullopt;
    }
    const auto& data_shape = gather->get_input_partial_shape(0);
    if (data_shape.is_dynamic()) {
        return std::nullopt;
    }
    return static_cast<int64_t>(
        ov::util::normalize_axis(gather->get_axis(), static_cast<int64_t>(data_shape.to_shape().size())));
}

static std::shared_ptr<ov::op::v8::Gather> clone_logits_selection_gather(
    const std::shared_ptr<ov::op::v8::Gather>& gather,
    const ov::Output<ov::Node>& data,
    int64_t axis) {
    const auto axis_constant = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    auto cloned = std::make_shared<ov::op::v8::Gather>(data, gather->input_value(1), axis_constant);
    cloned->validate_and_infer_types();
    return cloned;
}

static bool selector_input_needs_gather(const std::shared_ptr<ov::op::v8::Gather>& gather,
                                        const ov::Output<ov::Node>& parent_output,
                                        const ov::PartialShape& input_shape,
                                        int64_t output_axis) {
    const auto& output_shape = parent_output.get_partial_shape();
    if (input_shape.is_dynamic() || output_shape.is_dynamic()) {
        return false;
    }
    const auto input_rank = static_cast<int64_t>(input_shape.to_shape().size());
    const auto output_rank = static_cast<int64_t>(output_shape.to_shape().size());
    const int64_t input_axis = output_axis - (output_rank - input_rank);
    if (input_axis < 0 || input_axis >= input_rank || input_shape[static_cast<size_t>(input_axis)].get_length() == 1) {
        return false;
    }
    return gather->get_input_partial_shape(0)[static_cast<size_t>(output_axis)].get_length() ==
           input_shape[static_cast<size_t>(input_axis)].get_length();
}

// ---------------------------------------------------------------------------
// Runtime selector Gather propagation. The selector branch is cloned rather
// than moving the original producer, preserving full-sequence fan-out users.
// ---------------------------------------------------------------------------
class PropagateLogitsGatherThroughUnary : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateLogitsGatherThroughUnary");

    PropagateLogitsGatherThroughUnary() {
        auto data = any_input();
        auto unary = wrap_type<ov::op::v0::Gelu,
                               ov::op::v7::Gelu,
                               ov::op::v0::Relu,
                               ov::op::v0::Sqrt,
                               ov::op::v0::Tanh,
                               ov::op::v0::Sigmoid,
                               ov::op::v0::Erf,
                               ov::op::v4::Swish,
                               ov::op::v0::Exp,
                               ov::op::v0::Log,
                               ov::op::v0::Abs,
                               ov::op::v0::Negative,
                               ov::op::v1::LogicalNot,
                               ov::op::v0::HardSigmoid,
                               ov::op::v0::Selu,
                               ov::op::v0::Convert>({data});
        auto gather = wrap_type<ov::op::v8::Gather>({unary, any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(gather, "PropagateLogitsGatherThroughUnary"), [=](Matcher& m) {
            auto& map = m.get_pattern_value_map();
            const auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(map[gather].get_node_shared_ptr());
            const auto unary_node = map[unary].get_node_shared_ptr();
            const auto axis = get_logits_selection_axis(gather_node);
            if (!axis) {
                return false;
            }

            auto selected_input = clone_logits_selection_gather(gather_node, unary_node->input_value(0), *axis);
            auto selected_unary = unary_node->clone_with_new_inputs({selected_input});
            selected_unary->set_friendly_name(unary_node->get_friendly_name() + "_selected");
            selected_unary->validate_and_infer_types();
            ov::replace_node(gather_node, selected_unary);
            return true;
        });
    }
};

class PropagateLogitsGatherThroughBinary : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateLogitsGatherThroughBinary");

    PropagateLogitsGatherThroughBinary() {
        auto input_a = any_input();
        auto input_b = any_input();
        auto binary = wrap_type<ov::op::v1::Add,
                                ov::op::v1::Subtract,
                                ov::op::v1::Multiply,
                                ov::op::v1::Divide,
                                ov::op::v1::Maximum,
                                ov::op::v1::Minimum,
                                ov::op::v1::Power,
                                ov::op::v1::Equal,
                                ov::op::v1::Less,
                                ov::op::v1::Greater,
                                ov::op::v1::LessEqual,
                                ov::op::v1::GreaterEqual>({input_a, input_b});
        auto gather = wrap_type<ov::op::v8::Gather>({binary, any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(gather, "PropagateLogitsGatherThroughBinary"), [=](Matcher& m) {
            auto& map = m.get_pattern_value_map();
            const auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(map[gather].get_node_shared_ptr());
            const auto binary_node = map[binary].get_node_shared_ptr();
            const auto axis = get_logits_selection_axis(gather_node);
            if (!axis) {
                return false;
            }

            const bool select_a = selector_input_needs_gather(gather_node,
                                                              binary_node->output(0),
                                                              binary_node->get_input_partial_shape(0),
                                                              *axis);
            const bool select_b = selector_input_needs_gather(gather_node,
                                                              binary_node->output(0),
                                                              binary_node->get_input_partial_shape(1),
                                                              *axis);
            if (!select_a && !select_b) {
                return false;
            }

            auto selected_a = select_a ? clone_logits_selection_gather(gather_node, binary_node->input_value(0), *axis)
                                       : binary_node->input_value(0);
            auto selected_b = select_b ? clone_logits_selection_gather(gather_node, binary_node->input_value(1), *axis)
                                       : binary_node->input_value(1);
            auto selected_binary = binary_node->clone_with_new_inputs({selected_a, selected_b});
            selected_binary->set_friendly_name(binary_node->get_friendly_name() + "_selected");
            selected_binary->validate_and_infer_types();
            ov::replace_node(gather_node, selected_binary);
            return true;
        });
    }
};

class PropagateLogitsGatherThroughMatMul : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateLogitsGatherThroughMatMul");

    PropagateLogitsGatherThroughMatMul() {
        auto data = any_input();
        auto weight = any_input();
        auto matmul = wrap_type<ov::op::v0::MatMul>({data, weight});
        auto gather = wrap_type<ov::op::v8::Gather>({matmul, any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(gather, "PropagateLogitsGatherThroughMatMul"), [=](Matcher& m) {
            auto& map = m.get_pattern_value_map();
            const auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(map[gather].get_node_shared_ptr());
            const auto matmul_node = ov::as_type_ptr<ov::op::v0::MatMul>(map[matmul].get_node_shared_ptr());
            const auto axis = get_logits_selection_axis(gather_node);
            if (!axis) {
                return false;
            }

            const auto& input_shape = matmul_node->get_input_partial_shape(0);
            const auto& output_shape = matmul_node->get_output_partial_shape(0);
            if (input_shape.is_dynamic() || output_shape.is_dynamic() || input_shape.rank().get_length() < 2 ||
                input_shape.rank().get_length() != output_shape.rank().get_length() || matmul_node->get_transpose_a()) {
                return false;
            }
            const int64_t rank = input_shape.rank().get_length();
            if (*axis != rank - 2) {
                return false;
            }

            auto selected_data = clone_logits_selection_gather(gather_node, matmul_node->input_value(0), *axis);
            auto selected_matmul = matmul_node->clone_with_new_inputs({selected_data, matmul_node->input_value(1)});
            selected_matmul->set_friendly_name(matmul_node->get_friendly_name() + "_selected");
            selected_matmul->validate_and_infer_types();
            ov::replace_node(gather_node, selected_matmul);
            return true;
        });
    }
};

class PropagateLogitsGatherThroughReduce : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateLogitsGatherThroughReduce");

    PropagateLogitsGatherThroughReduce() {
        auto data = any_input();
        auto axes = any_input();
        auto reduce =
            wrap_type<ov::op::util::ArithmeticReductionKeepDims, ov::op::util::LogicalReductionKeepDims>({data, axes});
        auto gather = wrap_type<ov::op::v8::Gather>({reduce, any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(gather, "PropagateLogitsGatherThroughReduce"), [=](Matcher& m) {
            auto& map = m.get_pattern_value_map();
            const auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(map[gather].get_node_shared_ptr());
            const auto reduce_node = map[reduce].get_node_shared_ptr();
            const auto output_axis = get_logits_selection_axis(gather_node);
            if (!output_axis) {
                return false;
            }

            const auto axes_constant =
                ov::as_type_ptr<ov::op::v0::Constant>(reduce_node->input_value(1).get_node_shared_ptr());
            const auto& input_shape = reduce_node->get_input_partial_shape(0);
            const auto& output_shape = reduce_node->get_output_partial_shape(0);
            if (!axes_constant || input_shape.is_dynamic() || output_shape.is_dynamic()) {
                return false;
            }

            std::vector<int64_t> reduction_axes;
            for (const auto axis : axes_constant->cast_vector<int64_t>()) {
                reduction_axes.push_back(
                    static_cast<int64_t>(ov::util::normalize_axis(axis, input_shape.rank().get_length())));
            }
            std::sort(reduction_axes.begin(), reduction_axes.end());

            int64_t input_axis = *output_axis;
            if (input_shape.rank().get_length() != output_shape.rank().get_length()) {
                int64_t removed_before = 0;
                for (const auto reduction_axis : reduction_axes) {
                    if (reduction_axis <= input_axis + removed_before) {
                        ++removed_before;
                    }
                }
                input_axis += removed_before;
            }
            if (std::find(reduction_axes.begin(), reduction_axes.end(), input_axis) != reduction_axes.end()) {
                return false;
            }

            auto selected_input = clone_logits_selection_gather(gather_node, reduce_node->input_value(0), input_axis);
            auto selected_reduce = reduce_node->clone_with_new_inputs({selected_input, reduce_node->input_value(1)});
            selected_reduce->set_friendly_name(reduce_node->get_friendly_name() + "_selected");
            selected_reduce->validate_and_infer_types();
            ov::replace_node(gather_node, selected_reduce);
            return true;
        });
    }
};

class PropagateLogitsGatherThroughTranspose : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateLogitsGatherThroughTranspose");

    PropagateLogitsGatherThroughTranspose() {
        auto transpose = wrap_type<ov::op::v1::Transpose>();
        auto gather = wrap_type<ov::op::v8::Gather>({transpose, any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(gather, "PropagateLogitsGatherThroughTranspose"), [=](Matcher& m) {
            auto& map = m.get_pattern_value_map();
            const auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(map[gather].get_node_shared_ptr());
            const auto transpose_node = ov::as_type_ptr<ov::op::v1::Transpose>(map[transpose].get_node_shared_ptr());
            const auto output_axis = get_logits_selection_axis(gather_node);
            const auto permutation =
                ov::as_type_ptr<ov::op::v0::Constant>(transpose_node->input_value(1).get_node_shared_ptr());
            if (!output_axis || !permutation) {
                return false;
            }

            const auto order = permutation->cast_vector<int64_t>();
            if (*output_axis < 0 || static_cast<size_t>(*output_axis) >= order.size()) {
                return false;
            }
            auto selected_input =
                clone_logits_selection_gather(gather_node, transpose_node->input_value(0), order[*output_axis]);
            auto selected_transpose =
                transpose_node->clone_with_new_inputs({selected_input, transpose_node->input_value(1)});
            selected_transpose->set_friendly_name(transpose_node->get_friendly_name() + "_selected");
            selected_transpose->validate_and_infer_types();
            ov::replace_node(gather_node, selected_transpose);
            return true;
        });
    }
};

class PropagateLogitsGatherThroughConcat : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateLogitsGatherThroughConcat");

    PropagateLogitsGatherThroughConcat() {
        auto concat = wrap_type<ov::op::v0::Concat>();
        auto gather = wrap_type<ov::op::v8::Gather>({concat, any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(gather, "PropagateLogitsGatherThroughConcat"), [=](Matcher& m) {
            auto& map = m.get_pattern_value_map();
            const auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(map[gather].get_node_shared_ptr());
            const auto concat_node = ov::as_type_ptr<ov::op::v0::Concat>(map[concat].get_node_shared_ptr());
            const auto axis = get_logits_selection_axis(gather_node);
            if (!axis) {
                return false;
            }
            const int64_t concat_axis = static_cast<int64_t>(
                ov::util::normalize_axis(concat_node->get_axis(),
                                         concat_node->get_input_partial_shape(0).rank().get_length()));
            if (*axis == concat_axis) {
                return false;
            }

            ov::OutputVector selected_inputs;
            selected_inputs.reserve(concat_node->get_input_size());
            for (size_t index = 0; index < concat_node->get_input_size(); ++index) {
                selected_inputs.push_back(
                    clone_logits_selection_gather(gather_node, concat_node->input_value(index), *axis));
            }
            auto selected_concat = std::make_shared<ov::op::v0::Concat>(selected_inputs, concat_node->get_axis());
            selected_concat->set_friendly_name(concat_node->get_friendly_name() + "_selected");
            selected_concat->validate_and_infer_types();
            ov::replace_node(gather_node, selected_concat);
            return true;
        });
    }
};

class PropagateLogitsGatherThroughSDPA : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateLogitsGatherThroughSDPA");

    PropagateLogitsGatherThroughSDPA() {
        auto sdpa = wrap_type<ov::op::v13::ScaledDotProductAttention>();
        auto gather = wrap_type<ov::op::v8::Gather>({sdpa, any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(gather, "PropagateLogitsGatherThroughSDPA"), [=](Matcher& m) {
            auto& map = m.get_pattern_value_map();
            const auto gather_node = ov::as_type_ptr<ov::op::v8::Gather>(map[gather].get_node_shared_ptr());
            const auto sdpa_node =
                ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(map[sdpa].get_node_shared_ptr());
            const auto output_axis = get_logits_selection_axis(gather_node);
            if (!output_axis) {
                return false;
            }
            if (sdpa_node->get_causal()) {
                LOG_WARN("PropagateLogitsGatherUp: cannot propagate through causal SDPA "
                         << sdpa_node->get_friendly_name() << ": its built-in mask depends on the query length");
                return false;
            }

            const auto& q_shape = sdpa_node->get_input_partial_shape(0);
            const auto& output_shape = sdpa_node->get_output_partial_shape(0);
            if (q_shape.is_dynamic() || output_shape.is_dynamic() || q_shape.rank().get_length() < 2 ||
                *output_axis != output_shape.rank().get_length() - 2) {
                return false;
            }
            const int64_t q_axis = q_shape.rank().get_length() - 2;
            if (q_shape[q_axis].get_length() != output_shape[*output_axis].get_length()) {
                return false;
            }

            auto selected_q = clone_logits_selection_gather(gather_node, sdpa_node->input_value(0), q_axis);
            ov::OutputVector selected_inputs;
            selected_inputs.reserve(sdpa_node->get_input_size());
            for (size_t index = 0; index < sdpa_node->get_input_size(); ++index) {
                if (index == 0u) {
                    selected_inputs.push_back(selected_q);
                    continue;
                }
                if (index != 3u) {
                    selected_inputs.push_back(sdpa_node->input_value(index));
                    continue;
                }

                const auto& mask_shape = sdpa_node->get_input_partial_shape(index);
                if (mask_shape.is_dynamic() || mask_shape.rank().get_length() < 2) {
                    return false;
                }
                const int64_t mask_axis = mask_shape.rank().get_length() - 2;
                const auto mask_query_length = mask_shape[mask_axis].get_length();
                if (mask_query_length == 1) {
                    selected_inputs.push_back(sdpa_node->input_value(index));
                } else if (mask_query_length == q_shape[q_axis].get_length()) {
                    selected_inputs.push_back(
                        clone_logits_selection_gather(gather_node, sdpa_node->input_value(index), mask_axis));
                } else {
                    return false;
                }
            }

            auto selected_sdpa = sdpa_node->clone_with_new_inputs(selected_inputs);
            selected_sdpa->set_friendly_name(sdpa_node->get_friendly_name() + "_selected");
            selected_sdpa->get_rt_info()[ov::npuw::NPUW_ORIGINAL_QUERY_LENGTH_RT_KEY] =
                static_cast<size_t>(q_shape[q_axis].get_length());
            selected_sdpa->validate_and_infer_types();
            ov::replace_node(gather_node, selected_sdpa);
            return true;
        });
    }
};

// Create a new Slice with explicit multi-axis parameters (vector overload of create_slice_with_params(),
// for merge/extraction rules that build a Slice spanning several axes at once).
static std::shared_ptr<ov::op::v8::Slice> create_slice_with_params(const ov::Output<ov::Node>& data,
                                                                   const std::vector<int64_t>& axes,
                                                                   const std::vector<int64_t>& start,
                                                                   const std::vector<int64_t>& stop,
                                                                   const std::vector<int64_t>& step) {
    auto start_const = ov::op::v0::Constant::create(ov::element::i64, {start.size()}, start);
    auto stop_const = ov::op::v0::Constant::create(ov::element::i64, {stop.size()}, stop);
    auto step_const = ov::op::v0::Constant::create(ov::element::i64, {step.size()}, step);
    auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);

    auto new_slice = std::make_shared<ov::op::v8::Slice>(data, start_const, stop_const, step_const, axes_const);
    new_slice->validate_and_infer_types();
    return new_slice;
}

// Given the per-consumer axis->(start,stop,step) maps of several Slice nodes that all consume
// the same producer, find the axes that are sliced identically (same start/stop/step) across
// every consumer. Shared by ExtractCommonSliceBeforeFanout.
static std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> find_common_slice_axes(
    const std::vector<std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>>>& per_slice_axis_params) {
    std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> common;
    if (per_slice_axis_params.empty()) {
        return common;
    }

    for (const auto& [axis, params] : per_slice_axis_params[0]) {
        bool is_common = true;
        for (size_t i = 1; i < per_slice_axis_params.size(); ++i) {
            auto it = per_slice_axis_params[i].find(axis);
            if (it == per_slice_axis_params[i].end() || it->second != params) {
                is_common = false;
                break;
            }
        }
        if (is_common) {
            common[axis] = params;
        }
    }
    return common;
}

// ---------------------------------------------------------------------------
// R1 – Slice(Eltwise1(X)) -> Eltwise1(Slice(X))
//      Single-input elementwise ops.
// ---------------------------------------------------------------------------
class PropagateSliceThroughUnary : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughUnary");

    PropagateSliceThroughUnary() {
        // Match any unary elementwise followed by a Slice.
        auto data = any_input();
        auto unary = wrap_type<ov::op::v0::Gelu,
                               ov::op::v7::Gelu,
                               ov::op::v0::Relu,
                               ov::op::v0::Sqrt,
                               ov::op::v0::Tanh,
                               ov::op::v0::Sigmoid,
                               ov::op::v0::Erf,
                               ov::op::v4::Swish,
                               ov::op::v0::Exp,
                               ov::op::v0::Log,
                               ov::op::v0::Abs,
                               ov::op::v0::Negative,
                               ov::op::v1::LogicalNot,
                               ov::op::v0::HardSigmoid,
                               ov::op::v0::Selu,
                               ov::op::v0::Convert>({data});
        auto slice = wrap_type<ov::op::v8::Slice>({unary, any_input(), any_input(), any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(slice, "PropagateSliceThroughUnary"),
                         with_debug_trace("PropagateSliceThroughUnary", [=](Matcher& m) {
                             auto& map = m.get_pattern_value_map();
                             auto slice_node =
                                 std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                             auto unary_node = map[unary].get_node_shared_ptr();

                             if (get_propagation_axis(slice_node, unary_node) == -1) {
                                 return false;
                             }

                             // Slice(Unary(X)) -> Unary(Slice(X))
                             auto new_slice = clone_slice(slice_node, unary_node->input_value(0));
                             auto new_unary = unary_node->clone_with_new_inputs({new_slice});
                             new_unary->set_friendly_name(unary_node->get_friendly_name());
                             new_unary->validate_and_infer_types();

                             ov::replace_node(slice_node, new_unary);
                             return true;
                         }));
    }
};

// ---------------------------------------------------------------------------
// R2 – Slice(Eltwise2(A, B)) -> Eltwise2(Slice(A), Slice(B))
//       or Eltwise2(Slice(A), B) when B broadcasts on the sliced axis.
// ---------------------------------------------------------------------------
class PropagateSliceThroughBinary : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughBinary");

    PropagateSliceThroughBinary() {
        auto input_a = any_input();
        auto input_b = any_input();
        auto binary = wrap_type<ov::op::v1::Add,
                                ov::op::v1::Subtract,
                                ov::op::v1::Multiply,
                                ov::op::v1::Divide,
                                ov::op::v1::Maximum,
                                ov::op::v1::Minimum,
                                ov::op::v1::Power,
                                ov::op::v1::Equal,
                                ov::op::v1::Less,
                                ov::op::v1::Greater,
                                ov::op::v1::LessEqual,
                                ov::op::v1::GreaterEqual>({input_a, input_b});
        auto slice = wrap_type<ov::op::v8::Slice>({binary, any_input(), any_input(), any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(slice, "PropagateSliceThroughBinary"),
                         with_debug_trace("PropagateSliceThroughBinary", [=](Matcher& m) {
                             auto& map = m.get_pattern_value_map();
                             auto slice_node =
                                 std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                             auto binary_node = map[binary].get_node_shared_ptr();

                             int64_t slice_axis = get_propagation_axis(slice_node, binary_node);
                             if (slice_axis == -1) {
                                 return false;
                             }

                             const auto& shape_a = binary_node->get_input_partial_shape(0);
                             const auto& shape_b = binary_node->get_input_partial_shape(1);
                             if (shape_a.is_dynamic() || shape_b.is_dynamic())
                                 return false;

                             // Determine which inputs need a Slice and which can stay as-is.
                             // An input can stay if the sliced axis has size 1 in that input
                             // (it will be broadcast to match the other input after slicing).
                             auto needs_slice = [&](const ov::PartialShape& shape) -> bool {
                                 auto s = shape.to_shape();
                                 // Rank-align: leading dims may be absent for lower-rank tensors
                                 int64_t rank_diff = static_cast<int64_t>(slice_node->get_output_shape(0).size()) -
                                                     static_cast<int64_t>(s.size());
                                 int64_t local_ax = slice_axis - rank_diff;
                                 if (local_ax < 0)
                                     return false;  // dimension does not exist -> broadcast (size-1 implied)
                                 if (s[static_cast<size_t>(local_ax)] != 1) {
                                     return true;  // real data on this axis, must slice
                                 }
                                 return false;  // sliced axis is broadcast dim, no slice needed
                             };

                             bool slice_a = needs_slice(shape_a);
                             bool slice_b = needs_slice(shape_b);

                             if (!slice_a && !slice_b) {
                                 // Neither operand is affected – shouldn't happen for a reducing slice
                                 return false;
                             }

                             // Check if both inputs come from the same output (same node AND same output port -
                             // e.g. Add(split->output(0), split->output(1)) must NOT be treated as same_input,
                             // otherwise a Slice of output 0 would be wrongly reused for output 1 as well).
                             bool same_input = (binary_node->input_value(0) == binary_node->input_value(1));

                             ov::Output<ov::Node> new_a, new_b;

                             if (same_input && slice_a && slice_b) {
                                 // Both inputs are the same node and both need slicing
                                 // Create only ONE slice and reuse it for both inputs to avoid duplicates
                                 auto shared_slice = clone_slice(slice_node, binary_node->input_value(0));
                                 new_a = shared_slice;
                                 new_b = shared_slice;
                             } else {
                                 // Different inputs or only one needs slicing
                                 new_a = slice_a ? clone_slice(slice_node, binary_node->input_value(0))
                                                 : binary_node->input_value(0);
                                 new_b = slice_b ? clone_slice(slice_node, binary_node->input_value(1))
                                                 : binary_node->input_value(1);
                             }

                             auto new_binary = binary_node->clone_with_new_inputs({new_a, new_b});
                             new_binary->set_friendly_name(binary_node->get_friendly_name());
                             new_binary->validate_and_infer_types();

                             ov::replace_node(slice_node, new_binary);
                             return true;
                         }));
    }
};

// ---------------------------------------------------------------------------
// R3 – Slice(SDPA(Q,K,V,mask,...)) -> SDPA(Slice(Q),K,V,Slice(mask),...)
//      when the sliced axis is the Q sequence dimension.
// ---------------------------------------------------------------------------
class PropagateSliceThroughSDPA : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughSDPA");

    PropagateSliceThroughSDPA() {
        // SDPA output shape: [B, num_heads, seq_q, head_size] or [B, seq_q, hidden]
        auto sdpa = wrap_type<ov::op::v13::ScaledDotProductAttention>();
        auto slice = wrap_type<ov::op::v8::Slice>({sdpa, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughSDPA"),
            with_debug_trace("PropagateSliceThroughSDPA", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                auto sdpa_node = map[sdpa].get_node_shared_ptr();

                // SDPA output: [B, num_heads, seq_q, head_size]  (4-D after DecomposeGQA)
                // Q input:     [B, num_heads, seq_q, head_size]
                // The sequence axis for Q is typically dim 2 (after head split).
                // Before DecomposeGQA, output may be [B, seq_q, hidden] – seq axis is 1.
                const auto& out_shape = slice_node->get_input_shape(0);  // SDPA output shape

                int64_t seq_axis = get_propagation_axis(slice_node, sdpa_node);
                if (seq_axis == -1) {
                    return false;
                }

                // Guard: seq_axis must be the canonical Q-sequence axis, i.e. the second-to-last
                // axis of the SDPA output ([B,H,Sq,D] -> axis=2, or [B,Sq,hidden] -> axis=1).
                // Unlike Reshape, SDPA has no "total element count" invariant to fall back on:
                // the check below only compares dimension *values*, not axis *semantics*. Without
                // this guard, a Slice that happens to reduce some other axis (e.g. head_size or
                // num_heads) whose size coincidentally matches Q's dimension at the same axis index
                // would be silently mistreated as a sequence-dimension slice.
                if (seq_axis != static_cast<int64_t>(out_shape.size()) - 2) {
                    return false;
                }

                // Check Q input shape
                const auto& q_shape = sdpa_node->get_input_partial_shape(0);
                if (q_shape.is_dynamic()) {
                    return false;
                }

                auto q_shape_static = q_shape.to_shape();

                // The SDPA output seq dim and Q seq dim must match
                if (q_shape[seq_axis].get_length() != static_cast<int64_t>(out_shape[static_cast<size_t>(seq_axis)])) {
                    return false;
                }

                // Slice Q
                auto new_q = clone_slice(slice_node, sdpa_node->input_value(0));

                // Validate that the mask is either a broadcast dim on the sequence axis or matches the
                // sliced sequence length, then report whether it actually needs slicing. Requires the
                // mask to have the SAME rank as the SDPA output: rank-aligning a lower-rank mask (e.g.
                // [B,Sq,Sk] vs a 4-D [B,H,Sq,D] output) would need to remap seq_axis onto the mask's own
                // axes, and cloning the original (output-indexed) Slice unchanged onto such a mask would
                // silently slice the wrong axis. Rejecting rank mismatches keeps the mapping trivial and
                // correct instead of guessing; returns nullopt to abort propagation in that case.
                auto mask_needs_slice = [&](size_t input_idx) -> std::optional<bool> {
                    const auto& shape = sdpa_node->get_input_partial_shape(input_idx);
                    if (shape.is_dynamic()) {
                        return std::nullopt;
                    }
                    auto s = shape.to_shape();

                    if (s.size() != out_shape.size()) {
                        return std::nullopt;  // rank mismatch -> axis mapping unreliable, don't propagate
                    }
                    if (s[static_cast<size_t>(seq_axis)] == 1) {
                        return false;  // broadcast dim -> no slice needed
                    }
                    if (s[static_cast<size_t>(seq_axis)] != out_shape[static_cast<size_t>(seq_axis)]) {
                        return std::nullopt;  // neither broadcast nor a length match -> unsafe to propagate
                    }
                    return true;  // real data on this axis, must slice
                };

                const bool has_mask = sdpa_node->get_input_size() > 3;
                bool mask_needs_slicing = false;
                if (has_mask) {
                    auto decision = mask_needs_slice(3);
                    if (!decision.has_value()) {
                        return false;
                    }
                    mask_needs_slicing = *decision;
                }

                // Build new inputs: Q always sliced, K/V unchanged, mask conditionally sliced
                ov::OutputVector new_inputs;
                for (size_t i = 0; i < sdpa_node->get_input_size(); ++i) {
                    if (i == 0) {
                        // Q: always slice
                        new_inputs.push_back(new_q);
                    } else if (i == 3 && has_mask) {
                        // attention mask (optional input 3)
                        if (mask_needs_slicing) {
                            auto new_mask = clone_slice(slice_node, sdpa_node->input_value(3));
                            new_inputs.push_back(new_mask);
                        } else {
                            new_inputs.push_back(sdpa_node->input_value(3));
                        }
                    } else {
                        // K, V, scale, or other inputs: unchanged
                        new_inputs.push_back(sdpa_node->input_value(i));
                    }
                }

                auto new_sdpa = sdpa_node->clone_with_new_inputs(new_inputs);
                ov::copy_runtime_info(sdpa_node, new_sdpa);
                new_sdpa->set_friendly_name(sdpa_node->get_friendly_name());
                new_sdpa->validate_and_infer_types();

                // Store metadata for downstream passes (e.g., pyramid attention):
                // Although Q's sequence length is now sliced, K/V still contain the original sequence length.
                // Record the original query_length so pyramid attention can correctly identify prefill vs. generate.
                auto& rt_info = new_sdpa->get_rt_info();
                rt_info[ov::npuw::NPUW_ORIGINAL_QUERY_LENGTH_RT_KEY] = q_shape_static[static_cast<size_t>(seq_axis)];

                ov::replace_node(slice_node, new_sdpa);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R4 – Slice(Reduce*(X, axis)) -> Reduce*(Slice(X), axis)
//      when the sliced axis is different from the reduction axis.
//      Supports ReduceMean, ReduceSum, ReduceMax, ReduceMin, ReduceProd, etc.
// ---------------------------------------------------------------------------
class PropagateSliceThroughReduce : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughReduce");

    PropagateSliceThroughReduce() {
        auto data = any_input();
        auto axes = any_input();
        // Match any Reduce operation
        auto reduce =
            wrap_type<ov::op::util::ArithmeticReductionKeepDims, ov::op::util::LogicalReductionKeepDims>({data, axes});
        auto slice = wrap_type<ov::op::v8::Slice>({reduce, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughReduce"),
            with_debug_trace("PropagateSliceThroughReduce", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                auto reduce_node = map[reduce].get_node_shared_ptr();

                int64_t output_slice_axis = get_propagation_axis(slice_node, reduce_node);
                if (output_slice_axis == -1) {
                    return false;
                }

                // Get reduction axes
                auto reduce_axes_const =
                    std::dynamic_pointer_cast<ov::op::v0::Constant>(reduce_node->get_input_node_shared_ptr(1));
                if (!reduce_axes_const) {
                    return false;
                }

                auto reduce_axes_vec = reduce_axes_const->cast_vector<int64_t>();
                const auto& input_shape = reduce_node->get_input_shape(0);
                const auto& output_shape = reduce_node->get_output_shape(0);

                // Normalize reduction axes to positive indices
                std::vector<int64_t> normalized_reduce_axes;
                for (int64_t ax : reduce_axes_vec) {
                    normalized_reduce_axes.push_back(
                        static_cast<int64_t>(ov::util::normalize_axis(ax, static_cast<int64_t>(input_shape.size()))));
                }

                // Map output slice axis to input axis, accounting for reduced dimensions
                // If keep_dims=False, reduced axes are removed, so we need to adjust
                bool keep_dims = (input_shape.size() == output_shape.size());
                int64_t input_slice_axis = output_slice_axis;

                if (!keep_dims) {
                    // Count how many reduction axes are before the output slice axis
                    int64_t reduced_before = 0;
                    for (int64_t reduce_ax : normalized_reduce_axes) {
                        if (reduce_ax <= output_slice_axis + reduced_before) {
                            reduced_before++;
                        }
                    }
                    input_slice_axis = output_slice_axis + reduced_before;
                }

                // Check if the input slice axis conflicts with any reduction axis
                for (int64_t reduce_ax : normalized_reduce_axes) {
                    if (input_slice_axis == reduce_ax) {
                        return false;
                    }
                }

                // Safe to propagate: Slice(Reduce(X, axis)) -> Reduce(Slice(X), axis)
                int64_t start = 0, stop = 0, step = 0;
                if (!get_slice_axis_params(slice_node, output_slice_axis, start, stop, step)) {
                    return false;
                }

                // Create new slice on input with mapped axis
                auto new_slice =
                    create_slice_with_params(reduce_node->input_value(0), input_slice_axis, start, stop, step);
                new_slice->set_friendly_name(slice_node->get_friendly_name() + "_propagated");

                auto new_reduce = reduce_node->clone_with_new_inputs({new_slice, reduce_node->input_value(1)});
                new_reduce->set_friendly_name(reduce_node->get_friendly_name());
                new_reduce->validate_and_infer_types();
                ov::replace_node(slice_node, new_reduce);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R5 – Slice(MatMul(X, W)) -> MatMul(Slice(X), W)
//      when the sliced axis is not the feature (last) dimension.
// ---------------------------------------------------------------------------
class PropagateSliceThroughMatMul : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughMatMul");

    PropagateSliceThroughMatMul() {
        auto data = any_input();
        auto weight = any_input();
        auto matmul = wrap_type<ov::op::v0::MatMul>({data, weight});
        auto slice = wrap_type<ov::op::v8::Slice>({matmul, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughMatMul"),
            with_debug_trace("PropagateSliceThroughMatMul", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                auto matmul_node = std::dynamic_pointer_cast<ov::op::v0::MatMul>(map[matmul].get_node_shared_ptr());

                int64_t slice_axis = get_propagation_axis(slice_node, matmul_node);
                if (slice_axis == -1) {
                    return false;
                }

                const auto& input_shape = matmul_node->get_input_shape(0);
                if (input_shape.size() < 2) {
                    return false;
                }
                const int64_t rank = static_cast<int64_t>(input_shape.size());

                // The MatMul output's last axis is the "column" dimension contributed by the weight
                // input (input 1) - it has no corresponding axis in the data input (input 0) at all,
                // so we can never propagate a Slice on that axis onto the data input.
                if (slice_axis == rank - 1) {
                    return false;
                }

                // Map the sliced output axis to the corresponding axis of the data input.
                // Without transpose_a, MatMul contracts on the data input's last axis, and all other
                // axes (batch dims + the "row" dim at rank-2) keep the same position in input and output.
                // With transpose_a, the data input's last two axes are swapped before the multiply:
                // the row dim (free, safe to slice) ends up at output axis rank-2 but lives on the raw
                // (untransposed) data input's LAST axis, while the contracted axis is the input's
                // second-to-last axis instead.
                int64_t input_axis = slice_axis;
                if (matmul_node->get_transpose_a() && slice_axis == rank - 2) {
                    input_axis = rank - 1;
                }

                // Safe to propagate: Slice(MatMul(X, W)) -> MatMul(Slice(X), W)
                // Extract params for slice_axis only, to avoid copying unrelated axes from the original Slice
                int64_t start = 0, stop = 0, step = 0;
                if (!get_slice_axis_params(slice_node, slice_axis, start, stop, step)) {
                    return false;
                }
                auto new_slice = create_slice_with_params(matmul_node->input_value(0), input_axis, start, stop, step);

                auto new_matmul = matmul_node->clone_with_new_inputs({new_slice, matmul_node->input_value(1)});
                new_matmul->set_friendly_name(matmul_node->get_friendly_name());
                new_matmul->validate_and_infer_types();
                ov::replace_node(slice_node, new_matmul);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R6 – Slice(Reshape(X)) -> Reshape(Slice(X))
//      when the sliced axis structure is preserved by Reshape.
// ---------------------------------------------------------------------------
class PropagateSliceThroughReshape : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughReshape");

    PropagateSliceThroughReshape() {
        auto reshape = wrap_type<ov::op::v1::Reshape>();
        auto slice = wrap_type<ov::op::v8::Slice>({reshape, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughReshape"),
            with_debug_trace("PropagateSliceThroughReshape", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                auto reshape_node = std::dynamic_pointer_cast<ov::op::v1::Reshape>(map[reshape].get_node_shared_ptr());
                if (!slice_node || !reshape_node) {
                    return false;
                }

                int64_t output_slice_axis = get_propagation_axis(slice_node, reshape_node);
                if (output_slice_axis == -1) {
                    return false;
                }

                const auto& input_shape = reshape_node->get_input_shape(0);
                const auto& output_shape = reshape_node->get_output_shape(0);
                const auto& sliced_output_shape = slice_node->get_output_shape(0);

                // Check if Reshape is squeeze-like (only inserts/removes dims of size 1)
                // If so, we can use Unsqueeze/Squeeze after propagating Slice instead of updating pattern
                size_t input_elements = 1;
                for (auto d : input_shape)
                    input_elements *= d;
                size_t output_elements = 1;
                for (auto d : output_shape)
                    output_elements *= d;

                bool is_squeeze_like = (input_elements == output_elements);

                // Find which input axis corresponds to the sliced output axis
                // Strategy: find the input axis where the dimension value matches
                size_t sliced_dim_value = output_shape[output_slice_axis];
                int64_t input_slice_axis = -1;

                // Try to find matching dimension in input
                for (size_t i = 0; i < input_shape.size(); ++i) {
                    if (input_shape[i] == sliced_dim_value) {
                        // Verify this is a valid mapping by checking cumulative products.
                        // Calculate how many elements are "before" this dimension (prefix product)
                        // and "after" this dimension (suffix product) on both sides.
                        size_t input_prefix_prod = 1;
                        for (size_t j = 0; j < i; ++j) {
                            input_prefix_prod *= input_shape[j];
                        }

                        size_t output_prefix_prod = 1;
                        for (int64_t j = 0; j < output_slice_axis; ++j) {
                            output_prefix_prod *= output_shape[j];
                        }

                        // NOTE: because a valid Reshape always preserves the total element count
                        // (input_elements == output_elements), prefix_in == prefix_out already implies
                        // suffix_in == suffix_out. We still check the suffix explicitly as a defensive,
                        // self-documenting guard rather than relying on that implication silently.
                        size_t input_suffix_prod = 1;
                        for (size_t j = i + 1; j < input_shape.size(); ++j) {
                            input_suffix_prod *= input_shape[j];
                        }

                        size_t output_suffix_prod = 1;
                        for (size_t j = static_cast<size_t>(output_slice_axis) + 1; j < output_shape.size(); ++j) {
                            output_suffix_prod *= output_shape[j];
                        }

                        if (input_prefix_prod == output_prefix_prod && input_suffix_prod == output_suffix_prod) {
                            input_slice_axis = static_cast<int64_t>(i);
                            break;
                        }
                    }
                }

                if (input_slice_axis == -1) {
                    return false;
                }

                int64_t start = 0, stop = 0, step = 0;
                if (!get_slice_axis_params(slice_node, output_slice_axis, start, stop, step)) {
                    return false;
                }

                // Create new slice on input with mapped axis
                auto new_slice =
                    create_slice_with_params(reshape_node->input_value(0), input_slice_axis, start, stop, step);
                new_slice->set_friendly_name(slice_node->get_friendly_name() + "_propagated");

                ov::Output<ov::Node> final_output;

                // If Reshape is squeeze-like, use Unsqueeze to restore dimension structure
                if (is_squeeze_like) {
                    // Find which axes were inserted (dims that are 1 in output but don't exist in sliced input)
                    auto sliced_input_shape = new_slice->get_output_shape(0);

                    // Compute which axes need to be unsqueezed to match sliced_output_shape
                    std::vector<int64_t> unsqueeze_axes;
                    size_t input_idx = 0;
                    for (size_t output_idx = 0; output_idx < sliced_output_shape.size(); ++output_idx) {
                        if (input_idx < sliced_input_shape.size() &&
                            sliced_input_shape[input_idx] == sliced_output_shape[output_idx]) {
                            // Dimension matches, continue
                            input_idx++;
                        } else if (sliced_output_shape[output_idx] == 1) {
                            // Output has size-1 dim that input doesn't have - need unsqueeze
                            unsqueeze_axes.push_back(static_cast<int64_t>(output_idx));
                        } else {
                            // Dimension mismatch that's not size-1 - can't use simple unsqueeze
                            unsqueeze_axes.clear();
                            break;
                        }
                    }

                    if (!unsqueeze_axes.empty()) {
                        auto unsqueeze_axes_const = ov::op::v0::Constant::create(ov::element::i64,
                                                                                 ov::Shape{unsqueeze_axes.size()},
                                                                                 unsqueeze_axes);
                        auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(new_slice, unsqueeze_axes_const);
                        unsqueeze->set_friendly_name(reshape_node->get_friendly_name() + "_unsqueeze");
                        unsqueeze->validate_and_infer_types();
                        final_output = unsqueeze;
                    } else {
                        // Fall through to dynamic pattern approach
                    }
                }

                // If not squeeze-like or unsqueeze failed, update Reshape pattern
                if (!final_output.get_node_shared_ptr()) {
                    // Check if Reshape pattern is constant - we can directly update it
                    auto pattern_const =
                        std::dynamic_pointer_cast<ov::op::v0::Constant>(reshape_node->get_input_node_shared_ptr(1));

                    if (!pattern_const) {
                        // Dynamic pattern and not squeeze-like - too complex, skip
                        return false;
                    }

                    // Static pattern: compute new pattern directly
                    auto original_pattern = pattern_const->cast_vector<int64_t>();

                    // Compute new pattern: same structure but with sliced dimension
                    std::vector<int64_t> new_pattern = original_pattern;
                    new_pattern[output_slice_axis] = sliced_output_shape[output_slice_axis];

                    auto new_pattern_const =
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{new_pattern.size()}, new_pattern);

                    auto new_reshape = reshape_node->clone_with_new_inputs({new_slice, new_pattern_const});
                    new_reshape->set_friendly_name(reshape_node->get_friendly_name());
                    new_reshape->validate_and_infer_types();
                    final_output = new_reshape;
                }

                // Replace original Slice with the final output (either Unsqueeze or updated Reshape)
                ov::replace_node(slice_node, final_output.get_node_shared_ptr());
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R7 – Slice(Transpose(X)) -> Transpose(Slice(X))
//      mapping slice axis through the permutation.
// ---------------------------------------------------------------------------
class PropagateSliceThroughTranspose : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughTranspose");

    PropagateSliceThroughTranspose() {
        auto transpose = wrap_type<ov::op::v1::Transpose>();
        auto slice = wrap_type<ov::op::v8::Slice>({transpose, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughTranspose"),
            with_debug_trace("PropagateSliceThroughTranspose", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                auto transpose_node =
                    std::dynamic_pointer_cast<ov::op::v1::Transpose>(map[transpose].get_node_shared_ptr());

                int64_t output_slice_axis = get_propagation_axis(slice_node, transpose_node);
                if (output_slice_axis == -1) {
                    return false;
                }

                // Get the permutation
                auto perm_const =
                    std::dynamic_pointer_cast<ov::op::v0::Constant>(transpose_node->get_input_node_shared_ptr(1));
                if (!perm_const) {
                    return false;
                }

                auto perm = perm_const->cast_vector<int64_t>();

                // OpenVINO Transpose semantics: output[i] = input[order[i]], so the input axis that
                // ends up at output axis `output_slice_axis` is simply order[output_slice_axis]
                if (output_slice_axis < 0 || static_cast<size_t>(output_slice_axis) >= perm.size()) {
                    return false;
                }
                int64_t input_slice_axis = perm[static_cast<size_t>(output_slice_axis)];

                // Safe to propagate: Slice(Transpose(X)) -> Transpose(Slice(X))
                // We need to extract the slice parameters from output_slice_axis and apply them to input_slice_axis
                int64_t start = 0, stop = 0, step = 0;
                if (!get_slice_axis_params(slice_node, output_slice_axis, start, stop, step)) {
                    return false;
                }

                // Create new slice parameters for the input axis
                auto new_slice =
                    create_slice_with_params(transpose_node->input_value(0), input_slice_axis, start, stop, step);
                new_slice->set_friendly_name(slice_node->get_friendly_name() + "_propagated");

                auto new_transpose = transpose_node->clone_with_new_inputs({new_slice, transpose_node->input_value(1)});
                new_transpose->set_friendly_name(transpose_node->get_friendly_name());
                new_transpose->validate_and_infer_types();
                ov::replace_node(slice_node, new_transpose);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R8 – Slice(VariadicSplit(X)[i]) for all i -> VariadicSplit(Slice(X))
//
// Pattern visualization:
//   BEFORE:
//     Input[1,1024,3072]
//         |
//     VariadicSplit(axis=2, split_lengths=[1024,1024,1024])  // Split into 3 parts on last dim
//         |
//      +--+--+
//      |  |  |
//     out0 out1 out2
//     [1,1024,1024] [1,1024,1024] [1,1024,1024]
//      |  |  |
//   Slice Slice Slice  (all have IDENTICAL slice params: axis=1, 0:1)
//      |  |  |
//     [1,1,1024] [1,1,1024] [1,1,1024]
//
//   AFTER:
//     Input[1,1024,3072]
//         |
//     Slice(axis=1: 0:1)  // Apply common slice BEFORE split
//         |
//     [1,1,3072]
//         |
//     VariadicSplit(axis=2, split_lengths=[1024,1024,1024])
//         |
//      +--+--+
//      |  |  |
//     [1,1,1024] [1,1,1024] [1,1,1024]
//
// when all outputs have identical Slice consumers on the non-split axis.
// ---------------------------------------------------------------------------
class PropagateSliceThroughVariadicSplit : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughVariadicSplit");

    PropagateSliceThroughVariadicSplit() {
        auto vsplit = wrap_type<ov::op::v1::VariadicSplit>();
        auto slice = wrap_type<ov::op::v8::Slice>({vsplit, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughVariadicSplit"),
            with_debug_trace("PropagateSliceThroughVariadicSplit", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                auto vsplit_node =
                    std::dynamic_pointer_cast<ov::op::v1::VariadicSplit>(map[vsplit].get_node_shared_ptr());

                // Get the split axis first (cheap check before the more expensive consumer scan below)
                auto split_axis_const =
                    std::dynamic_pointer_cast<ov::op::v0::Constant>(vsplit_node->get_input_node_shared_ptr(1));
                if (!split_axis_const) {
                    return false;
                }

                int64_t split_axis = split_axis_const->cast_vector<int64_t>()[0];
                split_axis = static_cast<int64_t>(
                    ov::util::normalize_axis(split_axis, static_cast<int64_t>(vsplit_node->get_input_shape(0).size())));

                // Get the sliced axis; also verifies vsplit_node has exactly one live consumer per output
                int64_t slice_axis = get_propagation_axis(slice_node, vsplit_node);
                if (slice_axis == -1) {
                    return false;
                }

                // Cannot propagate if slicing the split axis
                if (slice_axis == split_axis) {
                    return false;
                }

                std::vector<std::shared_ptr<ov::op::v8::Slice>> slice_consumers;
                for (size_t out_idx = 0; out_idx < vsplit_node->get_output_size(); ++out_idx) {
                    auto consumer =
                        vsplit_node->output(out_idx).get_target_inputs().begin()->get_node()->shared_from_this();
                    auto consumer_slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(consumer);
                    if (!consumer_slice) {
                        return false;
                    }
                    slice_consumers.push_back(consumer_slice);
                }

                if (slice_consumers.empty()) {
                    return false;
                }

                // Check if all Slice nodes have the same parameters (on the non-split axis).
                // Extract the first Slice's axis/params once - they are invariant across the loop below.
                auto first_slice = slice_consumers[0];
                int64_t first_slice_axis = get_single_sliced_axis(first_slice);
                int64_t first_start = 0, first_stop = 0, first_step = 0;
                if (first_slice_axis == -1 ||
                    !get_slice_axis_params(first_slice, first_slice_axis, first_start, first_stop, first_step)) {
                    return false;
                }

                for (size_t i = 1; i < slice_consumers.size(); ++i) {
                    auto other_slice = slice_consumers[i];
                    int64_t other_slice_axis = get_single_sliced_axis(other_slice);

                    if (other_slice_axis == -1 || first_slice_axis != other_slice_axis) {
                        return false;
                    }

                    int64_t other_start = 0, other_stop = 0, other_step = 0;
                    if (!get_slice_axis_params(other_slice, other_slice_axis, other_start, other_stop, other_step)) {
                        return false;
                    }

                    if (first_start != other_start || first_stop != other_stop || first_step != other_step) {
                        return false;
                    }
                }

                // Propagate: Slice(VariadicSplit(X)) -> VariadicSplit(Slice(X))
                auto new_slice = create_slice_with_params(vsplit_node->input_value(0),
                                                          first_slice_axis,
                                                          first_start,
                                                          first_stop,
                                                          first_step);

                auto new_vsplit = vsplit_node->clone_with_new_inputs({
                    new_slice,
                    vsplit_node->input_value(1),  // axis
                    vsplit_node->input_value(2)   // split_lengths
                });
                new_vsplit->set_friendly_name(vsplit_node->get_friendly_name());
                new_vsplit->validate_and_infer_types();

                // Replace each old Slice with the corresponding output of new VariadicSplit
                for (size_t i = 0; i < slice_consumers.size(); ++i) {
                    slice_consumers[i]->output(0).replace(new_vsplit->output(i));
                }

                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R9 – Merge duplicate Slice nodes with identical inputs and parameters
// ---------------------------------------------------------------------------
class MergeDuplicateSlices : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MergeDuplicateSlices");

    MergeDuplicateSlices() {
        // Match any Slice node
        auto slice_pattern = wrap_type<ov::op::v8::Slice>();

        register_matcher(
            std::make_shared<Matcher>(slice_pattern, "MergeDuplicateSlices"),
            with_debug_trace("MergeDuplicateSlices", [](Matcher& m) {
                auto slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(m.get_match_root());
                if (!slice)
                    return false;

                // Get the data input (includes both node and output port)
                auto data_input = slice->input_value(0);
                auto parent_node = data_input.get_node_shared_ptr();
                size_t parent_output_port = data_input.get_index();

                // Collect all Slice consumers of the SAME output port
                // This prevents merging slices from different TopK outputs (values vs indices)
                std::vector<std::shared_ptr<ov::op::v8::Slice>> slice_consumers;
                for (const auto& consumer_input : parent_node->get_output_target_inputs(parent_output_port)) {
                    auto consumer = consumer_input.get_node()->shared_from_this();
                    auto other_slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(consumer);
                    if (other_slice) {
                        slice_consumers.push_back(other_slice);
                    }
                }

                if (slice_consumers.size() <= 1) {
                    return false;  // Only one or zero Slice consumers, nothing to merge
                }

                // Helper to get constant values as vector
                auto get_const_values = [](const std::shared_ptr<ov::Node>& node) -> std::vector<int64_t> {
                    auto const_node = std::dynamic_pointer_cast<ov::op::v0::Constant>(node);
                    if (!const_node)
                        return {};
                    return const_node->cast_vector<int64_t>();
                };

                const auto& input_shape = slice->get_input_shape(0);
                size_t rank = input_shape.size();

                // Normalize axes to positive indices and create a map: axis -> (start, stop, step)
                auto build_slice_map =
                    [&](const std::vector<int64_t>& axes,
                        const std::vector<int64_t>& starts,
                        const std::vector<int64_t>& stops,
                        const std::vector<int64_t>& steps,
                        const ov::Shape& in_shape,
                        const ov::Shape& out_shape) -> std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> {
                    std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> result;
                    for (size_t i = 0; i < axes.size(); ++i) {
                        int64_t axis =
                            static_cast<int64_t>(ov::util::normalize_axis(axes[i], static_cast<int64_t>(rank)));
                        // Only include axes that actually reduce the dimension
                        if (out_shape[axis] < in_shape[axis]) {
                            result[axis] = {starts[i], stops[i], steps[i]};
                        }
                    }
                    return result;
                };

                // Extract this Slice's own parameters once - they are invariant across the
                // comparison loop below (only `other_slice`'s parameters change per iteration).
                auto start1 = get_const_values(slice->get_input_node_shared_ptr(1));
                auto stop1 = get_const_values(slice->get_input_node_shared_ptr(2));
                auto step1 = get_const_values(slice->get_input_node_shared_ptr(3));
                auto axes1 = get_const_values(slice->get_input_node_shared_ptr(4));

                if (start1.empty() || stop1.empty() || step1.empty() || axes1.empty()) {
                    return false;
                }

                auto map1 = build_slice_map(axes1, start1, stop1, step1, input_shape, slice->get_output_shape(0));

                // Check all consumers of the same output port for duplicate Slices
                for (const auto& other_slice : slice_consumers) {
                    if (other_slice == slice)
                        continue;  // Skip self

                    // For semantic equivalence, we need:
                    // 1. Same output shape
                    // 2. Same slice parameters (start, stop, step, axes values)
                    // Note: element_type is implicitly same since they consume the same output port

                    if (slice->get_output_shape(0) != other_slice->get_output_shape(0)) {
                        continue;
                    }

                    auto start2 = get_const_values(other_slice->get_input_node_shared_ptr(1));
                    auto stop2 = get_const_values(other_slice->get_input_node_shared_ptr(2));
                    auto step2 = get_const_values(other_slice->get_input_node_shared_ptr(3));
                    auto axes2 = get_const_values(other_slice->get_input_node_shared_ptr(4));

                    if (start2.empty() || stop2.empty() || step2.empty() || axes2.empty()) {
                        continue;
                    }

                    auto map2 =
                        build_slice_map(axes2, start2, stop2, step2, input_shape, other_slice->get_output_shape(0));

                    if (map1 == map2) {
                        ov::replace_node(other_slice, slice);
                        return true;  // Made a change, will re-run
                    }
                }

                return false;  // No duplicate found
            }));
    }
};

// ---------------------------------------------------------------------------
// R10 – Slice(Reshape(Tile(X))) -> Reshape(Tile(Slice(X)))
//
// Pattern visualization:
//   BEFORE:
//     Input[1024,2048]
//         |
//     Tile(repeats=[128,1])  // Repeat first dim 128 times
//         |
//     [131072,2048]  // 1024*128 = 131072
//         |
//     Reshape(pattern=[128,1024,2048])  // Reshape to split the repeated dimension
//         |
//     [128,1024,2048]
//         |
//     Slice(axis=1: -1:)  // Take last element on middle dimension
//         |
//     [128,1,2048]
//
//   AFTER:
//     Input[1024,2048]
//         |
//     Slice(axis=0: -1:)  // Slice BEFORE Tile (maps back through reshape+tile)
//         |
//     [1,2048]
//         |
//     Tile(repeats=[128,1])
//         |
//     [128,2048]
//         |
//     Reshape(pattern=[128,1,2048])
//         |
//     [128,1,2048]
//
//       Special case: when Tile expands a dimension that Reshape then splits,
//       and Slice operates on the split dimension.
//       Example: Tile([1024,2048], [128,1]) -> [131072,2048]
//                Reshape([131072,2048]) -> [128,1024,2048]
//                Slice([128,1024,2048], axis=1, -1:) -> [128,1,2048]
//       Transforms to:
//                Slice([1024,2048], axis=0, -1:) -> [1,2048]
//                Tile([1,2048], [128,1]) -> [128,2048]
//                Reshape([128,2048]) -> [128,1,2048]
// ---------------------------------------------------------------------------
class PropagateSliceThroughTileReshape : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughTileReshape");

    PropagateSliceThroughTileReshape() {
        auto data = any_input();
        auto repeats = any_input();
        auto tile = wrap_type<ov::op::v0::Tile>({data, repeats});
        auto pattern = any_input();
        auto reshape = wrap_type<ov::op::v1::Reshape>({tile, pattern});
        auto slice = wrap_type<ov::op::v8::Slice>({reshape, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughTileReshape"),
            with_debug_trace("PropagateSliceThroughTileReshape", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice).get_node_shared_ptr());
                auto reshape_node =
                    std::dynamic_pointer_cast<ov::op::v1::Reshape>(map.at(reshape).get_node_shared_ptr());
                auto tile_node = std::dynamic_pointer_cast<ov::op::v0::Tile>(map.at(tile).get_node_shared_ptr());

                if (!slice_node || !reshape_node || !tile_node) {
                    return false;
                }

                // Basic checks (reshape_node's single-consumer status is verified by get_propagation_axis below)
                if (!single_consumer(tile_node)) {
                    return false;
                }

                // Get shapes
                const auto& tile_input_shape = tile_node->get_input_shape(0);
                const auto& tile_output_shape = tile_node->get_output_shape(0);
                const auto& reshape_output_shape = reshape_node->get_output_shape(0);
                const auto& slice_output_shape = slice_node->get_output_shape(0);
                int64_t output_slice_axis = get_propagation_axis(slice_node, reshape_node);
                if (output_slice_axis == -1) {
                    return false;
                }

                // Get Tile repeats (must be constant)
                auto repeats_const =
                    std::dynamic_pointer_cast<ov::op::v0::Constant>(tile_node->get_input_node_shared_ptr(1));
                if (!repeats_const) {
                    return false;
                }
                auto repeats_vec = repeats_const->cast_vector<int64_t>();
                // Get Reshape pattern (must be constant)
                auto pattern_const =
                    std::dynamic_pointer_cast<ov::op::v0::Constant>(reshape_node->get_input_node_shared_ptr(1));
                if (!pattern_const) {
                    return false;
                }

                // Check if this is the expected pattern:
                // Tile expands dimension 0: [A, B] with repeats [R, 1] -> [A*R, B]
                // Reshape splits dimension 0: [A*R, B] -> [R, A, B]
                // Slice operates on dimension 1 (the A dimension)

                if (tile_input_shape.size() != 2 || tile_output_shape.size() != 2) {
                    return false;
                }

                if (reshape_output_shape.size() != 3) {
                    return false;
                }

                if (output_slice_axis != 1) {
                    return false;
                }

                // Verify the relationship:
                // tile_input[0] * repeats[0] = tile_output[0] = reshape_output[0] * reshape_output[1]
                // tile_input[1] * repeats[1] = tile_output[1] = reshape_output[2]

                const size_t tile_repeat_factor = static_cast<size_t>(repeats_vec[0]);
                const size_t expected_tile_output_dim0 = tile_input_shape[0] * tile_repeat_factor;

                if (tile_output_shape[0] != expected_tile_output_dim0) {
                    return false;
                }

                // reshape_output[0] and reshape_output[1] must independently match the repeat factor R
                // and the original (pre-tile) dimension A respectively - checking only that their
                // product equals tile_output[0] is not sufficient, since the split could land on the
                // wrong axis order (e.g. [8,3] instead of [6,4] when A*R == 3*8 == 24), which would
                // silently propagate the Slice onto the wrong logical dimension.
                if (reshape_output_shape[0] != tile_repeat_factor || reshape_output_shape[1] != tile_input_shape[0]) {
                    return false;
                }

                if (tile_output_shape[1] != reshape_output_shape[2]) {
                    return false;
                }

                // Now we know the pattern is correct. Transform:
                // Original: Tile([A,B], [R,1]) -> [A*R,B] -> Reshape -> [R,A,B] -> Slice(axis=1) -> [R,1,B]
                // New: Slice([A,B], axis=0) -> [1,B] -> Tile([1,B], [R,1]) -> [R,B] -> Reshape -> [R,1,B]

                // Extract slice parameters
                int64_t start = 0, stop = 0, step = 0;
                if (!get_slice_axis_params(slice_node, output_slice_axis, start, stop, step)) {
                    return false;
                }

                // Create new slice on Tile input, axis 0
                auto new_slice = create_slice_with_params(tile_node->input_value(0), /*axis=*/0, start, stop, step);
                new_slice->set_friendly_name(slice_node->get_friendly_name() + "_propagated_to_tile_input");

                // New Tile with same repeats
                auto new_tile = std::make_shared<ov::op::v0::Tile>(new_slice, tile_node->input_value(1));
                new_tile->set_friendly_name(tile_node->get_friendly_name());
                new_tile->validate_and_infer_types();

                // New Reshape pattern: [R, B] -> [R, 1, B]
                auto new_shape = reshape_output_shape;
                new_shape[1] = slice_output_shape[output_slice_axis];  // Update the sliced dimension
                auto new_pattern =
                    ov::op::v0::Constant::create(ov::element::i64,
                                                 ov::Shape{new_shape.size()},
                                                 std::vector<int64_t>(new_shape.begin(), new_shape.end()));

                auto new_reshape = std::make_shared<ov::op::v1::Reshape>(new_tile, new_pattern, false);
                new_reshape->set_friendly_name(reshape_node->get_friendly_name());
                new_reshape->validate_and_infer_types();

                // Verify the output shape matches
                if (new_reshape->get_output_shape(0) != slice_output_shape) {
                    return false;
                }

                // Replace the original Slice with the new Reshape
                ov::replace_node(slice_node, new_reshape);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R11 – Slice(Unsqueeze(X)) -> Unsqueeze(Slice(X))
//       Map the slice axis accounting for inserted dimensions
// ---------------------------------------------------------------------------
class PropagateSliceThroughUnsqueeze : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughUnsqueeze");

    PropagateSliceThroughUnsqueeze() {
        auto data = any_input();
        auto axes = any_input();
        auto unsqueeze = wrap_type<ov::op::v0::Unsqueeze>({data, axes});
        auto slice = wrap_type<ov::op::v8::Slice>({unsqueeze, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughUnsqueeze"),
            with_debug_trace("PropagateSliceThroughUnsqueeze", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice).get_node_shared_ptr());
                auto unsqueeze_node =
                    std::dynamic_pointer_cast<ov::op::v0::Unsqueeze>(map.at(unsqueeze).get_node_shared_ptr());

                if (!slice_node || !unsqueeze_node) {
                    return false;
                }

                int64_t output_slice_axis = get_propagation_axis(slice_node, unsqueeze_node);
                if (output_slice_axis == -1) {
                    return false;
                }

                const auto& input_shape = unsqueeze_node->get_input_shape(0);
                const auto& output_shape = unsqueeze_node->get_output_shape(0);

                // Get Unsqueeze axes (must be constant)
                auto unsqueeze_axes_const =
                    std::dynamic_pointer_cast<ov::op::v0::Constant>(unsqueeze_node->get_input_node_shared_ptr(1));
                if (!unsqueeze_axes_const) {
                    return false;
                }

                auto unsqueeze_axes = unsqueeze_axes_const->cast_vector<int64_t>();
                // Normalize unsqueeze axes to positive indices
                std::vector<int64_t> normalized_unsqueeze_axes;
                for (auto ax : unsqueeze_axes) {
                    normalized_unsqueeze_axes.push_back(
                        static_cast<int64_t>(ov::util::normalize_axis(ax, static_cast<int64_t>(output_shape.size()))));
                }
                std::sort(normalized_unsqueeze_axes.begin(), normalized_unsqueeze_axes.end());

                // Check if the slice axis is on an unsqueezed dimension (size=1 in output)
                if (output_shape[output_slice_axis] == 1) {
                    // Check if this dimension was inserted by Unsqueeze
                    bool is_unsqueezed_dim = std::find(normalized_unsqueeze_axes.begin(),
                                                       normalized_unsqueeze_axes.end(),
                                                       output_slice_axis) != normalized_unsqueeze_axes.end();
                    if (is_unsqueezed_dim) {
                        return false;
                    }
                }

                // Map output_slice_axis to input_slice_axis
                // Input axis = output axis - count(unsqueeze_axes < output_slice_axis)
                int64_t axes_before = 0;
                for (auto ax : normalized_unsqueeze_axes) {
                    if (ax < output_slice_axis) {
                        axes_before++;
                    }
                }
                int64_t input_slice_axis = output_slice_axis - axes_before;

                if (input_slice_axis < 0 || input_slice_axis >= static_cast<int64_t>(input_shape.size())) {
                    return false;
                }

                // Extract slice parameters
                int64_t start = 0, stop = 0, step = 0;
                if (!get_slice_axis_params(slice_node, output_slice_axis, start, stop, step)) {
                    return false;
                }

                // Create new slice on Unsqueeze input with mapped axis
                auto new_slice =
                    create_slice_with_params(unsqueeze_node->input_value(0), input_slice_axis, start, stop, step);
                new_slice->set_friendly_name(slice_node->get_friendly_name() + "_propagated");

                // Create new Unsqueeze with same axes
                auto new_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(new_slice, unsqueeze_node->input_value(1));
                new_unsqueeze->set_friendly_name(unsqueeze_node->get_friendly_name());
                new_unsqueeze->validate_and_infer_types();

                // Verify the output shape matches
                if (new_unsqueeze->get_output_shape(0) != slice_node->get_output_shape(0)) {
                    return false;
                }

                // Replace the original Slice with the new Unsqueeze
                ov::replace_node(slice_node, new_unsqueeze);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R12 – Slice(ScatterElementsUpdate(data, indices, updates)) ->
//       ScatterElementsUpdate(Slice(data), Slice(indices), Slice(updates))
//       when the sliced axis is not the scatter axis
// ---------------------------------------------------------------------------
class PropagateSliceThroughScatterElementsUpdate : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughScatterElementsUpdate");

    PropagateSliceThroughScatterElementsUpdate() {
        auto data = any_input();
        auto indices = any_input();
        auto updates = any_input();
        auto axis = any_input();
        auto scatter = wrap_type<ov::op::v12::ScatterElementsUpdate>({data, indices, updates, axis});
        auto slice = wrap_type<ov::op::v8::Slice>({scatter, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughScatterElementsUpdate"),
            with_debug_trace("PropagateSliceThroughScatterElementsUpdate", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice).get_node_shared_ptr());
                auto scatter_node = std::dynamic_pointer_cast<ov::op::v12::ScatterElementsUpdate>(
                    map.at(scatter).get_node_shared_ptr());

                if (!slice_node || !scatter_node) {
                    return false;
                }

                int64_t slice_axis = get_propagation_axis(slice_node, scatter_node);
                if (slice_axis == -1) {
                    return false;
                }

                const auto& data_shape = scatter_node->get_input_shape(0);
                const auto& indices_shape = scatter_node->get_input_shape(1);
                const auto& updates_shape = scatter_node->get_input_shape(2);
                const auto& output_shape = scatter_node->get_output_shape(0);

                // Get scatter axis (must be constant)
                auto scatter_axis_const =
                    std::dynamic_pointer_cast<ov::op::v0::Constant>(scatter_node->get_input_node_shared_ptr(3));
                if (!scatter_axis_const) {
                    return false;
                }

                auto scatter_axis_vec = scatter_axis_const->cast_vector<int64_t>();
                if (scatter_axis_vec.size() != 1) {
                    return false;
                }

                int64_t scatter_axis = static_cast<int64_t>(
                    ov::util::normalize_axis(scatter_axis_vec[0], static_cast<int64_t>(output_shape.size())));

                // Check if slice axis conflicts with scatter axis
                if (slice_axis == scatter_axis) {
                    return false;
                }

                // Check that all inputs have the same dimension at slice_axis
                if (data_shape.size() <= static_cast<size_t>(slice_axis) ||
                    indices_shape.size() <= static_cast<size_t>(slice_axis) ||
                    updates_shape.size() <= static_cast<size_t>(slice_axis)) {
                    return false;
                }

                size_t data_dim = data_shape[slice_axis];
                size_t indices_dim = indices_shape[slice_axis];
                size_t updates_dim = updates_shape[slice_axis];

                // All must have the same dimension at slice_axis for safe propagation
                if (data_dim != indices_dim || data_dim != updates_dim) {
                    return false;
                }

                // Create slices on all three inputs
                auto new_data_slice = clone_slice(slice_node, scatter_node->input_value(0));
                auto new_indices_slice = clone_slice(slice_node, scatter_node->input_value(1));
                auto new_updates_slice = clone_slice(slice_node, scatter_node->input_value(2));

                // Create new ScatterElementsUpdate with sliced inputs
                auto new_scatter =
                    scatter_node->clone_with_new_inputs({new_data_slice->output(0),
                                                         new_indices_slice->output(0),
                                                         new_updates_slice->output(0),
                                                         scatter_node->input_value(3)});  // axis unchanged
                new_scatter->set_friendly_name(scatter_node->get_friendly_name());
                new_scatter->validate_and_infer_types();

                // Verify the output shape matches
                if (new_scatter->get_output_shape(0) != slice_node->get_output_shape(0)) {
                    return false;
                }

                // Replace the original Slice with the new ScatterElementsUpdate
                ov::replace_node(slice_node, new_scatter);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R13 – Slice(Broadcast(X)) -> Broadcast(X) with adjusted target_shape
//       or just X if X already matches the slice output shape
// ---------------------------------------------------------------------------
class PropagateSliceThroughBroadcast : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughBroadcast");

    PropagateSliceThroughBroadcast() {
        auto data = any_input();
        auto target_shape = any_input();
        auto broadcast = wrap_type<ov::op::v3::Broadcast>({data, target_shape, any_input()});
        auto slice = wrap_type<ov::op::v8::Slice>({broadcast, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughBroadcast"),
            with_debug_trace("PropagateSliceThroughBroadcast", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice).get_node_shared_ptr());
                auto broadcast_node =
                    std::dynamic_pointer_cast<ov::op::v3::Broadcast>(map.at(broadcast).get_node_shared_ptr());

                if (!slice_node || !broadcast_node) {
                    return false;
                }

                int64_t slice_axis = get_propagation_axis(slice_node, broadcast_node);
                if (slice_axis == -1) {
                    return false;
                }

                const auto& input_shape = broadcast_node->get_input_shape(0);
                const auto& slice_shape = slice_node->get_output_shape(0);

                // Check if input already matches the slice output shape on the slice axis
                // Broadcast may have expanded a scalar or added dimensions
                if (input_shape.size() != slice_shape.size() || input_shape[slice_axis] != slice_shape[slice_axis]) {
                    return false;
                }

                // Check if all other dimensions also match
                for (size_t i = 0; i < input_shape.size(); ++i) {
                    if (input_shape[i] != slice_shape[i] && input_shape[i] != 1) {
                        return false;
                    }
                }

                // Create new broadcast with slice output shape as target
                auto new_target_shape =
                    ov::op::v0::Constant::create(ov::element::i64,
                                                 ov::Shape{slice_shape.size()},
                                                 std::vector<int64_t>(slice_shape.begin(), slice_shape.end()));

                auto new_broadcast = std::make_shared<ov::op::v3::Broadcast>(broadcast_node->input_value(0),
                                                                             new_target_shape,
                                                                             broadcast_node->input_value(2));
                new_broadcast->set_friendly_name(broadcast_node->get_friendly_name());
                new_broadcast->validate_and_infer_types();

                if (new_broadcast->get_output_shape(0) != slice_shape) {
                    return false;
                }

                ov::replace_node(slice_node, new_broadcast);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R14 – Remove no-op Slice nodes (input_shape == output_shape)
// ---------------------------------------------------------------------------
class RemoveNoOpSlice : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RemoveNoOpSlice");

    RemoveNoOpSlice() {
        auto data = any_input();
        auto slice = wrap_type<ov::op::v8::Slice>({data, any_input(), any_input(), any_input(), any_input()});

        register_matcher(std::make_shared<Matcher>(slice, "RemoveNoOpSlice"),
                         with_debug_trace("RemoveNoOpSlice", [=](Matcher& m) {
                             auto& map = m.get_pattern_value_map();
                             auto slice_node =
                                 std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice).get_node_shared_ptr());

                             if (!slice_node) {
                                 return false;
                             }

                             // A Slice is only a no-op when every named axis is an identity range - matching
                             // input/output shape is not sufficient, e.g. a full-range step=-1 Slice reverses
                             // data while preserving shape.
                             if (slice_node->get_input_shape(0) != slice_node->get_output_shape(0)) {
                                 return false;
                             }

                             std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> all_params;
                             if (!get_slice_all_axis_params(slice_node, all_params)) {
                                 return false;  // can't verify identity -> don't remove
                             }

                             const auto& in_shape = slice_node->get_input_shape(0);
                             for (const auto& [axis, params] : all_params) {
                                 auto [start, stop, step] = params;
                                 if (!is_identity_range(start, stop, step, static_cast<int64_t>(in_shape[axis]))) {
                                     return false;
                                 }
                             }

                             // Replace the no-op Slice with its input
                             ov::replace_node(slice_node, slice_node->input_value(0).get_node_shared_ptr());
                             return true;
                         }));
    }
};

// ---------------------------------------------------------------------------
// R15 – Propagate Slice through TopK
//
// Pattern visualization:
//   BEFORE:
//     Input[1024,128]
//         |
//     TopK(axis=1, k=8)  // Select top-8 on last dimension
//         |
//      +------+
//      |      |
//   values  indices
//   [1024,8] [1024,8]
//      |      |
//   Slice   Slice  (both: axis=0, 0:1)
//      |      |
//   [1,8]   [1,8]
//
//   AFTER:
//     Input[1024,128]
//         |
//     Slice(axis=0: 0:1)  // Slice BEFORE TopK
//         |
//     [1,128]
//         |
//     TopK(axis=1, k=8)
//         |
//      +------+
//      |      |
//   values  indices
//   [1,8]   [1,8]
//
// Pattern: TopK -> [values, indices] -> [Slice, Slice]
// Result: Slice -> TopK -> [values, indices]
// Constraint: Slice axis != TopK axis (otherwise would change TopK result)
// ---------------------------------------------------------------------------
class PropagateSliceThroughTopK : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughTopK");

    PropagateSliceThroughTopK() {
        auto data = any_input();
        auto k = any_input();
        auto topk = wrap_type<ov::op::v1::TopK, ov::op::v3::TopK, ov::op::v11::TopK>({data, k});

        register_matcher(
            std::make_shared<Matcher>(topk, "PropagateSliceThroughTopK"),
            with_debug_trace("PropagateSliceThroughTopK", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto topk_node = map.at(topk).get_node_shared_ptr();

                if (!topk_node) {
                    return false;
                }

                // TopK has two outputs: values (output 0) and indices (output 1)
                if (topk_node->get_output_size() != 2) {
                    return false;
                }

                // Check if both outputs are consumed by exactly one live consumer each
                auto values_live = get_live_consumers(topk_node, 0);
                auto indices_live = get_live_consumers(topk_node, 1);
                if (values_live.size() != 1 || indices_live.size() != 1) {
                    return false;
                }

                auto values_consumer = values_live[0].get_node()->shared_from_this();
                auto indices_consumer = indices_live[0].get_node()->shared_from_this();

                auto values_slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(values_consumer);
                auto indices_slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(indices_consumer);

                if (!values_slice || !indices_slice) {
                    return false;
                }

                // Get slice axes
                int64_t values_slice_axis = get_single_sliced_axis(values_slice);
                int64_t indices_slice_axis = get_single_sliced_axis(indices_slice);
                if (values_slice_axis == -1 || indices_slice_axis == -1) {
                    return false;
                }

                // Check if both slices are on the same axis
                if (values_slice_axis != indices_slice_axis) {
                    return false;
                }

                // Check semantic equivalence of slice parameters
                int64_t v_start = 0, v_stop = 0, v_step = 0;
                int64_t i_start = 0, i_stop = 0, i_step = 0;
                bool v_found = get_slice_axis_params(values_slice, values_slice_axis, v_start, v_stop, v_step);
                bool i_found = get_slice_axis_params(indices_slice, indices_slice_axis, i_start, i_stop, i_step);

                if (!v_found || !i_found) {
                    return false;
                }

                if (v_start != i_start || v_stop != i_stop || v_step != i_step) {
                    return false;
                }

                // Get TopK axis parameter. All TopK versions (v1/v3/v11) derive from TopKBase,
                // which already exposes the resolved axis regardless of opset version.
                auto topk_base = std::dynamic_pointer_cast<ov::op::util::TopKBase>(topk_node);
                if (!topk_base) {
                    return false;
                }
                int64_t topk_axis = static_cast<int64_t>(topk_base->get_axis());

                // Normalize TopK axis
                topk_axis = static_cast<int64_t>(
                    ov::util::normalize_axis(topk_axis, static_cast<int64_t>(topk_node->get_input_shape(0).size())));

                // Check if slice axis == topk axis (would change TopK result, not safe)
                if (values_slice_axis == topk_axis) {
                    return false;
                }

                // Safe to propagate: insert Slice before TopK

                // Create new Slice on TopK input
                auto new_slice =
                    create_slice_with_params(topk_node->input_value(0), values_slice_axis, v_start, v_stop, v_step);
                new_slice->set_friendly_name(topk_node->get_friendly_name() + "/slice_input");

                // Create new TopK with sliced input, preserving all other attributes
                auto new_topk = topk_node->clone_with_new_inputs({new_slice->output(0), topk_node->input_value(1)});
                new_topk->set_friendly_name(topk_node->get_friendly_name());
                new_topk->validate_and_infer_types();

                // Replace original Slices' outputs with new TopK outputs
                // Note: Cannot use replace_node because TopK has 2 outputs while Slice has 1
                values_slice->output(0).replace(new_topk->output(0));
                indices_slice->output(0).replace(new_topk->output(1));

                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R16 – Propagate Slice through Softmax
// Pattern: Softmax(X, axis=A) -> Slice(axis=B) where A != B
// Result: Slice(X, axis=B) -> Softmax(axis=A)
// ---------------------------------------------------------------------------
class PropagateSliceThroughSoftmax : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughSoftmax");

    PropagateSliceThroughSoftmax() {
        auto data = any_input();
        auto softmax = wrap_type<ov::op::v1::Softmax, ov::op::v8::Softmax>({data});
        auto slice = wrap_type<ov::op::v8::Slice>({softmax, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughSoftmax"),
            with_debug_trace("PropagateSliceThroughSoftmax", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice).get_node_shared_ptr());
                auto softmax_node = map.at(softmax).get_node_shared_ptr();

                if (!slice_node || !softmax_node) {
                    return false;
                }

                int64_t slice_axis = get_propagation_axis(slice_node, softmax_node);
                if (slice_axis == -1) {
                    return false;
                }

                // Get Softmax axis
                int64_t softmax_axis = -1;
                if (auto v1_softmax = std::dynamic_pointer_cast<ov::op::v1::Softmax>(softmax_node)) {
                    softmax_axis = v1_softmax->get_axis();
                } else if (auto v8_softmax = std::dynamic_pointer_cast<ov::op::v8::Softmax>(softmax_node)) {
                    softmax_axis = v8_softmax->get_axis();
                }

                // Normalize Softmax axis
                softmax_axis = static_cast<int64_t>(
                    ov::util::normalize_axis(softmax_axis,
                                             static_cast<int64_t>(softmax_node->get_input_shape(0).size())));

                // Check if slice axis == softmax axis (would change Softmax result)
                if (slice_axis == softmax_axis) {
                    return false;
                }

                // Safe to propagate: insert Slice before Softmax

                auto new_slice = clone_slice(slice_node, softmax_node->input_value(0));
                new_slice->set_friendly_name(softmax_node->get_friendly_name() + "/slice_input");

                // Create new Softmax with sliced input, preserving the axis attribute
                auto new_softmax = softmax_node->clone_with_new_inputs({new_slice->output(0)});
                new_softmax->set_friendly_name(softmax_node->get_friendly_name());
                new_softmax->validate_and_infer_types();

                ov::replace_node(slice_node, new_softmax);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R17 – Propagate Slice through Concat
// Pattern: Concat(X1, X2, ..., axis=A) -> Slice(axis=B) where A != B
// Result: Concat(Slice(X1, axis=B), Slice(X2, axis=B), ..., axis=A)
// ---------------------------------------------------------------------------
class PropagateSliceThroughConcat : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughConcat");

    PropagateSliceThroughConcat() {
        auto concat = wrap_type<ov::op::v0::Concat>();
        auto slice = wrap_type<ov::op::v8::Slice>({concat, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughConcat"),
            with_debug_trace("PropagateSliceThroughConcat", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice).get_node_shared_ptr());
                auto concat_node = std::dynamic_pointer_cast<ov::op::v0::Concat>(map.at(concat).get_node_shared_ptr());

                if (!slice_node || !concat_node) {
                    return false;
                }

                int64_t slice_axis = get_propagation_axis(slice_node, concat_node);
                if (slice_axis == -1) {
                    return false;
                }

                int64_t concat_axis = concat_node->get_axis();

                // Normalize concat axis
                concat_axis = static_cast<int64_t>(
                    ov::util::normalize_axis(concat_axis,
                                             static_cast<int64_t>(concat_node->get_input_shape(0).size())));

                // Check if slice axis == concat axis (would change Concat result)
                if (slice_axis == concat_axis) {
                    return false;
                }

                // Safe to propagate: insert Slice before each Concat input

                ov::OutputVector new_concat_inputs;
                for (size_t i = 0; i < concat_node->get_input_size(); ++i) {
                    auto input = concat_node->input_value(i);
                    auto new_slice = clone_slice(slice_node, input);
                    new_slice->set_friendly_name(concat_node->get_friendly_name() + "/slice_input_" +
                                                 std::to_string(i));
                    new_concat_inputs.push_back(new_slice->output(0));
                }

                // Create new Concat with sliced inputs
                auto new_concat = std::make_shared<ov::op::v0::Concat>(new_concat_inputs, concat_node->get_axis());
                new_concat->set_friendly_name(concat_node->get_friendly_name());
                new_concat->validate_and_infer_types();

                ov::replace_node(slice_node, new_concat);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R17a – Propagate Slice through Gather
//
// Pattern visualization:
//   BEFORE:
//     Input[1,1024,35,256]
//         |
//     Gather(axis=2, indices)  // Select from axis=2
//         |
//     [1,1024,256]
//         |
//     Slice(axis=1: 0:1)  // Slice on different axis
//         |
//     [1,1,256]
//
//   AFTER:
//     Input[1,1024,35,256]
//         |
//     Slice(axis=1: 0:1)  // Slice first
//         |
//     [1,1,35,256]
//         |
//     Gather(axis=2, indices)  // Gather unchanged axis
//         |
//     [1,1,256]
//
// Pattern: Gather -> Slice, where Slice axis != Gather axis
// Result: Slice -> Gather
// Constraint: Slice and Gather must operate on different axes
// ---------------------------------------------------------------------------
class PropagateSliceThroughGather : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PropagateSliceThroughGather");

    PropagateSliceThroughGather() {
        auto data = any_input();
        auto indices = any_input();
        auto gather =
            wrap_type<ov::op::v1::Gather, ov::op::v7::Gather, ov::op::v8::Gather>({data, indices, any_input()});
        auto slice = wrap_type<ov::op::v8::Slice>({gather, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice, "PropagateSliceThroughGather"),
            with_debug_trace("PropagateSliceThroughGather", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto slice_node = std::dynamic_pointer_cast<ov::op::v8::Slice>(map[slice].get_node_shared_ptr());
                auto gather_node = map[gather].get_node_shared_ptr();

                int64_t slice_axis = get_propagation_axis(slice_node, gather_node);
                if (slice_axis == -1) {
                    return false;
                }

                // Get Gather axis. All Gather versions (v1/v7/v8) derive from GatherBase, which
                // already exposes the resolved axis regardless of opset version.
                auto gather_base = std::dynamic_pointer_cast<ov::op::util::GatherBase>(gather_node);
                if (!gather_base) {
                    return false;
                }
                int64_t gather_axis = gather_base->get_axis();

                // Gather with rank-1 indices preserves rank, so an axis index on the output maps
                // 1:1 to the same axis on the input. Gather with scalar (rank-0) indices - e.g. what
                // aten::select lowers to - instead removes the gathered axis entirely, shifting every
                // later input axis by one relative to the output. Other indices ranks change the
                // output rank in ways this rule doesn't reason about; bail out for those.
                const auto& indices_rank = gather_node->get_input_partial_shape(1).rank();
                if (indices_rank.is_dynamic() || (indices_rank.get_length() != 0 && indices_rank.get_length() != 1)) {
                    return false;
                }
                // With batch_dims > 0, the leading batch_dims axes of indices don't contribute
                // extra output axes (they're shared with data), so rank-1 indices with
                // batch_dims == indices_rank behave like scalar indices for this rule's purposes.
                // Unreachable today since indices_rank is already restricted to {0,1} above (so
                // batch_dims can only be 0 or == indices_rank); kept as a guard against future changes.
                const int64_t batch_dims = gather_base->get_batch_dims();
                if (batch_dims != 0 && batch_dims != indices_rank.get_length()) {
                    return false;
                }
                const bool gather_removes_axis = (indices_rank.get_length() - batch_dims == 0);

                // Normalize axes
                const auto& gather_input_shape = gather_node->get_input_shape(0);
                gather_axis = static_cast<int64_t>(
                    ov::util::normalize_axis(gather_axis, static_cast<int64_t>(gather_input_shape.size())));
                slice_axis = static_cast<int64_t>(
                    ov::util::normalize_axis(slice_axis, static_cast<int64_t>(slice_node->get_input_shape(0).size())));

                // Map the sliced axis (expressed on the Gather's output) to the corresponding axis
                // on the Gather's input. When indices is scalar, output axes at or after gather_axis
                // sit one position further right on the (higher-rank) input.
                int64_t input_slice_axis =
                    (gather_removes_axis && slice_axis >= gather_axis) ? slice_axis + 1 : slice_axis;

                // Check if Slice and Gather operate on different axes.
                if (input_slice_axis == gather_axis) {
                    return false;  // Cannot safely propagate - axes conflict
                }

                // Slice(Gather(X)) -> Gather(Slice(X))
                // Create new Slice on the Gather input, using the axis-mapped position.
                int64_t start = 0, stop = 0, step = 0;
                if (!get_slice_axis_params(slice_node, slice_axis, start, stop, step)) {
                    return false;
                }
                auto new_slice =
                    create_slice_with_params(gather_node->input_value(0), input_slice_axis, start, stop, step);

                // Create new Gather with sliced input
                auto new_gather = gather_node->clone_with_new_inputs(
                    {new_slice, gather_node->input_value(1), gather_node->input_value(2)});
                new_gather->set_friendly_name(gather_node->get_friendly_name());
                new_gather->validate_and_infer_types();

                ov::replace_node(slice_node, new_gather);
                return true;
            }));
    }
};

// ---------------------------------------------------------------------------
// R18 – Merge consecutive Slices
// Pattern: Slice(Slice(X))
// Result: Single Slice with merged parameters
// ---------------------------------------------------------------------------
class MergeConsecutiveSlices : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MergeConsecutiveSlices");

    MergeConsecutiveSlices() {
        auto data = any_input();
        auto slice1 = wrap_type<ov::op::v8::Slice>({data, any_input(), any_input(), any_input(), any_input()});
        auto slice2 = wrap_type<ov::op::v8::Slice>({slice1, any_input(), any_input(), any_input(), any_input()});

        register_matcher(
            std::make_shared<Matcher>(slice2, "MergeConsecutiveSlices"),
            with_debug_trace("MergeConsecutiveSlices", [=](Matcher& m) {
                auto& map = m.get_pattern_value_map();
                auto child_slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice2).get_node_shared_ptr());
                auto parent_slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(map.at(slice1).get_node_shared_ptr());

                if (!child_slice || !parent_slice) {
                    return false;
                }

                // Check single consumer for parent slice
                if (!single_consumer(parent_slice)) {
                    return false;
                }

                // Get parameters from both slices (axes already normalized to their own input rank)
                std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> parent_params, child_params;
                if (!get_slice_all_axis_params(parent_slice, parent_params) ||
                    !get_slice_all_axis_params(child_slice, child_params)) {
                    return false;
                }

                // Build merged parameters: start with parent slice params, then merge in child's
                std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> merged_params = parent_params;
                for (const auto& [axis, params] : child_params) {
                    if (merged_params.count(axis)) {
                        // Same axis - need to compose the slicing operations
                        // This is complex, for now just skip this case
                        return false;
                    }
                    merged_params[axis] = params;
                }

                // Build merged constant vectors
                std::vector<int64_t> merged_axes;
                std::vector<int64_t> merged_start;
                std::vector<int64_t> merged_stop;
                std::vector<int64_t> merged_step;

                for (const auto& [axis, params] : merged_params) {
                    merged_axes.push_back(axis);
                    merged_start.push_back(std::get<0>(params));
                    merged_stop.push_back(std::get<1>(params));
                    merged_step.push_back(std::get<2>(params));
                }

                // Create merged slice
                auto merged_slice = create_slice_with_params(parent_slice->input_value(0),
                                                             merged_axes,
                                                             merged_start,
                                                             merged_stop,
                                                             merged_step);
                merged_slice->set_friendly_name(child_slice->get_friendly_name());

                ov::replace_node(child_slice, merged_slice);
                return true;
            }));
    }
};

// Shared by R19/R20 below: given a node with multiple Slice consumers, factor out the axes that
// all consumers slice identically into one common Slice on `parent_node`'s output, leaving each
// original consumer with only its residual (non-common) axes. Returns false if the pattern
// doesn't apply (e.g. non-Slice or non-reducing-Slice consumer, no common axes).
static bool extract_common_slice_before_fanout(const std::shared_ptr<ov::Node>& parent_node) {
    // A prior firing of this rule leaves the old per-consumer Slice nodes attached to
    // parent_node's input edge (replace_node() only rewires their own consumers, not their own
    // inputs); get_live_consumers() filters those stale edges out, or this rule would refire on
    // them forever.
    auto all_consumers = get_live_consumers(parent_node);
    if (all_consumers.size() < 2) {
        return false;  // Need at least 2 live consumers
    }

    // Verify ALL consumers are reducing Slice nodes (multi-axis Slices supported)
    std::vector<std::shared_ptr<ov::op::v8::Slice>> slice_consumers;
    for (const auto& input : all_consumers) {
        auto slice = std::dynamic_pointer_cast<ov::op::v8::Slice>(input.get_node()->shared_from_this());
        if (!slice || !is_reducing_slice(slice)) {
            return false;  // Has non-Slice or non-reducing Slice consumer, skip optimization
        }
        slice_consumers.push_back(slice);
    }

    // Extract each consumer's own axis -> (start, stop, step) mapping
    std::vector<std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>>> slice_axis_params;
    for (const auto& slice : slice_consumers) {
        std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>> axis_map;
        if (!get_slice_all_axis_params(slice, axis_map)) {
            return false;
        }
        slice_axis_params.push_back(axis_map);
    }

    // Find common axes: axes where ALL slices have IDENTICAL parameters
    auto common_axes = find_common_slice_axes(slice_axis_params);
    if (common_axes.empty()) {
        return false;
    }

    // Create a common Slice right after parent_node (on its output). For Transpose specifically,
    // no need to remap axes through the permutation here: PropagateSliceThroughTranspose already
    // does that and will push this Slice upstream through Transpose on a later iteration.
    std::shared_ptr<ov::Node> new_node = parent_node;
    for (const auto& [axis, params] : common_axes) {
        auto [start, stop, step] = params;
        auto new_slice = create_slice_with_params(new_node, axis, start, stop, step);
        new_slice->set_friendly_name(parent_node->get_friendly_name() + "_common_slice_ax" + std::to_string(axis));
        new_node = new_slice;
    }

    // For each original Slice, create residual Slice (non-common axes only)
    for (size_t idx = 0; idx < slice_consumers.size(); ++idx) {
        const auto& original_slice = slice_consumers[idx];
        const auto& orig_axes_params = slice_axis_params[idx];

        std::vector<int64_t> residual_axes, residual_start, residual_stop, residual_step;
        for (const auto& [axis, params] : orig_axes_params) {
            if (common_axes.find(axis) == common_axes.end()) {
                residual_axes.push_back(axis);
                residual_start.push_back(std::get<0>(params));
                residual_stop.push_back(std::get<1>(params));
                residual_step.push_back(std::get<2>(params));
            }
        }

        if (residual_axes.empty()) {
            // No residual slice needed, connect directly to the common Slice
            ov::replace_node(original_slice, new_node);
        } else {
            auto residual_slice =
                create_slice_with_params(new_node, residual_axes, residual_start, residual_stop, residual_step);
            residual_slice->set_friendly_name(original_slice->get_friendly_name());
            ov::replace_node(original_slice, residual_slice);
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// R19/R20 – Extract common slice axes before a fanout point (Transpose or Multiply, for now)
// when multiple Slices consume it.
//
// Pattern visualization (Transpose):
//   BEFORE:
//     Input[1,1024,2048]
//         |
//     Transpose(perm=[0,2,1])  // Swap axes 1 and 2
//         |
//     [1,2048,1024]
//         |
//      +--+--+
//      |     |
//   Slice1  Slice2
//   (axis=1: 0:512) (axis=1: 0:1024)
//      |     |
//   [1,512,1024] [1,1024,1024]
//
//   Common axis: axis=1 sliced in both (to different ranges) -> common range 0:512
//
//   AFTER:
//     Input[1,1024,2048]
//         |
//     Transpose(perm=[0,2,1])
//         |
//     [1,2048,1024]
//         |
//     Slice(axis=1: 0:512)  // Extract common slice right after Transpose
//         |
//     [1,512,1024]
//         |
//      +--+--+
//      |     |
//   Slice1' Slice2'
//   (no-op) (axis=1: 512:1024) - residual slice
//      |     |
//   [1,512,1024] [1,1024,1024]
//
// Pattern visualization (Binary):
//   BEFORE:
//     Binary(A, B)[1,1024,8,512]
//         |
//      +--+--+
//      |  |  |
//   Slice1 Slice2 Slice3
//   axis=1: 0:1  axis=1: 0:1, axis=3: 0:256  axis=1: 0:1, axis=3: 256:512
//      |     |      |
//   [1,1,8,512] [1,1,8,256] [1,1,8,256]
//
//   Common axis: axis=1 (all slices do 0:1)
//   Slice2 and Slice3 also slice on axis=3 (different ranges)
//
//   AFTER:
//     Binary(A, B)[1,1024,8,512]
//         |
//     Slice(axis=1: 0:1)  // Extract common slice axis
//         |
//     [1,1,8,512]
//         |
//      +--+--+
//      |  |  |
//   Direct Slice2' Slice3'
//   no-op  axis=3: 0:256  axis=3: 256:512
//      |     |      |
//   [1,1,8,512] [1,1,8,256] [1,1,8,256]
//
// Pattern: <Transpose|Multiply|Slice> -> [Slice1, Slice2, ...] with some common slice axes
// Result: <Transpose|Multiply|Slice> -> Slice(common axes) -> [new_Slice1, new_Slice2, ...] (residual axes)
// ---------------------------------------------------------------------------
class ExtractCommonSliceBeforeFanout : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ExtractCommonSliceBeforeFanout");

    ExtractCommonSliceBeforeFanout() {
        auto fanout = wrap_type<ov::op::v1::Transpose, ov::op::v1::Multiply, ov::op::v8::Slice>();

        register_matcher(std::make_shared<Matcher>(fanout, "ExtractCommonSliceBeforeFanout"),
                         with_debug_trace("ExtractCommonSliceBeforeFanout", [=](Matcher& m) {
                             return extract_common_slice_before_fanout(m.get_match_root());
                         }));
    }
};

}  // anonymous namespace

// ---------------------------------------------------------------------------
// Pass entry point
// ---------------------------------------------------------------------------
namespace ov::npuw {

bool PropagateSliceUp::run_on_model(const std::shared_ptr<ov::Model>& model) {
    bool overall_changed = false;
    bool iter_changed = true;
    int iteration = 0;
    const int max_iterations = 5000;  // Safety limit to prevent infinite loops

    // Iterative propagation until convergence (similar to SequenceIfReplacer)
    // GraphRewrite.run_on_model() returns true when any matcher succeeds
    while (iter_changed && iteration < max_iterations) {
        LOG_DEBUG("PropagateSliceUp: iteration " << iteration);
        iteration++;

        ov::pass::GraphRewrite rewrite;
        rewrite.add_matcher<RemoveNoOpSlice>();  // Simplify graph structure first
        rewrite.add_matcher<PropagateSliceThroughUnary>();
        rewrite.add_matcher<PropagateSliceThroughBinary>();
        rewrite.add_matcher<PropagateSliceThroughReduce>();
        rewrite.add_matcher<PropagateSliceThroughSDPA>();
        rewrite.add_matcher<PropagateSliceThroughMatMul>();
        rewrite.add_matcher<PropagateSliceThroughTileReshape>();
        rewrite.add_matcher<PropagateSliceThroughUnsqueeze>();
        rewrite.add_matcher<PropagateSliceThroughScatterElementsUpdate>();
        rewrite.add_matcher<PropagateSliceThroughBroadcast>();
        rewrite.add_matcher<PropagateSliceThroughTopK>();
        rewrite.add_matcher<PropagateSliceThroughSoftmax>();
        rewrite.add_matcher<PropagateSliceThroughConcat>();
        rewrite.add_matcher<PropagateSliceThroughGather>();
        rewrite.add_matcher<PropagateSliceThroughReshape>();
        rewrite.add_matcher<ExtractCommonSliceBeforeFanout>();
        rewrite.add_matcher<PropagateSliceThroughTranspose>();
        rewrite.add_matcher<PropagateSliceThroughVariadicSplit>();
        rewrite.add_matcher<MergeDuplicateSlices>();
        rewrite.add_matcher<MergeConsecutiveSlices>();

        iter_changed = rewrite.run_on_model(model);
        overall_changed |= iter_changed;
    }

    if (iteration >= max_iterations) {
        LOG_WARN("PropagateSliceUp: reached maximum iterations (" << max_iterations
                                                                  << "), stopping to prevent infinite loop");
    }

    try {
        model->validate_nodes_and_infer_types();
    } catch (const std::exception& e) {
        LOG_ERROR("PropagateSliceUp: model became invalid: " << e.what());
        throw;
    }

    return overall_changed;
}

bool PropagateLogitsGatherUp::run_on_model(const std::shared_ptr<ov::Model>& model) {
    bool overall_changed = false;
    bool iteration_changed = true;
    int iteration = 0;
    constexpr int max_iterations = 5000;

    while (iteration_changed && iteration < max_iterations) {
        ++iteration;
        ov::pass::GraphRewrite rewrite;
        rewrite.add_matcher<PropagateLogitsGatherThroughUnary>();
        rewrite.add_matcher<PropagateLogitsGatherThroughBinary>();
        rewrite.add_matcher<PropagateLogitsGatherThroughReduce>();
        rewrite.add_matcher<PropagateLogitsGatherThroughMatMul>();
        rewrite.add_matcher<PropagateLogitsGatherThroughTranspose>();
        rewrite.add_matcher<PropagateLogitsGatherThroughConcat>();
        rewrite.add_matcher<PropagateLogitsGatherThroughSDPA>();

        iteration_changed = rewrite.run_on_model(model);
        overall_changed |= iteration_changed;
    }

    if (iteration >= max_iterations) {
        LOG_WARN("PropagateLogitsGatherUp: reached maximum iterations (" << max_iterations
                                                                         << "), stopping to prevent infinite loop");
    }

    return overall_changed;
}

}  // namespace ov::npuw
