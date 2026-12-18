// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pre_compute.hpp"

#include <algorithm>
#include <limits>
#include <unordered_set>

#include "../../logging.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"

namespace opp = ov::pass::pattern;
namespace pre_compute = ov::npuw::patterns::pre_compute;

namespace {
static ov::NodeVector calculate_freq(const std::shared_ptr<ov::Node> short_factor_node,
                                     const std::shared_ptr<ov::Node> long_factor_node,
                                     const std::shared_ptr<ov::Node> multiply_node,
                                     const std::shared_ptr<ov::Node> power_node) {
    const auto short_factor = ov::as_type_ptr<ov::op::v0::Constant>(short_factor_node)->cast_vector<float>();
    const auto long_factor = ov::as_type_ptr<ov::op::v0::Constant>(long_factor_node)->cast_vector<float>();
    const auto multiply_const = ov::as_type_ptr<ov::op::v0::Constant>(multiply_node)->cast_vector<float>();
    const auto power_const = ov::as_type_ptr<ov::op::v0::Constant>(power_node)->cast_vector<float>();
    auto factor_size = short_factor.size();

    OPENVINO_ASSERT(short_factor.size() == multiply_const.size() && long_factor.size() == multiply_const.size(),
                    "Invalid constants for LongRopePatternPhi_v5, expected same size for short_factor, long_factor "
                    "and multiply_const");
    OPENVINO_ASSERT(power_const.size() == 1,
                    "Invalid constants for LongRopePatternPhi_v5, expected single value for power_const");

    std::vector<float> freq(factor_size, 0.0f);
    std::vector<float> freq_long(factor_size, 0.0f);
    for (size_t i = 0; i < factor_size; i++) {
        freq[i] = std::pow(short_factor[i] * multiply_const[i], power_const[0]);
        freq_long[i] = std::pow(long_factor[i] * multiply_const[i], power_const[0]);
    }

    auto inv_freq = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape({factor_size}), freq);
    auto inv_freq_long = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape({factor_size}), freq_long);

    return {inv_freq, inv_freq_long};
}

bool is_valid_longrope_matmul(const std::shared_ptr<ov::Node>& input) {
    auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(input);
    if (!matmul || matmul->get_input_size() != 2) {
        return false;
    }
    if (ov::is_type<ov::op::v3::Broadcast>(matmul->input_value(0).get_node())) {
        return true;
    }
    // Without Broadcast, only untransposed [1, N, 1] frequencies are supported.
    const auto& shape = matmul->get_input_partial_shape(0);
    return !matmul->get_transpose_a() && shape.is_static() && shape.rank() == 3 && shape[0] == 1 && shape[2] == 1;
}

bool is_valid_longrope_frequency_concat(const std::shared_ptr<ov::Node>& input) {
    auto concat = ov::as_type_ptr<ov::op::v0::Concat>(input);
    if (!concat || concat->get_input_size() == 0) {
        return false;
    }
    auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(concat->input_value(0).get_node_shared_ptr());
    if (!transpose || transpose->get_input_size() != 2) {
        return false;
    }
    auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(transpose->input_value(0).get_node_shared_ptr());
    if (!matmul || matmul->get_input_size() != 2) {
        return false;
    }
    if (ov::is_type<ov::op::v3::Broadcast>(matmul->input_value(0).get_node())) {
        return true;
    }
    if (concat->get_input_size() != 2 || concat->input_value(0) != concat->input_value(1)) {
        return false;
    }
    const auto rank = concat->get_output_partial_shape(0).rank();
    if (rank.is_dynamic()) {
        return false;
    }
    auto axis = concat->get_axis();
    if (axis < 0) {
        axis += rank.get_length();
    }
    return axis == rank.get_length() - 1;
}

// The host reads the position_ids Parameter directly, so a Reshape must keep its shape.
bool is_identity_reshape(const std::shared_ptr<ov::Node>& node) {
    const auto& input_shape = node->get_input_partial_shape(0);
    return input_shape.is_static() && input_shape == node->get_output_partial_shape(0);
}

// RopeHostInputs replaces Sin/Cos by [1, S, D] host inputs; other pattern users accept any shape.
opp::op::Predicate host_rows_predicate(pre_compute::RowShape row_shape) {
    return row_shape == pre_compute::RowShape::StaticHost ? opp::has_static_shape() && opp::shape_matches("1, S, ?")
                                                          : opp::op::Predicate();
}

opp::op::Predicate frequency_count_predicate(pre_compute::RowShape row_shape) {
    if (row_shape == pre_compute::RowShape::Any) {
        return {};
    }
    return opp::op::Predicate(
        [](opp::PatternSymbolMap& symbols, const ov::Output<ov::Node>& output) {
            // "n" is bound by the Transpose predicate, which the matcher checks before the frequency Constant.
            const auto n = symbols.find("n");
            return n != symbols.end() && n->second.is_integer() &&
                   ov::shape_size(output.get_shape()) == static_cast<size_t>(n->second.i());
        },
        "frequency_count_equals_n");
}

opp::op::Predicate frequency_shape_predicate(pre_compute::RowShape row_shape) {
    return row_shape == pre_compute::RowShape::StaticHost ? opp::has_static_shape() && opp::shape_matches("1, S, n")
                                                          : opp::op::Predicate();
}

// Only torch.cat([freqs, freqs], dim=-1) duplicates the frequencies. Another Concat (e.g. zero
// padding for partial-rotary models) would make the second half of each row wrong.
bool is_duplicating_concat(const ov::Output<ov::Node>& output) {
    const auto* concat = output.get_node();
    return concat->get_input_size() == 2 && concat->input_value(0) == concat->input_value(1);
}

// Host rows duplicate the frequencies along the row (last) axis.
bool is_row_duplicating_concat(const ov::Output<ov::Node>& output) {
    if (!is_duplicating_concat(output)) {
        return false;
    }
    const auto rank = output.get_partial_shape().rank();
    if (rank.is_dynamic()) {
        return false;
    }
    const auto axis = ov::as_type_ptr<ov::op::v0::Concat>(output.get_node_shared_ptr())->get_axis();
    return axis == -1 || axis == rank.get_length() - 1;
}

// When the optional Broadcast is bypassed, inv_freq is used as-is, so an extra non-singleton dim
// (e.g. a real batch dim) would be flattened into the frequency axis. Accept only one such dim.
bool has_supported_freq_input(const ov::Output<ov::Node>& matmul) {
    const auto freq = matmul.get_node()->input_value(0);
    if (ov::is_type<ov::op::v3::Broadcast>(freq.get_node())) {
        return true;
    }
    const auto& shape = freq.get_partial_shape();
    if (shape.is_dynamic()) {
        return false;
    }
    const auto& dims = shape.to_shape();
    return std::count_if(dims.begin(), dims.end(), [](size_t dim) {
               return dim != 1;
           }) <= 1;
}

bool replaceSinCosByInputs(const std::shared_ptr<ov::Model>& model,
                           const pre_compute::RopePatternDesc* rpe,
                           ov::npuw::rope::CosSinSpec spec,
                           ov::npuw::rope::ModelRope& rope,
                           std::unordered_map<size_t, ov::ParameterVector>& inputs,
                           std::vector<std::shared_ptr<ov::Node>>& shape_concats) {
    const auto& shape = rpe->matched_sin->get_output_partial_shape(0);
    if (rpe->matched_position_ids->output(0).get_names().empty()) {
        rpe->matched_position_ids->output(0).set_names({rpe->matched_position_ids->get_friendly_name()});
    }
    spec.position_ids_input = rpe->matched_position_ids->output(0).get_any_name();
    const auto idx = rope.find_or_add(std::move(spec));
    const auto& registered = rope.specs().at(idx);
    auto& pair = inputs[idx];
    if (pair.empty()) {
        for (const auto& name : {registered.cos_input, registered.sin_input}) {
            for (const auto& existing : model->get_parameters()) {
                OPENVINO_ASSERT(!existing->output(0).get_names().count(name),
                                "RopeHostInputs: generated input name is already in use: ",
                                name);
            }
            auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
            param->set_friendly_name(name);
            param->output(0).set_names({name});
            pair.push_back(param);
        }
        model->add_parameters(pair);
    }
    OPENVINO_ASSERT(pair[0]->get_partial_shape() == shape && pair[1]->get_partial_shape() == shape,
                    "RopeHostInputs: content-equal RoPE matches in one stage must have equal shapes");
    auto replace = [&](const std::shared_ptr<ov::Node>& trig, const std::shared_ptr<ov::op::v0::Parameter>& param) {
        std::shared_ptr<ov::Node> output = param;
        if (trig->get_element_type() != ov::element::f16) {
            output = std::make_shared<ov::op::v0::Convert>(param, trig->get_element_type());
        }
        // The last replacement node takes the original name; the input keeps its generated tensor name.
        output->set_friendly_name(trig->get_friendly_name());
        ov::copy_runtime_info(trig, {param, output});
        ov::replace_node(trig, output);
    };
    replace(rpe->matched_cos, pair[0]);
    replace(rpe->matched_sin, pair[1]);

    if (rpe->matched_concat) {
        shape_concats.push_back(rpe->matched_concat);
    }
    return true;
}

// After the replacement, the Broadcast shape chain (ShapeOf->Gather->Concat) can be dead, but its live
// Gather still lists the Concat as a reader. The partitioner counts such readers and adds Results with no
// consumer. Remove that reader only for a Concat that no Result or sink reaches: the chain can be shared
// with a block that was not rewritten.
void dropDeadShapeConcatReaders(const std::shared_ptr<ov::Model>& model,
                                const std::vector<std::shared_ptr<ov::Node>>& shape_concats) {
    if (shape_concats.empty()) {
        return;
    }
    const auto ops = model->get_ordered_ops();
    const std::unordered_set<ov::Node*> live = [&] {
        std::unordered_set<ov::Node*> nodes;
        for (const auto& op : ops) {
            nodes.insert(op.get());
        }
        return nodes;
    }();
    for (const auto& concat : shape_concats) {
        if (!live.count(concat.get())) {
            auto gather_input_to_concat = concat->input(0);
            gather_input_to_concat.get_source_output().remove_target_input(gather_input_to_concat);
        }
    }
}

}  // namespace

ov::npuw::patterns::pre_compute::RopePatternLLama2::RopePatternLLama2(RowShape row_shape) : matcher("sin-cos-matcher") {
    auto shape_of = opp::wrap_type<ov::op::v3::ShapeOf>({opp::any_input()});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({shape_of, opp::any_input(), opp::any_input()});
    auto concat_1 = opp::wrap_type<ov::op::v0::Concat>({gather, opp::any_input(), opp::any_input()});
    // here we can seen inverse frequencies as a parameter or constant depending on partitioner passes
    auto inv_freq = opp::wrap_type<ov::op::v0::Constant>(frequency_count_predicate(row_shape));
    auto inv_freq_convert = opp::optional<ov::op::v0::Convert>({inv_freq->output(0)});
    // Normally inv_freq is dynamically broadcast to the position_ids-derived shape via a
    // ShapeOf->Gather->Concat->Broadcast chain. Some models (e.g. Qwen3) export this already
    // folded into a plain (already-broadcast-shaped) Constant/Convert with no live Broadcast op -
    // make the Broadcast optional so the matcher still finds the pattern in that case (falls
    // back to matching inv_freq_convert's output directly, see Optional's "match by 1st input").
    auto broadcast = opp::optional<ov::op::v3::Broadcast>({inv_freq_convert, concat_1});
    auto position_ids = opp::wrap_type<ov::op::v0::Parameter>();
    auto position_reshape =
        opp::optional<ov::op::v1::Reshape>({position_ids, opp::wrap_type<ov::op::v0::Constant>()},
                                           opp::op::Predicate(is_identity_reshape, "is_identity_reshape"));
    auto unsqueeze = opp::wrap_type<ov::op::v0::Unsqueeze>({position_reshape, opp::wrap_type<ov::op::v0::Constant>()});
    auto convert = opp::wrap_type<ov::op::v0::Convert>({unsqueeze});
    auto matmul =
        opp::wrap_type<ov::op::v0::MatMul>({broadcast, convert},
                                           opp::op::Predicate(has_supported_freq_input, "has_supported_freq_input"));
    auto order = row_shape == RowShape::StaticHost ? opp::wrap_type<ov::op::v0::Constant>(opp::value_matches("0, 2, 1"))
                                                   : opp::any_input();
    auto transpose = opp::wrap_type<ov::op::v1::Transpose>({matmul, order}, frequency_shape_predicate(row_shape));
    // Optional Concat between Transpose and Sin/Cos: present in LLama2-style RoPE
    // (torch.cat([freqs, freqs], dim=-1)), absent in GPT-style RoPE (inv_freq shape [1, n, 1]).
    auto concat_2 = opp::optional<ov::op::v0::Concat>(
        {transpose->output(0), opp::any_input()},
        row_shape == RowShape::StaticHost ? opp::op::Predicate(is_row_duplicating_concat, "is_row_duplicating_concat")
                                          : opp::op::Predicate(is_duplicating_concat, "is_duplicating_concat"));
    auto output_sin = opp::wrap_type<ov::op::v0::Sin>({concat_2}, host_rows_predicate(row_shape));
    auto output_cos = opp::wrap_type<ov::op::v0::Cos>({concat_2}, host_rows_predicate(row_shape));

    bind_match = [=, this](const auto& map_sin, const auto& map_cos) {
        this->matched_position_ids = map_sin.at(position_ids).get_node_shared_ptr();
        this->matched_concat = nullptr;
        // concat_1 only participates in the match when the Broadcast node is actually present -
        // when it was folded away (see comment above `broadcast`), concat_1 is left unmatched.
        if (const auto it = map_sin.find(concat_1); it != map_sin.end()) {
            this->matched_concat = it->second.get_node_shared_ptr();
        }
        this->matched_inv_freq = map_sin.at(inv_freq).get_node_shared_ptr();
        this->matched_cos = map_cos.at(output_cos).get_node_shared_ptr();
        this->matched_sin = map_sin.at(output_sin).get_node_shared_ptr();

        // Determine if freq duplication was applied by inspecting the actual graph:
        // sin's direct input is Concat (LLama2-style) or Transpose (GPT-style, no dup).
        auto sin_input = this->matched_sin->input_value(0).get_node_shared_ptr();
        this->duplicate_freqs = ov::is_type<ov::op::v0::Concat>(sin_input);

        LOG_VERB("Rope found : sin=" << matched_sin->get_name() << ", cos=" << matched_cos->get_name()
                                     << " (duplicate_freqs=" << duplicate_freqs << ")");
    };

    matcher.register_patterns({output_sin, output_cos}, make_matcher_callback(output_sin, output_cos));
}

ov::npuw::patterns::pre_compute::LongRopePatternPhi::LongRopePatternPhi(RowShape row_shape)
    : matcher("sin-cos-matcher") {
    auto MakeConstant = []() {
        return opp::wrap_type<ov::op::v0::Constant>();
    };

    auto make_select_pattern = [&](const std::shared_ptr<ov::Node>& position_ids,
                                   const std::shared_ptr<ov::Node>& inv_freq_short,
                                   const std::shared_ptr<ov::Node>& inv_freq_long) {
        auto red_max = opp::wrap_type<ov::op::v1::ReduceMax>({position_ids, MakeConstant()});
        auto cond_offset = MakeConstant();
        auto add = opp::wrap_type<ov::op::v1::Add>({red_max, cond_offset});
        auto context_limit = MakeConstant();
        // max(position_ids) + 1 <= original_max_position_embeddings
        auto leq = opp::wrap_type<ov::op::v1::LessEqual>({add, context_limit});

        auto inv_freq_short_conv = opp::optional<ov::op::v0::Convert>({inv_freq_short->output(0)});
        auto inv_freq_long_conv = opp::optional<ov::op::v0::Convert>({inv_freq_long->output(0)});

        // max(position_ids) + 1 <= original_max_position_embeddings ? short_factor : long_factor;
        auto select = opp::wrap_type<ov::op::v1::Select>({leq, inv_freq_short_conv, inv_freq_long_conv});
        auto unsqueeze = opp::optional<ov::op::v0::Unsqueeze>({select, MakeConstant()});
        auto unsqueeze_1 = opp::optional<ov::op::v0::Unsqueeze>({unsqueeze, MakeConstant()});

        return std::make_tuple(unsqueeze_1, leq, red_max, context_limit, cond_offset);
    };

    auto position_ids = opp::wrap_type<ov::op::v0::Parameter>();

    auto inv_freq_short = opp::wrap_type<ov::op::v0::Constant>(frequency_count_predicate(row_shape));
    auto inv_freq_long = opp::wrap_type<ov::op::v0::Constant>(frequency_count_predicate(row_shape));

    auto select_cond_max_pos_id = make_select_pattern(position_ids, inv_freq_short, inv_freq_long);
    auto select = std::get<0>(select_cond_max_pos_id);
    auto cond = std::get<1>(select_cond_max_pos_id);
    auto max_pos_id = std::get<2>(select_cond_max_pos_id);
    auto context_limit = std::get<3>(select_cond_max_pos_id);
    auto cond_offset = std::get<4>(select_cond_max_pos_id);

    auto shape_of = opp::wrap_type<ov::op::v3::ShapeOf>({opp::any_input()});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({shape_of, opp::any_input(), opp::any_input()});
    auto concat_1 = opp::wrap_type<ov::op::v0::Concat>({gather, opp::any_input(), opp::any_input()});
    // here we can seen inverse frequencies as a parameter or constant depending on partitioner passes
    auto broadcast = opp::optional<ov::op::v3::Broadcast>({select, concat_1});
    auto unsqueeze = opp::wrap_type<ov::op::v0::Unsqueeze>({position_ids, MakeConstant()});
    auto convert = opp::wrap_type<ov::op::v0::Convert>({unsqueeze});
    auto matmul =
        opp::wrap_type<ov::op::v0::MatMul>({broadcast, convert},
                                           opp::op::Predicate(is_valid_longrope_matmul, "is_valid_longrope_matmul"));
    auto transpose = opp::wrap_type<ov::op::v1::Transpose>(
        {matmul, opp::wrap_type<ov::op::v0::Constant>(opp::value_matches("0, 2, 1"))},
        frequency_shape_predicate(row_shape));
    auto concat_2 = opp::wrap_type<ov::op::v0::Concat>(
        {transpose, opp::any_input()},
        row_shape == RowShape::StaticHost
            ? opp::op::Predicate(is_row_duplicating_concat, "is_row_duplicating_concat")
            : opp::op::Predicate(is_valid_longrope_frequency_concat, "is_valid_longrope_frequency_concat"));
    auto output_sin = opp::wrap_type<ov::op::v0::Sin>({concat_2}, host_rows_predicate(row_shape));
    auto output_cos = opp::wrap_type<ov::op::v0::Cos>({concat_2}, host_rows_predicate(row_shape));

    bind_match = [=, this](const auto& map_sin, const auto& map_cos) {
        this->matched_position_ids = map_sin.at(position_ids).get_node_shared_ptr();
        this->matched_concat = nullptr;
        if (const auto it = map_sin.find(concat_1); it != map_sin.end()) {
            this->matched_concat = it->second.get_node_shared_ptr();
        }
        this->matched_inv_freq = map_sin.at(inv_freq_short).get_node_shared_ptr();
        this->matched_inv_freq_long = map_sin.at(inv_freq_long).get_node_shared_ptr();
        this->matched_context_limit = map_sin.at(context_limit).get_node_shared_ptr();
        this->matched_cond_offset = map_sin.at(cond_offset).get_node_shared_ptr();
        this->matched_cond = map_sin.at(cond).get_node_shared_ptr();
        this->max_pos_id = map_sin.at(max_pos_id).get_node_shared_ptr();

        this->matched_cos = map_cos.at(output_cos).get_node_shared_ptr();
        this->matched_sin = map_sin.at(output_sin).get_node_shared_ptr();

        LOG_VERB("Rope found : sin=" << matched_sin->get_name() << ", cos=" << matched_cos->get_name());
    };

    matcher.register_patterns({output_sin, output_cos}, make_matcher_callback(output_sin, output_cos));
}

ov::npuw::patterns::pre_compute::LongRopePatternPhi_v5::LongRopePatternPhi_v5(RowShape row_shape)
    : matcher("sin-cos-matcher") {
    auto MakeConstant = []() {
        return opp::wrap_type<ov::op::v0::Constant>();
    };

    auto make_select_pattern = [&](const std::shared_ptr<ov::Node>& position_ids,
                                   const std::shared_ptr<ov::Node>& short_factor,
                                   const std::shared_ptr<ov::Node>& long_factor,
                                   const std::shared_ptr<ov::Node>& multiply_const,
                                   const std::shared_ptr<ov::Node>& power_const) {
        auto red_max = opp::wrap_type<ov::op::v1::ReduceMax>({position_ids, MakeConstant()});
        auto cond_offset = MakeConstant();
        auto add = opp::wrap_type<ov::op::v1::Add>({red_max, cond_offset});
        auto context_limit = MakeConstant();
        // max(position_ids) + 1 > original_max_position_embeddings
        auto greater = opp::wrap_type<ov::op::v1::Greater>({add, context_limit});

        auto short_factor_conv = opp::optional<ov::op::v0::Convert>({short_factor->output(0)});
        auto long_factor_conv = opp::optional<ov::op::v0::Convert>({long_factor->output(0)});

        // max(position_ids) + 1 > original_max_position_embeddings ? long_factor : short_factor;
        auto select = opp::wrap_type<ov::op::v1::Select>({greater, long_factor_conv, short_factor_conv});
        auto multiply = opp::wrap_type<ov::op::v1::Multiply>({select, multiply_const});
        auto power = opp::wrap_type<ov::op::v1::Power>({multiply, power_const});
        auto unsqueeze = opp::optional<ov::op::v0::Unsqueeze>({power, MakeConstant()});
        auto unsqueeze_1 = opp::optional<ov::op::v0::Unsqueeze>({unsqueeze, MakeConstant()});

        return std::make_tuple(unsqueeze_1, greater, red_max, context_limit, cond_offset);
    };

    auto position_ids = opp::wrap_type<ov::op::v0::Parameter>();

    auto short_factor = opp::wrap_type<ov::op::v0::Constant>(frequency_count_predicate(row_shape));
    auto long_factor = opp::wrap_type<ov::op::v0::Constant>(frequency_count_predicate(row_shape));

    auto multiply_const = MakeConstant();
    auto power_const = MakeConstant();

    auto select_cond_max_pos_id =
        make_select_pattern(position_ids, short_factor, long_factor, multiply_const, power_const);
    auto select = std::get<0>(select_cond_max_pos_id);
    auto cond = std::get<1>(select_cond_max_pos_id);
    auto max_pos_id = std::get<2>(select_cond_max_pos_id);
    auto context_limit = std::get<3>(select_cond_max_pos_id);
    auto cond_offset = std::get<4>(select_cond_max_pos_id);

    auto shape_of = opp::wrap_type<ov::op::v3::ShapeOf>({opp::any_input()});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({shape_of, opp::any_input(), opp::any_input()});
    auto concat_1 = opp::wrap_type<ov::op::v0::Concat>({gather, opp::any_input(), opp::any_input()});
    // here we can seen inverse frequencies as a parameter or constant depending on partitioner passes
    auto broadcast = opp::optional<ov::op::v3::Broadcast>({select, concat_1});
    auto unsqueeze = opp::wrap_type<ov::op::v0::Unsqueeze>({position_ids, MakeConstant()});
    auto convert = opp::wrap_type<ov::op::v0::Convert>({unsqueeze});
    auto matmul =
        opp::wrap_type<ov::op::v0::MatMul>({broadcast, convert},
                                           opp::op::Predicate(is_valid_longrope_matmul, "is_valid_longrope_matmul"));
    auto transpose = opp::wrap_type<ov::op::v1::Transpose>(
        {matmul, opp::wrap_type<ov::op::v0::Constant>(opp::value_matches("0, 2, 1"))},
        frequency_shape_predicate(row_shape));
    auto concat_2 = opp::wrap_type<ov::op::v0::Concat>(
        {transpose, opp::any_input()},
        row_shape == RowShape::StaticHost
            ? opp::op::Predicate(is_row_duplicating_concat, "is_row_duplicating_concat")
            : opp::op::Predicate(is_valid_longrope_frequency_concat, "is_valid_longrope_frequency_concat"));
    auto output_sin = opp::wrap_type<ov::op::v0::Sin>({concat_2}, host_rows_predicate(row_shape));
    auto output_cos = opp::wrap_type<ov::op::v0::Cos>({concat_2}, host_rows_predicate(row_shape));

    bind_match = [=, this](const auto& map_sin, const auto& map_cos) {
        this->matched_position_ids = map_sin.at(position_ids).get_node_shared_ptr();
        this->matched_concat = nullptr;
        if (const auto it = map_sin.find(concat_1); it != map_sin.end()) {
            this->matched_concat = it->second.get_node_shared_ptr();
        }
        this->matched_short_factor = map_sin.at(short_factor).get_node_shared_ptr();
        this->matched_long_factor = map_sin.at(long_factor).get_node_shared_ptr();
        this->matched_context_limit = map_sin.at(context_limit).get_node_shared_ptr();
        this->matched_cond_offset = map_sin.at(cond_offset).get_node_shared_ptr();
        this->matched_multiply_const = map_sin.at(multiply_const).get_node_shared_ptr();
        this->matched_power_const = map_sin.at(power_const).get_node_shared_ptr();
        this->matched_cond = map_sin.at(cond).get_node_shared_ptr();
        this->max_pos_id = map_sin.at(max_pos_id).get_node_shared_ptr();

        this->matched_cos = map_cos.at(output_cos).get_node_shared_ptr();
        this->matched_sin = map_sin.at(output_sin).get_node_shared_ptr();

        LOG_VERB("Rope found : sin=" << matched_sin->get_name() << ", cos=" << matched_cos->get_name());
    };

    matcher.register_patterns({output_sin, output_cos}, make_matcher_callback(output_sin, output_cos));
}

namespace {
// Reads the original_max_position_embeddings constant captured by a LongRoPE pattern.
uint64_t read_context_limit(const std::shared_ptr<ov::Node>& limit_node) {
    auto limit_const = ov::as_type_ptr<ov::op::v0::Constant>(limit_node);
    OPENVINO_ASSERT(limit_const, "Invalid LongRoPE match, expected constant context limit");

    const auto limit_values = limit_const->cast_vector<int64_t>();
    OPENVINO_ASSERT(limit_values.size() == 1, "Invalid LongRoPE context limit, expected a single scalar value");
    OPENVINO_ASSERT(limit_values.front() >= 0, "Invalid LongRoPE context limit, expected a non-negative value");
    return static_cast<uint64_t>(limit_values.front());
}

// The mode switch is re-evaluated on the host as max(position_ids) >= context_limit,
// which only reproduces the graph's `max(position_ids) + offset` comparison for an
// offset of exactly 1. The matchers accept any constant there, so refuse to rewrite a
// model whose offset differs rather than silently binding the wrong coefficients.
void check_cond_offset(const std::shared_ptr<ov::Node>& offset_node) {
    auto offset_const = ov::as_type_ptr<ov::op::v0::Constant>(offset_node);
    OPENVINO_ASSERT(offset_const, "Invalid LongRoPE match, expected a constant position-id offset");

    const auto offset_values = offset_const->cast_vector<int64_t>();
    OPENVINO_ASSERT(offset_values.size() == 1 && offset_values.front() == 1,
                    "Unsupported LongRoPE model: the short/long factor switch is only supported in its "
                    "max(position_ids) + 1 vs original_max_position_embeddings form");
}

template <typename PatternT>
std::optional<uint64_t> extract_context_limit(const std::shared_ptr<ov::Model>& model) {
    auto long_rope = std::make_shared<PatternT>();
    std::optional<uint64_t> context_limit;
    long_rope->transform_cb = [&]() {
        check_cond_offset(long_rope->matched_cond_offset);
        const auto matched_limit = read_context_limit(long_rope->matched_context_limit);
        if (context_limit.has_value()) {
            OPENVINO_ASSERT(context_limit.value() == matched_limit,
                            "Inconsistent LongRoPE context limits detected in the model");
        } else {
            context_limit = matched_limit;
        }
    };
    long_rope->run_on_model(model);
    return context_limit;
}
}  // namespace

std::optional<uint64_t> ov::npuw::patterns::pre_compute::extract_longrope_context_limit(
    const std::shared_ptr<ov::Model>& model) {
    if (auto limit = extract_context_limit<LongRopePatternPhi_v5>(model)) {
        return limit;
    }
    return extract_context_limit<LongRopePatternPhi>(model);
}

ov::npuw::patterns::pre_compute::RopeHostInputsMatcher::RopeHostInputsMatcher(const std::shared_ptr<ov::Model>& model,
                                                                              rope::ModelRope& rope) {
    std::unordered_map<size_t, ov::ParameterVector> inputs;
    std::vector<std::shared_ptr<ov::Node>> shape_concats;
    auto rpe = std::make_shared<RopePatternLLama2>(RowShape::StaticHost);

    rpe->transform_cb = [&]() {
        rope::CosSinSpec spec;
        spec.inv_freq = ov::as_type_ptr<ov::op::v0::Constant>(rpe->matched_inv_freq)->cast_vector<float>();
        spec.rotate_half = rpe->duplicate_freqs;
        replaceSinCosByInputs(model, rpe.get(), std::move(spec), rope, inputs, shape_concats);
    };
    rpe->run_on_model(model);

    auto make_inputs = [&](const pre_compute::RopePatternDesc* rpe_desc,
                           const std::vector<float>& inv_freq_short,
                           const std::vector<float>& inv_freq_long) {
        OPENVINO_ASSERT(inv_freq_short.size() == inv_freq_long.size(),
                        "Invalid LongRoPE match, expected same size for the short and long factors");
        rope::CosSinSpec spec;
        spec.inv_freq = inv_freq_short;
        if (inv_freq_long != inv_freq_short) {
            spec.inv_freq_long = inv_freq_long;
        }
        spec.rotate_half = true;
        replaceSinCosByInputs(model, rpe_desc, std::move(spec), rope, inputs, shape_concats);
    };

    std::unordered_map<ov::Node*, size_t> order;
    const auto ops = model->get_ordered_ops();
    for (size_t i = 0; i < ops.size(); ++i) {
        order.emplace(ops[i].get(), i);
    }
    std::vector<std::pair<size_t, std::function<void()>>> long_matches;
    auto long_rpe = std::make_shared<LongRopePatternPhi>(RowShape::StaticHost);

    long_rpe->transform_cb = [&]() {
        long_matches.emplace_back(order.at(long_rpe->matched_sin.get()), [&, match = LongRopePatternDesc(*long_rpe)]() {
            check_cond_offset(match.matched_cond_offset);
            // Unlike v5, the matched constants already are the inverse frequencies.
            make_inputs(&match,
                        ov::as_type_ptr<ov::op::v0::Constant>(match.matched_inv_freq)->cast_vector<float>(),
                        ov::as_type_ptr<ov::op::v0::Constant>(match.matched_inv_freq_long)->cast_vector<float>());
        });
    };
    long_rpe->run_on_model(model);

    auto long_rpe_v5 = std::make_shared<LongRopePatternPhi_v5>(RowShape::StaticHost);

    long_rpe_v5->transform_cb = [&]() {
        long_matches.emplace_back(order.at(long_rpe_v5->matched_sin.get()),
                                  [&, match = LongRopev5PatternDesc(*long_rpe_v5)]() {
                                      check_cond_offset(match.matched_cond_offset);
                                      const auto inv_freq = calculate_freq(match.matched_short_factor,
                                                                           match.matched_long_factor,
                                                                           match.matched_multiply_const,
                                                                           match.matched_power_const);
                                      make_inputs(
                                          &match,
                                          ov::as_type_ptr<ov::op::v0::Constant>(inv_freq[0])->cast_vector<float>(),
                                          ov::as_type_ptr<ov::op::v0::Constant>(inv_freq[1])->cast_vector<float>());
                                  });
    };
    long_rpe_v5->run_on_model(model);

    // Rewrite at most one LongRoPE match per stage, across both forms, in topological order.
    if (!long_matches.empty()) {
        std::min_element(long_matches.begin(), long_matches.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        })->second();
    }
    dropDeadShapeConcatReaders(model, shape_concats);
    model->validate_nodes_and_infer_types();
}

ov::npuw::patterns::pre_compute::RopeInverseFreq::RopeInverseFreq(
    ov::npuw::patterns::pre_compute::RopeInverseFreq::Results need_freq_consts,
    const std::shared_ptr<ov::Model>& model) {
    auto rpe = std::make_shared<ov::npuw::patterns::pre_compute::RopePatternLLama2>();

    rpe->transform_cb = [&]() {
        if (auto inverse_freq_constant = ov::as_type_ptr<ov::op::v0::Constant>(rpe->matched_inv_freq)) {
            LOG_VERB("Inverse Frequences Constant found: " << inverse_freq_constant->get_name());
            need_freq_consts.get().push_back(inverse_freq_constant);
            return true;
        }
        return false;  // root hasnt changed
    };
    rpe->run_on_model(model);
}

bool ov::npuw::patterns::pre_compute::RopeHostInputs::run_on_model(const std::shared_ptr<ov::Model>& model) {
    ov::npuw::patterns::pre_compute::RopeHostInputsMatcher rope_inputs(model, m_rope);
    return true;
}
