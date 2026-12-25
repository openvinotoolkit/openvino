// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/paged_attention/state_management_pattern.hpp"

#include <limits>
#include <optional>
#include <tuple>
#include <unordered_set>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/sdpa_util.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/paged_attention/rt_info_keys.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/utils/utils.hpp"

namespace pattern = ov::pass::pattern;
using ov::pass::pattern::any_input;
using ov::pass::pattern::Matcher;
using ov::pass::pattern::wrap_type;
using ov::pass::pattern::wrap_type_strict_index;
using ov::pass::pattern::op::Or;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v6 = ov::op::v6;
namespace v8 = ov::op::v8;
namespace v13 = ov::op::v13;
namespace v15 = ov::op::v15;
using namespace ov::pass;
using ov::OutputVector;

using ov::pass::paged_attention::K_HEAD_SIZE;
using ov::pass::paged_attention::NUM_K_HEADS;
using ov::pass::paged_attention::NUM_V_HEADS;
using ov::pass::paged_attention::PaParams;
using ov::pass::paged_attention::V_HEAD_SIZE;

static std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> general_alibi_pattern() {
    // Optional pattern to capture alibi slopes (based on pattern from bloom)
    auto general_alibi = any_input();
    auto general_sdpa_mask = wrap_type<v1::Multiply>({any_input(), general_alibi});  // apply input position_ids
    general_sdpa_mask = wrap_type<v1::Reshape>({general_sdpa_mask, any_input()});
    general_sdpa_mask = wrap_type<v1::Reshape>({general_sdpa_mask, any_input()});
    general_sdpa_mask = wrap_type<v1::Select>({any_input(), any_input(), general_sdpa_mask});
    return {general_alibi, general_sdpa_mask};
}

static std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> jais_13b_alibi_pattern() {
    auto jais_13b_alibi = any_input();
    auto alibi_opt_conv = pattern::optional<v0::Convert>(jais_13b_alibi);
    auto mirroring_abs = wrap_type<v0::Abs>({any_input()});
    auto unsqueeze = wrap_type<v0::Unsqueeze>({mirroring_abs, any_input()});
    auto broadcast = pattern::optional<ov::op::util::BroadcastBase>({unsqueeze, any_input()});
    broadcast = pattern::optional<v0::Convert>(broadcast);
    auto jais_alibi_mask = wrap_type<v1::Multiply>({alibi_opt_conv, broadcast});
    jais_alibi_mask = pattern::optional<ov::op::util::BroadcastBase>({jais_alibi_mask, any_input()});
    jais_alibi_mask = wrap_type<v0::Unsqueeze>({jais_alibi_mask, any_input()});
    jais_alibi_mask = wrap_type<v1::Add>({any_input(), jais_alibi_mask});
    return {jais_13b_alibi, jais_alibi_mask};
}

static std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> baichuan2_13b_alibi_pattern() {
    auto baichuan2_alibi = any_input();
    // this slice expected to be replaced with Slice(alibi_const, start {1, 1}, stop {2, 2}, step {1, 1}, axes{1, 2});
    auto alibi_slice_to_replace =
        wrap_type<v8::Slice>({baichuan2_alibi, any_input(), any_input(), any_input(), any_input()});
    auto alibi_path = wrap_type<v3::ShapeOf>({alibi_slice_to_replace});
    alibi_path = wrap_type<v8::Gather>({alibi_path, any_input(), any_input()});
    alibi_path = wrap_type<v0::Concat>({any_input(), any_input(), alibi_path});
    alibi_path = wrap_type<v3::Broadcast>({any_input(), alibi_path});
    alibi_path = wrap_type<v0::Convert>({alibi_path});
    alibi_path = wrap_type<v1::Multiply>({alibi_path, any_input()});
    alibi_path = wrap_type<v1::Subtract>({any_input(), alibi_path});
    alibi_path = wrap_type<v1::Select>({any_input(), any_input(), alibi_path});
    auto alibi_unsqueeze = wrap_type<v0::Unsqueeze>({alibi_slice_to_replace, any_input()});
    alibi_path = wrap_type<v1::Add>({alibi_path, alibi_unsqueeze});
    auto mul = wrap_type<v1::Multiply>({any_input(), any_input()});
    alibi_path = wrap_type<v8::Slice>({alibi_path, mul, any_input(), any_input(), any_input()});
    return {baichuan2_alibi, alibi_path};
}

static std::shared_ptr<ov::Node> handle_general_alibi(const std::shared_ptr<ov::Node>& matched_general_alibi_slopes) {
    std::shared_ptr<ov::Node> res_alibi_slopes =
        std::make_shared<v1::Reshape>(matched_general_alibi_slopes,
                                      v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                      false);
    if (res_alibi_slopes->get_element_type() != ov::element::f32) {
        res_alibi_slopes = std::make_shared<v0::Convert>(res_alibi_slopes, ov::element::f32);
    }

    return res_alibi_slopes;
}

static std::shared_ptr<ov::Node> handle_jais_13b_alibi(const std::shared_ptr<ov::Node>& matched_jais_13b_alibi_slopes) {
    // At the beginning, handling of jais13's alibi is the same as the general case
    std::shared_ptr<ov::Node> res_alibi_slopes = handle_general_alibi(matched_jais_13b_alibi_slopes);

    // For now there's no such case with Alibi slopes being not a Constant,
    // however that may change in the future. That is why the presence of
    // Abs is the main sign of the Jais-like topology, thus we need to multiply
    // by -1. If we encounter the Alibi being a constant, we may do the additional
    // checking of the values to be negative and, if it fails, we won't multiply
    // the values by -1.
    if (auto alibi_constant = ov::as_type_ptr<v0::Constant>(matched_jais_13b_alibi_slopes)) {
        auto alibi_constant_values = alibi_constant->cast_vector<float>();
        bool all_values_nagative =
            std::all_of(alibi_constant_values.begin(), alibi_constant_values.end(), [&](float value) {
                return value < 0.0;
            });

        if (all_values_nagative) {
            res_alibi_slopes =
                std::make_shared<v1::Multiply>(res_alibi_slopes,
                                               v0::Constant::create(res_alibi_slopes->get_element_type(), {}, {-1}));
        }
    } else {
        res_alibi_slopes =
            std::make_shared<v1::Multiply>(res_alibi_slopes,
                                           v0::Constant::create(res_alibi_slopes->get_element_type(), {}, {-1}));
    }

    return res_alibi_slopes;
}

static std::shared_ptr<ov::Node> handle_baichuan2_13b_alibi(
    /* >>> alibi = np.reshape(alibi, (40, 4096, 4096))
       >>> print(alibi[0][:][:])
       [['0' '-inf' '-inf' ... '-inf' '-inf' '-inf']
        ['0' '0.839844' '-inf' ... '-inf' '-inf' '-inf']
        ['0' '0.839844' '1.67969' ... '-inf' '-inf' '-inf']
        ...
        ['0' '0.839844' '1.67969' ... '3440' '-inf' '-inf']
        ['0' '0.839844' '1.67969' ... '3440' '3440' '-inf']
        ['0' '0.839844' '1.67969' ... '3440' '3440' '3440']]
       >>> print(alibi[1][:][:])
       [['0' '-inf' '-inf' ... '-inf' '-inf' '-inf']
        ['0' '0.707031' '-inf' ... '-inf' '-inf' '-inf']
        ['0' '0.707031' '1.41406' ... '-inf' '-inf' '-inf']
        ...
        ['0' '0.707031' '1.41406' ... '2896' '-inf' '-inf']
        ['0' '0.707031' '1.41406' ... '2896' '2896' '-inf']
        ['0' '0.707031' '1.41406' ... '2896' '2896' '2896']]

        etc.

        Slicing from {1, 1} to {2, 2} gives us the expected alibi slope constant to pass it to PagedAttention:
        >>> print(alibi[0][1][1])
        0.839844
        >>> print(line1[1][1][1])
        0.707031

        ALibi slopes constant's shape is [40, 4096, 4096]
        Slicing means that we take only 1 value from each 4096 x 4096 matrix here
        The resulting constant will be [40, 1, 1]
        After that we need to insert Reshape to get the expected rank = 1 (shape [40])
    */
    const std::shared_ptr<ov::Node>& matched_baichuan2_13b_alibi_slopes) {
    std::shared_ptr<ov::Node> res_alibi_slopes = matched_baichuan2_13b_alibi_slopes;

    auto start = v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 1});
    auto stop = v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 2});
    auto step = v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 1});
    auto axes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 2});
    // the Slice to extract the correct values
    res_alibi_slopes = std::make_shared<v8::Slice>(res_alibi_slopes, start, stop, step, axes);
    res_alibi_slopes = std::make_shared<v1::Reshape>(res_alibi_slopes,
                                                     v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                     false);
    if (res_alibi_slopes->get_element_type() != ov::element::f32) {
        res_alibi_slopes = std::make_shared<v0::Convert>(res_alibi_slopes, ov::element::f32);
    }

    return res_alibi_slopes;
}

static bool depends_on(const ov::Output<ov::Node>& root, const ov::Node* target);
static std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> gptoss_gemma3_sliding_window_pattern();

namespace {

struct RelativeBias {
    ov::Output<ov::Node> table;
    ov::Output<ov::Node> sink;
    std::shared_ptr<ov::op::util::ReadValueBase> positions_state;
    int32_t sliding_window;
};

// Per-query distance-bias table gathered by clamped relative distance, minus a per-query sink, plus an optional
// sliding-window mask: Add(Subtract(GatherElements(MatMul, Broadcast(Select(0 <= d < D, d, D))), sink), mask).
// The distance d is query positions minus cached key positions kept in an i32 state reordered by beam_idx.
struct RelativeBiasPattern {
    std::shared_ptr<ov::Node> root, add, table, gather, sink, fallback, distance, lower_distance, upper_distance,
        upper_bound, lower_bound, query_source, query_shape, key_positions, key_shape, state, beam, beam_axis,
        window_offset;
    // A bias-shaped mask that does not satisfy the full contract; matched only to reject it.
    std::shared_ptr<ov::Node> loose_root, loose_add;
};

RelativeBiasPattern relative_bias_pattern() {
    using namespace ov::pass::pattern;
    RelativeBiasPattern p;
    p.state = wrap_type<ov::op::util::ReadValueBase>(type_matches(ov::element::i32));
    p.beam = any_input();
    p.beam_axis = wrap_const();
    auto reorder = wrap_type<v8::Gather>({p.state, p.beam, p.beam_axis});
    p.key_positions = any_input();
    auto cache = wrap_type<v0::Concat>({reorder, p.key_positions}, {{"axis", 1}});
    p.key_shape = wrap_const();
    auto key_pos = wrap_type<v1::Reshape>({wrap_type<v0::Convert>({cache}), p.key_shape}, {{"special_zero", true}});
    p.query_source = any_input();
    p.query_shape = wrap_const();
    auto query_pos = wrap_type<v1::Reshape>({p.query_source, p.query_shape}, {{"special_zero", true}});
    p.distance = wrap_type<v1::Subtract>({query_pos, key_pos});
    p.lower_distance = any_input();
    p.upper_distance = any_input();
    p.upper_bound = wrap_const();
    p.fallback = wrap_const();
    p.lower_bound = wrap_const();
    auto lower = wrap_type<v1::GreaterEqual>({p.lower_distance, p.lower_bound});
    auto upper = wrap_type<v1::Less>({p.upper_distance, p.upper_bound});
    auto select = wrap_type<v1::Select>({wrap_type<v1::LogicalAnd>({lower, upper}), p.distance, p.fallback});
    auto index = wrap_type<v3::Broadcast>({select, any_input()});
    p.table = wrap_type<v0::MatMul>({any_input(), any_input()},
                                    rank_equals(4) && shape_matches("[?, H, ?, D]"),
                                    {{"transpose_a", false}, {"transpose_b", true}});
    p.gather = wrap_type<ov::op::v6::GatherElements>({p.table, index}, {{"axis", 3}});
    p.sink = any_input(rank_equals(4) && shape_matches("[?, H, ?, 1]"));
    auto shifted = wrap_type<v1::Subtract>({p.gather, p.sink});

    auto [window_mask, window_offset] = gptoss_gemma3_sliding_window_pattern();
    p.window_offset = window_offset;
    // AdaptToGenAI emits Select -> [Convert] -> [Reshape/Squeeze] -> [Multiply by a constant] -> [Reshape/Unsqueeze].
    std::shared_ptr<ov::Node> window = optional<v0::Convert>(window_mask);
    window = optional<v1::Reshape, v0::Unsqueeze, v0::Squeeze, v15::Squeeze>({window, any_input()});
    window = optional<v0::Convert>(window);
    window = optional<v1::Multiply>({window, wrap_const()});
    window = optional<v0::Convert>(window);
    window = optional<v1::Reshape, v0::Unsqueeze, v0::Squeeze, v15::Squeeze>({window, any_input()});
    window = optional<v0::Convert>(window);
    p.add = wrap_type<v1::Add>({shifted, std::make_shared<Or>(ov::OutputVector{window, any_input()})});
    p.root = optional<v0::Convert>(p.add);

    auto loose_gather = wrap_type<ov::op::v6::GatherElements>({wrap_type<v0::MatMul>(), any_input()});
    auto loose_shifted = wrap_type<v1::Subtract>({loose_gather, any_input()});
    p.loose_add = wrap_type<v1::Add>({loose_shifted, any_input()});
    p.loose_root = optional<v0::Convert>(p.loose_add);
    return p;
}

bool constant_is(const ov::Output<ov::Node>& value, const std::vector<int64_t>& expected) {
    return ov::op::util::has_constant_value(value.get_node_shared_ptr(), expected);
}

RelativeBias extract_relative_bias(const RelativeBiasPattern& p,
                                   const ov::pass::pattern::PatternValueMap& pattern_map,
                                   const ov::Node* sdpa,
                                   const PaParams& params) {
    const auto& name = sdpa->get_friendly_name();
    const auto table = pattern_map.at(p.table);
    const auto distance = pattern_map.at(p.distance);
    const auto& table_shape = table.get_partial_shape();
    OPENVINO_ASSERT(table_shape[1].is_static() && table_shape[3].is_static(),
                    "PagedAttention: SDPA ",
                    name,
                    " has a relative-bias table with dynamic heads or distances: ",
                    table_shape);
    const auto span = table_shape[3].get_length() - 1;
    OPENVINO_ASSERT(table_shape[2].compatible(1) && pattern_map.at(p.sink).get_partial_shape()[2].compatible(1),
                    "PagedAttention: SDPA ",
                    name,
                    " has a relative-bias table or sink with more than one query row per token: ",
                    table_shape);
    OPENVINO_ASSERT(pattern_map.at(p.lower_distance) == distance && pattern_map.at(p.upper_distance) == distance &&
                        constant_is(pattern_map.at(p.lower_bound), {0}) &&
                        constant_is(pattern_map.at(p.upper_bound), {span}) &&
                        constant_is(pattern_map.at(p.fallback), {span}) && span >= 1,
                    "PagedAttention: SDPA ",
                    name,
                    " has a relative-bias table of shape ",
                    table.get_partial_shape(),
                    " that is not indexed by the clamped distance with fallback entry ",
                    span);

    const auto positions = params.get("position_ids");
    const auto beam = params.get("beam_idx");
    OPENVINO_ASSERT(positions && beam && pattern_map.at(p.beam) == beam->output(0) &&
                        constant_is(pattern_map.at(p.beam_axis), {0}) &&
                        constant_is(pattern_map.at(p.query_shape), {0, 1, -1, 1}) &&
                        constant_is(pattern_map.at(p.key_shape), {0, 1, 1, -1}) &&
                        depends_on(pattern_map.at(p.query_source), positions.get()) &&
                        depends_on(pattern_map.at(p.key_positions), positions.get()),
                    "PagedAttention: SDPA ",
                    name,
                    " computes relative distances that do not come from position_ids and the beam-reordered cached "
                    "key positions");

    int32_t window = 0;
    if (pattern_map.count(p.window_offset)) {
        int64_t offset = 0;
        OPENVINO_ASSERT(
            ov::op::util::get_constant_value(pattern_map.at(p.window_offset).get_node_shared_ptr(), offset) &&
                offset < 0 && offset >= -std::numeric_limits<int32_t>::max(),
            "PagedAttention: SDPA ",
            name,
            " has an invalid relative-bias sliding-window offset");
        window = static_cast<int32_t>(-offset);
    }
    const auto state = ov::as_type_ptr<ov::op::util::ReadValueBase>(pattern_map.at(p.state).get_node_shared_ptr());
    return RelativeBias{table, pattern_map.at(p.sink), state, window};
}

}  // namespace

static std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> phi3_sliding_window_pattern() {
    auto offset = wrap_type<v0::Constant>();
    auto t196 = wrap_type<v1::Add>({any_input(), offset});
    auto t197 = pattern::optional<v0::Convert>(t196);
    auto t200 = wrap_type<ov::op::v4::Range>({t197, any_input(), any_input()});
    auto t201 = wrap_type<v0::Unsqueeze>({t200, any_input()});
    auto t202 = wrap_type<v1::GreaterEqual>({any_input(), t201});
    auto t208 = wrap_type<v1::Select>({t202, any_input(), any_input()});
    auto t209 = wrap_type<v1::Subtract>({any_input(), t208});
    auto t210 = pattern::optional<v0::Convert>(t209);
    auto t211 = wrap_type<v1::Select>({t210, any_input(), any_input()});
    auto t213 = wrap_type<v0::Unsqueeze>({t211, any_input()});
    auto t214 = wrap_type<v0::Unsqueeze>({t213, any_input()});
    auto t218 = wrap_type<v3::Broadcast>({t214, any_input()});
    auto t219 = wrap_type<v1::Select>({any_input(), any_input(), t218});
    auto mask = wrap_type<v8::Slice>({t219, any_input(), any_input(), any_input(), any_input()});
    return {mask, offset};
}

static std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> gptoss_gemma3_sliding_window_pattern() {
    auto q_idx = any_input();
    auto kv_idx = any_input();

    auto kv_idx_opt_conv = pattern::optional<v0::Convert>(kv_idx);

    auto offset = wrap_type<v0::Constant>();

    auto add = wrap_type<v1::Add>({q_idx, offset});
    auto greater = wrap_type<v1::Greater>({kv_idx_opt_conv, add});
    auto bitwise_and = wrap_type<v13::BitwiseAnd>({any_input(), greater});
    auto bitwise_and_1 = wrap_type<v13::BitwiseAnd>({bitwise_and, any_input()});
    auto bitwise_and_2 = wrap_type<v13::BitwiseAnd>({any_input(), bitwise_and_1});
    auto bitwise_and_3 = wrap_type<v13::BitwiseAnd>({bitwise_and_2, any_input()});
    auto broadcast = wrap_type<v3::Broadcast>({bitwise_and_3, any_input()});
    auto select = wrap_type<v1::Select>({broadcast, any_input(), any_input()});
    auto mask = pattern::optional<v8::Slice>({select, any_input(), any_input(), any_input(), any_input()});

    return {mask, offset};
}

static std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> gemma4_sliding_window_pattern() {
    auto offset = wrap_type<v0::Constant>();
    auto ge = wrap_type<v1::GreaterEqual>({any_input(), offset});
    auto unsqueeze_0 = wrap_type<v0::Unsqueeze>({ge, any_input()});
    auto unsqueeze_1 = wrap_type<v0::Unsqueeze>({unsqueeze_0, any_input()});
    auto inner_select = wrap_type<v1::Select>({unsqueeze_1, any_input(), any_input()});
    auto outer_select = wrap_type<v1::Select>({any_input(), any_input(), inner_select});
    auto mask = pattern::optional<v8::Slice>({outer_select, any_input(), any_input(), any_input(), any_input()});

    return {mask, offset};
}

typedef std::
    tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>>
        node_tuple;

static node_tuple kv_read_and_concat(ov::Output<ov::Node> kv_current) {
    auto kv_past_var = wrap_type<ov::op::util::ReadValueBase>({any_input()});
    auto kv_past = wrap_type<v8::Gather>({kv_past_var, any_input(), any_input()});
    kv_past = pattern::optional<v1::Transpose>({kv_past, any_input()});  // Transpose is used when kv-cache is stored
                                                                         // in a not usual layout, example: bloom
    auto kv_current2 = any_input();
    auto kv_current_reshaped = wrap_type<v1::Reshape>({kv_current2, any_input()});
    auto kv_concat =
        wrap_type<v0::Concat>({kv_past, std::make_shared<Or>(OutputVector{kv_current_reshaped, kv_current})});
    return node_tuple(kv_past_var, kv_current2, kv_current_reshaped, kv_concat);
}

static ov::Dimension extract_num_kv_heads(const std::shared_ptr<ov::Node>& unsqueeze_pattern,
                                          const ov::Dimension& default_heads_num,
                                          const ov::pass::pattern::PatternValueMap& pattern_map) {
    // Deduce number of k/v heads from Unsqueeze-Broadcast-Reshape (UBR pattern, if present)
    // pattern that appears in case of MQA/GQA.
    // In case if UBR pattern doesn't appear, the default number of heads is used passed as default_heads_num.
    if (pattern_map.count(unsqueeze_pattern)) {
        // based on unsqueeze index determine the dimension that will be broadcased
        // if there is no expected dimension for any reason, return dynamic dimension
        auto unsqueeze = pattern_map.at(unsqueeze_pattern).get_node_shared_ptr();
        auto shape = unsqueeze->get_output_partial_shape(0);
        auto rank = shape.rank();
        if (rank.is_dynamic()) {
            return ov::Dimension();
        }
        auto axis = unsqueeze->get_input_node_ptr(1);
        auto constant = ov::as_type<v0::Constant>(axis);
        if (!constant) {
            return ov::Dimension();
        }
        if (ov::shape_size(constant->get_output_shape(0)) != 1) {  // it should be only one axis
            return ov::Dimension();
        }
        auto first_element = constant->cast_vector<int64_t>(1)[0];
        if (first_element == 0 ||
            first_element == -rank.get_length()) {  // there should be at least one dimension to the left
            return ov::Dimension();
        }
        // In some cases of MQA, where KV cache is stored as 3D tensor there is no dimension that corresponds to
        // num kv heads in KV tensor (because it is 1 and can be not exposed). Hence we should look at the
        // first_element - 1 axis first, if it is static then it is our number of heads, if it is not staic,
        // then the number of heads is 1, and Broadcast implements pure MQA logic within a single dimension.
        return shape[first_element - 1].is_static() ? shape[first_element - 1] : ov::Dimension(1);
    } else {
        return default_heads_num;
    }
};

// Only a per-tensor v0::FakeQuantize is tolerated on the KV path: its scalar limits broadcast onto the
// flattened PA feed, so re-applying it in the callback is exact. A per-channel FakeQuantize cannot be
// re-applied equivalently, so it is left unmatched here (the pass then does not convert this SDPA, as on
// master) rather than silently dropping the quantization.
static bool is_per_tensor_fake_quantize(const ov::Output<ov::Node>& out) {
    auto fq = ov::as_type_ptr<v0::FakeQuantize>(out.get_node_shared_ptr());
    if (!fq)
        return false;
    for (size_t i = 1; i < fq->get_input_size(); ++i) {
        const auto& ps = fq->get_input_partial_shape(i);
        if (!ps.is_static() || ov::shape_size(ps.to_shape()) != 1)
            return false;
    }
    return true;
}

// Tolerate an optional activation-quantization op on a Q/K/V path: FP8 emulation inserts a
// v13::FakeConvert (2 or 3 inputs), a8w8/SmoothQuant inserts a per-tensor v0::FakeQuantize (5 inputs).
// Either is matched here and re-applied onto the rebuilt PA feed in the callback (see reapply_quant).
static std::shared_ptr<ov::Node> optional_quantization(const std::shared_ptr<ov::Node>& input) {
    auto fc_2 = wrap_type<v13::FakeConvert>({input, any_input()});
    auto fc_3 = wrap_type<v13::FakeConvert>({input, any_input(), any_input()});
    auto fq = wrap_type<v0::FakeQuantize>({input, any_input(), any_input(), any_input(), any_input()},
                                          is_per_tensor_fake_quantize);
    return std::make_shared<Or>(OutputVector{fc_2, fc_3, fq, input});
}

static bool depends_on(const ov::Output<ov::Node>& root, const ov::Node* target) {
    bool found = false;
    std::unordered_set<ov::Node*> visited;
    ov::op::util::visit_path(
        root.get_node(),
        visited,
        [&](ov::Node* node) {
            if (node == target)
                found = true;
        },
        [](ov::Node*) {
            return false;
        });
    return found;
}

StateManagementPattern::KvCacheParams StateManagementPattern::find_or_create_kv_params(
    const std::shared_ptr<ov::op::util::ReadValueBase>& k_rv,
    const std::shared_ptr<ov::op::util::ReadValueBase>& v_rv,
    PaParams& pa_params) {
    const auto& k_var_id = k_rv->get_variable_id() + "/k";
    const auto& v_var_id = v_rv->get_variable_id() + "/v";
    auto k_name = "key_cache." + std::to_string(m_layer_index);
    auto v_name = "value_cache." + std::to_string(m_layer_index);
    bool write_kv_cache = true;

    if (m_read_value_to_params.count(k_var_id) && m_read_value_to_params.count(v_var_id)) {
        k_name = m_read_value_to_params.at(k_var_id);
        v_name = m_read_value_to_params.at(v_var_id);
        write_kv_cache = false;
    }

    auto k_param = pa_params.add(k_name, ov::element::dynamic, ov::PartialShape::dynamic(4));
    auto v_param = pa_params.add(v_name, ov::element::dynamic, ov::PartialShape::dynamic(4));
    m_read_value_to_params.emplace(k_var_id, k_name);
    m_read_value_to_params.emplace(v_var_id, v_name);
    return {k_param, v_param, write_kv_cache};
}

ov::pass::StateManagementPattern::StateManagementPattern(PaParams& pa_params,
                                                         ov::pass::paged_attention::PaResults& results,
                                                         const ov::pass::paged_attention::Options& options,
                                                         std::unordered_set<std::string>& var_ids_to_remove) {
    MATCHER_SCOPE(StateManagementPattern);

    auto k_current = any_input();
    std::shared_ptr<ov::Node> k_past_var, k_current2, k_concat, k_current_reshaped;
    std::tie(k_past_var, k_current2, k_current_reshaped, k_concat) = kv_read_and_concat(k_current);

    auto v_current = any_input();
    std::shared_ptr<ov::Node> v_past_var, v_current2, v_concat, v_current_reshaped;
    std::tie(v_past_var, v_current2, v_current_reshaped, v_concat) = kv_read_and_concat(v_current);

    // There are models where K and V merged into a single tensor and splited apart after K/V past and current
    // concatenation The following part in the pattern covers this case.
    // TODO: Consider not specifying VariadicSplit as an input for Concat, it is not really used in the pattern, but
    // just sets more strict requirement for the graph. The risk with not specifying VariadicSplit is that it can be
    // ambiguous which part the matcher should take: KV merged part or where K and V are separate, requires experiments.
    auto qkv_current_split_node = wrap_type_strict_index<v1::VariadicSplit>({any_input(), any_input(), any_input()});
    auto kv_current = qkv_current_split_node->output(1);
    std::shared_ptr<ov::Node> kv_past_var, kv_current2, kv_concat, kv_current_reshaped;
    std::tie(kv_past_var, kv_current2, kv_current_reshaped, kv_concat) = kv_read_and_concat(kv_current);
    auto kv_concat_split = wrap_type_strict_index<v1::VariadicSplit>({kv_concat, any_input(), any_input()});

    k_concat = std::make_shared<Or>(OutputVector{kv_concat_split->output(0), k_concat});
    v_concat = std::make_shared<Or>(OutputVector{kv_concat_split->output(1), v_concat});

    // a8w8 (SmoothQuant) inserts a per-tensor FakeQuantize right after the KV-cache Concat, before the
    // GQA/MQA repeat_kv head expansion. Tolerate it here so the pattern still binds; it is re-applied on
    // the PA feed in the callback. FP8 FakeConvert lands later (on the SDPA inputs) and is tolerated by
    // the same helper there.
    k_concat = optional_quantization(k_concat);
    v_concat = optional_quantization(v_concat);

    auto kv_shaping = [=](const std::shared_ptr<Node>& kv_concat, std::shared_ptr<Node>& unsqueeze) {
        // Return unsqeeze (return param) to deduce number of kv heads in
        // the place where they are being broadcases in case of GQA and MQ
        auto interim = wrap_type<v1::StridedSlice>({kv_concat, any_input(), any_input(), any_input()});
        interim = wrap_type<v1::StridedSlice>({interim, any_input(), any_input(), any_input()});
        unsqueeze = wrap_type<v0::Unsqueeze>({std::make_shared<Or>(OutputVector{kv_concat, interim}), any_input()});
        interim = wrap_type<v1::StridedSlice>({unsqueeze, any_input(), any_input(), any_input()});
        interim = wrap_type<v1::StridedSlice>({interim, any_input(), any_input(), any_input()});
        interim = wrap_type<v3::Broadcast>({std::make_shared<Or>(OutputVector{unsqueeze, interim}), any_input()});
        interim = pattern::optional<v1::Reshape>({interim, any_input()});  // Reshape is missing sometimes in MQA case
        return interim;
    };

    std::shared_ptr<Node> k_heads_unsqueeze;
    std::shared_ptr<Node> v_heads_unsqueeze;
    auto k_shaped = kv_shaping(k_concat, k_heads_unsqueeze);
    auto v_shaped = kv_shaping(v_concat, v_heads_unsqueeze);

    auto k_simply_shaped = wrap_type<v1::Reshape>({k_concat, any_input()});
    auto v_simply_shaped = wrap_type<v1::Reshape>({v_concat, any_input()});

    auto k_order = any_input();
    auto v_order = any_input();

    // KV-path may already have Transposes that will be rewritten based on PA KV inputs required layout
    auto k_shaped_transposed =
        wrap_type<v1::Transpose>({std::make_shared<Or>(OutputVector{k_concat, k_shaped}), k_order});
    auto v_shaped_transposed =
        wrap_type<v1::Transpose>({std::make_shared<Or>(OutputVector{v_concat, v_shaped}), v_order});

    // Optional pattern to capture alibi slopes (based on pattern from bloom)
    std::shared_ptr<ov::Node> general_alibi, general_alibi_mask;
    std::tie(general_alibi, general_alibi_mask) = general_alibi_pattern();

    // For Jais (Jais-13b has a different pattern and handling of alibi slopes)
    std::shared_ptr<ov::Node> jais_13b_alibi, jais_alibi_mask;
    std::tie(jais_13b_alibi, jais_alibi_mask) = jais_13b_alibi_pattern();

    // Baichuan2 13b case
    std::shared_ptr<ov::Node> baichuan2_13b_alibi, baichuan2_13b_alibi_mask;
    std::tie(baichuan2_13b_alibi, baichuan2_13b_alibi_mask) = baichuan2_13b_alibi_pattern();

    // Phi3-xxx-instruct case
    std::shared_ptr<ov::Node> phi3_mask, phi3_offset;
    std::tie(phi3_mask, phi3_offset) = phi3_sliding_window_pattern();

    // gpt-oss and gemma3 cases
    std::shared_ptr<ov::Node> gptoss_gemma3_mask, gptoss_gemma3_offset;
    std::tie(gptoss_gemma3_mask, gptoss_gemma3_offset) = gptoss_gemma3_sliding_window_pattern();

    // gemma4 sliding layer case
    std::shared_ptr<ov::Node> gemma4_mask, gemma4_offset;
    std::tie(gemma4_mask, gemma4_offset) = gemma4_sliding_window_pattern();

    // Scale's shape limitations according to SDPA specification
    auto scale_predicate = [=](const Output<Node>& output) -> bool {
        return output.get_partial_shape() == ov::PartialShape{} ||
               (output.get_partial_shape() == ov::PartialShape{1} && output.get_partial_shape()[0] == 1);
    };

    auto scale_input = any_input(scale_predicate);
    auto sinks = any_input(ov::pass::pattern::has_static_shape() && ov::pass::pattern::rank_equals(4));

    std::shared_ptr<ov::Node> k_to_sdpa =
        std::make_shared<Or>(OutputVector{k_concat, k_shaped, k_shaped_transposed, k_simply_shaped});
    std::shared_ptr<ov::Node> v_to_sdpa =
        std::make_shared<Or>(OutputVector{v_concat, v_shaped, v_shaped_transposed, v_simply_shaped});

    auto q_inner = any_input();
    auto q = optional_quantization(q_inner);
    k_to_sdpa = optional_quantization(k_to_sdpa);
    v_to_sdpa = optional_quantization(v_to_sdpa);

    const auto relative_bias_mask = relative_bias_pattern();

    auto mask_to_sdpa = std::make_shared<Or>(OutputVector{relative_bias_mask.root,
                                                          relative_bias_mask.loose_root,
                                                          phi3_mask,
                                                          general_alibi_mask,
                                                          jais_alibi_mask,
                                                          baichuan2_13b_alibi_mask,
                                                          gptoss_gemma3_mask,
                                                          gemma4_mask,
                                                          any_input()});

    auto sdpa_with_4_inputs = wrap_type<v13::ScaledDotProductAttention>({q, k_to_sdpa, v_to_sdpa, mask_to_sdpa});
    auto sdpa_with_5_inputs =
        wrap_type<v13::ScaledDotProductAttention>({q, k_to_sdpa, v_to_sdpa, mask_to_sdpa, scale_input});
    auto sdpa_with_6_inputs =
        wrap_type<v13::ScaledDotProductAttention>({q, k_to_sdpa, v_to_sdpa, mask_to_sdpa, scale_input, sinks});

    auto sdpa_variants = std::make_shared<Or>(OutputVector{sdpa_with_4_inputs, sdpa_with_5_inputs, sdpa_with_6_inputs});

    ov::matcher_pass_callback callback = [=, this, &pa_params, &results, &var_ids_to_remove](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto& real_q = pattern_map.at(q_inner);

        auto sdpa_node = pattern_map
                             .at(pattern_map.count(sdpa_with_4_inputs)   ? sdpa_with_4_inputs
                                 : pattern_map.count(sdpa_with_5_inputs) ? sdpa_with_5_inputs
                                                                         : sdpa_with_6_inputs)
                             .get_node();

        std::optional<RelativeBias> relative_bias;
        if (pattern_map.count(relative_bias_mask.add)) {
            relative_bias = extract_relative_bias(relative_bias_mask, pattern_map, sdpa_node, pa_params);
            OPENVINO_ASSERT(!options.allow_cache_rotation && !options.allow_xattention && !options.allow_adaptive_rkv &&
                                !options.allow_qq_bias && !options.use_score_outputs &&
                                !options.use_per_layer_block_indices_inputs,
                            "PagedAttention: SDPA ",
                            sdpa_node->get_friendly_name(),
                            " has a relative bias, which is incompatible with cache rotation, sparse attention, cache "
                            "eviction and speculative masks");
            var_ids_to_remove.insert(relative_bias->positions_state->get_variable_id());
        } else {
            OPENVINO_ASSERT(!pattern_map.count(relative_bias_mask.loose_add),
                            "PagedAttention: SDPA ",
                            sdpa_node->get_friendly_name(),
                            " has a gathered additive bias that does not match the relative-bias contract; converting "
                            "it would drop the bias");
        }

        auto k_head_size_dim = sdpa_node->get_input_tensor(1).get_partial_shape()[-1];  // E from SDPA spec.
        auto v_head_size_dim = sdpa_node->get_input_tensor(2)
                                   .get_partial_shape()[-1];  // Ev from SDPA spec. (in common case may not match E)
        OPENVINO_ASSERT((k_head_size_dim.is_static() && v_head_size_dim.is_static()),
                        "k/v_head_size dimensions have to be static.");
        auto k_head_size = k_head_size_dim.get_length();
        auto v_head_size = v_head_size_dim.get_length();

        auto num_k_heads_dim = extract_num_kv_heads(k_heads_unsqueeze,
                                                    sdpa_node->get_input_tensor(1).get_partial_shape()[-3],
                                                    pattern_map);
        auto num_v_heads_dim = extract_num_kv_heads(v_heads_unsqueeze,
                                                    sdpa_node->get_input_tensor(2).get_partial_shape()[-3],
                                                    pattern_map);
        OPENVINO_ASSERT((num_k_heads_dim.is_static() && num_v_heads_dim.is_static()),
                        "num_k/v_head dimensions have to be static.");
        auto num_k_heads = num_k_heads_dim.get_length();
        auto num_v_heads = num_v_heads_dim.get_length();

        KvCacheParams kv_params;

        if (pattern_map.count(kv_past_var)) {
            auto rv = ov::as_type_ptr<ov::op::util::ReadValueBase>(pattern_map.at(kv_past_var).get_node_shared_ptr());
            if (!rv)
                return false;
            kv_params = find_or_create_kv_params(rv, rv, pa_params);
            var_ids_to_remove.insert(rv->get_variable_id());
        } else {
            auto k_rv = ov::as_type_ptr<ov::op::util::ReadValueBase>(pattern_map.at(k_past_var).get_node_shared_ptr());
            auto v_rv = ov::as_type_ptr<ov::op::util::ReadValueBase>(pattern_map.at(v_past_var).get_node_shared_ptr());
            if (!k_rv || !v_rv)
                return false;
            kv_params = find_or_create_kv_params(k_rv, v_rv, pa_params);
            var_ids_to_remove.insert(k_rv->get_variable_id());
            var_ids_to_remove.insert(v_rv->get_variable_id());
        }

        auto& k_parameter = kv_params.k;
        auto& v_parameter = kv_params.v;

        // Set parameters to be in the same precision as the original K/V tensors,
        // that allows to avoid unnecessary Convert operations in the graph
        enable_keep_const_precision(k_parameter);
        enable_keep_const_precision(v_parameter);

        auto kv_transpose_order = v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3});

        auto q_transpose = std::make_shared<v1::Transpose>(real_q, kv_transpose_order);
        auto q_reshape =
            std::make_shared<v1::Reshape>(q_transpose, v0::Constant::create(element::i64, Shape{2}, {0, -1}), true);

        ov::Output<ov::Node> k_target_layout, v_target_layout;
        if (m.get_pattern_map().count(qkv_current_split_node)) {
            // Fast track for merged K/V caches, based on the currently observed models topologies we don't need to
            // change layout and there is no point in the graph where it is in 4D. So `else` branch below is not
            // applicable for this case. + std::to_string(m_layer_index)
            auto qkv_split = m.get_pattern_map().at(qkv_current_split_node);
            // TODO: Consider handling Q part as well as KV here, requires more changes in the code and sets
            // VariadicSplit before Concat as essential part of the pattern
            auto kv_split_part = qkv_split->output(1);
            auto real_kv_concat_split = m.get_pattern_map().at(kv_concat_split);
            // Reaply VariadicSplit from the model after the Concat with KV merged tensor to current KV merged tensor
            // before the Concat
            auto kv_current_split = real_kv_concat_split->clone_with_new_inputs(
                {kv_split_part, real_kv_concat_split->input_value(1), real_kv_concat_split->input_value(2)});
            // Under assumption that K and V parts go in order: K part first, and then V part. Theoretically they can be
            // swapped.
            // TODO: Need more code to track the swapped variant.
            k_target_layout = kv_current_split->output(0);
            v_target_layout = kv_current_split->output(1);
        } else {
            // takes option that has 4D instead of fine-grained Reshape analysis
            // it avoids complication in the pattern, but we don't really have many options
            auto take_4d = [=](const std::shared_ptr<Node>& option1,
                               const std::shared_ptr<Node>& option2,
                               const std::shared_ptr<Node>& option3) {
                if (pattern_map.count(option1) && pattern_map.at(option1).get_partial_shape().rank().is_static() &&
                    pattern_map.at(option1).get_partial_shape().rank().get_length() == 4) {
                    return pattern_map.at(option1);
                } else if (pattern_map.at(option2).get_partial_shape().rank().is_static() &&
                           pattern_map.at(option2).get_partial_shape().rank().get_length() == 4) {
                    return pattern_map.at(option2);
                } else {
                    return pattern_map.at(option3);
                }
            };

            auto real_k = take_4d(k_current, k_current_reshaped, k_current2);
            auto real_v = take_4d(v_current, v_current_reshaped, v_current2);

            std::shared_ptr<Node> k_transpose_order = kv_transpose_order;
            if (pattern_map.count(
                    k_order)) {  // reapply transpose found in the graph by manipulating of indices of our Transpose
                k_transpose_order = std::make_shared<v8::Gather>(pattern_map.at(k_order),
                                                                 kv_transpose_order,
                                                                 v0::Constant::create(element::i64, Shape{}, {0}));
            }
            k_target_layout = std::make_shared<v1::Transpose>(real_k, k_transpose_order);
            std::shared_ptr<Node> v_transpose_order = kv_transpose_order;
            if (pattern_map.count(
                    v_order)) {  // reapply transpose found in the graph by manipulating of indices of our Transpose
                v_transpose_order = std::make_shared<v8::Gather>(pattern_map.at(v_order),
                                                                 kv_transpose_order,
                                                                 v0::Constant::create(element::i64, Shape{}, {0}));
            }
            v_target_layout = std::make_shared<v1::Transpose>(real_v, v_transpose_order);
        }

        auto k_reshape =
            std::make_shared<v1::Reshape>(k_target_layout, v0::Constant::create(element::i64, Shape{2}, {0, -1}), true);
        auto v_reshape =
            std::make_shared<v1::Reshape>(v_target_layout, v0::Constant::create(element::i64, Shape{2}, {0, -1}), true);

        Output<Node> q_to_pa = q_reshape;
        Output<Node> k_to_pa = k_reshape;
        Output<Node> v_to_pa = v_reshape;

        // Re-apply the activation-quantization op matched by optional_quantization (per-tensor
        // v0::FakeQuantize on the KV concat, or v13::FakeConvert on a Q/K/V input) onto the rebuilt PA
        // feed. The same helper is applied at both the KV concat and the SDPA inputs, so in non-GQA
        // graphs the SAME quant op is matched by both wraps of one path (e.g. k_concat and k_to_sdpa);
        // the per-path dedup set re-clones it once for that path. A quant op that feeds two different
        // PA inputs is still re-applied onto each of them, so the sets are kept per target (k/v/q)
        // rather than shared across Q/K/V. The concat sites run first so a KV FakeQuantize nests inside
        // the SDPA-input FakeConvert, matching the original graph order when both are present.
        auto reapply_quant = [&](const std::shared_ptr<Node>& pattern_node,
                                 Output<Node>& target,
                                 std::unordered_set<const Node*>& seen) {
            if (!pattern_map.count(pattern_node))
                return;
            auto node = pattern_map.at(pattern_node).get_node_shared_ptr();
            if (!ov::as_type_ptr<v0::FakeQuantize>(node) && !ov::as_type_ptr<v13::FakeConvert>(node))
                return;  // bypass branch matched: no quant op to re-apply
            if (!seen.insert(node.get()).second)
                return;  // same op matched by both wraps of this path: clone once
            auto new_inputs = node->input_values();
            new_inputs[0] = target;
            target = node->clone_with_new_inputs(new_inputs);
        };
        std::unordered_set<const Node*> k_seen, v_seen, q_seen;
        reapply_quant(k_concat, k_to_pa, k_seen);
        reapply_quant(v_concat, v_to_pa, v_seen);
        reapply_quant(q, q_to_pa, q_seen);
        reapply_quant(k_to_sdpa, k_to_pa, k_seen);
        reapply_quant(v_to_sdpa, v_to_pa, v_seen);

        // SDPA converts an integer key or value to the query's type; PagedAttentionExtension expects both in it.
        for (const auto& [input_idx, kv_to_pa] : {std::pair{size_t{1}, &k_to_pa}, std::pair{size_t{2}, &v_to_pa}}) {
            if (ov::op::util::is_sdpa_integer_kv_type(sdpa_node->get_input_element_type(input_idx))) {
                const auto convert = std::make_shared<v1::ConvertLike>(*kv_to_pa, q_to_pa);
                ov::copy_runtime_info(sdpa_node->shared_from_this(), convert);
                *kv_to_pa = convert;
            }
        }

        std::shared_ptr<ov::Node> scale;
        if (pattern_map.count(scale_input)) {
            scale = pattern_map.at(scale_input).get_node_shared_ptr();
            if (pattern_map.at(scale_input).get_partial_shape().rank() != 0) {
                scale = std::make_shared<v15::Squeeze>(scale);
            }
        } else {
            auto real_q_ps = real_q.get_partial_shape();

            bool rank_is_static = real_q_ps.rank().is_static();
            if (rank_is_static && real_q_ps[real_q_ps.rank().get_length() - 1].is_static()) {
                auto hidden_dim_len = static_cast<float>(real_q_ps[real_q_ps.rank().get_length() - 1].get_length());
                scale = v0::Constant::create(element::f32, Shape{}, {1.0 / std::sqrt(hidden_dim_len)});
            } else {
                // most likely `scale` below will always be a constant in real inference, but dynamic dimension
                // propagation may not always derive it as a constant. That's why a sub-graph computing `scale` is built
                // instead of just a constant node representing one of the dimensions.
                auto hidden_shape = std::make_shared<v3::ShapeOf>(real_q);
                auto hidden_dim = std::make_shared<v8::Gather>(hidden_shape,
                                                               v0::Constant::create(element::i64, Shape{}, {-1}),
                                                               v0::Constant::create(element::i64, Shape{}, {0}));
                scale = std::make_shared<v1::Divide>(
                    v0::Constant::create(element::f32, Shape{}, {1}),
                    std::make_shared<v0::Sqrt>(std::make_shared<v0::Convert>(hidden_dim, element::f32)));
            }
        }

        std::shared_ptr<Node> alibi_slopes;
        if (pattern_map.count(general_alibi)) {
            alibi_slopes = handle_general_alibi(pattern_map.at(general_alibi).get_node_shared_ptr());
        } else if (pattern_map.count(jais_13b_alibi)) {
            alibi_slopes = handle_jais_13b_alibi(pattern_map.at(jais_13b_alibi).get_node_shared_ptr());
        } else if (pattern_map.count(baichuan2_13b_alibi)) {
            alibi_slopes = handle_baichuan2_13b_alibi(pattern_map.at(baichuan2_13b_alibi).get_node_shared_ptr());
        } else {
            alibi_slopes = v0::Constant::create(element::f32, Shape{0}, {});
        }

        OutputVector pa_arguments = {q_to_pa, k_to_pa, v_to_pa, k_parameter, v_parameter};
        pa_arguments.push_back(pa_params["past_lens"]);
        pa_arguments.push_back(pa_params["subsequence_begins"]);
        if (!options.use_per_layer_block_indices_inputs) {
            pa_arguments.push_back(pa_params["block_indices"]);
        }
        pa_arguments.push_back(pa_params["block_indices_begins"]);

        std::shared_ptr<Node> sliding_window;
        if (relative_bias) {
            sliding_window = v0::Constant::create(element::i32, Shape{}, {relative_bias->sliding_window});
        } else if (pattern_map.count(phi3_offset)) {
            auto offset = pattern_map.at(phi3_offset).get_node_shared_ptr();
            if (offset->get_element_type() != element::i32) {
                offset = std::make_shared<v0::Convert>(offset, element::i32);
            }
            sliding_window = std::make_shared<v1::Subtract>(v0::Constant::create(element::i32, Shape{}, {2}), offset);
        } else if (pattern_map.count(gptoss_gemma3_offset)) {
            auto offset = pattern_map.at(gptoss_gemma3_offset).get_node_shared_ptr();
            if (pattern_map.at(gptoss_gemma3_offset).get_partial_shape().rank() != 0) {
                offset = std::make_shared<v15::Squeeze>(offset);
            }
            if (offset->get_element_type() != element::i32) {
                offset = std::make_shared<v0::Convert>(offset, element::i32);
            }
            sliding_window = std::make_shared<v1::Multiply>(offset, v0::Constant::create(element::i32, Shape{}, {-1}));
        } else if (pattern_map.count(gemma4_offset)) {
            auto offset = pattern_map.at(gemma4_offset).get_node_shared_ptr();
            if (pattern_map.at(gemma4_offset).get_partial_shape().rank() != 0) {
                offset = std::make_shared<v15::Squeeze>(offset);
            }
            if (offset->get_element_type() != element::i32) {
                offset = std::make_shared<v0::Convert>(offset, element::i32);
            }
            sliding_window = offset;
        } else {
            sliding_window = v0::Constant::create(element::i32, Shape{}, {0});
        }

        auto max_context_len_param = pa_params["max_context_len"];
        OutputVector additional_params = {scale, sliding_window, alibi_slopes, max_context_len_param->output(0)};
        pa_arguments.insert(pa_arguments.end(), additional_params.begin(), additional_params.end());

        if (options.use_per_layer_block_indices_inputs) {
            auto block_indices_name = "block_indices." + std::to_string(m_layer_index);
            auto block_indices = pa_params.add(block_indices_name, element::i32, PartialShape{-1});
            pa_arguments.insert(pa_arguments.begin() + 7, block_indices);
        }

        if (options.allow_score_aggregation) {
            auto score_aggregation_window = pa_params.add("score_aggregation_window", element::i32, PartialShape{-1});
            OPENVINO_ASSERT(
                score_aggregation_window,
                "No score_aggregation_window input found. For using score aggregation mode, the model have to contain "
                "an additional input (Parameter) called score_aggregation_window.");
            pa_arguments.insert(pa_arguments.end(), score_aggregation_window);
        } else {
            pa_arguments.insert(pa_arguments.end(), v0::Constant::create(element::i32, Shape{0}, {}));
        }
        OPENVINO_ASSERT(pa_arguments.size() == 14);

        if (options.allow_cache_rotation) {
            auto model_rotation_trig_lut = pa_params.add("model_rotation_trig_lut", element::f32, PartialShape{-1, -1});
            OPENVINO_ASSERT(
                model_rotation_trig_lut,
                "No model_rotation_trig_lut input found. For using cache rotation, the model have to contain "
                "an additional input (Parameter) called model_rotation_trig_lut.");
            auto rotated_block_indices_name = "rotated_block_indices." + std::to_string(m_layer_index);
            auto rotation_deltas_name = "rotation_deltas." + std::to_string(m_layer_index);
            auto rotated_block_indices = pa_params.add(rotated_block_indices_name, element::i32, PartialShape{-1});
            auto rotation_deltas = pa_params.add(rotation_deltas_name, element::i32, PartialShape{-1, -1});

            pa_arguments.insert(pa_arguments.begin() + 14, rotated_block_indices);
            pa_arguments.insert(pa_arguments.begin() + 15, rotation_deltas);
            pa_arguments.insert(pa_arguments.begin() + 16, model_rotation_trig_lut);

        } else {
            auto rotated_block_indices = v0::Constant::create(element::i32, Shape{0}, {});
            auto rotation_deltas = v0::Constant::create(element::i32, Shape{0}, {});
            pa_arguments.insert(pa_arguments.begin() + 14, rotated_block_indices);
            pa_arguments.insert(pa_arguments.begin() + 15, rotation_deltas);
            pa_arguments.insert(pa_arguments.begin() + 16, v0::Constant::create(element::f32, Shape{0}, {}));
        }

        OPENVINO_ASSERT(pa_arguments.size() == 17);
        if (options.allow_xattention) {
            auto xattention_block_size = pa_params.add("xattention_block_size", element::i32, PartialShape{});
            OPENVINO_ASSERT(xattention_block_size,
                            "No xattention_block_size input found. For using XAttention, the model have to contain "
                            "an additional input (Parameter) called xattention_block_size.");
            auto xattention_stride = pa_params.add("xattention_stride", element::i32, PartialShape{});
            OPENVINO_ASSERT(xattention_stride,
                            "No xattention_stride input found. For using XAttention, the model have to contain "
                            "an additional input (Parameter) called xattention_stride.");
            auto xattention_threshold_name = "xattention_threshold." + std::to_string(m_layer_index);
            auto xattention_threshold = pa_params.add(xattention_threshold_name, element::f32, PartialShape{-1});
            pa_arguments.insert(pa_arguments.begin() + 17, xattention_threshold);
            pa_arguments.insert(pa_arguments.begin() + 18, xattention_block_size);
            pa_arguments.insert(pa_arguments.begin() + 19, xattention_stride);
        } else {
            auto xattention_threshold = v0::Constant::create(element::f32, Shape{0}, {});
            pa_arguments.insert(pa_arguments.begin() + 17, xattention_threshold);
            pa_arguments.insert(pa_arguments.begin() + 18, v0::Constant::create(element::i32, Shape{}, {0}));
            pa_arguments.insert(pa_arguments.begin() + 19, v0::Constant::create(element::i32, Shape{}, {0}));
        }

        // For now we haven't seen sinks in any other model than gpt-oss, so taking -3 is generally safe
        // as there's going to be num_q_heads at -3.
        if (pattern_map.count(sinks)) {
            const auto& sinks_val = pattern_map.at(sinks);
            if (sinks_val.get_partial_shape()[-3] == real_q.get_partial_shape()[-3]) {
                pa_arguments.insert(pa_arguments.begin() + 20, sinks_val.get_node_shared_ptr());
            } else {
                pa_arguments.insert(pa_arguments.begin() + 20,
                                    v0::Constant::create(real_q.get_element_type(), Shape{0, 0, 0, 0}, {}));
            }
        } else {
            pa_arguments.insert(pa_arguments.begin() + 20,
                                v0::Constant::create(real_q.get_element_type(), Shape{0, 0, 0, 0}, {}));
        }

        if (options.allow_adaptive_rkv) {
            auto adaptive_rkv_start_size = pa_params.add("adaptive_rkv_start_size", element::i32, PartialShape{});
            OPENVINO_ASSERT(
                adaptive_rkv_start_size,
                "No adaptive_rkv_start_size input found. For using Adaptive R-KV, the model have to contain "
                "an additional input (Parameter) called adaptive_rkv_start_size.");
            auto adaptive_rkv_evictable_sizes =
                pa_params.add("adaptive_rkv_evictable_sizes", element::i32, PartialShape{-1});
            OPENVINO_ASSERT(
                adaptive_rkv_evictable_sizes,
                "No adaptive_rkv_evictable_sizes input found. For using Adaptive R-KV, the model have to contain "
                "an additional input (Parameter) called adaptive_rkv_evictable_sizes.");
            pa_arguments.insert(pa_arguments.begin() + 21, adaptive_rkv_start_size);
            pa_arguments.insert(pa_arguments.begin() + 22, adaptive_rkv_evictable_sizes);

            auto adaptive_rkv_diversity_block_set_indices_name =
                "adaptive_rkv_diversity_block_set_indices." + std::to_string(m_layer_index);
            auto adaptive_rkv_diversity_block_set_indices =
                pa_params.add(adaptive_rkv_diversity_block_set_indices_name, element::i32, PartialShape{-1});
            pa_arguments.insert(pa_arguments.begin() + 23, adaptive_rkv_diversity_block_set_indices);

            auto adaptive_rkv_diversity_block_set_indices_begins_name =
                "adaptive_rkv_diversity_block_set_indices_begins." + std::to_string(m_layer_index);
            auto adaptive_rkv_diversity_block_set_indices_begins =
                pa_params.add(adaptive_rkv_diversity_block_set_indices_begins_name, element::i32, PartialShape{-1});
            pa_arguments.insert(pa_arguments.begin() + 24, adaptive_rkv_diversity_block_set_indices_begins);

        } else {
            pa_arguments.insert(pa_arguments.begin() + 21, v0::Constant::create(element::i32, Shape{}, {0}));
            pa_arguments.insert(pa_arguments.begin() + 22, v0::Constant::create(element::i32, Shape{0}, {}));
            pa_arguments.insert(pa_arguments.begin() + 23, v0::Constant::create(element::i32, Shape{0}, {}));
            pa_arguments.insert(pa_arguments.begin() + 24, v0::Constant::create(element::i32, Shape{0}, {}));
        }

        // Meant to be used for Gemma family models with bidirectional image attention. If the condition is met for
        // other models (ex. BERT) it's probably unintended behavior, as token_type_ids has been historically used
        // in different contexts.
        auto token_type_ids_param = pa_params.get("token_type_ids");
        if (token_type_ids_param && depends_on(sdpa_node->input_value(3), token_type_ids_param.get())) {
            std::shared_ptr<ov::Node> token_type_ids = token_type_ids_param;
            if (token_type_ids->get_element_type() != element::i32) {
                token_type_ids = std::make_shared<v0::Convert>(token_type_ids, element::i32);
            }
            pa_arguments.insert(pa_arguments.begin() + 25, token_type_ids);
        } else {
            pa_arguments.insert(pa_arguments.begin() + 25, v0::Constant::create(element::i32, Shape{0}, {}));
        }

        if (options.allow_qq_bias) {
            auto qq_bias = pa_params.add("qq_bias", element::u8, PartialShape{-1});
            OPENVINO_ASSERT(qq_bias,
                            "No qq_bias input found. For using QQ bias, the model have to contain "
                            "an additional input (Parameter) called qq_bias.");
            auto qq_bias_begins = pa_params.add("qq_bias_begins", element::i32, PartialShape{-1});
            OPENVINO_ASSERT(qq_bias_begins,
                            "No qq_bias_begins input found. For using QQ bias, the model have to contain "
                            "an additional input (Parameter) called qq_bias_begins.");
            pa_arguments.insert(pa_arguments.begin() + 26, qq_bias);
            pa_arguments.insert(pa_arguments.begin() + 27, qq_bias_begins);
        } else {
            pa_arguments.insert(pa_arguments.begin() + 26, v0::Constant::create(element::u8, Shape{0}, {}));
            pa_arguments.insert(pa_arguments.begin() + 27, v0::Constant::create(element::i32, Shape{0}, {}));
        }
        OPENVINO_ASSERT(pa_arguments.size() == 28);
        if (relative_bias) {
            const auto heads = relative_bias->table.get_partial_shape()[1].get_length();
            // [tokens, H, 1, X] -> [tokens, H, X]
            const auto flatten = [&](const ov::Output<ov::Node>& value) {
                return std::make_shared<v1::Reshape>(
                    value,
                    v0::Constant::create(element::i64,
                                         Shape{3},
                                         std::vector<int64_t>{0, heads, value.get_partial_shape()[3].get_length()}),
                    true);
            };
            // Subtracting after the reshape keeps GPU from fusing the per-row sink into the table MatMul, which
            // gives wrong rows on Xe2 for long prompts (CVS-200957). Subtract on the MatMul once it is fixed.
            const auto shifted =
                std::make_shared<v1::Subtract>(flatten(relative_bias->table), flatten(relative_bias->sink));
            pa_arguments.push_back(std::make_shared<v0::Convert>(shifted, sdpa_node->get_input_element_type(3)));
        } else {
            pa_arguments.push_back(v0::Constant::create(element::f32, Shape{0}, {}));  // relative_bias
        }
        OPENVINO_ASSERT(pa_arguments.size() == 29);

        auto paged_attention =
            std::make_shared<ov::op::PagedAttentionExtension>(pa_arguments, kv_params.write_kv_cache);
        paged_attention->get_rt_info()["num_k_heads"] = num_k_heads;
        paged_attention->get_rt_info()["k_head_size"] = k_head_size;
        paged_attention->get_rt_info()["num_v_heads"] = num_v_heads;
        paged_attention->get_rt_info()["v_head_size"] = v_head_size;

        // The output shape of PagedAttention will be converted to [batch, 1, head_num, head_size_v], the head_size_v
        // may be different from head_size_q/head_size_k. The head_size_v could be got from the shape of value input
        auto hidden_dim_v = std::make_shared<v8::Gather>(std::make_shared<v3::ShapeOf>(v_target_layout),
                                                         v0::Constant::create(element::i64, Shape{}, {-1}),
                                                         v0::Constant::create(element::i64, Shape{}, {0}));

        auto pa_shape = std::make_shared<v0::Concat>(
            OutputVector{
                v0::Constant::create(element::i64, Shape{1}, {0}),
                v0::Constant::create(element::i64, Shape{1}, {1}),
                v0::Constant::create(element::i64, Shape{1}, {-1}),
                std::make_shared<v0::Unsqueeze>(hidden_dim_v, v0::Constant::create(element::i64, Shape{}, {0})),
            },
            0);
        auto pa_reshape = std::make_shared<v1::Reshape>(paged_attention->output(0), pa_shape, true);
        auto pa_transpose = std::make_shared<v1::Transpose>(pa_reshape, kv_transpose_order);
        if (options.use_score_outputs) {
            auto score_name = "scores." + std::to_string(m_layer_index);
            results.add(score_name, paged_attention->output(1));
        }

        if (options.allow_adaptive_rkv) {
            auto similarity_name = "adaptive_rkv_diversity." + std::to_string(m_layer_index);
            results.add(similarity_name, paged_attention->output(2));
        }

        pa_transpose->set_friendly_name(sdpa_node->get_friendly_name());
        replace_node(m.get_match_root(), pa_transpose);
        m_layer_index += 1;
        return true;
    };

    auto m = std::make_shared<Matcher>(sdpa_variants, matcher_name);
    register_matcher(m, callback);
}
