// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <limits>
#include <map>
#include <tuple>
#include <variant>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/gather_nd.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/opsets/opset6_decl.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/pass/node_registry.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/common_util.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"
#include "transformations/symbolic_transformations/utils.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::pass {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v7 = ov::op::v7;
namespace v8 = ov::op::v8;
namespace v15 = ov::op::v15;
namespace op_util = ov::op::util;

RoPEFusion::RoPEFusion(bool support_2d_rope) : m_support_2d_rope(support_2d_rope) {}

bool RoPEFusion::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(RoPEFusion);
    ov::pass::SymbolicOptimizations symbolic_optimizations(false, get_pass_config());

    auto symbolic_ctx_manager = symbolic_optimizations.get_manager();

    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionFlux>(true);
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionFlux>(false);
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionPackedPairs>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionGPTNEOX>(4);
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionGPTNEOX>(3);
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionGPTJ>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionGPTOSS>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionCohere>();
    // optional heads & tails are fused in separate matcher pass,
    // after RoPENode has been created.
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionCosSinPreprocess>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionIOSlicing>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionPreprocess>();

    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionChatGLM>(false);
    if (m_support_2d_rope) {
        symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionChatGLM>(true);
        symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionChatGLMHF>();
    }
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionQwen>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionLtxVideo>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionSliceAssign>();
    // after the model-specific matchers, which may cover the same subgraph
    symbolic_ctx_manager->register_pass<ov::pass::RoPEFusionInterleavedGather>();
    symbolic_ctx_manager->register_pass<ov::pass::RoPEShareCosSin>();
    return symbolic_optimizations.run_on_model(model);
}

static std::shared_ptr<ov::Node> gen_chatglm_const() {
    using namespace pattern;

    auto pred = value_matches("-1, head_cnt, 1, ndims/2, 1") || value_matches("1, -1, head_cnt, ndims/2, 1") ||
                value_matches("0, 0, 0, ndims/2, 1") || value_matches("-1, batch, head_cnt, ndims/2, 1");
    return pattern::wrap_type<v0::Constant>(pred);
}

RoPEFusionFlux::RoPEFusionFlux(bool num_heads_transposed) {
    MATCHER_SCOPE(RoPEFusionFlux);
    // x[?,24,?,128 | [?,?,24,128]]
    // x1 = reshape(x, [?,24,?,64,2] | [?,?,24,64,2])
    // x1_0, x1_1 = split(x1, -1)
    // x2 = concat(x1_0, x1_1 * (-1), -1)
    // x3 = reshape(x2, [?,24,?,128] | [?,?,24,128])
    // y1 = x * t_cos
    // y2 = x3 * t_sin
    // y = y1 + y2
    std::string num_heads_pattern = num_heads_transposed ? "?, num_heads, ?" : "?, ?, num_heads";
    auto x =
        pattern::any_input(pattern::rank_equals(4) && pattern::shape_matches("[" + num_heads_pattern + ", head_size]"));
    auto t_cos = pattern::any_input(pattern::rank_equals(4));
    auto t_sin = pattern::any_input(pattern::rank_equals(4));

    auto x1 = pattern::wrap_type<opset1::Reshape>({x, pattern::any_input()},
                                                  pattern::shape_matches("[" + num_heads_pattern + ", ?, 2]"));
    auto split = pattern::wrap_type_strict_index<opset1::Split>({x1, -1}, {{"num_splits", 2}});

    // 3 versions of mulitply by -1 depending on transformations execution prior to this pass
    auto opt_squeeze = pattern::optional<opset1::Squeeze>({split->output(1), -1});
    auto x1_1_neg = pattern::wrap_type<opset1::Multiply>({opt_squeeze, -1}, {{"auto_broadcast", "numpy"}});
    auto opt_squeeze_1 = pattern::optional<opset1::Squeeze>({x1_1_neg, -1});
    auto opt_unsqueeze = pattern::optional<opset1::Unsqueeze>({opt_squeeze_1, -1});

    auto x2 = pattern::wrap_type<opset1::Concat>({opt_unsqueeze, split->output(0)}, {{"axis", -1}});
    auto x3 = pattern::wrap_type<opset1::Reshape>({x2, pattern::any_input()},
                                                  pattern::shape_matches("[" + num_heads_pattern + ", head_size]"));

    auto y1 = pattern::wrap_type<opset1::Multiply>({x, t_cos}, {{"auto_broadcast", "numpy"}});
    auto y2 = pattern::wrap_type<opset1::Multiply>({x3, t_sin}, {{"auto_broadcast", "numpy"}});

    auto result = pattern::wrap_type<opset1::Add>({y1, y2}, {{"auto_broadcast", "numpy"}});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        auto symbols = m.get_symbols();
        auto num_heads = symbols["num_heads"];
        auto head_size = symbols["head_size"];
        if (!num_heads.is_static() || !head_size.is_static()) {
            return false;
        }

        ov::op::internal::RoPE::Config config;
        config.head_cnt = static_cast<size_t>(num_heads.i());
        config.head_size = static_cast<size_t>(head_size.i());
        config.rotary_ndims = config.head_size;
        config.is_interleaved = true;
        config.output_trans0213 = false;
        config.cos_sin_ndims = static_cast<size_t>(head_size.i());

        OutputVector new_args;
        new_args.push_back(pattern_map.at(x));
        new_args.push_back(pattern_map.at(t_cos));
        new_args.push_back(pattern_map.at(t_sin));

        auto old_node = root;
        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        ov::copy_runtime_info({pattern_map.at(x1).get_node_shared_ptr(),
                               m.get_pattern_map().at(split),
                               pattern_map.at(x2).get_node_shared_ptr(),
                               pattern_map.at(x3).get_node_shared_ptr(),
                               pattern_map.at(y1).get_node_shared_ptr(),
                               pattern_map.at(y2).get_node_shared_ptr(),
                               pattern_map.at(result).get_node_shared_ptr()},
                              new_node);

        ov::replace_node(old_node, new_node);

        // this new node may match following additional matchers
        register_new_node(new_node);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

namespace {

// Returns true if the tables fold to equal constants, after negating the sides that are asked for.
bool tables_are_equal(const ov::Output<ov::Node>& left,
                      const bool negate_left,
                      const ov::Output<ov::Node>& right,
                      const bool negate_right) {
    const auto negate = [](const ov::Output<ov::Node>& table, const bool negate_table) -> ov::Output<ov::Node> {
        return negate_table ? std::make_shared<v0::Negative>(table)->output(0) : table;
    };
    const auto equal = std::make_shared<v1::Equal>(negate(left, negate_left), negate(right, negate_right));
    const auto comparison = ov::util::get_constant_from_source(equal);
    if (!comparison) {
        return false;
    }
    const auto results = comparison->cast_vector<bool>();
    return std::all_of(results.begin(), results.end(), [](const bool same) {
        return same;
    });
}

// Repeats every table value twice and reshapes the result to `table_shape`; nullptr if not constant.
std::shared_ptr<ov::Node> repeat_pair_values_in_table(const ov::Output<ov::Node>& table, const ov::Shape& table_shape) {
    const auto pair_slot =
        op_util::make_try_fold<v0::Unsqueeze>(table, v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1}));
    const auto pairs = op_util::make_try_fold<v0::Concat>(OutputVector{pair_slot, pair_slot}, -1);
    const auto target = v0::Constant::create(ov::element::i64, ov::Shape{4}, table_shape);
    return ov::util::get_constant_from_source(op_util::make_try_fold<v1::Reshape>(pairs, target, false));
}

}  // namespace

RoPEFusionPackedPairs::RoPEFusionPackedPairs() {
    MATCHER_SCOPE(RoPEFusionPackedPairs);

    auto x = pattern::any_input();
    auto packed_x = pattern::wrap_type<v1::Reshape>(
        {x, pattern::any_input()},
        pattern::has_static_dims({1, 2, 3}) && pattern::shape_matches("[?, seq, num_heads, half_rotary_ndims, 2]"));
    const auto pair_component = [&](const int index) {
        const auto pair_axis =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("4") || pattern::value_matches("-1"));
        return pattern::wrap_type<v8::Gather>({packed_x, index, pair_axis},
                                              pattern::shape_matches("[?, seq, num_heads, half_rotary_ndims]"));
    };
    auto pair_first = pair_component(0);
    auto pair_second = pair_component(1);

    const auto table_pattern = pattern::shape_matches("[seq, 1, half_rotary_ndims]") ||
                               pattern::shape_matches("[1, seq, 1, half_rotary_ndims]");
    auto cos_first = pattern::any_input(table_pattern);
    auto sin_first = pattern::any_input(table_pattern);
    auto sin_second = pattern::any_input(table_pattern);
    auto cos_second = pattern::any_input(table_pattern);

    const pattern::Attributes numpy_broadcast{{"auto_broadcast", "numpy"}};
    auto first_rotated_cos = pattern::wrap_type<v1::Multiply>({pair_first, cos_first}, numpy_broadcast);
    auto first_rotated_sin = pattern::wrap_type<v1::Multiply>({pair_second, sin_first}, numpy_broadcast);
    auto rotated_first = pattern::wrap_type<v1::Add, v1::Subtract>({first_rotated_cos, first_rotated_sin});
    auto second_rotated_sin = pattern::wrap_type<v1::Multiply>({pair_first, sin_second}, numpy_broadcast);
    auto second_rotated_cos = pattern::wrap_type<v1::Multiply>({pair_second, cos_second}, numpy_broadcast);
    auto rotated_second = pattern::wrap_type<v1::Add, v1::Subtract>({second_rotated_sin, second_rotated_cos});

    // The [..., 1] inputs and the [..., 2] output pin the Concat to the innermost axis.
    const auto stack_on_pair_axis = [](const std::shared_ptr<ov::Node>& rotated) {
        return pattern::wrap_type<v0::Unsqueeze, v1::Reshape>(
            {rotated, pattern::any_input()},
            pattern::shape_matches("[?, seq, num_heads, half_rotary_ndims, 1]"));
    };
    auto first_stacked = stack_on_pair_axis(rotated_first);
    auto second_stacked = stack_on_pair_axis(rotated_second);
    auto packed_rotated =
        pattern::wrap_type<v0::Concat>({first_stacked, second_stacked},
                                       pattern::shape_matches("[?, seq, num_heads, half_rotary_ndims, 2]"));

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto root = m.get_match_root();
        if (transformation_callback(root)) {
            return false;
        }

        const auto& symbols = m.get_symbols();
        const auto& seq = symbols.at("seq");
        const auto& num_heads = symbols.at("num_heads");
        const auto& half_rotary_ndims = symbols.at("half_rotary_ndims");
        if (seq.i() == 0 || num_heads.i() == 0 || half_rotary_ndims.i() == 0) {
            return false;
        }
        const auto head_size = 2 * static_cast<size_t>(half_rotary_ndims.i());

        // Tables are compared by value: a Subtract may be rewritten into an Add over a negated table.
        const auto first_is_sub = ov::is_type<v1::Subtract>(pattern_map.at(rotated_first).get_node_shared_ptr());
        const auto second_is_sub = ov::is_type<v1::Subtract>(pattern_map.at(rotated_second).get_node_shared_ptr());
        const auto cos = pattern_map.at(cos_first);
        const auto sin = pattern_map.at(sin_second);
        if (!tables_are_equal(cos, false, pattern_map.at(cos_second), second_is_sub) ||
            !tables_are_equal(sin, false, pattern_map.at(sin_first), !first_is_sub)) {
            return false;
        }

        const auto table_shape = ov::Shape{1, static_cast<size_t>(seq.i()), 1, head_size};
        const auto cos_table = repeat_pair_values_in_table(cos, table_shape);
        const auto sin_table = repeat_pair_values_in_table(sin, table_shape);
        if (!cos_table || !sin_table) {
            return false;
        }

        const auto head_shape =
            v0::Constant::create(ov::element::i64,
                                 ov::Shape{4},
                                 std::vector<int64_t>{-1, seq.i(), num_heads.i(), static_cast<int64_t>(head_size)});
        const auto head_major = std::make_shared<v1::Reshape>(pattern_map.at(x), head_shape, false);

        ov::op::internal::RoPE::Config config;
        config.is_interleaved = true;
        config.head_cnt = static_cast<size_t>(num_heads.i());
        config.head_size = head_size;
        config.rotary_ndims = head_size;
        config.cos_sin_ndims = head_size;
        const auto rope =
            std::make_shared<ov::op::internal::RoPE>(OutputVector{head_major, cos_table, sin_table}, config);

        const auto packed_shape =
            v0::Constant::create(ov::element::i64,
                                 ov::Shape{5},
                                 std::vector<int64_t>{-1, seq.i(), num_heads.i(), half_rotary_ndims.i(), 2});
        const auto packed = std::make_shared<v1::Reshape>(rope->output(0), packed_shape, false);

        ov::copy_runtime_info({pattern_map.at(packed_x).get_node_shared_ptr(),
                               pattern_map.at(pair_first).get_node_shared_ptr(),
                               pattern_map.at(pair_second).get_node_shared_ptr(),
                               pattern_map.at(first_rotated_cos).get_node_shared_ptr(),
                               pattern_map.at(first_rotated_sin).get_node_shared_ptr(),
                               pattern_map.at(rotated_first).get_node_shared_ptr(),
                               pattern_map.at(second_rotated_sin).get_node_shared_ptr(),
                               pattern_map.at(second_rotated_cos).get_node_shared_ptr(),
                               pattern_map.at(rotated_second).get_node_shared_ptr(),
                               root},
                              {head_major, rope, packed});
        packed->set_friendly_name(root->get_friendly_name());

        ov::replace_node(root, packed);
        register_new_node(rope);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(packed_rotated, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionGPTNEOX::RoPEFusionGPTNEOX(int rank) {
    MATCHER_SCOPE(RoPEFusionGPTNEOX);

    // rope pattern matching triggers a little design flaw:
    //   y1 = mul(x, cos)
    //   y2 = mul(x, sin)
    //   y = add(y1, y2)
    // there is a chance that in 'y1' branch, pattern x is mapped to actual value of cos (mul is commutable)
    // this leads to the matching failure of 'y2' branch, because cos didn't appear in that
    // branch.
    // so here we use a WA, only match the path of rotate_hal(x)*sin and check the x*cos path
    // in the callback
    auto x = pattern::any_input(pattern::rank_equals(rank));
    auto x_or_cos1 = pattern::any_input(pattern::rank_equals(rank));
    auto x_or_cos2 = pattern::any_input(pattern::rank_equals(rank));
    auto t_sin = pattern::any_input(pattern::rank_equals(rank));

    auto varsplit = pattern::wrap_type_strict_index<v1::VariadicSplit>({x, rank - 1, {"half_ndims", "?"}});

    auto int32_max = std::numeric_limits<std::int32_t>::max();

    auto x2 = op_util::NewGenSlice(x, "half_ndims", int32_max, 1, rank - 1);
    auto minus_one = pattern::wrap_type<v0::Constant>(pattern::value_matches("-1"));
    auto minus_one_convert = pattern::optional<v0::Convert>({minus_one});
    auto x2neg =
        pattern::wrap_type<v1::Multiply>({x2 | varsplit->output(1), minus_one_convert}, {{"auto_broadcast", "numpy"}});
    auto x1 = op_util::NewGenSlice(x, 0, "half_ndims", 1, rank - 1);
    auto x_rotate_half = pattern::wrap_type<v0::Concat>({x2neg, x1 | varsplit->output(0)}, {{"axis", -1}});

    auto mul_cos = pattern::wrap_type<v1::Multiply>({x_or_cos1, x_or_cos2}, {{"auto_broadcast", "numpy"}});
    auto mul_sin = pattern::wrap_type<v1::Multiply>({x_rotate_half, t_sin}, {{"auto_broadcast", "numpy"}});

    auto result = pattern::wrap_type<v1::Add>({mul_cos, mul_sin}, {{"auto_broadcast", "numpy"}});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        // check mul(x, cos) exists
        Output<Node> v_cos;
        const auto& x_or_cos1_val = pattern_map.at(x_or_cos1);
        const auto& x_or_cos2_val = pattern_map.at(x_or_cos2);
        const auto& x_val = pattern_map.at(x);
        if (x_or_cos1_val == x_val) {
            v_cos = x_or_cos2_val;
        } else if (x_or_cos2_val == x_val) {
            v_cos = x_or_cos1_val;
        } else {
            // not a RoPE
            return false;
        }

        auto symbols = m.get_symbols();
        const auto& half_ndims = symbols["half_ndims"];
        if (!half_ndims.is_integer()) {
            return false;
        }

        ov::op::internal::RoPE::Config config;
        OutputVector new_args;
        if (rank == 3) {
            config.support_3d_rope = true;
        }
        config.rotary_ndims = 2ul * static_cast<size_t>(half_ndims.i());

        new_args.push_back(x_val);
        new_args.push_back(v_cos);
        new_args.push_back(pattern_map.at(t_sin));
        auto old_node = root;
        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        ov::copy_runtime_info({pattern_map.at(x2neg).get_node_shared_ptr(),
                               pattern_map.at(x_rotate_half).get_node_shared_ptr(),
                               pattern_map.at(mul_cos).get_node_shared_ptr(),
                               pattern_map.at(mul_sin).get_node_shared_ptr(),
                               pattern_map.at(result).get_node_shared_ptr()},
                              new_node);
        ov::replace_node(old_node, new_node);

        // this new node may match following additional matchers
        register_new_node(new_node);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionCosSinPreprocess::RoPEFusionCosSinPreprocess() {
    MATCHER_SCOPE(RoPEFusionCosSinPreprocess);

    auto cos_const = pattern::wrap_type<v0::Constant>(pattern::type_matches(element::f32));
    auto sin_const = pattern::wrap_type<v0::Constant>(pattern::type_matches(element::f32));

    auto node_batch_size = pattern::any_input(pattern::type_matches(element::i32) && pattern::shape_matches("[1]"));
    auto tile_batch = pattern::any_input(pattern::type_matches(element::i32) && pattern::shape_matches("[1]"));
    auto gather_positions = pattern::any_input(pattern::type_matches(element::i32) && pattern::rank_equals(4));

    auto prepare_cos_sin_gptneox = [&](std::shared_ptr<Node> const_tab) {
        auto slice = pattern::wrap_type<v8::Slice>({const_tab, {0}, node_batch_size, {1}, {0}});
        auto strided_slice = op_util::NewGenStridedSlice(const_tab, {0}, node_batch_size, {1}, 0);
        return pattern::wrap_type<ov::op::v6::GatherElements>({strided_slice | slice, gather_positions}, {{"axis", 2}});
    };

    auto seq_len = pattern::any_input(pattern::type_matches(element::i32) && pattern::shape_matches("[1]"));
    auto gather_positions_2d = pattern::any_input(pattern::type_matches(element::i32) && pattern::rank_equals(2));

    auto prepare_cos_sin_llama = [&](std::shared_ptr<Node> const_tab) {
        auto ScatterUpdate = pattern::wrap_type<v3::ScatterUpdate>({{0, 0, 0}, 2, seq_len, 0});
        auto slice_Slice = pattern::wrap_type<v8::Slice>({const_tab, {0}, seq_len, {1}, {2}});
        auto slice_StridedSlice = op_util::NewGenStridedSlice(const_tab, {0, 0, 0}, ScatterUpdate, {1, 1, 1}, 2);
        auto squeeze = pattern::wrap_type<v1::Reshape>({slice_StridedSlice | slice_Slice, pattern::any_input()},
                                                       pattern::shape_matches("[?, head_dims]"));
        auto index_Gather = pattern::wrap_type<v8::Gather>({squeeze, gather_positions_2d, 0}, {{"batch_dims", 0}});

        // another simplified pattern for gathering at position_ids
        auto slice_Slice2 = pattern::wrap_type<v8::Slice>({const_tab, {0}, seq_len, {1}, {0}});
        auto slice_StridedSlice2 = op_util::NewGenStridedSlice(const_tab, {0}, seq_len, {1}, 0);
        auto index_Gather2 =
            pattern::wrap_type<v8::Gather>({slice_Slice2 | slice_StridedSlice2, gather_positions_2d, 0},
                                           {{"batch_dims", 0}});

        auto unsqueeze = pattern::wrap_type<v1::Reshape>({index_Gather | index_Gather2, pattern::any_input()},
                                                         pattern::shape_matches("[1, 1, ?, head_dims]"));
        auto unsqueeze2 = pattern::wrap_type<v0::Unsqueeze>({index_Gather2, 1});

        return unsqueeze2 | unsqueeze;
    };

    auto cos_tab = prepare_cos_sin_gptneox(cos_const) | prepare_cos_sin_llama(cos_const);
    auto sin_tab = prepare_cos_sin_gptneox(sin_const) | prepare_cos_sin_llama(sin_const);

    auto x = pattern::any_input(pattern::rank_equals(4));
    auto rope = pattern::wrap_type<ov::op::internal::RoPE>({x, cos_tab, sin_tab});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();
        auto rope_node = as_type_ptr<ov::op::internal::RoPE>(pattern_map.at(rope).get_node_shared_ptr());
        if (!rope_node)
            return false;

        if (pattern_map.count(cos_const)) {
            rope_node->set_argument(1, pattern_map.at(cos_const));
        }
        if (pattern_map.count(sin_const)) {
            rope_node->set_argument(2, pattern_map.at(sin_const));
        }

        auto config = rope_node->get_config();
        if (pattern_map.count(gather_positions)) {
            auto arg_id = rope_node->get_input_size();
            rope_node->set_argument(arg_id, pattern_map.at(gather_positions));
            config.gather_position_arg_id = static_cast<int>(arg_id);
        } else if (pattern_map.count(gather_positions_2d)) {
            auto arg_id = rope_node->get_input_size();
            rope_node->set_argument(arg_id, pattern_map.at(gather_positions_2d));
            config.gather_position_arg_id = static_cast<int>(arg_id);
        }
        rope_node->set_config(config);
        rope_node->validate_and_infer_types();
        register_new_node(rope_node);
        return true;
    };
    auto m = std::make_shared<pattern::Matcher>(rope, matcher_name);
    this->register_matcher(m, callback);
}

// only a fraction of head_size is rotary-embedded
RoPEFusionIOSlicing::RoPEFusionIOSlicing() {
    MATCHER_SCOPE(RoPEFusionIOSlicing);
    auto int32_max = std::numeric_limits<std::int32_t>::max();
    auto data = pattern::any_input(pattern::rank_equals(4));
    auto varsplit = pattern::wrap_type_strict_index<v1::VariadicSplit>({data, 3, {"ndims", "?"}});

    auto x = op_util::NewGenSlice(data, 0, "ndims", 1, 3);
    auto y = op_util::NewGenSlice(data, "ndims", int32_max, 1, 3);
    auto x_emb = pattern::wrap_type<ov::op::internal::RoPE>(
                     {x | varsplit->output(0), pattern::any_input(), pattern::any_input()}) |
                 pattern::wrap_type<ov::op::internal::RoPE>(
                     {x | varsplit->output(0), pattern::any_input(), pattern::any_input(), pattern::any_input()});
    auto result = pattern::wrap_type<v0::Concat>({x_emb, y | varsplit->output(1)}, {{"axis", -1}});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        auto rope_node = as_type_ptr<ov::op::internal::RoPE>(root->input_value(0).get_node_shared_ptr());
        if (!rope_node)
            return false;

        auto symbols = m.get_symbols();
        auto ndims = symbols["ndims"];
        if (!ndims.is_static() || !ndims.is_integer())
            return false;

        const auto& config = rope_node->get_config();
        if (config.rotary_ndims != static_cast<size_t>(ndims.i()))
            return false;

        // remove slice & concat
        rope_node->input(0).replace_source_output(pattern_map.at(data));
        rope_node->set_friendly_name(root->get_friendly_name());
        ov::copy_runtime_info({rope_node, pattern_map.at(result).get_node_shared_ptr()}, rope_node);
        ov::replace_node(root, rope_node);

        rope_node->validate_and_infer_types();
        register_new_node(rope_node);
        return true;
    };
    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

// gptneox-preprocess of input data
RoPEFusionPreprocess::RoPEFusionPreprocess() {
    MATCHER_SCOPE(RoPEFusionPreprocess);

    // Pattern for input to be sliced (for models with combined QKV projection). Axis 3 must
    // be static so a negative Slice/StridedSlice bound can be resolved against its extent.
    auto input_to_slice = pattern::any_input(pattern::rank_equals(4) && pattern::has_static_dim(3));
    // Pattern for input to be transposed (for models that transpose before RoPE)
    auto input_to_trans = pattern::any_input(pattern::rank_equals(4));

    // Slice input if needed: [B, L, H, S] -> [B, L', H, S]
    auto input_slice = op_util::NewGenSlice(input_to_slice, {"slice_start"}, {"slice_stop"}, 1, 3);

    // Transpose input if needed: [B, L, H, S] -> [B, H, L, S]
    auto x = pattern::wrap_type<v1::Transpose>({input_slice | input_to_trans, {0, 2, 1, 3}});

    // RoPE node: supports both 3 and 4 inputs
    auto result = pattern::wrap_type<ov::op::internal::RoPE>({x, pattern::any_input(), pattern::any_input()}) |
                  pattern::wrap_type<ov::op::internal::RoPE>(
                      {x, pattern::any_input(), pattern::any_input(), pattern::any_input()});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();
        auto rope_node = as_type_ptr<ov::op::internal::RoPE>(root);
        if (!rope_node)
            return false;

        auto symbols = m.get_symbols();
        auto slice_start = symbols["slice_start"];
        auto slice_stop = symbols["slice_stop"];

        auto config = rope_node->get_config();
        if (pattern_map.count(input_to_slice) && slice_start.is_integer() && slice_stop.is_integer()) {
            // Axis 3 is static (guaranteed by input_to_slice's predicate); resolve the
            // negative bounds against its real extent before storing as size_t offsets.
            const auto& sliced_input = pattern_map.at(input_to_slice);
            const auto extent = sliced_input.get_partial_shape()[3].get_length();
            auto start = ov::util::normalize(slice_start.i(), extent);
            auto stop = ov::util::normalize(slice_stop.i(), extent);
            if (start < 0 || stop <= start || stop > extent)
                return false;
            config.slice_start = static_cast<size_t>(start);
            config.slice_stop = static_cast<size_t>(stop);
            config.input_trans0213 = true;
            rope_node->input(0).replace_source_output(sliced_input);
        } else if (pattern_map.count(input_to_trans)) {
            config.input_trans0213 = true;
            rope_node->input(0).replace_source_output(pattern_map.at(input_to_trans));
        } else {
            return false;
        }
        rope_node->set_config(config);
        rope_node->validate_and_infer_types();
        register_new_node(rope_node);
        return true;
    };
    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

auto const_idx_predicate = [](pattern::PatternSymbolMap&, const ov::Output<ov::Node>& out) {
    if (auto const_node = ov::as_type_ptr<ov::opset1::Constant>(out.get_node_shared_ptr())) {
        const auto& vec = const_node->get_vector<int32_t>();
        int32_t v = 0;
        for (size_t i = 0; i < vec.size(); i += 2, v++)
            if (vec[i] != v || vec[i + 1] != v)
                return false;
        return true;
    }
    return false;
};

static std::shared_ptr<ov::Node> repeat_interleave_pattern(const ov::Output<ov::Node>& var_split_output) {
    auto unsqueeze = pattern::wrap_type<ov::opset1::Reshape>({var_split_output, {"dim0", "dim1", "1", "32"}}) |
                     pattern::wrap_type<ov::opset1::Unsqueeze>({var_split_output, 2});
    // repeate cos/sin table
    auto const_idx =
        pattern::wrap_type<ov::opset1::Constant>(pattern::type_matches(ov::element::i32) && const_idx_predicate);
    return pattern::wrap_type<ov::opset8::Gather>({unsqueeze, const_idx, 3}, {{"batch_dims", 0}});
}

RoPEFusionGPTJ::RoPEFusionGPTJ() {
    MATCHER_SCOPE(RoPEFusionGPTJ);

    auto gather_sin_cos = pattern::any_input(pattern::type_matches(ov::element::f32));
    auto varsplit = pattern::wrap_type_strict_index<opset1::VariadicSplit>({gather_sin_cos, -1, {"ndims/2", "-1"}});
    auto repeat_interleave_sin = repeat_interleave_pattern(varsplit->output(0));
    auto repeat_interleave_cos = repeat_interleave_pattern(varsplit->output(1));

    auto view_Reshape = pattern::any_input(pattern::rank_equals(4));
    auto slice_Slice_965 = op_util::NewGenSlice(view_Reshape, 0, "ndims", 1, 3);
    // view_Reshape : B,L,H,S
    auto varsplit_view_Reshape =
        pattern::wrap_type_strict_index<opset1::VariadicSplit>({view_Reshape, 3, {"ndims", "end"}});
    // x interleave (-x[:,:,:, 1::2], x[:,:,:, 0::2])
    auto slice_Slice_1174 = op_util::NewGenSlice(slice_Slice_965 | varsplit_view_Reshape->output(0), 1, INT_MAX, 2, 3);

    auto neg_Multiply_1177 =
        pattern::wrap_type<opset1::Multiply>({slice_Slice_1174, -1.0f}, {{"auto_broadcast", "numpy"}});
    auto Unsqueeze_65524 = pattern::wrap_type<opset1::Unsqueeze>({neg_Multiply_1177, -1});
    auto Unsqueeze_28998 = pattern::wrap_type<opset1::Reshape>({neg_Multiply_1177, {"-1", "1", "head_num", "32", "1"}},
                                                               {{"special_zero", false}});

    auto slice_Slice_1168 = op_util::NewGenSlice(slice_Slice_965 | varsplit_view_Reshape->output(0), 0, INT_MAX, 2, 3);
    auto Unsqueeze_65525 = pattern::wrap_type<opset1::Unsqueeze>({slice_Slice_1168, -1});
    auto Unsqueeze_28999 = pattern::wrap_type<opset1::Reshape>({slice_Slice_1168, {"-1", "1", "head_num", "32", "1"}},
                                                               {{"special_zero", false}});
    auto stack_1182 =
        pattern::wrap_type<opset1::Concat>({Unsqueeze_65524 | Unsqueeze_28998, Unsqueeze_65525 | Unsqueeze_28999},
                                           {{"axis", -1}});

    auto ShapeOf_169068 = pattern::wrap_type<opset1::ShapeOf>({stack_1182});
    auto flatten_Slice_1194 = op_util::NewGenSlice(ShapeOf_169068, 0, 3, 1, 0);
    auto flatten_Concat_1197 = pattern::wrap_type<opset1::Concat>({flatten_Slice_1194, {-1}}, {{"axis", 0}});
    // If with special zero, no need to use shapeof to get full shape
    auto flatten_Reshape_1198 = pattern::wrap_type<opset1::Reshape>({stack_1182, flatten_Concat_1197});
    auto flatten_Reshape_Zero =
        pattern::wrap_type<opset1::Reshape>({stack_1182, pattern::any_input()}, {{"special_zero", true}});

    // x*cos [B,L,H,ndims]
    auto mul_cos = pattern::wrap_type<opset1::Multiply>(
        {slice_Slice_965 | varsplit_view_Reshape->output(0), repeat_interleave_cos},
        {{"auto_broadcast", "numpy"}});
    auto mul_sin =
        pattern::wrap_type<opset1::Multiply>({flatten_Reshape_1198 | flatten_Reshape_Zero, repeat_interleave_sin},
                                             {{"auto_broadcast", "numpy"}});

    // *cos + *sin
    auto rotary_emb = pattern::wrap_type<opset1::Add>({mul_cos, mul_sin}, {{"auto_broadcast", "numpy"}});

    auto slice_Slice_971 = op_util::NewGenSlice(view_Reshape, "ndims", INT_MAX, 1, 3);
    auto result = pattern::wrap_type<opset1::Concat>({rotary_emb, slice_Slice_971 | varsplit_view_Reshape->output(1)},
                                                     {{"axis", -1}});

    matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();
        auto symbols = m.get_symbols();

        auto ndims = symbols["ndims"];
        auto ndims_over_2 = symbols["ndims/2"];
        if (!ndims.is_integer() || !ndims_over_2.is_integer() || ndims_over_2.i() * 2 != ndims.i()) {
            return false;
        }

        ov::op::internal::RoPE::Config config;
        OutputVector new_args;
        NodeVector rt_from = {m.get_pattern_map().at(varsplit),
                              pattern_map.at(repeat_interleave_sin).get_node_shared_ptr(),
                              pattern_map.at(repeat_interleave_cos).get_node_shared_ptr(),
                              pattern_map.at(neg_Multiply_1177).get_node_shared_ptr(),
                              pattern_map.at(stack_1182).get_node_shared_ptr(),
                              pattern_map.at(mul_cos).get_node_shared_ptr(),
                              pattern_map.at(mul_sin).get_node_shared_ptr(),
                              pattern_map.at(rotary_emb).get_node_shared_ptr(),
                              pattern_map.at(result).get_node_shared_ptr()};
        config.rotary_ndims = static_cast<size_t>(ndims.i());
        config.use_rope_cache = true;
        config.cos_sin_ndims = static_cast<size_t>(ndims_over_2.i());

        // Fuse output transpose to Rope.
        auto root_target_inputs = root->output(0).get_target_inputs();
        if (root_target_inputs.size() == 1) {
            auto target_node = root_target_inputs.begin()->get_node()->shared_from_this();
            if (auto transpose = ov::as_type_ptr<v1::Transpose>(target_node)) {
                auto axes = transpose->input_value(1).get_node_shared_ptr();
                auto axes_const = ov::as_type_ptr<v0::Constant>(axes);
                if (axes_const && axes_const->cast_vector<int64_t>() == std::vector<int64_t>{0, 2, 1, 3}) {
                    config.output_trans0213 = true;
                    rt_from.push_back(target_node);
                    root = target_node;
                }
            }
        }
        config.is_interleaved = true;
        // input is [B,L,H,S]
        new_args.push_back(pattern_map.at(view_Reshape));
        // sin_cos table (gathered with positions) [1, L, 64]
        new_args.push_back(pattern_map.at(gather_sin_cos));
        new_args.push_back(pattern_map.at(gather_sin_cos));
        auto old_node = root;
        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        ov::copy_runtime_info(rt_from, new_node);
        ov::replace_node(old_node, new_node);
        // shapeof may be moved up from transpose to add,
        // After RoPE fusion, shapeof must be moved to the data input of RoPE otherwise extra subgraph exists
        std::shared_ptr<ov::Node> rotary_emb_node = pattern_map.at(rotary_emb).get_node_shared_ptr();
        auto rotary_emb_out = rotary_emb_node->output(0);
        if (rotary_emb_out.get_target_inputs().size() == 2) {
            for (auto& input : rotary_emb_out.get_target_inputs()) {
                if (ov::is_type<opset1::ShapeOf>(input.get_node())) {
                    input.replace_source_output(pattern_map.at(view_Reshape));
                }
            }
        }
        return true;
    };
    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionChatGLM::RoPEFusionChatGLM(const bool support_2d_rope) {
    MATCHER_SCOPE(RoPEFusionChatGLM);

    //  [seq_length, batch_size, input_size(will be cropped to match hidden state size)]
    //  [batch_size, seq_length, input_size] support_2d_rope
    auto qkv_linear = pattern::any_input(pattern::rank_equals(3));
    auto seq_length = pattern::any_input(pattern::type_matches(element::i32) && pattern::shape_matches("[1]"));
    // [max_pos_embeddings, batch_size, half_rotary_dims, 2]
    // [batch_size, max_pos_embeddings, half_rotary_dims, 2] support_2d_rope
    auto cos_sin_cache = pattern::any_input(pattern::rank_equals(4));

    auto qkv_proj =
        pattern::wrap_type<v1::VariadicSplit>({qkv_linear, -1, {"total_size_q", "total_size_k", "total_size_v"}});
    qkv_proj->set_output_size(3);
    auto reshape_pattern_const = pattern::wrap_type<v0::Constant>(pattern::value_matches("0, 0, head_cnt, head_size"));
    auto cur_key = pattern::wrap_type<v1::Reshape>({qkv_proj, reshape_pattern_const}, {{"special_zero", true}});
    std::shared_ptr<ov::Node> input_key = nullptr;
    // Extended the RoPE to a two-dimensional form to accommodate the 2D positional encoding in GLM.
    // Calculate positional embedding independent of batch and each head
    if (support_2d_rope) {
        // Get transposed key [batch, head_cnt, seq_length, head_size]
        // For Models, where SDPA to PagedAttention transformation was applied,
        // all sequences have the size == 1, we move sequences to the batch, this is the PagedAttention specific,
        // so seq_length dim will be always 1, this means that Transpose is unnecessary and Reshape op can be used.
        auto transposed_cur_key = pattern::wrap_type<v1::Reshape>({qkv_proj, {"-1", "head_cnt", "1", "head_size"}},
                                                                  {{"special_zero", false}});
        // Transpose for SDPA version:
        input_key = pattern::wrap_type<v1::Transpose>({cur_key, {0, 2, 1, 3}}) | transposed_cur_key;
    } else {
        // Get key [seq_length, batch, head_cnt, head_size]
        input_key = std::move(cur_key);
    }

    auto slice0 = op_util::NewGenSlice(input_key, 0, "ndims", 1, 3);
    auto var_split0 = pattern::wrap_type_strict_index<v1::VariadicSplit>({input_key, 3, {"ndims", "end"}});

    // rotate half
    std::shared_ptr<ov::Node> reshape0 = nullptr;
    if (support_2d_rope) {
        auto const_target_shape0 =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("0, head_cnt, 0, ndims/2, 2"));
        reshape0 = pattern::wrap_type<v1::Reshape>({slice0 | var_split0->output(0), const_target_shape0},
                                                   {{"special_zero", true}});
    } else {
        auto concat0 =
            pattern::wrap_type<v0::Concat>({seq_length, {-1}, {"head_cnt"}, {"ndims/2"}, {2}}, {{"axis", 0}});
        auto const_target_shape1 =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("0, 0, head_cnt, ndims/2, 2"));
        auto const_target_shape2 =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("seq_len, batch, head_cnt, ndims/2, 2"));
        reshape0 = pattern::wrap_type<v1::Reshape>(
            {slice0 | var_split0->output(0), concat0 | const_target_shape1 | const_target_shape2});
    }

    auto x_even = pattern::wrap_type<v8::Gather>({reshape0, 0, -1}, {{"batch_dims", 0}});
    auto x_odd = pattern::wrap_type<v8::Gather>({reshape0, 1, -1}, {{"batch_dims", 0}});

    auto var_split1 = pattern::wrap_type_strict_index<v1::VariadicSplit>({cos_sin_cache, 0, {"0", "end"}});

    std::shared_ptr<ov::Node> reshape1 = nullptr;
    if (support_2d_rope) {
        // Slice cos_sin_cache to support 2-dimentional RoPE
        auto scatter_update0 = pattern::wrap_type<v3::ScatterUpdate>({{0, 0}, {1}, seq_length, {0}}, {});
        auto slice1 = pattern::wrap_type<v8::Slice>({cos_sin_cache, {0}, seq_length, {1}, {1}});
        auto slice2 = pattern::wrap_type<v8::Slice>({cos_sin_cache, {0, 0}, scatter_update0, {1, 1}, {0}});
        auto ss_stop = pattern::wrap_type<v0::Constant>();
        auto strided_slice0 = op_util::NewGenStridedSlice(cos_sin_cache, {0, 0}, ss_stop | scatter_update0, {1, 1}, 1);

        auto concat1 = pattern::wrap_type<v0::Concat>({{-1}, {1}, seq_length, {"ndims/2"}, {2}}, {{"axis", 0}});
        auto const_target_shape3 =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("batch, 1, seq_len, ndims/2, 2"));

        // [batch, 1, seq_length, half_rotary_dims, 2]
        reshape1 = pattern::wrap_type<v1::Reshape>(
            {strided_slice0 | slice1 | slice2 | var_split1->output(0), concat1 | const_target_shape3});
    } else {
        auto concat2 = pattern::wrap_type<v0::Concat>({seq_length, {-1}, {1}, {"ndims/2"}, {2}}, {{"axis", 0}});
        auto const_target_shape4 = pattern::wrap_type<v0::Constant>(pattern::value_matches("1, -1, 1, ndims/2, 2"));
        auto const_target_shape5 =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("seq_len, batch, 1, ndims/2, 2"));

        auto slice3 = pattern::wrap_type<v8::Slice>({cos_sin_cache, {0}, seq_length, {1}, {0}});
        auto strided_slice1 = op_util::NewGenStridedSlice(cos_sin_cache, {0}, seq_length, {1}, 0);

        // [seq_length, 1, batch, half_rotary_dims, 2]
        reshape1 = pattern::wrap_type<v1::Reshape>(
            {strided_slice1 | slice3 | var_split1->output(0), concat2 | const_target_shape4 | const_target_shape5});
    }

    auto cos_tab = pattern::wrap_type<v8::Gather>({reshape1, 0, -1}, {{"batch_dims", 0}});
    auto x_even_cos = pattern::wrap_type<v1::Multiply>({x_even, cos_tab}, {{"auto_broadcast", "numpy"}});

    auto sin_tab = pattern::wrap_type<v8::Gather>({reshape1, 1, -1}, {{"batch_dims", 0}});
    auto x_odd_sin = pattern::wrap_type<v1::Multiply>({x_odd, sin_tab}, {{"auto_broadcast", "numpy"}});
    auto neg_x_odd_sin = pattern::wrap_type<v1::Multiply>({x_odd_sin, -1.000000f}, {{"auto_broadcast", "numpy"}});
    auto add0 = pattern::wrap_type<v1::Add>({x_even_cos, neg_x_odd_sin}, {{"auto_broadcast", "numpy"}});
    auto y_even = pattern::wrap_type<v0::Unsqueeze>({add0, -1}) |
                  pattern::wrap_type<v1::Reshape>({add0, gen_chatglm_const()}, {{"special_zero", false}});
    auto x_odd_cos = pattern::wrap_type<v1::Multiply>({x_odd, cos_tab}, {{"auto_broadcast", "numpy"}});
    auto x_even_sin = pattern::wrap_type<v1::Multiply>({x_even, sin_tab}, {{"auto_broadcast", "numpy"}});
    auto add1 = pattern::wrap_type<v1::Add>({x_odd_cos, x_even_sin}, {{"auto_broadcast", "numpy"}});
    auto y_odd = pattern::wrap_type<v0::Unsqueeze>({add1, -1}) |
                 pattern::wrap_type<v1::Reshape>({add1, gen_chatglm_const()}, {{"special_zero", false}});

    auto concat2 = pattern::wrap_type<v0::Concat>({y_even, y_odd}, {{"axis", -1}});

    auto shape_of0 = pattern::wrap_type<op_util::ShapeOfBase>({concat2});
    auto slice4 = op_util::NewGenSlice(shape_of0, 0, 3, 1, 0);
    auto concat3 = pattern::wrap_type<v0::Concat>({slice4, {-1}}, {{"axis", 0}});

    std::shared_ptr<ov::Node> const_target_shape6 = nullptr;
    std::shared_ptr<ov::Node> reshape2 = nullptr;
    if (support_2d_rope) {
        // [batch, head_cnt, length, half_rotary_dims, 2]
        const_target_shape6 =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("batch, head_cnt, seq_len, ndims") ||
                                             pattern::value_matches("0, head_cnt, 0, ndims"));
        reshape2 = pattern::wrap_type<v1::Reshape>({concat2, concat3 | const_target_shape6}, {{"special_zero", true}});
    } else {
        // [length, batch, head_cnt, half_rotary_dims, 2]
        auto const_target_shape7 = pattern::wrap_type<v0::Constant>(pattern::value_matches("0, 0, head_cnt, ndims"));
        const_target_shape6 =
            pattern::wrap_type<v0::Constant>(pattern::value_matches("seq_len, batch, head_cnt, ndims"));
        reshape2 = pattern::wrap_type<v1::Reshape>({concat2, concat3 | const_target_shape6 | const_target_shape7},
                                                   {{"special_zero", true}});
    }
    auto slice5 = op_util::NewGenSlice(input_key, "ndims", INT_MAX, 1, 3);

    auto concat4 = pattern::wrap_type<v0::Concat>({reshape2, slice5 | var_split0->output(1)}, {{"axis", -1}});
    auto result = concat4 | reshape2;

    matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();
        auto symbols = m.get_symbols();

        auto ndims_over_2 = symbols["ndims/2"];
        auto ndims = symbols["ndims"];
        auto head_cnt = symbols["head_cnt"];
        auto head_size = symbols["head_size"];
        auto total_size_q = symbols["total_size_q"];
        auto total_size_k = symbols["total_size_k"];

        if (!ndims_over_2.is_integer() || !ndims.is_integer() || !head_cnt.is_integer() || !head_size.is_integer() ||
            !total_size_q.is_integer() || !total_size_k.is_integer() || ndims_over_2.i() * 2 != ndims.i()) {
            return false;
        }

        ov::op::internal::RoPE::Config config;
        OutputVector new_args;
        config.rotary_ndims = static_cast<size_t>(ndims.i());
        config.is_chatglm = true;
        config.support_2d_rope = support_2d_rope;
        config.use_rope_cache = true;
        config.head_cnt = static_cast<size_t>(head_cnt.i());
        config.head_size = static_cast<size_t>(head_size.i());

        const auto& qkv_proj_node = pattern_map.at(qkv_proj);
        const size_t qkv_proj_output_id = qkv_proj_node.get_index();
        if (qkv_proj_output_id == 0) {
            // query : split output id == 0
            config.slice_start = 0;
            config.slice_stop = static_cast<size_t>(total_size_q.i());
        } else if (qkv_proj_output_id == 1) {
            // key : split output id == 1
            config.slice_start = static_cast<size_t>(total_size_q.i());
            config.slice_stop = static_cast<size_t>(config.slice_start + static_cast<size_t>(total_size_k.i()));
        } else {
            return false;
        }

        if (ov::is_type<opset1::Reshape>(root)) {
            if (config.rotary_ndims != config.head_size)
                return false;
        }

        new_args.push_back(pattern_map.at(qkv_linear));
        new_args.push_back(pattern_map.at(cos_sin_cache));
        new_args.push_back(pattern_map.at(cos_sin_cache));

        auto old_node = root;

        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        ov::copy_runtime_info({root->get_input_node_shared_ptr(0), root}, new_node);
        ov::replace_node(old_node, new_node);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

static std::shared_ptr<ov::Node> build_ChatGLMHF_interleave_pattern(std::shared_ptr<ov::Node> cos_or_sin) {
    auto transpose = pattern::wrap_type<v1::Transpose>({cos_or_sin, pattern::any_input()});
    auto reshape = pattern::wrap_type<v1::Reshape>({transpose, pattern::any_input()});
    auto multiply = pattern::wrap_type<v1::Multiply, ov::op::util::BroadcastBase>({reshape, pattern::any_input()});
    auto gather_nd = pattern::wrap_type<v8::GatherND>({multiply, pattern::any_input()});
    auto transpose_1 = pattern::wrap_type<v1::Transpose>({gather_nd, pattern::any_input()});

    auto const_idx =
        pattern::wrap_type<ov::opset1::Constant>(pattern::type_matches(ov::element::i32) && const_idx_predicate);
    auto gather = pattern::wrap_type<v8::Gather>({cos_or_sin, const_idx, -1}, {{"batch_dims", 0}});
    return transpose_1 | gather;
}

RoPEFusionChatGLMHF::RoPEFusionChatGLMHF() {
    MATCHER_SCOPE(RoPEFusionChatGLMHF);

    auto qk_linear = pattern::any_input(pattern::shape_matches("[?, 1, ?]"));
    auto cos = pattern::any_input(pattern::shape_matches("[?, 1, 1, ?]"));
    auto sin = pattern::any_input(pattern::shape_matches("[?, 1, 1, ?]"));

    auto reshape = pattern::wrap_type<v1::Reshape>({qk_linear, pattern::any_input()},
                                                   pattern::shape_matches("[?, head_cnt, 1, head_size]"),
                                                   {{"special_zero", false}});

    auto vsplit =
        pattern::wrap_type_strict_index<op::v1::VariadicSplit>({reshape, 3, pattern::any_input()},
                                                               pattern::shape_matches("[?, head_cnt, 1, ndims]"));
    auto slice_1 = op_util::NewGenSlice(reshape, 0, "ndims", 1, 3) | vsplit->output(0);

    auto repeat_interleave_cos = build_ChatGLMHF_interleave_pattern(cos);
    auto repeat_interleave_sin = build_ChatGLMHF_interleave_pattern(sin);

    auto multiply = pattern::wrap_type<v1::Multiply>({slice_1, repeat_interleave_cos}, {{"auto_broadcast", "numpy"}});
    auto slice_2 = op_util::NewGenSlice(slice_1, 1, INT_MAX, 2, 3);
    auto neg = pattern::wrap_type<v1::Multiply>({slice_2, -1}, {{"auto_broadcast", "numpy"}});
    auto unsqueeze_1 = pattern::wrap_type<v1::Reshape>({neg, pattern::any_input()},
                                                       pattern::shape_matches("[?, head_cnt, 1, ndims/2, 1]"),
                                                       {{"special_zero", false}});
    auto slice_3 = op_util::NewGenSlice(slice_1, 0, INT_MAX, 2, 3);
    auto unsqueeze_2 = pattern::wrap_type<v1::Reshape>({slice_3, pattern::any_input()},
                                                       pattern::shape_matches("[?, head_cnt, 1, ndims/2, 1]"),
                                                       {{"special_zero", false}});
    auto stack = pattern::wrap_type<v0::Concat>({unsqueeze_1, unsqueeze_2}, {{"axis", -1}});
    auto flatten = pattern::wrap_type<v1::Reshape>({stack, pattern::any_input()},
                                                   pattern::shape_matches("[?, head_cnt, 1, ndims]"),
                                                   {{"special_zero", true}});
    auto multiply_1 = pattern::wrap_type<v1::Multiply>({flatten, repeat_interleave_sin}, {{"auto_broadcast", "numpy"}});
    auto add = pattern::wrap_type<v1::Add>({multiply, multiply_1}, {{"auto_broadcast", "numpy"}});

    auto slice_5 = op_util::NewGenSlice(reshape, "ndims", INT_MAX, 1, 3) | vsplit->output(1);
    auto result = pattern::wrap_type<v0::Concat>({add, slice_5}, {{"axis", -1}});

    matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        auto symbols = m.get_symbols();
        auto ndims = symbols["ndims"];
        auto head_cnt = symbols["head_cnt"];
        auto head_size = symbols["head_size"];
        auto half_ndims = symbols["ndims/2"];
        if (!ndims.is_integer() || !head_cnt.is_integer() || !head_size.is_integer() || !half_ndims.is_integer() ||
            half_ndims.i() * 2 != ndims.i()) {
            return false;
        }

        ov::op::internal::RoPE::Config config;
        OutputVector new_args;
        config.rotary_ndims = static_cast<size_t>(ndims.i());
        config.is_chatglm = true;
        config.support_2d_rope = true;
        config.head_cnt = static_cast<size_t>(head_cnt.i());
        config.head_size = static_cast<size_t>(head_size.i());

        new_args.push_back(pattern_map.at(qk_linear));
        new_args.push_back(pattern_map.at(cos));
        new_args.push_back(pattern_map.at(sin));

        auto old_node = root;
        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        ov::copy_runtime_info({root->get_input_node_shared_ptr(0), root}, new_node);
        ov::replace_node(old_node, new_node);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionQwen::RoPEFusionQwen() {
    MATCHER_SCOPE(RoPEFusionQwen);

    // rotary_emb_cos & rotary_emb_sin are sliced by present kv-length (past-kv-length + cur_len)
    auto rotary_emb_cos = pattern::any_input(pattern::shape_matches("[1, ?, 1, ?]"));  // [1,..4096,1,128]
    auto rotary_emb_sin = pattern::any_input(pattern::shape_matches("[1, ?, 1, ?]"));  // [1,..4096,1,128]
    auto qkv_proj = pattern::any_input(pattern::shape_matches("[?, ?, ?]"));           // [?,?,12288]
    auto position_ids = pattern::any_input();

    auto ListUnpack_410_VariadicSplit =
        pattern::wrap_type<v1::VariadicSplit>({qkv_proj, 2, {"head_cnt*head_size", "head_cnt*head_size", "?"}});
    ListUnpack_410_VariadicSplit->set_output_size(3);
    // B,L,H,S
    auto view_Reshape_424 = pattern::wrap_type<v1::Reshape>({ListUnpack_410_VariadicSplit, pattern::any_input()},
                                                            pattern::shape_matches("[?, ?, head_cnt, head_size]"),
                                                            {{"special_zero", true}});
    auto slice_Slice_543 = op_util::NewGenSlice(view_Reshape_424, 0, "head_size", 1, 3);

    auto ShapeOf_485735 = pattern::wrap_type<op_util::ShapeOfBase>({pattern::any_input()}, {});
    auto Multiply_567524 = pattern::wrap_type<v1::Multiply>({ShapeOf_485735, -1}, {{"auto_broadcast", "numpy"}});
    auto Gather_377635 = pattern::wrap_type<v8::Gather>({Multiply_567524, 1, 0}, {{"batch_dims", 0}});

    auto ShapeOf_409241 = pattern::wrap_type<op_util::ShapeOfBase>({pattern::any_input()}, {});
    auto Gather_311651 = pattern::wrap_type<v8::Gather>({ShapeOf_409241, 1, 0}, {{"batch_dims", 0}});
    auto neg_Multiply = pattern::wrap_type<v1::Multiply>({Gather_311651, -1}, {{"auto_broadcast", "numpy"}});

    auto ScatterUpdate_463814 = pattern::wrap_type<v3::ScatterUpdate>({{0, 0}, 1, Gather_377635 | neg_Multiply, 0});
    auto slice_Slice_446 = pattern::wrap_type<v8::Slice>({rotary_emb_cos, Gather_377635 | neg_Multiply, INT_MAX, 1, 1});

    auto gather_cos_by_pos_ids = pattern::wrap_type<v8::Gather>({rotary_emb_cos, position_ids, 1}, {{"batch_dims", 0}});
    auto reshape_cos_to_expected_layout = pattern::wrap_type<v1::Reshape>({gather_cos_by_pos_ids, pattern::any_input()},
                                                                          pattern::shape_matches("[?, 1, 1, 128]"),
                                                                          {{"special_zero", false}});

    auto slice_StridedSlice_446 =
        op_util::NewGenStridedSlice(rotary_emb_cos, ScatterUpdate_463814, {0, INT_MAX}, {1, 1}, 1);
    auto mul_Multiply_552 = pattern::wrap_type<v1::Multiply>(
        {slice_Slice_543, slice_StridedSlice_446 | slice_Slice_446 | reshape_cos_to_expected_layout},
        {{"auto_broadcast", "numpy"}});

    auto reshape_opt1 = [&](std::shared_ptr<Node> input_BLHS) {
        auto ShapeOf_485814 = pattern::wrap_type<v3::ShapeOf>({input_BLHS}, {});
        auto Gather_377647 = pattern::wrap_type<v8::Gather>({ShapeOf_485814, 1, 0}, {{"batch_dims", 0}});
        // batch-size, we don't care
        auto Gather_377641 =
            pattern::any_input(pattern::type_matches(ov::element::i32) && pattern::shape_matches("[1]"));
        auto ListConstruct_581_Concat =
            pattern::wrap_type<v0::Concat>({Gather_377641, Gather_377647, "head_cnt", 2, "head_size/2"}, {{"axis", 0}});
        auto Gather_391791 = pattern::wrap_type<v8::Gather>({ShapeOf_485814, {0, 1}, 0}, {{"batch_dims", 0}});
        auto ListConstruct_522_Concat = pattern::wrap_type<v0::Concat>({Gather_391791, 32, 2, 64}, {{"axis", 0}});

        auto reshape_Reshape_577 = pattern::wrap_type<v1::Reshape>({input_BLHS, pattern::any_input()},
                                                                   pattern::shape_matches("[?, 2, head_size/2]"),
                                                                   {{"special_zero", true}});
        return pattern::wrap_type<v1::Reshape>(
            {reshape_Reshape_577, ListConstruct_581_Concat | ListConstruct_522_Concat},
            {{"special_zero", false}});
    };

    auto reshape_special = pattern::wrap_type<v1::Reshape>(
        {slice_Slice_543, pattern::any_input()},
        pattern::shape_matches("[..., 0, 2, head_size/2]") || pattern::shape_matches("[..., head_cnt, 2, head_size/2]"),
        {{"special_zero", true}});

    auto ListUnpack_586_Split =
        pattern::wrap_type_strict_index<v1::Split>({reshape_opt1(slice_Slice_543) | reshape_special, -2},
                                                   {{"num_splits", 2}});
    auto Multiply_567527 =
        pattern::wrap_type<v1::Multiply>({ListUnpack_586_Split->output(1), -1.0f}, {{"auto_broadcast", "numpy"}});
    auto ListUnpack_586_Squeeze_0 = pattern::wrap_type<v0::Squeeze>({Multiply_567527, -2});
    auto ListUnpack_586_Squeeze = pattern::wrap_type<v0::Squeeze>({ListUnpack_586_Split->output(0), -2});

    auto ListUnpack_Squeeze_0_1 = pattern::wrap_type<v1::Reshape>({Multiply_567527, pattern::any_input()},
                                                                  pattern::shape_matches("[?, 1, 32, 64]"),
                                                                  {{"special_zero", false}});
    auto ListUnpack_Squeeze_1 = pattern::wrap_type<v1::Reshape>({ListUnpack_586_Split->output(0), pattern::any_input()},
                                                                pattern::shape_matches("[?, 1, 32, 64]"),
                                                                {{"special_zero", false}});

    auto cat_Concat_593 = pattern::wrap_type<v0::Concat>(
        {ListUnpack_586_Squeeze_0 | ListUnpack_Squeeze_0_1, ListUnpack_586_Squeeze | ListUnpack_Squeeze_1},
        {{"axis", -1}});
    auto slice_StridedSlice_470 =
        op_util::NewGenStridedSlice(rotary_emb_sin, ScatterUpdate_463814, {0, INT_MAX}, {1, 1}, 1);
    auto slice_Slice_470 = pattern::wrap_type<v8::Slice>({rotary_emb_sin, Gather_377635 | neg_Multiply, INT_MAX, 1, 1});
    auto gather_sin_by_pos_ids = pattern::wrap_type<v8::Gather>({rotary_emb_sin, position_ids, 1}, {{"batch_dims", 0}});
    auto reshape_sin_to_expected_layout = pattern::wrap_type<v1::Reshape>({gather_sin_by_pos_ids, pattern::any_input()},
                                                                          pattern::shape_matches("[?, 1, 1, 128]"),
                                                                          {{"special_zero", false}});
    auto mul_Multiply_594 = pattern::wrap_type<v1::Multiply>(
        {cat_Concat_593, slice_StridedSlice_470 | slice_Slice_470 | reshape_sin_to_expected_layout},
        {{"auto_broadcast", "numpy"}});
    auto result = pattern::wrap_type<v1::Add>({mul_Multiply_552, mul_Multiply_594}, {{"auto_broadcast", "numpy"}});

    matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        auto symbols = m.get_symbols();
        auto head_cnt = symbols["head_cnt"];
        auto head_size = symbols["head_size"];
        auto head_size_over_2 = symbols["head_size/2"];
        auto head_cnt_by_head_size = symbols["head_cnt*head_size"];

        if (!head_cnt.is_integer() || !head_size.is_integer() || !head_size_over_2.is_integer() ||
            !head_cnt_by_head_size.is_integer() || head_size_over_2.i() * 2 != head_size.i() ||
            head_cnt.i() * head_size.i() != head_cnt_by_head_size.i()) {
            return false;
        }
        ov::op::internal::RoPE::Config config;
        OutputVector new_args;
        config.is_qwen = true;
        config.head_cnt = static_cast<size_t>(head_cnt.i());
        config.head_size = static_cast<size_t>(head_size.i());
        config.rotary_ndims = config.head_size;

        const auto& qkv_proj_split_node = pattern_map.at(ListUnpack_410_VariadicSplit);
        const size_t qkv_proj_split_id = qkv_proj_split_node.get_index();
        if (qkv_proj_split_id == 0) {
            // query : split output id == 0
            config.slice_start = 0;
            config.slice_stop = config.head_cnt * config.head_size;
            ;
        } else if (qkv_proj_split_id == 1) {
            // key : split output id == 1
            config.slice_start = config.head_cnt * config.head_size;
            config.slice_stop = config.slice_start + config.head_cnt * config.head_size;
        } else {
            return false;
        }

        new_args.push_back(pattern_map.at(qkv_proj));
        new_args.push_back(pattern_map.at(rotary_emb_cos));
        new_args.push_back(pattern_map.at(rotary_emb_sin));

        ov::NodeVector rt_from = {pattern_map.at(Multiply_567527).get_node_shared_ptr(),
                                  pattern_map.at(cat_Concat_593).get_node_shared_ptr(),
                                  pattern_map.at(mul_Multiply_594).get_node_shared_ptr(),
                                  pattern_map.at(result).get_node_shared_ptr()};

        if (pattern_map.count(position_ids)) {
            new_args.push_back(pattern_map.at(position_ids));
            config.gather_position_arg_id = 3;
            rt_from.push_back(pattern_map.at(ListUnpack_Squeeze_0_1).get_node_shared_ptr());
            rt_from.push_back(pattern_map.at(ListUnpack_Squeeze_1).get_node_shared_ptr());
        } else {
            rt_from.push_back(pattern_map.at(ListUnpack_586_Squeeze_0).get_node_shared_ptr());
            rt_from.push_back(pattern_map.at(ListUnpack_586_Squeeze).get_node_shared_ptr());
        }
        auto old_node = root;
        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        ov::copy_runtime_info(rt_from, new_node);
        ov::replace_node(old_node, new_node);
        return true;
    };
    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

/*
 in Llama RoPE, cos/sin tables can be shared among all layers but it didn't in the orginal model
 here we try to share the preparation subgraphs results of these tables across layers.
 This is not a generic solution due to difficulty of the algorithm
*/
RoPEShareCosSin::RoPEShareCosSin() {
    MATCHER_SCOPE(RoPEShareCosSin);

    std::vector<std::shared_ptr<Node>> inputs = {pattern::any_input(), pattern::any_input()};

    // Broadcast pattern
    auto const_broadcast_axes =
        pattern::wrap_type<v0::Constant>(pattern::type_matches(element::u8) && pattern::value_matches("{0}"));
    auto broadcast =
        pattern::wrap_type<v1::Broadcast>({"{1.000000f}", inputs[0], const_broadcast_axes}, {{"mode", "numpy"}});

    // Multiply pattern (expand broadcast)
    auto const_inv_freq = pattern::wrap_type<v0::Constant>();  // Pattern for the constant inverse frequency
    auto multiply = pattern::wrap_type<v1::Multiply>({const_inv_freq, broadcast}, {{"auto_broadcast", "numpy"}});

    // MatMul pattern
    auto matmul =
        pattern::wrap_type<v0::MatMul>({multiply, inputs[1]}, {{"transpose_a", false}, {"transpose_b", false}});

    // Transpose pattern
    auto transpose = pattern::wrap_type<v1::Transpose>({matmul, {0, 2, 1}});

    // Concat pattern
    auto concat = pattern::wrap_type<v0::Concat>({transpose, transpose}, {{"axis", -1}});

    // Cosine and Sine patterns
    auto cos = pattern::wrap_type<v0::Cos>({concat});
    auto sin = pattern::wrap_type<v0::Sin>({concat});

    // Unsqueeze result pattern (cos or sin)
    auto result = pattern::wrap_type<v0::Unsqueeze>({cos | sin, {1}});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        // Find the current inverse frequency constant
        auto it = pattern_map.find(const_inv_freq);
        if (it == pattern_map.end()) {
            return false;
        }
        auto cur_inv_freq = as_type_ptr<v0::Constant>(it->second.get_node_shared_ptr());
        if (!cur_inv_freq) {
            return false;
        }

        // On first match, store the shared inputs and constant
        if (!m_inv_freq) {
            for (size_t i = 0; i < m_shared_inputs.size(); i++) {
                auto it = pattern_map.find(inputs[i]);
                if (it == pattern_map.end())
                    return false;
                m_shared_inputs[i] = it->second.get_node_shared_ptr();
            }
            m_inv_freq = cur_inv_freq;
        }

        // check consts are the same as the one to be shared.
        if (cur_inv_freq->get_element_type() != m_inv_freq->get_element_type())
            return false;
        if (cur_inv_freq->get_shape() != m_inv_freq->get_shape())
            return false;
        auto global_inv_freq = ov::as_type_ptr<v0::Constant>(m_inv_freq);

        auto cmp_error =
            memcmp(cur_inv_freq->get_data_ptr(), global_inv_freq->get_data_ptr(), global_inv_freq->get_byte_size());
        if (cmp_error != 0)
            return false;
        // check all inputs are the same as the one to be shared.
        for (size_t i = 0; i < inputs.size(); i++) {
            auto it = pattern_map.find(inputs[i]);
            if (it == pattern_map.end())
                return false;
            if (m_shared_inputs[i] != it->second.get_node_shared_ptr())
                return false;
        }

        // Store the first matched sin/cos node for sharing
        bool is_sin_matched = pattern_map.find(sin) != pattern_map.end();
        if (is_sin_matched && !m_shared_sin0) {
            m_shared_sin0 = root;
            return false;
        }
        if (!is_sin_matched && !m_shared_cos0) {
            m_shared_cos0 = root;
            return false;
        }

        // all inputs & consts are same, we can safely share the subgraph
        // Just for record, the pattern uses cos | sin as root node. This means that we could match both cases.
        // There we use find to decides whether cons or sin is used
        auto replacement = is_sin_matched ? m_shared_sin0 : m_shared_cos0;
        replace_node(root, replacement);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionGPTOSS::RoPEFusionGPTOSS() {
    MATCHER_SCOPE(RoPEFusionGPTOSS);

    // gpt-oss style
    // first_half, second_half = torch.chunk(x, 2, dim=-1)
    // first_ = first_half * cos - second_half * sin
    // second_ = second_half * cos + first_half * sin
    // return torch.cat((first_, second_), dim=-1)
    auto x = pattern::any_input(pattern::rank_equals(4));
    auto t_cos = pattern::any_input(pattern::shape_matches("[?, 1, ?, half_ndims]"));
    auto t_sin = pattern::any_input(pattern::shape_matches("[?, 1, ?, half_ndims]"));

    auto vsplit = pattern::wrap_type_strict_index<op::v1::VariadicSplit>(
        {x, pattern::wrap_type<v0::Constant>(), {"half_ndims", "?"}},
        pattern::shape_matches("[?, ?, ?, half_ndims]"));
    auto first_half_mul_cos =
        pattern::wrap_type<v1::Multiply>({vsplit->output(0), t_cos}, {{"auto_broadcast", "numpy"}});
    auto second_half_mul_sin =
        pattern::wrap_type<v1::Multiply>({vsplit->output(1), t_sin}, {{"auto_broadcast", "numpy"}});
    auto neg = pattern::wrap_type<v1::Multiply>({second_half_mul_sin, -1.0f}, {{"auto_broadcast", "numpy"}});
    auto sub_Subtract = pattern::wrap_type<v1::Add>({first_half_mul_cos, neg}, {{"auto_broadcast", "numpy"}});

    auto second_half_mul_cos =
        pattern::wrap_type<v1::Multiply>({vsplit->output(1), t_cos}, {{"auto_broadcast", "numpy"}});
    auto first_half_mul_sin =
        pattern::wrap_type<v1::Multiply>({vsplit->output(0), t_sin}, {{"auto_broadcast", "numpy"}});
    auto add_Add =
        pattern::wrap_type<v1::Add>({second_half_mul_cos, first_half_mul_sin}, {{"auto_broadcast", "numpy"}});
    auto concat_result = pattern::wrap_type<opset1::Concat>({sub_Subtract, add_Add});

    auto result = concat_result;

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();
        const auto& x_val = pattern_map.at(x);
        const auto& v_cos = pattern_map.at(t_cos);

        // Verify concat axis is the last dimension (accepts both -1 and positive equivalent)
        auto concat_node = ov::as_type_ptr<v0::Concat>(root);
        if (!concat_node)
            return false;
        auto concat_rank = concat_node->get_output_partial_shape(0).rank();
        if (concat_rank.is_dynamic())
            return false;
        int64_t concat_axis = concat_node->get_axis();
        if (concat_axis != -1 && concat_axis != concat_rank.get_length() - 1)
            return false;

        // Verify VariadicSplit axis is the last dimension (accepts both -1 and positive equivalent)
        // Node-to-node map: the strict split is bound to a single producer, so the index is irrelevant here.
        auto vsplit_node = m.get_pattern_map().at(vsplit);
        auto axis_const = ov::as_type_ptr<v0::Constant>(vsplit_node->input_value(1).get_node_shared_ptr());
        if (!axis_const)
            return false;
        auto axis_val = axis_const->cast_vector<int64_t>();
        if (axis_val.size() != 1)
            return false;
        auto input_rank = x_val.get_partial_shape().rank();
        if (input_rank.is_dynamic())
            return false;
        if (axis_val[0] != -1 && axis_val[0] != input_rank.get_length() - 1)
            return false;

        auto symbols = m.get_symbols();
        const auto& half_ndims = symbols["half_ndims"];
        if (!half_ndims.is_integer()) {
            return false;
        }

        op::internal::RoPE::Config config;
        OutputVector new_args;
        config.rotary_ndims = 2ul * static_cast<size_t>(half_ndims.i());
        config.cos_sin_ndims = static_cast<size_t>(half_ndims.i());

        new_args.push_back(x_val);
        new_args.push_back(v_cos);
        new_args.push_back(pattern_map.at(t_sin));
        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(root->get_friendly_name());
        ov::copy_runtime_info({pattern_map.at(neg).get_node_shared_ptr(),
                               pattern_map.at(sub_Subtract).get_node_shared_ptr(),
                               pattern_map.at(first_half_mul_cos).get_node_shared_ptr(),
                               pattern_map.at(first_half_mul_sin).get_node_shared_ptr(),
                               pattern_map.at(second_half_mul_cos).get_node_shared_ptr(),
                               pattern_map.at(second_half_mul_sin).get_node_shared_ptr(),
                               pattern_map.at(add_Add).get_node_shared_ptr(),
                               pattern_map.at(result).get_node_shared_ptr()},
                              new_node);
        ov::replace_node(root, new_node);
        register_new_node(new_node);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionLtxVideo::RoPEFusionLtxVideo() {
    MATCHER_SCOPE(RoPEFusionLtxVideo);

    // LTX-Video 3D spatial-temporal RoPE
    // Input: [batch, seq_len, rotary_ndims] - half_rotary_ndims complex pairs in interleaved format
    //
    // Exact pattern:
    // 1. x → Reshape[...,half_rotary_ndims,2] → Split(axis=-1) → [out0: real, out1: imag]
    // 2. Split.out1 → Multiply(-1) → Squeeze → Unsqueeze → neg_imag
    // 3. Concat(in0=neg_imag, in1=Split.out0, axis=-1) → Reshape → rotated_x
    // 4. Multiply(x, cos) + Multiply(rotated_x, sin) = Add

    auto x = pattern::any_input(pattern::shape_matches("[?, ?, rotary_ndims]"));
    auto cos_freqs = pattern::any_input(pattern::shape_matches("[?, ?, rotary_ndims]"));
    auto sin_freqs = pattern::any_input(pattern::shape_matches("[?, ?, rotary_ndims]"));

    // Reshape to [batch, seq_len, half_rotary_ndims, 2]
    auto x_reshape = pattern::wrap_type<v1::Reshape>({x, pattern::any_input()},
                                                     pattern::shape_matches("[?, ?, half_rotary_ndims, 2]"));

    // Split along axis=-1 into real (out0) and imag (out1)
    auto split = pattern::wrap_type_strict_index<v1::Split>({x_reshape, pattern::wrap_type<v0::Constant>()});

    // Negate imaginary: Multiply(-1)
    auto neg_imag_mul = pattern::wrap_type<v1::Multiply>({split->output(1), pattern::wrap_type<v0::Constant>()});

    // Squeeze and Unsqueeze are optional (may be optimized away by NopElimination)
    auto squeeze_imag = pattern::optional<v0::Squeeze>({neg_imag_mul, pattern::wrap_type<v0::Constant>()});

    auto neg_imag_unsqueeze = pattern::optional<v0::Unsqueeze>({squeeze_imag, pattern::wrap_type<v0::Constant>()});

    // Concat [-imag, real] along axis=-1
    auto neg_imag_final = neg_imag_unsqueeze | squeeze_imag | neg_imag_mul;
    auto x_rotated_concat = pattern::wrap_type<v0::Concat>({neg_imag_final, split->output(0)},
                                                           pattern::shape_matches("[?, ?, half_rotary_ndims, 2]"));

    // Reshape back to [batch, seq_len, rotary_ndims]
    auto x_rotated = pattern::wrap_type<v1::Reshape>({x_rotated_concat, pattern::any_input()},
                                                     pattern::shape_matches("[?, ?, rotary_ndims]"));

    // RoPE formula: x * cos + rotated_x * sin
    auto real_mul_cos = pattern::wrap_type<v1::Multiply>({x, cos_freqs});
    auto imag_mul_sin = pattern::wrap_type<v1::Multiply>({x_rotated, sin_freqs});

    // Final result: x * cos + rotated(x) * sin
    auto result = pattern::wrap_type<v1::Add>({real_mul_cos, imag_mul_sin});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        auto symbols = m.get_symbols();
        auto rotary_ndims = symbols["rotary_ndims"];
        auto half_rotary_ndims = symbols["half_rotary_ndims"];

        if (!rotary_ndims.is_integer() || !half_rotary_ndims.is_integer()) {
            return false;
        }

        if (half_rotary_ndims.i() * 2 != rotary_ndims.i()) {
            return false;
        }

        ov::op::internal::RoPE::Config config;
        config.is_interleaved = true;
        config.rotary_ndims = static_cast<size_t>(rotary_ndims.i());
        config.is_ltx_video = true;

        OutputVector new_args;
        new_args.push_back(pattern_map.at(x));
        new_args.push_back(pattern_map.at(cos_freqs));
        new_args.push_back(pattern_map.at(sin_freqs));

        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(root->get_friendly_name());

        NodeVector matched_nodes;
        for (const auto& kv : pattern_map) {
            matched_nodes.push_back(kv.second.get_node_shared_ptr());
        }
        ov::copy_runtime_info(matched_nodes, new_node);

        ov::replace_node(root, new_node);
        register_new_node(new_node);

        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionCohere::RoPEFusionCohere() {
    MATCHER_SCOPE(RoPEFusionCohere);

    // Cohere style: full-rotation interleaved RoPE with independent cos/sin tensors.
    // Input x: [B, H, L, C]  (RoPEFusionPreprocess absorbs any preceding Transpose and sets
    //                          input_trans0213 = true on the resulting RoPE node)
    // cos/sin: independent 4-D tensors [B, 1, L, C]
    //
    // Rotation:
    //   x_odd  = x[..., 1::2],  x_even = x[..., 0::2]
    //   x_rotate = stack([-x_odd, x_even], dim=-1).flatten(-2)
    // Output:  Add(x * cos, x_rotate * sin)   -- full rotation, no residual Concat

    auto x = pattern::any_input(pattern::rank_equals(4) && pattern::shape_matches("[?, ?, ?, head_size]"));
    auto cos_input = pattern::any_input(pattern::rank_equals(4) && pattern::shape_matches("[?, ?, ?, head_size]"));
    auto sin_input = pattern::any_input(pattern::rank_equals(4) && pattern::shape_matches("[?, ?, ?, head_size]"));

    auto x_odd = op_util::NewGenSlice(x, 1, INT_MAX, 2, 3);
    auto x_even = op_util::NewGenSlice(x, 0, INT_MAX, 2, 3);

    auto neg_x_odd = pattern::wrap_type<v1::Multiply>({x_odd, -1.0f});
    // Accept both Unsqueeze(x, -1) and Reshape(x, shape) for the "add last dim" step.
    // In PagedAttention mode, SDPAToPagedAttention changes Q/K seq-length to 1, which causes
    // shape propagation to canonicalize Unsqueeze ops into Reshape ops with explicit shapes.
    // The shape_matches predicate constrains the output to [?,?,?,?,1] (equivalent to Unsqueeze(x,-1))
    // regardless of the special_zero attribute, so both special_zero=true and false are accepted.
    auto neg_x_odd_unsq_unsqueeze = pattern::wrap_type<v0::Unsqueeze>({neg_x_odd, -1});
    auto neg_x_odd_unsq_reshape =
        pattern::wrap_type<v1::Reshape>({neg_x_odd, pattern::any_input()}, pattern::shape_matches("[?, ?, ?, ?, 1]"));
    auto neg_x_odd_unsq = neg_x_odd_unsq_unsqueeze | neg_x_odd_unsq_reshape;
    auto x_even_unsq_unsqueeze = pattern::wrap_type<v0::Unsqueeze>({x_even, -1});
    auto x_even_unsq_reshape =
        pattern::wrap_type<v1::Reshape>({x_even, pattern::any_input()}, pattern::shape_matches("[?, ?, ?, ?, 1]"));
    auto x_even_unsq = x_even_unsq_unsqueeze | x_even_unsq_reshape;
    auto stack = pattern::wrap_type<v0::Concat>({neg_x_odd_unsq, x_even_unsq}, {{"axis", -1}});

    // Flatten the last two dims of `stack` back to head_size.  Two variants:
    //   (a) dynamic: Reshape(stack, Concat([ShapeOf(stack)[0:3], [-1]], axis=0))
    //   (b) static:  Reshape(stack, any,  special_zero=true)
    auto ShapeOf_stack = pattern::wrap_type<op_util::ShapeOfBase>({stack});
    auto flatten_Slice = op_util::NewGenSlice(ShapeOf_stack, 0, 3, 1, 0);
    auto flatten_Concat = pattern::wrap_type<v0::Concat>({flatten_Slice, {-1}}, {{"axis", 0}});
    auto flatten_Reshape_dyn = pattern::wrap_type<v1::Reshape>({stack, flatten_Concat});
    auto flatten_Reshape_zero =
        pattern::wrap_type<v1::Reshape>({stack, pattern::any_input()}, {{"special_zero", true}});
    auto x_rotate = flatten_Reshape_dyn | flatten_Reshape_zero;

    auto mul_cos = pattern::wrap_type<v1::Multiply>({x, cos_input}, {{"auto_broadcast", "numpy"}});
    auto mul_sin = pattern::wrap_type<v1::Multiply>({x_rotate, sin_input}, {{"auto_broadcast", "numpy"}});
    auto result = pattern::wrap_type<v1::Add>({mul_cos, mul_sin}, {{"auto_broadcast", "numpy"}});

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        // Cohere RoPE is a full rotation: the Add node is the final RoPE output.
        // If the Add is consumed by a Concat, this is likely a partial-rotation model
        // (e.g., ChatGLMHF) where only part of the head is rotated and the remainder
        // is appended via Concat. Avoid misidentifying such models as Cohere-style.
        auto root = m.get_match_root();
        for (const auto& consumer_input : root->output(0).get_target_inputs()) {
            if (ov::is_type<v0::Concat>(consumer_input.get_node()))
                return false;
        }

        ov::op::internal::RoPE::Config config;
        config.is_interleaved = true;

        // rotary_ndims equals the full head dimension (full rotation; no partial slice).
        const auto& x_shape = pattern_map.at(x).get_partial_shape();
        if (x_shape.rank().is_dynamic() || !x_shape[3].is_static())
            return false;
        config.rotary_ndims = static_cast<size_t>(x_shape[3].get_length());

        NodeVector rt_from = {pattern_map.at(x_odd).get_node_shared_ptr(),
                              pattern_map.at(x_even).get_node_shared_ptr(),
                              pattern_map.at(neg_x_odd).get_node_shared_ptr(),
                              pattern_map.at(neg_x_odd_unsq).get_node_shared_ptr(),
                              pattern_map.at(x_even_unsq).get_node_shared_ptr(),
                              pattern_map.at(stack).get_node_shared_ptr(),
                              pattern_map.at(x_rotate).get_node_shared_ptr(),
                              pattern_map.at(mul_cos).get_node_shared_ptr(),
                              pattern_map.at(mul_sin).get_node_shared_ptr(),
                              pattern_map.at(result).get_node_shared_ptr()};

        OutputVector new_args = {pattern_map.at(x), pattern_map.at(cos_input), pattern_map.at(sin_input)};

        auto old_node = m.get_match_root();
        auto new_node = std::make_shared<ov::op::internal::RoPE>(new_args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        ov::copy_runtime_info(rt_from, new_node);
        ov::replace_node(old_node, new_node);
        register_new_node(new_node);
        return true;
    };
    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

RoPEFusionSliceAssign::RoPEFusionSliceAssign() {
    MATCHER_SCOPE(RoPEFusionSliceAssign);
    using namespace pattern;

    //   x [B,S,H,D] -> VariadicSplit(-1, [D/2, D/2]) -> x1, x2
    //   out1 = x1*cos - x2*sin      (first half; Subtract, or Add of negated x2*sin)
    //   out2 = x2*cos + x1*sin      (second half)
    //   scatter1 = ScatterNDUpdate(any,     idx1, reshape(out1))
    //   scatter2 = ScatterNDUpdate(scatter1, idx2, reshape(out2))
    //   result   = reshape(scatter2)
    //
    // When idx1/idx2 are provably sequential and together cover the whole
    // buffer, the scatters equal concat(out1, out2) and the subgraph collapses
    // to a single RoPE op.
    auto x = any_input(rank_equals(4));

    auto cos = any_input(shape_matches("[..., half_ndims]"));
    auto sin = any_input(shape_matches("[..., half_ndims]"));

    auto split = wrap_type_strict_index<v1::VariadicSplit>({x, any_input(), {"half_ndims", "?"}},
                                                           shape_matches("[?, ?, ?, half_ndims]"));
    auto x1 = split->output(0);
    auto x2 = split->output(1);

    // out1 = x1*cos - x2*sin. Multiply/Add operand order is handled by the matcher's
    // commutativity; the negated x2*sin form appears as Add(x1*cos, (x2*sin)*(-1)).
    auto mul_x1_cos = wrap_type<v1::Multiply>({x1, cos}, {{"auto_broadcast", "numpy"}});
    auto mul_x2_sin = wrap_type<v1::Multiply>({x2, sin}, {{"auto_broadcast", "numpy"}});
    auto neg_const = wrap_type<v0::Constant>(value_matches("-1"));
    auto neg_x2_sin = wrap_type<v1::Multiply>({mul_x2_sin, neg_const});
    auto out1 = wrap_type<v1::Subtract>({mul_x1_cos, mul_x2_sin}) | wrap_type<v1::Add>({mul_x1_cos, neg_x2_sin});

    // out2 = x2*cos + x1*sin
    auto mul_x2_cos = wrap_type<v1::Multiply>({x2, cos}, {{"auto_broadcast", "numpy"}});
    auto mul_x1_sin = wrap_type<v1::Multiply>({x1, sin}, {{"auto_broadcast", "numpy"}});
    auto out2 = wrap_type<v1::Add>({mul_x2_cos, mul_x1_sin});

    const auto scatter_overwrites = [](const Output<Node>& output) {
        const auto scatter = ov::as_type_ptr<v15::ScatterNDUpdate>(output.get_node_shared_ptr());
        return !scatter || scatter->get_reduction() == v15::ScatterNDUpdate::Reduction::NONE;
    };
    const auto target_has_no_zero = [](const Output<Node>& output) {
        const auto reshape = ov::as_type_ptr<v1::Reshape>(output.get_node_shared_ptr());
        if (!reshape->get_special_zero())
            return true;
        const auto target = ov::as_type_ptr<v0::Constant>(reshape->input_value(1).get_node_shared_ptr());
        if (!target)
            return false;
        for (const auto& dim : target->cast_vector<int64_t>()) {
            if (dim == 0)
                return false;
        }
        return true;
    };

    auto data1 = any_input();
    auto updates1 = wrap_type<v1::Reshape>({out1, any_input()});
    auto idx1 = wrap_type<v0::Constant>();
    auto scatter1 = wrap_type<op_util::ScatterNDBase>({data1, idx1, updates1}, scatter_overwrites);

    auto updates2 = wrap_type<v1::Reshape>({out2, any_input()});
    auto idx2 = wrap_type<v0::Constant>();
    auto scatter2 = wrap_type<op_util::ScatterNDBase>({scatter1, idx2, updates2}, scatter_overwrites);
    auto result = wrap_type<v1::Reshape>({scatter2, any_input()}, target_has_no_zero);

    matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        const auto& x_val = pattern_map.at(x);
        const auto& cos_val = pattern_map.at(cos);
        const auto& sin_val = pattern_map.at(sin);
        const auto& idx1_val = pattern_map.at(idx1);
        const auto& idx2_val = pattern_map.at(idx2);

        auto symbols = m.get_symbols();
        const auto& half_ndims = symbols["half_ndims"];
        if (!half_ndims.is_integer())
            return false;
        const size_t half = static_cast<size_t>(half_ndims.i());
        if (half == 0)
            return false;
        const size_t head_size = 2 * half;  // D = 2 * (D/2): evenness is implied by the equal halves

        // Verify the scatter indices are sequential: idx1 = [0..N/2), idx2 = [N/2..N).
        // N/2 (half_elems) is read from the index constant's shape, so x itself needn't be static.
        auto idx1_const = ov::as_type_ptr<v0::Constant>(idx1_val.get_node_shared_ptr());
        auto idx2_const = ov::as_type_ptr<v0::Constant>(idx2_val.get_node_shared_ptr());
        if (!idx1_const || !idx2_const)
            return false;

        const auto idx1_shape = idx1_const->get_shape();
        const auto idx2_shape = idx2_const->get_shape();
        if (idx1_shape.size() != 2 || idx1_shape[1] != 1 || idx2_shape.size() != 2 || idx2_shape[1] != 1)
            return false;
        if (idx1_shape[0] != idx2_shape[0])
            return false;
        const size_t half_elems = idx1_shape[0];
        if (half_elems == 0)
            return false;

        const auto idx1_data = idx1_const->cast_vector<int64_t>();
        const auto idx2_data = idx2_const->cast_vector<int64_t>();
        for (size_t i = 0; i < half_elems; ++i) {
            const int64_t expected1 = static_cast<int64_t>((i / half) * head_size + (i % half));
            if (idx1_data[i] != expected1 || idx2_data[i] != expected1 + static_cast<int64_t>(half))
                return false;
        }

        ov::op::internal::RoPE::Config config;
        config.rotary_ndims = head_size;
        config.cos_sin_ndims = half;
        config.is_interleaved = false;

        // The final reshape already outputs the rope shape iff its shape matches x's shape; if it
        // flattens (e.g. [1,S,H,D] -> [1,S,H*D]) we keep the Reshape and feed it the fused RoPE.
        const bool replace_root = root->get_output_partial_shape(0) == x_val.get_partial_shape();

        auto rope = std::make_shared<ov::op::internal::RoPE>(OutputVector{x_val, cos_val, sin_val}, config);

        NodeVector matched_nodes;
        for (const auto& kv : pattern_map) {
            const auto node = kv.second.get_node_shared_ptr();
            if (ov::is_type<v0::Constant>(node) || node == x_val.get_node_shared_ptr() ||
                node == cos_val.get_node_shared_ptr() || node == sin_val.get_node_shared_ptr())
                continue;
            matched_nodes.push_back(node);
        }

        if (replace_root) {
            // The final reshape outputs the rope shape -> replace it directly.
            rope->set_friendly_name(root->get_friendly_name());
            ov::copy_runtime_info(matched_nodes, rope);
            ov::replace_node(root, rope);
            register_new_node(rope);
        } else {
            // The final reshape flattens the rope output (e.g. [1,S,H,D] -> [1,S,H*D]).
            // Reuse the existing root Reshape (keeping its name/RT info) and just feed it
            // the fused RoPE in place of the scatter chain.
            ov::copy_runtime_info(matched_nodes, rope);
            root->input(0).replace_source_output(rope);
            register_new_node(rope);
        }
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(result, matcher_name);
    this->register_matcher(m, callback);
}

namespace {

// One coefficient of an interleaved RoPE half: table [* scale] [* output_scale] [* -1]
struct InterleavedCoefficient {
    Output<Node> table;
    Output<Node> scale;
    Output<Node> output_scale;
    bool negative = false;

    Output<Node> build(NodeRegistry& rg) const {
        Output<Node> result = table;
        for (const auto& factor : {scale, output_scale}) {
            if (factor.get_node()) {
                // a single-element factor of any rank, e.g. [1,1,1,1,1], must not change the table rank
                auto scalar_shape = rg.add(v0::Constant::create(element::i64, Shape{0}, {}));
                auto scalar = rg.add(op_util::make_try_fold<v1::Reshape>(factor, scalar_shape, false));
                result = rg.add(op_util::make_try_fold<v1::Multiply>(result, scalar));
            }
        }
        if (negative) {
            auto minus_one = rg.add(v0::Constant::create(result.get_element_type(), {}, {-1}));
            result = rg.add(op_util::make_try_fold<v1::Multiply>(result, minus_one));
        }
        return result;
    }

    // the optional factors are kept as node pointers: an empty Output can't be ordered
    auto key() const {
        return std::make_tuple(table, scale.get_node_shared_ptr(), output_scale.get_node_shared_ptr(), negative);
    }
};

// [..., N] tables `even` and `odd` -> [..., 2N] table with their elements interleaved
Output<Node> interleave_tables(NodeRegistry& rg, const Output<Node>& even, const Output<Node>& odd) {
    auto axis = rg.add(v0::Constant::create(element::i64, Shape{1}, {-1}));
    auto even_pairs = rg.add(op_util::make_try_fold<v0::Unsqueeze>(even, axis));
    auto odd_pairs = rg.add(op_util::make_try_fold<v0::Unsqueeze>(odd, axis));
    auto pairs = rg.add(op_util::make_try_fold<v0::Concat>(OutputVector{even_pairs, odd_pairs}, -1));
    auto target_shape = rg.add(v0::Constant::create(element::i64, Shape{4}, {0, 0, 0, -1}));
    return rg.add(op_util::make_try_fold<v1::Reshape>(pairs, target_shape, true));
}

// RoPE broadcasts cos/sin only along dimensions of size 1
bool broadcastable_to(const PartialShape& table_shape, const PartialShape& x_shape) {
    for (size_t i = 0; i < 3; ++i) {
        const bool is_one = table_shape[i].is_static() && table_shape[i].get_length() == 1;
        if (!is_one && !ov::symbol::util::dims_are_equal(table_shape[i], x_shape[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool RoPEFusionInterleavedGather::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(RoPEFusionInterleavedGather);
    using namespace pattern;

    auto x = any_input(has_static_dims({1, 3}) && shape_matches("[batch, num_heads, seq_len, head_size]"));
    auto pairs = wrap_type<v1::Reshape>({x, any_input()}, shape_matches("[batch, num_heads, seq_len, half_size, 2]"));
    auto pair_element = [&](int index) {
        auto axis = wrap_type<v0::Constant>(value_matches("-1") || value_matches("4"));
        return wrap_type<v1::Gather, v7::Gather, v8::Gather>({pairs, index, axis},
                                                             shape_matches("[batch, num_heads, seq_len, half_size]"));
    };
    auto is_scalar = [](const Output<Node>& output) {
        return output.get_partial_shape().is_static() && shape_size(output.get_shape()) == 1;
    };

    // half = x0 * c0 + x1 * c1, written with Add or Subtract, each product with an optional scalar factor
    struct Half {
        std::shared_ptr<Node> table0, table1, scale0, scale1, x1_minus_x0, x0_minus_x1, root;
    };
    auto make_half = [&]() {
        Half half;
        half.table0 = any_input(shape_matches("[?, ?, ?, half_size]"));
        half.table1 = any_input(shape_matches("[?, ?, ?, half_size]"));
        half.scale0 = wrap_type<v0::Constant>(is_scalar);
        half.scale1 = wrap_type<v0::Constant>(is_scalar);
        auto product0 = wrap_type<v1::Multiply>({pair_element(0), half.table0});
        auto product1 = wrap_type<v1::Multiply>({pair_element(1), half.table1});
        auto term0 = optional<v1::Multiply>({product0, half.scale0});
        auto term1 = optional<v1::Multiply>({product1, half.scale1});
        half.x0_minus_x1 = wrap_type<v1::Subtract>({term0, term1});
        half.x1_minus_x0 = wrap_type<v1::Subtract>({term1, term0});
        half.root = half.x0_minus_x1 | half.x1_minus_x0 | wrap_type<v1::Add>({term0, term1});
        return half;
    };
    auto y0 = make_half();
    auto y1 = make_half();

    const auto unsqueezed = shape_matches("[batch, num_heads, seq_len, half_size, 1]");
    auto y0_unsqueezed = wrap_type<v0::Unsqueeze, v1::Reshape>({y0.root, any_input()}, unsqueezed);
    auto y1_unsqueezed = wrap_type<v0::Unsqueeze, v1::Reshape>({y1.root, any_input()}, unsqueezed);
    auto concat = wrap_type<v0::Concat>({y0_unsqueezed, y1_unsqueezed},
                                        shape_matches("[batch, num_heads, seq_len, half_size, 2]"));
    // scalar factor on the output, folded into the tables
    auto output_scale = wrap_type<v0::Constant>(is_scalar);
    auto scaled = optional<v1::Multiply>({concat, output_scale});
    auto result =
        wrap_type<v1::Reshape>({scaled, any_input()}, shape_matches("[batch, num_heads, seq_len, head_size]"));
    const auto matcher = std::make_shared<Matcher>(result, "RoPEFusionInterleavedGather");

    // RoPEs sharing the source tables share the new tables as well
    using CoefficientKey = decltype(std::declval<InterleavedCoefficient>().key());
    std::map<std::array<CoefficientKey, 4>, std::pair<Output<Node>, Output<Node>>> tables_cache;

    bool fused = false;
    for (const auto& root : model->get_ordered_ops()) {
        if (!ov::is_type<v1::Reshape>(root) || !matcher->match(root->output(0))) {
            continue;
        }
        const auto& pattern_map = matcher->get_pattern_value_map();
        const auto& x_val = pattern_map.at(x);

        // {coefficient of x0, coefficient of x1} of a half
        auto coefficients = [&](const Half& half) {
            auto coefficient =
                [&](const std::shared_ptr<Node>& table, const std::shared_ptr<Node>& scale, bool negative) {
                    InterleavedCoefficient c;
                    c.table = pattern_map.at(table);
                    if (pattern_map.count(scale)) {
                        c.scale = pattern_map.at(scale);
                    }
                    if (pattern_map.count(output_scale)) {
                        c.output_scale = pattern_map.at(output_scale);
                    }
                    c.negative = negative;
                    return c;
                };
            return std::make_pair(coefficient(half.table0, half.scale0, pattern_map.count(half.x1_minus_x0) > 0),
                                  coefficient(half.table1, half.scale1, pattern_map.count(half.x0_minus_x1) > 0));
        };
        auto [a0, a1] = coefficients(y0);
        auto [b0, b1] = coefficients(y1);
        // cos = interleave(A0, B1), sin = interleave(-A1, B0)
        a1.negative = !a1.negative;

        // tables are broadcast to x, and the interleaved ones are concatenated. RoPE kernels index cos and sin
        // with the same offsets, so all four tables must have the same shape.
        const auto& table_shape = a0.table.get_partial_shape();
        if (!broadcastable_to(table_shape, x_val.get_partial_shape()) || a1.table.get_partial_shape() != table_shape ||
            b0.table.get_partial_shape() != table_shape || b1.table.get_partial_shape() != table_shape) {
            continue;
        }

        const std::array<CoefficientKey, 4> key{a0.key(), b1.key(), a1.key(), b0.key()};
        auto cached = tables_cache.find(key);
        if (cached == tables_cache.end()) {
            NodeRegistry rg;
            auto cos = interleave_tables(rg, a0.build(rg), b1.build(rg));
            auto sin = interleave_tables(rg, a1.build(rg), b0.build(rg));
            NodeVector sources;
            for (const auto* c : {&a0, &b1, &a1, &b0}) {
                sources.push_back(c->table.get_node_shared_ptr());
            }
            ov::copy_runtime_info(sources, rg.get());
            cached = tables_cache.emplace(key, std::make_pair(cos, sin)).first;
        }
        const auto& [cos, sin] = cached->second;

        const auto& symbols = matcher->get_symbols();
        ov::op::internal::RoPE::Config config;
        config.head_cnt = static_cast<size_t>(symbols.at("num_heads").i());
        config.head_size = static_cast<size_t>(symbols.at("head_size").i());
        config.rotary_ndims = config.head_size;
        config.cos_sin_ndims = config.head_size;
        config.is_interleaved = true;
        config.output_trans0213 = false;
        auto rope = std::make_shared<ov::op::internal::RoPE>(OutputVector{x_val, cos, sin}, config);

        const std::array<std::shared_ptr<Node>, 5> inputs{x, y0.table0, y0.table1, y1.table0, y1.table1};
        NodeVector matched_nodes;
        for (const auto& [label, value] : pattern_map) {
            const auto node = value.get_node_shared_ptr();
            if (!ov::is_type<v0::Constant>(node) && std::find(inputs.begin(), inputs.end(), label) == inputs.end()) {
                matched_nodes.push_back(node);
            }
        }
        rope->set_friendly_name(root->get_friendly_name());
        ov::copy_runtime_info(matched_nodes, rope);
        ov::replace_node(root, rope);
        fused = true;
    }
    return fused;
}

}  // namespace ov::pass
