// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <numeric>
#include <optional>
#include <queue>
#include <unordered_set>
#include <vector>

#include "block_utils.hpp"
#include "itt.hpp"
#include "mp_transformations/analyzer.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/squeeze_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov {
namespace mp {
namespace tp {

using ov::pass::operator|;

namespace {

using namespace blocks;
using namespace ov::pass::pattern;

constexpr const char* kBlockName = "TPTiled3GemmMoEBlock";

bool claimed(const std::shared_ptr<ov::Node>& node) {
    return get_role(*node) != nullptr;
}

std::shared_ptr<ov::Node> with_bias(const std::shared_ptr<ov::Node>& matmul) {
    return matmul | wrap_type<ov::op::v1::Add>({matmul, any_input()});
}

std::shared_ptr<ov::Node> activation(const std::shared_ptr<ov::Node>& input) {
    return wrap_type<ov::op::util::UnaryElementwiseArithmetic, ov::op::v4::Swish>({input}) |
           wrap_type<ov::op::v4::Swish>({input, any_input()});
}

bool is_single_consumer(const ov::Output<ov::Node>& output) {
    return output.get_target_inputs().size() == 1;
}

ov::Output<ov::Node> unwrap_constant_bias(const ov::Output<ov::Node>& value) {
    const auto node = value.get_node_shared_ptr();
    if (!ov::is_type<ov::op::v1::Add>(node))
        return value;
    if (ov::op::util::is_on_path<ov::op::v0::Constant>(node->input_value(1)))
        return node->input_value(0);
    if (ov::op::util::is_on_path<ov::op::v0::Constant>(node->input_value(0)))
        return node->input_value(1);
    return value;
}

std::optional<ov::Output<ov::Node>> unwrap_activation(const ov::Output<ov::Node>& value) {
    const auto node = value.get_node_shared_ptr();
    if (ov::is_type_any_of<ov::op::util::UnaryElementwiseArithmetic, ov::op::v4::Swish>(node))
        return node->input_value(0);
    return std::nullopt;
}

ov::Output<ov::Node> unwrap_convert(const ov::Output<ov::Node>& value) {
    auto cur = value;
    while (ov::is_type<ov::op::v0::Convert>(cur.get_node()))
        cur = cur.get_node()->input_value(0);
    return cur;
}

/// Returns the static expert count (axis 0) of a 3D batched linear weight, or 0 otherwise.
int64_t expert_count_3d(const std::shared_ptr<ov::Node>& matmul) {
    const auto& shape = matmul->input(1).get_partial_shape();
    if (!shape.rank().is_static() || shape.rank().get_length() != 3 || !shape[0].is_static())
        return 0;
    return shape[0].get_length();
}

bool is_2d_linear(const std::shared_ptr<ov::Node>& node) {
    if (!is_linear_layer(node.get()))
        return false;
    const auto& shape = node->input(1).get_partial_shape();
    return shape.rank().is_static() && shape.rank().get_length() == 2;
}

/// Checks whether a ReduceSum reduces exclusively over axis 0 (the expert dimension).
bool reduces_expert_axis(const std::shared_ptr<ov::Node>& reduce_sum) {
    const auto axes_const = ov::util::get_constant_from_source(reduce_sum->input_value(1));
    if (!axes_const)
        return false;
    const auto& rank = reduce_sum->get_input_partial_shape(0).rank();
    if (!rank.is_static())
        return false;
    const auto axes = axes_const->cast_vector<int64_t>();
    if (axes.size() != 1)
        return false;
    return ov::util::normalize(axes[0], rank.get_length()) == 0;
}

/// Walks backward through router ops from `router_weights` to find the single unclaimed 2D router MatMul
/// producing `num_experts` logits.
std::shared_ptr<ov::Node> find_router_matmul(const ov::Output<ov::Node>& router_weights, int64_t num_experts) {
    std::queue<ov::Node*> queue;
    std::unordered_set<ov::Node*> visited;
    std::vector<std::shared_ptr<ov::Node>> candidates;

    auto enqueue = [&](const ov::Output<ov::Node>& out) {
        auto* n = out.get_node();
        if (n && visited.insert(n).second)
            queue.push(n);
    };
    enqueue(router_weights);

    while (!queue.empty()) {
        ov::Node* node = queue.front();
        queue.pop();

        if (ov::is_type<ov::op::v0::Constant>(node) || ov::is_type<ov::op::v0::Parameter>(node) ||
            ov::is_type_any_of<ov::op::v0::ShapeOf, ov::op::v3::ShapeOf>(node)) {
            continue;
        }

        if (ov::is_type<ov::op::v0::MatMul>(node)) {
            auto mm = node->shared_from_this();
            if (is_2d_linear(mm) && !claimed(mm)) {
                const auto axes = weight_axes(mm);
                if (weight_dim(mm, axes.out_features) == num_experts)
                    candidates.push_back(mm);
            }
            continue;
        }

        if (ov::is_type_any_of<ov::op::v3::ScatterElementsUpdate,
                               ov::op::v12::ScatterElementsUpdate,
                               ov::op::v3::ScatterNDUpdate,
                               ov::op::v15::ScatterNDUpdate>(node)) {
            if (node->get_input_size() >= 3) {
                enqueue(node->input_value(1));
                enqueue(node->input_value(2));
            }
            continue;
        }

        if (ov::is_type_any_of<ov::op::v1::Reshape,
                               ov::op::v1::Transpose,
                               ov::op::v0::Unsqueeze,
                               ov::op::util::SqueezeBase,
                               ov::op::v0::Convert,
                               ov::op::v8::Slice,
                               ov::op::v1::StridedSlice,
                               ov::op::v1::Softmax,
                               ov::op::v8::Softmax,
                               ov::op::v0::Sigmoid,
                               ov::op::v1::TopK,
                               ov::op::v3::TopK,
                               ov::op::v11::TopK,
                               ov::op::v1::ReduceSum,
                               ov::op::v1::ReduceMean,
                               ov::op::v1::OneHot,
                               ov::op::v1::Split,
                               ov::op::v1::VariadicSplit,
                               ov::op::util::GatherBase,
                               ov::op::util::BroadcastBase>(node)) {
            if (node->get_input_size() > 0)
                enqueue(node->input_value(0));
            continue;
        }

        if (ov::is_type_any_of<ov::op::v1::Divide, ov::op::v1::Multiply, ov::op::v1::Add, ov::op::v1::Subtract>(
                node)) {
            enqueue(node->input_value(0));
            enqueue(node->input_value(1));
            continue;
        }

        if (ov::is_type<ov::op::v0::Concat>(node)) {
            for (size_t i = 0; i < node->get_input_size(); ++i)
                enqueue(node->input_value(i));
            continue;
        }
    }

    return candidates.size() == 1 ? candidates.front() : nullptr;
}

/// Matches `[Convert](Sigmoid([Convert](gate_gate_mm [+ bias])))` with output dim 1 and input dim `hidden`.
std::shared_ptr<ov::Node> match_sigmoid_gate(const ov::Output<ov::Node>& value, int64_t hidden) {
    const auto sig = unwrap_convert(value).get_node_shared_ptr();
    if (!ov::is_type<ov::op::v0::Sigmoid>(sig))
        return nullptr;
    const auto mm = unwrap_constant_bias(unwrap_convert(sig->input_value(0))).get_node_shared_ptr();
    if (!is_2d_linear(mm) || claimed(mm))
        return nullptr;
    const auto axes = weight_axes(mm);
    if (weight_dim(mm, axes.in_features) != hidden || weight_dim(mm, axes.out_features) != 1)
        return nullptr;
    return mm;
}

struct SharedExpert {
    std::shared_ptr<ov::Node> gate_mm;
    std::shared_ptr<ov::Node> up_mm;
    std::shared_ptr<ov::Node> down_mm;
    std::shared_ptr<ov::Node> gate_gate_mm;  ///< optional sigmoid gating MatMul
    std::shared_ptr<ov::Node> combine_add;   ///< Add(routed, shared)
};

/// Detects an optional gated/ungated shared expert added directly to `routed_root` (or `Reshape(routed_root)`).
std::optional<SharedExpert> detect_shared_expert(const std::shared_ptr<ov::Node>& routed_root,
                                                 int64_t hidden,
                                                 const std::unordered_set<ov::Node*>& routed_matmuls) {
    // Follow routed_root -> [Reshape] -> Add, requiring single consumer along the Partial path.
    if (!is_single_consumer(routed_root->output(0)))
        return std::nullopt;
    const auto first_target = *routed_root->output(0).get_target_inputs().begin();
    auto consumer = first_target.get_node()->shared_from_this();
    size_t target_index = first_target.get_index();
    if (ov::is_type<ov::op::v1::Reshape>(consumer)) {
        if (!is_single_consumer(consumer->output(0)))
            return std::nullopt;
        const auto next_target = *consumer->output(0).get_target_inputs().begin();
        consumer = next_target.get_node()->shared_from_this();
        target_index = next_target.get_index();
    }
    if (!ov::is_type<ov::op::v1::Add>(consumer) || claimed(consumer))
        return std::nullopt;

    const auto combine_add = consumer;
    ov::Output<ov::Node> shared_val = combine_add->input_value(1 - target_index);

    // Optional single-consumer Reshape on shared branch before Add.
    if (ov::is_type<ov::op::v1::Reshape>(shared_val.get_node())) {
        if (!is_single_consumer(shared_val))
            return std::nullopt;
        shared_val = shared_val.get_node()->input_value(0);
    }

    // Optional single-consumer sigmoid gating: Multiply(Sigmoid(gate_gate_mm), shared_down_mm) in either order.
    std::shared_ptr<ov::Node> gate_gate_mm;
    ov::Output<ov::Node> down_val = shared_val;
    if (ov::is_type<ov::op::v1::Multiply>(shared_val.get_node())) {
        if (!is_single_consumer(shared_val))
            return std::nullopt;
        const auto mul = shared_val.get_node_shared_ptr();
        if (auto g0 = match_sigmoid_gate(mul->input_value(0), hidden)) {
            gate_gate_mm = std::move(g0);
            down_val = mul->input_value(1);
        } else if (auto g1 = match_sigmoid_gate(mul->input_value(1), hidden)) {
            gate_gate_mm = std::move(g1);
            down_val = mul->input_value(0);
        } else {
            return std::nullopt;
        }
    }

    // Shared down projection: unclaimed single-consumer 2D linear MatMul without pre-Add bias.
    const auto down_mm = down_val.get_node_shared_ptr();
    if (!is_2d_linear(down_mm) || claimed(down_mm) || routed_matmuls.count(down_mm.get()) > 0 ||
        !is_single_consumer(down_mm->output(0))) {
        return std::nullopt;
    }
    const auto down_axes = weight_axes(down_mm);
    const int64_t shared_inter = weight_dim(down_mm, down_axes.in_features);
    if (shared_inter <= 0 || weight_dim(down_mm, down_axes.out_features) != hidden)
        return std::nullopt;

    // Shared SwiGLU/gated MLP body: Multiply(act(gate [+ bias]), up [+ bias]) in either order.
    const auto mul_val = down_mm->input_value(0);
    if (!ov::is_type<ov::op::v1::Multiply>(mul_val.get_node()) || !is_single_consumer(mul_val))
        return std::nullopt;
    const auto mul_node = mul_val.get_node_shared_ptr();

    auto match_gate_up = [&](const ov::Output<ov::Node>& act_side,
                             const ov::Output<ov::Node>& up_side)
        -> std::optional<std::pair<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>>> {
        const auto act_in = unwrap_activation(act_side);
        if (!act_in)
            return std::nullopt;
        const auto gate_mm = unwrap_constant_bias(*act_in).get_node_shared_ptr();
        const auto up_mm = unwrap_constant_bias(up_side).get_node_shared_ptr();
        if (!is_2d_linear(gate_mm) || !is_2d_linear(up_mm) || gate_mm == up_mm)
            return std::nullopt;
        if (claimed(gate_mm) || claimed(up_mm) || routed_matmuls.count(gate_mm.get()) > 0 ||
            routed_matmuls.count(up_mm.get()) > 0) {
            return std::nullopt;
        }
        if (gate_mm->input_value(0) != up_mm->input_value(0))
            return std::nullopt;
        const auto g_axes = weight_axes(gate_mm);
        const auto u_axes = weight_axes(up_mm);
        if (weight_dim(gate_mm, g_axes.in_features) != hidden ||
            weight_dim(up_mm, u_axes.in_features) != hidden ||
            weight_dim(gate_mm, g_axes.out_features) != shared_inter ||
            weight_dim(up_mm, u_axes.out_features) != shared_inter) {
            return std::nullopt;
        }
        return std::pair{gate_mm, up_mm};
    };

    auto gu = match_gate_up(mul_node->input_value(0), mul_node->input_value(1));
    if (!gu)
        gu = match_gate_up(mul_node->input_value(1), mul_node->input_value(0));
    if (!gu)
        return std::nullopt;

    return SharedExpert{gu->first, gu->second, down_mm, gate_gate_mm, combine_add};
}

int64_t fold_granularity(const std::vector<std::pair<std::shared_ptr<ov::Node>, int64_t>>& projections, int64_t size) {
    int64_t unit = 1;
    for (const auto& [matmul, axis] : projections) {
        const int64_t step = chain_granularity(matmul->input_value(1), axis, size);
        if (step > 0 && size % step == 0)
            unit = std::lcm(unit, step);
    }
    return unit;
}

Segment intermediate_split(int64_t size,
                           int64_t unit,
                           const std::shared_ptr<ov::Node>& down,
                           uint32_t world_size) {
    if (size % unit != 0)
        unit = 1;
    const int64_t units = size / unit;
    OPENVINO_ASSERT(units % world_size == 0,
                    "[MP][TP] '",
                    down->get_friendly_name(),
                    "' (",
                    kBlockName,
                    "): world size ",
                    world_size,
                    " does not divide the MoE intermediate size ",
                    size,
                    " evenly",
                    unit > 1 ? " in quantization groups of " + std::to_string(unit) : std::string{},
                    " (",
                    units,
                    " unit(s)). Every rank takes an equal share of the MoE intermediate dimension; use a number of "
                    "devices that divides ",
                    units,
                    ".");
    return {static_cast<size_t>(size), static_cast<size_t>(unit)};
}

}  // namespace

bool TPTiled3GemmMoEBlock::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(TPTiled3GemmMoEBlock);

    auto tile = wrap_type<ov::op::v0::Tile>({any_input(), any_input()});
    auto after_tile_reshape = wrap_type<ov::op::v1::Reshape>({tile, any_input()});

    auto gate = wrap_type<ov::op::v0::MatMul>({after_tile_reshape, any_input()});
    auto up = wrap_type<ov::op::v0::MatMul>({after_tile_reshape, any_input()});
    auto act = activation(with_bias(gate));
    auto up_out = with_bias(up);
    auto swiglu = wrap_type<ov::op::v1::Multiply>({act, up_out}) | wrap_type<ov::op::v1::Multiply>({up_out, act});
    auto down = wrap_type<ov::op::v0::MatMul>({swiglu, any_input()});
    auto down_out = down | wrap_type<ov::op::v1::Reshape>({down, any_input()});

    auto mul_router = wrap_type<ov::op::v1::Multiply>({down_out, any_input()}) |
                      wrap_type<ov::op::v1::Multiply>({any_input(), down_out});
    auto reduce_keep = wrap_type<ov::op::v1::ReduceSum>({mul_router, any_input()}, attrs_match({{"keep_dims", true}}));
    auto reduce_squeeze = wrap_type<ov::op::v0::Squeeze, ov::op::v15::Squeeze>({reduce_keep, any_input()}) |
                          wrap_type<ov::op::v0::Squeeze, ov::op::v15::Squeeze>({reduce_keep});
    auto reduce_no_keep =
        wrap_type<ov::op::v1::ReduceSum>({mul_router, any_input()}, attrs_match({{"keep_dims", false}}));
    auto routed_out = reduce_squeeze | reduce_no_keep;

    Matcher matcher(routed_out, kBlockName);
    bool annotated = false;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_output_size() == 0 || !matcher.match(node->output(0)))
            continue;

        const auto& map = matcher.get_pattern_value_map();
        const auto gate_mm = map.at(gate).get_node_shared_ptr();
        const auto up_mm = map.at(up).get_node_shared_ptr();
        const auto down_mm = map.at(down).get_node_shared_ptr();
        const auto mul_node = map.at(mul_router).get_node_shared_ptr();
        const auto routed_root = map.at(routed_out).get_node_shared_ptr();

        if (!is_linear_layer(gate_mm.get()) || !is_linear_layer(up_mm.get()) || !is_linear_layer(down_mm.get()))
            continue;
        if (gate_mm == up_mm || gate_mm->input_value(0) != up_mm->input_value(0))
            continue;
        if (claimed(gate_mm) || claimed(up_mm) || claimed(down_mm) || claimed(routed_root))
            continue;

        const auto reduce_node = map.count(reduce_keep) ? map.at(reduce_keep).get_node_shared_ptr()
                                                        : map.at(reduce_no_keep).get_node_shared_ptr();
        if (!reduces_expert_axis(reduce_node))
            continue;

        const int64_t num_experts = expert_count_3d(gate_mm);
        if (num_experts <= 0 || expert_count_3d(up_mm) != num_experts || expert_count_3d(down_mm) != num_experts)
            continue;

        const auto gate_axes = weight_axes(gate_mm);
        const auto up_axes = weight_axes(up_mm);
        const auto down_axes = weight_axes(down_mm);
        const int64_t routed_inter = weight_dim(down_mm, down_axes.in_features);
        const int64_t hidden = weight_dim(down_mm, down_axes.out_features);
        if (routed_inter <= 0 || hidden <= 0)
            continue;
        if (weight_dim(gate_mm, gate_axes.out_features) != routed_inter ||
            weight_dim(up_mm, up_axes.out_features) != routed_inter ||
            weight_dim(gate_mm, gate_axes.in_features) != hidden ||
            weight_dim(up_mm, up_axes.in_features) != hidden) {
            continue;
        }

        const auto down_out_val = map.at(down_out);
        const auto router_weights =
            mul_node->input_value(0) == down_out_val ? mul_node->input_value(1) : mul_node->input_value(0);
        const auto router_mm = find_router_matmul(router_weights, num_experts);

        const std::unordered_set<ov::Node*> routed_set{gate_mm.get(), up_mm.get(), down_mm.get()};
        const auto shared = detect_shared_expert(routed_root, hidden, routed_set);

        int64_t routed_unit = fold_granularity(
            {{gate_mm, gate_axes.out_features}, {up_mm, up_axes.out_features}, {down_mm, down_axes.in_features}},
            routed_inter);

        Segment routed_seg{};
        Segment shared_seg{};
        if (shared) {
            const auto sh_g_axes = weight_axes(shared->gate_mm);
            const auto sh_u_axes = weight_axes(shared->up_mm);
            const auto sh_d_axes = weight_axes(shared->down_mm);
            const int64_t shared_inter = weight_dim(shared->down_mm, sh_d_axes.in_features);
            const int64_t shared_unit = fold_granularity({{shared->gate_mm, sh_g_axes.out_features},
                                                          {shared->up_mm, sh_u_axes.out_features},
                                                          {shared->down_mm, sh_d_axes.in_features}},
                                                         shared_inter);
            if (shared_inter == routed_inter) {
                const int64_t joint_unit = std::lcm(routed_unit, shared_unit);
                routed_seg = intermediate_split(routed_inter, joint_unit, down_mm, m_config.world_size);
                shared_seg = routed_seg;
            } else {
                routed_seg = intermediate_split(routed_inter, routed_unit, down_mm, m_config.world_size);
                shared_seg = intermediate_split(shared_inter, shared_unit, shared->down_mm, m_config.world_size);
            }
        } else {
            routed_seg = intermediate_split(routed_inter, routed_unit, down_mm, m_config.world_size);
        }

        // Annotate routed experts: Expert-Intermediate TP with Partial output (no AllReduce on down_mm).
        annotate_projection(gate_mm,
                            ShardStrategy::COLUMN_PARALLEL,
                            {routed_seg},
                            Collective::NONE,
                            m_config.world_size,
                            kBlockName);
        annotate_projection(up_mm,
                            ShardStrategy::COLUMN_PARALLEL,
                            {routed_seg},
                            Collective::NONE,
                            m_config.world_size,
                            kBlockName);
        annotate_projection(down_mm,
                            ShardStrategy::ROW_PARALLEL,
                            {routed_seg},
                            Collective::NONE,
                            m_config.world_size,
                            kBlockName);

        if (router_mm && !claimed(router_mm))
            set_role(router_mm, ProjectionRole(ShardStrategy::REPLICATED, Collective::NONE, 0, kBlockName));

        if (shared) {
            annotate_projection(shared->gate_mm,
                                ShardStrategy::COLUMN_PARALLEL,
                                {shared_seg},
                                Collective::NONE,
                                m_config.world_size,
                                kBlockName);
            annotate_projection(shared->up_mm,
                                ShardStrategy::COLUMN_PARALLEL,
                                {shared_seg},
                                Collective::NONE,
                                m_config.world_size,
                                kBlockName);
            annotate_projection(shared->down_mm,
                                ShardStrategy::ROW_PARALLEL,
                                {shared_seg},
                                Collective::NONE,
                                m_config.world_size,
                                kBlockName);
            if (shared->gate_gate_mm && !claimed(shared->gate_gate_mm)) {
                set_role(shared->gate_gate_mm,
                         ProjectionRole(ShardStrategy::REPLICATED, Collective::NONE, 0, kBlockName));
            }
            // Combined MoE AllReduce after Add(routed, shared).
            set_role(shared->combine_add,
                     ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, kBlockName));
        } else {
            // No shared expert: reduce directly after ReduceSum (or its Squeeze when keep_dims=true).
            set_role(routed_root,
                     ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, kBlockName));
        }

        ++m_report->mlp_blocks;
        if (m_report->intermediate_size == 0)
            m_report->intermediate_size = routed_inter;
        annotated = true;
    }
    return annotated;
}

}  // namespace tp
}  // namespace mp
}  // namespace ov
