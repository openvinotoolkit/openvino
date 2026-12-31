// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "tile_flat_moe.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/runtime/shared_buffer.hpp"

namespace {

using NodePtr = std::shared_ptr<ov::Node>;
using Output = ov::Output<ov::Node>;

Output i64_const(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

bool is_elementwise(const NodePtr& node) {
    return ov::as_type_ptr<ov::op::util::UnaryElementwiseArithmetic>(node) ||
           ov::as_type_ptr<ov::op::util::BinaryElementwiseArithmetic>(node) || ov::is_type<ov::op::v4::Swish>(node) ||
           ov::is_type<ov::op::v0::Convert>(node);
}

bool is_constant_tree(const NodePtr& node) {
    if (ov::is_type<ov::op::v0::Constant>(node)) {
        return true;
    }
    if (ov::is_type<ov::op::v0::Parameter>(node) || node->get_input_size() == 0) {
        return false;
    }
    const auto inputs = node->input_values();
    return std::all_of(inputs.begin(), inputs.end(), [](const Output& input) {
        return is_constant_tree(input.get_node_shared_ptr());
    });
}

// Which axis of a flat weight holds the folded experts.
enum class Fold { ROWS = 0, COLUMNS = 1 };

// Gives a flat expert weight a leading expert axis, rebuilding the dequantization chain so that
// only the constants are shared between users.
class WeightTiler {
public:
    explicit WeightTiler(int64_t experts) : m_experts(experts) {}

    // [E*I, H] -> [E, I, H] for ROWS, [H, E*I] -> [E, H, I] for COLUMNS
    std::optional<Output> tile(const Output& weight, Fold fold) {
        const auto shape = weight.get_partial_shape();
        if (!shape.is_static() || shape.size() != 2 || shape[static_cast<size_t>(fold)].get_length() % m_experts != 0) {
            return std::nullopt;
        }
        const auto flat = weight.get_shape();
        const auto folded = flat[static_cast<size_t>(fold)];
        const std::vector<int64_t> target = fold == Fold::ROWS
                                                ? std::vector<int64_t>{m_experts,
                                                                       static_cast<int64_t>(folded / m_experts),
                                                                       static_cast<int64_t>(flat[1])}
                                                : std::vector<int64_t>{m_experts,
                                                                       static_cast<int64_t>(flat[0]),
                                                                       static_cast<int64_t>(folded / m_experts)};
        return visit(weight, fold, folded, target);
    }

private:
    // Splits one tensor of the chain: the folded axis becomes a leading expert axis.
    std::optional<Output> visit(const Output& value, Fold fold, size_t folded, const std::vector<int64_t>& target) {
        const auto node = value.get_node_shared_ptr();
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            return split_constant(constant, fold);
        }
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            const auto input = visit(node->input_value(0), fold, folded, target);
            if (!input) {
                return std::nullopt;
            }
            return Output(node->clone_with_new_inputs({*input}));
        }
        if (ov::is_type<ov::op::v1::Reshape>(node)) {
            // The final view [.., compressed groups] -> [flat weight]
            const auto source = node->input_value(0);
            const auto source_shape = source.get_partial_shape();
            const size_t axis = static_cast<size_t>(fold);
            if (!source_shape.is_static() || source_shape.size() < 2 ||
                source_shape[axis].get_length() % m_experts != 0) {
                return std::nullopt;
            }
            // Columns: the hidden axis must be preserved by the view
            if (fold == Fold::COLUMNS && source_shape[0] != value.get_partial_shape()[0]) {
                return std::nullopt;
            }
            const auto input = visit(source, fold, source.get_shape()[axis], target);
            if (!input) {
                return std::nullopt;
            }
            return Output(std::make_shared<ov::op::v1::Reshape>(*input, i64_const(target), false));
        }
        if (ov::is_type<ov::op::v1::Multiply>(node) || ov::is_type<ov::op::v1::Subtract>(node) ||
            ov::is_type<ov::op::v1::Add>(node)) {
            ov::OutputVector inputs;
            const auto rank = value.get_partial_shape().size();
            const size_t axis = static_cast<size_t>(fold);
            for (const auto& input : node->input_values()) {
                const auto shape = input.get_partial_shape();
                if (!shape.is_static() || !is_constant_tree(input.get_node_shared_ptr())) {
                    return std::nullopt;
                }
                if (shape.size() == 0 || ov::shape_size(input.get_shape()) == 1) {
                    inputs.push_back(input);
                } else if (shape.size() == rank && shape[axis] == ov::Dimension(static_cast<int64_t>(folded))) {
                    const auto split = visit(input, fold, folded, target);
                    if (!split) {
                        return std::nullopt;
                    }
                    inputs.push_back(*split);
                } else {
                    return std::nullopt;
                }
            }
            return Output(node->clone_with_new_inputs(inputs));
        }
        return std::nullopt;
    }

    std::optional<Output> split_constant(const std::shared_ptr<ov::op::v0::Constant>& constant, Fold fold) {
        const auto key = std::make_pair(constant.get(), fold);
        if (const auto it = m_constants.find(key); it != m_constants.end()) {
            return Output(it->second.second);
        }
        const auto shape = constant->get_shape();
        const size_t axis = static_cast<size_t>(fold);
        if (shape.size() <= axis || shape[axis] % m_experts != 0) {
            return std::nullopt;
        }
        const size_t experts = static_cast<size_t>(m_experts);
        const size_t per_expert = shape[axis] / experts;
        const size_t outer = fold == Fold::ROWS ? 1 : shape[0];
        size_t inner = per_expert;
        for (size_t i = axis + 1; i < shape.size(); ++i) {
            inner *= shape[i];
        }
        const size_t block_bits = inner * constant->get_element_type().bitwidth();
        if (block_bits % 8 != 0) {
            return std::nullopt;
        }

        ov::Shape new_shape{experts};
        if (fold == Fold::COLUMNS) {
            new_shape.push_back(shape[0]);
        }
        new_shape.push_back(per_expert);
        new_shape.insert(new_shape.end(), shape.begin() + axis + 1, shape.end());

        const auto* source = static_cast<const char*>(constant->get_data_ptr());
        std::shared_ptr<ov::op::v0::Constant> result;
        if (fold == Fold::ROWS) {
            // Same element order, only the shape changes: share the data
            const auto buffer =
                std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::op::v0::Constant>>>(const_cast<char*>(source),
                                                                                          constant->get_byte_size(),
                                                                                          constant);
            result = std::make_shared<ov::op::v0::Constant>(constant->get_element_type(), new_shape, buffer);
        } else {
            ov::Tensor moved(constant->get_element_type(), new_shape);
            auto* destination = static_cast<char*>(moved.data());
            const size_t block = block_bits / 8;
            for (size_t o = 0; o < outer; ++o) {
                for (size_t e = 0; e < experts; ++e) {
                    std::memcpy(destination + (e * outer + o) * block, source + (o * experts + e) * block, block);
                }
            }
            result = std::make_shared<ov::op::v0::Constant>(moved);
        }
        if (fold == Fold::ROWS) {
            // Keeps e.g. the weightless caching attribute valid: the data is the same
            result->get_rt_info() = constant->get_rt_info();
        }
        result->set_friendly_name(constant->get_friendly_name() + "/expert_major");
        // Keep the source alive so that its address stays a unique key
        m_constants.emplace(key, std::make_pair(constant, result));
        return Output(result);
    }

    int64_t m_experts;
    std::map<std::pair<const ov::op::v0::Constant*, Fold>,
             std::pair<std::shared_ptr<ov::op::v0::Constant>, std::shared_ptr<ov::op::v0::Constant>>>
        m_constants;
};

struct Projection {
    std::shared_ptr<ov::op::v0::MatMul> matmul;
    Output weight;  // [E, I, H]
};

struct FlatMoE {
    NodePtr scatter;
    std::shared_ptr<ov::op::v0::MatMul> down;
    Output activation;  // [T, E, I]
    Output hidden;      // [T, H]
    int64_t experts = 0;
    int64_t intermediate = 0;
    // Reshape [T, E, I] leaves of the activation tree
    std::unordered_map<NodePtr, Projection> projections;
    Output down_weight;  // [E, H, I]
};

template <typename T>
std::shared_ptr<T> input_of(const NodePtr& node, size_t port) {
    return ov::as_type_ptr<T>(node->input_value(port).get_node_shared_ptr());
}

// scatter -> Unsqueeze -> Multiply(activation) -> Reshape -> MatMul(down)
std::optional<FlatMoE> match(const NodePtr& scatter, WeightTiler& tiler, int64_t experts) {
    const auto only_user = [](const Output& value) -> NodePtr {
        const auto users = value.get_target_inputs();
        return users.size() == 1 ? users.begin()->get_node()->shared_from_this() : nullptr;
    };
    const auto unsqueeze = ov::as_type_ptr<ov::op::v0::Unsqueeze>(only_user(scatter->output(0)));
    if (!unsqueeze) {
        return std::nullopt;
    }
    const auto weighted = ov::as_type_ptr<ov::op::v1::Multiply>(only_user(unsqueeze->output(0)));
    if (!weighted) {
        return std::nullopt;
    }
    const auto flatten = ov::as_type_ptr<ov::op::v1::Reshape>(only_user(weighted->output(0)));
    if (!flatten) {
        return std::nullopt;
    }
    const auto down = ov::as_type_ptr<ov::op::v0::MatMul>(only_user(flatten->output(0)));
    if (!down || down->get_transpose_a() || !down->get_transpose_b() || down->input_value(0) != flatten->output(0)) {
        return std::nullopt;
    }

    FlatMoE moe;
    moe.scatter = scatter;
    moe.down = down;
    moe.experts = experts;
    moe.activation = weighted->input_value(weighted->input_value(0) == unsqueeze->output(0) ? 1 : 0);

    const auto shape = moe.activation.get_partial_shape();
    if (shape.rank() != ov::Rank(3) || !shape[1].is_static() || shape[1].get_length() != experts ||
        !shape[2].is_static()) {
        return std::nullopt;
    }
    moe.intermediate = shape[2].get_length();

    std::function<bool(const Output&)> visit = [&](const Output& value) {
        const auto node = value.get_node_shared_ptr();
        if (is_constant_tree(node)) {
            // Scalars only: they broadcast the same in [T, E, I] and [E, T, I]
            return value.get_partial_shape().is_static() && ov::shape_size(value.get_shape()) == 1;
        }
        if (const auto view = ov::as_type_ptr<ov::op::v1::Reshape>(node)) {
            if (moe.projections.count(node)) {
                return true;
            }
            const auto matmul = input_of<ov::op::v0::MatMul>(view, 0);
            const auto view_shape = value.get_partial_shape();
            if (!matmul || matmul->get_transpose_a() || !matmul->get_transpose_b() ||
                view_shape.rank() != ov::Rank(3) || view_shape[1] != shape[1] || view_shape[2] != shape[2]) {
                return false;
            }
            const auto hidden = matmul->input_value(0);
            if (hidden.get_partial_shape().rank() != ov::Rank(2) || (moe.hidden.get_node() && moe.hidden != hidden)) {
                return false;
            }
            moe.hidden = hidden;
            const auto weight = tiler.tile(matmul->input_value(1), Fold::ROWS);
            if (!weight) {
                return false;
            }
            moe.projections.emplace(node, Projection{matmul, *weight});
            return true;
        }
        if (!is_elementwise(node)) {
            return false;
        }
        const auto inputs = node->input_values();
        return std::all_of(inputs.begin(), inputs.end(), visit);
    };
    if (!visit(moe.activation) || moe.projections.empty()) {
        return std::nullopt;
    }

    const auto down_weight = tiler.tile(down->input_value(1), Fold::COLUMNS);
    if (!down_weight) {
        return std::nullopt;
    }
    moe.down_weight = *down_weight;
    return moe;
}

void rewrite(const FlatMoE& moe) {
    const auto name = moe.down->get_friendly_name();
    // [T, H] -> [E*T, H] -> [E, T, H]
    const auto tile = std::make_shared<ov::op::v0::Tile>(moe.hidden, i64_const({moe.experts, 1}));
    tile->set_friendly_name(name + "/moe_tile");
    const auto hidden_size = moe.hidden.get_partial_shape()[1].get_length();
    const auto tiled = std::make_shared<ov::op::v1::Reshape>(tile, i64_const({moe.experts, -1, hidden_size}), false);

    std::unordered_map<NodePtr, Output> rebuilt;
    std::function<Output(const Output&)> rebuild = [&](const Output& value) -> Output {
        const auto node = value.get_node_shared_ptr();
        if (const auto it = rebuilt.find(node); it != rebuilt.end()) {
            return it->second;
        }
        Output result = value;
        if (const auto it = moe.projections.find(node); it != moe.projections.end()) {
            const auto matmul = std::make_shared<ov::op::v0::MatMul>(tiled, it->second.weight, false, true);
            matmul->set_friendly_name(it->second.matmul->get_friendly_name() + "/experts");
            ov::copy_runtime_info(it->second.matmul, matmul);
            result = matmul;
        } else if (!is_constant_tree(node)) {
            ov::OutputVector inputs;
            for (const auto& input : node->input_values()) {
                inputs.push_back(rebuild(input));
            }
            const auto copy = node->clone_with_new_inputs(inputs);
            copy->set_friendly_name(node->get_friendly_name() + "/experts");
            ov::copy_runtime_info(node, copy);
            result = copy;
        }
        rebuilt.emplace(node, result);
        return result;
    };
    const auto activation = rebuild(moe.activation);

    const auto down = std::make_shared<ov::op::v0::MatMul>(activation, moe.down_weight, false, true);
    down->set_friendly_name(name + "/experts");
    ov::copy_runtime_info(moe.down, down);
    // scores [T, E] -> [E, T, 1]
    const auto transposed = std::make_shared<ov::op::v1::Transpose>(moe.scatter->output(0), i64_const({1, 0}));
    const auto scores = std::make_shared<ov::op::v1::Reshape>(transposed, i64_const({moe.experts, -1, 1}), false);
    const auto weighted = std::make_shared<ov::op::v1::Multiply>(down, scores);
    weighted->set_friendly_name(name + "/weighted");
    const auto sum = std::make_shared<ov::op::v1::ReduceSum>(weighted, i64_const({0}), false);
    sum->set_friendly_name(name + "/reduce_experts");
    moe.down->output(0).replace(sum->output(0));
}

}  // namespace

bool ov::npuw::TileFlatMoE::run_on_model(const std::shared_ptr<ov::Model>& model) {
    m_layers = 0;

    // Routed scores: ScatterElementsUpdate of the TopK selection into [T, E]
    std::vector<std::pair<NodePtr, int64_t>> scatters;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v3::ScatterElementsUpdate>(node) &&
            !ov::is_type<ov::op::v12::ScatterElementsUpdate>(node)) {
            continue;
        }
        auto indices = node->input_value(1);
        while (ov::is_type<ov::op::v0::Convert>(indices.get_node())) {
            indices = indices.get_node()->input_value(0);
        }
        const auto shape = node->get_output_partial_shape(0);
        if (ov::is_type<ov::op::v11::TopK>(indices.get_node()) && indices.get_index() == 1 &&
            shape.rank() == ov::Rank(2) && shape[1].is_static()) {
            scatters.emplace_back(node, shape[1].get_length());
        }
    }
    if (scatters.empty()) {
        return false;
    }

    std::map<int64_t, WeightTiler> tilers;
    for (const auto& [scatter, experts] : scatters) {
        auto& tiler = tilers.try_emplace(experts, experts).first->second;
        if (const auto moe = match(scatter, tiler, experts)) {
            rewrite(*moe);
            ++m_layers;
        }
    }
    if (m_layers == 0) {
        return false;
    }
    model->validate_nodes_and_infer_types();
    LOG_INFO("TileFlatMoE: rewrote " << m_layers << " flat MoE layers into the tiled form");
    return true;
}
