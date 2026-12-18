// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fc_horizontal_fusion.hpp"

#include <algorithm>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {

namespace {

/// @brief Hints the OS to evict the file-backed Constants that folding @p source reads.
void evict_fold_inputs(const ov::Output<ov::Node>& source) {
    auto* node = source.get_node();
    if (ov::is_type<ov::op::v0::Convert>(node) || ov::is_type<ov::op::v1::Transpose>(node)) {
        node = node->get_input_node_ptr(0);
    }
    if (auto* constant = ov::as_type<ov::op::v0::Constant>(node)) {
        ov::weight_sharing::Extension::hint_evict(*constant);
    }
}

bool is_constant_node(const ov::Node* node) {
    if (ov::is_type<ov::op::v0::Constant>(node)) {
        return true;
    }
    if (ov::is_type<ov::op::v0::Convert>(node) || ov::is_type<ov::op::v1::Transpose>(node)) {
        return ov::is_type<ov::op::v0::Constant>(node->get_input_node_ptr(0));
    }
    return false;
}

bool is_scalar_const_output(const ov::Output<ov::Node>& output) {
    if (!ov::is_type<ov::op::v0::Constant>(output.get_node())) {
        return false;
    }
    const auto& shape = output.get_partial_shape();
    return shape.is_static() && ov::shape_size(shape.to_shape()) == 1;
}

bool has_result_consumer(const ov::Output<ov::Node>& output) {
    const auto& targets = output.get_target_inputs();
    return std::any_of(targets.begin(), targets.end(), [](const ov::Input<ov::Node>& in) {
        return ov::is_type<ov::op::v0::Result>(in.get_node());
    });
}

struct BiasAddMatch {
    ov::NodeVector add_nodes;
    ov::OutputVector bias_outputs;
    int64_t bias_rank = -1;
};

// Matches when every FC has a Placeholder bias and a single v1::Add consumer with a [1, ..., 1, N]
// Constant bias whose last dim equals that FC's output channels (N) and whose rank and element type
// match across the group without broadcasting the FC output rank.
std::optional<BiasAddMatch> find_absorbable_bias_adds(const std::vector<std::shared_ptr<op::FullyConnectedCompressed>>& fc_nodes) {
    if (fc_nodes.empty()) {
        return std::nullopt;
    }
    BiasAddMatch result;
    result.add_nodes.reserve(fc_nodes.size());
    result.bias_outputs.reserve(fc_nodes.size());
    ov::element::Type bias_et = ov::element::dynamic;
    for (const auto& fc : fc_nodes) {
        if (!ov::is_type<op::Placeholder>(fc->get_input_node_ptr(2))) {
            return std::nullopt;
        }
        const auto& w_ps = fc->get_input_partial_shape(1);
        const auto& out_ps = fc->get_output_partial_shape(0);
        if (!w_ps.is_static() || w_ps.size() != 2 || out_ps.rank().is_dynamic()) {
            return std::nullopt;
        }
        const size_t n_axis = fc->get_transpose_b() ? 0 : 1;
        const auto fc_n_size = static_cast<size_t>(w_ps[n_axis].get_length());

        const auto& targets = fc->get_output_target_inputs(0);
        if (targets.size() != 1) {
            return std::nullopt;
        }
        auto* add_node = ov::as_type<ov::op::v1::Add>(targets.begin()->get_node());
        if (!add_node || add_node->get_autob().m_type != ov::op::AutoBroadcastType::NUMPY) {
            return std::nullopt;
        }
        const size_t bias_idx = (add_node->input_value(0) == fc->output(0)) ? 1 : 0;
        const auto bias_out = add_node->input_value(bias_idx);
        if (!ov::is_type<ov::op::v0::Constant>(bias_out.get_node())) {
            return std::nullopt;
        }
        const auto& bias_ps = bias_out.get_partial_shape();
        if (!bias_ps.is_static() || bias_ps.size() == 0 || bias_ps.size() > out_ps.size()) {
            return std::nullopt;
        }
        const auto bias_shape = bias_ps.to_shape();
        const auto rank = static_cast<int64_t>(bias_shape.size());
        if (result.bias_rank == -1) {
            result.bias_rank = rank;
            bias_et = bias_out.get_element_type();
        } else if (result.bias_rank != rank || bias_et != bias_out.get_element_type()) {
            return std::nullopt;
        }
        const size_t ndim_size = bias_shape.back();
        if (ndim_size != fc_n_size || ov::shape_size(bias_shape) != ndim_size) {
            return std::nullopt;
        }
        result.add_nodes.push_back(add_node->shared_from_this());
        result.bias_outputs.push_back(bias_out);
    }
    return result;
}

struct ScalarMulMatch {
    ov::OutputVector mul_outputs;
    ov::NodeVector mul_nodes;
    std::shared_ptr<ov::op::v0::Constant> scalar_const;
};

// Matches when every branch output has a single v1::Multiply consumer with an identical scalar
// Constant (matching element type and value, rank <= branch output rank) and no Result consumers
// so replace_output_update_name can safely reconnect consumers to the multi-output VariadicSplit.
std::optional<ScalarMulMatch> find_hoistable_scalar_muls(const ov::OutputVector& branch_outputs) {
    if (branch_outputs.empty()) {
        return std::nullopt;
    }
    ScalarMulMatch result;
    result.mul_outputs.reserve(branch_outputs.size());
    result.mul_nodes.reserve(branch_outputs.size());
    float expected_val = 0.0f;
    ov::element::Type expected_et = ov::element::dynamic;
    for (const auto& output : branch_outputs) {
        const auto& targets = output.get_target_inputs();
        if (targets.size() != 1) {
            return std::nullopt;
        }
        auto* target_node = targets.begin()->get_node();
        if (!ov::is_type<ov::op::v1::Multiply>(target_node) || has_result_consumer(target_node->output(0))) {
            return std::nullopt;
        }
        std::shared_ptr<ov::op::v0::Constant> cur_const;
        for (const auto& in : target_node->inputs()) {
            if (in.get_source_output() != output) {
                if (!is_scalar_const_output(in.get_source_output())) {
                    return std::nullopt;
                }
                cur_const = ov::as_type_ptr<ov::op::v0::Constant>(in.get_source_output().get_node_shared_ptr());
            }
        }
        if (!cur_const) {
            return std::nullopt;
        }
        const auto& out_ps = output.get_partial_shape();
        if (out_ps.rank().is_dynamic() || cur_const->get_shape().size() > out_ps.size()) {
            return std::nullopt;
        }
        const float cur_val = cur_const->cast_vector<float>()[0];
        if (!result.scalar_const) {
            expected_val = cur_val;
            expected_et = cur_const->get_element_type();
            result.scalar_const = cur_const;
        } else if (cur_const->get_element_type() != expected_et || cur_val != expected_val) {
            return std::nullopt;
        }
        result.mul_outputs.push_back(target_node->output(0));
        result.mul_nodes.push_back(target_node->shared_from_this());
    }
    return result;
}

bool is_gated_mlp_activation(const ov::Node* node, const ov::Output<ov::Node>& expected_input) {
    // ov::pass::GLUFusion matches only 1-input v4::Swish (default beta = 1.0) and v7::Gelu.
    if (ov::is_type<ov::op::v4::Swish>(node)) {
        return node->get_input_size() == 1 && node->input_value(0) == expected_input;
    }
    if (ov::is_type<ov::op::v7::Gelu>(node)) {
        return node->input_value(0) == expected_input;
    }
    return false;
}

bool matches_gated_mlp_order(const ov::Output<ov::Node>& gate_end, const ov::Output<ov::Node>& up_end) {
    if (gate_end.get_target_inputs().size() != 1 || up_end.get_target_inputs().size() != 1) {
        return false;
    }
    auto* act = gate_end.get_target_inputs().begin()->get_node();
    if (!is_gated_mlp_activation(act, gate_end)) {
        return false;
    }
    const auto gate_out = act->output(0);
    if (gate_out.get_target_inputs().size() != 1) {
        return false;
    }
    const auto* mul = gate_out.get_target_inputs().begin()->get_node();
    if (!ov::is_type<ov::op::v1::Multiply>(mul)) {
        return false;
    }
    if (up_end.get_target_inputs().begin()->get_node() != mul) {
        return false;
    }
    const auto in0 = mul->input_value(0);
    const auto in1 = mul->input_value(1);
    return (in0 == gate_out && in1 == up_end) || (in0 == up_end && in1 == gate_out);
}

bool is_gated_mlp_pair(const std::shared_ptr<op::FullyConnectedCompressed>& fc0,
                       const std::shared_ptr<op::FullyConnectedCompressed>& fc1) {
    const auto& w0_ps = fc0->get_input_partial_shape(1);
    const auto& w1_ps = fc1->get_input_partial_shape(1);
    if (!w0_ps.is_static() || !w1_ps.is_static() || w0_ps.size() != 2 || w1_ps.size() != 2) {
        return false;
    }
    if (fc0->get_transpose_b() != fc1->get_transpose_b()) {
        return false;
    }
    const size_t n_axis = fc0->get_transpose_b() ? 0 : 1;
    if (w0_ps[n_axis].get_length() == 2 || w0_ps[n_axis].get_length() != w1_ps[n_axis].get_length()) {
        return false;
    }
    const auto& out0_ps = fc0->get_output_partial_shape(0);
    const auto& out1_ps = fc1->get_output_partial_shape(0);
    if (out0_ps.rank().is_dynamic() || out1_ps.rank().is_dynamic() || out0_ps.size() != out1_ps.size() ||
        out0_ps.size() == 0 || out0_ps.size() > 5 || !out0_ps[out0_ps.size() - 1].is_static() ||
        !out1_ps[out1_ps.size() - 1].is_static()) {
        return false;
    }

    // Advance only through post-FC ops that FullyConnectedHorizontalFusion itself absorbs or hoists
    // so ov::pass::GLUFusion is guaranteed to see VariadicSplit feeding Swish/Gelu and Multiply directly.
    ov::OutputVector ends{fc0->output(0), fc1->output(0)};
    if (auto bias_match = find_absorbable_bias_adds({fc0, fc1})) {
        ends = {bias_match->add_nodes[0]->output(0), bias_match->add_nodes[1]->output(0)};
    }
    if (auto mul_match = find_hoistable_scalar_muls(ends)) {
        ends = std::move(mul_match->mul_outputs);
    }
    return matches_gated_mlp_order(ends[0], ends[1]) || matches_gated_mlp_order(ends[1], ends[0]);
}

}  // namespace

FullyConnectedHorizontalFusion::FullyConnectedHorizontalFusion(bool fuse_mlp_swiglu,
                                                               bool evict_folded_weights,
                                                               bool fuse_2fc_gated_mlp) {
    using namespace ov::pass::pattern;

    // Three FCs connected to the same input
    size_t min_num_fcs_to_fuse = 3;
    // Note:
    // - When fuse_mlp_swiglu is true (non-XMX cldnn FC+SwiGLU fusion or TernOCL int2), any 2-FC group is allowed.
    // - When fuse_2fc_gated_mlp is true (XMX/oneDNN GPUs), only 2-FC gated-MLP pairs (Multiply(Swish/Gelu(fc_a), fc_b))
    //   are merged so GLUFusion collapses VariadicSplit + activation + Multiply into a single OpenCL SwiGLU primitive
    //   without introducing non-optimizable VariadicSplit/crop copies for arbitrary 2-FC groups.
    if (fuse_mlp_swiglu) {
        min_num_fcs_to_fuse = 2;
    }
    auto is_target_pattern = [min_num_fcs_to_fuse, fuse_2fc_gated_mlp](const Output<Node>& output) {
        // Four covers the qkv, z, a and b projections of a linear-attention layer, or Q, K and V next to an indexer query, all
        // reading one input. Larger groups are not fused.
        const size_t max_num_fcs_to_fuse = 4;
        // Currently this pass targets only compressed FCs (such projection groups) on dynamic generative models
        // inputs: input, weight, bias, scale, [zp]
        // Bias/scale/zp are constant or none
        // if it is not constant, the only allowed cases are Constant => convert/transpose
        // All FCs have same # of valid inputs (e.g., if one of the fc has zp, all fcs have zp)
        const auto* fc = ov::as_type<op::FullyConnectedCompressed>(output.get_node());
        if (!fc || fc->get_output_target_inputs(0).empty()) {
            return false;
        }
        const auto input = fc->input_value(0);
        if (!fc->get_input_partial_shape(0).is_dynamic()) {
            return false;
        }
        std::vector<std::shared_ptr<op::FullyConnectedCompressed>> user_fcs;
        user_fcs.reserve(max_num_fcs_to_fuse);
        int32_t nodes_with_bias = 0;
        int32_t nodes_with_zp = 0;
        for (const auto& u : input.get_node_shared_ptr()->get_users()) {
            const auto fc_user = ov::as_type_ptr<op::FullyConnectedCompressed>(u);
            if (!fc_user || fc_user->input_value(0) != input || fc_user->get_output_target_inputs(0).empty()) {
                continue;
            }

            // Skip horizontal fusion when the weight is not a constant. The fused-weight Concat
            // created during fusion relies on constant-folding at compile time; with a non-constant
            // weight (e.g. weights provided as runtime inputs) it cannot fold, survives to program
            // build, and may hit formats/types without a Concat implementation. Even when a Concat
            // impl exists, concatenating weights on every inference is pure overhead with no benefit.
            if (!is_constant_node(fc_user->get_input_node_ptr(1))) {
                return false;
            }

            auto num_inputs = fc_user->inputs().size();
            if (num_inputs >= 5) {
                nodes_with_zp++;
            }
            for (size_t i = 2; i < num_inputs; ++i) {
                const auto* fc_input = fc_user->get_input_node_ptr(i);
                const bool is_placeholder = ov::is_type<op::Placeholder>(fc_input);
                if (!is_constant_node(fc_input) && !is_placeholder) {
                    return false;
                }
                if (i == 2 && !is_placeholder) {
                    nodes_with_bias++;
                }
            }
            user_fcs.push_back(fc_user);
        }
        const size_t user_fc_count = user_fcs.size();
        const bool valid_fc_count = (user_fc_count >= min_num_fcs_to_fuse && user_fc_count <= max_num_fcs_to_fuse) ||
                                    (fuse_2fc_gated_mlp && user_fc_count == 2 && is_gated_mlp_pair(user_fcs[0], user_fcs[1]));
        return valid_fc_count &&
               (nodes_with_bias == static_cast<int32_t>(user_fc_count) || nodes_with_bias == 0) &&
               (nodes_with_zp == static_cast<int32_t>(user_fc_count) || nodes_with_zp == 0);
    };

    auto target_fc = wrap_type<op::FullyConnectedCompressed>(is_target_pattern);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto m_fc = pattern_map.at(target_fc).get_node_shared_ptr();
        if (transformation_callback(m_fc)) {
            return false;
        }
        const auto input = m_fc->input_value(0);
        const auto input_node = input.get_node_shared_ptr();
        std::vector<std::shared_ptr<op::FullyConnectedCompressed>> fc_nodes;
        ov::NodeVector fc_nodes_vec;
        ov::OutputVector weight_nodes;
        ov::OutputVector scale_nodes;
        ov::OutputVector bias_nodes;
        ov::OutputVector zp_nodes;
        ov::OutputVector folded_inputs;
        int64_t bias_rank = -1;
        for (const auto& user : input_node->get_users()) {
            const auto fc_user = ov::as_type_ptr<op::FullyConnectedCompressed>(user);
            if (fc_user && fc_user->input_value(0) == input && !fc_user->get_output_target_inputs(0).empty()) {
                OPENVINO_ASSERT(fc_user->inputs().size() >= 4, "Compressed FC should have at least 4 inputs");
                fc_nodes.push_back(fc_user);
                fc_nodes_vec.push_back(fc_user);
                weight_nodes.push_back(fc_user->input_value(1));
                if (!ov::is_type<op::Placeholder>(fc_user->get_input_node_ptr(2))) {
                    const auto& b_ps = fc_user->get_input_partial_shape(2);
                    if (b_ps.rank().is_dynamic()) {
                        return false;
                    }
                    if (bias_rank == -1) {
                        bias_rank = b_ps.rank().get_length();
                    }
                    if (bias_rank != b_ps.rank().get_length()) {
                        return false;
                    }
                    bias_nodes.push_back(fc_user->input_value(2));
                }
                scale_nodes.push_back(fc_user->input_value(3));
                if (fc_user->inputs().size() > 4) {
                    zp_nodes.push_back(fc_user->input_value(4));
                }
            }
        }
        OPENVINO_ASSERT(fc_nodes.size() >= 2, "FullyConnectedHorizontalFusion: expected at least 2 FCs");
        // Weight layout depends on transpose_b: [N, K] when transpose_b=true (default),
        // [K, N] when transpose_b=false.
        const size_t weight_idx = 1;
        const auto& weight0_ps = fc_nodes[0]->get_input_partial_shape(weight_idx);
        const auto& out0_ps = fc_nodes[0]->get_output_partial_shape(0);
        if (!weight0_ps.is_static() || weight0_ps.size() != 2 || out0_ps.rank().is_dynamic() || out0_ps.size() == 0) {
            return false;
        }
        const bool transpose_b = fc_nodes[0]->get_transpose_b();
        // n_axis is the output (N) dimension, k_axis the contraction (K) dimension.
        const size_t n_axis = transpose_b ? 0 : 1;
        const size_t k_axis = transpose_b ? 1 : 0;
        const auto weight_dtype = fc_nodes[0]->get_input_element_type(weight_idx);
        const auto k_size = fc_nodes[0]->get_input_shape(weight_idx)[k_axis];
        const auto output_type = fc_nodes[0]->get_output_type();
        const bool transpose_b_scale = fc_nodes[0]->get_transpose_b_scale();
        const bool transpose_b_zp = fc_nodes[0]->get_transpose_b_zp();
        // Scale/ZP are [N, groups] when transposed, [groups, N] otherwise.
        auto get_param_n_axis = [](const ov::Output<ov::Node>& output, bool transposed) -> int64_t {
            const auto& ps = output.get_partial_shape();
            if (ps.rank().is_dynamic()) {
                return -1;
            }
            const auto rank = ps.rank().get_length();
            return transposed ? 0 : std::max<int64_t>(0, rank - 1);
        };
        std::vector<int64_t> orig_n_sizes;
        orig_n_sizes.reserve(fc_nodes.size());
        // merge weights, scale, zp
        for (const auto& fc : fc_nodes) {
            const auto& weight_ps = fc->get_input_partial_shape(weight_idx);
            if (!weight_ps.is_static() || weight_ps.size() != 2) {
                return false;
            }
            if (k_size != fc->get_input_shape(weight_idx)[k_axis]) {
                return false;
            }
            if (weight_dtype != fc->get_input_element_type(weight_idx) || output_type != fc->get_output_type()) {
                return false;
            }
            if (transpose_b != fc->get_transpose_b() || transpose_b_scale != fc->get_transpose_b_scale() ||
                transpose_b_zp != fc->get_transpose_b_zp() || fc->get_weights_layout() == op::FcWeightsLayout::GNK) {
                return false;
            }
            orig_n_sizes.push_back(static_cast<int64_t>(fc->get_input_shape(weight_idx)[n_axis]));
        }
        // Concatenates and folds the given constant-like nodes into a Constant right away, instead of relying on ConstantFolding pass:
        // unfolded Concat on weights (e.g. in case of unsupported precision) may then fail the pipeline if the GPU also doesn't support this.
        // So if the concatenation at ov::Model is not possible, the transformation just returns false
        auto concat_and_fold = [](const ov::OutputVector& outputs, int64_t axis, std::string_view name_suffix) -> std::shared_ptr<ov::Node> {
            const auto& reference_shape = outputs.front().get_partial_shape();
            if (!reference_shape.is_static() || axis < 0 || axis >= reference_shape.rank().get_length()) {
                return nullptr;
            }
            for (const auto& output : outputs) {
                const auto& shape = output.get_partial_shape();
                if (!shape.is_static() || shape.rank() != reference_shape.rank() || output.get_element_type() != outputs.front().get_element_type()) {
                    return nullptr;
                }
                for (int64_t dim = 0; dim < shape.rank().get_length(); ++dim) {
                    if (dim != axis && shape[dim] != reference_shape[dim]) {
                        return nullptr;
                    }
                }
            }
            auto concat = std::make_shared<ov::op::v0::Concat>(outputs, axis);
            auto folded = ov::util::get_constant_from_source(concat);
            if (!folded) {
                GPU_DEBUG_TRACE_DETAIL << "FullyConnectedHorizontalFusion: failed to constant-fold the concat of " << name_suffix << std::endl;
                return nullptr;
            }
            const auto nodes = ov::as_node_vector(outputs);
            folded->set_friendly_name(nodes[0]->get_friendly_name() + std::string(name_suffix));
            ov::copy_runtime_info(nodes, folded);
            return folded;
        };

        // Fold weights and scales before the graph is modified below, so that bailing out leaves the model intact
        auto fused_weight = concat_and_fold(weight_nodes, transpose_b ? 0 : 1, "_fused_weight");
        if (!fused_weight) {
            return false;
        }
        folded_inputs.insert(folded_inputs.end(), weight_nodes.begin(), weight_nodes.end());

        auto fused_scale = concat_and_fold(scale_nodes, get_param_n_axis(scale_nodes[0], transpose_b_scale), "_fused_scale");
        if (!fused_scale) {
            return false;
        }
        folded_inputs.insert(folded_inputs.end(), scale_nodes.begin(), scale_nodes.end());

        std::shared_ptr<ov::Node> fused_zps;
        if (!zp_nodes.empty()) {
            bool single_zp_value = (ov::shape_size(zp_nodes[0].get_shape()) == 1);
            int32_t scalar_zp_val = 0;
            if (single_zp_value) {
                if (auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_nodes[0].get_node_shared_ptr())) {
                    scalar_zp_val = zp_const->cast_vector<int32_t>()[0];
                } else if (auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(zp_nodes[0].get_node_shared_ptr())) {
                    auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_convert->get_input_node_shared_ptr(0));
                    scalar_zp_val = zp_const->cast_vector<int32_t>()[0];
                }
                fused_zps = zp_nodes[0].get_node_shared_ptr();
            }
            if (single_zp_value) {
                for (size_t i = 1; i < zp_nodes.size(); ++i) {
                    bool current_is_scalar = (ov::shape_size(zp_nodes[i].get_shape()) == 1);
                    if (!current_is_scalar) {
                        return false;
                    }
                    // validate all zp values are same
                    int32_t cur_zp_val = 0;
                    if (auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_nodes[i].get_node_shared_ptr())) {
                        cur_zp_val = zp_const->cast_vector<int32_t>()[0];
                    } else if (auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(zp_nodes[i].get_node_shared_ptr())) {
                        auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_convert->get_input_node_shared_ptr(0));
                        cur_zp_val = zp_const->cast_vector<int32_t>()[0];
                    } else {
                        OPENVINO_THROW("Unsupported zp input node for FC horizontal fusion");
                    }
                    if (cur_zp_val != scalar_zp_val) {
                        return false;
                    }
                }
            } else {
                fused_zps = concat_and_fold(zp_nodes, get_param_n_axis(zp_nodes[0], transpose_b_zp), "_fused_zps");
                if (!fused_zps) {
                    return false;
                }
                folded_inputs.insert(folded_inputs.end(), zp_nodes.begin(), zp_nodes.end());
            }
        }

        // Biases are processed last, as only here the graph gets modified: all the checks that may decline the fusion are done by now.
        // If the FCs have Placeholder biases but every FC has a single absorbable [1, ..., 1, N] Add bias user, fold those biases in.
        ov::NodeVector bias_add_nodes;
        if (bias_nodes.empty()) {
            if (auto bias_match = find_absorbable_bias_adds(fc_nodes)) {
                bias_add_nodes = std::move(bias_match->add_nodes);
                bias_nodes = std::move(bias_match->bias_outputs);
                bias_rank = bias_match->bias_rank;
            }
        }

        std::shared_ptr<ov::Node> fused_bias;
        if (bias_nodes.size() == fc_nodes.size()) {
            fused_bias = concat_and_fold(bias_nodes, bias_rank - 1, "_fused_bias");
            if (!fused_bias) {
                return false;
            }
            folded_inputs.insert(folded_inputs.end(), bias_nodes.begin(), bias_nodes.end());
        } else {
            fused_bias = std::make_shared<op::Placeholder>();
        }

        // The fusion can no longer be declined, so the folded sources are not read again. Evicting them earlier would make
        // a declined group re-read them from disk when the callback runs again for its sibling FCs.
        if (evict_folded_weights) {
            for (const auto& source : folded_inputs) {
                evict_fold_inputs(source);
            }
        }

        if (!bias_add_nodes.empty()) {
            for (size_t i = 0; i < bias_add_nodes.size(); ++i) {
                GPU_DEBUG_TRACE_DETAIL << "Absorb Add op user " << bias_add_nodes[i]->get_friendly_name() << " as the FC "
                                       << fc_nodes[i]->get_friendly_name() << "'s bias input" << std::endl;
                fc_nodes_vec.push_back(bias_add_nodes[i]);
            }
        }

        // Create new fc with merged weights, bias, scale, zp. GNK FCs are rejected above, so the default NK / KN layout is correct.
        std::shared_ptr<ov::Node> new_fc;
        if (fused_zps) {
            new_fc = std::make_shared<op::FullyConnectedCompressed>(input,
                                                                    fused_weight,
                                                                    fused_bias,
                                                                    fused_scale,
                                                                    fused_zps,
                                                                    fc_nodes[0]->get_output_type(),
                                                                    transpose_b,
                                                                    fc_nodes[0]->get_transpose_b_scale(),
                                                                    fc_nodes[0]->get_transpose_b_zp());
        } else {
            new_fc = std::make_shared<op::FullyConnectedCompressed>(input,
                                                                    fused_weight,
                                                                    fused_bias,
                                                                    fused_scale,
                                                                    fc_nodes[0]->get_output_type(),
                                                                    transpose_b,
                                                                    fc_nodes[0]->get_transpose_b_scale(),
                                                                    fc_nodes[0]->get_transpose_b_zp());
        }

        auto new_fc_name = fc_nodes[0]->get_friendly_name() + "_fused_" + std::to_string(fc_nodes.size()) + "FCs";
        new_fc->set_friendly_name(new_fc_name);
        copy_runtime_info(fc_nodes_vec, new_fc);

        // Split output and connect to the orig users
        auto split_name = fc_nodes[0]->get_friendly_name() + "_split";
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {new_fc->get_output_partial_shape(0).size() - 1});
        auto split_size = fc_nodes.size();
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{split_size}, orig_n_sizes);
        auto output_split = std::make_shared<ov::op::v1::VariadicSplit>(new_fc, axis_const, split_const);
        copy_runtime_info(fc_nodes_vec, output_split);
        output_split->set_friendly_name(split_name);
        for (size_t i = 0; i < fc_nodes.size(); ++i) {
            const auto& org_fc = fc_nodes[i];
            if (!bias_add_nodes.empty()) {
                bias_add_nodes[i]->output(0).replace(output_split->output(i));
                bias_add_nodes[i]->clear_control_dependencies();
            } else {
                org_fc->output(0).replace(output_split->output(i));
            }
            org_fc->clear_control_dependencies();
        }

        // Merge scalar multiply layers into one when all scalar constants have the same value.
        //
        //          FusedFC                     FusedFC
        //             |                           |
        //       VariadicSplit      ==>         new_Mul  (to be fused with FusedFC)
        //      /      |      \                    |
        //    Mul     Mul     Mul            VariadicSplit
        //     |       |       |             |     |     |
        if (auto mul_match = find_hoistable_scalar_muls(output_split->outputs())) {
            auto new_mul = std::make_shared<ov::op::v1::Multiply>(new_fc, mul_match->scalar_const);
            new_mul->set_friendly_name(new_fc->get_friendly_name() + "_mul");
            output_split->input(0).replace_source_output(new_mul);
            for (size_t i = 0; i < mul_match->mul_nodes.size(); ++i) {
                const bool replaced = ov::replace_output_update_name(mul_match->mul_nodes[i]->output(0), output_split->output(i));
                OPENVINO_ASSERT(replaced, "FullyConnectedHorizontalFusion: failed to replace hoisted scalar Multiply");
            }
            ov::copy_runtime_info(mul_match->mul_nodes, new_mul);
        }

        GPU_DEBUG_TRACE_DETAIL << "Created a new fused FC " << new_fc_name << std::endl;
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(target_fc, "FullyConnectedHorizontalFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
