// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/utils/moe_compressed_utils.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include "openvino/core/except.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/swish.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::op::util {

namespace {

using MOE = ov::op::internal::MOE;

bool has_zero_point(const ov::Output<ov::Node>& zero_point) {
    // Absent zero point (symmetric quantization) is a null output or a constant of the dynamic type
    return zero_point.get_node() != nullptr && zero_point.get_element_type() != ov::element::dynamic;
}

// A scalar zero point is supported only for u3 weights (oneDNN grouped GEMM common zero point)
bool is_zero_point_supported(const ov::Output<ov::Node>& zero_point, const ov::Output<ov::Node>& weights) {
    return weights.get_element_type() == ov::element::u3 || ov::shape_size(zero_point.get_shape()) != 1;
}

// oneDNN grouped GEMM has no u3 zero points: they are converted to u8, as for FullyConnectedCompressed
ov::Output<ov::Node> prepare_zero_point(const ov::Output<ov::Node>& zero_point, const ov::Output<ov::Node>& weights) {
    if (weights.get_element_type() != ov::element::u3 || zero_point.get_element_type() != ov::element::u3) {
        return zero_point;
    }
    auto result = make_try_fold<ov::op::v0::Convert>(zero_point, ov::element::u8);
    ov::copy_runtime_info(zero_point.get_node_shared_ptr(), result);
    return result->output(0);
}

}  // namespace

size_t get_moe_weight_k(const ov::Shape& weights_shape) {
    OPENVINO_ASSERT(weights_shape.size() == 3 || weights_shape.size() == 4,
                    "MOE weight must be rank 3 or 4, got rank ",
                    weights_shape.size());
    return weights_shape.size() == 4 ? weights_shape[2] * weights_shape[3] : weights_shape[2];
}

size_t get_moe_scale_groups(const ov::Shape& scale_shape) {
    return scale_shape.size() >= 3 ? scale_shape[2] : 1;
}

std::optional<size_t> get_moe_group_size(const std::vector<std::pair<size_t, size_t>>& k_and_groups) {
    const bool per_channel = std::all_of(k_and_groups.begin(), k_and_groups.end(), [](const auto& projection) {
        return projection.second <= 1;
    });
    if (per_channel) {
        return std::numeric_limits<size_t>::max();
    }
    // A projection of one group is a group of K channels: it has the group size of the others if K is that large
    std::optional<size_t> group_size;
    for (const auto& [k, groups] : k_and_groups) {
        const size_t projection_groups = std::max<size_t>(groups, 1);
        if (k % projection_groups != 0 || (group_size && *group_size != k / projection_groups)) {
            return std::nullopt;
        }
        group_size = k / projection_groups;
    }
    return group_size;
}

std::optional<MoEGateActivation> get_moe_gate_activation(const std::shared_ptr<ov::Node>& activation) {
    if (const auto swish = ov::as_type_ptr<ov::op::v4::Swish>(activation)) {
        MoEGateActivation result;
        if (swish->get_input_size() > 1) {
            const auto beta = ov::as_type_ptr<ov::op::v0::Constant>(swish->get_input_node_shared_ptr(1));
            if (!beta || ov::shape_size(beta->get_shape()) != 1) {
                return std::nullopt;
            }
            result.beta = beta->cast_vector<float>()[0];
        }
        return result;
    }
    if (const auto gelu = ov::as_type_ptr<ov::op::v7::Gelu>(activation)) {
        const bool tanh = gelu->get_approximation_mode() == ov::op::GeluApproximationMode::TANH;
        return MoEGateActivation{tanh ? MOE::Activation_type::GEGLU_TANH : MOE::Activation_type::GEGLU_ERF, 1.0F};
    }
    return std::nullopt;
}

std::shared_ptr<ov::op::internal::MOECompressed> make_gemm3_moe_compressed(const ov::Output<ov::Node>& hidden_states,
                                                                           const ov::Output<ov::Node>& routing_weights,
                                                                           const ov::Output<ov::Node>& topk_indices,
                                                                           const MoECompressedProjection& gate,
                                                                           const MoECompressedProjection& up,
                                                                           const MoECompressedProjection& down,
                                                                           const MoEGateActivation& activation,
                                                                           bool has_batch_dim) {
    const std::vector<const MoECompressedProjection*> projections{&gate, &up, &down};
    const auto& ids_shape = topk_indices.get_partial_shape();
    if (ids_shape.rank().is_dynamic() || ids_shape.size() == 0 || ids_shape[ids_shape.size() - 1].is_dynamic()) {
        return nullptr;
    }
    for (const auto* projection : projections) {
        if (projection->weights.get_partial_shape().is_dynamic() ||
            projection->scale.get_partial_shape().is_dynamic()) {
            return nullptr;
        }
        const auto rank = projection->weights.get_shape().size();
        if (rank != 3 && rank != 4) {
            return nullptr;
        }
    }

    // gate and up: [E, I, hidden], down: [E, hidden, I]
    const auto gate_shape = gate.weights.get_shape();
    const auto down_shape = down.weights.get_shape();
    const size_t hidden_size = get_moe_weight_k(gate_shape);
    const size_t inter_size = gate_shape[1];
    const size_t num_experts = gate_shape[0];
    if (up.weights.get_shape() != gate_shape || down_shape[0] != num_experts || down_shape[1] != hidden_size ||
        get_moe_weight_k(down_shape) != inter_size) {
        return nullptr;
    }

    const auto group_size = get_moe_group_size({{hidden_size, get_moe_scale_groups(gate.scale.get_shape())},
                                                {hidden_size, get_moe_scale_groups(up.scale.get_shape())},
                                                {inter_size, get_moe_scale_groups(down.scale.get_shape())}});
    if (!group_size) {
        return nullptr;
    }

    // The zero points are set per projection (an absent one is a dynamic type placeholder). Gate and up share a kernel,
    // and the u3 kernels take one setting for all the projections.
    const std::array<bool, 3> has_zero_points{has_zero_point(gate.zero_point),
                                              has_zero_point(up.zero_point),
                                              has_zero_point(down.zero_point)};
    const bool is_u3 = gate.weights.get_element_type() == ov::element::u3;
    if (has_zero_points[0] != has_zero_points[1] || (is_u3 && has_zero_points[2] != has_zero_points[0])) {
        return nullptr;
    }
    const bool has_zp = std::any_of(has_zero_points.begin(), has_zero_points.end(), [](bool has) {
        return has;
    });
    ov::OutputVector zero_points;
    for (size_t i = 0; i < projections.size(); ++i) {
        const auto& projection = *projections[i];
        if (!has_zero_points[i]) {
            zero_points.push_back(
                std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0})->output(0));
            continue;
        }
        if (projection.zero_point.get_partial_shape().is_dynamic() ||
            !is_zero_point_supported(projection.zero_point, projection.weights)) {
            return nullptr;
        }
        zero_points.push_back(prepare_zero_point(projection.zero_point, projection.weights));
    }

    const ov::op::internal::MOECompressed::Config config{
        {MOE::Expert_type::GEMM3_SWIGLU, 0.0F, activation.beta, 0, activation.type},
        hidden_size,
        inter_size,
        num_experts,
        0,  // num_shared_expert
        static_cast<size_t>(ids_shape[ids_shape.size() - 1].get_length()),
        *group_size,
        has_batch_dim,
        has_zp,
        ov::element::f16,
    };
    return std::make_shared<ov::op::internal::MOECompressed>(ov::OutputVector{hidden_states,
                                                                              routing_weights,
                                                                              topk_indices,
                                                                              gate.weights,
                                                                              gate.scale,
                                                                              zero_points[0],
                                                                              up.weights,
                                                                              up.scale,
                                                                              zero_points[1],
                                                                              down.weights,
                                                                              down.scale,
                                                                              zero_points[2]},
                                                             config);
}

}  // namespace ov::op::util
