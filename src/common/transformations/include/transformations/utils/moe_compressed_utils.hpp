// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "openvino/core/node.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/op/moe.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations_visibility.hpp"

namespace ov::op::util {

/// Compressed weights of one expert projection: weights [E, out, K] or [E, out, K / group_size, group_size],
/// scale [E, out, groups, ...] and the zero point of the same layout (a null output for symmetric quantization).
struct TRANSFORMATIONS_API MoECompressedProjection {
    ov::Output<ov::Node> weights;
    ov::Output<ov::Node> scale;
    ov::Output<ov::Node> zero_point;
};

/// Gate activation of a 3-GEMM MoE: SwiGLU (Swish with `beta`) or GeGLU (Gelu with the tanh or erf approximation).
struct TRANSFORMATIONS_API MoEGateActivation {
    ov::op::internal::MOE::Activation_type type = ov::op::internal::MOE::Activation_type::SWIGLU;
    float beta = 1.0F;
};

/// Logical K (input channels) of an expert weight of rank 3 [E, out, K] or rank 4 [E, out, K / group_size, group_size].
TRANSFORMATIONS_API size_t get_moe_weight_k(const ov::Shape& weights_shape);

/// Number of quantization groups along K of an expert scale (1 for a per-channel scale of rank < 3).
TRANSFORMATIONS_API size_t get_moe_scale_groups(const ov::Shape& scale_shape);

/// MOECompressed::Config::group_size of projections with K input channels and `groups` quantization groups each:
/// std::numeric_limits<size_t>::max() for per-channel scales, the group size if all the projections have the same one,
/// std::nullopt otherwise (MOECompressed has a single group size).
TRANSFORMATIONS_API std::optional<size_t> get_moe_group_size(
    const std::vector<std::pair<size_t, size_t>>& k_and_groups);

/// Whether MOECompressed takes the zero point: a scalar one only for u3 weights (oneDNN grouped GEMM common zero
/// point).
TRANSFORMATIONS_API bool is_moe_zero_point_supported(const ov::Output<ov::Node>& zero_point,
                                                     const ov::Output<ov::Node>& weights);

/// The zero point as MOECompressed takes it: u3 zero points are converted to u8, as oneDNN grouped GEMM has no u3 ones.
TRANSFORMATIONS_API ov::Output<ov::Node> prepare_moe_zero_point(const ov::Output<ov::Node>& zero_point,
                                                                const ov::Output<ov::Node>& weights);

/// Gate activation of the matched Swish / Gelu node, std::nullopt if MOECompressed cannot compute it (e.g. a Swish beta
/// that is not a constant).
TRANSFORMATIONS_API std::optional<MoEGateActivation> get_moe_gate_activation(
    const std::shared_ptr<ov::Node>& activation);

/// Builds the 3-GEMM MOECompressed (GEMM3_SWIGLU) of the gate, up and down projections of all the experts. The config
/// is derived from the shapes of the weights and of `topk_indices` [tokens, top_k]. Returns nullptr if MOECompressed
/// cannot take the projections: dynamic shapes, inconsistent weight shapes, a zero point on some of the projections
/// only or an unsupported one, projections quantized in groups of different size.
TRANSFORMATIONS_API std::shared_ptr<ov::op::internal::MOECompressed> make_gemm3_moe_compressed(
    const ov::Output<ov::Node>& hidden_states,
    const ov::Output<ov::Node>& routing_weights,
    const ov::Output<ov::Node>& topk_indices,
    const MoECompressedProjection& gate,
    const MoECompressedProjection& up,
    const MoECompressedProjection& down,
    const MoEGateActivation& activation,
    bool has_batch_dim);

}  // namespace ov::op::util
