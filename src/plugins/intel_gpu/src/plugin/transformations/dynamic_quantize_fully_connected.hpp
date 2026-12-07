// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

class DynamicQuantizeFullyConnected: public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DynamicQuantizeFullyConnected");
    DynamicQuantizeFullyConnected(uint64_t group_size,
                                  bool asymmetric = false,
                                  bool precomputed_reduction = true,
                                  bool use_gs128_for_int8_per_token = false,
                                  bool use_gs128_for_linear_attention = false);
    static bool ShouldUseGs128(bool is_wei_i8u8, bool use_gs128_for_int8_per_token, uint64_t group_size, bool use_gs128_for_linear_attention) {
        return group_size == UINT64_MAX && (use_gs128_for_linear_attention || (is_wei_i8u8 && use_gs128_for_int8_per_token));
    }
    // Why an FC's shape cannot take 8-bit activations; `None` means it can. Returned instead of a bool so
    // both callers can log the specific reason.
    enum class ActivationShapeIssue { None, InputRank, KAlignment, SingleOutputFeature };
    // The shape-only part of the quantization decision, shared by the pipeline gate and by
    // PadFullyConnectedK so the two cannot drift: a rank above 3 has no kernel, K must be a multiple of
    // simd*2 (32) for the matmul, and an N == 1 FC is too small a matmul to amortize the quantize pass.
    static ActivationShapeIssue CheckActivationShape(const ov::PartialShape& activation_shape,
                                                     size_t innermost_size,
                                                     const ov::Dimension& output_features) {
        if (activation_shape.rank().is_static() && activation_shape.size() > 3) {
            return ActivationShapeIssue::InputRank;
        }
        if (innermost_size < 32 || innermost_size % 32 != 0) {
            return ActivationShapeIssue::KAlignment;
        }
        if (output_features.is_static() && output_features.get_length() == 1) {
            return ActivationShapeIssue::SingleOutputFeature;
        }
        return ActivationShapeIssue::None;
    }
    // Largest of 128/64/32 dividing K, so a K that is not 128-aligned can still use 8-bit activations;
    // used only for a static activation shape with N >= 3*M, where quantizing the activation pays off.
    static uint64_t DefaultGroupSize(size_t innermost_size, size_t output_features, const ov::PartialShape& activation_shape) {
        if (activation_shape.is_dynamic() || innermost_size == 0) {
            return 128;
        }
        const size_t activation_size = ov::shape_size(activation_shape.get_shape()) / innermost_size;
        if (output_features < 3 * activation_size) {
            return 128;
        }
        if (innermost_size < 128 || innermost_size % 128 == 0) {
            return 128;
        }
        if (innermost_size % 64 == 0) {
            return 64;
        }
        if (innermost_size % 32 == 0) {
            return 32;
        }
        return 128;
    }
};

}   // namespace ov::intel_gpu
