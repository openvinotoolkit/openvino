// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/runtime/device_info.hpp"
#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

class DynamicQuantizeFullyConnected: public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DynamicQuantizeFullyConnected");
    DynamicQuantizeFullyConnected(uint64_t group_size,
                                  bool asymmetric = false,
                                  bool precomputed_reduction = true,
                                  bool use_gs128_for_int8_per_token = false,
                                  bool use_gs128_for_linear_attention = false,
                                  bool use_fp4_activations = false);
    static bool ShouldUseGs128(bool is_wei_i8u8, bool use_gs128_for_int8_per_token, uint64_t group_size, bool use_gs128_for_linear_attention) {
        return group_size == UINT64_MAX && (use_gs128_for_linear_attention || (is_wei_i8u8 && use_gs128_for_int8_per_token));
    }
    // Weights per scale along K; 0 when the scale shape does not give a static group count.
    static size_t WeightScaleGroupSize(const op::FullyConnectedCompressed& fc, size_t k);
    static bool u2_fc_takes_int8_activations(const op::FullyConnectedCompressed& fc,
                                             cldnn::gpu_arch arch,
                                             uint64_t group_size,
                                             bool asymmetric,
                                             uint64_t threshold);
};

}   // namespace ov::intel_gpu
