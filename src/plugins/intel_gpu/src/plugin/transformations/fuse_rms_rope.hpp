// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/manager.hpp"

namespace ov::intel_gpu {

inline constexpr char fuse_rms_rope_epsilon_key[] = "intel_gpu_fuse_rms_rope_epsilon";

/**
 * @brief Fuses a per-head last-axis RMSNorm into a RotateHalf RoPE node.
 *
 * Folds full-head RMSNorm (including over unrotated tail channels when
 * 0 < rotary_ndims < head_size) into the GPU RotateHalf RoPE kernel, eliminating
 * a kernel launch and intermediate full-head memory round-trip.
 *
 * Before:                                     After:
 *
 *     Data        Gamma                           Data          Gamma
 *       |           |                               |             |
 *   +---+-----------+---+                           |             |
 *   |        RMS        |                           |             |
 *   +---------+---------+                           |             |
 *             |                                     |             |
 *    [Reshape/Transpose]*   Cos  Sin       [Reshape/Transpose]*   |  Cos  Sin
 *             |              |    |                 |             |   |    |
 *             +--------+-----+----+                 +--------+----+---+----+
 *                      |                                     |
 *                  +---+----+                            +---+----+
 *                  |  RoPE  |                            |  RoPE  | (4 inputs,
 *                  +--------+                            +--------+  rt_info eps)
 *
 * Fusion applies only when:
 *  - RoPE is a 3-input f16 RotateHalf op (with optional input_trans0213) and
 *    f16 cos/sin, 4D input with static head_size, and 0 < rotary_ndims <= head_size
 *    with rotary_ndims % 32 == 0;
 *  - any intervening Reshape/Transpose views have a single consumer and preserve
 *    the last-dimension layout of size head_size;
 *  - RMS has a single consumer, elementwise_affine == true, f16 input/output/gamma,
 *    normalizes along the last axis, and uses a static gamma of rank <= 4 whose
 *    last dimension and total element count equal head_size.
 */
class FuseRMSRoPE : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("FuseRMSRoPE");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::intel_gpu
