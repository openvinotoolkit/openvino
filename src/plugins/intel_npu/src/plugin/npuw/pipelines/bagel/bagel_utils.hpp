// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <string>

#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"

namespace ov {
namespace npuw {
namespace bagel {

// A tensor can carry several names, so the BAGEL shape and crop rules match against all of them
bool port_has_name(const ov::Output<const ov::Node>& port, const std::string& name);
bool port_has_prefix(const ov::Output<const ov::Node>& port, const std::string& prefix);

// fp16 lowest: the lower bound of supported finite shifted biases in variant masks
constexpr float kMaskedOut = -65504.0f;

// A folded variant adds one mask row to every score row, as a column of K scaled by sqrt(E + 1). The bias is
// clamped to +-kFoldedMaskBiasLimit there, which keeps that column within fp16 range for E up to ~4000
constexpr float kFoldedMaskBiasLimit = 512.0f;

// The softmax does not change when a constant is added to a whole row of the mask, so variants get rows shifted
// to a maximum of 0. The shift is the largest finite value of the row, or 0 if it has none
float mask_row_shift(const float* row, std::size_t cols);

// True when `value` (after subtracting `shift`) fits in the fp16 mask range without clamping, or is -inf
bool variant_bias_in_range(float value, float shift);

// A mask value as a variant sees it: -inf is preserved verbatim, finite values are shifted without clamping;
// throws if the shifted value is outside the fp16 range (or is NaN / +inf)
float to_variant_bias(float value, float shift);

// True when every row of `mask` can be represented in the fp16 variant mask without clamping any finite bias
bool mask_in_range(const float* mask, std::size_t rows, std::size_t cols);

// True when all rows of `mask` are equal and every entry stays within +-kFoldedMaskBiasLimit without clamping
bool mask_can_be_folded(const float* mask, std::size_t rows, std::size_t cols);

}  // namespace bagel
}  // namespace npuw
}  // namespace ov
