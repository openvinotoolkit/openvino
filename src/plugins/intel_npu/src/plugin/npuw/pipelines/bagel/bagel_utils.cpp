// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bagel_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "npuw/util.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace npuw {
namespace bagel {

bool port_has_name(const ov::Output<const ov::Node>& port, const std::string& name) {
    return port.get_names().count(name) > 0;
}

bool port_has_prefix(const ov::Output<const ov::Node>& port, const std::string& prefix) {
    const auto& names = port.get_names();
    return std::any_of(names.begin(), names.end(), [&](const std::string& n) {
        return ov::npuw::util::starts_with(n, prefix);
    });
}

float mask_row_shift(const float* row, std::size_t cols) {
    float shift = -std::numeric_limits<float>::infinity();
    for (std::size_t c = 0; c < cols; ++c) {
        if (std::isfinite(row[c]) && row[c] > shift) {
            shift = row[c];
        }
    }
    return std::isfinite(shift) ? shift : 0.0f;
}

bool variant_bias_in_range(float value, float shift) {
    if (value == -std::numeric_limits<float>::infinity()) {
        return true;
    }
    if (!std::isfinite(value) || !std::isfinite(shift)) {
        return false;
    }
    const double shifted = static_cast<double>(value) - static_cast<double>(shift);
    return shifted >= static_cast<double>(kMaskedOut) && shifted <= -static_cast<double>(kMaskedOut);
}

float to_variant_bias(float value, float shift) {
    if (value == -std::numeric_limits<float>::infinity()) {
        return -std::numeric_limits<float>::infinity();
    }
    OPENVINO_ASSERT(variant_bias_in_range(value, shift),
                    "NPUW_BAGEL: attention_mask bias ",
                    value,
                    " (shifted by ",
                    shift,
                    ") exceeds the supported fp16 range [",
                    kMaskedOut,
                    ", ",
                    -kMaskedOut,
                    "]");
    return static_cast<float>(static_cast<double>(value) - static_cast<double>(shift));
}

bool mask_in_range(const float* mask, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        const auto* row = mask + r * cols;
        const auto shift = mask_row_shift(row, cols);
        for (std::size_t c = 0; c < cols; ++c) {
            if (!variant_bias_in_range(row[c], shift)) {
                return false;
            }
        }
    }
    return true;
}

bool mask_can_be_folded(const float* mask, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) {
        return false;
    }
    for (std::size_t r = 1; r < rows; ++r) {
        if (std::memcmp(mask, mask + r * cols, cols * sizeof(float)) != 0) {
            return false;
        }
    }
    for (std::size_t c = 0; c < cols; ++c) {
        if (!(std::fabs(mask[c]) <= kFoldedMaskBiasLimit)) {  // also rejects NaN and infinities
            return false;
        }
    }
    return true;
}

}  // namespace bagel
}  // namespace npuw
}  // namespace ov
