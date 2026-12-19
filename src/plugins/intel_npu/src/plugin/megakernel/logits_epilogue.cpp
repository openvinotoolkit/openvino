// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/logits_epilogue.hpp"

#include <bit>
#include <cmath>
#include <cstring>

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

namespace {

// Converts f16 bits to f32 and returns whether every value is finite; a loop of plain integer and float operations, so
// the compiler vectorizes it.
bool halfToFloat(const std::uint16_t* src, float* dst, std::size_t n) {
    std::uint32_t nonFinite = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t h = src[i];
        const std::uint32_t exponent = h & 0x7C00u;
        nonFinite |= exponent == 0x7C00u ? 1u : 0u;
        const std::uint32_t normal = ((h & 0x7FFFu) << 13) + 0x38000000u;
        const std::uint32_t special = 0x7F800000u | ((h & 0x3FFu) << 13);  // infinity, NaN
        const std::uint32_t subnormal = std::bit_cast<std::uint32_t>(static_cast<float>(h & 0x3FFu) * 0x1p-24f);
        const std::uint32_t magnitude = exponent == 0 ? subnormal : (exponent == 0x7C00u ? special : normal);
        dst[i] = std::bit_cast<float>(magnitude | ((h & 0x8000u) << 16));
    }
    return nonFinite == 0;
}

bool allFinite(const float* values, std::size_t n) {
    std::uint32_t nonFinite = 0;
    for (std::size_t i = 0; i < n; ++i) {
        nonFinite |= (std::bit_cast<std::uint32_t>(values[i]) & 0x7F800000u) == 0x7F800000u ? 1u : 0u;
    }
    return nonFinite == 0;
}

}  // namespace

LogitsEpilogue::LogitsEpilogue(float softcap, bool halfLogits) : m_softcap(softcap) {
    if (softcap > 0 && halfLogits) {
        std::vector<std::uint16_t> all(65536);
        for (std::size_t i = 0; i < all.size(); ++i) {
            all[i] = static_cast<std::uint16_t>(i);
        }
        m_softcapOfHalf.resize(all.size());
        halfToFloat(all.data(), m_softcapOfHalf.data(), all.size());
        for (auto& v : m_softcapOfHalf) {
            v = softcap * std::tanh(v / softcap);
        }
    }
}

void LogitsEpilogue::fromHalf(const std::uint16_t* src, float* dst, std::size_t count) const {
    bool finite = false;
    if (m_softcapOfHalf.empty()) {
        finite = halfToFloat(src, dst, count);
    } else {
        std::uint32_t nonFinite = 0;
        for (std::size_t i = 0; i < count; ++i) {
            nonFinite |= (src[i] & 0x7C00u) == 0x7C00u ? 1u : 0u;
            dst[i] = m_softcapOfHalf[src[i]];
        }
        finite = nonFinite == 0;
    }
    if (!finite) {
        std::size_t at = 0;
        while ((src[at] & 0x7C00u) != 0x7C00u) {
            ++at;
        }
        OPENVINO_THROW("Megakernel: nonfinite logit at index ", at);
    }
}

void LogitsEpilogue::fromFloat(const float* src, float* dst, std::size_t count) const {
    std::memcpy(dst, src, count * sizeof(float));
    if (!allFinite(dst, count)) {
        std::size_t at = 0;
        while (std::isfinite(dst[at])) {
            ++at;
        }
        OPENVINO_THROW("Megakernel: nonfinite logit at index ", at);
    }
    if (m_softcap > 0) {
        for (std::size_t i = 0; i < count; ++i) {
            dst[i] = m_softcap * std::tanh(dst[i] / m_softcap);
        }
    }
}

}  // namespace intel_npu::megakernel
