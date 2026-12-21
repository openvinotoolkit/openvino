// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/contracts/contract.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel::step_protocol {

namespace {

constexpr std::uint32_t kNotWritten = 0xFFFFFFFFu;

}  // namespace

void armStatus(const Manifest& m, std::uint32_t* status) {
    const std::uint32_t stride = m.statusSlotBytes / 4;
    for (std::uint32_t w = 0; w < m.workers; ++w) {
        status[w * stride] = kNotWritten;
        status[w * stride + 2] = kNotWritten;
    }
}

void verifyStatus(const Manifest& m, const std::uint32_t* status, const std::string& kernel) {
    const std::uint32_t stride = m.statusSlotBytes / 4;
    for (std::uint32_t w = 0; w < m.workers; ++w) {
        const std::uint32_t* s = status + w * stride;
        if (m.statusCmx != 0 && s[0] == m.statusCmx) {
            OPENVINO_THROW("Megakernel: ",
                           kernel,
                           ": SHAVE ",
                           w,
                           " is out of CMX: needs ",
                           s[1],
                           " B per tile, ",
                           s[2],
                           " B free at entry");
        }
        OPENVINO_ASSERT(s[0] == m.statusOk, "Megakernel: ", kernel, ": SHAVE ", w, " status ", s[0], " detail ", s[1]);
    }
}

void readLogits(const Manifest& m, const float* written, float* logits, std::size_t count, const std::string& kernel) {
    count = std::min<std::size_t>(count, m.logitsRows);
    std::memcpy(logits, written, count * sizeof(float));
    std::uint32_t nonFinite = 0;
    for (std::size_t i = 0; i < count; ++i) {
        nonFinite |= (std::bit_cast<std::uint32_t>(logits[i]) & 0x7F800000u) == 0x7F800000u ? 1u : 0u;
    }
    if (nonFinite != 0) {
        std::size_t at = 0;
        while (std::isfinite(logits[at])) {
            ++at;
        }
        OPENVINO_THROW("Megakernel: ", kernel, ": nonfinite logit at index ", at);
    }
}

bool stateHolds(const std::vector<KvRing>& rings, bool unrewindable, std::size_t pos, std::size_t ringHigh) {
    if (unrewindable) {
        return false;
    }
    if (pos == 0) {
        return true;  // nothing before position 0 is read
    }
    return std::all_of(rings.begin(), rings.end(), [&](const KvRing& ring) {
        const std::uint64_t low = pos > ring.window ? pos - ring.window : 0;
        return low + ring.length >= ringHigh;
    });
}

}  // namespace intel_npu::megakernel::step_protocol
