// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace intel_npu::megakernel {

// What stands between the logits a kernel wrote and the logits the model's output port has: f32 values, as many as the
// port is wide, soft-capped when the package says so. Only a function of one logit and a cut-off of the rows: nothing
// that looks at several tokens or at the distribution (sampling belongs to the caller).
class LogitsEpilogue {
public:
    // `softcap` > 0: cap * tanh(x / cap) (pipeline.logit_softcap), 0: none. `halfLogits`: some kernel writes f16.
    LogitsEpilogue(float softcap, bool halfLogits);

    // The first `count` logits at `src` (f16 or f32 values) as floats in `dst`. Throws, naming the index, when one of
    // them is not finite.
    void fromHalf(const std::uint16_t* src, float* dst, std::size_t count) const;
    void fromFloat(const float* src, float* dst, std::size_t count) const;

private:
    float m_softcap;
    // The soft-capped value of every f16 bit pattern: one lookup per logit instead of a tanh (a vocabulary is up to
    // 262144 logits per token). Empty without a soft-cap or f16 logits.
    std::vector<float> m_softcapOfHalf;
};

}  // namespace intel_npu::megakernel
