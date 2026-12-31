// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Keeps an FP16 residual stream that is read only by RMS normalizations inside the FP16 range.
 *
 * In a pre-norm transformer the residual stream x(k + 1) = x(k) + MatMul(f(RMS(x(k)))) can exceed the FP16 range
 * while every branch output stays far below it (T5: 69012 at the last encoder layer). The inf then turns the next RMS,
 * and through attention the whole output, into NaN. RMS(x / s) with epsilon / s^2 equals RMS(x), so when every
 * consumer of the stream is an RMS (as data) or the next residual Add, the pass divides the stream by s: a Multiply
 * by 1 / s after each source of the stream (e.g. the embedding Gather) and after each branch MatMul, and the epsilon
 * of each RMS divided by s^2. The output is unchanged, as scaling by a power of two is exact unless a value leaves the
 * normal FP16 range, and the Multiplies fuse into their producers. They are not folded into FP16 weights, as dividing
 * a weight smaller than s times the smallest normal FP16 value would not be exact.
 *
 * A stream output with another consumer (e.g. a model output) is left as it is, and so are the parts of the stream
 * it is computed from; also a stream with a branch that is not a MatMul.
 */
class ScaleDownRMSResidualStream : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ScaleDownRMSResidualStream");
    explicit ScaleDownRMSResidualStream(float scale_factor = 8.F);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    float m_scale_factor;
};

}  // namespace ov::intel_gpu
