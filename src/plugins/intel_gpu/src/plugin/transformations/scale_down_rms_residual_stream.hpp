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
 * and through attention the whole output, into NaN. RMS(x / s) with epsilon / s^2 equals RMS(x), so the pass divides
 * the stream by s: a Multiply by 1 / s after each source of the stream (e.g. the embedding Gather) and after each
 * branch MatMul, and the epsilon of each RMS divided by s^2.
 *
 * One residual step, with x the source of the stream:
 *
 * Before:
 *   x ----+--> RMS(eps) --> ... --> MatMul
 *         |                           |
 *         +---------> Add <-----------+
 *                      |
 *                      +--> RMS(eps) --> ...
 * After:
 *   x --> Multiply(1/s) --+--> RMS(eps / s^2) --> ... --> MatMul --> Multiply(1/s)
 *                         |                                               |
 *                         +-------------------> Add <---------------------+
 *                                                |
 *                                                +--> RMS(eps / s^2) --> ...
 *
 * Conditions:
 * - the stream is FP16, and every consumer of each of its values is an RMS (as data) or the next residual Add;
 * - every branch that a residual Add brings in is a MatMul, and the model has at least one such branch;
 * - the pipeline registers the pass for FP16 inference without ACTIVATIONS_SCALE_FACTOR, and not for stateful or
 *   paged-attention LLMs.
 * A value with another consumer (e.g. a model output) is left as it is, and so are the parts of the stream it is
 * computed from.
 *
 * Scaling by a power of two is exact for values that stay normal in FP16. A stream value below s * 2^-14 (4.9e-4 for
 * s = 8) is rounded in the subnormal range, by at most s * 2^-25 (2.4e-7) in the original scale. That is small against
 * sqrt(epsilon), the least the RMS divides by (1e-3 for T5), but the output is not bit-exact there, and a graph that
 * amplifies differences between such values can change visibly. The stream range is known only at run time, so the pass
 * does not check it.
 *
 * The Multiplies fuse into their producers. They are not folded into FP16 weights, as dividing a weight smaller than s
 * times the smallest normal FP16 value would not be exact.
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
