// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <tuple>
#include <vector>

#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

// MASKED: sum(hidden * mask, 1) / mask.sum(1) with an i64 mask; MASKED_F32: the same with an f32 0/1 mask, whose count
// is an f32 ReduceSum; MASKED_F32_CLAMPED: MASKED_F32 with the count guarded against 0, Maximum(mask.sum(1), 1) as
// torch clamp(min=1); STATIC: sum(hidden, 1) * (1 / length), MOC's form of sum / length
enum class MeanPoolingForm { MASKED, MASKED_F32, MASKED_F32_CLAMPED, STATIC };

using MeanPoolingF16Params = std::tuple<size_t,           // sequence length
                                        MeanPoolingForm,  // mean form
                                        std::string>      // device
    ;

// Masked mean pooling without eps, sum(hidden * mask, 1) / mask.sum(1), as in HF ModernBERT and wav2vec2 heads, or
// mean over a static length, inferred with f16 inference precision. The sum over a long sequence exceeds the f16 range
// although the mean does not, and a count above 2048 may not be exact in f16: both must be computed and divided in f32.
class MeanPoolingF16Test : public testing::WithParamInterface<MeanPoolingF16Params>, public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MeanPoolingF16Params>& obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;
};

}  // namespace test
}  // namespace ov
