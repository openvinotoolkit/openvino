// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <tuple>

#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

// Weighted sums of one stacked tensor: ReduceSum(Concat(Unsqueeze(x_i, 0)) * W_k, 0) for several W_k.
// With exp_parts, the parts come from Exp of inputs whose Exp exceeds the f16 range: with f16 inference precision they
// must stay in f32.
using StackedWeightedSumParams = std::tuple<InputShape,         // shape of each part
                                            bool,               // exp_parts
                                            ov::element::Type,  // inference precision
                                            std::string>;       // device

class StackedWeightedSum : public testing::WithParamInterface<StackedWeightedSumParams>,
                           public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<StackedWeightedSumParams>& obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override;
    void validate() override;

private:
    bool m_exp_parts = false;
};

}  // namespace test
}  // namespace ov