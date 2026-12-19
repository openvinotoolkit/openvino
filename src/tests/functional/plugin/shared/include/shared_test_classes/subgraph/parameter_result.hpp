// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

using parameterResultParams = std::tuple<ov::test::InputShape,  // Input shape
                                         std::string>;          // Device name

class ParameterResultSubgraphTest : public testing::WithParamInterface<parameterResultParams>,
                                    virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<parameterResultParams>& obj);

protected:
    // Default sets inputs on a new request; the others reuse one request for all target shapes and set tensors.
    enum class Binding { Default, InputsThenOutputs, OutputsThenInputs, InputsOnly };

    void SetUp() override;
    void infer() override;
    // outputs: 0 = x (Parameter -> Result), 1 = sin(x) if with_sin
    std::shared_ptr<ov::Model> createModel(const ov::PartialShape& shape, bool with_sin = false);
    void run_with_binding(Binding binding, bool with_sin);

    Binding binding = Binding::Default;
};

}  // namespace test
}  // namespace ov
