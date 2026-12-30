// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_enums.hpp"
#include "gtest/gtest.h"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

namespace ov {
namespace test {

using ComparisonLayerCPUTestParamSet =
    std::tuple<std::vector<ov::test::InputShape>,  // Input shapes
               utils::ComparisonTypes,             // Comparison type
               ov::test::utils::InputLayerType,    // Second input type
               ov::element::Type,                  // Model precision
               ov::element::Type,                  // Infer precision
               bool,                               // Enforce Snippets
               std::optional<ov::test::utils::InputGenerateData>>;  // Value window for i32 inputs

class ComparisonLayerCPUTest : public testing::WithParamInterface<ComparisonLayerCPUTestParamSet>,
                               virtual public ov::test::SubgraphBaseTest,
                               public CPUTestUtils::CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ComparisonLayerCPUTestParamSet> &obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;

private:
    std::string getPrimitiveType(const utils::ComparisonTypes& comparison_type, ov::element::Type modelType) const;

    std::optional<ov::test::utils::InputGenerateData> i32Window;
};

namespace comparison {

const std::vector<std::vector<InputShape>>& inShapesWithParameter();
const std::vector<std::vector<InputShape>>& inShapesWithConstant();

const std::vector<utils::ComparisonTypes>& comparisonTypes();
const std::vector<bool>& enforceSnippets();

// Start of each three-value window around an f32 precision boundary or an i32 limit.
inline constexpr int32_t i32WindowAtPositiveF32Boundary = (1 << 24) - 1;
inline constexpr int32_t i32WindowAtNegativeF32Boundary = -(1 << 24) - 1;
inline constexpr int32_t i32WindowNearMax = std::numeric_limits<int32_t>::max() - 2;
inline constexpr int32_t i32WindowNearMin = std::numeric_limits<int32_t>::min();

inline utils::InputGenerateData i32_window(double start, int32_t seed = 1) {
    return {start, 3, 1, seed};
}

inline const std::vector<std::optional<utils::InputGenerateData>>& i32Windows() {
    static const std::vector<std::optional<utils::InputGenerateData>> windows{
        i32_window(i32WindowAtPositiveF32Boundary),
        i32_window(i32WindowAtNegativeF32Boundary),
        i32_window(i32WindowNearMax),
        i32_window(i32WindowNearMin),
    };
    return windows;
}

inline void generate_i32_inputs(const ov::Model& model,
                                const std::vector<ov::Shape>& shapes,
                                double windowStart,
                                std::map<std::shared_ptr<ov::Node>, ov::Tensor>& inputs) {
    inputs.clear();
    const auto& parameters = model.get_parameters();
    for (size_t i = 0; i < parameters.size(); ++i) {
        const auto& parameter = parameters[i];
        inputs.emplace(parameter,
                       utils::create_and_fill_tensor(parameter->get_element_type(),
                                                     shapes[i],
                                                     i32_window(windowStart, static_cast<int32_t>(i + 1))));
    }
}

const std::vector<ov::element::Type>& modelPrc();
const std::vector<ov::element::Type> inferPrc();

}  // namespace comparison

}  // namespace test
}  // namespace ov
