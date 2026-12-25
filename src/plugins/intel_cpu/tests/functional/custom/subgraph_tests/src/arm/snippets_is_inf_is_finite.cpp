// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <array>
#include <cmath>
#include <limits>
#include <optional>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/is_finite.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/select.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

// s = x + y; result = Select(IsFinite(s) or IsInf(s), s, 0)
// The predicate input `s` has a second consumer inside the same snippet, so the predicate must not modify it.

// std::nullopt stands for IsFinite, otherwise the value holds the IsInf attributes
using IsInfAttributes = std::optional<ov::op::v10::IsInf::Attributes>;

class SnippetsIsInfIsFiniteSharedInput : public testing::WithParamInterface<IsInfAttributes>,
                                         virtual public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<IsInfAttributes>& obj) {
        const auto& attributes = obj.param;
        if (!attributes) {
            return "IsFinite";
        }
        return "IsInf_negative=" + std::to_string(attributes->detect_negative) +
               "_positive=" + std::to_string(attributes->detect_positive);
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& attributes = GetParam();

        const ov::Shape shape{1, 3, 5, 23};
        const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        const auto y = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        const auto sum = std::make_shared<ov::op::v1::Add>(x, y);

        std::shared_ptr<ov::Node> predicate;
        if (attributes) {
            predicate = std::make_shared<ov::op::v10::IsInf>(sum, *attributes);
        } else {
            predicate = std::make_shared<ov::op::v10::IsFinite>(sum);
        }
        const auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.f});
        const auto select = std::make_shared<ov::op::v1::Select>(predicate, sum, zero);

        function = std::make_shared<ov::Model>(select, ov::ParameterVector{x, y});
        init_input_shapes(static_shapes_to_test_representation({shape, shape}));
        configuration.insert(ov::hint::inference_precision(ov::element::f32));
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        // The number of values is coprime with the vector length, so every value visits every lane
        constexpr float inf = std::numeric_limits<float>::infinity();
        constexpr std::array<float, 7>
            values{1.f, -2.5f, 0.f, inf, -inf, std::numeric_limits<float>::quiet_NaN(), 100.f};

        inputs.clear();
        const auto& params = function->get_parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            ov::Tensor tensor(ov::element::f32, targetInputStaticShapes[i]);
            auto* data = tensor.data<float>();
            for (size_t j = 0; j < tensor.get_size(); ++j) {
                data[j] = i == 0 ? values[j % values.size()] : 0.f;
            }
            inputs.insert({params[i], tensor});
        }
    }

    // The default comparator skips pairs of non-finite values, so it does not see a lost sign of infinity
    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        ASSERT_EQ(expected.size(), actual.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(expected[i].get_size(), actual[i].get_size());
            const auto* expected_data = expected[i].data<const float>();
            const auto* actual_data = actual[i].data<const float>();
            for (size_t j = 0; j < expected[i].get_size(); ++j) {
                if (std::isnan(expected_data[j])) {
                    ASSERT_TRUE(std::isnan(actual_data[j])) << "index " << j << ", actual " << actual_data[j];
                } else {
                    ASSERT_EQ(expected_data[j], actual_data[j]) << "index " << j;
                }
            }
        }
    }
};

TEST_P(SnippetsIsInfIsFiniteSharedInput, smoke_CompareWithRefs) {
    run();
    CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
}

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_Snippets,
                         SnippetsIsInfIsFiniteSharedInput,
                         ::testing::Values(IsInfAttributes{},
                                           IsInfAttributes{{false, false}},
                                           IsInfAttributes{{false, true}},
                                           IsInfAttributes{{true, false}},
                                           IsInfAttributes{{true, true}}),
                         SnippetsIsInfIsFiniteSharedInput::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
