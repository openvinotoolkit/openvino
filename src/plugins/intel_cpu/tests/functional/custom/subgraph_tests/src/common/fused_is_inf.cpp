// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <array>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/select.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov::test {

using FusedIsInfParams = std::tuple<InputShape,
                                    bool,   // detect_negative
                                    bool>;  // detect_positive

// IsInf must keep its attributes when it is fused into a preceding Eltwise node.
// The rank is 7, because Snippets take the pattern for lower ranks on x64 with AVX2 and newer.
//
//      Param
//        |
//     Multiply
//        |
//      IsInf
//        |
//      Select
//        |
//      Result
class FusedIsInfCPUTest : public testing::WithParamInterface<FusedIsInfParams>, virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FusedIsInfParams>& info) {
        const auto& [shape, detect_negative, detect_positive] = info.param;
        std::ostringstream result;
        result << "IS=" << shape << "_detectNegative=" << detect_negative << "_detectPositive=" << detect_positive;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [shape, detect_negative, detect_positive] = GetParam();
        init_input_shapes({shape});

        const auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes.front());
        const auto multiply =
            std::make_shared<ov::op::v1::Multiply>(param,
                                                   ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {-1.F}));
        const auto is_inf =
            std::make_shared<ov::op::v10::IsInf>(multiply,
                                                 ov::op::v10::IsInf::Attributes(detect_negative, detect_positive));
        const auto select =
            std::make_shared<ov::op::v1::Select>(is_inf,
                                                 ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {7.F}),
                                                 ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {3.F}));
        function = std::make_shared<ov::Model>(ov::OutputVector{select}, ov::ParameterVector{param});
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        constexpr auto inf = std::numeric_limits<float>::infinity();
        constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
        constexpr std::array<float, 5> values = {inf, 1.F, -inf, 0.F, nan};

        inputs.clear();
        ov::Tensor tensor(ov::element::f32, targetInputStaticShapes.front());
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            tensor.data<float>()[i] = values[i % values.size()];
        }
        inputs.insert({function->get_parameters().front(), tensor});
    }
};

TEST_P(FusedIsInfCPUTest, CompareWithRefs) {
    run();
#if defined(OPENVINO_ARCH_X86_64)
    // Multiply, IsInf and Select are expected to be executed as one node
    CheckNumberOfNodesWithType(compiledModel, "Eltwise", 1);
#endif
}

// The last dimensions cover both the vector and the tail part of the kernel
const std::vector<InputShape> shapes = {
    {{}, {{1, 1, 1, 1, 1, 3, 21}}},
    {{-1, -1, -1, -1, -1, -1, -1}, {{1, 1, 1, 1, 1, 3, 21}, {1, 1, 1, 1, 2, 3, 37}, {1, 1, 1, 1, 1, 3, 21}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_FusedIsInf,
                         FusedIsInfCPUTest,
                         ::testing::Combine(::testing::ValuesIn(shapes), ::testing::Bool(), ::testing::Bool()),
                         FusedIsInfCPUTest::getTestCaseName);

}  // namespace ov::test
