// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/constant.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/is_finite.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/select.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov::test {

enum class FPClassification { IsFinite, IsInf, IsNegInf, IsPosInf, IsNaN };

// The floating-point classification must not modify its input, because Select reads the same Exp output afterwards.
//
//          Param
//            |
//           Exp
//          /   |
//   IsInf/...  |
//          |   |
//          Select -- Constant
//            |
//          Result
class FPClassificationInputReuseTest : public testing::WithParamInterface<FPClassification>,
                                       virtual public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FPClassification>& info) {
        switch (info.param) {
        case FPClassification::IsFinite:
            return "IsFinite";
        case FPClassification::IsInf:
            return "IsInf";
        case FPClassification::IsNegInf:
            return "IsNegInf";
        case FPClassification::IsPosInf:
            return "IsPosInf";
        case FPClassification::IsNaN:
            return "IsNaN";
        }
        return "Unknown";
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;

        // The shape covers both the vector and the tail part of the kernel
        const auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{3, 21});
        const auto exp = std::make_shared<ov::op::v0::Exp>(param);
        const auto replacement = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {-1.F});

        std::shared_ptr<ov::Node> select;
        if (GetParam() == FPClassification::IsFinite) {
            select = std::make_shared<ov::op::v1::Select>(make_classification(exp), exp, replacement);
        } else {
            select = std::make_shared<ov::op::v1::Select>(make_classification(exp), replacement, exp);
        }
        function = std::make_shared<ov::Model>(ov::OutputVector{select}, ov::ParameterVector{param});
    }

private:
    static std::shared_ptr<ov::Node> make_classification(const ov::Output<ov::Node>& input) {
        switch (GetParam()) {
        case FPClassification::IsFinite:
            return std::make_shared<ov::op::v10::IsFinite>(input);
        case FPClassification::IsInf:
            return std::make_shared<ov::op::v10::IsInf>(input);
        case FPClassification::IsNegInf:
            return std::make_shared<ov::op::v10::IsInf>(input, ov::op::v10::IsInf::Attributes(true, false));
        case FPClassification::IsPosInf:
            return std::make_shared<ov::op::v10::IsInf>(input, ov::op::v10::IsInf::Attributes(false, true));
        case FPClassification::IsNaN:
            return std::make_shared<ov::op::v10::IsNaN>(input);
        }
        OPENVINO_THROW("Unexpected floating-point classification");
    }
};

TEST_P(FPClassificationInputReuseTest, CompareWithRefs) {
    run();
    CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
}

INSTANTIATE_TEST_SUITE_P(smoke_FPClassificationInputReuse,
                         FPClassificationInputReuseTest,
                         ::testing::Values(FPClassification::IsFinite,
                                           FPClassification::IsInf,
                                           FPClassification::IsNegInf,
                                           FPClassification::IsPosInf,
                                           FPClassification::IsNaN),
                         FPClassificationInputReuseTest::getTestCaseName);

}  // namespace ov::test
