// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/arm/pass/fallback_unsupported_lp_conv_to_float.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "ov_ops/type_relaxed.hpp"

namespace ov::test {
namespace {

class FallbackUnsupportedLPConvToFloatTest : public TransformationTestsF,
                                             public testing::WithParamInterface<element::Type> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<element::Type>& info) {
        return info.param.get_type_name();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        model = getModel(GetParam());
        model_ref = getModelRef(GetParam());
        manager.register_pass<intel_cpu::FallbackUnsupportedLPConvToFloat>();
        // Compare the scaled weight values before any CPU backend lowering.
        manager.register_pass<pass::ConstantFolding>();
    }

private:
    static std::shared_ptr<Node> makeConvolution(const Output<Node>& input,
                                                 const Output<Node>& weights,
                                                 element::Type resultType) {
        return std::make_shared<op::TypeRelaxed<op::v1::Convolution>>(
            element::TypeVector{element::f32, element::f32},
            element::TypeVector{resultType},
            op::TemporaryReplaceOutputType(input, element::f32).get(),
            op::TemporaryReplaceOutputType(weights, element::f32).get(),
            Strides{1, 1},
            CoordinateDiff{0, 0},
            CoordinateDiff{0, 0},
            Strides{1, 1});
    }

    static std::shared_ptr<Model> makeModelWithTail(const std::shared_ptr<op::v0::Parameter>& input,
                                                    const Output<Node>& data) {
        const auto precision = data.get_element_type();
        const auto bias = op::v0::Constant::create(precision, Shape{1, 2, 1, 1}, {0.125f, -0.25f});
        const auto add = std::make_shared<op::v1::Add>(data, bias);
        const auto fq = utils::make_fake_quantize(add, precision, 256, {}, {-2.0f}, {2.0f}, {-2.0f}, {2.0f});
        return std::make_shared<Model>(OutputVector{fq}, ParameterVector{input});
    }

    static std::shared_ptr<Model> getModel(element::Type precision) {
        const auto input = std::make_shared<op::v0::Parameter>(element::u8, Shape{1, 1, 2, 4});
        const auto weights = op::v0::Constant::create(element::i8, Shape{2, 1, 1, 2}, {-2, 4, 6, -8});
        const auto conv = makeConvolution(input, weights, element::f32);
        const auto scales = op::v0::Constant::create(element::f32, Shape{1, 2, 1, 1}, {0.25f, 0.125f});
        const auto multiply =
            std::make_shared<op::TypeRelaxed<op::v1::Multiply>>(element::TypeVector{element::f32, element::f32},
                                                                element::TypeVector{precision},
                                                                conv,
                                                                scales);
        return makeModelWithTail(input, multiply);
    }

    static std::shared_ptr<Model> getModelRef(element::Type precision) {
        const auto input = std::make_shared<op::v0::Parameter>(element::u8, Shape{1, 1, 2, 4});
        const auto activation = std::make_shared<op::v0::Convert>(input, precision);
        const auto weights = op::v0::Constant::create(precision, Shape{2, 1, 1, 2}, {-0.5f, 1.0f, 0.75f, -1.0f});
        return makeModelWithTail(input, makeConvolution(activation, weights, precision));
    }
};

TEST_P(FallbackUnsupportedLPConvToFloatTest, MatchesAddPrecision) {}

INSTANTIATE_TEST_SUITE_P(smoke_FallbackUnsupportedLPConvToFloat,
                         FallbackUnsupportedLPConvToFloatTest,
                         testing::Values(element::f16, element::f32),
                         FallbackUnsupportedLPConvToFloatTest::getTestCaseName);

}  // namespace
}  // namespace ov::test
