// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/conv_mul_fusion.hpp"

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/transpose.hpp"

using namespace ov;

namespace {
class ConvMulAcrossTranspose : public TransformationTestsF {
protected:
    static std::shared_ptr<Model> make_model(const Shape& scale_shape,
                                             bool fused,
                                             bool expose_transpose = false,
                                             const std::vector<int64_t>& permutation = {0, 2, 3, 1}) {
        using op::v0::Constant;
        using op::v1::Convolution;
        using op::v1::Multiply;
        using op::v1::Transpose;

        auto data = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 1, 2, 4});
        Output<Node> weights = Constant::create(element::f32, Shape{2, 1, 1, 1}, {2.f, 3.f});
        auto scale = Constant::create(element::f32, scale_shape, {3.f, 5.f});
        if (fused)
            weights =
                std::make_shared<Multiply>(weights, Constant::create(element::f32, Shape{2, 1, 1, 1}, {3.f, 5.f}));
        auto conv = std::make_shared<Convolution>(data,
                                                  weights,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{0, 0},
                                                  Strides{1, 1});
        auto order = Constant::create(element::i64, Shape{permutation.size()}, permutation);
        auto transpose = std::make_shared<Transpose>(conv, order);
        Output<Node> out = transpose;
        if (!fused)
            out = std::make_shared<Multiply>(transpose, scale);
        out.get_node()->set_friendly_name("scaled");
        OutputVector outputs{out};
        if (expose_transpose)
            outputs.push_back(transpose);
        return std::make_shared<Model>(outputs, ParameterVector{data});
    }

    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::ConvolutionMultiplyFusion>();
    }
};

TEST_F(ConvMulAcrossTranspose, FusesChannelScaleAfterLayoutChange) {
    model = make_model({2}, false);
    model_ref = make_model({2}, true);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(ConvMulAcrossTranspose, FusesChannelScaleAfterDefaultReverse) {
    model = make_model({2, 1}, false, false, {});
    model_ref = make_model({2, 1}, true, false, {});
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(ConvMulAcrossTranspose, KeepsSpatialScale) {
    model = make_model({2, 1, 1}, false);
}

TEST_F(ConvMulAcrossTranspose, KeepsSharedTranspose) {
    model = make_model({2}, false, true);
}
}  // namespace
