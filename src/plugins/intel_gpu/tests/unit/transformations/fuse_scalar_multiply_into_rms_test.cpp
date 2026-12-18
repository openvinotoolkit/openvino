// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_scalar_multiply_into_rms.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/type_relaxed.hpp"

using namespace ov;
using namespace testing;
using namespace ov::intel_gpu;

namespace {

// The data, gamma and RMS take the element type of the scale.
std::shared_ptr<ov::Model> make_mul_rms(const std::shared_ptr<ov::Node>& scale, double eps, bool second_consumer = false) {
    const auto type = scale->get_output_element_type(0);
    auto data = std::make_shared<ov::op::v0::Parameter>(type, PartialShape{-1, -1, 64});
    auto mul = std::make_shared<ov::op::v1::Multiply>(data, scale);
    auto gamma = ov::op::v0::Constant::create(type, Shape{64}, {1.5F});
    auto rms = std::make_shared<ov::op::internal::RMS>(mul, gamma, eps, type);
    ResultVector results{std::make_shared<ov::op::v0::Result>(rms)};
    if (second_consumer) {
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Add>(mul, data)));
    }
    return std::make_shared<ov::Model>(results, ParameterVector{data});
}

std::shared_ptr<ov::Model> make_rms(double eps) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, -1, 64});
    auto gamma = ov::op::v0::Constant::create(element::f16, Shape{64}, {1.5F});
    auto rms = std::make_shared<ov::op::internal::RMS>(data, gamma, eps, element::f16);
    return std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(rms)}, ParameterVector{data});
}

// f16 data converted to f32 in front of an RMS kept in f32, scaled by the scale first if there is one.
std::shared_ptr<ov::Model> make_converted_rms(double eps, const std::shared_ptr<ov::Node>& scale = nullptr) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, -1, 64});
    ov::Output<ov::Node> input = std::make_shared<ov::op::v0::Convert>(data, element::f32);
    if (scale) {
        input = std::make_shared<ov::op::v1::Multiply>(input, scale);
    }
    auto gamma = ov::op::v0::Constant::create(element::f32, Shape{64}, {1.5F});
    auto rms = std::make_shared<ov::op::internal::RMS>(input, gamma, eps, element::f32);
    return std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(rms)}, ParameterVector{data});
}

}  // namespace

class FuseScalarMultiplyIntoRMSTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<FuseScalarMultiplyIntoRMS>();
    }
};

// The residual-stream scale that ActivationsScaling leaves in front of the norms of an INT4 LLM.
TEST_F(FuseScalarMultiplyIntoRMSTest, ScaleDown) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{}, {0.5F}), 1e-5);
    model_ref = make_rms(1e-5 / 0.25);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(FuseScalarMultiplyIntoRMSTest, ScaleUp) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{1, 1, 1}, {4.0F}), 1e-6);
    model_ref = make_rms(1e-6 / 16.0);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// RMS(c * x) = -RMS(x) for c < 0.
TEST_F(FuseScalarMultiplyIntoRMSTest, NegativeScale) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{}, {-0.5F}), 1e-5);
}

TEST_F(FuseScalarMultiplyIntoRMSTest, ZeroScale) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{}, {0.0F}), 1e-5);
}

// 1e-36 / 65504^2 = 2.3e-46 is 0 as the float epsilon of the GPU RMS, so a row of zeros would give NaN instead of 0.
TEST_F(FuseScalarMultiplyIntoRMSTest, EpsilonBelowFloatRange) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{}, {65504.0F}), 1e-36);
}

// 1e-30 / 65504^2 = 2.3e-40 is a denormal float, which float math may flush to zero, so it is not folded either.
TEST_F(FuseScalarMultiplyIntoRMSTest, DenormalEpsilon) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{}, {65504.0F}), 1e-30);
}

TEST_F(FuseScalarMultiplyIntoRMSTest, PerChannelScale) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{64}, std::vector<float>(64, 0.5F)), 1e-5);
}

// The scaled tensor has another consumer, so the Multiply stays.
TEST_F(FuseScalarMultiplyIntoRMSTest, MultiplyWithOtherConsumer) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{}, {0.5F}), 1e-5, true);
}

// A single-element scale of rank 4 broadcasts the rank-3 data to rank 4, so the RMS without the Multiply would get
// another output shape.
TEST_F(FuseScalarMultiplyIntoRMSTest, ScaleOfHigherRank) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f16, Shape{1, 1, 1, 1}, {0.5F}), 1e-5);
}

// A type-relaxed Multiply that also converts the f16 data to f32 is not only a scale.
TEST_F(FuseScalarMultiplyIntoRMSTest, ConvertingMultiply) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, -1, 64});
    auto scale = ov::op::v0::Constant::create(element::f16, Shape{}, {0.5F});
    auto mul = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Multiply>>(std::vector<element::Type>{element::f32, element::f32},
                                                                           std::vector<element::Type>{element::f32},
                                                                           ov::op::TemporaryReplaceOutputType(data, element::f32).get(),
                                                                           ov::op::TemporaryReplaceOutputType(scale, element::f32).get());
    auto gamma = ov::op::v0::Constant::create(element::f32, Shape{64}, {1.5F});
    auto rms = std::make_shared<ov::op::internal::RMS>(mul, gamma, 1e-5, element::f32);
    model = std::make_shared<ov::Model>(ResultVector{std::make_shared<ov::op::v0::Result>(rms)}, ParameterVector{data});
}

// The unscaled sum of squares of f32 data may overflow the FP32 accumulator of the GPU RMS kernels, e.g. for a row of
// 1e20 that the scale 1e-10 keeps in range.
TEST_F(FuseScalarMultiplyIntoRMSTest, F32Data) {
    model = make_mul_rms(ov::op::v0::Constant::create(element::f32, Shape{}, {1e-10F}), 1e-6);
}

// f32 data converted from f16, e.g. in front of a norm kept in f32, has f16 values, whose sum of squares fits the FP32
// accumulator.
TEST_F(FuseScalarMultiplyIntoRMSTest, F32DataConvertedFromF16) {
    model = make_converted_rms(1e-5, ov::op::v0::Constant::create(element::f32, Shape{}, {0.5F}));
    model_ref = make_converted_rms(1e-5 / 0.25);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}
