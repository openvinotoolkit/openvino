// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_common.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_residual.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"

namespace {

using GatedResidual = ov::op::internal::GatedResidual;

// GatedResidual of kind MANIFOLD (mHC) on the GPU against the Template reference.
using GatedResidualManifoldParams = std::tuple<GatedResidual::Mode,
                                               size_t,  // tokens T of a [1, T, C*D] residual
                                               size_t,  // D
                                               bool>;   // READ: a norm gain other than ones

class GatedResidualManifoldTest : public testing::WithParamInterface<GatedResidualManifoldParams>, public ov::test::TestsCommon {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatedResidualManifoldParams>& obj) {
        const auto& [mode, tokens, hidden, gain] = obj.param;
        std::ostringstream result;
        result << (mode == GatedResidual::Mode::READ ? "read" : "write") << "_T=" << tokens << "_D=" << hidden << "_gain=" << gain;
        return result.str();
    }

protected:
    static constexpr size_t C = 4;

    static ov::Tensor random_tensor(const ov::Shape& shape, double start, uint32_t range, int seed) {
        return ov::test::utils::create_and_fill_tensor(ov::element::f32, shape, ov::test::utils::InputGenerateData(start, range, 1000, seed));
    }

    void SetUp() override {
        const auto& [mode, tokens, hidden, gain] = GetParam();
        GatedResidual::Config config{mode, C, hidden, 0, 1e-6F, mode == GatedResidual::Mode::READ};
        config.kind = GatedResidual::Kind::MANIFOLD;
        config.sinkhorn_iterations = 20;
        config.mix_eps = 1e-6F;

        auto residual = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, tokens, C * hidden});
        ov::ParameterVector params{residual};
        ov::OutputVector args{residual};
        if (mode == GatedResidual::Mode::READ) {
            const size_t logits = (2 + C) * C;
            auto norm = random_tensor({C * hidden}, 0.5, 1, 11);
            if (!gain) {
                std::fill_n(norm.data<float>(), norm.get_size(), 1.0F);
            }
            args.push_back(std::make_shared<ov::op::v0::Constant>(norm));
            args.push_back(std::make_shared<ov::op::v0::Constant>(random_tensor({logits, C * hidden}, -0.5, 1, 12)));
            args.push_back(std::make_shared<ov::op::v0::Constant>(random_tensor({3}, 0.5, 1, 13)));
            args.push_back(std::make_shared<ov::op::v0::Constant>(random_tensor({logits}, -0.3, 1, 14)));
        } else {
            for (const auto& shape : {ov::Shape{1, tokens, hidden}, ov::Shape{1, tokens, C}, ov::Shape{1, tokens, C, C}}) {
                params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape));
                args.push_back(params.back());
            }
        }
        const auto op = std::make_shared<GatedResidual>(args, config);
        ov::ResultVector results;
        for (const auto& output : op->outputs()) {
            results.push_back(std::make_shared<ov::op::v0::Result>(output));
        }
        model = std::make_shared<ov::Model>(results, params, "GatedResidualManifold");
    }

    std::shared_ptr<ov::Model> model;
};

TEST_P(GatedResidualManifoldTest, CompareWithTemplate) {
    ov::TensorVector inputs;
    int seed = 1;
    for (const auto& param : model->get_parameters()) {
        inputs.push_back(random_tensor(param->get_shape(), -1.0, 2, seed++));
    }
    const auto ref_outputs = ov::test::utils::infer_on_template(model, inputs);

    ov::Core core;
    auto request = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    for (size_t i = 0; i < inputs.size(); ++i) {
        request.set_tensor(model->get_parameters()[i]->output(0), inputs[i]);
    }
    request.infer();

    for (size_t i = 0; i < model->get_output_size(); ++i) {
        ov::test::utils::compare(ref_outputs[i], request.get_output_tensor(i), 1e-4, 1e-4);
    }
}

TEST(smoke_GatedResidualManifoldGain, DynamicOperandsCannotBroadcastToHideInvalidWidths) {
    using namespace ov;
    using Constant = op::v0::Constant;
    using Parameter = op::v0::Parameter;
    GatedResidual::Config config{GatedResidual::Mode::READ, 4, 4, 0, 1e-6F, true};
    config.kind = GatedResidual::Kind::MANIFOLD;
    const auto residual = std::make_shared<Parameter>(element::f32, Shape{1, 16});
    const auto norm = std::make_shared<Parameter>(element::f32, PartialShape{-1});
    const auto fn = std::make_shared<Parameter>(element::f32, PartialShape{24, -1});
    const OutputVector args{residual, norm, fn, Constant::create(element::f32, {3}, {1.f}), Constant::create(element::f32, {24}, {0.f})};
    const auto read = std::make_shared<GatedResidual>(args, config);
    const auto model = std::make_shared<Model>(read->outputs(), ParameterVector{residual, norm, fn});
    Core core;
    auto compiled = core.compile_model(model, "GPU", hint::inference_precision(element::f32));
    const auto run = [&](size_t gain_width, size_t fn_width) {
        auto request = compiled.create_infer_request();
        for (const auto& [port, shape] : std::vector<std::pair<size_t, Shape>>{{0, {1, 16}}, {1, {gain_width}}, {2, {24, fn_width}}}) {
            Tensor data(element::f32, shape);
            std::fill_n(data.data<float>(), data.get_size(), 1.f);
            request.set_input_tensor(port, data);
        }
        request.infer();
    };
    ASSERT_NO_THROW(run(16, 16));
    EXPECT_THROW(run(1, 16), ov::Exception);
    EXPECT_THROW(run(16, 1), ov::Exception);
}

TEST(smoke_GatedResidualManifoldGain, HalfProductExceedsHalfRange) {
    using namespace ov;
    using Constant = op::v0::Constant;
    GatedResidual::Config config{GatedResidual::Mode::READ, 4, 64, 0, 1e-6F, true};
    config.kind = GatedResidual::Kind::MANIFOLD;
    auto residual = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 1, 256});
    // Each weight and gain is exactly representable in FP16, but their product is 65536.
    OutputVector args{residual,
                      Constant::create(element::f16, {256}, {256.f}),
                      Constant::create(element::f16, {24, 256}, {256.f}),
                      Constant::create(element::f32, {3}, {1e-7f}),
                      Constant::create(element::f32, {24}, {0.f})};
    auto read = std::make_shared<GatedResidual>(args, config);
    auto model = std::make_shared<Model>(read->outputs(), ParameterVector{residual});
    Tensor input(element::f32, {1, 1, 256});
    std::fill_n(input.data<float>(), input.get_size(), 1.f);
    const auto reference = test::utils::infer_on_template(model, {input});
    Core core;
    // Preserve FP16 operands until GPU lowering. Forcing FP32 here would hide a missing promotion before multiplication.
    auto compiled = core.compile_model(model, "GPU", hint::execution_mode(hint::ExecutionMode::ACCURACY));
    ASSERT_EQ(element::dynamic, compiled.get_property(hint::inference_precision));
    auto request = compiled.create_infer_request();
    request.set_input_tensor(input);
    request.infer();
    for (size_t i = 0; i < reference.size(); ++i) {
        auto actual = request.get_output_tensor(i);
        for (size_t j = 0; j < actual.get_size(); ++j)
            ASSERT_TRUE(std::isfinite(actual.data<float>()[j]));
        test::utils::compare(reference[i], actual, 1e-4, 1e-4);
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke_GatedResidualManifoldWrite,
    GatedResidualManifoldTest,
    ::testing::Combine(::testing::Values(GatedResidual::Mode::WRITE), ::testing::Values(1, 7), ::testing::Values(64, 256), ::testing::Values(false)),
    GatedResidualManifoldTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_GatedResidualManifoldRead,
    GatedResidualManifoldTest,
    ::testing::Combine(::testing::Values(GatedResidual::Mode::READ), ::testing::Values(1, 7), ::testing::Values(64, 256), ::testing::Values(false, true)),
    GatedResidualManifoldTest::getTestCaseName);

}  // namespace
