// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>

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
                                               ov::element::Type>;

class GatedResidualManifoldTest : public testing::WithParamInterface<GatedResidualManifoldParams>, public ov::test::TestsCommon {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatedResidualManifoldParams>& obj) {
        const auto& [mode, tokens, hidden, precision] = obj.param;
        std::ostringstream result;
        result << (mode == GatedResidual::Mode::READ ? "read" : "write") << "_T=" << tokens << "_D=" << hidden << "_precision=" << precision;
        return result.str();
    }

protected:
    static constexpr size_t C = 4;

    static ov::Tensor random_tensor(const ov::element::Type& type, const ov::Shape& shape, double start, uint32_t range, int seed) {
        return ov::test::utils::create_and_fill_tensor(type, shape, ov::test::utils::InputGenerateData(start, range, 1000, seed));
    }

    static ov::Tensor to_f32(const ov::Tensor& tensor) {
        if (tensor.get_element_type() == ov::element::f32) {
            return tensor;
        }
        ov::Tensor converted(ov::element::f32, tensor.get_shape());
        const auto* from = tensor.data<const ov::float16>();
        std::copy_n(from, tensor.get_size(), converted.data<float>());
        return converted;
    }

    void SetUp() override {
        const auto& [mode, tokens, hidden, precision] = GetParam();
        GatedResidual::Config config{mode, C, hidden, 0, 1e-6F, mode == GatedResidual::Mode::READ};
        config.kind = GatedResidual::Kind::MANIFOLD;
        config.sinkhorn_iterations = 20;
        config.mix_eps = 1e-6F;

        model = make_model(config, tokens, precision);
        ref_model = make_model(config, tokens, ov::element::f32);
    }

    static std::shared_ptr<ov::Model> make_model(const GatedResidual::Config& config, size_t tokens, const ov::element::Type& precision) {
        const auto hidden = config.hidden_size;
        auto residual = std::make_shared<ov::op::v0::Parameter>(precision, ov::Shape{1, tokens, C * hidden});
        ov::ParameterVector params{residual};
        ov::OutputVector args{residual};
        for (const auto& shape : {ov::Shape{1, tokens, hidden}, ov::Shape{1, tokens, C}, ov::Shape{1, tokens, C, C}}) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(precision, shape));
            args.push_back(params.back());
        }
        const auto op = std::make_shared<GatedResidual>(args, config);
        ov::ResultVector results;
        for (const auto& output : op->outputs()) {
            results.push_back(std::make_shared<ov::op::v0::Result>(output));
        }
        return std::make_shared<ov::Model>(results, params, "GatedResidualManifold");
    }

    std::shared_ptr<ov::Model> model;
    // The reference always runs in f32, on the same values.
    std::shared_ptr<ov::Model> ref_model;
};

TEST_P(GatedResidualManifoldTest, CompareWithTemplate) {
    const auto precision = std::get<3>(GetParam());
    ov::TensorVector inputs;
    ov::TensorVector ref_inputs;
    int seed = 1;
    for (const auto& param : model->get_parameters()) {
        inputs.push_back(random_tensor(precision, param->get_shape(), -1.0, 2, seed++));
        ref_inputs.push_back(to_f32(inputs.back()));
    }
    const auto ref_outputs = ov::test::utils::infer_on_template(ref_model, ref_inputs);

    ov::Core core;
    auto request = core.compile_model(model, "GPU", ov::hint::inference_precision(precision)).create_infer_request();
    for (size_t i = 0; i < inputs.size(); ++i) {
        request.set_tensor(model->get_parameters()[i]->output(0), inputs[i]);
    }
    request.infer();

    for (size_t i = 0; i < model->get_output_size(); ++i) {
        const double threshold = precision == ov::element::f16 ? 1e-2 : 1e-4;
        ov::test::utils::compare(ref_outputs[i], to_f32(request.get_output_tensor(i)), threshold, threshold);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_GatedResidualManifoldWrite,
                         GatedResidualManifoldTest,
                         ::testing::Combine(::testing::Values(GatedResidual::Mode::WRITE),
                                            ::testing::Values(1, 7),
                                            ::testing::Values(64, 256),
                                            ::testing::Values(ov::element::f32, ov::element::f16)),
                         GatedResidualManifoldTest::getTestCaseName);

}  // namespace
