// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/sqrt.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {
using ov::test::utils::InputGenerateData;

// The residual stream of a pre-norm (T5) encoder, x(k + 1) = x(k) + MatMul(RMS(x(k)), W), whose last value exceeds the
// FP16 range while the embedding and every branch stay far below it: x0 in [24000, 28000], each branch in about
// [22000, 28800], so x1 < 57000 and x2 > 68000. Unless the stream is scaled down, x2 is inf in FP16 and the final RMS
// gives NaN. The parameter makes the input ids dynamic, as in the T5 IRs.
class RMSResidualStreamFP16Overflow : public testing::WithParamInterface<bool>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& info) {
        return info.param ? "dynamic" : "static";
    }

protected:
    static constexpr size_t vocab_size = 32;
    static constexpr size_t hidden_size = 64;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f16});
        abs_threshold = 0.01f;
        rel_threshold = 0.01f;
        if (GetParam()) {
            init_input_shapes({{ov::PartialShape{-1, -1}, {{2, 8}, {1, 5}}}});
        } else {
            init_input_shapes({{ov::PartialShape{2, 8}, {{2, 8}}}});
        }

        // T5LayerNorm, gamma * (x / sqrt(mean(x^2) + eps)), which RMSFusion turns into RMS.
        const auto rms = [](const ov::Output<ov::Node>& x, const std::shared_ptr<ov::Node>& gamma) {
            auto square = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f}));
            auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), true);
            auto mean_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f}));
            auto inv_rms = std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f}),
                                                                std::make_shared<ov::op::v0::Sqrt>(mean_eps));
            return std::make_shared<ov::op::v1::Multiply>(gamma, std::make_shared<ov::op::v1::Multiply>(x, inv_rms));
        };
        const auto ones = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden_size}, {1.f});

        auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, inputDynamicShapes[0]);
        auto embedding = ov::test::utils::make_constant(ov::element::f32, ov::Shape{vocab_size, hidden_size}, InputGenerateData(24000, 4000, 1, 1));
        ov::Output<ov::Node> x = std::make_shared<ov::op::v8::Gather>(embedding, ids, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0}));
        for (int32_t layer = 0; layer < 2; ++layer) {
            auto weights = ov::test::utils::make_constant(ov::element::f32, ov::Shape{hidden_size, hidden_size}, InputGenerateData(350, 100, 1, 2 + layer));
            x = std::make_shared<ov::op::v1::Add>(x, std::make_shared<ov::op::v0::MatMul>(rms(x, ones), weights, false, true));
        }
        auto final_gamma = ov::test::utils::make_constant(ov::element::f32, ov::Shape{hidden_size}, InputGenerateData(0.5, 1, 100, 4));
        function = std::make_shared<ov::Model>(ov::OutputVector{rms(x, final_gamma)}, ov::ParameterVector{ids});
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& param = function->get_parameters().front();
        auto ids = ov::test::utils::create_and_fill_tensor(ov::element::i32, target_input_static_shapes.front(), InputGenerateData(0, vocab_size - 1, 1, 5));
        inputs.insert({param, ids});
    }
};

TEST_P(RMSResidualStreamFP16Overflow, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_RMSResidualStreamFP16Overflow, RMSResidualStreamFP16Overflow, ::testing::Bool(), RMSResidualStreamFP16Overflow::getTestCaseName);
}  // namespace
