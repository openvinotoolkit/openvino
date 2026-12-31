// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>

#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/parameter.hpp"
#include "transformations/transformation_pipeline.h"
#include "utils/precision_support.h"

namespace ov::intel_cpu {
namespace {
TEST(TransformationPipeline, QuantizedCeilTorchMaxPoolBeforeConvolution) {
    const auto quantize = [](const Output<Node>& data, float low, float high, size_t levels) {
        const auto min = op::v0::Constant::create(element::f32, Shape{}, {low});
        const auto max = op::v0::Constant::create(element::f32, Shape{}, {high});
        return std::make_shared<op::v0::FakeQuantize>(data, min, max, min, max, levels);
    };
    auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 16, 3, 4});
    auto pool = std::make_shared<op::v14::MaxPool>(quantize(input, 0.f, 2.55f, 256),
                                                   Strides{2, 2},
                                                   Strides{1, 1},
                                                   Shape{1, 0},
                                                   Shape{0, 1},
                                                   Shape{2, 2},
                                                   op::RoundingType::CEIL_TORCH);
    auto weights = op::v0::Constant::create(element::f32, Shape{16, 16, 1, 1}, {0.5f});
    auto conv = std::make_shared<op::v1::Convolution>(pool->output(0),
                                                      quantize(weights, -1.27f, 1.27f, 255),
                                                      Strides{1, 1},
                                                      CoordinateDiff{0, 0},
                                                      CoordinateDiff{0, 0},
                                                      Strides{1, 1});
    auto model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{input});
    Config config;
    config.lpTransformsMode = Config::LPTransformsMode::On;
    Transformations(model, config).UpToLpt();

    ASSERT_EQ(model->get_output_shape(0), (Shape{1, 16, 2, 2}));
    for (const auto& node : model->get_ordered_ops()) {
        if (is_type<op::v1::Convolution>(node)) {
            if (!hasAvx2Support()) {
                // The CPU pipeline disables ConvolutionTransformation below AVX2.
                EXPECT_EQ(node->get_input_element_type(0), element::f32);
                EXPECT_EQ(node->get_input_element_type(1), element::f32);
                return;
            }
            const auto input_pool = as_type_ptr<op::v1::MaxPool>(node->get_input_node_shared_ptr(0));
            ASSERT_NE(input_pool, nullptr);
            EXPECT_EQ(input_pool->get_input_element_type(0), element::u8);
            EXPECT_EQ(node->get_input_element_type(0), element::u8);
            EXPECT_EQ(node->get_input_element_type(1), element::i8);
            return;
        }
    }
    FAIL() << "Convolution missing after low-precision transformations";
}
}  // namespace
}  // namespace ov::intel_cpu
