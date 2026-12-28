// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include "custom/single_layer_tests/classes/pooling.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/fusing_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Pooling {

namespace {

#if defined(OV_CPU_WITH_ACL)
TEST(smoke_ArmPoolingRegistry, PromotedAvgPoolKeepsSelectedNhwcImplementation) {
    ov::Core core;
    const auto capabilities = core.get_property(utils::DEVICE_CPU, ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end()) {
        GTEST_SKIP() << "CPU does not support FP16 inference";
    }

    const ov::Shape shape{1, 16, 12, 12};
    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto pool = std::make_shared<ov::op::v14::AvgPool>(data,
                                                            ov::Strides{1, 1},
                                                            ov::Shape{2, 2},
                                                            ov::Shape{2, 2},
                                                            ov::Shape{5, 5},
                                                            true);
    pool->set_friendly_name("promoted_pool");
    const auto model = std::make_shared<ov::Model>(pool->outputs(), ov::ParameterVector{data});
    // The FP16 hint triggers FP32 promotion for the 5x5 window. Request ACL even
    // when oneDNN offers SVE, and use one thread for the ACL size heuristic.
    // Leave formats unfiltered: the earlier blocked proposals must stay visible.
    pool->get_rt_info().emplace(ov::PrimitivesPriority::get_type_info_static(), ov::PrimitivesPriority("cpu:acl"));
    auto compiled = core.compile_model(model,
                                       utils::DEVICE_CPU,
                                       ov::hint::inference_precision(ov::element::f16),
                                       ov::inference_num_threads(1));
    auto request = compiled.create_infer_request();
    ov::Tensor input(ov::element::f32, shape);
    std::fill_n(input.data<float>(), input.get_size(), 16.f);
    request.set_input_tensor(input);
    request.infer();

    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_shape(), shape);
    ASSERT_EQ(output.get_element_type(), ov::element::f32);
    const auto* values = output.data<const float>();
    for (size_t i = 0; i < output.get_size(); ++i) {
        ASSERT_EQ(values[i], 16.f) << "output index " << i;
    }

    const auto ops = compiled.get_runtime_model()->get_ops();
    const auto node = std::find_if(ops.begin(), ops.end(), [](const auto& op) {
        return op->get_friendly_name() == "promoted_pool";
    });
    ASSERT_NE(node, ops.end());
    const auto& rt = (*node)->get_rt_info();
    EXPECT_EQ(rt.at(ov::exec_model_info::LAYER_TYPE).as<std::string>(), "Pooling");
    EXPECT_EQ(rt.at(ov::exec_model_info::IMPL_TYPE).as<std::string>(), "acl_f32");
    EXPECT_EQ(rt.at(ov::exec_model_info::OUTPUT_LAYOUTS).as<std::string>(), "acdb");
}
#endif

class smoke_ArmAvgPoolAccumulation : public testing::Test {
protected:
    void check_ceil_torch_border(const ov::PartialShape& shape, const std::vector<size_t>& heights);

    template <typename T, typename AvgPool = ov::op::v1::AvgPool>
    void check_constant_window(size_t window, float value) {
        ov::Core core;
        const auto precision = ov::element::from<T>();
        if (precision == ov::element::f16) {
            const auto capabilities = core.get_property(utils::DEVICE_CPU, ov::device::capabilities);
            if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end()) {
                GTEST_SKIP() << "CPU does not support FP16 inference";
            }
        }

        const ov::Shape input_shape{1, 16, window, window};
        const ov::Shape kernel{window, window};
        const ov::Strides strides{window, window};
        const ov::Shape pads{0, 0};
        const auto data = std::make_shared<ov::op::v0::Parameter>(precision, input_shape);
        std::shared_ptr<AvgPool> pool;
        if constexpr (std::is_same_v<AvgPool, ov::op::v16::AvgPool>) {
            // Empty dilations represent the default unit dilation in deserialized AvgPool-16 graphs.
            pool = std::make_shared<AvgPool>(data, strides, ov::Strides{}, pads, pads, kernel, true);
            ASSERT_TRUE(pool->get_dilations().empty());
        } else {
            pool = std::make_shared<AvgPool>(data, strides, pads, pads, kernel, true);
        }

        const auto model = std::make_shared<ov::Model>(pool->outputs(), ov::ParameterVector{data});
        auto request =
            core.compile_model(model, utils::DEVICE_CPU, ov::hint::inference_precision(precision)).create_infer_request();
        ov::Tensor input(precision, input_shape);
        std::fill_n(input.data<T>(), input.get_size(), static_cast<T>(value));
        request.set_input_tensor(input);
        request.infer();

        const ov::Tensor output = request.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), precision);
        ASSERT_EQ(output.get_shape(), (ov::Shape{1, 16, 1, 1}));
        const auto* values = output.data<T>();
        for (size_t i = 0; i < output.get_size(); ++i) {
            const auto actual = static_cast<float>(values[i]);
            ASSERT_TRUE(std::isfinite(actual)) << "output index " << i << ", actual " << actual;
            ASSERT_EQ(actual, value) << "output index " << i;
        }
    }
};

TEST_F(smoke_ArmAvgPoolAccumulation, FP16_64x64_LossOfPrecision) {
    check_constant_window<ov::float16>(64, 10.f);
}

TEST_F(smoke_ArmAvgPoolAccumulation, FP16_64x64_Overflow) {
    check_constant_window<ov::float16>(64, 20.f);
}

TEST_F(smoke_ArmAvgPoolAccumulation, AvgPool16_FP16_64x64_DefaultDilations) {
    check_constant_window<ov::float16, ov::op::v16::AvgPool>(64, 20.f);
}

TEST_F(smoke_ArmAvgPoolAccumulation, FP32_64x64_Control) {
    check_constant_window<float>(64, 20.f);
}

TEST_F(smoke_ArmAvgPoolAccumulation, FP16_3x3_Control) {
    check_constant_window<ov::float16>(3, 20.f);
}

void smoke_ArmAvgPoolAccumulation::check_ceil_torch_border(const ov::PartialShape& shape,
                                                         const std::vector<size_t>& heights) {
    ov::Core core;
    const auto capabilities = core.get_property(utils::DEVICE_CPU, ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end()) {
        GTEST_SKIP() << "CPU does not support FP16 inference";
    }

    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
    const auto pool = std::make_shared<ov::op::v14::AvgPool>(data,
                                                           ov::Strides{3, 1},
                                                           ov::Shape{1, 0},
                                                           ov::Shape{1, 0},
                                                           ov::Shape{4, 4},
                                                           false,
                                                           ov::op::RoundingType::CEIL_TORCH);
    const auto model = std::make_shared<ov::Model>(pool->outputs(), ov::ParameterVector{data});
    auto request = core.compile_model(model, utils::DEVICE_CPU, ov::hint::inference_precision(ov::element::f16))
                       .create_infer_request();
    for (const auto height : heights) {
        SCOPED_TRACE(height);
        ov::Tensor input(ov::element::f16, ov::Shape{1, 1, height, 4});
        std::fill_n(input.data<ov::float16>(), input.get_size(), ov::float16(1.f));
        request.set_input_tensor(input);
        request.infer();

        // The last window includes one data row and one specified padding row, not four rows.
        const auto expected = height == 6 ? std::vector<float>{0.75f, 1.f, 0.5f}
                                          : std::vector<float>{0.75f, 1.f, 1.f, 0.5f};
        const ov::Tensor output = request.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), ov::element::f16);
        ASSERT_EQ(output.get_shape(), (ov::Shape{1, 1, expected.size(), 1}));
        const auto* values = output.data<ov::float16>();
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(static_cast<float>(values[i]), expected[i]) << "output row " << i;
        }
    }
}

TEST_F(smoke_ArmAvgPoolAccumulation, AvgPool14_FP16_CeilTorchIncludePadBorder) {
    check_ceil_torch_border({1, 1, 6, 4}, {6});
}

TEST_F(smoke_ArmAvgPoolAccumulation, AvgPool14_FP16_CeilTorchIncludePadDynamicBorder) {
    check_ceil_torch_border({1, 1, ov::Dimension(4, 12), 4}, {6, 9, 6});
}

TEST_F(smoke_ArmAvgPoolAccumulation, AvgPool14_FP16_CeilTorchIncludePadDynamicFallback) {
    ov::Core core;
    const auto capabilities = core.get_property(utils::DEVICE_CPU, ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end()) {
        GTEST_SKIP() << "CPU does not support FP16 inference";
    }

    for (const bool along_width : {false, true}) {
        SCOPED_TRACE(along_width ? "width" : "height");
        const size_t axis = along_width ? 3 : 2;
        const auto compile = [&](const ov::PartialShape& shape) {
            const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
            const auto pool = std::make_shared<ov::op::v14::AvgPool>(data,
                                                                   along_width ? ov::Strides{1, 4} : ov::Strides{4, 1},
                                                                   along_width ? ov::Shape{0, 1} : ov::Shape{1, 0},
                                                                   along_width ? ov::Shape{0, 2} : ov::Shape{2, 0},
                                                                   ov::Shape{4, 4},
                                                                   false,
                                                                   ov::op::RoundingType::CEIL_TORCH);
            const auto model = std::make_shared<ov::Model>(pool->outputs(), ov::ParameterVector{data});
            return core.compile_model(model, utils::DEVICE_CPU, ov::hint::inference_precision(ov::element::f16))
                .create_infer_request();
        };

        ov::PartialShape dynamic_shape{1, 1, 4, 4};
        dynamic_shape[axis] = ov::Dimension(4, 12);
        auto dynamic_request = compile(dynamic_shape);
        // Length 4 retains a partial window; length 6 drops the last window ordinary CEIL would produce.
        for (const size_t length : {4, 6, 7, 4}) {
            SCOPED_TRACE(length);
            ov::Shape input_shape{1, 1, 4, 4};
            input_shape[axis] = length;
            ov::Tensor input(ov::element::f16, input_shape);
            std::fill_n(input.data<ov::float16>(), input.get_size(), ov::float16(1.f));

            auto static_request = compile(input_shape);
            static_request.set_input_tensor(input);
            static_request.infer();
            dynamic_request.set_input_tensor(input);
            ASSERT_NO_THROW(dynamic_request.infer());

            ov::Shape output_shape{1, 1, 1, 1};
            output_shape[axis] = 2;
            const ov::Tensor static_output = static_request.get_output_tensor();
            const ov::Tensor dynamic_output = dynamic_request.get_output_tensor();
            ASSERT_EQ(static_output.get_shape(), output_shape);
            ASSERT_EQ(dynamic_output.get_shape(), output_shape);
            ASSERT_EQ(static_output.get_element_type(), ov::element::f16);
            ASSERT_EQ(dynamic_output.get_element_type(), ov::element::f16);

            // At length 4 the second window starts at coordinate 3. It sees one data cell
            // and two explicit padding cells along the sliding axis, so its mean is 1/3, not 1/4.
            const float last = length == 4 ? 1.f / 3.f : length == 6 ? 0.75f : 1.f;
            const float expected[] = {0.75f, static_cast<float>(ov::float16(last))};
            for (size_t i = 0; i < 2; ++i) {
                const auto static_value = static_cast<float>(static_output.data<ov::float16>()[i]);
                const auto dynamic_value = static_cast<float>(dynamic_output.data<ov::float16>()[i]);
                EXPECT_EQ(static_value, expected[i]) << "static output index " << i;
                EXPECT_EQ(dynamic_value, static_value) << "dynamic output index " << i;
            }
        }
    }
}

TEST_F(smoke_ArmAvgPoolAccumulation, AvgPool16_FP16_CeilTorchDilatedOverlap) {
    ov::Core core;
    const auto capabilities = core.get_property(utils::DEVICE_CPU, ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end()) {
        GTEST_SKIP() << "CPU does not support FP16 inference";
    }

    const ov::Shape shape{1, 1, 8, 4};
    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
    const auto pool = std::make_shared<ov::op::v16::AvgPool>(data,
                                                           ov::Strides{1, 1},
                                                           ov::Strides{2, 1},
                                                           ov::Shape{1, 0},
                                                           ov::Shape{2, 0},
                                                           ov::Shape{4, 4},
                                                           false,
                                                           ov::op::RoundingType::CEIL_TORCH);
    const auto model = std::make_shared<ov::Model>(pool->outputs(), ov::ParameterVector{data});
    // Dilation requires the reference fallback on ARM. One thread makes this an
    // input/output aliasing check rather than a race-dependent check.
    auto request = core.compile_model(model,
                                      utils::DEVICE_CPU,
                                      ov::hint::inference_precision(ov::element::f16),
                                      ov::inference_num_threads(1))
                       .create_infer_request();

    // For input 1..32 each row r has mean 2.5 + 4*r. The windows sample four rows
    // at step 2 starting at -1, 0, 1, 2 and 3; rows -1, 8 and 9 are explicit zeros.
    // In particular, the second window must still read the original first row.
    const float expected[] = {10.875f, 14.5f, 18.5f, 13.875f, 16.875f};
    ov::Tensor input(ov::element::f16, shape);
    request.set_input_tensor(input);
    for (const float sign : {1.f, -1.f, 1.f}) {
        SCOPED_TRACE(sign);
        auto* values = input.data<ov::float16>();
        for (size_t i = 0; i < input.get_size(); ++i) {
            values[i] = ov::float16(sign * static_cast<float>(i + 1));
        }
        request.infer();
        const ov::Tensor output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (ov::Shape{1, 1, 5, 1}));
        ASSERT_EQ(output.get_element_type(), ov::element::f16);
        const auto* actual = output.data<ov::float16>();
        for (size_t i = 0; i < output.get_size(); ++i) {
            EXPECT_EQ(static_cast<float>(actual[i]), sign * expected[i]) << "output row " << i;
        }
    }
}

}  // namespace

const std::vector<maxPoolV8SpecificParams>& paramsMaxV144D_2x2kernel = {
        maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0},
                                                          ov::element::Type_t::i32, 0,
                                                          ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_UPPER },
        maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0},
                                                          ov::element::Type_t::i32, 0,
                                                          ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_LOWER }
};

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_2x2Kernel, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV144D_2x2kernel),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfo(vecCpuConfigsFusing_4D())),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

const std::vector<maxPoolV8SpecificParams>& paramsMaxV144D_non2x2kernel = {
            maxPoolV8SpecificParams{ {11, 7}, {2, 2}, {1, 1}, {2, 2}, {2, 2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT},
};

//The test checks that fallback to nGraph works for ACL non-supported cases
INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_non2x2Kernel_ref, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV144D_non2x2kernel),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::Values(CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"}),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

const std::vector<maxPoolV8SpecificParams>& paramsMaxV84D_dilated = {
            maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {2, 2}, {0, 0}, {0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::FLOOR, ov::op::PadType::EXPLICIT},
};

// With kernel 2, stride 2 and dilation 2, an odd input size gives the same output shape with and without
// dilation. ACL pooling does not support dilation, so these cases must fall back to the reference implementation.
const std::vector<InputShape> inputShapes4D_dilated_odd = {
        {{}, {{1, 3, 9, 9}}},
        {{}, {{1, 3, 17, 17}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV8_CPU_4D_Dilated_ref, MaxPoolingV8LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV84D_dilated),
                                 ::testing::ValuesIn(inputShapes4D_dilated_odd),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::Values(CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"}),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_Dilated_ref, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV84D_dilated),
                                 ::testing::ValuesIn(inputShapes4D_dilated_odd),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::Values(CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"}),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

// With FLOOR rounding MaxPool v14 is converted to MaxPool v8, so CEIL_TORCH is needed to run MaxPool v14.
// With dilation 2 on the width, a 6x6 input gives the same output shape with and without dilation.
const std::vector<maxPoolV8SpecificParams>& paramsMaxV144D_dilated_ceil_torch = {
            maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 2}, {0, 0}, {0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT},
};

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_Dilated_CeilTorch_ref, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV144D_dilated_ceil_torch),
                                 ::testing::Values(InputShape{{}, {{1, 3, 6, 6}}}),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::Values(CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"}),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

}  // namespace Pooling
}  // namespace test
}  // namespace ov