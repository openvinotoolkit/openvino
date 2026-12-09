// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "single_op_tests/mat_mul.hpp"
#include "internal_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/runtime/core.hpp"

namespace {
using ov::test::MatMulLayerTest;
using ov::test::utils::InputLayerType;

const std::vector<ov::element::Type> model_types = {
    ov::element::f32,
    ov::element::i32,
};

std::vector<std::vector<ov::Shape>> input_shapes_no_transpose_static {
    { {1, 4, 5, 6}, {1, 4, 6, 4} },
    { {4, 5, 6}, {6, 3} },
    { {9, 9, 9}, {9, 9} },
    { {1, 2, 3}, {1, 3, 10} },
    { {1, 2, 3}, {1, 1, 3, 2} },
    { {1, 3, 2, 4}, {2, 1, 4, 2} },
    { {2, 1, 2, 4}, {1, 3, 4, 2} },
    { {3, 2, 4}, {2, 1, 4, 2} },
    { {2, 1, 4, 2}, {3, 2, 4} },
    { {3}, {2, 2, 3, 1} },
    { {2, 2, 1, 3}, {3} },
    { {1, 5}, {5, 1} },
    { {1, 5}, {5} },
    { {5}, {5, 1} },
    { {5}, {5} },
    { {1, 128, 1, 1}, {1, 128, 1, 1} },
    { {1, 128, 1, 1}, {1, 128, 1, 2} },
    { {1, 16, 1, 2}, {1, 16, 2, 1} },
    { {1, 16, 1, 2}, {1, 16, 2, 2} },
    { {2, 2, 2, 1}, {2, 2, 1, 1} },
    { {2, 2, 2, 1}, {2, 2, 1, 2} },
    { {8, 2, 2}, {8, 2, 1} },
    { {2, 2}, {2, 2} },
};

std::vector<std::vector<ov::Shape>> input_shapes_first_transpose_static {
    { {2, 1, 2, 3}, {3, 2, 4} },
    { {5, 1}, {5, 1} },
};

std::vector<std::vector<ov::Shape>> input_shapes_second_transpose_static {
    { {1, 2, 3}, {1, 10, 3} },
    { {2, 1, 3, 2}, {3, 4, 2} },
    { {1, 5}, {10, 5} },
};

std::vector<std::vector<ov::Shape>> input_shapes_both_transpose_static {
    { {2, 1, 2, 3}, {3, 4, 2} },
    { {5}, {5}, },
};


std::vector<InputLayerType> secondary_input_types = {
        InputLayerType::CONSTANT,
        InputLayerType::PARAMETER,
};

std::map<std::string, std::string> additional_config = {};

INSTANTIATE_TEST_SUITE_P(smoke_MatMul_NoTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_no_transpose_static)),
                ::testing::Values(std::make_pair(false, false)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(additional_config)),
        MatMulLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MatMul_FirstTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_first_transpose_static)),
                ::testing::Values(std::make_pair(true, false)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(additional_config)),
        MatMulLayerTest::getTestCaseName);


INSTANTIATE_TEST_SUITE_P(smoke_MatMul_SecondTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_second_transpose_static)),
                ::testing::Values(std::make_pair(false, true)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(additional_config)),
        MatMulLayerTest::getTestCaseName);


INSTANTIATE_TEST_SUITE_P(smoke_MatMul_BothTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_both_transpose_static)),
                ::testing::Values(std::make_pair(true, true)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(additional_config)),
        MatMulLayerTest::getTestCaseName);

std::map<std::string, std::string> model_distribution_config = {
    {ov::hint::model_distribution_policy.name(), "TENSOR_PARALLEL"},
    {ov::intel_cpu::enable_tensor_parallel.name(), "true"},
    {ov::num_streams.name(), "1"},
    {ov::inference_num_threads.name(), "1"}};

INSTANTIATE_TEST_SUITE_P(smoke_Model_Distribution_MatMul_NoTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_no_transpose_static)),
                ::testing::Values(std::make_pair(false, false)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(model_distribution_config)),
        MatMulLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Model_Distribution_MatMul_FirstTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_first_transpose_static)),
                ::testing::Values(std::make_pair(true, false)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(model_distribution_config)),
        MatMulLayerTest::getTestCaseName);


INSTANTIATE_TEST_SUITE_P(smoke_Model_Distribution_MatMul_SecondTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_second_transpose_static)),
                ::testing::Values(std::make_pair(false, true)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(model_distribution_config)),
        MatMulLayerTest::getTestCaseName);


INSTANTIATE_TEST_SUITE_P(smoke_Model_Distribution_MatMul_BothTranspose, MatMulLayerTest,
        ::testing::Combine(
                ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_both_transpose_static)),
                ::testing::Values(std::make_pair(true, true)),
                ::testing::ValuesIn(model_types),
                ::testing::ValuesIn(secondary_input_types),
                ::testing::Values(ov::test::utils::DEVICE_CPU),
                ::testing::Values(model_distribution_config)),
        MatMulLayerTest::getTestCaseName);

// MatMul with constant inputs and transpose_b becomes a FullyConnected whose inputs are all constants,
// including the empty bias placeholder of dynamic type; compiling it used to fail in constant folding.
TEST(smoke_MatMul_CPU, ConstantInputsTransposeB) {
    for (const auto type : {ov::element::i8, ov::element::u8}) {
        const auto a = ov::op::v0::Constant::create(type, ov::Shape{2, 3}, {1, 2, 3, 4, 5, 6});
        const auto b = ov::op::v0::Constant::create(type, ov::Shape{4, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1});
        const auto matmul = std::make_shared<ov::op::v0::MatMul>(a, b, false, true);
        const auto convert = std::make_shared<ov::op::v0::Convert>(matmul, ov::element::i32);
        const auto model = std::make_shared<ov::Model>(convert, ov::ParameterVector{});

        ov::Core core;
        auto request = core.compile_model(model, ov::test::utils::DEVICE_CPU).create_infer_request();
        request.infer();

        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), ov::Shape({2, 4}));
        const std::vector<int32_t> expected = {1, 2, 3, 6, 4, 5, 6, 15};
        ASSERT_EQ(std::vector<int32_t>(output.data<const int32_t>(), output.data<const int32_t>() + 8), expected);
    }
}
} // namespace
