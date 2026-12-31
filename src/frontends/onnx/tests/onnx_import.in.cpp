// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

// clang-format off
#ifdef ${BACKEND_NAME}_FLOAT_TOLERANCE_BITS
#define DEFAULT_FLOAT_TOLERANCE_BITS ${BACKEND_NAME}_FLOAT_TOLERANCE_BITS
#endif
#ifdef ${BACKEND_NAME}_DOUBLE_TOLERANCE_BITS
#define DEFAULT_DOUBLE_TOLERANCE_BITS ${BACKEND_NAME}_DOUBLE_TOLERANCE_BITS
#endif
// clang-format on
#include "common_test_utils/all_close.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ndarray.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_case.hpp"
#include "common_test_utils/test_control.hpp"
#include "common_test_utils/test_tools.hpp"
#include "common_test_utils/type_prop.hpp"
#include "conversion_extension.hpp"
#include "gtest/gtest.h"
#include "onnx_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/elu.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/util/file_util.hpp"

using namespace ov;
using namespace ov::frontend::onnx::tests;

static std::string s_manifest = onnx_backend_manifest(MANIFEST);
static std::string s_device = backend_name_to_device("${BACKEND_NAME}");

using Inputs = std::vector<std::vector<float>>;
using Outputs = std::vector<std::vector<float>>;

// ############################################################################ CORE TESTS
OPENVINO_TEST(${BACKEND_NAME}, onnx_test_test_case) {
    auto model = convert_model("add_abc.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1});
    test_case.add_input<float>({2});
    test_case.add_input<float>({3});
    test_case.add_expected_output<float>(Shape{1}, {6});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_test_test_case_mutliple_inputs) {
    auto model = convert_model("add_abc.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(Inputs{{1}, {2}, {3}});
    test_case.add_expected_output(Shape{1}, std::vector<float>{6});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_output_names_check) {
    auto model = convert_model("split_equal_parts_default.onnx");

    std::size_t size = model->get_output_size();
    for (std::size_t i{0}; i < size; ++i) {
        std::shared_ptr<Node> node = model->get_output_op(i);
        EXPECT_EQ(node->get_friendly_name(), "output_" + std::to_string(i + 1) + "/sink_port_0");
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_node_names_check) {
    auto model = convert_model("add_abc.onnx");

    // Filter out Add nodes from the model graph
    std::vector<std::shared_ptr<Node>> additions;
    auto ordered_ops = model->get_ordered_ops();
    std::copy_if(ordered_ops.begin(), ordered_ops.end(), std::back_inserter(additions), [](std::shared_ptr<Node> op) {
        return std::string(op->get_type_name()) == "Add";
    });

    EXPECT_EQ(additions.size(), 2);
    EXPECT_EQ(additions.at(0)->get_friendly_name(), "add_node1");
    EXPECT_EQ(additions.at(0)->get_output_tensor(0).get_names(), std::unordered_set<std::string>{"X"});
    EXPECT_EQ(additions.at(1)->get_friendly_name(), "Y");
    EXPECT_EQ(additions.at(1)->get_output_tensor(0).get_names(), std::unordered_set<std::string>{"Y"});
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_duplicated_output_name) {
    auto model = convert_model("duplicated_output_name.onnx");
    EXPECT_EQ(model->get_output_size(), 2);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(Inputs{{1}, {2}, {3}});
    test_case.add_expected_output(Shape{1}, std::vector<float>{6});
    test_case.add_expected_output(Shape{1}, std::vector<float>{6});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_duplicated_more_output_names) {
    auto model = convert_model("duplicated_more_output_names.onnx");
    EXPECT_EQ(model->get_output_size(), 4);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(Inputs{{1, 2}, {2}, {3}});
    test_case.add_expected_output(Shape{1}, std::vector<float>{6});
    test_case.add_expected_output(Shape{1}, std::vector<float>{6});
    test_case.add_expected_output(Shape{1}, std::vector<float>{7});
    test_case.add_expected_output(Shape{1}, std::vector<float>{6});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_binary_add_abc) {
    auto model = convert_model("add_abc.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(Inputs{{1}, {2}, {3}});
    test_case.add_expected_output(Shape{1}, std::vector<float>{6});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_bool_const_op) {
    auto model = convert_model("bool_const_op.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output(std::vector<bool>{1, 0, 0, 1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_bool_init_and) {
    auto model = convert_model("bool_init_and.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output(std::vector<bool>{1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_bool_input_or) {
    auto model = convert_model("bool_input_or.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(std::vector<bool>{true, false, true, false});
    test_case.add_input(std::vector<bool>{false, false, true, true});
    test_case.add_expected_output(std::vector<bool>{1, 0, 1, 1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_bool_init_raw) {
    auto model = convert_model("bool_init_raw.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output(std::vector<bool>{true, false, true});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_int4_const) {
    auto model = convert_model("int4_const.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output(std::vector<int64_t>{4});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_int4_input) {
    const auto model = convert_model("int4_input.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_input<uint8_t>({0xEF, 0x01, 0x70});
    test_case.add_expected_output<int64_t>({5});
    test_case.add_expected_output<uint8_t>({0xEF, 0x01, 0x70});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_uint4_const) {
    auto model = convert_model("uint4_const.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output(std::vector<int64_t>{4});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_uint4_input) {
    const auto model = convert_model("uint4_input.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_input<uint8_t>({0x01, 0xF0});
    test_case.add_expected_output<int64_t>({3});
    test_case.add_expected_output<uint8_t>({0x01, 0xF0});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_add_abc_initializers) {
    auto model = convert_model("add_abc_initializers.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1, 2, 3, 4});
    test_case.add_expected_output<float>({3, 6, 9, 12});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_import_non_existing_file) {
    try {
        convert_model("i.dont.exist");
    } catch (const std::runtime_error& exc) {
        // asserts that an exception was thrown and that the error message contains the file name
        std::string msg{exc.what()};
        EXPECT_TRUE(msg.find("i.dont.exist") != std::string::npos);
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unsupported_op) {
    try {
        convert_model("unsupported_op.onnx");
        FAIL() << "Expected ov::Exception";
    } catch (const ov::Exception& err) {
        std::string what{err.what()};
        EXPECT_NE(what.find("No conversion rule found for operations"), std::string::npos);
        EXPECT_NE(what.find("FakeOpName-8"), std::string::npos);
        EXPECT_NE(what.find("AnotherFakeOpName-8"), std::string::npos);
    } catch (...) {
        FAIL() << "Expected ov::Exception";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unknown_domain) {
    // the importer should not throw when it encounters an unknown domain in the model
    EXPECT_NO_THROW(convert_model("unknown_domain.onnx"));
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_op_in_unknown_domain) {
    try {
        convert_model("unknown_domain_add.onnx");

        FAIL() << "The onnx_importer did not throw for unknown domain and op";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();

        EXPECT_NE(msg.find("unknown.domain.Add"), std::string::npos)
            << "The error message should contain domain and op name: unknown.domain.Add";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_initializer_wo_input) {
    // This test checks a model which has an initializer, but no input with the same name
    auto model = convert_model("initializer_wo_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0, 1, 2, 3, 4, 5});
    test_case.add_expected_output<float>({0, 2, 6, 12, 20, 30});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_expand_model_dependency_to_created_subgraph) {
    const auto model = convert_model("transformations/greater_or_equal.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5}, {3.f, 5.f, 3.f, 3.f, 6.f});
    test_case.add_input<float>(Shape{5}, {1.f, 4.f, 3.f, 7.f, 8.f});
    test_case.add_expected_output<int32_t>(Shape{5}, {1, 1, 1, 0, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_expand_model_greater_or_equal_inside_if) {
    const auto model = convert_model("transformations/greater_or_equal_inside_if.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // case when condition == true and any(x >= y)
    // expected value == x * y
    std::vector<float> x(40, 2);
    std::vector<float> y(40);
    std::iota(y.begin(), y.end(), -20.f);
    std::vector<float> expected;
    std::transform(x.begin(), x.end(), y.begin(), std::back_inserter(expected), [](float i, float j) -> float {
        return i * j;
    });
    test_case.add_input<bool>({true});  // condition
    test_case.add_input<float>(x);
    test_case.add_input<float>(y);
    test_case.add_expected_output<float>(expected);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_expand_context_dependent_model) {
    auto model = convert_model("transformations/softmax_crossentropy_consumed.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{3, 5},
                               {0.54881352186203f,
                                0.7151893377304077f,
                                0.6027633547782898f,
                                0.5448831915855408f,
                                0.42365479469299316f,
                                0.6458941102027893f,
                                0.4375872015953064f,
                                0.891772985458374f,
                                0.9636627435684204f,
                                0.3834415078163147f,
                                0.7917250394821167f,
                                0.5288949012756348f,
                                0.5680445432662964f,
                                0.9255966544151306f,
                                0.07103605568408966f});
    test_case.add_input<int64_t>(Shape{3}, {1, 4, 3});
    test_case.add_expected_output<int32_t>(Shape{}, {1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_expand_model_with_initializers) {
    const auto model = convert_model("transformations/celu_with_initializers.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>({0.5, 1.0, 1.5, 2.0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_celu_with_initializers_constant_folding) {
    const auto model = convert_model("transformations/celu_with_initializers.onnx");
    ov::pass::ConstantFolding().run_on_model(model);

    const auto folded = ov::as_type_ptr<op::v0::Constant>(model->get_result()->get_input_node_shared_ptr(0));
    ASSERT_NE(folded, nullptr);
    EXPECT_EQ(folded->cast_vector<float>(), (std::vector<float>{0.5f, 1.0f, 1.5f, 2.0f}));
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_celu_float16_with_initializers_constant_folding) {
    const auto model = convert_model("transformations/celu_float16_with_initializers_opset28.onnx");
    ov::pass::ConstantFolding().run_on_model(model);

    const auto folded = ov::as_type_ptr<op::v0::Constant>(model->get_result()->get_input_node_shared_ptr(0));
    ASSERT_NE(folded, nullptr);
    EXPECT_EQ(folded->get_element_type(), element::f16);
    // ONNX 1.23 reference for x = {-3, -0.5, 0.5, 3}, alpha = 2.
    EXPECT_EQ(folded->cast_vector<float>(), (std::vector<float>{-1.5537109375f, -0.4423828125f, 0.5f, 3.0f}));
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_celu_bfloat16_large_alpha_constant_folding) {
    const auto model = convert_model("transformations/celu_bfloat16_large_alpha_with_initializers_opset28.onnx");
    ov::pass::ConstantFolding().run_on_model(model);

    const auto folded = ov::as_type_ptr<op::v0::Constant>(model->get_result()->get_input_node_shared_ptr(0));
    ASSERT_NE(folded, nullptr);
    EXPECT_EQ(folded->get_element_type(), element::bf16);
    // ONNX 1.23 reference for x = {-1, 0.5}, alpha = 2^30; exp(x / alpha) - 1 would give 0 for x = -1.
    EXPECT_EQ(folded->cast_vector<float>(), (std::vector<float>{-1.0f, 0.5f}));
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_col2im_default) {
    const auto model = convert_model("col2im_2D_default_opset_18.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // Input: [1, 4, 4]
    std::vector<float> input_data =
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
    test_case.add_input<float>(ov::Shape{1, 4, 4}, input_data);

    // image_shape: [3, 3]
    test_case.add_input<int64_t>(ov::Shape{2}, {3, 3});
    // block_shape: [2, 2]
    test_case.add_input<int64_t>(ov::Shape{2}, {2, 2});

    // Expected Output: [1, 1, 3, 3]
    std::vector<float> expected_output = {1.0f, 7.0f, 6.0f, 12.0f, 34.0f, 22.0f, 11.0f, 27.0f, 16.0f};
    test_case.add_expected_output<float>(ov::Shape{1, 1, 3, 3}, expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_col2im_dilations) {
    const auto model = convert_model("col2im_2D_dilations_opset_18.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // Input: [1, 4, 9]
    std::vector<float> input_data(36, 1.0f);
    test_case.add_input<float>(ov::Shape{1, 4, 9}, input_data);

    // image_shape: [5, 5]
    test_case.add_input<int64_t>(ov::Shape{2}, {5, 5});
    // block_shape: [2, 2]
    test_case.add_input<int64_t>(ov::Shape{2}, {2, 2});

    // Expected Output: [1, 1, 5, 5]
    std::vector<float> expected_output = {1.0f, 1.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 1.0f, 1.0f, 2.0f, 2.0f, 4.0f,
                                          2.0f, 2.0f, 1.0f, 1.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 1.0f, 1.0f};
    test_case.add_expected_output<float>(ov::Shape{1, 1, 5, 5}, expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_col2im_pads) {
    const auto model = convert_model("col2im_2D_pads_opset_18.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // Input: [1, 4, 9]
    std::vector<float> input_data(36, 1.0f);
    test_case.add_input<float>(ov::Shape{1, 4, 9}, input_data);

    // image_shape: [2, 2]
    test_case.add_input<int64_t>(ov::Shape{2}, {2, 2});
    // block_shape: [2, 2]
    test_case.add_input<int64_t>(ov::Shape{2}, {2, 2});

    // Expected Output: [1, 1, 2, 2]
    std::vector<float> expected_output = {4.0f, 4.0f, 4.0f, 4.0f};
    test_case.add_expected_output<float>(ov::Shape{1, 1, 2, 2}, expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_col2im_strides) {
    const auto model = convert_model("col2im_2D_strides_opset_18.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // Input: [1, 4, 4]
    std::vector<float> input_data(16, 1.0f);
    test_case.add_input<float>(ov::Shape{1, 4, 4}, input_data);

    // image_shape: [4, 4]
    test_case.add_input<int64_t>(ov::Shape{2}, {4, 4});
    // block_shape: [2, 2]
    test_case.add_input<int64_t>(ov::Shape{2}, {2, 2});

    // Expected Output: [1, 1, 4, 4]
    std::vector<float> expected_output(16, 1.0f);
    test_case.add_expected_output<float>(ov::Shape{1, 1, 4, 4}, expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_col2im_batch) {
    const auto model = convert_model("col2im_2D_batch_opset_18.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // Input: [2, 4, 4]
    std::vector<float> input_data(32, 1.0f);
    test_case.add_input<float>(ov::Shape{2, 4, 4}, input_data);

    // image_shape: [3, 3]
    test_case.add_input<int64_t>(ov::Shape{2}, {3, 3});
    // block_shape: [2, 2]
    test_case.add_input<int64_t>(ov::Shape{2}, {2, 2});

    // Expected Output: [2, 1, 3, 3]
    std::vector<float> single_batch_output = {1.0f, 2.0f, 1.0f, 2.0f, 4.0f, 2.0f, 1.0f, 2.0f, 1.0f};
    std::vector<float> expected_output;
    expected_output.insert(expected_output.end(), single_batch_output.begin(), single_batch_output.end());
    expected_output.insert(expected_output.end(), single_batch_output.begin(), single_batch_output.end());

    test_case.add_expected_output<float>(ov::Shape{2, 1, 3, 3}, expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_col2im_channel) {
    const auto model = convert_model("col2im_2D_channel_opset_18.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // Input: [1, 12, 4]
    std::vector<float> input_data(48, 1.0f);
    test_case.add_input<float>(ov::Shape{1, 12, 4}, input_data);

    // image_shape: [3, 3]
    test_case.add_input<int64_t>(ov::Shape{2}, {3, 3});
    // block_shape: [2, 2]
    test_case.add_input<int64_t>(ov::Shape{2}, {2, 2});

    // Expected Output: [1, 3, 3, 3]
    std::vector<float> single_channel_output = {1.0f, 2.0f, 1.0f, 2.0f, 4.0f, 2.0f, 1.0f, 2.0f, 1.0f};
    std::vector<float> expected_output;
    for (int i = 0; i < 3; ++i) {
        expected_output.insert(expected_output.end(), single_channel_output.begin(), single_channel_output.end());
    }

    test_case.add_expected_output<float>(ov::Shape{1, 3, 3, 3}, expected_output);
    test_case.run();
}

// ############################################################################ OPERATOR TESTS
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_addmul_abc) {
    auto model = convert_model("addmul_abc.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({9, 10, 11, 12});
    test_case.add_input<float>({5, 6, 7, 8});
    test_case.add_input<float>({1, 2, 3, 4});
    test_case.add_expected_output<float>(Shape{1, 2, 2}, {46, 62, 80, 100});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_argmin_no_keepdims) {
    auto model = convert_model("argmin_no_keepdims.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({2, 1, 3, 10});
    test_case.add_expected_output<int64_t>(Shape{2}, {1, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_default) {
    // Batch Normalization with default parameters
    auto model = convert_model("batchnorm_default.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-0.999995f, 0.f, 0.999995f, -0.22474074f, 1.f, 2.2247407f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_opset1) {
    // Batch Normalization with default parameters
    auto model = convert_model("batchnorm_opset1.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-0.999995f, 0.f, 0.999995f, -0.22474074f, 1.f, 2.2247407f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_opset6) {
    // Batch Normalization with default parameters
    auto model = convert_model("batchnorm_opset6.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-0.999995f, 0.f, 0.999995f, -0.22474074f, 1.f, 2.2247407f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_opset7) {
    // Batch Normalization with default parameters
    auto model = convert_model("batchnorm_opset7.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-0.999995f, 0.f, 0.999995f, -0.22474074f, 1.f, 2.2247407f});
    test_case.run();
}
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_opset9) {
    // Batch Normalization with default parameters
    auto model = convert_model("batchnorm_opset9.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-0.999995f, 0.f, 0.999995f, -0.22474074f, 1.f, 2.2247407f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_opset14) {
    // Batch Normalization with default parameters
    auto model = convert_model("batchnorm_opset14.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-0.999995f, 0.f, 0.999995f, -0.22474074f, 1.f, 2.2247407f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_opset15) {
    // Batch Normalization with default parameters
    auto model = convert_model("batchnorm_opset15.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-0.999995f, 0.f, 0.999995f, -0.22474074f, 1.f, 2.2247407f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_training_mode_opset14) {
    // Batch Normalization in the training mode (training_mode=1)
    auto model = convert_model("batchnorm_training_mode_opset14.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    // the current batch statistics are used for the normalization
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-1.2247356f, 0.f, 1.2247356f, -0.83710337f, 1.f, 2.8371034f});
    test_case.add_expected_output<float>(Shape{2}, {0.f, 3.f});                 // running mean
    test_case.add_expected_output<float>(Shape{2}, {0.96666664f, 1.4166666f});  // running var
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_training_mode_opset9) {
    // Batch Normalization in the training mode (more than one output)
    auto model = convert_model("batchnorm_training_mode_opset9.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-1.2247356f, 0.f, 1.2247356f, -0.83710337f, 1.f, 2.8371034f});
    test_case.add_expected_output<float>(Shape{2}, {0.f, 3.f});                 // running mean
    test_case.add_expected_output<float>(Shape{2}, {0.96666664f, 1.4166666f});  // running var
    test_case.add_expected_output<float>(Shape{2}, {0.f, 3.f});                 // saved mean
    test_case.add_expected_output<float>(Shape{2}, {0.6666667f, 0.6666667f});   // saved var
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_training_mode_opset1) {
    // Batch Normalization in the training mode (is_test=0)
    auto model = convert_model("batchnorm_training_mode_opset1.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    test_case.add_input<float>({0.f, 3.f});                       // mean
    test_case.add_input<float>({1.f, 1.5f});                      // var
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-1.2247356f, 0.f, 1.2247356f, -0.83710337f, 1.f, 2.8371034f});
    test_case.add_expected_output<float>(Shape{2}, {0.f, 3.f});                 // running mean
    test_case.add_expected_output<float>(Shape{2}, {0.96666664f, 1.4166666f});  // running var
    test_case.add_expected_output<float>(Shape{2}, {0.f, 3.f});                 // saved mean
    test_case.add_expected_output<float>(Shape{2}, {0.6666667f, 0.6666667f});   // saved var
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_training_mode_opset14_single_output) {
    // Batch Normalization with training_mode=1 but only the "Y" output requested; the running statistics
    // outputs must not be produced since they were not declared in the graph.
    auto model = convert_model("batchnorm_training_mode_opset14_single_output.onnx");
    EXPECT_EQ(model->get_output_size(), 1);

    // "Y" is normalized with the current batch statistics, so the "mean"/"var" inputs are not consumed when the
    // running statistics outputs are not requested. Depending on the frontend implementation those dangling
    // parameters may or may not be pruned from the resulting model, so only add inputs for the parameters that
    // are actually present.
    const auto num_params = model->get_parameters().size();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.f, 0.f, 1.f, 2.f, 3.f, 4.f});  // data {1, 2, 1, 3}
    test_case.add_input<float>({1.f, 1.5f});                      // scale
    test_case.add_input<float>({0.f, 1.f});                       // bias
    if (num_params > 3) {
        test_case.add_input<float>({0.f, 3.f});   // mean (unused for the "Y" output)
        test_case.add_input<float>({1.f, 1.5f});  // var (unused for the "Y" output)
    }
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-1.2247356f, 0.f, 1.2247356f, -0.83710337f, 1.f, 2.8371034f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_opset7_invalid_inputs_number) {
    // BatchNormalization without the mean/var inputs must fail with a descriptive frontend error
    // instead of an out-of-range access.
    EXPECT_THROW(convert_model("batchnorm_opset7_invalid_inputs_number.onnx"), ov::Exception);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_batch_norm_training_mode_f16) {
    // Batch Normalization in the training mode with a float16 input. ONNX requires the batch statistics
    // to be calculated in float, otherwise the accumulated sum overflows the float16 range.
    auto model = convert_model("batchnorm_training_mode_f16.onnx");

    for (const auto& op : model->get_ordered_ops()) {
        if (std::string(op->get_type_name()) == "ReduceMean") {
            EXPECT_EQ(op->get_output_element_type(0), element::f32);
        }
    }

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::float16>({ov::float16(30000.f),
                                      ov::float16(30016.f),
                                      ov::float16(29984.f),
                                      ov::float16(30000.f),
                                      ov::float16(1.f),
                                      ov::float16(2.f),
                                      ov::float16(3.f),
                                      ov::float16(4.f)});                    // data {1, 2, 1, 4}
    test_case.add_input<ov::float16>({ov::float16(1.f), ov::float16(1.f)});  // scale
    test_case.add_input<ov::float16>({ov::float16(0.f), ov::float16(0.f)});  // bias
    test_case.add_input<float>({0.f, 0.f});                                  // mean
    test_case.add_input<float>({1.f, 1.f});                                  // var
    test_case.add_expected_output<ov::float16>(Shape{1, 2, 1, 4},
                                               {ov::float16(0.f),
                                                ov::float16(1.414f),
                                                ov::float16(-1.414f),
                                                ov::float16(0.f),
                                                ov::float16(-1.342f),
                                                ov::float16(-0.4473f),
                                                ov::float16(0.4473f),
                                                ov::float16(1.342f)});
    test_case.add_expected_output<float>(Shape{2}, {3000.f, 0.25f});  // running mean
    test_case.add_expected_output<float>(Shape{2}, {13.7f, 1.025f});  // running var
    test_case.run_with_tolerance_as_fp(0.01f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_relu) {
    // Simple ReLU test
    auto model = convert_model("relu.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1, -2, 0, 1, 2, 3});
    test_case.add_expected_output<float>({0, 0, 0, 1, 2, 3});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_relu_opset6) {
    auto model = convert_model("relu_opset6.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1, -2, 0, 1, 2, 3});
    test_case.add_expected_output<float>({0, 0, 0, 1, 2, 3});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_relu_opset13) {
    auto model = convert_model("relu_opset13.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::bfloat16>(
        {ov::bfloat16(-1), ov::bfloat16(-2), ov::bfloat16(0), ov::bfloat16(1), ov::bfloat16(2), ov::bfloat16(3)});
    test_case.add_expected_output<ov::bfloat16>(
        {ov::bfloat16(0), ov::bfloat16(0), ov::bfloat16(0), ov::bfloat16(1), ov::bfloat16(2), ov::bfloat16(3)});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_relu_opset14_int8) {
    auto model = convert_model("relu_opset14_int8.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int8_t>({-3, -1, 0, 1, 2, 5});
    test_case.add_expected_output<int8_t>({0, 0, 0, 1, 2, 5});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_relu_opset14_int16) {
    auto model = convert_model("relu_opset14_int16.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int16_t>({-300, -1, 0, 1, 200, 500});
    test_case.add_expected_output<int16_t>({0, 0, 0, 1, 200, 500});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_relu_opset14_int32) {
    auto model = convert_model("relu_opset14_int32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>({-100000, -1, 0, 1, 200000, 500000});
    test_case.add_expected_output<int32_t>({0, 0, 0, 1, 200000, 500000});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_relu_opset14_int64) {
    auto model = convert_model("relu_opset14_int64.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int64_t>({-1000000000LL, -1, 0, 1, 1000000000LL, 2000000000LL});
    test_case.add_expected_output<int64_t>({0, 0, 0, 1, 1000000000LL, 2000000000LL});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sum_opset1) {
    // Simple Sum test for opset1.
    auto model = convert_model("sum_opset1.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({3.f, 0.f, 2.f});
    test_case.add_input<float>({1.f, 3.f, 4.f});
    test_case.add_input<float>({2.f, 6.f, 6.f});
    test_case.add_expected_output<float>(Shape{3}, {6.f, 9.f, 12.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sum) {
    // Simple Sum test for opset8.
    auto model = convert_model("sum.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({3.f});
    test_case.add_input<float>({1.f, 3.f, 4.f});
    test_case.add_input<float>({2.f, 6.f, 6.f});
    test_case.add_expected_output<float>(Shape{3}, {6.f, 12.f, 13.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sum_one_input) {
    auto model = convert_model("sum_one_input.onnx");

    // input data shape (3, )
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({3.f, 0.f, 2.f});
    test_case.add_expected_output<float>({3.f, 0.f, 2.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_cum_sum_1d) {
    auto model = convert_model("cum_sum_1d.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f});
    test_case.add_expected_output<float>(Shape{3}, {1.f, 3.f, 6.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_cum_sum_2d_axis_input) {
    auto model = convert_model("cum_sum_2d_axis_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    test_case.add_expected_output<float>(Shape{2, 3}, {1.f, 3.f, 6.f, 4.f, 9.f, 15.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_cum_sum_2d_dynamic_axis_input) {
    auto model = convert_model("cum_sum_2d_dynamic_axis_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    test_case.add_input<std::int32_t>({1});
    test_case.add_expected_output<float>(Shape{2, 3}, {1.f, 3.f, 6.f, 4.f, 9.f, 15.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_cum_sum_2d_axis_input_1d) {
    auto model = convert_model("cum_sum_2d_axis_input_1d.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    test_case.add_expected_output<float>(Shape{2, 3}, {1.f, 3.f, 6.f, 4.f, 9.f, 15.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_cum_sum_2d_dynamic_axis_input_1d) {
    auto model = convert_model("cum_sum_2d_dynamic_axis_input_1d.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    test_case.add_input<std::int64_t>({0});
    test_case.add_expected_output<float>(Shape{2, 3}, {1.f, 2.f, 3.f, 5.f, 7.f, 9.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_cum_sum_3d_exclusive_reverse) {
    auto model = convert_model("cum_sum_3d_exclusive_reverse.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,  10.f, 11.f, 12.f,
                                13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 23.f, 24.f});
    test_case.add_expected_output<float>(Shape{2, 3, 4},
                                         {13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 23.f, 24.f,
                                          0.f,  0.f,  0.f,  0.f,  0.f,  0.f,  0.f,  0.f,  0.f,  0.f,  0.f,  0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_min_two_inputs_opset1) {
    auto model = convert_model("min_two_inputs_opset1.onnx");

    // input data shape (3, )
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 2.f, 1.f});
    test_case.add_input<float>({1.f, 4.f, 4.f});
    test_case.add_expected_output<float>({1.f, 2.f, 1.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_min_two_inputs) {
    auto model = convert_model("min_two_inputs.onnx");

    // input data shape (3, )
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({2.f});
    test_case.add_input<float>({1.f, 4.f, 4.f});
    test_case.add_expected_output<float>({1.f, 2.f, 2.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_opset1) {
    auto model = convert_model("max_opset1.onnx");

    // input data shape (3, )
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({3.f, 2.f, 1.f});
    test_case.add_input<float>({1.f, 4.f, 4.f});
    test_case.add_input<float>({2.f, 5.f, 3.f});

    test_case.add_expected_output<float>({3.f, 5.f, 4.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max) {
    auto model = convert_model("max.onnx");

    // input data shape (3, )
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 4.f, 4.f});
    test_case.add_input<float>({3.f});
    test_case.add_input<float>({2.f, 5.f, 3.f});

    test_case.add_expected_output<float>({3.f, 5.f, 4.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mean_opset1) {
    auto model = convert_model("mean_opset1.onnx");

    // input data shape (3, )
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({3.f, 0.f, 2.f});
    test_case.add_input<float>({1.f, 3.f, 4.f});
    test_case.add_input<float>({2.f, 6.f, 6.f});

    test_case.add_expected_output<float>({2.f, 3.f, 4.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mean) {
    auto model = convert_model("mean.onnx");

    // input data shape (3, )
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({3.f});
    test_case.add_input<float>({1.f, 2.f, 5.f});
    test_case.add_input<float>({2.f, 7.f, 7.f});

    test_case.add_expected_output<float>({2.f, 4.f, 5.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gemm_abc) {
    auto model = convert_model("gemm_abc.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 2>({{1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}, {13, 14, 15, 16, 17, 18}})
            .get_vector());

    inputs.emplace_back(ov::test::NDArray<float, 2>({{19, 20, 21, 22},
                                                     {23, 24, 25, 26},
                                                     {27, 28, 29, 30},
                                                     {31, 32, 33, 34},
                                                     {35, 36, 37, 38},
                                                     {39, 40, 41, 42}})
                            .get_vector());

    inputs.emplace_back(ov::test::NDArray<float, 2>({{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}).get_vector());

    auto expected_output =
        ov::test::NDArray<float, 2>({{340, 350.5, 361, 371.5}, {862, 890.5, 919, 947.5}, {1384, 1430.5, 1477, 1523.5}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_matmul) {
    auto model = convert_model("matmul.onnx");

    std::vector<std::vector<float>> inputs;

    inputs.emplace_back(ov::test::NDArray<float, 2>({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}}).get_vector());

    inputs.emplace_back(
        ov::test::NDArray<float, 2>({{13, 14, 15}, {16, 17, 18}, {19, 20, 21}, {22, 23, 24}}).get_vector());

    auto expected_output =
        ov::test::NDArray<float, 2>({{190, 200, 210}, {470, 496, 522}, {750, 792, 834}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_0D) {
    auto model = convert_model("softmax_0D.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>({1.0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_1D) {
    auto model = convert_model("softmax_1D.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.0, 0.0, 1.0});
    test_case.add_expected_output<float>({0.09003058f, 0.24472848f, 0.66524094f});
    test_case.run();
}
namespace {
// common input for all Softmax 3D test cases (Shape = {3,4,5})
// clang-format off
const std::vector<float> SOFTMAX_INPUT = {
    2.75793882f,  -0.50841322f, 0.82013929f,  -0.62409912f, -0.96136118f,
    0.21004745f,  1.38337255f,  1.19030397f,  2.0940445f,   -0.03551657f,
    -0.78686039f, 1.992782f,    0.04300319f,  -0.29230777f, -0.56797112f,
    -1.26732165f, -0.61935399f, 0.57670432f,  0.92844898f,  2.82469233f,

    0.98721677f,  -0.05100663f, -1.21178917f, -0.17530157f, 1.40051805f,
    -0.13259761f, -1.14313018f, 0.2673723f,   -0.87996154f, 1.29053106f,
    1.55f,        0.8396538f,   1.20729817f,  0.23727845f,  -0.89113606f,
    -1.70909842f, 0.26460363f,  -0.70566808f, 2.383518f,    1.07024615f,

    -1.21722605f, 0.82919357f,  0.55765697f,  0.12657686f,  0.63432172f,
    0.75425957f,  -2.43721014f, -1.24478184f, 2.65316853f,  1.19509542f,
    -0.95523998f, 0.5149006f,   -0.01151649f, 0.68327026f,  -0.4589638f,
    -0.46554745f, 0.21055324f,  0.39266729f,  2.05098086f,  1.83207919f};
}  // namespace
// clang-format on

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_0) {
    auto model = convert_model("softmax_axis_0.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(SOFTMAX_INPUT);

    // clang-format off
    test_case.add_expected_output<float>(
        Shape{3, 4, 5},
        {0.09683057f, 0.00369363f, 0.01394559f, 0.00329012f, 0.00234823f,
         0.00757665f, 0.02449322f, 0.02019284f, 0.04985249f, 0.00592694f,
         0.00279593f, 0.04505148f, 0.00641108f, 0.00458466f, 0.00348007f,
         0.00172928f, 0.00330577f, 0.01093237f, 0.01554086f, 0.10351497f,

         0.01648154f, 0.00583583f, 0.00182802f, 0.00515374f, 0.02491679f,
         0.00537859f, 0.00195794f, 0.00802367f, 0.00254737f, 0.0223216f,
         0.02893419f, 0.0142204f,  0.02053893f, 0.00778581f, 0.00251907f,
         0.00111174f, 0.00800149f, 0.0030324f,  0.06658917f, 0.0179084f,

         0.00181811f, 0.01407243f, 0.01072611f, 0.0069699f,  0.01158077f,
         0.01305647f, 0.00053677f, 0.0017687f,  0.08719896f, 0.02028982f,
         0.00236265f, 0.01027717f, 0.0060709f,  0.01216173f, 0.00388087f,
         0.00385541f, 0.00758048f, 0.00909469f, 0.04775123f, 0.03836337f});
    // clang-format on

    test_case.run(6);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_1) {
    auto model = convert_model("softmax_axis_1.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(SOFTMAX_INPUT);

    // clang-format off
    test_case.add_expected_output<float>(
        Shape{3, 4, 5},
        {0.22757064f, 0.00868076f, 0.03277484f, 0.00773243f, 0.0055188f,
         0.0178066f,  0.05756383f, 0.04745709f, 0.11716303f, 0.01392945f,
         0.00657097f, 0.10587974f, 0.01506727f, 0.01077484f, 0.00817884f,
         0.00406413f, 0.00776921f, 0.0256932f,  0.03652405f, 0.24328028f,

         0.06217413f, 0.02201481f, 0.00689594f, 0.01944171f, 0.09399488f,
         0.02028993f, 0.00738604f, 0.03026811f, 0.00960958f, 0.08420492f,
         0.10914991f, 0.05364435f, 0.07748005f, 0.02937079f, 0.0095028f,
         0.00419387f, 0.03018442f, 0.01143929f, 0.2511977f,  0.06755678f,

         0.00587593f, 0.04548053f, 0.0346656f,  0.02252594f, 0.03742775f,
         0.04219705f, 0.00173478f, 0.00571623f, 0.2818174f,  0.06557446f,
         0.00763582f, 0.03321466f, 0.01962049f, 0.03930537f, 0.01254255f,
         0.01246025f, 0.02449929f, 0.02939305f, 0.15432668f, 0.12398617f});
    // clang-format on

    test_case.run(4);
}

// axis=2 is the last dimension of the rank-3 input: the flatten/unflatten Reshape pair
// around Softmax is a no-op here, so it must be skipped (same optimization as opset 11/12).
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_2_no_reshape) {
    auto model = convert_model("softmax_axis_2.onnx");

    EXPECT_EQ(count_ops_of_type<op::v1::Reshape>(model), 0);
    EXPECT_EQ(count_ops_of_type<op::v8::Softmax>(model), 1);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_1_opset11) {
    // ONNX Softmax opset 11 (same semantics as opset 1-10) flattens the input to 2-D
    // [prod(d0..d_axis-1), prod(d_axis..d_rank-1)], applies softmax on the second axis and
    // restores the shape. Expected output equals the opset-6 (onnx_model_softmax_axis_1) result.
    auto model = convert_model("softmax_axis_1_opset11.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(SOFTMAX_INPUT);

    // clang-format off
    test_case.add_expected_output<float>(
        Shape{3, 4, 5},
        {0.22757064f, 0.00868076f, 0.03277484f, 0.00773243f, 0.0055188f,
         0.0178066f,  0.05756383f, 0.04745709f, 0.11716303f, 0.01392945f,
         0.00657097f, 0.10587974f, 0.01506727f, 0.01077484f, 0.00817884f,
         0.00406413f, 0.00776921f, 0.0256932f,  0.03652405f, 0.24328028f,

         0.06217413f, 0.02201481f, 0.00689594f, 0.01944171f, 0.09399488f,
         0.02028993f, 0.00738604f, 0.03026811f, 0.00960958f, 0.08420492f,
         0.10914991f, 0.05364435f, 0.07748005f, 0.02937079f, 0.0095028f,
         0.00419387f, 0.03018442f, 0.01143929f, 0.2511977f,  0.06755678f,

         0.00587593f, 0.04548053f, 0.0346656f,  0.02252594f, 0.03742775f,
         0.04219705f, 0.00173478f, 0.00571623f, 0.2818174f,  0.06557446f,
         0.00763582f, 0.03321466f, 0.01962049f, 0.03930537f, 0.01254255f,
         0.01246025f, 0.02449929f, 0.02939305f, 0.15432668f, 0.12398617f});
    // clang-format on

    test_case.run(4);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_1_opset12) {
    auto model = convert_model("softmax_axis_1_opset12.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(SOFTMAX_INPUT);

    // clang-format off
    test_case.add_expected_output<float>(
        Shape{3, 4, 5},
        {0.22757064f, 0.00868076f, 0.03277484f, 0.00773243f, 0.0055188f,
         0.0178066f,  0.05756383f, 0.04745709f, 0.11716303f, 0.01392945f,
         0.00657097f, 0.10587974f, 0.01506727f, 0.01077484f, 0.00817884f,
         0.00406413f, 0.00776921f, 0.0256932f,  0.03652405f, 0.24328028f,

         0.06217413f, 0.02201481f, 0.00689594f, 0.01944171f, 0.09399488f,
         0.02028993f, 0.00738604f, 0.03026811f, 0.00960958f, 0.08420492f,
         0.10914991f, 0.05364435f, 0.07748005f, 0.02937079f, 0.0095028f,
         0.00419387f, 0.03018442f, 0.01143929f, 0.2511977f,  0.06755678f,

         0.00587593f, 0.04548053f, 0.0346656f,  0.02252594f, 0.03742775f,
         0.04219705f, 0.00173478f, 0.00571623f, 0.2818174f,  0.06557446f,
         0.00763582f, 0.03321466f, 0.01962049f, 0.03930537f, 0.01254255f,
         0.01246025f, 0.02449929f, 0.02939305f, 0.15432668f, 0.12398617f});
    // clang-format on

    test_case.run(4);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_2_opset11) {
    // rank-4 input with axis not equal to the last dimension: the opset-11 flattening spans
    // prod(d_axis..d_rank-1) = 3 * 4 = 12 elements, not the single dimension 3.
    auto model = convert_model("softmax_axis_2_opset11.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off
    test_case.add_input<float>(
        Shape{2, 2, 3, 4},
        {1.749455f,  -0.286073f, -0.484565f, -2.653319f, -0.008285f, -0.319631f,
         -0.536629f, 0.315403f,  0.421051f,  -1.065603f, -0.886240f, -0.475733f,
         0.689682f,  0.561192f,  -1.305549f, -1.119475f, 0.736837f,  1.574634f,
         -0.031075f, -0.683447f, 1.095630f,  -0.309577f, 0.725752f,  1.549072f,
         0.630080f,  0.073493f,  0.732271f,  -0.642575f, -0.178093f, -0.573955f,
         -0.204375f, -0.486495f, -0.185775f, -0.380536f, 0.088978f,  0.063672f,
         0.296347f,  1.402771f,  -1.546863f, 1.295619f,  -0.237250f, -1.232346f,
         -0.172420f, 0.091838f,  1.067558f,  -1.061634f, 0.217348f,  0.117820f});
    // clang-format on

    // clang-format off
    test_case.add_expected_output<float>(
        Shape{2, 2, 3, 4},
        {0.41784897f, 0.05457588f, 0.04475038f, 0.00511586f, 0.07205142f, 0.05277481f,
         0.04248012f, 0.09959062f, 0.11068808f, 0.02502967f, 0.02994688f, 0.04514737f,
         0.08578264f, 0.07543916f, 0.01166491f, 0.01405052f, 0.08992461f, 0.20784001f,
         0.04172330f, 0.02172987f, 0.12873612f, 0.03158106f, 0.08893329f, 0.20259455f,
         0.15566795f, 0.08922295f, 0.17241704f, 0.04360057f, 0.06937678f, 0.04669748f,
         0.06757717f, 0.05096557f, 0.06884588f, 0.05666230f, 0.09061530f, 0.08835097f,
         0.07506169f, 0.22695102f, 0.01188290f, 0.20389034f, 0.04402305f, 0.01627479f,
         0.04697160f, 0.06117883f, 0.16231214f, 0.01930432f, 0.06936006f, 0.06278921f});
    // clang-format on

    test_case.run(4);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_negative_1_opset11) {
    auto model = convert_model("softmax_axis_negative_1_opset11.onnx");

    auto test_case = ov::test::TestCase(model);
    test_case.add_input<float>(SOFTMAX_INPUT);

    // clang-format off
    test_case.add_expected_output<float>(
        Shape{3, 4, 5},
        {0.80619484f, 0.03075256f, 0.1161086f,  0.027393f,   0.01955098f,
         0.07012683f, 0.22670066f, 0.18689778f, 0.4614171f,  0.05485764f,
         0.04486171f, 0.7228683f,  0.10286818f, 0.07356264f, 0.05583908f,
         0.01280724f, 0.02448298f, 0.08096659f, 0.11509769f, 0.76664555f,

         0.30399805f, 0.10764059f, 0.03371745f, 0.09505949f, 0.4595844f,
         0.13369875f, 0.04866969f, 0.19944906f, 0.0633215f,  0.554861f,
         0.39101103f, 0.19217177f, 0.27755913f, 0.10521588f, 0.03404216f,
         0.01150354f, 0.08279411f, 0.03137731f, 0.6890207f,  0.18530433f,

         0.0402528f,  0.31156224f, 0.23747502f, 0.15431291f, 0.25639707f,
         0.10627912f, 0.00436928f, 0.01439711f, 0.7097961f,  0.16515835f,
         0.06798343f, 0.29571748f, 0.17468554f, 0.34994435f, 0.11166911f,
         0.03615172f, 0.07108136f, 0.08527993f, 0.4477579f,  0.35972902f});
    // clang-format on

    test_case.run(6);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_negative_1_opset13) {
    auto model = convert_model("softmax_axis_negative_1_opset13.onnx");

    auto test_case = ov::test::TestCase(model);
    test_case.add_input<float>(SOFTMAX_INPUT);

    // clang-format off
    test_case.add_expected_output<float>(
        Shape{3, 4, 5},
        {0.80619484f, 0.03075256f, 0.1161086f,  0.027393f,   0.01955098f,
         0.07012683f, 0.22670066f, 0.18689778f, 0.4614171f,  0.05485764f,
         0.04486171f, 0.7228683f,  0.10286818f, 0.07356264f, 0.05583908f,
         0.01280724f, 0.02448298f, 0.08096659f, 0.11509769f, 0.76664555f,

         0.30399805f, 0.10764059f, 0.03371745f, 0.09505949f, 0.4595844f,
         0.13369875f, 0.04866969f, 0.19944906f, 0.0633215f,  0.554861f,
         0.39101103f, 0.19217177f, 0.27755913f, 0.10521588f, 0.03404216f,
         0.01150354f, 0.08279411f, 0.03137731f, 0.6890207f,  0.18530433f,

         0.0402528f,  0.31156224f, 0.23747502f, 0.15431291f, 0.25639707f,
         0.10627912f, 0.00436928f, 0.01439711f, 0.7097961f,  0.16515835f,
         0.06798343f, 0.29571748f, 0.17468554f, 0.34994435f, 0.11166911f,
         0.03615172f, 0.07108136f, 0.08527993f, 0.4477579f,  0.35972902f});
    // clang-format on

    test_case.run(6);
}

// opset 11/12 Softmax normally flattens to 2-D around a plain Softmax (2 Reshape nodes).
// When the (normalized) axis is already the last dimension, that flatten/unflatten is a no-op,
// so the translator should skip it and emit a plain Softmax directly (no Reshape at all).
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_negative_1_opset11_no_reshape) {
    auto model = convert_model("softmax_axis_negative_1_opset11.onnx");

    EXPECT_EQ(count_ops_of_type<op::v1::Reshape>(model), 0);
    EXPECT_EQ(count_ops_of_type<op::v8::Softmax>(model), 1);
}

// axis=2 on a rank-4 input is NOT the last dimension, so the flatten/unflatten Reshape pair
// around Softmax must still be present (this is the actual opset 11/12 spec behavior fixed by #37979).
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_axis_2_opset11_keeps_reshape) {
    auto model = convert_model("softmax_axis_2_opset11.onnx");

    EXPECT_EQ(count_ops_of_type<op::v1::Reshape>(model), 2);
    EXPECT_EQ(count_ops_of_type<op::v8::Softmax>(model), 1);
}

// Opsets 1-10 allow axis == rank (flattening boundary past the last dimension): for a rank-1
// input with axis omitted (defaults to 1, which equals the rank), this coerces to a [N, 1]
// matrix, so every row has a single element and softmax trivially produces all ones.
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softmax_1D_no_axis) {
    auto model = convert_model("softmax_1D_no_axis.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f});
    test_case.add_expected_output<float>(Shape{3}, {1.0f, 1.0f, 1.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sub) {
    auto model = convert_model("sub.onnx");

    Inputs inputs;
    inputs.emplace_back(ov::test::NDArray<float, 3>({{{1, 2, 3}}}).get_vector());

    inputs.emplace_back(ov::test::NDArray<float, 3>({{{4, 5, 7}}}).get_vector());

    auto expected_output = ov::test::NDArray<float, 3>({{{-3, -3, -4}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_div) {
    auto model = convert_model("div.onnx");

    Inputs inputs;
    inputs.emplace_back(ov::test::NDArray<float, 3>({{{1, 2, 3}}}).get_vector());
    inputs.emplace_back(ov::test::NDArray<float, 3>({{{1, 4, 12}}}).get_vector());

    auto expected_output = ov::test::NDArray<float, 3>({{{1, 0.5, 0.25}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_add_bcast) {
    auto model = convert_model("add_bcast.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    inputs.emplace_back(ov::test::NDArray<float, 1>({1, 2, 3, 4, 5}).get_vector());

    auto expected_output =
        ov::test::NDArray<float, 4>({{{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}},
                                      {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}},
                                      {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_nonmaxsuppression_center_point_box_format) {
    auto model = convert_model("nonmaxsuppression_center_point_box_format.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input(
        std::vector<float>({0.5f, 0.5f,  1.0f, 1.0f, 0.5f, 0.6f,  1.0f, 1.0f, 0.5f, 0.4f,   1.0f, 1.0f,
                            0.5f, 10.5f, 1.0f, 1.0f, 0.5f, 10.6f, 1.0f, 1.0f, 0.5f, 100.5f, 1.0f, 1.0f}));  // boxes
    test_case.add_input(std::vector<float>({0.9f, 0.75f, 0.6f, 0.95f, 0.5f, 0.3f}));                        // scores
    test_case.add_input(std::vector<int64_t>({3}));   // max_output_boxes_per_class
    test_case.add_input(std::vector<float>({0.5f}));  // iou_threshold
    test_case.add_input(std::vector<float>({0.0f}));  // score_threshold

    test_case.add_expected_output<int64_t>(Shape{3, 3}, {0, 0, 3, 0, 0, 0, 0, 0, 5});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_nonmaxsuppression_single_box) {
    auto model = convert_model("nonmaxsuppression_single_box.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input(std::vector<float>({0.0f, 0.0f, 1.0f, 1.0f}));  // boxes
    test_case.add_input(std::vector<float>({0.9f}));                    // scores
    test_case.add_input(std::vector<int64_t>({3}));                     // max_output_boxes_per_class
    test_case.add_input(std::vector<float>({0.5f}));                    // iou_threshold
    test_case.add_input(std::vector<float>({0.0f}));                    // score_threshold

    test_case.add_expected_output<int64_t>(Shape{1, 3}, {0, 0, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_nonmaxsuppression_v9_single_box) {
    auto model = convert_model("nonmaxsuppression_v9_single_box.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input(std::vector<float>({0.0f, 0.0f, 1.0f, 1.0f}));  // boxes
    test_case.add_input(std::vector<float>({0.9f}));                    // scores
    test_case.add_input(std::vector<int64_t>({3}));                     // max_output_boxes_per_class
    test_case.add_input(std::vector<float>({0.5f}));                    // iou_threshold
    test_case.add_input(std::vector<float>({0.0f}));                    // score_threshold

    test_case.add_expected_output<int64_t>(Shape{1, 3}, {0, 0, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, DISABLED_onnx_model_nonmaxsuppression_default_score_threshold) {  // issue 122120
    auto model = convert_model("nms_default_score_threshold.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input(
        Shape{1, 50, 4},
        std::vector<float>(
            {278.862060546875f,   453.5412902832031f,  295.09234619140625f, 470.2095031738281f,  225.9730682373047f,
             387.33990478515625f, 241.69297790527344f, 403.43377685546875f, 281.3062438964844f,  453.8412170410156f,
             298.6865539550781f,  470.9977111816406f,  216.9517364501953f,  450.6717529296875f,  232.95777893066406f,
             466.14276123046875f, 217.54473876953125f, 449.9130859375f,     233.97265625f,       466.1539306640625f,
             279.0079650878906f,  453.865234375f,      294.8210144042969f,  470.123046875f,      226.5626983642578f,
             388.5235290527344f,  242.2290496826172f,  404.2589416503906f,  216.49752807617188f, 450.7710876464844f,
             233.07443237304688f, 466.7010192871094f,  281.3638000488281f,  454.33892822265625f, 298.5252990722656f,
             471.1678466796875f,  217.3330841064453f,  451.484130859375f,   234.1898651123047f,  466.83148193359375f,
             187.2439727783203f,  466.8524475097656f,  208.7089385986328f,  489.7967224121094f,  257.8833923339844f,
             515.705322265625f,   280.8927917480469f,  539.775146484375f,   226.52525329589844f, 387.7011413574219f,
             241.6272430419922f,  403.7854919433594f,  187.38221740722656f, 466.5717468261719f,  209.05845642089844f,
             489.4494323730469f,  217.56448364257812f, 451.1393737792969f,  233.90216064453125f, 466.1475524902344f,
             279.45611572265625f, 454.00299072265625f, 296.16424560546875f, 471.84521484375f,    279.04486083984375f,
             453.9889221191406f,  295.2816162109375f,  470.4144592285156f,  187.18997192382812f, 466.4650573730469f,
             209.26266479492188f, 488.8149719238281f,  189.04197692871094f, 469.8923034667969f,  208.8195037841797f,
             491.5357971191406f,  216.47879028320312f, 450.1073303222656f,  233.21575927734375f, 466.9475402832031f,
             278.86163330078125f, 454.966552734375f,   296.38958740234375f, 471.9764404296875f,  259.4800720214844f,
             515.1390991210938f,  282.3655090332031f,  539.4806518554688f,  285.031494140625f,   389.0125427246094f,
             302.09747314453125f, 406.9799499511719f,  285.1270446777344f,  389.06890869140625f, 301.2108459472656f,
             405.7711181640625f,  188.17117309570312f, 467.71533203125f,    208.49929809570312f, 490.401611328125f,
             278.93292236328125f, 453.8080139160156f,  295.4295654296875f,  469.9015808105469f,  279.0393371582031f,
             454.2393798828125f,  296.3529357910156f,  471.6363525390625f,  187.29873657226562f, 467.9837951660156f,
             208.29107666015625f, 489.8014221191406f,  187.79478454589844f, 466.6510314941406f,  208.3644561767578f,
             490.2976989746094f,  188.4196014404297f,  468.3448486328125f,  209.06849670410156f, 491.94384765625f,
             281.4726867675781f,  454.0541687011719f,  298.2876892089844f,  470.2845764160156f,  225.8560333251953f,
             387.4819030761719f,  241.4767608642578f,  403.4317321777344f,  280.7021484375f,     455.43206787109375f,
             297.9931640625f,     471.99749755859375f, 226.0373077392578f,  387.4749450683594f,  241.48097229003906f,
             403.4716491699219f,  259.018310546875f,   515.3871459960938f,  281.7872314453125f,  540.0093383789062f,
             217.71246337890625f, 450.4556884765625f,  234.254150390625f,   467.68182373046875f, 257.5479736328125f,
             518.8912353515625f,  280.48260498046875f, 541.3863525390625f,  216.87359619140625f, 450.3395080566406f,
             232.39752197265625f, 465.5039367675781f,  258.2445068359375f,  515.2009887695312f,  280.29803466796875f,
             540.3602905273438f,  217.54478454589844f, 451.3944091796875f,  233.6602020263672f,  467.51971435546875f,
             258.30133056640625f, 515.2357788085938f,  280.1400146484375f,  541.3275756835938f,  217.05136108398438f,
             451.8975524902344f,  232.9573974609375f,  466.9907531738281f,  215.86386108398438f, 450.801025390625f,
             232.117919921875f,   466.3701171875f,     279.01593017578125f, 453.6647644042969f,  296.13372802734375f,
             471.4644470214844f,  280.1851806640625f,  454.41900634765625f, 296.481201171875f,   471.63104248046875f,
             259.1214904785156f,  516.8644409179688f,  281.7276306152344f,  541.0162963867188f,  285.2935485839844f,
             389.03515625f,       302.1134948730469f,  406.89373779296875f, 279.6715393066406f,  455.1846923828125f,
             296.6995544433594f,  471.5782470703125f,  258.1405029296875f,  518.9312744140625f,  281.019287109375f,
             541.5760498046875f,  187.80953979492188f, 466.8480224609375f,  208.54336547851562f, 489.9696044921875f}));
    test_case.add_input(
        Shape{1, 1, 50},
        std::vector<float>(
            {5.485373497009277f,  5.469169616699219f,  5.450349807739258f,  5.446445465087891f, 5.43833065032959f,
             5.407294273376465f,  5.3790669441223145f, 5.3575520515441895f, 5.348986625671387f, 5.309826850891113f,
             5.266261577606201f,  5.230800151824951f,  5.079848766326904f,  5.066829204559326f, 4.913329601287842f,
             4.895563125610352f,  4.8786115646362305f, 4.872953414916992f,  4.825906753540039f, 4.812736511230469f,
             4.761179447174072f,  4.657320022583008f,  4.640903949737549f,  4.63286828994751f,  4.600266933441162f,
             4.599870204925537f,  4.5536088943481445f, 4.521742820739746f,  4.465426445007324f, 4.4556074142456055f,
             4.451722621917725f,  4.416017055511475f,  4.410635471343994f,  4.403003215789795f, 4.387508392333984f,
             4.3634934425354f,    4.362300872802734f,  4.348748683929443f,  4.345107555389404f, 4.32416296005249f,
             4.3132781982421875f, 4.287333965301514f,  4.223401069641113f,  4.220005035400391f, 4.179988861083984f,
             4.099865436553955f,  4.097578048706055f,  4.075544357299805f,  4.0459885597229f}));

    test_case.add_expected_output<int64_t>(Shape{7, 3},
                                           {0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 10, 0, 0, 11, 0, 0, 22});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, reduce_log_sum_none_input) {
    auto model = convert_model("reduce_log_sum_none_input.onnx");

    // No runtime inputs needed - using model initializers
    Inputs inputs{};

    // output data shape: scalar
    auto expected_output = ov::test::NDArray<float, 4>({{{{0.7971231937408447}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum) {
    auto model = convert_model("reduce_log_sum.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{2.77258872f}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_18) {
    auto model = convert_model("reduce_log_sum_18.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{2.77258872f}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_18_axes_as_input) {
    auto model = convert_model("reduce_log_sum_18_axes_as_input.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 1, 4, 4}, {2, 1, 4, 2, 3, 1, 3, 2, 4, 2, 4, 2, 2, 2, 1, 4});
    test_case.add_input<int64_t>({3});

    test_case.add_expected_output(Shape{1, 1, 4, 1},
                                  std::vector<float>{2.19722458f, 2.19722458f, 2.48490665f, 2.19722458f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_exp) {
    auto model = convert_model("reduce_log_sum_exp.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{3.77258872f}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_exp_18) {
    auto model = convert_model("reduce_log_sum_exp_18.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (4)
    auto expected_output = ov::test::NDArray<float, 1>({2.38629f, 2.38629f, 2.38629f, 2.38629f}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run_with_tolerance_as_fp();
}

// Numerical stability tests for ReduceLogSumExp (issue #32839).
// The old naive implementation log(sum(exp(x))) overflows to Inf for inputs >= 89.
// The stable implementation k + log(sum(exp(x - k))) should produce correct finite results.

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_exp_large_values) {
    // Uses opset 1-12 model with keepdims=true, reducing all axes
    auto model = convert_model("reduce_log_sum_exp.onnx");

    // input data shape (1, 1, 4, 4) - all values 100.0, well above overflow threshold (~88.7)
    Inputs inputs{ov::test::NDArray<float, 4>(
                      {{{{100, 100, 100, 100}, {100, 100, 100, 100}, {100, 100, 100, 100}, {100, 100, 100, 100}}}})
                      .get_vector()};

    // Expected: 100 + log(16) = 100 + 2.77258872... = 102.77258872
    // Old naive implementation would produce Inf here
    auto expected_output = ov::test::NDArray<float, 4>({{{{102.77259f}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run_with_tolerance_as_fp();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_exp_18_large_values) {
    // Uses opset 18 model with keepdims=false, reducing non-trailing axes
    // This also tests the broadcasting fix for keepdims=false
    auto model = convert_model("reduce_log_sum_exp_18.onnx");

    // input data shape (1, 1, 4, 4) - all values 100.0
    Inputs inputs{ov::test::NDArray<float, 4>(
                      {{{{100, 100, 100, 100}, {100, 100, 100, 100}, {100, 100, 100, 100}, {100, 100, 100, 100}}}})
                      .get_vector()};

    // output data shape (4) - each element reduces 4 values along axis 2
    // Expected: 100 + log(4) = 100 + 1.38629... = 101.38629
    auto expected_output = ov::test::NDArray<float, 1>({101.38629f, 101.38629f, 101.38629f, 101.38629f}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run_with_tolerance_as_fp();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l1) {
    auto model = convert_model("reduce_l1.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l1_18) {
    auto model = convert_model("reduce_l1_18.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l1_18_axes_as_input) {
    auto model = convert_model("reduce_l1_18_axes_as_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 1, 4, 4}, {2, 1, 4, 2, 3, 1, 3, 2, 4, 2, 4, 2, 2, 2, 1, 4});
    test_case.add_input<int64_t>({3});

    test_case.add_expected_output(Shape{1, 1, 4, 1}, std::vector<float>{9, 9, 12, 9});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l1_18_axes_as_input_v2) {
    auto model = convert_model("reduce_l1_18_axis_as_input_v2.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 2, 3, 2}, {23, 41, 81, 61, 24, 45, 59, 24, 71, 91, 47, 35});
    test_case.add_input<int64_t>({1});

    test_case.add_expected_output(Shape{1, 1, 3, 2}, std::vector<float>{82, 65, 152, 152, 71, 80});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l1_13_axes_as_attribute) {
    auto model = convert_model("reduce_l1_13_axes_as_attribute.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 1, 4, 4}, {2, 1, 4, 2, 3, 1, 3, 2, 4, 2, 4, 2, 2, 2, 1, 4});

    test_case.add_expected_output(Shape{1, 1, 4, 1}, std::vector<float>{9, 9, 12, 9});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_13_axes_as_attribute) {
    auto model = convert_model("reduce_log_sum_13_axes_as_attribute.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 1, 4, 4}, {2, 1, 4, 2, 3, 1, 3, 2, 4, 2, 4, 2, 2, 2, 1, 4});

    test_case.add_expected_output(Shape{1, 1, 4, 1},
                                  std::vector<float>{2.19722458f, 2.19722458f, 2.48490665f, 2.19722458f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_log_sum_exp_13_axes_as_attribute) {
    auto model = convert_model("reduce_log_sum_exp_13_axes_as_attribute.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 1, 4, 4}, {2, 1, 4, 2, 3, 1, 3, 2, 4, 2, 4, 2, 2, 2, 1, 4});

    test_case.add_expected_output(Shape{1, 1, 4, 1},
                                  std::vector<float>{4.27797842f, 3.91757584f, 4.82007504f, 4.27797842f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l2) {
    auto model = convert_model("reduce_l2.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{4}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l2_11) {
    auto model = convert_model("reduce_l2_11.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{3, 3, 3, 3}, {3, 3, 3, 3}, {3, 3, 3, 3}, {3, 3, 3, 3}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{12}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l2_13) {
    auto model = convert_model("reduce_l2_13.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{4, 4, 4, 4}, {4, 4, 4, 4}, {4, 4, 4, 4}, {4, 4, 4, 4}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_l2_18) {
    auto model = convert_model("reduce_l2_18.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{5, 5, 5, 5}, {5, 5, 5, 5}, {5, 5, 5, 5}, {5, 5, 5, 5}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{20}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_max) {
    auto model = convert_model("reduce_max.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_max_18) {
    // TEMPLATE plugin has an issue with evaluation for u8 type
    if (std::string("${BACKEND_NAME}") == std::string("INTERPRETER")) {
        GTEST_SKIP();
    }

    auto model = convert_model("reduce_max_18.onnx");

    // input data shape (1, 1, 4, 4)
    std::vector<std::vector<uint8_t>> inputs{
        ov::test::NDArray<uint8_t, 4>({{{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}}}})
            .get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<uint8_t, 1>({13, 14, 15, 16}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_max_invalid_axes) {
    EXPECT_THROW(convert_model("reduce_max_invalid_axes.onnx"), ov::Exception);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_mean) {
    auto model = convert_model("reduce_mean.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{1}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(Shape{}, expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_mean_18) {
    auto model = convert_model("reduce_mean_18.onnx");

    // input data shape (1, 1, 4, 4)
    std::vector<std::vector<uint8_t>> inputs{
        ov::test::NDArray<uint8_t, 4>({{{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}}}})
            .get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<uint8_t, 1>({7, 8, 9, 10}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_min) {
    auto model = convert_model("reduce_min.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{1}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_prod) {
    auto model = convert_model("reduce_prod.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{1}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_prod_18) {
    // TEMPLATE plugin has an issue with evaluation for reduceprod, CVS-148827
    if (std::string("${BACKEND_NAME}") == std::string("INTERPRETER")) {
        GTEST_SKIP();
    }

    auto model = convert_model("reduce_prod_18.onnx");

    // input data shape (1, 1, 4, 4)
    std::vector<std::vector<uint8_t>> inputs{
        ov::test::NDArray<uint8_t, 4>({{{{1, 1, 1, 1}, {1, 2, 3, 4}, {1, 1, 1, 1}, {2, 2, 2, 2}}}}).get_vector()};

    // output data shape (4)
    auto expected_output = ov::test::NDArray<uint8_t, 1>({2, 4, 6, 8}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum) {
    auto model = convert_model("reduce_sum.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_dynamic_rank_input) {
    auto model = convert_model("reduce_sum_dynamic_rank_input.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        Shape{1, 1, 4, 4},
        {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {16.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_square) {
    auto model = convert_model("reduce_sum_square.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_square_13) {
    auto model = convert_model("reduce_sum_square_13.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_square_18) {
    auto model = convert_model("reduce_sum_square_18.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}}}).get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<float, 4>({{{{16}}}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_as_constant) {
    auto model = convert_model("reduce_sum_13_axes_as_constant.onnx");

    Inputs inputs{ov::test::NDArray<float, 4>({{{{1.0f, 1.0f, 1.0f, 1.0f},
                                                 {1.0f, 1.0f, 1.0f, 1.0f},
                                                 {1.0f, 1.0f, 1.0f, 1.0f},
                                                 {1.0f, 1.0f, 1.0f, 1.0f}}}})
                      .get_vector()};

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {16.0f});

    test_case.add_multiple_inputs(inputs);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_as_constant_single_axis) {
    auto model = convert_model("reduce_sum_13_axes_as_constant_single_axis.onnx");

    Inputs inputs{ov::test::NDArray<float, 3>({{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}}).get_vector()};

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_expected_output<float>(Shape{2, 1, 3}, {5.0f, 7.0f, 9.0f, 17.0f, 19.0f, 21.0f});

    test_case.add_multiple_inputs(inputs);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_as_constant_keepdims_off) {
    auto model = convert_model("reduce_sum_13_axes_as_constant_keepdims_off.onnx");

    // input data shape (1, 1, 4, 4)
    Inputs inputs{ov::test::NDArray<float, 4>({{{{1.0f, 1.0f, 1.0f, 1.0f},
                                                 {1.0f, 1.0f, 1.0f, 1.0f},
                                                 {1.0f, 1.0f, 1.0f, 1.0f},
                                                 {1.0f, 1.0f, 1.0f, 1.0f}}}})
                      .get_vector()};

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_expected_output<float>(Shape{}, {16.0f});

    test_case.add_multiple_inputs(inputs);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_as_input) {
    auto model = convert_model("reduce_sum_13_axes_as_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_input<int64_t>({1});

    test_case.add_expected_output<float>(Shape{2, 1}, {3.0f, 7.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_as_0_dim_input) {
    auto model = convert_model("reduce_sum_13_axes_as_0_dim_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});

    test_case.add_expected_output<float>(Shape{3, 2, 2},
                                         {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_empty_name) {
    // axes input given as "" means omitted, same as no axes input
    auto model = convert_model("reduce_sum_13_axes_empty_name.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {16.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_mean_18_axes_empty_name_with_noop) {
    // axes input given as "" with noop_with_empty_axes=1 returns the input unchanged
    auto model = convert_model("reduce_mean_18_axes_empty_name_with_noop.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f});

    test_case.add_expected_output<float>(
        Shape{1, 1, 4, 4},
        {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_input_dynamic) {
    auto model = convert_model("reduce_sum_13_input_dynamic.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int64_t>({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});

    test_case.add_expected_output<int64_t>(Shape{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {5});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_empty) {
    auto model = convert_model("reduce_sum_13_axes_empty.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {16.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_empty_dynamic_rank_input) {
    auto model = convert_model("reduce_sum_13_axes_empty_dynamic_rank_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        Shape{1, 1, 4, 4},
        {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {16.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_empty_with_noop) {
    auto model = convert_model("reduce_sum_13_axes_empty_with_noop.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    test_case.add_expected_output<float>(
        Shape{1, 1, 4, 4},
        {1.f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_sum_13_axes_empty_without_noop) {
    auto model = convert_model("reduce_sum_13_axes_empty_without_noop.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {16.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize10_asymertic_last_dim) {
    const auto model = convert_model("resize10_asymertic_last_dim.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(Shape{1, 1, 1, 19},
                                         {1.0f,
                                          1.0f,
                                          2.0f,
                                          2.0f,
                                          3.0f,
                                          3.0f,
                                          4.0f,
                                          4.0f,
                                          5.0f,
                                          5.0f,
                                          6.0f,
                                          6.0f,
                                          7.0f,
                                          7.0f,
                                          8.0f,
                                          8.0f,
                                          9.0f,
                                          9.0f,
                                          10.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize10_asymertic_dim_in_the_middle) {
    const auto model = convert_model("resize10_asymertic_dim_in_the_middle.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(Shape{1, 1, 19, 1},
                                         {1.0f,
                                          1.0f,
                                          2.0f,
                                          2.0f,
                                          3.0f,
                                          3.0f,
                                          4.0f,
                                          4.0f,
                                          5.0f,
                                          5.0f,
                                          6.0f,
                                          6.0f,
                                          7.0f,
                                          7.0f,
                                          8.0f,
                                          8.0f,
                                          9.0f,
                                          9.0f,
                                          10.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_empty_constant_as_input) {
    // this model contains a Constant node with an empty underlying tensor
    // this node is connected to the "roi" input of the Resize op but this input should be
    // ignored since the Resize coordinate_transformation_mode is set to asymmetric
    const auto model = convert_model("resize11_empty_constant_as_input.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f, 3.0f, 4.0f, 8.0f, 6.0f, 2.0f, 7.0f, 11.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 8},
        {1.0f, 1.5f, 2.0f, 2.5f,  3.0f,  3.0f,  3.0f,  3.0f,  2.5f, 3.25f, 4.0f, 4.75f, 5.5f,  5.5f,  5.5f,  5.5f,
         4.0f, 5.0f, 6.0f, 7.0f,  8.0f,  8.0f,  8.0f,  8.0f,  4.0f, 5.0f,  6.0f, 7.0f,  8.0f,  8.0f,  8.0f,  8.0f,

         6.0f, 5.0f, 4.0f, 3.0f,  2.0f,  2.0f,  2.0f,  2.0f,  6.5f, 6.5f,  6.5f, 6.5f,  6.5f,  6.5f,  6.5f,  6.5f,
         7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 11.0f, 11.0f, 11.0f, 7.0f, 8.0f,  9.0f, 10.0f, 11.0f, 11.0f, 11.0f, 11.0f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize10_down_scales_const_linear) {
    const auto model = convert_model("resize10_down_scales_const_linear.onnx");

    // Input data shape (1, 1, 2, 4)
    // Input const scales values {1.0, 1.0, 0.6, 0.6}
    // mode: linear

    Shape expected_output_shape{1, 1, 1, 2};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    test_case.add_expected_output<float>(expected_output_shape, {1.0f, 2.6666665f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize10_down_scales_const_nearest) {
    const auto model = convert_model("resize10_down_scales_const_nearest.onnx");

    // Input data shape (1, 1, 2, 4)
    // Input const scales values {1.0, 1.0, 0.6, 0.6}
    // mode: nearest

    Shape expected_output_shape{1, 1, 1, 2};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    test_case.add_expected_output<float>(expected_output_shape, {1.0, 3.0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize10_down_scales_const_nearest_f64) {
    const auto model = convert_model("resize10_down_scales_const_nearest_f64.onnx");

    // Input data shape (1, 1, 2, 4)
    // Input const scales values {1.0, 1.0, 0.6, 0.6}
    // mode: nearest
    // elem_type: 11 (double / f64)

    Shape expected_output_shape{1, 1, 1, 2};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<double>({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    test_case.add_expected_output<double>(expected_output_shape, {1.0, 3.0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize10_up_scales_const_linear) {
    const auto model = convert_model("resize10_up_scales_const_linear.onnx");

    // Input data shape (1, 1, 2, 2)
    // Input const scales values {1.0, 1.0, 2.0, 2.0}
    // mode: nearest

    Shape expected_output_shape{1, 1, 4, 4};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0, 2.0, 3.0, 4.0});
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0, 1.5, 2.0, 2.0, 2.0, 2.5, 3.0, 3.0, 3.0, 3.5, 4.0, 4.0, 3.0, 3.5, 4.0, 4.0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize10_up_scales_const_nearest) {
    const auto model = convert_model("resize10_up_scales_const_nearest.onnx");

    // Input data shape (1, 1, 2, 2)
    // Input const scales values {1.0, 1.0, 2.0, 3.0}
    // mode: linear

    Shape expected_output_shape{1, 1, 4, 6};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0, 2.0, 3.0, 4.0});
    test_case.add_expected_output<float>(expected_output_shape,
                                         {1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0,
                                          3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_down_scales_linear_asymmetric) {
    const auto model = convert_model("resize11_down_scales_linear_asymmetric.onnx");

    const Shape expected_output_shape{1, 1, 1, 2};
    auto test_case = ov::test::TestCase(model, s_device);
    const size_t input_size = 8;
    std::vector<float> input_data(input_size);
    std::iota(std::begin(input_data), std::end(input_data), 1.0f);
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(expected_output_shape, {1.0f, 2.66666651f});

    test_case.run_with_tolerance_as_fp();
}

// Test that Resize correctly handles negative axes (e.g. axes=[-2,-1] equivalent to axes=[2,3] for rank-4 input)
OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_negative_axes) {
    const auto model = convert_model("resize11_negative_axes.onnx");

    // Input shape [1,1,2,2], scales=[2.0,2.0] on axes [-2,-1] => output [1,1,4,4]
    const Shape expected_output_shape{1, 1, 4, 4};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f, 1.0f, 2.0f, 2.0f, 1.0f, 1.0f, 2.0f, 2.0f, 3.0f, 3.0f, 4.0f, 4.0f, 3.0f, 3.0f, 4.0f, 4.0f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_scales_nearest_asymmetric_floor_dynamic_sizes) {
    const auto model = convert_model("resize11_scales_nearest_asymmetric_floor_dynamic_scales.onnx");

    const Shape expected_output_shape{2, 1, 4, 1};
    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> input_data{1.0f, 3.0f, 4.0f, 8.0f, 6.0f, 2.0f, 7.0f, 11.0f};
    test_case.add_input<float>(input_data);
    test_case.add_input<float>(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});  // roi
    test_case.add_input<float>(std::vector<float>{1.0f, 1.0f, 2.0f, 0.5f});                          // scales
    test_case.add_expected_output<float>(expected_output_shape, {1.0f, 1.0f, 4.0f, 4.0f, 6.0f, 6.0f, 7.0f, 7.0f});

    test_case.run_with_tolerance_as_fp();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_scales_linear_asymmetric) {
    const auto model = convert_model("resize11_up_scales_linear_asymmetric.onnx");

    const Shape expected_output_shape{2, 1, 4, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f, 3.0f, 4.0f, 8.0f, 6.0f, 2.0f, 7.0f, 11.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f, 1.5f, 2.0f, 2.5f,  3.0f,  3.0f,  3.0f,  3.0f,  2.5f, 3.25f, 4.0f, 4.75f, 5.5f,  5.5f,  5.5f,  5.5f,
         4.0f, 5.0f, 6.0f, 7.0f,  8.0f,  8.0f,  8.0f,  8.0f,  4.0f, 5.0f,  6.0f, 7.0f,  8.0f,  8.0f,  8.0f,  8.0f,

         6.0f, 5.0f, 4.0f, 3.0f,  2.0f,  2.0f,  2.0f,  2.0f,  6.5f, 6.5f,  6.5f, 6.5f,  6.5f,  6.5f,  6.5f,  6.5f,
         7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 11.0f, 11.0f, 11.0f, 7.0f, 8.0f,  9.0f, 10.0f, 11.0f, 11.0f, 11.0f, 11.0f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_scales_nearest_asymmetric_floor) {
    const auto model = convert_model("resize11_scales_nearest_asymmetric_floor.onnx");

    const Shape expected_output_shape{2, 1, 4, 1};
    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> input_data{1.0f, 3.0f, 4.0f, 8.0f, 6.0f, 2.0f, 7.0f, 11.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(expected_output_shape, {1.0f, 1.0f, 4.0f, 4.0f, 6.0f, 6.0f, 7.0f, 7.0f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_scales_cubic_align_corners) {
    const auto model = convert_model("resize11_up_scales_cubic_align_corners.onnx");

    const Shape expected_output_shape{1, 1, 8, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {
            1.0f,         1.34110787f,  1.80029155f,  2.32944606f,  2.67055394f,  3.19970845f,  3.65889213f,
            4.0f,         2.36443149f,  2.70553936f,  3.16472303f,  3.69387755f,  4.03498542f,  4.56413994f,
            5.02332362f,  5.36443149f,  4.20116618f,  4.54227405f,  5.00145773f,  5.53061224f,  5.87172012f,
            6.40087464f,  6.86005831f,  7.20116618f,  6.31778426f,  6.65889213f,  7.1180758f,   7.64723032f,
            7.98833819f,  8.51749271f,  8.97667638f,  9.31778426f,  7.68221574f,  8.02332362f,  8.48250729f,
            9.01166181f,  9.35276968f,  9.8819242f,   10.34110787f, 10.68221574f, 9.79883382f,  10.13994169f,
            10.59912536f, 11.12827988f, 11.46938776f, 11.99854227f, 12.45772595f, 12.79883382f, 11.63556851f,
            11.97667638f, 12.43586006f, 12.96501458f, 13.30612245f, 13.83527697f, 14.29446064f, 14.6355685f,
            13.0f,        13.34110787f, 13.80029155f, 14.32944606f, 14.67055394f, 15.19970845f, 15.65889213f,
            16.0f,
        });
    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_scales_tf_half_pixel) {
    const auto model = convert_model("resize11_up_scales_tf_half_pixel.onnx");

    const Shape expected_output_shape{1, 1, 8, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.95703f, 2.43359f, 3.0625f,  3.46875f, 4.09766f, 4.57422f, 4.87109f, 4.80078f, 3.86328f, 4.33984f, 4.96875f,
         5.375f,   6.00391f, 6.48047f, 6.77734f, 6.70703f, 6.37891f, 6.85547f, 7.48438f, 7.89063f, 8.51953f, 8.99609f,
         9.29297f, 9.22266f, 8.00391f, 8.48047f, 9.10938f, 9.51563f, 10.1445f, 10.6211f, 10.918f,  10.8477f, 10.5195f,
         10.9961f, 11.625f,  12.0313f, 12.6602f, 13.1367f, 13.4336f, 13.3633f, 12.4258f, 12.9023f, 13.5313f, 13.9375f,
         14.5664f, 15.043f,  15.3398f, 15.2695f, 13.6133f, 14.0898f, 14.7188f, 15.125f,  15.7539f, 16.2305f, 16.5273f,
         16.457f,  13.332f,  13.8086f, 14.4375f, 14.8438f, 15.4727f, 15.9492f, 16.2461f, 16.1758f});
    test_case.run_with_tolerance_as_fp(2.0e-2f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_all_attributes_default) {
    const auto model = convert_model("resize11_up_sizes_all_attributes_default.onnx");

    const Shape expected_output_shape{1, 1, 7, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f, 2.0f, 3.0f, 4.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f,
         2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f,
         2.0f, 2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 4.0f, 3.0f, 3.0f,
         3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 4.0f, 3.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 4.0f});
    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_sizes_nearest_asymmetric_floor) {
    const auto model = convert_model("resize11_sizes_nearest_asymmetric_floor.onnx");

    const Shape expected_output_shape{2, 1, 4, 1};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f, 3.0f, 4.0f, 8.0f, 6.0f, 2.0f, 7.0f, 11.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(expected_output_shape, {1.0f, 1.0f, 4.0f, 4.0f, 6.0f, 6.0f, 7.0f, 7.0f});

    test_case.run_with_tolerance_as_fp();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_linear_asymmetric) {
    const auto model = convert_model("resize11_up_sizes_linear_asymmetric.onnx");

    const Shape expected_output_shape{2, 1, 4, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{2.0f, 4.0f, 1.0f, 3.0f, 7.0f, 8.0f, 9.0f, 6.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {2.0f, 2.5f,  3.0f, 3.5f,  4.0f, 4.0f, 4.0f, 4.0f, 1.5f, 2.0f,  2.5f, 3.0f,  3.5f, 3.5f, 3.5f, 3.5f,
         1.0f, 1.5f,  2.0f, 2.5f,  3.0f, 3.0f, 3.0f, 3.0f, 1.0f, 1.5f,  2.0f, 2.5f,  3.0f, 3.0f, 3.0f, 3.0f,
         7.0f, 7.25f, 7.5f, 7.75f, 8.0f, 8.0f, 8.0f, 8.0f, 8.0f, 7.75f, 7.5f, 7.25f, 7.0f, 7.0f, 7.0f, 7.0f,
         9.0f, 8.25f, 7.5f, 6.75f, 6.0f, 6.0f, 6.0f, 6.0f, 9.0f, 8.25f, 7.5f, 6.75f, 6.0f, 6.0f, 6.0f, 6.0f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_down_sizes_cubic_half_pixel) {
    const auto model = convert_model("resize11_down_sizes_cubic_half_pixel.onnx");

    const Shape expected_output_shape{1, 1, 3, 3};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.6307871f, 3.0046299f, 4.3784733f, 7.1261587f, 8.5f, 9.873844f, 12.621532f, 13.995373f, 15.369216f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_down_sizes_linear_pytorch_half_pixel) {
    const auto model = convert_model("resize11_down_sizes_linear_pytorch_half_pixel.onnx");

    const Shape expected_output_shape{1, 1, 3, 1};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(expected_output_shape, {1.666666f, 7.0f, 12.333333f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_cubic_half_pixel) {
    const auto model = convert_model("resize11_up_sizes_cubic_half_pixel.onnx");

    const Shape expected_output_shape{1, 1, 9, 10};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {0.45507922f,  0.64057922f,  0.97157922f,  1.42257922f,  1.90732922f,  2.22332922f,  2.70807922f,  3.15907922f,
         3.49007922f,  3.67557922f,  1.39437963f,  1.57987963f,  1.91087963f,  2.36187963f,  2.84662963f,  3.16262963f,
         3.64737963f,  4.09837963f,  4.42937963f,  4.61487963f,  2.95130693f,  3.13680693f,  3.46780693f,  3.91880693f,
         4.40355693f,  4.71955693f,  5.20430693f,  5.65530693f,  5.98630693f,  6.17180693f,  5.20525069f,  5.39075069f,
         5.72175069f,  6.17275069f,  6.65750069f,  6.97350069f,  7.45825069f,  7.90925069f,  8.24025069f,  8.42575069f,
         6.88975f,     7.07525f,     7.40625f,     7.85725f,     8.342f,       8.658f,       9.14275f,     9.59375f,
         9.92475f,     10.11025f,    8.57424931f,  8.75974931f,  9.09074931f,  9.54174931f,  10.02649931f, 10.34249931f,
         10.82724931f, 11.27824931f, 11.60924931f, 11.79474931f, 10.82819307f, 11.01369307f, 11.34469307f, 11.79569307f,
         12.28044307f, 12.59644307f, 13.08119307f, 13.53219307f, 13.86319307f, 14.04869307f, 12.38512037f, 12.57062037f,
         12.90162037f, 13.35262037f, 13.83737037f, 14.15337037f, 14.63812037f, 15.08912037f, 15.42012037f, 15.60562037f,
         13.32442078f, 13.50992078f, 13.84092078f, 14.29192078f, 14.77667078f, 15.09267078f, 15.57742078f, 16.02842078f,
         16.35942078f, 16.54492078f});
    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_cubic_half_pixel_dynamic_sizes) {
    const auto model = convert_model("resize11_up_sizes_cubic_half_pixel_dynamic_sizes.onnx");

    const Shape expected_output_shape{1, 1, 9, 10};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_input<float>(std::vector<float>{1, 1, 9, 10});  // sizes
    test_case.add_expected_output<float>(
        expected_output_shape,
        {0.45507922f,  0.64057922f,  0.97157922f,  1.42257922f,  1.90732922f,  2.22332922f,  2.70807922f,  3.15907922f,
         3.49007922f,  3.67557922f,  1.39437963f,  1.57987963f,  1.91087963f,  2.36187963f,  2.84662963f,  3.16262963f,
         3.64737963f,  4.09837963f,  4.42937963f,  4.61487963f,  2.95130693f,  3.13680693f,  3.46780693f,  3.91880693f,
         4.40355693f,  4.71955693f,  5.20430693f,  5.65530693f,  5.98630693f,  6.17180693f,  5.20525069f,  5.39075069f,
         5.72175069f,  6.17275069f,  6.65750069f,  6.97350069f,  7.45825069f,  7.90925069f,  8.24025069f,  8.42575069f,
         6.88975f,     7.07525f,     7.40625f,     7.85725f,     8.342f,       8.658f,       9.14275f,     9.59375f,
         9.92475f,     10.11025f,    8.57424931f,  8.75974931f,  9.09074931f,  9.54174931f,  10.02649931f, 10.34249931f,
         10.82724931f, 11.27824931f, 11.60924931f, 11.79474931f, 10.82819307f, 11.01369307f, 11.34469307f, 11.79569307f,
         12.28044307f, 12.59644307f, 13.08119307f, 13.53219307f, 13.86319307f, 14.04869307f, 12.38512037f, 12.57062037f,
         12.90162037f, 13.35262037f, 13.83737037f, 14.15337037f, 14.63812037f, 15.08912037f, 15.42012037f, 15.60562037f,
         13.32442078f, 13.50992078f, 13.84092078f, 14.29192078f, 14.77667078f, 15.09267078f, 15.57742078f, 16.02842078f,
         16.35942078f, 16.54492078f});
    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_nearest_round_prefer_floor_half_pixel) {
    const auto model = convert_model("resize11_up_sizes_nearest_round_prefer_floor_half_pixel.onnx");

    const Shape expected_output_shape{1, 1, 7, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f, 2.0f, 3.0f, 4.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f,
         2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f,
         2.0f, 2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 4.0f, 3.0f, 3.0f,
         3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 4.0f, 3.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 4.0f});
    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_nearest_prefer_ceil_asymmetric) {
    const auto model = convert_model("resize11_up_sizes_nearest_prefer_ceil_asymmetric.onnx");

    const Shape expected_output_shape{1, 1, 8, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {
            1.0f,  2.0f,  2.0f,  3.0f,  3.0f,  4.0f,  4.0f,  4.0f,  5.0f,  6.0f,  6.0f,  7.0f,  7.0f,
            8.0f,  8.0f,  8.0f,  5.0f,  6.0f,  6.0f,  7.0f,  7.0f,  8.0f,  8.0f,  8.0f,  9.0f,  10.0f,
            10.0f, 11.0f, 11.0f, 12.0f, 12.0f, 12.0f, 9.0f,  10.0f, 10.0f, 11.0f, 11.0f, 12.0f, 12.0f,
            12.0f, 13.0f, 14.0f, 14.0f, 15.0f, 15.0f, 16.0f, 16.0f, 16.0f, 13.0f, 14.0f, 14.0f, 15.0f,
            15.0f, 16.0f, 16.0f, 16.0f, 13.0f, 14.0f, 14.0f, 15.0f, 15.0f, 16.0f, 16.0f, 16.0f,
        });
    test_case.run_with_tolerance_as_fp(2.0e-2f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_nearest_ceil_half_pixel) {
    const auto model = convert_model("resize11_up_sizes_nearest_ceil_half_pixel.onnx");

    const Shape expected_output_shape{1, 1, 8, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f,  2.0f,  2.0f,  3.0f,  3.0f,  4.0f,  4.0f,  4.0f,  5.0f,  6.0f,  6.0f,  7.0f,  7.0f,
         8.0f,  8.0f,  8.0f,  5.0f,  6.0f,  6.0f,  7.0f,  7.0f,  8.0f,  8.0f,  8.0f,  9.0f,  10.0f,
         10.0f, 11.0f, 11.0f, 12.0f, 12.0f, 12.0f, 9.0f,  10.0f, 10.0f, 11.0f, 11.0f, 12.0f, 12.0f,
         12.0f, 13.0f, 14.0f, 14.0f, 15.0f, 15.0f, 16.0f, 16.0f, 16.0f, 13.0f, 14.0f, 14.0f, 15.0f,
         15.0f, 16.0f, 16.0f, 16.0f, 13.0f, 14.0f, 14.0f, 15.0f, 15.0f, 16.0f, 16.0f, 16.0f});
    test_case.run_with_tolerance_as_fp(2.0e-2f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_up_sizes_nearest_floor_align_corners) {
    const auto model = convert_model("resize11_up_sizes_nearest_floor_align_corners.onnx");

    const Shape expected_output_shape{1, 1, 8, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f, 1.0f, 1.0f, 2.0f,  2.0f,  3.0f,  3.0f,  4.0f,  1.0f,  1.0f,  1.0f,  2.0f,  2.0f,  3.0f,  3.0f,  4.0f,
         1.0f, 1.0f, 1.0f, 2.0f,  2.0f,  3.0f,  3.0f,  4.0f,  5.0f,  5.0f,  5.0f,  6.0f,  6.0f,  7.0f,  7.0f,  8.0f,
         5.0f, 5.0f, 5.0f, 6.0f,  6.0f,  7.0f,  7.0f,  8.0f,  9.0f,  9.0f,  9.0f,  10.0f, 10.0f, 11.0f, 11.0f, 12.0f,
         9.0f, 9.0f, 9.0f, 10.0f, 10.0f, 11.0f, 11.0f, 12.0f, 13.0f, 13.0f, 13.0f, 14.0f, 14.0f, 15.0f, 15.0f, 16.0f});
    test_case.run_with_tolerance_as_fp(2.0e-2f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize11_down_sizes_tf_half_pixel) {
    const auto model = convert_model("resize11_down_sizes_tf_half_pixel.onnx");

    const Shape expected_output_shape{1, 1, 3, 2};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.0f,
                                  2.0f,
                                  3.0f,
                                  4.0f,
                                  5.0f,
                                  6.0f,
                                  7.0f,
                                  8.0f,
                                  9.0f,
                                  10.0f,
                                  11.0f,
                                  12.0f,
                                  13.0f,
                                  14.0f,
                                  15.0f,
                                  16.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(expected_output_shape, {6.0f, 8.0f, 10.0f, 12.0f, 14.0f, 16.0f});
    test_case.run_with_tolerance_as_fp(2.0e-2f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize13_equal_sizes_3D_linear_params) {
    const auto model = convert_model("resize13_equal_sizes_3D_params.onnx");

    const Shape expected_output_shape{1, 8, 9};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{
        0.29985732f, 0.3252961f,  0.11366114f, 0.9315298f,  0.47235882f, 0.3571615f,  0.04605021f, 0.29799214f,
        0.8341256f,  0.10519959f, 0.300735f,   0.6292097f,  0.97832805f, 0.62884325f, 0.12432629f, 0.08092773f,
        0.5305715f,  0.09272648f, 0.7379461f,  0.4102088f,  0.7970999f,  0.1305438f,  0.7790289f,  0.72570837f,
        0.77850974f, 0.02760043f, 0.85330886f, 0.35184756f, 0.3510722f,  0.18521385f, 0.3399043f,  0.25860593f,
        0.5915895f,  0.01594686f, 0.54833883f, 0.9266603f,  0.55851257f, 0.8490857f,  0.4682112f,  0.551452f,
        0.7848713f,  0.12017566f, 0.24008171f, 0.13872865f, 0.7090255f,  0.9357899f,  0.4172489f,  0.10856992f,
        0.74415976f, 0.49013352f, 0.5125369f,  0.98959494f, 0.09645539f, 0.5718974f,  0.46022636f, 0.4032272f,
        0.37328756f, 0.42078483f, 0.68285966f, 0.15691188f, 0.6668625f,  0.04999063f, 0.3256703f,  0.9700244f,
        0.76924187f, 0.69528985f, 0.34477797f, 0.3095121f,  0.8352418f,  0.23829548f, 0.19672793f, 0.15877233f};
    test_case.add_input<float>(input_data);
    test_case.add_input<int64_t>(std::vector<int64_t>{1, 8, 9});  // sizes
    test_case.add_expected_output<float>(
        expected_output_shape,
        {0.29985732f, 0.3252961f,  0.11366114f, 0.9315298f,  0.47235882f, 0.3571615f,  0.04605021f, 0.29799214f,
         0.8341256f,  0.10519959f, 0.300735f,   0.6292097f,  0.97832805f, 0.62884325f, 0.12432629f, 0.08092773f,
         0.5305715f,  0.09272648f, 0.7379461f,  0.4102088f,  0.7970999f,  0.1305438f,  0.7790289f,  0.72570837f,
         0.77850974f, 0.02760043f, 0.85330886f, 0.35184756f, 0.3510722f,  0.18521385f, 0.3399043f,  0.25860593f,
         0.5915895f,  0.01594686f, 0.54833883f, 0.9266603f,  0.55851257f, 0.8490857f,  0.4682112f,  0.551452f,
         0.7848713f,  0.12017566f, 0.24008171f, 0.13872865f, 0.7090255f,  0.9357899f,  0.4172489f,  0.10856992f,
         0.74415976f, 0.49013352f, 0.5125369f,  0.98959494f, 0.09645539f, 0.5718974f,  0.46022636f, 0.4032272f,
         0.37328756f, 0.42078483f, 0.68285966f, 0.15691188f, 0.6668625f,  0.04999063f, 0.3256703f,  0.9700244f,
         0.76924187f, 0.69528985f, 0.34477797f, 0.3095121f,  0.8352418f,  0.23829548f, 0.19672793f, 0.15877233f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_resize13_downsample_sizes_3D_linear_params) {
    const auto model = convert_model("resize13_downsample_sizes_3D_params.onnx");

    const Shape expected_output_shape{1, 6, 7};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{
        0.5767846f,  0.35581085f, 0.24668953f, 0.9545147f,  0.7606464f,  0.705429f,   0.8132863f,  0.56191707f,
        0.72524476f, 0.5405465f,  0.7190639f,  0.12027929f, 0.97832054f, 0.7096664f,  0.9160756f,  0.6260389f,
        0.16307232f, 0.3839192f,  0.41188183f, 0.295265f,   0.37546593f, 0.9100228f,  0.4225918f,  0.87776357f,
        0.747742f,   0.44936505f, 0.91132724f, 0.3980546f,  0.7400141f,  0.8426097f,  0.21246035f, 0.78183395f,
        0.76318717f, 0.47106653f, 0.4124195f,  0.77141804f, 0.55951446f, 0.650487f,   0.20082834f, 0.6401097f,
        0.86262995f, 0.249077f,   0.469196f,   0.9600796f,  0.47439033f, 0.34698826f, 0.28442344f, 0.62101555f,
        0.00600956f, 0.8459579f,  0.17939363f, 0.27994925f, 0.29580343f, 0.39992756f, 0.29835626f, 0.26056352f,
        0.04981562f, 0.94394135f, 0.6154581f,  0.7322748f,  0.4933182f,  0.51235014f, 0.28404027f, 0.99321055f,
        0.11399073f, 0.12730141f, 0.94743377f, 0.4440488f,  0.4849618f,  0.6661992f,  0.8572858f,  0.3423282f};
    test_case.add_input<float>(input_data);
    test_case.add_input<int64_t>(std::vector<int64_t>{1, 6, 7});  // sizes
    test_case.add_expected_output<float>(
        expected_output_shape,
        {0.5486889f,  0.3346108f,  0.7490933f,  0.7521497f,  0.7524059f,  0.6182868f,  0.64365506f,
         0.4806356f,  0.3960394f,  0.745229f,   0.5661291f,  0.83691126f, 0.46936384f, 0.598851f,
         0.43829203f, 0.7082591f,  0.4533013f,  0.72196025f, 0.7065393f,  0.46083516f, 0.7409991f,
         0.53343385f, 0.45292634f, 0.4591216f,  0.85985124f, 0.29466072f, 0.6729188f,  0.51732105f,
         0.31550384f, 0.2994601f,  0.4351012f,  0.730708f,   0.43606266f, 0.39660117f, 0.35085434f,
         0.7718327f,  0.12811992f, 0.70900464f, 0.47261697f, 0.5579535f,  0.7301918f,  0.39935416f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape) {
    auto model = convert_model("shape.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({3, 4, 5});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_end_1) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_end_1.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({3});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_end_negative_1) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_end_negative_1.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({3, 4});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_start_1) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_start_1.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({4, 5});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_start_1_end_2) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_start_1_end_2.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({4});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_start_1_end_negative_1) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_start_1_end_negative_1.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({4});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_start_negative_1) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_start_negative_1.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({5});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_start_negative_2) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_start_negative_2.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({4, 5});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shape15_end_negative_2) {
    // shape 15 tests
    auto model = convert_model("shape_opset15_end_negative_2.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                     {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
            .get_vector());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<int64_t>({3});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_elu) {
    auto model = convert_model("elu.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{-9, -8, -7, -6, -5}, {-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>(
            {{{-1.999753180391830f, -1.999329074744190f, -1.998176236068890f, -1.995042495646670f, -1.986524106001830f},
              {-1.963368722222530f, -1.900425863264270f, -1.729329433526770f, -1.264241117657120f, 0},
              {1, 2, 3, 4, 5},
              {6, 7, 8, 9, 10}},
             {{-1.963368722222530f, -1.900425863264270f, -1.729329433526770f, -1.264241117657120f, 0},
              {1, 2, 3, 4, 5},
              {6, 7, 8, 9, 10},
              {11, 12, 13, 14, 15}},
             {{1, 1, 1, 1, 1},
              {-1.264241117657120f, -1.264241117657120f, -1.264241117657120f, -1.264241117657120f, -1.264241117657120f},
              {0, 0, 0, 0, 0},
              {2, 2, 2, 2, 2}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_leaky_relu) {
    auto model = convert_model("leaky_relu.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{-9, -8, -7, -6, -5}, {-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>(
            {{{-0.9f, -0.8f, -0.7f, -0.6f, -0.5f}, {-0.4f, -0.3f, -0.2f, -0.1f, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
             {{-0.4f, -0.3f, -0.2f, -0.1f, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
             {{1, 1, 1, 1, 1}, {-0.1f, -0.1f, -0.1f, -0.1f, -0.1f}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_nd) {
    auto model = convert_model("prelu.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{-9, -8, -7, -6, -5}, {-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector());

    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{1, 0, 1, 0, 1}, {0, 1, 0, 1, 0}, {1, 0, 1, 0, 1}, {0, 1, 0, 1, 0}},
                                     {{0, 1, 0, 1, 0}, {1, 0, 1, 0, 1}, {0, 1, 0, 1, 0}, {1, 0, 1, 0, 1}},
                                     {{1, 0, 1, 0, 1}, {0, 1, 0, 1, 0}, {1, 0, 1, 0, 1}, {0, 1, 0, 1, 0}}})
            .get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>({{{-9, 0, -7, 0, -5}, {0, -3, 0, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{0, -3, 0, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {0, -1, 0, -1, 0}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_batch_nd_elementwise) {
    auto model = convert_model("prelu_batch_nd.onnx");

    Inputs inputs;
    // Shape{2, 3, 4, 5}
    inputs.emplace_back(std::vector<float>{
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.});

    // Shape{2, 3, 4, 5}
    std::vector<float> slope(shape_size(Shape{2, 3, 4, 5}));
    std::iota(std::begin(slope), std::end(slope), 0.f);
    inputs.emplace_back(slope);

    // Shape{2, 3, 4, 5}
    auto expected_output = std::vector<float>{
        -0.,   -1.,   -2.,   -3.,   -4.,   -5.,   -6.,   -7.,   -8.,   -9.,   -10.,  -11.,  -12.,  -13.,  -14.,
        -15.,  -16.,  -17.,  -18.,  -19.,  -20.,  -21.,  -22.,  -23.,  -24.,  -25.,  -26.,  -27.,  -28.,  -29.,
        -30.,  -31.,  -32.,  -33.,  -34.,  -35.,  -36.,  -37.,  -38.,  -39.,  -40.,  -41.,  -42.,  -43.,  -44.,
        -45.,  -46.,  -47.,  -48.,  -49.,  -50.,  -51.,  -52.,  -53.,  -54.,  -55.,  -56.,  -57.,  -58.,  -59.,
        -60.,  -61.,  -62.,  -63.,  -64.,  -65.,  -66.,  -67.,  -68.,  -69.,  -70.,  -71.,  -72.,  -73.,  -74.,
        -75.,  -76.,  -77.,  -78.,  -79.,  -80.,  -81.,  -82.,  -83.,  -84.,  -85.,  -86.,  -87.,  -88.,  -89.,
        -90.,  -91.,  -92.,  -93.,  -94.,  -95.,  -96.,  -97.,  -98.,  -99.,  -100., -101., -102., -103., -104.,
        -105., -106., -107., -108., -109., -110., -111., -112., -113., -114., -115., -116., -117., -118., -119.};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_1d) {
    auto model = convert_model("prelu_1d.onnx");

    Inputs inputs;
    // Shape{2, 3, 4, 5}
    inputs.emplace_back(std::vector<float>{
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.});

    // Shape{5}
    inputs.emplace_back(std::vector<float>{0, 1, 2, 3, 4});

    // Shape{2, 3, 4, 5}
    auto expected_output = std::vector<float>{
        -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4.,
        -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4.,
        -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4.,
        -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4.,
        -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4.,
        -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4., -0., -1., -2., -3., -4.};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_1d_last_dim_bcast) {
    // Regression test for a 1-D slope whose length equals the channel dimension while the channel is not the
    // last dimension. ONNX uses unidirectional (numpy-style) broadcasting, so the slope must be aligned with the
    // last data dimension, matching onnxruntime and the ONNX reference evaluator (see GitHub issue #33371).
    auto model = convert_model("prelu_1d_last_dim_bcast.onnx");

    Inputs inputs;
    // Shape{1, 3, 2, 3}
    inputs.emplace_back(
        std::vector<float>{-1., -2., -3., 4., -5., 6., -7., -8., -9., -1., 2., -3., -4., -5., -6., 7., -8., -9.});

    // Shape{3}
    inputs.emplace_back(std::vector<float>{1., 2., 3.});

    // Shape{1, 3, 2, 3} - slope broadcast over the last dimension
    auto expected_output =
        std::vector<float>{-1., -4., -9., 4., -10., 6., -7., -16., -27., -1., 2., -9., -4., -10., -18., 7., -16., -27.};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_1d_last_dim_bcast_unknown_data_rank) {
    auto model = convert_model("prelu_1d_last_dim_bcast_unknown_data_rank.onnx");
    ASSERT_TRUE(model->get_parameters().at(0)->get_partial_shape().rank().is_dynamic());

    // Specialize only after conversion so the translator sees the unknown rank, but plugins compile static ranks.
    model->reshape({{"X", PartialShape{1, 3, 2, 3}}});
    ASSERT_TRUE(model->get_parameters().at(0)->get_partial_shape().rank().is_static());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 2, 3},
                               {-1., -2., -3., 4., -5., 6., -7., -8., -9., -1., 2., -3., -4., -5., -6., 7., -8., -9.});
    test_case.add_input<float>(Shape{3}, {1., 2., 3.});
    // The channel and trailing dimensions are both 3, but the slope must follow the trailing dimension.
    test_case.add_expected_output<float>(
        Shape{1, 3, 2, 3},
        {-1., -4., -9., 4., -10., 6., -7., -16., -27., -1., 2., -9., -4., -10., -18., 7., -16., -27.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_1d_last_dim_bcast_unknown_slope_rank) {
    auto model = convert_model("prelu_1d_last_dim_bcast_unknown_slope_rank.onnx");
    ASSERT_TRUE(model->get_parameters().at(1)->get_partial_shape().rank().is_dynamic());

    model->reshape({{"SLOPE", PartialShape{3}}});
    ASSERT_TRUE(model->get_parameters().at(1)->get_partial_shape().rank().is_static());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 2, 3},
                               {-1., -2., -3., 4., -5., 6., -7., -8., -9., -1., 2., -3., -4., -5., -6., 7., -8., -9.});
    test_case.add_input<float>(Shape{3}, {1., 2., 3.});
    test_case.add_expected_output<float>(
        Shape{1, 3, 2, 3},
        {-1., -4., -9., 4., -10., 6., -7., -16., -27., -1., 2., -9., -4., -10., -18., 7., -16., -27.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_1d_last_dim_bcast_slope_rank_changes_after_conversion) {
    auto model = convert_model("prelu_1d_last_dim_bcast.onnx");
    model->reshape({{"SLOPE", PartialShape{3, 1, 1}}});

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 2, 3},
                               {-1., -2., -3., 4., -5., 6., -7., -8., -9., -1., 2., -3., -4., -5., -6., 7., -8., -9.});
    test_case.add_input<float>(Shape{3, 1, 1}, {1., 2., 3.});
    // Preserve [channel, 1, 1] slope axes when padding to the data rank.
    test_case.add_expected_output<float>(
        Shape{1, 3, 2, 3},
        {-1., -2., -3., 4., -5., 6., -14., -16., -18., -2., 2., -6., -12., -15., -18., 7., -24., -27.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_reject_incompatible_static_slope) {
    ov::frontend::FrontEnd::Ptr frontend;
    auto input_model = load_model("prelu_1d_last_dim_bcast.onnx", &frontend);
    input_model->set_partial_shape(input_model->get_place_by_tensor_name("X"), PartialShape{1, 3, 2, 1});
    // Bidirectional broadcasting would expand the last data dimension from 1 to 3, which ONNX forbids.
    OV_EXPECT_THROW_HAS_SUBSTRING(frontend->convert(input_model), ov::Exception, "cannot be broadcasted");
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_reject_incompatible_specialized_slope) {
    auto model = convert_model("prelu_1d_last_dim_bcast_unknown_data_rank.onnx");
    OV_EXPECT_THROW_HAS_SUBSTRING(model->reshape({{"X", PartialShape{1, 3, 2, 1}}}),
                                  ov::Exception,
                                  "cannot be broadcasted");

    model = convert_model("prelu_1d_last_dim_bcast_unknown_slope_rank.onnx");
    OV_EXPECT_THROW_HAS_SUBSTRING(model->reshape({{"SLOPE", PartialShape{2}}}), ov::Exception, "cannot be broadcasted");
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_reject_incompatible_runtime_data_shape) {
    auto model = convert_model("prelu_1d_last_dim_bcast_unknown_data_rank.onnx");
    const Tensor data(element::f32, Shape{1, 3, 2, 1});
    const Tensor slope(element::f32, Shape{3});
    TensorVector outputs{Tensor(element::f32, data.get_shape())};
    // Evaluate without specializing the unknown rank: Broadcast must reject before PRelu can write its output.
    OV_EXPECT_THROW_HAS_SUBSTRING(model->evaluate(outputs, TensorVector{data, slope}),
                                  ov::Exception,
                                  "cannot be broadcasted");
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_reject_incompatible_runtime_slope_shape) {
    auto model = convert_model("prelu_1d_last_dim_bcast_unknown_slope_rank.onnx");
    const Tensor data(element::f32, Shape{1, 3, 2, 3});
    const Tensor slope(element::f32, Shape{2});
    TensorVector outputs{Tensor(element::f32, data.get_shape())};
    OV_EXPECT_THROW_HAS_SUBSTRING(model->evaluate(outputs, TensorVector{data, slope}),
                                  ov::Exception,
                                  "cannot be broadcasted");
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_compact_channel_constant) {
    auto model = convert_model("prelu_compact_channel_constant.onnx");
    ov::pass::ConstantFolding().run_on_model(model);
    const auto prelu = ov::as_type_ptr<op::v0::PRelu>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(prelu, nullptr);
    const auto constant = ov::as_type_ptr<op::v0::Constant>(prelu->get_input_node_shared_ptr(1));
    ASSERT_NE(constant, nullptr);
    EXPECT_EQ(constant->get_shape(), (Shape{64, 1, 1}));
    EXPECT_EQ(constant->get_byte_size(), 64 * sizeof(float));

    // The large activation shape above must not produce a large folded slope. Infer a smaller equivalent case.
    model->reshape({{"X", PartialShape{1, 64, 2, 2}}});
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(std::vector<float>(256, -2.f));
    test_case.add_expected_output<float>(std::vector<float>(256, -1.f));
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_compact_channel_runtime_slope) {
    ov::frontend::FrontEnd::Ptr frontend;
    auto input_model = load_model("prelu_1d_last_dim_bcast.onnx", &frontend);
    input_model->set_partial_shape(input_model->get_place_by_tensor_name("X"), PartialShape{1, 3, 2, 3});
    input_model->set_partial_shape(input_model->get_place_by_tensor_name("SLOPE"), PartialShape{3, 1, 1});
    auto model = frontend->convert(input_model);
    const auto prelu = ov::as_type_ptr<op::v0::PRelu>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(prelu, nullptr);
    EXPECT_EQ(prelu->get_input_shape(1), (Shape{3, 1, 1}));
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(std::vector<float>(18, -2.f));
    test_case.add_input<float>(std::vector<float>(3, 0.5f));
    test_case.add_expected_output<float>(std::vector<float>(18, -1.f));
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_1d_singleton_constant) {
    // Also instantiated for IE_GPU: its rank-1 lowering requires a single-element Constant slope.
    auto model = convert_model("prelu_1d_singleton_constant.onnx");
    ov::pass::ConstantFolding().run_on_model(model);
    const auto prelu = ov::as_type_ptr<op::v0::PRelu>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(prelu, nullptr);
    const auto constant = ov::as_type_ptr<op::v0::Constant>(prelu->get_input_node_shared_ptr(1));
    ASSERT_NE(constant, nullptr);
    EXPECT_EQ(constant->get_shape(), (Shape{1}));
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(std::vector<float>(24, -2.f));
    test_case.add_expected_output<float>(std::vector<float>(24, -1.f));
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_reject_incompatible_runtime_dimension) {
    ov::frontend::FrontEnd::Ptr frontend;
    auto input_model = load_model("prelu_1d_last_dim_bcast.onnx", &frontend);
    input_model->set_partial_shape(input_model->get_place_by_tensor_name("X"), PartialShape{1, 3, 2, -1});
    auto model = frontend->convert(input_model);
    const Tensor data(element::f32, Shape{1, 3, 2, 1});
    const Tensor slope(element::f32, Shape{3});
    TensorVector outputs{Tensor(element::f32, data.get_shape())};
    OV_EXPECT_THROW_HAS_SUBSTRING(model->evaluate(outputs, TensorVector{data, slope}),
                                  ov::Exception,
                                  "cannot be broadcasted");
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_1d_channel_bcast_opset6) {
    // Regression test for the legacy PRelu-1/6 broadcasting: a rank-1 slope whose length matches the channel
    // dimension is shared across channels (aligned with axis 1), which is the behavior of OpenVINO's v0::PRelu.
    // Unidirectional (numpy-style) broadcasting was only introduced in PRelu-7, so opset <= 6 models must keep the
    // per-channel semantics (mirrors the ONNX pytorch-converted test_PReLU_*d_multiparam models).
    auto model = convert_model("prelu_1d_channel_bcast_opset6.onnx");

    Inputs inputs;
    // Shape{2, 3, 4}
    inputs.emplace_back(std::vector<float>{-1., -2., -3., -4., 1.,  2.,  3.,  4.,  -5., -6., -7., -8.,
                                           -1., -1., -1., -1., -2., -2., -2., -2., -3., -3., -3., -3.});

    // Shape{3} - slope broadcast over the channel dimension (axis 1)
    inputs.emplace_back(std::vector<float>{0.5, 1.0, 2.0});

    // Shape{2, 3, 4}
    auto expected_output = std::vector<float>{-0.5, -1.0, -1.5, -2.0, 1.0,  2.0,  3.0,  4.0,  -10., -12., -14., -16.,
                                              -0.5, -0.5, -0.5, -0.5, -2.0, -2.0, -2.0, -2.0, -6.0, -6.0, -6.0, -6.0};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_prelu_C_1_1) {
    auto model = convert_model("prelu_c_1_1.onnx");

    Inputs inputs;
    // Shape{2, 3, 4, 5}
    inputs.emplace_back(std::vector<float>{
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.});

    // Shape{3, 1, 1}
    inputs.emplace_back(std::vector<float>{0, 1, 2});

    // Shape{2, 3, 4, 5}
    auto expected_output = std::vector<float>{
        -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2.,
        -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0., -0.,
        -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
        -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2.};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_selu) {
    auto model = convert_model("selu.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{-9, -8, -7, -6, -5}, {-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>(
            {{{-5.99925954117548f, -5.99798722423258f, -5.99452870820667f, -5.98512748694000f, -5.95957231800549f},
              {-5.89010616666759f, -5.70127758979282f, -5.18798830058032f, -3.79272335297135f, 0},
              {3, 6, 9, 12, 15},
              {18, 21, 24, 27, 30}},
             {{-5.89010616666759f, -5.70127758979282f, -5.18798830058032f, -3.79272335297135f, 0},
              {3, 6, 9, 12, 15},
              {18, 21, 24, 27, 30},
              {33, 36, 39, 42, 45}},
             {{3, 3, 3, 3, 3},
              {-3.79272335297135f, -3.79272335297135f, -3.79272335297135f, -3.79272335297135f, -3.79272335297135f},
              {0, 0, 0, 0, 0},
              {6, 6, 6, 6, 6}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sigmoid) {
    auto model = convert_model("sigmoid.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{-9, -8, -7, -6, -5}, {-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>(
            {{{0.00012339457598623f,
               0.00033535013046648f,
               0.00091105119440065f,
               0.00247262315663477f,
               0.00669285092428486f},
              {0.01798620996209160f, 0.04742587317756680f, 0.119202922022118f, 0.268941421369995f, 0.5f},
              {0.731058578630005f, 0.880797077977882f, 0.952574126822433f, 0.982013790037908f, 0.993307149075715f},
              {0.997527376843365f, 0.999088948805599f, 0.999664649869534f, 0.999876605424014f, 0.999954602131298f}},
             {{0.01798620996209160f, 0.04742587317756680f, 0.119202922022118f, 0.268941421369995f, 0.5f},
              {0.731058578630005f, 0.880797077977882f, 0.952574126822433f, 0.982013790037908f, 0.993307149075715f},
              {0.997527376843365f, 0.999088948805599f, 0.999664649869534f, 0.999876605424014f, 0.999954602131298f},
              {0.999983298578152f, 0.999993855825398f, 0.999997739675702f, 0.999999168471972f, 0.999999694097773f}},
             {{0.731058578630005f, 0.731058578630005f, 0.731058578630005f, 0.731058578630005f, 0.731058578630005f},
              {0.268941421369995f, 0.268941421369995f, 0.268941421369995f, 0.268941421369995f, 0.268941421369995f},
              {0.5f, 0.5f, 0.5f, 0.5f, 0.5f},
              {0.880797077977882f, 0.880797077977882f, 0.880797077977882f, 0.880797077977882f, 0.880797077977882f}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_tanh) {
    auto model = convert_model("tanh.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{-9, -8, -7, -6, -5}, {-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>(
            {{{-0.999999969540041f, -0.999999774929676f, -0.999998336943945f, -0.999987711650796f, -0.999909204262595f},
              {-0.999329299739067f, -0.995054753686731f, -0.964027580075817f, -0.761594155955765f, 0},
              {0.761594155955765f, 0.964027580075817f, 0.995054753686731f, 0.999329299739067f, 0.999909204262595f},
              {0.999987711650796f, 0.999998336943945f, 0.999999774929676f, 0.999999969540041f, 0.999999995877693f}},
             {{-0.999329299739067f, -0.995054753686731f, -0.964027580075817f, -0.761594155955765f, 0},
              {0.761594155955765f, 0.964027580075817f, 0.995054753686731f, 0.999329299739067f, 0.999909204262595f},
              {0.999987711650796f, 0.999998336943945f, 0.999999774929676f, 0.999999969540041f, 0.999999995877693f},
              {0.999999999442106f, 0.999999999924497f, 0.999999999989782f, 0.999999999998617f, 0.999999999999813f}},
             {{0.761594155955765f, 0.761594155955765f, 0.761594155955765f, 0.761594155955765f, 0.761594155955765f},
              {-0.761594155955765f, -0.761594155955765f, -0.761594155955765f, -0.761594155955765f, -0.761594155955765f},
              {0, 0, 0, 0, 0},
              {0.964027580075817f, 0.964027580075817f, 0.964027580075817f, 0.964027580075817f, 0.964027580075817f}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_thresholded_relu) {
    auto model = convert_model("thresholded_relu.onnx");

    Inputs inputs;
    inputs.emplace_back(
        ov::test::NDArray<float, 3>({{{-9, -8, -7, -6, -5}, {-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{-4, -3, -2, -1, 0}, {1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}, {0, 0, 0, 0, 0}, {2, 2, 2, 2, 2}}})
            .get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>({{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 3, 4, 5}, {6, 7, 8, 9, 10}},
                                     {{0, 0, 0, 0, 0}, {0, 0, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}},
                                     {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_matmul_vec_ten3d) {
    auto model = convert_model("matmul_vec_ten3d.onnx");

    Inputs inputs;
    inputs.emplace_back(std::vector<float>{0.f, 1.f});
    inputs.emplace_back(ov::test::NDArray<float, 3>{{{0.f}, {1.f}}, {{2.f}, {3.f}}, {{4.f}, {5.f}}}.get_vector());

    auto expected_output = ov::test::NDArray<float, 2>{{1.f}, {3.f}, {5.f}}.get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_activation_celu) {
    auto model = convert_model("activation_celu.onnx");

    // -1.0f, 0, 1.0f, 10.f,                    normal input values for activation
    // 100.0f, -100.0f, 1000.0f, -1000.0f,      input values that leads to exp() overflow
    // FLT_MIN, FLT_MIN / 16, -FLT_MIN / 16,    min, denorm, -denorm
    // FLT_MAX, -FLT_MAX,                       max, -max;
    Inputs inputs{std::vector<float>{-1.0f,
                                     0,
                                     1.0f,
                                     10.f,
                                     100.0f,
                                     -100.0f,
                                     1000.0f,
                                     -1000.0f,
                                     FLT_MIN,
                                     FLT_MIN / 16,
                                     -FLT_MIN / 16,
                                     FLT_MAX,
                                     -FLT_MAX}};

    const auto inf = std::numeric_limits<float>::infinity();
    // CPU flushes the -FLT_MIN / 16 result to zero and GPU Elu computes exp(x) - 1, which rounds to zero.
    const float denorm_result = (s_device == "CPU" || s_device == "GPU") ? 0.0f : -7.346839692639297e-40f;
    std::vector<float> output{-3.194527864456177f,
                              0.0f,
                              1.f,
                              10.f,
                              100.0f,
                              -inf,
                              1000.0f,
                              -inf,
                              1.175494350822288e-38f,
                              7.346839692639297e-40f,
                              denorm_result,
                              inf,
                              -inf};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softplus) {
    auto model = convert_model("softplus.onnx");

    // -1.0f, 0, 1.0f, 10.f,                    normal input values for activation
    // 100.0f, -100.0f, 1000.0f, -1000.0f,      input values that leads to exp() overflow
    // FLT_MIN, FLT_MIN / 16, -FLT_MIN / 16,    min, denorm, -denorm
    // FLT_MAX, -FLT_MAX,                       max, -max;
    Inputs inputs{std::vector<float>{-1.0f,
                                     0,
                                     1.0f,
                                     10.f,
                                     100.0f,
                                     -100.0f,
                                     1000.0f,
                                     -1000.0f,
                                     FLT_MIN,
                                     FLT_MIN / 16,
                                     -FLT_MIN / 16,
                                     FLT_MAX,
                                     -FLT_MAX}};

    const auto inf = std::numeric_limits<float>::infinity();
    std::vector<float> output{0.3132616579532623291f,
                              0.6931471824645996094f,
                              1.313261628150939941f,
                              10.0000457763671875f,
                              100.0f,
                              0.0f,
                              1000.0f,
                              0.0f,
                              0.6931471824645996094f,
                              0.6931471824645996094f,
                              0.6931471824645996094f,
                              inf,
                              0.0f};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softplus_infinity) {
    auto model = convert_model("softplus.onnx");

    std::vector<float> input(13, std::numeric_limits<float>::infinity());
    std::vector<float> expected_output(13, std::numeric_limits<float>::infinity());

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(input);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sum_opset8) {
    auto model = convert_model("sum_opset8.onnx");

    Inputs inputs;
    inputs.emplace_back(std::vector<float>{1.0f, 2.0f, 3.0f});
    inputs.emplace_back(ov::test::NDArray<float, 2>{{10.0f}, {20.0f}, {30.0f}}.get_vector());
    inputs.emplace_back(ov::test::NDArray<float, 3>{{{100.0f}}, {{200.0f}}, {{300.0f}}}.get_vector());

    auto expected_output =
        ov::test::NDArray<float, 3>{{{111.0f, 112.0f, 113.0f}, {121.0f, 122.0f, 123.0f}, {131.0f, 132.0f, 133.0f}},

                                    {{211.0f, 212.0f, 213.0f}, {221.0f, 222.0f, 223.0f}, {231.0f, 232.0f, 233.0f}},

                                    {{311.0f, 312.0f, 313.0f}, {321.0f, 322.0f, 323.0f}, {331.0f, 332.0f, 333.0f}}}
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_argmax_int32) {
    auto model = convert_model("argmax_int32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<std::int32_t>({3, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    test_case.add_expected_output<std::int64_t>({0, 1, 1, 1, 1, 1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_argmin_int32) {
    auto model = convert_model("argmin_int32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<std::int32_t>({2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    test_case.add_expected_output<std::int64_t>({0, 0, 0, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_argmax_float) {
    auto model = convert_model("argmax_float.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({4.f, 0.1f, 2.f, 4.f, -3.f, 1.f, -0.9f, 0.f, 1.f, 2.f, 3.f, 0.f});
    test_case.add_expected_output<std::int64_t>({0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_argmin_float) {
    auto model = convert_model("argmin_float.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0.1f, 0.1f, 2.f, 3.f, -3.f, 1.f, -0.9f, 0.f, 1.f, 2.f, 3.f, 0.f});
    test_case.add_expected_output<std::int64_t>({0, 1, 0, 2});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_argmax_select_last_index) {
    auto model = convert_model("argmax_select_last_index.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{4, 3}, {1.f, 1.f, 1.f, 0.5f, 3.f, 4.f, 0.5f, 1.f, 1.1f, 0.f, 3.f, 0.f});
    test_case.add_expected_output<std::int64_t>(Shape{1, 3}, {0, 3, 1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_argmin_select_last_index) {
    auto model = convert_model("argmin_select_last_index.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{4, 3}, {1.f, 1.f, 1.f, 2.f, 3.f, 4.f, 2.f, 1.f, 1.1f, 3.f, 3.f, 8.f});
    test_case.add_expected_output<std::int64_t>(Shape{4}, {2, 0, 1, 1});
    test_case.run();
}

namespace {
void run_hardmax_ties_test(const std::string& model_name, const std::string& device) {
    auto model = convert_model(model_name);

    auto test_case = ov::test::TestCase(model, device);
    // clang-format off
    test_case.add_input<float>(Shape{3, 20},
        {-1.f, -1.f, -0.f, -0.f, -0.f, -0.f, -0.f, -0.f, -1.f, -1.f, -2.f, -0.f, -2.f, -1.f, -1.f, -1.f, -2.f, -2.f, -0.f, -1.f,
         -0.f, -0.f, -0.f, -0.f, -1.f, -2.f, -0.f, -2.f, -1.f, -0.f, -0.f, -2.f, -1.f, -0.f, -0.f, -1.f, -0.f, -0.f, -0.f, -1.f,
         -0.f, -1.f, -1.f, -0.f, -2.f, -1.f, -1.f, -1.f, -1.f, -3.f, -0.f, -1.f, -0.f, -1.f, -0.f, -1.f, -1.f, -0.f, -1.f, -1.f});
    // clang-format on
    std::vector<float> expected(60, 0.f);
    expected[2] = 1.f;
    expected[20] = 1.f;
    expected[40] = 1.f;
    test_case.add_expected_output<float>(Shape{3, 20}, expected);
    test_case.run();
}
}  // namespace

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_hardmax_ties_opset11) {
    run_hardmax_ties_test("hardmax_ties_opset11.onnx", s_device);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_hardmax_ties_opset13) {
    run_hardmax_ties_test("hardmax_ties_opset13.onnx", s_device);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_top_k) {
    auto model = convert_model("top_k.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    test_case.add_expected_output<float>(Shape{3, 3}, {3, 2, 1, 7, 6, 5, 11, 10, 9});       // values
    test_case.add_expected_output<std::int64_t>(Shape{3, 3}, {3, 2, 1, 3, 2, 1, 3, 2, 1});  // indices
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_top_k_opset_10) {
    auto model = convert_model("top_k_opset_10.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    test_case.add_input<int64_t>({3});

    test_case.add_expected_output<float>(Shape{3, 3}, {3, 2, 1, 7, 6, 5, 11, 10, 9});       // values
    test_case.add_expected_output<std::int64_t>(Shape{3, 3}, {3, 2, 1, 3, 2, 1, 3, 2, 1});  // indices
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_top_k_opset_10_const_k) {
    auto model = convert_model("top_k_opset_10_const_k.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});

    test_case.add_expected_output<float>(Shape{3, 3}, {3, 2, 1, 7, 6, 5, 11, 10, 9});       // values
    test_case.add_expected_output<std::int64_t>(Shape{3, 3}, {3, 2, 1, 3, 2, 1, 3, 2, 1});  // indices
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_top_k_opset_11_const_k_smallest) {
    auto model = convert_model("top_k_opset_11_const_k_smallest.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0, 1, 2, 3, 4, 5, 6, 7, 11, 10, 9, 8});

    test_case.add_expected_output<float>(Shape{3, 3}, {0, 1, 2, 4, 5, 6, 8, 9, 10});        // values
    test_case.add_expected_output<std::int64_t>(Shape{3, 3}, {0, 1, 2, 0, 1, 2, 3, 2, 1});  // indices
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_top_k_opset_11_const_k_smallest_negative_axis) {
    auto model = convert_model("top_k_opset_11_const_k_smallest_negative_axis.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0, 1, 2, 3, 4, 5, 6, 7, 11, 10, 9, 8});

    test_case.add_expected_output<float>(Shape{3, 3}, {0, 1, 2, 4, 5, 6, 8, 9, 10});        // values
    test_case.add_expected_output<std::int64_t>(Shape{3, 3}, {0, 1, 2, 0, 1, 2, 3, 2, 1});  // indices
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_top_k_repeating_1D) {
    auto model = convert_model("top_k_repeating_1D.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>({1, 1, 2, 0, 2, 100});
    test_case.add_input<int64_t>({5});

    test_case.add_expected_output<int32_t>(Shape{5}, {100, 2, 2, 1, 1});
    test_case.add_expected_output<int64_t>(Shape{5}, {5, 2, 4, 0, 1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_top_k_repeating) {
    auto model = convert_model("top_k_repeating.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>(Shape{3, 6}, {100, 1, 1, 2, 0, 2, 1, 2, 3, 4, 5, 6, 100, 1, 1, 2, 0, 2});
    test_case.add_input<int64_t>({3});

    test_case.add_expected_output<int32_t>(Shape{3, 3}, {100, 2, 2, 6, 5, 4, 7, 2, 2});
    test_case.add_expected_output<int64_t>(Shape{3, 3}, {0, 3, 5, 5, 4, 3, 0, 2, 4});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_top_k_repeating_axis_0) {
    auto model = convert_model("top_k_repeating_axis_0.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>(Shape{3, 6}, {100, 1, 1, 2, 0, 2, 1, 2, 3, 4, 5, 6, 7, 1, 2, 0, 2, 1});
    test_case.add_input<int64_t>({2});

    test_case.add_expected_output<int32_t>(Shape{2, 6}, {100, 2, 3, 4, 5, 6, 7, 1, 2, 2, 2, 2});
    test_case.add_expected_output<int64_t>(Shape{2, 6}, {0, 1, 1, 1, 1, 1, 2, 0, 2, 0, 2, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_top_k_repeating_unsorted) {
    auto model = convert_model("top_k_repeating_unsorted.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>(Shape{3, 6}, {100, 1, 1, 2, 0, 2, 1, 2, 3, 4, 5, 6, 7, 1, 2, 0, 2, 1});
    test_case.add_input<int64_t>({3});

    test_case.add_expected_output<int32_t>(Shape{3, 3}, {1, 1, 0, 3, 2, 1, 1, 1, 0});
    test_case.add_expected_output<int64_t>(Shape{3, 3}, {2, 1, 4, 2, 1, 0, 5, 1, 3});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_acosh) {
    auto model = convert_model("acosh.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3}, {1.0f, 2.5f, 4.3f});
    test_case.add_expected_output<float>(Shape{1, 3}, {0.0f, 1.5667993f, 2.13795861f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_asinh) {
    auto model = convert_model("asinh.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3}, {-1.0f, 0.0f, 1.0f});
    test_case.add_expected_output<float>(Shape{1, 3}, {-0.88137358f, 0.0f, 0.88137358f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_atanh) {
    auto model = convert_model("atanh.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3}, {-0.9f, 0.0f, 0.9f});
    test_case.add_expected_output<float>(Shape{1, 3}, {-1.4722194f, 0.0f, 1.4722194f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sinh) {
    auto model = convert_model("sinh.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.0f, 0.0f, 1.0f});
    test_case.add_expected_output<float>({-1.1752012f, 0.f, 1.1752012f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_cosh) {
    auto model = convert_model("cosh.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-1.0f, 0.0f, 1.0f});
    test_case.add_expected_output<float>({1.54308069f, 1.f, 1.54308069f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sign) {
    auto model = convert_model("sign.onnx");

    Inputs inputs{std::vector<float>{-std::numeric_limits<float>::infinity(),
                                     -3.141592f,
                                     0.0f,
                                     2.71828f,
                                     std::numeric_limits<float>::infinity()}};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output<float>({-1.0f, -1.0f, 0.0f, 1.0f, 1.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_one_hot_with_axis) {
    auto model = convert_model("one_hot_axis.onnx");

    Inputs inputs{{1.0f, 9.0f, 2.0f, 4.0f}, {1.0f, 3.0f}};
    std::vector<float> expected_output{{1.0f, 1.0f, 3.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 3.0f,
                                        1.0f, 1.0f, 1.0f, 1.0f, 3.0f, 1.0f, 1.0f, 1.0f, 1.0f, 3.0f,
                                        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_one_hot_without_axis) {
    auto model = convert_model("one_hot_no_axis.onnx");

    std::vector<std::vector<std::int64_t>> inputs{{0, 7, 8}, {2, 5}};
    std::vector<std::int64_t> expected_output{5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                                              2, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 2, 2, 2};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_one_hot_negative_indices) {
    auto model = convert_model("one_hot_negative_indices.onnx");

    std::vector<std::vector<std::int64_t>> inputs{{0, -5, -4}};
    std::vector<std::int64_t> expected_output{5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                                              2, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 2, 2, 2};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_where) {
    auto model = convert_model("where.onnx");

    // conditions tensor - 3x3x3
    auto condition =
        std::vector<int>{{0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0}};

    // 1x3 tensor of "1"
    auto x1 = std::vector<int>{1, 1, 1};
    // 3x1 tensor of "2"
    auto x2 = std::vector<int>{2, 2, 2};

    std::vector<std::vector<int>> inputs;
    inputs.push_back(std::move(condition));
    inputs.push_back(std::move(x1));
    inputs.push_back(std::move(x2));

    // y = 3x3x3
    std::vector<int> expected_output{2, 1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 1, 2, 1, 2};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_erf) {
    const auto model = convert_model("erf.onnx");

    Inputs inputs;
    inputs.emplace_back(ov::test::NDArray<float, 2>{
        {-std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()},
        {-3.141592f, 0.0f},
        {0.5f, 1.0f}}.get_vector());

    const std::vector<float> expected_output =
        ov::test::NDArray<float, 2>{{-1.0f, 1.0f}, {-0.99999112f, 0.0f}, {0.52049988f, 0.84270079f}}.get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_erf_int32) {
    const auto model = convert_model("erf_int32.onnx");

    const std::vector<std::vector<int32_t>> inputs{
        {-std::numeric_limits<int32_t>::max(), -1, 0, 1, std::numeric_limits<int32_t>::max()}};

    const std::vector<int32_t> expected_output{-1, -1, 0, 1, 1};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shrink_float) {
    const auto model = convert_model("shrink_float.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-2.0f, -1.6f, -1.5f, -1.4f, -1.0f, 0.0f, 1.0f, 1.4f, 1.5f, 1.6f, 2.0f});
    test_case.add_expected_output<float>(Shape{11},
                                         {-1.5f, -1.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.1f, 1.5f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shrink_nonfinite) {
    const auto model = convert_model("shrink_float.onnx");
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-inf, -2.f, -1.5f, -1.f, 0.f, nan, 1.f, 1.5f, 2.f, inf, 3.f});
    test_case.add_expected_output<float>(Shape{11}, {-inf, -1.5f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.5f, inf, 2.5f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_shrink_int) {
    const auto model = convert_model("shrink_int.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int>({-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5});
    test_case.add_expected_output<int>(Shape{11}, {-4, -3, -2, -1, 0, 0, 0, 1, 2, 3, 4});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_lp_norm_p1) {
    const auto model = convert_model("lp_norm_p1.onnx");

    Shape data_shape{2, 3, 4};
    std::vector<float> data(shape_size(data_shape));
    std::iota(std::begin(data), std::end(data), 1.f);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(
        data_shape,
        {0.07142857f, 0.125f,  0.16666667f, 0.2f,        0.22727273f, 0.25f,   0.26923078f, 0.2857143f,
         0.3f,        0.3125f, 0.32352942f, 0.33333334f, 0.9285714f,  0.875f,  0.8333333f,  0.8f,
         0.77272725f, 0.75f,   0.7307692f,  0.71428573f, 0.7f,        0.6875f, 0.6764706f,  0.6666667f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_lp_norm_p2) {
    const auto model = convert_model("lp_norm_p2.onnx");

    Shape data_shape{2, 3, 4};
    std::vector<float> data(shape_size(data_shape));
    std::iota(std::begin(data), std::end(data), 1.f);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(
        data_shape,
        {0.0766965f,  0.14142136f, 0.19611613f, 0.24253564f, 0.28216633f, 0.31622776f, 0.34570536f, 0.37139067f,
         0.39391932f, 0.41380295f, 0.4314555f,  0.4472136f,  0.9970545f,  0.98994946f, 0.9805807f,  0.97014254f,
         0.9593655f,  0.9486833f,  0.9383431f,  0.9284767f,  0.91914505f, 0.9103665f,  0.9021342f,  0.8944272f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_lp_norm_default) {
    const auto model = convert_model("lp_norm_default.onnx");

    Shape data_shape{2, 3, 4};
    std::vector<float> data(shape_size(data_shape));
    std::iota(std::begin(data), std::end(data), 1.f);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(
        data_shape,
        {0.18257418f, 0.36514837f, 0.5477225f, 0.73029673f, 0.37904903f, 0.45485884f, 0.5306686f,  0.60647845f,
         0.42616236f, 0.47351375f, 0.5208651f, 0.5682165f,  0.4469492f,  0.48132992f, 0.51571065f, 0.5500913f,
         0.45862272f, 0.48560053f, 0.5125783f, 0.53955615f, 0.46609157f, 0.4882864f,  0.51048124f, 0.5326761f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_lp_norm_default_dynamic) {
    const auto model = convert_model("lp_norm_default_dynamic.onnx");

    Shape data_shape{2, 3, 4};
    std::vector<float> data(shape_size(data_shape));
    std::iota(std::begin(data), std::end(data), 1.f);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(data_shape, data);
    test_case.add_expected_output<float>(
        data_shape,
        {0.18257418f, 0.36514837f, 0.5477225f, 0.73029673f, 0.37904903f, 0.45485884f, 0.5306686f,  0.60647845f,
         0.42616236f, 0.47351375f, 0.5208651f, 0.5682165f,  0.4469492f,  0.48132992f, 0.51571065f, 0.5500913f,
         0.45862272f, 0.48560053f, 0.5125783f, 0.53955615f, 0.46609157f, 0.4882864f,  0.51048124f, 0.5326761f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_lp_norm_zero_norm) {
    // Ref: https://onnx.ai/onnx/operators/onnx__LpNormalization.html
    const auto model = convert_model("lp_norm_p2.onnx");

    const Shape data_shape{2, 3, 4};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(data_shape, {1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,  10.f, 0.f, 0.f,
                                            13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 0.f, 0.f});
    test_case.add_expected_output<float>(
        data_shape,
        {0.0766965f,  0.14142136f, 0.19611613f, 0.24253564f, 0.28216633f, 0.31622776f, 0.34570536f, 0.37139067f,
         0.39391932f, 0.41380295f, 0.0f,        0.0f,        0.9970545f,  0.98994946f, 0.9805807f,  0.97014254f,
         0.9593655f,  0.9486833f,  0.9383431f,  0.9284767f,  0.91914505f, 0.9103665f,  0.0f,        0.0f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_instance_normalization) {
    const auto model = convert_model("instance_norm.onnx");

    Shape data_shape{1, 2, 3, 4};
    std::vector<float> data(shape_size(data_shape));
    std::iota(std::begin(data), std::end(data), 1.f);

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(data);
    test_case.add_input<float>(std::vector<float>{2.134f, 3.256f});
    test_case.add_input<float>(std::vector<float>{0.765f, 1.055f});
    test_case.add_expected_output<float>(
        data_shape,
        {-2.6335807f,  -2.015657f, -1.3977331f, -0.77980936f, -0.16188562f, 0.45603812f, 1.0739619f,  1.6918856f,
         2.3098092f,   2.927733f,  3.5456567f,  4.1635804f,   -4.130463f,   -3.1876516f, -2.2448401f, -1.3020288f,
         -0.35921717f, 0.5835942f, 1.5264057f,  2.469217f,    3.4120288f,   4.35484f,    5.2976513f,  6.240463f});
    const size_t tolerance_bits = 3;
    test_case.run(tolerance_bits);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_instance_normalization_dynamic) {
    auto model = convert_model("instance_norm_dynamic.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{1.f, 2.f, 3.f};
    test_case.add_input<float>(Shape{1, 3, 1, 1}, input_data);
    test_case.add_expected_output<float>(Shape{1, 3, 1, 1},
                                         {0.3341970741748809814f, 0.3321160078048706055f, 0.3407136797904968262f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_eye_like) {
    const auto model = convert_model("eye_like.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{3, 4}, {5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f});
    test_case.add_expected_output<float>(Shape{3, 4}, {0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reverse_sequence_0_batch_1) {
    const auto model = convert_model("reverse_sequence_time_0_batch_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({0.f, 4.f, 8.f, 12.f, 1.f, 5.f, 9.f, 13.f, 2.f, 6.f, 10.f, 14.f, 3.f, 7.f, 11.f, 15.f});
    test_case.add_input<int>({4, 3, 2, 1});
    test_case.add_expected_output<float>(
        Shape{4, 4},
        {3.f, 6.f, 9.f, 12.f, 2.f, 5.f, 8.f, 13.f, 1.f, 4.f, 10.f, 14.f, 0.f, 7.f, 11.f, 15.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reverse_sequence_1_batch_0) {
    const auto model = convert_model("reverse_sequence_time_1_batch_0.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f});
    test_case.add_input<int>({1, 2, 3, 4});
    test_case.add_expected_output<float>(
        Shape{4, 4},
        {0.f, 1.f, 2.f, 3.f, 5.f, 4.f, 6.f, 7.f, 10.f, 9.f, 8.f, 11.f, 15.f, 14.f, 13.f, 12.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reverse_sequence_incorrect_batch_axis) {
    EXPECT_THROW(convert_model("reverse_sequence_incorrect_batch_axis.onnx"), ov::Exception)
        << "ReverseSequence batch_axis attribute can only equal 0 or 1. Value of '2' is not "
           "accepted.";
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reverse_sequence_incorrect_time_axis) {
    EXPECT_THROW(convert_model("reverse_sequence_incorrect_time_axis.onnx"), ov::Exception)
        << "ReverseSequence time_axis attribute can only equal 0 or 1. Value of '2' is not "
           "accepted.";
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reverse_sequence_time_and_batch_axis_equal) {
    EXPECT_THROW(convert_model("reverse_sequence_time_and_batch_axis_equal.onnx"), ov::Exception)
        << "ReverseSequence 'time_axis' and 'batch_axis' can't be equal.";
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_matmul_float_type) {
    auto model = convert_model("matmul_float.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(std::vector<float>{0, 1, 2, 3, 4, 5});
    test_case.add_input<float>(std::vector<float>{0, 1});
    test_case.add_expected_output<float>(Shape{3, 1}, std::vector<float>{1, 3, 5});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_sign) {
    const auto model = convert_model("mod_sign.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({-4, 7, 5, 4, -7, 8});
    test_case.add_input<int32_t>({2, -3, 8, -2, 3, 5});
    test_case.add_expected_output<int32_t>(Shape{6}, {0, -2, 5, 0, 2, 3});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_sign_i64) {
    const auto model = convert_model("mod_sign_i64.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>({-4, 7, 5, 4, -7, 8});
    test_case.add_input<int64_t>({2, -3, 8, -2, 3, 5});
    test_case.add_expected_output<int64_t>(Shape{6}, {0, -2, 5, 0, 2, 3});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_sign_broadcast) {
    const auto model = convert_model("mod_sign_broadcast.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({-8, 3, 4, 9, -17, 1});
    test_case.add_input<int32_t>({3});
    test_case.add_expected_output<int32_t>(Shape{6}, {1, 0, 1, 0, 1, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_sign_f32) {
    try {
        const auto model = convert_model("mod_sign_f32.onnx");
        FAIL() << "Expected exception was not thrown";
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(
            e.what(),
            std::string("If the input type is floating point, then `fmod` attribute must be set to 1."));
    } catch (...) {
        FAIL() << "Expected ov::Exception was not thrown";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_sign_fmod) {
    const auto model = convert_model("mod_sign_fmod.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({-8, 3, 4, 9, -17, 1});
    test_case.add_input<int32_t>({22, -13, 8, -3, 7, 2});
    test_case.add_expected_output<int32_t>(Shape{6}, {-8, 3, 4, 0, -3, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_sign_fmod_broadcast) {
    const auto model = convert_model("mod_sign_fmod_broadcast.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({-8, 3, 4, 9, -17, 1});
    test_case.add_input<int32_t>({3});
    test_case.add_expected_output<int32_t>(Shape{6}, {-2, 0, 1, 0, -2, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_sign_fmod_f32) {
    const auto model = convert_model("mod_sign_fmod_f32.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({-4.3f, 7.2f, 5.0f, 4.3f, -7.2f, 8.0f});
    test_case.add_input<float>({2.1f, -3.4f, 8.0f, -2.1f, 3.4f, 5.0f});
    test_case.add_expected_output<float>(Shape{6}, {-0.10000038f, 0.39999962f, 5.f, 0.10000038f, -0.39999962f, 3.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mod_incorrect_fmod) {
    try {
        const auto model = convert_model("mod_incorrect_fmod.onnx");
        FAIL() << "Expected exception was not thrown";
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(e.what(), std::string("Unsupported value of 'fmod' attribute (should be: 0 or 1)"));
    } catch (...) {
        FAIL() << "Expected ov::Exception was not thrown";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatterND_param_i64_indices) {
    const auto model = convert_model("scatter_nd_param_i64_indices.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_input<int64_t>({4, 3, 1, 7});
    test_case.add_input<float>({9.f, 10.f, 11.f, 12.f});
    test_case.add_expected_output<float>(Shape{8}, {1.f, 11.f, 3.f, 10.f, 9.f, 6.f, 7.f, 12.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatterND_const_i32_indices) {
    const auto model = convert_model("scatter_nd_const_i32_indices.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_input<float>({9.f, 10.f, 11.f, 12.f});
    test_case.add_expected_output<float>(Shape{8}, {1.f, 11.f, 3.f, 10.f, 9.f, 6.f, 7.f, 12.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatterND_opset16_reduction_none) {
    const auto model = convert_model("scatter_nd_opset16_reduction_none.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_input<int64_t>({4, 3, 1, 7});
    test_case.add_input<float>({9.f, 10.f, 11.f, 12.f});
    test_case.add_expected_output<float>(Shape{8}, {1.f, 11.f, 3.f, 10.f, 9.f, 6.f, 7.f, 12.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatterND_opset16_reduction_add) {
    const auto model = convert_model("scatter_nd_opset16_reduction_add.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // Duplicate indices (1 appears twice) exercise the `add` reduction:
    // updates 10 and 12 both target index 1, so result[1] = 2 + 10 + 12 = 24.
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_input<int64_t>({4, 1, 1, 7});
    test_case.add_input<float>({9.f, 10.f, 12.f, 11.f});
    test_case.add_expected_output<float>(Shape{8}, {1.f, 24.f, 3.f, 4.f, 14.f, 6.f, 7.f, 19.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_float_1D) {
    const auto model = convert_model("gather_float_1D.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off
    test_case.add_input<float>(Shape{3},
        {   5, 6, 7 });
    test_case.add_input<int64_t>(Shape{2, 2},
        {   0, 1,
            1, 2    });
    test_case.add_expected_output<float>(Shape{2, 2},
        {   5, 6,
            6, 7    });
    // clang-format on

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_int32_3D_axis_1) {
    const auto model = convert_model("gather_int32_3D_axis_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off
    test_case.add_input<int32_t>(Shape{2, 2, 2},
        {   1, 2,
            3, 4,

            5, 6,
            7, 8    });
    test_case.add_input<int32_t>(Shape{4, 1},
        {   0,
            1,
            1,
            0       });
    test_case.add_expected_output<int32_t>(Shape{2, 4, 1, 2},
        {   1, 2,
            3, 4,
            3, 4,
            1, 2,

            5, 6,
            7, 8,
            7, 8,
            5, 6     });
    // clang-format on

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_int8_3D_axis_neg_1) {
    const auto model = convert_model("gather_int8_3D_axis_neg_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off
    test_case.add_input<int8_t>(Shape{2, 2, 2},
        {   1, 2,
            3, 4,

            5, 6,
            7, 8            });
    test_case.add_input<int32_t>(Shape{4, 1},
        {   0, 1, 1, 0      });
    test_case.add_expected_output<int8_t>(Shape{2, 2, 4, 1},
        {   1, 2, 2, 1,
            3, 4, 4, 3,

            5, 6, 6, 5,
            7, 8, 8, 7      });
    // clang-format on

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_float_2D_neg_indices) {
    const auto model = convert_model("gather_float_2D_axis_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off
    test_case.add_input<float>(Shape{3, 3},
        {   0.0f, 0.1f, 0.2f,
            1.0f, 1.1f, 1.2f,
            2.0f, 2.1f, 2.2f   });
    test_case.add_input<int64_t>(Shape{2, 2},
        {   -1, -2,
            -3, -2      });
    test_case.add_expected_output<float>(Shape{3, 2, 2},
        {
            0.2f, 0.1f,
            0.0f, 0.1f,

            1.2f, 1.1f,
            1.0f, 1.1f,

            2.2f, 2.1f,
            2.0f, 2.1f    });
    // clang-format on

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_elements_float_1D) {
    const auto model = convert_model("gather_elements_float_1D.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3}, {1, 2, 3});
    test_case.add_input<int64_t>(Shape{1}, {1});
    test_case.add_expected_output<float>(Shape{1}, {2});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_elements_int8_axis_1) {
    const auto model = convert_model("gather_elements_int8_axis_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int8_t>(Shape{2, 2}, {1, 2, 3, 4});
    test_case.add_input<int32_t>(Shape{2, 2}, {0, 0, 1, 0});
    test_case.add_expected_output<int8_t>(Shape{2, 2}, {1, 1, 4, 3});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_elements_int32_axis_0) {
    const auto model = convert_model("gather_elements_int32_axis_0.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>(Shape{3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    test_case.add_input<int64_t>(Shape{2, 3}, {1, 2, 0, 2, 0, 0});
    test_case.add_expected_output<int32_t>(Shape{2, 3}, {4, 8, 3, 7, 2, 3});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_elements_float_negative_axis) {
    const auto model = convert_model("gather_elements_float_negative_axis.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{2, 2}, {1, 2, 3, 4});
    test_case.add_input<int64_t>(Shape{2, 2}, {1, 1, 1, 0});
    test_case.add_expected_output<float>(Shape{2, 2}, {2, 2, 4, 3});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gather_elements_float_3D_axis_2) {
    const auto model = convert_model("gather_elements_float_3D_axis_2.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    test_case.add_input<int64_t>(Shape{2, 2, 1}, {0, 1, 0, 1});
    test_case.add_expected_output<float>(Shape{2, 2, 1}, {1, 4, 5, 8});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gatherND_int32) {
    const auto model = convert_model("gatherND_int32.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({0, 1, 2, 3});
    test_case.add_input<int64_t>({1, 0});
    test_case.add_expected_output<int32_t>(Shape{2, 2}, {2, 3, 0, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gatherND_float) {
    const auto model = convert_model("gatherND_float.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f});
    test_case.add_input<int64_t>({0, 1, 1, 0});
    test_case.add_expected_output<float>(Shape{2, 2}, {2.f, 3.f, 4.f, 5.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gatherND_batch_dims_1_broadcast) {
    // Test GatherND with batch_dims=1 and broadcasting
    // data shape: [1, 3, 4, 4] -> broadcasts to [2, 3, 4, 4]
    // indices shape: [2, 2, 2]
    // output shape: [2, 2, 4]
    const auto model = convert_model("gatherND_batch_dims_1_broadcast.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // data: [1, 3, 4, 4] - random values with seed=42, validated against ONNXRuntime
    test_case.add_input<float>({
        0.496714f,  -0.138264f, 0.647689f,  1.523030f,  -0.234153f, -0.234137f, 1.579213f,  0.767435f,
        -0.469474f, 0.542560f,  -0.463418f, -0.465730f, 0.241962f,  -1.913280f, -1.724918f, -0.562288f,
        -1.012831f, 0.314247f,  -0.908024f, -1.412304f, 1.465649f,  -0.225776f, 0.067528f,  -1.424748f,
        -0.544383f, 0.110923f,  -1.150994f, 0.375698f,  -0.600639f, -0.291694f, -0.601707f, 1.852278f,
        -0.013497f, -1.057711f, 0.822545f,  -1.220844f, 0.208864f,  -1.959670f, -1.328186f, 0.196861f,
        0.738467f,  0.171368f,  -0.115648f, -0.301104f, -1.478522f, -0.719844f, -0.460639f, 1.057122f,
    });

    // indices: [2, 2, 2] - batch_dims=1 means first dim is batch
    test_case.add_input<int64_t>({
        0,
        0,  // batch 0: index (0, 0) -> data[0, 0, 0, :]
        1,
        1,  // batch 0: index (1, 1) -> data[0, 1, 1, :]
        0,
        1,  // batch 1: index (0, 1) -> data[0, 0, 1, :] (broadcasted)
        2,
        3,  // batch 1: index (2, 3) -> data[0, 2, 3, :]
    });

    // Expected output: [2, 2, 4] - reference from ONNXRuntime
    test_case.add_expected_output<float>(Shape{2, 2, 4},
                                         {
                                             0.496714f,
                                             -0.138264f,
                                             0.647689f,
                                             1.523030f,  // batch 0: data[0, 0, 0, :]
                                             1.465649f,
                                             -0.225776f,
                                             0.067528f,
                                             -1.424748f,  // batch 0: data[0, 1, 1, :]
                                             -0.234153f,
                                             -0.234137f,
                                             1.579213f,
                                             0.767435f,  // batch 1: data[0, 0, 1, :]
                                             -1.478522f,
                                             -0.719844f,
                                             -0.460639f,
                                             1.057122f,  // batch 1: data[0, 2, 3, :]
                                         });

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gatherND_batch_dims_1_no_broadcast) {
    // Test GatherND with batch_dims=1 and NO broadcasting needed
    // data shape: [2, 3, 4, 4] - batch dimension is 2
    // indices shape: [2, 2, 2] - batch dimension is also 2
    // No broadcast needed - dimensions are equal
    // Reference output generated with ONNXRuntime
    const auto model = convert_model("gatherND_batch_dims_1_no_broadcast.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    // data: [2, 3, 4, 4] - random values with seed=123
    test_case.add_input<float>({
        -1.085631f, 0.997345f,  0.282979f,  -1.506295f, -0.578600f, 1.651437f,  -2.426679f, -0.428913f, 1.265936f,
        -0.866740f, -0.678886f, -0.094709f, 1.491390f,  -0.638902f, -0.443982f, -0.434351f, 2.205930f,  2.186786f,
        1.004054f,  0.386186f,  0.737369f,  1.490732f,  -0.935834f, 1.175829f,  -1.253881f, -0.637752f, 0.907105f,
        -1.428681f, -0.140069f, -0.861755f, -0.255619f, -2.798589f, -1.771533f, -0.699877f, 0.927462f,  -0.173636f,
        0.002846f,  0.688223f,  -0.879536f, 0.283627f,  -0.805367f, -1.727669f, -0.390900f, 0.573806f,  0.338589f,
        -0.011830f, 2.392365f,  0.412912f,  0.978736f,  2.238143f,  -1.294085f, -1.038788f, 1.743712f,  -0.798063f,
        0.029683f,  1.069316f,  0.890706f,  1.754886f,  1.495644f,  1.069393f,  -0.772709f, 0.794863f,  0.314272f,
        -1.326265f, 1.417299f,  0.807237f,  0.045490f,  -0.233092f, -1.198301f, 0.199524f,  0.468439f,  -0.831155f,
        1.162204f,  -1.097203f, -2.123100f, 1.039727f,  -0.403366f, -0.126030f, -0.837517f, -1.605963f, 1.255237f,
        -0.688869f, 1.660952f,  0.807308f,  -0.314758f, -1.085902f, -0.732462f, -1.212523f, 2.087113f,  0.164441f,
        1.150205f,  -1.267352f, 0.181035f,  1.177862f,  -0.335011f, 1.031114f,
    });

    // indices: [2, 2, 2] - batch_dims=1, equal batch dimensions (no broadcast)
    test_case.add_input<int64_t>({
        0,
        0,  // batch 0: index (0, 0) -> data[0, 0, 0, :]
        1,
        2,  // batch 0: index (1, 2) -> data[0, 1, 2, :]
        2,
        3,  // batch 1: index (2, 3) -> data[1, 2, 3, :]
        0,
        1,  // batch 1: index (0, 1) -> data[1, 0, 1, :]
    });

    // Expected output: [2, 2, 4] - reference from ONNXRuntime
    test_case.add_expected_output<float>(Shape{2, 2, 4},
                                         {
                                             -1.085631f,
                                             0.997345f,
                                             0.282979f,
                                             -1.506295f,  // batch 0: data[0, 0, 0, :]
                                             -1.253881f,
                                             -0.637752f,
                                             0.907105f,
                                             -1.428681f,  // batch 0: data[0, 1, 2, :]
                                             0.181035f,
                                             1.177862f,
                                             -0.335011f,
                                             1.031114f,  // batch 1: data[1, 2, 3, :]
                                             1.743712f,
                                             -0.798063f,
                                             0.029683f,
                                             1.069316f,  // batch 1: data[1, 0, 1, :]
                                         });

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pad_constant) {
    const auto model = convert_model("pad_constant.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f});
    test_case.add_expected_output<float>(Shape{3, 4},
                                         {0.f, 0.f, 1.f, 1.2f, 0.f, 0.f, 2.3f, 3.4f, 0.f, 0.f, 4.5f, 5.7f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pad_non_scalar_values) {
    const auto model = convert_model("pad_non_scalar_values.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f});
    test_case.add_expected_output<float>(Shape{3, 4},
                                         {44.f, 44.f, 1.f, 1.2f, 44.f, 44.f, 2.3f, 3.4f, 44.f, 44.f, 4.5f, 5.7f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pad_optional_constant) {
    const auto model = convert_model("pad_optional_constant.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f});
    test_case.add_expected_output<float>(Shape{3, 4},
                                         {0.f, 0.f, 1.f, 1.2f, 0.f, 0.f, 2.3f, 3.4f, 0.f, 0.f, 4.5f, 5.7f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pad_constant_negative_begin_end) {
    const auto model = convert_model("pad_negative_begin_end.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    test_case.add_input<int64_t>({-1, -1, -1, -1});
    test_case.add_expected_output<int32_t>(Shape{1, 2}, {6, 7});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pad_axes_out_of_range) {
    ASSERT_THROW(convert_model("pad_axes_out_of_range.onnx"), ov::AssertFailure);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pow_float32_float32) {
    const auto model = convert_model("pow_float32_float32.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f});  // base
    test_case.add_input<float>({3.5f});                // exponent

    test_case.add_expected_output<float>(Shape{1, 4}, {1.f, 11.313708f, 46.765373f, 128.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pow_float32_int32) {
    const auto model = convert_model("pow_float32_int32.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f});  // base
    test_case.add_input<int>({3});                     // exponent

    test_case.add_expected_output<float>(Shape{1, 4}, {1.f, 8.f, 27.f, 64.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_pow_int32_float32) {
    const auto model = convert_model("pow_int32_float32.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int>({1, 2, 3, 4});  // base
    test_case.add_input<float>({3.5f});      // exponent

    test_case.add_expected_output<int>(Shape{1, 4}, {1, 11, 46, 128});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reciprocal) {
    const auto model = convert_model("reciprocal.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    test_case.add_expected_output<float>(Shape{3, 2}, {1.f, 1 / 2.f, 1 / 3.f, 1 / 4.f, 1 / 5.f, 1 / 6.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_round) {
    const auto model = convert_model("round.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({0.1f, 0.9f, 1.2f, 1.5f, 1.8f, 2.3f, 2.7f, -1.1f, -1.9f, -2.2f, -2.8f});
    test_case.add_expected_output<float>({0.f, 1.f, 1.f, 2.f, 2.f, 2.f, 3.f, -1.f, -2.f, -2.f, -3.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_round_half_nearest_even) {
    const auto model = convert_model("round_half_nearest_even.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({0.5f, 2.5f, -1.5f, -2.5f});
    test_case.add_expected_output<float>({0.f, 2.f, -2.f, -2.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter10) {
    const auto scatter_fn = convert_model("scatter_opset10.onnx");

    const Shape data_shape{2, 2};

    EXPECT_EQ(scatter_fn->get_output_size(), 1);
    EXPECT_EQ(scatter_fn->get_output_shape(0), data_shape);
    EXPECT_EQ(count_ops_of_type<op::v12::ScatterElementsUpdate>(scatter_fn), 1);
    EXPECT_EQ(count_ops_of_type<op::v0::Constant>(scatter_fn), 4);

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_expected_output<float>({12.01f, 3.f, 4.f, 13.99f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_opset11) {
    const auto scatter_fn = convert_model("scatter_elements_opset11.onnx");

    const Shape data_shape{1, 5};

    EXPECT_EQ(scatter_fn->get_output_size(), 1);
    EXPECT_EQ(scatter_fn->get_output_shape(0), data_shape);
    EXPECT_EQ(count_ops_of_type<op::v12::ScatterElementsUpdate>(scatter_fn), 1);
    EXPECT_EQ(count_ops_of_type<op::v0::Constant>(scatter_fn), 4);

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_expected_output<float>({1.f, 1.1f, 3.f, 2.1f, 5.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_opset16_reduction_none) {
    const auto scatter_fn = convert_model("scatter_elements_opset16_reduction_none.onnx");

    const Shape data_shape{1, 5};

    EXPECT_EQ(scatter_fn->get_output_size(), 1);
    EXPECT_EQ(scatter_fn->get_output_shape(0), data_shape);
    EXPECT_EQ(count_ops_of_type<op::v12::ScatterElementsUpdate>(scatter_fn), 1);
    EXPECT_EQ(count_ops_of_type<op::v0::Constant>(scatter_fn), 4);

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_expected_output<float>({1.f, 1.1f, 3.f, 2.1f, 5.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_opset16_reduction_add) {
    const auto scatter_fn = convert_model("scatter_elements_opset16_reduction_add.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_expected_output<float>({1.f, 3.1f, 3.f, 6.1f, 5.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_default_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_default_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});  // Shape: (2, 5)
    test_case.add_input<int64_t>({1, 3, 2, 4});                                       // Shape: (2, 2)
    test_case.add_input<float>({11.f, 12.f, 13.f, 14.f});                             // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 11.f, 3.f, 12.f, 5.f, 6.f, 7.f, 13.f, 9.f, 14.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_none_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_none_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});  // Shape: (2, 5)
    test_case.add_input<int64_t>({1, 3, 2, 4});                                       // Shape: (2, 2)
    test_case.add_input<float>({11.f, 12.f, 13.f, 14.f});                             // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 11.f, 3.f, 12.f, 5.f, 6.f, 7.f, 13.f, 9.f, 14.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_none_neg_ind_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_none_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});               // Shape: (2, 5)
    test_case.add_input<int64_t>({-4, -2, -3, -1});                                                // Shape: (2, 2)
    test_case.add_input<float>({11.f, 12.f, 13.f, 14.f});                                          // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 11.f, 3.f, 12.f, 5.f, 6.f, 7.f, 13.f, 9.f, 14.f});  // Shape: (2, 5)
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_add_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_add_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});  // Shape: (2, 5)
    test_case.add_input<int64_t>({1, 3, 2, 4});                                       // Shape: (2, 2)
    test_case.add_input<float>({11.f, 12.f, 13.f, 14.f});                             // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 13.f, 3.f, 16.f, 5.f, 6.f, 7.f, 21.f, 9.f, 24.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_add_neg_ind_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_add_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});               // Shape: (2, 5)
    test_case.add_input<int64_t>({-4, -2, -3, -1});                                                // Shape: (2, 2)
    test_case.add_input<float>({11.f, 12.f, 13.f, 14.f});                                          // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 13.f, 3.f, 16.f, 5.f, 6.f, 7.f, 21.f, 9.f, 24.f});  // Shape: (2, 5)
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_mul_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_mul_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});  // Shape: (2, 5)
    test_case.add_input<int64_t>({1, 3, 2, 4});                                       // Shape: (2, 2)
    test_case.add_input<float>({11.f, 12.f, 13.f, 14.f});                             // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 22.f, 3.f, 48.f, 5.f, 6.f, 7.f, 104.f, 9.f, 140.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_min_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_min_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});  // Shape: (2, 5)
    test_case.add_input<int64_t>({1, 3, 2, 4});                                       // Shape: (2, 2)
    test_case.add_input<float>({0.f, 100.f, -1.f, 200.f});                            // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 0.f, 3.f, 4.f, 5.f, 6.f, 7.f, -1.f, 9.f, 10.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_scatter_elements_max_opset18) {
    const auto scatter_fn = convert_model("scatter_elements_max_opset18.onnx");

    auto test_case = ov::test::TestCase(scatter_fn, s_device);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});  // Shape: (2, 5)
    test_case.add_input<int64_t>({1, 3, 2, 4});                                       // Shape: (2, 2)
    test_case.add_input<float>({0.f, 100.f, -1.f, 200.f});                            // Shape: (2, 2)
    test_case.add_expected_output<float>({1.f, 2.f, 3.f, 100.f, 5.f, 6.f, 7.f, 8.f, 9.f, 200.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_upsample6_nearest_infer) {
    // clang-format off
    const auto model = convert_model("upsample6_nearest.onnx");
    // height_scale: 2.0
    // width_scale: 3.0
    // mode: nearest
    const Shape input_shape          {1, 1, 2, 2};
    const Shape expected_output_shape{1, 1, 4, 6};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(input_shape,
        {   1.f, 2.f,
            3.f, 4.f    });
    test_case.add_expected_output<float>(expected_output_shape,
        {   1.f, 1.f, 1.f, 2.f, 2.f, 2.f,
            1.f, 1.f, 1.f, 2.f, 2.f, 2.f,
            3.f, 3.f, 3.f, 4.f, 4.f, 4.f,
            3.f, 3.f, 3.f, 4.f, 4.f, 4.f    });
    test_case.run();
    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_upsample6_bilinear_infer) {
    // clang-format off
    const auto model = convert_model("upsample6_bilinear.onnx");
    // height_scale: 2.0
    // width_scale: 3.0
    // mode: bilinear
    const Shape input_shape          {1, 1, 2, 2};
    const Shape expected_output_shape{1, 1, 4, 6};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(input_shape,
        {   1.f, 2.f,
            3.f, 4.f    });
    test_case.add_expected_output<float>(expected_output_shape,
        {   1.f,  4.f/3,  5.f/3, 2.f, 2.f, 2.f,
            2.f,  7.f/3,  8.f/3, 3.f, 3.f, 3.f,
            3.f, 10.f/3, 11.f/3, 4.f, 4.f, 4.f,
            3.f, 10.f/3, 11.f/3, 4.f, 4.f, 4.f  });
    test_case.run();
    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_upsample6_dynamic) {
    // clang-format off
    const auto model = convert_model("upsample6_dynamic.onnx");
    // height_scale: 1.5
    // width_scale: 2.5
    // mode: nearest
    //
    //  X ───╤══> Reshape ──R──> Upsample ──> Y
    //  S ───┘

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape {4},                      // X
        {   1.f, 2.f, 3.f, 4.f  });
    test_case.add_input<int64_t>(Shape {4},    {1, 1, 2, 2});  // S
    test_case.add_expected_output<float>(Shape {1, 1, 3, 5},   // Y
        {   1.f, 1.f, 1.f, 2.f, 2.f,
            1.f, 1.f, 1.f, 2.f, 2.f,
            3.f, 3.f, 3.f, 4.f, 4.f    });
    test_case.run();
    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_upsample8_nearest_infer) {
    const auto model = convert_model("upsample8_nearest.onnx");

    // Input data shape (1, 1, 2, 2)
    // Scales attribute values {1.0, 1.0, 2.0, 3.0}
    // mode: nearest

    const Shape expected_output_shape{1, 1, 4, 6};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_expected_output<float>(expected_output_shape,
                                         {1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f,
                                          3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_upsample8_linear_infer) {
    const auto model = convert_model("upsample8_linear.onnx");

    // Input data shape (1, 1, 2, 2)
    // Scales attribute values {1.0, 1.0, 2.0, 2.0}
    // mode: linear

    const Shape expected_output_shape{1, 1, 4, 4};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f, 1.5f, 2.0f, 2.0f, 2.0f, 2.5f, 3.0f, 3.0f, 3.0f, 3.5f, 4.0f, 4.0f, 3.0f, 3.5f, 4.0f, 4.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_upsample9_scales_const_nearest_infer) {
    const auto model = convert_model("upsample9_scales_const_nearest.onnx");

    // Input data shape (1, 1, 2, 2)
    // Input const scales values {1.0, 1.0, 2.0, 3.0}
    // mode: nearest

    const Shape expected_output_shape{1, 1, 4, 6};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_expected_output<float>(expected_output_shape,
                                         {1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f,
                                          3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f, 4.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_upsample9_scales_const_linear_infer) {
    const auto model = convert_model("upsample9_scales_const_linear.onnx");

    // Input data shape (1, 1, 2, 2)
    // Input const scales values {1.0, 1.0, 2.0, 2.0}
    // mode: linear

    const Shape expected_output_shape{1, 1, 4, 4};
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_expected_output<float>(
        expected_output_shape,
        {1.0f, 1.5f, 2.0f, 2.0f, 2.0f, 2.5f, 3.0f, 3.0f, 3.0f, 3.5f, 4.0f, 4.0f, 3.0f, 3.5f, 4.0f, 4.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_image_scaler) {
    const auto model = convert_model("image_scaler.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f, 10.0f, 20.0f, 30.0f, 40.0f});
    test_case.add_expected_output<float>(Shape{1, 2, 2, 2}, {12.0f, 14.0f, 16.0f, 18.0f, 21.0f, 41.0f, 61.0f, 81.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_size_op_single) {
    const auto model = convert_model("size_op_single.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    test_case.add_expected_output<int64_t>(Shape{}, {6});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_size_op_graph_end) {
    const auto model = convert_model("size_op_graph_end.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_expected_output<int64_t>(Shape{}, {4});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_size_op_graph_middle) {
    const auto model = convert_model("size_op_graph_middle.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 4.0f});
    test_case.add_expected_output<float>(Shape{}, {4.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_size_op_on_input_graph_middle) {
    const auto model = convert_model("size_op_on_input_graph_middle.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 2, 4, 1, 3}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                                                      0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    test_case.add_expected_output<float>(Shape{1, 2, 4, 1, 3},
                                         {24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f,
                                          24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f, 24.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_empty_initializers_handling) {
    // int this test the "scales" input of the Resize operator is set to an empty initializer
    // this input should be ignored since the "sizes" optional input is provided
    // and the inference should use the data from the latter
    const auto model = convert_model("empty_initializers_handling.onnx");

    const Shape expected_output_shape{2, 1, 4, 8};
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> input_data{2.0f, 4.0f, 1.0f, 3.0f, 7.0f, 8.0f, 9.0f, 6.0f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(
        expected_output_shape,
        {2.0f, 2.5f,  3.0f, 3.5f,  4.0f, 4.0f, 4.0f, 4.0f, 1.5f, 2.0f,  2.5f, 3.0f,  3.5f, 3.5f, 3.5f, 3.5f,
         1.0f, 1.5f,  2.0f, 2.5f,  3.0f, 3.0f, 3.0f, 3.0f, 1.0f, 1.5f,  2.0f, 2.5f,  3.0f, 3.0f, 3.0f, 3.0f,
         7.0f, 7.25f, 7.5f, 7.75f, 8.0f, 8.0f, 8.0f, 8.0f, 8.0f, 7.75f, 7.5f, 7.25f, 7.0f, 7.0f, 7.0f, 7.0f,
         9.0f, 8.25f, 7.5f, 6.75f, 6.0f, 6.0f, 6.0f, 6.0f, 9.0f, 8.25f, 7.5f, 6.75f, 6.0f, 6.0f, 6.0f, 6.0f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_roi_align_f32) {
    const auto model = convert_model("roi_align_f32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9.,  10., 11., 12., 13., 14.,
                                15., 16., 17., 18., 19., 20., 21., 22., 23., 24., 25., 26., 27., 28., 29.,
                                30., 31., 32., 33., 34., 35., 36., 37., 38., 39., 40., 41., 42., 43., 44.,
                                45., 46., 47., 48., 49., 50., 51., 52., 53., 54., 55., 56., 57., 58., 59.,
                                60., 61., 62., 63., 64., 65., 66., 67., 68., 69., 70., 71., 72., 73., 74.});

    test_case.add_input<float>(
        {7., 5., 7., 5., -15., -15., -15., -15., -10., 21., -10., 21., 13., 8., 13., 8., -14., 19., -14., 19.});

    test_case.add_input<int32_t>({0, 0, 0, 0, 0});
    test_case.add_expected_output<float>(
        Shape{5, 3, 3, 4},
        {2.95833f, 3.20833f, 3.45833f, 3.70833f, 4.625f,   4.875f,   5.125f,   5.375f,   6.29167f, 6.54167f, 6.79167f,
         7.04167f, 27.9583f, 28.2083f, 28.4583f, 28.7083f, 29.625f,  29.875f,  30.125f,  30.375f,  31.2917f, 31.5417f,
         31.7917f, 32.0417f, 52.9583f, 53.2083f, 53.4583f, 53.7083f, 54.625f,  54.875f,  55.125f,  55.375f,  56.2917f,
         56.5417f, 56.7917f, 57.0417f, 0.f,      0.f,      0.f,      0.f,      0.f,      0.f,      0.f,      0.f,
         0.f,      0.f,      0.f,      0.f,      25.f,     25.f,     25.f,     25.f,     25.f,     25.f,     25.f,
         25.f,     25.f,     25.f,     25.f,     25.f,     50.f,     50.f,     50.f,     50.f,     50.f,     50.f,
         50.f,     50.f,     50.f,     50.f,     50.f,     50.f,     7.39583f, 7.39583f, 7.42708f, 7.64583f, 9.0625f,
         9.0625f,  9.09375f, 9.3125f,  10.7292f, 10.7292f, 10.7604f, 10.9792f, 32.3958f, 32.3958f, 32.4271f, 32.6458f,
         34.0625f, 34.0625f, 34.0938f, 34.3125f, 35.7292f, 35.7292f, 35.7604f, 35.9792f, 57.3958f, 57.3958f, 57.4271f,
         57.6458f, 59.0625f, 59.0625f, 59.0938f, 59.3125f, 60.7292f, 60.7292f, 60.7604f, 60.9792f, 4.27083f, 4.52083f,
         4.77083f, 5.02083f, 5.9375f,  6.1875f,  6.4375f,  6.6875f,  7.60417f, 7.85417f, 8.10417f, 8.35417f, 29.2708f,
         29.5208f, 29.7708f, 30.0208f, 30.9375f, 31.1875f, 31.4375f, 31.6875f, 32.6042f, 32.8542f, 33.1042f, 33.3542f,
         54.2708f, 54.5208f, 54.7708f, 55.0208f, 55.9375f, 56.1875f, 56.4375f, 56.6875f, 57.6042f, 57.8542f, 58.1042f,
         58.3542f, 6.77083f, 6.77083f, 6.77083f, 6.80208f, 8.4375f,  8.4375f,  8.4375f,  8.46875f, 10.1042f, 10.1042f,
         10.1042f, 10.1354f, 31.7708f, 31.7708f, 31.7708f, 31.8021f, 33.4375f, 33.4375f, 33.4375f, 33.4688f, 35.1042f,
         35.1042f, 35.1042f, 35.1354f, 56.7708f, 56.7708f, 56.7708f, 56.8021f, 58.4375f, 58.4375f, 58.4375f, 58.4688f,
         60.1042f, 60.1042f, 60.1042f, 60.1354f});
    test_case.run_with_tolerance_as_fp(1.0e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_roi_align_default_sampling) {
    // ONNX RoiAlign (opset 10) spec default of sampling_ratio is 0 (adaptive sampling grid); a
    // missing attribute must not be filled with 1 (fixed 1-point grid). Reference = onnxruntime.
    const auto model = convert_model("roi_align_default_sampling.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 4, 4},
                               {0.374540f,
                                0.950714f,
                                0.731994f,
                                0.598658f,
                                0.156019f,
                                0.155995f,
                                0.058084f,
                                0.866176f,
                                0.601115f,
                                0.708073f,
                                0.020584f,
                                0.969910f,
                                0.832443f,
                                0.212339f,
                                0.181825f,
                                0.183405f});
    test_case.add_input<float>(Shape{4, 4},
                               {0.f, 0.f, 3.f, 3.f, 0.f, 1.f, 2.f, 3.f, 1.f, 0.f, 3.f, 2.f, 1.f, 1.f, 2.f, 2.f});
    test_case.add_input<int64_t>(Shape{4}, {0, 0, 0, 0});
    test_case.add_expected_output<float>(Shape{4, 1, 2, 2},
                                         {0.369716f,
                                          0.440470f,
                                          0.530485f,
                                          0.302502f,
                                          0.405300f,
                                          0.235684f,
                                          0.588492f,
                                          0.280705f,
                                          0.474197f,
                                          0.563728f,
                                          0.235684f,
                                          0.478689f,
                                          0.232688f,
                                          0.110035f,
                                          0.435030f,
                                          0.164983f});
    test_case.run_with_tolerance_as_fp(1.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_roi_align_default_sampling_16) {
    // Same as above for the opset-16 translator, which is a separate code path and additionally
    // relies on the RoiAlign-16 default of coordinate_transformation_mode = "half_pixel".
    // Reference = onnxruntime.
    const auto model = convert_model("roi_align_default_sampling_16.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 4, 4},
                               {0.374540f,
                                0.950714f,
                                0.731994f,
                                0.598658f,
                                0.156019f,
                                0.155995f,
                                0.058084f,
                                0.866176f,
                                0.601115f,
                                0.708073f,
                                0.020584f,
                                0.969910f,
                                0.832443f,
                                0.212339f,
                                0.181825f,
                                0.183405f});
    test_case.add_input<float>(Shape{4, 4},
                               {0.f, 0.f, 3.f, 3.f, 0.f, 0.f, 3.5f, 3.5f, 0.5f, 0.5f, 3.f, 3.f, 0.f, 1.f, 3.f, 2.f});
    test_case.add_input<int64_t>(Shape{4}, {0, 0, 0, 0});
    test_case.add_expected_output<float>(Shape{4, 1, 2, 2},
                                         {0.430037f,
                                          0.588003f,
                                          0.485257f,
                                          0.239685f,
                                          0.424741f,
                                          0.554789f,
                                          0.550218f,
                                          0.321771f,
                                          0.372996f,
                                          0.384790f,
                                          0.535058f,
                                          0.230379f,
                                          0.255657f,
                                          0.302393f,
                                          0.275643f,
                                          0.178080f});
    test_case.run_with_tolerance_as_fp(1.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_roialign16_avg_out_half_pixel) {
    const auto model = convert_model("roialign16_avg_out_half_pixel.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.1f,   2.2f,   3.3f,   4.4f,   5.5f,   6.6f,   7.7f,   8.8f,   9.9f,   11.f,   12.1f,  13.2f,  14.3f,  15.4f,
         16.5f,  17.6f,  18.7f,  19.8f,  20.9f,  22.f,   23.1f,  24.2f,  25.3f,  26.4f,  27.5f,  28.6f,  29.7f,  30.8f,
         31.9f,  33.f,   34.1f,  35.2f,  36.3f,  37.4f,  38.5f,  39.6f,  40.7f,  41.8f,  42.9f,  44.f,   45.1f,  46.2f,
         47.3f,  48.4f,  49.5f,  50.6f,  51.7f,  52.8f,  53.9f,  55.f,   56.1f,  57.2f,  58.3f,  59.4f,  60.5f,  61.6f,
         62.7f,  63.8f,  64.9f,  66.f,   67.1f,  68.2f,  69.3f,  70.4f,  71.5f,  72.6f,  73.7f,  74.8f,  75.9f,  77.f,
         78.1f,  79.2f,  80.3f,  81.4f,  82.5f,  83.6f,  84.7f,  85.8f,  86.9f,  88.f,   89.1f,  90.2f,  91.3f,  92.4f,
         93.5f,  94.6f,  95.7f,  96.8f,  97.9f,  99.f,   100.1f, 101.2f, 102.3f, 103.4f, 104.5f, 105.6f, 106.7f, 107.8f,
         108.9f, 110.f,  111.1f, 112.2f, 113.3f, 114.4f, 115.5f, 116.6f, 117.7f, 118.8f, 119.9f, 121.f,  122.1f, 123.2f,
         124.3f, 125.4f, 126.5f, 127.6f, 128.7f, 129.8f, 130.9f, 132.f,  133.1f, 134.2f, 135.3f, 136.4f, 137.5f, 138.6f,
         139.7f, 140.8f, 141.9f, 143.f,  144.1f, 145.2f, 146.3f, 147.4f, 148.5f, 149.6f, 150.7f, 151.8f, 152.9f, 154.f,
         155.1f, 156.2f, 157.3f, 158.4f, 159.5f, 160.6f, 161.7f, 162.8f, 163.9f, 165.f,  166.1f, 167.2f, 168.3f, 169.4f,
         170.5f, 171.6f, 172.7f, 173.8f, 174.9f, 176.f,  177.1f, 178.2f, 179.3f, 180.4f, 181.5f, 182.6f, 183.7f, 184.8f,
         185.9f, 187.f,  188.1f, 189.2f, 190.3f, 191.4f, 192.5f, 193.6f, 194.7f, 195.8f, 196.9f, 198.f,  199.1f, 200.2f,
         201.3f, 202.4f, 203.5f, 204.6f, 205.7f, 206.8f, 207.9f, 209.f,  210.1f, 211.2f, 212.3f, 213.4f, 214.5f, 215.6f,
         216.7f, 217.8f, 218.9f, 220.f,  221.1f, 222.2f, 223.3f, 224.4f, 225.5f, 226.6f, 227.7f, 228.8f, 229.9f, 231.f,
         232.1f, 233.2f, 234.3f, 235.4f, 236.5f, 237.6f});

    test_case.add_input<float>({0.f, 0.f, 0.75f, 2.2f, 1.2f, 0.5f, 2.8f, 1.9f, 0.f, 3.f, 0.f, 3.f});

    test_case.add_input<int64_t>({0, 2, 1});
    test_case.add_expected_output<float>(
        Shape{3, 2, 4, 4},
        {2.145f,     2.42f,      2.6950002f, 2.9700003f, 3.96f,      4.235f,     4.51f,      4.7850003f, 5.775f,
         6.05f,      6.325f,     6.6000004f, 7.59f,      7.8650007f, 8.14f,      8.415001f,  41.745003f, 42.019997f,
         42.295f,    42.57f,     43.56f,     43.835f,    44.11f,     44.385002f, 45.375f,    45.65f,     45.925003f,
         46.200005f, 47.190002f, 47.465004f, 47.74f,     48.015f,    162.77249f, 163.0475f,  163.32251f, 163.5975f,
         164.42252f, 164.69751f, 164.9725f,  165.2475f,  166.07251f, 166.3475f,  166.6225f,  166.8975f,  167.72249f,
         167.9975f,  168.27249f, 168.5475f,  202.3725f,  202.6475f,  202.9225f,  203.19751f, 204.02252f, 204.2975f,
         204.57251f, 204.8475f,  205.6725f,  205.94751f, 206.2225f,  206.4975f,  207.32251f, 207.5975f,  207.8725f,
         208.1475f,  91.162506f, 91.4375f,   91.7125f,   91.9875f,   92.8125f,   93.0875f,   93.3625f,   93.6375f,
         94.4625f,   94.7375f,   95.0125f,   95.28749f,  96.1125f,   96.3875f,   96.6625f,   96.9375f,   130.76251f,
         131.0375f,  131.3125f,  131.5875f,  132.4125f,  132.6875f,  132.9625f,  133.2375f,  134.0625f,  134.33751f,
         134.6125f,  134.88751f, 135.7125f,  135.9875f,  136.26251f, 136.53749f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_roialign16_avg_half_pixel) {
    const auto model = convert_model("roialign16_avg_half_pixel.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.1f,     2.2f,   3.3f,   4.4f,   5.5f,   6.6f,   7.7f,   8.8f,   9.9f,   11.f,   12.1f,  13.2f,  14.3f,
         15.4f,    16.5f,  17.6f,  18.7f,  19.8f,  20.9f,  22.f,   23.1f,  24.2f,  25.3f,  26.4f,  27.5f,  28.6f,
         29.7f,    30.8f,  31.9f,  33.f,   34.1f,  35.2f,  36.3f,  37.4f,  38.5f,  39.6f,  40.7f,  41.8f,  42.9f,
         44.f,     45.1f,  46.2f,  47.3f,  48.4f,  49.5f,  50.6f,  51.7f,  52.8f,  53.9f,  55.f,   56.1f,  57.2f,
         58.3f,    59.4f,  60.5f,  61.6f,  62.7f,  63.8f,  64.9f,  66.f,   67.1f,  68.2f,  69.3f,  70.4f,  71.5f,
         72.6f,    73.7f,  74.8f,  75.9f,  77.f,   78.1f,  79.2f,  80.3f,  81.4f,  82.5f,  83.6f,  84.7f,  85.8f,
         86.9f,    88.f,   89.1f,  90.2f,  91.3f,  92.4f,  93.5f,  94.6f,  95.7f,  96.8f,  97.9f,  99.f,   100.1f,
         101.2f,   102.3f, 103.4f, 104.5f, 105.6f, 106.7f, 107.8f, 108.9f, 110.f,  111.1f, 112.2f, 113.3f, 114.4f,
         115.5f,   116.6f, 117.7f, 118.8f, 119.9f, 121.f,  122.1f, 123.2f, 124.3f, 125.4f, 126.5f, 127.6f, 128.7f,
         129.8f,   130.9f, 132.f,  133.1f, 134.2f, 135.3f, 136.4f, 137.5f, 138.6f, 139.7f, 140.8f, 141.9f, 143.f,
         144.1f,   145.2f, 146.3f, 147.4f, 148.5f, 149.6f, 150.7f, 151.8f, 152.9f, 154.f,  155.1f, 156.2f, 157.3f,
         158.4f,   159.5f, 160.6f, 161.7f, 162.8f, 163.9f, 165.f,  166.1f, 167.2f, 168.3f, 169.4f, 170.5f, 171.6f,
         172.7f,   173.8f, 174.9f, 176.f,  177.1f, 178.2f, 179.3f, 180.4f, 181.5f, 182.6f, 183.7f, 184.8f, 185.9f,
         187.198f, 188.1f, 189.2f, 190.3f, 191.4f, 192.5f, 193.6f, 194.7f, 195.8f, 196.9f, 198.f,  199.1f, 200.2f,
         201.3f,   202.4f, 203.5f, 204.6f, 205.7f, 206.8f, 207.9f, 209.f,  210.1f, 211.2f, 212.3f, 213.4f, 214.5f,
         215.6f,   216.7f, 217.8f, 218.9f, 220.f,  221.1f, 222.2f, 223.3f, 224.4f, 225.5f, 226.6f, 227.7f, 228.8f,
         229.9f,   231.f,  232.1f, 233.2f, 234.3f, 235.4f, 236.5f, 237.6f});

    test_case.add_input<float>({0.f, 0.f, 0.75f, 2.2f, 1.2f, 0.5f, 2.8f, 1.9f, 0.f, 3.f, 0.f, 3.f});

    test_case.add_input<int64_t>({0, 2, 1});
    test_case.add_expected_output<float>(
        Shape{3, 2, 4, 4},
        {1.1f,       1.1f,       1.1f,       1.1f,       1.1f,       1.1f,       1.1f,       1.1f,       2.3375f,
         2.3375f,    2.3375f,    2.3375f,    4.1525f,    4.1525f,    4.1525f,    4.1525f,    40.7f,      40.7f,
         40.7f,      40.7f,      40.7f,      40.7f,      40.7f,      40.7f,      41.9375f,   41.9375f,   41.9375f,
         41.9375f,   43.7525f,   43.7525f,   43.7525f,   43.7525f,   159.72f,    159.94f,    160.16f,    160.38f,
         159.90562f, 160.12563f, 160.34563f, 160.56563f, 160.9575f,  161.1775f,  161.3975f,  161.61751f, 162.1125f,
         162.3325f,  162.55249f, 162.77249f, 199.32f,    199.54001f, 199.76001f, 199.97998f, 199.50562f, 199.72563f,
         199.94562f, 200.16562f, 200.5575f,  200.7775f,  200.9975f,  201.2175f,  201.7125f,  201.93251f, 202.1525f,
         202.37251f, 86.9f,      86.9f,      86.9f,      86.9f,      86.9f,      86.9f,      86.9f,      86.9f,
         86.9f,      86.9f,      86.9f,      86.9f,      86.9f,      86.9f,      86.9f,      86.9f,      126.5f,
         126.5f,     126.5f,     126.5f,     126.5f,     126.5f,     126.5f,     126.5f,     126.5f,     126.5f,
         126.5f,     126.5f,     126.5f,     126.5f,     126.5f,     126.5f});
    test_case.run_with_tolerance_as_fp(0.01f);
}

OPENVINO_TEST(${BACKEND_NAME}, quant_dequant_pattern) {
    const auto model = convert_model("quant_dequant_pattern.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    // scale == 3.0
    // zero point == 10
    test_case.add_input<float>({9.0f, 10.0f, 15.0f, 20.0f, 30.0f});
    test_case.add_input<float>({1.f});
    test_case.add_expected_output<float>(Shape{5}, {9.0f, 9.0f, 15.0f, 21.0f, 30.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, quant_dequant_pattern_axis) {
    const auto model = convert_model("quant_dequant_pattern_axis.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    // axis = 1
    // scale == {2.0, 3.0, 4.0}
    // zero point == {10, 20, 30}
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, 10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 100.0f});
    test_case.add_expected_output<float>(Shape{3, 3}, {0.f, 3.f, 4.f, 10.f, 21.f, 32.f, 40.f, 51.f, 100.f});
    test_case.add_input<float>({1.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_logsoftmax_0D) {
    auto model = convert_model("softmax_0D.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({3.141592f});
    test_case.add_expected_output<float>({0.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_logsoftmax_1D) {
    const auto model = convert_model("logsoftmax_1D.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({-1.0f, 0.0f, 1.0f});
    test_case.add_expected_output<float>(Shape{3}, {-2.4076061f, -1.407606f, -0.407606f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_logsoftmax13_1D) {
    const auto model = convert_model("logsoftmax13_1D.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({-1.0f, 0.0f, 1.0f});
    test_case.add_expected_output<float>(Shape{3}, {-2.4076061f, -1.407606f, -0.407606f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_logsoftmax13_2D) {
    const auto model = convert_model("logsoftmax13_2D.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({0.0f, 1.0f, 2.0f, 3.0f, 10000.f, 10001.f, 10002.f, 10003.f});
    test_case.add_expected_output<float>(
        Shape{2, 4},
        {-3.4401896f, -2.4401896f, -1.4401896f, -0.44018966f, -3.4401896f, -2.4401896f, -1.4401896f, -0.44018966f});
    test_case.run_with_tolerance_as_fp();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_logsoftmax13_2D_reshape) {
    const auto model = convert_model("logsoftmax13_2D.onnx");
    std::map<std::string, ov::PartialShape> shapes = {};
    ov::Shape shape = {1, 1, 4000};
    shapes[model->inputs().begin()->get_any_name()] = shape;
    EXPECT_NO_THROW(model->reshape(shapes));
    ASSERT_EQ(shape, model->outputs().begin()->get_shape());
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_hard_sigmoid) {
    auto model = convert_model("hard_sigmoid.onnx");

    const auto inf = std::numeric_limits<float>::infinity();
    const auto neg_inf = -std::numeric_limits<float>::infinity();

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({inf, neg_inf, 0.0f, 1.0f});
    test_case.add_expected_output<float>(Shape{4}, {1.0f, 0.0f, 0.5f, 0.699999988079071f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mul_v6) {
    const auto model = convert_model("mul_v6.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.0f, 2.0f, 3.0f});
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(Shape{3}, {3.0f, 8.0f, 15.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mul_v6_broadcast_axis_1) {
    const auto model = convert_model("mul_v6_broadcast_axis_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(
        shape,
        {3.0f, 6.0f, 9.0f, 12.0f, 20.0f, 24.0f, 28.0f, 32.0f, 45.0f, 50.0f, 55.0f, 60.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mul_v6_broadcast_axes_1_2) {
    const auto model = convert_model("mul_v6_broadcast_axes_1_2.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape), -1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_expected_output<float>(shape,
                                         {-3.f, -3.f, -4.f, -4.f, -5.f, -5.f, -6.f, -6.f, -7.f, -7.f, -8.f, -8.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mul_v6_broadcast_no_axis) {
    const auto model = convert_model("mul_v6_broadcast_no_axis.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f});
    test_case.add_expected_output<float>(shape, {3.0f, 6.0f, 9.0f, 12.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mul_v7) {
    const auto model = convert_model("mul_v7.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.0f, 2.0f, 3.0f});
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(Shape{3}, {3.0f, 8.0f, 15.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mul_v7_broadcast) {
    const auto model = convert_model("mul_v7_broadcast.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 2, 3};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(shape, {3.0f, 8.0f, 15.0f, 12.0f, 20.0f, 30.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_add_v6_broadcast_axis_1) {
    const auto model = convert_model("add_v6_broadcast_axis_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(
        shape,
        {4.0f, 5.0f, 6.0f, 7.0f, 9.0f, 10.0f, 11.0f, 12.0f, 14.0f, 15.0f, 16.0f, 17.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_add_v6_broadcast_axes_1_2) {
    const auto model = convert_model("add_v6_broadcast_axes_1_2.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape), 0.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_expected_output<float>(shape, {3.f, 3.f, 4.f, 4.f, 5.f, 5.f, 6.f, 6.f, 7.f, 7.f, 8.f, 8.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_add_v6_broadcast_no_axis) {
    const auto model = convert_model("add_v6_broadcast_no_axis.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f});
    test_case.add_expected_output<float>(shape, {4.0f, 5.0f, 6.0f, 7.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_add_v7) {
    const auto model = convert_model("add_v7.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.0f, 2.0f, 3.0f});
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(Shape{3}, {4.0f, 6.0f, 8.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sub_v6_broadcast_axis_1) {
    const auto model = convert_model("sub_v6_broadcast_axis_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(shape,
                                         {-2.0f, -1.0f, 0.0f, 1.0f, 1.0f, 2.0f, 3.0f, 4.0f, 4.0f, 5.0f, 6.0f, 7.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sub_v6_broadcast_axes_1_2) {
    const auto model = convert_model("sub_v6_broadcast_axes_1_2.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape), 0.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_expected_output<float>(shape,
                                         {-3.f, -3.f, -4.f, -4.f, -5.f, -5.f, -6.f, -6.f, -7.f, -7.f, -8.f, -8.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sub_v6_broadcast_no_axis) {
    const auto model = convert_model("sub_v6_broadcast_no_axis.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f});
    test_case.add_expected_output<float>(shape, {-2.0f, -1.0f, 0.0f, 1.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sub_v7) {
    const auto model = convert_model("sub_v7.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.0f, 2.0f, 3.0f});
    test_case.add_input<float>({3.0f, 8.0f, 7.0f});
    test_case.add_expected_output<float>(Shape{3}, {-2.0f, -6.0f, -4.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_sub_v7_broadcast) {
    const auto model = convert_model("sub_v7_broadcast.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 2, 3};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(shape, {-2.0f, -2.0f, -2.0f, 1.0f, 1.0f, 1.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_div_v6_broadcast_axis_1) {
    const auto model = convert_model("div_v6_broadcast_axis_1.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(
        shape,
        {0.3333333f, 0.6666666f, 1.0f, 1.333333f, 1.25f, 1.5f, 1.75f, 2.0f, 1.8f, 2.0, 2.2f, 2.4f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_div_v6_broadcast_axes_1_2) {
    const auto model = convert_model("div_v6_broadcast_axes_1_2.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 3, 2, 2};
    std::vector<float> A(shape_size(shape), 840.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_expected_output<float>(
        shape,
        {280.f, 280.f, 210.f, 210.f, 168.f, 168.f, 140.f, 140.f, 120.f, 120.f, 105.f, 105.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_div_v6_broadcast_no_axis) {
    const auto model = convert_model("div_v6_broadcast_no_axis.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{2, 2};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({2.0f});
    test_case.add_expected_output<float>(shape, {0.5f, 1.0f, 1.5f, 2.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_div_v7) {
    const auto model = convert_model("div_v7.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({1.0f, 2.0f, 3.0f});
    test_case.add_input<float>({3.0f, 8.0f, 7.0f});
    test_case.add_expected_output<float>(Shape{3}, {0.3333333f, 0.25f, 0.4285714f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_div_v7_broadcast) {
    const auto model = convert_model("div_v7_broadcast.onnx");
    auto test_case = ov::test::TestCase(model, s_device);

    Shape shape{1, 2, 3};
    std::vector<float> A(shape_size(shape));
    std::iota(A.begin(), A.end(), 1.f);
    test_case.add_input<float>(A);
    test_case.add_input<float>({3.0f, 4.0f, 5.0f});
    test_case.add_expected_output<float>(shape, {0.3333333f, 0.5f, 0.6f, 1.3333333f, 1.25f, 1.2f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_dangling_parameter) {
    auto model = convert_model("dangling_parameter.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>({-1.0f, 2.0f, -3.0f});
    test_case.add_expected_output<float>(Shape{3}, {1.0f, 2.0f, 3.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_inbounds) {
    auto model = convert_model("test_clip_inbounds.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<int32_t> data{-1, 0, 1, -9999, 9999};
    test_case.add_input<int32_t>(data);
    test_case.add_expected_output<int32_t>(Shape{data.size()}, data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_no_min_no_max) {
    auto model = convert_model("clip_no_min_no_max.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data{-1.6f, -0.1f, 10.f, 0.f, -10.f, 1.99f, 2.015f, 3.f};

    test_case.add_input<float>(data);

    test_case.add_expected_output<float>(Shape{2, 4}, data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_no_min_no_max_inf) {
    auto model = convert_model("clip_no_min_no_max.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data{std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity(),
                                  static_cast<float>(std::numeric_limits<float>::max()),
                                  std::numeric_limits<float>::min(),
                                  std::numeric_limits<float>::max(),
                                  std::numeric_limits<float>::lowest(),
                                  0.f,
                                  -1.f};

    const std::vector<float> expected_output{std::numeric_limits<float>::max(),
                                             std::numeric_limits<float>::lowest(),
                                             std::numeric_limits<float>::max(),
                                             std::numeric_limits<float>::min(),
                                             std::numeric_limits<float>::max(),
                                             std::numeric_limits<float>::lowest(),
                                             0.f,
                                             -1.f};

    test_case.add_input<float>(data);

    test_case.add_expected_output<float>(Shape{2, 4}, expected_output);
    test_case.run_with_tolerance_as_fp(0.f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_no_min_set_max) {
    auto model = convert_model("clip_no_min_set_max.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data{-1.6f, -0.1f, 10.f, 0.f, -10.f, 1.99f, 2.015f, 3.f};
    const std::vector<float> max_val{2.01f};
    const std::vector<float> output{-1.6f, -0.1f, 2.01f, 0.f, -10.f, 1.99f, 2.01f, 2.01f};

    test_case.add_input<float>(data);
    test_case.add_input<float>(max_val);

    test_case.add_expected_output<float>(Shape{2, 4}, output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_set_min_no_max) {
    auto model = convert_model("clip_set_min_no_max.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data{-1.6f, -0.1f, 10.f, 0.f, -10.f, 1.99f, 2.015f, 3.f};
    const std::vector<float> min_val{-1.59f};
    const std::vector<float> output{-1.59f, -0.1f, 10.f, 0.f, -1.59f, 1.99f, 2.015f, 3.f};

    test_case.add_input<float>(data);
    test_case.add_input<float>(min_val);

    test_case.add_expected_output<float>(Shape{2, 4}, output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_no_min_no_max_int64) {
    auto model = convert_model("clip_no_min_no_max_int64.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<int64_t> data{INT64_MAX, INT64_MIN, INT32_MAX, INT32_MIN, 0, -1, 1, 0};

    test_case.add_input<int64_t>(data);

    test_case.add_expected_output<int64_t>(Shape{2, 4}, data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_no_min_set_max_int64) {
    auto model = convert_model("clip_no_min_set_max_int64.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<int64_t> data{INT64_MAX, INT64_MIN, INT32_MAX, INT32_MIN, 0, -1, 1, 0};
    const std::vector<int64_t> max_val{INT32_MAX};
    const std::vector<int64_t> output{INT32_MAX, INT64_MIN, INT32_MAX, INT32_MIN, 0, -1, 1, 0};

    test_case.add_input<int64_t>(data);
    test_case.add_input<int64_t>(max_val);

    test_case.add_expected_output<int64_t>(Shape{2, 4}, output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_set_min_no_max_initializers) {
    auto model = convert_model("clip_set_min_no_max_initializers.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data{-1.6f, -0.1f, 10.f, 0.f, -10.f, 1.99f, 2.015f, 3.f};
    const std::vector<float> output{-1.59f, -0.1f, 10.f, 0.f, -1.59f, 1.99f, 2.015f, 3.f};

    test_case.add_input<float>(data);

    test_case.add_expected_output<float>(Shape{2, 4}, output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_set_min_set_max) {
    auto model = convert_model("clip_set_min_set_max.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data{-1.6f, -0.1f, 10.f, 0.f, -10.f, 1.99f, 2.015f, 3.f};
    const std::vector<float> min_val{-1.59f};
    const std::vector<float> max_val{2.01f};
    const std::vector<float> output{-1.59f, -0.1f, 2.01f, 0.f, -1.59f, 1.99f, 2.01f, 2.01f};

    test_case.add_input<float>(data);
    test_case.add_input<float>(min_val);
    test_case.add_input<float>(max_val);

    test_case.add_expected_output<float>(Shape{2, 4}, output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_clip_set_min_set_max_initializers) {
    auto model = convert_model("clip_set_min_set_max_initializers.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data{-1.6f, -0.1f, 10.f, 0.f, -10.f, 1.99f, 2.015f, 3.f};
    const std::vector<float> output{-1.59f, -0.1f, 2.01f, 0.f, -1.59f, 1.99f, 2.01f, 2.01f};

    test_case.add_input<float>(data);

    test_case.add_expected_output<float>(Shape{2, 4}, output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_mvn_v6) {
    auto model = convert_model("mvn_v6.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0.8439683f,  0.5665144f, 0.05836735f, 0.02916367f, 0.12964272f, 0.5060197f, 0.79538304f,
                                0.9411346f,  0.9546573f, 0.17730942f, 0.46192095f, 0.26480448f, 0.6746842f, 0.01665257f,
                                0.62473077f, 0.9240844f, 0.9722341f,  0.11965699f, 0.41356155f, 0.9129373f, 0.59330076f,
                                0.81929934f, 0.7862604f, 0.11799799f, 0.69248444f, 0.54119414f, 0.07513223f});
    test_case.add_expected_output<float>(
        Shape{3, 3, 3, 1},
        {1.3546423f,  0.33053496f, -1.5450814f,  -1.2106764f,  -0.8925952f,  0.29888135f, 0.38083088f,
         0.81808794f, 0.85865635f, -1.1060555f,  -0.05552877f, -0.78310335f, 0.83281356f, -1.250282f,
         0.67467856f, 0.7669372f,  0.9113869f,   -1.6463585f,  -0.23402764f, 1.6092131f,  0.42940593f,
         1.2906139f,  1.1860244f,  -0.92945826f, 0.0721334f,   -0.38174f,    -1.7799333f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout1_no_training_no_return_mask) {
    auto model = convert_model("dropout1_no_training_no_return_mask.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data(3 * 4 * 5, 2.0f);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(Shape{3, 4, 5}, data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout1_no_training_return_mask) {
    auto model = convert_model("dropout1_no_training_return_mask.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data(3 * 4 * 5, 2.0f);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(Shape{3, 4, 5}, data);
    test_case.add_expected_output<int32_t>(Shape{3, 4, 5},
                                           std::vector<int32_t>(3 * 4 * 5, 1));  // // bool converted to i32
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout7_no_return_mask) {
    auto model = convert_model("dropout7_no_return_mask.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data(3 * 4 * 5, 2.0f);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(Shape{3, 4, 5}, data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout12_no_training_no_return_mask) {
    auto model = convert_model("dropout12_no_training_no_return_mask.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data(3 * 4 * 5, 2.0f);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(Shape{3, 4, 5}, data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout12_no_training_return_mask) {
    auto model = convert_model("dropout12_no_training_return_mask.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const std::vector<float> data(3 * 4 * 5, 2.0f);
    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(Shape{3, 4, 5}, data);
    test_case.add_expected_output<int32_t>(Shape{3, 4, 5},
                                           std::vector<int32_t>(3 * 4 * 5, 1));  // bool converted to i32
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout12_no_traning_no_const_rato) {
    auto model = convert_model("dropout12_no_traning_no_const_rato.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1, 2, 3, 4});
    // test_case.add_input<float>(Shape{}, {0.5}); // ratio input is ignored

    test_case.add_expected_output<float>(Shape{1, 4}, {1., 2., 3., 4.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout12_training_mode) {
    try {
        auto model = convert_model("dropout12_training_mode.onnx");
        FAIL() << "Expected exception was not thrown";
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(e.what(), std::string("Training mode is not supported for Dropout op"));
    } catch (...) {
        FAIL() << "Expected ov::Exception was not thrown";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_dropout12_not_const_training_mode) {
    try {
        auto model = convert_model("dropout12_not_const_training_mode.onnx");
        FAIL() << "Expected exception was not thrown";
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(e.what(), std::string("Non-constant training_mode input is not supported."));
    } catch (...) {
        FAIL() << "Expected ov::Exception was not thrown";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_multiple_slices_last_layer) {
    std::vector<float> data(1 * 30 * 320 * 320);
    std::fill(data.begin(), data.end(), 1.f);

    const auto model = convert_model("multiple_slices_last_layer.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    std::vector<float> o1(1 * 320 * 320 * 21);
    std::fill(o1.begin(), o1.end(), 1.f);

    std::vector<float> o2(1 * 320 * 320 * 9);
    std::fill(o2.begin(), o2.end(), 1.f);

    test_case.add_input<float>(data);
    test_case.add_expected_output<float>(Shape{1, 320, 320, 21}, o1);
    test_case.add_expected_output<float>(Shape{1, 320, 320, 9}, o2);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_slice_const_axes_source) {
    auto model = convert_model("slice_const_axes_source.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    test_case.add_expected_output<float>(Shape{2, 2}, {2.f, 3.f, 6.f, 7.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_softmax_crossentropy_loss_mean) {
    auto model = convert_model("softmax_crossentropy_loss_mean.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({0.54881352186203f,
                                0.7151893377304077f,
                                0.6027633547782898f,
                                0.5448831915855408f,
                                0.42365479469299316f,
                                0.6458941102027893f,
                                0.4375872015953064f,
                                0.891772985458374f,
                                0.9636627435684204f,
                                0.3834415078163147f,
                                0.7917250394821167f,
                                0.5288949012756348f,
                                0.5680445432662964f,
                                0.9255966544151306f,
                                0.07103605568408966f});
    test_case.add_input<int64_t>({1, 4, 3});
    test_case.add_expected_output<float>(Shape{}, {1.561384797096252441f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_negativelog_likelihood_loss) {
    auto model = convert_model("negativelog_likelihood_loss.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({
        0.54881352186203f,    0.7151893377304077f,   0.6027633547782898f, 0.5448831915855408f, 0.42365479469299316f,
        0.6458941102027893f,  0.4375872015953064f,   0.891772985458374f,  0.9636627435684204f, 0.3834415078163147f,
        0.7917250394821167f,  0.5288949012756348f,   0.5680445432662964f, 0.9255966544151306f, 0.07103605568408966f,
        0.08712930232286453f, 0.020218396559357643f, 0.832619845867157f,  0.7781567573547363f, 0.8700121641159058f,
        0.978618323802948f,   0.7991585731506348f,   0.4614793658256531f, 0.7805292010307312f, 0.11827442795038223f,
        0.6399210095405579f,  0.14335328340530396f,  0.9446688890457153f, 0.5218483209609985f, 0.4146619439125061f,
    });
    test_case.add_input<int64_t>({3, 3, 2, 4, 2, 0});
    test_case.add_expected_output<float>(Shape{}, {-0.531306922435760498f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_fill_input_as_shape_default_value) {
    auto model = convert_model("constant_fill_input_as_shape_default_value.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{1, 2, 3}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_fill_input_as_shape_u8_type) {
    auto model = convert_model("constant_fill_input_as_shape_u8_type.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<uint8_t>(Shape{3, 1, 2}, {3, 3, 3, 3, 3, 3});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_fill_extra_shape) {
    auto model = convert_model("constant_fill_extra_shape.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{3, 1, 2, 2, 1}, std::vector<float>(12, 3.0f));
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_fill_shape_attribute) {
    auto model = convert_model("constant_fill_shape_attribute.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<int32_t>(Shape{2, 3, 4}, std::vector<int32_t>(24, 5));
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_float_tensor) {
    auto model = convert_model("constant_float_tensor.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{2, 3}, {0.0f, 0.5f, 1.f, 1.5f, 2.f, 2.5f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_bfloat_tensor) {
    auto model = convert_model("constant_bfloat_tensor.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<bfloat16>(Shape{2, 3}, {0.f, 5.f, 10.f, 15.f, 20.f, 25.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_float_scalar) {
    auto model = convert_model("constant_float_scalar.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{}, {0.5f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_float_array) {
    auto model = convert_model("constant_float_array.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{3}, {0.5f, 1.f, 1.5f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_integer_scalar) {
    auto model = convert_model("constant_integer_scalar.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<std::int64_t>(Shape{}, {1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_integer_array) {
    auto model = convert_model("constant_integer_array.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<std::int64_t>(Shape{3}, {0, 1, 2});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_float_2x2) {
    auto model = convert_model("constant_sparse_tensor.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{2, 2}, {0.f, 5.f, 0.f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_float_3x4) {
    auto model = convert_model("constant_sparse_tensor_float_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{3, 4}, {1.f, 0.f, 0.f, 8.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 3.f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_float_3x4_linearized_indices) {
    auto model = convert_model("constant_sparse_tensor_float_3x4_linearized_indices.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{3, 4}, {1.f, 0.f, 0.f, 8.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 3.f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_int32_3x4) {
    auto model = convert_model("constant_sparse_tensor_int32_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<int32_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_int64_3x4) {
    auto model = convert_model("constant_sparse_tensor_int64_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<int64_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_boolean_3x4) {
    auto model = convert_model("constant_sparse_tensor_boolean_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<bool>(Shape{3, 4}, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_float16_3x4) {
    auto model = convert_model("constant_sparse_tensor_float16_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<ov::float16>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_double_3x4) {
    auto model = convert_model("constant_sparse_tensor_double_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<double>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_int8_3x4) {
    auto model = convert_model("constant_sparse_tensor_int8_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<int8_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_int16_3x4) {
    auto model = convert_model("constant_sparse_tensor_int16_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<int16_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_uint8_3x4) {
    auto model = convert_model("constant_sparse_tensor_uint8_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<uint8_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_uint16_3x4) {
    auto model = convert_model("constant_sparse_tensor_uint16_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<uint16_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_uint32_3x4) {
    auto model = convert_model("constant_sparse_tensor_uint32_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<uint32_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_uint64_3x4) {
    auto model = convert_model("constant_sparse_tensor_uint64_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<uint64_t>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_bfloat16_3x4) {
    auto model = convert_model("constant_sparse_tensor_bfloat16_3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<ov::bfloat16>(Shape{3, 4}, {1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 3, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_float_8x17) {
    auto model = convert_model("constant_sparse_tensor_float_8x17.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(
        Shape{8, 17},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
         0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f,
         0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f,
         0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f,
         0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f,
         0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
         0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_float_2x3x4) {
    auto model = convert_model("constant_sparse_tensor_float_2x3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(Shape{2, 3, 4}, {1.f, 0.f, 0.f, 8.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 3.f, 0.f,
                                                          0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 3.f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_sparse_tensor_float_2x2x3x4) {
    auto model = convert_model("constant_sparse_tensor_float_2x2x3x4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<float>(
        Shape{2, 2, 3, 4},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 2.f, 3.f, 0.f, 0.f, 0.f, 0.f,
         0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 8.f, 0.f, 1.f, 2.f, 0.f,
         0.f, 0.f, 3.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 2.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_einsum_sum) {
    auto model = convert_model("einsum_sum.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{3, 4},
                               {1.764052345967664f,
                                0.4001572083672233f,
                                0.9787379841057392f,
                                2.240893199201458f,
                                1.8675579901499675f,
                                -0.977277879876411f,
                                0.9500884175255894f,
                                -0.1513572082976979f,
                                -0.10321885179355784f,
                                0.41059850193837233f,
                                0.144043571160878f,
                                1.454273506962975f});
    test_case.add_expected_output<float>(Shape{3}, {5.3838407376420845f, 1.689011319501448f, 1.9056967282686674f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_float16_tensor_as_int32) {
    const auto model = convert_model("conv_fp16_W_as_int32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    // clang-format off
    test_case.add_input<ov::float16>(Shape{1, 1, 4, 4},
            {   0,  1,  2,  3,
                4,  5,  6,  7,
                8,  9,  10, 11,
                12, 13, 14, 15  });
    /* filters
            [[[[0.25, 0.5, 0.25],
               [0.5,  1.0, 0.5],
               [0.25, 0.5, 0.25]]]] */
    test_case.add_expected_output<ov::float16>(Shape{1, 1, 2, 2},
            {   20, 24,
                36, 40  });
    // clang-format on
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_pool_3d) {
    const auto model = convert_model("max_pool_3d.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>(Shape{1, 3, 3}, {-1, 0, 1, 20, -20, 10, 0, 2, 1});
    test_case.add_expected_output<int32_t>(Shape{1, 3, 2}, {0, 1, 20, 10, 2, 2});
    test_case.add_expected_output<int64_t>(Shape{1, 3, 2}, {1, 2, 3, 5, 7, 7});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_pool_4d_ceil_mode) {
    const auto model = convert_model("max_pool_4d_ceil_mode.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>(Shape{1, 1, 4, 4}, gen_range<int32_t>(16, 1));
    test_case.add_expected_output<int32_t>(Shape{1, 1, 2, 2}, {11, 12, 15, 16});
    test_case.add_expected_output<int64_t>(Shape{1, 1, 2, 2}, {10, 11, 14, 15});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_pool_4d_dilations) {
    const auto model = convert_model("max_pool_4d_dilations.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int32_t>(Shape{1, 1, 4, 4}, {9, 10, 11, 12, 1, 2, 3, 4, 16, 14, 15, 13, 5, 6, 8, 7});
    test_case.add_expected_output<int32_t>(Shape{1, 1, 2, 2}, {16, 14, 8, 7});
    test_case.add_expected_output<int64_t>(Shape{1, 1, 2, 2}, {8, 9, 14, 15});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_pool_4d_strides) {
    // kernel: 3x3
    // strides: 3, 3
    // explicit pads: 2, 2, 2, 2
    const auto model = convert_model("max_pool_4d_strides.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int8_t>(Shape{1, 1, 5, 5}, gen_range<int8_t>(25, 1));
    test_case.add_expected_output<int8_t>(Shape{1, 1, 3, 3}, {1, 4, 5, 16, 19, 20, 21, 24, 25});
    test_case.add_expected_output<int64_t>(Shape{1, 1, 3, 3}, {0, 3, 4, 15, 18, 19, 20, 23, 24});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_pool_4d_ceil_strides) {
    // kernel: 3x3
    // strides: 2, 2
    // ceil_mode: 1
    const auto model = convert_model("max_pool_4d_ceil_strides.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        Shape{1, 1, 4, 4},
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
    test_case.add_expected_output<float>(Shape{1, 1, 2, 2}, {11.0f, 12.0f, 15.0f, 16.0f});
    test_case.add_expected_output<int64_t>(Shape{1, 1, 2, 2}, {10, 11, 14, 15});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_random_uniform) {
    const auto model = convert_model("random_uniform.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    if (std::string("${BACKEND_NAME}") == std::string("IE_GPU")) {
        test_case.add_expected_output<float>(Shape{2, 2}, {40.96875f, 43.4375f, 49.4375f, 45.46875f});
    } else {
        test_case.add_expected_output<float>(Shape{2, 2}, {43.70129f, 45.26042f, 43.48503f, 46.43743f});
    }

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_random_uniform_like) {
    const auto model = convert_model("random_uniform_like.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2, 2}, {41, 42, 43, 44});

    if (std::string("${BACKEND_NAME}") == std::string("IE_GPU")) {
        test_case.add_expected_output<float>(Shape{2, 2}, {40.96875f, 43.4375f, 49.4375f, 45.46875f});
    } else {
        test_case.add_expected_output<float>(Shape{2, 2}, {43.70129f, 45.26042f, 43.48503f, 46.43743f});
    }

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_random_normal) {
    const auto model = convert_model("random_normal.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    if (std::string("${BACKEND_NAME}") == std::string("IE_GPU")) {
        test_case.add_expected_output<float>(Shape{2, 2}, {77.351875f, 74.047821f, -5.996780f, 13.922290f});
    } else {
        test_case.add_expected_output<float>(Shape{2, 2}, {30.357481f, 72.41268f, 12.999034f, 70.04985f});
    }

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_random_normal_like) {
    const auto model = convert_model("random_normal_like.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2, 2}, {0, 0, 0, 0});

    if (std::string("${BACKEND_NAME}") == std::string("IE_GPU")) {
        test_case.add_expected_output<float>(Shape{2, 2}, {77.351875f, 74.047821f, -5.996780f, 13.922290f});
    } else {
        test_case.add_expected_output<float>(Shape{2, 2}, {30.357481f, 72.41268f, 12.999034f, 70.04985f});
    }

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_decomposition) {
    const auto model = convert_model("bernoulli_seed_dynamic.onnx");

    const auto input = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{Dimension::dynamic()});
    const auto shape = std::make_shared<op::v3::ShapeOf>(input);
    const auto low = op::v0::Constant::create(element::f32, Shape{}, {0.0f});
    const auto high = op::v0::Constant::create(element::f32, Shape{}, {1.0f});
    // ONNX float seed is passed bit-wise as op_seed.
    const float onnx_seed = 1.5f;
    uint32_t op_seed = 0;
    std::memcpy(&op_seed, &onnx_seed, sizeof(op_seed));
    const auto samples = std::make_shared<op::v8::RandomUniform>(shape, low, high, element::f32, 0, op_seed);
    const auto mask = std::make_shared<op::v1::Less>(samples, input);
    const auto output = std::make_shared<op::v1::ConvertLike>(mask, input);
    const auto model_ref = std::make_shared<Model>(OutputVector{output}, ParameterVector{input});

    const auto res = FunctionsComparator::with_default()
                         .enable(FunctionsComparator::ATTRIBUTES)
                         .enable(FunctionsComparator::CONST_VALUES)
                         .disable(FunctionsComparator::TENSOR_NAMES)(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_degenerate_probabilities) {
    const auto model = convert_model("bernoulli.onnx");
    EXPECT_EQ(model->get_output_element_type(0), element::f32);
    EXPECT_EQ(model->get_output_partial_shape(0), PartialShape({2, 4}));

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2, 4}, {0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f});
    test_case.add_expected_output<float>(Shape{2, 4}, {0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_f16) {
    ov::frontend::FrontEnd::Ptr front_end;
    auto input_model = load_model("bernoulli.onnx", &front_end);
    input_model->set_element_type(input_model->get_place_by_tensor_name("x"), element::f16);
    const auto model = front_end->convert(input_model);
    EXPECT_EQ(model->get_output_element_type(0), element::f16);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::float16>(Shape{2, 4}, {0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f});
    test_case.add_expected_output<ov::float16>(Shape{2, 4}, {0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_double_opset22) {
    const auto model = convert_model("bernoulli_double_opset22.onnx");
    EXPECT_EQ(model->get_output_element_type(0), element::f64);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<double>(Shape{6}, {1.0, 0.0, 1.0, 1.0, 0.0, 0.0});
    test_case.add_expected_output<double>(Shape{6}, {1.0, 0.0, 1.0, 1.0, 0.0, 0.0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_bf16_opset22) {
    ov::frontend::FrontEnd::Ptr front_end;
    auto input_model = load_model("bernoulli_double_opset22.onnx", &front_end);
    input_model->set_element_type(input_model->get_place_by_tensor_name("x"), element::bf16);
    const auto model = front_end->convert(input_model);
    EXPECT_EQ(model->get_output_element_type(0), element::bf16);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::bfloat16>(Shape{6}, {1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f});
    test_case.add_expected_output<ov::bfloat16>(Shape{6}, {1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f});
    test_case.run();
}

// Mirrors ov::test::TestCase: TEMPLATE is not registered in ov::Core by default.
static ov::Core create_core_with_template_plugin() {
    ov::Core core;
    try {
        core.register_plugin(
            ov::util::make_plugin_library_name(ov::test::utils::getExecutableDirectory(),
                                               std::string("openvino_template_plugin") + OV_BUILD_POSTFIX),
            "TEMPLATE");
    } catch (...) {
    }
    return core;
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_bf16_precision) {
    constexpr size_t half = 20000;
    std::vector<ov::bfloat16> probabilities(half, ov::bfloat16(1.0f / 256.0f));
    probabilities.resize(2 * half, ov::bfloat16(1.0f));

    auto core = create_core_with_template_plugin();
    const auto infer = [&](const std::shared_ptr<Model>& model) {
        auto request = core.compile_model(model, s_device).create_infer_request();
        request.set_input_tensor(Tensor(element::bf16, Shape{probabilities.size()}, probabilities.data()));
        request.infer();
        const auto& output = request.get_output_tensor();
        return std::vector<ov::bfloat16>(output.data<ov::bfloat16>(), output.data<ov::bfloat16>() + output.get_size());
    };
    const auto check_result = [&](const std::vector<ov::bfloat16>& result) {
        ASSERT_EQ(result.size(), probabilities.size());
        EXPECT_TRUE(std::all_of(result.begin() + half, result.end(), [](ov::bfloat16 value) {
            return value == ov::bfloat16(1.0f);
        }));
        const auto low_probability_mean = std::accumulate(result.begin(),
                                                          result.begin() + half,
                                                          0.0f,
                                                          [](float sum, ov::bfloat16 value) {
                                                              return sum + static_cast<float>(value);
                                                          }) /
                                          half;
        EXPECT_NEAR(low_probability_mean, 1.0f / 256.0f, 0.001f);
    };

    ov::frontend::FrontEnd::Ptr front_end;
    auto input_model = load_model("bernoulli_seed_dynamic.onnx", &front_end);
    input_model->set_element_type(input_model->get_place_by_tensor_name("x"), element::bf16);
    check_result(infer(front_end->convert(input_model)));

    const auto dynamic_model = convert_model("bernoulli_unknown_input_type.onnx");
    dynamic_model->get_parameters().at(0)->set_element_type(element::bf16);
    dynamic_model->validate_nodes_and_infer_types();
    check_result(infer(dynamic_model));
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_dtype_int32) {
    const auto model = convert_model("bernoulli_dtype_int32.onnx");
    EXPECT_EQ(model->get_output_element_type(0), element::i32);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f});
    test_case.add_expected_output<int32_t>(Shape{6}, {0, 1, 1, 0, 1, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_dtype_bool) {
    const auto model = convert_model("bernoulli_dtype_bool.onnx");
    EXPECT_EQ(model->get_output_element_type(0), element::boolean);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f});
    test_case.add_expected_output<bool>(Shape{6}, {1, 1, 0, 0, 1, 0});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_unknown_input_type) {
    const auto model = convert_model("bernoulli_unknown_input_type.onnx");
    EXPECT_TRUE(model->get_output_element_type(0).is_dynamic());

    model->get_parameters().at(0)->set_element_type(element::f32);
    model->validate_nodes_and_infer_types();
    EXPECT_EQ(model->get_output_element_type(0), element::f32);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f});
    test_case.add_expected_output<float>(Shape{6}, {0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_seed_dynamic_shape) {
    const auto model = convert_model("bernoulli_seed_dynamic.onnx");
    EXPECT_EQ(model->get_output_partial_shape(0), PartialShape{Dimension::dynamic()});

    // The first half is sampled with p = 0.25 and the second half with p = 0.75.
    constexpr size_t half = 5000;
    std::vector<float> probabilities(half, 0.25f);
    probabilities.resize(2 * half, 0.75f);

    auto core = create_core_with_template_plugin();
    const auto infer = [&]() {
        auto request = core.compile_model(model, s_device).create_infer_request();
        request.set_input_tensor(ov::Tensor(element::f32, Shape{probabilities.size()}, probabilities.data()));
        request.infer();
        const auto& output = request.get_output_tensor();
        EXPECT_EQ(output.get_shape(), Shape{probabilities.size()});
        return std::vector<float>(output.data<float>(), output.data<float>() + output.get_size());
    };

    const auto result = infer();
    ASSERT_EQ(result.size(), probabilities.size());
    EXPECT_EQ(result, infer()) << "The same seed must produce the same samples";
    EXPECT_TRUE(std::all_of(result.begin(), result.end(), [](float v) {
        return v == 0.0f || v == 1.0f;
    }));

    const auto low_p_mean = std::accumulate(result.begin(), result.begin() + half, 0.0f) / half;
    const auto high_p_mean = std::accumulate(result.begin() + half, result.end(), 0.0f) / half;
    EXPECT_NEAR(low_p_mean, 0.25f, 0.03f);
    EXPECT_NEAR(high_p_mean, 0.75f, 0.03f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bernoulli_explicit_zero_seed) {
    const std::vector<float> probabilities(1000, 0.5f);
    auto core = create_core_with_template_plugin();
    const auto convert_and_infer = [&]() {
        const auto model = convert_model("bernoulli_seed_zero.onnx");
        EXPECT_EQ(count_ops_of_type<op::v8::RandomUniform>(model), 1);
        for (const auto& op : model->get_ordered_ops()) {
            if (const auto random_uniform = ov::as_type_ptr<op::v8::RandomUniform>(op)) {
                EXPECT_NE(random_uniform->get_global_seed(), 0u);
                EXPECT_EQ(random_uniform->get_op_seed(), 0u);
            }
        }
        auto request = core.compile_model(model, s_device).create_infer_request();
        request.set_input_tensor(Tensor(element::f32, Shape{probabilities.size()}, probabilities.data()));
        request.infer();
        const auto& output = request.get_output_tensor();
        return std::vector<float>(output.data<float>(), output.data<float>() + output.get_size());
    };

    EXPECT_EQ(convert_and_infer(), convert_and_infer()) << "An explicit zero seed must be deterministic";
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_embedding_bag_packed_sum_2fin) {
    const auto model = convert_model("aten_embedding_sum_packed_2in.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5, 2}, {-0.2f, -0.6f, -0.1f, -0.4f, -1.9f, -1.8f, -1.f, 1.5f, 0.8f, -0.7f});
    test_case.add_input<int32_t>(Shape{3, 2}, {0, 2, 1, 2, 3, 4});  // indices

    test_case.add_expected_output<float>(Shape{3, 2}, {-2.1f, -2.4f, -2.f, -2.2f, -0.19999999f, 0.8f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_embedding_bag_packed_sum_3fin_offsets_none) {
    const auto model = convert_model("aten_embedding_sum_packed_3in_offset_none.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5, 2}, {-0.2f, -0.6f, -0.1f, -0.4f, -1.9f, -1.8f, -1.f, 1.5f, 0.8f, -0.7f});
    test_case.add_input<int32_t>(Shape{3, 2}, {0, 2, 1, 2, 3, 4});  // indices

    test_case.add_expected_output<float>(Shape{3, 2}, {-2.1f, -2.4f, -2.f, -2.2f, -0.19999999f, 0.8f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_embedding_bag_packed_sum_4fin_per_sample_weights) {
    const auto model = convert_model("aten_embedding_sum_packed_4in_per_sample_weights.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5, 2}, {-0.2f, -0.6f, -0.1f, -0.4f, -1.9f, -1.8f, -1.f, 1.5f, 0.8f, -0.7f});
    test_case.add_input<int32_t>(Shape{3, 2}, {0, 2, 1, 2, 3, 4});                  // indices
    test_case.add_input<float>(Shape{3, 2}, {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f});  // per_sample_weights

    test_case.add_expected_output<float>(Shape{3, 2}, {-1.05f, -1.2f, -1.f, -1.1f, -0.09999999f, 0.4f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_embedding_bag_packed_sum_4in_two_none) {
    const auto model = convert_model("aten_embedding_sum_packed_4in_two_none.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5, 2}, {-0.2f, -0.6f, -0.1f, -0.4f, -1.9f, -1.8f, -1.f, 1.5f, 0.8f, -0.7f});
    test_case.add_input<int32_t>(Shape{3, 2}, {0, 2, 1, 2, 3, 4});  // indices

    test_case.add_expected_output<float>(Shape{3, 2}, {-2.1f, -2.4f, -2.f, -2.2f, -0.19999999f, 0.8f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_embedding_bag_offsets_sum_3in) {
    const auto model = convert_model("aten_embedding_sum_offset_3in.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5, 2}, {-0.2f, -0.6f, -0.1f, -0.4f, -1.9f, -1.8f, -1.f, 1.5f, 0.8f, -0.7f});
    test_case.add_input<int32_t>(Shape{4}, {0, 2, 3, 4});  // indices
    test_case.add_input<int32_t>(Shape{3}, {0, 2, 2});     // offsets

    test_case.add_expected_output<float>(Shape{3, 2}, {-2.1f, -2.4f, 0.f, 0.f, -0.2f, 0.8f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_embedding_bag_offsets_sum_4in) {
    const auto model = convert_model("aten_embedding_sum_offset_4in.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5, 2}, {-0.2f, -0.6f, -0.1f, -0.4f, -1.9f, -1.8f, -1.f, 1.5f, 0.8f, -0.7f});
    test_case.add_input<int32_t>(Shape{4}, {0, 2, 3, 4});            // indices
    test_case.add_input<int32_t>(Shape{3}, {0, 2, 2});               // offsets
    test_case.add_input<float>(Shape{4}, {0.5f, 0.5f, 0.5f, 0.5f});  // per_sample_weights

    test_case.add_expected_output<float>(Shape{3, 2}, {-1.05f, -1.2f, 0.f, 0.f, -0.09999999f, 0.4f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_embedding_bag_many_node_outputs) {
    const auto model = convert_model("aten_embedding_sum_many_outputs.onnx");

    // 4 outputs in onnx Node (1 connected and 3 not connected)
    EXPECT_EQ(model->outputs().size(), 1);
    EXPECT_EQ(model->get_results().size(), 1);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5, 2}, {-0.2f, -0.6f, -0.1f, -0.4f, -1.9f, -1.8f, -1.f, 1.5f, 0.8f, -0.7f});
    test_case.add_input<int32_t>(Shape{4}, {0, 2, 3, 4});  // indices
    test_case.add_input<int32_t>(Shape{3}, {0, 2, 2});     // offsets

    test_case.add_expected_output<float>(Shape{3, 2}, {-2.1f, -2.4f, 0.f, 0.f, -0.2f, 0.8f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_unsupported_embedding_mode) {
    try {
        const auto model = convert_model("aten_unsupported_embedding_mode.onnx");
        FAIL() << "Expected exception was not thrown.";
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(
            e.what(),
            std::string(
                "Unsupported mode, only `0` (sum) is supported as ATen embedding_bag `mode` attribute. Got: 1"));
    } catch (...) {
        FAIL() << "Other exception than expected was thrown.";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_aten_unsupported_operator) {
    try {
        const auto model = convert_model("aten_unsupported_operator.onnx");
        FAIL() << "Expected exception was not thrown.";
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(
            e.what(),
            std::string(
                "Only `embedding_bag` is supported as ATen `operator` attribute. Got: test_unsupported_operator"));
    } catch (...) {
        FAIL() << "Other exception than expected was thrown.";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unsqueeze_ai_onnx_domain) {
    auto model = convert_model("unsqueeze_ai_onnx_domain.onnx");

    auto input = ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
                     .get_vector();

    auto expected_output =
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(input);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unsqueeze_default_domain) {
    auto model = convert_model("unsqueeze_default_domain.onnx");

    auto input = ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
                     .get_vector();

    auto expected_output =
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(input);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unsqueeze_default_domain_opset13) {
    auto model = convert_model("unsqueeze_default_domain_opset13.onnx");

    auto input = ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
                     .get_vector();
    auto expected_output =
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(input);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unsqueeze_ai_onnx_domain_opset13) {
    auto model = convert_model("unsqueeze_ai_onnx_domain_opset13.onnx");

    auto input = ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                              {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
                     .get_vector();
    auto expected_output =
        ov::test::NDArray<float, 4>({{{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}},
                                      {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}}})
            .get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(input);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_expand_failsafe_node) {
    const auto model = convert_model("expand_failsafe_node.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const auto input_data = std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f};
    test_case.add_input<float>(input_data);
    // the target shape is an empty constant so the Expand operation should not modify the input shape
    test_case.add_expected_output<float>(input_data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_expand_scalar_failsafe_node) {
    const auto model = convert_model("expand_scalar_failsafe_node.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const auto input_data = std::vector<float>{1.0f};
    test_case.add_input<float>(input_data);
    // the target shape is an empty constant so the Expand operation should not modify the input shape
    test_case.add_expected_output<float>(input_data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_expand_scalar_failsafe_node_ort_mem) {
    const auto model = convert_model("expand_scalar_failsafe_node_ort_mem.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const auto input_data = std::vector<float>{1.0f};
    test_case.add_input<float>(input_data);
    // the target shape is an empty constant so the Expand operation should not modify the input shape
    test_case.add_expected_output<float>(input_data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_tile_scalar_empty_repeats) {
    const auto model = convert_model("tile_scalar_empty_repeats.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    const auto input_data = std::vector<float>{3.5f};
    test_case.add_input<float>(input_data);
    test_case.add_expected_output<float>(input_data);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_fib_like) {
    const auto model = convert_model("scan15_fib_like.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{}, {0});
    test_case.add_input<float>(Shape{}, {1});
    test_case.add_input<float>(Shape{10}, std::vector<float>(10, 1));

    test_case.add_expected_output<float>(Shape{}, {55});
    test_case.add_expected_output<float>(Shape{}, {89});
    test_case.add_expected_output<float>(Shape{10}, {1., 2., 3., 5., 8., 13., 21., 34., 55., 89.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_fib_like_out_rev) {
    const auto model = convert_model("scan15_fib_like_out_rev.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{}, {0});
    test_case.add_input<float>(Shape{}, {1});
    test_case.add_input<float>(Shape{10}, std::vector<float>(10, 1));

    test_case.add_expected_output<float>(Shape{}, {55});
    test_case.add_expected_output<float>(Shape{}, {89});
    test_case.add_expected_output<float>(Shape{10}, {89., 55., 34., 21., 13., 8., 5., 3., 2., 1.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_fib_like_input_rev) {
    const auto model = convert_model("scan15_fib_like_input_rev.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{}, {0});
    test_case.add_input<float>(Shape{}, {1});
    test_case.add_input<float>(Shape{10},
                               std::vector<float>{0.f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f});

    test_case.add_expected_output<float>(Shape{}, {0.14897026f});
    test_case.add_expected_output<float>(Shape{}, {0.f});
    test_case.add_expected_output<float>(
        Shape{10},
        {0.9f, 1.52f, 1.694f, 1.9284f, 1.8112f, 1.4958401f, 0.9921121f, 0.49759045f, 0.14897026f, 0.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_fib_like_input_out_rev) {
    const auto model = convert_model("scan15_fib_like_input_out_rev.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{}, {0});
    test_case.add_input<float>(Shape{}, {1});
    test_case.add_input<float>(Shape{10},
                               std::vector<float>{0.f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f});

    test_case.add_expected_output<float>(Shape{}, {0.14897026f});
    test_case.add_expected_output<float>(Shape{}, {0.});
    test_case.add_expected_output<float>(
        Shape{10},
        {0.f, 0.14897026f, 0.49759045f, 0.9921121f, 1.4958401f, 1.8112f, 1.9284f, 1.694f, 1.52f, 0.9f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_ND_mixed_ones) {
    const auto model = convert_model("scan15_ND_mixed.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 2}, {0, 0, 0, 0, 0, 0});
    test_case.add_input<float>(Shape{1, 3, 2}, {1, 1, 1, 1, 1, 1});
    test_case.add_input<float>(Shape{1, 3, 5, 2}, std::vector<float>(30, 1));  // multiply by one
    test_case.add_input<float>(Shape{1, 5, 3, 2}, std::vector<float>(30, 1));  // div by one

    test_case.add_expected_output<float>(Shape{1, 3, 2}, {5., 5., 5., 5., 5., 5.});
    test_case.add_expected_output<float>(Shape{1, 3, 2}, {8., 8., 8., 8., 8., 8.});
    test_case.add_expected_output<float>(Shape{1, 3, 2, 5},
                                         {8., 5., 3., 2., 1., 8., 5., 3., 2., 1., 8., 5., 3., 2., 1.,
                                          8., 5., 3., 2., 1., 8., 5., 3., 2., 1., 8., 5., 3., 2., 1.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15f_ND_mixed_vals) {
    const auto model = convert_model("scan15_ND_mixed.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 2}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    test_case.add_input<float>(Shape{1, 3, 2}, {1.f, 1.f, 1.f, 1.f, 1.f, 1.f});
    std::vector<float> sequence_vals{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.f,
                                     1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f, 1.7f, 1.8f, 1.9f, 2.f,
                                     2.1f, 2.2f, 2.3f, 2.4f, 2.5f, 2.6f, 2.7f, 2.8f, 2.9f, 3.f};
    test_case.add_input<float>(Shape{1, 3, 5, 2}, sequence_vals);  // multiply factor (reverse)
    test_case.add_input<float>(Shape{1, 5, 3, 2}, sequence_vals);  // div factor

    test_case.add_expected_output<float>(Shape{1, 3, 2},
                                         {2.7327938f, 2.1428573f, 21.070545f, 16.92727f, 49.765778f, 41.444443f});
    test_case.add_expected_output<float>(Shape{1, 3, 2},
                                         {0.40161943f, 0.5274726f, 16.80789f, 14.025973f, 59.98805f, 50.518517f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 2, 5},
        {0.40161943f, 2.7327938f, 7.3076925f, 10.f,       9.f,        0.5274726f, 2.1428573f, 4.714286f,
         6.f,         5.f,        16.80789f,  21.070545f, 20.185184f, 13.851851f, 6.333333f,  14.025973f,
         16.92727f,   15.799998f, 10.799999f, 5.f,        59.98805f,  49.765778f, 33.074867f, 16.690908f,
         5.8f,        50.518517f, 41.444443f, 27.444445f, 14.f,       5.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_ND_mixed_vals_neg_axes) {
    // Negative indices for scan_input_axes and scan_output_axes attributes
    const auto model = convert_model("scan15_ND_mixed_neg_axes.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 2}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    test_case.add_input<float>(Shape{1, 3, 2}, {1.f, 1.f, 1.f, 1.f, 1.f, 1.f});
    std::vector<float> sequence_vals{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.f,
                                     1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f, 1.7f, 1.8f, 1.9f, 2.f,
                                     2.1f, 2.2f, 2.3f, 2.4f, 2.5f, 2.6f, 2.7f, 2.8f, 2.9f, 3.f};
    test_case.add_input<float>(Shape{1, 3, 5, 2}, sequence_vals);  // multiply factor (reverse)
    test_case.add_input<float>(Shape{1, 5, 3, 2}, sequence_vals);  // div factor

    test_case.add_expected_output<float>(Shape{1, 3, 2},
                                         {2.7327938f, 2.1428573f, 21.070545f, 16.92727f, 49.765778f, 41.444443f});
    test_case.add_expected_output<float>(Shape{1, 3, 2},
                                         {0.40161943f, 0.5274726f, 16.80789f, 14.025973f, 59.98805f, 50.518517f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 2, 5},
        {0.40161943f, 2.7327938f, 7.3076925f, 10.f,       9.f,        0.5274726f, 2.1428573f, 4.714286f,
         6.f,         5.f,        16.80789f,  21.070545f, 20.185184f, 13.851851f, 6.333333f,  14.025973f,
         16.92727f,   15.799998f, 10.799999f, 5.f,        59.98805f,  49.765778f, 33.074867f, 16.690908f,
         5.8f,        50.518517f, 41.444443f, 27.444445f, 14.f,       5.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_dyn_rank_vals) {
    const auto model = convert_model("scan15_dyn_rank.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 2}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    test_case.add_input<float>(Shape{1, 3, 2}, {1.f, 1.f, 1.f, 1.f, 1.f, 1.f});
    std::vector<float> sequence_vals{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.f,
                                     1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f, 1.7f, 1.8f, 1.9f, 2.f,
                                     2.1f, 2.2f, 2.3f, 2.4f, 2.5f, 2.6f, 2.7f, 2.8f, 2.9f, 3.f};
    test_case.add_input<float>(Shape{1, 3, 5, 2}, sequence_vals);  // multiply factor (reverse)
    test_case.add_input<float>(Shape{1, 5, 3, 2}, sequence_vals);  // div factor

    test_case.add_expected_output<float>(Shape{1, 3, 2},
                                         {2.7327938f, 2.1428573f, 21.070545f, 16.92727f, 49.765778f, 41.444443f});
    test_case.add_expected_output<float>(Shape{1, 3, 2},
                                         {0.40161943f, 0.5274726f, 16.80789f, 14.025973f, 59.98805f, 50.518517f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 2, 5},
        {0.40161943f, 2.7327938f, 7.3076925f, 10.f,       9.f,        0.5274726f, 2.1428573f, 4.714286f,
         6.f,         5.f,        16.80789f,  21.070545f, 20.185184f, 13.851851f, 6.333333f,  14.025973f,
         16.92727f,   15.799998f, 10.799999f, 5.f,        59.98805f,  49.765778f, 33.074867f, 16.690908f,
         5.8f,        50.518517f, 41.444443f, 27.444445f, 14.f,       5.f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_dyn_rank_vals_neg_axes) {
    // Negative indices for scan_input_axes and scan_output_axes attributes
    try {
        const auto model = convert_model("scan15_dyn_rank_neg_axes.onnx");
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(e.what(), std::string("Rank must be static in order to normalize negative axis"));
    } catch (...) {
        FAIL() << "Expected exception was not thrown.";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan15_ND_b4_input_rev_vals) {
    const auto model = convert_model("scan15_ND_b4_input_rev.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{4, 3, 2}, std::vector<float>(24, 0.f));
    test_case.add_input<float>(Shape{4, 3, 2}, std::vector<float>(24, 1.f));
    std::vector<float> sequence_vals{
        0.1f,  0.2f,  0.3f,  0.4f,  0.5f, 0.6f,  0.7f,  0.8f,  0.9f,  1.f,   1.1f,  1.2f,  1.3f,  1.4f,  1.5f,
        1.6f,  1.7f,  1.8f,  1.9f,  2.f,  2.1f,  2.2f,  2.3f,  2.4f,  2.5f,  2.6f,  2.7f,  2.8f,  2.9f,  3.f,
        3.1f,  3.2f,  3.3f,  3.4f,  3.5f, 3.6f,  3.7f,  3.8f,  3.9f,  4.f,   4.1f,  4.2f,  4.3f,  4.4f,  4.5f,
        4.6f,  4.7f,  4.8f,  4.9f,  5.f,  5.1f,  5.2f,  5.3f,  5.4f,  5.5f,  5.6f,  5.7f,  5.8f,  5.9f,  6.f,
        6.1f,  6.2f,  6.3f,  6.4f,  6.5f, 6.6f,  6.7f,  6.8f,  6.9f,  7.f,   7.1f,  7.2f,  7.3f,  7.4f,  7.5f,
        7.6f,  7.7f,  7.8f,  7.9f,  8.f,  8.1f,  8.2f,  8.3f,  8.4f,  8.5f,  8.6f,  8.7f,  8.8f,  8.9f,  9.f,
        9.1f,  9.2f,  9.3f,  9.4f,  9.5f, 9.6f,  9.7f,  9.8f,  9.9f,  10.f,  10.1f, 10.2f, 10.3f, 10.4f, 10.5f,
        10.6f, 10.7f, 10.8f, 10.9f, 11.f, 11.1f, 11.2f, 11.3f, 11.4f, 11.5f, 11.6f, 11.7f, 11.8f, 11.9f, 12.f};
    test_case.add_input<float>(Shape{4, 5, 3, 2}, sequence_vals);  // multiply factor (areverse)
    test_case.add_input<float>(Shape{4, 5, 3, 2}, sequence_vals);  // div factor

    test_case.add_expected_output<float>(
        Shape{4, 3, 2},
        {61.210526f, 33.2f,      23.857145f, 19.181818f, 16.373913f, 14.5f,      6.8880844f, 6.83f,
         6.7754016f, 6.7239814f, 6.6754713f, 6.6296296f, 5.9686656f, 5.953226f,  5.9382715f, 5.9237804f,
         5.9097314f, 5.896105f,  5.652082f,  5.645059f,  5.638186f,  5.6314588f, 5.624872f,  5.618421f});
    test_case.add_expected_output<float>(
        Shape{4, 3, 2},
        {6.271278f, 6.2461543f, 6.2433867f, 6.2545457f, 6.2744985f, 6.3f,       6.9531364f, 6.970527f,
         6.987378f, 7.003712f,  7.019554f,  7.034921f,  7.30868f,   7.3164845f, 7.324116f,  7.3315806f,
         7.338885f, 7.346032f,  7.485426f,  7.489783f,  7.494067f,  7.49828f,   7.5024257f, 7.506502f});
    test_case.add_expected_output<float>(
        Shape{5, 4, 3, 2},
        {25.f,       13.f,       9.f,        7.f,        5.8f,       5.f,        1.7741936f, 1.75f,      1.7272727f,
         1.7058823f, 1.6857144f, 1.6666667f, 1.3934426f, 1.3870969f, 1.3809522f, 1.375f,     1.3692307f, 1.3636364f,
         1.2637362f, 1.2608696f, 1.2580644f, 1.2553192f, 1.2526315f, 1.25f,      70.57143f,  35.f,       23.333334f,
         17.6f,      14.218181f, 12.f,       3.6739323f, 3.618421f,  3.5664334f, 3.5176468f, 3.471777f,  3.4285717f,
         2.822119f,  2.8083491f, 2.7950313f, 2.7821426f, 2.7696643f, 2.757576f,  2.543786f,  2.5377107f, 2.5317693f,
         2.5259573f, 2.520271f,  2.514706f,  95.57143f,  47.999996f, 32.333336f, 24.6f,      20.01818f,  17.f,
         5.448126f,  5.368421f,  5.293706f,  5.223529f,  5.157491f,  5.0952387f, 4.215562f,  4.195446f,  4.1759834f,
         4.1571426f, 4.138895f,  4.1212125f, 3.8075223f, 3.7985802f, 3.7898335f, 3.7812767f, 3.7729027f, 3.764706f,
         61.210526f, 33.2f,      23.857145f, 19.181818f, 16.373913f, 14.5f,      6.8880844f, 6.83f,      6.7754016f,
         6.7239814f, 6.6754713f, 6.6296296f, 5.9686656f, 5.953226f,  5.9382715f, 5.9237804f, 5.9097314f, 5.896105f,
         5.652082f,  5.645059f,  5.638186f,  5.6314588f, 5.624872f,  5.618421f,  6.271278f,  6.2461543f, 6.2433867f,
         6.2545457f, 6.2744985f, 6.3f,       6.9531364f, 6.970527f,  6.987378f,  7.003712f,  7.019554f,  7.034921f,
         7.30868f,   7.3164845f, 7.324116f,  7.3315806f, 7.338885f,  7.346032f,  7.485426f,  7.489783f,  7.494067f,
         7.49828f,   7.5024257f, 7.506502f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan8_ND_b4_ones) {
    const auto model = convert_model("scan8_ND_b4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{4, 3, 2}, std::vector<float>(24, 0));
    test_case.add_input<float>(Shape{4, 3, 2}, std::vector<float>(24, 1));
    std::vector<float> sequence_vals(120, 1);
    test_case.add_input<float>(Shape{4, 5, 3, 2}, sequence_vals);  // multiply by one
    test_case.add_input<float>(Shape{4, 5, 3, 2}, sequence_vals);  // div by one

    test_case.add_expected_output<float>(Shape{4, 3, 2}, {5., 5., 5., 5., 5., 5., 5., 5., 5., 5., 5., 5.,
                                                          5., 5., 5., 5., 5., 5., 5., 5., 5., 5., 5., 5.});
    test_case.add_expected_output<float>(Shape{4, 3, 2}, {8., 8., 8., 8., 8., 8., 8., 8., 8., 8., 8., 8.,
                                                          8., 8., 8., 8., 8., 8., 8., 8., 8., 8., 8., 8.});
    test_case.add_expected_output<float>(
        Shape{4, 5, 3, 2},
        {1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 3., 3., 3., 3., 3., 3., 5., 5., 5., 5., 5., 5.,
         8., 8., 8., 8., 8., 8., 1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 3., 3., 3., 3., 3., 3.,
         5., 5., 5., 5., 5., 5., 8., 8., 8., 8., 8., 8., 1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2.,
         3., 3., 3., 3., 3., 3., 5., 5., 5., 5., 5., 5., 8., 8., 8., 8., 8., 8., 1., 1., 1., 1., 1., 1.,
         2., 2., 2., 2., 2., 2., 3., 3., 3., 3., 3., 3., 5., 5., 5., 5., 5., 5., 8., 8., 8., 8., 8., 8.});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan8_ND_b4_input_rev_vals) {
    const auto model = convert_model("scan8_ND_b4_input_rev.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{4, 3, 2}, std::vector<float>(24, 0.f));
    test_case.add_input<float>(Shape{4, 3, 2}, std::vector<float>(24, 1.f));
    std::vector<float> sequence_vals{
        0.1f,  0.2f,  0.3f,  0.4f,  0.5f, 0.6f,  0.7f,  0.8f,  0.9f,  1.f,   1.1f,  1.2f,  1.3f,  1.4f,  1.5f,
        1.6f,  1.7f,  1.8f,  1.9f,  2.f,  2.1f,  2.2f,  2.3f,  2.4f,  2.5f,  2.6f,  2.7f,  2.8f,  2.9f,  3.f,
        3.1f,  3.2f,  3.3f,  3.4f,  3.5f, 3.6f,  3.7f,  3.8f,  3.9f,  4.f,   4.1f,  4.2f,  4.3f,  4.4f,  4.5f,
        4.6f,  4.7f,  4.8f,  4.9f,  5.f,  5.1f,  5.2f,  5.3f,  5.4f,  5.5f,  5.6f,  5.7f,  5.8f,  5.9f,  6.f,
        6.1f,  6.2f,  6.3f,  6.4f,  6.5f, 6.6f,  6.7f,  6.8f,  6.9f,  7.f,   7.1f,  7.2f,  7.3f,  7.4f,  7.5f,
        7.6f,  7.7f,  7.8f,  7.9f,  8.f,  8.1f,  8.2f,  8.3f,  8.4f,  8.5f,  8.6f,  8.7f,  8.8f,  8.9f,  9.f,
        9.1f,  9.2f,  9.3f,  9.4f,  9.5f, 9.6f,  9.7f,  9.8f,  9.9f,  10.f,  10.1f, 10.2f, 10.3f, 10.4f, 10.5f,
        10.6f, 10.7f, 10.8f, 10.9f, 11.f, 11.1f, 11.2f, 11.3f, 11.4f, 11.5f, 11.6f, 11.7f, 11.8f, 11.9f, 12.f};
    test_case.add_input<float>(Shape{4, 5, 3, 2}, sequence_vals);  // multiply factor (reverse)
    test_case.add_input<float>(Shape{4, 5, 3, 2}, sequence_vals);  // div factor

    test_case.add_expected_output<float>(
        Shape{4, 3, 2},
        {61.210526f, 33.2f,      23.857145f, 19.181818f, 16.373913f, 14.5f,      6.8880844f, 6.83f,
         6.7754016f, 6.7239814f, 6.6754713f, 6.6296296f, 5.9686656f, 5.953226f,  5.9382715f, 5.9237804f,
         5.9097314f, 5.896105f,  5.652082f,  5.645059f,  5.638186f,  5.6314588f, 5.624872f,  5.618421f});
    test_case.add_expected_output<float>(
        Shape{4, 3, 2},
        {6.271278f, 6.2461543f, 6.2433867f, 6.2545457f, 6.2744985f, 6.3f,       6.9531364f, 6.970527f,
         6.987378f, 7.003712f,  7.019554f,  7.034921f,  7.30868f,   7.3164845f, 7.324116f,  7.3315806f,
         7.338885f, 7.346032f,  7.485426f,  7.489783f,  7.494067f,  7.49828f,   7.5024257f, 7.506502f});
    test_case.add_expected_output<float>(
        Shape{4, 5, 3, 2},
        {25.f,       13.f,       9.f,        7.f,        5.8f,       5.f,        70.57143f,  35.f,       23.333334f,
         17.6f,      14.218181f, 12.f,       95.57143f,  47.999996f, 32.333336f, 24.6f,      20.01818f,  17.f,
         61.210526f, 33.2f,      23.857145f, 19.181818f, 16.373913f, 14.5f,      6.271278f,  6.2461543f, 6.2433867f,
         6.2545457f, 6.2744985f, 6.3f,       1.7741936f, 1.75f,      1.7272727f, 1.7058823f, 1.6857144f, 1.6666667f,
         3.6739323f, 3.618421f,  3.5664334f, 3.5176468f, 3.471777f,  3.4285717f, 5.448126f,  5.368421f,  5.293706f,
         5.223529f,  5.157491f,  5.0952387f, 6.8880844f, 6.83f,      6.7754016f, 6.7239814f, 6.6754713f, 6.6296296f,
         6.9531364f, 6.970527f,  6.987378f,  7.003712f,  7.019554f,  7.034921f,  1.3934426f, 1.3870969f, 1.3809522f,
         1.375f,     1.3692307f, 1.3636364f, 2.822119f,  2.8083491f, 2.7950313f, 2.7821426f, 2.7696643f, 2.757576f,
         4.215562f,  4.195446f,  4.1759834f, 4.1571426f, 4.138895f,  4.1212125f, 5.9686656f, 5.953226f,  5.9382715f,
         5.9237804f, 5.9097314f, 5.896105f,  7.30868f,   7.3164845f, 7.324116f,  7.3315806f, 7.338885f,  7.346032f,
         1.2637362f, 1.2608696f, 1.2580644f, 1.2553192f, 1.2526315f, 1.25f,      2.543786f,  2.5377107f, 2.5317693f,
         2.5259573f, 2.520271f,  2.514706f,  3.8075223f, 3.7985802f, 3.7898335f, 3.7812767f, 3.7729027f, 3.764706f,
         5.652082f,  5.645059f,  5.638186f,  5.6314588f, 5.624872f,  5.618421f,  7.485426f,  7.489783f,  7.494067f,
         7.49828f,   7.5024257f, 7.506502f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_scan8_ND_b4_seq_lens) {
    // ONNX Scan-8 can has optional `sequence_lens` input, the input was removed since ONNX Scan-9
    try {
        const auto model = convert_model("scan8_ND_b4_seq_lens.onnx");
    } catch (const ov::Exception& e) {
        EXPECT_HAS_SUBSTRING(e.what(), std::string(" ONNX Scan-8 `sequence_lens` input is not supported. "));
    } catch (...) {
        FAIL() << "Expected exception was not thrown.";
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_softsign) {
    auto model = convert_model("softsign.onnx");

    Inputs inputs{std::vector<float>{1.0f, 0.1f, 20.0f, 12.0f, -12.0f, -0.2f, 0.5f, 100.0f, 0.0f, -1.0f}};

    std::vector<float> output{0.5f,
                              0.09090909f,
                              0.95238096f,
                              0.9230769f,
                              -0.9230769f,
                              -0.16666666f,
                              0.33333334f,
                              0.990099f,
                              0.f,
                              -0.5f};

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_grid_sample) {
    const auto model = convert_model("grid_sample.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 4, 4}, gen_range<float>(16));
    test_case.add_input<float>(
        Shape{1, 6, 6, 2},
        {-1.0000f, -1.0000f, -0.6000f, -1.0000f, -0.2000f, -1.0000f, 0.2000f,  -1.0000f, 0.6000f,  -1.0000f, 1.0000f,
         -1.0000f, -1.0000f, -0.6000f, -0.6000f, -0.6000f, -0.2000f, -0.6000f, 0.2000f,  -0.6000f, 0.6000f,  -0.6000f,
         1.0000f,  -0.6000f, -1.0000f, -0.2000f, -0.6000f, -0.2000f, -0.2000f, -0.2000f, 0.2000f,  -0.2000f, 0.6000f,
         -0.2000f, 1.0000f,  -0.2000f, -1.0000f, 0.2000f,  -0.6000f, 0.2000f,  -0.2000f, 0.2000f,  0.2000f,  0.2000f,
         0.6000f,  0.2000f,  1.0000f,  0.2000f,  -1.0000f, 0.6000f,  -0.6000f, 0.6000f,  -0.2000f, 0.6000f,  0.2000f,
         0.6000f,  0.6000f,  0.6000f,  1.0000f,  0.6000f,  -1.0000f, 1.0000f,  -0.6000f, 1.0000f,  -0.2000f, 1.0000f,
         0.2000f,  1.0000f,  0.6000f,  1.0000f,  1.0000f,  1.0000});

    test_case.add_expected_output<float>(
        Shape{1, 1, 6, 6},
        {0.0000f,  0.1500f,  0.5500f, 0.9500f, 1.3500f,  0.7500f, 0.6000f, 1.5000f,  2.3000f,
         3.1000f,  3.9000f,  2.1000f, 2.2000f, 4.7000f,  5.5000f, 6.3000f, 7.1000f,  3.7000f,
         3.8000f,  7.9000f,  8.7000f, 9.5000f, 10.3000f, 5.3000f, 5.4000f, 11.1000f, 11.9000f,
         12.7000f, 13.5000f, 6.9000f, 3.0000f, 6.1500f,  6.5500f, 6.9500f, 7.3500f,  3.7500});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_grid_sample_opset20_linear) {
    const auto model = convert_model("grid_sample_opset20.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 4, 4}, gen_range<float>(16));
    test_case.add_input<float>(
        Shape{1, 6, 6, 2},
        {-1.0000f, -1.0000f, -0.6000f, -1.0000f, -0.2000f, -1.0000f, 0.2000f,  -1.0000f, 0.6000f,  -1.0000f, 1.0000f,
         -1.0000f, -1.0000f, -0.6000f, -0.6000f, -0.6000f, -0.2000f, -0.6000f, 0.2000f,  -0.6000f, 0.6000f,  -0.6000f,
         1.0000f,  -0.6000f, -1.0000f, -0.2000f, -0.6000f, -0.2000f, -0.2000f, -0.2000f, 0.2000f,  -0.2000f, 0.6000f,
         -0.2000f, 1.0000f,  -0.2000f, -1.0000f, 0.2000f,  -0.6000f, 0.2000f,  -0.2000f, 0.2000f,  0.2000f,  0.2000f,
         0.6000f,  0.2000f,  1.0000f,  0.2000f,  -1.0000f, 0.6000f,  -0.6000f, 0.6000f,  -0.2000f, 0.6000f,  0.2000f,
         0.6000f,  0.6000f,  0.6000f,  1.0000f,  0.6000f,  -1.0000f, 1.0000f,  -0.6000f, 1.0000f,  -0.2000f, 1.0000f,
         0.2000f,  1.0000f,  0.6000f,  1.0000f,  1.0000f,  1.0000});

    test_case.add_expected_output<float>(
        Shape{1, 1, 6, 6},
        {0.0000f,  0.1500f,  0.5500f, 0.9500f, 1.3500f,  0.7500f, 0.6000f, 1.5000f,  2.3000f,
         3.1000f,  3.9000f,  2.1000f, 2.2000f, 4.7000f,  5.5000f, 6.3000f, 7.1000f,  3.7000f,
         3.8000f,  7.9000f,  8.7000f, 9.5000f, 10.3000f, 5.3000f, 5.4000f, 11.1000f, 11.9000f,
         12.7000f, 13.5000f, 6.9000f, 3.0000f, 6.1500f,  6.5500f, 6.9500f, 7.3500f,  3.7500});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_grid_sample_opset20_cubic) {
    const auto model = convert_model("grid_sample_opset20_cubic.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 4, 4}, gen_range<float>(16));
    test_case.add_input<float>(
        Shape{1, 6, 6, 2},
        {-1.0000f, -1.0000f, -0.6000f, -1.0000f, -0.2000f, -1.0000f, 0.2000f,  -1.0000f, 0.6000f,  -1.0000f, 1.0000f,
         -1.0000f, -1.0000f, -0.6000f, -0.6000f, -0.6000f, -0.2000f, -0.6000f, 0.2000f,  -0.6000f, 0.6000f,  -0.6000f,
         1.0000f,  -0.6000f, -1.0000f, -0.2000f, -0.6000f, -0.2000f, -0.2000f, -0.2000f, 0.2000f,  -0.2000f, 0.6000f,
         -0.2000f, 1.0000f,  -0.2000f, -1.0000f, 0.2000f,  -0.6000f, 0.2000f,  -0.2000f, 0.2000f,  0.2000f,  0.2000f,
         0.6000f,  0.2000f,  1.0000f,  0.2000f,  -1.0000f, 0.6000f,  -0.6000f, 0.6000f,  -0.2000f, 0.6000f,  0.2000f,
         0.6000f,  0.6000f,  0.6000f,  1.0000f,  0.6000f,  -1.0000f, 1.0000f,  -0.6000f, 1.0000f,  -0.2000f, 1.0000f,
         0.2000f,  1.0000f,  0.6000f,  1.0000f,  1.0000f,  1.0000});

    test_case.add_expected_output<float>(
        Shape{1, 1, 6, 6},
        {-0.2344f, -0.3005f, 0.1930f, 0.5570f, 1.1332f,  0.6094f, 0.3594f, 1.2865f,  2.1882f,
         2.9965f,  4.4699f,  2.2330f, 2.1783f, 5.2767f,  5.6800f, 6.4080f, 8.1440f,  3.8658f,
         3.6343f,  8.5098f,  8.5920f, 9.3200f, 11.3770f, 5.3218f, 6.0939f, 14.0200f, 13.6572f,
         14.4655f, 17.2033f, 7.9675f, 3.1406f, 7.1937f,  6.9430f, 7.3070f, 8.6273f,  3.9844f});

    test_case.run_with_tolerance_as_fp(1.0e-3f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_grid_sample_opset20_5d_input_rejected) {
    EXPECT_THROW(convert_model("grid_sample_opset20_5d.onnx"), ov::Exception);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_concat_empty_init) {
    const auto model = convert_model("concat_empty_init.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int64_t>(Shape{2}, std::vector<int64_t>{1, 2});
    test_case.add_expected_output<int64_t>(Shape{2}, std::vector<int64_t>{1, 2});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_trilu_basic) {
    const auto model = convert_model("trilu_basic.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    // clang-format off
    test_case.add_input<float>(Shape{5, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20,
                           21, 22, 23, 24, 25});
    test_case.add_expected_output<float>(Shape{5, 5},
        std::vector<float>{ 1,  0,  0,  0,  0,
                            6,  7,  0,  0,  0,
                           11, 12, 13,  0,  0,
                           16, 17, 18, 19,  0,
                           21, 22, 23, 24, 25});
    // clang-format on
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_trilu_lower) {
    const auto model = convert_model("trilu_lower.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    // clang-format off
    test_case.add_input<float>(Shape{4, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20});
    test_case.add_input<int64_t>(Shape{}, {0}); // k
    test_case.add_expected_output<float>(Shape{4, 5},
        std::vector<float>{ 1,  0,  0,  0,  0,
                            6,  7,  0,  0,  0,
                           11, 12, 13,  0,  0,
                           16, 17, 18, 19,  0});
    test_case.run();

    test_case.add_input<float>(Shape{4, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20});
    test_case.add_input<int64_t>(Shape{}, {2}); // k
    test_case.add_expected_output<float>(Shape{4, 5},
        std::vector<float>{ 1,  2,  3,  0,  0,
                            6,  7,  8,  9,  0,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20});
    test_case.run();

    test_case.add_input<float>(Shape{4, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20});
    test_case.add_input<int64_t>(Shape{}, {-2}); // k
    test_case.add_expected_output<float>(Shape{4, 5},
        std::vector<float>{ 0,  0,  0,  0,  0,
                            0,  0,  0,  0,  0,
                           11,  0,  0,  0,  0,
                           16, 17,  0,  0,  0});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_trilu_upper) {
    const auto model = convert_model("trilu_upper.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    // clang-format off

    test_case.add_input<float>(Shape{5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            9, 10, 11, 12,
                           13, 14, 15, 16,
                           17, 18, 19, 20});
    test_case.add_input<int64_t>(Shape{}, {0}); // k
    test_case.add_expected_output<float>(Shape{5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            0,  6,  7,  8,
                            0,  0, 11, 12,
                            0,  0,  0, 16,
                            0,  0,  0,  0});
    test_case.run();

    test_case.add_input<float>(Shape{5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            9, 10, 11, 12,
                           13, 14, 15, 16,
                           17, 18, 19, 20});
    test_case.add_input<int64_t>(Shape{}, {1}); // k
    test_case.add_expected_output<float>(Shape{5, 4},
        std::vector<float>{ 0,  2,  3,  4,
                            0,  0,  7,  8,
                            0,  0,  0, 12,
                            0,  0,  0,  0,
                            0,  0,  0,  0});
    test_case.run();

    test_case.add_input<float>(Shape{5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            9, 10, 11, 12,
                           13, 14, 15, 16,
                           17, 18, 19, 20});
    test_case.add_input<int64_t>(Shape{}, {-1}); // k
    test_case.add_expected_output<float>(Shape{5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            0, 10, 11, 12,
                            0,  0, 15, 16,
                            0,  0,  0, 20});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_trilu_upper_3d) {
    const auto model = convert_model("trilu_upper_3d.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    // clang-format off

    test_case.add_input<float>(Shape{2, 5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            9, 10, 11, 12,
                           13, 14, 15, 16,
                           17, 18, 19, 20,

                           21, 22, 23, 24,
                           25, 26, 27, 28,
                           29, 30, 31, 32,
                           33, 34, 35, 36,
                           37, 38, 39, 40});
    test_case.add_input<int64_t>(Shape{}, {0}); // k
    test_case.add_expected_output<float>(Shape{2, 5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            0,  6,  7,  8,
                            0,  0, 11, 12,
                            0,  0,  0, 16,
                            0,  0,  0,  0,

                           21, 22, 23, 24,
                            0, 26, 27, 28,
                            0,  0, 31, 32,
                            0,  0,  0, 36,
                            0,  0,  0,  0});
    test_case.run();

    test_case.add_input<float>(Shape{2, 5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            9, 10, 11, 12,
                           13, 14, 15, 16,
                           17, 18, 19, 20,

                           21, 22, 23, 24,
                           25, 26, 27, 28,
                           29, 30, 31, 32,
                           33, 34, 35, 36,
                           37, 38, 39, 40});
    test_case.add_input<int64_t>(Shape{}, {2}); // k
    test_case.add_expected_output<float>(Shape{2, 5, 4},
        std::vector<float>{ 0,  0,  3,  4,
                            0,  0,  0,  8,
                            0,  0,  0,  0,
                            0,  0,  0,  0,
                            0,  0,  0,  0,

                            0,  0, 23, 24,
                            0,  0,  0, 28,
                            0,  0,  0,  0,
                            0,  0,  0,  0,
                            0,  0,  0,  0});
    test_case.run();

    test_case.add_input<float>(Shape{2, 5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            9, 10, 11, 12,
                           13, 14, 15, 16,
                           17, 18, 19, 20,

                           21, 22, 23, 24,
                           25, 26, 27, 28,
                           29, 30, 31, 32,
                           33, 34, 35, 36,
                           37, 38, 39, 40});
    test_case.add_input<int64_t>(Shape{}, {-2}); // k
    test_case.add_expected_output<float>(Shape{2, 5, 4},
        std::vector<float>{ 1,  2,  3,  4,
                            5,  6,  7,  8,
                            9, 10, 11, 12,
                            0, 14, 15, 16,
                            0,  0, 19, 20,

                           21, 22, 23, 24,
                           25, 26, 27, 28,
                           29, 30, 31, 32,
                            0, 34, 35, 36,
                            0,  0, 39, 40});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_trilu_lower_4d) {
    const auto model = convert_model("trilu_lower_4d.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20,

                           21, 22, 23, 24, 25,
                           26, 27, 28, 29, 30,
                           31, 32, 33, 34, 35,
                           36, 37, 38, 39, 40});
    test_case.add_input<int64_t>(Shape{}, {0}); // k
    test_case.add_expected_output<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 1,  0,  0,  0,  0,
                            6,  7,  0,  0,  0,
                           11, 12, 13,  0,  0,
                           16, 17, 18, 19,  0,

                           21,  0,  0,  0,  0,
                           26, 27,  0,  0,  0,
                           31, 32, 33,  0,  0,
                           36, 37, 38, 39,  0});
    test_case.run();

    test_case.add_input<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20,

                           21, 22, 23, 24, 25,
                           26, 27, 28, 29, 30,
                           31, 32, 33, 34, 35,
                           36, 37, 38, 39, 40});
    test_case.add_input<int64_t>(Shape{}, {1}); // k
    test_case.add_expected_output<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 1,  2,  0,  0,  0,
                            6,  7,  8,  0,  0,
                           11, 12, 13, 14,  0,
                           16, 17, 18, 19, 20,

                           21, 22,  0,  0,  0,
                           26, 27, 28,  0,  0,
                           31, 32, 33, 34,  0,
                           36, 37, 38, 39, 40});
    test_case.run();

    test_case.add_input<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20,

                           21, 22, 23, 24, 25,
                           26, 27, 28, 29, 30,
                           31, 32, 33, 34, 35,
                           36, 37, 38, 39, 40});
    test_case.add_input<int64_t>(Shape{}, {-1}); // k
    test_case.add_expected_output<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 0,  0,  0,  0,  0,
                            6,  0,  0,  0,  0,
                           11, 12,  0,  0,  0,
                           16, 17, 18,  0,  0,

                            0,  0,  0,  0,  0,
                           26,  0,  0,  0,  0,
                           31, 32,  0,  0,  0,
                           36, 37, 38,  0,  0});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_trilu_dynamic_shapes) {
    const auto model = convert_model("dynamic_shapes/trilu_lower.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 1,  2,  3,  4,  5,
                            6,  7,  8,  9, 10,
                           11, 12, 13, 14, 15,
                           16, 17, 18, 19, 20,

                           21, 22, 23, 24, 25,
                           26, 27, 28, 29, 30,
                           31, 32, 33, 34, 35,
                           36, 37, 38, 39, 40});
    test_case.add_input<int64_t>(Shape{}, {1}); // k
    test_case.add_expected_output<float>(Shape{2, 1, 4, 5},
        std::vector<float>{ 1,  2,  0,  0,  0,
                            6,  7,  8,  0,  0,
                           11, 12, 13, 14,  0,
                           16, 17, 18, 19, 20,

                           21, 22,  0,  0,  0,
                           26, 27, 28,  0,  0,
                           31, 32, 33, 34,  0,
                           36, 37, 38, 39, 40});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_is_finite) {
    const auto model = convert_model("is_finite.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(Shape{1, 2, 3}, {std::nanf(""), std::numeric_limits<float>::infinity(), -0.6000f, -1.0000f, std::nanf(""), -1.0000f});

    test_case.add_expected_output<bool>(
        Shape{1, 2, 3},
        {false, false, true, true, false, true});

    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_is_inf_default) {
    const auto model = convert_model("is_inf.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(
        Shape{2, 2, 2},
        std::vector<float>{ std::numeric_limits<float>::infinity(), 0.0000f,
                            std::numeric_limits<float>::max(), -0.5000f,
                            -std::numeric_limits<float>::infinity(), 1.0000f,
                            std::numeric_limits<float>::min(), std::nanf("")});
    test_case.add_expected_output<bool>(
        Shape{2, 2, 2},
        std::vector<bool>{true, false,
                          false, false,
                          true, false,
                          false, false});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_is_inf_negative_only) {
    const auto model = convert_model("is_inf_negative.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(
        Shape{2, 2, 2},
        std::vector<float>{ std::numeric_limits<float>::infinity(), 0.0000f,
                            std::numeric_limits<float>::max(), -0.5000f,
                            -std::numeric_limits<float>::infinity(), 1.0000f,
                            std::numeric_limits<float>::min(), std::nanf("")});
    test_case.add_expected_output<bool>(
        Shape{2, 2, 2},
        std::vector<bool>{false, false,
                          false, false,
                          true, false,
                          false, false});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_is_inf_positive_only) {
    const auto model = convert_model("is_inf_positive.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(
        Shape{2, 2, 2},
        std::vector<float>{ std::numeric_limits<float>::infinity(), 0.0000f,
                            std::numeric_limits<float>::max(), -0.5000f,
                            -std::numeric_limits<float>::infinity(), 1.0000f,
                            std::numeric_limits<float>::min(), std::nanf("")});
    test_case.add_expected_output<bool>(
        Shape{2, 2, 2},
        std::vector<bool>{true, false,
                          false, false,
                          false, false,
                          false, false});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_is_inf_detect_none) {
    const auto model = convert_model("is_inf_none.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(
        Shape{2, 2, 2},
        std::vector<float>{ std::numeric_limits<float>::infinity(), 0.0000f,
                            std::numeric_limits<float>::max(), -0.5000f,
                            -std::numeric_limits<float>::infinity(), 1.0000f,
                            std::numeric_limits<float>::min(), std::nanf("")});
    test_case.add_expected_output<bool>(
        Shape{2, 2, 2},
        std::vector<bool>{false, false,
                          false, false,
                          false, false,
                          false, false});
    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_is_nan) {
    const auto model = convert_model("is_nan.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    // clang-format off

    test_case.add_input<float>(Shape{1, 2, 3}, {std::nanf(""), std::nanf(""), -0.6000f, -1.0000f, std::nanf(""), -1.0000f});

    test_case.add_expected_output<bool>(
        Shape{1, 2, 3},
        {true, true, false, false, true, false});

    test_case.run();

    // clang-format on
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_squeeze_default_domain_opset13) {
    auto model = convert_model("squeeze_default_domain_opset13.onnx");

    auto input = ov::test::NDArray<float, 3>({{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}})
                     .get_vector();
    auto expected_output =
        ov::test::NDArray<float, 2>({{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(input);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_of_shape_empty_init) {
    auto model = convert_model("constant_of_shape_empty_init.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<int32_t>(Shape{}, {1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_constant_of_shape_null_node) {
    auto model = convert_model("constant_of_shape_null_node.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_expected_output<int32_t>(Shape{}, {1});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, cast_float32_to_int4) {
    auto model = convert_model("cast_float32_to_int4.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{4}, std::vector<float>{1.6f, 2.4f, -1.6f, -2.4f});
    test_case.add_expected_output<uint8_t>({0x22, 0xEE});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, cast_float32_to_int4_ties_to_even) {
    // ONNX int4 casting rounds ties to the nearest even integer (docs/technical/int4.md#cast).
    auto model = convert_model("cast_float32_to_int4_ties.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{4}, std::vector<float>{2.5f, 3.5f, -2.5f, -3.5f});
    test_case.add_expected_output<uint8_t>({0x42, 0xCE});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, castlike_float16_to_uint32) {
    auto model = convert_model("castlike_float16_to_uint32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<ov::float16>(Shape{1, 1, 2, 2}, std::vector<ov::float16>{1.5f, 2.3f, 3.f, 4.f});
    test_case.add_input<uint32_t>(Shape{4}, {1, 2, 3, 4});
    test_case.add_expected_output<uint32_t>(std::vector<uint32_t>{1, 2, 3, 4});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, castlike_float16_to_int64) {
    auto model = convert_model("castlike_float16_to_int64.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<ov::float16>(Shape{1, 1, 2, 2}, std::vector<ov::float16>{1.5f, 2.3f, 3.f, 4.f});
    test_case.add_input<int64_t>(Shape{4}, {1, 2, 3, 4});
    test_case.add_expected_output<int64_t>(std::vector<int64_t>{1, 2, 3, 4});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, DISABLED_castlike_int8_to_uint16) {
    auto model = convert_model("castlike_int8_to_uint16.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int8_t>(Shape{1, 1, 2, 2}, std::vector<int8_t>{-1, -2, 3, 4});
    test_case.add_input<uint16_t>(Shape{4}, {1, 2, 3, 4});
    test_case.add_expected_output<uint16_t>(std::vector<uint16_t>{65535, 65534, 3, 4});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, castlike_float64_to_int64) {
    auto model = convert_model("castlike_float64_to_int64.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<double>(Shape{1, 1, 2, 2}, std::vector<double>{1.5, 2.3, 3, 4});
    test_case.add_input<int64_t>(Shape{4}, {1, 2, 3, 4});
    test_case.add_expected_output<int64_t>(std::vector<int64_t>{1, 2, 3, 4});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, castlike_int8_to_float16) {
    auto model = convert_model("castlike_int8_to_float16.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int8_t>(Shape{1, 1, 2, 2}, std::vector<int8_t>{-127, -2, 3, 4});
    test_case.add_input<ov::float16>(Shape{4}, {1, 2, 3, 4});
    test_case.add_expected_output<ov::float16>(std::vector<ov::float16>{-127.0, -2.0, 3.0, 4.0});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, castlike_int32_to_float) {
    auto model = convert_model("castlike_int32_to_float64.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>(Shape{1, 1, 2, 2}, std::vector<int32_t>{-1, 2, 3, 4});
    test_case.add_input<float>(Shape{4}, {1, 2, 3, 4});
    test_case.add_expected_output<float>(std::vector<float>{-1.0f, 2.0f, 3.0f, 4.0f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, castlike_float64_to_int32) {
    auto model = convert_model("castlike_float64_to_int32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 1, 2, 2}, std::vector<float>{-107374.9876543f, -2.2f, 3.3f, 4.4f});
    test_case.add_input<int32_t>(Shape{4}, {1, 2, 3, 4});
    test_case.add_expected_output<int32_t>(std::vector<int32_t>{-107374, -2, 3, 4});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, DISABLED_castlike_float32_to_bfloat16) {
    auto model = convert_model("castlike_float32_to_bfloat16.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(
        Shape{3, 4},
        std::vector<float>{121.5f, 122.7f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.8f, 9.f, 10.f, 11.f, 12.f});
    test_case.add_input<bfloat16>(Shape{3, 4},
                                  {1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f, 9.5f, 10.5f, 11.5f, 12.5f});
    test_case.add_expected_output<bfloat16>(
        std::vector<bfloat16>{121.5f, 122.7f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.8f, 9.f, 10.f, 11.f, 12.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, DISABLED_castlike_bfloat16_to_float32) {
    auto model = convert_model("castlike_bfloat16_to_float32.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<bfloat16>(
        Shape{3, 4},
        std::vector<bfloat16>{121.5f, 122.7f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.8f, 9.f, 10.f, 11.f, 12.f});
    test_case.add_input<float>(Shape{3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    test_case.add_expected_output<float>(
        std::vector<float>{121.5f, 122.7f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.75f, 9.f, 10.f, 11.f, 12.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unique_3d_default_attributes) {
    auto model = convert_model("unique_3d_default_attributes.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({9, 12, 3, 121, 5, 4, 10, 9});
    test_case.add_expected_output<int32_t>(Shape{7}, {3, 4, 5, 9, 10, 12, 121});
    test_case.add_expected_output<int64_t>(Shape{7}, {2, 5, 4, 0, 6, 1, 3});
    test_case.add_expected_output<int64_t>(Shape{8}, {3, 5, 0, 6, 2, 1, 4, 3});
    test_case.add_expected_output<int64_t>(Shape{7}, {1, 1, 1, 2, 1, 1, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unique_1d_no_duplicates) {
    auto model = convert_model("unique_1d_no_duplicates.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({5, 4, 3, 2, 1});
    test_case.add_expected_output<int32_t>(Shape{5}, {5, 4, 3, 2, 1});
    test_case.add_expected_output<int64_t>(Shape{5}, {0, 1, 2, 3, 4});
    test_case.add_expected_output<int64_t>(Shape{5}, {0, 1, 2, 3, 4});
    test_case.add_expected_output<int64_t>(Shape{5}, {1, 1, 1, 1, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unique_1d_no_duplicates_sorted) {
    auto model = convert_model("unique_1d_no_duplicates_sorted.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({5, 4, 3, 2, 1});
    test_case.add_expected_output<int32_t>(Shape{5}, {1, 2, 3, 4, 5});
    test_case.add_expected_output<int64_t>(Shape{5}, {4, 3, 2, 1, 0});
    test_case.add_expected_output<int64_t>(Shape{5}, {4, 3, 2, 1, 0});
    test_case.add_expected_output<int64_t>(Shape{5}, {1, 1, 1, 1, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unique_3d_with_duplicates_and_axis) {
    auto model = convert_model("unique_3d_with_duplicates_and_axis.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6});
    test_case.add_expected_output<int32_t>(Shape{1, 2, 3}, {1, 2, 3, 4, 5, 6});
    test_case.add_expected_output<int64_t>(Shape{1}, {0});
    test_case.add_expected_output<int64_t>(Shape{2}, {0, 0});
    test_case.add_expected_output<int64_t>(Shape{1}, {2});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_unique_3d_with_duplicates_and_axis_2) {
    auto model = convert_model("unique_3d_with_duplicates_and_axis_2.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int32_t>({-1, 2, -1, 5, -3, 5, 7, -8, 7, 4, 4, 4});
    test_case.add_expected_output<int32_t>(Shape{2, 2, 2}, {-1, 2, 5, -3, 7, -8, 4, 4});
    test_case.add_expected_output<int64_t>(Shape{2}, {0, 1});
    test_case.add_expected_output<int64_t>(Shape{3}, {0, 1, 0});
    test_case.add_expected_output<int64_t>(Shape{2}, {2, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_blackmanwindow_periodic) {
    auto model = convert_model("blackmanwindow_periodic.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>({10});
    test_case.add_expected_output<float>(Shape{10},
                                         {-0.000000014901161f,
                                          0.040212844f,
                                          0.20077012f,
                                          0.50978714f,
                                          0.8492299f,
                                          0.99999994f,
                                          0.84922975f,
                                          0.5097869f,
                                          0.20077008f,
                                          0.040212862f});

    // GPU has an accuracy drop, need to use different tolerance
    if (std::string("${BACKEND_NAME}") != std::string("IE_GPU")) {
        test_case.run_with_tolerance_as_fp();
    } else {
        test_case.run_with_tolerance_as_fp(0.01f);
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_blackmanwindow_symmetric) {
    auto model = convert_model("blackmanwindow_symmetric.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>({10});
    test_case.add_expected_output<float>(Shape{10},
                                         {-0.00000001f,
                                          0.05086961f,
                                          0.25800052f,
                                          0.63000000f,
                                          0.95112991f,
                                          0.95112979f,
                                          0.62999994f,
                                          0.25800028f,
                                          0.05086958f,
                                          -0.00000001f});

    // GPU has an accuracy drop, need to use different tolerance
    if (std::string("${BACKEND_NAME}") != std::string("IE_GPU")) {
        test_case.run_with_tolerance_as_fp();
    } else {
        test_case.run_with_tolerance_as_fp(0.01f);
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_hammingwindow_periodic) {
    auto model = convert_model("hammingwindow_periodic.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>({10});
    test_case.add_expected_output<float>(Shape{10},
                                         {0.08695650f,
                                          0.17414439f,
                                          0.40240526f,
                                          0.68455124f,
                                          0.91281211f,
                                          1.00000000f,
                                          0.91281211f,
                                          0.68455112f,
                                          0.40240520f,
                                          0.17414442f});

    // GPU has an accuracy drop, need to use different tolerance
    if (std::string("${BACKEND_NAME}") != std::string("IE_GPU")) {
        test_case.run_with_tolerance_as_fp();
    } else {
        test_case.run_with_tolerance_as_fp(0.01f);
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_hammingwindow_symmetric) {
    auto model = convert_model("hammingwindow_symmetric.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>({10});
    test_case.add_expected_output<float>(Shape{10},
                                         {0.08695650f,
                                          0.19376230f,
                                          0.46420413f,
                                          0.77173913f,
                                          0.97246838f,
                                          0.97246838f,
                                          0.77173907f,
                                          0.46420389f,
                                          0.19376221f,
                                          0.08695650f});

    // GPU has an accuracy drop, need to use different tolerance
    if (std::string("${BACKEND_NAME}") != std::string("IE_GPU")) {
        test_case.run_with_tolerance_as_fp();
    } else {
        test_case.run_with_tolerance_as_fp(0.01f);
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_hannwindow_periodic) {
    auto model = convert_model("hannwindow_periodic.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>({10});
    test_case.add_expected_output<float>(Shape{10},
                                         {0.00000000f,
                                          0.09549150f,
                                          0.34549153f,
                                          0.65450853f,
                                          0.90450847f,
                                          1.00000000f,
                                          0.90450847f,
                                          0.65450835f,
                                          0.34549144f,
                                          0.09549153f});

    // GPU has an accuracy drop, need to use different tolerance
    if (std::string("${BACKEND_NAME}") != std::string("IE_GPU")) {
        test_case.run_with_tolerance_as_fp();
    } else {
        test_case.run_with_tolerance_as_fp(0.01f);
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_hannwindow_symmetric) {
    auto model = convert_model("hannwindow_symmetric.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>({10});
    test_case.add_expected_output<float>(Shape{10},
                                         {0.00000000f,
                                          0.11697778f,
                                          0.41317594f,
                                          0.75000000f,
                                          0.96984637f,
                                          0.96984625f,
                                          0.74999994f,
                                          0.41317570f,
                                          0.11697769f,
                                          0.00000000f});

    // GPU has an accuracy drop, need to use different tolerance
    if (std::string("${BACKEND_NAME}") != std::string("IE_GPU")) {
        test_case.run_with_tolerance_as_fp();
    } else {
        test_case.run_with_tolerance_as_fp(0.01f);
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_group_normalization_3grp_default_eps) {
    auto model = convert_model("group_normalization_3grp.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {-0.2261407f, -1.8793484f,  -0.37692875f, 0.8860143f,   0.05993791f,  -0.7634332f,  0.61080337f,  0.09776749f,
         0.5835062f,  -0.32338685f, -0.23485906f, -0.04752525f, 2.4905143f,   -0.11199934f, -0.20539412f, -2.4455426f,
         -0.5437323f, 0.51794696f,  -0.44127423f, 0.09666952f,  -0.09539367f, -1.962784f,   0.25065672f,  1.5909688f,
         0.927671f,   -0.46812922f, 0.2925484f,   -1.1766007f,  0.7675745f,   -0.94145614f, 1.1552521f,   1.6375796f,
         0.0198675f,  -0.45938072f, 0.43037328f,  0.37999842f,  -0.45021877f, -0.84925014f, 1.6790043f,   -1.0172538f,
         0.0493111f,  -0.53391f,    -0.08101435f, 0.14738432f,  -0.58910686f, 0.51673824f,  -1.7001126f,  -1.888597f});
    test_case.add_input<float>({2.4556813f, 0.12371606f, 1.5681714f});
    test_case.add_input<float>({0.79260737f, -0.74518913f, 1.370796f});

    test_case.add_expected_output<float>(
        Shape{2, 6, 2, 2},
        {0.70938545f,  -4.3442307f,  0.24844825f,  4.109082f,   1.5838864f,   -0.93303996f, 3.267802f,    1.6995258f,
         -0.6843487f,  -0.7732928f,  -0.76461035f, -0.7462375f, -0.49731785f, -0.75256085f, -0.7617206f,  -0.9814244f,
         0.5922366f,   2.3495553f,   0.76182777f,  1.652246f,   1.3343381f,   -1.7566144f,  1.9071295f,   4.1256485f,
         2.4563973f,   -1.0979934f,  0.8390641f,   -2.9021082f, 2.0487132f,   -2.3033152f,  3.03593f,     4.2641716f,
         -0.73710674f, -0.80988204f, -0.6747702f,  -0.6824198f, -0.8084908f,  -0.86908495f, -0.48516175f, -0.8945968f,
         2.4475086f,   1.3245938f,   2.1965842f,   2.6363354f,  1.2183195f,   3.3474774f,   -0.92077446f, -1.2836761f});

    test_case.run_with_tolerance_as_fp(0.000001f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_group_normalization_3grp_custom_eps) {
    auto model = convert_model("group_normalization_custom_eps.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.8079232f,  -0.2892469f,  2.0915377f,   -1.8837914f, 0.25869793f,  0.80542284f,  2.9528935f,  0.16081251f,
         0.10507602f, -1.7271832f,  -1.0217364f,  -1.1528395f, -0.69146425f, -2.4292548f,  -0.4232518f, 0.33357796f,
         -1.4946569f, -0.08947915f, -0.7962127f,  1.3765403f,  -0.1947846f,  0.30173305f,  0.08576944f, 0.8134404f,
         0.62960416f, -1.0745901f,  -0.27037576f, -0.3607608f, 0.14347585f,  1.4590056f,   -1.1309915f, 0.88850766f,
         0.5367185f,  -0.7771955f,  0.81048864f,  0.45839247f, 1.0398412f,   -0.21019235f, -1.037122f,  -0.36852306f,
         2.7608335f,  0.3126114f,   0.336343f,    0.76919895f, 0.58595645f,  0.71894723f,  -1.2922621f, -0.542859f});
    test_case.add_input<float>({-0.05215209f, -0.5643389f, -0.6959881f});
    test_case.add_input<float>({1.4327786f, 0.01641126f, -1.471873f});

    test_case.add_expected_output<float>(
        Shape{2, 6, 2, 2},
        {1.3937842f,   1.4702199f,  1.3834473f,   1.5283363f,   1.4502488f,   1.4303224f,  1.3520534f,   1.4538165f,
         -0.628196f,   0.5758153f,  0.11225323f,  0.19840352f,  -0.10477467f, 1.0371594f,  -0.281022f,   -0.77834874f,
         -0.22489226f, -1.3969909f, -0.8074844f,  -2.6198394f,  -1.3091526f,  -1.7233121f, -1.5431708f,  -2.1501417f,
         1.3968898f,   1.4998344f,  1.4512546f,   1.4567144f,   1.4262552f,   1.3467885f,  1.5032414f,   1.3812504f,
         -0.36344206f, 0.6759755f,  -0.58001745f, -0.30147952f, -0.7614548f,  0.22742787f, 0.8815994f,   0.35268092f,
         -2.9372354f,  -1.3806448f, -1.3957335f,  -1.6709452f,  -1.5544388f,  -1.6389949f, -0.36025894f, -0.83673286f});

    test_case.run_with_tolerance_as_fp(0.000001f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_group_normalization_2grp_custom_eps) {
    auto model = convert_model("group_normalization_2grp.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({-0.424049f, 1.7215315f,  1.429421f,   0.52730036f,  2.0628972f,  -0.15856522f,
                                2.274094f,  -1.9989003f, -1.7827071f, -0.87104136f, -1.2995626f, 0.16800839f,
                                0.5934625f, 1.553442f,   -0.5482905f, 0.6079124f,   0.3598974f,  -0.15221423f,
                                1.1135519f, -1.2533926f, -1.019778f,  -1.9142767f,  -1.2984604f, 0.5587884f});
    test_case.add_input<float>({-1.4678609f, -1.8223071f});
    test_case.add_input<float>({1.1155374f, -0.6101201f});

    test_case.add_expected_output<float>(
        Shape{1, 4, 2, 3},
        {1.694167f,   -0.51719165f, -0.21612573f, 0.71365166f, -0.86902285f, 1.4205441f, -1.0866947f, 3.3172996f,
         3.0944781f,  2.154863f,    2.5965219f,   1.0839586f,  -1.8562672f,  -3.540983f, 0.14745194f, -1.8816261f,
         -1.4463723f, -0.547642f,   -2.768998f,   1.3848708f,  0.97488886f,  2.5446892f, 1.4639623f,  -1.7954159f});

    test_case.run_with_tolerance_as_fp(0.000001f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_group_normalization_21) {
    auto model = convert_model("group_normalization_21.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        {1.764052391052246f,    0.40015721321105957f, 0.978738009929657f,    2.2408931255340576f,
         1.8675580024719238f,   -0.9772778749465942f, 0.9500884413719177f,   -0.15135720372200012f,
         -0.10321885347366333f, 0.4105985164642334f,  0.14404356479644775f,  1.4542734622955322f,
         0.7610377073287964f,   0.12167501449584961f, 0.44386324286460876f,  0.3336743414402008f,
         1.4940791130065918f,   -0.2051582634449005f, 0.3130677044391632f,   -0.8540957570075989f,
         -2.5529897212982178f,  0.653618574142456f,   0.8644362092018127f,   -0.7421650290489197f,
         2.269754648208618f,    -1.4543657302856445f, 0.04575851559638977f,  -0.18718385696411133f,
         1.5327792167663574f,   1.4693588018417358f,  0.154947429895401f,    0.37816253304481506f,
         -0.8877857327461243f,  -1.980796456336975f,  -0.34791216254234314f, 0.15634897351264954f,
         1.2302906513214111f,   1.202379822731018f,   -0.38732680678367615f, -0.302302747964859f,
         -1.0485529899597168f,  -1.420017957687378f,  -1.7062702178955078f,  1.950775384902954f,
         -0.5096521973609924f,  -0.4380742907524109f, -1.2527953386306763f,  0.7774903774261475f});
    test_case.add_input<float>(
        {-1.6138978004455566f, -0.21274028718471527f, -0.8954665660858154f, 0.38690251111984253f});
    test_case.add_input<float>({-0.5108051300048828, -1.18063223361969f, -0.02818222902715206f, 0.4283318817615509f});

    test_case.add_expected_output<float>(
        Shape{3, 4, 2, 2},
        {
            -1.8928775787353516f, 0.24930185079574585f, -0.6594365239143372f,  -2.641819477081299f,
            -1.384243369102478f,  -0.7952562570571899f, -1.1942929029464722f,  -0.9662526845932007f,
            1.0357780456542969f,  0.03993310034275055f, 0.5565513372421265f,   -1.9828449487686157f,
            0.6923606395721436f,  0.15695568919181824f, 0.42675745487213135f,  0.3344848155975342f,
            -2.7151150703430176f, -0.4068778157234192f, -1.1108338832855225f,  0.4746362566947937f,
            -0.7465286254882812f, -1.3207058906555176f, -1.3584550619125366f,  -1.0707759857177734f,
            -1.4356461763381958f, 1.570522427558899f,   0.35959845781326294f,  0.5476332902908325f,
            0.7794156074523926f,  0.7572963237762451f,  0.29886627197265625f,  0.3767174780368805f,
            0.6620793342590332f,  2.4348504543304443f,  -0.21355000138282776f, -1.0314189195632935f,
            -1.4788639545440674f, -1.4728968143463135f, -1.1330219507217407f,  -1.1511999368667603f,
            0.4269883334636688f,  0.7122754454612732f,  0.9321187734603882f,   -1.876512050628662f,
            0.4104909896850586f,  0.43424272537231445f, 0.16389334201812744f,  0.837604284286499f,
        });

    test_case.run_with_tolerance_as_fp(0.000001f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mm_nms_rotated) {
    auto model = convert_model("mm_nms_rotated.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input(Shape{1, 4, 5},
                        std::vector<float>({23.0f, 10.5f, 4.0f, 15.0f, 2.5f,  11.0f, 15.0f, 4.0f, 2.0f, 0.7854f,
                                            20.0f, 4.5f,  4.0f, 3.0f,  -5.3f, 8.0f,  11.5f, 4.0f, 3.0f, -0.5236f}));
    test_case.add_input(Shape{1, 1, 4}, std::vector<float>({0.6f, 0.8f, 0.5f, 0.7f}));
    test_case.add_expected_output<int64_t>(Shape{4, 3}, {0, 0, 1, 0, 0, 3, 0, 0, 0, 0, 0, 2});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_less_or_equal) {
    auto model = convert_model("less_or_equal.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5}, {1., 2., 3., 4., 5.});
    test_case.add_input<float>(Shape{5}, {3., 3., 3., 3., 3.});
    test_case.add_expected_output<bool>(Shape{5}, {true, true, true, false, false});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_less_or_equal_broadcast) {
    auto model = convert_model("less_or_equal_broadcast.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{5}, {1., 2., 3., 4., 5.});
    test_case.add_input<float>(Shape{1}, {3.});
    test_case.add_expected_output<bool>(Shape{5}, {true, true, true, false, false});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_greater_or_equal_int) {
    auto model = convert_model("greater_or_equal_int.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<int64_t>(Shape{2}, {10, 20});
    test_case.add_input<int64_t>(Shape{2}, {15, 15});
    test_case.add_expected_output<bool>(Shape{2}, {false, true});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_greater_or_equal_float) {
    auto model = convert_model("greater_or_equal_float.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{2}, {12.03513f, 22.03513f});
    test_case.add_input<float>(Shape{2}, {5.84916f, 22.03513f});
    test_case.add_expected_output<bool>(Shape{2}, {true, true});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bitwise_and) {
    auto model = convert_model("bitwise_and.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int>(Shape{5}, {1, 2, 3, 4, 5});
    test_case.add_input<int>(Shape{5}, {5, 5, 5, 5, 5});
    test_case.add_expected_output<int>(Shape{5}, {1, 0, 1, 4, 5});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bitwise_and_broadcast_condition) {
    auto model = convert_model("bitwise_and_broadcast_condition.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int>(Shape{5}, {1, 2, 3, 4, 5});
    test_case.add_input<int>(Shape{1}, {4});
    test_case.add_expected_output<int>(Shape{5}, {0, 0, 0, 4, 4});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bitwise_or) {
    auto model = convert_model("bitwise_or.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int>(Shape{5}, {1, 2, 3, 4, 5});
    test_case.add_input<int>(Shape{5}, {5, 5, 5, 5, 5});
    test_case.add_expected_output<int>(Shape{5}, {5, 7, 7, 5, 5});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bitwise_or_broadcast_condition) {
    auto model = convert_model("bitwise_or_broadcast_condition.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int>(Shape{5}, {1, 2, 3, 4, 5});
    test_case.add_input<int>(Shape{1}, {4});
    test_case.add_expected_output<int>(Shape{5}, {5, 6, 7, 4, 5});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_roi_pool_region_divisible_by_output_shape) {
    auto model = convert_model("max_roi_pool_divisible.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 5, 5}, {1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9.,  10., 11., 12., 13.,
                                                   14., 15., 16., 17., 18., 19., 20., 21., 22., 23., 24., 25.});
    test_case.add_input<float>({0, 0, 0, 3, 3});
    test_case.add_expected_output<float>(Shape{1, 1, 2, 2}, {7., 9., 17., 19.});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_roi_pool_region_not_divisible_by_output_shape) {
    auto model = convert_model("max_roi_pool_non_divisible.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 5, 5}, {1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9.,  10., 11., 12., 13.,
                                                   14., 15., 16., 17., 18., 19., 20., 21., 22., 23., 24., 25.});
    test_case.add_input<float>({0, 0, 0, 4, 4});
    test_case.add_expected_output<float>(Shape{1, 1, 2, 2}, {13., 15., 23., 25.});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_max_roi_pool_with_spatial_scale) {
    auto model = convert_model("max_roi_pool_spatial_scale.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 5, 5}, {1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9.,  10., 11., 12., 13.,
                                                   14., 15., 16., 17., 18., 19., 20., 21., 22., 23., 24., 25.});
    test_case.add_input<float>({0, 0, 0, 2, 2});
    test_case.add_expected_output<float>(Shape{1, 1, 2, 2}, {1., 2., 6., 7.});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bitwise_xor) {
    auto model = convert_model("bitwise_xor.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int>(Shape{5}, {1, 2, 3, 4, 5});
    test_case.add_input<int>(Shape{5}, {5, 5, 5, 5, 5});
    test_case.add_expected_output<int>(Shape{5}, {4, 7, 6, 1, 0});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bitwise_xor_broadcast_condition) {
    auto model = convert_model("bitwise_xor_broadcast_condition.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int>(Shape{5}, {1, 2, 3, 4, 5});
    test_case.add_input<int>(Shape{1}, {4});
    test_case.add_expected_output<int>(Shape{5}, {5, 6, 7, 0, 1});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_bitwise_not) {
    auto model = convert_model("bitwise_not.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<int64_t>(Shape{5}, {5, 10, 200, 35, 1});
    test_case.add_expected_output<int64_t>(Shape{5}, {-6, -11, -201, -36, -2});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_float) {
    auto model = convert_model("celu_float.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2}, {-45.f, 22.98f});
    test_case.add_expected_output<float>(Shape{2}, {-1.f, 22.98f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_float_alpha) {
    auto model = convert_model("celu_float_alpha.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{4}, {-5.f, -4.25f, -10.f, 7.3f});
    test_case.add_expected_output<float>(Shape{4}, {-2.43337319f, -2.27243678f, -2.89297802f, 7.3f});

    test_case.run();
}

// Celu-28 allows f16/bf16/f64 inputs; alpha and the helper constants must follow the input type.
// Expected values are produced by the ONNX 1.23 reference implementation (and match ONNX Runtime for f16/f64).
static void check_celu_element_type(const std::shared_ptr<ov::Model>& model, const element::Type& type) {
    EXPECT_EQ(model->get_output_element_type(0), type);
    EXPECT_EQ(count_ops_of_type<op::v0::Elu>(model), 1);
    for (const auto& node : model->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<op::v0::Convert>(node)) << *node;
        if (ov::is_type<op::v0::Constant>(node)) {
            EXPECT_EQ(node->get_output_element_type(0), type) << *node;
        }
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_float16_alpha_opset28) {
    auto model = convert_model("celu_float16_alpha_opset28.onnx");
    check_celu_element_type(model, element::f16);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::float16>(Shape{8}, {-8.f, -3.f, -1.f, -0.5f, 0.f, 0.5f, 3.f, 1000.f});
    test_case.add_expected_output<ov::float16>(
        Shape{8},
        {-1.962890625f, -1.5537109375f, -0.787109375f, -0.4423828125f, 0.f, 0.5f, 3.f, 1000.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_float16_opset28) {
    auto model = convert_model("celu_float16_opset28.onnx");
    check_celu_element_type(model, element::f16);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::float16>(Shape{8}, {-65504.f, -4.f, -1.f, -0.25f, 0.f, 0.25f, 1.f, 65504.f});
    test_case.add_expected_output<ov::float16>(
        Shape{8},
        {-1.f, -0.9814453125f, -0.63232421875f, -0.22119140625f, 0.f, 0.25f, 1.f, 65504.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_bfloat16_alpha_opset28) {
    auto model = convert_model("celu_bfloat16_alpha_opset28.onnx");
    check_celu_element_type(model, element::bf16);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::bfloat16>(Shape{8}, {-8.f, -3.f, -1.f, -0.5f, 0.f, 0.5f, 3.f, 1000.f});
    test_case.add_expected_output<ov::bfloat16>(
        Shape{8},
        {-1.9609375f, -1.5546875f, -0.78515625f, -0.443359375f, 0.f, 0.5f, 3.f, 1000.f});

    // Backends rounding each op to bf16 may differ from the reference by one bf16 ULP.
    test_case.run(DOUBLE_MANTISSA_BITS - BFLOAT_MANTISSA_BITS + 1);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_bfloat16_opset28) {
    auto model = convert_model("celu_bfloat16_opset28.onnx");
    check_celu_element_type(model, element::bf16);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::bfloat16>(Shape{8}, {-1000.f, -4.f, -1.f, -0.25f, 0.f, 0.25f, 1.f, 1000.f});
    test_case.add_expected_output<ov::bfloat16>(
        Shape{8},
        {-1.f, -0.98046875f, -0.6328125f, -0.2216796875f, 0.f, 0.25f, 1.f, 1000.f});

    // Backends rounding each op to bf16 may differ from the reference by one bf16 ULP.
    test_case.run(DOUBLE_MANTISSA_BITS - BFLOAT_MANTISSA_BITS + 1);
}

static float celu_alpha_value(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<op::v1::Divide>(node)) {
            const auto alpha = ov::as_type_ptr<op::v0::Constant>(node->get_input_node_shared_ptr(1));
            OPENVINO_ASSERT(alpha, "Celu alpha is not a Constant");
            return alpha->cast_vector<float>().at(0);
        }
    }
    OPENVINO_THROW("Celu decomposition has no Divide");
}

// alpha must follow CastLike: f16 65505 rounds to 65504 instead of failing the Constant range check.
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_float16_alpha_overflow_opset28) {
    auto model = convert_model("celu_float16_alpha_overflow_opset28.onnx");
    check_celu_element_type(model, element::f16);
    EXPECT_EQ(celu_alpha_value(model), 65504.f);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::float16>(Shape{2}, {-65504.f, 1.f});
    test_case.add_expected_output<ov::float16>(Shape{2}, {-41408.f, 1.f});

    // Backends rounding each op to f16 may differ from the reference by one f16 ULP.
    test_case.run(DOUBLE_MANTISSA_BITS - std::numeric_limits<ov::float16>::digits);
}

// alpha must follow CastLike: bf16(1.006) rounds to nearest even 1.0078125, not 1.0.
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_bfloat16_alpha_rounding_opset28) {
    auto model = convert_model("celu_bfloat16_alpha_rounding_opset28.onnx");
    check_celu_element_type(model, element::bf16);
    EXPECT_EQ(celu_alpha_value(model), 1.0078125f);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<ov::bfloat16>(Shape{3}, {-1000.f, -1.f, 1.f});
    test_case.add_expected_output<ov::bfloat16>(Shape{3}, {-1.0078125f, -0.6328125f, 1.f});

    // Backends rounding each op to bf16 may differ from the reference by one bf16 ULP.
    test_case.run(DOUBLE_MANTISSA_BITS - BFLOAT_MANTISSA_BITS + 1);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_double_alpha_opset28) {
    auto model = convert_model("celu_double_alpha_opset28.onnx");
    check_celu_element_type(model, element::f64);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<double>(Shape{8}, {-3.0, -1.0, -0.25, -0.01, 0.0, 0.25, 1.0, 3.0});
    test_case.add_expected_output<double>(
        Shape{8},
        {-0.4987606239116668, -0.43233235838169365, -0.19673467014368332, -0.00990066334662235, 0.0, 0.25, 1.0, 3.0});

    // CPU computes f64 in f32 precision.
    test_case.run(34);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_double_opset28) {
    auto model = convert_model("celu_double_opset28.onnx");
    check_celu_element_type(model, element::f64);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<double>(Shape{8}, {-3.0, -1.0, -0.25, -0.01, 0.0, 0.25, 1.0, 3.0});
    test_case.add_expected_output<double>(
        Shape{8},
        {-0.950212931632136, -0.6321205588285577, -0.22119921692859512, -0.009950166250831947, 0.0, 0.25, 1.0, 3.0});

    // CPU computes f64 in f32 precision.
    test_case.run(34);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_negative_alpha_opset28) {
    auto model = convert_model("celu_negative_alpha_opset28.onnx");
    EXPECT_EQ(count_ops_of_type<op::v0::Elu>(model), 1);

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {-3.f, -1.f, -0.5f, 0.f, 0.5f, 3.f});
    test_case.add_expected_output<float>(
        Shape{6},
        {-6.963377952575684f, -1.2974424362182617f, -0.5680508613586426f, 0.f, 0.5f, 3.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_celu_float16_negative_alpha_opset28) {
    auto model = convert_model("celu_float16_negative_alpha_opset28.onnx");
    check_celu_element_type(model, element::f16);

    auto test_case = ov::test::TestCase(model, s_device);
    // Near-zero inputs would collapse to 0 with exp(x / alpha) - 1 rounded to f16.
    test_case.add_input<ov::float16>(Shape{8}, {-8.f, -3.f, -1.f, -0.0078125f, -0.000244140625f, 0.f, 0.5f, 3.f});
    test_case.add_expected_output<ov::float16>(
        Shape{8},
        {-107.1875f, -6.96484375f, -1.2978515625f, -0.0078277587890625f, -0.000244140625f, 0.f, 0.5f, 3.f});

    // Backends rounding each op to f16 may differ from the reference by one f16 ULP.
    test_case.run(DOUBLE_MANTISSA_BITS - std::numeric_limits<ov::float16>::digits);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gelu_float) {
    auto model = convert_model("gelu_float.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2}, {-16.13f, 24.33f});
    test_case.add_expected_output<float>(Shape{2}, {0.0f, 24.33f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gelu_float_none) {
    auto model = convert_model("gelu_float_none.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2}, {-16.13f, 24.33f});
    test_case.add_expected_output<float>(Shape{2}, {0.0f, 24.33f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_gelu_float_tanh) {
    auto model = convert_model("gelu_float_tanh.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{2}, {-0.5f, 24.33f});
    test_case.add_expected_output<float>(Shape{2}, {-0.15428598f, 24.f});
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mish_activation) {
    auto model = convert_model("mish.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>({1.8079f, -0.2892f, 2.0915f,  12.5101f, -1.8837f, 0.2586f, 2.9528f,  0.001f,
                                6.0296f, -1.0745f, -0.2703f, 1.319f,   -3.3607f, 0.1434f, -8.4590f, 0.0f,
                                2.7608f, 0.3126f,  0.3f,     3.0f,     7.6919f,  0.5859f, -11.992f, -37.8f});

    test_case.add_expected_output<float>({1.737521f,  -0.146684f, 2.041557f,  12.5101f,   -0.264820f, 0.176079f,
                                          2.938304f,  0.0006f,    6.029531f,  -0.306873f, -0.138725f, 1.206575f,
                                          -0.114629f, 0.092553f,  -0.001792f, 0.0f,       2.741334f,  0.217909f,
                                          0.208001f,  2.986535f,  7.691896f,  0.453058f,  -0.000074f, 0.0f});

    test_case.run_with_tolerance_as_fp(0.000001f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_mmdeploy_roi_align_rotated) {
    float eps = 0.0001f;

    if (std::string("${BACKEND_NAME}") == std::string("IE_GPU")) {
        eps = 0.01f;
    }

    auto model = convert_model("mmdeploy_roi_align_rotated.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 1, 5, 5}, {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,
                                                   10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f,
                                                   19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f, 25.0f});

    test_case.add_input<float>(Shape{1, 6}, {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 1.0471975512f});

    test_case.add_expected_output<float>(
        Shape{1, 1, 5, 2},
        {5.1271f, 1.2473f, 6.1773f, 2.9598f, 7.2275f, 3.2300f, 8.2777f, 3.7458f, 9.3279f, 4.4060f});

    test_case.run_with_tolerance_as_fp(eps);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_min_18) {
    // Credit: This function is a modified version of PR 23475's test function.
    // TEMPLATE plugin has an issue with evaluation for u8 type
    if (std::string("${BACKEND_NAME}") == std::string("INTERPRETER")) {
        GTEST_SKIP();
    }

    auto model = convert_model("reduce_min_18.onnx");

    // input data shape (1, 1, 4, 4)
    std::vector<std::vector<uint8_t>> inputs{
        ov::test::NDArray<uint8_t, 4>({{{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}}}})
            .get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<uint8_t, 1>({1, 2, 3, 4}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_reduce_min_20_boolean) {
    // Credit: This function is a modified version of PR 23475's test function.
    // TEMPLATE plugin has an issue with evaluation for u8 type
    if (std::string("${BACKEND_NAME}") == std::string("INTERPRETER")) {
        GTEST_SKIP();
    }

    auto model = convert_model("reduce_min_20.onnx");

    // input data shape (1, 1, 4, 4)
    std::vector<std::vector<bool>> inputs{ov::test::NDArray<bool, 4>({{{{true, true, false, false},
                                                                        {true, false, false, false},
                                                                        {true, false, false, false},
                                                                        {true, true, false, false}}}})
                                              .get_vector()};

    // output data shape (1,)
    auto expected_output = ov::test::NDArray<uint8_t, 1>({1, 0, 0, 0}).get_vector();

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_multiple_inputs(inputs);
    test_case.add_expected_output(expected_output);
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_string_input) {
    const auto model = convert_model("string_input.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_input<std::string>({"strinpt1", "strinpt2"});
    test_case.add_expected_output<int64_t>({2});
    test_case.add_expected_output<std::string>({"strinpt1", "strinpt2"});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_string_constant) {
    const auto model = convert_model("string_constant.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_expected_output<int64_t>({2});
    test_case.add_expected_output<std::string>({"string1", "string2"});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_multinomial_7) {
    auto model = convert_model("multinomial.onnx");

    auto test_case = ov::test::TestCase(model, s_device);

    auto expected_shape = Shape{3, 5};
    EXPECT_EQ(model->get_output_shape(0), expected_shape);

    std::vector<float> input_values = {0.1f, 0.2f, 0.7f, 0.2f, 0.4f, 0.4f, 1.0f, 0.0f, 0.0f};
    test_case.add_input<float>(ov::Shape{3, 3}, input_values);

    // Values are collected for seed 1.23
    if (std::string("${BACKEND_NAME}") == std::string("INTERPRETER")) {
        test_case.add_expected_output<int32_t>(Shape{3, 5}, {0, 2, 0, 1, 1, 2, 1, 2, 1, 2, 0, 1, 0, 0, 0});
    } else if (std::string("${BACKEND_NAME}") == std::string("IE_CPU")) {
        test_case.add_expected_output<int32_t>(Shape{3, 5}, {2, 2, 2, 2, 0, 2, 2, 2, 0, 0, 0, 1, 0, 1, 0});
    } else if (std::string("${BACKEND_NAME}") == std::string("IE_GPU")) {
        test_case.add_expected_output<int32_t>(Shape{3, 5}, {1, 0, 0, 1, 1, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0});
    } else {
        GTEST_FAIL();
    }

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_float8e5m2_input) {
    const auto model = convert_model("float8e5m2_input.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_input<ov::float8_e5m2>({1.0f, 0.0f, -1.0f, NAN, -INFINITY, INFINITY});
    test_case.add_expected_output<int64_t>({6});
    test_case.add_expected_output<ov::float8_e5m2>({1.0f, 0.0f, -1.0f, NAN, -INFINITY, INFINITY});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_float8e5m2_constant) {
    const auto model = convert_model("float8e5m2_constant.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_expected_output<int64_t>({6});
    test_case.add_expected_output<ov::float8_e5m2>({-1.0f, 0.0f, 1.0f, NAN, INFINITY, -INFINITY});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_float8e4m3fn_input) {
    const auto model = convert_model("float8e4m3fn_input.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_input<ov::float8_e4m3>({1.0f, 0.0f, -1.0f, NAN, -256.f, 256.f});
    test_case.add_expected_output<int64_t>({6});
    // Float8e4m3(fn) doesn't have infinity/-infinity values
    test_case.add_expected_output<ov::float8_e4m3>({1.0f, 0.0f, -1.0f, NAN, -256.f, 256.f});

    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_float8e4m3fn_constant) {
    const auto model = convert_model("float8e4m3fn_constant.onnx");
    auto test_case = test::TestCase(model);
    test_case.add_expected_output<int64_t>({6});
    // Float8e4m3(fn) doesn't have infinity/-infinity values
    test_case.add_expected_output<ov::float8_e4m3>({-1.0f, 0.0f, 1.0f, NAN, 256.f, -256.f});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with implicit split (num_splits is not provided)
/// Model sequence_at_3x2_position0.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element 0 with SequenceAt operation
/// - axis: splitting along first dimension (index 0)
/// - keepdims: true, keeping output dimensions 1x2
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_implicit_split_position0) {
    const auto model = convert_model("sequence_at_3x2_position0.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    test_case.add_expected_output<float>(Shape{1, 2}, {1., 2.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with implicit split (num_splits is not provided)
/// Model sequence_at_3x2_position1.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element 1 with SequenceAt operation
/// - axis: splitting along first dimension (index 0)
/// - keepdims: true, keeping output dimensions 1x2
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_implicit_split_position1) {
    const auto model = convert_model("sequence_at_3x2_position1.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    test_case.add_expected_output<float>(Shape{1, 2}, {3., 4.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with implicit split (num_splits is not provided)
/// Model sequence_at_3x2_negative_position.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element -1 with SequenceAt operation
/// - axis: splitting along first dimension (index 0)
/// - keepdims: true, keeping output dimensions 1x2
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_negative_position) {
    const auto model = convert_model("sequence_at_3x2_negative_position.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    test_case.add_expected_output<float>(Shape{1, 2}, {5., 6.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with implicit split (num_splits is not provided)
/// Model sequence_at_3x2_no_keepdims.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element 0 with SequenceAt operation
/// - axis: splitting along first dimension (index 0)
/// - keepdims: false, keeping output dimensions 2x0
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_no_keepdims) {
    const auto model = convert_model("sequence_at_3x2_no_keepdims.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    test_case.add_expected_output<float>(Shape{2}, {1., 2.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with implicit split (num_splits is not provided)
/// Model sequence_at_3x2_position0_axis1.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element 0 with SequenceAt operation
/// - axis: splitting along second dimension (index 1)
/// - keepdims: true, keeping output dimensions 3x1
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_implicit_split_position0_axis1) {
    const auto model = convert_model("sequence_at_3x2_position0_axis1.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    test_case.add_expected_output<float>(Shape{3, 1}, {1., 3., 5.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with implicit split (num_splits is not provided)
/// Model sequence_at_3x2_position1_axis1.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element 1 with SequenceAt operation
/// - axis: splitting along second dimension (index 1)
/// - keepdims: true, keeping output dimensions 3x1
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_implicit_split_position1_axis1) {
    const auto model = convert_model("sequence_at_3x2_position1_axis1.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    test_case.add_expected_output<float>(Shape{3, 1}, {2., 4., 6.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with explicit split (num_splits is provided)
/// Model sequence_at_3x2_explicit_split_scalar.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element 0 with SequenceAt operation
/// - axis: splitting along first dimension (index 0)
/// - split: scalar input with value 2
/// - keepdims: ignored due to explicit "split"
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_explicit_split_scalar_position0) {
    const auto model = convert_model("sequence_at_3x2_explicit_split_scalar_position0.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    test_case.add_expected_output<float>(Shape{2, 2}, {1., 2., 3., 4.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with explicit split (num_splits is provided)
/// Model sequence_at_3x2_explicit_split_scalar_position1.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 3x2 tensor
/// - position: indexing the element 1 with SequenceAt operation
/// - axis: splitting along first dimension (index 0)
/// - split: scalar input with value 2
/// - keepdims: ignored due to explicit "split"
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_explicit_split_scalar_position1) {
    const auto model = convert_model("sequence_at_3x2_explicit_split_scalar_position1.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{3, 2}, {1., 2., 3., 4., 5., 6.});
    // NOTE: The last slice has only one element due to input shape 3 not being divisible by split size 2
    test_case.add_expected_output<float>(Shape{1, 2}, {5., 6.});

    test_case.run();
}

/// @brief Testing ONNX SplitToSequence operator with explicit 1-D split
/// Model sequence_at_4x2_explicit_split_1d.onnx was generated in the following way:
/// - input shape: feeding SplitToSequence with a 4x2 tensor
/// - position: indexing the element 0 with SequenceAt operation
/// - axis: splitting along first dimension (index 0)
/// - split: 1-D input with value [2, 2]
/// - keepdims: ignored due to explicit "split"
OPENVINO_TEST(${BACKEND_NAME}, onnx_split_to_sequence_explicit_split_1d) {
    const auto model = convert_model("sequence_at_4x2_explicit_split_1d.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{4, 2}, {1., 2., 3., 4., 5., 6., 7., 8.});
    test_case.add_expected_output<float>(Shape{2, 2}, {1., 2., 3., 4.});

    test_case.run();
}

/// @brief Testing ONNX SequenceLength operator via SequenceConstruct fast path.
/// All inputs are graph initializers (constants), so SequenceLength is constant-folded
/// at conversion time to the scalar value 3.
OPENVINO_TEST(${BACKEND_NAME}, onnx_sequence_length_constant_sequence) {
    const auto model = convert_model("sequence_length_3_elements.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_expected_output<int64_t>(Shape{}, {3});

    test_case.run();
}

/// @brief Testing ONNX SequenceErase operator: fast path, erase middle element.
/// Graph: SequenceConstruct(a, b, c) -> SequenceErase(pos=1) -> SequenceAt(pos=0) -> a.
/// After erasing element at index 1 (b), the sequence is [a, c]; SequenceAt(0) returns a.
OPENVINO_TEST(${BACKEND_NAME}, onnx_sequence_erase_middle_element) {
    const auto model = convert_model("sequence_erase_middle.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{2}, {10., 20.});  // a
    test_case.add_input<float>(Shape{2}, {30., 40.});  // b (erased)
    test_case.add_input<float>(Shape{2}, {50., 60.});  // c
    test_case.add_expected_output<float>(Shape{2}, {10., 20.});

    test_case.run();
}

/// @brief Testing ONNX SequenceErase operator: fast path, erase last element (no position input).
/// Graph: SequenceConstruct(a, b, c) -> SequenceErase() -> SequenceAt(pos=1) -> b.
/// After erasing the last element (c), the sequence is [a, b]; SequenceAt(1) returns b.
OPENVINO_TEST(${BACKEND_NAME}, onnx_sequence_erase_last_element) {
    const auto model = convert_model("sequence_erase_last.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{2}, {10., 20.});  // a
    test_case.add_input<float>(Shape{2}, {30., 40.});  // b
    test_case.add_input<float>(Shape{2}, {50., 60.});  // c (erased)
    test_case.add_expected_output<float>(Shape{2}, {30., 40.});

    test_case.run();
}

/// @brief Testing ONNX BitShift with an Y output of uint32 type
/// The input model was taken from a bug report, where parsing the type of the Y input
/// failed.
OPENVINO_TEST(${BACKEND_NAME}, onnx_bitshift_uint32_y) {
    const auto model = convert_model("bitshift_uint32_y.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(
        Shape{3, 4, 4},
        {-0.6251511f, -0.5969454f, 0.13909698f,  -0.27613088f, 0.00713499f, -0.06079938f, 0.07727996f,  0.09848484f,
         -1.3456749f, 1.2606536f,  -2.1878982f,  -0.06534719f, 1.7707846f,  -1.3586597f,  -1.1241275f,  1.1630629f,
         1.5288247f,  1.5974303f,  -0.09236689f, 1.2441877f,   -0.4477599f, 0.20678943f,  0.2639845f,   -0.38207826f,
         1.0393754f,  2.0902128f,  -0.4672897f,  1.8636966f,   1.2390026f,  -0.38409668f, -0.29675618f, -2.113882f,
         -1.2571493f, 0.19212584f, -0.48622572f, 1.3817313f,   0.2130472f,  0.12426434f,  0.18794645f,  -1.4493794f,
         0.38522267f, 0.55802476f, -1.0083855f,  0.12431115f,  -1.9025584f, -1.1199955f,  -0.97456354f, 0.5826947f});

    test_case.run();
}

/// @brief Testing ONNX BitShift with direction="LEFT" on uint8 inputs
/// Verifies that overflowed values wrap around (modulo 2^8) as required by the ONNX
/// specification instead of being saturated to the maximum value of the type.
OPENVINO_TEST(${BACKEND_NAME}, onnx_bitshift_left_uint8) {
    const auto model = convert_model("bitshift_left_uint8.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<uint8_t>(Shape{5}, {0, 1, 16, 128, 255});
    test_case.add_input<uint8_t>(Shape{5}, {0, 1, 2, 3, 7});
    test_case.add_expected_output<uint8_t>(Shape{5}, {0, 2, 64, 0, 128});

    test_case.run();
}

/// @brief Testing ONNX BitShift with direction="RIGHT" on uint8 inputs
OPENVINO_TEST(${BACKEND_NAME}, onnx_bitshift_right_uint8) {
    const auto model = convert_model("bitshift_right_uint8.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<uint8_t>(Shape{5}, {0, 2, 64, 128, 255});
    test_case.add_input<uint8_t>(Shape{5}, {0, 1, 2, 7, 4});
    test_case.add_expected_output<uint8_t>(Shape{5}, {0, 1, 16, 1, 15});

    test_case.run();
}

/// @brief Testing ONNX LayerNormalization with 2 inputs (no "bias" input provided)
/// Verifies a fix for the "bias" input not treated as fully optional.
OPENVINO_TEST(${BACKEND_NAME}, onnx_layer_normalization_unbiased) {
    const auto model = convert_model("layer_normalization_unbiased.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_expected_output<float>(
        Shape{2, 3, 4},
        {-0.37512878f, 3.5552819f,   -0.02700909f, -0.14396031f, 0.07202742f, -2.8800502f, -0.10481874f, 0.30874035f,
         -0.58712065f, -0.30279505f, 0.51558423f,  0.03174309f,  0.69592863f, -0.2954988f, -0.30149272f, -0.15233664f,
         0.22865053f,  -1.8466285f,  -0.38723692f, 0.29000223f,  -0.5259219f, 0.7906064f,  -0.19020638f, 0.30127233f});

    test_case.run_with_tolerance_as_fp(0.0001f);
}

/// @brief Testing ONNX LayerNormalization with 3 inputs ("bias" input provided)
/// Verifies a fix for the "bias" input not treated as fully optional.
OPENVINO_TEST(${BACKEND_NAME}, onnx_layer_normalization_biased) {
    const auto model = convert_model("layer_normalization_biased.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_expected_output<float>(
        Shape{2, 3, 4},
        {1.6007273f,  -0.01908237f, -1.7478948f, 1.1288561f,  -0.06955186f, -3.0907028f,  -1.8375915f, -0.6363676f,
         -1.7711859f, -0.17829096f, -2.3073797f, 0.62375045f, -0.03149799f, 0.7479861f,   -1.9377749f, 2.184815f,
         1.4707088f,  1.834275f,    -2.0627153f, 0.8972385f,  -0.38503534f, -0.60342413f, -2.3845546f, -1.6216844f});

    test_case.run_with_tolerance_as_fp(0.0001f);
}

// Minimal smoke test for the standard ONNX opset-23 RMSNormalization translator.
// Verifies that the decomposition built via ov::decomposition::rms_norm produces
// the expected RMS-normalized output. Comprehensive coverage lives in the ONNX
// node conformance suite (test_rms_normalization_*).
OPENVINO_TEST(${BACKEND_NAME}, onnx_rms_normalization) {
    const auto model = convert_model("rms_normalization.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{2, 4}, {1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 1.0f, 1.0f, 1.0f});
    // RMS over last axis: sqrt(mean(x^2) + 1e-5)
    //   Row 0: sqrt(7.5 + 1e-5) ~ 2.738614
    //   Row 1: sqrt(1.0 + 1e-5) ~ 1.0000050
    test_case.add_expected_output<float>(
        Shape{2, 4},
        {0.36514688f, 0.73029375f, 1.09544063f, 1.46058750f, 0.99999499f, 0.99999499f, 0.99999499f, 0.99999499f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

// Minimal smoke test for the standard ONNX opset-23 RotaryEmbedding translator.
// Uses cos=1, sin=0 so the rotation is identity — the test verifies that the
// reshape/transpose/decomposition pipeline plumbs the input through unchanged.
// Comprehensive correctness coverage lives in the ONNX node conformance suite
// (test_rotary_embedding_*).
OPENVINO_TEST(${BACKEND_NAME}, onnx_rotary_embedding_identity) {
    const auto model = convert_model("rotary_embedding.onnx");
    auto test_case = test::TestCase(model, s_device);

    const std::vector<float> input = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    test_case.add_input<float>(Shape{1, 1, 2, 4}, input);
    test_case.add_expected_output<float>(Shape{1, 1, 2, 4}, input);
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) functional KV-cache update, `linear` mode without
// `write_indices`. The update is appended starting at position 0, so the first
// `sequence_length` rows of the cache are overwritten and the rest kept.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_linear) {
    const auto model = convert_model("tensor_scatter_linear.onnx");
    auto test_case = test::TestCase(model, s_device);

    // past_cache (1, 4, 2)
    test_case.add_input<float>(Shape{1, 4, 2}, {10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f});
    // update (1, 2, 2)
    test_case.add_input<float>(Shape{1, 2, 2}, {100.f, 101.f, 200.f, 201.f});
    // write_indices default to 0 -> positions 0 and 1 are overwritten.
    test_case.add_expected_output<float>(Shape{1, 4, 2}, {100.f, 101.f, 200.f, 201.f, 14.f, 15.f, 16.f, 17.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) `linear` mode with per-batch `write_indices`.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_write_indices) {
    const auto model = convert_model("tensor_scatter_write_indices.onnx");
    auto test_case = test::TestCase(model, s_device);

    // past_cache (2, 4, 2)
    test_case.add_input<float>(Shape{2, 4, 2},
                               {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f});
    // update (2, 2, 2)
    test_case.add_input<float>(Shape{2, 2, 2}, {100.f, 101.f, 110.f, 111.f, 200.f, 201.f, 210.f, 211.f});
    // write_indices (2,) -> batch 0 writes at [1,2], batch 1 writes at [2,3].
    test_case.add_input<int64_t>(Shape{2}, {1, 2});
    test_case.add_expected_output<float>(
        Shape{2, 4, 2},
        {0.f, 1.f, 100.f, 101.f, 110.f, 111.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 200.f, 201.f, 210.f, 211.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) single-sample `linear` mode with a negative write index: -1 addresses
// the last cache entry, as in the ONNX reference implementation. A two-row update starting at -1 crosses
// zero and writes slots [3, 0].
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_negative_write_index) {
    const auto model = convert_model("tensor_scatter_negative_write_index.onnx");
    EXPECT_EQ(count_ops_of_type<op::v3::ScatterUpdate>(model), 1);
    EXPECT_EQ(count_ops_of_type<op::v3::ScatterNDUpdate>(model), 0);
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 4, 1}, {10.f, 11.f, 12.f, 13.f});
    test_case.add_input<float>(Shape{1, 2, 1}, {100.f, 101.f});
    test_case.add_input<int64_t>(Shape{1}, {-1});
    test_case.add_expected_output<float>(Shape{1, 4, 1}, {101.f, 11.f, 12.f, 100.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) `circular` mode: write positions wrap around
// max_sequence_length. write_indices=[3], max_sequence_length=4, sequence_length=3
// -> positions 3, 0, 1.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_circular) {
    const auto model = convert_model("tensor_scatter_circular.onnx");
    auto test_case = test::TestCase(model, s_device);

    // past_cache (1, 4, 2)
    test_case.add_input<float>(Shape{1, 4, 2}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f});
    // update (1, 3, 2)
    test_case.add_input<float>(Shape{1, 3, 2}, {100.f, 101.f, 110.f, 111.f, 120.f, 121.f});
    // write_indices (1,)
    test_case.add_input<int64_t>(Shape{1}, {3});
    // pos3 = update0, pos0 = update1, pos1 = update2, pos2 unchanged.
    test_case.add_expected_output<float>(Shape{1, 4, 2}, {110.f, 111.f, 120.f, 121.f, 4.f, 5.f, 100.f, 101.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// A large circular write index must be reduced before adding sequence offsets,
// otherwise the int64 addition can overflow and wrap to the wrong cache position.
// INT64_MAX % 3 == 1 (a non-zero remainder), so the reduced start is position 1.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_circular_large_write_index) {
    if (s_device == "CPU") {
        GTEST_SKIP() << "CPU FloorMod currently loses precision for large int64 operands";
    }

    const auto model = convert_model("tensor_scatter_circular_large_write_index.onnx");
    auto test_case = test::TestCase(model, s_device);

    // Cache length 3; INT64_MAX % 3 == 1, so updates land at positions 1, 2, 0.
    test_case.add_input<float>(Shape{1, 3, 1}, {10.f, 20.f, 30.f});
    test_case.add_input<float>(Shape{1, 3, 1}, {100.f, 200.f, 300.f});
    test_case.add_input<int64_t>(Shape{1}, {9223372036854775807LL});
    test_case.add_expected_output<float>(Shape{1, 3, 1}, {300.f, 100.f, 200.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) with axis=-2 on a rank-4 KV-cache
// (batch, num_heads, max_sequence_length, head_size). The sequence dimension is not
// adjacent to batch; with a single-sample batch this lowers to a ScatterUpdate along `axis`
// without a Transpose. The write index depends only on the batch sample, so all heads are
// updated at the same sequence position.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_axis_transpose) {
    const auto model = convert_model("tensor_scatter_axis_transpose.onnx");
    auto test_case = test::TestCase(model, s_device);

    // past_cache (1, 2, 3, 2)
    test_case.add_input<float>(Shape{1, 2, 3, 2}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f});
    // update (1, 2, 1, 2)
    test_case.add_input<float>(Shape{1, 2, 1, 2}, {100.f, 101.f, 200.f, 201.f});
    // write_indices (1,) -> sequence position 1 for every head.
    test_case.add_input<int64_t>(Shape{1}, {1});
    test_case.add_expected_output<float>(Shape{1, 2, 3, 2},
                                         {0.f, 1.f, 100.f, 101.f, 4.f, 5.f, 6.f, 7.f, 200.f, 201.f, 10.f, 11.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) with axis=-2 on a rank-4 KV-cache and per-batch `write_indices`
// that differ across a batch of 2. The samples do not share one write offset, so this exercises
// the Transpose + ScatterNDUpdate decomposition instead of the single ScatterUpdate fast path.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_axis_transpose_batch) {
    const auto model = convert_model("tensor_scatter_axis_transpose_batch.onnx");
    EXPECT_EQ(count_ops_of_type<op::v3::ScatterNDUpdate>(model), 1);
    EXPECT_EQ(count_ops_of_type<op::v3::ScatterUpdate>(model), 0);
    auto test_case = test::TestCase(model, s_device);

    // past_cache (2, 2, 3, 2)
    std::vector<float> past(24);
    std::iota(past.begin(), past.end(), 0.f);
    test_case.add_input<float>(Shape{2, 2, 3, 2}, past);
    // update (2, 2, 1, 2)
    test_case.add_input<float>(Shape{2, 2, 1, 2}, {100.f, 101.f, 200.f, 201.f, 300.f, 301.f, 400.f, 401.f});
    // write_indices (2,) -> batch 0 writes at sequence position 1, batch 1 at position 2.
    test_case.add_input<int64_t>(Shape{2}, {1, 2});
    test_case.add_expected_output<float>(Shape{2, 2, 3, 2}, {0.f,   1.f,   100.f, 101.f, 4.f,  5.f,  6.f,   7.f,
                                                             200.f, 201.f, 10.f,  11.f,  12.f, 13.f, 14.f,  15.f,
                                                             300.f, 301.f, 18.f,  19.f,  20.f, 21.f, 400.f, 401.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) `linear` mode without `write_indices` on a batch of 2. Every
// sample writes from position 0, so the update lowers to a single ScatterUpdate along `axis`.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_linear_batch) {
    const auto model = convert_model("tensor_scatter_linear_batch.onnx");
    EXPECT_EQ(count_ops_of_type<op::v3::ScatterUpdate>(model), 1);
    EXPECT_EQ(count_ops_of_type<op::v3::ScatterNDUpdate>(model), 0);
    auto test_case = test::TestCase(model, s_device);

    // past_cache (2, 3, 2)
    test_case.add_input<float>(Shape{2, 3, 2}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f});
    // update (2, 2, 2)
    test_case.add_input<float>(Shape{2, 2, 2}, {100.f, 101.f, 110.f, 111.f, 200.f, 201.f, 210.f, 211.f});
    test_case.add_expected_output<float>(
        Shape{2, 3, 2},
        {100.f, 101.f, 110.f, 111.f, 4.f, 5.f, 200.f, 201.f, 210.f, 211.f, 10.f, 11.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) `circular` mode with an empty update and a zero-length cache
// sequence dimension. The modulo normalization must not divide by zero; the scatter is a no-op
// that returns the cache unchanged.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_circular_empty) {
    const auto model = convert_model("tensor_scatter_circular_empty.onnx");
    auto test_case = test::TestCase(model, s_device);

    test_case.add_input<float>(Shape{1, 0, 2}, {});
    if (model->get_parameters().size() > 1) {
        test_case.add_input<float>(Shape{1, 0, 2}, {});
        test_case.add_input<int64_t>(Shape{1}, {0});
    }
    test_case.add_expected_output<float>(Shape{1, 0, 2}, {});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

// TensorScatter (ONNX opset-24) with inputs that carry no shape metadata, so their rank is
// unknown at conversion time. The axis normalization and the transpose permutation are then
// constructed at runtime. axis=2 on the rank-4 input requires an actual transpose.
OPENVINO_TEST(${BACKEND_NAME}, onnx_tensor_scatter_dynamic_rank) {
    if (s_device == "CPU" || s_device == "GPU") {
        GTEST_SKIP() << "CPU and GPU plug-ins do not support Parameter operations with dynamic rank";
    }

    const auto model = convert_model("tensor_scatter_dynamic_rank.onnx");
    auto test_case = test::TestCase(model, s_device);

    // past_cache (1, 2, 3, 2)
    test_case.add_input<float>(Shape{1, 2, 3, 2}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f});
    // update (1, 2, 1, 2)
    test_case.add_input<float>(Shape{1, 2, 1, 2}, {100.f, 101.f, 200.f, 201.f});
    // write_indices (1,) -> sequence position 1 for every head.
    test_case.add_input<int64_t>(Shape{1}, {1});
    test_case.add_expected_output<float>(Shape{1, 2, 3, 2},
                                         {0.f, 1.f, 100.f, 101.f, 4.f, 5.f, 6.f, 7.f, 200.f, 201.f, 10.f, 11.f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_mha_4d) {
    auto model = convert_model("attention_mha_4d.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({0.496714f,  -0.138264f, 0.647689f,  1.523030f,  -0.234153f, -0.234137f,
                                1.579213f,  0.767435f,  -0.469474f, 0.542560f,  -0.463418f, -0.465730f,
                                0.241962f,  -1.913280f, -1.724918f, -0.562288f, -1.012831f, 0.314247f,
                                -0.908024f, -1.412304f, 1.465649f,  -0.225776f, 0.067528f,  -1.424748f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({-0.544383f, 0.110923f,  -1.150994f, 0.375698f,  -0.600639f, -0.291694f,
                                -0.601707f, 1.852278f,  -0.013497f, -1.057711f, 0.822545f,  -1.220844f,
                                0.208864f,  -1.959670f, -1.328186f, 0.196861f,  0.738467f,  0.171368f,
                                -0.115648f, -0.301104f, -1.478522f, -0.719844f, -0.460639f, 1.057122f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({0.343618f,  -1.763040f, 0.324084f,  -0.385082f, -0.676922f, 0.611676f,
                                1.031000f,  0.931280f,  -0.839218f, -0.309212f, 0.331263f,  0.975545f,
                                -0.479174f, -0.185659f, -1.106335f, -1.196207f, 0.812526f,  1.356240f,
                                -0.072010f, 1.003533f,  0.361636f,  -0.645120f, 0.361396f,  1.538037f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.143205f, -0.312989f, 0.232224f,  -0.004592f, -0.555314f, 0.383666f,  0.235821f,  -0.206320f,
         0.154587f, 0.028000f,  -0.570603f, 0.413158f,  -0.428041f, 0.006261f,  -0.832314f, -0.546679f,
         0.298202f, 0.292189f,  -0.625760f, 0.324463f,  0.962753f,  -0.387417f, 0.509615f,  0.017205f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_mha_3d) {
    auto model = convert_model("attention_mha_3d.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 4, 6)
    test_case.add_input<float>({-0.035826f, 1.564644f,  -2.619745f, 0.821903f,  0.087047f,  -0.299007f,
                                0.091761f,  -1.987569f, -0.219672f, 0.357113f,  1.477894f,  -0.518270f,
                                -0.808494f, -0.501757f, 0.915402f,  0.328751f,  -0.529760f, 0.513267f,
                                0.097078f,  0.968645f,  -0.702053f, -0.327662f, -0.392108f, -1.463515f});
    // K: (1, 4, 6)
    test_case.add_input<float>({0.296120f,  0.261055f,  0.005113f,  -0.234587f, -1.415371f, -0.420645f,
                                -0.342715f, -0.802277f, -0.161286f, 0.404051f,  1.886186f,  0.174578f,
                                0.257550f,  -0.074446f, -1.918771f, -0.026514f, 0.060230f,  2.463242f,
                                -0.192361f, 0.301547f,  -0.034712f, -1.168678f, 1.142823f,  0.751933f});
    // V: (1, 4, 6)
    test_case.add_input<float>({0.791032f,  -0.909387f, 1.402794f,  -1.401851f, 0.586857f,  2.190456f,
                                -0.990536f, -0.566298f, 0.099651f,  -0.503476f, -1.550663f, 0.068563f,
                                -1.062304f, 0.473592f,  -0.919424f, 1.549934f,  -0.783253f, -0.322062f,
                                0.813517f,  -1.230864f, 0.227460f,  1.307143f,  -1.607483f, 0.184634f});
    test_case.add_expected_output<float>(
        Shape{1, 4, 6},
        {-0.816504f, 0.238808f,  -0.665579f, -0.060809f, -0.843913f, 0.576091f,  -0.524377f, -0.428967f,
         0.031840f,  -0.012819f, -1.422445f, 0.157862f,  -0.073136f, -0.735764f, 0.342599f,  0.410357f,
         -0.630925f, 0.507768f,  -0.197636f, -0.370013f, 0.007059f,  -0.711657f, -0.161920f, 1.430161f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_gqa_4d) {
    auto model = convert_model("attention_gqa_4d.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 4, 4, 3)
    test_case.add_input<float>({0.259883f,  0.781823f,  -1.236951f, -1.320457f, 0.521942f,  0.296985f,  0.250493f,
                                0.346448f,  -0.680025f, 0.232254f,  0.293072f,  -0.714351f, 1.865775f,  0.473833f,
                                -1.191303f, 0.656554f,  -0.974682f, 0.787085f,  1.158596f,  -0.820682f, 0.963376f,
                                0.412781f,  0.822060f,  1.896793f,  -0.245388f, -0.753736f, -0.889514f, -0.815810f,
                                -0.077102f, 0.341152f,  0.276691f,  0.827183f,  0.013002f,  1.453534f,  -0.264657f,
                                2.720169f,  0.625667f,  -0.857158f, -1.070892f, 0.482472f,  -0.223463f, 0.714001f,
                                0.473238f,  -0.072829f, -0.846794f, -1.514847f, -0.446515f, 0.856399f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({0.214094f,  -1.245739f, 0.173181f, 0.385317f, -0.883857f, 0.153725f,
                                0.058209f,  -1.142970f, 0.357787f, 0.560785f, 1.083051f,  1.053802f,
                                -1.377669f, -0.937825f, 0.515035f, 0.513786f, 0.515048f,  3.852731f,
                                0.570890f,  1.135566f,  0.954002f, 0.651391f, -0.315269f, 0.758969f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.772825f, -0.236819f, -0.485364f, 0.081874f, 2.314659f,  -1.867265f,
                                0.686260f,  -1.612716f, -0.471932f, 1.088951f, 0.064280f,  -1.077745f,
                                -0.715304f, 0.679598f,  -0.730367f, 0.216459f, 0.045572f,  -0.651600f,
                                2.143944f,  0.633919f,  -2.025143f, 0.186454f, -0.661786f, 0.852433f});
    test_case.add_expected_output<float>(
        Shape{1, 4, 4, 3},
        {0.357977f,  0.265504f,  -1.042098f, 0.420300f,  0.040855f,  -0.967495f, 0.294989f,  0.216078f,
         -1.011940f, 0.274893f,  0.215012f,  -1.007991f, 0.324332f,  0.377184f,  -1.079051f, 0.140310f,
         0.069755f,  -0.926549f, 0.196098f,  0.122324f,  -0.957042f, 0.791963f,  0.093056f,  -1.045666f,
         -0.043123f, 0.276709f,  -0.463525f, 0.146081f,  0.278636f,  -0.665001f, 0.872397f,  0.204653f,
         -0.902212f, 0.233920f,  0.045356f,  -0.650669f, 0.247689f,  0.055143f,  -0.270079f, 0.423475f,
         0.074996f,  -0.605837f, 0.572569f,  0.121736f,  -0.539797f, -0.127635f, 0.346899f,  -0.659494f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_mqa_4d) {
    auto model = convert_model("attention_mqa_4d.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 4, 4, 3)
    test_case.add_input<float>({-0.792521f, -0.114736f, 0.504987f,  0.865755f,  -1.200296f, -0.334501f, -0.474945f,
                                -0.653329f, 1.765454f,  0.404982f,  -1.260884f, 0.917862f,  2.122156f,  1.032465f,
                                -1.519370f, -0.484234f, 1.266911f,  -0.707669f, 0.443819f,  0.774634f,  -0.926930f,
                                -0.059525f, -3.241267f, -1.024388f, -0.252568f, -1.247783f, 1.632411f,  -1.430141f,
                                -0.440044f, 0.130741f,  1.441273f,  -1.435862f, 1.163164f,  0.010233f,  -0.981509f,
                                0.462103f,  0.199060f,  -0.600217f, 0.069802f,  -0.385314f, 0.113517f,  0.662131f,
                                1.586017f,  -1.237815f, 2.133033f,  -1.952088f, -0.151785f, 0.588317f});
    // K: (1, 1, 4, 3)
    test_case.add_input<float>({0.280992f,
                                -0.622699f,
                                -0.208122f,
                                -0.493001f,
                                -0.589365f,
                                0.849602f,
                                0.357015f,
                                -0.692910f,
                                0.899600f,
                                0.307300f,
                                0.812862f,
                                0.629629f});
    // V: (1, 1, 4, 3)
    test_case.add_input<float>({-0.828995f,
                                -0.560181f,
                                0.747294f,
                                0.610370f,
                                -0.020902f,
                                0.117327f,
                                1.277665f,
                                -0.591571f,
                                0.547097f,
                                -0.202193f,
                                -0.217681f,
                                1.098777f});
    test_case.add_expected_output<float>(
        Shape{1, 4, 4, 3},
        {0.337986f,  -0.303017f, 0.547312f,  0.205010f,  -0.423954f, 0.599463f,  0.558864f,  -0.305937f,
         0.481555f,  0.487686f,  -0.377153f, 0.524956f,  -0.169226f, -0.387052f, 0.832382f,  0.005277f,
         -0.308193f, 0.762964f,  -0.027681f, -0.357686f, 0.754208f,  0.108196f,  -0.432638f, 0.547678f,
         0.597206f,  -0.330012f, 0.463645f,  0.332367f,  -0.286605f, 0.489778f,  0.550417f,  -0.424551f,
         0.558099f,  0.385289f,  -0.361417f, 0.535184f,  0.273678f,  -0.371122f, 0.586114f,  0.322549f,
         -0.312850f, 0.592683f,  0.691556f,  -0.417890f, 0.548147f,  0.397891f,  -0.242785f, 0.454272f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_gqa_3d) {
    auto model = convert_model("attention_gqa_3d.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 3, 32)
    test_case.add_input<float>(
        {0.496714f,  -0.138264f, 0.647689f,  1.523030f,  -0.234153f, -0.234137f, 1.579213f,  0.767435f,  -0.469474f,
         0.542560f,  -0.463418f, -0.465730f, 0.241962f,  -1.913280f, -1.724918f, -0.562288f, -1.012831f, 0.314247f,
         -0.908024f, -1.412304f, 1.465649f,  -0.225776f, 0.067528f,  -1.424748f, -0.544383f, 0.110923f,  -1.150994f,
         0.375698f,  -0.600639f, -0.291694f, -0.601707f, 1.852278f,  -0.013497f, -1.057711f, 0.822545f,  -1.220844f,
         0.208864f,  -1.959670f, -1.328186f, 0.196861f,  0.738467f,  0.171368f,  -0.115648f, -0.301104f, -1.478522f,
         -0.719844f, -0.460639f, 1.057122f,  0.343618f,  -1.763040f, 0.324084f,  -0.385082f, -0.676922f, 0.611676f,
         1.031000f,  0.931280f,  -0.839218f, -0.309212f, 0.331263f,  0.975545f,  -0.479174f, -0.185659f, -1.106335f,
         -1.196207f, 0.812526f,  1.356240f,  -0.072010f, 1.003533f,  0.361636f,  -0.645120f, 0.361396f,  1.538037f,
         -0.035826f, 1.564644f,  -2.619745f, 0.821903f,  0.087047f,  -0.299007f, 0.091761f,  -1.987569f, -0.219672f,
         0.357113f,  1.477894f,  -0.518270f, -0.808494f, -0.501757f, 0.915402f,  0.328751f,  -0.529760f, 0.513267f,
         0.097078f,  0.968645f,  -0.702053f, -0.327662f, -0.392108f, -1.463515f});
    // K: (1, 3, 16)
    test_case.add_input<float>({0.296120f,  0.261055f,  0.005113f,  -0.234587f, -1.415371f, -0.420645f, -0.342715f,
                                -0.802277f, -0.161286f, 0.404051f,  1.886186f,  0.174578f,  0.257550f,  -0.074446f,
                                -1.918771f, -0.026514f, 0.060230f,  2.463242f,  -0.192361f, 0.301547f,  -0.034712f,
                                -1.168678f, 1.142823f,  0.751933f,  0.791032f,  -0.909387f, 1.402794f,  -1.401851f,
                                0.586857f,  2.190456f,  -0.990536f, -0.566298f, 0.099651f,  -0.503476f, -1.550663f,
                                0.068563f,  -1.062304f, 0.473592f,  -0.919424f, 1.549934f,  -0.783253f, -0.322062f,
                                0.813517f,  -1.230864f, 0.227460f,  1.307143f,  -1.607483f, 0.184634f});
    // V: (1, 3, 16)
    test_case.add_input<float>({0.259883f,  0.781823f,  -1.236951f, -1.320457f, 0.521942f,  0.296985f,  0.250493f,
                                0.346448f,  -0.680025f, 0.232254f,  0.293072f,  -0.714351f, 1.865775f,  0.473833f,
                                -1.191303f, 0.656554f,  -0.974682f, 0.787085f,  1.158596f,  -0.820682f, 0.963376f,
                                0.412781f,  0.822060f,  1.896793f,  -0.245388f, -0.753736f, -0.889514f, -0.815810f,
                                -0.077102f, 0.341152f,  0.276691f,  0.827183f,  0.013002f,  1.453534f,  -0.264657f,
                                2.720169f,  0.625667f,  -0.857158f, -1.070892f, 0.482472f,  -0.223463f, 0.714001f,
                                0.473238f,  -0.072829f, -0.846794f, -1.514847f, -0.446515f, 0.856399f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 32},
        {-0.578544f, 0.906466f,  0.478973f,  -0.269664f, 0.824521f,  0.163096f,  0.379487f,  1.367918f,  -0.228119f,
         0.938606f,  -0.176255f, -0.213897f, 0.699997f,  0.071186f,  0.145251f,  0.919134f,  -0.311386f, 0.091799f,
         -0.057718f, -0.457374f, -0.090073f, -0.486672f, -0.311790f, 0.810723f,  -0.398406f, 0.348400f,  0.234535f,
         -0.407879f, 0.272713f,  -0.532246f, -0.636800f, 0.777365f,  -0.031783f, 0.998567f,  -0.512509f, 0.063863f,
         0.631195f,  -0.053956f, -0.075798f, 0.656805f,  -0.155417f, 1.099274f,  -0.198931f, 0.702556f,  0.677710f,
         -0.218220f, -0.233016f, 0.786070f,  -0.288275f, -0.219073f, -0.362853f, -0.590179f, -0.078985f, -0.178768f,
         -0.097950f, 0.816286f,  -0.472167f, 0.188257f,  0.128272f,  -0.552101f, 0.747385f,  -0.110647f, -0.713881f,
         0.743961f,  -0.766305f, 0.875843f,  0.820194f,  -0.378289f, 0.890933f,  0.235868f,  0.533681f,  1.611858f,
         -0.461761f, 0.887748f,  0.238967f,  -0.423998f, 0.782344f,  0.184127f,  0.364423f,  1.225991f,  -0.431317f,
         0.092407f,  0.014144f,  -0.563205f, 0.566190f,  -0.119241f, -0.574239f, 0.759954f,  -0.489198f, 0.175638f,
         0.126567f,  -0.573394f, 0.846203f,  -0.042984f, -0.744475f, 0.736579f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_causal) {
    auto model = convert_model("attention_causal.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({0.120296f,  0.514439f,  0.711615f,  -1.124642f, -1.534114f, 1.277677f,
                                0.332314f,  -0.748487f, 1.551152f,  0.115675f,  1.179297f,  0.067518f,
                                2.060748f,  1.755341f,  -0.248964f, 0.971571f,  0.645376f,  1.368632f,
                                -0.964923f, 0.686051f,  1.058424f,  -1.758739f, -1.183259f, -2.039232f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({-0.269407f, 0.717542f,  1.502357f,  0.074095f,  1.628615f,  -1.380101f,
                                -1.703382f, -0.055548f, 0.384065f,  -0.032695f, -2.067442f, -0.089120f,
                                -1.304469f, 0.669673f,  0.366598f,  -0.939880f, -0.513867f, -1.059214f,
                                -0.062679f, 0.955142f,  -0.985726f, 0.504046f,  -0.530258f, -0.792873f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.107030f, -1.035242f, -0.553649f, -1.197878f, 1.964725f,  0.035264f,
                                -0.699726f, 0.213980f,  -0.112328f, -0.220970f, 0.614167f,  0.757508f,
                                -0.530501f, -0.575818f, -0.275052f, -2.301921f, -1.515191f, 1.366874f,
                                1.644968f,  -0.249036f, 0.576557f,  0.311250f,  3.078881f,  1.119575f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.107030f, -1.035242f, -0.553649f, -0.151585f, -0.912711f, -0.529595f, -0.308122f, -0.584946f,
         -0.412347f, -0.755049f, 0.745657f,  -0.131881f, -0.530501f, -0.575818f, -0.275052f, -0.891395f,
         -0.767198f, 0.059460f,  -0.424142f, -0.658454f, 0.108633f,  -1.459665f, -0.765382f, 1.122714f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_mask_float) {
    auto model = convert_model("attention_mask_float.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({-0.127918f, -0.955540f, -1.606446f, 0.203464f, -0.756351f, -1.422254f,
                                -0.646573f, -1.081548f, 1.687142f,  0.881640f, -0.007973f, 1.479944f,
                                0.077368f,  -0.861284f, 1.523124f,  0.538910f, -1.037246f, -0.190339f,
                                -0.875618f, -1.382800f, 0.926178f,  1.909417f, -1.398568f, 0.562969f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({-0.650643f, -0.487125f, -0.592394f, -0.863991f, 0.048522f,  -0.830950f,
                                0.270457f,  -0.050238f, -0.238948f, -0.907564f, -0.576771f, 0.755391f,
                                0.500917f,  -0.977555f, 0.099332f,  0.751387f,  -1.669405f, 0.543360f,
                                -0.662624f, 0.570599f,  -0.763259f, -1.804882f, -1.627542f, 0.048085f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({0.259723f,  -0.904317f, 0.638592f,  -1.661520f, -0.066080f, -1.211016f,
                                -0.651836f, 0.047399f,  -0.860413f, -0.384556f, 1.006293f,  -0.576892f,
                                0.835692f,  -1.129707f, 0.529804f,  1.441569f,  -2.471644f, -0.796895f,
                                0.577072f,  -0.203045f, 0.371146f,  -0.603985f, 0.086590f,  -0.155677f});
    // attn_mask: (1, 1, 4, 4) — lower triangular float mask
    test_case.add_input<float>({0.0f,
                                -10000.0f,
                                -10000.0f,
                                -10000.0f,
                                0.0f,
                                0.0f,
                                -10000.0f,
                                -10000.0f,
                                0.0f,
                                0.0f,
                                0.0f,
                                -10000.0f,
                                0.0f,
                                0.0f,
                                0.0f,
                                0.0f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.259723f,  -0.904317f, 0.638592f, -0.670610f, -0.498413f, -0.257053f, -0.529244f, -0.382512f,
         -0.320152f, -0.514261f, 0.291701f, -0.555729f, 0.835692f,  -1.129707f, 0.529804f,  1.204720f,
         -1.947056f, -0.278264f, 1.169140f, -1.832562f, -0.273470f, 1.201382f,  -2.001132f, -0.412585f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_mask_bool) {
    auto model = convert_model("attention_mask_bool.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({1.167782f, 0.254421f,  0.337603f,  -0.411877f, -0.487606f, -0.432558f,
                                0.394452f, -0.420984f, 0.289775f,  2.075401f,  0.871125f,  -0.326024f,
                                1.201214f, -0.408075f, -2.038125f, -1.008086f, -1.870792f, -0.351513f,
                                0.018418f, 1.676437f,  0.326927f,  -0.219101f, 0.829406f,  -2.211135f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({0.235615f, 0.770865f,  -1.478586f, 1.143754f,  0.338496f,  -0.415288f,
                                0.632782f, 2.270693f,  0.181866f,  0.248221f,  -0.459361f, -0.849844f,
                                0.830336f, -0.856084f, 0.071566f,  -0.477657f, 0.478980f,  0.333662f,
                                1.037540f, -0.510016f, -0.269875f, -0.978764f, -0.444293f, 0.377301f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({0.756989f,  -0.922165f, 0.869606f,  1.355638f, 0.413435f, 1.876796f,
                                -0.773789f, -1.244655f, -1.778720f, 1.496044f, 0.654366f, -0.055585f,
                                0.279969f,  -1.125489f, 2.445752f,  0.129221f, 0.109395f, 0.725767f,
                                0.481009f,  0.223884f,  -0.790474f, 0.471468f, 1.882025f, 1.345420f});
    // attn_mask: (1, 1, 4, 4) bool — lower triangular
    test_case.add_input<bool>(
        {true, false, false, false, true, true, false, false, true, true, true, false, true, true, true, true});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.756989f,  -0.922165f, 0.869606f,  1.003042f,  -0.373216f, 1.283574f,  0.603106f, -0.411673f,
         0.590585f,  0.369631f,  -0.489830f, 0.009988f,  0.279969f,  -1.125489f, 2.445752f, 0.231076f,
         -0.724973f, 1.887901f,  0.229914f,  -0.068798f, 0.681136f,  0.338080f,  0.258214f, 0.664186f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_custom_scale) {
    auto model = convert_model("attention_custom_scale.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({1.593187f,  -0.511216f, -0.989605f, -0.125787f, 0.055725f,  1.094192f,
                                -1.692465f, 1.529550f,  -0.158008f, -0.426881f, -1.012104f, -1.654857f,
                                0.823171f,  0.073318f,  -1.289961f, -1.295079f, -0.335785f, 1.669021f,
                                -0.259591f, -1.503143f, -0.245743f, -0.272724f, -2.696887f, -0.054295f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({-0.230935f, 0.696206f,  1.848956f,  1.126565f,  -0.268889f, -1.106526f,
                                2.573360f,  0.059218f,  0.013929f,  -0.024125f, 0.198085f,  -0.144360f,
                                -0.573662f, -0.546859f, -0.032753f, -0.543425f, -0.712846f, 0.106430f,
                                -0.254977f, 1.503993f,  -2.650970f, 1.091507f,  1.246085f,  -2.073390f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.342688f, -0.371441f, -1.407512f, -0.777817f, -1.110576f, 1.752270f,
                                0.935678f,  1.271555f,  0.721672f,  -1.129052f, -0.524520f, 0.489375f,
                                -1.222128f, 0.712998f,  -0.240325f, -0.374821f, 0.710960f,  0.444263f,
                                -0.360966f, 1.159330f,  -1.081063f, 0.615936f,  0.593101f,  -0.309546f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.175016f,  0.297030f,  1.008946f,  -0.314263f, -0.197272f, -0.397902f, -0.615685f, -0.441686f,
         -0.360722f, -0.612660f, -0.599629f, 1.158077f,  0.054589f,  0.835598f,  -0.574786f, -0.731885f,
         0.722422f,  0.079574f,  -0.591538f, 0.747547f,  -0.051516f, -0.699099f, 0.720287f,  0.091489f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_kv_cache) {
    auto model = convert_model("attention_kv_cache.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 1, 3)
    test_case.add_input<float>({0.326133f, -1.251114f, 0.924027f, -0.184902f, -0.522723f, 1.049009f});
    // K: (1, 2, 1, 3)
    test_case.add_input<float>({-0.704344f, -1.408461f, -1.556629f, 0.606010f, -1.280429f, 1.754794f});
    // V: (1, 2, 1, 3)
    test_case.add_input<float>({-2.081929f, 1.696456f, 0.211017f, -0.096713f, -0.544919f, 0.399136f});
    // past_key: (1, 2, 3, 3)
    test_case.add_input<float>({-0.037635f,
                                1.103302f,
                                0.114228f,
                                0.150302f,
                                -0.363612f,
                                -0.056946f,
                                0.307802f,
                                -1.710168f,
                                -1.348185f,
                                0.743264f,
                                0.170865f,
                                -0.183983f,
                                0.018434f,
                                0.347582f,
                                -0.539760f,
                                -0.778305f,
                                0.195845f,
                                -0.978373f});
    // past_value: (1, 2, 3, 3)
    test_case.add_input<float>({0.408253f,
                                -1.702584f,
                                1.029156f,
                                0.472597f,
                                0.256030f,
                                0.982691f,
                                1.665474f,
                                1.014370f,
                                -1.840874f,
                                -1.279577f,
                                -0.624819f,
                                0.026091f,
                                0.517659f,
                                -0.725744f,
                                0.186767f,
                                -0.755383f,
                                -0.611518f,
                                -1.406661f});
    // Y: (1, 2, 1, 3)
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {0.340146f, 0.676396f, -0.278156f, -0.247441f, -0.581235f, 0.156636f});
    // present_key: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.037635f, 1.103302f,  0.114228f,  0.150302f,  -0.363612f, -0.056946f, 0.307802f,  -1.710168f,
         -1.348185f, -0.704344f, -1.408461f, -1.556629f, 0.743264f,  0.170865f,  -0.183983f, 0.018434f,
         0.347582f,  -0.539760f, -0.778305f, 0.195845f,  -0.978373f, 0.606010f,  -1.280429f, 1.754794f});
    // present_value: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.408253f,  -1.702584f, 1.029156f,  0.472597f,  0.256030f,  0.982691f,  1.665474f,  1.014370f,
         -1.840874f, -2.081929f, 1.696456f,  0.211017f,  -1.279577f, -0.624819f, 0.026091f,  0.517659f,
         -0.725744f, 0.186767f,  -0.755383f, -0.611518f, -1.406661f, -0.096713f, -0.544919f, 0.399136f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_softcap) {
    auto model = convert_model("attention_softcap.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({-0.923233f, -1.351685f, -0.975873f, 1.053642f,  -0.949399f, 2.632382f,
                                0.493318f,  0.184836f,  -0.858358f, 0.700310f,  -0.575638f, 0.122010f,
                                2.560085f,  -0.096060f, 1.149273f,  -0.703176f, -0.034988f, 1.770801f,
                                -0.626967f, 1.812449f,  0.707752f,  -0.562467f, 0.632408f,  0.972554f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({0.621810f, -1.570225f, -0.727137f, -0.247519f, -0.074433f, 0.620672f,
                                0.177701f, -1.335344f, 0.380198f,  0.610586f,  0.559790f,  1.080781f,
                                0.833922f, 0.459180f,  -0.070166f, -1.660961f, 0.429618f,  0.207688f,
                                0.271579f, -1.276749f, -1.081057f, 1.053153f,  -0.039555f, 0.681501f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({0.028318f,  0.029756f,  0.938284f, -0.516045f, 0.096121f,  -0.462275f,
                                -0.434496f, -0.309172f, 0.222134f, -0.478749f, 1.255756f,  -0.894607f,
                                -0.186872f, -0.439731f, 1.446978f, 0.196555f,  1.031844f,  -1.485560f,
                                0.267050f,  0.889631f,  0.082284f, 1.065480f,  -0.517288f, 1.409347f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.217310f, -0.010507f, 0.432435f, -0.418403f, 0.393266f,  -0.258099f, -0.274749f, 0.222249f,
         0.149638f,  -0.297697f, 0.183658f, 0.133948f,  0.548682f,  -0.324987f, 1.232658f,  0.393897f,
         0.368712f,  -0.122598f, 0.260566f, 0.421482f,  -0.243643f, 0.329123f,  0.370001f,  -0.109046f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_causal_softcap) {
    auto model = convert_model("attention_causal_softcap.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3) — same inputs as attention_causal test
    test_case.add_input<float>({0.120296f,  0.514439f,  0.711615f,  -1.124642f, -1.534114f, 1.277677f,
                                0.332314f,  -0.748487f, 1.551152f,  0.115675f,  1.179297f,  0.067518f,
                                2.060748f,  1.755341f,  -0.248964f, 0.971571f,  0.645376f,  1.368632f,
                                -0.964923f, 0.686051f,  1.058424f,  -1.758739f, -1.183259f, -2.039232f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({-0.269407f, 0.717542f,  1.502357f,  0.074095f,  1.628615f,  -1.380101f,
                                -1.703382f, -0.055548f, 0.384065f,  -0.032695f, -2.067442f, -0.089120f,
                                -1.304469f, 0.669673f,  0.366598f,  -0.939880f, -0.513867f, -1.059214f,
                                -0.062679f, 0.955142f,  -0.985726f, 0.504046f,  -0.530258f, -0.792873f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.107030f, -1.035242f, -0.553649f, -1.197878f, 1.964725f,  0.035264f,
                                -0.699726f, 0.213980f,  -0.112328f, -0.220970f, 0.614167f,  0.757508f,
                                -0.530501f, -0.575818f, -0.275052f, -2.301921f, -1.515191f, 1.366874f,
                                1.644968f,  -0.249036f, 0.576557f,  0.311250f,  3.078881f,  1.119575f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.107030f, -1.035242f, -0.553649f, -0.204205f, -0.767998f, -0.501187f, -0.336917f, -0.508691f,
         -0.395867f, -0.732414f, 0.696189f,  -0.129281f, -0.530501f, -0.575818f, -0.275052f, -0.969258f,
         -0.808488f, 0.131632f,  -0.415063f, -0.666371f, 0.144377f,  -0.918016f, -0.294001f, 0.962115f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_mqa_3d) {
    auto model = convert_model("attention_mqa_3d.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 3, 32) — 3D MQA with q_num_heads=4, kv_num_heads=1
    test_case.add_input<float>(
        {0.214094f,  -1.245739f, 0.173181f,  0.385317f,  -0.883857f, 0.153725f,  0.058209f,  -1.142970f, 0.357787f,
         0.560785f,  1.083051f,  1.053802f,  -1.377669f, -0.937825f, 0.515035f,  0.513786f,  0.515048f,  3.852731f,
         0.570890f,  1.135566f,  0.954002f,  0.651391f,  -0.315269f, 0.758969f,  -0.772825f, -0.236819f, -0.485364f,
         0.081874f,  2.314659f,  -1.867265f, 0.686260f,  -1.612716f, -0.471932f, 1.088951f,  0.064280f,  -1.077745f,
         -0.715304f, 0.679598f,  -0.730367f, 0.216459f,  0.045572f,  -0.651600f, 2.143944f,  0.633919f,  -2.025143f,
         0.186454f,  -0.661786f, 0.852433f,  -0.792521f, -0.114736f, 0.504987f,  0.865755f,  -1.200296f, -0.334501f,
         -0.474945f, -0.653329f, 1.765454f,  0.404982f,  -1.260884f, 0.917862f,  2.122156f,  1.032465f,  -1.519370f,
         -0.484234f, 1.266911f,  -0.707669f, 0.443819f,  0.774634f,  -0.926930f, -0.059525f, -3.241267f, -1.024388f,
         -0.252568f, -1.247783f, 1.632411f,  -1.430141f, -0.440044f, 0.130741f,  1.441273f,  -1.435862f, 1.163164f,
         0.010233f,  -0.981509f, 0.462103f,  0.199060f,  -0.600217f, 0.069802f,  -0.385314f, 0.113517f,  0.662131f,
         1.586017f,  -1.237815f, 2.133033f,  -1.952088f, -0.151785f, 0.588317f});
    // K: (1, 3, 8)
    test_case.add_input<float>({0.280992f,  -0.622699f, -0.208122f, -0.493001f, -0.589365f, 0.849602f,
                                0.357015f,  -0.692910f, 0.899600f,  0.307300f,  0.812862f,  0.629629f,
                                -0.828995f, -0.560181f, 0.747294f,  0.610370f,  -0.020902f, 0.117327f,
                                1.277665f,  -0.591571f, 0.547097f,  -0.202193f, -0.217681f, 1.098777f});
    // V: (1, 3, 8)
    test_case.add_input<float>({0.825416f,  0.813510f,  1.305479f, 0.021004f,  0.681953f,  -0.310267f,
                                0.324166f,  -0.130143f, 0.096996f, 0.595157f,  -0.818221f, 2.092387f,
                                -1.006017f, -1.214189f, 1.158111f, 0.791663f,  0.624120f,  0.628345f,
                                -0.012247f, -0.897254f, 0.075805f, -0.677162f, 0.975120f,  -0.147057f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 32},
        {0.584764f,  0.724167f,  0.503125f,  0.499875f,  0.105036f,  -0.625041f, 0.657639f,  0.136957f,  0.270539f,
         0.623238f,  -0.452432f, 1.312982f,  -0.630656f, -1.021292f, 1.040076f,  0.519945f,  0.387734f,  0.625261f,
         -0.304596f, 0.584346f,  -0.396129f, -0.906920f, 1.017433f,  0.299586f,  0.561326f,  0.682043f,  0.229291f,
         0.147373f,  0.011446f,  -0.687052f, 0.802709f,  0.090234f,  0.573690f,  0.686437f,  0.269369f,  0.120435f,
         0.040868f,  -0.671063f, 0.786234f,  0.076085f,  0.380968f,  0.640075f,  -0.225713f, 0.804712f,  -0.392960f,
         -0.899516f, 0.968444f,  0.344800f,  0.468962f,  0.677608f,  0.096148f,  0.687704f,  -0.176567f, -0.779856f,
         0.830123f,  0.257721f,  0.596900f,  0.703859f,  0.398307f,  0.179405f,  0.106362f,  -0.632445f, 0.724410f,
         0.069488f,  0.544325f,  0.695915f,  0.290789f,  0.422250f,  -0.006723f, -0.690354f, 0.758271f,  0.153030f,
         0.620987f,  0.722240f,  0.533878f,  0.244191f,  0.174668f,  -0.592084f, 0.659237f,  0.063294f,  0.463907f,
         0.680591f,  0.107749f,  0.755809f,  -0.183249f, -0.781910f, 0.820756f,  0.273910f,  0.550951f,  0.630505f,
         -0.084503f, -0.401460f, -0.066788f, -0.745357f, 0.977726f,  -0.002029f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_kv_cache_causal) {
    auto model = convert_model("attention_kv_cache_causal.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 1, 3) — single token with KV cache + causal masking
    test_case.add_input<float>({1.382159f, 0.648710f, -0.167118f, 0.146714f, 1.206509f, -0.816936f});
    // K: (1, 2, 1, 3)
    test_case.add_input<float>({0.368673f, -0.393339f, 0.028745f, 1.278452f, 0.191099f, 0.046437f});
    // V: (1, 2, 1, 3)
    test_case.add_input<float>({-1.359856f, 0.746254f, 0.645484f, 2.163255f, -0.307778f, 0.219150f});
    // past_key: (1, 2, 3, 3)
    test_case.add_input<float>({0.249384f,
                                1.577453f,
                                -0.095296f,
                                0.279022f,
                                0.607897f,
                                0.186609f,
                                -0.446434f,
                                0.194090f,
                                1.073632f,
                                -1.026515f,
                                0.132970f,
                                -0.700121f,
                                1.195047f,
                                -1.523187f,
                                -0.558922f,
                                0.377212f,
                                1.565524f,
                                -0.065750f});
    // past_value: (1, 2, 3, 3)
    test_case.add_input<float>({-0.555200f,
                                1.881157f,
                                -1.448014f,
                                -2.198806f,
                                0.440014f,
                                -0.502054f,
                                -1.021233f,
                                0.708356f,
                                0.243801f,
                                -0.564079f,
                                -1.280304f,
                                0.872457f,
                                0.650201f,
                                -0.099176f,
                                1.846637f,
                                -1.070085f,
                                -1.525525f,
                                -0.691908f});
    // Y: (1, 2, 1, 3)
    test_case.add_expected_output<float>(Shape{1, 2, 1, 3},
                                         {-1.230125f, 1.108099f, -0.550524f, -0.184113f, -1.118260f, 0.035077f});
    // present_key: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.249384f,  1.577453f,  -0.095296f, 0.279022f, 0.607897f,  0.186609f, -0.446434f, 0.194090f,
         1.073632f,  0.368673f,  -0.393339f, 0.028745f, -1.026515f, 0.132970f, -0.700121f, 1.195047f,
         -1.523187f, -0.558922f, 0.377212f,  1.565524f, -0.065750f, 1.278452f, 0.191099f,  0.046437f});
    // present_value: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.555200f, 1.881157f,  -1.448014f, -2.198806f, 0.440014f,  -0.502054f, -1.021233f, 0.708356f,
         0.243801f,  -1.359856f, 0.746254f,  0.645484f,  -0.564079f, -1.280304f, 0.872457f,  0.650201f,
         -0.099176f, 1.846637f,  -1.070085f, -1.525525f, -0.691908f, 2.163255f,  -0.307778f, 0.219150f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_kv_cache_gqa) {
    auto model = convert_model("attention_kv_cache_gqa.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 4, 1, 3) — GQA with KV cache, q_num_heads=4, kv_num_heads=2
    test_case.add_input<float>({-0.045586f,
                                0.243339f,
                                -0.241236f,
                                0.352055f,
                                -1.251539f,
                                1.443765f,
                                -0.082151f,
                                1.117296f,
                                0.342725f,
                                0.456753f,
                                0.569767f,
                                0.447709f});
    // K: (1, 2, 1, 3)
    test_case.add_input<float>({0.642723f, 1.329153f, 0.196521f, 0.709004f, -0.089736f, 1.440117f});
    // V: (1, 2, 1, 3)
    test_case.add_input<float>({-0.676392f, 1.800940f, -0.040158f, -1.430775f, 0.128104f, -0.681052f});
    // past_key: (1, 2, 3, 3)
    test_case.add_input<float>({0.840644f,
                                -0.652624f,
                                -0.446183f,
                                -1.889541f,
                                -0.452306f,
                                -2.423879f,
                                -1.583903f,
                                0.760415f,
                                0.785800f,
                                0.425458f,
                                -0.966976f,
                                -0.047711f,
                                -0.003603f,
                                -1.158365f,
                                1.503398f,
                                0.877362f,
                                -0.220964f,
                                0.026886f});
    // past_value: (1, 2, 3, 3)
    test_case.add_input<float>({0.208383f,
                                -2.041735f,
                                -0.247177f,
                                -0.681984f,
                                -1.001620f,
                                -0.281100f,
                                1.797687f,
                                0.640843f,
                                -0.571179f,
                                0.572583f,
                                1.399355f,
                                0.924634f,
                                0.059630f,
                                -0.646937f,
                                0.698223f,
                                0.393485f,
                                0.895193f,
                                0.635172f});
    // Y: (1, 4, 1, 3)
    test_case.add_expected_output<float>(Shape{1, 4, 1, 3},
                                         {0.076141f,
                                          -0.128282f,
                                          -0.279242f,
                                          0.467538f,
                                          -0.493630f,
                                          -0.304832f,
                                          -0.333913f,
                                          0.380137f,
                                          0.196774f,
                                          -0.308233f,
                                          0.372735f,
                                          0.221593f});
    // present_key: (1, 2, 4, 3) — kv_num_heads=2, not q_num_heads=4
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.840644f,  -0.652624f, -0.446183f, -1.889541f, -0.452306f, -2.423879f, -1.583903f, 0.760415f,
         0.785800f,  0.642723f,  1.329153f,  0.196521f,  0.425458f,  -0.966976f, -0.047711f, -0.003603f,
         -1.158365f, 1.503398f,  0.877362f,  -0.220964f, 0.026886f,  0.709004f,  -0.089736f, 1.440117f});
    // present_value: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.208383f,  -2.041735f, -0.247177f, -0.681984f, -1.001620f, -0.281100f, 1.797687f, 0.640843f,
         -0.571179f, -0.676392f, 1.800940f,  -0.040158f, 0.572583f,  1.399355f,  0.924634f, 0.059630f,
         -0.646937f, 0.698223f,  0.393485f,  0.895193f,  0.635172f,  -1.430775f, 0.128104f, -0.681052f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_diff_seq_len) {
    auto model = convert_model("attention_diff_seq_len.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 2, 3) — seq_q=2, seq_kv=6 (cross-attention-like)
    test_case.add_input<float>({1.049553f,
                                -0.535235f,
                                1.317394f,
                                0.197600f,
                                2.075261f,
                                -0.689188f,
                                1.735964f,
                                0.197911f,
                                -0.651418f,
                                -0.483886f,
                                -0.320347f,
                                0.424166f});
    // K: (1, 2, 6, 3)
    test_case.add_input<float>(
        {0.522835f,  -0.573700f, -0.024355f, 2.142270f,  1.727543f, 0.436324f,  0.038003f,  0.120031f,  0.613518f,
         -1.022793f, -0.257377f, -1.668584f, 0.399223f,  0.647196f, -0.483186f, 1.573987f,  -1.225766f, -1.464375f,
         0.224452f,  1.047098f,  1.683928f,  -0.458884f, 1.078681f, -0.038508f, -0.172627f, 0.883660f,  0.652323f,
         -1.576392f, 1.476540f,  1.380091f,  -0.625563f, 0.395804f, 0.494030f,  0.260674f,  -0.550305f, -0.671623f});
    // V: (1, 2, 6, 3)
    test_case.add_input<float>(
        {-0.025554f, 1.172729f,  0.543600f,  -0.370614f, 0.771699f, -2.848543f, 1.148766f,  -1.739714f, -0.362441f,
         -1.119670f, -1.294681f, 1.160827f,  -0.467701f, 0.346504f, -0.046921f, 0.477041f,  0.076822f,  -1.282992f,
         0.996267f,  -0.493757f, -1.556582f, -0.428115f, 1.500760f, 0.850222f,  -0.348652f, -0.349258f, -0.321635f,
         2.076748f,  0.381935f,  0.430042f,  1.030283f,  0.238789f, -0.259042f, -0.196350f, -0.071601f, -0.037222f});
    // Y: (1, 2, 2, 3)
    test_case.add_expected_output<float>(Shape{1, 2, 2, 3},
                                         {0.087744f,
                                          0.192022f,
                                          -1.163301f,
                                          -0.317679f,
                                          0.342994f,
                                          -1.627566f,
                                          0.149217f,
                                          0.118019f,
                                          -0.205577f,
                                          0.717496f,
                                          0.189523f,
                                          -0.146707f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_softcap_mask_float) {
    auto model = convert_model("attention_softcap_mask_float.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3) — softcap=2.0 with float mask (manual decomposition path)
    test_case.add_input<float>({0.727630f,  0.051946f,  0.732640f, -0.080717f, 0.078635f,  -1.998201f,
                                0.916328f,  0.346488f,  0.998010f, -2.896255f, 2.088375f,  -0.139590f,
                                1.108183f,  -1.039906f, 0.612774f, -1.053416f, -0.623769f, 1.914031f,
                                -0.190682f, 0.217433f,  0.870068f, 0.495682f,  0.150419f,  0.364961f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({2.403416f,  -0.057619f, 0.201099f, 1.050654f,  1.105526f, 1.187030f,
                                0.638730f,  -1.143005f, 1.633432f, -1.146345f, 0.302635f, -0.754276f,
                                -0.064138f, 0.328762f,  0.321357f, 0.421921f,  1.613711f, 0.453534f,
                                -0.244157f, 0.964087f,  1.189471f, -1.227608f, 0.597400f, 0.701173f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.297563f, 1.375707f,  -0.150056f, 0.125576f,  -0.173072f, 0.015579f,
                                -1.096275f, -1.440051f, 1.594505f,  -0.846961f, -0.991392f, -2.153390f,
                                -0.638962f, -1.323090f, 1.642015f,  1.009817f,  -0.688150f, 2.252436f,
                                0.981766f,  -0.324831f, -2.499406f, 2.290943f,  -1.389573f, -1.645399f});
    // attn_mask: (1, 1, 4, 4) — lower triangular float mask
    test_case.add_input<float>({0.0f,
                                -10000.0f,
                                -10000.0f,
                                -10000.0f,
                                0.0f,
                                0.0f,
                                -10000.0f,
                                -10000.0f,
                                0.0f,
                                0.0f,
                                0.0f,
                                -10000.0f,
                                0.0f,
                                0.0f,
                                0.0f,
                                0.0f});
    // Y: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.297563f, 1.375707f,  -0.150056f, -0.170432f, 0.910380f,  -0.100291f, -0.363657f, 0.017126f,
         0.397768f,  -0.745860f, -0.868437f, -1.783548f, -0.638962f, -1.323090f, 1.642015f,  -0.057527f,
         -1.099181f, 1.857277f,  0.568421f,  -0.696923f, 0.045950f,  0.855951f,  -0.863237f, 0.067472f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_softcap_mask_bool) {
    auto model = convert_model("attention_softcap_mask_bool.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3) — softcap=2.0 with boolean mask (manual path, bool->float conversion)
    test_case.add_input<float>({1.022570f,  2.439752f,  1.384273f,  0.563909f,  0.594754f,  0.853416f,
                                0.758929f,  0.281191f,  0.104201f,  -0.062593f, -0.753965f, -0.280675f,
                                -1.692957f, -0.098340f, -0.988591f, -1.103589f, 0.179894f,  1.392002f,
                                0.918317f,  -1.570501f, -0.989628f, 0.940771f,  -0.982487f, -0.224633f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({0.550052f,  -0.968344f, 0.105376f,  -1.334026f, -0.601368f, 0.319782f,
                                -1.592994f, 0.440475f,  -0.019638f, 0.552490f,  0.223914f,  1.364140f,
                                0.125225f,  -0.429406f, 0.122298f,  0.543298f,  0.048860f,  0.040592f,
                                -0.701992f, -0.662901f, -1.402605f, 1.749577f,  -1.243863f, -0.692905f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.718407f, 0.894924f,  -0.294950f, 1.247742f,  -0.673491f, 0.278994f,
                                -0.835347f, 2.145149f,  -1.187598f, 0.309821f,  0.633777f,  0.413799f,
                                -0.185288f, -0.129821f, 0.043811f,  -0.147002f, 0.963879f,  2.210523f,
                                -0.557492f, -1.369803f, -0.088282f, 2.579709f,  -0.803675f, 1.639117f});
    // attn_mask: (1, 1, 4, 4) bool — lower triangular (true=attend)
    test_case.add_input<bool>(
        {true, false, false, false, true, true, false, false, true, true, true, false, true, true, true, true});
    // Y: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.718407f, 0.894924f, -0.294950f, 0.083588f,  0.255165f,  -0.060837f, -0.269058f, 0.827289f,
         -0.379579f, 0.011777f, 0.637912f,  -0.187854f, -0.185288f, -0.129821f, 0.043811f,  -0.168807f,
         0.340980f,  0.976508f, -0.357822f, -0.477100f, 0.489599f,  1.190461f,  -0.484776f, 1.201895f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_batch2) {
    auto model = convert_model("attention_batch2.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (2, 2, 4, 3) — batch_size=2
    test_case.add_input<float>({1.677701f,  -0.553588f, 0.568983f,  1.628397f,  -0.379128f, -0.203580f, -0.581681f,
                                -1.014757f, -0.649278f, -1.223940f, 0.034083f,  -0.769973f, 0.233786f,  -1.555896f,
                                0.330880f,  0.833529f,  -1.993736f, 0.374057f,  1.227669f,  -1.209641f, 1.672572f,
                                0.419019f,  -0.705012f, -0.055769f, 0.558327f,  0.076005f,  0.538756f,  -0.920674f,
                                0.169361f,  -1.413715f, -0.111226f, -0.903908f, -0.735530f, 1.236093f,  1.091310f,
                                0.609138f,  -1.092313f, -0.316408f, 1.213098f,  0.141717f,  2.319330f,  0.393318f,
                                0.192049f,  -0.309116f, 0.133541f,  -0.152470f, 0.708109f,  0.956702f});
    // K: (2, 2, 4, 3)
    test_case.add_input<float>({-0.785989f, -1.331233f, -1.836205f, 0.507991f,  -1.103367f, -2.152891f, 0.388579f,
                                2.493000f,  -0.006071f, 0.838491f,  0.081829f,  -0.098890f, 0.919077f,  -0.290275f,
                                0.267392f,  0.321698f,  -0.668090f, 0.992042f,  -0.174960f, -0.755745f, 0.536510f,
                                -0.898468f, 0.028181f,  -0.009119f, 1.085896f,  0.474698f,  -0.025027f, 0.817766f,
                                1.390208f,  0.557810f,  0.010353f,  -1.311836f, -1.065114f, -0.305225f, -0.609512f,
                                -0.186971f, 0.056650f,  0.529693f,  -0.070499f, 0.486502f,  0.064474f,  -1.975467f,
                                -0.939335f, -0.144088f, -1.209695f, 0.599929f,  1.530751f,  1.218762f});
    // V: (2, 2, 4, 3)
    test_case.add_input<float>({-0.213443f, 1.490726f,  0.148667f,  -0.337086f, -0.613403f, -0.302470f, -0.388177f,
                                0.170416f,  0.160574f,  0.003046f,  0.436938f,  1.190646f,  0.949554f,  -1.484898f,
                                -2.553921f, 0.934320f,  -1.366879f, -0.224765f, -1.170113f, -1.801980f, 0.541463f,
                                0.759155f,  -0.576510f, -2.591042f, -0.546244f, 0.391804f,  -1.478912f, 0.183360f,
                                -0.015310f, 0.579292f,  0.119580f,  -0.973069f, 1.196571f,  -0.158530f, -0.027305f,
                                -0.933268f, -0.443282f, -0.884803f, -0.172946f, 1.711708f,  -1.371901f, -1.613561f,
                                1.471170f,  -0.209324f, -0.669073f, 1.039905f,  -0.605616f, 1.826010f});
    // Y: (2, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{2, 2, 4, 3},
        {-0.166310f, 0.212826f,  0.543234f,  -0.213388f, 0.101926f,  0.318213f,  -0.244788f, 0.644002f,
         0.065710f,  -0.246961f, 0.717590f,  0.121477f,  0.259517f,  -1.429630f, -0.810381f, 0.316639f,
         -1.466488f, -0.807307f, 0.461846f,  -1.459568f, -0.789375f, 0.353310f,  -1.386105f, -1.080682f,
         -0.116249f, -0.031850f, -0.247219f, -0.044228f, -0.413144f, 0.152197f,  -0.035515f, -0.486823f,
         0.250045f,  -0.074804f, 0.083506f,  -0.153397f, 0.785283f,  -0.624481f, 0.412797f,  0.880455f,
         -0.668594f, 1.260620f,  0.931096f,  -0.776981f, -0.151115f, 0.801838f,  -0.673882f, 0.952639f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_present_no_past) {
    auto model = convert_model("attention_present_no_past.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3) — 3 outputs without past (present = current K/V)
    test_case.add_input<float>({0.677926f, -0.487911f, 2.157308f,  -0.605715f, 0.742095f,  0.299293f,
                                1.301741f, 1.561511f,  0.032004f,  -0.753418f, 0.459972f,  -0.677715f,
                                2.013387f, 0.136535f,  -0.365322f, 0.184680f,  -1.347126f, -0.971614f,
                                1.200414f, -0.656894f, -1.046911f, 0.536653f,  1.185704f,  0.718953f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({0.996048f,  -0.756795f, -1.421811f, 1.501334f,  -0.322680f, -0.250833f,
                                1.328194f,  0.556230f,  0.455888f,  2.165002f,  -0.643518f, 0.927840f,
                                0.057013f,  0.268592f,  1.528468f,  0.507836f,  0.538296f,  1.072507f,
                                -0.364953f, -0.839210f, -1.044809f, -1.966357f, 2.056207f,  -1.103208f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.221254f, -0.276813f, 0.307407f,  0.815737f,  0.860474f, -0.583077f,
                                -0.167122f, 0.282580f,  -0.248691f, 1.607346f,  0.490975f, 0.734878f,
                                0.662881f,  1.173474f,  0.181022f,  -1.296832f, 0.399688f, -0.651357f,
                                -0.528617f, 0.586364f,  1.238283f,  0.021272f,  0.308833f, 1.702215f});
    // Y: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {1.135819f,  0.473164f, 0.391118f,  0.387219f, 0.351068f,  -0.033320f, 0.515863f, 0.408149f,
         -0.001367f, 0.225511f, 0.208291f,  0.004389f, -0.568708f, 0.630642f,  0.114516f, -0.462505f,
         0.597372f,  1.021277f, -0.496154f, 0.599542f, 0.792318f,  -0.305059f, 0.656953f, 0.223635f});
    // present_key: (1, 2, 4, 3) — same as K (no past to concatenate)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.996048f, -0.756795f, -1.421811f, 1.501334f,  -0.322680f, -0.250833f, 1.328194f, 0.556230f,
         0.455888f, 2.165002f,  -0.643518f, 0.927840f,  0.057013f,  0.268592f,  1.528468f, 0.507836f,
         0.538296f, 1.072507f,  -0.364953f, -0.839210f, -1.044809f, -1.966357f, 2.056207f, -1.103208f});
    // present_value: (1, 2, 4, 3) — same as V (no past to concatenate)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.221254f, -0.276813f, 0.307407f,  0.815737f, 0.860474f, -0.583077f, -0.167122f, 0.282580f,
         -0.248691f, 1.607346f,  0.490975f,  0.734878f, 0.662881f, 1.173474f,  0.181022f,  -1.296832f,
         0.399688f,  -0.651357f, -0.528617f, 0.586364f, 1.238283f, 0.021272f,  0.308833f,  1.702215f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_gqa_causal) {
    auto model = convert_model("attention_gqa_causal.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 4, 4, 3) — GQA with causal masking, q_num_heads=4, kv_num_heads=2
    test_case.add_input<float>({0.240753f,  2.601683f,  0.565510f,  -1.760763f, 0.753342f,  0.381158f,  1.289753f,
                                0.673181f,  -0.138456f, -1.224298f, -0.209023f, -0.850520f, -0.580523f, 0.588578f,
                                1.669904f,  0.394672f,  -1.195883f, 0.444603f,  1.196631f,  -0.609783f, -0.134017f,
                                0.014688f,  -0.784898f, 0.648280f,  -0.120948f, 0.419532f,  -0.887492f, -0.437458f,
                                0.722381f,  -0.372833f, 1.726964f,  -0.399636f, 0.224685f,  0.932591f,  -1.418366f,
                                -1.760809f, -1.525656f, 1.262584f,  -0.551858f, 2.558199f,  -0.564248f, 0.184551f,
                                1.542110f,  2.006093f,  2.061504f,  1.208366f,  1.024063f,  0.592527f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({0.778361f,  -0.551186f, -0.818199f, -0.003374f, -0.170185f, -0.453228f,
                                0.696387f,  0.955305f,  0.088407f,  1.477530f,  -1.141689f, -0.193659f,
                                -0.716822f, -1.866537f, -0.082681f, -0.121748f, 1.513450f,  0.630812f,
                                -1.024187f, 1.854093f,  1.221034f,  0.582098f,  -0.226484f, -0.959439f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.372207f, 1.088749f,  1.884586f,  1.543244f,  -0.488849f, -1.119617f,
                                0.140886f,  -1.768439f, 0.323168f,  -0.147603f, -0.466036f, -1.594703f,
                                0.513600f,  -0.532701f, -1.169917f, -2.872262f, -0.027515f, 1.772252f,
                                1.661259f,  -0.457096f, -0.602212f, 0.468774f,  -0.998385f, 0.301792f});
    // Y: (1, 4, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 4, 4, 3},
        {-0.372207f, 1.088749f,  1.884586f,  1.043291f,  -0.077079f, -0.335489f, 0.256285f,  -0.624200f,
         0.527349f,  0.517354f,  -0.237278f, -0.074090f, -0.372207f, 1.088749f,  1.884586f,  0.420766f,
         0.435643f,  0.640882f,  0.231063f,  -0.034779f, 0.743644f,  0.222117f,  -0.325168f, -0.371449f,
         0.513600f,  -0.532701f, -1.169917f, -2.030353f, -0.153132f, 1.040669f,  -0.652405f, -0.318728f,
         0.096893f,  0.433480f,  -0.778922f, -0.306615f, 0.513600f,  -0.532701f, -1.169917f, -1.055831f,
         -0.298535f, 0.193851f,  -0.273476f, -0.274162f, 0.408617f,  -0.612912f, -0.347982f, 0.594694f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset24_nonpad) {
    // Attention opset-24: nonpad_kv_seqlen (input[6]) without causal masking.
    // NP=[3] means key positions 0,1,2 are valid; position 3 is padding and gets -inf.
    auto model = convert_model("attention_opset24_nonpad_no_causal.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 2, 3)
    test_case.add_input<float>({0.496714f,
                                -0.138264f,
                                0.647689f,
                                1.523030f,
                                -0.234153f,
                                -0.234137f,
                                1.579213f,
                                0.767435f,
                                -0.469474f,
                                0.542560f,
                                -0.463418f,
                                -0.465730f});
    // K: (1, 2, 4, 3) — 4 key positions, only first 3 are valid
    test_case.add_input<float>({0.241962f,  -1.913280f, -1.724918f, -0.562288f, -1.012831f, 0.314247f,
                                -0.908024f, -1.412304f, 1.465649f,  -0.225776f, 0.067528f,  -1.424748f,
                                -0.544383f, 0.110923f,  -1.150994f, 0.375698f,  -0.600639f, -0.291694f,
                                -0.601707f, 1.852278f,  -0.013497f, -1.057711f, 0.822545f,  -1.220844f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({0.208864f,  -1.959670f, -1.328186f, 0.196861f,  0.738467f,  0.171368f,
                                -0.115648f, -0.301104f, -1.478522f, -0.719844f, -0.460639f, 1.057122f,
                                0.343618f,  -1.763040f, 0.324084f,  -0.385082f, -0.676922f, 0.611676f,
                                1.031000f,  0.931280f,  -0.839218f, -0.309212f, 0.331263f,  0.975545f});
    // NP: (1,) int64 — nonpad_kv_seqlen=3; key position 3 (0-indexed) is masked
    test_case.add_input<int64_t>({3});
    test_case.add_expected_output<float>(Shape{1, 2, 2, 3},
                                         {0.052911f,
                                          -0.303529f,
                                          -0.910063f,
                                          0.160128f,
                                          -1.147706f,
                                          -1.029466f,
                                          0.359800f,
                                          -0.328604f,
                                          -0.032156f,
                                          0.116432f,
                                          -0.807110f,
                                          0.265676f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset24_nonpad_causal) {
    // Attention opset-24: nonpad_kv_seqlen (input[6]) with is_causal=1.
    // Q=(1,2,3,4), K/V=(1,2,4,4), NP=[3].
    // Causal masking uses per-batch offset = NP[b] - seq_q = 3-3 = 0, so query i
    // can attend to key j only if j <= i (and j < NP[b]=3).
    auto model = convert_model("attention_opset24_nonpad.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 3, 4)
    test_case.add_input<float>({0.304717f, -1.039984f, 0.750451f,  0.940565f,  -1.951035f, -1.302179f,
                                0.127840f, -0.316243f, -0.016801f, -0.853044f, 0.879398f,  0.777792f,
                                0.066031f, 1.127241f,  0.467509f,  -0.859292f, 0.368751f,  -0.958883f,
                                0.878450f, -0.049926f, -0.184862f, -0.680930f, 1.222541f,  -0.154529f});
    // K: (1, 2, 4, 4) — 4 key positions, NP=3 so position 3 is padding
    test_case.add_input<float>({-0.428328f, -0.352134f, 0.532309f,  0.365444f, 0.412733f,  0.430821f,  2.141648f,
                                -0.406415f, -0.512243f, -0.813773f, 0.615979f, 1.128972f,  -0.113947f, -0.840156f,
                                -0.824481f, 0.650593f,  0.743254f,  0.543154f, -0.665510f, 0.232161f,  0.116686f,
                                0.218689f,  0.871429f,  0.223596f,  0.678914f, 0.067579f,  0.289119f,  0.631288f,
                                -1.457156f, -0.319671f, -0.470373f, -0.638878f});
    // V: (1, 2, 4, 4)
    test_case.add_input<float>({-0.275142f, 1.494941f,  -0.865831f, 0.968278f,  -1.682870f, -0.334885f, 0.162753f,
                                0.586222f,  0.711227f,  0.793347f,  -0.348725f, -0.462352f, 0.857976f,  -0.191304f,
                                -1.275686f, -1.133287f, -0.919452f, 0.497161f,  0.142426f,  0.690485f,  -0.427253f,
                                0.158540f,  0.625590f,  -0.309347f, 0.456775f,  -0.661926f, -0.363054f, -0.381738f,
                                -1.195840f, 0.486972f,  -0.469402f, 0.012494f});
    // NP: (1,) int64
    test_case.add_input<int64_t>({3});
    test_case.add_expected_output<float>(
        Shape{1, 2, 3, 4},
        {-0.275142f, 1.494941f, -0.865831f, 0.968278f, -0.625305f, 1.039784f,  -0.609978f, 0.873244f,
         -0.229102f, 0.659618f, -0.340898f, 0.214390f, -0.919452f, 0.497161f,  0.142426f,  0.690485f,
         -0.588904f, 0.269752f, 0.466907f,  0.019024f, -0.209522f, -0.062957f, 0.212245f,  -0.169502f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset24_nonpad_batch2) {
    // Attention opset-24: nonpad_kv_seqlen with batch=2 and different NP per batch.
    // Q=(2,2,3,4), K/V=(2,2,5,4), NP=[4,3].
    // batch0 attends to first 4 of 5 keys; batch1 attends to first 3 of 5 keys.
    auto model = convert_model("attention_opset24_nonpad_batch2.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (2, 2, 3, 4)
    test_case.add_input<float>({0.304717f,  -1.039984f, 0.750451f,  0.940565f,  -1.951035f, -1.302179f, 0.127840f,
                                -0.316243f, -0.016801f, -0.853044f, 0.879398f,  0.777792f,  0.066031f,  1.127241f,
                                0.467509f,  -0.859292f, 0.368751f,  -0.958883f, 0.878450f,  -0.049926f, -0.184862f,
                                -0.680930f, 1.222541f,  -0.154529f, -0.428328f, -0.352134f, 0.532309f,  0.365444f,
                                0.412733f,  0.430821f,  2.141648f,  -0.406415f, -0.512243f, -0.813773f, 0.615979f,
                                1.128972f,  -0.113947f, -0.840156f, -0.824481f, 0.650593f,  0.743254f,  0.543154f,
                                -0.665510f, 0.232161f,  0.116686f,  0.218689f,  0.871429f,  0.223596f});
    // K: (2, 2, 5, 4)
    test_case.add_input<float>(
        {0.678914f,  0.067579f,  0.289119f,  0.631288f,  -1.457156f, -0.319671f, -0.470373f, -0.638878f, -0.275142f,
         1.494941f,  -0.865831f, 0.968278f,  -1.682870f, -0.334885f, 0.162753f,  0.586222f,  0.711227f,  0.793347f,
         -0.348725f, -0.462352f, 0.857976f,  -0.191304f, -1.275686f, -1.133287f, -0.919452f, 0.497161f,  0.142426f,
         0.690485f,  -0.427253f, 0.158540f,  0.625590f,  -0.309347f, 0.456775f,  -0.661926f, -0.363054f, -0.381738f,
         -1.195840f, 0.486972f,  -0.469402f, 0.012494f,  0.480747f,  0.446531f,  0.665385f,  -0.098485f, -0.423298f,
         -0.079718f, -1.687334f, -1.447112f, -1.322700f, -0.997247f, 0.399774f,  -0.905479f, -0.378163f, 1.299228f,
         -0.356264f, 0.737516f,  -0.933618f, -0.205438f, -0.950022f, -0.339033f, 0.840308f,  -1.727320f, 0.434424f,
         0.237736f,  -0.594150f, -1.446058f, 0.072130f,  -0.529493f, 0.232676f,  0.021852f,  1.601779f,  -0.239356f,
         -1.023497f, 0.179276f,  0.219997f,  1.359188f,  0.835111f,  0.356871f,  1.463303f,  -1.188763f});
    // V: (2, 2, 5, 4)
    test_case.add_input<float>(
        {-0.639752f, -0.926576f, -0.389810f, -1.376686f, 0.635151f,  -0.222223f, -1.470806f, -1.015579f, 0.313514f,
         0.838127f,  1.996731f,  2.913862f,  0.414409f,  -0.989538f, -2.132046f, 0.267711f,  -0.812941f, -0.415357f,
         -0.612097f, -0.140791f, 1.065980f,  0.157049f,  -0.158635f, -1.035654f, -1.674683f, -0.486308f, -0.053783f,
         1.767930f,  0.130275f,  0.982740f,  -0.499296f, -1.184944f, -0.965117f, -0.725226f, 2.128470f,  -0.821387f,
         0.838489f,  -0.902927f, 0.931573f,  0.384951f,  -0.156638f, -0.040763f, -0.654788f, 0.446072f,  -0.454983f,
         -1.225606f, -1.277938f, 0.172588f,  1.579091f,  0.159992f,  -0.118638f, 0.285826f,  1.306002f,  0.219382f,
         -0.410927f, 1.106289f,  0.428756f,  1.535756f,  0.183234f,  -1.224469f, -1.368159f, 1.650928f,  1.723666f,
         -0.179519f, -0.383187f, 1.461444f,  -1.107046f, -0.894727f, 0.643327f,  -0.394605f, -0.005122f, -0.163443f,
         0.337575f,  1.407482f,  0.090585f,  0.643939f,  -2.050172f, -0.048718f, -0.843230f, -1.218813f});
    // NP: (2,) int64 — batch0: 4 valid keys, batch1: 3 valid keys
    test_case.add_input<int64_t>({4, 3});
    test_case.add_expected_output<float>(
        Shape{2, 2, 3, 4},
        {0.009392f,  -0.620808f, -0.812215f, -0.250534f, 0.470663f,  -0.584199f, -1.636398f, -0.280570f,
         0.091853f,  -0.608515f, -0.928561f, -0.169159f, -0.235244f, 0.127771f,  0.156132f,  -0.401827f,
         -0.375653f, -0.009321f, 0.519857f,  -0.504480f, -0.467376f, 0.089608f,  0.316920f,  -0.356973f,
         0.648660f,  -0.155292f, -0.501900f, 0.317381f,  0.337211f,  -0.042779f, -0.529540f, 0.385004f,
         0.766880f,  -0.068461f, -0.431613f, 0.325611f,  -0.718205f, 1.321787f,  0.354411f,  -0.469744f,
         -0.439705f, 0.921091f,  0.402069f,  -0.362922f, -0.130429f, 0.560614f,  0.248558f,  -0.319526f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset24_short_mask) {
    // Attention opset-24: pad_attn_mask_last_dim feature.
    // The attention mask last dim (2) is shorter than seq_kv (5); it is padded
    // with -inf on the right so queries can only attend to the first 2 key positions.
    // Q=(1,2,3,4), K/V=(1,2,5,4), M=(1,2,3,2).
    auto model = convert_model("attention_opset24_short_mask.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 3, 4)
    test_case.add_input<float>({0.304717f, -1.039984f, 0.750451f,  0.940565f,  -1.951035f, -1.302179f,
                                0.127840f, -0.316243f, -0.016801f, -0.853044f, 0.879398f,  0.777792f,
                                0.066031f, 1.127241f,  0.467509f,  -0.859292f, 0.368751f,  -0.958883f,
                                0.878450f, -0.049926f, -0.184862f, -0.680930f, 1.222541f,  -0.154529f});
    // K: (1, 2, 5, 4)
    test_case.add_input<float>({-0.428328f, -0.352134f, 0.532309f,  0.365444f,  0.412733f,  0.430821f,  2.141648f,
                                -0.406415f, -0.512243f, -0.813773f, 0.615979f,  1.128972f,  -0.113947f, -0.840156f,
                                -0.824481f, 0.650593f,  0.743254f,  0.543154f,  -0.665510f, 0.232161f,  0.116686f,
                                0.218689f,  0.871429f,  0.223596f,  0.678914f,  0.067579f,  0.289119f,  0.631288f,
                                -1.457156f, -0.319671f, -0.470373f, -0.638878f, -0.275142f, 1.494941f,  -0.865831f,
                                0.968278f,  -1.682870f, -0.334885f, 0.162753f,  0.586222f});
    // V: (1, 2, 5, 4)
    test_case.add_input<float>({0.711227f,  0.793347f,  -0.348725f, -0.462352f, 0.857976f,  -0.191304f, -1.275686f,
                                -1.133287f, -0.919452f, 0.497161f,  0.142426f,  0.690485f,  -0.427253f, 0.158540f,
                                0.625590f,  -0.309347f, 0.456775f,  -0.661926f, -0.363054f, -0.381738f, -1.195840f,
                                0.486972f,  -0.469402f, 0.012494f,  0.480747f,  0.446531f,  0.665385f,  -0.098485f,
                                -0.423298f, -0.079718f, -1.687334f, -1.447112f, -1.322700f, -0.997247f, 0.399774f,
                                -0.905479f, -0.378163f, 1.299228f,  -0.356264f, 0.737516f});
    // M: (1, 2, 3, 2) — last dim=2 < seq_kv=5; padded to (1,2,3,5) with -inf
    test_case.add_input<float>({-0.933618f,
                                -0.205438f,
                                -0.950022f,
                                -0.339033f,
                                0.840308f,
                                -1.727320f,
                                0.434424f,
                                0.237736f,
                                -0.594150f,
                                -1.446058f,
                                0.072130f,
                                -0.529493f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 3, 4},
        {0.808959f,  0.137587f, -0.966064f, -0.909182f, 0.766826f,  0.420290f, -0.699925f, -0.716551f,
         0.722346f,  0.718735f, -0.418965f, -0.513192f, -0.591964f, 0.472406f, -0.060673f, -0.027479f,
         -0.725475f, 0.475627f, -0.151039f, -0.018641f, -0.741497f, 0.476013f, -0.161883f, -0.017581f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset24_qk_output_mode2) {
    // Attention opset-24: qk_matmul_output_mode=2 (capture QK after mask is applied).
    // Also uses softcap=3.0 and a float attention mask.
    // Q/K/V=(1,2,3,4), M=(1,2,3,3). Outputs: Y=(1,2,3,4), QK=(1,2,3,3).
    auto model = convert_model("attention_opset24_qk_mode2.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 3, 4)
    test_case.add_input<float>({0.304717f, -1.039984f, 0.750451f,  0.940565f,  -1.951035f, -1.302179f,
                                0.127840f, -0.316243f, -0.016801f, -0.853044f, 0.879398f,  0.777792f,
                                0.066031f, 1.127241f,  0.467509f,  -0.859292f, 0.368751f,  -0.958883f,
                                0.878450f, -0.049926f, -0.184862f, -0.680930f, 1.222541f,  -0.154529f});
    // K: (1, 2, 3, 4)
    test_case.add_input<float>({-0.428328f, -0.352134f, 0.532309f,  0.365444f,  0.412733f, 0.430821f,
                                2.141648f,  -0.406415f, -0.512243f, -0.813773f, 0.615979f, 1.128972f,
                                -0.113947f, -0.840156f, -0.824481f, 0.650593f,  0.743254f, 0.543154f,
                                -0.665510f, 0.232161f,  0.116686f,  0.218689f,  0.871429f, 0.223596f});
    // V: (1, 2, 3, 4)
    test_case.add_input<float>({0.678914f,  0.067579f,  0.289119f,  0.631288f,  -1.457156f, -0.319671f,
                                -0.470373f, -0.638878f, -0.275142f, 1.494941f,  -0.865831f, 0.968278f,
                                -1.682870f, -0.334885f, 0.162753f,  0.586222f,  0.711227f,  0.793347f,
                                -0.348725f, -0.462352f, 0.857976f,  -0.191304f, -1.275686f, -1.133287f});
    // M: (1, 2, 3, 3) — float attention mask
    test_case.add_input<float>({-0.919452f,
                                0.497161f,
                                0.142426f,
                                0.690485f,
                                -0.427253f,
                                0.158540f,
                                0.625590f,
                                -0.309347f,
                                0.456775f,
                                -0.661926f,
                                -0.363054f,
                                -0.381738f,
                                -1.195840f,
                                0.486972f,
                                -0.469402f,
                                0.012494f,
                                0.480747f,
                                0.446531f});
    // Expected Y: (1, 2, 3, 4)
    test_case.add_expected_output<float>(
        Shape{1, 2, 3, 4},
        {-0.645291f, 0.640593f, -0.596159f, 0.303328f,  0.167027f, 0.622625f,  -0.223111f, 0.692986f,
         -0.111348f, 0.714915f, -0.394855f, 0.608125f,  0.509970f, 0.198505f,  -0.730667f, -0.662047f,
         0.438403f,  0.265512f, -0.629766f, -0.572710f, 0.331303f, -0.015486f, -0.802805f, -0.658513f});
    // Expected QK: (1, 2, 3, 3) — after softcap and mask (mode=2 in opset-24 ordering)
    test_case.add_expected_output<float>(Shape{1, 2, 3, 3},
                                         {-0.434304f,
                                          0.945117f,
                                          1.201931f,
                                          1.305019f,
                                          -0.905122f,
                                          1.023684f,
                                          1.150112f,
                                          0.279324f,
                                          1.475905f,
                                          -1.580981f,
                                          -0.287711f,
                                          -0.147472f,
                                          -1.192417f,
                                          0.068247f,
                                          -0.176501f,
                                          -0.244547f,
                                          -0.186292f,
                                          0.873769f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_bidirectional) {
    // Attention-25 asymmetric bidirectional window (left=1, right=2), no causal masking:
    // query i attends keys i-1..i+2.
    auto model = convert_model("attention_opset25_window_bidirectional.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 5, 3)
    test_case.add_input<float>({-0.092390f, 0.734286f,  -1.438882f, -0.663422f, -0.100728f, 2.146987f,
                                1.393708f,  -0.207371f, 0.763587f,  0.205054f,  -1.041496f, -0.828076f,
                                -1.053796f, -0.088759f, 0.158193f,  -1.789323f, 1.063482f,  0.037120f,
                                -0.163758f, -0.328208f, 1.588977f,  -0.188783f, -0.181723f, 0.717900f,
                                -0.000707f, 0.782167f,  0.086991f,  0.066256f,  1.200565f,  -0.061665f});
    // K: (1, 2, 5, 3)
    test_case.add_input<float>({-0.900906f, -1.259248f, 0.056633f,  -0.966219f, 0.748556f,  0.278186f,
                                -0.310756f, -0.653905f, -0.072948f, 0.591938f,  0.857604f,  -1.194178f,
                                1.901541f,  -0.645184f, -1.182197f, 1.552205f,  1.216322f,  0.936337f,
                                -0.675551f, 1.069320f,  -0.109742f, -1.393236f, -0.671500f, -1.262075f,
                                0.902139f,  1.173614f,  -1.039291f, -0.156428f, 0.394596f,  -1.166274f});
    // V: (1, 2, 5, 3)
    test_case.add_input<float>({0.937063f,  -1.004616f, -1.390769f, -0.846270f, -0.372083f, -0.859508f,
                                1.205999f,  0.001889f,  -1.427728f, 0.343290f,  -1.434270f, 1.530772f,
                                -1.202051f, -0.445511f, 0.191527f,  -0.778383f, -0.985337f, 0.252750f,
                                -1.561119f, 1.040254f,  -1.292582f, -1.255383f, -0.144812f, -2.211669f,
                                -0.017889f, -0.729634f, 0.333205f,  -0.108462f, 0.899155f,  -0.899989f});
    // Y: (1, 2, 5, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 5, 3},
        {0.221692f,  -0.397574f, -1.163820f, 0.252580f,  -0.540782f, -1.079198f, -0.525333f, -0.533327f,
         0.060388f,  -0.295593f, -0.523843f, 0.041960f,  -0.163096f, -1.110268f, 1.091920f,  -1.394365f,
         0.456145f,  -1.553218f, -0.970464f, -0.336555f, -0.456664f, -0.876647f, 0.363112f,  -1.147814f,
         -0.297639f, -0.076636f, -0.585876f, -0.050483f, -0.143488f, -0.110580f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_causal) {
    // Attention-25 asymmetric window (left=2, right=1) composed with is_causal=1: the causal frontier
    // caps the right bound, so query i attends keys i-2..i (seq_q=4 < seq_kv=6, offset 0).
    auto model = convert_model("attention_opset25_window_causal.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({0.795923f,  -0.002340f, -0.518175f, 0.213852f,  -0.776226f, -0.592254f,
                                -0.539468f, 0.177798f,  -0.117279f, -2.131930f, 1.435437f,  1.726910f,
                                -0.641061f, 0.834131f,  0.555849f,  -0.427798f, -0.205939f, 1.069124f,
                                -1.609005f, 0.816048f,  1.246827f,  -0.640058f, 1.471643f,  0.793353f});
    // K: (1, 2, 6, 3)
    test_case.add_input<float>(
        {1.095872f,  -0.094325f, -1.035295f, -0.376444f, -2.260340f, -0.830427f, 0.663789f,  -0.852926f, 0.379389f,
         2.025337f,  -0.538444f, 0.331166f,  -1.543846f, 0.938539f,  0.934116f,  -0.655474f, -0.964740f, -0.440213f,
         -1.250903f, 0.543782f,  1.050946f,  0.117965f,  -1.808849f, 1.594066f,  0.479259f,  0.231449f,  -1.611635f,
         -0.113272f, 0.043416f,  0.104601f,  0.577569f,  -0.843591f, -0.485385f, -0.759943f, -0.229918f, -1.825233f});
    // V: (1, 2, 6, 3)
    test_case.add_input<float>(
        {0.956456f,  0.470442f, 0.755409f,  -0.162371f, 0.283397f,  -0.499728f, 1.570850f,  -1.254030f, -1.369309f,
         -0.135164f, 0.164438f, 2.346303f,  1.046808f,  0.538474f,  -0.881844f, -0.979736f, -0.989456f, 0.774335f,
         0.930337f,  0.876668f, -0.950162f, -1.437163f, 0.077645f,  0.464619f,  0.202936f,  0.769786f,  0.819541f,
         1.250837f,  0.781537f, -1.620449f, -0.685149f, -0.228229f, 1.839184f,  -0.699944f, -0.315660f, -0.228788f});
    // Y: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {0.956456f,  0.470442f,  0.755409f,  0.204203f,  0.344681f,  -0.088494f, 0.705237f,  -0.118839f,
         -0.369261f, 0.947773f,  -0.715347f, -0.634281f, 0.930337f,  0.876668f,  -0.950162f, -0.416250f,
         0.422200f,  -0.145463f, 0.635712f,  0.780268f,  -0.744867f, 0.441327f,  0.632013f,  -0.605591f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_past) {
    // Attention-25 causal sliding window (left=2) with an internal KV cache. The query block (3 tokens) is
    // longer than the new K/V block (2 tokens), so offset = past_sequence_length = 4 (not seq_kv - seq_q):
    // query i attends keys 4+i-2..4+i.
    auto model = convert_model("attention_opset25_window_past.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 3, 3)
    test_case.add_input<float>({0.702155f,
                                -0.321597f,
                                0.277102f,
                                -1.390494f,
                                0.090803f,
                                1.171028f,
                                0.566894f,
                                -0.231632f,
                                0.858750f,
                                0.842386f,
                                0.405598f,
                                0.685620f,
                                1.049533f,
                                -0.729952f,
                                -0.609996f,
                                0.648784f,
                                1.709717f,
                                -0.112242f});
    // K: (1, 2, 2, 3)
    test_case.add_input<float>({-1.035759f,
                                1.223356f,
                                -0.321697f,
                                -0.406236f,
                                -2.380789f,
                                -0.136414f,
                                0.595801f,
                                -1.012689f,
                                0.879869f,
                                -1.051155f,
                                -0.640620f,
                                -0.993737f});
    // V: (1, 2, 2, 3)
    test_case.add_input<float>({-0.937491f,
                                -1.533977f,
                                -0.393356f,
                                -0.464522f,
                                -0.359620f,
                                0.135095f,
                                -1.737823f,
                                0.420752f,
                                0.517663f,
                                -0.224376f,
                                0.512289f,
                                -0.136773f});
    // past_key: (1, 2, 4, 3)
    test_case.add_input<float>({1.750452f,  1.016176f,  0.759327f, -1.414655f, -0.040935f, 0.654034f,
                                0.908215f,  -0.094141f, 1.970469f, 0.433767f,  -0.636088f, -0.671828f,
                                0.520151f,  0.805471f,  0.564067f, -0.172944f, 1.097328f,  -1.463459f,
                                -0.590681f, 0.162655f,  0.854723f, 0.467840f,  -1.049141f, 1.111025f});
    // past_value: (1, 2, 4, 3)
    test_case.add_input<float>({1.527186f,  1.785774f,  0.348086f,  2.156447f, 0.652590f,  0.374633f,
                                0.075314f,  -0.702424f, -0.280586f, 0.079843f, -0.369485f, 0.020339f,
                                -2.188918f, 1.008538f,  -1.716233f, 0.195036f, 0.121106f,  -0.107901f,
                                -0.614513f, 0.862481f,  0.560043f,  0.791840f, -0.663573f, 1.077241f});
    // Y: (1, 2, 3, 3)
    test_case.add_expected_output<float>(Shape{1, 2, 3, 3},
                                         {-0.058698f,
                                          -0.705751f,
                                          -0.198140f,
                                          -0.662264f,
                                          -1.018334f,
                                          -0.174912f,
                                          -0.613196f,
                                          -0.728770f,
                                          -0.031019f,
                                          -0.501004f,
                                          0.136117f,
                                          0.736445f,
                                          -0.480106f,
                                          0.063910f,
                                          0.552309f,
                                          -1.029548f,
                                          0.463590f,
                                          0.211395f});
    // present_key: (1, 2, 6, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 6, 3},
        {1.750452f, 1.016176f,  0.759327f,  -1.414655f, -0.040935f, 0.654034f,  0.908215f,  -0.094141f, 1.970469f,
         0.433767f, -0.636088f, -0.671828f, -1.035759f, 1.223356f,  -0.321697f, -0.406236f, -2.380789f, -0.136414f,
         0.520151f, 0.805471f,  0.564067f,  -0.172944f, 1.097328f,  -1.463459f, -0.590681f, 0.162655f,  0.854723f,
         0.467840f, -1.049141f, 1.111025f,  0.595801f,  -1.012689f, 0.879869f,  -1.051155f, -0.640620f, -0.993737f});
    // present_value: (1, 2, 6, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 6, 3},
        {1.527186f,  1.785774f,  0.348086f,  2.156447f,  0.652590f,  0.374633f,  0.075314f,  -0.702424f, -0.280586f,
         0.079843f,  -0.369485f, 0.020339f,  -0.937491f, -1.533977f, -0.393356f, -0.464522f, -0.359620f, 0.135095f,
         -2.188918f, 1.008538f,  -1.716233f, 0.195036f,  0.121106f,  -0.107901f, -0.614513f, 0.862481f,  0.560043f,
         0.791840f,  -0.663573f, 1.077241f,  -1.737823f, 0.420752f,  0.517663f,  -0.224376f, 0.512289f,  -0.136773f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_gqa_3d) {
    // Attention-25 GQA (q_num_heads=4, kv_num_heads=2, 3D inputs) with a bidirectional window
    // (left=1, right=1) and seq_q=4 < seq_kv=5.
    auto model = convert_model("attention_opset25_window_gqa_3d.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 4, 8)
    test_case.add_input<float>({-1.049902f, 0.269115f,  -1.148210f, 0.741525f,  -0.945530f, 1.069853f, -1.758285f,
                                -1.312741f, -0.242178f, 0.102257f,  1.356324f,  0.132035f,  0.615465f, -1.047946f,
                                -0.364231f, -0.906817f, -0.224780f, 0.062967f,  -0.725701f, 0.442777f, 0.645554f,
                                -1.985089f, -1.322777f, -0.858942f, -0.625822f, -0.057593f, 0.074977f, -1.160534f,
                                -0.368940f, -0.756495f, 1.051712f,  -0.289895f});
    // K: (1, 5, 4)
    test_case.add_input<float>({-0.756059f, 0.629975f, -0.660338f, -1.784704f, -0.437776f, -0.764556f, -1.276330f,
                                0.199466f,  0.114835f, 0.138231f,  2.239064f,  -0.521533f, -2.437095f, -0.637410f,
                                -0.569924f, 0.358291f, 0.881169f,  0.153132f,  -2.082512f, -0.458716f});
    // V: (1, 5, 4)
    test_case.add_input<float>({-0.311833f, -1.416389f, 0.709592f,  -0.471866f, -0.971893f, -0.170856f, -1.035810f,
                                0.012013f,  0.711570f,  -0.269520f, -1.124524f, -1.389631f, 0.173706f,  -0.861330f,
                                -0.347850f, -0.817206f, -0.482564f, 1.021261f,  -0.758603f, -0.070121f});
    // Y: (1, 4, 8)
    test_case.add_expected_output<float>(
        Shape{1, 4, 8},
        {-0.560775f, -0.946636f, -0.490701f, -1.078866f, -0.811249f, -0.050242f, 0.265780f,  -0.348828f,
         -0.205517f, -0.664834f, 0.022117f,  -0.503818f, -0.402245f, -0.935039f, 0.086011f,  -0.494347f,
         -0.016006f, -0.485132f, 0.049631f,  -0.599863f, -1.064592f, -1.260863f, -0.827855f, -0.295784f,
         0.188105f,  -0.467391f, 0.136388f,  -0.174113f, -0.726826f, -0.503493f, -1.041575f, -1.292046f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_nonpad) {
    // Attention-25 causal window (left=1) with an external cache: per-batch offset = nonpad - seq_q =
    // [-1, 1]. Batch 0 query 0 has no visible key (negative offset) and yields a zero row.
    auto model = convert_model("attention_opset25_window_nonpad.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (2, 1, 3, 2)
    test_case.add_input<float>({-1.083667f,
                                -0.533835f,
                                -0.417215f,
                                -0.433583f,
                                -0.198168f,
                                -1.106551f,
                                -0.329453f,
                                1.411705f,
                                -0.894532f,
                                0.765454f,
                                2.110943f,
                                -0.239730f});
    // K: (2, 1, 4, 2)
    test_case.add_input<float>({1.355777f,
                                -1.299060f,
                                1.239770f,
                                0.203042f,
                                1.224567f,
                                -0.896087f,
                                0.158554f,
                                -1.147287f,
                                -0.331721f,
                                -1.727821f,
                                -0.082908f,
                                -0.859347f,
                                -0.703070f,
                                0.826735f,
                                -2.376234f,
                                -0.948081f});
    // V: (2, 1, 4, 2)
    test_case.add_input<float>({-0.941032f,
                                0.371454f,
                                1.137614f,
                                -0.253008f,
                                -0.503834f,
                                1.124188f,
                                0.424650f,
                                -0.016465f,
                                1.123041f,
                                0.094407f,
                                -0.613516f,
                                1.253437f,
                                0.336255f,
                                -0.665631f,
                                -1.060442f,
                                -0.116562f});
    // nonpad_kv_seqlen: (2,)
    test_case.add_input<int64_t>({2, 4});
    // Y: (2, 1, 3, 2)
    test_case.add_expected_output<float>(Shape{2, 1, 3, 2},
                                         {0.000000f,
                                          0.000000f,
                                          -0.941032f,
                                          0.371454f,
                                          -0.444573f,
                                          0.222309f,
                                          -0.078465f,
                                          0.896328f,
                                          0.133626f,
                                          -0.256206f,
                                          0.196508f,
                                          -0.610694f});
    // The absolute-tolerance comparison accepts NaN, which would hide a NaN zero row.
    test_case.run(10);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset24_qk_mode3_softmax_precision_float16) {
    // Logits [2048, 2049] collapse to 2048 in FLOAT16, so the ONNX reference gives equal probabilities and Y = 0.5,
    // while a FLOAT32 softmax would give ~0.731. Mode 3 returns the probabilities used for Y.
    auto model = convert_model("attention_opset24_qk_mode3_softmax_precision_float16.onnx");
    ASSERT_EQ(model->get_output_size(), 2);
    EXPECT_EQ(model->output(0).get_element_type(), element::f32);
    EXPECT_EQ(model->output(1).get_element_type(), element::f32);

    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f});              // Q: (1, 1, 1, 1)
    test_case.add_input<float>({2048.0f, 2049.0f});  // K: (1, 1, 2, 1)
    test_case.add_input<float>({0.0f, 1.0f});        // V: (1, 1, 2, 1)
    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {0.5f});
    test_case.add_expected_output<float>(Shape{1, 1, 1, 2}, {0.5f, 0.5f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_softmax_precision_bfloat16_bool_mask) {
    // Y-only model: logits [256, 257] are equal in BFLOAT16, so Y must be 0.5 rather than ~0.731 from f32.
    auto model = convert_model("attention_opset23_softmax_precision_bfloat16_bool_mask.onnx");
    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f});            // Q: (1, 1, 1, 1)
    test_case.add_input<float>({256.0f, 257.0f});  // K: (1, 1, 2, 1)
    test_case.add_input<float>({0.0f, 1.0f});      // V: (1, 1, 2, 1)
    test_case.add_input<bool>({true, true});       // M: (1, 1, 1, 2)
    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {0.5f});
    test_case.run_with_tolerance_as_fp(1e-6f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_softmax_precision_double) {
    // Y-only f32 model with softmax_precision=DOUBLE must not take the SDPA path, which ignores the precision.
    auto model = convert_model("attention_opset23_softmax_precision_double.onnx");
    EXPECT_EQ(count_ops_of_type<op::v13::ScaledDotProductAttention>(model), 0);
    ASSERT_EQ(count_ops_of_type<op::v8::Softmax>(model), 1);
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<op::v8::Softmax>(op)) {
            EXPECT_EQ(op->get_input_element_type(0), element::f64);
        }
    }
    EXPECT_EQ(model->output(0).get_element_type(), element::f32);

    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f});        // Q: (1, 1, 1, 1)
    test_case.add_input<float>({0.0f, 1.0f});  // K: (1, 1, 2, 1)
    test_case.add_input<float>({0.0f, 1.0f});  // V: (1, 1, 2, 1)
    test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {0.7310586f});
    test_case.run_with_tolerance_as_fp(1e-6f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_softmax_precision_float_f16_dynamic_head) {
    // f16 model on the manual path (mode-3 output): the unscaled Q.K (64 * 32 * 32 = 65536) overflows f16, while
    // the scaled score (8192) does not, so the scale must be applied before the MatMul.
    auto model = convert_model("attention_opset23_softmax_precision_float_f16_dynamic_head.onnx");
    auto test_case = test::TestCase(model, s_device);
    const Shape shape{1, 1, 1, 64};
    test_case.add_input<ov::float16>(shape, std::vector<ov::float16>(64, ov::float16(32.f)));  // Q
    test_case.add_input<ov::float16>(shape, std::vector<ov::float16>(64, ov::float16(32.f)));  // K
    test_case.add_input<ov::float16>(shape, std::vector<ov::float16>(64, ov::float16(1.f)));   // V
    test_case.add_expected_output<ov::float16>(shape, std::vector<ov::float16>(64, ov::float16(1.f)));
    test_case.add_expected_output<ov::float16>(Shape{1, 1, 1, 1}, {ov::float16(1.f)});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_softmax_precision_float_f16_sdpa) {
    // Y-only f16 inputs with softmax_precision=FLOAT keep the fusable SDPA: its kernels run the softmax in f32.
    auto model = convert_model("attention_opset23_softmax_precision_float_f16_sdpa.onnx");
    EXPECT_EQ(count_ops_of_type<op::v13::ScaledDotProductAttention>(model), 1);
    EXPECT_EQ(count_ops_of_type<op::v8::Softmax>(model), 0);

    auto test_case = test::TestCase(model, s_device);
    const Shape shape{1, 1, 1, 4};
    test_case.add_input<ov::float16>(shape, std::vector<ov::float16>(4, ov::float16(1.f)));  // Q
    test_case.add_input<ov::float16>(shape, std::vector<ov::float16>(4, ov::float16(1.f)));  // K
    test_case.add_input<ov::float16>(shape, {ov::float16(1.f), ov::float16(2.f), ov::float16(3.f), ov::float16(4.f)});
    // A single key gets probability 1, so Y equals V.
    test_case.add_expected_output<ov::float16>(
        shape,
        {ov::float16(1.f), ov::float16(2.f), ov::float16(3.f), ov::float16(4.f)});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_softmax_precision_float16_fully_masked_row) {
    // Row 0 attends both keys; row 1 has every key masked out and must yield a zero row instead of NaN.
    auto model = convert_model("attention_opset23_softmax_precision_float16_masked_rows.onnx");
    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 1.0f});               // Q: (1, 1, 2, 1)
    test_case.add_input<float>({1.0f, 0.0f});               // K: (1, 1, 2, 1)
    test_case.add_input<float>({1.0f, 2.0f});               // V: (1, 1, 2, 1)
    test_case.add_input<bool>({true, true, false, false});  // M: (1, 1, 2, 2)
    test_case.add_expected_output<float>(Shape{1, 1, 2, 1}, {1.268941f, 0.0f});
    // 13 bits cover the FLOAT16 softmax rounding; unlike run_with_tolerance_as_fp, NaN is rejected.
    test_case.run(13);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_softmax_precision_float16_overflow) {
    // The f32 score 70000 overflows FLOAT16 to inf, so row 0 is NaN like in the ONNX reference even though both
    // keys are visible; only the fully masked row 1 is zeroed.
    auto model = convert_model("attention_opset23_softmax_precision_float16_masked_rows.onnx");
    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 1.0f});               // Q: (1, 1, 2, 1)
    test_case.add_input<float>({70000.0f, 0.0f});           // K: (1, 1, 2, 1)
    test_case.add_input<float>({1.0f, 2.0f});               // V: (1, 1, 2, 1)
    test_case.add_input<bool>({true, true, false, false});  // M: (1, 1, 2, 2)
    test_case.add_expected_output<float>(Shape{1, 1, 2, 1}, {std::numeric_limits<float>::quiet_NaN(), 0.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_scalar_mask_fully_masked) {
    // The score 2^127 * 4 overflows to inf; a scalar false mask still masks the row, so Y and the mode-3
    // probabilities are zero, while a scalar true mask keeps the overflow NaN as in the ONNX reference.
    const auto model = convert_model("attention_opset23_scalar_mask_fully_masked.onnx");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const bool mask : {false, true}) {
        auto test_case = test::TestCase(model, s_device);
        test_case.add_input<float>({std::ldexp(1.0f, 127)});  // Q: (1, 1, 1, 1)
        test_case.add_input<float>({4.0f});                   // K: (1, 1, 1, 1)
        test_case.add_input<float>({1.0f});                   // V: (1, 1, 1, 1)
        test_case.add_input<bool>({mask});                    // M: scalar
        test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {mask ? nan : 0.0f});
        test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {mask ? nan : 0.0f});
        test_case.run();
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_dynamic_rank_mask) {
    // A rank-dynamic mask may later be reshaped to a scalar or a full-rank mask; the fully-masked-row guard must
    // handle both: the overflowing score (2^127 * 4) of a masked row yields zeros, of a visible row NaN.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const auto& mask_shape : {Shape{}, Shape{1, 1, 1, 1}}) {
        auto model = convert_model("attention_opset23_dynamic_rank_mask.onnx");
        ASSERT_TRUE(model->input(3).get_partial_shape().rank().is_dynamic());
        model->reshape({{"M", PartialShape(mask_shape)}});
        for (const bool mask : {false, true}) {
            auto test_case = test::TestCase(model, s_device);
            test_case.add_input<float>({std::ldexp(1.0f, 127)});  // Q: (1, 1, 1, 1)
            test_case.add_input<float>({4.0f});                   // K: (1, 1, 1, 1)
            test_case.add_input<float>({1.0f});                   // V: (1, 1, 1, 1)
            test_case.add_input<bool>(mask_shape, {mask});        // M
            test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {mask ? nan : 0.0f});
            test_case.add_expected_output<float>(Shape{1, 1, 1, 1}, {mask ? nan : 0.0f});
            test_case.run();
        }
    }
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_mask_nonpad) {
    // Attention-25 non-causal window (left=1, right=1) with an external cache and a rank-3 (heads, q, kv)
    // float mask: per-batch offset = nonpad - seq_q = [0, 2] and the (B, 1, q, kv) window mask broadcasts
    // against the head mask.
    auto model = convert_model("attention_opset25_window_mask_nonpad.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (2, 2, 3, 2)
    test_case.add_input<float>({-0.431719f, -1.392874f, 0.311571f, -0.013235f, 1.449708f,  0.298153f,
                                -0.829896f, -1.596159f, 0.613438f, -0.317597f, -0.073997f, -0.608631f,
                                -1.999873f, 0.908241f,  0.482980f, 0.221878f,  0.664029f,  -1.245807f,
                                1.968879f,  -0.318649f, 0.359768f, 0.746171f,  -2.724859f, 1.675379f});
    // K: (2, 2, 5, 2)
    test_case.add_input<float>({0.056233f,  -1.699245f, -0.361357f, 2.729750f, -0.238849f, -1.423958f, -0.164901f,
                                0.385372f,  -0.620366f, -0.602932f, 1.181076f, 0.833703f,  -0.005874f, -0.069044f,
                                0.146354f,  -0.433386f, -0.010127f, 0.136516f, 1.476761f,  -1.166480f, 0.940036f,
                                1.672792f,  -0.856898f, 0.185986f,  0.251807f, -0.162204f, -0.478272f, -0.999731f,
                                -2.212051f, 0.574151f,  -3.272524f, 0.509714f, 0.914891f,  -1.032935f, 0.562836f,
                                0.715068f,  0.716203f,  -0.444513f, 0.350313f, 0.202487f});
    // V: (2, 2, 5, 2)
    test_case.add_input<float>({-0.807595f, -0.526557f, 0.649292f,  -0.540208f, 0.450641f, 0.094713f,  -0.234247f,
                                0.114594f,  0.341170f,  0.072357f,  0.183245f,  0.692184f, -0.163906f, 0.215269f,
                                -0.188799f, 0.415668f,  -0.111798f, 0.722783f,  1.117622f, -1.386274f, 1.406525f,
                                1.192743f,  -0.771200f, 2.403416f,  0.240951f,  0.531411f, 1.710177f,  -0.622358f,
                                -1.102328f, -0.322182f, 0.179700f,  0.398526f,  0.709614f, 1.704269f,  -0.771785f,
                                -1.208938f, 0.320137f,  -0.022156f, -0.069172f, -1.362387f});
    // attn_mask: (2, 3, 5)
    test_case.add_input<float>({0.675049f,  0.657406f,  -0.282822f, 2.719757f,  -1.184054f, 1.023757f,
                                -0.576065f, -0.854379f, -1.169278f, 1.033599f,  -0.605936f, -0.482487f,
                                -0.402067f, 0.430660f,  1.180388f,  0.359208f,  1.289235f,  1.390918f,
                                -0.385057f, 0.374298f,  0.944249f,  0.803606f,  0.181938f,  1.640372f,
                                -0.158450f, -0.135480f, 0.444681f,  -0.078230f, -0.911525f, 1.182092f});
    // nonpad_kv_seqlen: (2,)
    test_case.add_input<int64_t>({3, 5});
    // Y: (2, 2, 3, 2)
    test_case.add_expected_output<float>(
        Shape{2, 2, 3, 2},
        {-0.787153f, -0.526749f, -0.476264f, -0.461114f, 0.582036f,  -0.325248f, -0.140900f, 0.246874f,
         0.002105f,  0.489047f,  -0.174051f, 0.296943f,  0.908618f,  0.342141f,  -0.517473f, -0.172269f,
         1.176148f,  -0.565362f, 0.250653f,  0.726117f,  -0.007918f, -0.498463f, -0.058460f, -1.325509f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_softmax_precision) {
    // Attention-25 causal window (left=1) on the manual path (softcap=1.5, qk_matmul_output_mode=3) with
    // softmax_precision=DOUBLE: the softmax runs in f64 and is cast back to f32.
    auto model = convert_model("attention_opset25_window_softmax_precision.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 4, 3)
    test_case.add_input<float>({0.130409f,  1.072994f, 1.295540f,  -1.100732f, 0.674474f, -0.360101f,
                                0.384637f,  0.748627f, -0.584910f, -0.841594f, 0.134952f, -0.180170f,
                                -0.380386f, 0.462040f, -0.022630f, 0.610363f,  0.766956f, -0.552962f,
                                -0.393257f, 0.432021f, 0.361142f,  0.292042f,  1.563526f, 1.627654f});
    // K: (1, 2, 4, 3)
    test_case.add_input<float>({-1.512509f, 0.163705f,  -0.108880f, -0.857918f, -1.475806f, -2.079685f,
                                -0.193248f, -0.373471f, 0.291547f,  -0.225576f, 0.809838f,  1.168950f,
                                -0.639414f, -0.498146f, 1.347793f,  -0.801831f, 1.734153f,  2.088470f,
                                -0.294686f, 0.149467f,  0.443523f,  -1.194337f, 2.082065f,  -2.073997f});
    // V: (1, 2, 4, 3)
    test_case.add_input<float>({-0.008604f, -0.318292f, 2.031203f,  0.124819f,  -1.399824f, 0.561146f,
                                0.344528f,  1.324734f,  -1.703700f, 1.021099f,  1.108161f,  -0.624097f,
                                -0.895647f, -0.620975f, 1.097657f,  0.832252f,  -0.455065f, 0.904186f,
                                1.306247f,  -0.288401f, 1.199575f,  -0.388868f, -0.342720f, -0.121019f});
    // Y: (1, 2, 4, 3)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 3},
        {-0.008604f, -0.318292f, 2.031203f, 0.041407f,  -0.723685f, 1.480179f,  0.225197f,  -0.155059f,
         -0.473591f, 0.685625f,  1.215547f, -1.159412f, -0.895647f, -0.620975f, 1.097657f,  0.223119f,
         -0.513553f, 0.972390f,  0.988371f, -0.400171f, 1.001478f,  0.763179f,  -0.305803f, 0.776493f});
    // qk_matmul_output: (1, 2, 4, 4)
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 4},
        {1.000000f, 0.000000f, 0.000000f, 0.000000f, 0.625168f, 0.374832f, 0.000000f, 0.000000f,
         0.000000f, 0.543131f, 0.456869f, 0.000000f, 0.000000f, 0.000000f, 0.495844f, 0.504156f,
         1.000000f, 0.000000f, 0.000000f, 0.000000f, 0.352528f, 0.647472f, 0.000000f, 0.000000f,
         0.000000f, 0.670631f, 0.329369f, 0.000000f, 0.000000f, 0.000000f, 0.679628f, 0.320372f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_past_fully_masked) {
    // Attention-25 window (left=0, right=0) with an internal KV cache on the SDPA path: query i attends only
    // key 2+i, so queries 1 and 2 have no visible key (seq_kv=3) and yield zero rows.
    auto model = convert_model("attention_opset25_window_past_fully_masked.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 1, 3, 2)
    test_case.add_input<float>({0.306634f, -2.051779f, -1.050999f, -2.338908f, 0.637408f, 1.266028f});
    // K: (1, 1, 1, 2)
    test_case.add_input<float>({1.459945f, -1.962082f});
    // V: (1, 1, 1, 2)
    test_case.add_input<float>({0.052830f, -1.184392f});
    // past_key: (1, 1, 2, 2)
    test_case.add_input<float>({-1.352038f, -0.573622f, -1.301161f, 2.044911f});
    // past_value: (1, 1, 2, 2)
    test_case.add_input<float>({-1.483091f, -0.995290f, -0.181237f, 0.045532f});
    // Y: (1, 1, 3, 2)
    test_case.add_expected_output<float>(Shape{1, 1, 3, 2},
                                         {0.052830f, -1.184392f, 0.000000f, 0.000000f, 0.000000f, 0.000000f});
    // The visible row copies V exactly; unlike run_with_tolerance_as_fp, NaN zero rows are rejected.
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_overflow) {
    // Window-only SDPA path (left=right=0): query 0 sees key 0, whose score 2^127 * 4 overflows to inf, so Y is
    // NaN as in the ONNX reference; query 1 has no visible key and yields zero.
    auto model = convert_model("attention_opset25_window_overflow.onnx");
    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({std::ldexp(1.0f, 127), std::ldexp(1.0f, 127)});  // Q: (1, 1, 2, 1)
    test_case.add_input<float>({4.0f});                                          // K: (1, 1, 1, 1)
    test_case.add_input<float>({1.0f});                                          // V: (1, 1, 1, 1)
    test_case.add_expected_output<float>(Shape{1, 1, 2, 1}, {std::numeric_limits<float>::quiet_NaN(), 0.0f});
    test_case.run();
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset23_bool_mask_fully_masked_row) {
    // Opset-23 SDPA path with a boolean mask: row 1 has every key masked out and must yield a zero row.
    auto model = convert_model("attention_opset23_bool_mask_fully_masked_row.onnx");
    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({1.0f, 1.0f});               // Q: (1, 1, 2, 1)
    test_case.add_input<float>({1.0f, 0.0f});               // K: (1, 1, 2, 1)
    test_case.add_input<float>({1.0f, 2.0f});               // V: (1, 1, 2, 1)
    test_case.add_input<bool>({true, true, false, false});  // M: (1, 1, 2, 2)
    test_case.add_expected_output<float>(Shape{1, 1, 2, 1}, {1.2689414f, 0.0f});
    test_case.run(10);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_large) {
    // Attention-25 window with right_window_size=INT64_MAX and an internal KV cache (offset 2): the right
    // side behaves as unbounded (no int64 overflow of offset + right), the left side keeps keys >= 1+i.
    auto model = convert_model("attention_opset25_window_large.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 1, 2, 2)
    test_case.add_input<float>({0.409240f, 0.306313f, -0.985481f, 0.085502f});
    // K: (1, 1, 2, 2)
    test_case.add_input<float>({-0.462332f, 0.588204f, 0.836533f, -0.274267f});
    // V: (1, 1, 2, 2)
    test_case.add_input<float>({1.934746f, -2.443907f, 1.434407f, -0.025446f});
    // past_key: (1, 1, 2, 2)
    test_case.add_input<float>({-0.074047f, 0.330057f, 0.448682f, 0.009183f});
    // past_value: (1, 1, 2, 2)
    test_case.add_input<float>({-0.520368f, -0.408668f, -0.111161f, 0.758404f});
    // Y: (1, 1, 2, 2)
    test_case.add_expected_output<float>(Shape{1, 1, 2, 2}, {1.054732f, -0.477854f, 1.795937f, -1.772953f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_large_keeps_i64_bound) {
    // Clamping right_window_size would mask valid keys of sequences longer than the clamp on i64 backends.
    auto model = convert_model("attention_opset25_window_large.onnx");
    size_t i64_max_bounds = 0;
    for (const auto& op : model->get_ordered_ops()) {
        if (!ov::is_type<op::v1::LessEqual>(op)) {
            continue;
        }
        if (auto bound = ov::as_type_ptr<op::v0::Constant>(op->get_input_node_shared_ptr(1))) {
            const auto values = bound->cast_vector<int64_t>();
            i64_max_bounds += values == std::vector<int64_t>{std::numeric_limits<int64_t>::max()};
        }
    }
    EXPECT_EQ(i64_max_bounds, 1u);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_window_large_nonpad) {
    // Attention-25 window (left=1, right=INT64_MAX) with a runtime offset nonpad - seq_q = 2: the query sees
    // keys 1-2. Plugins that lower i64 to i32 must not overflow offset + right_window_size.
    auto model = convert_model("attention_opset25_window_large_nonpad.onnx");
    auto test_case = test::TestCase(model, s_device);
    test_case.add_input<float>({0.5f, -1.0f});                           // Q: (1, 1, 1, 2)
    test_case.add_input<float>({1.0f, 2.0f, 0.3f, -0.7f, -1.2f, 0.4f});  // K: (1, 1, 3, 2)
    test_case.add_input<float>({1.0f, 2.0f, 3.0f, -1.0f, -2.0f, 0.5f});  // V: (1, 1, 3, 2)
    test_case.add_input<int64_t>({3});                                   // nonpad_kv_seqlen: (1,)
    test_case.add_expected_output<float>(Shape{1, 1, 1, 2}, {1.936015f, -0.680805f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_opset25_invalid_window) {
    EXPECT_THROW(convert_model("attention_opset25_invalid_window.onnx"), ov::Exception);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_attention_kv_cache_causal_past_offset) {
    // Attention-23 causal with a KV cache where the query block (2 tokens) is longer than the new K/V
    // block (1 token): the causal offset is past_sequence_length = 3, not seq_kv - seq_q = 2.
    auto model = convert_model("attention_kv_cache_causal_past_offset.onnx");
    auto test_case = test::TestCase(model, s_device);
    // Q: (1, 2, 2, 3)
    test_case.add_input<float>({0.266469f,
                                -0.297421f,
                                -0.557048f,
                                0.054061f,
                                1.722786f,
                                0.359418f,
                                0.541406f,
                                -0.092735f,
                                0.424820f,
                                0.022485f,
                                0.718273f,
                                -0.173726f});
    // K: (1, 2, 1, 3)
    test_case.add_input<float>({0.596683f, 0.102819f, 0.752715f, -1.275620f, -0.355316f, 1.913313f});
    // V: (1, 2, 1, 3)
    test_case.add_input<float>({1.746645f, 2.598318f, 0.487453f, -0.270409f, 0.874824f, -0.506076f});
    // past_key: (1, 2, 3, 3)
    test_case.add_input<float>({1.048044f,
                                -1.000896f,
                                0.772180f,
                                -1.657129f,
                                0.032330f,
                                1.790940f,
                                -1.814901f,
                                0.392526f,
                                -0.492655f,
                                1.609118f,
                                -1.848455f,
                                -1.375629f,
                                2.367297f,
                                -0.451450f,
                                -0.137165f,
                                -0.410286f,
                                0.605208f,
                                -0.394112f});
    // past_value: (1, 2, 3, 3)
    test_case.add_input<float>({-0.241379f,
                                -0.955597f,
                                0.191113f,
                                0.465837f,
                                1.132438f,
                                0.574437f,
                                0.352896f,
                                -0.071039f,
                                1.370129f,
                                -1.302527f,
                                -0.551428f,
                                -0.479524f,
                                -0.816920f,
                                0.231671f,
                                -0.266467f,
                                0.616434f,
                                -1.105254f,
                                0.099627f});
    // Y: (1, 2, 2, 3)
    test_case.add_expected_output<float>(Shape{1, 2, 2, 3},
                                         {0.534512f,
                                          0.497018f,
                                          0.627147f,
                                          0.742338f,
                                          1.015828f,
                                          0.735439f,
                                          -0.612334f,
                                          -0.025763f,
                                          -0.315383f,
                                          -0.228698f,
                                          -0.277886f,
                                          -0.207493f});
    test_case.run_with_tolerance_as_fp(1e-4f);
}

// Standard ONNX opset-24 Swish: Y = X * Sigmoid(alpha * X). The translator maps it to
// ov::op::v4::Swish so that plugins can execute it as a single activation.
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_swish_opset24) {
    auto model = convert_model("swish_opset24.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {-4.0f, -1.0f, -0.5f, 0.0f, 0.5f, 4.0f});
    test_case.add_expected_output<float>(Shape{6}, {-0.071945f, -0.268941f, -0.188770f, 0.0f, 0.311230f, 3.928055f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_swish_opset24_alpha) {
    auto model = convert_model("swish_opset24_alpha.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {-4.0f, -1.0f, -0.5f, 0.0f, 0.5f, 4.0f});
    test_case.add_expected_output<float>(Shape{6}, {-0.476812f, -0.377541f, -0.218912f, 0.0f, 0.281088f, 3.523188f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_swish_opset24_beta_input) {
    auto model = convert_model("swish_opset24_beta.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{3}, {-0.5f, 0.0f, 0.5f});
    test_case.add_expected_output<float>(Shape{3}, {-0.2036667f, 0.0f, 0.2963333f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

// Standard ONNX opset-28 SwiGLU: Y = Swish_alpha(A) * B. The translator maps the gate activation to
// ov::op::v4::Swish and multiplies it by the value input.
OPENVINO_TEST(${BACKEND_NAME}, onnx_model_swiglu_opset28) {
    auto model = convert_model("swiglu_opset28.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {-4.0f, -1.0f, -0.5f, 0.0f, 0.5f, 4.0f});
    test_case.add_input<float>(Shape{6}, {2.0f, -3.0f, 0.5f, 7.0f, -1.5f, 0.25f});
    test_case.add_expected_output<float>(Shape{6}, {-0.14389f, 0.806824f, -0.094385f, 0.0f, -0.466844f, 0.982014f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_swiglu_opset28_alpha) {
    auto model = convert_model("swiglu_opset28_alpha.onnx");

    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{6}, {-4.0f, -1.0f, -0.5f, 0.0f, 0.5f, 4.0f});
    test_case.add_input<float>(Shape{6}, {2.0f, -3.0f, 0.5f, 7.0f, -1.5f, 0.25f});
    test_case.add_expected_output<float>(Shape{6}, {-0.0089f, 0.463396f, -0.074858f, 0.0f, -0.525425f, 0.998887f});

    test_case.run_with_tolerance_as_fp(2.0e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_la_ai_onnx_gated_delta) {
    const auto model = convert_model("la_ai_onnx_gated_delta.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 8}, {0.870146f,  -0.044754f, 0.301650f,  0.807623f,  -0.410485f, -0.518298f,
                                                0.415303f,  0.946919f,  -0.077010f, 0.969885f,  0.296004f,  0.819781f,
                                                -0.351203f, 0.888468f,  0.355203f,  -0.076767f, -0.930670f, -0.971142f,
                                                -0.149011f, -0.801420f, 0.878431f,  -0.718829f, -0.464208f, 0.768032f});
    test_case.add_input<float>(Shape{1, 3, 8}, {0.260945f,  0.965505f,  0.519793f,  0.190250f,  -0.482055f, -0.507492f,
                                                0.165445f,  0.130895f,  0.179633f,  -0.067762f, -0.489747f, -0.490592f,
                                                -0.810413f, 0.184679f,  -0.954295f, 0.408626f,  -0.877049f, -0.271163f,
                                                -0.986570f, -0.503659f, -0.960137f, 0.457572f,  -0.418011f, 0.437874f});
    test_case.add_input<float>(Shape{1, 3, 8}, {0.098340f,  0.360106f,  0.264710f,  -0.794307f, -0.293092f, -0.776460f,
                                                -0.536220f, -0.261401f, 0.702827f,  -0.913915f, -0.961044f, 0.170296f,
                                                -0.325565f, -0.621893f, 0.829850f,  0.853905f,  -0.058395f, -0.568354f,
                                                -0.175833f, 0.717972f,  -0.205592f, 0.652587f,  0.642331f,  0.062972f});
    test_case.add_input<float>(
        Shape{1, 2, 4, 4},
        {0.304285f,  -0.476587f, 0.784929f,  -0.601231f, -0.516022f, -0.582008f, 0.586466f,  0.069249f,
         0.725343f,  0.871402f,  -0.772701f, 0.674290f,  -0.836573f, -0.883489f, 0.459229f,  0.239071f,
         -0.111051f, -0.473765f, -0.261406f, -0.319061f, -0.473232f, 0.303207f,  -0.564330f, -0.534632f,
         -0.321885f, -0.865861f, -0.104993f, 0.270514f,  0.382100f,  0.880452f,  0.495413f,  0.045637f});
    test_case.add_input<float>(
        Shape{1, 3, 8},
        {-0.341227f, -0.967266f, -0.524161f, -0.617730f, -0.199380f, -0.810285f, -0.630582f, -0.646521f,
         -0.405104f, -0.421358f, -0.118953f, -0.596267f, -0.381419f, -0.639685f, -0.000602f, -0.143580f,
         -0.507234f, -0.011112f, -0.098671f, -0.808253f, -0.763111f, -0.736545f, -0.534901f, -0.407807f});
    test_case.add_input<float>(Shape{1, 3, 2}, {0.669596f, 0.448252f, 0.990912f, 0.908699f, 0.597635f, 0.714631f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 8},
        {-0.003333f, -0.176804f, 0.284416f,  -0.229879f, 0.067720f,  0.038596f,  0.104319f,  0.078114f,
         -0.320750f, 0.247565f,  0.429859f,  -0.235671f, -0.088575f, -0.055010f, -0.016503f, 0.040620f,
         0.072486f,  0.032426f,  -0.166155f, 0.484091f,  0.033956f,  -0.238623f, 0.055427f,  0.129748f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 4},
        {0.194179f, -0.267769f, -0.047849f, -0.393949f, -0.131538f, 0.077552f,  0.210849f, -0.450486f,
         0.064166f, 0.752975f,  -0.020846f, -0.257515f, -0.258925f, -0.003947f, 0.218591f, -0.156830f,
         0.124485f, -0.464043f, -0.314531f, 0.026402f,  -0.039070f, 0.393143f,  0.073135f, -0.137847f,
         0.137968f, 0.023216f,  -0.423209f, -0.225063f, -0.007133f, 0.291347f,  0.316734f, 0.042627f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_la_ai_onnx_states_output) {
    // The optional third output is the state after every token; the last one equals present_state.
    const auto model = convert_model("la_ai_onnx_states.onnx");
    ASSERT_EQ(model->get_output_size(), 3);
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(Shape{1, 3, 8}, {0.870146f,  -0.044754f, 0.301650f,  0.807623f,  -0.410485f, -0.518298f,
                                                0.415303f,  0.946919f,  -0.077010f, 0.969885f,  0.296004f,  0.819781f,
                                                -0.351203f, 0.888468f,  0.355203f,  -0.076767f, -0.930670f, -0.971142f,
                                                -0.149011f, -0.801420f, 0.878431f,  -0.718829f, -0.464208f, 0.768032f});
    test_case.add_input<float>(Shape{1, 3, 8}, {0.260945f,  0.965505f,  0.519793f,  0.190250f,  -0.482055f, -0.507492f,
                                                0.165445f,  0.130895f,  0.179633f,  -0.067762f, -0.489747f, -0.490592f,
                                                -0.810413f, 0.184679f,  -0.954295f, 0.408626f,  -0.877049f, -0.271163f,
                                                -0.986570f, -0.503659f, -0.960137f, 0.457572f,  -0.418011f, 0.437874f});
    test_case.add_input<float>(Shape{1, 3, 8}, {0.098340f,  0.360106f,  0.264710f,  -0.794307f, -0.293092f, -0.776460f,
                                                -0.536220f, -0.261401f, 0.702827f,  -0.913915f, -0.961044f, 0.170296f,
                                                -0.325565f, -0.621893f, 0.829850f,  0.853905f,  -0.058395f, -0.568354f,
                                                -0.175833f, 0.717972f,  -0.205592f, 0.652587f,  0.642331f,  0.062972f});
    test_case.add_input<float>(
        Shape{1, 2, 4, 4},
        {0.304285f,  -0.476587f, 0.784929f,  -0.601231f, -0.516022f, -0.582008f, 0.586466f,  0.069249f,
         0.725343f,  0.871402f,  -0.772701f, 0.674290f,  -0.836573f, -0.883489f, 0.459229f,  0.239071f,
         -0.111051f, -0.473765f, -0.261406f, -0.319061f, -0.473232f, 0.303207f,  -0.564330f, -0.534632f,
         -0.321885f, -0.865861f, -0.104993f, 0.270514f,  0.382100f,  0.880452f,  0.495413f,  0.045637f});
    test_case.add_input<float>(
        Shape{1, 3, 8},
        {-0.341227f, -0.967266f, -0.524161f, -0.617730f, -0.199380f, -0.810285f, -0.630582f, -0.646521f,
         -0.405104f, -0.421358f, -0.118953f, -0.596267f, -0.381419f, -0.639685f, -0.000602f, -0.143580f,
         -0.507234f, -0.011112f, -0.098671f, -0.808253f, -0.763111f, -0.736545f, -0.534901f, -0.407807f});
    test_case.add_input<float>(Shape{1, 3, 2}, {0.669596f, 0.448252f, 0.990912f, 0.908699f, 0.597635f, 0.714631f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 8},
        {-0.003333f, -0.176804f, 0.284416f,  -0.229879f, 0.067720f,  0.038596f,  0.104319f,  0.078114f,
         -0.320750f, 0.247565f,  0.429859f,  -0.235671f, -0.088575f, -0.055010f, -0.016503f, 0.040620f,
         0.072486f,  0.032426f,  -0.166155f, 0.484091f,  0.033956f,  -0.238623f, 0.055427f,  0.129748f});
    test_case.add_expected_output<float>(
        Shape{1, 2, 4, 4},
        {0.194179f, -0.267769f, -0.047849f, -0.393949f, -0.131538f, 0.077552f,  0.210849f, -0.450486f,
         0.064166f, 0.752975f,  -0.020846f, -0.257515f, -0.258925f, -0.003947f, 0.218591f, -0.156830f,
         0.124485f, -0.464043f, -0.314531f, 0.026402f,  -0.039070f, 0.393143f,  0.073135f, -0.137847f,
         0.137968f, 0.023216f,  -0.423209f, -0.225063f, -0.007133f, 0.291347f,  0.316734f, 0.042627f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 2, 4, 4},
        {0.232717f,  -0.254136f, 0.574525f,  -0.591697f, -0.135464f, 0.092042f,  0.284056f,  -0.581529f, 0.462112f,
         0.684572f,  -0.424570f, 0.071969f,  -0.439094f, -0.414618f, 0.259646f,  0.009124f,  0.004447f,  -0.198137f,
         -0.043115f, -0.145779f, -0.110002f, 0.334861f,  -0.070911f, -0.116059f, -0.204084f, -0.526088f, -0.114588f,
         0.104312f,  0.174258f,  0.409649f,  0.213086f,  -0.007484f, 0.288914f,  -0.292975f, 0.181715f,  -0.350270f,
         -0.139325f, 0.106978f,  0.262373f,  -0.398298f, 0.045734f,  0.944476f,  0.172248f,  -0.056982f, -0.607063f,
         0.108862f,  0.693180f,  -0.116062f, 0.421847f,  0.903720f,  -0.492052f, -0.752511f, -0.153461f, -0.060151f,
         0.068018f,  0.087582f,  0.289206f,  0.697724f,  -0.659260f, -0.664639f, -0.060221f, -0.169038f, 0.417843f,
         0.322752f,  0.194178f,  -0.267769f, -0.047849f, -0.393949f, -0.131538f, 0.077552f,  0.210849f,  -0.450486f,
         0.064166f,  0.752976f,  -0.020846f, -0.257514f, -0.258926f, -0.003947f, 0.218591f,  -0.156830f, 0.124485f,
         -0.464043f, -0.314531f, 0.026402f,  -0.039070f, 0.393142f,  0.073135f,  -0.137846f, 0.137968f,  0.023216f,
         -0.423209f, -0.225063f, -0.007133f, 0.291348f,  0.316734f,  0.042626f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_la_ai_onnx_v_num_heads) {
    // Qwen3-Next layout: 2 query/key heads shared by 4 value heads, per-head decay and a beta shared by all heads.
    // Expected values come from onnx.reference.ReferenceEvaluator (LinearAttention-27) on the query/key heads
    // expanded to the value heads.
    const auto model = convert_model("la_ai_onnx_v_num_heads.onnx");
    auto test_case = ov::test::TestCase(model, s_device);
    test_case.add_input<float>(
        Shape{1, 3, 8},
        {0.250191f, 0.794428f,  0.551371f,  -0.549586f, -0.399667f, 0.747107f,  -0.989469f, 0.642457f,
         0.594139f, -0.064130f, -0.393935f, -0.443149f, -0.490261f, -0.109847f, 0.009097f,  0.106995f,
         0.991001f, 0.585324f,  0.244358f,  0.977920f,  -0.569383f, -0.679576f, 0.225079f,  -0.912116f});
    test_case.add_input<float>(Shape{1, 3, 8}, {-0.928639f, 0.029778f,  -0.067588f, 0.834336f,  0.258453f,  0.028235f,
                                                -0.006253f, -0.504970f, -0.976412f, -0.615196f, 0.384064f,  -0.598787f,
                                                -0.260927f, -0.992532f, 0.660095f,  -0.691078f, -0.464801f, 0.760664f,
                                                0.019582f,  0.694300f,  0.279434f,  0.483542f,  -0.817009f, 0.082288f});
    test_case.add_input<float>(
        Shape{1, 3, 16},
        {0.015544f,  0.742679f,  -0.277472f, 0.196368f,  -0.881497f, -0.224736f, -0.353927f, -0.699601f,
         0.632676f,  -0.241108f, 0.957496f,  0.179983f,  0.210113f,  0.275993f,  0.352900f,  -0.698424f,
         -0.119373f, -0.520872f, -0.195003f, -0.806592f, 0.935656f,  -0.569992f, 0.343530f,  -0.399160f,
         0.748154f,  0.324429f,  -0.736768f, 0.690149f,  0.889896f,  0.807834f,  0.139438f,  -0.709080f,
         -0.615073f, 0.855811f,  0.104653f,  -0.638895f, 0.768114f,  0.283143f,  0.139389f,  -0.247424f,
         -0.178089f, -0.521022f, -0.923885f, 0.752438f,  -0.064540f, 0.095270f,  -0.355673f, 0.502650f});
    test_case.add_input<float>(
        Shape{1, 4, 4, 4},
        {-0.949606f, -0.255629f, -0.939299f, -0.754216f, 0.934296f,  0.315521f,  -0.143560f, 0.047480f,
         0.745618f,  -0.311579f, 0.180582f,  0.367369f,  -0.289172f, 0.038197f,  0.530495f,  0.818359f,
         -0.697875f, 0.866839f,  -0.989642f, 0.505955f,  0.621054f,  -0.726472f, -0.162193f, 0.630513f,
         -0.971458f, 0.256924f,  0.586047f,  0.026007f,  0.451699f,  -0.547153f, -0.602958f, -0.273746f,
         -0.641188f, -0.307877f, 0.896248f,  0.146665f,  -0.319864f, -0.456951f, 0.904079f,  -0.111044f,
         0.960790f,  0.031045f,  0.042332f,  0.793081f,  0.485535f,  0.161306f,  -0.146701f, 0.756376f,
         -0.176708f, 0.845519f,  -0.862569f, -0.140006f, 0.039030f,  0.901876f,  -0.498002f, 0.612078f,
         0.352942f,  0.434172f,  0.259244f,  0.943121f,  -0.334637f, -0.203449f, -0.594176f, -0.898592f});
    test_case.add_input<float>(Shape{1, 3, 4},
                               {-0.230972f,
                                -0.828145f,
                                -0.764143f,
                                -0.145545f,
                                -0.563212f,
                                -0.457317f,
                                -0.555482f,
                                -0.610384f,
                                -0.310661f,
                                -0.867148f,
                                -0.445964f,
                                -0.583886f});
    test_case.add_input<float>(Shape{1, 3, 1}, {0.701829f, 0.345273f, 0.248874f});
    test_case.add_expected_output<float>(
        Shape{1, 3, 16},
        {0.543949f,  -0.127204f, 0.108652f,  0.060250f,  0.236107f,  -0.066956f, 0.188354f,  0.272435f,
         -0.261492f, -0.011381f, -0.070711f, -0.150883f, -0.215441f, -0.094007f, -0.329835f, -0.280834f,
         -0.062597f, -0.064571f, 0.066743f,  0.003503f,  0.142358f,  0.075382f,  0.030212f,  0.141608f,
         0.037320f,  0.041626f,  -0.119812f, 0.009624f,  0.027234f,  -0.090954f, 0.072662f,  -0.009689f,
         -0.048181f, 0.145375f,  0.044209f,  0.170193f,  -0.077496f, 0.105632f,  -0.059067f, 0.042179f,
         0.132066f,  0.100768f,  -0.041002f, -0.012840f, 0.149029f,  0.043076f,  0.144993f,  -0.127663f});
    test_case.add_expected_output<float>(
        Shape{1, 4, 4, 4},
        {0.014495f,  -0.144856f, 0.103750f,  0.288286f,  0.212076f,  0.293403f,  0.038940f,  -0.008868f,
         0.211749f,  -0.164598f, 0.053065f,  0.053679f,  -0.293073f, 0.309624f,  -0.051290f, 0.047824f,
         -0.135009f, 0.092323f,  -0.049597f, 0.169471f,  0.138654f,  0.036975f,  0.027394f,  0.048394f,
         -0.021149f, -0.008115f, 0.074116f,  -0.000529f, -0.099382f, 0.102373f,  -0.105457f, -0.114308f,
         -0.072828f, -0.104520f, 0.156273f,  0.081700f,  -0.135148f, -0.177176f, 0.138717f,  -0.034279f,
         0.206795f,  0.120936f,  0.166361f,  0.022179f,  -0.092397f, 0.006140f,  -0.069946f, 0.008167f,
         -0.061750f, 0.181918f,  -0.203429f, -0.016797f, -0.094460f, 0.051661f,  -0.066148f, 0.386120f,
         0.141274f,  0.203404f,  0.059852f,  0.036816f,  -0.182991f, -0.196312f, -0.126885f, 0.011818f});
    test_case.run_with_tolerance_as_fp(1e-5f);
}

OPENVINO_TEST(${BACKEND_NAME}, onnx_model_la_ai_onnx_bad_v_num_heads_throws) {
    // v_num_heads must be a multiple of kv_num_heads.
    try {
        convert_model("la_ai_onnx_bad_v_num_heads.onnx");
        FAIL() << "ONNX Importer did not reject LinearAttention with invalid v_num_heads";
    } catch (const std::exception& e) {
        EXPECT_THAT(e.what(), testing::HasSubstr("v_num_heads"));
    } catch (...) {
        FAIL() << "Unexpected exception type thrown";
    }
}
