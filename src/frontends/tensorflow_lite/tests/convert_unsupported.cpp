// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/test_assertions.hpp"
#include "convert_model.hpp"
#include "tf_utils.hpp"
#include "utils.hpp"

using namespace std;
using namespace ov;
using namespace ov::frontend;

// Tests where load() succeeds but convert() throws an exception
class MalformedModelConvertTest : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        FrontEndManager fem;
        OV_ASSERT_NO_THROW(m_frontEnd = fem.load_by_framework(TF_LITE_FE));
        ASSERT_NE(m_frontEnd, nullptr);
    }
    FrontEnd::Ptr m_frontEnd;
};

TEST_P(MalformedModelConvertTest, convert_throws) {
    auto model_filename = FrontEndTestUtils::make_model_path(string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + GetParam());
    InputModel::Ptr inputModel;
    OV_ASSERT_NO_THROW(inputModel = m_frontEnd->load(model_filename));
    ASSERT_NE(inputModel, nullptr);
    shared_ptr<ov::Model> model;
    ASSERT_THROW(model = m_frontEnd->convert(inputModel), std::exception);
}

INSTANTIATE_TEST_SUITE_P(BadHeader,
                         MalformedModelConvertTest,
                         ::testing::Values("bad_header/zerolen.tflite",
                                           "bad_header/wrong_len_3.tflite",
                                           "bad_header/wrong_pos.tflite"));

// quantized_dimension=100 on rank-2 tensor: load() succeeds, convert() throws
// in get_quant_shape() (axis >= rank check)
INSTANTIATE_TEST_SUITE_P(OobQuantDim,
                         MalformedModelConvertTest,
                         ::testing::Values("oob_quant_dim/axis_exceeds_rank.tflite"));

// Tests where load() itself throws an exception
class MalformedModelLoadTest : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        FrontEndManager fem;
        OV_ASSERT_NO_THROW(m_frontEnd = fem.load_by_framework(TF_LITE_FE));
        ASSERT_NE(m_frontEnd, nullptr);
    }
    FrontEnd::Ptr m_frontEnd;
};

TEST_P(MalformedModelLoadTest, load_throws) {
    auto model_filename = FrontEndTestUtils::make_model_path(string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + GetParam());
    ASSERT_THROW(m_frontEnd->load(model_filename), std::exception);
}

INSTANTIATE_TEST_SUITE_P(OobIndices,
                         MalformedModelLoadTest,
                         ::testing::Values("malformed_indices/oob_output_tensor_index.tflite",
                                           "malformed_indices/oob_input_tensor_index.tflite",
                                           "malformed_indices/oob_opcode_index.tflite",
                                           "malformed_indices/oob_graph_io_tensor_index.tflite",
                                           "malformed_indices/oob_buffer_index.tflite"));

// quantized_dimension=-1: load() throws in get_quantization() (non-negative axis check)
INSTANTIATE_TEST_SUITE_P(NegativeQuantDim,
                         MalformedModelLoadTest,
                         ::testing::Values("oob_quant_dim/negative_axis.tflite"));

// CVS-181019: sparse tensors with invalid index/segment values or overflow-inducing shapes
INSTANTIATE_TEST_SUITE_P(SparseOob,
                         MalformedModelLoadTest,
                         ::testing::Values("sparse_oob/sparse_oob_index.tflite",
                                           "sparse_oob/sparse_negative_index.tflite",
                                           "sparse_oob/sparse_non_monotonic_segments.tflite",
                                           "sparse_oob/sparse_overflow_shape.tflite"));

// buffer size smaller than shape requires: load() throws in load_model() buffer size validation
INSTANTIATE_TEST_SUITE_P(BadBufferSize,
                         MalformedModelLoadTest,
                         ::testing::Values("bad_buffer_size/undersized_buffer.tflite",
                                           "bad_buffer_size/empty_buffer_nonempty_shape.tflite"));

// Tensor with no `name` field set in its vtable: load() throws in safe_tensor_name() instead of segfault
INSTANTIATE_TEST_SUITE_P(MissingTensorName,
                         MalformedModelLoadTest,
                         ::testing::Values("malformed_tensor_name/missing_tensor_name.tflite"));

// SDL505 fuzzing finding: out-of-range operator codes must throw, not crash (CWE-125).
INSTANTIATE_TEST_SUITE_P(OobBuiltinOpcode,
                         MalformedModelLoadTest,
                         ::testing::Values("oob_builtin_opcode/oob_deprecated_builtin_code.tflite",
                                           "oob_builtin_opcode/oob_builtin_code.tflite",
                                           "oob_builtin_opcode/null_sentinel_builtin_code.tflite"));

// Verifier-valid files whose load() must throw, not crash:
//   empty_dense_buffer        - dense constant with a present-but-empty Buffer.data vector; before the
//                               fix the loader copied the 16 KiB its shape requires out of it
//   empty_dense_buffer_large  - the same with a 1 MiB shape; before the fix loading it crashed
//   empty_dense_buffer_incomplete_sparsity - the same with a sparsity table that has no fields, which
//                               the frontend ignores, so the tensor is read as dense
INSTANTIATE_TEST_SUITE_P(
    DecoderNullAndEmptyBuffer,
    MalformedModelLoadTest,
    ::testing::Values("decoder_null_and_empty_buffer/empty_dense_buffer.tflite",
                      "decoder_null_and_empty_buffer/empty_dense_buffer_large.tflite",
                      "decoder_null_and_empty_buffer/empty_dense_buffer_incomplete_sparsity.tflite"));

// A valid model where Buffer[0].data is present and empty ([]) and referenced by graph inputs,
// intermediate tensors, and graph outputs with nonzero static shapes must still load, convert,
// and evaluate cleanly because those tensors are never materialized as constants.
TEST(TensorFlowLiteEmptyBufferZero, valid_inputs_and_intermediates_load_and_convert) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    auto model_filename = FrontEndTestUtils::make_model_path(
        std::string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + "decoder_null_and_empty_buffer/empty_buffer_zero_io.tflite");
    InputModel::Ptr input_model;
    OV_ASSERT_NO_THROW(input_model = fe->load(model_filename));
    ASSERT_NE(input_model, nullptr);
    std::shared_ptr<ov::Model> model;
    OV_ASSERT_NO_THROW(model = fe->convert(input_model));
    ASSERT_NE(model, nullptr);

    ASSERT_EQ(model->get_output_size(), 1u);
    EXPECT_EQ(model->output(0).get_partial_shape(), ov::PartialShape({1, 4}));
    EXPECT_EQ(model->output(0).get_element_type(), ov::element::i32);

    const std::vector<int32_t> input_values{1, 2, 3, 4};
    const std::vector<int32_t> expected_values{21, 42, 63, 84};
    ov::Tensor input_tensor(ov::element::i32, ov::Shape{1, 4});
    std::copy(input_values.begin(), input_values.end(), input_tensor.data<int32_t>());
    ov::TensorVector outputs{ov::Tensor(ov::element::i32, ov::Shape{})};
    ASSERT_TRUE(model->evaluate(outputs, {input_tensor}));
    EXPECT_EQ(outputs[0].get_shape(), ov::Shape({1, 4}));
    const auto* out_data = outputs[0].data<const int32_t>();
    ASSERT_NE(out_data, nullptr);
    EXPECT_EQ(std::vector<int32_t>(out_data, out_data + outputs[0].get_size()), expected_values);
}

// Legal boundary: a dense constant with a zero-element static shape ([0, 4], 0 bytes required) and
// a present-but-empty Buffer.data vector satisfies buffer_size >= required_size (0 >= 0) and must
// still load and convert cleanly.
TEST(TensorFlowLiteEmptyBufferZero, zero_element_dense_constant_loads_and_converts) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    auto model_filename =
        FrontEndTestUtils::make_model_path(std::string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) +
                                           "decoder_null_and_empty_buffer/empty_dense_buffer_zero_elements.tflite");
    InputModel::Ptr input_model;
    OV_ASSERT_NO_THROW(input_model = fe->load(model_filename));
    ASSERT_NE(input_model, nullptr);
    std::shared_ptr<ov::Model> model;
    OV_ASSERT_NO_THROW(model = fe->convert(input_model));
    ASSERT_NE(model, nullptr);

    ASSERT_EQ(model->get_output_size(), 1u);
    EXPECT_EQ(model->output(0).get_partial_shape(), ov::PartialShape({0, 4}));
    EXPECT_EQ(model->output(0).get_element_type(), ov::element::i32);
}

// A SQUEEZE op whose SqueezeOptions table is present but whose optional squeeze_dims vector is absent
// previously dereferenced the null vector. It must now load, convert, and squeeze all size-1
// dimensions (verified on [1, 3, 1] -> [3] so removing all singleton axes is distinguished from
// removing only axis 0).
TEST(TensorFlowLiteSqueezeWithoutDims, loads_and_converts) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    auto model_filename = FrontEndTestUtils::make_model_path(
        std::string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + "decoder_null_and_empty_buffer/squeeze_without_dims.tflite");
    InputModel::Ptr input_model;
    OV_ASSERT_NO_THROW(input_model = fe->load(model_filename));
    ASSERT_NE(input_model, nullptr);
    std::shared_ptr<ov::Model> model;
    OV_ASSERT_NO_THROW(model = fe->convert(input_model));
    ASSERT_NE(model, nullptr);

    ASSERT_EQ(model->get_output_size(), 1u);
    EXPECT_EQ(model->output(0).get_partial_shape(), ov::PartialShape({3}));
    EXPECT_EQ(model->output(0).get_element_type(), ov::element::f32);

    const std::vector<float> input_values{1.5f, -2.25f, 3.75f};
    ov::Tensor input_tensor(ov::element::f32, ov::Shape{1, 3, 1});
    std::copy(input_values.begin(), input_values.end(), input_tensor.data<float>());
    ov::TensorVector outputs{ov::Tensor(ov::element::f32, ov::Shape{})};
    ASSERT_TRUE(model->evaluate(outputs, {input_tensor}));
    EXPECT_EQ(outputs[0].get_shape(), ov::Shape({3}));
    const auto* out_data = outputs[0].data<const float>();
    ASSERT_NE(out_data, nullptr);
    EXPECT_EQ(std::vector<float>(out_data, out_data + outputs[0].get_size()), input_values);
}

// Control: a SQUEEZE op on [1, 3, 1] with explicit squeeze_dims = [0] must preserve the non-null
// squeeze_dims path and produce shape [3, 1] with unchanged values.
TEST(TensorFlowLiteSqueezeWithoutDims, explicit_dims_control_loads_and_converts) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    auto model_filename =
        FrontEndTestUtils::make_model_path(std::string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) +
                                           "decoder_null_and_empty_buffer/squeeze_with_explicit_dims.tflite");
    InputModel::Ptr input_model;
    OV_ASSERT_NO_THROW(input_model = fe->load(model_filename));
    ASSERT_NE(input_model, nullptr);
    std::shared_ptr<ov::Model> model;
    OV_ASSERT_NO_THROW(model = fe->convert(input_model));
    ASSERT_NE(model, nullptr);

    ASSERT_EQ(model->get_output_size(), 1u);
    EXPECT_EQ(model->output(0).get_partial_shape(), ov::PartialShape({3, 1}));
    EXPECT_EQ(model->output(0).get_element_type(), ov::element::f32);

    const std::vector<float> input_values{1.5f, -2.25f, 3.75f};
    ov::Tensor input_tensor(ov::element::f32, ov::Shape{1, 3, 1});
    std::copy(input_values.begin(), input_values.end(), input_tensor.data<float>());
    ov::TensorVector outputs{ov::Tensor(ov::element::f32, ov::Shape{})};
    ASSERT_TRUE(model->evaluate(outputs, {input_tensor}));
    EXPECT_EQ(outputs[0].get_shape(), ov::Shape({3, 1}));
    const auto* out_data = outputs[0].data<const float>();
    ASSERT_NE(out_data, nullptr);
    EXPECT_EQ(std::vector<float>(out_data, out_data + outputs[0].get_size()), input_values);
}
