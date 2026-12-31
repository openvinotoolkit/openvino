// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>

#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "onnx_utils.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/manager.hpp"

using namespace ov::frontend::onnx::tests;

TEST(ONNXFeConvertException, exception_if_node_unsupported) {
    OV_EXPECT_THROW(convert_model("unsupported_ops/add_unsupported.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("No conversion rule found for operations: test_domain.UnsupportedAdd"));
}

TEST(ONNXFeConvertException, exception_if_more_nodes_unsupported) {
    OV_EXPECT_THROW(convert_model("unsupported_ops/two_unsupported_nodes.onnx"),
                    ov::AssertFailure,
                    testing::AllOf(testing::HasSubstr("No conversion rule found for operations:"),
                                   testing::HasSubstr("UnsupportedAdd"),
                                   testing::HasSubstr("UnsupportedAbs")));
}

TEST(ONNXFeConvertException, exception_if_onnx_validation_exception) {
    OV_EXPECT_THROW(convert_model("instance_norm_bad_scale_type.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("Element types for data and scale input do not match (data element type: f32, "
                                       "scale element type: u16)."));
}

TEST(ONNXFeConvertException, exception_if_other_translation_exception) {
    OV_EXPECT_THROW(convert_model("depth_to_space_bad_mode.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("only 'DCR' and 'CRD' modes are supported"));
}

TEST(ONNXFeConvertException, exception_if_unsupported_recurrent_layout) {
    OV_EXPECT_THROW(convert_model("rnn_layout_invalid.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("Unsupported value of the 'layout' attribute: 2"));
}

TEST(ONNXFeConvertException, exception_if_both_unsupported_and_other_translation_exception) {
    OV_EXPECT_THROW(convert_model("unsupported_ops/unsupported_add_and_incorrect_dts.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("No conversion rule found for operations: test_domain.UnsupportedAdd"));
    OV_EXPECT_THROW(convert_model("unsupported_ops/unsupported_add_and_incorrect_dts.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("only 'DCR' and 'CRD' modes are supported"));
}

TEST(ONNXFeConvertException, exception_if_both_unsupported_onnx_validation_exception_and_other_exception) {
    OV_EXPECT_THROW(convert_model("unsupported_ops/unsupported_add_incorrect_dts_and_inst_norm_bad_scale.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("No conversion rule found for operations: test_domain.UnsupportedAdd"));
    OV_EXPECT_THROW(convert_model("unsupported_ops/unsupported_add_incorrect_dts_and_inst_norm_bad_scale.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("'stop' input is not a scalar"));
    OV_EXPECT_THROW(convert_model("unsupported_ops/unsupported_add_incorrect_dts_and_inst_norm_bad_scale.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("only 'DCR' and 'CRD' modes are supported"));
}

/// Tests QLinearConcat conversion with missing X input triplet (X, X_scale, X_zero_point)
/// Has 2 inputs and satisfies the (2 + 3*N) % 3 == 0 condition, but doesn't satisfy the >= 5 condition
TEST(ONNXFeConvertException, exception_if_qlinear_concat_missing_x_input_triplet) {
    OV_EXPECT_THROW(convert_model("com.microsoft/qlinear_concat_missing_x_input_triplet.onnx"),
                    ov::AssertFailure,
                    testing::AllOf(testing::HasSubstr("expected 2 + 3*N inputs"), testing::HasSubstr(" got: 2")));
}

/// Tests QLinearConcat conversion with incomplete X input triplet (X, X_scale, X_zero_point)
/// Has 6 inputs and satisfies the >= 5 condition, but doesn't satisfy the (2 + 3*N) % 3 == 0 condition
TEST(ONNXFeConvertException, exception_if_qlinear_concat_invalid_x_input_triplet) {
    OV_EXPECT_THROW(convert_model("com.microsoft/qlinear_concat_invalid_x_input_triplet.onnx"),
                    ov::AssertFailure,
                    testing::AllOf(testing::HasSubstr("expected 2 + 3*N inputs"), testing::HasSubstr(" got: 6")));
}

TEST(ONNXFeConvertException, exception_if_fusedgemm_activation_unsupported) {
    OV_EXPECT_THROW(convert_model("com.microsoft/fusedgemm_unsupported_activation.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("FusedGemm: activation is not supported: ScaledTanh"));
}

TEST(ONNXFeConvertException, exception_if_matmulnbits_weight_prepacked_unsupported) {
    OV_EXPECT_THROW(convert_model("com.microsoft/matmulnbits_weight_prepacked_unsupported.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("weight_prepacked != 0"));
}

TEST(ONNXFeConvertException, exception_if_matmulnbits_group_idx_out_of_range) {
    OV_EXPECT_THROW(convert_model("com.microsoft/matmulnbits_group_idx_out_of_range.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("group_idx values must be within"));
}

TEST(ONNXFeConvertException, exception_if_matmulnbits_reordered_layout_with_group_idx_unsupported) {
    OV_EXPECT_THROW(convert_model("com.microsoft/matmulnbits_reordered_group_idx_unsupported.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("reordered B layout"));
}

TEST(ONNXFeConvertException, exception_if_scan_num_scan_inputs_exceeds_body_inputs) {
    OV_EXPECT_THROW(convert_model("scan15_num_scan_inputs_exceeds_body_inputs.onnx"),
                    ov::frontend::OpConversionFailure,
                    testing::HasSubstr("num_scan_inputs (10) negative or exceeds the number of body graph inputs (2)"));
}

TEST(ONNXFeConvertException, exception_if_scan_negative_num_scan_inputs) {
    OV_EXPECT_THROW(convert_model("scan15_negative_num_scan_inputs.onnx"),
                    ov::frontend::OpConversionFailure,
                    testing::HasSubstr("num_scan_inputs attribute is negative: -5"));
}

TEST(ONNXFeConvertException, exception_if_scan_body_fewer_outputs_than_initial_values) {
    OV_EXPECT_THROW(convert_model("scan15_body_fewer_outputs_than_initial_values.onnx"),
                    ov::frontend::OpConversionFailure,
                    testing::HasSubstr("num_scan_outputs can't be negative"));
}

/// Tests that Crop rejects a 'border' attribute with fewer than 2 values, since border[0] and
/// border[1] are read to build the slice 'begin' constant regardless of the 'scale' attribute.
TEST(ONNXFeConvertException, exception_if_crop_border_too_short) {
    OV_EXPECT_THROW(convert_model("crop_border_too_short.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("expects at least 2 values in 'border' attribute, found: 1"));
}

TEST(ONNXFeConvertException, exception_if_crop_border_empty) {
    OV_EXPECT_THROW(convert_model("crop_border_empty.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("expects at least 2 values in 'border' attribute, found: 0"));
}

TEST(ONNXFeConvert, attention_rotary_dynamic_head_size_not_rejected) {
    // 'weights' has a symbolic output-hidden-size dim, so the default rotary width must be
    // derived at runtime instead of requiring a statically-known head size.
    OV_ASSERT_NO_THROW(convert_model("com.microsoft/attention_rotary_dynamic_head_size.onnx"));
}

TEST(ONNXFeConvert, attention_mask_index_1_split_sourced_not_rejected) {
    // 'mask_index' comes from an uneven Split (VariadicSplit, which has no default output), so
    // building ShapeOf from its raw node instead of its Output would throw, not just misread it.
    OV_ASSERT_NO_THROW(convert_model("com.microsoft/attention_mask_index_1_split_sourced.onnx"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_bias_with_packed_kv) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_21_bad_packed_kv_bias.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("'bias' input is not supported together with packed key/value"));
}

TEST(ONNXFeConvertException, exception_if_bernoulli_input_type_unsupported) {
    OV_EXPECT_THROW(convert_model("bernoulli_wrong_input_type.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("Unsupported input type i32"));
}

TEST(ONNXFeConvertException, exception_if_bernoulli_dtype_unsupported) {
    OV_EXPECT_THROW(convert_model("bernoulli_wrong_dtype.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("Unsupported dtype string"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_value_without_key) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_22_bad_value_without_key.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("'value' input requires 'key' input to also be present"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_packed_qkv_rank3) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_23_bad_packed_qkv_rank3.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("Packed QKV format requires 'query' of rank 5"));
}

TEST(ONNXFeConvert, multi_head_attention_packed_qkv_dynamic_rank_not_rejected) {
    // 'query' has entirely unknown rank; the Split/Reshape/Transpose path downstream specializes
    // it to rank 5 at runtime, so conversion must not fail the static-rank check.
    OV_ASSERT_NO_THROW(convert_model("com.microsoft/multi_head_attention_24_packed_qkv_dynamic_rank.onnx"));
}

TEST(ONNXFeConvert, multi_head_attention_packed_kv_dynamic_rank_not_rejected) {
    // Same as above, for the packed-KV ('key') format.
    OV_ASSERT_NO_THROW(convert_model("com.microsoft/multi_head_attention_25_packed_kv_dynamic_rank.onnx"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_present_with_cross_attention) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_24_bad_present_with_cross_attn.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("'present_key'/'present_value' outputs are not supported with packed "
                                       "QKV/KV or cross-attention input formats"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_bad_attention_bias_dim0) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_26_bad_attention_bias_dim0.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("attention_bias dimension 0 must be batch_size or 1"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_bad_attention_bias_dim1) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_27_bad_attention_bias_dim1.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("attention_bias dimension 1 must be num_heads or 1"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_bad_attention_bias_dim2) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_28_bad_attention_bias_dim2.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("attention_bias dimension 2 must equal sequence_length"));
}

TEST(ONNXFeConvertException, exception_if_multi_head_attention_bad_attention_bias_dim3) {
    OV_EXPECT_THROW(convert_model("com.microsoft/multi_head_attention_29_bad_attention_bias_dim3.onnx"),
                    ov::AssertFailure,
                    testing::HasSubstr("attention_bias dimension 3 must equal total_sequence_length"));
}

TEST(ONNXFeConvert, multi_head_attention_attention_bias_batch_head_broadcast_not_rejected) {
    // attention_bias with batch=1, heads=1 must broadcast against query's batch=2, num_heads=2.
    OV_ASSERT_NO_THROW(convert_model("com.microsoft/multi_head_attention_30_attention_bias_batch_head_broadcast.onnx"));
}
