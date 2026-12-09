// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include <intel_gpu/primitives/range.hpp>
#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/gemm.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/gather.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/rms.hpp>
#include <intel_gpu/primitives/rope.hpp>

namespace cldnn {
// For gtest NE compare, class defines only `==` operator. Required when building using C++20
inline bool operator!=(const range& lhs, const fully_connected& rhs) {
    return !(lhs.operator==(rhs));
}
}  // namespace cldnn

using namespace cldnn;
using namespace ::tests;

TEST(primitive_comparison, common_params) {
    auto def_inputs = {input_info("input0"), input_info("input1"), input_info("input2")};
    auto def_shape = ov::PartialShape{1, 2, 3, 4};
    auto def_data_type = data_types::f32;
    auto def_format = format::bfyx;
    auto def_padding = padding({1, 1, 1, 1});

    auto fc_prim = fully_connected("fc", input_info("input"), "weights");

    auto range_prim = range("range", def_inputs, layout{def_shape, def_data_type, def_format, def_padding});

    auto range_prim_inputs = range("range", {input_info("input0"), input_info("input1")}, layout{def_shape, def_data_type, def_format, def_padding});

    auto range_prim_data_type = range("range", def_inputs, layout{def_shape, data_types::f16, def_format, def_padding});

    ASSERT_NE(range_prim, fc_prim);
    ASSERT_NE(range_prim, range_prim_inputs);
    ASSERT_NE(range_prim, range_prim_data_type);
}

TEST(primitive_comparison, convolution) {
    auto conv_prim = convolution("conv", input_info("input"), "weights", "bias", 1,
                                 {2, 2}, {1, 1}, {0, 0}, {0, 0}, false);

    auto conv_prim_eq = convolution("conv_eq", input_info("input_eq"), "weights_eq", "bias_eq", 1,
                                    {2, 2}, {1, 1}, {0, 0}, {0, 0}, false);

    auto conv_prim_stride = convolution("conv", input_info("input"), "weights", "bias", 1,
                                        {1, 1}, {1, 1}, {0, 0}, {0, 0}, false);

    auto conv_prim_no_bias = convolution("conv", input_info("input"), {"weights"}, {}, 1,
                                         {2, 2}, {1, 1}, {0, 0}, {0, 0}, false);

    auto conv_prim_grouped = convolution("conv", input_info("input"), "weights", "bias", 2,
                                         {2, 2}, {1, 1}, {0, 0}, {0, 0}, true);

    ASSERT_EQ(conv_prim, conv_prim_eq);
    ASSERT_NE(conv_prim, conv_prim_stride);
    ASSERT_NE(conv_prim, conv_prim_no_bias);
    ASSERT_NE(conv_prim, conv_prim_grouped);
}

TEST(primitive_comparison, gemm) {
    auto def_inputs = {input_info("input0"), input_info("input1")};

    auto gemm_prim = gemm("gemm", def_inputs, data_types::f32);
    auto gemm_prim_eq = gemm("gemm_eq", {input_info("input0_eq"), input_info("input1_eq")}, data_types::f32);
    auto gemm_prim_rank = gemm("gemm", def_inputs, data_types::f32, false, false, 1.0f, 0.0f, 2, 2);
    auto gemm_prim_alpha = gemm("gemm", def_inputs, data_types::f32, false, false, 1.5f);
    auto gemm_prim_transpose = gemm("gemm", def_inputs, data_types::f32, true, false);

    ASSERT_EQ(gemm_prim, gemm_prim_eq);
    ASSERT_NE(gemm_prim, gemm_prim_rank);
    ASSERT_NE(gemm_prim, gemm_prim_alpha);
    ASSERT_NE(gemm_prim, gemm_prim_transpose);
}

TEST(primitive_comparison, fully_connected) {
    auto fc_prim = fully_connected("fc", input_info("input"), "weights", "bias", 2);
    auto fc_prim_eq = fully_connected("fc_eq", input_info("input_eq"), "weights_eq", "bias_eq", 2);
    auto fc_prim_bias = fully_connected("fc", input_info("input"), "weights", "", 2);
    auto fc_prim_input_size = fully_connected("fc", input_info("input"), "weights", "bias", 4);

    ASSERT_EQ(fc_prim, fc_prim_eq);
    ASSERT_NE(fc_prim, fc_prim_bias);
    ASSERT_NE(fc_prim, fc_prim_input_size);
}

TEST(primitive_comparison, gather) {
    auto gather_prim = gather("gather", input_info("input0"), input_info("input1"), 2, {}, {1, 3, 224, 224}, 1, true);
    auto gather_prim_eq = gather("gather_eq", input_info("input0_eq"), input_info("input1_eq"), 2, {}, {1, 3, 224, 224}, 1, true);
    auto gather_prim_axis = gather("gather", input_info("input0"), input_info("input1"), 3, {}, {1, 3, 224, 224}, 1, true);
    auto gather_prim_batch_dim = gather("gather", input_info("input0"), input_info("input1"), 2, {}, {1, 3, 224, 224}, 2, true);
    auto gather_prim_support_neg_ind = gather("gather", input_info("input0"), input_info("input1"), 2, {}, {1, 3, 224, 224}, 1, false);

    ASSERT_EQ(gather_prim, gather_prim_eq);
    ASSERT_NE(gather_prim, gather_prim_axis);
    ASSERT_NE(gather_prim, gather_prim_batch_dim);
    ASSERT_NE(gather_prim, gather_prim_support_neg_ind);
}

TEST(primitive_comparison, permute) {
    auto permute_prim = permute("permute", input_info("input"), {0, 1, 2, 3});
    auto permute_prim_eq = permute("permute_eq", input_info("input_eq"), {0, 1, 2, 3});
    auto permute_prim_order = permute("permute", input_info("input"), {3, 2, 1, 0});

    ASSERT_EQ(permute_prim, permute_prim_eq);
    ASSERT_NE(permute_prim, permute_prim_order);
}

TEST(primitive_comparison, dynamic_quantize_innermost_size) {
    dynamic_quantize::Attributes attrs;
    attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = data_types::i8;
    attrs.scale_dt = data_types::f16;
    attrs.zp_dt = data_types::dynamic;
    attrs.group_sizes = {1, 1, UINT64_MAX};
    attrs.scales_zp_output_order = {0, 1, 2};
    attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

    auto dq_prim = dynamic_quantize("dq", input_info("input"), attrs, 3, 4096);
    auto dq_prim_eq = dynamic_quantize("dq_eq", input_info("input_eq"), attrs, 3, 4096);
    // The innermost dimension drives the group count baked into the kernel, so two primitives that
    // only differ by it must not compare equal - otherwise they share a kernel built for one of them
    auto dq_prim_innermost = dynamic_quantize("dq", input_info("input"), attrs, 3, 8192);

    ASSERT_EQ(dq_prim, dq_prim_eq);
    ASSERT_NE(dq_prim, dq_prim_innermost);
    ASSERT_NE(dq_prim.hash(), dq_prim_innermost.hash());
}

TEST(primitive_comparison, reorder_weights) {
    auto shape = ov::PartialShape{1, 2, 3, 4};
    auto data_type = data_types::f32;

    auto format_osv16 = format::os_iyx_osv16;
    auto format_osv32 = format::os_iyx_osv32;

    auto layout_osv16 = layout{shape, data_type, format_osv16};
    auto layout_osv32 = layout{shape, data_type, format_osv32};

    auto reorder_weights_prim = reorder("reorder_weights", input_info("input"), layout_osv16);
    auto reorder_weights_eq_prim = reorder("reorder_weights_eq", input_info("input"), layout_osv16);
    auto reorder_weights_diff_prim = reorder("reorder_weights_neq", input_info("input"), layout_osv32);

    ASSERT_EQ(reorder_weights_prim, reorder_weights_eq_prim);
    ASSERT_NE(reorder_weights_prim, reorder_weights_diff_prim);
}

TEST(primitive_comparison, rms_residual_fields) {
    auto rms_base = rms("rms", input_info("in"), input_info("gamma"), 1e-6f);
    auto rms_eq = rms("rms_eq", input_info("in_eq"), input_info("gamma_eq"), 1e-6f);

    auto rms_res = rms_base;
    rms_res.input.push_back(input_info("res"));
    rms_res.has_residual_input = true;

    auto rms_res_sum = rms_res;
    rms_res_sum.emit_residual_sum = true;
    rms_res_sum.num_outputs = 2;
    rms_res_sum.output_paddings.resize(2);
    rms_res_sum.output_data_types.resize(2);

    ASSERT_EQ(rms_base, rms_eq);
    ASSERT_EQ(rms_base.hash(), rms_eq.hash());
    ASSERT_NE(rms_base, rms_res);
    ASSERT_NE(rms_base.hash(), rms_res.hash());
    ASSERT_NE(rms_res, rms_res_sum);
    ASSERT_NE(rms_res.hash(), rms_res_sum.hash());
}

TEST(primitive_comparison, rope_rms_has_gamma) {
    ov::op::internal::RoPE::Config cfg;
    cfg.head_cnt = 8;
    cfg.head_size = 256;
    cfg.rotary_ndims = 64;

    auto rope_with_gamma = rope("rope", {input_info("x"), input_info("cos"), input_info("sin"), input_info("g")}, cfg, 0, true, 1e-6f, true);
    auto rope_with_gamma_eq = rope("rope2", {input_info("x2"), input_info("c2"), input_info("s2"), input_info("g2")}, cfg, 0, true, 1e-6f, true);
    auto rope_no_gamma = rope("rope_ng", {input_info("x"), input_info("cos"), input_info("sin")}, cfg, 0, true, 1e-6f, false);

    ASSERT_EQ(rope_with_gamma, rope_with_gamma_eq);
    ASSERT_EQ(rope_with_gamma.hash(), rope_with_gamma_eq.hash());
    ASSERT_NE(rope_with_gamma, rope_no_gamma);
    ASSERT_NE(rope_with_gamma.hash(), rope_no_gamma.hash());
}
