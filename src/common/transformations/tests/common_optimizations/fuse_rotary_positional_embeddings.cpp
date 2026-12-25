// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"

#include <gtest/gtest.h>

#include <sstream>

#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/gather_nd.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/opsets/opset3_decl.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/common_optimizations/move_eltwise_up_data_movement.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"
#include "transformations/utils/gen_pattern.hpp"

using namespace testing;
using namespace ov::gen_pattern;

const std::vector<int> MOCK_VALUE = {1};

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v8 = ov::op::v8;
static ov::OutputVector makeCosSinCache(size_t max_position_embeddings, size_t rotary_ndims) {
    std::vector<float> lut_sin(max_position_embeddings * rotary_ndims, 0.0f);
    std::vector<float> lut_cos(max_position_embeddings * rotary_ndims, 0.0f);

    // rotate_half style cos/sin table:
    //   y1 = cos(m*xita_i) * x1 - sin(m*xita_i) * x2
    //   y2 = cos(m*xita_i) * x2 + sin(m*xita_i) * x1
    //
    for (size_t i = 0, k = 0; i < rotary_ndims; i += 2, k++) {
        auto xita_i = 1.0 / std::pow(10000.0, static_cast<double>(i) / rotary_ndims);
        float* psin = lut_sin.data();
        float* pcos = lut_cos.data();
        for (size_t m = 0; m < max_position_embeddings; m++, psin += rotary_ndims, pcos += rotary_ndims) {
            auto vsin = std::sin(xita_i * m);
            auto vcos = std::cos(xita_i * m);
            pcos[k] = pcos[k + rotary_ndims / 2] = vcos;
            psin[k] = psin[k + rotary_ndims / 2] = vsin;
        }
    }
    auto Cos = makeConst(ov::element::f32, ov::Shape({1, 1, max_position_embeddings, rotary_ndims}), lut_cos);
    auto Sin = makeConst(ov::element::f32, ov::Shape({1, 1, max_position_embeddings, rotary_ndims}), lut_sin);

    return {Cos, Sin};
}

static std::shared_ptr<ov::Model> buildROPE_Llama2(const size_t batch,
                                                   const size_t seq_length,
                                                   const size_t max_position_embeddings,
                                                   const size_t ndims,
                                                   bool sin_cos_preprocessing) {
    auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_length, 32, ndims});
    auto param_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_length, ndims});
    auto param_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_length, ndims});

    auto seq_len = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});
    auto gather_id = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1, seq_length});

    auto gather_from_sin_cos = [&](const ov::Output<ov::Node>& const_tab) {
        auto ScatterUpdate_152236 = makeOP<ov::opset3::ScatterUpdate>({{0, 0, 0}, {2}, seq_len, {0}});
        auto slice_Slice = makeOP<ov::opset1::StridedSlice>({const_tab, {0, 0, 0}, ScatterUpdate_152236, {1, 1, 1}},
                                                            {{"begin_mask", {1, 1, 0}},
                                                             {"end_mask", {1, 1, 0}},
                                                             {"new_axis_mask", {}},
                                                             {"shrink_axis_mask", {}},
                                                             {"ellipsis_mask", {}}});
        auto squeeze_Squeeze_435 =
            makeOP<ov::opset1::Reshape>({slice_Slice, {-1, static_cast<int>(ndims)}}, {{"special_zero", false}});
        auto index_441_Gather = makeOP<ov::opset8::Gather>({squeeze_Squeeze_435, gather_id, {0}}, {{"batch_dims", 0}});
        return makeOP<ov::opset1::Reshape>({index_441_Gather, {1, 1, -1, static_cast<int>(ndims)}},
                                           {{"special_zero", false}});
    };

    ov::OutputVector cos_sin(2);
    ov::ParameterVector parameters;
    if (sin_cos_preprocessing) {
        auto cos_sin_cache = makeCosSinCache(max_position_embeddings, ndims);
        cos_sin[0] = gather_from_sin_cos(cos_sin_cache[0]);
        cos_sin[1] = gather_from_sin_cos(cos_sin_cache[1]);
        parameters = ov::ParameterVector{input, seq_len, gather_id};
    } else {
        cos_sin[0] = param_cos;
        cos_sin[1] = param_sin;
        parameters = ov::ParameterVector{input, param_cos, param_sin};
    }

    auto transpose_Transpose = makeOP<ov::opset1::Transpose>({input, {0, 2, 1, 3}});
    auto mul_Multiply = makeOP<ov::opset1::Multiply>({transpose_Transpose, cos_sin[0]}, {{"auto_broadcast", "numpy"}});
    auto slice_Slice_459 =
        makeOP<ov::opset1::StridedSlice>({transpose_Transpose, {0, 0, 0, 64}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto Constant_182988 = makeConst(ov::element::f32,
                                     ov::Shape({
                                         1,
                                         1,
                                         1,
                                         1,
                                     }),
                                     {-1.000000f});
    auto neg_Multiply = makeOP<ov::opset1::Multiply>({slice_Slice_459, Constant_182988}, {{"auto_broadcast", "numpy"}});
    auto slice_Slice =
        makeOP<ov::opset1::StridedSlice>({transpose_Transpose, {0, 0, 0, 0}, {0, 0, 0, 64}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, slice_Slice}, {{"axis", -1}});
    auto mul_Multiply_463 = makeOP<ov::opset1::Multiply>({cat_Concat, cos_sin[1]}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<ov::opset1::Add>({mul_Multiply, mul_Multiply_463}, {{"auto_broadcast", "numpy"}});

    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, parameters);
}

TEST_F(TransformationTestsF, ConvertToROPE_LLama2_no_gather) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_length = 16;
    const size_t max_position_embeddings = 2048;
    const size_t ndims = 128;
    const size_t num_head = 32;

    model = buildROPE_Llama2(batch, seq_length, max_position_embeddings, ndims, false);
    manager.register_pass<ov::pass::RoPEFusion>();

    {
        auto hidden_states =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_length, num_head, ndims});
        auto param_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_length, ndims});
        auto param_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_length, ndims});
        auto add_Add = makeOP<ov::op::internal::RoPE>({hidden_states, param_cos, param_sin},
                                                      {{"config.slice_start", 0},
                                                       {"config.slice_stop", 0},
                                                       {"config.input_trans0213", true},
                                                       {"config.input_interleaved", false},
                                                       {"config.output_trans0213", false},
                                                       {"config.is_interleaved", false},
                                                       {"config.is_chatglm", false},
                                                       {"config.support_2d_rope", false},
                                                       {"config.support_3d_rope", false},
                                                       {"config.is_qwen", false},
                                                       {"config.use_rope_cache", false},
                                                       {"config.is_ltx_video", false},
                                                       {"config.head_cnt", 0},
                                                       {"config.head_size", 0},
                                                       {"config.rotary_ndims", static_cast<int>(ndims)},
                                                       {"config.gather_position_arg_id", 0}});

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{add_Add},
                                                ov::ParameterVector{hidden_states, param_cos, param_sin});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_LLama2_with_gather) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_length = 16;
    const size_t max_position_embeddings = 2048;
    const size_t ndims = 128;
    const size_t num_head = 32;

    model = buildROPE_Llama2(batch, seq_length, max_position_embeddings, ndims, true);
    manager.register_pass<ov::pass::RoPEFusion>();

    {
        auto hidden_states =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_length, num_head, ndims});
        auto seq_len = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});
        auto gather_id = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1, seq_length});
        auto cos_sin_cache = makeCosSinCache(max_position_embeddings, ndims);

        auto add_Add = makeOP<ov::op::internal::RoPE>({hidden_states, cos_sin_cache[0], cos_sin_cache[1], gather_id},
                                                      {{"config.slice_start", 0},
                                                       {"config.slice_stop", 0},
                                                       {"config.input_trans0213", true},
                                                       {"config.input_interleaved", false},
                                                       {"config.output_trans0213", false},
                                                       {"config.is_interleaved", false},
                                                       {"config.is_chatglm", false},
                                                       {"config.support_2d_rope", false},
                                                       {"config.support_3d_rope", false},
                                                       {"config.is_qwen", false},
                                                       {"config.use_rope_cache", false},
                                                       {"config.is_ltx_video", false},
                                                       {"config.head_cnt", 0},
                                                       {"config.head_size", 0},
                                                       {"config.rotary_ndims", static_cast<int>(ndims)},
                                                       {"config.gather_position_arg_id", 3}});

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{add_Add},
                                                ov::ParameterVector{hidden_states, seq_len, gather_id});
    }
}

static std::shared_ptr<ov::Model> buildROPE_GPTNEOX_4D(const int batch,
                                                       const int seq_length,
                                                       const int max_position_embeddings,
                                                       const int ndims,
                                                       const int num_heads,
                                                       const int rotary_ndims,
                                                       bool sin_cos_preprocessing,
                                                       bool convert_minus_one = false) {
    auto batch_s = static_cast<size_t>(batch);
    auto seq_length_s = static_cast<size_t>(seq_length);
    auto ndims_s = static_cast<size_t>(ndims);
    auto rotary_ndims_s = static_cast<size_t>(rotary_ndims);
    auto num_heads_s = static_cast<size_t>(num_heads);

    auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                         ov::Shape{batch_s, seq_length_s, num_heads_s, ndims_s * 3});
    auto seq_len = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});
    auto gather_idx =
        std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1, 1, seq_length_s, rotary_ndims_s});
    auto batch_limit = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});

    ov::ParameterVector parameters;
    ov::OutputVector cos_sin(2);
    if (sin_cos_preprocessing) {
        auto cos_sin_lut = makeCosSinCache(max_position_embeddings, rotary_ndims);
        auto ro_slice_Slice = makeOP<ov::opset1::StridedSlice>({cos_sin_lut[0], {0}, batch_limit, {1}},
                                                               {{"begin_mask", {0}},
                                                                {"end_mask", {0}},
                                                                {"new_axis_mask", {}},
                                                                {"shrink_axis_mask", {}},
                                                                {"ellipsis_mask", {}}});
        cos_sin[0] = makeOP<ov::opset6::GatherElements>({ro_slice_Slice, gather_idx}, {{"axis", 2}});

        auto ro_slice_Slice_385 = makeOP<ov::opset1::StridedSlice>({cos_sin_lut[1], {0}, batch_limit, {1}},
                                                                   {{"begin_mask", {0}},
                                                                    {"end_mask", {0}},
                                                                    {"new_axis_mask", {}},
                                                                    {"shrink_axis_mask", {}},
                                                                    {"ellipsis_mask", {}}});
        cos_sin[1] = makeOP<ov::opset6::GatherElements>({ro_slice_Slice_385, gather_idx}, {{"axis", 2}});
        parameters = ov::ParameterVector{input, gather_idx, batch_limit};
    } else {
        auto param_cos =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_length_s, rotary_ndims_s});
        auto param_sin =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_length_s, rotary_ndims_s});
        parameters = ov::ParameterVector{input, param_cos, param_sin};
        cos_sin[0] = param_cos;
        cos_sin[1] = param_sin;
    }

    auto slice_Slice = makeOP<ov::opset1::StridedSlice>({input, {0, 0, 0, 0}, {0, 0, 0, ndims}, {1, 1, 1, 1}},
                                                        {{"begin_mask", {1, 1, 1, 0}},
                                                         {"end_mask", {1, 1, 1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
    auto permute_Transpose = makeOP<ov::opset1::Transpose>({slice_Slice, {0, 2, 1, 3}});
    auto slice_Slice_351 =
        makeOP<ov::opset1::StridedSlice>({permute_Transpose, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto mul_Multiply = makeOP<ov::opset1::Multiply>({slice_Slice_351, cos_sin[0]}, {{"auto_broadcast", "numpy"}});
    auto slice_Slice_420 = makeOP<ov::opset1::StridedSlice>(
        {slice_Slice_351, {0, 0, 0, rotary_ndims / 2}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
        {{"begin_mask", {1, 1, 1, 0}},
         {"end_mask", {1, 1, 1, 0}},
         {"new_axis_mask", {}},
         {"shrink_axis_mask", {}},
         {"ellipsis_mask", {}}});
    ov::Output<ov::Node> minus_one =
        makeConst(convert_minus_one ? ov::element::i32 : ov::element::f32, ov::Shape({1, 1, 1, 1}), {-1});
    if (convert_minus_one) {
        minus_one = std::make_shared<v0::Convert>(minus_one, ov::element::f32);
    }
    auto neg_Multiply = makeOP<ov::opset1::Multiply>({slice_Slice_420, minus_one}, {{"auto_broadcast", "numpy"}});
    auto slice_Slice_414 =
        makeOP<ov::opset1::StridedSlice>({slice_Slice_351, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims / 2}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, slice_Slice_414}, {{"axis", -1}});
    auto mul_Multiply_424 = makeOP<ov::opset1::Multiply>({cat_Concat, cos_sin[1]}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<ov::opset1::Add>({mul_Multiply, mul_Multiply_424}, {{"auto_broadcast", "numpy"}});
    auto slice_Slice_357 =
        makeOP<ov::opset1::StridedSlice>({permute_Transpose, {0, 0, 0, rotary_ndims}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto cat_Concat_458 = makeOP<ov::opset1::Concat>({add_Add, slice_Slice_357}, {{"axis", -1}});

    return std::make_shared<ov::Model>(ov::OutputVector{cat_Concat_458}, parameters);
}

static std::shared_ptr<ov::Model> buildROPE_GPTNEOX_3D(const int seq_length,
                                                       const int num_heads,
                                                       const int rotary_ndims,
                                                       std::string split_op_type) {
    auto seq_length_s = static_cast<size_t>(seq_length);
    auto rotary_ndims_s = static_cast<size_t>(rotary_ndims);
    auto num_heads_s = static_cast<size_t>(num_heads);
    auto input =
        std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_length_s, num_heads_s, rotary_ndims_s});
    auto Constant_396096 = makeConst(ov::element::f32, ov::Shape({1, 1, 1}), {-1.000000f});

    auto param_cos =
        std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_length_s, 1, rotary_ndims_s});
    auto param_sin =
        std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_length_s, 1, rotary_ndims_s});
    ov::Output<ov::Node> cat_Concat;
    if (split_op_type == "VariadicSplit") {
        auto split = makeOP<ov::opset1::VariadicSplit>({input, {2}, {rotary_ndims / 2, rotary_ndims / 2}});
        auto neg_Multiply =
            makeOP<ov::opset1::Multiply>({split->output(1), Constant_396096}, {{"auto_broadcast", "numpy"}});
        cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, split->output(0)}, {{"axis", -1}});
    } else if (split_op_type == "Slice") {
        auto slice_right_part = makeOP<ov::opset8::Slice>({input, {rotary_ndims / 2}, {INT_MAX}, {1}, {2}});
        auto slice_left_part = makeOP<ov::opset8::Slice>({input, {0}, {rotary_ndims / 2}, {1}, {2}});
        auto neg_Multiply =
            makeOP<ov::opset1::Multiply>({slice_right_part, Constant_396096}, {{"auto_broadcast", "numpy"}});
        cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, slice_left_part}, {{"axis", -1}});
    } else if (split_op_type == "StridedSlice") {
        auto slice_right_part =
            makeOP<ov::opset1::StridedSlice>({input, {0, 0, rotary_ndims / 2}, {0, 0, INT_MAX}, {1, 1, 1}},
                                             {{"begin_mask", {1, 1, 0}},
                                              {"end_mask", {1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
        auto slice_left_part = makeOP<ov::opset1::StridedSlice>({input, {0, 0, 0}, {0, 0, rotary_ndims / 2}, {1, 1, 1}},
                                                                {{"begin_mask", {1, 1, 0}},
                                                                 {"end_mask", {1, 1, 0}},
                                                                 {"new_axis_mask", {}},
                                                                 {"shrink_axis_mask", {}},
                                                                 {"ellipsis_mask", {}}});
        auto neg_Multiply =
            makeOP<ov::opset1::Multiply>({slice_right_part, Constant_396096}, {{"auto_broadcast", "numpy"}});
        cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, slice_left_part}, {{"axis", -1}});
    } else {
        return nullptr;
    }
    auto mul_sin_Multiply = makeOP<ov::opset1::Multiply>({cat_Concat, param_sin}, {{"auto_broadcast", "numpy"}});
    auto mul_cos_Multiply = makeOP<ov::opset1::Multiply>({input, param_cos}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<ov::opset1::Add>({mul_cos_Multiply, mul_sin_Multiply}, {{"auto_broadcast", "numpy"}});
    ov::ParameterVector parameters = ov::ParameterVector{input, param_cos, param_sin};
    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, parameters);
}

TEST_F(TransformationTestsF, ConvertToROPE_GPTNEOX_no_gather) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_len = 16;
    const int ndims = 80;
    const int num_heads = 32;
    const int rotary_ndims = 20;
    const int max_position_embeddings = 2048;

    model = buildROPE_GPTNEOX_4D(batch, seq_len, max_position_embeddings, ndims, num_heads, rotary_ndims, false);
    manager.register_pass<ov::pass::RoPEFusion>();
    {
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, num_heads, ndims * 3});
        auto param_cos =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_len, rotary_ndims});
        auto param_sin =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_len, rotary_ndims});
        auto rope = makeOP<ov::op::internal::RoPE>({input, param_cos, param_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", ndims},
                                                    {"config.input_trans0213", true},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 0},
                                                    {"config.head_size", 0},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, param_cos, param_sin});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_GPTNEOX_with_converted_minus_one) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_len = 16;
    const int ndims = 80;
    const int num_heads = 32;
    const int rotary_ndims = 20;
    const int max_position_embeddings = 2048;

    model = buildROPE_GPTNEOX_4D(batch, seq_len, max_position_embeddings, ndims, num_heads, rotary_ndims, false, true);
    manager.register_pass<ov::pass::RoPEFusion>();
    auto input =
        std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, num_heads, ndims * 3});
    auto param_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_len, rotary_ndims});
    auto param_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 1, seq_len, rotary_ndims});
    auto rope = makeOP<ov::op::internal::RoPE>({input, param_cos, param_sin},
                                               {{"config.slice_start", 0},
                                                {"config.slice_stop", ndims},
                                                {"config.input_trans0213", true},
                                                {"config.input_interleaved", false},
                                                {"config.output_trans0213", false},
                                                {"config.is_interleaved", false},
                                                {"config.is_chatglm", false},
                                                {"config.support_2d_rope", false},
                                                {"config.support_3d_rope", false},
                                                {"config.is_qwen", false},
                                                {"config.use_rope_cache", false},
                                                {"config.is_ltx_video", false},
                                                {"config.head_cnt", 0},
                                                {"config.head_size", 0},
                                                {"config.rotary_ndims", rotary_ndims},
                                                {"config.gather_position_arg_id", 0}});
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, param_cos, param_sin});
}

TEST_F(TransformationTestsF, ConvertToROPE_GPTNEOX_with_gather) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_len = 16;
    const int ndims = 80;
    const int rotary_ndims = 20;
    const int num_heads = 32;
    const int max_position_embeddings = 2048;

    model = buildROPE_GPTNEOX_4D(batch, seq_len, max_position_embeddings, ndims, num_heads, rotary_ndims, true);
    manager.register_pass<ov::pass::RoPEFusion>();
    {
        auto cos_sin = makeCosSinCache(max_position_embeddings, rotary_ndims);
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, num_heads, ndims * 3});
        auto gather_idx =
            std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1, 1, seq_len, rotary_ndims});
        auto batch_limit = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});

        auto rope = makeOP<ov::op::internal::RoPE>({input, cos_sin[0], cos_sin[1], gather_idx},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", ndims},
                                                    {"config.input_trans0213", true},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 0},
                                                    {"config.head_size", 0},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.gather_position_arg_id", 3}});
        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, gather_idx, batch_limit});
    }
}

static std::shared_ptr<ov::Model> make_rope_preprocess_model(int64_t slice_start,
                                                             int64_t slice_stop,
                                                             bool dynamic_ndims = false,
                                                             bool is_interleaved = false) {
    const int batch = 2, seq_len = 16, num_heads = 32, ndims = 80, rotary_ndims = 20;

    ov::Dimension ndims_dim = dynamic_ndims ? ov::Dimension::dynamic() : ov::Dimension(ndims);
    auto input =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{batch, seq_len, num_heads, ndims_dim});
    auto param_cos =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, (size_t)seq_len, (size_t)rotary_ndims});
    auto param_sin =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, (size_t)seq_len, (size_t)rotary_ndims});
    auto slice = makeOP<ov::op::v8::Slice>({input, {slice_start}, {slice_stop}, {1}, {3}});
    auto transpose = makeOP<v1::Transpose>({slice, {0, 2, 1, 3}});

    ov::op::internal::RoPE::Config config;
    config.rotary_ndims = rotary_ndims;
    config.is_interleaved = is_interleaved;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{transpose, param_cos, param_sin}, config);
    return std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, param_cos, param_sin});
}

// Already-fused reference graph: input feeds RoPE directly, config carries the absolute offsets.
static std::shared_ptr<ov::Model> make_rope_fused_model(size_t slice_start, size_t slice_stop) {
    const int batch = 2, seq_len = 16, num_heads = 32, ndims = 80, rotary_ndims = 20;

    auto input =
        std::make_shared<v0::Parameter>(ov::element::f32,
                                        ov::Shape{(size_t)batch, (size_t)seq_len, (size_t)num_heads, (size_t)ndims});
    auto param_cos =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, (size_t)seq_len, (size_t)rotary_ndims});
    auto param_sin =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, (size_t)seq_len, (size_t)rotary_ndims});

    ov::op::internal::RoPE::Config config;
    config.rotary_ndims = rotary_ndims;
    config.slice_start = slice_start;
    config.slice_stop = slice_stop;
    config.input_trans0213 = true;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{input, param_cos, param_sin}, config);
    return std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, param_cos, param_sin});
}

// Reference graph where only Transpose folds into RoPE's config: the real Slice can't be folded if the
// sliced axis is dynamic (its bounds can't be resolved against an unknown extent) or RoPE is interleaved.
static std::shared_ptr<ov::Model> make_rope_transpose_folded_model(int64_t slice_start,
                                                                   int64_t slice_stop,
                                                                   bool dynamic_ndims = true,
                                                                   bool is_interleaved = false) {
    const int batch = 2, seq_len = 16, num_heads = 32, ndims = 80, rotary_ndims = 20;

    ov::Dimension ndims_dim = dynamic_ndims ? ov::Dimension::dynamic() : ov::Dimension(ndims);
    auto input =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{batch, seq_len, num_heads, ndims_dim});
    auto param_cos =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, (size_t)seq_len, (size_t)rotary_ndims});
    auto param_sin =
        std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, (size_t)seq_len, (size_t)rotary_ndims});
    auto slice = makeOP<ov::op::v8::Slice>({input, {slice_start}, {slice_stop}, {1}, {3}});

    ov::op::internal::RoPE::Config config;
    config.rotary_ndims = rotary_ndims;
    config.input_trans0213 = true;
    config.is_interleaved = is_interleaved;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{slice, param_cos, param_sin}, config);
    return std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, param_cos, param_sin});
}

TEST_F(TransformationTestsF, ConvertToROPE_Preprocess_PositiveSliceBoundsFused) {
    disable_rt_info_check();
    model = make_rope_preprocess_model(0, 20);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
    model_ref = make_rope_fused_model(0, 20);
}

TEST_F(TransformationTestsF, ConvertToROPE_Preprocess_NegativeSliceBoundsNormalizedFused) {
    disable_rt_info_check();
    model = make_rope_preprocess_model(-28, -8);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
    model_ref = make_rope_fused_model(52, 72);
}

TEST_F(TransformationTestsF, ConvertToROPE_Preprocess_NegativeSliceBoundsDynamicDimTransposeFolded) {
    disable_rt_info_check();
    model = make_rope_preprocess_model(-28, -8, /*dynamic_ndims=*/true);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
    model_ref = make_rope_transpose_folded_model(-28, -8);
}

TEST_F(TransformationTestsF, ConvertToROPE_Preprocess_InvertedSliceBoundsRejected) {
    disable_rt_info_check();
    model = make_rope_preprocess_model(20, 10);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
    model_ref = make_rope_preprocess_model(20, 10);
}

TEST_F(TransformationTestsF, ConvertToROPE_Preprocess_EmptySliceBoundsRejected) {
    disable_rt_info_check();
    model = make_rope_preprocess_model(10, 10);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
    model_ref = make_rope_preprocess_model(10, 10);
}

TEST_F(TransformationTestsF, ConvertToROPE_Preprocess_SliceBoundsExceedExtentRejected) {
    disable_rt_info_check();
    model = make_rope_preprocess_model(0, 90);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
    model_ref = make_rope_preprocess_model(0, 90);
}

TEST_F(TransformationTestsF, ConvertToROPE_Preprocess_NegativeSliceBoundsOutOfRangeRejected) {
    disable_rt_info_check();
    model = make_rope_preprocess_model(-1000, -8);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
    model_ref = make_rope_preprocess_model(-1000, -8);
}

struct RoPEPreprocessFusedNamesParams {
    std::string name;
    bool dynamic_ndims;
    bool is_interleaved;
    std::vector<std::string> fused_names;
};

void PrintTo(const RoPEPreprocessFusedNamesParams& params, std::ostream* os) {
    *os << params.name;
}

class RoPEFusionPreprocessFusedNamesTest : public TransformationTestsF,
                                           public WithParamInterface<RoPEPreprocessFusedNamesParams> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& params = GetParam();
        model = make_rope_preprocess_model(0, 20, params.dynamic_ndims, params.is_interleaved);
        const auto rope = model->get_result()->get_input_node_shared_ptr(0);
        const auto transpose = rope->get_input_node_shared_ptr(0);
        rope->set_friendly_name("rope");
        transpose->set_friendly_name("transpose");
        transpose->get_input_node_shared_ptr(0)->set_friendly_name("slice");
        manager.register_pass<ov::pass::RoPEFusionPreprocess>();

        const bool slice_is_fused = !params.dynamic_ndims && !params.is_interleaved;
        model_ref = slice_is_fused
                        ? make_rope_fused_model(0, 20)
                        : make_rope_transpose_folded_model(0, 20, params.dynamic_ndims, params.is_interleaved);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        const auto rope = model->get_result()->get_input_node_shared_ptr(0);
        EXPECT_EQ(ov::getFusedNamesVector(rope), GetParam().fused_names);
    }
};

TEST_P(RoPEFusionPreprocessFusedNamesTest, AbsorbedNodesAreListed) {}

INSTANTIATE_TEST_SUITE_P(TransformationTestsF,
                         RoPEFusionPreprocessFusedNamesTest,
                         Values(RoPEPreprocessFusedNamesParams{"slice", false, false, {"rope", "slice", "transpose"}},
                                RoPEPreprocessFusedNamesParams{"dynamic_slice", true, false, {"rope", "transpose"}},
                                RoPEPreprocessFusedNamesParams{"interleaved", false, true, {"rope", "transpose"}}),
                         [](const TestParamInfo<RoPEPreprocessFusedNamesParams>& info) {
                             return info.param.name;
                         });

TEST_F(TransformationTestsF, ConvertToROPE_GPTJ) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_len = 7;
    const int num_heads = 16;
    const int ndims = 256;
    const int rotary_ndims = 64;
    {
        std::vector<int32_t> rpi_idx(rotary_ndims);
        for (int i = 0, index = 0; i < rotary_ndims; i += 2, index++) {
            rpi_idx[i] = index;
            rpi_idx[i + 1] = index;
        }
        auto repeat_interleave_index = makeConst(ov::element::i32, ov::Shape({rotary_ndims}), rpi_idx);

        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, num_heads, ndims});
        auto gather_sin_cos =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, seq_len, rotary_ndims});

        auto split = makeOP<ov::opset1::VariadicSplit>({gather_sin_cos, {-1}, {rotary_ndims / 2, -1}});
        auto sin_tab =
            makeOP<ov::opset1::Reshape>({split->output(0), {1, -1, 1, rotary_ndims / 2}}, {{"special_zero", false}});
        auto cos_tab =
            makeOP<ov::opset1::Reshape>({split->output(1), {1, -1, 1, rotary_ndims / 2}}, {{"special_zero", false}});

        auto slice_Slice_576 =
            makeOP<ov::opset1::StridedSlice>({input, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
        auto repeat_interleave_Cos =
            makeOP<ov::opset8::Gather>({cos_tab, repeat_interleave_index, {3}}, {{"batch_dims", 0}});
        auto mul_Multiply_757 =
            makeOP<ov::opset1::Multiply>({slice_Slice_576, repeat_interleave_Cos}, {{"auto_broadcast", "numpy"}});

        auto slice_Slice_787 =
            makeOP<ov::opset1::StridedSlice>({slice_Slice_576, {0, 0, 0, 1}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
        auto Constant_191672 = makeConst(ov::element::f32,
                                         ov::Shape({
                                             1,
                                             1,
                                             1,
                                             1,
                                         }),
                                         {-1.000000f});
        auto neg_Multiply_790 =
            makeOP<ov::opset1::Multiply>({slice_Slice_787, Constant_191672}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_61918 = makeOP<ov::opset1::Unsqueeze>({neg_Multiply_790, {-1}});
        auto slice_Slice_781 =
            makeOP<ov::opset1::StridedSlice>({slice_Slice_576, {0, 0, 0, 0}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
        auto Unsqueeze_61919 = makeOP<ov::opset1::Unsqueeze>({slice_Slice_781, {-1}});
        auto stack_795 = makeOP<ov::opset1::Concat>({Unsqueeze_61918, Unsqueeze_61919}, {{"axis", -1}});
        auto ShapeOf_165368 = makeOP<ov::op::TypeRelaxed<ov::opset1::ShapeOf>>(
            {stack_795},
            {{"type_relax", true}, {"input_data_types", {}}, {"output_data_types", {ov::element::i32}}});
        auto flatten_Slice_811 = makeOP<ov::opset1::StridedSlice>({ShapeOf_165368, {0}, {3}, {1}},
                                                                  {{"begin_mask", {0}},
                                                                   {"end_mask", {0}},
                                                                   {"new_axis_mask", {}},
                                                                   {"shrink_axis_mask", {}},
                                                                   {"ellipsis_mask", {}}});
        auto flatten_Concat_814 = makeOP<ov::opset1::Concat>({flatten_Slice_811, {-1}}, {{"axis", 0}});
        auto flatten_Reshape_815 =
            makeOP<ov::opset1::Reshape>({stack_795, flatten_Concat_814}, {{"special_zero", true}});
        auto repeat_interleave_Sin =
            makeOP<ov::opset8::Gather>({sin_tab, repeat_interleave_index, {3}}, {{"batch_dims", 0}});
        auto mul_Multiply_816 =
            makeOP<ov::opset1::Multiply>({flatten_Reshape_815, repeat_interleave_Sin}, {{"auto_broadcast", "numpy"}});
        auto add_Add_819 = makeOP<ov::opset1::Add>({mul_Multiply_757, mul_Multiply_816}, {{"auto_broadcast", "numpy"}});
        auto slice_Slice_582 =
            makeOP<ov::opset1::StridedSlice>({input, {0, 0, 0, rotary_ndims}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
        auto cat_Concat_826 = makeOP<ov::opset1::Concat>({add_Add_819, slice_Slice_582}, {{"axis", -1}});
        auto permute_Transpose_828 = makeOP<ov::opset1::Transpose>({cat_Concat_826, {0, 2, 1, 3}});
        model = std::make_shared<ov::Model>(ov::OutputVector{permute_Transpose_828},
                                            ov::ParameterVector{input, gather_sin_cos});
    }
    manager.register_pass<ov::pass::RoPEFusion>();
    {
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, num_heads, ndims});
        auto cos_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, seq_len, rotary_ndims});
        auto rope = makeOP<ov::op::internal::RoPE>({input, cos_sin, cos_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", true},
                                                    {"config.is_interleaved", true},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 0},
                                                    {"config.head_size", 0},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.cos_sin_ndims", rotary_ndims / 2},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos_sin});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Parametrized ConvertToROPE_chatGLM tests to check both unpack->output(0) and unpack->output(1)
class ConvertToROPETest : public TransformationTestsF, public ::testing::WithParamInterface<int> {};

TEST_P(ConvertToROPETest, ConvertToROPE_chatGLM) {
    disable_rt_info_check();

    const int batch = 2, seq_len = 7, num_heads = 32, ndims = 128, rotary_ndims = 64, max_pos_length = 2048;
    const int total_size_q = 4096, total_size_k = 256, total_size_v = 256;
    const int total_size = total_size_q + total_size_k + total_size_v;

    int unpack_output_idx = GetParam();

    // Build the original model
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_len, batch, total_size});
        auto seq_length = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                    ov::Shape{max_pos_length, batch, rotary_ndims / 2, 2});

        auto unpack = makeOP<ov::opset1::VariadicSplit>({input, -1, {total_size_q, total_size_k, total_size_v}});
        auto reshaped = makeOP<ov::opset1::Reshape>({unpack->output(unpack_output_idx), {0, 0, num_heads, ndims}},
                                                    {{"special_zero", true}});
        auto slice = makeOP<ov::opset1::StridedSlice>({reshaped, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims}, {1, 1, 1, 1}},
                                                      {{"begin_mask", {1, 1, 1, 0}},
                                                       {"end_mask", {1, 1, 1, 0}},
                                                       {"new_axis_mask", {}},
                                                       {"shrink_axis_mask", {}},
                                                       {"ellipsis_mask", {}}});

        auto shape_concat =
            makeOP<ov::opset1::Concat>({seq_length, {-1}, {num_heads}, {rotary_ndims / 2}, {2}}, {{"axis", 0}});
        auto reshaped_slice = makeOP<ov::opset1::Reshape>({slice, shape_concat}, {{"special_zero", false}});

        auto gather_even = makeOP<ov::opset8::Gather>({reshaped_slice, 0, -1}, {{"batch_dims", 0}});
        auto gather_odd = makeOP<ov::opset8::Gather>({reshaped_slice, 1, -1}, {{"batch_dims", 0}});

        auto cache_slice = makeOP<ov::opset1::StridedSlice>({cos_sin_cache, {0}, seq_length, {1}},
                                                            {{"begin_mask", {0}},
                                                             {"end_mask", {0}},
                                                             {"new_axis_mask", {}},
                                                             {"shrink_axis_mask", {}},
                                                             {"ellipsis_mask", {}}});
        auto cache_shape = makeOP<ov::opset1::Concat>({seq_length, {-1}, {1}, {rotary_ndims / 2}, {2}}, {{"axis", 0}});
        auto cache_reshaped = makeOP<ov::opset1::Reshape>({cache_slice, cache_shape}, {{"special_zero", false}});

        auto gather_cos = makeOP<ov::opset8::Gather>({cache_reshaped, 0, -1}, {{"batch_dims", 0}});
        auto gather_sin = makeOP<ov::opset8::Gather>({cache_reshaped, 1, -1}, {{"batch_dims", 0}});

        auto mul_even_cos = makeOP<ov::opset1::Multiply>({gather_even, gather_cos}, {{"auto_broadcast", "numpy"}});
        auto mul_odd_sin = makeOP<ov::opset1::Multiply>({gather_odd, gather_sin}, {{"auto_broadcast", "numpy"}});
        auto neg_odd_sin = makeOP<ov::opset1::Multiply>({mul_odd_sin, -1.0f}, {{"auto_broadcast", "numpy"}});
        auto add_even = makeOP<ov::opset1::Add>({mul_even_cos, neg_odd_sin}, {{"auto_broadcast", "numpy"}});

        auto unsq_even = makeOP<ov::opset1::Unsqueeze>({add_even, -1});
        auto mul_odd_cos = makeOP<ov::opset1::Multiply>({gather_odd, gather_cos}, {{"auto_broadcast", "numpy"}});
        auto mul_even_sin = makeOP<ov::opset1::Multiply>({gather_even, gather_sin}, {{"auto_broadcast", "numpy"}});
        auto add_odd = makeOP<ov::opset1::Add>({mul_odd_cos, mul_even_sin}, {{"auto_broadcast", "numpy"}});
        auto unsq_odd = makeOP<ov::opset1::Unsqueeze>({add_odd, -1});

        auto stack = makeOP<ov::opset1::Concat>({unsq_even, unsq_odd}, {{"axis", -1}});
        auto shapeof = makeOP<ov::op::TypeRelaxed<ov::opset1::ShapeOf>>(
            {stack},
            {{"type_relax", true}, {"input_data_types", {}}, {"output_data_types", {ov::element::i32}}});
        auto flatten_shape = makeOP<ov::opset1::StridedSlice>({shapeof, {0}, {3}, {1}},
                                                              {{"begin_mask", {0}},
                                                               {"end_mask", {0}},
                                                               {"new_axis_mask", {}},
                                                               {"shrink_axis_mask", {}},
                                                               {"ellipsis_mask", {}}});
        auto flatten_concat = makeOP<ov::opset1::Concat>({flatten_shape, {-1}}, {{"axis", 0}});
        auto flatten = makeOP<ov::opset1::Reshape>({stack, flatten_concat}, {{"special_zero", true}});

        auto slice_rest =
            makeOP<ov::opset1::StridedSlice>({reshaped, {0, 0, 0, rotary_ndims}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
        auto concat = makeOP<ov::opset1::Concat>({flatten, slice_rest}, {{"axis", -1}});

        model = std::make_shared<ov::Model>(ov::OutputVector{concat},
                                            ov::ParameterVector{input, seq_length, cos_sin_cache});
    }

    manager.register_pass<ov::pass::RoPEFusion>();

    // Build the reference model
    {
        int slice_start = 0, slice_stop = 0;
        if (unpack_output_idx == 0) {
            slice_stop = total_size_q;
        } else {
            slice_start = total_size_q;
            slice_stop = slice_start + total_size_k;
        }

        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_len, batch, total_size});
        auto seq_length = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                    ov::Shape{max_pos_length, batch, rotary_ndims / 2, 2});
        auto rope = makeOP<ov::op::internal::RoPE>({input, cos_sin_cache, cos_sin_cache},
                                                   {{"config.slice_start", slice_start},
                                                    {"config.slice_stop", slice_stop},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, seq_length, cos_sin_cache});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_P(ConvertToROPETest, ConvertToROPE_chatGLM_Slice) {
    disable_rt_info_check();

    const int batch = 2, seq_len = 7, num_heads = 32, ndims = 128, rotary_ndims = 64, max_pos_length = 2048;
    const int total_size_q = 4096, total_size_k = 256, total_size_v = 256;
    const int total_size = total_size_q + total_size_k + total_size_v;
    const int unpack_output_idx = GetParam();

    // Build original model
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_len, batch, total_size});
        auto seq_length = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                    ov::Shape{max_pos_length, batch, rotary_ndims / 2, 2});

        auto unpack = makeOP<ov::opset1::VariadicSplit>({input, -1, {total_size_q, total_size_k, total_size_v}});
        auto reshaped = makeOP<ov::opset1::Reshape>({unpack->output(unpack_output_idx), {0, 0, num_heads, ndims}},
                                                    {{"special_zero", true}});
        auto split = makeOP<ov::opset1::VariadicSplit>({reshaped, 3, {rotary_ndims, -1}});
        auto rope_part = makeOP<ov::opset1::Reshape>({split->output(0), {0, 0, num_heads, rotary_ndims / 2, 2}},
                                                     {{"special_zero", true}});
        auto x_even = makeOP<ov::opset8::Gather>({rope_part, 0, -1}, {{"batch_dims", 0}});
        auto x_odd = makeOP<ov::opset8::Gather>({rope_part, 1, -1}, {{"batch_dims", 0}});

        auto cache_slice = makeOP<ov::opset8::Slice>({cos_sin_cache, {0}, seq_length, {1}, {0}});
        auto cache_shape = makeOP<ov::opset1::Concat>({seq_length, {-1}, {1}, {rotary_ndims / 2}, {2}}, {{"axis", 0}});
        auto cache_reshaped = makeOP<ov::opset1::Reshape>({cache_slice, cache_shape}, {{"special_zero", false}});
        auto cos_tab = makeOP<ov::opset8::Gather>({cache_reshaped, 0, -1}, {{"batch_dims", 0}});
        auto sin_tab = makeOP<ov::opset8::Gather>({cache_reshaped, 1, -1}, {{"batch_dims", 0}});

        auto even_cos = makeOP<ov::opset1::Multiply>({x_even, cos_tab}, {{"auto_broadcast", "numpy"}});
        auto odd_sin = makeOP<ov::opset1::Multiply>({x_odd, sin_tab}, {{"auto_broadcast", "numpy"}});
        auto neg_odd_sin = makeOP<ov::opset1::Multiply>({odd_sin, -1.0f}, {{"auto_broadcast", "numpy"}});
        auto add_even = makeOP<ov::opset1::Add>({even_cos, neg_odd_sin}, {{"auto_broadcast", "numpy"}});
        auto unsq_even = makeOP<ov::opset1::Unsqueeze>({add_even, -1});

        auto odd_cos = makeOP<ov::opset1::Multiply>({x_odd, cos_tab}, {{"auto_broadcast", "numpy"}});
        auto even_sin = makeOP<ov::opset1::Multiply>({x_even, sin_tab}, {{"auto_broadcast", "numpy"}});
        auto add_odd = makeOP<ov::opset1::Add>({odd_cos, even_sin}, {{"auto_broadcast", "numpy"}});
        auto unsq_odd = makeOP<ov::opset1::Unsqueeze>({add_odd, -1});

        auto stack = makeOP<ov::opset1::Concat>({unsq_even, unsq_odd}, {{"axis", -1}});
        auto flatten = makeOP<ov::opset1::Reshape>({stack, {0, 0, num_heads, rotary_ndims}}, {{"special_zero", true}});
        auto concat = makeOP<ov::opset1::Concat>({flatten, split->output(1)}, {{"axis", -1}});

        model = std::make_shared<ov::Model>(ov::OutputVector{concat},
                                            ov::ParameterVector{input, seq_length, cos_sin_cache});
    }

    manager.register_pass<ov::pass::RoPEFusion>();

    // Build reference model
    {
        int slice_start = 0, slice_stop = 0;
        if (unpack_output_idx == 0) {
            slice_stop = total_size_q;
        } else {
            slice_start = total_size_q;
            slice_stop = slice_start + total_size_k;
        }

        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_len, batch, total_size});
        auto seq_length = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{1});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                    ov::Shape{max_pos_length, batch, rotary_ndims / 2, 2});
        auto rope = makeOP<ov::op::internal::RoPE>({input, cos_sin_cache, cos_sin_cache},
                                                   {{"config.slice_start", slice_start},
                                                    {"config.slice_stop", slice_stop},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, seq_length, cos_sin_cache});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(TransformationTestsF, ConvertToROPETest, ::testing::ValuesIn({0, 1}));

class ConvertToROPETestGPTNEOX_3D : public TransformationTestsF, public ::testing::WithParamInterface<std::string> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::string>& obj) {
        const auto& split_op_type = obj.param;
        std::ostringstream result;
        result << "split_op_type=" << split_op_type;
        return result.str();
    }
};
TEST_P(ConvertToROPETestGPTNEOX_3D, ConvertToROPE_qwen) {
    disable_rt_info_check();
    const int seq_len = 16;
    const int num_heads = 32;
    const int rotary_ndims = 80;
    const std::string split_op_type = GetParam();
    model = buildROPE_GPTNEOX_3D(seq_len, num_heads, rotary_ndims, split_op_type);
    ASSERT_TRUE(model != nullptr);
    manager.register_pass<ov::pass::RoPEFusionGPTNEOX>(3);
    {
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_len, num_heads, rotary_ndims});
        auto param_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_len, 1, rotary_ndims});
        auto param_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{seq_len, 1, rotary_ndims});
        auto rope = makeOP<ov::op::internal::RoPE>({input, param_cos, param_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", true},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 0},
                                                    {"config.head_size", 0},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, param_cos, param_sin});
    }
}

const std::vector<std::string> vit_param = {"VariadicSplit", "Slice", "StridedSlice"};
INSTANTIATE_TEST_SUITE_P(TransformationTestsF,
                         ConvertToROPETestGPTNEOX_3D,
                         ::testing::ValuesIn(vit_param),
                         ConvertToROPETestGPTNEOX_3D::getTestCaseName);

TEST_F(TransformationTestsF, ConvertToROPE_GPTJ_Slice) {
    disable_rt_info_check();
    using namespace ov;

    const int batch = 2;
    const int seq_len = 7;
    const int num_heads = 16;
    const int ndims = 256;
    const int rotary_ndims = 64;
    {
        std::vector<int32_t> rpi_idx(rotary_ndims);
        for (int i = 0, index = 0; i < rotary_ndims; i += 2, index++) {
            rpi_idx[i] = index;
            rpi_idx[i + 1] = index;
        }
        auto repeat_interleave_index = makeConst(ov::element::i32, ov::Shape({rotary_ndims}), rpi_idx);

        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, num_heads, ndims});
        auto gather_sin_cos =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, seq_len, rotary_ndims});

        auto ListUnpack_VariadicSplit = makeOP<opset1::VariadicSplit>({gather_sin_cos, -1, {rotary_ndims / 2, -1}});
        auto sin_tab = makeOP<opset1::Unsqueeze>({ListUnpack_VariadicSplit->output(0), 2});
        auto cos_tab = makeOP<opset1::Unsqueeze>({ListUnpack_VariadicSplit->output(1), 2});

        auto repeat_interleave_Sin =
            makeOP<opset8::Gather>({sin_tab, repeat_interleave_index, {3}}, {{"batch_dims", 0}});
        auto repeat_interleave_Cos =
            makeOP<opset8::Gather>({cos_tab, repeat_interleave_index, {3}}, {{"batch_dims", 0}});

        auto VariadicSplit_39740 = makeOP<opset1::VariadicSplit>({input, 3, {rotary_ndims, -1}});

        auto mul_Multiply = makeOP<opset1::Multiply>({VariadicSplit_39740->output(0), repeat_interleave_Cos},
                                                     {{"auto_broadcast", "numpy"}});
        auto slice_Slice_10 = makeOP<opset8::Slice>({VariadicSplit_39740->output(0), {1}, {INT_MAX}, {2}, {3}});
        auto Constant_134252 = makeConst(element::f32,
                                         ov::Shape({
                                             1,
                                             1,
                                             1,
                                             1,
                                         }),
                                         {-1.000000f});

        auto neg_Multiply = makeOP<opset1::Multiply>({slice_Slice_10, Constant_134252}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_47361 = makeOP<opset1::Unsqueeze>({neg_Multiply, -1});
        auto slice_Slice_14 = makeOP<opset8::Slice>({VariadicSplit_39740->output(0), {0}, {INT_MAX}, {2}, {3}});
        auto Unsqueeze_47362 = makeOP<opset1::Unsqueeze>({slice_Slice_14, -1});
        auto stack = makeOP<opset1::Concat>({Unsqueeze_47361, Unsqueeze_47362}, {{"axis", -1}});
        auto flatten_Reshape = makeOP<opset1::Reshape>({stack, {0, 0, 16, rotary_ndims}}, {{"special_zero", true}});
        auto mul_Multiply_1 =
            makeOP<opset1::Multiply>({flatten_Reshape, repeat_interleave_Sin}, {{"auto_broadcast", "numpy"}});
        auto add_Add = makeOP<opset1::Add>({mul_Multiply, mul_Multiply_1}, {{"auto_broadcast", "numpy"}});
        auto cat_Concat = makeOP<opset1::Concat>({add_Add, VariadicSplit_39740->output(1)}, {{"axis", -1}});
        auto permute_Transpose = makeOP<opset1::Transpose>({cat_Concat, {0, 2, 1, 3}});

        model = std::make_shared<ov::Model>(ov::OutputVector{permute_Transpose},
                                            ov::ParameterVector{input, gather_sin_cos});
    }
    manager.register_pass<ov::pass::RoPEFusion>();
    {
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, num_heads, ndims});
        auto cos_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, seq_len, rotary_ndims});
        auto rope = makeOP<ov::op::internal::RoPE>({input, cos_sin, cos_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", true},
                                                    {"config.is_interleaved", true},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 0},
                                                    {"config.head_size", 0},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.cos_sin_ndims", rotary_ndims / 2},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos_sin});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLM_2d_rope) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_len = 7;
    const int num_heads = 32;
    const int ndims = 128;
    const int rotary_ndims = 64;
    const int max_pos_length = 2048;
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, seq_len, 4608});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                    ov::PartialShape{max_pos_length, (rotary_ndims / 2), 2});
        auto position_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::PartialShape{batch, seq_len});

        auto __module_transformer_index_67_Gather =
            makeOP<ov::opset8::Gather>({cos_sin_cache, position_ids, 0}, {{"batch_dims", 0}});

        auto ListUnpack_321 = makeOP<ov::opset1::VariadicSplit>({input, -1, {4096, 256, 256}});
        auto view_Reshape = makeOP<ov::opset1::Reshape>({ListUnpack_321->output(0), {0, 0, num_heads, ndims}},
                                                        {{"special_zero", true}});

        auto permute_Transpose = makeOP<ov::opset1::Transpose>({view_Reshape, {0, 2, 1, 3}}, {});

        auto slice_Slice_357 =
            makeOP<ov::opset1::StridedSlice>({permute_Transpose, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});

        auto aten_view_Reshape_1 =
            makeOP<ov::opset1::Reshape>({ListUnpack_321->output(1), {0, 0, 2, ndims}}, {{"special_zero", true}});
        auto aten_transpose_1 = makeOP<ov::opset8::Transpose>({aten_view_Reshape_1, {0, 2, 1, 3}});
        auto shape_of_105249 = makeOP<ov::opset8::ShapeOf>({aten_transpose_1}, {{"output_type", "i32"}});
        auto gather_105252 = makeOP<ov::opset8::Gather>({shape_of_105249, {2}, {0}}, {{"batch_dims", 0}});
        auto scatter_update_63441 = makeOP<ov::opset8::ScatterUpdate>({{0, 0}, {1}, gather_105252, {0}});
        // connected to cos_sin_cache
        auto slice_Slice_369 = makeOP<ov::opset1::StridedSlice>(
            {__module_transformer_index_67_Gather, {0, 0}, scatter_update_63441, {1, 1}},
            {{"begin_mask", {1, 0}},
             {"end_mask", {1, 0}},
             {"new_axis_mask", {}},
             {"shrink_axis_mask", {}},
             {"ellipsis_mask", {}}});
        auto list_construct_concat_1 =
            makeOP<ov::opset1::Concat>({{-1}, {1}, gather_105252, {rotary_ndims / 2}, {2}}, {{"axis", 0}});

        auto reshape_Reshape_373 =
            makeOP<ov::opset1::Reshape>({slice_Slice_357, {0, 32, 0, 32, 2}}, {{"special_zero", true}});
        auto select_Gather_384 =
            makeOP<ov::opset8::Gather>({reshape_Reshape_373, 0, -1}, {{"batch_dims", 0}});  // x_even
        auto select_Gather_381 =
            makeOP<ov::opset8::Gather>({reshape_Reshape_373, 1, -1}, {{"batch_dims", 0}});  // x_odd
        auto view_Reshape_380 =
            makeOP<ov::opset1::Reshape>({slice_Slice_369, list_construct_concat_1}, {{"special_zero", false}});
        auto select_Gather_385 = makeOP<ov::opset8::Gather>({view_Reshape_380, 0, -1}, {{"batch_dims", 0}});  // cos_tab
        auto select_Gather_382 = makeOP<ov::opset8::Gather>({view_Reshape_380, 1, -1}, {{"batch_dims", 0}});  // sin_tab

        auto mul_Multiply_386 = makeOP<ov::opset1::Multiply>({select_Gather_381, select_Gather_382},
                                                             {{"auto_broadcast", "numpy"}});  // x_odd_sin
        auto mul_Multiply_383 = makeOP<ov::opset1::Multiply>({select_Gather_384, select_Gather_385},
                                                             {{"auto_broadcast", "numpy"}});  // x_even_cos
        auto Multiply_101315 =
            makeOP<ov::opset1::Multiply>({mul_Multiply_386, -1.000000f}, {{"auto_broadcast", "numpy"}});
        auto sub_Subtract_389 =
            makeOP<ov::opset1::Add>({mul_Multiply_383, Multiply_101315}, {{"auto_broadcast", "numpy"}});

        auto mul_Multiply_391 = makeOP<ov::opset1::Multiply>({select_Gather_381, select_Gather_385},
                                                             {{"auto_broadcast", "numpy"}});  // x_odd_cos
        auto mul_Multiply_393 = makeOP<ov::opset1::Multiply>({select_Gather_384, select_Gather_382},
                                                             {{"auto_broadcast", "numpy"}});  // x_even_sin
        auto add_Add_396 = makeOP<ov::opset1::Add>({mul_Multiply_391, mul_Multiply_393}, {{"auto_broadcast", "numpy"}});

        auto Unsqueeze_62716 = makeOP<ov::opset1::Unsqueeze>({sub_Subtract_389, -1}, {});
        auto Unsqueeze_62717 = makeOP<ov::opset1::Unsqueeze>({add_Add_396, -1}, {});

        auto stack_401 = makeOP<ov::opset1::Concat>({Unsqueeze_62716, Unsqueeze_62717}, {{"axis", -1}});
        auto flatten_Reshape_421 =
            makeOP<ov::opset1::Reshape>({stack_401, {0, num_heads, 0, rotary_ndims}}, {{"special_zero", true}});
        auto slice_Slice_363 = makeOP<ov::opset1::StridedSlice>(
            {permute_Transpose, {0, 0, 0, rotary_ndims}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
            {{"begin_mask", {1, 1, 1, 0}},
             {"end_mask", {1, 1, 1, 0}},
             {"new_axis_mask", {}},
             {"shrink_axis_mask", {}},
             {"ellipsis_mask", {}}});
        auto cat_Concat_425 = makeOP<ov::opset1::Concat>({flatten_Reshape_421, slice_Slice_363}, {{"axis", -1}});
        model = std::make_shared<ov::Model>(ov::OutputVector{cat_Concat_425},
                                            ov::ParameterVector{input, cos_sin_cache, position_ids});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, 4608});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{max_pos_length, (rotary_ndims / 2), 2});
        auto position_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::PartialShape{batch, seq_len});
        auto gather_cos_sin = makeOP<ov::opset8::Gather>({cos_sin_cache, position_ids, 0}, {{"batch_dims", 0}});
        auto rope = makeOP<ov::op::internal::RoPE>({input, gather_cos_sin, gather_cos_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 4096},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", true},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope},
                                                ov::ParameterVector{input, cos_sin_cache, position_ids});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLM_nano_2d_rope) {
    disable_rt_info_check();
    const int batch = 2;
    const int seq_len = 7;
    const int num_heads = 16;
    const int ndims = 128;
    const int rotary_ndims = 128;
    const int max_pos_length = 2048;
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, seq_len, 3072});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                    ov::PartialShape{max_pos_length, (rotary_ndims / 2), 2});
        auto position_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::PartialShape{batch, seq_len});

        auto __module_transformer_index_67_Gather =
            makeOP<ov::opset8::Gather>({cos_sin_cache, position_ids, 0}, {{"batch_dims", 0}});

        auto ListUnpack_321 = makeOP<ov::opset1::VariadicSplit>({input, -1, {2048, 512, 512}});
        auto view_Reshape = makeOP<ov::opset1::Reshape>({ListUnpack_321->output(0), {0, 0, num_heads, ndims}},
                                                        {{"special_zero", true}});

        auto permute_Transpose = makeOP<ov::opset1::Transpose>({view_Reshape, {0, 2, 1, 3}}, {});

        auto slice_Slice_357 =
            makeOP<ov::opset1::StridedSlice>({permute_Transpose, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});

        auto aten_view_Reshape_1 =
            makeOP<ov::opset1::Reshape>({ListUnpack_321->output(1), {0, 0, 2, ndims}}, {{"special_zero", true}});
        auto aten_transpose_1 = makeOP<ov::opset8::Transpose>({aten_view_Reshape_1, {0, 2, 1, 3}});
        auto shape_of_105249 = makeOP<ov::opset8::ShapeOf>({aten_transpose_1}, {{"output_type", "i32"}});
        auto gather_105252 = makeOP<ov::opset8::Gather>({shape_of_105249, {2}, {0}}, {{"batch_dims", 0}});
        auto scatter_update_63441 = makeOP<ov::opset8::ScatterUpdate>({{0, 0}, {1}, gather_105252, {0}});
        // connected to cos_sin_cache
        auto slice_Slice_369 = makeOP<ov::opset1::StridedSlice>(
            {__module_transformer_index_67_Gather, {0, 0}, scatter_update_63441, {1, 1}},
            {{"begin_mask", {1, 0}},
             {"end_mask", {1, 0}},
             {"new_axis_mask", {}},
             {"shrink_axis_mask", {}},
             {"ellipsis_mask", {}}});
        auto list_construct_concat_1 =
            makeOP<ov::opset1::Concat>({{-1}, {1}, gather_105252, {rotary_ndims / 2}, {2}}, {{"axis", 0}});

        auto reshape_Reshape_373 =
            makeOP<ov::opset1::Reshape>({slice_Slice_357, {0, 16, 0, 64, 2}}, {{"special_zero", true}});
        auto select_Gather_384 =
            makeOP<ov::opset8::Gather>({reshape_Reshape_373, 0, -1}, {{"batch_dims", 0}});  // x_even
        auto select_Gather_381 =
            makeOP<ov::opset8::Gather>({reshape_Reshape_373, 1, -1}, {{"batch_dims", 0}});  // x_odd
        auto view_Reshape_380 =
            makeOP<ov::opset1::Reshape>({slice_Slice_369, list_construct_concat_1}, {{"special_zero", false}});
        auto select_Gather_385 = makeOP<ov::opset8::Gather>({view_Reshape_380, 0, -1}, {{"batch_dims", 0}});  // cos_tab
        auto select_Gather_382 = makeOP<ov::opset8::Gather>({view_Reshape_380, 1, -1}, {{"batch_dims", 0}});  // sin_tab

        auto mul_Multiply_386 = makeOP<ov::opset1::Multiply>({select_Gather_381, select_Gather_382},
                                                             {{"auto_broadcast", "numpy"}});  // x_odd_sin
        auto mul_Multiply_383 = makeOP<ov::opset1::Multiply>({select_Gather_384, select_Gather_385},
                                                             {{"auto_broadcast", "numpy"}});  // x_even_cos
        auto Multiply_101315 =
            makeOP<ov::opset1::Multiply>({mul_Multiply_386, -1.000000f}, {{"auto_broadcast", "numpy"}});
        auto sub_Subtract_389 =
            makeOP<ov::opset1::Add>({mul_Multiply_383, Multiply_101315}, {{"auto_broadcast", "numpy"}});

        auto mul_Multiply_391 = makeOP<ov::opset1::Multiply>({select_Gather_381, select_Gather_385},
                                                             {{"auto_broadcast", "numpy"}});  // x_odd_cos
        auto mul_Multiply_393 = makeOP<ov::opset1::Multiply>({select_Gather_384, select_Gather_382},
                                                             {{"auto_broadcast", "numpy"}});  // x_even_sin
        auto add_Add_396 = makeOP<ov::opset1::Add>({mul_Multiply_391, mul_Multiply_393}, {{"auto_broadcast", "numpy"}});

        auto Unsqueeze_62716 = makeOP<ov::opset1::Unsqueeze>({sub_Subtract_389, -1}, {});
        auto Unsqueeze_62717 = makeOP<ov::opset1::Unsqueeze>({add_Add_396, -1}, {});

        auto stack_401 = makeOP<ov::opset1::Concat>({Unsqueeze_62716, Unsqueeze_62717}, {{"axis", -1}});
        auto flatten_Reshape_421 =
            makeOP<ov::opset1::Reshape>({stack_401, {0, num_heads, 0, rotary_ndims}}, {{"special_zero", true}});
        model = std::make_shared<ov::Model>(ov::OutputVector{flatten_Reshape_421},
                                            ov::ParameterVector{input, cos_sin_cache, position_ids});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{batch, seq_len, 3072});
        auto cos_sin_cache =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{max_pos_length, (rotary_ndims / 2), 2});
        auto position_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::PartialShape{batch, seq_len});
        auto gather_cos_sin = makeOP<ov::opset8::Gather>({cos_sin_cache, position_ids, 0}, {{"batch_dims", 0}});
        auto rope = makeOP<ov::op::internal::RoPE>({input, gather_cos_sin, gather_cos_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 2048},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", true},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope},
                                                ov::ParameterVector{input, cos_sin_cache, position_ids});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLMHF_2d_rope_GatherND_CPU) {
    disable_rt_info_check();
    const int seq_len = 7;
    const int num_heads = 32;
    const int ndims = 128;
    const int rotary_ndims = 64;
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{seq_len, 1, 4096});
        auto Reshape = makeOP<ov::op::v1::Reshape>({input, {-1, 32, 1, 128}}, {{"special_zero", false}});
        auto VariadicSplit = makeOP<ov::op::v1::VariadicSplit>({Reshape, 3, {64, 64}});

        auto sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto Transpose = makeOP<ov::op::v1::Transpose>({sin, {3, 1, 2, 0}});
        auto Reshape0 = makeOP<ov::op::v1::Reshape>({Transpose, {32, 1, 1, 1, -1}}, {{"special_zero", false}});
        auto Param = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 1, 1, seq_len});
        auto Multiply = makeOP<ov::op::v1::Multiply>({Reshape0, Param}, {{"auto_broadcast", "numpy"}});
        auto Constant = makeConst(ov::element::i32, ov::Shape({64, 2}), MOCK_VALUE);
        auto GatherND = makeOP<ov::op::v8::GatherND>({Multiply, Constant}, {{"batch_dims", 0}});
        auto Transpose0 = makeOP<ov::op::v1::Transpose>({GatherND, {3, 1, 2, 0}});

        auto cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto Transpose1 = makeOP<ov::op::v1::Transpose>({cos, {3, 1, 2, 0}});
        auto Reshape1 = makeOP<ov::op::v1::Reshape>({Transpose1, {32, 1, 1, 1, -1}}, {{"special_zero", false}});
        auto Param1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 1, 1, seq_len});
        auto Multiply0 = makeOP<ov::op::v1::Multiply>({Reshape1, Param1}, {{"auto_broadcast", "numpy"}});
        auto GatherND0 = makeOP<ov::op::v8::GatherND>({Multiply0, Constant}, {{"batch_dims", 0}});
        auto Transpose2 = makeOP<ov::op::v1::Transpose>({GatherND0, {3, 1, 2, 0}});

        auto Slice = makeOP<ov::op::v8::Slice>({VariadicSplit->output(0), {1}, {INT_MAX}, {2}, {3}});
        auto Constant0 = makeConst(ov::element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto Multiply1 = makeOP<ov::op::v1::Multiply>({Slice, Constant0}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze = makeOP<ov::op::v1::Reshape>({Multiply1, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto Slice0 = makeOP<ov::op::v8::Slice>({VariadicSplit->output(0), {0}, {INT_MAX}, {2}, {3}});
        auto Unsqueeze0 = makeOP<ov::op::v1::Reshape>({Slice0, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto Concat = makeOP<ov::op::v0::Concat>({Unsqueeze, Unsqueeze0}, {{"axis", -1}});
        auto Reshape2 = makeOP<ov::op::v1::Reshape>({Concat, {0, 32, 0, 64}}, {{"special_zero", true}});

        auto Multiply2 = makeOP<ov::op::v1::Multiply>({Reshape2, Transpose2}, {{"auto_broadcast", "numpy"}});

        auto Multiply3 =
            makeOP<ov::op::v1::Multiply>({VariadicSplit->output(0), Transpose0}, {{"auto_broadcast", "numpy"}});
        auto Add = makeOP<ov::op::v1::Add>({Multiply3, Multiply2}, {{"auto_broadcast", "numpy"}});
        auto Concat0 = makeOP<ov::op::v0::Concat>({Add, VariadicSplit->output(1)}, {{"axis", -1}});

        model =
            std::make_shared<ov::Model>(ov::OutputVector{Concat0}, ov::ParameterVector{input, cos, sin, Param, Param1});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{seq_len, 1, 4096});
        auto cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto rope = makeOP<ov::op::internal::RoPE>({input, cos, sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", true},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLMHF_2d_rope_GatherND_GPU) {
    disable_rt_info_check();
    const int seq_len = 7;
    const int num_heads = 32;
    const int ndims = 128;
    const int rotary_ndims = 64;
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{seq_len, 1, 4096});
        auto Reshape = makeOP<ov::op::v1::Reshape>({input, {-1, 32, 1, 128}}, {{"special_zero", false}});
        auto strided_slice = makeOP<v1::StridedSlice>({Reshape, {0, 0, 0, 0}, {0, 0, 0, 64}, {1, 1, 1, 1}},
                                                      {{"begin_mask", {1, 1, 1, 0}},
                                                       {"end_mask", {1, 1, 1, 0}},
                                                       {"new_axis_mask", {}},
                                                       {"shrink_axis_mask", {}},
                                                       {"ellipsis_mask", {}}});

        auto sin = std::make_shared<ov::opset1::Parameter>(ov::element::f16,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto TransposeSin = makeOP<ov::op::v1::Transpose>({sin, {3, 1, 2, 0}});
        auto ReshapeSin = makeOP<ov::op::v1::Reshape>({TransposeSin, {32, 1, 1, 1, -1}}, {{"special_zero", false}});
        auto BroadcastSinParam = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{5});
        auto BroadcastSin = makeOP<ov::op::v3::Broadcast>({ReshapeSin, BroadcastSinParam}, {{"mode", "bidirectional"}});
        auto GatherNDSinConstant = makeConst(ov::element::i32, ov::Shape({64, 2}), MOCK_VALUE);
        auto GatherNDSin = makeOP<ov::op::v8::GatherND>({BroadcastSin, GatherNDSinConstant}, {{"batch_dims", 0}});
        auto TransposeSin0 = makeOP<ov::op::v1::Transpose>({GatherNDSin, {3, 1, 2, 0}});

        auto cos = std::make_shared<ov::opset1::Parameter>(ov::element::f16,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto TransposeCos = makeOP<ov::op::v1::Transpose>({cos, {3, 1, 2, 0}});
        auto ReshapeCos = makeOP<ov::op::v1::Reshape>({TransposeCos, {32, 1, 1, 1, -1}}, {{"special_zero", false}});
        auto BroadcastCosParam = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{5});
        auto BroadcastCos = makeOP<ov::op::v3::Broadcast>({ReshapeCos, BroadcastCosParam}, {{"mode", "bidirectional"}});
        auto GatherNDCosConstant = makeConst(ov::element::i32, ov::Shape({64, 2}), MOCK_VALUE);
        auto GatherNDCos = makeOP<ov::op::v8::GatherND>({BroadcastCos, GatherNDCosConstant}, {{"batch_dims", 0}});
        auto TransposeCos0 = makeOP<ov::op::v1::Transpose>({GatherNDCos, {3, 1, 2, 0}});

        auto Strided_slice0 = makeOP<v1::StridedSlice>({strided_slice, {0, 0, 0, 1}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                                       {{"begin_mask", {1, 1, 1, 0}},
                                                        {"end_mask", {1, 1, 1, 0}},
                                                        {"new_axis_mask", {}},
                                                        {"shrink_axis_mask", {}},
                                                        {"ellipsis_mask", {}}});
        auto Constant_75741 = makeConst(ov::element::f16,
                                        ov::Shape({
                                            1,
                                            1,
                                            1,
                                            1,
                                        }),
                                        {-1});
        auto Neg_multiply = makeOP<v1::Multiply>({Strided_slice0, Constant_75741}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze = makeOP<v1::Reshape>({Neg_multiply, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto Strided_slice1 = makeOP<v1::StridedSlice>({strided_slice, {0, 0, 0, 0}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                                       {{"begin_mask", {1, 1, 1, 0}},
                                                        {"end_mask", {1, 1, 1, 0}},
                                                        {"new_axis_mask", {}},
                                                        {"shrink_axis_mask", {}},
                                                        {"ellipsis_mask", {}}});
        auto Unsqueeze1 = makeOP<ov::op::v1::Reshape>({Strided_slice1, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto Stack_reshape = makeOP<ov::op::v0::Concat>({Unsqueeze, Unsqueeze1}, {{"axis", -1}});
        auto Flatten_reshape = makeOP<ov::op::v1::Reshape>({Stack_reshape, {0, 32, 0, 64}}, {{"special_zero", true}});
        auto Multiply1 = makeOP<ov::op::v1::Multiply>({Flatten_reshape, TransposeSin0}, {{"auto_broadcast", "numpy"}});

        auto Multiply2 = makeOP<ov::op::v1::Multiply>({strided_slice, TransposeCos0}, {{"auto_broadcast", "numpy"}});
        auto Add = makeOP<ov::op::v1::Add>({Multiply2, Multiply1}, {{"auto_broadcast", "numpy"}});

        auto Strided_slice2 = makeOP<v1::StridedSlice>({Reshape, {0, 0, 0, 64}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                                       {{"begin_mask", {1, 1, 1, 0}},
                                                        {"end_mask", {1, 1, 1, 0}},
                                                        {"new_axis_mask", {}},
                                                        {"shrink_axis_mask", {}},
                                                        {"ellipsis_mask", {}}});
        auto Concat = makeOP<v0::Concat>({Add, Strided_slice2}, {{"axis", -1}});
        model = std::make_shared<ov::Model>(ov::OutputVector{Concat},
                                            ov::ParameterVector{input, cos, sin, BroadcastSinParam, BroadcastCosParam});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{seq_len, 1, 4096});
        auto cos = std::make_shared<ov::opset1::Parameter>(ov::element::f16,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto sin = std::make_shared<ov::opset1::Parameter>(ov::element::f16,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto rope = makeOP<ov::op::internal::RoPE>({input, cos, sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", true},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLMHF_2d_rope) {
    disable_rt_info_check();
    const int seq_len = 7;
    const int num_heads = 32;
    const int ndims = 128;
    const int rotary_ndims = 64;
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{seq_len, 1, 4096});
        auto cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});

        auto transpose = makeOP<ov::opset1::Reshape>({input, {-1, num_heads, 1, ndims}}, {{"special_zero", false}});
        auto slice_1 =
            makeOP<ov::opset1::StridedSlice>({transpose, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});

        std::vector<int32_t> rpi_idx(rotary_ndims);
        for (int i = 0, index = 0; i < rotary_ndims; i += 2, index++) {
            rpi_idx[i] = index;
            rpi_idx[i + 1] = index;
        }
        auto repeat_interleave_index = makeConst(ov::element::i32, ov::Shape({rotary_ndims}), rpi_idx);
        auto repeat_interleave_cos =
            makeOP<ov::opset8::Gather>({cos, repeat_interleave_index, -1}, {{"batch_dims", 0}});
        auto repeat_interleave_sin =
            makeOP<ov::opset8::Gather>({cos, repeat_interleave_index, -1}, {{"batch_dims", 0}});

        auto multiply = makeOP<ov::opset1::Multiply>({slice_1, repeat_interleave_cos}, {{"auto_broadcast", "numpy"}});
        auto slice_2 = makeOP<ov::opset1::StridedSlice>({slice_1, {0, 0, 0, 1}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                                        {{"begin_mask", {1, 1, 1, 0}},
                                                         {"end_mask", {1, 1, 1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
        auto neg = makeOP<ov::opset1::Multiply>({slice_2, -1.000000f}, {{"auto_broadcast", "numpy"}});
        auto unsqueeze_1 =
            makeOP<ov::opset1::Reshape>({neg, {-1, num_heads, 1, (rotary_ndims / 2), 1}}, {{"special_zero", false}});
        auto slice_3 = makeOP<ov::opset1::StridedSlice>({slice_1, {0, 0, 0, 0}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                                        {{"begin_mask", {1, 1, 1, 0}},
                                                         {"end_mask", {1, 1, 1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
        auto unsqueeze_2 = makeOP<ov::opset1::Reshape>({slice_3, {-1, num_heads, 1, (rotary_ndims / 2), 1}},
                                                       {{"special_zero", false}});
        auto stack = makeOP<ov::opset1::Concat>({unsqueeze_1, unsqueeze_2}, {{"axis", -1}});
        auto flatten = makeOP<ov::opset1::Reshape>({stack, {0, num_heads, 0, rotary_ndims}}, {{"special_zero", true}});
        auto multiply_1 = makeOP<ov::opset1::Multiply>({flatten, repeat_interleave_sin}, {{"auto_broadcast", "numpy"}});
        auto add = makeOP<ov::opset1::Add>({multiply, multiply_1}, {{"auto_broadcast", "numpy"}});

        auto slice_5 =
            makeOP<ov::opset1::StridedSlice>({transpose, {0, 0, 0, rotary_ndims}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
        auto concat = makeOP<ov::opset1::Concat>({add, slice_5}, {{"axis", -1}});
        model = std::make_shared<ov::Model>(ov::OutputVector{concat}, ov::ParameterVector{input, cos, sin});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{seq_len, 1, 4096});
        auto cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                           ov::PartialShape{seq_len, 1, 1, (rotary_ndims / 2)});
        auto rope = makeOP<ov::op::internal::RoPE>({input, cos, sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", true},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertToROPE_Flux_mul) {
    disable_rt_info_check();
    const int batch = 2;
    const int num_heads = 32;
    const int ndims = 128;
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, num_heads, -1, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});

        auto x1_shape = makeConst(ov::element::i64, ov::Shape({5}), {0, num_heads, 0, -1, 2});
        auto x1 = std::make_shared<v1::Reshape>(x, x1_shape, true);

        auto split_axis = makeConst(ov::element::i64, ov::Shape(), {-1});
        auto split = std::make_shared<v1::Split>(x1, split_axis, 2);

        auto minus_one = makeConst(ov::element::f32, ov::Shape({}), {-1.0f});
        auto x1_1_neg = std::make_shared<v1::Multiply>(split->output(1), minus_one);

        auto x2 = std::make_shared<v0::Concat>(ov::OutputVector{x1_1_neg->output(0), split->output(0)}, -1);

        auto x3_shape = makeConst(ov::element::i64, ov::Shape({4}), {0, num_heads, 0, ndims});
        auto x3 = std::make_shared<v1::Reshape>(x2, x3_shape, true);

        auto y1 = std::make_shared<v1::Multiply>(x, t_cos);
        auto y2 = std::make_shared<v1::Multiply>(x3, t_sin);
        auto y = std::make_shared<v1::Add>(y1, y2);

        model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x, t_cos, t_sin});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, num_heads, -1, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        ov::op::internal::RoPE::Config config;
        config.is_interleaved = true;
        config.rotary_ndims = ndims;
        config.head_cnt = num_heads;
        config.head_size = ndims;
        config.cos_sin_ndims = ndims;
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{x, t_cos, t_sin}, config);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, t_cos, t_sin});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertToROPE_Flux_squeeze_mul_unsqueeze) {
    disable_rt_info_check();
    const int batch = 2;
    const int num_heads = 32;
    const int ndims = 128;
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, num_heads, -1, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});

        auto x1_shape = makeConst(ov::element::i64, ov::Shape({5}), {0, num_heads, 0, -1, 2});
        auto x1 = std::make_shared<v1::Reshape>(x, x1_shape, true);

        auto split_axis = makeConst(ov::element::i64, ov::Shape(), {-1});
        auto split = std::make_shared<v1::Split>(x1, split_axis, 2);

        auto squeeze_axis = makeConst(ov::element::i32, ov::Shape({}), {-1});
        auto squeeze = std::make_shared<v0::Squeeze>(split->output(1), squeeze_axis);

        auto minus_one = makeConst(ov::element::f32, ov::Shape({}), {-1.0f});
        auto x1_1_neg = std::make_shared<v1::Multiply>(squeeze, minus_one);

        auto unsqueeze_axis = makeConst(ov::element::i32, ov::Shape({}), {-1});
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(x1_1_neg, unsqueeze_axis);

        auto x2 = std::make_shared<v0::Concat>(ov::OutputVector{unsqueeze->output(0), split->output(0)}, -1);

        auto x3_shape = makeConst(ov::element::i64, ov::Shape({4}), {0, num_heads, 0, ndims});
        auto x3 = std::make_shared<v1::Reshape>(x2, x3_shape, true);

        auto y1 = std::make_shared<v1::Multiply>(x, t_cos);
        auto y2 = std::make_shared<v1::Multiply>(x3, t_sin);
        auto y = std::make_shared<v1::Add>(y1, y2);

        model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x, t_cos, t_sin});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, num_heads, -1, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        ov::op::internal::RoPE::Config config;
        config.is_interleaved = true;
        config.rotary_ndims = ndims;
        config.head_cnt = num_heads;
        config.head_size = ndims;
        config.cos_sin_ndims = ndims;
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{x, t_cos, t_sin}, config);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, t_cos, t_sin});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertToROPE_Flux_mul_squeeze_unsqueeze) {
    disable_rt_info_check();
    const int batch = 2;
    const int num_heads = 32;
    const int ndims = 128;
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, num_heads, -1, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});

        auto x1_shape = makeConst(ov::element::i64, ov::Shape({5}), {0, num_heads, 0, -1, 2});
        auto x1 = std::make_shared<v1::Reshape>(x, x1_shape, true);

        auto split_axis = makeConst(ov::element::i64, ov::Shape(), {-1});
        auto split = std::make_shared<v1::Split>(x1, split_axis, 2);

        auto minus_one = makeConst(ov::element::f32, ov::Shape({}), {-1.0f});
        auto x1_1_neg = std::make_shared<v1::Multiply>(split->output(1), minus_one);

        auto squeeze_axis = makeConst(ov::element::i32, ov::Shape({}), {-1});
        auto squeeze = std::make_shared<v0::Squeeze>(x1_1_neg, squeeze_axis);

        auto unsqueeze_axis = makeConst(ov::element::i32, ov::Shape({}), {-1});
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(squeeze, unsqueeze_axis);

        auto x2 = std::make_shared<v0::Concat>(ov::OutputVector{unsqueeze->output(0), split->output(0)}, -1);

        auto x3_shape = makeConst(ov::element::i64, ov::Shape({4}), {0, num_heads, 0, ndims});
        auto x3 = std::make_shared<v1::Reshape>(x2, x3_shape, true);

        auto y1 = std::make_shared<v1::Multiply>(x, t_cos);
        auto y2 = std::make_shared<v1::Multiply>(x3, t_sin);
        auto y = std::make_shared<v1::Add>(y1, y2);

        model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x, t_cos, t_sin});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, num_heads, -1, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, ndims});
        ov::op::internal::RoPE::Config config;
        config.is_interleaved = true;
        config.rotary_ndims = ndims;
        config.head_cnt = num_heads;
        config.head_size = ndims;
        config.cos_sin_ndims = ndims;
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{x, t_cos, t_sin}, config);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, t_cos, t_sin});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// The num_heads position in converted model with diffusers==0.35.2 is changed from
// [batch, num_heads, -1, head_size] to [batch, -1, num_heads, head_size]
TEST_F(TransformationTestsF, ConvertToROPE_Flux_mul_squeeze_unsqueeze_num_heads) {
    disable_rt_info_check();
    const int batch = 2;
    const int num_heads = 32;
    const int ndims = 128;
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, -1, num_heads, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, ndims});

        auto x1_shape = makeConst(ov::element::i64, ov::Shape({5}), {0, 0, num_heads, -1, 2});
        auto x1 = std::make_shared<ov::op::v1::Reshape>(x, x1_shape, true);

        auto split_axis = makeConst(ov::element::i64, ov::Shape(), {-1});
        auto split = std::make_shared<ov::op::v1::Split>(x1, split_axis, 2);

        auto minus_one = makeConst(ov::element::f32, ov::Shape({}), {-1.0f});
        auto x1_1_neg = std::make_shared<ov::op::v1::Multiply>(split->output(1), minus_one);

        auto squeeze_axis = makeConst(ov::element::i32, ov::Shape({}), {-1});
        auto squeeze = std::make_shared<ov::op::v0::Squeeze>(x1_1_neg, squeeze_axis);

        auto unsqueeze_axis = makeConst(ov::element::i32, ov::Shape({}), {-1});
        auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(squeeze, unsqueeze_axis);

        auto x2 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{unsqueeze->output(0), split->output(0)}, -1);

        auto x3_shape = makeConst(ov::element::i64, ov::Shape({4}), {0, 0, num_heads, ndims});
        auto x3 = std::make_shared<ov::op::v1::Reshape>(x2, x3_shape, true);

        auto y1 = std::make_shared<ov::op::v1::Multiply>(x, t_cos);
        auto y2 = std::make_shared<ov::op::v1::Multiply>(x3, t_sin);
        auto y = std::make_shared<ov::op::v1::Add>(y1, y2);

        model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x, t_cos, t_sin});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto x =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, -1, num_heads, ndims});
        auto t_cos = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, ndims});
        auto t_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, ndims});
        ov::op::internal::RoPE::Config config;
        config.is_interleaved = true;
        config.rotary_ndims = ndims;
        config.head_cnt = num_heads;
        config.head_size = ndims;
        config.cos_sin_ndims = ndims;
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{x, t_cos, t_sin}, config);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, t_cos, t_sin});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

namespace {
constexpr int flux_num_heads = 32;
constexpr int flux_ndims = 128;

// The Reshape which NopElimination puts in place of a Squeeze or an Unsqueeze with this output shape
std::shared_ptr<ov::Node> makeNopEliminationReshape(const ov::Output<ov::Node>& input, const ov::PartialShape& shape) {
    std::vector<int64_t> target_shape;
    for (const auto& dim : shape) {
        target_shape.push_back(dim.is_static() ? dim.get_length() : -1);
    }
    return std::make_shared<v1::Reshape>(input,
                                         makeConst(ov::element::i64, ov::Shape({target_shape.size()}), target_shape),
                                         false);
}

// Rotary embedding of PyTorch models (unbind + stack, as in diffusers). With reshape, as NopElimination leaves it.
std::shared_ptr<ov::Node> makeFluxRotation(const ov::Output<ov::Node>& x,
                                           const ov::Output<ov::Node>& t_cos,
                                           const ov::Output<ov::Node>& t_sin,
                                           const std::vector<int>& pairs_shape = {0, flux_num_heads, 0, -1, 2},
                                           const std::vector<int>& output_shape = {0, flux_num_heads, 0, flux_ndims},
                                           int squeeze_axis = -1,
                                           bool reshape = false) {
    const auto last_axis = makeConst(ov::element::i32, ov::Shape({}), {-1});
    const auto squeeze_axis_const = makeConst(ov::element::i32, ov::Shape({}), {squeeze_axis});
    const auto minus_one = makeConst(x.get_element_type(), ov::Shape({}), {-1.0f});

    auto pairs = std::make_shared<v1::Reshape>(x, makeConst(ov::element::i64, ov::Shape({5}), pairs_shape), true);
    auto split = std::make_shared<v1::Split>(pairs, last_axis, 2);
    const auto unsqueezed_shape = split->get_output_partial_shape(1);
    auto squeezed_shape = unsqueezed_shape;
    squeezed_shape.resize(4);
    std::shared_ptr<ov::Node> squeeze = std::make_shared<v0::Squeeze>(split->output(1), squeeze_axis_const);
    if (reshape) {
        squeeze = makeNopEliminationReshape(split->output(1), squeezed_shape);
    }
    auto negated = std::make_shared<v1::Multiply>(squeeze, minus_one);
    std::shared_ptr<ov::Node> unsqueeze = std::make_shared<v0::Unsqueeze>(negated, squeeze_axis_const);
    if (reshape) {
        unsqueeze = makeNopEliminationReshape(negated, unsqueezed_shape);
    }
    auto concat = std::make_shared<v0::Concat>(ov::OutputVector{unsqueeze, split->output(0)}, -1);
    auto rotated =
        std::make_shared<v1::Reshape>(concat, makeConst(ov::element::i64, ov::Shape({4}), output_shape), true);
    return std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(x, t_cos),
                                     std::make_shared<v1::Multiply>(rotated, t_sin));
}

ov::op::internal::RoPE::Config makeFluxConfig() {
    ov::op::internal::RoPE::Config config;
    config.is_interleaved = true;
    config.rotary_ndims = flux_ndims;
    config.head_cnt = flux_num_heads;
    config.head_size = flux_ndims;
    config.cos_sin_ndims = flux_ndims;
    return config;
}

ov::ParameterVector makeFluxParameters(const ov::PartialShape& x_shape,
                                       const ov::PartialShape& cos_shape,
                                       const ov::PartialShape& sin_shape,
                                       const ov::element::Type& type = ov::element::f32) {
    return {std::make_shared<v0::Parameter>(type, x_shape),
            std::make_shared<v0::Parameter>(type, cos_shape),
            std::make_shared<v0::Parameter>(type, sin_shape)};
}
}  // namespace

// NopElimination replaces Squeeze and Unsqueeze with Reshape if at most one dimension of their output is dynamic.
// The plugins then move the Multiply by -1 above these Reshapes.
using FluxReshapeParams = std::tuple<bool,            // move_multiply_up
                                     bool,            // num_heads_first: num_heads is before seq_len
                                     ov::Dimension,   // batch
                                     ov::Dimension>;  // seq_len

class ConvertToROPEFluxReshapeTest : public TransformationTestsF, public WithParamInterface<FluxReshapeParams> {
public:
    ConvertToROPEFluxReshapeTest() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<FluxReshapeParams>& obj) {
        const auto& [move_multiply_up, num_heads_first, batch, seq_len] = obj.param;
        std::ostringstream result;
        result << (move_multiply_up ? "mul_reshape_reshape" : "reshape_mul_reshape")
               << (num_heads_first ? "_num_heads_first" : "_seq_len_first")
               << (batch.is_static() ? "" : "_dynamic_batch") << (seq_len.is_static() ? "" : "_dynamic_seq_len");
        return result.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [move_multiply_up, num_heads_first, batch, seq_len] = GetParam();
        model = getModel(num_heads_first, batch, seq_len);
        model_ref = getModelRef(num_heads_first, batch, seq_len);
        manager.register_pass<ov::pass::NopElimination>();
        if (move_multiply_up) {
            manager.register_pass<ov::pass::MoveEltwiseUpThroughDataMovScalar>(
                std::vector<ov::DiscreteTypeInfo>{v1::Reshape::get_type_info_static()});
        }
        manager.register_pass<ov::pass::RoPEFusion>(true);
    }

    static ov::ParameterVector getParameters(bool num_heads_first, const ov::Dimension& batch, ov::Dimension seq_len) {
        if (seq_len.is_dynamic()) {
            seq_len.set_symbol(std::make_shared<ov::Symbol>());
        }
        const auto x_shape = num_heads_first ? ov::PartialShape{batch, flux_num_heads, seq_len, flux_ndims}
                                             : ov::PartialShape{batch, seq_len, flux_num_heads, flux_ndims};
        const auto table_shape =
            num_heads_first ? ov::PartialShape{1, 1, seq_len, flux_ndims} : ov::PartialShape{1, seq_len, 1, flux_ndims};
        return makeFluxParameters(x_shape, table_shape, table_shape);
    }

    static std::shared_ptr<ov::Model> getModel(bool num_heads_first,
                                               const ov::Dimension& batch,
                                               const ov::Dimension& seq_len) {
        const auto params = getParameters(num_heads_first, batch, seq_len);
        auto output = num_heads_first ? makeFluxRotation(params[0], params[1], params[2])
                                      : makeFluxRotation(params[0],
                                                         params[1],
                                                         params[2],
                                                         {0, 0, flux_num_heads, -1, 2},
                                                         {0, 0, flux_num_heads, flux_ndims});
        return std::make_shared<ov::Model>(output, params);
    }

    static std::shared_ptr<ov::Model> getModelRef(bool num_heads_first,
                                                  const ov::Dimension& batch,
                                                  const ov::Dimension& seq_len) {
        const auto params = getParameters(num_heads_first, batch, seq_len);
        auto config = makeFluxConfig();
        // The matcher for num_heads in dimension 1 runs first and accepts any static dimension there.
        // This RoPE mode does not use head_cnt.
        if (!num_heads_first && seq_len.is_static()) {
            config.head_cnt = seq_len.get_length();
        }
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{params[0], params[1], params[2]}, config);
        return std::make_shared<ov::Model>(rope, params);
    }
};

TEST_P(ConvertToROPEFluxReshapeTest, Fused) {}

INSTANTIATE_TEST_SUITE_P(TransformationTestsF,
                         ConvertToROPEFluxReshapeTest,
                         Combine(Bool(), Bool(), Values(2), Values(64, ov::Dimension::dynamic())),
                         ConvertToROPEFluxReshapeTest::getTestCaseName);
INSTANTIATE_TEST_SUITE_P(TransformationTestsF_dynamic_batch,
                         ConvertToROPEFluxReshapeTest,
                         Combine(Bool(), Bool(), Values(ov::Dimension::dynamic()), Values(64)),
                         ConvertToROPEFluxReshapeTest::getTestCaseName);

using FluxElementTypeParams = std::tuple<bool,  // reshape: NopElimination replaces Squeeze and Unsqueeze
                                         ov::element::Type>;

class ConvertToROPEFluxElementTypeTest : public TransformationTestsF, public WithParamInterface<FluxElementTypeParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FluxElementTypeParams>& obj) {
        const auto& [reshape, type] = obj.param;
        return type.to_string() + (reshape ? "_reshape" : "_squeeze_unsqueeze");
    }
};

TEST_P(ConvertToROPEFluxElementTypeTest, Fused) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    const auto& [reshape, type] = GetParam();
    const ov::PartialShape x_shape{2, flux_num_heads, 64, flux_ndims};
    const ov::PartialShape table_shape{1, 1, 64, flux_ndims};
    {
        const auto params = makeFluxParameters(x_shape, table_shape, table_shape, type);
        auto output = makeFluxRotation(params[0],
                                       params[1],
                                       params[2],
                                       {0, flux_num_heads, 0, -1, 2},
                                       {0, flux_num_heads, 0, flux_ndims},
                                       -1,
                                       reshape);
        model = std::make_shared<ov::Model>(output, params);
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        const auto params = makeFluxParameters(x_shape, table_shape, table_shape, type);
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{params[0], params[1], params[2]},
                                                             makeFluxConfig());
        model_ref = std::make_shared<ov::Model>(rope, params);
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTestsF,
                         ConvertToROPEFluxElementTypeTest,
                         Combine(Bool(), Values(ov::element::f32, ov::element::f16, ov::element::bf16)),
                         ConvertToROPEFluxElementTypeTest::getTestCaseName);

struct FluxTablesParams {
    std::string name;
    ov::PartialShape x;
    ov::PartialShape cos;
    ov::PartialShape sin;
    ov::element::Type type = ov::element::f32;
    std::vector<int> pairs_shape = {0, flux_num_heads, 0, -1, 2};
    std::vector<int> output_shape = {0, flux_num_heads, 0, flux_ndims};
};

void PrintTo(const FluxTablesParams& params, std::ostream* os) {
    *os << params.name << ": " << params.type << ", x " << params.x << ", cos " << params.cos << ", sin " << params.sin
        << ", pairs " << testing::PrintToString(params.pairs_shape) << ", output "
        << testing::PrintToString(params.output_shape);
}

using FluxUnsupportedTablesParams = std::tuple<bool,  // reshape: NopElimination replaces Squeeze and Unsqueeze
                                               FluxTablesParams>;

class ConvertToROPEFluxUnsupportedTablesTest : public TransformationTestsF,
                                               public WithParamInterface<FluxUnsupportedTablesParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FluxUnsupportedTablesParams>& obj) {
        const auto& [reshape, shapes] = obj.param;
        return shapes.name + (reshape ? "_reshape" : "_squeeze_unsqueeze");
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [reshape, shapes] = GetParam();
        const auto params = makeFluxParameters(shapes.x, shapes.cos, shapes.sin, shapes.type);
        auto output =
            makeFluxRotation(params[0], params[1], params[2], shapes.pairs_shape, shapes.output_shape, -1, reshape);
        model = std::make_shared<ov::Model>(output, params);
        manager.register_pass<ov::pass::RoPEFusion>(true);
    }
};

TEST_P(ConvertToROPEFluxUnsupportedTablesTest, NotFused) {}

INSTANTIATE_TEST_SUITE_P(
    TransformationTestsF,
    ConvertToROPEFluxUnsupportedTablesTest,
    Combine(Bool(),
            Values(FluxTablesParams{"tables_expand_batch", {1, 32, 64, 128}, {2, 1, 64, 128}, {2, 1, 64, 128}},
                   FluxTablesParams{"tables_have_width_1", {2, 32, 64, 128}, {1, 1, 64, 1}, {1, 1, 64, 1}},
                   FluxTablesParams{"tables_differ", {2, 32, 64, 128}, {1, 1, 64, 128}, {1, 1, 1, 128}},
                   FluxTablesParams{"tables_differ_dynamic_seq_len", {2, 32, -1, 128}, {1, 1, -1, 128}, {1, 1, -1, 1}},
                   FluxTablesParams{"sin_has_width_1_dynamic_cos", {2, 32, 64, 128}, {1, 1, 64, -1}, {1, 1, 64, 1}})),
    ConvertToROPEFluxUnsupportedTablesTest::getTestCaseName);

// The RoPE kernels compute in floating point, on complete pairs of features
INSTANTIATE_TEST_SUITE_P(
    TransformationTestsF_features,
    ConvertToROPEFluxUnsupportedTablesTest,
    Combine(Bool(),
            Values(FluxTablesParams{"i32", {2, 32, 64, 128}, {1, 1, 64, 128}, {1, 1, 64, 128}, ov::element::i32},
                   FluxTablesParams{"odd_head_size",
                                    {2, 32, 64, 127},
                                    {1, 1, 64, 127},
                                    {1, 1, 64, 127},
                                    ov::element::f32,
                                    {0, 32, 32, -1, 2},
                                    {0, 32, 64, 127}})),
    ConvertToROPEFluxUnsupportedTablesTest::getTestCaseName);

// The empty batch allows x and its rotated copy to have different sequence lengths, 1 and 2
INSTANTIATE_TEST_SUITE_P(TransformationTestsF_empty_batch,
                         ConvertToROPEFluxUnsupportedTablesTest,
                         Combine(Values(true),
                                 Values(FluxTablesParams{"output_may_differ",
                                                         {0, 32, {1, 2}, 128},
                                                         {1, 1, 1, 128},
                                                         {1, 1, 1, 128},
                                                         ov::element::f32,
                                                         {0, 32, 0, 64, 2},
                                                         {0, 32, 2, 128}})),
                         ConvertToROPEFluxUnsupportedTablesTest::getTestCaseName);

// The shapes may be unsupported at run time
INSTANTIATE_TEST_SUITE_P(
    TransformationTestsF_dynamic,
    ConvertToROPEFluxUnsupportedTablesTest,
    Combine(Values(true),
            Values(FluxTablesParams{"tables_may_have_width_1", {2, 32, -1, 128}, {1, 1, -1, -1}, {1, 1, -1, -1}},
                   FluxTablesParams{"tables_may_expand_batch", {-1, 32, 64, 128}, {2, 1, 64, 128}, {2, 1, 64, 128}},
                   FluxTablesParams{"tables_may_expand_seq_len", {2, 32, -1, 128}, {1, 1, -1, 128}, {1, 1, -1, 128}},
                   FluxTablesParams{"tables_may_differ", {2, 32, 64, 128}, {-1, 1, 64, 128}, {-1, 1, 64, 128}})),
    ConvertToROPEFluxUnsupportedTablesTest::getTestCaseName);

TEST_F(TransformationTestsF, ConvertToROPE_Flux_different_output_layout) {
    const int seq_len = 64;
    const ov::PartialShape table_shape{1, 1, seq_len, flux_ndims};
    const auto params = makeFluxParameters({1, flux_num_heads, seq_len, flux_ndims}, table_shape, table_shape);
    auto output = makeFluxRotation(params[0],
                                   params[1],
                                   params[2],
                                   {0, flux_num_heads, 0, -1, 2},
                                   {seq_len, flux_num_heads, 1, flux_ndims});
    model = std::make_shared<ov::Model>(output, params);
    manager.register_pass<ov::pass::RoPEFusionFlux>(true);
}

// Squeeze and Unsqueeze are fused with axis -1 only
TEST_F(TransformationTestsF, ConvertToROPE_Flux_squeeze_unsqueeze_axis_4) {
    const ov::PartialShape table_shape{1, 1, -1, -1};
    const auto params = makeFluxParameters({-1, flux_num_heads, -1, flux_ndims}, table_shape, table_shape);
    auto output = makeFluxRotation(params[0],
                                   params[1],
                                   params[2],
                                   {0, flux_num_heads, 0, -1, 2},
                                   {0, flux_num_heads, 0, flux_ndims},
                                   4);
    model = std::make_shared<ov::Model>(output, params);
    manager.register_pass<ov::pass::RoPEFusion>(true);
}

TEST_F(TransformationTestsF, ConvertToROPE_Flux_possibly_different_output_layout) {
    const ov::PartialShape table_shape{1, 1, 1, flux_ndims};
    const auto params = makeFluxParameters({1, flux_num_heads, -1, flux_ndims}, table_shape, table_shape);
    auto output = makeFluxRotation(params[0],
                                   params[1],
                                   params[2],
                                   {0, flux_num_heads, 0, -1, 2},
                                   {-1, flux_num_heads, 1, flux_ndims},
                                   -1,
                                   true);
    model = std::make_shared<ov::Model>(output, params);
    manager.register_pass<ov::pass::RoPEFusionFlux>(true);
}

// Slice before Transpose is not folded into the interleaved RoPE
TEST_F(TransformationTestsF, ConvertToROPE_Flux_slice_transpose) {
    const ov::PartialShape qkv_shape{2, -1, flux_num_heads, 3 * flux_ndims};
    const ov::PartialShape table_shape{1, 1, -1, flux_ndims};
    const auto get_key = [](const ov::Output<ov::Node>& qkv) {
        const auto index = [](int value) {
            return makeConst(ov::element::i64, ov::Shape({1}), {value});
        };
        return std::make_shared<v8::Slice>(qkv, index(flux_ndims), index(2 * flux_ndims), index(1), index(3));
    };
    {
        const auto params = makeFluxParameters(qkv_shape, table_shape, table_shape);
        auto x = std::make_shared<v1::Transpose>(get_key(params[0]),
                                                 makeConst(ov::element::i64, ov::Shape({4}), {0, 2, 1, 3}));
        model = std::make_shared<ov::Model>(makeFluxRotation(x, params[1], params[2]), params);
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        const auto params = makeFluxParameters(qkv_shape, table_shape, table_shape);
        auto config = makeFluxConfig();
        config.input_trans0213 = true;
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{get_key(params[0]), params[1], params[2]},
                                                             config);
        model_ref = std::make_shared<ov::Model>(rope, params);
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Transpose is not folded into the interleaved RoPE which already contains the output Transpose
TEST_F(TransformationTestsF, RoPEFusionPreprocess_interleaved_output_transpose) {
    const ov::PartialShape table_shape{1, -1, 1, flux_ndims};
    const auto params = makeFluxParameters({2, flux_num_heads, -1, flux_ndims}, table_shape, table_shape);
    auto x = std::make_shared<v1::Transpose>(params[0], makeConst(ov::element::i64, ov::Shape({4}), {0, 2, 1, 3}));
    auto config = makeFluxConfig();
    config.output_trans0213 = true;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{x, params[1], params[2]}, config);
    model = std::make_shared<ov::Model>(rope, params);
    manager.register_pass<ov::pass::RoPEFusionPreprocess>();
}

// Positions are not folded into the interleaved RoPE
TEST_F(TransformationTestsF, RoPEFusionCosSinPreprocess_interleaved) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, flux_num_heads, -1, flux_ndims});
    auto seq_len = std::make_shared<v0::Parameter>(ov::element::i32, ov::PartialShape{1});
    auto positions = std::make_shared<v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1});
    const auto get_table = [&](float value) {
        const auto index = [](int value) {
            return makeConst(ov::element::i32, ov::Shape({1}), {value});
        };
        auto table = v0::Constant::create(ov::element::f32, ov::Shape{2048, flux_ndims}, {value});
        auto slice = std::make_shared<v8::Slice>(table, index(0), seq_len, index(1), index(0));
        auto gather = std::make_shared<v8::Gather>(slice, positions, makeConst(ov::element::i32, ov::Shape({}), {0}));
        return std::make_shared<v0::Unsqueeze>(gather, index(1));
    };
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{x, get_table(0.5f), get_table(0.25f)},
                                                         makeFluxConfig());
    model = std::make_shared<ov::Model>(rope, ov::ParameterVector{x, seq_len, positions});
    manager.register_pass<ov::pass::RoPEFusionCosSinPreprocess>();
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLM3_PagedAttention) {
    disable_rt_info_check();
    const int batch = -1;
    const int seq_len = 1;
    const int num_heads = 32;
    const int num_heads_kv = 2;
    const int ndims = 128;
    const int rotary_ndims = 64;
    const int hidden_size = ndims * (num_heads + 2 * num_heads_kv);
    const int hidden_size_q = ndims * num_heads;
    const int hidden_size_kv = ndims * num_heads_kv;
    using namespace ov;
    {
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{seq_len, batch, hidden_size});
        auto cos_sin = std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                               ov::PartialShape{seq_len, batch, rotary_ndims / 2, 2});
        auto aten_slice_Slice_1 = makeOP<opset8::Slice>({cos_sin, {0}, {1}, {1}, {0}});
        auto aten_view_Reshape = makeOP<opset1::Reshape>({aten_slice_Slice_1, {seq_len, batch, 1, rotary_ndims / 2, 2}},
                                                         {{"special_zero", false}});
        auto aten_select_Gather_1 = makeOP<opset8::Gather>({aten_view_Reshape, 0, -1}, {{"batch_dims", 0}});
        auto aten_select_Gather_3 = makeOP<opset8::Gather>({aten_view_Reshape, 1, -1}, {{"batch_dims", 0}});

        auto attn_prim_ListUnpack =
            makeOP<opset1::VariadicSplit>({input, -1, {hidden_size_q, hidden_size_kv, hidden_size_kv}});
        auto attn_aten_view_Reshape_2 =
            makeOP<opset1::Reshape>({attn_prim_ListUnpack->output(0), {0, 0, num_heads, ndims}},
                                    {{"special_zero", true}});
        auto VariadicSplit_29663 =
            makeOP<opset1::VariadicSplit>({attn_aten_view_Reshape_2, 3, {rotary_ndims, ndims - rotary_ndims}});
        auto aten_reshape_Reshape_55 =
            makeOP<opset1::Reshape>({VariadicSplit_29663->output(0), {0, 0, num_heads, rotary_ndims / 2, 2}},
                                    {{"special_zero", true}});
        auto aten_select_Gather_440 = makeOP<opset8::Gather>({aten_reshape_Reshape_55, 0, -1}, {{"batch_dims", 0}});
        auto aten_mul_Multiply_276 =
            makeOP<opset1::Multiply>({aten_select_Gather_440, aten_select_Gather_1}, {{"auto_broadcast", "numpy"}});
        auto aten_select_Gather_442 = makeOP<opset8::Gather>({aten_reshape_Reshape_55, 1, -1}, {{"batch_dims", 0}});
        auto aten_mul_Multiply_277 =
            makeOP<opset1::Multiply>({aten_select_Gather_442, aten_select_Gather_3}, {{"auto_broadcast", "numpy"}});
        auto Multiply_34833 =
            makeOP<opset1::Multiply>({aten_mul_Multiply_277, -1.000000f}, {{"auto_broadcast", "numpy"}});
        auto aten_sub_Subtract_55 =
            makeOP<opset1::Add>({aten_mul_Multiply_276, Multiply_34833}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_62197 = makeOP<opset1::Reshape>({aten_sub_Subtract_55, {1, -1, num_heads, rotary_ndims / 2, 1}},
                                                       {{"special_zero", false}});
        auto aten_mul_Multiply_278 =
            makeOP<opset1::Multiply>({aten_select_Gather_442, aten_select_Gather_1}, {{"auto_broadcast", "numpy"}});
        auto aten_mul_Multiply_279 =
            makeOP<opset1::Multiply>({aten_select_Gather_440, aten_select_Gather_3}, {{"auto_broadcast", "numpy"}});
        auto aten_add_Add_55 =
            makeOP<opset1::Add>({aten_mul_Multiply_278, aten_mul_Multiply_279}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_62198 = makeOP<opset1::Reshape>({aten_add_Add_55, {1, -1, num_heads, rotary_ndims / 2, 1}},
                                                       {{"special_zero", false}});
        auto aten_stack_55 = makeOP<opset1::Concat>({Unsqueeze_62197, Unsqueeze_62198}, {{"axis", -1}});
        auto aten_flatten_Reshape_55 =
            makeOP<opset1::Reshape>({aten_stack_55, {0, 0, num_heads, rotary_ndims}}, {{"special_zero", true}});
        auto aten_cat_Concat_55 =
            makeOP<opset1::Concat>({aten_flatten_Reshape_55, VariadicSplit_29663->output(1)}, {{"axis", -1}});

        model = std::make_shared<ov::Model>(ov::OutputVector{aten_cat_Concat_55}, ov::ParameterVector{input, cos_sin});
    }
    manager.register_pass<ov::pass::RoPEFusion>(false);
    {
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{seq_len, batch, hidden_size});
        auto gather_cos_sin =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32,
                                                    ov::PartialShape{seq_len, batch, rotary_ndims / 2, 2});
        auto rope = makeOP<ov::op::internal::RoPE>({input, gather_cos_sin, gather_cos_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 4096},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", num_heads},
                                                    {"config.head_size", ndims},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, gather_cos_sin});
    }
}

TEST_P(ConvertToROPETest, ConvertToROPE_Qwen_PagedAttention) {
    using namespace ov;

    constexpr int head_cnt = 32, head_size = 128;
    int output_idx = GetParam();

    {
        // Parameters
        auto position_ids = std::make_shared<opset1::Parameter>(element::i64, PartialShape{-1, -1});
        auto qkv = std::make_shared<opset1::Parameter>(element::f32, PartialShape{-1, 1, 3 * head_cnt * head_size});

        // Split QKV and reshape to [batch, 1, head_cnt, head_size]
        auto qkv_proj = makeOP<opset1::VariadicSplit>({qkv, 2, {head_cnt * head_size, head_cnt * head_size, -1}});
        auto view = makeOP<opset1::Reshape>({qkv_proj->output(output_idx), {0, 0, head_cnt, head_size}},
                                            {{"special_zero", true}});

        // Slice out rotary dims
        auto slice = makeOP<opset8::Slice>({view, {0}, {128}, {1}, {3}});

        // Prepare rotary embedding table and gather by position
        auto rotary_emp = makeConst(element::f32, {1, 4096, 1, 128}, {1});
        auto pos_i32 = makeOP<opset1::Convert>({position_ids}, {{"destination_type", "i32"}});
        auto pos_reshaped = makeOP<opset1::Reshape>({pos_i32, {-1, 1}}, {{"special_zero", false}});
        auto gathered = makeOP<opset8::Gather>({rotary_emp, pos_reshaped, 1}, {{"batch_dims", 0}});
        auto gathered_reshape = makeOP<opset1::Reshape>({gathered, {-1, 1, 1, 128}}, {{"special_zero", false}});

        // Elementwise multiply
        auto mul = makeOP<opset1::Multiply>({slice, gathered_reshape}, {{"auto_broadcast", "numpy"}});

        // Interleave/stack for rotary
        auto reshaped = makeOP<opset1::Reshape>({slice, {0, 0, 32, 2, 64}}, {{"special_zero", true}});
        auto split = makeOP<opset1::Split>({reshaped, -2}, {{"num_splits", 2}});
        auto neg = makeOP<opset1::Multiply>({split->output(1), -1.0f}, {{"auto_broadcast", "numpy"}});
        auto squeeze0 = makeOP<opset1::Reshape>({neg, {-1, 1, 32, 64}}, {{"special_zero", false}});
        auto squeeze1 = makeOP<opset1::Reshape>({split->output(0), {-1, 1, 32, 64}}, {{"special_zero", false}});
        auto cat = makeOP<opset1::Concat>({squeeze0, squeeze1}, {{"axis", -1}});

        // Second rotary embedding gather and multiply
        auto rotary_emp2 = makeConst(element::f32, {1, 4096, 1, 128}, {1});
        auto gathered2 = makeOP<opset8::Gather>({rotary_emp2, pos_reshaped, 1}, {{"batch_dims", 0}});
        auto gathered2_reshape = makeOP<opset1::Reshape>({gathered2, {-1, 1, 1, 128}}, {{"special_zero", false}});
        auto mul2 = makeOP<opset1::Multiply>({cat, gathered2_reshape}, {{"auto_broadcast", "numpy"}});

        // Final add
        auto add = makeOP<opset1::Add>({mul, mul2}, {{"auto_broadcast", "numpy"}});

        model = std::make_shared<Model>(OutputVector{add}, ParameterVector{position_ids, qkv});
    }

    manager.register_pass<ov::pass::RoPEFusion>(false);

    {
        int slice_start = output_idx == 0 ? 0 : head_cnt * head_size;
        int slice_stop = slice_start + head_cnt * head_size;

        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{-1, 1, 4096 * 3});
        auto rotary_emp_sin = makeConst(element::f32, {1, 4096, 1, 128}, {1});
        auto rotary_emp_cos = makeConst(element::f32, {1, 4096, 1, 128}, {1});
        auto position_ids = std::make_shared<opset1::Parameter>(element::i64, PartialShape{-1, -1});
        auto pos_i32 = makeOP<opset1::Convert>({position_ids}, {{"destination_type", "i32"}});
        auto pos_reshaped = makeOP<opset1::Reshape>({pos_i32, {-1, 1}}, {{"special_zero", false}});
        auto rope = makeOP<ov::op::internal::RoPE>({input, rotary_emp_sin, rotary_emp_cos, pos_reshaped},
                                                   {{"config.slice_start", slice_start},
                                                    {"config.slice_stop", slice_stop},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", 128},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", true},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", head_cnt},
                                                    {"config.head_size", head_size},
                                                    {"config.gather_position_arg_id", 3}});
        model_ref = std::make_shared<Model>(OutputVector{rope}, ParameterVector{input, position_ids});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertToROPE_GPTJ_PagedAttention) {
    disable_rt_info_check();
    const int batch = -1;
    const int num_heads = 16;
    const int ndims = 256;
    const int rotary_ndims = 64;
    using namespace ov;
    {
        std::vector<int32_t> rpi_idx(rotary_ndims);
        for (int i = 0, index = 0; i < rotary_ndims; i += 2, index++) {
            rpi_idx[i] = index;
            rpi_idx[i + 1] = index;
        }
        auto repeat_interleave_index = makeConst(ov::element::i32, ov::Shape({rotary_ndims}), rpi_idx);

        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, 1, num_heads, ndims});
        auto aten_gather_GatherElements =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, rotary_ndims});

        auto prim_ListUnpack_VariadicSplit =
            makeOP<opset1::VariadicSplit>({aten_gather_GatherElements, -1, {rotary_ndims / 2, -1}});
        auto aten_unsqueeze_Unsqueeze_1 =
            makeOP<opset1::Reshape>({prim_ListUnpack_VariadicSplit->output(1), {-1, 1, 1, rotary_ndims / 2}},
                                    {{"special_zero", false}});
        auto aten_repeat_interleave_Gather_1 =
            makeOP<opset8::Gather>({aten_unsqueeze_Unsqueeze_1, repeat_interleave_index, 3}, {{"batch_dims", 0}});

        auto aten_unsqueeze_Unsqueeze_2 =
            makeOP<opset1::Reshape>({prim_ListUnpack_VariadicSplit->output(0), {-1, 1, 1, rotary_ndims / 2}},
                                    {{"special_zero", false}});
        auto aten_repeat_interleave_Gather_3 =
            makeOP<opset8::Gather>({aten_unsqueeze_Unsqueeze_2, repeat_interleave_index, 3}, {{"batch_dims", 0}});

        auto VariadicSplit_32371 = makeOP<opset1::VariadicSplit>({input, 3, {rotary_ndims, ndims - rotary_ndims}});
        auto aten_mul_Multiply =
            makeOP<opset1::Multiply>({VariadicSplit_32371->output(0), aten_repeat_interleave_Gather_1},
                                     {{"auto_broadcast", "numpy"}});
        auto aten_slice_Slice_10 = makeOP<opset8::Slice>({VariadicSplit_32371->output(0), {1}, {INT_MAX}, {2}, {3}});
        auto Constant_65243 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto aten_neg_Multiply =
            makeOP<opset1::Multiply>({aten_slice_Slice_10, Constant_65243}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_28998 = makeOP<opset1::Reshape>({aten_neg_Multiply, {-1, 1, num_heads, rotary_ndims / 2, 1}},
                                                       {{"special_zero", false}});
        auto aten_slice_Slice_14 = makeOP<opset8::Slice>({VariadicSplit_32371->output(0), {0}, {INT_MAX}, {2}, {3}});
        auto Unsqueeze_28999 = makeOP<opset1::Reshape>({aten_slice_Slice_14, {-1, 1, num_heads, rotary_ndims / 2, 1}},
                                                       {{"special_zero", false}});
        auto aten_stack = makeOP<opset1::Concat>({Unsqueeze_28998, Unsqueeze_28999}, {{"axis", -1}});
        auto aten_flatten_Reshape =
            makeOP<opset1::Reshape>({aten_stack, {0, 0, num_heads, rotary_ndims}}, {{"special_zero", true}});
        auto aten_mul_Multiply_1 = makeOP<opset1::Multiply>({aten_flatten_Reshape, aten_repeat_interleave_Gather_3},
                                                            {{"auto_broadcast", "numpy"}});
        auto aten_add_Add =
            makeOP<opset1::Add>({aten_mul_Multiply, aten_mul_Multiply_1}, {{"auto_broadcast", "numpy"}});
        auto aten_cat_Concat_1 = makeOP<opset1::Concat>({aten_add_Add, VariadicSplit_32371->output(1)}, {{"axis", -1}});

        model = std::make_shared<ov::Model>(ov::OutputVector{aten_cat_Concat_1},
                                            ov::ParameterVector{input, aten_gather_GatherElements});
    }
    manager.register_pass<ov::pass::RoPEFusion>(false);
    {
        auto input =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{batch, 1, num_heads, ndims});
        auto aten_gather_GatherElements =
            std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, 64});
        auto rope = makeOP<ov::op::internal::RoPE>({input, aten_gather_GatherElements, aten_gather_GatherElements},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", true},
                                                    {"config.rotary_ndims", rotary_ndims},
                                                    {"config.cos_sin_ndims", rotary_ndims / 2},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 0},
                                                    {"config.head_size", 0},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, aten_gather_GatherElements});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLM4_PagedAttention) {
    {
        disable_rt_info_check();
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{DYN, 1, 4608});
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{DYN, 1, 32, 2});

        auto aten_slice_Slice_2 = makeOP<ov::opset8::Slice>({input1, {0}, {1}, {1}, {1}});
        auto aten_view_Reshape =
            makeOP<ov::opset1::Reshape>({aten_slice_Slice_2, {-1, 1, 1, 32, 2}}, {{"special_zero", false}});
        auto aten_select_Gather_1 = makeOP<ov::opset8::Gather>({aten_view_Reshape, 0, -1}, {{"batch_dims", 0}});
        auto aten_select_Gather_3 = makeOP<ov::opset8::Gather>({aten_view_Reshape, 1, -1}, {{"batch_dims", 0}});

        auto module_transformer_encoder_layers_0_self_attention_prim_ListUnpack =
            makeOP<ov::opset1::VariadicSplit>({input, -1, {4096, 256, 256}});
        auto module_transformer_encoder_layers_0_self_attention_aten_transpose_Transpose = makeOP<ov::opset1::Reshape>(
            {module_transformer_encoder_layers_0_self_attention_prim_ListUnpack->output(0), {-1, 32, 1, 128}},
            {{"special_zero", false}});
        auto VariadicSplit_41226 = makeOP<ov::opset1::VariadicSplit>(
            {module_transformer_encoder_layers_0_self_attention_aten_transpose_Transpose, 3, {64, 64}});
        auto aten_reshape_Reshape =
            makeOP<ov::opset1::Reshape>({VariadicSplit_41226->output(0), {0, 32, 0, 32, 2}}, {{"special_zero", true}});
        auto aten_select_Gather = makeOP<ov::opset8::Gather>({aten_reshape_Reshape, 0, -1}, {{"batch_dims", 0}});
        auto aten_mul_Multiply_1 =
            makeOP<ov::opset1::Multiply>({aten_select_Gather, aten_select_Gather_1}, {{"auto_broadcast", "numpy"}});
        auto aten_select_Gather_2 = makeOP<ov::opset8::Gather>({aten_reshape_Reshape, 1, -1}, {{"batch_dims", 0}});
        auto aten_mul_Multiply_2 =
            makeOP<ov::opset1::Multiply>({aten_select_Gather_2, aten_select_Gather_3}, {{"auto_broadcast", "numpy"}});
        auto Multiply_45963 =
            makeOP<ov::opset1::Multiply>({aten_mul_Multiply_2, -1.000000f}, {{"auto_broadcast", "numpy"}});
        auto aten_sub_Subtract =
            makeOP<ov::opset1::Add>({aten_mul_Multiply_1, Multiply_45963}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_81695 =
            makeOP<ov::opset1::Reshape>({aten_sub_Subtract, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto aten_mul_Multiply_3 =
            makeOP<ov::opset1::Multiply>({aten_select_Gather_2, aten_select_Gather_1}, {{"auto_broadcast", "numpy"}});
        auto aten_mul_Multiply_4 =
            makeOP<ov::opset1::Multiply>({aten_select_Gather, aten_select_Gather_3}, {{"auto_broadcast", "numpy"}});
        auto aten_add_Add =
            makeOP<ov::opset1::Add>({aten_mul_Multiply_3, aten_mul_Multiply_4}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_81696 =
            makeOP<ov::opset1::Reshape>({aten_add_Add, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto aten_stack = makeOP<ov::opset1::Concat>({Unsqueeze_81695, Unsqueeze_81696}, {{"axis", -1}});
        auto aten_flatten_Reshape = makeOP<ov::opset1::Reshape>({aten_stack, {0, 32, 0, 64}}, {{"special_zero", true}});
        auto aten_cat_Concat =
            makeOP<ov::opset1::Concat>({aten_flatten_Reshape, VariadicSplit_41226->output(1)}, {{"axis", -1}});

        model = std::make_shared<ov::Model>(ov::OutputVector{aten_cat_Concat}, ov::ParameterVector{input, input1});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{DYN, 1, 4608});
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{DYN, 1, 32, 2});

        auto rope = makeOP<ov::op::internal::RoPE>({input, input1, input1},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 4096},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", 64},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", true},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 32},
                                                    {"config.head_size", 128},
                                                    {"config.gather_position_arg_id", 0}});

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, input1});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_chatGLM4_PagedAttention_GPU) {
    using namespace ov;
    {
        disable_rt_info_check();
        auto input0 = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{DYN, 1, 4608});
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{DYN, 1, 32, 2});

        auto ListUnpack = makeOP<opset1::VariadicSplit>({input0, -1, {4096, 256, 256}});
        auto aten_transpose =
            makeOP<opset1::Reshape>({ListUnpack->output(0), {-1, 32, 1, 128}}, {{"special_zero", false}});
        auto aten_slice_Slice =
            makeOP<opset1::StridedSlice>({aten_transpose, {0, 0, 0, 0}, {0, 0, 0, 64}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
        auto aten_reshape_Reshape =
            makeOP<opset1::Reshape>({aten_slice_Slice, {0, 32, 0, 32, 2}}, {{"special_zero", true}});
        auto aten_select_Gather = makeOP<opset8::Gather>({aten_reshape_Reshape, 0, -1}, {{"batch_dims", 0}});
        auto aten_slice_Slice_2 = makeOP<opset1::StridedSlice>({input1, {0, 0}, {0, 1}, {1, 1}},
                                                               {{"begin_mask", {1, 0}},
                                                                {"end_mask", {1, 0}},
                                                                {"new_axis_mask", {}},
                                                                {"shrink_axis_mask", {}},
                                                                {"ellipsis_mask", {}}});
        auto aten_view_Reshape =
            makeOP<opset1::Reshape>({aten_slice_Slice_2, {-1, 1, 1, 32, 2}}, {{"special_zero", false}});
        auto aten_select_Gather_1 = makeOP<opset8::Gather>({aten_view_Reshape, 0, -1}, {{"batch_dims", 0}});
        auto aten_mul_Multiply_1 =
            makeOP<opset1::Multiply>({aten_select_Gather, aten_select_Gather_1}, {{"auto_broadcast", "numpy"}});
        auto aten_select_Gather_2 = makeOP<opset8::Gather>({aten_reshape_Reshape, 1, -1}, {{"batch_dims", 0}});
        auto aten_select_Gather_3 = makeOP<opset8::Gather>({aten_view_Reshape, 1, -1}, {{"batch_dims", 0}});
        auto aten_mul_Multiply_2 =
            makeOP<opset1::Multiply>({aten_select_Gather_2, aten_select_Gather_3}, {{"auto_broadcast", "numpy"}});
        auto Constant_56849 = makeConst(element::f16, ov::Shape({}), {-1});
        auto Multiply_56850 =
            makeOP<opset1::Multiply>({aten_mul_Multiply_2, Constant_56849}, {{"auto_broadcast", "numpy"}});
        auto aten_sub_Subtract =
            makeOP<opset1::Add>({aten_mul_Multiply_1, Multiply_56850}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_81695 =
            makeOP<opset1::Reshape>({aten_sub_Subtract, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto aten_mul_Multiply_3 =
            makeOP<opset1::Multiply>({aten_select_Gather_2, aten_select_Gather_1}, {{"auto_broadcast", "numpy"}});
        auto aten_mul_Multiply_4 =
            makeOP<opset1::Multiply>({aten_select_Gather, aten_select_Gather_3}, {{"auto_broadcast", "numpy"}});
        auto aten_add_Add =
            makeOP<opset1::Add>({aten_mul_Multiply_3, aten_mul_Multiply_4}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_81696 = makeOP<opset1::Reshape>({aten_add_Add, {-1, 32, 1, 32, 1}}, {{"special_zero", false}});
        auto aten_stack = makeOP<opset1::Concat>({Unsqueeze_81695, Unsqueeze_81696}, {{"axis", -1}});
        auto aten_flatten_Reshape = makeOP<opset1::Reshape>({aten_stack, {0, 32, 0, 64}}, {{"special_zero", true}});
        auto aten_slice_Slice_3 =
            makeOP<opset1::StridedSlice>({aten_transpose, {0, 0, 0, 64}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
        auto aten_cat_Concat = makeOP<opset1::Concat>({aten_flatten_Reshape, aten_slice_Slice_3}, {{"axis", -1}});

        model = std::make_shared<ov::Model>(ov::OutputVector{aten_cat_Concat}, ov::ParameterVector{input0, input1});
    }
    manager.register_pass<ov::pass::RoPEFusion>(true);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{DYN, 1, 4608});
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{DYN, 1, 32, 2});

        auto rope = makeOP<ov::op::internal::RoPE>({input, input1, input1},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 4096},
                                                    {"config.input_trans0213", false},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", false},
                                                    {"config.rotary_ndims", 64},
                                                    {"config.is_chatglm", true},
                                                    {"config.support_2d_rope", true},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", true},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 32},
                                                    {"config.head_size", 128},
                                                    {"config.gather_position_arg_id", 0}});

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, input1});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_LtxVideo) {
    disable_rt_info_check();
    const int batch = 1;
    const int seq_len = 2520;
    const int rotary_ndims = 2048;
    const int half_rotary_ndims = rotary_ndims / 2;
    using namespace ov;
    {
        // LTX-Video 3D spatial-temporal RoPE pattern
        // Input: [batch, seq_len, rotary_ndims] - interleaved complex format
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq_len, rotary_ndims});
        auto cos_freqs = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq_len, rotary_ndims});
        auto sin_freqs = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq_len, rotary_ndims});

        // Reshape to [batch, seq_len, half_rotary_ndims, 2]
        auto reshape_shape = makeConst(element::i64, {4}, std::vector<int64_t>{batch, seq_len, half_rotary_ndims, 2});
        auto x_reshape = makeOP<opset1::Reshape>({input, reshape_shape}, {{"special_zero", false}});

        // Split along axis=-1 into real (out0) and imag (out1)
        auto split = makeOP<opset1::Split>({x_reshape, -1}, {{"num_splits", 2}});

        // Negate imaginary: Multiply(-1)
        auto neg_imag_mul = makeOP<opset1::Multiply>({split->output(1), -1.0f}, {{"auto_broadcast", "numpy"}});

        // Optional Squeeze/Unsqueeze (may be optimized away)
        auto squeeze_imag = makeOP<opset1::Squeeze>({neg_imag_mul, -1});
        auto neg_imag_unsqueeze = makeOP<opset1::Unsqueeze>({squeeze_imag, -1});

        // Concat [-imag, real] along axis=-1
        auto x_rotated_concat = makeOP<opset1::Concat>({neg_imag_unsqueeze, split->output(0)}, {{"axis", -1}});

        // Reshape back to [batch, seq_len, rotary_ndims]
        auto reshape_back_shape = makeConst(element::i64, {3}, std::vector<int64_t>{batch, seq_len, rotary_ndims});
        auto x_rotated = makeOP<opset1::Reshape>({x_rotated_concat, reshape_back_shape}, {{"special_zero", false}});

        // RoPE formula: x * cos + rotated_x * sin
        auto real_mul_cos = makeOP<opset1::Multiply>({input, cos_freqs}, {{"auto_broadcast", "numpy"}});
        auto imag_mul_sin = makeOP<opset1::Multiply>({x_rotated, sin_freqs}, {{"auto_broadcast", "numpy"}});
        auto result = makeOP<opset1::Add>({real_mul_cos, imag_mul_sin}, {{"auto_broadcast", "numpy"}});

        model = std::make_shared<Model>(OutputVector{result}, ParameterVector{input, cos_freqs, sin_freqs});
    }
    manager.register_pass<pass::RoPEFusion>();
    {
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq_len, rotary_ndims});
        auto cos_freqs = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq_len, rotary_ndims});
        auto sin_freqs = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq_len, rotary_ndims});

        auto rope = makeOP<op::internal::RoPE>({input, cos_freqs, sin_freqs},
                                               {{"config.slice_start", 0},
                                                {"config.slice_stop", 0},
                                                {"config.input_trans0213", false},
                                                {"config.input_interleaved", false},
                                                {"config.output_trans0213", false},
                                                {"config.is_interleaved", true},
                                                {"config.rotary_ndims", rotary_ndims},
                                                {"config.is_chatglm", false},
                                                {"config.support_2d_rope", false},
                                                {"config.support_3d_rope", true},
                                                {"config.is_qwen", false},
                                                {"config.use_rope_cache", false},
                                                {"config.is_ltx_video", true},
                                                {"config.head_cnt", 0},
                                                {"config.head_size", 0},
                                                {"config.gather_position_arg_id", 0}});

        model_ref = std::make_shared<Model>(OutputVector{rope}, ParameterVector{input, cos_freqs, sin_freqs});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_GPTOSS_negative_axis) {
    disable_rt_info_check();
    const int batch = 2;
    const int num_head = 32;
    const int seq_len = 16;
    const int ndims = 128;
    const int half_ndims = ndims / 2;
    using namespace ov;
    {
        // gpt-oss style RoPE pattern with Concat and VariadicSplit using axis = -1 to represent the last dimension.
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, num_head, seq_len, ndims});
        auto t_cos = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});
        auto t_sin = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});

        auto split_lengths = makeConst(element::i64, {2}, std::vector<int64_t>{half_ndims, half_ndims});
        auto axis_const = makeConst(element::i64, {}, std::vector<int64_t>{-1});
        auto vsplit = makeOP<opset1::VariadicSplit>({input, axis_const, split_lengths});

        // first_ = first_half * cos - second_half * sin
        auto first_half_mul_cos = makeOP<opset1::Multiply>({vsplit->output(0), t_cos}, {{"auto_broadcast", "numpy"}});
        auto second_half_mul_sin = makeOP<opset1::Multiply>({vsplit->output(1), t_sin}, {{"auto_broadcast", "numpy"}});
        auto neg = makeOP<opset1::Multiply>({second_half_mul_sin, -1.0f}, {{"auto_broadcast", "numpy"}});
        auto first_ = makeOP<opset1::Add>({first_half_mul_cos, neg}, {{"auto_broadcast", "numpy"}});

        // second_ = second_half * cos + first_half * sin
        auto second_half_mul_cos = makeOP<opset1::Multiply>({vsplit->output(1), t_cos}, {{"auto_broadcast", "numpy"}});
        auto first_half_mul_sin = makeOP<opset1::Multiply>({vsplit->output(0), t_sin}, {{"auto_broadcast", "numpy"}});
        auto second_ = makeOP<opset1::Add>({second_half_mul_cos, first_half_mul_sin}, {{"auto_broadcast", "numpy"}});

        auto result = makeOP<opset1::Concat>({first_, second_}, {{"axis", -1}});

        model = std::make_shared<Model>(OutputVector{result}, ParameterVector{input, t_cos, t_sin});
    }
    manager.register_pass<pass::RoPEFusion>();
    {
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, num_head, seq_len, ndims});
        auto t_cos = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});
        auto t_sin = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});

        auto rope = makeOP<op::internal::RoPE>({input, t_cos, t_sin},
                                               {{"config.slice_start", 0},
                                                {"config.slice_stop", 0},
                                                {"config.input_trans0213", false},
                                                {"config.input_interleaved", false},
                                                {"config.output_trans0213", false},
                                                {"config.is_interleaved", false},
                                                {"config.rotary_ndims", ndims},
                                                {"config.cos_sin_ndims", half_ndims},
                                                {"config.is_chatglm", false},
                                                {"config.support_2d_rope", false},
                                                {"config.support_3d_rope", false},
                                                {"config.is_qwen", false},
                                                {"config.use_rope_cache", false},
                                                {"config.is_ltx_video", false},
                                                {"config.head_cnt", 0},
                                                {"config.head_size", 0},
                                                {"config.gather_position_arg_id", 0}});

        model_ref = std::make_shared<Model>(OutputVector{rope}, ParameterVector{input, t_cos, t_sin});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_GPTOSS_concat_axis_positive) {
    disable_rt_info_check();
    const int batch = 2;
    const int num_head = 32;
    const int seq_len = 16;
    const int ndims = 128;
    const int half_ndims = ndims / 2;
    using namespace ov;
    {
        // gpt-oss style RoPE pattern with Concat using axis = 3 to represent the last dimension.
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, num_head, seq_len, ndims});
        auto t_cos = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});
        auto t_sin = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});

        auto split_lengths = makeConst(element::i64, {2}, std::vector<int64_t>{half_ndims, half_ndims});
        auto axis_const = makeConst(element::i64, {}, std::vector<int64_t>{-1});
        auto vsplit = makeOP<opset1::VariadicSplit>({input, axis_const, split_lengths});

        // first_ = first_half * cos - second_half * sin
        auto first_half_mul_cos = makeOP<opset1::Multiply>({vsplit->output(0), t_cos}, {{"auto_broadcast", "numpy"}});
        auto second_half_mul_sin = makeOP<opset1::Multiply>({vsplit->output(1), t_sin}, {{"auto_broadcast", "numpy"}});
        auto neg = makeOP<opset1::Multiply>({second_half_mul_sin, -1.0f}, {{"auto_broadcast", "numpy"}});
        auto first_ = makeOP<opset1::Add>({first_half_mul_cos, neg}, {{"auto_broadcast", "numpy"}});

        // second_ = second_half * cos + first_half * sin
        auto second_half_mul_cos = makeOP<opset1::Multiply>({vsplit->output(1), t_cos}, {{"auto_broadcast", "numpy"}});
        auto first_half_mul_sin = makeOP<opset1::Multiply>({vsplit->output(0), t_sin}, {{"auto_broadcast", "numpy"}});
        auto second_ = makeOP<opset1::Add>({second_half_mul_cos, first_half_mul_sin}, {{"auto_broadcast", "numpy"}});

        auto result = makeOP<opset1::Concat>({first_, second_}, {{"axis", 3}});

        model = std::make_shared<Model>(OutputVector{result}, ParameterVector{input, t_cos, t_sin});
    }
    manager.register_pass<pass::RoPEFusion>();
    {
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, num_head, seq_len, ndims});
        auto t_cos = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});
        auto t_sin = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});

        auto rope = makeOP<op::internal::RoPE>({input, t_cos, t_sin},
                                               {{"config.slice_start", 0},
                                                {"config.slice_stop", 0},
                                                {"config.input_trans0213", false},
                                                {"config.input_interleaved", false},
                                                {"config.output_trans0213", false},
                                                {"config.is_interleaved", false},
                                                {"config.rotary_ndims", ndims},
                                                {"config.cos_sin_ndims", half_ndims},
                                                {"config.is_chatglm", false},
                                                {"config.support_2d_rope", false},
                                                {"config.support_3d_rope", false},
                                                {"config.is_qwen", false},
                                                {"config.use_rope_cache", false},
                                                {"config.is_ltx_video", false},
                                                {"config.head_cnt", 0},
                                                {"config.head_size", 0},
                                                {"config.gather_position_arg_id", 0}});

        model_ref = std::make_shared<Model>(OutputVector{rope}, ParameterVector{input, t_cos, t_sin});
    }
}

TEST_F(TransformationTestsF, ConvertToROPE_GPTOSS_split_axis_positive) {
    disable_rt_info_check();
    const int batch = 2;
    const int num_head = 32;
    const int seq_len = 16;
    const int ndims = 128;
    const int half_ndims = ndims / 2;
    using namespace ov;
    {
        // gpt-oss style RoPE pattern with VariadicSplit using axis = 3 to represent the last dimension.
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, num_head, seq_len, ndims});
        auto t_cos = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});
        auto t_sin = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});

        auto split_lengths = makeConst(element::i64, {2}, std::vector<int64_t>{half_ndims, half_ndims});
        auto axis_const = makeConst(element::i64, {}, std::vector<int64_t>{3});
        auto vsplit = makeOP<opset1::VariadicSplit>({input, axis_const, split_lengths});

        // first_ = first_half * cos - second_half * sin
        auto first_half_mul_cos = makeOP<opset1::Multiply>({vsplit->output(0), t_cos}, {{"auto_broadcast", "numpy"}});
        auto second_half_mul_sin = makeOP<opset1::Multiply>({vsplit->output(1), t_sin}, {{"auto_broadcast", "numpy"}});
        auto neg = makeOP<opset1::Multiply>({second_half_mul_sin, -1.0f}, {{"auto_broadcast", "numpy"}});
        auto first_ = makeOP<opset1::Add>({first_half_mul_cos, neg}, {{"auto_broadcast", "numpy"}});

        // second_ = second_half * cos + first_half * sin
        auto second_half_mul_cos = makeOP<opset1::Multiply>({vsplit->output(1), t_cos}, {{"auto_broadcast", "numpy"}});
        auto first_half_mul_sin = makeOP<opset1::Multiply>({vsplit->output(0), t_sin}, {{"auto_broadcast", "numpy"}});
        auto second_ = makeOP<opset1::Add>({second_half_mul_cos, first_half_mul_sin}, {{"auto_broadcast", "numpy"}});

        auto result = makeOP<opset1::Concat>({first_, second_}, {{"axis", -1}});

        model = std::make_shared<Model>(OutputVector{result}, ParameterVector{input, t_cos, t_sin});
    }
    manager.register_pass<pass::RoPEFusion>();
    {
        auto input = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, num_head, seq_len, ndims});
        auto t_cos = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});
        auto t_sin = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, 1, seq_len, half_ndims});

        auto rope = makeOP<op::internal::RoPE>({input, t_cos, t_sin},
                                               {{"config.slice_start", 0},
                                                {"config.slice_stop", 0},
                                                {"config.input_trans0213", false},
                                                {"config.input_interleaved", false},
                                                {"config.output_trans0213", false},
                                                {"config.is_interleaved", false},
                                                {"config.rotary_ndims", ndims},
                                                {"config.cos_sin_ndims", half_ndims},
                                                {"config.is_chatglm", false},
                                                {"config.support_2d_rope", false},
                                                {"config.support_3d_rope", false},
                                                {"config.is_qwen", false},
                                                {"config.use_rope_cache", false},
                                                {"config.is_ltx_video", false},
                                                {"config.head_cnt", 0},
                                                {"config.head_size", 0},
                                                {"config.gather_position_arg_id", 0}});

        model_ref = std::make_shared<Model>(OutputVector{rope}, ParameterVector{input, t_cos, t_sin});
    }
}

// Parameterized over:
//  - whether a leading {0,2,1,3} Transpose precedes the pattern. In a real model (e.g. aya-expanse-8b)
//    the Q/K projection is BSNH [batch, seq, heads, head_size] and transposed to BNSH before RoPE;
//    RoPEFusion's RoPEFusionPreprocess sub-pass must absorb that Transpose into the fused RoPE
//    (input_trans0213=true).
//  - whether the "add last dim" step uses Reshape (PagedAttention mode) instead of Unsqueeze.
//    In PagedAttention mode, SDPAToPagedAttention changes Q/K seq-length to 1, which causes
//    shape propagation to canonicalize Unsqueeze ops into Reshape ops with explicit shapes.
class ConvertToROPECohereTest : public TransformationTestsF,
                                public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(ConvertToROPECohereTest, basic) {
    disable_rt_info_check();
    const int batch = 2, seq_len = 16, num_heads = 8;
    const int head_size = 128;  // must be static for the pass
    const bool has_transpose = std::get<0>(GetParam());
    const bool use_reshape = std::get<1>(GetParam());

    // Without a Transpose the input is already BNSH [batch, num_heads, seq_len, head_size].
    // With a Transpose the projection is BSNH [batch, seq_len, num_heads, head_size]; the {0,2,1,3}
    // Transpose makes it BNSH and is folded into RoPE (input_trans0213=true).
    const ov::Shape input_shape = has_transpose
                                      ? ov::Shape{(size_t)batch, (size_t)seq_len, (size_t)num_heads, (size_t)head_size}
                                      : ov::Shape{(size_t)batch, (size_t)num_heads, (size_t)seq_len, (size_t)head_size};
    // cos/sin are [batch, 1, seq_len, head_size]; the leading 1 broadcasts over num_heads.
    const ov::Shape cs_shape{(size_t)batch, 1, (size_t)seq_len, (size_t)head_size};

    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f32, input_shape);
        auto param_cos = std::make_shared<v0::Parameter>(ov::element::f32, cs_shape);
        auto param_sin = std::make_shared<v0::Parameter>(ov::element::f32, cs_shape);

        // The Cohere rotation operates on BNSH; with a Transpose it is applied to the transposed tensor.
        std::shared_ptr<ov::Node> x = input;
        if (has_transpose) {
            x = makeOP<v1::Transpose>({input, {0, 2, 1, 3}});
        }

        // x[..., start::2] along axis 3; stop value encodes "all remaining elements".
        auto x_odd = makeOP<ov::op::v8::Slice>({x, {1}, {INT_MAX}, {2}, {3}});
        auto x_even = makeOP<ov::op::v8::Slice>({x, {0}, {INT_MAX}, {2}, {3}});
        auto neg_x_odd = makeOP<v1::Multiply>({x_odd, -1.0f}, {{"auto_broadcast", "numpy"}});
        // stack((-x_odd, x_even), dim=-1)
        std::shared_ptr<ov::Node> neg_x_odd_unsq;
        std::shared_ptr<ov::Node> x_even_unsq;
        if (use_reshape) {
            // Use Reshape(x, explicit_shape, special_zero=false) instead of Unsqueeze(x, -1).
            // This is what SDPAToPagedAttention produces when the seq dimension becomes 1.
            neg_x_odd_unsq =
                makeOP<v1::Reshape>({neg_x_odd, {-1, num_heads, seq_len, head_size / 2, 1}}, {{"special_zero", false}});
            x_even_unsq =
                makeOP<v1::Reshape>({x_even, {-1, num_heads, seq_len, head_size / 2, 1}}, {{"special_zero", false}});
        } else {
            neg_x_odd_unsq = makeOP<v0::Unsqueeze>({neg_x_odd, -1});
            x_even_unsq = makeOP<v0::Unsqueeze>({x_even, -1});
        }
        auto stack = makeOP<v0::Concat>({neg_x_odd_unsq, x_even_unsq}, {{"axis", -1}});
        // .flatten(-2) using special_zero=true: {0,0,0,-1} -> [B,H,L,head_size]
        auto x_rotate = makeOP<v1::Reshape>({stack, {0, 0, 0, -1}}, {{"special_zero", true}});
        auto mul_cos = makeOP<v1::Multiply>({x, param_cos}, {{"auto_broadcast", "numpy"}});
        auto mul_sin = makeOP<v1::Multiply>({x_rotate, param_sin}, {{"auto_broadcast", "numpy"}});
        auto result = makeOP<v1::Add>({mul_cos, mul_sin}, {{"auto_broadcast", "numpy"}});

        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input, param_cos, param_sin});

        // Run the full composite pass so the test also guards the internal pass ordering: RoPEFusionCohere
        // (producer) must be registered before RoPEFusionPreprocess (decorator) inside RoPEFusion for the
        // leading Transpose to be absorbed (input_trans0213=true).
        manager.register_pass<ov::pass::RoPEFusion>();
    }
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f32, input_shape);
        auto param_cos = std::make_shared<v0::Parameter>(ov::element::f32, cs_shape);
        auto param_sin = std::make_shared<v0::Parameter>(ov::element::f32, cs_shape);

        // With a Transpose the RoPE is fed directly from `input` and folds it (input_trans0213=true);
        // without one the input is already BNSH and input_trans0213=false.
        auto rope = makeOP<ov::op::internal::RoPE>({input, param_cos, param_sin},
                                                   {{"config.slice_start", 0},
                                                    {"config.slice_stop", 0},
                                                    {"config.input_trans0213", has_transpose},
                                                    {"config.input_interleaved", false},
                                                    {"config.output_trans0213", false},
                                                    {"config.is_interleaved", true},
                                                    {"config.is_chatglm", false},
                                                    {"config.support_2d_rope", false},
                                                    {"config.support_3d_rope", false},
                                                    {"config.is_qwen", false},
                                                    {"config.use_rope_cache", false},
                                                    {"config.is_ltx_video", false},
                                                    {"config.head_cnt", 0},
                                                    {"config.head_size", 0},
                                                    {"config.rotary_ndims", head_size},
                                                    {"config.gather_position_arg_id", 0}});
        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, param_cos, param_sin});
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTestsF,
                         ConvertToROPECohereTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

namespace {
// Builds the decomposed "slice-assign" RoPE subgraph that RoPEFusionSliceAssign targets:
//   x[1,S,H,D] -> VariadicSplit(-1,[D/2,D/2]) -> x1,x2
//   out1 = x1*cos - x2*sin   (Subtract, or Add of x2*sin*(-1) when add_negated_form)
//   out2 = x2*cos + x1*sin
//   scatter1 = ScatterNDUpdate(zeros[total], idx1, reshape(out1,[N/2]))
//   scatter2 = ScatterNDUpdate(scatter1,    idx2, reshape(out2,[N/2]))
//   result   = reshape(scatter2, [1,S,H,D])
// cos_sin_shape lets tests exercise the cos/sin guard (rank 2..4 with last dim D/2 == valid).
// flatten_result=true makes the final reshape flatten to [B,S,H*D] (result shape != x shape), which
// exercises the pass's !replace_root branch (rebuild the final Reshape); false keeps the identity
// [B,S,H,D] shape (replace_root branch).
// inferred_split_len=true builds the split as [D/2, -1] (the -1 "infer remaining dim" sentinel),
// which is what real PyTorch exports emit (e.g. SmolVLA) instead of the explicit [D/2, D/2].
std::shared_ptr<ov::Model> make_slice_assign_rope_model(bool add_negated_form,
                                                        const ov::PartialShape& cos_sin_shape,
                                                        bool flatten_result = false,
                                                        bool i32_indices = false,
                                                        bool inferred_split_len = false) {
    using namespace ov;
    const int batch = 1, seq = 2, heads = 2, dim = 4, half = dim / 2;
    const int total = batch * seq * heads * dim, half_elems = total / 2;

    auto x = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq, heads, dim});
    auto cos = std::make_shared<opset1::Parameter>(element::f32, cos_sin_shape);
    auto sin = std::make_shared<opset1::Parameter>(element::f32, cos_sin_shape);

    auto split_axis = makeConst(element::i64, {}, std::vector<int64_t>{-1});
    auto split_len = makeConst(element::i64,
                               {2},
                               inferred_split_len ? std::vector<int64_t>{half, -1} : std::vector<int64_t>{half, half});
    auto split = makeOP<opset1::VariadicSplit>({x, split_axis, split_len});

    auto mul_x1_cos = makeOP<opset1::Multiply>({split->output(0), cos}, {{"auto_broadcast", "numpy"}});
    auto mul_x2_sin = makeOP<opset1::Multiply>({split->output(1), sin}, {{"auto_broadcast", "numpy"}});
    std::shared_ptr<Node> out1;
    if (add_negated_form) {
        auto neg = makeConst(element::f32, {}, std::vector<float>{-1.0f});
        auto neg_x2_sin = makeOP<opset1::Multiply>({mul_x2_sin, neg}, {{"auto_broadcast", "numpy"}});
        out1 = makeOP<opset1::Add>({mul_x1_cos, neg_x2_sin}, {{"auto_broadcast", "numpy"}});
    } else {
        out1 = makeOP<opset1::Subtract>({mul_x1_cos, mul_x2_sin}, {{"auto_broadcast", "numpy"}});
    }
    auto mul_x2_cos = makeOP<opset1::Multiply>({split->output(1), cos}, {{"auto_broadcast", "numpy"}});
    auto mul_x1_sin = makeOP<opset1::Multiply>({split->output(0), sin}, {{"auto_broadcast", "numpy"}});
    auto out2 = makeOP<opset1::Add>({mul_x2_cos, mul_x1_sin}, {{"auto_broadcast", "numpy"}});

    std::vector<int64_t> idx1v(half_elems), idx2v(half_elems);
    for (int k = 0; k < half_elems; ++k) {
        idx1v[k] = (k / half) * dim + (k % half);
        idx2v[k] = idx1v[k] + half;
    }
    const Shape idx_shape{static_cast<size_t>(half_elems), 1};
    auto make_idx = [&](const std::vector<int64_t>& v) -> std::shared_ptr<Node> {
        if (i32_indices)
            return makeConst(element::i32, idx_shape, std::vector<int32_t>(v.begin(), v.end()));
        return makeConst(element::i64, idx_shape, v);
    };
    auto zeros = makeConst(element::f32, {static_cast<size_t>(total)}, std::vector<float>(total, 0.0f));
    auto upd_shape = makeConst(element::i64, {1}, std::vector<int64_t>{half_elems});
    auto upd1 = makeOP<opset1::Reshape>({out1, upd_shape}, {{"special_zero", false}});
    auto idx1 = make_idx(idx1v);
    auto scatter1 = makeOP<op::v3::ScatterNDUpdate>({zeros, idx1, upd1});
    auto upd2 = makeOP<opset1::Reshape>({out2, upd_shape}, {{"special_zero", false}});
    auto idx2 = make_idx(idx2v);
    auto scatter2 = makeOP<op::v3::ScatterNDUpdate>({scatter1, idx2, upd2});
    std::shared_ptr<Node> result;
    if (flatten_result) {
        auto out_shape = makeConst(element::i64, {3}, std::vector<int64_t>{batch, seq, heads * dim});
        result = makeOP<opset1::Reshape>({scatter2, out_shape}, {{"special_zero", false}});
    } else {
        auto out_shape = makeConst(element::i64, {4}, std::vector<int64_t>{batch, seq, heads, dim});
        result = makeOP<opset1::Reshape>({scatter2, out_shape}, {{"special_zero", false}});
    }

    return std::make_shared<Model>(OutputVector{result}, ParameterVector{x, cos, sin});
}

std::shared_ptr<ov::Model> make_fused_rope_ref(bool flatten_result = false) {
    using namespace ov;
    const int batch = 1, seq = 2, heads = 2, dim = 4;
    auto x = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq, heads, dim});
    auto cos = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq, 1, dim / 2});
    auto sin = std::make_shared<opset1::Parameter>(element::f32, PartialShape{batch, seq, 1, dim / 2});
    std::shared_ptr<Node> rope = makeOP<op::internal::RoPE>({x, cos, sin},
                                                            {{"config.slice_start", 0},
                                                             {"config.slice_stop", 0},
                                                             {"config.input_trans0213", false},
                                                             {"config.input_interleaved", false},
                                                             {"config.output_trans0213", false},
                                                             {"config.is_interleaved", false},
                                                             {"config.rotary_ndims", dim},
                                                             {"config.cos_sin_ndims", dim / 2},
                                                             {"config.is_chatglm", false},
                                                             {"config.support_2d_rope", false},
                                                             {"config.support_3d_rope", false},
                                                             {"config.is_qwen", false},
                                                             {"config.use_rope_cache", false},
                                                             {"config.is_ltx_video", false},
                                                             {"config.head_cnt", 0},
                                                             {"config.head_size", 0},
                                                             {"config.gather_position_arg_id", 0}});
    if (flatten_result) {
        auto out_shape = makeConst(element::i64, {3}, std::vector<int64_t>{batch, seq, heads * dim});
        rope = makeOP<opset1::Reshape>({rope, out_shape}, {{"special_zero", false}});
    }
    return std::make_shared<Model>(OutputVector{rope}, ParameterVector{x, cos, sin});
}
}  // namespace

TEST_F(TransformationTestsF, ConvertToROPE_SliceAssign_Subtract) {
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    model = make_slice_assign_rope_model(/*add_negated_form=*/false, /*cos_sin_shape=*/{1, 2, 1, 2});
    manager.register_pass<ov::pass::RoPEFusion>();
    model_ref = make_fused_rope_ref();
}

TEST_F(TransformationTestsF, ConvertToROPE_SliceAssign_AddNegated) {
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    model = make_slice_assign_rope_model(/*add_negated_form=*/true, /*cos_sin_shape=*/{1, 2, 1, 2});
    manager.register_pass<ov::pass::RoPEFusion>();
    model_ref = make_fused_rope_ref();
}

TEST_F(TransformationTestsF, ConvertToROPE_SliceAssign_InferredSplitLength) {
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    model = make_slice_assign_rope_model(/*add_negated_form=*/false,
                                         /*cos_sin_shape=*/{1, 2, 1, 2},
                                         /*flatten_result=*/false,
                                         /*i32_indices=*/false,
                                         /*inferred_split_len=*/true);
    manager.register_pass<ov::pass::RoPEFusion>();
    model_ref = make_fused_rope_ref();
}

TEST_F(TransformationTestsF, ConvertToROPE_SliceAssign_FlattenedResult) {
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    model = make_slice_assign_rope_model(/*add_negated_form=*/false,
                                         /*cos_sin_shape=*/{1, 2, 1, 2},
                                         /*flatten_result=*/true);
    manager.register_pass<ov::pass::RoPEFusion>();
    model_ref = make_fused_rope_ref(/*flatten_result=*/true);
}

TEST_F(TransformationTestsF, ConvertToROPE_SliceAssign_I32Indices) {
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    model = make_slice_assign_rope_model(/*add_negated_form=*/false,
                                         /*cos_sin_shape=*/{1, 2, 1, 2},
                                         /*flatten_result=*/false,
                                         /*i32_indices=*/true);
    manager.register_pass<ov::pass::RoPEFusion>();
    model_ref = make_fused_rope_ref();
}

namespace {

constexpr size_t interleaved_heads = 2, interleaved_seq = 4, interleaved_head_size = 8;

enum class InterleavedEvenHalf { SubtractX0First, SubtractX1First, AddNegatedProduct };

std::ostream& operator<<(std::ostream& os, InterleavedEvenHalf form) {
    switch (form) {
    case InterleavedEvenHalf::SubtractX0First:
        return os << "SubtractX0First";
    case InterleavedEvenHalf::SubtractX1First:
        return os << "SubtractX1First";
    default:
        return os << "AddNegatedProduct";
    }
}

std::vector<float> make_interleaved_table(float start, float sign = 1.f, float scale = 1.f) {
    std::vector<float> values(interleaved_seq * interleaved_head_size / 2);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = sign * (start + 0.01f * static_cast<float>(i)) * scale;
    return values;
}

std::shared_ptr<v0::Constant> make_interleaved_table_const(const std::vector<float>& values, size_t last_dim) {
    return v0::Constant::create(ov::element::f32, ov::Shape{1, 1, interleaved_seq, last_dim}, values);
}

// t0..t3 = make_interleaved_table(0.1 .. 0.4)
ov::NodeVector make_gather_interleaved_rope_inputs() {
    ov::NodeVector tables;
    for (size_t i = 0; i < 4; ++i)
        tables.push_back(make_interleaved_table_const(make_interleaved_table(0.1f * static_cast<float>(i + 1)),
                                                      interleaved_head_size / 2));
    return tables;
}

// Interleaved RoPE with pairs read by Gather:
//   y0 = x0 * t0 - x1 * t1 (written as `form`),   y1 = x0 * t2 + x1 * t3
// output_scale != 1 multiplies the interleaved pairs by a scalar before the final Reshape
ov::Output<ov::Node> make_gather_interleaved_rope(const ov::Output<ov::Node>& x,
                                                  InterleavedEvenHalf form,
                                                  int64_t odd_x1_index = 1,
                                                  const ov::NodeVector& tables = make_gather_interleaved_rope_inputs(),
                                                  float output_scale = 1.f,
                                                  const ov::Shape& output_scale_shape = {}) {
    constexpr size_t half = interleaved_head_size / 2;
    auto table = [&](size_t i) {
        return tables[i];
    };
    auto pairs = std::make_shared<v1::Reshape>(
        x,
        v0::Constant::create(ov::element::i64,
                             ov::Shape{5},
                             std::vector<int64_t>{0, interleaved_heads, interleaved_seq, half, 2}),
        true);
    auto element = [&](int64_t index) {
        return std::make_shared<ov::op::v8::Gather>(pairs,
                                                    v0::Constant::create(ov::element::i64, ov::Shape{}, {index}),
                                                    v0::Constant::create(ov::element::i64, ov::Shape{}, {-1}));
    };
    auto x0_t0 = std::make_shared<v1::Multiply>(element(0), table(0));
    auto x1_t1 = std::make_shared<v1::Multiply>(element(1), table(1));
    std::shared_ptr<ov::Node> y0;
    switch (form) {
    case InterleavedEvenHalf::SubtractX0First:
        y0 = std::make_shared<v1::Subtract>(x0_t0, x1_t1);
        break;
    case InterleavedEvenHalf::SubtractX1First:
        // x1 * (-t1) - x0 * (-t0) == x0 * t0 - x1 * t1
        y0 = std::make_shared<v1::Subtract>(
            std::make_shared<v1::Multiply>(element(1),
                                           make_interleaved_table_const(make_interleaved_table(0.2f, -1.f), half)),
            std::make_shared<v1::Multiply>(element(0),
                                           make_interleaved_table_const(make_interleaved_table(0.1f, -1.f), half)));
        break;
    default:
        y0 = std::make_shared<v1::Add>(
            x0_t0,
            std::make_shared<v1::Multiply>(x1_t1, v0::Constant::create(ov::element::f32, ov::Shape{}, {-1.f})));
    }
    auto y1 = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(element(0), table(2)),
                                        std::make_shared<v1::Multiply>(element(odd_x1_index), table(3)));
    auto unsqueeze_last = [](const ov::Output<ov::Node>& value) {
        return std::make_shared<v0::Unsqueeze>(value, v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}));
    };
    ov::Output<ov::Node> concat =
        std::make_shared<v0::Concat>(ov::OutputVector{unsqueeze_last(y0), unsqueeze_last(y1)}, -1);
    if (output_scale != 1.f) {
        concat =
            std::make_shared<v1::Multiply>(concat,
                                           v0::Constant::create(ov::element::f32, output_scale_shape, {output_scale}));
    }
    return std::make_shared<v1::Reshape>(
        concat,
        v0::Constant::create(ov::element::i64,
                             ov::Shape{4},
                             std::vector<int64_t>{0, interleaved_heads, interleaved_seq, interleaved_head_size}),
        true);
}

// cos = interleave(t0, t3) * scale, sin = interleave(t1, t2) * scale, shared by all RoPEs
ov::OutputVector make_gather_interleaved_rope_tables(float scale = 1.f) {
    auto interleave = [](const std::vector<float>& even, const std::vector<float>& odd) {
        std::vector<float> out;
        for (size_t i = 0; i < even.size(); ++i) {
            out.push_back(even[i]);
            out.push_back(odd[i]);
        }
        return make_interleaved_table_const(out, interleaved_head_size);
    };
    return {interleave(make_interleaved_table(0.1f, 1.f, scale), make_interleaved_table(0.4f, 1.f, scale)),
            interleave(make_interleaved_table(0.2f, 1.f, scale), make_interleaved_table(0.3f, 1.f, scale))};
}

ov::Output<ov::Node> make_gather_interleaved_rope_ref(const ov::Output<ov::Node>& x, const ov::OutputVector& cos_sin) {
    ov::op::internal::RoPE::Config config;
    config.head_cnt = interleaved_heads;
    config.head_size = interleaved_head_size;
    config.rotary_ndims = interleaved_head_size;
    config.cos_sin_ndims = interleaved_head_size;
    config.is_interleaved = true;
    return std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{x, cos_sin[0], cos_sin[1]}, config);
}

using RoPEFusionInterleavedGatherParams = std::tuple<InterleavedEvenHalf, ov::Dimension>;

class RoPEFusionInterleavedGatherTest : public TransformationTestsF,
                                        public WithParamInterface<RoPEFusionInterleavedGatherParams> {
public:
    RoPEFusionInterleavedGatherTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<RoPEFusionInterleavedGatherParams>& info) {
        const auto& [form, batch] = info.param;
        std::ostringstream name;
        name << form << "_batch=" << (batch.is_static() ? std::to_string(batch.get_length()) : "dynamic");
        return name.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::RoPEFusion>();
    }

    static ov::PartialShape x_shape(const ov::Dimension& batch) {
        return {batch, interleaved_heads, interleaved_seq, interleaved_head_size};
    }
};

TEST_P(RoPEFusionInterleavedGatherTest, Fused) {
    const auto& [form, batch] = GetParam();
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, x_shape(batch));
        model = std::make_shared<ov::Model>(ov::OutputVector{make_gather_interleaved_rope(x, form)},
                                            ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, x_shape(batch));
        model_ref = std::make_shared<ov::Model>(
            ov::OutputVector{make_gather_interleaved_rope_ref(x, make_gather_interleaved_rope_tables())},
            ov::ParameterVector{x});
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_RoPEFusionInterleavedGather,
                         RoPEFusionInterleavedGatherTest,
                         Combine(Values(InterleavedEvenHalf::SubtractX0First,
                                        InterleavedEvenHalf::SubtractX1First,
                                        InterleavedEvenHalf::AddNegatedProduct),
                                 Values(ov::Dimension(1), ov::Dimension::dynamic())),
                         RoPEFusionInterleavedGatherTest::getTestCaseName);

class RoPEFusionInterleavedGatherSingleTest : public TransformationTestsF {
public:
    RoPEFusionInterleavedGatherSingleTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::RoPEFusion>();
    }
};

// RoPEs that use the same tables (e.g. on query and key) share the new cos/sin tables as well
TEST_F(RoPEFusionInterleavedGatherSingleTest, TablesSharedByRoPEs) {
    const ov::PartialShape shape{1, interleaved_heads, interleaved_seq, interleaved_head_size};
    {
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        auto k = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto tables = make_gather_interleaved_rope_inputs();
        auto rope_q = make_gather_interleaved_rope(q, InterleavedEvenHalf::SubtractX0First, 1, tables);
        auto rope_k = make_gather_interleaved_rope(k, InterleavedEvenHalf::SubtractX0First, 1, tables);
        model = std::make_shared<ov::Model>(ov::OutputVector{rope_q, rope_k}, ov::ParameterVector{q, k});
    }
    {
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        auto k = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        const auto cos_sin = make_gather_interleaved_rope_tables();
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_gather_interleaved_rope_ref(q, cos_sin),
                                                                 make_gather_interleaved_rope_ref(k, cos_sin)},
                                                ov::ParameterVector{q, k});
    }
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
}

// RoPE is linear in cos/sin, so a scalar applied before the final Reshape is folded into the tables
TEST_F(RoPEFusionInterleavedGatherSingleTest, ScaledOutput) {
    const ov::PartialShape shape{1, interleaved_heads, interleaved_seq, interleaved_head_size};
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        auto rope = make_gather_interleaved_rope(x,
                                                 InterleavedEvenHalf::SubtractX0First,
                                                 1,
                                                 make_gather_interleaved_rope_inputs(),
                                                 0.5f);
        model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        model_ref = std::make_shared<ov::Model>(
            ov::OutputVector{make_gather_interleaved_rope_ref(x, make_gather_interleaved_rope_tables(0.5f))},
            ov::ParameterVector{x});
    }
}

// A single-element output scale of rank 5 is folded the same way and keeps the tables 4D
TEST_F(RoPEFusionInterleavedGatherSingleTest, ScaledOutputRank5) {
    const ov::PartialShape shape{1, interleaved_heads, interleaved_seq, interleaved_head_size};
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        auto rope = make_gather_interleaved_rope(x,
                                                 InterleavedEvenHalf::SubtractX0First,
                                                 1,
                                                 make_gather_interleaved_rope_inputs(),
                                                 0.5f,
                                                 ov::Shape{1, 1, 1, 1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        model_ref = std::make_shared<ov::Model>(
            ov::OutputVector{make_gather_interleaved_rope_ref(x, make_gather_interleaved_rope_tables(0.5f))},
            ov::ParameterVector{x});
    }
}

// cos tables per position and sin tables broadcast along the sequence: RoPE indexes both with the cos offsets
TEST_F(RoPEFusionInterleavedGatherSingleTest, MixedTableBroadcastNotFused) {
    auto x =
        std::make_shared<v0::Parameter>(ov::element::f32,
                                        ov::PartialShape{1, interleaved_heads, interleaved_seq, interleaved_head_size});
    auto tables = make_gather_interleaved_rope_inputs();
    for (const size_t i : {size_t{1}, size_t{2}}) {
        tables[i] = v0::Constant::create(ov::element::f32,
                                         ov::Shape{1, 1, 1, interleaved_head_size / 2},
                                         std::vector<float>(interleaved_head_size / 2, 0.5f));
    }
    model = std::make_shared<ov::Model>(
        ov::OutputVector{make_gather_interleaved_rope(x, InterleavedEvenHalf::SubtractX0First, 1, tables)},
        ov::ParameterVector{x});
}

// Both products of the odd half read the same element of each pair: not a rotation
TEST_F(RoPEFusionInterleavedGatherSingleTest, SamePairElementNotFused) {
    auto x =
        std::make_shared<v0::Parameter>(ov::element::f32,
                                        ov::PartialShape{1, interleaved_heads, interleaved_seq, interleaved_head_size});
    model = std::make_shared<ov::Model>(
        ov::OutputVector{make_gather_interleaved_rope(x, InterleavedEvenHalf::SubtractX0First, 0)},
        ov::ParameterVector{x});
}

// Tables are shared within one run only: a pass object run on two models with the same source tables gives each
// model its own cos/sin tables
TEST(TransformationTests, RoPEFusionInterleavedGatherTablesNotSharedAcrossModels) {
    const auto tables = make_gather_interleaved_rope_inputs();
    auto make_model = [&]() {
        auto x = std::make_shared<v0::Parameter>(
            ov::element::f32,
            ov::PartialShape{1, interleaved_heads, interleaved_seq, interleaved_head_size});
        return std::make_shared<ov::Model>(
            ov::OutputVector{make_gather_interleaved_rope(x, InterleavedEvenHalf::SubtractX0First, 1, tables)},
            ov::ParameterVector{x});
    };
    auto rope_of = [](const std::shared_ptr<ov::Model>& model) {
        return ov::as_type_ptr<ov::op::internal::RoPE>(model->get_results()[0]->get_input_node_shared_ptr(0));
    };
    auto first = make_model();
    auto second = make_model();

    ov::pass::RoPEFusionInterleavedGather pass;
    ASSERT_TRUE(pass.run_on_model(first));
    ASSERT_TRUE(pass.run_on_model(second));

    const auto first_rope = rope_of(first);
    const auto second_rope = rope_of(second);
    ASSERT_NE(first_rope, nullptr);
    ASSERT_NE(second_rope, nullptr);
    for (const size_t i : {size_t{1}, size_t{2}}) {
        EXPECT_NE(first_rope->get_input_node_ptr(i), second_rope->get_input_node_ptr(i));
    }
}

}  // namespace