// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/rotary_pos_emb.hpp"

#include <cmath>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/opsets/opset3_decl.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/runtime/properties.hpp"
#include "transformations/utils/gen_pattern.hpp"

using namespace ov::gen_pattern;
using namespace ov;

namespace ov {
namespace test {

namespace {

ov::Tensor create_i32_tensor(const ov::Shape& shape, int start, int step = 1) {
    auto tensor = ov::Tensor(ov::element::i32, shape);
    auto* ptr = static_cast<int32_t*>(tensor.data());
    for (size_t i = 0; i < tensor.get_size(); i++) {
        ptr[i] = start;
        start += step;
    }
    return tensor;
}

}  // namespace

std::shared_ptr<ov::Model> RoPETestFlux::build_rope_flux(int batch,
                                                         int seq_length,
                                                         int num_head,
                                                         int ndims,
                                                         ov::element::Type element_type) {
    auto x = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{batch, num_head, seq_length, ndims});
    auto t_cos = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, 1, seq_length, ndims});
    auto t_sin = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, 1, seq_length, ndims});

    auto x1_shape = makeConst(element::i64, ov::Shape({5}), {0, num_head, 0, -1, 2});
    auto x1 = std::make_shared<ov::op::v1::Reshape>(x, x1_shape, true);

    auto split_axis = makeConst(element::i64, ov::Shape(), {-1});
    auto split = std::make_shared<ov::op::v1::Split>(x1, split_axis, 2);

    auto minus_one = makeConst(element_type, ov::Shape({}), {-1.0f});
    auto x1_1_neg = std::make_shared<ov::op::v1::Multiply>(split->output(1), minus_one);

    auto x2 = std::make_shared<ov::op::v0::Concat>(OutputVector{x1_1_neg->output(0), split->output(0)}, -1);

    auto x3_shape = makeConst(element::i64, ov::Shape({4}), {0, num_head, 0, ndims});
    auto x3 = std::make_shared<ov::op::v1::Reshape>(x2, x3_shape, true);

    auto y1 = std::make_shared<ov::op::v1::Multiply>(x, t_cos);
    auto y2 = std::make_shared<ov::op::v1::Multiply>(x3, t_sin);
    auto y = std::make_shared<ov::op::v1::Add>(y1, y2);

    return std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x, t_cos, t_sin});
}

void RoPETestFlux::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;

    auto cos_data = in_data;
    cos_data.seed = 10;

    auto sin_data = in_data;
    sin_data.seed = 20;

    ov::Tensor t_input =
        utils::create_and_fill_tensor(funcInputs[0].get_element_type(), targetInputStaticShapes[0], in_data);
    ov::Tensor t_cos =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), targetInputStaticShapes[1], cos_data);
    ov::Tensor t_sin =
        utils::create_and_fill_tensor(funcInputs[2].get_element_type(), targetInputStaticShapes[2], sin_data);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_sin});
}

void RoPETestFlux::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const size_t max_position_embeddings = 2048;
    const size_t ndims = 128;
    const size_t num_head = 24;

    std::vector<InputShape> input_shapes = {
        {{batch, num_head, seq_length, ndims}, {{batch, num_head, seq_length, ndims}}},
        {{1, 1, seq_length, ndims}, {{1, 1, seq_length, ndims}}},
        {{1, 1, seq_length, ndims}, {{1, 1, seq_length, ndims}}}};
    init_input_shapes(input_shapes);
    function = build_rope_flux(batch, -1, num_head, ndims, element_type);
}

std::string RoPETestFlux::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << ",element_type=" << element_type.to_string();
    return result.str();
}

std::shared_ptr<ov::Model> RoPETestQwenVL::buildROPE_QwenVL(ov::element::Type element_type,
                                                            ov::PartialShape input_shape,
                                                            ov::PartialShape cos_shape,
                                                            ov::PartialShape sin_shape,
                                                            std::string split_op_type) {
    auto input = std::make_shared<opset1::Parameter>(element_type, input_shape);
    auto cos_cache = std::make_shared<opset1::Parameter>(element_type, cos_shape);
    auto cos_mul = makeOP<opset1::Multiply>({input, cos_cache}, {{"auto_broadcast", "numpy"}});
    auto sin_cache = std::make_shared<opset1::Parameter>(element_type, sin_shape);
    const int rotary_ndims = input_shape[2].get_length();
    auto neg_constant = makeConst(element_type, ov::Shape({ 1, 1, 1}), {-1});
    ov::Output<ov::Node> cat_Concat;
    if (split_op_type == "VariadicSplit") {
        auto split = makeOP<ov::opset1::VariadicSplit>({input, {2}, {rotary_ndims / 2, rotary_ndims / 2}});
        auto neg_Multiply =
            makeOP<ov::opset1::Multiply>({split->output(1), neg_constant}, {{"auto_broadcast", "numpy"}});
        cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, split->output(0)}, {{"axis", -1}});
    } else if (split_op_type == "Slice") {
        auto slice_right_part = makeOP<ov::opset8::Slice>({input, {rotary_ndims / 2}, {INT_MAX}, {1}, {2}});
        auto slice_left_part = makeOP<ov::opset8::Slice>({input, {0}, {rotary_ndims / 2}, {1}, {2}});
        auto neg_Multiply =
            makeOP<ov::opset1::Multiply>({slice_right_part, neg_constant}, {{"auto_broadcast", "numpy"}});
        cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, slice_left_part}, {{"axis", -1}});
    } else if (split_op_type == "StridedSlice") {
        auto slice_right_part = makeOP<ov::opset1::StridedSlice>({input, {0, 0, rotary_ndims / 2},
                                                                     {0, 0, INT_MAX},
                                                                     {1, 1, 1}},
                                                                 {{"begin_mask", {1, 1, 0}},
                                                                  {"end_mask", {1, 1, 0}},
                                                                  {"new_axis_mask", {}},
                                                                  {"shrink_axis_mask", {}},
                                                                  {"ellipsis_mask", {}}});
        auto slice_left_part = makeOP<ov::opset1::StridedSlice>({input, {0, 0, 0},
                                                                     {0, 0, rotary_ndims / 2},
                                                                     {1, 1, 1}},
                                                                {{"begin_mask", {1, 1, 0}},
                                                                 {"end_mask", {1, 1, 0}},
                                                                 {"new_axis_mask", {}},
                                                                 {"shrink_axis_mask", {}},
                                                                 {"ellipsis_mask", {}}});
        auto neg_Multiply =
            makeOP<ov::opset1::Multiply>({slice_right_part, neg_constant}, {{"auto_broadcast", "numpy"}});
        cat_Concat = makeOP<ov::opset1::Concat>({neg_Multiply, slice_left_part}, {{"axis", -1}});
    } else {
      return nullptr;
    }
    auto sin_mul = makeOP<ov::opset1::Multiply>({cat_Concat, sin_cache}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<ov::opset1::Add>({cos_mul, sin_mul}, {{"auto_broadcast", "numpy"}});
    ov::ParameterVector parameters = ov::ParameterVector{input, cos_cache, sin_cache};
    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, parameters);
}

void RoPETestQwenVL::SetUp() {
    const auto& [element_type, _targetDevice, split_op_type] = this->GetParam();
    targetDevice = _targetDevice;
    ov::PartialShape input_shape = PartialShape({-1, 16, 80});
    ov::PartialShape cos_shape = PartialShape({-1, 1, 80});
    ov::PartialShape sin_shape = PartialShape({-1, 1, 80});
    InputShape input_shape_value = {input_shape, {Shape{80, 16, 80}}};
    InputShape cos_shape_value = {cos_shape, {Shape{80, 1, 80}}};
    InputShape sin_shape_value = {sin_shape, {Shape{80, 1, 80}}};
    init_input_shapes({input_shape_value, cos_shape_value, sin_shape_value});
    function = buildROPE_QwenVL(element_type, input_shape, cos_shape, sin_shape, split_op_type);
    ASSERT_TRUE(function != nullptr);
}

std::string RoPETestQwenVL::getTestCaseName(const testing::TestParamInfo<rope_params_qwenvit>& obj) {
    const auto& [element_type, targetDevice, split_op_type] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << ",element_type=" << element_type.to_string()
           << ",split_op_type=" << split_op_type;
    return result.str();
}

ov::OutputVector RoPETestLlama2StridedSlice::makeCosSinCache(int max_position_embeddings, int rotary_ndims) {
    std::vector<float> lut_sin(max_position_embeddings * rotary_ndims, 0.0f);
    std::vector<float> lut_cos(max_position_embeddings * rotary_ndims, 0.0f);

    // rotate_half style cos/sin table:
    //   y1 = cos(m*xita_i) * x1 - sin(m*xita_i) * x2
    //   y2 = cos(m*xita_i) * x2 + sin(m*xita_i) * x1
    //
    for (int i = 0, k = 0; i < rotary_ndims; i += 2, k++) {
        auto xita_i = 1.0 / std::pow(10000.0, static_cast<double>(i) / rotary_ndims);
        float* psin = lut_sin.data();
        float* pcos = lut_cos.data();
        for (int m = 0; m < max_position_embeddings; m++, psin += rotary_ndims, pcos += rotary_ndims) {
            auto vsin = std::sin(xita_i * m);
            auto vcos = std::cos(xita_i * m);
            pcos[k] = pcos[k + rotary_ndims / 2] = vcos;
            psin[k] = psin[k + rotary_ndims / 2] = vsin;
        }
    }
    auto shape = ov::Shape({1, 1, static_cast<size_t>(max_position_embeddings), static_cast<size_t>(rotary_ndims)});
    auto Cos = makeConst(ov::element::f32, shape, lut_cos);
    auto Sin = makeConst(ov::element::f32, shape, lut_sin);
    return {Cos, Sin};
}

std::shared_ptr<ov::Model> RoPETestLlama2StridedSlice::buildROPE_Llama2(int batch,
                                                                        int seq_length,
                                                                        int max_position_embeddings,
                                                                        int num_head,
                                                                        int ndims) {
    auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, PartialShape{batch, -1, num_head, ndims});
    auto pos_id_end = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{});
    auto pos_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, PartialShape{1, -1});

    auto cos_sin_cache = makeCosSinCache(max_position_embeddings, ndims);
    auto Constant582 = cos_sin_cache[0];
    auto Constant585 = cos_sin_cache[1];

    // concat KV length
    auto transpose_Transpose = makeOP<ov::op::v1::Transpose>({input, {0, 2, 1, 3}});
    auto slice_Unsqueeze_426 = makeOP<ov::op::v0::Unsqueeze>({pos_id_end, 0});
    auto ScatterUpdate_152236 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0}, {2}, slice_Unsqueeze_426, {0}});
    auto slice_Slice = makeOP<ov::op::v1::StridedSlice>({Constant582, {0, 0, 0}, ScatterUpdate_152236, {1, 1, 1}},
                                                        {{"begin_mask", {1, 1, 0}},
                                                         {"end_mask", {1, 1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
    auto squeeze_Squeeze = makeOP<ov::op::v0::Squeeze>({slice_Slice, 1});
    auto squeeze_Squeeze_435 = makeOP<ov::op::v0::Squeeze>({squeeze_Squeeze, 0});
    auto index_441_Gather = makeOP<ov::op::v8::Gather>({squeeze_Squeeze_435, pos_ids, 0}, {{"batch_dims", 0}});
    auto unsqueeze_Unsqueeze = makeOP<ov::op::v0::Unsqueeze>({index_441_Gather, 1});
    auto mul_Multiply =
        makeOP<ov::op::v1::Multiply>({transpose_Transpose, unsqueeze_Unsqueeze}, {{"auto_broadcast", "numpy"}});
    auto size_ShapeOf_448 = makeOP<ov::op::v3::ShapeOf>({transpose_Transpose}, {{"output_type", "i32"}});
    auto size_Gather_450 = makeOP<ov::op::v8::Gather>({size_ShapeOf_448, 3, 0}, {{"batch_dims", 0}});
    auto floor_divide_Divide =
        makeOP<ov::op::v1::Divide>({size_Gather_450, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
    auto floor_divide_Floor = makeOP<ov::op::v0::Floor>({floor_divide_Divide});
    auto slice_Unsqueeze_452 = makeOP<ov::op::v0::Unsqueeze>({floor_divide_Floor, 0});
    auto ScatterUpdate_152312 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0, 0}, {3}, slice_Unsqueeze_452, {0}});
    auto slice_Slice_459 = makeOP<ov::op::v1::StridedSlice>(
        {transpose_Transpose, ScatterUpdate_152312, {0ll, 0ll, 0ll, LLONG_MAX}, {1, 1, 1, 1}},
        {{"begin_mask", {1, 1, 1, 0}},
         {"end_mask", {1, 1, 1, 0}},
         {"new_axis_mask", {}},
         {"shrink_axis_mask", {}},
         {"ellipsis_mask", {}}});
    auto Constant_182988 = makeConst(element::f32,
                                     ov::Shape({
                                         1,
                                         1,
                                         1,
                                         1,
                                     }),
                                     {-1.000000f});
    auto neg_Multiply = makeOP<ov::op::v1::Multiply>({slice_Slice_459, Constant_182988}, {{"auto_broadcast", "numpy"}});
    auto ScatterUpdate_152368 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0, 0}, {3}, slice_Unsqueeze_452, {0}});
    auto slice_Slice2 =
        makeOP<ov::op::v1::StridedSlice>({transpose_Transpose, {0, 0, 0, 0}, ScatterUpdate_152368, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto cat_Concat = makeOP<ov::op::v0::Concat>({neg_Multiply, slice_Slice2}, {{"axis", -1}});
    auto ScatterUpdate_152421 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0}, {2}, slice_Unsqueeze_426, {0}});
    auto slice_Slice_433 = makeOP<ov::op::v1::StridedSlice>({Constant585, {0, 0, 0}, ScatterUpdate_152421, {1, 1, 1}},
                                                            {{"begin_mask", {1, 1, 0}},
                                                             {"end_mask", {1, 1, 0}},
                                                             {"new_axis_mask", {}},
                                                             {"shrink_axis_mask", {}},
                                                             {"ellipsis_mask", {}}});
    auto squeeze_Squeeze_436 = makeOP<ov::op::v0::Squeeze>({slice_Slice_433, 1});
    auto squeeze_Squeeze_437 = makeOP<ov::op::v0::Squeeze>({squeeze_Squeeze_436, 0});
    auto index_446_Gather = makeOP<ov::op::v8::Gather>({squeeze_Squeeze_437, pos_ids, 0}, {{"batch_dims", 0}});
    auto unsqueeze_Unsqueeze_447 = makeOP<ov::op::v0::Unsqueeze>({index_446_Gather, 1});
    auto mul_Multiply_463 =
        makeOP<ov::op::v1::Multiply>({cat_Concat, unsqueeze_Unsqueeze_447}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<ov::op::v1::Add>({mul_Multiply, mul_Multiply_463}, {{"auto_broadcast", "numpy"}});

    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, ov::ParameterVector{input, pos_id_end, pos_ids});
}

void RoPETestLlama2StridedSlice::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    const int position_id_start = 15;
    auto& input_shape = targetInputStaticShapes[0];
    auto seq_length = input_shape[1];

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;
    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, in_data);
    ov::Tensor t_position_id_end = create_i32_tensor(ov::Shape({}), position_id_start + seq_length);
    ov::Tensor t_position_ids = create_i32_tensor(ov::Shape({1, seq_length}), position_id_start);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_position_id_end});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_position_ids});
}

void RoPETestLlama2StridedSlice::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const size_t max_position_embeddings = 2048;
    const size_t ndims = 128;
    const size_t num_head = 32;

    InputShape inpShape = {{batch, seq_length, num_head, ndims}, {{batch, seq_length, num_head, ndims}}};
    init_input_shapes({inpShape});
    function = buildROPE_Llama2(batch, seq_length, max_position_embeddings, num_head, ndims);
}

std::string RoPETestLlama2StridedSlice::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << ",element_type=" << element_type.to_string();
    return result.str();
}

std::shared_ptr<ov::Model> RoPETestChatGLMStridedSlice::buildROPE_ChatGLM(int batch,
                                                                          int head_cnt,
                                                                          int rotary_dims,
                                                                          ov::element::Type element_type) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, batch, 4096 + 256 + 256});
    auto cos_sin_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{32768, 32, 2});
    auto position_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, PartialShape{-1, -1});

    auto __module_transformer_index_67_Gather =
        makeOP<opset8::Gather>({cos_sin_cache, position_ids, 0}, {{"batch_dims", 0}});
    auto __module_transformer_transpose_Transpose =
        makeOP<opset1::Transpose>({__module_transformer_index_67_Gather, {1, 0, 2, 3}});
    auto size_ShapeOf_110 =
        makeOP<opset3::ShapeOf>({__module_transformer_transpose_Transpose}, {{"output_type", "i32"}});
    auto __getitem___Gather = makeOP<opset8::Gather>({size_ShapeOf_110, -2, 0}, {{"batch_dims", 0}});
    auto mul_Multiply = makeOP<opset1::Multiply>({__getitem___Gather, 2}, {{"auto_broadcast", "numpy"}});
    auto slice_Unsqueeze_112 = makeOP<opset1::Unsqueeze>({mul_Multiply, 0});

    auto floordiv_Divide =
        makeOP<opset1::Divide>({mul_Multiply, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
    auto floordiv_Floor = makeOP<opset1::Floor>({floordiv_Divide});
    auto ListConstruct_126_Reshape_2 = makeOP<opset1::Reshape>({floordiv_Floor, {-1}}, {{"special_zero", false}});

    auto ListUnpack_321 = makeOP<opset1::VariadicSplit>({input, -1, {4096, 256, 256}});
    auto view_Reshape = makeOP<opset1::Reshape>({ListUnpack_321->output(0), {0, 0, 32, 128}}, {{"special_zero", true}});

    auto ScatterUpdate_229053 = makeOP<opset3::ScatterUpdate>({{0, 0, 0, 0}, {3}, slice_Unsqueeze_112, {0}});
    auto slice_Slice_357 =
        makeOP<opset1::StridedSlice>({view_Reshape, {0, 0, 0, 0}, ScatterUpdate_229053, {1, 1, 1, 1}},
                                     {{"begin_mask", {1, 1, 1, 0}},
                                      {"end_mask", {1, 1, 1, 0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto size_ShapeOf_346 = makeOP<opset3::ShapeOf>({view_Reshape}, {{"output_type", "i32"}});
    auto size_Gather_348 = makeOP<opset8::Gather>({size_ShapeOf_346, 0, 0}, {{"batch_dims", 0}});
    auto ListConstruct_372_Reshape = makeOP<opset1::Reshape>({size_Gather_348, {-1}}, {{"special_zero", false}});
    auto size_Gather_351 = makeOP<opset8::Gather>({size_ShapeOf_346, {2}, 0}, {{"batch_dims", 0}});
    auto ListConstruct_372_Concat =
        makeOP<opset1::Concat>({ListConstruct_372_Reshape, {-1}, size_Gather_351, ListConstruct_126_Reshape_2, {2}},
                               {{"axis", 0}});
    auto reshape_Reshape_373 =
        makeOP<opset1::Reshape>({slice_Slice_357, ListConstruct_372_Concat}, {{"special_zero", false}});
    auto select_Gather_381 = makeOP<opset8::Gather>({reshape_Reshape_373, 0, -1}, {{"batch_dims", 0}});
    auto slice_Unsqueeze_367 = makeOP<opset1::Unsqueeze>({size_Gather_348, 0});
    auto slice_Slice_369 =
        makeOP<opset1::StridedSlice>({__module_transformer_transpose_Transpose, {0}, slice_Unsqueeze_367, {1}},
                                     {{"begin_mask", {0}},
                                      {"end_mask", {0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto size_ShapeOf_374 = makeOP<opset3::ShapeOf>({reshape_Reshape_373}, {{"output_type", "i32"}});
    auto size_Gather_376 = makeOP<opset8::Gather>({size_ShapeOf_374, {3}, 0}, {{"batch_dims", 0}});
    auto ListConstruct_379_Concat =
        makeOP<opset1::Concat>({ListConstruct_372_Reshape, {-1}, {1}, size_Gather_376, {2}}, {{"axis", 0}});
    auto view_Reshape_380 =
        makeOP<opset1::Reshape>({slice_Slice_369, ListConstruct_379_Concat}, {{"special_zero", false}});
    auto select_Gather_382 = makeOP<opset8::Gather>({view_Reshape_380, 0, -1}, {{"batch_dims", 0}});
    auto mul_Multiply_383 =
        makeOP<opset1::Multiply>({select_Gather_381, select_Gather_382}, {{"auto_broadcast", "numpy"}});
    auto select_Gather_384 = makeOP<opset8::Gather>({reshape_Reshape_373, 1, -1}, {{"batch_dims", 0}});
    auto select_Gather_385 = makeOP<opset8::Gather>({view_Reshape_380, 1, -1}, {{"batch_dims", 0}});
    auto mul_Multiply_386 =
        makeOP<opset1::Multiply>({select_Gather_384, select_Gather_385}, {{"auto_broadcast", "numpy"}});
    auto sub_Subtract_389 =
        makeOP<opset1::Subtract>({mul_Multiply_383, mul_Multiply_386}, {{"auto_broadcast", "numpy"}});
    auto Unsqueeze_62716 = makeOP<opset1::Unsqueeze>({sub_Subtract_389, -1});
    auto mul_Multiply_391 =
        makeOP<opset1::Multiply>({select_Gather_384, select_Gather_382}, {{"auto_broadcast", "numpy"}});
    auto mul_Multiply_393 =
        makeOP<opset1::Multiply>({select_Gather_381, select_Gather_385}, {{"auto_broadcast", "numpy"}});
    auto add_Add_396 = makeOP<opset1::Add>({mul_Multiply_391, mul_Multiply_393}, {{"auto_broadcast", "numpy"}});
    auto Unsqueeze_62717 = makeOP<opset1::Unsqueeze>({add_Add_396, -1});
    auto stack_401 = makeOP<opset1::Concat>({Unsqueeze_62716, Unsqueeze_62717}, {{"axis", -1}});
    auto flatten_ShapeOf_402 = makeOP<opset3::ShapeOf>({stack_401}, {{"output_type", "i32"}});
    auto flatten_Slice_417 = makeOP<opset1::StridedSlice>({flatten_ShapeOf_402, {0}, {3}, {1}},
                                                          {{"begin_mask", {0}},
                                                           {"end_mask", {0}},
                                                           {"new_axis_mask", {}},
                                                           {"shrink_axis_mask", {}},
                                                           {"ellipsis_mask", {}}});
    auto flatten_Concat_420 = makeOP<opset1::Concat>({flatten_Slice_417, {-1}}, {{"axis", 0}});
    auto flatten_Reshape_421 = makeOP<opset1::Reshape>({stack_401, flatten_Concat_420}, {{"special_zero", true}});
    auto ScatterUpdate_229067 = makeOP<opset3::ScatterUpdate>({{0, 0, 0, 0}, {3}, slice_Unsqueeze_112, {0}});
    auto slice_Slice_363 =
        makeOP<opset1::StridedSlice>({view_Reshape, ScatterUpdate_229067, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                     {{"begin_mask", {1, 1, 1, 0}},
                                      {"end_mask", {1, 1, 1, 0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto cat_Concat_425 = makeOP<opset1::Concat>({flatten_Reshape_421, slice_Slice_363}, {{"axis", -1}});
    return std::make_shared<ov::Model>(ov::OutputVector{cat_Concat_425},
                                       ov::ParameterVector{input, cos_sin_cache, position_ids});
}

void RoPETestChatGLMStridedSlice::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    auto& input_shape = targetInputStaticShapes[0];
    auto seq_length = input_shape[0];

    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, 2, -1.0f, 32768);
    ov::Tensor t_cos_sin_cache =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), {32768, 32, 2}, 2, -1.0f, 32768);
    ov::Tensor t_position_ids = create_i32_tensor(ov::Shape({1, seq_length}), 15);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos_sin_cache});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_position_ids});
}

void RoPETestChatGLMStridedSlice::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const int num_head = 32;
    const int rotary_dims = 64;

    InputShape inpShape = {{-1, batch, 4096 + 256 + 256}, {{seq_length, batch, 4096 + 256 + 256}}};
    init_input_shapes({inpShape});
    function = buildROPE_ChatGLM(batch, num_head, rotary_dims, element_type);
}

std::string RoPETestChatGLMStridedSlice::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << ",element_type=" << element_type.to_string();
    return result.str();
}

std::shared_ptr<ov::Model> RoPETestQwen7bStridedSlice::buildROPE_QWen7b(bool specialReshape,
                                                                        ov::element::Type element_type) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, -1, 4096 + 4096 + 4096});
    auto cos_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, -1, 1, 128});
    auto sin_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, -1, 1, 128});

    auto ListUnpack_389_VariadicSplit = makeOP<opset1::VariadicSplit>({input, 2, {4096, 4096, -1}});
    auto view_Reshape =
        makeOP<opset1::Reshape>({ListUnpack_389_VariadicSplit->output(0), {0, 0, 32, 128}}, {{"special_zero", true}});
    auto size_ShapeOf_414 = makeOP<opset3::ShapeOf>({view_Reshape}, {{"output_type", "i32"}});
    auto size_Gather_416 = makeOP<opset8::Gather>({size_ShapeOf_414, 1, 0}, {{"batch_dims", 0}});
    auto neg_Multiply = makeOP<opset1::Multiply>({size_Gather_416, -1}, {{"auto_broadcast", "numpy"}});
    auto slice_Unsqueeze_422 = makeOP<opset1::Unsqueeze>({neg_Multiply, 0});
    auto ScatterUpdate_261437 = makeOP<opset3::ScatterUpdate>({{0, 0}, {1}, slice_Unsqueeze_422, {0}});
    auto slice_Slice_425 = makeOP<opset1::StridedSlice>({cos_cache, ScatterUpdate_261437, {0ll, LLONG_MAX}, {1, 1}},
                                                        {{"begin_mask", {1, 0}},
                                                         {"end_mask", {1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
    auto slice_Slice_431 = makeOP<opset1::StridedSlice>({slice_Slice_425, {0, 0, 0}, {0ll, 0ll, LLONG_MAX}, {1, 1, 1}},
                                                        {{"begin_mask", {1, 1, 0}},
                                                         {"end_mask", {1, 1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
    auto slice_Slice_437 =
        makeOP<opset1::StridedSlice>({slice_Slice_431, {0, 0, 0, 0}, {0ll, 0ll, 0ll, LLONG_MAX}, {1, 1, 1, 1}},
                                     {{"begin_mask", {1, 1, 1, 0}},
                                      {"end_mask", {1, 1, 1, 0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto size_ShapeOf_462 = makeOP<opset3::ShapeOf>({slice_Slice_437}, {{"output_type", "i32"}});
    auto size_Gather_464 = makeOP<opset8::Gather>({size_ShapeOf_462, {3}, 0}, {{"batch_dims", 0}});
    auto ScatterUpdate_261533 = makeOP<opset3::ScatterUpdate>({{0, 0, 0, 0}, {3}, size_Gather_464, {0}});
    auto slice_Slice_470 =
        makeOP<opset1::StridedSlice>({view_Reshape, {0, 0, 0, 0}, ScatterUpdate_261533, {1, 1, 1, 1}},
                                     {{"begin_mask", {1, 1, 1, 0}},
                                      {"end_mask", {1, 1, 1, 0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto mul_Multiply = makeOP<opset1::Multiply>({slice_Slice_470, slice_Slice_437}, {{"auto_broadcast", "numpy"}});
    auto size_ShapeOf_478 = makeOP<opset3::ShapeOf>({slice_Slice_470}, {{"output_type", "i32"}});
    auto Gather_239390 = makeOP<opset8::Gather>({size_ShapeOf_478, {0, 1, 2}, 0}, {{"batch_dims", 0}});
    auto size_Gather_489 = makeOP<opset8::Gather>({size_ShapeOf_478, 3, 0}, {{"batch_dims", 0}});
    auto floor_divide_Divide =
        makeOP<opset1::Divide>({size_Gather_489, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
    auto floor_divide_Floor = makeOP<opset1::Floor>({floor_divide_Divide});
    auto ListConstruct_493_Reshape_3 = makeOP<opset1::Reshape>({floor_divide_Floor, {-1}}, {{"special_zero", false}});
    auto ListConstruct_493_Concat =
        makeOP<opset1::Concat>({Gather_239390, {2}, ListConstruct_493_Reshape_3}, {{"axis", 0}});
    std::shared_ptr<ov::Node> reshape_Reshape = nullptr;
    if (specialReshape) {
        reshape_Reshape = makeOP<opset1::Reshape>({slice_Slice_470, {0, 0, 32, 2, 64}}, {{"special_zero", true}});
    } else {
        reshape_Reshape =
            makeOP<opset1::Reshape>({slice_Slice_470, ListConstruct_493_Concat}, {{"special_zero", false}});
    }
    auto ListUnpack_496_Split = makeOP<opset1::Split>({reshape_Reshape, -2}, {{"num_splits", 2}});
    auto ListUnpack_496_Squeeze_0 = makeOP<opset1::Squeeze>({ListUnpack_496_Split->output(1), -2});
    auto Constant_296840_compressed = makeConst(element::f16,
                                                ov::Shape({
                                                    1,
                                                    1,
                                                    1,
                                                    1,
                                                }),
                                                {-1});
    auto Constant_296840 =
        makeOP<opset1::Convert>({Constant_296840_compressed}, {{"destination_type", element_type.to_string()}});
    auto neg_Multiply_499 =
        makeOP<opset1::Multiply>({ListUnpack_496_Squeeze_0, Constant_296840}, {{"auto_broadcast", "numpy"}});
    auto ListUnpack_496_Squeeze = makeOP<opset1::Squeeze>({ListUnpack_496_Split->output(0), -2});
    auto cat_Concat = makeOP<opset1::Concat>({neg_Multiply_499, ListUnpack_496_Squeeze}, {{"axis", -1}});
    auto slice_Slice_449 = makeOP<opset1::StridedSlice>({sin_cache, ScatterUpdate_261437, {0ll, LLONG_MAX}, {1, 1}},
                                                        {{"begin_mask", {1, 0}},
                                                         {"end_mask", {1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
    auto slice_Slice_455 = makeOP<opset1::StridedSlice>({slice_Slice_449, {0, 0, 0}, {0ll, 0ll, LLONG_MAX}, {1, 1, 1}},
                                                        {{"begin_mask", {1, 1, 0}},
                                                         {"end_mask", {1, 1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
    auto slice_Slice_461 =
        makeOP<opset1::StridedSlice>({slice_Slice_455, {0, 0, 0, 0}, {0ll, 0ll, 0ll, LLONG_MAX}, {1, 1, 1, 1}},
                                     {{"begin_mask", {1, 1, 1, 0}},
                                      {"end_mask", {1, 1, 1, 0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto mul_Multiply_503 = makeOP<opset1::Multiply>({cat_Concat, slice_Slice_461}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<opset1::Add>({mul_Multiply, mul_Multiply_503}, {{"auto_broadcast", "numpy"}});
    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, ov::ParameterVector{input, cos_cache, sin_cache});
}

void RoPETestQwen7bStridedSlice::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    auto& input_shape = targetInputStaticShapes[0];

    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, 2, -1.0f, 32768);
    ov::Tensor t_cos_cache =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), {1, 4096, 1, 128}, 2, -1.0f, 32768);
    ov::Tensor t_sin_cache =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), {1, 4096, 1, 128}, 2, -1.0f, 32768);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos_cache});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_sin_cache});
}

void RoPETestQwen7bStridedSlice::SetUp() {
    const auto& [specialReshape, element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;
    const int batch = 128;
    const int seq_length = 7;
    InputShape inpShape = {{batch, -1, 4096 + 4096 + 4096}, {{batch, seq_length, 4096 + 4096 + 4096}}};
    init_input_shapes({inpShape});
    function = buildROPE_QWen7b(specialReshape, element_type);
}

std::string RoPETestQwen7bStridedSlice::getTestCaseName(const testing::TestParamInfo<rope_params_2>& obj) {
    const auto& [specialReshape, element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "specialReshape=" << specialReshape << "_"
           << "targetDevice=" << targetDevice << "_element_type=" << element_type.to_string();
    return result.str();
}

std::shared_ptr<ov::Model> RoPETestGPTJStridedSlice::buildROPE_GPTJ(int num_head,
                                                                    int hidden_dims,
                                                                    int rotary_dims,
                                                                    bool hasShapeOf,
                                                                    ov::element::Type element_type) {
    auto int32_max = std::numeric_limits<std::int32_t>::max();
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, -1, num_head, hidden_dims});
    auto sincos = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, -1, rotary_dims});

    auto slice_Slice_965 = makeOP<ov::op::v1::StridedSlice>({input, {0, 0, 0, 0}, {0, 0, 0, rotary_dims}, {1, 1, 1, 1}},
                                                            {{"begin_mask", {1, 1, 1, 0}},
                                                             {"end_mask", {1, 1, 1, 0}},
                                                             {"new_axis_mask", {}},
                                                             {"shrink_axis_mask", {}},
                                                             {"ellipsis_mask", {}}});
    slice_Slice_965->set_friendly_name("slice_Slice_965");

    auto varsplit = makeOP<ov::op::v1::VariadicSplit>({sincos, -1, {rotary_dims / 2, -1}});
    varsplit->set_output_size(2);
    varsplit->set_friendly_name("varsplit");
    auto unsqueeze_sin = makeOP<opset1::Unsqueeze>({varsplit->output(0), 2});
    auto unsqueeze_cos = makeOP<opset1::Unsqueeze>({varsplit->output(1), 2});
    std::vector<int32_t> gather_idx(rotary_dims, 1);
    int32_t v = 0;
    for (size_t i = 0; i < gather_idx.size(); i += 2, v++) {
        gather_idx[i] = v;
        gather_idx[i + 1] = v;
    }

    auto const_idx = makeConst(ov::element::i32, ov::Shape({static_cast<size_t>(rotary_dims)}), gather_idx);
    auto constant_155588 = makeConst(element_type,
                                     ov::Shape({
                                         1,
                                         1,
                                         1,
                                         1,
                                     }),
                                     {-1.000000f});
    auto repeat_interleave_sin = makeOP<opset8::Gather>({unsqueeze_sin, const_idx, 3}, {{"batch_dims", 0}});
    auto repeat_interleave_cos = makeOP<opset8::Gather>({unsqueeze_cos, const_idx, 3}, {{"batch_dims", 0}});
    repeat_interleave_sin->set_friendly_name("repeat_interleave_sin");
    repeat_interleave_cos->set_friendly_name("repeat_interleave_cos");
    // x interleave (-x[:,:,:, 1::2], x[:,:,:, 0::2])
    auto slice_Slice_1174 =
        makeOP<ov::op::v1::StridedSlice>({slice_Slice_965, {0, 0, 0, 1}, {0, 0, 0, int32_max}, {1, 1, 1, 2}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto neg_Multiply_1177 =
        makeOP<opset1::Multiply>({slice_Slice_1174, constant_155588}, {{"auto_broadcast", "numpy"}});
    auto Unsqueeze_65524 = makeOP<opset1::Unsqueeze>({neg_Multiply_1177, -1});

    auto slice_Slice_1168 =
        makeOP<ov::op::v1::StridedSlice>({slice_Slice_965, {0, 0, 0, 0}, {0, 0, 0, int32_max}, {1, 1, 1, 2}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto Unsqueeze_65525 = makeOP<opset1::Unsqueeze>({slice_Slice_1168, -1});
    auto stack_1182 = makeOP<opset1::Concat>({Unsqueeze_65524, Unsqueeze_65525}, {{"axis", -1}});
    auto flatten_Reshape_1198 =
        makeOP<opset1::Reshape>({stack_1182, {0, 0, num_head, rotary_dims}}, {{"special_zero", true}});
    // x*cos [B,L,H,ndims]
    auto mul_cos = makeOP<opset1::Multiply>({slice_Slice_965, repeat_interleave_cos}, {{"auto_broadcast", "numpy"}});
    mul_cos->set_friendly_name("mul_cos");
    auto mul_sin =
        makeOP<opset1::Multiply>({flatten_Reshape_1198, repeat_interleave_sin}, {{"auto_broadcast", "numpy"}});
    // *cos + *sin
    auto rotary_emb = makeOP<opset1::Add>({mul_cos, mul_sin}, {{"auto_broadcast", "numpy"}});

    auto slice_Slice_971 =
        makeOP<ov::op::v1::StridedSlice>({input, {0, 0, 0, rotary_dims}, {0, 0, 0, int32_max}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto cat_Concat_1211 = makeOP<opset1::Concat>({rotary_emb, slice_Slice_971}, {{"axis", -1}});
    auto permute_Transpose_1213 = makeOP<opset1::Transpose>({cat_Concat_1211, {0, 2, 1, 3}});
    ov::OutputVector model_output = {permute_Transpose_1213};
    if (hasShapeOf) {
        auto shapeOf = makeOP<opset1::ShapeOf>({rotary_emb}, {{"output_type", "i32"}});
        auto gather = makeOP<opset8::Gather>({shapeOf, {1}, 0}, {{"batch_dims", 0}});
        model_output.push_back(gather);
    }
    return std::make_shared<ov::Model>(model_output, ov::ParameterVector{input, sincos});
}

void RoPETestGPTJStridedSlice::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    auto& input_shape = targetInputStaticShapes[0];
    auto& sincos_shape = targetInputStaticShapes[1];
    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, 2, -1.0f, 32768);
    ov::Tensor t_cos_sin_cache =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), sincos_shape, 2, -1.0f, 32768);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos_sin_cache});
}

std::string RoPETestGPTJStridedSlice::getTestCaseName(const testing::TestParamInfo<rope_params_2>& obj) {
    const auto& [hasShapeOf, element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "hasShapeOf=" << hasShapeOf << "_"
           << "targetDevice=" << targetDevice;
    return result.str();
}

void RoPETestGPTJStridedSlice::SetUp() {
    const auto& [hasShapeOf, element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const int num_head = 16;
    const int hidden_dims = 256;
    const int rotary_dims = 64;

    InputShape input = {{batch, seq_length, num_head, hidden_dims}, {{batch, seq_length, num_head, hidden_dims}}};
    InputShape sincos = {{batch, seq_length, rotary_dims}, {{batch, seq_length, rotary_dims}}};
    init_input_shapes({input, sincos});
    function = buildROPE_GPTJ(num_head, hidden_dims, rotary_dims, hasShapeOf, element_type);
}

ov::OutputVector RoPETestRotateHalfWithoutTranspose::makeCosSinCache(int max_position_embeddings, int rotary_ndims) {
    std::vector<float> lut_sin(max_position_embeddings * rotary_ndims, 0.0f);
    std::vector<float> lut_cos(max_position_embeddings * rotary_ndims, 0.0f);

    // rotate_half style cos/sin table:
    //   y1 = cos(m*xita_i) * x1 - sin(m*xita_i) * x2
    //   y2 = cos(m*xita_i) * x2 + sin(m*xita_i) * x1
    //
    for (int i = 0, k = 0; i < rotary_ndims; i += 2, k++) {
        auto xita_i = 1.0 / std::pow(10000.0, static_cast<double>(i) / rotary_ndims);
        float* psin = lut_sin.data();
        float* pcos = lut_cos.data();
        for (int m = 0; m < max_position_embeddings; m++, psin += rotary_ndims, pcos += rotary_ndims) {
            auto vsin = std::sin(xita_i * m);
            auto vcos = std::cos(xita_i * m);
            pcos[k] = pcos[k + rotary_ndims / 2] = vcos;
            psin[k] = psin[k + rotary_ndims / 2] = vsin;
        }
    }
    auto shape = ov::Shape({1, static_cast<size_t>(max_position_embeddings), 1, static_cast<size_t>(rotary_ndims)});
    auto Cos = makeConst(ov::element::f32, shape, lut_cos);
    auto Sin = makeConst(ov::element::f32, shape, lut_sin);
    return {Cos, Sin};
}

namespace {

std::shared_ptr<ov::Node> makeRotateHalf(const ov::Output<ov::Node>& rope_input,
                                    const ov::Output<ov::Node>& cos_values,
                                    const ov::Output<ov::Node>& sin_values,
                                    const ov::element::Type& element_type) {
    auto mul_Multiply = makeOP<ov::op::v1::Multiply>({rope_input, cos_values}, {{"auto_broadcast", "numpy"}});
    auto size_ShapeOf_448 = makeOP<ov::op::v3::ShapeOf>({rope_input}, {{"output_type", "i32"}});
    auto size_Gather_450 = makeOP<ov::op::v8::Gather>({size_ShapeOf_448, 3, 0}, {{"batch_dims", 0}});
    auto floor_divide_Divide =
        makeOP<ov::op::v1::Divide>({size_Gather_450, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
    auto floor_divide_Floor = makeOP<ov::op::v0::Floor>({floor_divide_Divide});
    auto slice_Unsqueeze_452 = makeOP<ov::op::v0::Unsqueeze>({floor_divide_Floor, 0});
    auto ScatterUpdate_152312 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0, 0}, {3}, slice_Unsqueeze_452, {0}});
    auto slice_Slice_459 =
        makeOP<ov::op::v1::StridedSlice>({rope_input, ScatterUpdate_152312, {0ll, 0ll, 0ll, LLONG_MAX}, {1, 1, 1, 1}},
                                         {{"begin_mask", {1, 1, 1, 0}},
                                          {"end_mask", {1, 1, 1, 0}},
                                          {"new_axis_mask", {}},
                                          {"shrink_axis_mask", {}},
                                          {"ellipsis_mask", {}}});
    auto Constant_182988 = makeConst(element_type,
                                     ov::Shape({
                                         1,
                                         1,
                                         1,
                                         1,
                                     }),
                                     {-1.000000f});
    auto neg_Multiply = makeOP<ov::op::v1::Multiply>({slice_Slice_459, Constant_182988}, {{"auto_broadcast", "numpy"}});
    auto ScatterUpdate_152368 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0, 0}, {3}, slice_Unsqueeze_452, {0}});
    auto slice_Slice2 = makeOP<ov::op::v1::StridedSlice>({rope_input, {0, 0, 0, 0}, ScatterUpdate_152368, {1, 1, 1, 1}},
                                                         {{"begin_mask", {1, 1, 1, 0}},
                                                          {"end_mask", {1, 1, 1, 0}},
                                                          {"new_axis_mask", {}},
                                                          {"shrink_axis_mask", {}},
                                                          {"ellipsis_mask", {}}});
    auto cat_Concat = makeOP<ov::op::v0::Concat>({neg_Multiply, slice_Slice2}, {{"axis", -1}});
    auto mul_Multiply_463 =
        makeOP<ov::op::v1::Multiply>({cat_Concat, sin_values}, {{"auto_broadcast", "numpy"}});
    return makeOP<ov::op::v1::Add>({mul_Multiply, mul_Multiply_463}, {{"auto_broadcast", "numpy"}});
}

}  // namespace

std::shared_ptr<ov::Model> RoPETestRotateHalfWithoutTranspose::buildROPE_RotateHalfWithoutTranspose(
    int batch,
    int seq_length,
    int max_position_embeddings,
    int num_head,
    int ndims) {
    auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, PartialShape{batch, num_head, -1, ndims});
    auto pos_id_end = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{});
    auto pos_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, PartialShape{1, -1});

    auto cos_sin_cache = makeCosSinCache(max_position_embeddings, ndims);
    auto Constant582 = cos_sin_cache[0];
    auto Constant585 = cos_sin_cache[1];

    // concat KV length
    auto slice_Unsqueeze_426 = makeOP<ov::op::v0::Unsqueeze>({pos_id_end, 0});
    auto ScatterUpdate_152236 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0}, {1}, slice_Unsqueeze_426, {0}});
    auto slice_Slice = makeOP<ov::op::v1::StridedSlice>({Constant582, {0, 0, 0}, ScatterUpdate_152236, {1, 1, 1}},
                                                        {{"begin_mask", {1, 0, 1}},
                                                         {"end_mask", {1, 0, 1}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});
    auto squeeze_Squeeze = makeOP<ov::op::v0::Squeeze>({slice_Slice, 2});
    auto squeeze_Squeeze_435 = makeOP<ov::op::v0::Squeeze>({squeeze_Squeeze, 0});
    auto index_441_Gather = makeOP<ov::op::v8::Gather>({squeeze_Squeeze_435, pos_ids, 0}, {{"batch_dims", 0}});
    auto unsqueeze_Unsqueeze = makeOP<ov::op::v0::Unsqueeze>({index_441_Gather, 1});

    auto ScatterUpdate_152421 = makeOP<ov::op::v3::ScatterUpdate>({{0, 0, 0}, {1}, slice_Unsqueeze_426, {0}});
    auto slice_Slice_433 = makeOP<ov::op::v1::StridedSlice>({Constant585, {0, 0, 0}, ScatterUpdate_152421, {1, 1, 1}},
                                                            {{"begin_mask", {1, 0, 1}},
                                                             {"end_mask", {1, 0, 1}},
                                                             {"new_axis_mask", {}},
                                                             {"shrink_axis_mask", {}},
                                                             {"ellipsis_mask", {}}});
    auto squeeze_Squeeze_436 = makeOP<ov::op::v0::Squeeze>({slice_Slice_433, 2});
    auto squeeze_Squeeze_437 = makeOP<ov::op::v0::Squeeze>({squeeze_Squeeze_436, 0});
    auto index_446_Gather = makeOP<ov::op::v8::Gather>({squeeze_Squeeze_437, pos_ids, 0}, {{"batch_dims", 0}});
    auto unsqueeze_Unsqueeze_447 = makeOP<ov::op::v0::Unsqueeze>({index_446_Gather, 1});

    auto add_Add = makeRotateHalf(input, unsqueeze_Unsqueeze, unsqueeze_Unsqueeze_447, ov::element::f32);

    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, ov::ParameterVector{input, pos_id_end, pos_ids});
}

std::shared_ptr<ov::Model> RoPETestRotateHalfRMS::buildROPE_RotateHalfRMS(int batch, int num_head, int ndims) {
    const auto element_type = std::get<0>(GetParam());
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{batch, num_head, -1, ndims});
    auto pos_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, PartialShape{1, -1});

    auto square = std::make_shared<ov::op::v1::Power>(input, makeConst(element_type, Shape{}, {2.f}));
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, makeConst(element::i64, Shape{1}, {-1}), true);
    auto denominator = std::make_shared<ov::op::v0::Sqrt>(
        std::make_shared<ov::op::v1::Add>(mean, makeConst(element_type, Shape{}, {1e-6f})));
    auto reciprocal = std::make_shared<ov::op::v1::Divide>(makeConst(element_type, Shape{}, {1.f}), denominator);
    auto normalized = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);
    auto rope_input = std::make_shared<ov::op::v1::Multiply>(
        normalized,
        makeConst(element_type, Shape{static_cast<size_t>(ndims)}, {1.25f}));

    std::vector<float> inv_freq(ndims / 2);
    for (size_t index = 0; index < inv_freq.size(); ++index) {
        inv_freq[index] = std::pow(1000000.f, -2.f * static_cast<float>(index) / static_cast<float>(ndims));
    }
    auto frequencies = makeConst(element_type, Shape{1, static_cast<size_t>(ndims / 2), 1}, inv_freq);
    auto axis = makeConst(element::i64, Shape{1}, {1});
    auto positions =
        std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v0::Unsqueeze>(pos_ids, axis), element_type);
    auto angles = std::make_shared<ov::op::v0::MatMul>(frequencies, positions);
    auto transposed = std::make_shared<ov::op::v1::Transpose>(angles, makeConst(element::i64, Shape{3}, {0, 2, 1}));
    auto embedding = std::make_shared<ov::op::v0::Concat>(OutputVector{transposed, transposed}, -1);
    auto cos = std::make_shared<ov::op::v0::Cos>(embedding);
    auto sin = std::make_shared<ov::op::v0::Sin>(embedding);
    auto cos_values = std::make_shared<ov::op::v0::Unsqueeze>(cos, axis);
    auto sin_values = std::make_shared<ov::op::v0::Unsqueeze>(sin, axis);

    auto add_Add = makeRotateHalf(rope_input, cos_values, sin_values, element_type);

    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, ov::ParameterVector{input, pos_ids});
}

void RoPETestRotateHalfWithoutTranspose::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    const int position_id_start = 15;
    auto& input_shape = targetInputStaticShapes[0];
    auto seq_length = input_shape[2];

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;
    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, in_data);
    ov::Tensor t_position_id_end = create_i32_tensor(ov::Shape({}), position_id_start + seq_length);
    ov::Tensor t_position_ids = create_i32_tensor(ov::Shape({1, seq_length}), position_id_start);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_position_id_end});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_position_ids});
}

void RoPETestRotateHalfWithoutTranspose::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const size_t max_position_embeddings = 2048;
    const size_t ndims = 128;
    const size_t num_head = 32;

    InputShape inpShape = {{batch, num_head, seq_length, ndims}, {{batch, num_head, seq_length, ndims}}};
    init_input_shapes({inpShape});
    function = buildROPE_RotateHalfWithoutTranspose(batch, seq_length, max_position_embeddings, num_head, ndims);
}

std::string RoPETestRotateHalfWithoutTranspose::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << "_element_type=" << element_type.to_string();
    return result.str();
}

void RoPETestRotateHalfRMS::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    // Large positions make the sin/cos arguments exceed the f16 resolution (~0.5 near 1024),
    // so the test fails if sin/cos are computed in f16.
    const int position_id_start = 937;
    auto& input_shape = targetInputStaticShapes[0];

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;
    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, in_data);
    ov::Tensor t_position_ids = create_i32_tensor(ov::Shape({1, input_shape[2]}), position_id_start);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_position_ids});
}

void RoPETestRotateHalfRMS::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const size_t batch = 1;
    const size_t ndims = 128;
    const size_t num_head = 4;

    configuration.insert(ov::hint::inference_precision(element_type));
    convert_precisions.insert({element::f16, element::f32});
    abs_threshold = 0.02f;
    rel_threshold = 0.02f;
    init_input_shapes({{{batch, num_head, -1, ndims},
                        {{batch, num_head, 7, ndims}, {batch, num_head, 32, ndims}, {batch, num_head, 1, ndims}}},
                       {{1, -1}, {{1, 7}, {1, 32}, {1, 1}}}});
    function = buildROPE_RotateHalfRMS(batch, num_head, ndims);
}

std::string RoPETestRotateHalfRMS::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << "_element_type=" << element_type;
    return result.str();
}

void RoPETestLlama2Slice::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const size_t max_position_embeddings = 2048;
    const size_t ndims = 128;
    const size_t num_head = 32;

    InputShape inpShape = {{batch, seq_length, num_head, ndims}, {{batch, seq_length, num_head, ndims}}};
    init_input_shapes({inpShape});
    function = RoPETestLlama2Slice::buildROPE_Llama2(batch, seq_length, max_position_embeddings, num_head, ndims);
}

std::shared_ptr<ov::Model> RoPETestLlama2Slice::buildROPE_Llama2(int batch,
                                                                 int seq_length,
                                                                 int max_position_embeddings,
                                                                 int num_head,
                                                                 int ndims) {
    auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, PartialShape{batch, -1, num_head, ndims});
    auto pos_id_end = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{});
    auto pos_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, PartialShape{1, -1});

    auto cos_sin_cache = makeCosSinCache(max_position_embeddings, ndims);
    auto Constant582 = cos_sin_cache[0];
    auto Constant585 = cos_sin_cache[1];

    // concat KV length
    auto transpose_Transpose = makeOP<ov::op::v1::Transpose>({input, {0, 2, 1, 3}});
    auto slice_Unsqueeze_426 = makeOP<ov::op::v0::Unsqueeze>({pos_id_end, 0});
    auto slice_Slice = makeOP<ov::op::v8::Slice>({Constant582, {0}, slice_Unsqueeze_426, {1}, {2}});
    auto squeeze_Squeeze = makeOP<ov::op::v0::Squeeze>({slice_Slice, 1});
    auto squeeze_Squeeze_435 = makeOP<ov::op::v0::Squeeze>({squeeze_Squeeze, 0});
    auto index_441_Gather = makeOP<ov::op::v8::Gather>({squeeze_Squeeze_435, pos_ids, 0}, {{"batch_dims", 0}});
    auto unsqueeze_Unsqueeze = makeOP<ov::op::v0::Unsqueeze>({index_441_Gather, 1});
    auto mul_Multiply =
        makeOP<ov::op::v1::Multiply>({transpose_Transpose, unsqueeze_Unsqueeze}, {{"auto_broadcast", "numpy"}});
    auto size_ShapeOf_448 = makeOP<ov::op::v3::ShapeOf>({transpose_Transpose}, {{"output_type", "i32"}});
    auto size_Gather_450 = makeOP<ov::op::v8::Gather>({size_ShapeOf_448, 3, 0}, {{"batch_dims", 0}});
    auto floor_divide_Divide =
        makeOP<ov::op::v1::Divide>({size_Gather_450, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
    auto floor_divide_Floor = makeOP<ov::op::v0::Floor>({floor_divide_Divide});
    auto slice_Unsqueeze_452 = makeOP<ov::op::v0::Unsqueeze>({floor_divide_Floor, 0});
    auto slice_Slice_459 = makeOP<ov::op::v8::Slice>({transpose_Transpose, slice_Unsqueeze_452, {LLONG_MAX}, {1}, {3}});
    auto Constant_182988 = makeConst(element::f32,
                                     ov::Shape({
                                         1,
                                         1,
                                         1,
                                         1,
                                     }),
                                     {-1.000000f});
    auto neg_Multiply = makeOP<ov::op::v1::Multiply>({slice_Slice_459, Constant_182988}, {{"auto_broadcast", "numpy"}});
    auto slice_Slice2 = makeOP<ov::op::v8::Slice>({transpose_Transpose, {0}, slice_Unsqueeze_452, {1}, {3}});
    auto cat_Concat = makeOP<ov::op::v0::Concat>({neg_Multiply, slice_Slice2}, {{"axis", -1}});
    auto slice_Slice_433 = makeOP<ov::op::v8::Slice>({Constant585, {0}, slice_Unsqueeze_426, {1}, {2}});
    auto squeeze_Squeeze_436 = makeOP<ov::op::v0::Squeeze>({slice_Slice_433, 1});
    auto squeeze_Squeeze_437 = makeOP<ov::op::v0::Squeeze>({squeeze_Squeeze_436, 0});
    auto index_446_Gather = makeOP<ov::op::v8::Gather>({squeeze_Squeeze_437, pos_ids, 0}, {{"batch_dims", 0}});
    auto unsqueeze_Unsqueeze_447 = makeOP<ov::op::v0::Unsqueeze>({index_446_Gather, 1});
    auto mul_Multiply_463 =
        makeOP<ov::op::v1::Multiply>({cat_Concat, unsqueeze_Unsqueeze_447}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<ov::op::v1::Add>({mul_Multiply, mul_Multiply_463}, {{"auto_broadcast", "numpy"}});

    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, ov::ParameterVector{input, pos_id_end, pos_ids});
}

void RoPETestChatGLMSlice::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const int num_head = 32;
    const int rotary_dims = 64;

    InputShape inpShape = {{-1, batch, 4096 + 256 + 256}, {{seq_length, batch, 4096 + 256 + 256}}};
    init_input_shapes({inpShape});
    function = RoPETestChatGLMSlice::buildROPE_ChatGLM(batch, num_head, rotary_dims, element_type);
}

std::shared_ptr<ov::Model> RoPETestChatGLMSlice::buildROPE_ChatGLM(int batch,
                                                                   int head_cnt,
                                                                   int rotary_dims,
                                                                   ov::element::Type element_type) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, batch, 4096 + 256 + 256});
    auto cos_sin_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{32768, 32, 2});
    auto position_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, PartialShape{-1, -1});

    auto __module_transformer_index_67_Gather =
        makeOP<opset8::Gather>({cos_sin_cache, position_ids, 0}, {{"batch_dims", 0}});
    auto __module_transformer_transpose_Transpose =
        makeOP<opset1::Transpose>({__module_transformer_index_67_Gather, {1, 0, 2, 3}});
    auto size_ShapeOf_110 =
        makeOP<opset3::ShapeOf>({__module_transformer_transpose_Transpose}, {{"output_type", "i32"}});
    auto __getitem___Gather = makeOP<opset8::Gather>({size_ShapeOf_110, -2, 0}, {{"batch_dims", 0}});
    auto mul_Multiply = makeOP<opset1::Multiply>({__getitem___Gather, 2}, {{"auto_broadcast", "numpy"}});
    auto slice_Unsqueeze_112 = makeOP<opset1::Unsqueeze>({mul_Multiply, 0});

    auto floordiv_Divide =
        makeOP<opset1::Divide>({mul_Multiply, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
    auto floordiv_Floor = makeOP<opset1::Floor>({floordiv_Divide});
    auto ListConstruct_126_Reshape_2 = makeOP<opset1::Reshape>({floordiv_Floor, {-1}}, {{"special_zero", false}});

    auto ListUnpack_321 = makeOP<opset1::VariadicSplit>({input, -1, {4096, 256, 256}});
    auto view_Reshape = makeOP<opset1::Reshape>({ListUnpack_321->output(0), {0, 0, 32, 128}}, {{"special_zero", true}});

    auto slice_Slice_357 = makeOP<opset8::Slice>({view_Reshape, {0}, slice_Unsqueeze_112, {1}, {3}});
    auto size_ShapeOf_346 = makeOP<opset3::ShapeOf>({view_Reshape}, {{"output_type", "i32"}});
    auto size_Gather_348 = makeOP<opset8::Gather>({size_ShapeOf_346, 0, 0}, {{"batch_dims", 0}});
    auto ListConstruct_372_Reshape = makeOP<opset1::Reshape>({size_Gather_348, {-1}}, {{"special_zero", false}});
    auto size_Gather_351 = makeOP<opset8::Gather>({size_ShapeOf_346, {2}, 0}, {{"batch_dims", 0}});
    auto ListConstruct_372_Concat =
        makeOP<opset1::Concat>({ListConstruct_372_Reshape, {-1}, size_Gather_351, ListConstruct_126_Reshape_2, {2}},
                               {{"axis", 0}});
    auto reshape_Reshape_373 =
        makeOP<opset1::Reshape>({slice_Slice_357, ListConstruct_372_Concat}, {{"special_zero", false}});
    auto select_Gather_381 = makeOP<opset8::Gather>({reshape_Reshape_373, 0, -1}, {{"batch_dims", 0}});
    auto slice_Unsqueeze_367 = makeOP<opset1::Unsqueeze>({size_Gather_348, 0});
    auto slice_Slice_369 =
        makeOP<opset8::Slice>({__module_transformer_transpose_Transpose, {0}, slice_Unsqueeze_367, {1}, {0}});
    auto size_ShapeOf_374 = makeOP<opset3::ShapeOf>({reshape_Reshape_373}, {{"output_type", "i32"}});
    auto size_Gather_376 = makeOP<opset8::Gather>({size_ShapeOf_374, {3}, 0}, {{"batch_dims", 0}});
    auto ListConstruct_379_Concat =
        makeOP<opset1::Concat>({ListConstruct_372_Reshape, {-1}, {1}, size_Gather_376, {2}}, {{"axis", 0}});
    auto view_Reshape_380 =
        makeOP<opset1::Reshape>({slice_Slice_369, ListConstruct_379_Concat}, {{"special_zero", false}});
    auto select_Gather_382 = makeOP<opset8::Gather>({view_Reshape_380, 0, -1}, {{"batch_dims", 0}});
    auto mul_Multiply_383 =
        makeOP<opset1::Multiply>({select_Gather_381, select_Gather_382}, {{"auto_broadcast", "numpy"}});
    auto select_Gather_384 = makeOP<opset8::Gather>({reshape_Reshape_373, 1, -1}, {{"batch_dims", 0}});
    auto select_Gather_385 = makeOP<opset8::Gather>({view_Reshape_380, 1, -1}, {{"batch_dims", 0}});
    auto mul_Multiply_386 =
        makeOP<opset1::Multiply>({select_Gather_384, select_Gather_385}, {{"auto_broadcast", "numpy"}});
    auto sub_Subtract_389 =
        makeOP<opset1::Subtract>({mul_Multiply_383, mul_Multiply_386}, {{"auto_broadcast", "numpy"}});
    auto Unsqueeze_62716 = makeOP<opset1::Unsqueeze>({sub_Subtract_389, -1});
    auto mul_Multiply_391 =
        makeOP<opset1::Multiply>({select_Gather_384, select_Gather_382}, {{"auto_broadcast", "numpy"}});
    auto mul_Multiply_393 =
        makeOP<opset1::Multiply>({select_Gather_381, select_Gather_385}, {{"auto_broadcast", "numpy"}});
    auto add_Add_396 = makeOP<opset1::Add>({mul_Multiply_391, mul_Multiply_393}, {{"auto_broadcast", "numpy"}});
    auto Unsqueeze_62717 = makeOP<opset1::Unsqueeze>({add_Add_396, -1});
    auto stack_401 = makeOP<opset1::Concat>({Unsqueeze_62716, Unsqueeze_62717}, {{"axis", -1}});
    auto flatten_ShapeOf_402 = makeOP<opset3::ShapeOf>({stack_401}, {{"output_type", "i32"}});
    auto flatten_Slice_417 = makeOP<opset8::Slice>({flatten_ShapeOf_402, {0}, {3}, {1}, {0}});
    auto flatten_Concat_420 = makeOP<opset1::Concat>({flatten_Slice_417, {-1}}, {{"axis", 0}});
    auto flatten_Reshape_421 = makeOP<opset1::Reshape>({stack_401, flatten_Concat_420}, {{"special_zero", true}});
    auto slice_Slice_363 = makeOP<opset8::Slice>({view_Reshape, slice_Unsqueeze_112, {INT_MAX}, {1}, {3}});
    auto cat_Concat_425 = makeOP<opset1::Concat>({flatten_Reshape_421, slice_Slice_363}, {{"axis", -1}});
    return std::make_shared<ov::Model>(ov::OutputVector{cat_Concat_425},
                                       ov::ParameterVector{input, cos_sin_cache, position_ids});
}

void RoPETestQwen7bSlice::SetUp() {
    const auto& [specialReshape, element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;
    const int batch = 128;
    const int seq_length = 7;
    InputShape inpShape = {{batch, -1, 4096 + 4096 + 4096}, {{batch, seq_length, 4096 + 4096 + 4096}}};
    init_input_shapes({inpShape});
    function = RoPETestQwen7bSlice::buildROPE_Qwen7b(specialReshape, element_type);
}

std::shared_ptr<ov::Model> RoPETestQwen7bSlice::buildROPE_Qwen7b(bool specialReshape, ov::element::Type element_type) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, -1, 4096 + 4096 + 4096});
    auto cos_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, -1, 1, 128});
    auto sin_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, -1, 1, 128});

    auto ListUnpack_389_VariadicSplit = makeOP<opset1::VariadicSplit>({input, 2, {4096, 4096, -1}});
    auto view_Reshape =
        makeOP<opset1::Reshape>({ListUnpack_389_VariadicSplit->output(0), {0, 0, 32, 128}}, {{"special_zero", true}});
    auto size_ShapeOf_414 = makeOP<opset3::ShapeOf>({view_Reshape}, {{"output_type", "i32"}});
    auto size_Gather_416 = makeOP<opset8::Gather>({size_ShapeOf_414, 1, 0}, {{"batch_dims", 0}});
    auto neg_Multiply = makeOP<opset1::Multiply>({size_Gather_416, -1}, {{"auto_broadcast", "numpy"}});
    auto slice_Unsqueeze_422 = makeOP<opset1::Unsqueeze>({neg_Multiply, 0});
    auto slice_Slice_425 = makeOP<opset8::Slice>({cos_cache, slice_Unsqueeze_422, {LLONG_MAX}, {1}, {1}});
    auto size_ShapeOf_462 = makeOP<opset3::ShapeOf>({slice_Slice_425}, {{"output_type", "i32"}});
    auto size_Gather_464 = makeOP<opset8::Gather>({size_ShapeOf_462, {3}, 0}, {{"batch_dims", 0}});
    auto slice_Slice_470 = makeOP<opset8::Slice>({view_Reshape, {0}, size_Gather_464, {1}, {3}});
    auto mul_Multiply = makeOP<opset1::Multiply>({slice_Slice_470, slice_Slice_425}, {{"auto_broadcast", "numpy"}});
    auto size_ShapeOf_478 = makeOP<opset3::ShapeOf>({slice_Slice_470}, {{"output_type", "i32"}});
    auto Gather_239390 = makeOP<opset8::Gather>({size_ShapeOf_478, {0, 1, 2}, 0}, {{"batch_dims", 0}});
    auto size_Gather_489 = makeOP<opset8::Gather>({size_ShapeOf_478, 3, 0}, {{"batch_dims", 0}});
    auto floor_divide_Divide =
        makeOP<opset1::Divide>({size_Gather_489, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
    auto floor_divide_Floor = makeOP<opset1::Floor>({floor_divide_Divide});
    auto ListConstruct_493_Reshape_3 = makeOP<opset1::Reshape>({floor_divide_Floor, {-1}}, {{"special_zero", false}});
    auto ListConstruct_493_Concat =
        makeOP<opset1::Concat>({Gather_239390, {2}, ListConstruct_493_Reshape_3}, {{"axis", 0}});
    std::shared_ptr<ov::Node> reshape_Reshape = nullptr;
    if (specialReshape) {
        reshape_Reshape = makeOP<opset1::Reshape>({slice_Slice_470, {0, 0, 32, 2, 64}}, {{"special_zero", true}});
    } else {
        reshape_Reshape =
            makeOP<opset1::Reshape>({slice_Slice_470, ListConstruct_493_Concat}, {{"special_zero", false}});
    }
    auto ListUnpack_496_Split = makeOP<opset1::Split>({reshape_Reshape, -2}, {{"num_splits", 2}});
    auto ListUnpack_496_Squeeze_0 = makeOP<opset1::Squeeze>({ListUnpack_496_Split->output(1), -2});
    auto Constant_296840_compressed = makeConst(element::f16,
                                                ov::Shape({
                                                    1,
                                                    1,
                                                    1,
                                                    1,
                                                }),
                                                {-1});
    auto Constant_296840 =
        makeOP<opset1::Convert>({Constant_296840_compressed}, {{"destination_type", element_type.to_string()}});
    auto neg_Multiply_499 =
        makeOP<opset1::Multiply>({ListUnpack_496_Squeeze_0, Constant_296840}, {{"auto_broadcast", "numpy"}});
    auto ListUnpack_496_Squeeze = makeOP<opset1::Squeeze>({ListUnpack_496_Split->output(0), -2});
    auto cat_Concat = makeOP<opset1::Concat>({neg_Multiply_499, ListUnpack_496_Squeeze}, {{"axis", -1}});
    auto slice_Slice_449 = makeOP<opset8::Slice>({sin_cache, slice_Unsqueeze_422, {LLONG_MAX}, {1}, {1}});
    auto mul_Multiply_503 = makeOP<opset1::Multiply>({cat_Concat, slice_Slice_449}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<opset1::Add>({mul_Multiply, mul_Multiply_503}, {{"auto_broadcast", "numpy"}});
    return std::make_shared<ov::Model>(ov::OutputVector{add_Add}, ov::ParameterVector{input, cos_cache, sin_cache});
}

void RoPETestGPTJSlice::SetUp() {
    const auto& [hasShapeOf, element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const int num_head = 16;
    const int hidden_dims = 256;
    const int rotary_dims = 64;

    InputShape input = {{batch, seq_length, num_head, hidden_dims}, {{batch, seq_length, num_head, hidden_dims}}};
    InputShape sincos = {{batch, seq_length, rotary_dims}, {{batch, seq_length, rotary_dims}}};
    init_input_shapes({input, sincos});
    function = RoPETestGPTJSlice::buildROPE_GPTJ(num_head, hidden_dims, rotary_dims, hasShapeOf, element_type);
}

std::shared_ptr<ov::Model> RoPETestGPTJSlice::buildROPE_GPTJ(int num_head,
                                                             int hidden_dims,
                                                             int rotary_dims,
                                                             bool hasShapeOf,
                                                             ov::element::Type element_type) {
    auto int32_max = std::numeric_limits<std::int32_t>::max();
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, -1, num_head, hidden_dims});
    auto sincos = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, -1, rotary_dims});

    auto slice_Slice_965 = makeOP<ov::op::v8::Slice>({input, {0}, {rotary_dims}, {1}, {3}});
    slice_Slice_965->set_friendly_name("slice_Slice_965");

    auto varsplit = makeOP<ov::op::v1::VariadicSplit>({sincos, -1, {rotary_dims / 2, -1}});
    varsplit->set_output_size(2);
    varsplit->set_friendly_name("varsplit");
    auto unsqueeze_sin = makeOP<opset1::Unsqueeze>({varsplit->output(0), 2});
    auto unsqueeze_cos = makeOP<opset1::Unsqueeze>({varsplit->output(1), 2});
    std::vector<int32_t> gather_idx(rotary_dims, 1);
    int32_t v = 0;
    for (size_t i = 0; i < gather_idx.size(); i += 2, v++) {
        gather_idx[i] = v;
        gather_idx[i + 1] = v;
    }

    auto const_idx = makeConst(ov::element::i32, ov::Shape({static_cast<size_t>(rotary_dims)}), gather_idx);
    auto constant_155588 = makeConst(element_type,
                                     ov::Shape({
                                         1,
                                         1,
                                         1,
                                         1,
                                     }),
                                     {-1.000000f});
    auto repeat_interleave_sin = makeOP<opset8::Gather>({unsqueeze_sin, const_idx, 3}, {{"batch_dims", 0}});
    auto repeat_interleave_cos = makeOP<opset8::Gather>({unsqueeze_cos, const_idx, 3}, {{"batch_dims", 0}});
    repeat_interleave_sin->set_friendly_name("repeat_interleave_sin");
    repeat_interleave_cos->set_friendly_name("repeat_interleave_cos");
    // x interleave (-x[:,:,:, 1::2], x[:,:,:, 0::2])
    auto slice_Slice_1174 = makeOP<ov::op::v8::Slice>({slice_Slice_965, {1}, {int32_max}, {2}, {3}});
    auto neg_Multiply_1177 =
        makeOP<opset1::Multiply>({slice_Slice_1174, constant_155588}, {{"auto_broadcast", "numpy"}});
    auto Unsqueeze_65524 = makeOP<opset1::Unsqueeze>({neg_Multiply_1177, -1});

    auto slice_Slice_1168 = makeOP<ov::op::v8::Slice>({slice_Slice_965, {0}, {int32_max}, {2}, {3}});
    auto Unsqueeze_65525 = makeOP<opset1::Unsqueeze>({slice_Slice_1168, -1});
    auto stack_1182 = makeOP<opset1::Concat>({Unsqueeze_65524, Unsqueeze_65525}, {{"axis", -1}});
    auto flatten_Reshape_1198 =
        makeOP<opset1::Reshape>({stack_1182, {0, 0, num_head, rotary_dims}}, {{"special_zero", true}});
    // x*cos [B,L,H,ndims]
    auto mul_cos = makeOP<opset1::Multiply>({slice_Slice_965, repeat_interleave_cos}, {{"auto_broadcast", "numpy"}});
    mul_cos->set_friendly_name("mul_cos");
    auto mul_sin =
        makeOP<opset1::Multiply>({flatten_Reshape_1198, repeat_interleave_sin}, {{"auto_broadcast", "numpy"}});
    // *cos + *sin
    auto rotary_emb = makeOP<opset1::Add>({mul_cos, mul_sin}, {{"auto_broadcast", "numpy"}});

    auto slice_Slice_971 = makeOP<ov::op::v8::Slice>({input, {rotary_dims}, {int32_max}, {1}, {3}});
    auto cat_Concat_1211 = makeOP<opset1::Concat>({rotary_emb, slice_Slice_971}, {{"axis", -1}});
    auto permute_Transpose_1213 = makeOP<opset1::Transpose>({cat_Concat_1211, {0, 2, 1, 3}});
    ov::OutputVector model_output = {permute_Transpose_1213};
    if (hasShapeOf) {
        auto shapeOf = makeOP<opset1::ShapeOf>({rotary_emb}, {{"output_type", "i32"}});
        auto gather = makeOP<opset8::Gather>({shapeOf, {1}, 0}, {{"batch_dims", 0}});
        model_output.push_back(gather);
    }
    return std::make_shared<ov::Model>(model_output, ov::ParameterVector{input, sincos});
}

std::shared_ptr<ov::Model> RoPETestChatGLM2DRoPEStridedSlice::buildROPE_ChatGLM(int batch,
                                                                                int head_cnt,
                                                                                int rotary_dims,
                                                                                ov::element::Type element_type) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{batch, -1, 4096 + 256 + 256});
    auto cos_sin_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{32768, 32, 2});
    auto position_ids = std::make_shared<ov::opset1::Parameter>(ov::element::i32, PartialShape{-1, -1});

    auto __module_transformer_index_67_Gather =
        makeOP<opset8::Gather>({cos_sin_cache, position_ids, 0}, {{"batch_dims", 0}});

    auto ListUnpack_321 = makeOP<opset1::VariadicSplit>({input, -1, {4096, 256, 256}});
    auto view_Reshape = makeOP<opset1::Reshape>({ListUnpack_321->output(0), {0, 0, 32, 128}}, {{"special_zero", true}});

    auto permute_Transpose = makeOP<opset1::Transpose>({view_Reshape, {0, 2, 1, 3}}, {});

    auto slice_Slice_357 = makeOP<opset1::StridedSlice>({permute_Transpose, {0, 0, 0, 0}, {0, 0, 0, 64}, {1, 1, 1, 1}},
                                                        {{"begin_mask", {1, 1, 1, 0}},
                                                         {"end_mask", {1, 1, 1, 0}},
                                                         {"new_axis_mask", {}},
                                                         {"shrink_axis_mask", {}},
                                                         {"ellipsis_mask", {}}});

    auto aten_view_Reshape_1 =
        makeOP<opset1::Reshape>({ListUnpack_321->output(1), {0, 0, 2, 128}}, {{"special_zero", true}});
    auto aten_transpose_1 = makeOP<opset8::Transpose>({aten_view_Reshape_1, {0, 2, 1, 3}});
    auto shape_of_105249 = makeOP<opset8::ShapeOf>({aten_transpose_1}, {{"output_type", "i32"}});
    auto gather_105252 = makeOP<opset8::Gather>({shape_of_105249, {2}, {0}}, {{"batch_dims", 0}});
    auto scatter_update_63441 = makeOP<opset8::ScatterUpdate>({{0, 0}, {1}, gather_105252, {0}});
    // connected to cos_sin_cache
    auto slice_Slice_369 =
        makeOP<opset1::StridedSlice>({__module_transformer_index_67_Gather, {0, 0}, scatter_update_63441, {1, 1}},
                                     {{"begin_mask", {1, 0}},
                                      {"end_mask", {1, 0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto list_construct_concat_1 = makeOP<opset1::Concat>({{-1}, {1}, gather_105252, {32}, {2}}, {{"axis", 0}});

    auto reshape_Reshape_373 = makeOP<opset1::Reshape>({slice_Slice_357, {0, 32, 0, 32, 2}}, {{"special_zero", true}});
    auto select_Gather_384 = makeOP<opset8::Gather>({reshape_Reshape_373, 0, -1}, {{"batch_dims", 0}});  // x_even
    auto select_Gather_381 = makeOP<opset8::Gather>({reshape_Reshape_373, 1, -1}, {{"batch_dims", 0}});  // x_odd

    auto view_Reshape_380 =
        makeOP<opset1::Reshape>({slice_Slice_369, list_construct_concat_1}, {{"special_zero", false}});
    auto select_Gather_385 = makeOP<opset8::Gather>({view_Reshape_380, 0, -1}, {{"batch_dims", 0}});  // cos_tab
    auto select_Gather_382 = makeOP<opset8::Gather>({view_Reshape_380, 1, -1}, {{"batch_dims", 0}});  // sin_tab

    auto mul_Multiply_386 =
        makeOP<opset1::Multiply>({select_Gather_381, select_Gather_382}, {{"auto_broadcast", "numpy"}});  // x_odd_sin
    auto mul_Multiply_383 =
        makeOP<opset1::Multiply>({select_Gather_384, select_Gather_385}, {{"auto_broadcast", "numpy"}});  // x_even_cos
    auto sub_Subtract_389 =
        makeOP<opset1::Subtract>({mul_Multiply_383, mul_Multiply_386}, {{"auto_broadcast", "numpy"}});

    auto mul_Multiply_391 =
        makeOP<opset1::Multiply>({select_Gather_381, select_Gather_385}, {{"auto_broadcast", "numpy"}});  // x_odd_cos
    auto mul_Multiply_393 =
        makeOP<opset1::Multiply>({select_Gather_384, select_Gather_382}, {{"auto_broadcast", "numpy"}});  // x_even_sin
    auto add_Add_396 = makeOP<opset1::Add>({mul_Multiply_391, mul_Multiply_393}, {{"auto_broadcast", "numpy"}});

    auto Unsqueeze_62716 = makeOP<opset1::Unsqueeze>({sub_Subtract_389, -1}, {});
    auto Unsqueeze_62717 = makeOP<opset1::Unsqueeze>({add_Add_396, -1}, {});

    auto stack_401 = makeOP<opset1::Concat>({Unsqueeze_62716, Unsqueeze_62717}, {{"axis", -1}});
    auto flatten_Reshape_421 = makeOP<opset1::Reshape>({stack_401, {0, 32, 0, 64}}, {{"special_zero", true}});
    auto slice_Slice_363 =
        makeOP<opset1::StridedSlice>({permute_Transpose, {0, 0, 0, 64}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                     {{"begin_mask", {1, 1, 1, 0}},
                                      {"end_mask", {1, 1, 1, 0}},
                                      {"new_axis_mask", {}},
                                      {"shrink_axis_mask", {}},
                                      {"ellipsis_mask", {}}});
    auto cat_Concat_425 = makeOP<opset1::Concat>({flatten_Reshape_421, slice_Slice_363}, {{"axis", -1}});
    return std::make_shared<ov::Model>(ov::OutputVector{cat_Concat_425},
                                       ov::ParameterVector{input, cos_sin_cache, position_ids});
}

void RoPETestChatGLM2DRoPEStridedSlice::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    auto& input_shape = targetInputStaticShapes[0];
    auto batch = input_shape[0];
    auto seq_length = input_shape[1];

    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, 2, -1.0f, 32768);
    ov::Tensor t_cos_sin_cache =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), {32768, 32, 2}, 2, -1.0f, 32768);
    ov::Tensor t_position_ids = create_i32_tensor(ov::Shape({batch, seq_length}), 15);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos_sin_cache});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_position_ids});
}

void RoPETestChatGLM2DRoPEStridedSlice::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 128;
    const int seq_length = 7;
    const int num_head = 32;
    const int rotary_dims = 64;

    InputShape inpShape = {{batch, -1, 4096 + 256 + 256}, {{batch, seq_length, 4096 + 256 + 256}}};
    init_input_shapes({inpShape});
    function = buildROPE_ChatGLM(-1, num_head, rotary_dims, element_type);
}

std::string RoPETestChatGLM2DRoPEStridedSlice::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << "_element_type=" << element_type.to_string();
    return result.str();
}

std::shared_ptr<ov::Model> RoPETestChatGLMHF::buildROPE_ChatGLMHF(int seq_length,
                                                                  int num_heads,
                                                                  int rotary_ndims,
                                                                  ov::element::Type element_type,
                                                                  bool use_split) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{seq_length, 1, 4096});
    auto cos =
        std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{seq_length, 1, 1, (rotary_ndims / 2)});
    auto sin =
        std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{seq_length, 1, 1, (rotary_ndims / 2)});

    auto transpose = makeOP<ov::opset1::Reshape>({input, {-1, num_heads, 1, 128}}, {{"special_zero", false}});
    std::shared_ptr<ov::Node> slice_or_split_1 = nullptr;
    if (use_split) {
        slice_or_split_1 = makeOP<ov::opset1::VariadicSplit>({transpose, 3, {rotary_ndims, rotary_ndims}});
    } else {
        slice_or_split_1 =
            makeOP<ov::opset1::StridedSlice>({transpose, {0, 0, 0, 0}, {0, 0, 0, rotary_ndims}, {1, 1, 1, 1}},
                                             {{"begin_mask", {1, 1, 1, 0}},
                                              {"end_mask", {1, 1, 1, 0}},
                                              {"new_axis_mask", {}},
                                              {"shrink_axis_mask", {}},
                                              {"ellipsis_mask", {}}});
    }

    std::vector<int32_t> rpi_idx(rotary_ndims, 1);
    int32_t v = 0;
    for (size_t i = 0; i < rpi_idx.size(); i += 2, v++) {
        rpi_idx[i] = v;
        rpi_idx[i + 1] = v;
    }
    auto repeat_interleave_index = makeConst(ov::element::i32, ov::Shape({static_cast<size_t>(rotary_ndims)}), rpi_idx);
    auto repeat_interleave_cos = makeOP<ov::opset8::Gather>({cos, repeat_interleave_index, -1}, {{"batch_dims", 0}});
    auto repeat_interleave_sin = makeOP<ov::opset8::Gather>({cos, repeat_interleave_index, -1}, {{"batch_dims", 0}});

    auto multiply = makeOP<ov::opset1::Multiply>({slice_or_split_1->output(0), repeat_interleave_cos}, {{"auto_broadcast", "numpy"}});
    auto slice_2 = makeOP<ov::opset1::StridedSlice>({slice_or_split_1->output(0), {0, 0, 0, 1}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                                    {{"begin_mask", {1, 1, 1, 0}},
                                                     {"end_mask", {1, 1, 1, 0}},
                                                     {"new_axis_mask", {}},
                                                     {"shrink_axis_mask", {}},
                                                     {"ellipsis_mask", {}}});
    auto minus_one = makeConst(element_type, ov::Shape({}), {-1.0f});
    auto neg = makeOP<ov::opset1::Multiply>({slice_2, minus_one}, {{"auto_broadcast", "numpy"}});
    auto unsqueeze_1 =
        makeOP<ov::opset1::Reshape>({neg, {-1, num_heads, 1, (rotary_ndims / 2), 1}}, {{"special_zero", false}});
    auto slice_3 = makeOP<ov::opset1::StridedSlice>({slice_or_split_1->output(0), {0, 0, 0, 0}, {0, 0, 0, INT_MAX}, {1, 1, 1, 2}},
                                                    {{"begin_mask", {1, 1, 1, 0}},
                                                     {"end_mask", {1, 1, 1, 0}},
                                                     {"new_axis_mask", {}},
                                                     {"shrink_axis_mask", {}},
                                                     {"ellipsis_mask", {}}});
    auto unsqueeze_2 =
        makeOP<ov::opset1::Reshape>({slice_3, {-1, num_heads, 1, (rotary_ndims / 2), 1}}, {{"special_zero", false}});
    auto stack = makeOP<ov::opset1::Concat>({unsqueeze_1, unsqueeze_2}, {{"axis", -1}});
    auto flatten = makeOP<ov::opset1::Reshape>({stack, {0, num_heads, 0, rotary_ndims}}, {{"special_zero", true}});
    auto multiply_1 = makeOP<ov::opset1::Multiply>({flatten, repeat_interleave_sin}, {{"auto_broadcast", "numpy"}});
    auto add = makeOP<ov::opset1::Add>({multiply, multiply_1}, {{"auto_broadcast", "numpy"}});
    std::shared_ptr<ov::Node> slice_or_split_5 = nullptr;
    if (use_split) {
        slice_or_split_5 = slice_or_split_1;
    } else {
        slice_or_split_5 =
            makeOP<ov::opset1::StridedSlice>({transpose, {0, 0, 0, rotary_ndims}, {0, 0, 0, INT_MAX}, {1, 1, 1, 1}},
                                            {{"begin_mask", {1, 1, 1, 0}},
                                            {"end_mask", {1, 1, 1, 0}},
                                            {"new_axis_mask", {}},
                                            {"shrink_axis_mask", {}},
                                            {"ellipsis_mask", {}}});
    }
    ov::Output<ov::Node> slice_or_split_output_5 = use_split ? slice_or_split_5->output(1) : slice_or_split_5->output(0);
    auto concat = makeOP<ov::opset1::Concat>({add, slice_or_split_output_5}, {{"axis", -1}});
    return std::make_shared<ov::Model>(ov::OutputVector{concat}, ov::ParameterVector{input, cos, sin});
}

void RoPETestChatGLMHF::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    auto& input_shape = targetInputStaticShapes[0];
    auto seq_length = input_shape[0];

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;

    auto cos_data = in_data;
    cos_data.seed = 10;

    auto sin_data = in_data;
    sin_data.seed = 20;

    ov::Tensor t_input =
        utils::create_and_fill_tensor(funcInputs[0].get_element_type(), targetInputStaticShapes[0], in_data);
    ov::Tensor t_cos =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), targetInputStaticShapes[1], cos_data);
    ov::Tensor t_sin =
        utils::create_and_fill_tensor(funcInputs[2].get_element_type(), targetInputStaticShapes[2], sin_data);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_sin});
}

void RoPETestChatGLMHF::SetUp() {
    const auto& [element_type, _targetDevice, use_split] = this->GetParam();
    targetDevice = _targetDevice;

    const int seq_length = 7;
    const int num_heads = 32;
    const int rotary_ndims = 64;

    std::vector<InputShape> input_shapes = {{{-1, 1, 4096}, {{seq_length, 1, 4096}}},
                                            {{-1, 1, 1, (rotary_ndims / 2)}, {{seq_length, 1, 1, (rotary_ndims / 2)}}},
                                            {{-1, 1, 1, (rotary_ndims / 2)}, {{seq_length, 1, 1, (rotary_ndims / 2)}}}};
    init_input_shapes(input_shapes);
    function = buildROPE_ChatGLMHF(-1, num_heads, rotary_ndims, element_type, use_split);
}

std::string RoPETestChatGLMHF::getTestCaseName(const testing::TestParamInfo<rope_params_chatglm>& obj) {
    const auto& [element_type, targetDevice, use_split] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << "_element_type=" << element_type.to_string() << "_use_split_" << use_split;
    return result.str();
}

std::shared_ptr<ov::Model> RoPETestGPTOSS::buildROPE_GPTOSS(int num_head,
                                                            int rotary_dims,
                                                            ov::element::Type element_type) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, -1, num_head, rotary_dims});
    input->set_friendly_name("input");
    auto permute_Transpose = makeOP<opset1::Transpose>({input, {0, 2, 1, 3}}, {});
    auto cos = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, 1, -1, rotary_dims/2});
    cos->set_friendly_name("cos");
    auto sin = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{-1, 1, -1, rotary_dims/2});
    sin->set_friendly_name("sin");
    auto variadicSplit = makeOP<opset1::VariadicSplit>({permute_Transpose, -1, {rotary_dims/2, -1}});
    auto first_half_mul_cos = makeOP<opset1::Multiply>({variadicSplit->output(0), cos}, {{"auto_broadcast", "numpy"}});

    auto second_half_mul_sin = makeOP<opset1::Multiply>({variadicSplit->output(1), sin}, {{"auto_broadcast", "numpy"}});
    auto neg_one = makeConst(element_type, {}, std::vector<float>{-1.0f});
    auto neg = makeOP<opset1::Multiply>({second_half_mul_sin, neg_one}, {{"auto_broadcast", "numpy"}});
    auto sub_Subtract = makeOP<opset1::Add>({first_half_mul_cos, neg}, {{"auto_broadcast", "numpy"}});


    auto second_half_mul_cos = makeOP<opset1::Multiply>({variadicSplit->output(1), cos}, {{"auto_broadcast", "numpy"}});
    auto first_half_mul_sin = makeOP<opset1::Multiply>({variadicSplit->output(0), sin}, {{"auto_broadcast", "numpy"}});
    auto add_Add = makeOP<opset1::Add>({second_half_mul_cos, first_half_mul_sin}, {{"auto_broadcast", "numpy"}});
    auto cat_Concat = makeOP<opset1::Concat>({sub_Subtract, add_Add}, {{"axis", -1}});
    return std::make_shared<ov::Model>(cat_Concat, ov::ParameterVector{input, cos, sin});
}

void RoPETestGPTOSS::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    auto& input_shape = targetInputStaticShapes[0];
    auto& cos_shape = targetInputStaticShapes[1];
    auto& sin_shape = targetInputStaticShapes[2];

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;
    auto cos_data = in_data;
    cos_data.seed = 10;

    auto sin_data = in_data;
    sin_data.seed = 20;
    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), input_shape, in_data);
    ov::Tensor t_cos_cache =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), cos_shape, cos_data);
    ov::Tensor t_sin_cache =
        utils::create_and_fill_tensor(funcInputs[2].get_element_type(), sin_shape, sin_data);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos_cache});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_sin_cache});
}

std::string RoPETestGPTOSS::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "type=" << element_type << "_"
           << "targetDevice=" << targetDevice;
    return result.str();
}

void RoPETestGPTOSS::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 5;
    const int seq_length = 7;
    const int num_head = 8;
    const int rotary_dims = 64;

    InputShape input = {{batch, seq_length, num_head, rotary_dims}, {{batch, seq_length, num_head, rotary_dims}}};
    InputShape cos = {{batch, 1, seq_length, rotary_dims/2}, {{batch, 1, seq_length, rotary_dims/2}}};
    InputShape sin = {{batch, 1, seq_length, rotary_dims/2}, {{batch, 1, seq_length, rotary_dims/2}}};
    init_input_shapes({input, cos, sin});
    function = buildROPE_GPTOSS(num_head, rotary_dims, element_type);
}

ov::Output<ov::Node> RoPETestLtxVideo::apply_rope_ltx_video(const ov::Output<ov::Node>& input,
                                                            const ov::Output<ov::Node>& cos,
                                                            const ov::Output<ov::Node>& sin,
                                                            int rotary_dims) {
    auto reshape_shape = makeConst(element::i64, ov::Shape({4}), {0, 0, rotary_dims / 2, 2});
    auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_shape, true);

    auto split_axis = makeConst(element::i64, ov::Shape(), {-1});
    auto split = std::make_shared<ov::op::v1::Split>(reshape, split_axis, 2);

    auto neg_const = makeConst(input.get_element_type(), ov::Shape({}), {-1.0f});
    auto neg_imag = std::make_shared<ov::op::v1::Multiply>(split->output(1), neg_const);

    auto concat = std::make_shared<ov::op::v0::Concat>(OutputVector{neg_imag, split->output(0)}, -1);

    auto reshape_back_shape = makeConst(element::i64, ov::Shape({3}), {0, 0, rotary_dims});
    auto reshape_back = std::make_shared<ov::op::v1::Reshape>(concat, reshape_back_shape, true);

    auto mul_cos = std::make_shared<ov::op::v1::Multiply>(input, cos);
    auto mul_sin = std::make_shared<ov::op::v1::Multiply>(reshape_back, sin);
    return std::make_shared<ov::op::v1::Add>(mul_cos, mul_sin);
}

std::shared_ptr<ov::Model> RoPETestLtxVideo::buildROPE_LtxVideo(int batch,
                                                                int seq_length,
                                                                int rotary_dims,
                                                                ov::element::Type element_type) {
    auto input = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{batch, seq_length, rotary_dims});
    auto cos_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, seq_length, rotary_dims});
    auto sin_cache = std::make_shared<ov::opset1::Parameter>(element_type, PartialShape{1, seq_length, rotary_dims});
    auto result = apply_rope_ltx_video(input, cos_cache, sin_cache, rotary_dims);
    return std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input, cos_cache, sin_cache});
}

void RoPETestLtxVideo::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;

    auto cos_data = in_data;
    cos_data.seed = 10;

    auto sin_data = in_data;
    sin_data.seed = 20;

    ov::Tensor t_input = utils::create_and_fill_tensor(funcInputs[0].get_element_type(), targetInputStaticShapes[0], in_data);
    ov::Tensor t_cos = utils::create_and_fill_tensor(funcInputs[1].get_element_type(), targetInputStaticShapes[1], cos_data);
    ov::Tensor t_sin = utils::create_and_fill_tensor(funcInputs[2].get_element_type(), targetInputStaticShapes[2], sin_data);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_sin});
}

void RoPETestLtxVideo::SetUp() {
    const auto& [element_type, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 1;
    const int seq_length = 2520;
    const int rotary_dims = 2048;

    std::vector<InputShape> input_shapes = {
        {{batch, seq_length, rotary_dims}, {{batch, seq_length, rotary_dims}}},
        {{1, seq_length, rotary_dims}, {{1, seq_length, rotary_dims}}},
        {{1, seq_length, rotary_dims}, {{1, seq_length, rotary_dims}}}
    };
    init_input_shapes(input_shapes);
    function = buildROPE_LtxVideo(batch, seq_length, rotary_dims, element_type);
}

std::string RoPETestLtxVideo::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [element_type, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << "_element_type=" << element_type.to_string();
    return result.str();
}

// As LTXVideoRotaryPosEmbed in diffusers, with (grid * 2 - 1) * freqs folded into Multiply -> Add:
// grid -> Unsqueeze -> Multiply -> Add -> Transpose -> Reshape -> Sin/Cos -> repeat_interleave -> pad -> RoPE
void RoPETestLtxVideoTables::SetUp() {
    const auto& [inference_precision, device] = this->GetParam();
    targetDevice = device;
    configuration.insert({ov::hint::inference_precision.name(), inference_precision});
    // low precision angles give O(1) errors
    abs_threshold = 0.05;
    rel_threshold = 0.01;

    constexpr int seq_length = 128;
    constexpr int rotary_dims = 2048;
    constexpr int bands = rotary_dims / 6;
    constexpr int padding = rotary_dims - 6 * bands;
    init_input_shapes(
        {{{1, seq_length, rotary_dims}, {{1, seq_length, rotary_dims}}}, {{1, seq_length, 3}, {{1, seq_length, 3}}}});

    auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, seq_length, rotary_dims});
    auto grid = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, seq_length, 3});

    // freqs = theta ** linspace(0, 1, bands) * pi / 2, up to ~1.6e4
    constexpr double pi = 3.14159265358979323846;
    std::vector<float> coefficient(bands);
    std::vector<float> offset(bands);
    for (int i = 0; i < bands; ++i) {
        const auto freq = std::pow(10000.0, static_cast<double>(i) / (bands - 1)) * pi / 2.0;
        coefficient[i] = static_cast<float>(2.0 * freq);
        offset[i] = static_cast<float>(-freq);
    }
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(grid, makeConst(element::i64, ov::Shape{}, {-1}));
    auto multiply = std::make_shared<ov::op::v1::Multiply>(unsqueeze, makeConst(element::f32, {bands}, coefficient));
    auto add = std::make_shared<ov::op::v1::Add>(multiply, makeConst(element::f32, {bands}, offset));
    auto transpose = std::make_shared<ov::op::v1::Transpose>(add, makeConst(element::i64, {4}, {0, 1, 3, 2}));
    auto angles = std::make_shared<ov::op::v1::Reshape>(transpose, makeConst(element::i64, {3}, {0, 0, -1}), true);

    std::vector<int64_t> interleave(6 * bands);
    for (size_t i = 0; i < interleave.size(); ++i) {
        interleave[i] = static_cast<int64_t>(i / 2);
    }
    auto make_table = [&](const std::shared_ptr<ov::Node>& trig, float pad_value) {
        auto repeated = std::make_shared<ov::op::v8::Gather>(trig,
                                                             makeConst(element::i64, {interleave.size()}, interleave),
                                                             makeConst(element::i64, ov::Shape{}, {-1}));
        auto pad = makeConst(element::f32,
                             {1, seq_length, padding},
                             std::vector<float>(static_cast<size_t>(seq_length * padding), pad_value));
        return std::make_shared<ov::op::v0::Concat>(OutputVector{pad, repeated}, -1);
    };
    auto cos_table = make_table(std::make_shared<ov::op::v0::Cos>(angles), 1.0f);
    auto sin_table = make_table(std::make_shared<ov::op::v0::Sin>(angles), 0.0f);

    auto result = apply_rope_ltx_video(input, cos_table, sin_table, rotary_dims);
    function = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input, grid});
}

void RoPETestLtxVideoTables::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();
    ov::test::utils::InputGenerateData input_data(-1, 2, 32768, 1);
    // fractional positions in [0, 1]
    ov::test::utils::InputGenerateData grid_data(0, 1, 1000, 2);
    inputs.clear();
    inputs.insert(
        {funcInputs[0].get_node_shared_ptr(),
         utils::create_and_fill_tensor(funcInputs[0].get_element_type(), targetInputStaticShapes[0], input_data)});
    inputs.insert(
        {funcInputs[1].get_node_shared_ptr(),
         utils::create_and_fill_tensor(funcInputs[1].get_element_type(), targetInputStaticShapes[1], grid_data)});
}

std::string RoPETestLtxVideoTables::getTestCaseName(const testing::TestParamInfo<rope_params>& obj) {
    const auto& [inference_precision, targetDevice] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << "_inference_precision=" << inference_precision;
    return result.str();
}

std::shared_ptr<ov::Model> RoPETestCohere::buildROPE_Cohere(int batch,
                                                            int seq_length,
                                                            int num_head,
                                                            int rotary_dims,
                                                            ov::element::Type element_type,
                                                            bool use_pa_pattern) {
    // Q/K projection layout before Transpose: BSNH [batch, seq, num_head, rotary_dims].
    auto input = std::make_shared<ov::op::v0::Parameter>(element_type, PartialShape{batch, seq_length, num_head, rotary_dims});
    input->set_friendly_name("input");
    // cos/sin broadcast over batch and heads: [1, 1, seq, rotary_dims].
    auto cos = std::make_shared<ov::op::v0::Parameter>(element_type, PartialShape{1, 1, seq_length, rotary_dims});
    cos->set_friendly_name("cos");
    auto sin = std::make_shared<ov::op::v0::Parameter>(element_type, PartialShape{1, 1, seq_length, rotary_dims});
    sin->set_friendly_name("sin");

    // Transpose {0,2,1,3}: BSNH -> BNSH. RoPEFusionPreprocess absorbs it into the fused RoPE
    // (input_trans0213=true), which is the code path fixed for the interleaved GPU kernel.
    auto x = makeOP<ov::op::v1::Transpose>({input, {0, 2, 1, 3}});

    // Cohere-style interleaved rotation using strided Slice (matches RoPEFusionCohere pattern).
    // x_odd  = x[..., 1::2]  (odd indices along last axis)
    // x_even = x[..., 0::2]  (even indices along last axis)
    auto make_slice = [&](int64_t start) {
        return std::make_shared<ov::op::v8::Slice>(
            x,
            makeConst(ov::element::i64, ov::Shape{1}, {start}),
            makeConst(ov::element::i64, ov::Shape{1}, {std::numeric_limits<int64_t>::max()}),
            makeConst(ov::element::i64, ov::Shape{1}, {int64_t{2}}),
            makeConst(ov::element::i64, ov::Shape{1}, {int64_t{3}}));
    };
    auto x_odd  = make_slice(1);
    auto x_even = make_slice(0);

    auto neg_x_odd = std::make_shared<ov::op::v1::Multiply>(
        x_odd, makeConst(element_type, ov::Shape{1}, {-1.0f}));

    // stack((-x_odd, x_even), dim=-1):
    //   PA pattern: Reshape(x, [B,H,L,rotary_dims/2,1]) — SDPAToPagedAttention canonicalizes
    //               Unsqueeze into Reshape with explicit shapes when seq-length becomes 1.
    //   SDPA pattern: Unsqueeze(x, -1)
    std::shared_ptr<ov::Node> neg_x_odd_unsq, x_even_unsq;
    if (use_pa_pattern) {
        auto unsq_shape = makeConst(ov::element::i32, ov::Shape{5},
                                    std::vector<int32_t>{batch, num_head, seq_length, rotary_dims / 2, 1});
        neg_x_odd_unsq = std::make_shared<ov::op::v1::Reshape>(neg_x_odd, unsq_shape, false);
        x_even_unsq = std::make_shared<ov::op::v1::Reshape>(x_even, unsq_shape, false);
    } else {
        neg_x_odd_unsq = std::make_shared<ov::op::v0::Unsqueeze>(
            neg_x_odd, makeConst(ov::element::i64, ov::Shape{}, {-1}));
        x_even_unsq = std::make_shared<ov::op::v0::Unsqueeze>(
            x_even, makeConst(ov::element::i64, ov::Shape{}, {-1}));
    }
    auto stack = std::make_shared<ov::op::v0::Concat>(OutputVector{neg_x_odd_unsq, x_even_unsq}, -1);

    // flatten(-2) using special_zero=true: {0,0,0,-1} -> [B,H,L,rotary_dims]
    auto flatten_shape = makeConst(ov::element::i64, ov::Shape{4}, {0LL, 0LL, 0LL, -1LL});
    auto x_rotate = std::make_shared<ov::op::v1::Reshape>(stack, flatten_shape, true);

    auto y1 = std::make_shared<ov::op::v1::Multiply>(x, cos);
    auto y2 = std::make_shared<ov::op::v1::Multiply>(x_rotate, sin);
    auto y = std::make_shared<ov::op::v1::Add>(y1, y2);

    return std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{input, cos, sin});
}

void RoPETestCohere::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    const auto& funcInputs = function->inputs();

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = -1;
    in_data.range = 2;
    in_data.resolution = 32768;

    auto cos_data = in_data;
    cos_data.seed = 10;

    auto sin_data = in_data;
    sin_data.seed = 20;

    ov::Tensor t_input =
        utils::create_and_fill_tensor(funcInputs[0].get_element_type(), targetInputStaticShapes[0], in_data);
    ov::Tensor t_cos =
        utils::create_and_fill_tensor(funcInputs[1].get_element_type(), targetInputStaticShapes[1], cos_data);
    ov::Tensor t_sin =
        utils::create_and_fill_tensor(funcInputs[2].get_element_type(), targetInputStaticShapes[2], sin_data);

    inputs.clear();
    inputs.insert({funcInputs[0].get_node_shared_ptr(), t_input});
    inputs.insert({funcInputs[1].get_node_shared_ptr(), t_cos});
    inputs.insert({funcInputs[2].get_node_shared_ptr(), t_sin});
}

void RoPETestCohere::SetUp() {
    const auto& [element_type, _targetDevice, use_pa_pattern] = this->GetParam();
    targetDevice = _targetDevice;

    const int batch = 2;
    const int seq_length = 7;
    const int num_head = 8;
    const int rotary_dims = 128;

    InputShape input = {{batch, seq_length, num_head, rotary_dims}, {{batch, seq_length, num_head, rotary_dims}}};
    InputShape cos = {{1, 1, seq_length, rotary_dims}, {{1, 1, seq_length, rotary_dims}}};
    InputShape sin = {{1, 1, seq_length, rotary_dims}, {{1, 1, seq_length, rotary_dims}}};
    init_input_shapes({input, cos, sin});
    function = buildROPE_Cohere(batch, seq_length, num_head, rotary_dims, element_type, use_pa_pattern);
}

std::string RoPETestCohere::getTestCaseName(const testing::TestParamInfo<rope_params_cohere>& obj) {
    const auto& [element_type, targetDevice, use_pa_pattern] = obj.param;
    std::ostringstream result;
    result << "targetDevice=" << targetDevice << "_element_type=" << element_type.to_string()
           << "_use_pa_pattern=" << use_pa_pattern;
    return result.str();
}

}  // namespace test
}  // namespace ov
