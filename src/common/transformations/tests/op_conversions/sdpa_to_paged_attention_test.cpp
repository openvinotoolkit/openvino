// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/pass/sdpa_to_paged_attention.hpp"

#include <gtest/gtest.h>

#include <set>

#include "../common_optimizations/ssm_test_models.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/bitwise_not.hpp"
#include "openvino/op/bitwise_or.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/einsum.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/mod.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/paged_sparse_attention.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/qsa_prepare.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/roll.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/selective_ssm.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/sparse_attention.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/op/variadic_split.hpp"
#include "transformations/common_optimizations/fuse_ssm.hpp"
#include "transformations/paged_attention/eliminate_conv_padding_mask_gating.hpp"
#include "transformations/paged_attention/gemma4_mtp_state_management_pattern.hpp"
#include "transformations/paged_attention/paged_sparse_attention_fusion.hpp"
#include "transformations/paged_attention/position_ids_replacer.hpp"
#include "transformations/paged_attention/prev_sequence_length_pattern.hpp"
#include "transformations/paged_attention/state_management_pattern.hpp"
#include "transformations/paged_attention/total_sequence_length_pattern.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/utils/gen_pattern.hpp"

using namespace ov;
using namespace std;
using namespace testing;
using namespace ov::gen_pattern;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v6 = ov::op::v6;
namespace v8 = ov::op::v8;
namespace v12 = ov::op::v12;
namespace v13 = ov::op::v13;
namespace v15 = ov::op::v15;
namespace {

// Constants and Parameters attributes:
auto el_type_i64 = std::pair<std::string, detail::AttrAny>({"element_type", "i64"});
auto el_type_i32 = std::pair<std::string, detail::AttrAny>({"element_type", "i32"});
auto el_type_f32 = std::pair<std::string, detail::AttrAny>({"element_type", "f32"});

// Convert ops attributes:
auto dest_type_i64 = std::pair<std::string, detail::AttrAny>({"destination_type", "i64"});
auto dest_type_f32 = std::pair<std::string, detail::AttrAny>({"destination_type", "f32"});
auto dest_type_f16 = std::pair<std::string, detail::AttrAny>({"destination_type", "f16"});

// Other attributes:
auto numpy_broadcast = std::pair<std::string, detail::AttrAny>({"auto_broadcast", "numpy"});
auto special_zero_true = std::pair<std::string, detail::AttrAny>({"special_zero", true});

auto single_val = [](int rank, float val) {
    return makeConst(element::f32, ov::Shape{std::vector<size_t>(rank, 1)}, {val});
};

enum QKV : int { Q = 0, K = 1, V = 2 };
vector<int> MOCK_VALUE = {1};

#define WEIGHTS           1024
#define ATTENTION_WEIGHTS 512

class Qwen7bChatSDPA {
public:
    static std::shared_ptr<Node> gen_embeddings(const std::shared_ptr<Node>& input_ids) {
        auto view_reshape = makeOP<v1::Reshape>({input_ids, {-1, 0}}, {special_zero_true});
        auto input_ids_i64 = makeOP<v0::Convert>({view_reshape}, {dest_type_i64});

        auto weights = makeConst(element::u8, {WEIGHTS, 4096}, MOCK_VALUE);
        auto weights_fp16 = makeOP<v0::Convert>({weights}, {dest_type_f16});
        auto zero_point = makeConst(element::u8, {WEIGHTS, 1}, MOCK_VALUE);
        auto zero_point_fp16 = makeOP<v0::Convert>({zero_point}, {dest_type_f16});
        auto zero_point_subtract = makeOP<v1::Subtract>({weights_fp16, zero_point_fp16}, {numpy_broadcast});

        auto scale = makeConst(element::f16, {WEIGHTS, 1}, MOCK_VALUE);
        auto mul_scale = makeOP<v1::Multiply>({zero_point_subtract, scale}, {numpy_broadcast});
        auto fq_weights = makeOP<v0::Convert>({mul_scale}, {dest_type_f32});

        return makeOP<v8::Gather>({fq_weights, input_ids_i64, 0}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_attention_weights() {
        auto weights = makeConst(element::u8, {ATTENTION_WEIGHTS, 4096}, MOCK_VALUE);
        auto weights_f16 = makeOP<v0::Convert>({weights}, {dest_type_f16});

        auto zero_points = makeConst(element::u8, {ATTENTION_WEIGHTS, 1}, MOCK_VALUE);
        auto zero_points_f16 = makeOP<v0::Convert>({zero_points}, {dest_type_f16});
        auto subtract = makeOP<v1::Subtract>({weights_f16, zero_points_f16}, {numpy_broadcast});

        auto scale = makeConst(element::f16, {ATTENTION_WEIGHTS, 1}, MOCK_VALUE);
        auto mul = makeOP<v1::Multiply>({subtract, scale}, {numpy_broadcast});
        return makeOP<v0::Convert>({mul}, {dest_type_f32});
    }

    static std::shared_ptr<Node> gen_qkv_proj(const std::shared_ptr<Node>& embeddings) {
        auto _const_0 = single_val(/*rank*/ 3, /*val*/ 2);
        auto pow = makeOP<v1::Power>({embeddings, _const_0}, {numpy_broadcast});
        auto mean = makeOP<v1::ReduceMean>({pow, {-1}}, {{"keep_dims", true}});

        auto _const_1 = single_val(/*rank*/ 3, /*val*/ 1);
        auto add = makeOP<v1::Add>({mean, _const_1}, {numpy_broadcast});
        auto sqrt = makeOP<v0::Sqrt>({add});

        auto _const_2 = single_val(/*rank*/ 3, /*val*/ 1);
        auto div = makeOP<v1::Divide>({_const_2, sqrt}, {numpy_broadcast, {"m_pythondiv", true}});
        auto mul_0 = makeOP<v1::Multiply>({embeddings, div}, {numpy_broadcast});

        auto _const_3 = makeConst(element::f32, {1, 1, 4096}, MOCK_VALUE);
        auto mul_1 = makeOP<v1::Multiply>({mul_0, _const_3}, {numpy_broadcast});
        auto attention_weights = gen_attention_weights();
        auto linear_matmul =
            makeOP<v0::MatMul>({mul_1, attention_weights}, {{"transpose_a", false}, {"transpose_b", true}});

        auto _const_4 = makeConst(element::f32, {1, 1, ATTENTION_WEIGHTS}, MOCK_VALUE);
        auto linear_add = makeOP<v1::Add>({linear_matmul, _const_4}, {numpy_broadcast});
        return makeOP<v1::VariadicSplit>({linear_add, 2, {4096, 4096, -1}});
    }

    static std::shared_ptr<Node> gen_cache(const std::shared_ptr<Node>& input_ids,
                                           const std::shared_ptr<Node>& beam_idx,
                                           const std::string& name) {
        auto shape_of = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto gather = makeOP<v8::Gather>({shape_of, {0}, 0}, {{"batch_dims", 0}});
        auto concat = makeOP<v0::Concat>({gather, {0ll}, {32ll}, {128ll}}, {{"axis", 0}});
        auto init_to_read = makeOP<v1::Broadcast>({0.000000f, concat}, {{"mode", "numpy"}});
        auto cache = makeOP<v6::ReadValue>(
            {init_to_read},
            {{"variable_id", name}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, DYN, 32, 128}}});
        return makeOP<v8::Gather>({cache, beam_idx, 0}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_current_len(const std::shared_ptr<Node>& input_ids) {
        auto shape_of = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        return makeOP<v8::Gather>({shape_of, {1}, 0}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_past_len(const std::shared_ptr<Node>& k_cache) {
        auto shape_of = makeOP<v3::ShapeOf>({k_cache}, {{"output_type", "i64"}});
        return makeOP<v8::Gather>({shape_of, {1}, 0}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_total_len(const std::shared_ptr<Node>& cur_len,
                                               const std::shared_ptr<Node>& past_len) {
        return makeOP<v1::Add>({cur_len, past_len}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_rope(QKV idx,
                                          const std::shared_ptr<Node>& qkv_proj,
                                          const std::shared_ptr<Node>& head_size,
                                          const std::shared_ptr<Node>& sliced_sin,
                                          const std::shared_ptr<Node>& sliced_cos) {
        auto current_k = makeOP<v1::Reshape>({qkv_proj->output(idx), {0, 0, 32, 128}}, {special_zero_true});
        auto sliced_k = makeOP<v8::Slice>({current_k, {0}, head_size, {1}, {3}});
        auto mul_1 = makeOP<v1::Multiply>({sliced_k, sliced_cos}, {numpy_broadcast});

        auto reshape = makeOP<v1::Reshape>({sliced_k, {0, 0, 32, 2, 64}}, {special_zero_true});
        auto split_1 = makeOP<v1::Split>({reshape, -2}, {{"num_splits", 2}});
        auto list_unpack_1 = makeOP<v0::Squeeze>({split_1->output(1), -2});

        auto _const = single_val(/*rank*/ 4, /*val*/ 1);
        auto mul_2 = makeOP<v1::Multiply>({list_unpack_1, _const}, {numpy_broadcast});
        auto list_unpack_2 = makeOP<v0::Squeeze>({split_1->output(0), -2});
        auto concat = makeOP<v0::Concat>({mul_2, list_unpack_2}, {{"axis", -1}});

        auto mul_3 = makeOP<v1::Multiply>({concat, sliced_sin}, {numpy_broadcast});
        return makeOP<v1::Add>({mul_1, mul_3}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_rope_emb_sin(const std::shared_ptr<Node>& total_seq_len,
                                                  const std::shared_ptr<Node>& neg_mul,
                                                  std::shared_ptr<Node>& head_size,
                                                  element::Type model_precision) {
        auto sin = makeConst(model_precision, {1, 4096, 1, 128}, MOCK_VALUE);
        if (model_precision != element::f32) {
            sin = makeOP<v0::Convert>({sin}, {dest_type_f32});
        }
        auto sliced_sin_by_total = makeOP<v8::Slice>({sin, {0}, total_seq_len, {1}, {1}});
        auto rotary_emb_sin_shape = makeOP<v3::ShapeOf>({sliced_sin_by_total}, {{"output_type", "i64"}});
        head_size = makeOP<v8::Gather>({rotary_emb_sin_shape, {3}, 0}, {{"batch_dims", 0}});
        return makeOP<v8::Slice>({sliced_sin_by_total, neg_mul, {LLONG_MAX}, {1}, {1}});
    }

    static std::shared_ptr<Node> gen_rope_emb_cos(const std::shared_ptr<Node>& total_seq_len,
                                                  const std::shared_ptr<Node>& neg_mul,
                                                  element::Type model_precision) {
        auto cos = makeConst(model_precision, {1, 4096, 1, 128}, MOCK_VALUE);
        if (model_precision != element::f32) {
            cos = makeOP<v0::Convert>({cos}, {dest_type_f32});
        }
        auto sliced_cos_by_total = makeOP<v8::Slice>({cos, {0}, total_seq_len, {1}, {1}});
        return makeOP<v8::Slice>({sliced_cos_by_total, neg_mul, {LLONG_MAX}, {1}, {1}});
    }

    static std::shared_ptr<Node> neg_mul(const std::shared_ptr<Node>& current_seq_len) {
        return makeOP<v1::Multiply>({current_seq_len, {-1ll}}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_V(const std::shared_ptr<Node>& cache, const std::shared_ptr<Node>& qkv_proj) {
        auto v_current = makeOP<v1::Reshape>({qkv_proj->output(2), {0, 0, 32, 128}}, {special_zero_true});
        auto v_total = makeOP<v0::Concat>({cache, v_current}, {{"axis", 1}});
        return makeOP<v1::Transpose>({v_total, {0, 2, 1, 3}});
    }

    static std::shared_ptr<Node> gen_K(const std::shared_ptr<Node>& cache, const std::shared_ptr<Node>& rope_K) {
        auto full_k = makeOP<v0::Concat>({cache, rope_K}, {{"axis", 1}});
        return makeOP<v1::Transpose>({full_k, {0, 2, 1, 3}});
    }

    static std::shared_ptr<Node> gen_Q(const std::shared_ptr<Node>& past_seq_len_2,
                                       const std::shared_ptr<Node>& total_seq_len_2,
                                       const std::shared_ptr<Node>& rope_Q) {
        auto const_ = makeConst(element::f32, {1, 32767, 1, 1}, MOCK_VALUE);
        auto slice = makeOP<v8::Slice>({const_, past_seq_len_2, total_seq_len_2, {1}, {1}});
        auto mul = makeOP<v1::Multiply>({rope_Q, slice}, {numpy_broadcast});
        return makeOP<v1::Transpose>({mul, {0, 2, 1, 3}});
    }

    static std::shared_ptr<Node> gen_total_seq_len_2(const std::shared_ptr<Node>& past_k_len,
                                                     const std::shared_ptr<Node>& rope_k) {
        auto shape_rope_k = makeOP<v3::ShapeOf>({rope_k}, {{"output_type", "i64"}});
        auto cur_len = makeOP<v8::Gather>({shape_rope_k, {1}, 0}, {{"batch_dims", 0}});
        return makeOP<v1::Add>({past_k_len, cur_len}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_past_seq_len_2(const std::shared_ptr<Node>& total_seq_len,
                                                    const std::shared_ptr<Node>& rope_q) {
        auto shape_rope_q = makeOP<v3::ShapeOf>({rope_q}, {{"output_type", "i64"}});
        auto cur_len = makeOP<v8::Gather>({shape_rope_q, {1}, 0}, {{"batch_dims", 0}});
        return makeOP<v1::Subtract>({total_seq_len, cur_len}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_attention_mask(const std::shared_ptr<Node>& Q_in,
                                                    const std::shared_ptr<Node>& attention_mask_in,
                                                    const std::shared_ptr<Node>& total_seq_len) {
        auto _const = makeConst(element::boolean, {1, 1, 8192, 8192}, MOCK_VALUE);
        auto shape_of_q = makeOP<v3::ShapeOf>({Q_in}, {{"output_type", "i64"}});
        auto gather = makeOP<v8::Gather>({shape_of_q, {2}, 0}, {{"batch_dims", 0}});
        auto sub_1 = makeOP<v1::Subtract>({total_seq_len, gather}, {numpy_broadcast});
        auto concat = makeOP<v0::Concat>({sub_1, {0ll}}, {{"axis", 0}});
        auto broadcast = makeOP<v3::Broadcast>({total_seq_len, {2}}, {{"mode", "numpy"}});
        auto slice = makeOP<v8::Slice>({_const, concat, broadcast, {1, 1}, {2, 3}});
        auto bitwise_not = makeOP<v13::BitwiseNot>({slice});

        auto _const_1 = single_val(/*rank*/ 4, /*val*/ 1);
        auto view_reshape = makeOP<v1::Reshape>({attention_mask_in, {0, 0}}, {special_zero_true});
        auto unsqueeze_0 = makeOP<v0::Unsqueeze>({view_reshape, 1});
        auto unsqueeze_1 = makeOP<v0::Unsqueeze>({unsqueeze_0, 2});
        auto convert_0 = makeOP<v0::Convert>({unsqueeze_1}, {dest_type_f32});

        auto _const_2 = single_val(/*rank*/ 4, /*val*/ 1);
        auto mul_1 = makeOP<v1::Multiply>({convert_0, _const_2}, {numpy_broadcast});
        auto sub_2 = makeOP<v1::Subtract>({_const_1, mul_1}, {numpy_broadcast});

        auto _const_3 = single_val(/*rank*/ 4, /*val*/ 1);
        auto mul_2 = makeOP<v1::Multiply>({sub_2, _const_3}, {numpy_broadcast});
        auto list_construct = makeOP<v0::Concat>({{1ll}, {1ll}, gather, {1ll}}, {{"axis", 0}});
        auto expand_broadcast = makeOP<v3::Broadcast>({mul_2, list_construct}, {{"mode", "bidirectional"}});
        return makeOP<v1::Select>({bitwise_not, -FLT_MAX, expand_broadcast}, {numpy_broadcast});
    }
};

class Qwen7bChatPA {
public:
    static std::shared_ptr<Node> gen_embeddings(const std::shared_ptr<Node>& input_ids) {
        auto weights = makeConst(element::u8, {WEIGHTS, 4096}, MOCK_VALUE);
        auto weights_fp16 = makeOP<v0::Convert>({weights}, {dest_type_f16});

        auto zero_point = makeConst(element::u8, {WEIGHTS, 1}, MOCK_VALUE);
        auto zero_point_fp16 = makeOP<v0::Convert>({zero_point}, {dest_type_f16});
        auto sub = makeOP<v1::Subtract>({weights_fp16, zero_point_fp16}, {numpy_broadcast});

        auto scale = makeConst(element::f16, {WEIGHTS, 1}, MOCK_VALUE);
        auto mul = makeOP<v1::Multiply>({sub, scale}, {numpy_broadcast});
        auto mul_fp32 = makeOP<v0::Convert>({mul}, {dest_type_f32});

        auto reshape_view = makeOP<v1::Reshape>({input_ids, {-1, 0}}, {special_zero_true});
        auto reshape_view_i64 = makeOP<v0::Convert>({reshape_view}, {dest_type_i64});
        return makeOP<v8::Gather>({mul_fp32, reshape_view_i64, 0}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_qkv_proj(const std::shared_ptr<Node>& embeddings) {
        auto _const_0 = makeConst(element::f32, {1, 1, 1}, MOCK_VALUE);
        auto pow = makeOP<v1::Power>({embeddings, _const_0}, {numpy_broadcast});
        auto mean = makeOP<v1::ReduceMean>({pow, {-1}}, {{"keep_dims", true}});
        auto _const_1 = makeConst(element::f32, {1, 1, 1}, MOCK_VALUE);
        auto add_0 = makeOP<v1::Add>({mean, _const_1}, {numpy_broadcast});

        auto sqrt = makeOP<v0::Sqrt>({add_0});
        auto _const_2 = makeConst(element::f32, {1, 1, 1}, MOCK_VALUE);
        auto div = makeOP<v1::Divide>({_const_2, sqrt}, {numpy_broadcast, {"m_pythondiv", true}});
        auto mul_0 = makeOP<v1::Multiply>({embeddings, div}, {numpy_broadcast});

        auto _const_3 = makeConst(element::f32, {1, 1, 4096}, MOCK_VALUE);
        auto mul_1 = makeOP<v1::Multiply>({mul_0, _const_3}, {numpy_broadcast});

        auto _const_4 = makeConst(element::u8, {ATTENTION_WEIGHTS, 4096}, MOCK_VALUE);
        auto convert_0 = makeOP<v0::Convert>({_const_4}, {dest_type_f16});

        auto _const_5 = makeConst(element::u8, {ATTENTION_WEIGHTS, 1}, MOCK_VALUE);
        auto convert_1 = makeOP<v0::Convert>({_const_5}, {dest_type_f16});
        auto sub = makeOP<v1::Subtract>({convert_0, convert_1}, {numpy_broadcast});

        auto _const_6 = makeConst(element::f16, {ATTENTION_WEIGHTS, 1}, MOCK_VALUE);
        auto mul_2 = makeOP<v1::Multiply>({sub, _const_6}, {numpy_broadcast});
        auto convert_2 = makeOP<v0::Convert>({mul_2}, {dest_type_f32});
        auto matmul = makeOP<v0::MatMul>({mul_1, convert_2}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Constant_270 = makeConst(element::f32, {1, 1, ATTENTION_WEIGHTS}, MOCK_VALUE);
        auto add_1 = makeOP<v1::Add>({matmul, Constant_270}, {numpy_broadcast});

        return makeOP<v1::VariadicSplit>({add_1, 2, {4096, 4096, -1}});
    }

    static std::shared_ptr<Node> gen_rope(QKV idx,
                                          const std::shared_ptr<Node>& qkv_proj,
                                          const std::shared_ptr<Node>& head_size,
                                          const std::shared_ptr<Node>& sin,
                                          const std::shared_ptr<Node>& cos) {
        auto Q_or_K = makeOP<v1::Reshape>({qkv_proj->output(idx), {0, 0, 32, 128}}, {special_zero_true});
        auto sliced = makeOP<v8::Slice>({Q_or_K, {0}, head_size, {1}, {3}});
        auto mul_0 = makeOP<v1::Multiply>({sliced, sin}, {numpy_broadcast});

        auto reshape = makeOP<v1::Reshape>({sliced, {0, 0, 32, 2, 64}}, {special_zero_true});
        auto split = makeOP<v1::Split>({reshape, -2}, {{"num_splits", 2}});
        auto squeeze_0 = makeOP<v0::Squeeze>({split->output(1), -2});
        auto _const_0 = makeConst(element::f32, {1, 1, 1, 1}, {1.000000f});
        auto mul_1 = makeOP<v1::Multiply>({squeeze_0, _const_0}, {numpy_broadcast});

        auto squeeze_1 = makeOP<v0::Squeeze>({split->output(0), -2});
        auto concat = makeOP<v0::Concat>({mul_1, squeeze_1}, {{"axis", -1}});
        auto mul_2 = makeOP<v1::Multiply>({concat, cos}, {numpy_broadcast});
        return makeOP<v1::Add>({mul_0, mul_2}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_rope_emb_sin(const std::shared_ptr<Node>& max_context_len,
                                                  const std::shared_ptr<Node>& position_ids,
                                                  std::shared_ptr<Node>& head_size,
                                                  element::Type model_precision) {
        auto sin = makeConst(model_precision, {1, 4096, 1, 128}, MOCK_VALUE);
        if (model_precision != element::f32) {
            sin = makeOP<v0::Convert>({sin}, {dest_type_f32});
        }
        auto slice_sin = makeOP<v8::Gather>({sin, position_ids, 1}, {{"batch_dims", 0}});

        auto slice = makeOP<v8::Slice>({sin, {0}, max_context_len, {1}, {1}});
        auto shape_of = makeOP<opset3::ShapeOf>({slice}, {{"output_type", "i64"}});
        head_size = makeOP<v8::Gather>({shape_of, {3}, 0}, {{"batch_dims", 0}});

        return makeOP<v1::Reshape>({slice_sin, {-1, 1, 1, 128}}, {{"special_zero", false}});
    }

    static std::shared_ptr<Node> gen_rope_emb_cos(const std::shared_ptr<Node>& max_context_len,
                                                  const std::shared_ptr<Node>& position_ids,
                                                  element::Type model_precision) {
        auto cos = makeConst(model_precision, {1, 4096, 1, 128}, MOCK_VALUE);
        if (model_precision != element::f32) {
            cos = makeOP<v0::Convert>({cos}, {dest_type_f32});
        }
        auto slice = makeOP<v8::Gather>({cos, position_ids, 1}, {{"batch_dims", 0}});
        return makeOP<v1::Reshape>({slice, {-1, 1, 1, 128}}, {{"special_zero", false}});
    }

    static std::shared_ptr<Node> align_pa_layout(const std::shared_ptr<Node>& pa,
                                                 const std::shared_ptr<Node>& head_size) {
        auto shape = makeOP<v0::Concat>({{0ll}, {1ll}, {-1ll}, head_size}, {{"axis", 0}});
        auto reshaped = makeOP<v1::Reshape>({pa->output(0), shape}, {special_zero_true});
        return makeOP<v1::Transpose>({reshaped, {0, 2, 1, 3}});
    }

    static std::shared_ptr<Node> gen_current_len(const std::shared_ptr<Node>& rope_K) {
        auto shape_of = makeOP<opset3::ShapeOf>({rope_K}, {{"output_type", "i32"}});
        return makeOP<v8::Gather>({shape_of, {1}, 0ll}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_past_len(const std::shared_ptr<Node>& input_ids,
                                              const std::shared_ptr<Node>& max_context_len) {
        auto shape_of = makeOP<opset3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto cur_len = makeOP<v8::Gather>({shape_of, 1ll, 0ll}, {{"batch_dims", 0}});
        auto cur_len_i32 = makeOP<v0::Convert>({cur_len}, {{"destination_type", "i32"}});

        auto past_len = makeOP<v1::Subtract>({max_context_len, cur_len_i32}, {numpy_broadcast});
        auto past_len_i32 = makeOP<v0::Convert>({past_len}, {{"destination_type", "i32"}});
        return makeOP<v1::Reshape>({past_len_i32, {1}}, {special_zero_true});
    }

    static std::shared_ptr<Node> gen_total_len(const std::shared_ptr<Node>& cur_len,
                                               const std::shared_ptr<Node>& past_len) {
        return makeOP<v1::Add>({past_len, cur_len}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_V(const std::shared_ptr<Node>& qkv_proj, std::shared_ptr<Node>& head_size) {
        auto current_V = makeOP<v1::Reshape>({qkv_proj->output(2), {0, 0, 32, 128}}, {special_zero_true});
        auto gather = makeOP<v8::Gather>({{0, 2, 1, 3}, {0, 2, 1, 3}, 0ll}, {{"batch_dims", 0}});
        auto transpose = makeOP<v1::Transpose>({current_V, gather});

        auto shape_of = makeOP<opset3::ShapeOf>({transpose}, {{"output_type", "i64"}});
        auto gather_2 = makeOP<v8::Gather>({shape_of, -1ll, 0ll}, {{"batch_dims", 0}});
        head_size = makeOP<v0::Unsqueeze>({gather_2, 0});

        return makeOP<v1::Reshape>({transpose, {0, -1}}, {special_zero_true});
    }

    static std::shared_ptr<Node> gen_K(const std::shared_ptr<Node>& rope_K) {
        auto gather = makeOP<v8::Gather>({{0, 2, 1, 3}, {0, 2, 1, 3}, 0ll}, {{"batch_dims", 0}});
        auto transpose = makeOP<v1::Transpose>({rope_K, gather});
        return makeOP<v1::Reshape>({transpose, {0, -1}}, {special_zero_true});
    }

    static std::shared_ptr<Node> gen_Q(const std::shared_ptr<Node>& total_seq_len,
                                       const std::shared_ptr<Node>& rope_Q) {
        auto _const_1 = makeConst(element::f32, {1, 32767, 1, 1}, MOCK_VALUE);
        auto shape_of = makeOP<opset3::ShapeOf>({rope_Q}, {{"output_type", "i32"}});
        auto current_seq_len = makeOP<v8::Gather>({shape_of, {1}, 0ll}, {{"batch_dims", 0}});
        auto past_seq_len = makeOP<v1::Subtract>({total_seq_len, current_seq_len}, {numpy_broadcast});

        auto slice = makeOP<v8::Slice>({_const_1, past_seq_len, total_seq_len, {1}, {1}});
        auto mul = makeOP<v1::Multiply>({rope_Q, slice}, {numpy_broadcast});
        auto transpose_1 = makeOP<v1::Transpose>({mul, {0, 2, 1, 3}});

        auto transpose_2 = makeOP<v1::Transpose>({transpose_1, {0, 2, 1, 3}});
        return makeOP<v1::Reshape>({transpose_2, {0, -1}}, {special_zero_true});
    }
};

// ─── General parameterized building blocks for SDPA source models ───────────────────────────────

// Fake RoPE: minimal subgraph that maintains position_ids dependency.
// Real RoPE is ~20 nodes; we just need the data-flow edge for the pass to handle position_ids.
static std::shared_ptr<Node> gen_fake_rope(const std::shared_ptr<Node>& input,
                                           const std::shared_ptr<Node>& position_ids) {
    auto pos_f32 = makeOP<v0::Convert>({position_ids}, {dest_type_f32});
    auto pos_unsq = makeOP<v0::Unsqueeze>({pos_f32, -1});
    return makeOP<v1::Add>({input, pos_unsq}, {numpy_broadcast});
}

struct CacheInfo {
    std::shared_ptr<Node> past_gathered;
    std::shared_ptr<ov::op::util::Variable> variable;
};

struct KVNodes {
    std::shared_ptr<Node> concat;
    std::shared_ptr<v6::Assign> assign;
};

// KV cache init + beam gather.  Shape: [batch, num_heads, seq, head_size]
static CacheInfo gen_cache(const std::shared_ptr<Node>& input_ids,
                           const std::shared_ptr<Node>& beam_idx,
                           const std::string& name,
                           int num_heads,
                           int head_size) {
    auto shape_of = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
    auto gather = makeOP<v8::Gather>({shape_of, {0}, 0}, {{"batch_dims", 0}});
    auto concat =
        makeOP<v0::Concat>({gather, {static_cast<long long>(num_heads)}, {0ll}, {static_cast<long long>(head_size)}},
                           {{"axis", 0}});
    auto init_to_read = makeOP<v1::Broadcast>({0.000000f, concat}, {{"mode", "numpy"}});
    auto var = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{PartialShape{DYN, num_heads, DYN, head_size}, element::f32, name});
    std::shared_ptr<Node> cache = std::make_shared<v6::ReadValue>(init_to_read, var);
    auto past = makeOP<v8::Gather>({cache, beam_idx, 0}, {{"batch_dims", 0}});
    return CacheInfo{past, var};
}

// Q path: optional scale multiply → Reshape[B,S,H,D] → Transpose[B,H,S,D]
static std::shared_ptr<Node> gen_Q(const Output<Node>& q_proj, int num_heads, int head_size, bool has_scale = false) {
    Output<Node> input = q_proj;
    if (has_scale) {
        auto scale = makeConst(element::f32, {1, 1, 1}, MOCK_VALUE);
        input = makeOP<v1::Multiply>({input, scale}, {numpy_broadcast});
    }
    auto reshape = makeOP<v1::Reshape>({input, {0, 0, num_heads, head_size}}, {special_zero_true});
    return makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
}

// KV path: Reshape → Transpose → [fake_rope if position_ids] → Concat(past, new) + Assign
static KVNodes gen_KV(const CacheInfo& cache,
                      const Output<Node>& proj,
                      int num_heads,
                      int head_size,
                      const std::shared_ptr<Node>& position_ids = nullptr) {
    auto reshape = makeOP<v1::Reshape>({proj, {0, 0, num_heads, head_size}}, {special_zero_true});
    auto transpose = makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    std::shared_ptr<Node> to_concat = transpose;
    if (position_ids) {
        to_concat = gen_fake_rope(transpose, position_ids);
    }
    std::shared_ptr<Node> concat = makeOP<v0::Concat>({cache.past_gathered, to_concat}, {{"axis", -2}});
    auto assign = std::make_shared<v6::Assign>(concat, cache.variable);
    return KVNodes{concat, assign};
}

class Opt125mSDPA {
public:
    static std::shared_ptr<Node> gen_embeddings(const std::shared_ptr<Node>& input_ids,
                                                const std::shared_ptr<Node>& position_ids) {
        // Token embeddings: embed_tokens(input_ids)
        auto embed_weight = makeConst(element::f16, {50272, 768}, MOCK_VALUE);
        auto embed_weight_f32 = makeOP<v0::Convert>({embed_weight}, {dest_type_f32});
        auto ids_reshaped = makeOP<v1::Reshape>({input_ids, {-1, 0}}, {special_zero_true});
        auto ids_i32 = makeOP<v0::Convert>({ids_reshaped}, {{"destination_type", "i32"}});
        auto token_embed = makeOP<v8::Gather>({embed_weight_f32, ids_i32, 0}, {{"batch_dims", 0}});

        // Positional embeddings: embed_positions(position_ids + 2)
        auto pos_weight = makeConst(element::f32, {2050, 768}, MOCK_VALUE);
        auto pos_offset = makeConst(element::i64, {1, 1}, MOCK_VALUE);
        auto pos_ids_offset = makeOP<v1::Add>({position_ids, pos_offset}, {numpy_broadcast});
        auto pos_ids_i32 = makeOP<v0::Convert>({pos_ids_offset}, {{"destination_type", "i32"}});
        auto pos_embed = makeOP<v8::Gather>({pos_weight, pos_ids_i32, 0}, {{"batch_dims", 0}});

        // token_embed + pos_embed
        auto sum = makeOP<v1::Add>({token_embed, pos_embed}, {numpy_broadcast});

        // LayerNorm: MVN + scale + bias
        auto mvn = makeOP<v6::MVN>({sum, {-1}},
                                   {{"eps", 0.000010}, {"normalize_variance", true}, {"eps_mode", "INSIDE_SQRT"}});
        auto gamma = makeConst(element::f32, {1, 1, 768}, MOCK_VALUE);
        auto scaled = makeOP<v1::Multiply>({mvn, gamma}, {numpy_broadcast});
        auto beta = makeConst(element::f32, {1, 1, 768}, MOCK_VALUE);
        return makeOP<v1::Add>({scaled, beta}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_proj(const std::shared_ptr<Node>& input) {
        auto weight = makeConst(element::f16, {768, 768}, MOCK_VALUE);
        auto weight_f32 = makeOP<v0::Convert>({weight}, {dest_type_f32});
        auto matmul = makeOP<v0::MatMul>({input, weight_f32}, {{"transpose_a", false}, {"transpose_b", true}});
        auto bias = makeConst(element::f16, {768}, MOCK_VALUE);
        auto bias_f32 = makeOP<v0::Convert>({bias}, {dest_type_f32});
        return makeOP<v1::Add>({matmul, bias_f32}, {numpy_broadcast});
    }

    static CacheInfo gen_cache(const std::shared_ptr<Node>& input_ids,
                               const std::shared_ptr<Node>& beam_idx,
                               const std::string& name) {
        return ::gen_cache(input_ids, beam_idx, name, 12, 64);
    }

    static std::shared_ptr<Node> gen_Q(const std::shared_ptr<Node>& q_proj) {
        return ::gen_Q(q_proj, 12, 64, /*has_scale=*/true);
    }

    static KVNodes gen_KV(const CacheInfo& cache, const Output<Node>& proj) {
        return ::gen_KV(cache, proj, 12, 64);
    }

    static std::shared_ptr<Node> gen_past_len(const std::shared_ptr<Node>& k_cache) {
        auto shape_of = makeOP<v3::ShapeOf>({k_cache}, {{"output_type", "i64"}});
        auto idx = makeConst(element::i64, {}, {2});
        auto axis = makeConst(element::i64, {}, {0});
        return makeOP<v8::Gather>({shape_of, idx, axis}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_cur_len(const std::shared_ptr<Node>& input_ids) {
        auto shape_of = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto idx = makeConst(element::i64, {}, {1});
        auto axis = makeConst(element::i64, {}, {0});
        return makeOP<v8::Gather>({shape_of, idx, axis}, {{"batch_dims", 0}});
    }

    static std::shared_ptr<Node> gen_total_len(const std::shared_ptr<Node>& past_len,
                                               const std::shared_ptr<Node>& cur_len) {
        return makeOP<v1::Add>({past_len, cur_len}, {numpy_broadcast});
    }

    static std::shared_ptr<Node> gen_attention_mask(const std::shared_ptr<Node>& attention_mask_in,
                                                    const std::shared_ptr<Node>& past_len,
                                                    const std::shared_ptr<Node>& total_len) {
        // Causal mask: Range(0, total_len) and Range(past_len, total_len)
        auto kv_range = makeOP<v4::Range>({0, total_len, 1}, {{"output_type", "i64"}});
        auto q_range = makeOP<v4::Range>({past_len, total_len, 1}, {{"output_type", "i64"}});

        // kv_idx: [1, 1, 1, total_seq_len]
        auto kv_unsq0 = makeOP<v0::Unsqueeze>({kv_range, 0});
        auto kv_unsq1 = makeOP<v0::Unsqueeze>({kv_unsq0, 1});
        auto kv_idx = makeOP<v0::Unsqueeze>({kv_unsq1, 2});

        // q_idx: [1, 1, cur_seq_len, 1]
        auto q_unsq0 = makeOP<v0::Unsqueeze>({q_range, 0});
        auto q_unsq1 = makeOP<v0::Unsqueeze>({q_unsq0, 1});
        auto q_idx = makeOP<v0::Unsqueeze>({q_unsq1, 3});

        // causal_mask = LessEqual(kv_idx, q_idx) → [1, 1, cur_seq, total_seq]
        auto causal_mask = makeOP<v1::LessEqual>({kv_idx, q_idx}, {numpy_broadcast});
        auto true_const = makeConst(element::boolean, {}, MOCK_VALUE);
        causal_mask = makeOP<v13::BitwiseAnd>({true_const, causal_mask}, {numpy_broadcast});

        // Padding mask: attention_mask → bool → reshape to [batch, 1, 1, total_seq]
        auto attn_mask_bool = makeOP<v0::Convert>({attention_mask_in}, {{"destination_type", "boolean"}});
        auto padding_mask = makeOP<v0::Unsqueeze>({attn_mask_bool, 1});
        padding_mask = makeOP<v0::Unsqueeze>({padding_mask, 1});

        // Combine: causal AND padding → [batch, 1, cur_seq, total_seq]
        auto combined = makeOP<v13::BitwiseAnd>({causal_mask, padding_mask}, {numpy_broadcast});

        // Broadcast to final shape
        auto shape_of_q = makeOP<v3::ShapeOf>({q_range}, {{"output_type", "i64"}});
        auto cur_len = makeOP<v8::Gather>({shape_of_q, {0}, 0}, {{"batch_dims", 0}});
        auto shape_of_am = makeOP<v3::ShapeOf>({attention_mask_in}, {{"output_type", "i64"}});
        auto batch = makeOP<v8::Gather>({shape_of_am, {0}, 0}, {{"batch_dims", 0}});
        auto total_len_1d = makeOP<v0::Unsqueeze>({total_len, 0});
        auto bcast_shape = makeOP<v0::Concat>({batch, {1ll}, cur_len, total_len_1d}, {{"axis", 0}});
        return makeOP<v3::Broadcast>({combined, bcast_shape}, {{"mode", "bidirectional"}});
    }
};

class Opt125mPA {
public:
    static std::shared_ptr<Node> gen_embeddings(const std::shared_ptr<Node>& input_ids_unsqueezed,
                                                const std::shared_ptr<Node>& position_ids_unsqueezed) {
        return Opt125mSDPA::gen_embeddings(input_ids_unsqueezed, position_ids_unsqueezed);
    }

    static std::shared_ptr<Node> gen_proj(const std::shared_ptr<Node>& input) {
        return Opt125mSDPA::gen_proj(input);
    }

    // Q path: scale → Reshape[B,S,H,D] → Transpose[B,H,S,D] → PA-Transpose[B,S,H,D] → Reshape[0,-1]
    static std::shared_ptr<Node> gen_Q(const std::shared_ptr<Node>& q_proj) {
        auto q = Opt125mSDPA::gen_Q(q_proj);
        auto transpose_pa = makeOP<v1::Transpose>({q, {0, 2, 1, 3}});
        return makeOP<v1::Reshape>({transpose_pa, {0, -1}}, {special_zero_true});
    }

    // K path: Reshape → Transpose → PA-Transpose → Reshape[0,-1]
    static std::shared_ptr<Node> gen_K(const std::shared_ptr<Node>& k_proj) {
        auto reshape = makeOP<v1::Reshape>({k_proj, {0, 0, 12, 64}}, {special_zero_true});
        auto transpose_orig = makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
        auto transpose_pa = makeOP<v1::Transpose>({transpose_orig, {0, 2, 1, 3}});
        return makeOP<v1::Reshape>({transpose_pa, {0, -1}}, {special_zero_true});
    }

    // V path: same as K but also extracts head_size for align_pa_layout
    static std::shared_ptr<Node> gen_V(const std::shared_ptr<Node>& v_proj, std::shared_ptr<Node>& head_size) {
        auto reshape = makeOP<v1::Reshape>({v_proj, {0, 0, 12, 64}}, {special_zero_true});
        auto transpose_orig = makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
        auto transpose_pa = makeOP<v1::Transpose>({transpose_orig, {0, 2, 1, 3}});
        // head_size = ShapeOf(v_target_layout)[-1] → Unsqueeze(0)
        auto shape_of = makeOP<v3::ShapeOf>({transpose_pa}, {{"output_type", "i64"}});
        auto gather_dim = makeOP<v8::Gather>({shape_of, -1ll, 0ll}, {{"batch_dims", 0}});
        head_size = makeOP<v0::Unsqueeze>({gather_dim, 0});
        return makeOP<v1::Reshape>({transpose_pa, {0, -1}}, {special_zero_true});
    }

    // PA output → Reshape[0, 1, -1, head_size] → Transpose[0, 2, 1, 3]
    static std::shared_ptr<Node> align_pa_layout(const std::shared_ptr<Node>& pa,
                                                 const std::shared_ptr<Node>& head_size) {
        auto shape = makeOP<v0::Concat>({{0ll}, {1ll}, {-1ll}, head_size}, {{"axis", 0}});
        auto reshaped = makeOP<v1::Reshape>({pa->output(0), shape}, {special_zero_true});
        return makeOP<v1::Transpose>({reshaped, {0, 2, 1, 3}});
    }
};

static std::shared_ptr<Node> wrap_fake_convert(const std::shared_ptr<Node>& input) {
    auto scale = makeConst(element::f32, {}, {1.0f});
    auto shift = makeConst(element::f32, {}, {0.0f});
    return makeOP<v13::FakeConvert>({input, scale, shift}, {{"destination_type", "f8e4m3"}});
}

// An i8 KV cache built the same way as the f32 one above, so the i8 layer matches the
// StateManagementPattern like the f32 one.
static CacheInfo gen_i8_cache(const std::shared_ptr<Node>& input_ids,
                              const std::shared_ptr<Node>& beam_idx,
                              const std::string& name,
                              int num_heads,
                              int head_size) {
    auto shape_of = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
    auto gather = makeOP<v8::Gather>({shape_of, {0}, 0}, {{"batch_dims", 0}});
    auto concat =
        makeOP<v0::Concat>({gather, {static_cast<long long>(num_heads)}, {0ll}, {static_cast<long long>(head_size)}},
                           {{"axis", 0}});
    auto init_f32 = makeOP<v1::Broadcast>({0.000000f, concat}, {{"mode", "numpy"}});
    auto init_i8 = makeOP<v0::Convert>({init_f32}, {{"destination_type", "i8"}});
    auto var = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{PartialShape{DYN, num_heads, DYN, head_size}, element::i8, name});
    std::shared_ptr<Node> cache = std::make_shared<v6::ReadValue>(init_i8, var);
    auto past = makeOP<v8::Gather>({cache, beam_idx, 0}, {{"batch_dims", 0}});
    return CacheInfo{past, var};
}

static KVNodes gen_i8_KV(const CacheInfo& cache, const Output<Node>& proj, int num_heads, int head_size) {
    auto reshape = makeOP<v1::Reshape>({proj, {0, 0, num_heads, head_size}}, {special_zero_true});
    auto transpose = makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    auto to_i8 = makeOP<v0::Convert>({transpose}, {{"destination_type", "i8"}});
    std::shared_ptr<Node> concat = makeOP<v0::Concat>({cache.past_gathered, to_i8}, {{"axis", -2}});
    auto assign = std::make_shared<v6::Assign>(concat, cache.variable);
    return KVNodes{concat, assign};
}

// Two attention layers, the second with an i8 K/V cache, and the K and V projections of that second layer.
struct I8KVTwoLayerModel {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<Node> k_proj1;
    std::shared_ptr<Node> v_proj1;
};

static I8KVTwoLayerModel gen_i8_kv_two_layer_model() {
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
    auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
    ParameterVector params{position_ids, input_ids, attention_mask, beam_idx};

    auto embeddings = Opt125mSDPA::gen_embeddings(input_ids, position_ids);
    auto cur_len = Opt125mSDPA::gen_cur_len(input_ids);
    auto scale = makeConst(element::f32, {}, {1.0f});

    auto k_cache0 = Opt125mSDPA::gen_cache(input_ids, beam_idx, "K_cache.0");
    auto v_cache0 = Opt125mSDPA::gen_cache(input_ids, beam_idx, "V_cache.0");
    auto past_len0 = Opt125mSDPA::gen_past_len(k_cache0.past_gathered);
    auto total_len0 = Opt125mSDPA::gen_total_len(past_len0, cur_len);
    auto Q0 = Opt125mSDPA::gen_Q(Opt125mSDPA::gen_proj(embeddings));
    auto [k_concat0, k_assign0] = Opt125mSDPA::gen_KV(k_cache0, Opt125mSDPA::gen_proj(embeddings));
    auto [v_concat0, v_assign0] = Opt125mSDPA::gen_KV(v_cache0, Opt125mSDPA::gen_proj(embeddings));
    auto mask0 = Opt125mSDPA::gen_attention_mask(attention_mask, past_len0, total_len0);
    auto sdpa0 = makeOP<v13::ScaledDotProductAttention>({Q0, k_concat0, v_concat0, mask0, scale}, {{"causal", false}});

    auto k_cache1 = gen_i8_cache(input_ids, beam_idx, "K_cache.1", 12, 64);
    auto v_cache1 = gen_i8_cache(input_ids, beam_idx, "V_cache.1", 12, 64);
    auto past_len1 = Opt125mSDPA::gen_past_len(k_cache1.past_gathered);
    auto total_len1 = Opt125mSDPA::gen_total_len(past_len1, cur_len);
    auto layer1_in = makeOP<v1::Transpose>({sdpa0, {0, 2, 1, 3}});
    layer1_in = makeOP<v1::Reshape>({layer1_in, {0, 0, 768}}, {special_zero_true});
    auto Q1 = Opt125mSDPA::gen_Q(Opt125mSDPA::gen_proj(layer1_in));
    auto k_proj1 = Opt125mSDPA::gen_proj(layer1_in);
    auto v_proj1 = Opt125mSDPA::gen_proj(layer1_in);
    auto [k_concat1, k_assign1] = gen_i8_KV(k_cache1, k_proj1, 12, 64);
    auto [v_concat1, v_assign1] = gen_i8_KV(v_cache1, v_proj1, 12, 64);
    auto mask1 = Opt125mSDPA::gen_attention_mask(attention_mask, past_len1, total_len1);
    auto sdpa1 = makeOP<v13::ScaledDotProductAttention>({Q1, k_concat1, v_concat1, mask1, scale}, {{"causal", false}});

    auto model = std::make_shared<ov::Model>(OutputVector{makeOP<v0::Result>({sdpa1})},
                                             SinkVector{k_assign0, v_assign0, k_assign1, v_assign1},
                                             params);
    return I8KVTwoLayerModel{model, k_proj1, v_proj1};
}

// Whether `target` is reached from `output` by following first inputs.
static bool comes_from(Output<Node> output, const std::shared_ptr<Node>& target) {
    while (output.get_node_shared_ptr() != target) {
        if (output.get_node()->get_input_size() == 0)
            return false;
        output = output.get_node()->input_value(0);
    }
    return true;
}

// K or V path of the i8 layer after the conversion: Opt125mPA's path with gen_i8_KV's Convert to i8, then a
// ConvertLike to the PagedAttentionExtension's query.
static std::shared_ptr<Node> gen_i8_pa_KV(const std::shared_ptr<Node>& proj,
                                          const std::shared_ptr<Node>& pa_query,
                                          std::shared_ptr<Node>* head_size = nullptr) {
    auto reshape = makeOP<v1::Reshape>({proj, {0, 0, 12, 64}}, {special_zero_true});
    auto transpose_orig = makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    auto to_i8 = makeOP<v0::Convert>({transpose_orig}, {{"destination_type", "i8"}});
    auto transpose_pa = makeOP<v1::Transpose>({to_i8, {0, 2, 1, 3}});
    if (head_size) {
        auto shape_of = makeOP<v3::ShapeOf>({transpose_pa}, {{"output_type", "i64"}});
        auto gather_dim = makeOP<v8::Gather>({shape_of, -1ll, 0ll}, {{"batch_dims", 0}});
        *head_size = makeOP<v0::Unsqueeze>({gather_dim, 0});
    }
    auto flat = makeOP<v1::Reshape>({transpose_pa, {0, -1}}, {special_zero_true});
    return makeOP<v1::ConvertLike>({flat, pa_query});
}

// SDPA defines an integer key or value as converted to the query's type, so the second
// PagedAttentionExtension takes its key and value through a ConvertLike from i8 to its own query.
// The graph comparison of SDPAToPA_Opt125m_IntegerKeyValue sees neither which node is the ConvertLike's
// second input nor a swap of the key and value, whose paths have the same structure.
TEST(SDPAToPAQuantizedKVTest, IntegerKeyValueConvertedLikeQuery) {
    const auto built = gen_i8_kv_two_layer_model();
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::SDPAToPagedAttention>();
    manager.run_passes(built.model);

    std::vector<std::string> kv_feeds;
    for (const auto& op : built.model->get_ordered_ops()) {
        if (!ov::as_type_ptr<ov::op::PagedAttentionExtension>(op))
            continue;
        for (size_t i : {1, 2}) {
            const auto producer = op->get_input_node_shared_ptr(i);
            std::string feed =
                ov::as_type_ptr<v1::ConvertLike>(producer) && producer->input_value(1) == op->input_value(0)
                    ? "ConvertLike like query"
                    : producer->get_type_name();
            feed += comes_from(op->input_value(i), built.k_proj1) ? " from K projection" : "";
            feed += comes_from(op->input_value(i), built.v_proj1) ? " from V projection" : "";
            kv_feeds.push_back(feed);
        }
    }
    const std::vector<std::string> expected{"Reshape",
                                            "Reshape",
                                            "ConvertLike like query from K projection",
                                            "ConvertLike like query from V projection"};
    EXPECT_EQ(kv_feeds, expected);
}

TEST_F(TransformationTestsF, SDPAToPA_Opt125m_IntegerKeyValue) {
    model = gen_i8_kv_two_layer_model().model;
    manager.register_pass<ov::pass::SDPAToPagedAttention>();
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{});
        auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN});
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN});
        auto score_aggregation_window = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        ParameterVector caches;

        auto layer = [&](const std::shared_ptr<Node>& input, bool i8_kv) -> std::shared_ptr<Node> {
            auto value_cache = ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN});
            auto key_cache = ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN});
            caches.insert(caches.end(), {value_cache, key_cache});
            auto Q = Opt125mPA::gen_Q(Opt125mPA::gen_proj(input));
            std::shared_ptr<Node> head_size;
            auto K = i8_kv ? gen_i8_pa_KV(Opt125mPA::gen_proj(input), Q) : Opt125mPA::gen_K(Opt125mPA::gen_proj(input));
            auto V = i8_kv ? gen_i8_pa_KV(Opt125mPA::gen_proj(input), Q, &head_size)
                           : Opt125mPA::gen_V(Opt125mPA::gen_proj(input), head_size);
            auto pa = std::make_shared<op::PagedAttentionExtension>(
                OutputVector{Q,
                             K,
                             V,
                             key_cache,
                             value_cache,
                             past_lens,
                             subsequence_begins,
                             block_indices,
                             block_indices_begins,
                             makeConst(element::f32, {}, {1.0f}),
                             makeConst(element::i32, Shape{}, {0}),
                             makeConst(element::f32, Shape{0}, std::vector<float>{}),
                             max_context_len,
                             makeConst(element::i32, Shape{0}, {0}),
                             makeConst(element::i32, Shape{0}, {0}),
                             makeConst(element::i32, Shape{0}, {0}),
                             makeConst(element::f32, Shape{0}, {0}),
                             makeConst(element::f32, Shape{0}, {0}),
                             makeConst(element::i32, Shape{}, MOCK_VALUE),
                             makeConst(element::i32, Shape{}, MOCK_VALUE),
                             v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {}),
                             makeConst(element::i32, Shape{}, MOCK_VALUE),
                             makeConst(element::i32, Shape{0}, {0}),
                             makeConst(element::i32, Shape{0}, {0}),
                             makeConst(element::i32, Shape{0}, {0}),
                             v0::Constant::create(element::i32, Shape{0}, {}),
                             v0::Constant::create(element::u8, Shape{0}, {}),
                             v0::Constant::create(element::i32, Shape{0}, {})});
            return Opt125mPA::align_pa_layout(pa, head_size);
        };

        auto input_ids_unsqueezed = makeOP<v0::Unsqueeze>({input_ids, 1});
        auto position_ids_unsqueezed = makeOP<v0::Unsqueeze>({position_ids, -1});
        auto layer0 = layer(Opt125mPA::gen_embeddings(input_ids_unsqueezed, position_ids_unsqueezed), false);
        auto layer1_in = makeOP<v1::Transpose>({layer0, {0, 2, 1, 3}});
        layer1_in = makeOP<v1::Reshape>({layer1_in, {0, 0, 768}}, {special_zero_true});
        auto layer1 = layer(layer1_in, true);

        ParameterVector params{score_aggregation_window,
                               max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens};
        params.insert(params.end(), caches.begin(), caches.end());
        params.insert(params.end(), {input_ids, position_ids});
        model_ref = std::make_shared<ov::Model>(OutputVector{makeOP<v0::Result>({layer1})}, params);
    }
    // The reference builds its shape and order constants as i32 where the pass makes i64.
    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

TEST_F(TransformationTestsF, SDPAToPA_Opt125m_General) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{position_ids, input_ids, attention_mask, beam_idx};

        // Embeddings + LayerNorm:
        auto embeddings = Opt125mSDPA::gen_embeddings(input_ids, position_ids);

        auto q_proj = Opt125mSDPA::gen_proj(embeddings);
        auto k_proj = Opt125mSDPA::gen_proj(embeddings);
        auto v_proj = Opt125mSDPA::gen_proj(embeddings);

        auto k_cache = Opt125mSDPA::gen_cache(input_ids, beam_idx, "K_cache");
        auto v_cache = Opt125mSDPA::gen_cache(input_ids, beam_idx, "V_cache");

        auto past_len = Opt125mSDPA::gen_past_len(k_cache.past_gathered);
        auto cur_len = Opt125mSDPA::gen_cur_len(input_ids);
        auto total_len = Opt125mSDPA::gen_total_len(past_len, cur_len);

        auto Q = Opt125mSDPA::gen_Q(q_proj);
        auto [k_concat, k_assign] = Opt125mSDPA::gen_KV(k_cache, k_proj);
        auto [v_concat, v_assign] = Opt125mSDPA::gen_KV(v_cache, v_proj);

        // Wrap Q, K, V with FakeConvert to test optional_quantization pattern matching
        auto Q_fc = wrap_fake_convert(Q);
        auto K_fc = wrap_fake_convert(k_concat);
        auto V_fc = wrap_fake_convert(v_concat);

        auto mask = Opt125mSDPA::gen_attention_mask(attention_mask, past_len, total_len);

        auto scale = makeConst(element::f32, {}, {1.0f});
        auto sdpa = makeOP<v13::ScaledDotProductAttention>({Q_fc, K_fc, V_fc, mask, scale}, {{"causal", false}});
        auto res = makeOP<v0::Result>({sdpa});

        model = std::make_shared<ov::Model>(OutputVector{res}, SinkVector{k_assign, v_assign}, params);
        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{});
        auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN});
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN});
        auto score_aggregation_window = ov::test::utils::make_param(element::i32, PartialShape{DYN});

        auto rotated_block_indices = makeConst(element::i32, Shape{0}, {0});
        auto rotation_deltas = makeConst(element::i32, Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, Shape{0}, {0});
        auto xattention_threshold = makeConst(element::f32, Shape{0}, {0});
        auto xattention_block_size = makeConst(element::i32, Shape{}, MOCK_VALUE);
        auto xattention_stride = makeConst(element::i32, Shape{}, MOCK_VALUE);
        auto adaptive_rkv_start_size = makeConst(element::i32, Shape{}, MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, Shape{0}, {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, Shape{0}, {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, Shape{0}, {0});

        ParameterVector params{score_aggregation_window,
                               max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids,
                               position_ids};

        auto input_ids_unsqueezed = makeOP<v0::Unsqueeze>({input_ids, 1});
        auto position_ids_unsqueezed = makeOP<v0::Unsqueeze>({position_ids, -1});

        // Embeddings + LayerNorm
        auto embeddings = Opt125mPA::gen_embeddings(input_ids_unsqueezed, position_ids_unsqueezed);

        auto q_proj = Opt125mPA::gen_proj(embeddings);
        auto k_proj = Opt125mPA::gen_proj(embeddings);
        auto v_proj = Opt125mPA::gen_proj(embeddings);

        auto Q = Opt125mPA::gen_Q(q_proj);
        auto K = Opt125mPA::gen_K(k_proj);
        std::shared_ptr<Node> head_size;
        auto V = Opt125mPA::gen_V(v_proj, head_size);

        Q = wrap_fake_convert(Q);
        K = wrap_fake_convert(K);
        V = wrap_fake_convert(V);

        auto scale = makeConst(element::f32, {}, {1.0f});
        auto sliding_window = makeConst(element::i32, Shape{}, {0});
        auto alibi_slopes = makeConst(element::f32, Shape{0}, std::vector<float>{});
        auto score_agg_const = makeConst(element::i32, Shape{0}, {0});
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});

        auto pa = std::make_shared<op::PagedAttentionExtension>(
            OutputVector{Q,
                         K,
                         V,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes,
                         max_context_len,
                         score_agg_const,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         sinks,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});

        auto pa_aligned = Opt125mPA::align_pa_layout(pa, head_size);
        auto result = makeOP<v0::Result>({pa_aligned});

        model_ref = std::make_shared<ov::Model>(OutputVector{result}, params);
    }
    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

}  // namespace

class SDPAToPATest : public TransformationTestsF, public ::testing::WithParamInterface<element::Type> {};

TEST_P(SDPAToPATest, SDPAToPA_Qwen7bChat_General) {
    const auto model_precision = GetParam();
    {
        auto beam_idx = ov::test::utils::make_param(element::i64, ov::PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, ov::PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, ov::PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, ov::PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{position_ids, input_ids, attention_mask, beam_idx};

        // Embeddings processing:
        auto embeddings = Qwen7bChatSDPA::gen_embeddings(input_ids);
        auto qkv_proj = Qwen7bChatSDPA::gen_qkv_proj(embeddings);

        // KV cache:
        auto k_cache = Qwen7bChatSDPA::gen_cache(input_ids, beam_idx, "K_cache");
        auto v_cache = Qwen7bChatSDPA::gen_cache(input_ids, beam_idx, "V_cache");

        // Current/past/total Seq lengths calculation:
        auto current_seq_len = Qwen7bChatSDPA::gen_current_len(input_ids);
        auto past_seq_len = Qwen7bChatSDPA::gen_past_len(k_cache);
        auto total_seq_len = Qwen7bChatSDPA::gen_total_len(current_seq_len, past_seq_len);

        // RoPE emb sin/cos init:
        auto neg_cur_seq_len = Qwen7bChatSDPA::neg_mul(current_seq_len);
        auto head_size = shared_ptr<Node>();
        auto rope_emb_sin =
            Qwen7bChatSDPA::gen_rope_emb_sin(total_seq_len, neg_cur_seq_len, head_size, model_precision);
        auto rope_emb_cos = Qwen7bChatSDPA::gen_rope_emb_cos(total_seq_len, neg_cur_seq_len, model_precision);

        // RoPE for Q,K inputs:
        auto rope_q = Qwen7bChatSDPA::gen_rope(QKV::Q, qkv_proj, head_size, rope_emb_sin, rope_emb_cos);
        auto rope_k = Qwen7bChatSDPA::gen_rope(QKV::K, qkv_proj, head_size, rope_emb_sin, rope_emb_cos);

        // Lengths:
        auto total_seq_len_2 = Qwen7bChatSDPA::gen_total_seq_len_2(past_seq_len, rope_k);
        auto past_seq_len_2 = Qwen7bChatSDPA::gen_past_seq_len_2(total_seq_len_2, rope_q);

        // Q, K, V:
        auto Q = Qwen7bChatSDPA::gen_Q(past_seq_len_2, total_seq_len_2, rope_q);
        auto K = Qwen7bChatSDPA::gen_K(k_cache, rope_k);
        auto V = Qwen7bChatSDPA::gen_V(v_cache, qkv_proj);

        // Attention mask:
        auto attention_mask_to_sdpa = Qwen7bChatSDPA::gen_attention_mask(Q, attention_mask, total_seq_len_2);

        // SDPA:
        auto sdpa = makeOP<v13::ScaledDotProductAttention>({Q, K, V, attention_mask_to_sdpa}, {{"causal", false}});
        auto res = makeOP<v0::Result>({sdpa});

        model = std::make_shared<ov::Model>(OutputVector{res}, params);
        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }

    {
        // Inputs to PA transformer:
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{});
        auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN});
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, ov::PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, ov::PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN});
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN});
        auto score_aggregation_window = ov::test::utils::make_param(element::i32, PartialShape{DYN});

        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});

        ParameterVector params{score_aggregation_window,
                               max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids,
                               position_ids};

        // Inputs pre-processing:
        auto max_context_len_i64 = makeOP<v0::Convert>({max_context_len}, {dest_type_i64});
        auto max_context_len_aligned = makeOP<v1::Reshape>({max_context_len_i64, {1}}, {special_zero_true});
        auto input_ids_aligned = makeOP<v0::Unsqueeze>({input_ids, 1});
        auto position_ids_aligned = makeOP<v0::Unsqueeze>({position_ids, 1});

        // Embeddings processing:
        auto embeddings = Qwen7bChatPA::gen_embeddings(input_ids_aligned);
        auto qkv_proj = Qwen7bChatPA::gen_qkv_proj(embeddings);

        // RoPE emb sin/cos init:
        auto head_size = shared_ptr<Node>();
        auto rope_emb_sin =
            Qwen7bChatPA::gen_rope_emb_sin(max_context_len_aligned, position_ids_aligned, head_size, model_precision);
        auto rope_emb_cos =
            Qwen7bChatPA::gen_rope_emb_cos(max_context_len_aligned, position_ids_aligned, model_precision);

        // rope Q, K:
        auto rope_Q = Qwen7bChatPA::gen_rope(QKV::Q, qkv_proj, head_size, rope_emb_sin, rope_emb_cos);
        auto rope_K = Qwen7bChatPA::gen_rope(QKV::K, qkv_proj, head_size, rope_emb_sin, rope_emb_cos);

        // Current/past/total Seq lengths calculation:
        auto current_seq_len = Qwen7bChatPA::gen_current_len(rope_K);
        auto past_seq_len = Qwen7bChatPA::gen_past_len(input_ids_aligned, max_context_len);
        auto total_seq_len = Qwen7bChatPA::gen_total_len(current_seq_len, past_seq_len);

        // Q, K, V:
        shared_ptr<Node> head_size_2;
        auto Q = Qwen7bChatPA::gen_Q(total_seq_len, rope_Q);
        auto K = Qwen7bChatPA::gen_K(rope_K);
        auto V = Qwen7bChatPA::gen_V(qkv_proj, head_size_2);

        // Additional PA arguments:
        auto sliding_window = std::make_shared<v0::Constant>(element::i32, Shape{}, 0);
        auto alibi_slopes = std::make_shared<v0::Constant>(element::f32, Shape{0});
        auto scale = std::make_shared<v0::Constant>(element::f32, Shape{}, MOCK_VALUE);
        auto score_aggregation_window_const = std::make_shared<v0::Constant>(element::i32, Shape{0}, 0);
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});

        // PagedAttention:
        auto pa = std::make_shared<op::PagedAttentionExtension>(
            OutputVector{Q,
                         K,
                         V,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes,
                         max_context_len,
                         score_aggregation_window_const,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         sinks,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});
        pa->set_out_type(0, element::i64);
        auto pa_aligned = Qwen7bChatPA::align_pa_layout(pa, head_size_2);
        auto res = makeOP<v0::Result>({pa_aligned});

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, params);
    }
    // TODO: align precisions, check the copying of "fuse_names" attr in SDPAToPagedAttention
    // checking the graph structure and names, other checks are temporarily disabled:
    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

TEST(SDPAToPAKeepConstPrecisionTest, Qwen7bChat_KVCacheParamsMarkedKeepConstPrecision) {
    for (const auto& model_precision : std::vector<element::Type>{element::f16, element::f32}) {
        auto beam_idx = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{input_ids, attention_mask, position_ids, beam_idx};

        auto embeddings = Qwen7bChatSDPA::gen_embeddings(input_ids);
        auto qkv_proj = Qwen7bChatSDPA::gen_qkv_proj(embeddings);

        auto k_cache = Qwen7bChatSDPA::gen_cache(input_ids, beam_idx, "K_cache");
        auto v_cache = Qwen7bChatSDPA::gen_cache(input_ids, beam_idx, "V_cache");

        auto current_seq_len = Qwen7bChatSDPA::gen_current_len(input_ids);
        auto past_seq_len = Qwen7bChatSDPA::gen_past_len(k_cache);
        auto total_seq_len = Qwen7bChatSDPA::gen_total_len(current_seq_len, past_seq_len);

        auto neg_cur_seq_len = Qwen7bChatSDPA::neg_mul(current_seq_len);
        auto head_size = shared_ptr<Node>();
        auto rope_emb_sin =
            Qwen7bChatSDPA::gen_rope_emb_sin(total_seq_len, neg_cur_seq_len, head_size, model_precision);
        auto rope_emb_cos = Qwen7bChatSDPA::gen_rope_emb_cos(total_seq_len, neg_cur_seq_len, model_precision);

        auto rope_q = Qwen7bChatSDPA::gen_rope(QKV::Q, qkv_proj, head_size, rope_emb_sin, rope_emb_cos);
        auto rope_k = Qwen7bChatSDPA::gen_rope(QKV::K, qkv_proj, head_size, rope_emb_sin, rope_emb_cos);

        auto total_seq_len_2 = Qwen7bChatSDPA::gen_total_seq_len_2(past_seq_len, rope_k);
        auto past_seq_len_2 = Qwen7bChatSDPA::gen_past_seq_len_2(total_seq_len_2, rope_q);

        auto Q = Qwen7bChatSDPA::gen_Q(past_seq_len_2, total_seq_len_2, rope_q);
        auto K = Qwen7bChatSDPA::gen_K(k_cache, rope_k);
        auto V = Qwen7bChatSDPA::gen_V(v_cache, qkv_proj);

        auto attention_mask_to_sdpa = Qwen7bChatSDPA::gen_attention_mask(Q, attention_mask, total_seq_len_2);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(Q, K, V, attention_mask_to_sdpa, false);
        auto res = std::make_shared<v0::Result>(sdpa);

        auto transformed_model = std::make_shared<ov::Model>(ResultVector{res}, params);
        ov::pass::Manager local_manager;
        local_manager.register_pass<ov::pass::SDPAToPagedAttention>();
        local_manager.run_passes(transformed_model);

        size_t kv_cache_params_count = 0;
        for (const auto& parameter : transformed_model->get_parameters()) {
            const std::string& parameter_name = parameter->get_friendly_name();
            if (parameter_name.rfind("key_cache.", 0) == 0 || parameter_name.rfind("value_cache.", 0) == 0) {
                kv_cache_params_count += 1;
                EXPECT_TRUE(is_keep_const_precision(parameter)) << "Parameter is not marked: " << parameter_name;
            }
        }
        EXPECT_GT(kv_cache_params_count, 0);
    }
}

TEST_F(SDPAToPATest, SDPAToPA_Qwen7bChat_TotalSequenceLengthPattern) {
    {
        // Inputs to SDPA transformer:
        auto beam_idx = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "beam_idx");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{input_ids, beam_idx};

        // K cache
        auto k_cache = Qwen7bChatSDPA::gen_cache(input_ids, beam_idx, "K_cache");

        // Current/past/total Seq lengths calculation:
        auto current_len = Qwen7bChatSDPA::gen_current_len(input_ids);
        auto past_len = Qwen7bChatSDPA::gen_past_len(k_cache);
        auto total_len = Qwen7bChatSDPA::gen_total_len(current_len, past_len);
        auto result = std::make_shared<v0::Result>(total_len);

        // Expected that these Nodes to be created inside SDPAToPagedAttention
        auto new_input_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});
        auto axis = v0::Constant::create(element::i32, Shape{}, {1});
        auto aligned_input_ids = std::make_shared<v0::Unsqueeze>(new_input_ids, axis);

        input_ids->output(0).replace(aligned_input_ids);
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");

        params.push_back(max_context_len);
        params.push_back(new_input_ids);

        // Model and Transformations:
        model = std::make_shared<ov::Model>(ResultVector{result}, params);
        manager.register_pass<pass::PrevSequenceLengthPattern>(aligned_input_ids, max_context_len, position_ids);
        manager.register_pass<pass::TotalSequenceLengthPatternQwen>(max_context_len);
    }

    {
        // Inputs to PA transformer:
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{});
        ParameterVector params{max_context_len};

        // Inputs pre-processing:
        auto max_context_len_i64 = makeOP<v0::Convert>({max_context_len}, {dest_type_i64});
        auto max_context_len_aligned = makeOP<v1::Reshape>({max_context_len_i64, {1}}, {special_zero_true});

        auto result = std::make_shared<v0::Result>(max_context_len_aligned);
        model_ref = std::make_shared<ov::Model>(ResultVector{result}, params);
    }
    // TODO: align precisions, check the copying of "fuse_names" attr in SDPAToPagedAttention
    // checking the graph structure and names, other checks are temporarily disabled:
    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_result_friendly_names_check();
    disable_rt_info_check();
}

TEST_F(SDPAToPATest, SDPAToPA_Qwen7bChat_PositionIDsReplacerQwenPattern) {
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{});
        auto max_context_len_i64 = std::make_shared<v0::Convert>(max_context_len, element::i64);
        auto max_context_len_reshaped =
            std::make_shared<v1::Reshape>(max_context_len_i64, v0::Constant::create(element::i64, Shape{1}, {1}), true);
        max_context_len->set_friendly_name("max_context_len");

        auto rotary_emb_sincos = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, DYN, 1, 128});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto fake_input = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN, DYN});
        auto shape = std::make_shared<v3::ShapeOf>(fake_input, element::i64);
        auto gather = std::make_shared<v8::Gather>(shape,
                                                   v0::Constant::create(element::i64, Shape{1}, {1}),
                                                   v0::Constant::create(element::i64, Shape{1}, {0}));

        auto minus_one = v0::Constant::create(element::i32, Shape{1}, {-1});
        auto minus_one_converted = std::make_shared<v0::Convert>(minus_one, element::i64);
        auto minus_one_reshaped = std::make_shared<v1::Reshape>(minus_one_converted,
                                                                v0::Constant::create(element::i64, Shape{1}, {-1}),
                                                                true);
        auto past_offset = std::make_shared<v1::Multiply>(gather, minus_one_reshaped);

        auto start_const = v0::Constant::create(element::i64, Shape{1}, {0});
        auto stop_const = v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>().max()});
        auto step_const = v0::Constant::create(element::i64, Shape{1}, {1});
        auto axis_const = v0::Constant::create(element::i64, Shape{1}, {1});

        auto slice_1 = std::make_shared<v8::Slice>(rotary_emb_sincos,
                                                   start_const,
                                                   max_context_len_reshaped,
                                                   step_const,
                                                   axis_const);
        auto slice_2 = std::make_shared<v8::Slice>(slice_1, past_offset, stop_const, step_const, axis_const);
        auto result = std::make_shared<v0::Result>(slice_2);

        model = std::make_shared<Model>(ResultVector{result},
                                        ParameterVector{max_context_len, rotary_emb_sincos, fake_input, position_ids});
        manager.register_pass<pass::PositionIDsReplacerQwen>(position_ids);
    }

    {
        auto rotary_emb_sincos = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, DYN, 1, 128});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto gather_new = std::make_shared<v8::Gather>(rotary_emb_sincos,
                                                       position_ids,
                                                       v0::Constant::create(element::i64, Shape{}, {1}));
        auto new_shape = v0::Constant::create(element::i64, Shape{4}, {-1, 1, 1, 128});
        auto reshaped = std::make_shared<v1::Reshape>(gather_new, new_shape, true);

        model_ref = std::make_shared<Model>(OutputVector{reshaped}, ParameterVector{rotary_emb_sincos, position_ids});
    }

    // TODO: align precisions, check the copying of "fuse_names" attr in SDPAToPagedAttention
    // checking the graph structure and names, other checks are temporarily disabled:
    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_result_friendly_names_check();
    disable_rt_info_check();
}

namespace {
OutputVector make_granite_rope(const Output<Node>& rotary_positions) {
    auto converted = std::make_shared<v0::Convert>(rotary_positions, element::f32);
    auto inv_freq = v0::Constant::create(element::f32, Shape{1, 2, 1}, {1.f, 0.1f});
    auto matmul = std::make_shared<v0::MatMul>(inv_freq, converted);
    auto transpose = std::make_shared<v1::Transpose>(matmul, v0::Constant::create(element::i64, Shape{3}, {0, 2, 1}));
    auto angles = std::make_shared<v0::Concat>(OutputVector{transpose, transpose}, -1);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    auto one = v0::Constant::create(element::i64, Shape{}, {1});
    auto unsq_cos = std::make_shared<v0::Unsqueeze>(cos, one);
    auto unsq_sin = std::make_shared<v0::Unsqueeze>(sin, one);
    return {unsq_cos, unsq_sin};
}
}  // namespace

class SDPAToPAGranitePositionIDsTest : public TransformationTestsF,
                                       public ::testing::WithParamInterface<std::tuple<element::Type, bool, bool>> {
public:
    SDPAToPAGranitePositionIDsTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
};

TEST_P(SDPAToPAGranitePositionIDsTest, SDPAToPA_Granite_PositionIDsReplacer_AfterPrevSequenceLength) {
    const auto& [length_type, vector_index, exec_PrevSequenceLengthPattern] = GetParam();
    {
        auto hidden_states = std::make_shared<v0::Parameter>(element::f32, PartialShape{3, 1, 4});
        auto processed_input_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{3, 1});
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto unsqueezed_position_ids =
            std::make_shared<v0::Unsqueeze>(position_ids, v0::Constant::create(element::i64, Shape{}, {-1}));

        // The cache-length Gather's type and rank determine which wrappers the earlier pass inserts.
        auto init = v0::Constant::create(element::f32, Shape{1, 2, 0, 4}, {0.f});
        auto variable = std::make_shared<op::util::Variable>(
            op::util::VariableInfo{PartialShape{1, 2, DYN, 4}, element::f32, "cache"});
        auto cache = std::make_shared<v6::ReadValue>(init, variable);
        auto zero = v0::Constant::create(element::i64, Shape{}, {0});
        auto one = v0::Constant::create(element::i64, Shape{}, {1});
        auto cache_gather =
            std::make_shared<v8::Gather>(cache, v0::Constant::create(element::i32, Shape{1}, {0}), zero);
        // length_type selects i32 or i64 for the cache length and current-token offsets.
        auto cache_shape = std::make_shared<v3::ShapeOf>(cache_gather, length_type);
        auto cache_length_index = v0::Constant::create(element::i64, vector_index ? Shape{1} : Shape{}, {2});
        auto cache_length = std::make_shared<v8::Gather>(cache_shape, cache_length_index, zero);

        auto current_shape = std::make_shared<v3::ShapeOf>(hidden_states, length_type);
        auto current_length = std::make_shared<v8::Gather>(current_shape, one, zero);
        auto range_start = v0::Constant::create(length_type, Shape{}, {0});
        auto range_step = v0::Constant::create(length_type, Shape{}, {1});
        auto range = std::make_shared<v4::Range>(range_start, current_length, range_step, length_type);
        auto positions = std::make_shared<v1::Add>(range, cache_length);
        auto batch_positions = std::make_shared<v0::Unsqueeze>(positions, zero);
        auto rotary_positions = std::make_shared<v0::Unsqueeze>(batch_positions, one);
        model =
            std::make_shared<Model>(make_granite_rope(rotary_positions),
                                    ParameterVector{hidden_states, processed_input_ids, position_ids, max_context_len});

        if (exec_PrevSequenceLengthPattern) {
            manager.register_pass<pass::PrevSequenceLengthPattern>(processed_input_ids, max_context_len, position_ids);
        }
        manager.register_pass<pass::PositionIDsReplacerGranite>(unsqueezed_position_ids);
    }
    {
        // All four input variants produce the same RoPE graph using the supplied position_ids.
        auto hidden_states = std::make_shared<v0::Parameter>(element::f32, PartialShape{3, 1, 4});
        auto processed_input_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{3, 1});
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto one = v0::Constant::create(element::i64, Shape{}, {1});
        auto unsqueezed_position_ids =
            std::make_shared<v0::Unsqueeze>(position_ids, v0::Constant::create(element::i64, Shape{}, {-1}));
        auto rotary_positions = std::make_shared<v0::Unsqueeze>(unsqueezed_position_ids, one);
        model_ref =
            std::make_shared<Model>(make_granite_rope(rotary_positions),
                                    ParameterVector{hidden_states, processed_input_ids, position_ids, max_context_len});
    }
}

INSTANTIATE_TEST_SUITE_P(SDPAToPA,
                         SDPAToPAGranitePositionIDsTest,
                         ::testing::Combine(::testing::Values(element::i32, element::i64),
                                            ::testing::Values(false, true),
                                            ::testing::Values(false, true)),
                         [](const ::testing::TestParamInfo<SDPAToPAGranitePositionIDsTest::ParamType>& info) {
                             const auto& length_type = std::get<0>(info.param);
                             const auto vector_index = std::get<1>(info.param);
                             const auto exec_PrevSequenceLengthPattern = std::get<2>(info.param);
                             return length_type.to_string() + (vector_index ? "_Vector" : "_Scalar") +
                                    (exec_PrevSequenceLengthPattern ? "_PrevSequenceLengthPattern" : "");
                         });

TEST_F(TransformationTestsF, SDPAToPA_Qwen3_5_PositionIDsReplacer) {
    auto make_rope = [](const Output<Node>& positions, const Output<Node>& hidden_states) {
        auto zero = v0::Constant::create(element::i64, Shape{}, {0});
        auto hidden_shape = std::make_shared<v3::ShapeOf>(hidden_states);
        auto batch = std::make_shared<v8::Gather>(hidden_shape, zero, zero);
        auto batch_vector =
            std::make_shared<v1::Reshape>(batch, v0::Constant::create(element::i64, Shape{1}, {1}), false);
        auto target_shape =
            std::make_shared<v0::Concat>(OutputVector{v0::Constant::create(element::i64, Shape{1}, {3}),
                                                      batch_vector,
                                                      v0::Constant::create(element::i64, Shape{1}, {1})},
                                         0);
        auto broadcast = std::make_shared<v3::Broadcast>(positions, target_shape, op::BroadcastType::BIDIRECTIONAL);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(broadcast, v0::Constant::create(element::i64, Shape{}, {2}));
        auto convert = std::make_shared<v0::Convert>(unsqueeze, element::f32);
        auto inv_freq = v0::Constant::create(element::f32, Shape{1, 1, 32, 1}, {1.f});
        auto matmul = std::make_shared<v0::MatMul>(inv_freq, convert);
        auto transpose =
            std::make_shared<v1::Transpose>(matmul, v0::Constant::create(element::i64, Shape{4}, {0, 1, 3, 2}));
        return transpose;
    };

    {
        auto hidden_states = ov::test::utils::make_param(element::f32, PartialShape{DYN, 6144, 1}, "hidden_states");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto unsq_position_ids =
            std::make_shared<v0::Unsqueeze>(position_ids, v0::Constant::create(element::i32, Shape{}, {-1}));
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto init = v0::Constant::create(element::f32, Shape{1, 2, 0, 256}, {0.f});
        auto variable = std::make_shared<op::util::Variable>(
            op::util::VariableInfo{PartialShape{DYN, 2, DYN, 256}, element::f32, "key_cache"});
        auto cache = std::make_shared<v6::ReadValue>(init, variable);
        auto zero = v0::Constant::create(element::i64, Shape{}, {0});
        auto reordered_cache = std::make_shared<v8::Gather>(cache, beam_idx, zero);
        auto cache_shape = std::make_shared<v3::ShapeOf>(reordered_cache);
        auto past_length =
            std::make_shared<v8::Gather>(cache_shape, v0::Constant::create(element::i64, Shape{}, {2}), zero);
        auto hidden_shape = std::make_shared<v3::ShapeOf>(hidden_states);
        auto sequence_length_vector =
            std::make_shared<v8::Gather>(hidden_shape, v0::Constant::create(element::i64, Shape{1}, {2}), zero);
        auto sequence_length = std::make_shared<v0::Squeeze>(sequence_length_vector, zero);
        auto end = std::make_shared<v1::Add>(sequence_length, past_length);
        auto step = v0::Constant::create(element::i64, Shape{}, {1});
        auto range = std::make_shared<v4::Range>(past_length, end, step, element::i64);
        auto reshape =
            std::make_shared<v1::Reshape>(range, v0::Constant::create(element::i64, Shape{3}, {1, 1, -1}), false);
        auto rope = make_rope(reshape, hidden_states);

        model = std::make_shared<Model>(OutputVector{rope}, ParameterVector{hidden_states, position_ids, beam_idx});
        manager.register_pass<pass::PositionIDsReplacerQwen3_5>(unsq_position_ids);
    }
    {
        auto hidden_states = ov::test::utils::make_param(element::f32, PartialShape{DYN, 6144, 1}, "hidden_states");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        // This test runs only the matcher. The full SDPAToPA pipeline removes the unused beam_idx input later.
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto unsq_position_ids =
            std::make_shared<v0::Unsqueeze>(position_ids, v0::Constant::create(element::i32, Shape{}, {-1}));
        auto positions =
            std::make_shared<v0::Unsqueeze>(unsq_position_ids, v0::Constant::create(element::i32, Shape{}, {0}));
        auto rope = make_rope(positions, hidden_states);

        model_ref = std::make_shared<Model>(OutputVector{rope}, ParameterVector{hidden_states, position_ids, beam_idx});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    disable_result_friendly_names_check();
    disable_rt_info_check();
}

TEST_F(SDPAToPATest, SDPAToPA_PositionIDsReplacerLFM2_DequantStartBranch) {
    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto prev_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{1, DYN});

        auto start_subtract = std::make_shared<v1::Subtract>(max_context_len, prev_seq_len);
        auto start = std::make_shared<v0::Convert>(start_subtract, element::i64);
        auto end = std::make_shared<v1::Add>(start, curr_seq_len);
        auto step = v0::Constant::create(element::i64, Shape{}, {1});
        auto range = std::make_shared<v4::Range>(start, end, step, element::i64);
        range->set_friendly_name("lfm2_range");

        auto unsqueeze_axis = v0::Constant::create(element::i64, Shape{1}, {0});
        auto unsqueeze_1 = std::make_shared<v0::Unsqueeze>(range, unsqueeze_axis);
        auto unsqueeze_2 = std::make_shared<v0::Unsqueeze>(unsqueeze_1, unsqueeze_axis);
        auto convert = std::make_shared<v0::Convert>(unsqueeze_2, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto transpose =
            std::make_shared<v1::Transpose>(matmul, v0::Constant::create(element::i64, Shape{3}, {0, 2, 1}));
        auto concat = std::make_shared<v0::Concat>(OutputVector{transpose, transpose}, 2);
        auto cos = std::make_shared<v0::Cos>(concat);
        auto sin = std::make_shared<v0::Sin>(concat);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);
        auto result = std::make_shared<v0::Result>(add);

        model =
            std::make_shared<Model>(ResultVector{result},
                                    ParameterVector{max_context_len, prev_seq_len, curr_seq_len, lhs, position_ids, q});
        manager.register_pass<pass::PositionIDsReplacerLFM2>(position_ids);
    }

    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto prev_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{1, DYN});

        auto pos_ids_shape = v0::Constant::create(element::i64, Shape{1}, {-1});
        auto position_ids_1d = std::make_shared<v1::Reshape>(position_ids, pos_ids_shape, false);
        position_ids_1d->set_friendly_name("lfm2_range_position_ids");

        auto unsqueeze_axis = v0::Constant::create(element::i64, Shape{1}, {0});
        auto unsqueeze_1 = std::make_shared<v0::Unsqueeze>(position_ids_1d, unsqueeze_axis);
        auto unsqueeze_2 = std::make_shared<v0::Unsqueeze>(unsqueeze_1, unsqueeze_axis);
        auto convert = std::make_shared<v0::Convert>(unsqueeze_2, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto transpose =
            std::make_shared<v1::Transpose>(matmul, v0::Constant::create(element::i64, Shape{3}, {0, 2, 1}));
        auto concat = std::make_shared<v0::Concat>(OutputVector{transpose, transpose}, 2);
        auto concat_transpose =
            std::make_shared<v1::Transpose>(concat, v0::Constant::create(element::i64, Shape{3}, {1, 0, 2}));
        auto cos = std::make_shared<v0::Cos>(concat_transpose);
        auto sin = std::make_shared<v0::Sin>(concat_transpose);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);

        model_ref =
            std::make_shared<Model>(OutputVector{add},
                                    ParameterVector{max_context_len, prev_seq_len, curr_seq_len, lhs, position_ids, q});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(SDPAToPATest, SDPAToPA_PositionIDsReplacerLFM2_DirectParameterBranch) {
    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto end = std::make_shared<v1::Add>(max_context_len, curr_seq_len);
        auto step = v0::Constant::create(element::i64, Shape{}, {1});
        auto range = std::make_shared<v4::Range>(max_context_len, end, step, element::i64);
        range->set_friendly_name("lfm2_range");

        auto shape_3d = v0::Constant::create(element::i64, Shape{3}, {1, 1, -1});
        auto reshape = std::make_shared<v1::Reshape>(range, shape_3d, false);
        auto convert = std::make_shared<v0::Convert>(reshape, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto concat = std::make_shared<v0::Concat>(OutputVector{matmul, matmul}, 2);
        auto cos = std::make_shared<v0::Cos>(concat);
        auto sin = std::make_shared<v0::Sin>(concat);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);
        auto result = std::make_shared<v0::Result>(add);

        model = std::make_shared<Model>(ResultVector{result},
                                        ParameterVector{max_context_len, curr_seq_len, lhs, position_ids, q});
        manager.register_pass<pass::PositionIDsReplacerLFM2>(position_ids);
    }

    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto shape_3d = v0::Constant::create(element::i64, Shape{3}, {1, 1, -1});
        auto reshape = std::make_shared<v1::Reshape>(position_ids, shape_3d, false);
        auto convert = std::make_shared<v0::Convert>(reshape, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto concat = std::make_shared<v0::Concat>(OutputVector{matmul, matmul}, 2);
        auto concat_transpose =
            std::make_shared<v1::Transpose>(concat, v0::Constant::create(element::i64, Shape{3}, {1, 0, 2}));
        auto cos = std::make_shared<v0::Cos>(concat_transpose);
        auto sin = std::make_shared<v0::Sin>(concat_transpose);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);

        model_ref = std::make_shared<Model>(OutputVector{add},
                                            ParameterVector{max_context_len, curr_seq_len, lhs, position_ids, q});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(SDPAToPATest, SDPAToPA_PositionIDsReplacerLFM2_DirectParameterBranchRank3ConcatTranspose) {
    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto end = std::make_shared<v1::Add>(max_context_len, curr_seq_len);
        auto step = v0::Constant::create(element::i64, Shape{}, {1});
        auto range = std::make_shared<v4::Range>(max_context_len, end, step, element::i64);
        range->set_friendly_name("lfm2_range");

        auto shape_3d = v0::Constant::create(element::i64, Shape{3}, {1, 1, -1});
        auto reshape = std::make_shared<v1::Reshape>(range, shape_3d, false);
        auto convert = std::make_shared<v0::Convert>(reshape, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto concat = std::make_shared<v0::Concat>(OutputVector{matmul, matmul}, 2);
        auto cos = std::make_shared<v0::Cos>(concat);
        auto sin = std::make_shared<v0::Sin>(concat);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);
        auto result = std::make_shared<v0::Result>(add);

        model = std::make_shared<Model>(ResultVector{result},
                                        ParameterVector{max_context_len, curr_seq_len, lhs, position_ids, q});
        manager.register_pass<pass::PositionIDsReplacerLFM2>(position_ids);
    }

    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto shape_3d = v0::Constant::create(element::i64, Shape{3}, {1, 1, -1});
        auto reshape = std::make_shared<v1::Reshape>(position_ids, shape_3d, false);
        auto convert = std::make_shared<v0::Convert>(reshape, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto concat = std::make_shared<v0::Concat>(OutputVector{matmul, matmul}, 2);
        auto concat_transpose =
            std::make_shared<v1::Transpose>(concat, v0::Constant::create(element::i64, Shape{3}, {1, 0, 2}));
        auto cos = std::make_shared<v0::Cos>(concat_transpose);
        auto sin = std::make_shared<v0::Sin>(concat_transpose);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);

        model_ref = std::make_shared<Model>(OutputVector{add},
                                            ParameterVector{max_context_len, curr_seq_len, lhs, position_ids, q});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(SDPAToPATest, SDPAToPA_PositionIDsReplacerLFM2_DirectParameterBranchRank4ConcatTranspose) {
    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto end = std::make_shared<v1::Add>(max_context_len, curr_seq_len);
        auto step = v0::Constant::create(element::i64, Shape{}, {1});
        auto range = std::make_shared<v4::Range>(max_context_len, end, step, element::i64);
        range->set_friendly_name("lfm2_range");

        auto shape_4d = v0::Constant::create(element::i64, Shape{4}, {1, 1, 1, -1});
        auto reshape = std::make_shared<v1::Reshape>(range, shape_4d, false);
        auto convert = std::make_shared<v0::Convert>(reshape, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto concat = std::make_shared<v0::Concat>(OutputVector{matmul, matmul}, 3);
        auto cos = std::make_shared<v0::Cos>(concat);
        auto sin = std::make_shared<v0::Sin>(concat);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);
        auto result = std::make_shared<v0::Result>(add);

        model = std::make_shared<Model>(ResultVector{result},
                                        ParameterVector{max_context_len, curr_seq_len, lhs, position_ids, q});
        manager.register_pass<pass::PositionIDsReplacerLFM2>(position_ids);
    }

    {
        auto max_context_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto curr_seq_len = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto lhs = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 1, 1, 1});
        auto position_ids = std::make_shared<v0::Parameter>(element::i64, PartialShape{DYN});

        auto shape_4d = v0::Constant::create(element::i64, Shape{4}, {1, 1, 1, -1});
        auto reshape = std::make_shared<v1::Reshape>(position_ids, shape_4d, false);
        auto convert = std::make_shared<v0::Convert>(reshape, element::f32);
        auto matmul = std::make_shared<v0::MatMul>(lhs, convert, false, false);
        auto concat = std::make_shared<v0::Concat>(OutputVector{matmul, matmul}, 3);
        auto concat_transpose =
            std::make_shared<v1::Transpose>(concat, v0::Constant::create(element::i64, Shape{4}, {2, 1, 0, 3}));
        auto cos = std::make_shared<v0::Cos>(concat_transpose);
        auto sin = std::make_shared<v0::Sin>(concat_transpose);
        auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape::dynamic());
        auto mul_l = std::make_shared<v1::Multiply>(cos, q);
        auto mul_r = std::make_shared<v1::Multiply>(sin, q);
        auto add = std::make_shared<v1::Add>(mul_l, mul_r);

        model_ref = std::make_shared<Model>(OutputVector{add},
                                            ParameterVector{max_context_len, curr_seq_len, lhs, position_ids, q});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

namespace {
// Whether the optional Unsqueeze/Convert wrappers sit between position_ids and the batch-drop select Gather.
struct EliminateDropBatchWrappers {
    bool has_unsqueeze;
    bool has_convert;
};

std::string test_name(const EliminateDropBatchWrappers& wrappers) {
    std::string name = "Select";
    name += wrappers.has_unsqueeze ? "_Unsqueeze" : "_NoUnsqueeze";
    name += wrappers.has_convert ? "_Convert" : "_NoConvert";
    return name;
}

std::shared_ptr<Node> wrap_optional(const std::shared_ptr<Node>& data, const EliminateDropBatchWrappers& wrappers) {
    std::shared_ptr<Node> result = data;
    if (wrappers.has_unsqueeze) {
        result = std::make_shared<v0::Unsqueeze>(result, v0::Constant::create(element::i32, Shape{}, {0}));
    }
    if (wrappers.has_convert) {
        result = std::make_shared<v0::Convert>(result, element::f32);
    }
    return result;
}
}  // namespace

class SDPAToPAEliminateDropBatchTest : public TransformationTestsF,
                                       public ::testing::WithParamInterface<EliminateDropBatchWrappers> {};

TEST_P(SDPAToPAEliminateDropBatchTest, SDPAToPA_EliminateDropBatch_CollapsesToReshape) {
    // Parameter(position_ids) -> Unsqueeze(optional) -> Convert(optional) -> Gather(select dim=0, index=0)
    // collapses to Parameter(position_ids) -> Unsqueeze(optional) -> Convert(optional) -> Reshape([-1]),
    // regardless of which of the optional wrapper nodes are present.
    const auto wrappers = GetParam();
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto data = wrap_optional(position_ids, wrappers);
        auto select = std::make_shared<v8::Gather>(data,
                                                   v0::Constant::create(element::i64, Shape{}, {0}),
                                                   v0::Constant::create(element::i64, Shape{}, {0}));
        model =
            std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(select)}, ParameterVector{position_ids});
        manager.register_pass<pass::EliminateDropBatch>();
    }
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto data = wrap_optional(position_ids, wrappers);
        auto reshape = std::make_shared<v1::Reshape>(data, v0::Constant::create(element::i64, Shape{1}, {-1}), false);
        model_ref =
            std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(reshape)}, ParameterVector{position_ids});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAToPA,
                         SDPAToPAEliminateDropBatchTest,
                         ::testing::Values(EliminateDropBatchWrappers{false, false},
                                           EliminateDropBatchWrappers{false, true},
                                           EliminateDropBatchWrappers{true, false},
                                           EliminateDropBatchWrappers{true, true}),
                         [](const ::testing::TestParamInfo<EliminateDropBatchWrappers>& info) {
                             return test_name(info.param);
                         });

TEST_F(SDPAToPATest, SDPAToPA_EliminateDropBatch_ReconnectsDownstreamConsumer) {
    // The replaced Gather's consumers must be reconnected to the new Reshape node.
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto select = std::make_shared<v8::Gather>(position_ids,
                                                   v0::Constant::create(element::i64, Shape{}, {0}),
                                                   v0::Constant::create(element::i64, Shape{}, {0}));
        auto add = std::make_shared<v1::Add>(select, v0::Constant::create(element::i64, Shape{}, {1}));
        model = std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(add)}, ParameterVector{position_ids});
        manager.register_pass<pass::EliminateDropBatch>();
    }
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto reshape =
            std::make_shared<v1::Reshape>(position_ids, v0::Constant::create(element::i64, Shape{1}, {-1}), false);
        auto add = std::make_shared<v1::Add>(reshape, v0::Constant::create(element::i64, Shape{}, {1}));
        model_ref =
            std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(add)}, ParameterVector{position_ids});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

namespace {
// A Gather that isn't the scalar select(dim=0, index=0) pattern on a Parameter named "position_ids": wrong
// index, wrong axis, non-zero batch_dims, a non-scalar indices tensor, or a differently-named Parameter.
struct EliminateDropBatchNegativeCase {
    std::vector<int64_t> indices;
    int64_t axis;
    int64_t batch_dims;
    std::string param_name;
    std::string name;
};
}  // namespace

class SDPAToPAEliminateDropBatchNegativeTest : public TransformationTestsF,
                                               public ::testing::WithParamInterface<EliminateDropBatchNegativeCase> {};

TEST_P(SDPAToPAEliminateDropBatchNegativeTest, SDPAToPA_EliminateDropBatch_NotABatchDropSelect) {
    const auto& test_case = GetParam();
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, test_case.param_name);
    auto select = std::make_shared<v8::Gather>(
        position_ids,
        v0::Constant::create(element::i64, Shape{test_case.indices.size()}, test_case.indices),
        v0::Constant::create(element::i64, Shape{}, {test_case.axis}),
        test_case.batch_dims);
    model = std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(select)}, ParameterVector{position_ids});
    manager.register_pass<pass::EliminateDropBatch>();

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(
    SDPAToPA,
    SDPAToPAEliminateDropBatchNegativeTest,
    ::testing::Values(EliminateDropBatchNegativeCase{{1}, 0, 0, "position_ids", "WrongIndex"},
                      EliminateDropBatchNegativeCase{{0}, 1, 0, "position_ids", "WrongAxis"},
                      EliminateDropBatchNegativeCase{{0, 1}, 0, 0, "position_ids", "NonScalarIndices"},
                      EliminateDropBatchNegativeCase{{0}, 0, 0, "input_ids", "NotPositionIdsParam"},
                      EliminateDropBatchNegativeCase{{0}, 0, -1, "position_ids", "WrongBatchDims"}),
    [](const ::testing::TestParamInfo<EliminateDropBatchNegativeCase>& info) {
        return info.param.name;
    });

namespace {
// Builds the "manual RoPE" outer-product tail that RoPEUnsqueezeAxisReplacer requires before its trailing
// Unsqueeze(axis=0): Unsqueeze -> MatMul(inv_freq) -> Cos/Sin -> Multiply(scale) -> Broadcast(optional).
std::shared_ptr<Node> build_rope_broadcast(const Output<Node>& positions, bool use_sin, bool with_broadcast) {
    auto positions_unsqueeze =
        std::make_shared<v0::Unsqueeze>(positions, v0::Constant::create(element::i32, Shape{1}, {1}));
    auto inv_freq = v0::Constant::create(element::f32, Shape{4, 1}, std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    auto outer = std::make_shared<v0::MatMul>(positions_unsqueeze, inv_freq, false, true);
    std::shared_ptr<Node> trig;
    if (use_sin) {
        trig = std::make_shared<v0::Sin>(outer);
    } else {
        trig = std::make_shared<v0::Cos>(outer);
    }
    auto scale = v0::Constant::create(element::f32, Shape{}, {1.0f});
    std::shared_ptr<Node> scaled = std::make_shared<v1::Multiply>(scale, trig);
    if (with_broadcast) {
        auto broadcast_shape = v0::Constant::create(element::i64, Shape{2}, std::vector<int64_t>{4, 4});
        scaled = std::make_shared<v3::Broadcast>(scaled, broadcast_shape);
    }
    return scaled;
}

// Whether the RoPE tail computes Sin (vs Cos), and whether the optional Broadcast is present before the
// trailing Unsqueeze.
struct RoPEUnsqueezeAxisCase {
    bool use_sin;
    bool with_broadcast;
};

std::string test_name(const RoPEUnsqueezeAxisCase& test_case) {
    std::string name = test_case.use_sin ? "Sin" : "Cos";
    name += test_case.with_broadcast ? "_Broadcast" : "_NoBroadcast";
    return name;
}
}  // namespace

class SDPAToPARoPEUnsqueezeAxisReplacerTest : public TransformationTestsF,
                                              public ::testing::WithParamInterface<RoPEUnsqueezeAxisCase> {};

TEST_P(SDPAToPARoPEUnsqueezeAxisReplacerTest, SDPAToPA_RoPEUnsqueezeAxisReplacer_RewritesAxis) {
    // Manual RoPE outer-product tail ending in Unsqueeze(axis=0): the flattened-tokens axis must move from
    // index 1 to index 0 to match the layout PagedAttention's Q/K arrive in, so the trailing Unsqueeze's axis
    // is rewritten from 0 to 1. This holds for both the Cos and Sin branches, and regardless of whether the
    // optional Broadcast is present.
    const auto test_case = GetParam();
    {
        auto positions = ov::test::utils::make_param(element::f32, PartialShape{DYN}, "positions");
        auto broadcast = build_rope_broadcast(positions, test_case.use_sin, test_case.with_broadcast);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(broadcast, v0::Constant::create(element::i32, Shape{1}, {0}));
        model =
            std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(unsqueeze)}, ParameterVector{positions});
        manager.register_pass<pass::RoPEUnsqueezeAxisReplacer>();
    }
    {
        auto positions = ov::test::utils::make_param(element::f32, PartialShape{DYN}, "positions");
        auto broadcast = build_rope_broadcast(positions, test_case.use_sin, test_case.with_broadcast);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(broadcast, v0::Constant::create(element::i32, Shape{1}, {1}));
        model_ref =
            std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(unsqueeze)}, ParameterVector{positions});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAToPA,
                         SDPAToPARoPEUnsqueezeAxisReplacerTest,
                         ::testing::Values(RoPEUnsqueezeAxisCase{false, true},
                                           RoPEUnsqueezeAxisCase{false, false},
                                           RoPEUnsqueezeAxisCase{true, true},
                                           RoPEUnsqueezeAxisCase{true, false}),
                         [](const ::testing::TestParamInfo<RoPEUnsqueezeAxisCase>& info) {
                             return test_name(info.param);
                         });

class SDPAToPARoPEUnsqueezeAxisReplacerNegativeTest : public TransformationTestsF,
                                                      public ::testing::WithParamInterface<int64_t> {};

TEST_P(SDPAToPARoPEUnsqueezeAxisReplacerNegativeTest, SDPAToPA_RoPEUnsqueezeAxisReplacer_NonZeroAxisUnchanged) {
    // A trailing Unsqueeze with an axis other than 0 is not the tokens-to-batch reorientation this pass
    // targets (this includes axis=1, the value this pass itself rewrites axis=0 to), so the model must
    // remain unchanged.
    auto positions = ov::test::utils::make_param(element::f32, PartialShape{DYN}, "positions");
    auto broadcast = build_rope_broadcast(positions, false, true);
    auto unsqueeze =
        std::make_shared<v0::Unsqueeze>(broadcast, v0::Constant::create(element::i32, Shape{1}, {GetParam()}));
    model = std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(unsqueeze)}, ParameterVector{positions});
    manager.register_pass<pass::RoPEUnsqueezeAxisReplacer>();

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAToPA,
                         SDPAToPARoPEUnsqueezeAxisReplacerNegativeTest,
                         ::testing::Values(1, 2),
                         [](const ::testing::TestParamInfo<int64_t>& info) {
                             return "Axis" + std::to_string(info.param);
                         });

namespace {
// Minimal embedding-sum graph PositionIDsReplacer targets: Add(input_embed, Gather(pos_weight,
// Convert(Add(<positions>, offset)), axis)), where <positions> is the node under test.
std::shared_ptr<Node> build_position_embedding_sum(const Output<Node>& positions) {
    auto embed_weight = v0::Constant::create(element::f32, Shape{10, 4}, std::vector<float>(40, 1.0f));
    auto input_ids = v0::Constant::create(element::i64, Shape{2}, {0, 1});
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto input_embed = std::make_shared<v8::Gather>(embed_weight, input_ids, axis);

    auto pos_weight = v0::Constant::create(element::f32, Shape{10, 4}, std::vector<float>(40, 1.0f));
    auto offset = v0::Constant::create(element::i64, Shape{}, {2});
    auto add_offset = std::make_shared<v1::Add>(positions, offset);
    auto convert = std::make_shared<v0::Convert>(add_offset, element::i32);
    auto position_embed = std::make_shared<v8::Gather>(pos_weight, convert, axis);

    return std::make_shared<v1::Add>(input_embed, position_embed);
}
}  // namespace

TEST_F(SDPAToPATest, SDPAToPA_PositionIDsReplacer_SkipsAlreadyWiredPositionIds) {
    // position_ids already reaches the embedding sum via the Unsqueeze(-1) SDPAToPagedAttention::run_on_model
    // splices onto its consumers; PositionIDsReplacer receives that same node, so the match resolves to a
    // self-replacement and the model must remain unchanged.
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
    auto unsqueezed = std::make_shared<v0::Unsqueeze>(position_ids, v0::Constant::create(element::i32, Shape{}, {-1}));
    auto sum = build_position_embedding_sum(unsqueezed);
    model = std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(sum)}, ParameterVector{position_ids});
    manager.register_pass<pass::PositionIDsReplacer>(unsqueezed);

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(SDPAToPATest, SDPAToPA_PositionIDsReplacer_RedirectsDetachedPositions) {
    // The embedding sum is fed by positions computed internally (unrelated to the position_ids parameter), so
    // it must be redirected to the shared rank-restored position_ids node run_on_model wires onto the parameter.
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto unsqueezed =
            std::make_shared<v0::Unsqueeze>(position_ids, v0::Constant::create(element::i32, Shape{}, {-1}));
        auto detached_positions = std::make_shared<v4::Range>(v0::Constant::create(element::i64, Shape{}, {0}),
                                                              v0::Constant::create(element::i64, Shape{}, {2}),
                                                              v0::Constant::create(element::i64, Shape{}, {1}),
                                                              element::i64);
        auto sum = build_position_embedding_sum(detached_positions);
        model = std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(sum)}, ParameterVector{position_ids});
        manager.register_pass<pass::PositionIDsReplacer>(unsqueezed);
    }
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto unsqueezed =
            std::make_shared<v0::Unsqueeze>(position_ids, v0::Constant::create(element::i32, Shape{}, {-1}));
        auto sum = build_position_embedding_sum(unsqueezed);
        model_ref =
            std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(sum)}, ParameterVector{position_ids});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
    disable_rt_info_check();
}

TEST_F(SDPAToPATest, SDPAToPA_RoPEUnsqueezeAxisReplacer_WithEliminateDropBatch) {
    // Full flow: EliminateDropBatch collapses the now-invalid batch-drop select to a Reshape, and
    // RoPEUnsqueezeAxisReplacer independently rewrites the RoPE outer-product tail's trailing Unsqueeze axis from 0
    // to 1. Neither pass depends on the other having run.
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto convert = std::make_shared<v0::Convert>(position_ids, element::f32);
        auto select = std::make_shared<v8::Gather>(convert,
                                                   v0::Constant::create(element::i64, Shape{}, {0}),
                                                   v0::Constant::create(element::i64, Shape{}, {0}));
        auto broadcast = build_rope_broadcast(select, false, true);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(broadcast, v0::Constant::create(element::i32, Shape{1}, {0}));
        model = std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(unsqueeze)},
                                        ParameterVector{position_ids});
        manager.register_pass<pass::EliminateDropBatch>();
        manager.register_pass<pass::RoPEUnsqueezeAxisReplacer>();
    }
    {
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto convert = std::make_shared<v0::Convert>(position_ids, element::f32);
        auto reshape =
            std::make_shared<v1::Reshape>(convert, v0::Constant::create(element::i64, Shape{1}, {-1}), false);
        auto broadcast = build_rope_broadcast(reshape, false, true);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(broadcast, v0::Constant::create(element::i32, Shape{1}, {1}));
        model_ref = std::make_shared<Model>(ResultVector{std::make_shared<v0::Result>(unsqueeze)},
                                            ParameterVector{position_ids});
    }

    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// TODO: split the models in blocks the way it's done for Qwen and make the code not to be such a clutter
// TODO: write a test for StateManagementPattern only (because changes for Alibi are inside it)
// TODO: align precisions, check the copying of "fuse_names" attr in SDPAToPagedAttention
// checking the graph structure and names, other checks are temporarily disabled:
TEST_F(SDPAToPATest, SDPAToPA_Baichuan2_13b_General) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");

        // gen_embeddings() {
        auto ShapeOf5 = makeOP<v3::ShapeOf>({beam_idx}, {{"output_type", "i64"}});
        auto Gather8 = makeOP<v8::Gather>({ShapeOf5, {0ll}, 0ll}, {{"batch_dims", 0}});
        auto Concat12 = makeOP<v0::Concat>({Gather8, {40ll}, {0ll}, {128ll}}, {{"axis", 0}});
        auto Broadcast13 = makeOP<v3::Broadcast>({0.0f, Concat12}, {{"mode", "numpy"}});
        auto Constant18 = makeConst(element::u8, ov::Shape({125696, 5120}), MOCK_VALUE);
        auto Convert19 = makeOP<opset1::Convert>({Constant18}, {{"destination_type", "f16"}});
        auto Constant20 = makeConst(element::u8, ov::Shape({125696, 1}), MOCK_VALUE);
        auto Convert21 = makeOP<opset1::Convert>({Constant20}, {{"destination_type", "f16"}});
        auto Subtract22 = makeOP<opset1::Subtract>({Convert19, Convert21}, {{"auto_broadcast", "numpy"}});
        auto Constant23 = makeConst(element::f16, ov::Shape({125696, 1}), MOCK_VALUE);
        auto Multiply24 = makeOP<opset1::Multiply>({Subtract22, Constant23}, {{"auto_broadcast", "numpy"}});
        auto Convert25 = makeOP<opset1::Convert>({Multiply24}, {{"destination_type", "f32"}});
        auto Convert26 = makeOP<opset1::Convert>({input_ids}, {{"destination_type", "i32"}});
        auto Gather28 = makeOP<opset8::Gather>({Convert25, Convert26, 0}, {{"batch_dims", 0}});
        //}

        auto Constant29 = makeConst(element::f32, ov::Shape({1, 1, 5120}), MOCK_VALUE);
        auto Constant30 = makeConst(element::f32, ov::Shape({1, 1, 1}), {1.0f});
        auto Constant31 = makeConst(element::f32, ov::Shape({1, 1, 1}), {2.0f});
        auto Power32 = makeOP<opset1::Power>({Gather28, Constant31}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean34 = makeOP<opset1::ReduceMean>({Power32, {-1}}, {{"keep_dims", true}});
        auto Constant35 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000001f});
        auto Add36 = makeOP<opset1::Add>({ReduceMean34, Constant35}, {{"auto_broadcast", "numpy"}});
        auto Sqrt37 = makeOP<opset1::Sqrt>({Add36});
        auto Divide38 =
            makeOP<opset1::Divide>({Constant30, Sqrt37}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply39 = makeOP<opset1::Multiply>({Gather28, Divide38}, {{"auto_broadcast", "numpy"}});
        auto Multiply40 = makeOP<opset1::Multiply>({Constant29, Multiply39}, {{"auto_broadcast", "numpy"}});

        // gen_attention_weights() {
        auto Constant41 = makeConst(element::u8, ov::Shape({15360, 5120}), MOCK_VALUE);
        auto Convert42 = makeOP<opset1::Convert>({Constant41}, {{"destination_type", "f16"}});
        auto Constant43 = makeConst(element::u8, ov::Shape({15360, 1}), MOCK_VALUE);
        auto Convert44 = makeOP<opset1::Convert>({Constant43}, {{"destination_type", "f16"}});
        auto Subtract45 = makeOP<opset1::Subtract>({Convert42, Convert44}, {{"auto_broadcast", "numpy"}});
        auto Constant46 = makeConst(element::f16, ov::Shape({15360, 1}), MOCK_VALUE);
        auto Multiply47 = makeOP<opset1::Multiply>({Subtract45, Constant46}, {{"auto_broadcast", "numpy"}});
        auto Convert48 = makeOP<opset1::Convert>({Multiply47}, {{"destination_type", "f32"}});
        //}

        auto MatMul49 =
            makeOP<opset1::MatMul>({Multiply40, Convert48}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape51 = makeOP<opset1::Reshape>({MatMul49, {0, 0, 3, 5120}}, {{"special_zero", true}});
        auto Unsqueeze53 = makeOP<opset1::Unsqueeze>({Reshape51, 0});
        auto Squeeze55 = makeOP<opset1::Squeeze>({Unsqueeze53, {0}});
        auto Transpose57 = makeOP<opset1::Transpose>({Squeeze55, {2, 0, 1, 3}});

        // Q
        auto Gather58 = makeOP<opset8::Gather>({Transpose57, 0, 0}, {{"batch_dims", 0}});
        auto Reshape60 = makeOP<opset1::Reshape>({Gather58, {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose62 = makeOP<opset1::Transpose>({Reshape60, {0, 2, 1, 3}});

        auto ReadValue63 = makeOP<opset6::ReadValue>({Broadcast13},
                                                     {{"variable_id", "varid_2"},
                                                      {"variable_type", "f32"},
                                                      {"variable_shape", PartialShape{DYN, 40, DYN, 128}}});
        auto Gather65 = makeOP<opset8::Gather>({ReadValue63, beam_idx, 0}, {{"batch_dims", 0}});

        // K
        auto Gather67 = makeOP<opset8::Gather>({Transpose57, 1, 0}, {{"batch_dims", 0}});
        auto Reshape69 = makeOP<opset1::Reshape>({Gather67, {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose71 = makeOP<opset1::Transpose>({Reshape69, {0, 2, 1, 3}});
        auto Concat72 = makeOP<opset1::Concat>({Gather65, Transpose71}, {{"axis", 2}});

        auto ReadValue73 = makeOP<opset6::ReadValue>({Broadcast13},
                                                     {{"variable_id", "varid_3"},
                                                      {"variable_type", "f32"},
                                                      {"variable_shape", PartialShape{DYN, 40, DYN, 128}}});
        auto Gather75 = makeOP<opset8::Gather>({ReadValue73, beam_idx, 0}, {{"batch_dims", 0}});

        // V
        auto Gather77 = makeOP<opset8::Gather>({Transpose57, 2, 0}, {{"batch_dims", 0}});
        auto Reshape79 = makeOP<opset1::Reshape>({Gather77, {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose81 = makeOP<opset1::Transpose>({Reshape79, {0, 2, 1, 3}});
        auto Concat82 = makeOP<opset1::Concat>({Gather75, Transpose81}, {{"axis", 2}});

        auto Constant83 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {1.000000f});
        auto Convert85 = makeOP<opset1::Convert>({attention_mask}, {{"destination_type", "f32"}});
        auto Unsqueeze86 = makeOP<opset1::Unsqueeze>({Convert85, 2});
        auto Unsqueeze87 = makeOP<opset1::Unsqueeze>({Convert85, 1});
        auto Multiply88 = makeOP<opset1::Multiply>({Unsqueeze86, Unsqueeze87}, {{"auto_broadcast", "numpy"}});
        auto Constant89 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000000f});
        auto Greater90 = makeOP<opset1::Greater>({Multiply88, Constant89}, {{"auto_broadcast", "numpy"}});
        auto ShapeOf91 = makeOP<opset3::ShapeOf>({Greater90}, {{"output_type", "i32"}});
        auto Gather94 = makeOP<opset8::Gather>({ShapeOf91, 1, 0}, {{"batch_dims", 0}});
        auto Range96 = makeOP<opset4::Range>({0, Gather94, 1}, {{"output_type", "i32"}});
        auto Unsqueeze97 = makeOP<opset1::Unsqueeze>({Range96, 0});
        auto Unsqueeze98 = makeOP<opset1::Unsqueeze>({Range96, 1});
        auto LessEqual99 = makeOP<opset1::LessEqual>({Unsqueeze97, Unsqueeze98}, {{"auto_broadcast", "numpy"}});
        auto Constant100 = makeConst(element::boolean, ov::Shape({}), {0});
        auto Select101 = makeOP<opset1::Select>({LessEqual99, Greater90, Constant100}, {{"auto_broadcast", "numpy"}});
        auto Subtract102 = makeOP<opset1::Subtract>({Unsqueeze86, Unsqueeze87}, {{"auto_broadcast", "numpy"}});
        auto Constant103 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000000f});
        auto Equal104 = makeOP<opset1::Equal>({Subtract102, Constant103}, {{"auto_broadcast", "numpy"}});
        auto LogicalAnd105 = makeOP<opset1::LogicalAnd>({Select101, Equal104}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze106 = makeOP<opset1::Unsqueeze>({LogicalAnd105, 1});
        auto ShapeOf107 = makeOP<opset3::ShapeOf>({MatMul49}, {{"output_type", "i64"}});
        auto Gather110 = makeOP<opset8::Gather>({ShapeOf107, {0}, 0}, {{"batch_dims", 0}});
        auto Constant112 = makeConst(element::f32,
                                     ov::Shape({40, 4096, 4096}),
                                     MOCK_VALUE);  // TODO: there can be an error due to fake alibi slopes
        auto Gather116 = makeOP<opset8::Gather>({ShapeOf107, {1}, 0}, {{"batch_dims", 0}});
        auto ShapeOf117 = makeOP<opset3::ShapeOf>({Gather65}, {{"output_type", "i64"}});
        auto Gather120 = makeOP<opset8::Gather>({ShapeOf117, {2}, 0}, {{"batch_dims", 0}});
        auto Add121 = makeOP<opset1::Add>({Gather116, Gather120}, {{"auto_broadcast", "numpy"}});
        auto Broadcast123 = makeOP<opset3::Broadcast>({Add121, {2}}, {{"mode", "numpy"}});
        auto Slice126 =
            makeOP<opset8::Slice>({Constant112, {0, 0}, Broadcast123, {1, 1}, {1, 2}});  // the very slice we insert
        auto ShapeOf127 = makeOP<opset3::ShapeOf>({Slice126}, {{"output_type", "i64"}});
        auto Gather130 = makeOP<opset8::Gather>({ShapeOf127, {1, 2}, 0}, {{"batch_dims", 0}});
        auto Concat131 = makeOP<opset1::Concat>({Gather110, {1L}, Gather130}, {{"axis", 0}});
        auto Broadcast132 = makeOP<opset3::Broadcast>({Unsqueeze106, Concat131}, {{"mode", "bidirectional"}});
        auto Convert133 = makeOP<opset1::Convert>({Broadcast132}, {{"destination_type", "f32"}});
        auto Constant134 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {1.000000f});
        auto Multiply135 = makeOP<opset1::Multiply>({Convert133, Constant134}, {{"auto_broadcast", "numpy"}});
        auto Subtract136 = makeOP<opset1::Subtract>({Constant83, Multiply135}, {{"auto_broadcast", "numpy"}});
        auto Convert137 = makeOP<opset1::Convert>({Subtract136}, {{"destination_type", "boolean"}});
        auto Select139 = makeOP<opset1::Select>({Convert137, -FLT_MAX, Subtract136}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze140 = makeOP<opset1::Unsqueeze>({Slice126, 0});
        auto Add141 = makeOP<opset1::Add>({Select139, Unsqueeze140}, {{"auto_broadcast", "numpy"}});
        auto Multiply143 = makeOP<opset1::Multiply>({Gather116, {-1l}}, {{"auto_broadcast", "numpy"}});
        auto Slice147 = makeOP<opset8::Slice>({Add141, Multiply143, {LLONG_MAX}, {1}, {2}});
        auto sdpa =
            makeOP<v13::ScaledDotProductAttention>({Transpose62, Concat72, Concat82, Slice147}, {{"causal", false}});

        auto res = makeOP<v0::Result>({sdpa});

        ParameterVector params{beam_idx, position_ids, attention_mask, input_ids};
        model = std::make_shared<ov::Model>(OutputVector{res}, params);

        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }

    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "input_ids");
        auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});

        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids};

        auto Constant88 = makeConst(element::u8, ov::Shape({125696, 5120}), MOCK_VALUE);
        auto Convert89 = makeOP<opset1::Convert>({Constant88}, {{"destination_type", "f16"}});
        auto Constant90 = makeConst(element::u8, ov::Shape({125696, 1}), MOCK_VALUE);
        auto Convert91 = makeOP<opset1::Convert>({Constant90}, {{"destination_type", "f16"}});
        auto Subtract92 = makeOP<opset1::Subtract>({Convert89, Convert91}, {{"auto_broadcast", "numpy"}});
        auto Constant93 = makeConst(element::f16, ov::Shape({125696, 1}), MOCK_VALUE);
        auto Multiply94 = makeOP<opset1::Multiply>({Subtract92, Constant93}, {{"auto_broadcast", "numpy"}});
        auto Convert95 = makeOP<opset1::Convert>({Multiply94}, {{"destination_type", "f32"}});
        auto Unsqueeze97 = makeOP<opset1::Unsqueeze>({input_ids, 1});
        auto Convert98 = makeOP<opset1::Convert>({Unsqueeze97}, {{"destination_type", "i32"}});
        auto Gather100 = makeOP<opset8::Gather>({Convert95, Convert98, 0}, {{"batch_dims", 0}});
        auto Constant101 = makeConst(element::f32, ov::Shape({1, 1, 5120}), MOCK_VALUE);
        auto Constant102 = makeConst(element::f32, ov::Shape({1, 1, 1}), {1.0f});
        auto Constant103 = makeConst(element::f32, ov::Shape({1, 1, 1}), {2.0f});
        auto Power104 = makeOP<opset1::Power>({Gather100, Constant103}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean106 = makeOP<opset1::ReduceMean>({Power104, {-1}}, {{"keep_dims", true}});
        auto Constant107 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000001f});
        auto Add108 = makeOP<opset1::Add>({ReduceMean106, Constant107}, {{"auto_broadcast", "numpy"}});
        auto Sqrt109 = makeOP<opset1::Sqrt>({Add108});
        auto Divide110 =
            makeOP<opset1::Divide>({Constant102, Sqrt109}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply111 = makeOP<opset1::Multiply>({Gather100, Divide110}, {{"auto_broadcast", "numpy"}});
        auto Multiply112 = makeOP<opset1::Multiply>({Constant101, Multiply111}, {{"auto_broadcast", "numpy"}});
        auto Constant113 = makeConst(element::u8, ov::Shape({15360, 5120}), MOCK_VALUE);
        auto Convert114 = makeOP<opset1::Convert>({Constant113}, {{"destination_type", "f16"}});
        auto Constant115 = makeConst(element::u8, ov::Shape({15360, 1}), MOCK_VALUE);
        auto Convert116 = makeOP<opset1::Convert>({Constant115}, {{"destination_type", "f16"}});
        auto Subtract117 = makeOP<opset1::Subtract>({Convert114, Convert116}, {{"auto_broadcast", "numpy"}});
        auto Constant118 = makeConst(element::f16, ov::Shape({15360, 1}), MOCK_VALUE);
        auto Multiply119 = makeOP<opset1::Multiply>({Subtract117, Constant118}, {{"auto_broadcast", "numpy"}});
        auto Convert120 = makeOP<opset1::Convert>({Multiply119}, {{"destination_type", "f32"}});
        auto MatMul121 =
            makeOP<opset1::MatMul>({Multiply112, Convert120}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape123 = makeOP<opset1::Reshape>({MatMul121, {0, 0, 3, 5120}}, {{"special_zero", true}});
        auto Unsqueeze125 = makeOP<opset1::Unsqueeze>({Reshape123, 0});
        auto Squeeze127 = makeOP<opset1::Squeeze>({Unsqueeze125, {0}});
        auto Transpose129 = makeOP<opset1::Transpose>({Squeeze127, {2, 0, 1, 3}});
        auto Gather130 = makeOP<opset8::Gather>({Transpose129, 0, 0}, {{"batch_dims", 0}});
        auto Reshape132 = makeOP<opset1::Reshape>({Gather130, {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose134 = makeOP<opset1::Transpose>({Reshape132, {0, 2, 1, 3}});
        auto Transpose136 = makeOP<opset1::Transpose>({Transpose134, {0, 2, 1, 3}});
        auto Reshape138 = makeOP<opset1::Reshape>({Transpose136, {0, -1}}, {{"special_zero", true}});
        auto Gather140 = makeOP<opset8::Gather>({Transpose129, 1, 0}, {{"batch_dims", 0}});
        auto Reshape142 = makeOP<opset1::Reshape>({Gather140, {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose144 = makeOP<opset1::Transpose>({Reshape142, {0, 2, 1, 3}});
        auto Transpose145 = makeOP<opset1::Transpose>({Transpose144, {0, 2, 1, 3}});
        auto Reshape147 = makeOP<opset1::Reshape>({Transpose145, {0, -1}}, {{"special_zero", true}});
        auto Gather149 = makeOP<opset8::Gather>({Transpose129, 2, 0}, {{"batch_dims", 0}});
        auto Reshape151 = makeOP<opset1::Reshape>({Gather149, {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose153 = makeOP<opset1::Transpose>({Reshape151, {0, 2, 1, 3}});
        auto Transpose154 = makeOP<opset1::Transpose>({Transpose153, {0, 2, 1, 3}});
        auto Reshape156 = makeOP<opset1::Reshape>({Transpose154, {0, -1}}, {{"special_zero", true}});
        auto Constant159 = makeConst(element::f32, ov::Shape({40, 4096, 4096}), MOCK_VALUE);
        auto Slice164 = makeOP<opset8::Slice>({Constant159, {1, 1}, {2, 2}, {1, 1}, {1, 2}});
        auto Reshape166 = makeOP<opset1::Reshape>({Slice164, {-1}}, {{"special_zero", false}});

        // PA cannot be instantiated uding makeOP hence creating constants for it manually
        auto c1 = makeConst(element::f32, {}, {0.088388f});
        auto c2 = makeConst(element::i32, {}, {0});
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto PagedAttentionExtension168 = std::make_shared<ov::op::PagedAttentionExtension>(
            ov::OutputVector{Reshape138,
                             Reshape147,
                             Reshape156,
                             key_cache_0,
                             value_cache_0,
                             past_lens,
                             subsequence_begins,
                             block_indices,
                             block_indices_begins,
                             c1,
                             c2,
                             Reshape166,
                             max_context_len,
                             score_aggregation_window,
                             rotated_block_indices,
                             rotation_deltas,
                             rotation_trig_lut,
                             xattention_threshold,
                             xattention_block_size,
                             xattention_stride,
                             sinks,
                             adaptive_rkv_start_size,
                             adaptive_rkv_evictable_sizes,
                             adaptive_rkv_diversity_block_set_indices,
                             adaptive_rkv_diversity_block_set_indices_begins,
                             token_type_ids,
                             qq_bias,
                             qq_bias_begins,
                             v0::Constant::create(element::f32, Shape{0}, {})});
        auto ShapeOf172 = makeOP<opset3::ShapeOf>({Transpose154}, {{"output_type", "i64"}});
        auto Gather175 = makeOP<opset8::Gather>({ShapeOf172, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze177 = makeOP<opset1::Unsqueeze>({Gather175, 0});
        auto Concat178 = makeOP<opset1::Concat>({{0l}, {1l}, {-1l}, Unsqueeze177}, {{"axis", 0}});
        auto Reshape179 =
            makeOP<opset1::Reshape>({PagedAttentionExtension168->output(0), Concat178}, {{"special_zero", true}});
        auto Transpose180 = makeOP<opset1::Transpose>({Reshape179, {0, 2, 1, 3}});

        auto result = std::make_shared<v0::Result>(Transpose180);
        model_ref = std::make_shared<ov::Model>(ResultVector{result}, params);

        // checks are also disabled temporarily
        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

// todo: split the code to functional blocks as for Qwen-7b model
TEST_F(SDPAToPATest, SDPAToPA_nanoLLaVA_General) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto inputs_embeds = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, 8}, "inputs_embeds");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");

        auto ShapeOf_19592 = makeOP<opset3::ShapeOf>({inputs_embeds}, {{"output_type", "i64"}});
        auto Gather_19597 = makeOP<opset8::Gather>({ShapeOf_19592, {0}, 0}, {{"batch_dims", 0}});
        auto Concat_19604 = makeOP<opset1::Concat>({Gather_19597, {2l}, {0l}, {2l}}, {{"axis", 0}});
        auto Broadcast_19607 = makeOP<opset3::Broadcast>({0.000000f, Concat_19604}, {{"mode", "numpy"}});
        auto ReadValue_19126 = makeOP<opset6::ReadValue>(
            {Broadcast_19607},
            {{"variable_id", "var1"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 2, DYN, 2}}});
        auto Gather_18655 = makeOP<opset8::Gather>({ReadValue_19126, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant_16156 =
            makeConst(element::f32,
                      ov::Shape({1, 1, 8}),
                      {1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f});
        auto Constant_16155 = makeConst(element::f32, ov::Shape({1, 1, 1}), {1.000000f});
        auto Constant_16153 = makeConst(element::f32, ov::Shape({1, 1, 1}), {2.000000f});
        auto pref_7_pow_Power = makeOP<opset1::Power>({inputs_embeds, Constant_16153}, {{"auto_broadcast", "numpy"}});
        auto pref_7_mean_ReduceMean = makeOP<opset1::ReduceMean>({pref_7_pow_Power, {-1}}, {{"keep_dims", true}});
        auto Constant_16154 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000001f});
        auto pref_7_add_Add =
            makeOP<opset1::Add>({pref_7_mean_ReduceMean, Constant_16154}, {{"auto_broadcast", "numpy"}});
        auto pref_7_rsqrt_Sqrt = makeOP<opset1::Sqrt>({pref_7_add_Add});
        auto pref_7_rsqrt_Divide = makeOP<opset1::Divide>({Constant_16155, pref_7_rsqrt_Sqrt},
                                                          {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto pref_7_mul_Multiply =
            makeOP<opset1::Multiply>({inputs_embeds, pref_7_rsqrt_Divide}, {{"auto_broadcast", "numpy"}});
        auto pref_7_mul_Multiply_1 =
            makeOP<opset1::Multiply>({Constant_16156, pref_7_mul_Multiply}, {{"auto_broadcast", "numpy"}});
        auto self_model_model_layers_0_self_attn_q_proj_weight = makeConst(element::f32, ov::Shape({8, 8}), MOCK_VALUE);
        auto __module_model_model_layers_0_self_attn_q_proj_aten_linear_MatMul =
            makeOP<opset1::MatMul>({pref_7_mul_Multiply_1, self_model_model_layers_0_self_attn_q_proj_weight},
                                   {{"transpose_a", false}, {"transpose_b", true}});
        auto pref_1_view_Reshape =
            makeOP<opset1::Reshape>({__module_model_model_layers_0_self_attn_q_proj_aten_linear_MatMul, {0, 0, 4, 2}},
                                    {{"special_zero", true}});
        auto pref_1_transpose_Transpose = makeOP<opset1::Transpose>({pref_1_view_Reshape, {0, 2, 1, 3}});
        auto self_model_model_layers_0_self_attn_rotary_emb_cos_cached =
            makeConst(element::f32, ov::Shape({32768, 2}), MOCK_VALUE);
        auto ShapeOf_16753 = makeOP<opset3::ShapeOf>({pref_7_mul_Multiply_1}, {{"output_type", "i64"}});
        auto Gather_16756 = makeOP<opset8::Gather>({ShapeOf_16753, 1, 0}, {{"batch_dims", 0}});
        auto Reshape_16764 = makeOP<opset1::Reshape>({Gather_16756, {-1}}, {{"special_zero", false}});
        auto ReadValue_19120 = makeOP<opset6::ReadValue>(
            {Broadcast_19607},
            {{"variable_id", "var2"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 2, DYN, 2}}});
        auto Gather_18646 = makeOP<opset8::Gather>({ReadValue_19120, beam_idx, 0}, {{"batch_dims", 0}});
        auto ShapeOf_16767 = makeOP<opset3::ShapeOf>({Gather_18646}, {{"output_type", "i64"}});
        auto Gather_16770 = makeOP<opset8::Gather>({ShapeOf_16767, 2, 0}, {{"batch_dims", 0}});
        auto Reshape_16772 = makeOP<opset1::Reshape>({Gather_16770, {-1}}, {{"special_zero", false}});
        auto pref_1_add__Add = makeOP<opset1::Add>({Reshape_16764, Reshape_16772}, {{"auto_broadcast", "numpy"}});
        auto pref_2_slice_Slice = makeOP<opset8::Slice>(
            {self_model_model_layers_0_self_attn_rotary_emb_cos_cached, {0}, pref_1_add__Add, {1}, {0}});
        auto pref_6_view_Reshape = makeOP<opset1::Reshape>({position_ids, {0, 0}}, {{"special_zero", true}});
        auto pref_1_index_Convert = makeOP<opset1::Convert>({pref_6_view_Reshape}, {{"destination_type", "i32"}});
        auto pref_1_index_Gather =
            makeOP<opset8::Gather>({pref_2_slice_Slice, pref_1_index_Convert, 0}, {{"batch_dims", 0}});
        auto pref_1_unsqueeze_Unsqueeze = makeOP<opset1::Unsqueeze>({pref_1_index_Gather, 1});
        auto pref_1_mul_Multiply = makeOP<opset1::Multiply>({pref_1_transpose_Transpose, pref_1_unsqueeze_Unsqueeze},
                                                            {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice = makeOP<opset8::Slice>({pref_1_transpose_Transpose, {1}, {LLONG_MAX}, {1}, {3}});
        auto Constant_16157 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto pref_1_neg_Multiply =
            makeOP<opset1::Multiply>({pref_1_slice_Slice, Constant_16157}, {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice_1 = makeOP<opset8::Slice>({pref_1_transpose_Transpose, {0}, {1}, {1}, {3}});
        auto pref_1_cat_Concat = makeOP<opset1::Concat>({pref_1_neg_Multiply, pref_1_slice_Slice_1}, {{"axis", -1}});
        auto self_model_model_layers_0_self_attn_rotary_emb_sin_cached =
            makeConst(element::f32, ov::Shape({32768, 2}), MOCK_VALUE);
        auto pref_2_slice_Slice_1 = makeOP<opset8::Slice>(
            {self_model_model_layers_0_self_attn_rotary_emb_sin_cached, {0}, pref_1_add__Add, {1}, {0}});
        auto pref_1_index_Gather_1 =
            makeOP<opset8::Gather>({pref_2_slice_Slice_1, pref_1_index_Convert, 0}, {{"batch_dims", 0}});
        auto pref_1_unsqueeze_Unsqueeze_1 = makeOP<opset1::Unsqueeze>({pref_1_index_Gather_1, 1});
        auto pref_1_mul_Multiply_1 =
            makeOP<opset1::Multiply>({pref_1_cat_Concat, pref_1_unsqueeze_Unsqueeze_1}, {{"auto_broadcast", "numpy"}});
        auto pref_1_add_Add =
            makeOP<opset1::Add>({pref_1_mul_Multiply, pref_1_mul_Multiply_1}, {{"auto_broadcast", "numpy"}});
        auto pref_8_weight = makeConst(element::f32, ov::Shape({4, 8}), MOCK_VALUE);
        auto pref_3_linear_MatMul = makeOP<opset1::MatMul>({pref_7_mul_Multiply_1, pref_8_weight},
                                                           {{"transpose_a", false}, {"transpose_b", true}});
        auto pref_1_view_Reshape_1 =
            makeOP<opset1::Reshape>({pref_3_linear_MatMul, {0, 0, 2, 2}}, {{"special_zero", true}});
        auto pref_1_transpose_Transpose_1 = makeOP<opset1::Transpose>({pref_1_view_Reshape_1, {0, 2, 1, 3}});
        auto pref_1_mul_Multiply_2 =
            makeOP<opset1::Multiply>({pref_1_transpose_Transpose_1, pref_1_unsqueeze_Unsqueeze},
                                     {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice_2 = makeOP<opset8::Slice>({pref_1_transpose_Transpose_1, {1}, {LLONG_MAX}, {1}, {3}});
        auto Constant_16158 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto pref_1_neg_Multiply_1 =
            makeOP<opset1::Multiply>({pref_1_slice_Slice_2, Constant_16158}, {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice_3 = makeOP<opset8::Slice>({pref_1_transpose_Transpose_1, {0}, {1}, {1}, {3}});
        auto pref_1_cat_Concat_1 =
            makeOP<opset1::Concat>({pref_1_neg_Multiply_1, pref_1_slice_Slice_3}, {{"axis", -1}});
        auto pref_1_mul_Multiply_3 = makeOP<opset1::Multiply>({pref_1_cat_Concat_1, pref_1_unsqueeze_Unsqueeze_1},
                                                              {{"auto_broadcast", "numpy"}});
        auto pref_1_add_Add_1 =
            makeOP<opset1::Add>({pref_1_mul_Multiply_2, pref_1_mul_Multiply_3}, {{"auto_broadcast", "numpy"}});
        auto pref_1_cat_Concat_2 = makeOP<opset1::Concat>({Gather_18646, pref_1_add_Add_1}, {{"axis", -2}});
        auto pref_1_unsqueeze_Unsqueeze_2 = makeOP<opset1::Unsqueeze>({pref_1_cat_Concat_2, 2});
        auto Gather_16778 = makeOP<opset8::Gather>({ShapeOf_16753, {0}, 0}, {{"batch_dims", 0}});
        auto Add_16793 = makeOP<opset1::Add>({Reshape_16772, Reshape_16764}, {{"auto_broadcast", "numpy"}});
        auto pref_4_ListConstruct_2 =
            makeOP<opset1::Concat>({Gather_16778, {2l}, {2l}, Add_16793, {2l}}, {{"axis", 0}});
        auto pref_1_expand_Broadcast = makeOP<opset3::Broadcast>({pref_1_unsqueeze_Unsqueeze_2, pref_4_ListConstruct_2},
                                                                 {{"mode", "bidirectional"}});
        auto pref_1_reshape_Reshape =
            makeOP<opset1::Reshape>({pref_1_expand_Broadcast, {0, 4, -1, 2}}, {{"special_zero", true}});
        auto ReadValue_19122 = makeOP<opset6::ReadValue>(
            {Broadcast_19607},
            {{"variable_id", "var3"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 2, DYN, 2}}});
        auto Gather_18649 = makeOP<opset8::Gather>({ReadValue_19122, beam_idx, 0}, {{"batch_dims", 0}});
        auto self_model_model_layers_0_self_attn_v_proj_weight = makeConst(element::f32, ov::Shape({4, 8}), MOCK_VALUE);
        auto pref_9_MatMul =
            makeOP<opset1::MatMul>({pref_7_mul_Multiply_1, self_model_model_layers_0_self_attn_v_proj_weight},
                                   {{"transpose_a", false}, {"transpose_b", true}});
        auto pref_1_view_Reshape_2 = makeOP<opset1::Reshape>({pref_9_MatMul, {0, 0, 2, 2}}, {{"special_zero", true}});
        auto pref_1_transpose_Transpose_2 = makeOP<opset1::Transpose>({pref_1_view_Reshape_2, {0, 2, 1, 3}});
        auto pref_1_cat_Concat_3 = makeOP<opset1::Concat>({Gather_18649, pref_1_transpose_Transpose_2}, {{"axis", -2}});
        auto pref_1_unsqueeze_Unsqueeze_3 = makeOP<opset1::Unsqueeze>({pref_1_cat_Concat_3, 2});
        auto pref_1_expand_Broadcast_1 =
            makeOP<opset3::Broadcast>({pref_1_unsqueeze_Unsqueeze_3, pref_4_ListConstruct_2},
                                      {{"mode", "bidirectional"}});
        auto pref_1_reshape_Reshape_1 =
            makeOP<opset1::Reshape>({pref_1_expand_Broadcast_1, {0, 4, -1, 2}}, {{"special_zero", true}});
        auto Constant_16160 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {1.000000f});
        auto pref_6_unsqueeze_Unsqueeze = makeOP<opset1::Unsqueeze>({attention_mask, 1});
        auto pref_6_unsqueeze_Unsqueeze_1 = makeOP<opset1::Unsqueeze>({pref_6_unsqueeze_Unsqueeze, 2});
        auto ShapeOf_16779 = makeOP<opset3::ShapeOf>({attention_mask}, {{"output_type", "i64"}});
        auto Gather_16782 = makeOP<opset8::Gather>({ShapeOf_16779, {1}, 0}, {{"batch_dims", 0}});
        auto pref_5_ListConstruct_1 =
            makeOP<opset1::Concat>({Gather_16778, {1l}, Reshape_16764, Gather_16782}, {{"axis", 0}});
        auto pref_6_expand_Broadcast = makeOP<opset3::Broadcast>({pref_6_unsqueeze_Unsqueeze_1, pref_5_ListConstruct_1},
                                                                 {{"mode", "bidirectional"}});
        auto pref_6_to_Convert_1 = makeOP<opset1::Convert>({pref_6_expand_Broadcast}, {{"destination_type", "f32"}});
        auto Constant_16159 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {1.000000f});
        auto pref_6_rsub_Multiply =
            makeOP<opset1::Multiply>({pref_6_to_Convert_1, Constant_16159}, {{"auto_broadcast", "numpy"}});
        auto pref_6_rsub_Subtract =
            makeOP<opset1::Subtract>({Constant_16160, pref_6_rsub_Multiply}, {{"auto_broadcast", "numpy"}});
        auto pref_6_to_Convert_2 = makeOP<opset1::Convert>({pref_6_rsub_Subtract}, {{"destination_type", "boolean"}});
        auto pref_6_masked_fill_Select = makeOP<opset1::Select>({pref_6_to_Convert_2, -FLT_MAX, pref_6_rsub_Subtract},
                                                                {{"auto_broadcast", "numpy"}});
        auto pref_6_to_Convert_4 =
            makeOP<opset1::Convert>({pref_6_masked_fill_Select}, {{"destination_type", "boolean"}});
        auto pref_6_add_Add = makeOP<opset1::Add>({Gather_16756, Gather_16770}, {{"auto_broadcast", "numpy"}});
        auto pref_6_sub_Subtract =
            makeOP<opset1::Subtract>({pref_6_add_Add, Gather_16756}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze_124 = makeOP<opset1::Unsqueeze>({pref_6_sub_Subtract, 0});
        auto pref_5_ListConstruct_2 = makeOP<opset1::Concat>({Reshape_16764, Unsqueeze_124}, {{"axis", 0}});
        auto pref_6_zeros_Broadcast =
            makeOP<opset3::Broadcast>({0.000000f, pref_5_ListConstruct_2}, {{"mode", "numpy"}});
        auto pref_6_arange_Range = makeOP<opset4::Range>({0, Gather_16756, 1}, {{"output_type", "f32"}});
        auto pref_6_arange_ConvertLike = makeOP<opset1::Convert>({pref_6_arange_Range}, {{"destination_type", "i64"}});
        auto pref_6_add_Add_1 = makeOP<opset1::Add>({pref_6_arange_ConvertLike, {1l}}, {{"auto_broadcast", "numpy"}});
        auto pref_6_view_Reshape_1 = makeOP<opset1::Reshape>({pref_6_add_Add_1, {0, 1}}, {{"special_zero", true}});
        auto pref_6_lt_Less =
            makeOP<opset1::Less>({pref_6_arange_ConvertLike, pref_6_view_Reshape_1}, {{"auto_broadcast", "numpy"}});
        auto pref_5_ListConstruct_3 = makeOP<opset3::Broadcast>({Reshape_16764, {2}}, {{"mode", "numpy"}});
        auto pref_6_full_Broadcast = makeOP<opset3::Broadcast>({-FLT_MAX, pref_5_ListConstruct_3}, {{"mode", "numpy"}});
        auto pref_6_masked_fill__Select =
            makeOP<opset1::Select>({pref_6_lt_Less, 0.000000f, pref_6_full_Broadcast}, {{"auto_broadcast", "numpy"}});
        auto pref_6_cat_Concat =
            makeOP<opset1::Concat>({pref_6_zeros_Broadcast, pref_6_masked_fill__Select}, {{"axis", -1}});
        auto pref_6_unsqueeze_Unsqueeze_2 = makeOP<opset1::Unsqueeze>({pref_6_cat_Concat, 0});
        auto pref_6_unsqueeze_Unsqueeze_3 = makeOP<opset1::Unsqueeze>({pref_6_unsqueeze_Unsqueeze_2, 1});
        auto pref_6_add_Add_2 = makeOP<opset1::Add>({Reshape_16764, Unsqueeze_124}, {{"auto_broadcast", "numpy"}});
        auto pref_5_ListConstruct_5 =
            makeOP<opset1::Concat>({Gather_16778, {1l}, Reshape_16764, pref_6_add_Add_2}, {{"axis", 0}});
        auto pref_6_expand_Broadcast_1 =
            makeOP<opset3::Broadcast>({pref_6_unsqueeze_Unsqueeze_3, pref_5_ListConstruct_5},
                                      {{"mode", "bidirectional"}});
        auto pref_6_masked_fill_Select_1 =
            makeOP<opset1::Select>({pref_6_to_Convert_4, -FLT_MAX, pref_6_expand_Broadcast_1},
                                   {{"auto_broadcast", "numpy"}});
        auto sdpa = makeOP<v13::ScaledDotProductAttention>(
            {pref_1_add_Add, pref_1_reshape_Reshape, pref_1_reshape_Reshape_1, pref_6_masked_fill_Select_1},
            {{"causal", false}});

        auto res = makeOP<v0::Result>({sdpa});

        ParameterVector params{beam_idx, position_ids, attention_mask, inputs_embeds};
        model = std::make_shared<ov::Model>(OutputVector{res}, params);

        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }

    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto inputs_embeds = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN}, "inputs_embeds");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});

        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               inputs_embeds,
                               position_ids};

        auto Constant_16156 =
            makeConst(element::f32,
                      ov::Shape({1, 1, 8}),
                      {1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f});
        auto Constant_16155 = makeConst(element::f32, ov::Shape({1, 1, 1}), {1.000000f});
        auto Constant_16153 = makeConst(element::f32, ov::Shape({1, 1, 1}), {2.000000f});
        auto unsqueezed_inputs_embeds = makeOP<opset1::Unsqueeze>({inputs_embeds, 1});
        auto pref_7_pow_Power =
            makeOP<opset1::Power>({unsqueezed_inputs_embeds, Constant_16153}, {{"auto_broadcast", "numpy"}});
        auto pref_7_mean_ReduceMean = makeOP<opset1::ReduceMean>({pref_7_pow_Power, {-1}}, {{"keep_dims", true}});
        auto Constant_16154 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000001f});
        auto pref_7_add_Add =
            makeOP<opset1::Add>({pref_7_mean_ReduceMean, Constant_16154}, {{"auto_broadcast", "numpy"}});
        auto pref_7_rsqrt_Sqrt = makeOP<opset1::Sqrt>({pref_7_add_Add});
        auto pref_7_rsqrt_Divide = makeOP<opset1::Divide>({Constant_16155, pref_7_rsqrt_Sqrt},
                                                          {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto pref_7_mul_Multiply =
            makeOP<opset1::Multiply>({unsqueezed_inputs_embeds, pref_7_rsqrt_Divide}, {{"auto_broadcast", "numpy"}});
        auto pref_7_mul_Multiply_1 =
            makeOP<opset1::Multiply>({Constant_16156, pref_7_mul_Multiply}, {{"auto_broadcast", "numpy"}});
        auto self_model_model_layers_0_self_attn_q_proj_weight = makeConst(element::f32, ov::Shape({8, 8}), MOCK_VALUE);
        auto __module_model_model_layers_0_self_attn_q_proj_aten_linear_MatMul =
            makeOP<opset1::MatMul>({pref_7_mul_Multiply_1, self_model_model_layers_0_self_attn_q_proj_weight},
                                   {{"transpose_a", false}, {"transpose_b", true}});
        auto pref_1_view_Reshape =
            makeOP<opset1::Reshape>({__module_model_model_layers_0_self_attn_q_proj_aten_linear_MatMul, {0, 0, 4, 2}},
                                    {{"special_zero", true}});
        auto pref_1_transpose_Transpose = makeOP<opset1::Transpose>({pref_1_view_Reshape, {0, 2, 1, 3}});
        auto self_model_model_layers_0_self_attn_rotary_emb_cos_cached =
            makeConst(element::f32, ov::Shape({32768, 2}), MOCK_VALUE);
        auto ShapeOf_16753 = makeOP<opset3::ShapeOf>({pref_7_mul_Multiply_1}, {{"output_type", "i64"}});
        auto Gather_16756 = makeOP<opset8::Gather>({ShapeOf_16753, 1, 0}, {{"batch_dims", 0}});
        auto Reshape_16764 = makeOP<opset1::Reshape>({Gather_16756, {-1}}, {{"special_zero", false}});
        auto ShapeOf_52004 = makeOP<opset3::ShapeOf>({unsqueezed_inputs_embeds}, {{"output_type", "i64"}});
        auto Gather_52005 = makeOP<opset8::Gather>({ShapeOf_52004, 1, 0}, {{"batch_dims", 0}});
        auto Convert_52006 = makeOP<opset1::Convert>({Gather_52005}, {{"destination_type", "i32"}});
        auto Subtract_52007 = makeOP<opset1::Subtract>({max_context_len, Convert_52006}, {{"auto_broadcast", "numpy"}});
        auto Convert_52008 = makeOP<opset1::Convert>({Subtract_52007}, {{"destination_type", "i64"}});
        auto Reshape_16772 = makeOP<opset1::Reshape>({Convert_52008, {-1}}, {{"special_zero", false}});
        auto pref_1_add__Add = makeOP<opset1::Add>({Reshape_16764, Reshape_16772}, {{"auto_broadcast", "numpy"}});
        auto pref_2_slice_Slice = makeOP<opset8::Slice>(
            {self_model_model_layers_0_self_attn_rotary_emb_cos_cached, {0}, pref_1_add__Add, {1}, {0}});
        auto Unsqueeze_51575 = makeOP<opset1::Unsqueeze>({position_ids, 1});
        auto pref_6_view_Reshape = makeOP<opset1::Reshape>({Unsqueeze_51575, {0, 0}}, {{"special_zero", true}});
        auto pref_1_index_Convert = makeOP<opset1::Convert>({pref_6_view_Reshape}, {{"destination_type", "i32"}});
        auto pref_1_index_Gather =
            makeOP<opset8::Gather>({pref_2_slice_Slice, pref_1_index_Convert, 0}, {{"batch_dims", 0}});
        auto pref_1_unsqueeze_Unsqueeze = makeOP<opset1::Unsqueeze>({pref_1_index_Gather, 1});
        auto pref_1_mul_Multiply = makeOP<opset1::Multiply>({pref_1_transpose_Transpose, pref_1_unsqueeze_Unsqueeze},
                                                            {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice = makeOP<opset8::Slice>({pref_1_transpose_Transpose, {1}, {LLONG_MAX}, {1}, {3}});
        auto Constant_16157 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto pref_1_neg_Multiply =
            makeOP<opset1::Multiply>({pref_1_slice_Slice, Constant_16157}, {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice_1 = makeOP<opset8::Slice>({pref_1_transpose_Transpose, {0}, {1}, {1}, {3}});
        auto pref_1_cat_Concat = makeOP<opset1::Concat>({pref_1_neg_Multiply, pref_1_slice_Slice_1}, {{"axis", -1}});
        auto self_model_model_layers_0_self_attn_rotary_emb_sin_cached =
            makeConst(element::f32, ov::Shape({32768, 2}), MOCK_VALUE);
        auto pref_2_slice_Slice_1 = makeOP<opset8::Slice>(
            {self_model_model_layers_0_self_attn_rotary_emb_sin_cached, {0}, pref_1_add__Add, {1}, {0}});
        auto pref_1_index_Gather_1 =
            makeOP<opset8::Gather>({pref_2_slice_Slice_1, pref_1_index_Convert, 0}, {{"batch_dims", 0}});
        auto pref_1_unsqueeze_Unsqueeze_1 = makeOP<opset1::Unsqueeze>({pref_1_index_Gather_1, 1});
        auto pref_1_mul_Multiply_1 =
            makeOP<opset1::Multiply>({pref_1_cat_Concat, pref_1_unsqueeze_Unsqueeze_1}, {{"auto_broadcast", "numpy"}});
        auto pref_1_add_Add =
            makeOP<opset1::Add>({pref_1_mul_Multiply, pref_1_mul_Multiply_1}, {{"auto_broadcast", "numpy"}});
        auto Transpose_51951 = makeOP<opset1::Transpose>({pref_1_add_Add, {0, 2, 1, 3}});
        auto Reshape_51953 = makeOP<opset1::Reshape>({Transpose_51951, {0, -1}}, {{"special_zero", true}});
        auto pref_8_weight = makeConst(element::f32, ov::Shape({4, 8}), MOCK_VALUE);
        auto pref_3_linear_MatMul = makeOP<opset1::MatMul>({pref_7_mul_Multiply_1, pref_8_weight},
                                                           {{"transpose_a", false}, {"transpose_b", true}});
        auto pref_1_view_Reshape_1 =
            makeOP<opset1::Reshape>({pref_3_linear_MatMul, {0, 0, 2, 2}}, {{"special_zero", true}});
        auto pref_1_transpose_Transpose_1 = makeOP<opset1::Transpose>({pref_1_view_Reshape_1, {0, 2, 1, 3}});
        auto pref_1_mul_Multiply_2 =
            makeOP<opset1::Multiply>({pref_1_transpose_Transpose_1, pref_1_unsqueeze_Unsqueeze},
                                     {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice_2 = makeOP<opset8::Slice>({pref_1_transpose_Transpose_1, {1}, {LLONG_MAX}, {1}, {3}});
        auto Constant_16158 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto pref_1_neg_Multiply_1 =
            makeOP<opset1::Multiply>({pref_1_slice_Slice_2, Constant_16158}, {{"auto_broadcast", "numpy"}});
        auto pref_1_slice_Slice_3 = makeOP<opset8::Slice>({pref_1_transpose_Transpose_1, {0}, {1}, {1}, {3}});
        auto pref_1_cat_Concat_1 =
            makeOP<opset1::Concat>({pref_1_neg_Multiply_1, pref_1_slice_Slice_3}, {{"axis", -1}});
        auto pref_1_mul_Multiply_3 = makeOP<opset1::Multiply>({pref_1_cat_Concat_1, pref_1_unsqueeze_Unsqueeze_1},
                                                              {{"auto_broadcast", "numpy"}});
        auto pref_1_add_Add_1 =
            makeOP<opset1::Add>({pref_1_mul_Multiply_2, pref_1_mul_Multiply_3}, {{"auto_broadcast", "numpy"}});
        auto Transpose_51954 = makeOP<opset1::Transpose>({pref_1_add_Add_1, {0, 2, 1, 3}});
        auto Reshape_51957 = makeOP<opset1::Reshape>({Transpose_51954, {0, -1}}, {{"special_zero", true}});
        auto self_model_model_layers_0_self_attn_v_proj_weight = makeConst(element::f32, ov::Shape({4, 8}), MOCK_VALUE);
        auto pref_9_MatMul =
            makeOP<opset1::MatMul>({pref_7_mul_Multiply_1, self_model_model_layers_0_self_attn_v_proj_weight},
                                   {{"transpose_a", false}, {"transpose_b", true}});
        auto pref_1_view_Reshape_2 = makeOP<opset1::Reshape>({pref_9_MatMul, {0, 0, 2, 2}}, {{"special_zero", true}});
        auto pref_1_transpose_Transpose_2 = makeOP<opset1::Transpose>({pref_1_view_Reshape_2, {0, 2, 1, 3}});
        auto Transpose_51955 = makeOP<opset1::Transpose>({pref_1_transpose_Transpose_2, {0, 2, 1, 3}});
        auto Reshape_51959 = makeOP<opset1::Reshape>({Transpose_51955, {0, -1}}, {{"special_zero", true}});

        auto c1 = makeConst(element::f32, {}, {0.707107f});
        auto c2 = makeConst(element::i32, {}, {0});
        // an empty Constant needs to be created in a usual way, not using makeConst()
        auto c3 = v0::Constant::create(element::f32, {0}, {});
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto PagedAttentionExtension_51962 = std::make_shared<ov::op::PagedAttentionExtension>(
            ov::OutputVector{Reshape_51953,
                             Reshape_51957,
                             Reshape_51959,
                             key_cache_0,
                             value_cache_0,
                             past_lens,
                             subsequence_begins,
                             block_indices,
                             block_indices_begins,
                             c1,
                             c2,
                             c3,
                             max_context_len,
                             score_aggregation_window,
                             rotated_block_indices,
                             rotation_deltas,
                             rotation_trig_lut,
                             xattention_threshold,
                             xattention_block_size,
                             xattention_stride,
                             sinks,
                             adaptive_rkv_start_size,
                             adaptive_rkv_evictable_sizes,
                             adaptive_rkv_diversity_block_set_indices,
                             adaptive_rkv_diversity_block_set_indices_begins,
                             token_type_ids,
                             qq_bias,
                             qq_bias_begins,
                             v0::Constant::create(element::f32, Shape{0}, {})});
        auto ShapeOf_51965 = makeOP<opset3::ShapeOf>({Transpose_51955}, {{"output_type", "i64"}});
        auto Gather_51966 = makeOP<opset8::Gather>({ShapeOf_51965, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze_51971 = makeOP<opset1::Unsqueeze>({Gather_51966, 0});
        auto Concat_51972 = makeOP<opset1::Concat>({{0l}, {1l}, {-1l}, Unsqueeze_51971}, {{"axis", 0}});
        auto Reshape_51973 =
            makeOP<opset1::Reshape>({PagedAttentionExtension_51962->output(0), Concat_51972}, {{"special_zero", true}});
        auto pref_1_scaled_dot_product_attention_ScaledDotProductAttention =
            makeOP<opset1::Transpose>({Reshape_51973, {0, 2, 1, 3}});

        auto res = std::make_shared<v0::Result>(pref_1_scaled_dot_product_attention_ScaledDotProductAttention);
        model_ref = std::make_shared<ov::Model>(ResultVector{res}, params);

        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

// todo: split the code to functional blocks as for Qwen-7b model
TEST_F(SDPAToPATest, SDPAToPA_Phi3_mini_4k_instruct) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{beam_idx, position_ids, attention_mask, input_ids};

        auto ShapeOf = makeOP<opset3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto Gather = makeOP<opset8::Gather>({ShapeOf, {0}, 0}, {{"batch_dims", 0}});
        auto Concat = makeOP<opset1::Concat>({Gather, {32ll}, {0ll}, {96ll}}, {{"axis", 0}});
        auto Broadcast = makeOP<opset3::Broadcast>({0.000000f, Concat}, {{"mode", "numpy"}});

        auto Constant7 = makeConst(element::f32, ov::Shape({1, 1, 3072}), MOCK_VALUE);
        auto Constant8 = makeConst(element::u8, ov::Shape({WEIGHTS, 3072}), MOCK_VALUE);
        auto Convert = makeOP<opset1::Convert>({Constant8}, {{"destination_type", "f16"}});
        auto Constant9 = makeConst(element::u8, ov::Shape({WEIGHTS, 1}), MOCK_VALUE);
        auto Convert1 = makeOP<opset1::Convert>({Constant9}, {{"destination_type", "f16"}});
        auto Subtract = makeOP<opset1::Subtract>({Convert, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Constant10 = makeConst(element::f16, ov::Shape({WEIGHTS, 1}), MOCK_VALUE);
        auto Multiply = makeOP<opset1::Multiply>({Subtract, Constant10}, {{"auto_broadcast", "numpy"}});
        auto Convert2 = makeOP<opset1::Convert>({Multiply}, {{"destination_type", "f32"}});
        auto Convert3 = makeOP<opset1::Convert>({input_ids}, {{"destination_type", "i32"}});
        auto Gather2 = makeOP<opset8::Gather>({Convert2, Convert3, 0}, {{"batch_dims", 0}});
        auto Constant12 = makeConst(element::f32, ov::Shape({1, 1, 3072}), MOCK_VALUE);
        auto Constant13 = makeConst(element::f32, ov::Shape({1, 1, 1}), {1.000000f});
        auto Constant14 = makeConst(element::f32, ov::Shape({1, 1, 1}), {2.000000f});
        auto Power = makeOP<opset1::Power>({Gather2, Constant14}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean = makeOP<opset1::ReduceMean>({Power, {-1}}, {{"keep_dims", true}});
        auto Constant16 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000010f});
        auto Add = makeOP<opset1::Add>({ReduceMean, Constant16}, {{"auto_broadcast", "numpy"}});
        auto Sqrt = makeOP<opset1::Sqrt>({Add});
        auto Divide = makeOP<opset1::Divide>({Constant13, Sqrt}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply1 = makeOP<opset1::Multiply>({Gather2, Divide}, {{"auto_broadcast", "numpy"}});
        auto Multiply2 = makeOP<opset1::Multiply>({Constant12, Multiply1}, {{"auto_broadcast", "numpy"}});
        auto Constant17 = makeConst(element::u8, ov::Shape({9216, 3072}), MOCK_VALUE);
        auto Convert4 = makeOP<opset1::Convert>({Constant17}, {{"destination_type", "f16"}});
        auto Constant18 = makeConst(element::u8, ov::Shape({9216, 1}), MOCK_VALUE);
        auto Convert5 = makeOP<opset1::Convert>({Constant18}, {{"destination_type", "f16"}});
        auto Subtract1 = makeOP<opset1::Subtract>({Convert4, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Constant19 = makeConst(element::f16, ov::Shape({9216, 1}), MOCK_VALUE);
        auto Multiply3 = makeOP<opset1::Multiply>({Subtract1, Constant19}, {{"auto_broadcast", "numpy"}});
        auto Convert6 = makeOP<opset1::Convert>({Multiply3}, {{"destination_type", "f32"}});
        auto MatMul = makeOP<opset1::MatMul>({Multiply2, Convert6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Slice = makeOP<opset8::Slice>({MatMul, {0}, {3072}, {1}, {2}});
        auto Reshape = makeOP<opset1::Reshape>({Slice, {0, 0, 32, 96}}, {{"special_zero", true}});
        auto Transpose = makeOP<opset1::Transpose>({Reshape, {0, 2, 1, 3}});
        auto Constant26 = makeConst(element::f32, ov::Shape({1, 48, 1}), MOCK_VALUE);
        auto Concat1 = makeOP<opset1::Concat>({Gather, {1ll}, {1ll}}, {{"axis", 0}});
        auto Broadcast1 = makeOP<opset3::Broadcast>({Constant26, Concat1}, {{"mode", "bidirectional"}});
        auto Reshape1 = makeOP<opset1::Reshape>({position_ids, {0, 0}}, {{"special_zero", true}});
        auto Unsqueeze = makeOP<opset1::Unsqueeze>({Reshape1, 1});
        auto Convert7 = makeOP<opset1::Convert>({Unsqueeze}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<opset1::MatMul>({Broadcast1, Convert7}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose1 = makeOP<opset1::Transpose>({MatMul1, {0, 2, 1}});
        auto Concat2 = makeOP<opset1::Concat>({Transpose1, Transpose1}, {{"axis", -1}});

        auto Cos = makeOP<opset1::Cos>({Concat2});
        auto Sin = makeOP<opset1::Sin>({Concat2});

        auto Unsqueeze1 = makeOP<opset1::Unsqueeze>({Cos, 1});
        auto Multiply4 = makeOP<opset1::Multiply>({Transpose, Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Slice1 = makeOP<opset8::Slice>({Transpose, {48}, {LLONG_MAX}, {1}, {3}});
        auto Constant36 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto Multiply5 = makeOP<opset1::Multiply>({Slice1, Constant36}, {{"auto_broadcast", "numpy"}});
        auto Slice2 = makeOP<opset8::Slice>({Transpose, {0}, {48}, {1}, {3}});
        auto Concat3 = makeOP<opset1::Concat>({Multiply5, Slice2}, {{"axis", -1}});
        auto Unsqueeze2 = makeOP<opset1::Unsqueeze>({Sin, 1});
        auto Multiply6 = makeOP<opset1::Multiply>({Concat3, Unsqueeze2}, {{"auto_broadcast", "numpy"}});

        auto Q = makeOP<opset1::Add>({Multiply4, Multiply6}, {{"auto_broadcast", "numpy"}});

        auto ReadValue1 = makeOP<opset6::ReadValue>(
            {Broadcast},
            {{"variable_id", "varid_2"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 32, DYN, 96}}});
        auto Gather3 = makeOP<opset8::Gather>({ReadValue1, beam_idx, 0}, {{"batch_dims", 0}});
        auto Slice3 = makeOP<opset8::Slice>({MatMul, {3072}, {6144}, {1}, {2}});
        auto Reshape2 = makeOP<opset1::Reshape>({Slice3, {0, 0, 32, 96}}, {{"special_zero", true}});
        auto Transpose2 = makeOP<opset1::Transpose>({Reshape2, {0, 2, 1, 3}});
        auto Multiply7 = makeOP<opset1::Multiply>({Transpose2, Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Slice4 = makeOP<opset8::Slice>({Transpose2, {48}, {LLONG_MAX}, {1}, {3}});
        auto Constant49 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto Multiply8 = makeOP<opset1::Multiply>({Slice4, Constant49}, {{"auto_broadcast", "numpy"}});
        auto Slice5 = makeOP<opset8::Slice>({Transpose2, {0}, {48}, {1}, {3}});
        auto Concat4 = makeOP<opset1::Concat>({Multiply8, Slice5}, {{"axis", -1}});
        auto Multiply9 = makeOP<opset1::Multiply>({Concat4, Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Add2 = makeOP<opset1::Add>({Multiply7, Multiply9}, {{"auto_broadcast", "numpy"}});
        auto K = makeOP<opset1::Concat>({Gather3, Add2}, {{"axis", -2}});
        auto ReadValue2 = makeOP<opset6::ReadValue>(
            {Broadcast},
            {{"variable_id", "varid_3"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 32, DYN, 96}}});
        auto Gather4 = makeOP<opset8::Gather>({ReadValue2, beam_idx, 0}, {{"batch_dims", 0}});
        auto Slice6 = makeOP<opset8::Slice>({MatMul, {6144}, {LLONG_MAX}, {1}, {2}});
        auto Reshape3 = makeOP<opset1::Reshape>({Slice6, {0, 0, 32, 96}}, {{"special_zero", true}});
        auto Transpose3 = makeOP<opset1::Transpose>({Reshape3, {0, 2, 1, 3}});
        auto V = makeOP<opset1::Concat>({Gather4, Transpose3}, {{"axis", -2}});
        auto Constant59 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {1.000000f});
        auto Unsqueeze3 = makeOP<opset1::Unsqueeze>({attention_mask, 1});
        auto Unsqueeze4 = makeOP<opset1::Unsqueeze>({Unsqueeze3, 2});
        auto Gather5 = makeOP<opset8::Gather>({ShapeOf, 1, 0}, {{"batch_dims", 0}});
        auto Reshape4 = makeOP<opset1::Reshape>({Gather5, {-1}}, {{"special_zero", false}});
        auto ShapeOf1 = makeOP<opset3::ShapeOf>({attention_mask}, {{"output_type", "i64"}});
        auto Gather6 = makeOP<opset8::Gather>({ShapeOf1, {1}, 0}, {{"batch_dims", 0}});
        auto Concat7 = makeOP<opset1::Concat>({Gather, {1ll}, Reshape4, Gather6}, {{"axis", 0}});
        auto Broadcast2 = makeOP<opset3::Broadcast>({Unsqueeze4, Concat7}, {{"mode", "bidirectional"}});
        auto Convert8 = makeOP<opset1::Convert>({Broadcast2}, {{"destination_type", "f32"}});
        auto Constant67 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {1.000000f});
        auto Multiply10 = makeOP<opset1::Multiply>({Convert8, Constant67}, {{"auto_broadcast", "numpy"}});
        auto Subtract2 = makeOP<opset1::Subtract>({Constant59, Multiply10}, {{"auto_broadcast", "numpy"}});
        auto Convert9 = makeOP<opset1::Convert>({Subtract2}, {{"destination_type", "boolean"}});
        auto Select = makeOP<opset1::Select>({Convert9, -FLT_MAX, Subtract2}, {{"auto_broadcast", "numpy"}});
        auto Convert10 = makeOP<opset1::Convert>({Select}, {{"destination_type", "boolean"}});
        auto Constant69 = makeConst(element::i64, ov::Shape({1, 1}), {1});
        auto ShapeOf2 = makeOP<opset3::ShapeOf>({Gather3}, {{"output_type", "i64"}});
        auto Gather7 = makeOP<opset8::Gather>({ShapeOf2, 2, 0}, {{"batch_dims", 0}});
        auto Add3 = makeOP<opset1::Add>({Gather5, Gather7}, {{"auto_broadcast", "numpy"}});
        auto Subtract3 = makeOP<opset1::Subtract>({Add3, Gather5}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze5 = makeOP<opset1::Unsqueeze>({Subtract3, 0});
        auto Concat8 = makeOP<opset1::Concat>({Reshape4, Unsqueeze5}, {{"axis", 0}});
        auto Broadcast3 = makeOP<opset3::Broadcast>({0.000000f, Concat8}, {{"mode", "numpy"}});
        auto ShapeOf3 = makeOP<opset3::ShapeOf>({Broadcast3}, {{"output_type", "i32"}});
        auto Gather8 = makeOP<opset8::Gather>({ShapeOf3, 1, 0}, {{"batch_dims", 0}});
        auto Convert11 = makeOP<opset1::Convert>({Gather5}, {{"destination_type", "i32"}});
        auto Add4 = makeOP<opset1::Add>({Gather8, Convert11}, {{"auto_broadcast", "numpy"}});
        auto Range = makeOP<opset4::Range>({0, Add4, 1}, {{"output_type", "i32"}});
        auto Unsqueeze6 = makeOP<opset1::Unsqueeze>({Range, 0});
        auto Add5 = makeOP<opset1::Add>({Subtract3, -2046ll}, {{"auto_broadcast", "numpy"}});
        auto Convert12 = makeOP<opset1::Convert>({Add5}, {{"destination_type", "i32"}});
        auto Add6 = makeOP<opset1::Add>({Convert11, Convert12}, {{"auto_broadcast", "numpy"}});
        auto Range1 = makeOP<opset4::Range>({Convert12, Add6, 1}, {{"output_type", "i32"}});
        auto Unsqueeze7 = makeOP<opset1::Unsqueeze>({Range1, 1});
        auto GreaterEqual = makeOP<opset1::GreaterEqual>({Unsqueeze6, Unsqueeze7}, {{"auto_broadcast", "numpy"}});
        auto Range2 = makeOP<opset4::Range>({0, Gather5, 1}, {{"output_type", "f32"}});
        auto Convert13 = makeOP<opset1::Convert>({Range2}, {{"destination_type", "i64"}});
        auto Add7 = makeOP<opset1::Add>({Convert13, {1ll}}, {{"auto_broadcast", "numpy"}});
        auto Reshape5 = makeOP<opset1::Reshape>({Add7, {0, 1}}, {{"special_zero", true}});
        auto Less = makeOP<opset1::Less>({Convert13, Reshape5}, {{"auto_broadcast", "numpy"}});
        auto Broadcast4 = makeOP<opset3::Broadcast>({Reshape4, {2}}, {{"mode", "numpy"}});
        auto Broadcast5 = makeOP<opset3::Broadcast>({-FLT_MAX, Broadcast4}, {{"mode", "numpy"}});
        auto Select1 = makeOP<opset1::Select>({Less, 0.000000f, Broadcast5}, {{"auto_broadcast", "numpy"}});
        auto Concat9 = makeOP<opset1::Concat>({Broadcast3, Select1}, {{"axis", -1}});
        auto ShapeOf4 = makeOP<opset3::ShapeOf>({Concat9}, {{"output_type", "i32"}});
        auto Broadcast6 = makeOP<opset3::Broadcast>({1ll, ShapeOf4}, {{"mode", "numpy"}});
        auto Select2 = makeOP<opset1::Select>({GreaterEqual, Broadcast6, 0ll}, {{"auto_broadcast", "numpy"}});
        auto Subtract4 = makeOP<opset1::Subtract>({Constant69, Select2}, {{"auto_broadcast", "numpy"}});
        auto Convert14 = makeOP<opset1::Convert>({Subtract4}, {{"destination_type", "boolean"}});
        auto Select3 = makeOP<opset1::Select>({Convert14, -FLT_MAX, Concat9}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze8 = makeOP<opset1::Unsqueeze>({Select3, 0});
        auto Unsqueeze9 = makeOP<opset1::Unsqueeze>({Unsqueeze8, 1});
        auto Add8 = makeOP<opset1::Add>({Reshape4, Unsqueeze5}, {{"auto_broadcast", "numpy"}});
        auto Concat10 = makeOP<opset1::Concat>({Gather, {1ll}, Reshape4, Add8}, {{"axis", 0}});
        auto Broadcast7 = makeOP<opset3::Broadcast>({Unsqueeze9, Concat10}, {{"mode", "bidirectional"}});
        auto Select4 = makeOP<opset1::Select>({Convert10, -FLT_MAX, Broadcast7}, {{"auto_broadcast", "numpy"}});
        auto Reshape6 = makeOP<opset1::Reshape>({Gather7, {-1}}, {{"special_zero", false}});
        auto Add9 = makeOP<opset1::Add>({Reshape6, Reshape4}, {{"auto_broadcast", "numpy"}});
        auto attn_mask = makeOP<opset8::Slice>({Select4, {0}, Add9, {1}, {3}});
        auto ScaledDotProductAttention =
            makeOP<v13::ScaledDotProductAttention>({Q, K, V, attn_mask}, {{"causal", false}});
        auto res = make_shared<v0::Result>(ScaledDotProductAttention);
        model = std::make_shared<ov::Model>(OutputVector{res}, params);

        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto inputs_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "inputs_ids");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});

        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               inputs_ids,
                               position_ids};

        auto Constant = makeConst(element::f32, ov::Shape({1, 1, 3072}), MOCK_VALUE);
        auto Constant1 = makeConst(element::u8, ov::Shape({WEIGHTS, 3072}), MOCK_VALUE);
        auto Convert = makeOP<opset1::Convert>({Constant1}, {{"destination_type", "f16"}});
        auto Constant2 = makeConst(element::u8, ov::Shape({WEIGHTS, 1}), MOCK_VALUE);
        auto Convert1 = makeOP<opset1::Convert>({Constant2}, {{"destination_type", "f16"}});
        auto Subtract = makeOP<opset1::Subtract>({Convert, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Constant3 = makeConst(element::f16, ov::Shape({WEIGHTS, 1}), MOCK_VALUE);
        auto Multiply = makeOP<opset1::Multiply>({Subtract, Constant3}, {{"auto_broadcast", "numpy"}});
        auto Convert2 = makeOP<opset1::Convert>({Multiply}, {{"destination_type", "f32"}});
        auto Unsqueeze = makeOP<opset1::Unsqueeze>({inputs_ids, 1});
        auto Convert3 = makeOP<opset1::Convert>({Unsqueeze}, {{"destination_type", "i32"}});
        auto Gather = makeOP<opset8::Gather>({Convert2, Convert3, 0}, {{"batch_dims", 0}});
        auto Constant6 = makeConst(element::f32, ov::Shape({1, 1, 1}), {1.000000f});
        auto Constant7 = makeConst(element::f32, ov::Shape({1, 1, 1}), {2.000000f});
        auto Power = makeOP<opset1::Power>({Gather, Constant7}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean = makeOP<opset1::ReduceMean>({Power, {-1}}, {{"keep_dims", true}});
        auto Constant9 = makeConst(element::f32, ov::Shape({1, 1, 1}), {0.000010f});
        auto Add = makeOP<opset1::Add>({ReduceMean, Constant9}, {{"auto_broadcast", "numpy"}});
        auto Sqrt = makeOP<opset1::Sqrt>({Add});
        auto Divide = makeOP<opset1::Divide>({Constant6, Sqrt}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply1 = makeOP<opset1::Multiply>({Gather, Divide}, {{"auto_broadcast", "numpy"}});
        auto Multiply2 = makeOP<opset1::Multiply>({Constant, Multiply1}, {{"auto_broadcast", "numpy"}});
        auto Constant10 = makeConst(element::u8, ov::Shape({9216, 3072}), MOCK_VALUE);
        auto Convert4 = makeOP<opset1::Convert>({Constant10}, {{"destination_type", "f16"}});
        auto Constant11 = makeConst(element::u8, ov::Shape({9216, 1}), MOCK_VALUE);
        auto Convert5 = makeOP<opset1::Convert>({Constant11}, {{"destination_type", "f16"}});
        auto Subtract1 = makeOP<opset1::Subtract>({Convert4, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Constant12 = makeConst(element::f16, ov::Shape({9216, 1}), MOCK_VALUE);
        auto Multiply3 = makeOP<opset1::Multiply>({Subtract1, Constant12}, {{"auto_broadcast", "numpy"}});
        auto Convert6 = makeOP<opset1::Convert>({Multiply3}, {{"destination_type", "f32"}});
        auto MatMul = makeOP<opset1::MatMul>({Multiply2, Convert6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Slice = makeOP<opset8::Slice>({MatMul, {0}, {3072}, {1}, {2}});
        auto Reshape = makeOP<opset1::Reshape>({Slice, {0, 0, 32, 96}}, {{"special_zero", true}});
        auto Transpose = makeOP<opset1::Transpose>({Reshape, {0, 2, 1, 3}});
        auto Constant19 = makeConst(element::f32, ov::Shape({1, 48, 1}), MOCK_VALUE);
        auto ShapeOf = makeOP<opset3::ShapeOf>({Unsqueeze}, {{"output_type", "i64"}});
        auto Gather1 = makeOP<opset8::Gather>({ShapeOf, {0}, 0}, {{"batch_dims", 0}});
        auto Concat = makeOP<opset1::Concat>({Gather1, {1ll}, {1ll}}, {{"axis", 0}});
        auto Broadcast = makeOP<opset3::Broadcast>({Constant19, Concat}, {{"mode", "bidirectional"}});
        auto Unsqueeze1 = makeOP<opset1::Unsqueeze>({position_ids, 1});
        auto Reshape1 = makeOP<opset1::Reshape>({Unsqueeze1, {0, 0}}, {{"special_zero", true}});
        auto Unsqueeze2 = makeOP<opset1::Unsqueeze>({Reshape1, 1});
        auto Convert7 = makeOP<opset1::Convert>({Unsqueeze2}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<opset1::MatMul>({Broadcast, Convert7}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose1 = makeOP<opset1::Transpose>({MatMul1, {0, 2, 1}});
        auto Concat1 = makeOP<opset1::Concat>({Transpose1, Transpose1}, {{"axis", -1}});
        auto Cos = makeOP<opset1::Cos>({Concat1});
        auto Unsqueeze3 = makeOP<opset1::Unsqueeze>({Cos, 1});
        auto Multiply4 = makeOP<opset1::Multiply>({Transpose, Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Slice1 = makeOP<opset8::Slice>({Transpose, {48}, {LLONG_MAX}, {1}, {3}});
        auto Constant33 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto Multiply5 = makeOP<opset1::Multiply>({Slice1, Constant33}, {{"auto_broadcast", "numpy"}});
        auto Slice2 = makeOP<opset8::Slice>({Transpose, {0}, {48}, {1}, {3}});
        auto Concat2 = makeOP<opset1::Concat>({Multiply5, Slice2}, {{"axis", -1}});
        auto Sin = makeOP<opset1::Sin>({Concat1});
        auto Unsqueeze4 = makeOP<opset1::Unsqueeze>({Sin, 1});
        auto Multiply6 = makeOP<opset1::Multiply>({Concat2, Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Add1 = makeOP<opset1::Add>({Multiply4, Multiply6}, {{"auto_broadcast", "numpy"}});
        auto Transpose2 = makeOP<opset1::Transpose>({Add1, {0, 2, 1, 3}});
        auto Q = makeOP<opset1::Reshape>({Transpose2, {0, -1}}, {{"special_zero", true}});

        auto Slice3 = makeOP<opset8::Slice>({MatMul, {3072}, {6144}, {1}, {2}});
        auto Reshape3 = makeOP<opset1::Reshape>({Slice3, {0, 0, 32, 96}}, {{"special_zero", true}});
        auto Transpose3 = makeOP<opset1::Transpose>({Reshape3, {0, 2, 1, 3}});
        auto Multiply7 = makeOP<opset1::Multiply>({Transpose3, Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Slice4 = makeOP<opset8::Slice>({Transpose3, {48}, {LLONG_MAX}, {1}, {3}});
        auto Constant51 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1.000000f});
        auto Multiply8 = makeOP<opset1::Multiply>({Slice4, Constant51}, {{"auto_broadcast", "numpy"}});
        auto Slice5 = makeOP<opset8::Slice>({Transpose3, {0}, {48}, {1}, {3}});
        auto Concat3 = makeOP<opset1::Concat>({Multiply8, Slice5}, {{"axis", -1}});
        auto Multiply9 = makeOP<opset1::Multiply>({Concat3, Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Add2 = makeOP<opset1::Add>({Multiply7, Multiply9}, {{"auto_broadcast", "numpy"}});
        auto Transpose4 = makeOP<opset1::Transpose>({Add2, {0, 2, 1, 3}});
        auto K = makeOP<opset1::Reshape>({Transpose4, {0, -1}}, {{"special_zero", true}});

        auto Slice6 = makeOP<opset8::Slice>({MatMul, {6144}, {LLONG_MAX}, {1}, {2}});
        auto Reshape5 = makeOP<opset1::Reshape>({Slice6, {0, 0, 32, 96}}, {{"special_zero", true}});
        auto Transpose5 = makeOP<opset1::Transpose>({Reshape5, {0, 2, 1, 3}});
        auto Transpose6 = makeOP<opset1::Transpose>({Transpose5, {0, 2, 1, 3}});
        auto V = makeOP<opset1::Reshape>({Transpose6, {0, -1}}, {{"special_zero", true}});

        auto offset = makeOP<opset1::Convert>({-2046}, {{"destination_type", "i32"}});
        auto sliding_window = makeOP<opset1::Subtract>({2, offset}, {{"auto_broadcast", "numpy"}});

        auto scale = v0::Constant::create(element::f32, {}, {0.102062f});
        auto alibi_slopes = v0::Constant::create(element::f32, Shape{0}, {});
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto PagedAttentionExtension = std::make_shared<ov::op::PagedAttentionExtension>(
            OutputVector{Q,
                         K,
                         V,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes,
                         max_context_len,
                         score_aggregation_window,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         sinks,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});
        auto ShapeOf1 = makeOP<opset3::ShapeOf>({Transpose6}, {{"output_type", "i64"}});
        auto Gather2 = makeOP<opset8::Gather>({ShapeOf1, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze5 = makeOP<opset1::Unsqueeze>({Gather2, 0});
        auto Concat4 = makeOP<opset1::Concat>({{0ll}, {1ll}, {-1ll}, Unsqueeze5}, {{"axis", 0}});
        auto Reshape7 =
            makeOP<opset1::Reshape>({PagedAttentionExtension->output(0), Concat4}, {{"special_zero", true}});
        auto Transpose7 = makeOP<opset1::Transpose>({Reshape7, {0, 2, 1, 3}});
        auto result = makeOP<opset1::Result>({Transpose7});

        model_ref = std::make_shared<ov::Model>(result, params);
        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

TEST_F(SDPAToPATest, SDPAToPA_Codegen2) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{beam_idx, position_ids, attention_mask, input_ids};

        auto Constant0 = makeConst(element::f16, ov::Shape({}), {0});
        auto Convert0 = makeOP<opset1::Convert>({Constant0}, {{"destination_type", "f32"}});
        auto ShapeOf0 = makeOP<opset3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<opset8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});
        auto Concat0 = makeOP<opset1::Concat>({Gather0, {16l}, {0l}, {256l}}, {{"axis", 0}});
        auto Broadcast0 = makeOP<opset3::Broadcast>({Convert0, Concat0}, {{"mode", "numpy"}});
        auto ReadValue0 = makeOP<opset6::ReadValue>(
            {Broadcast0},
            {{"variable_id", "var1"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 16, DYN, 256}}});
        auto Gather1 = makeOP<opset8::Gather>({ReadValue0, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant1 = makeConst(element::f16, ov::Shape({51200, 4096}), MOCK_VALUE);
        auto Convert1 = makeOP<opset1::Convert>({Constant1}, {{"destination_type", "f32"}});
        auto Reshape0 = makeOP<opset1::Reshape>({input_ids, {-1, 0}}, {{"special_zero", true}});
        auto Convert2 = makeOP<opset1::Convert>({Reshape0}, {{"destination_type", "i32"}});
        auto Gather2 = makeOP<opset8::Gather>({Convert1, Convert2, 0}, {{"batch_dims", 0}});
        auto MVN0 = makeOP<opset6::MVN>({Gather2, {-1}},
                                        {{"eps", 0.000010}, {"normalize_variance", true}, {"eps_mode", "INSIDE_SQRT"}});
        auto Constant2 = makeConst(element::f16, ov::Shape({1, 1, 4096}), MOCK_VALUE);
        auto Convert3 = makeOP<opset1::Convert>({Constant2}, {{"destination_type", "f32"}});
        auto Multiply0 = makeOP<opset1::Multiply>({MVN0, Convert3}, {{"auto_broadcast", "numpy"}});
        auto Constant3 = makeConst(element::f16, ov::Shape({1, 1, 4096}), MOCK_VALUE);
        auto Convert4 = makeOP<opset1::Convert>({Constant3}, {{"destination_type", "f32"}});
        auto Add0 = makeOP<opset1::Add>({Multiply0, Convert4}, {{"auto_broadcast", "numpy"}});
        auto Constant4 = makeConst(element::f16, ov::Shape({12288, 4096}), MOCK_VALUE);
        auto Convert5 = makeOP<opset1::Convert>({Constant4}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<opset1::MatMul>({Add0, Convert5}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape1 = makeOP<opset1::Reshape>({MatMul0, {0, 0, 4, -1}}, {{"special_zero", true}});
        auto VariadicSplit0 = makeOP<opset1::VariadicSplit>({Reshape1, -1, {1024, 1024, -1}});
        auto Reshape2 =
            makeOP<opset1::Reshape>({VariadicSplit0->output(0), {0, 0, 0, 4, 256}}, {{"special_zero", true}});
        auto Reshape3 = makeOP<opset1::Reshape>({Reshape2, {0, 0, 16, 256}}, {{"special_zero", true}});
        auto Slice0 = makeOP<opset8::Slice>({Reshape3, {0}, {64}, {1}, {3}});
        auto ShapeOf1 = makeOP<opset3::ShapeOf>({VariadicSplit0->output(0)}, {{"output_type", "i64"}});
        auto Gather3 = makeOP<opset8::Gather>({ShapeOf1, 1, 0}, {{"batch_dims", 0}});
        auto Constant5 = makeConst(element::f16, ov::Shape({}), {0});
        auto Convert6 = makeOP<opset1::Convert>({Constant5}, {{"destination_type", "f32"}});
        auto Concat1 = makeOP<opset1::Concat>({Gather0, {16l}, {0l}, {256l}}, {{"axis", 0}});
        auto Broadcast1 = makeOP<opset3::Broadcast>({Convert6, Concat1}, {{"mode", "numpy"}});
        auto ReadValue1 = makeOP<opset6::ReadValue>(
            {Broadcast1},
            {{"variable_id", "var1"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 16, DYN, 256}}});
        auto Gather4 = makeOP<opset8::Gather>({ReadValue1, beam_idx, 0}, {{"batch_dims", 0}});
        auto ShapeOf2 = makeOP<opset3::ShapeOf>({Gather4}, {{"output_type", "i64"}});
        auto Gather5 = makeOP<opset8::Gather>({ShapeOf2, 2, 0}, {{"batch_dims", 0}});
        auto Add1 = makeOP<opset1::Add>({Gather3, Gather5}, {{"auto_broadcast", "numpy"}});
        auto Range0 = makeOP<opset4::Range>({0, Add1, 1}, {{"output_type", "f32"}});
        auto Constant6 = makeConst(element::f16, ov::Shape({1}), {10000});
        auto Convert7 = makeOP<opset1::Convert>({Constant6}, {{"destination_type", "f32"}});
        auto Reshape4 =
            makeOP<opset1::Reshape>({VariadicSplit0->output(2), {0, 0, 0, 4, 256}}, {{"special_zero", true}});
        auto Reshape5 = makeOP<opset1::Reshape>({Reshape4, {0, 0, 16, 256}}, {{"special_zero", true}});
        auto Slice1 = makeOP<opset8::Slice>({Reshape5, {0}, {64}, {1}, {3}});
        auto ShapeOf3 = makeOP<opset3::ShapeOf>({Slice1}, {{"output_type", "i64"}});
        auto Gather6 = makeOP<opset8::Gather>({ShapeOf3, 3, 0}, {{"batch_dims", 0}});
        auto Range1 = makeOP<opset4::Range>({0, Gather6, 2}, {{"output_type", "f32"}});
        auto Convert8 = makeOP<opset1::Convert>({Gather6}, {{"destination_type", "f32"}});
        auto Divide0 = makeOP<opset1::Divide>({Range1, Convert8}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Power0 = makeOP<opset1::Power>({Convert7, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Constant7 = makeConst(element::f16, ov::Shape({1}), {-1});
        auto Convert9 = makeOP<opset1::Convert>({Constant7}, {{"destination_type", "f32"}});
        auto Power1 = makeOP<opset1::Power>({Power0, Convert9}, {{"auto_broadcast", "numpy"}});
        auto Einsum0 = makeOP<opset7::Einsum>({Range0, Power1}, {{"equation", "i,j->ij"}});
        auto Cos0 = makeOP<opset1::Cos>({Einsum0});
        auto Reshape6 = makeOP<opset1::Reshape>({Cos0, {-1, 1}}, {{"special_zero", false}});
        auto Tile0 = makeOP<opset1::Tile>({Reshape6, {1, 2}});
        auto ShapeOf4 = makeOP<opset3::ShapeOf>({Cos0}, {{"output_type", "i64"}});
        auto Gather7 = makeOP<opset8::Gather>({ShapeOf4, {0}, 0}, {{"batch_dims", 0}});
        auto Concat2 = makeOP<opset1::Concat>({Gather7, {-1l}}, {{"axis", 0}});
        auto Reshape7 = makeOP<opset1::Reshape>({Tile0, Concat2}, {{"special_zero", false}});
        auto Unsqueeze0 = makeOP<opset1::Unsqueeze>({Reshape7, 0});
        auto Reshape8 = makeOP<opset1::Reshape>({Gather5, {1}}, {{"special_zero", false}});
        auto Reshape9 = makeOP<opset1::Reshape>({Gather3, {1}}, {{"special_zero", false}});
        auto Add2 = makeOP<opset1::Add>({Reshape9, Reshape8}, {{"auto_broadcast", "numpy"}});
        auto Slice2 = makeOP<opset8::Slice>({Unsqueeze0, Reshape8, Add2, {1}, {1}});
        auto Unsqueeze1 = makeOP<opset1::Unsqueeze>({Slice2, 2});
        auto Multiply1 = makeOP<opset1::Multiply>({Slice0, Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Slice3 = makeOP<opset8::Slice>({Slice0, {1}, {LLONG_MAX}, {2}, {3}});
        auto Convert10 = makeOP<opset1::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply2 = makeOP<opset1::Multiply>({Slice3, Convert10}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze2 = makeOP<opset1::Unsqueeze>({Multiply2, -1});
        auto Slice4 = makeOP<opset8::Slice>({Slice0, {0}, {LLONG_MAX}, {2}, {3}});
        auto Unsqueeze3 = makeOP<opset1::Unsqueeze>({Slice4, -1});
        auto Concat3 = makeOP<opset1::Concat>({Unsqueeze2, Unsqueeze3}, {{"axis", -1}});
        auto Reshape10 = makeOP<opset1::Reshape>({Concat3, {0, 0, 16, 64}}, {{"special_zero", true}});
        auto Sin0 = makeOP<opset1::Sin>({Einsum0});
        auto Reshape11 = makeOP<opset1::Reshape>({Sin0, {-1, 1}}, {{"special_zero", false}});
        auto Tile1 = makeOP<opset1::Tile>({Reshape11, {1, 2}});
        auto Reshape12 = makeOP<opset1::Reshape>({Tile1, Concat2}, {{"special_zero", false}});
        auto Unsqueeze4 = makeOP<opset1::Unsqueeze>({Reshape12, 0});
        auto Slice5 = makeOP<opset8::Slice>({Unsqueeze4, Reshape8, Add2, {1}, {1}});
        auto Unsqueeze5 = makeOP<opset1::Unsqueeze>({Slice5, 2});
        auto Multiply3 = makeOP<opset1::Multiply>({Reshape10, Unsqueeze5}, {{"auto_broadcast", "numpy"}});
        auto Add3 = makeOP<opset1::Add>({Multiply1, Multiply3}, {{"auto_broadcast", "numpy"}});
        auto Slice6 = makeOP<opset8::Slice>({Reshape3, {64}, {LLONG_MAX}, {1}, {3}});
        auto Concat4 = makeOP<opset1::Concat>({Add3, Slice6}, {{"axis", -1}});
        auto Transpose0 = makeOP<opset1::Transpose>({Concat4, {0, 2, 1, 3}});
        auto Multiply4 = makeOP<opset1::Multiply>({Slice1, Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Slice7 = makeOP<opset8::Slice>({Slice1, {1}, {LLONG_MAX}, {2}, {3}});
        auto Convert11 = makeOP<opset1::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply5 = makeOP<opset1::Multiply>({Slice7, Convert11}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze6 = makeOP<opset1::Unsqueeze>({Multiply5, -1});
        auto Slice8 = makeOP<opset8::Slice>({Slice1, {0}, {LLONG_MAX}, {2}, {3}});
        auto Unsqueeze7 = makeOP<opset1::Unsqueeze>({Slice8, -1});
        auto Concat5 = makeOP<opset1::Concat>({Unsqueeze6, Unsqueeze7}, {{"axis", -1}});
        auto Reshape13 = makeOP<opset1::Reshape>({Concat5, {0, 0, 16, 64}}, {{"special_zero", true}});
        auto Multiply6 = makeOP<opset1::Multiply>({Reshape13, Unsqueeze5}, {{"auto_broadcast", "numpy"}});
        auto Add4 = makeOP<opset1::Add>({Multiply4, Multiply6}, {{"auto_broadcast", "numpy"}});
        auto Slice9 = makeOP<opset8::Slice>({Reshape5, {64}, {LLONG_MAX}, {1}, {3}});
        auto Concat6 = makeOP<opset1::Concat>({Add4, Slice9}, {{"axis", -1}});
        auto Transpose1 = makeOP<opset1::Transpose>({Concat6, {0, 2, 1, 3}});
        auto Concat7 = makeOP<opset1::Concat>({Gather4, Transpose1}, {{"axis", -2}});
        auto Constant8_compressed = makeConst(element::f16, ov::Shape({}), {0});
        auto Convert12 = makeOP<opset1::Convert>({Constant8_compressed}, {{"destination_type", "f32"}});
        auto Concat8 = makeOP<opset1::Concat>({Gather0, {16l}, {0l}, {256l}}, {{"axis", 0}});
        auto Broadcast2 = makeOP<opset3::Broadcast>({Convert12, Concat8}, {{"mode", "numpy"}});
        auto ReadValue2 = makeOP<opset6::ReadValue>(
            {Broadcast2},
            {{"variable_id", "var2"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 16, DYN, 256}}});
        auto Gather8 = makeOP<opset8::Gather>({ReadValue2, beam_idx, 0}, {{"batch_dims", 0}});
        auto Reshape14 =
            makeOP<opset1::Reshape>({VariadicSplit0->output(1), {0, 0, 0, 4, 256}}, {{"special_zero", true}});
        auto Reshape15 = makeOP<opset1::Reshape>({Reshape14, {0, 0, 16, 256}}, {{"special_zero", true}});
        auto Transpose2 = makeOP<opset1::Transpose>({Reshape15, {0, 2, 1, 3}});
        auto Concat9 = makeOP<opset1::Concat>({Gather8, Transpose2}, {{"axis", -2}});
        auto Constant9 = makeConst(element::u8, ov::Shape({1, 1, 2048, 2048}), MOCK_VALUE);
        auto Add5 = makeOP<opset1::Add>({Reshape8, Reshape9}, {{"auto_broadcast", "numpy"}});
        auto Subtract0 = makeOP<opset1::Subtract>({Add5, Reshape9}, {{"auto_broadcast", "numpy"}});
        auto Concat10 = makeOP<opset1::Concat>({Subtract0, {0l}}, {{"axis", 0}});
        auto Broadcast3 = makeOP<opset3::Broadcast>({Add5, {2}}, {{"mode", "numpy"}});
        auto Slice10 = makeOP<opset8::Slice>({Constant9, Concat10, Broadcast3, {1, 1}, {2, 3}});
        auto Convert13 = makeOP<opset1::Convert>({Slice10}, {{"destination_type", "boolean"}});
        auto Constant10 = makeConst(element::f16, ov::Shape({}), {0});
        auto Convert14 = makeOP<opset1::Convert>({Constant10}, {{"destination_type", "f32"}});
        auto Select0 = makeOP<opset1::Select>({Convert13, Convert14, -FLT_MAX}, {{"auto_broadcast", "numpy"}});
        auto Constant11 = makeConst(element::f16, ov::Shape({1, 1, 1, 1}), {1});
        auto Convert15 = makeOP<opset1::Convert>({Constant11}, {{"destination_type", "f32"}});
        auto Reshape16 = makeOP<opset1::Reshape>({attention_mask, {0, 0}}, {{"special_zero", true}});
        auto Unsqueeze8 = makeOP<opset1::Unsqueeze>({Reshape16, 1});
        auto Unsqueeze9 = makeOP<opset1::Unsqueeze>({Unsqueeze8, 2});
        auto Convert16 = makeOP<opset1::Convert>({Unsqueeze9}, {{"destination_type", "f32"}});
        auto Constant12 = makeConst(element::f16, ov::Shape({1, 1, 1, 1}), {1});
        auto Convert17 = makeOP<opset1::Convert>({Constant12}, {{"destination_type", "f32"}});
        auto Multiply7 = makeOP<opset1::Multiply>({Convert16, Convert17}, {{"auto_broadcast", "numpy"}});
        auto Subtract1 = makeOP<opset1::Subtract>({Convert15, Multiply7}, {{"auto_broadcast", "numpy"}});
        auto Constant13 = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-FLT_MAX});
        auto Multiply8 = makeOP<opset1::Multiply>({Subtract1, Constant13}, {{"auto_broadcast", "numpy"}});
        auto Minimum0 = makeOP<opset1::Minimum>({Select0, Multiply8}, {{"auto_broadcast", "numpy"}});
        auto ShapeOf5 = makeOP<opset3::ShapeOf>({Minimum0}, {{"output_type", "i64"}});
        auto Gather9 = makeOP<opset8::Gather>({ShapeOf1, {0}, 0}, {{"batch_dims", 0}});
        auto Concat11 = makeOP<opset1::Concat>({Gather9, {1l}, {1l}, {1l}}, {{"axis", 0}});
        auto Maximum0 = makeOP<opset1::Maximum>({ShapeOf5, Concat11}, {{"auto_broadcast", "numpy"}});
        auto Broadcast4 = makeOP<opset3::Broadcast>({Minimum0, Maximum0}, {{"mode", "numpy"}});
        auto ScaledDotProductAttention =
            makeOP<v13::ScaledDotProductAttention>({Transpose0, Concat7, Concat9, Broadcast4}, {{"causal", false}});

        auto res = make_shared<v0::Result>(ScaledDotProductAttention);

        model = std::make_shared<ov::Model>(OutputVector{res}, params);

        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "inputs_ids");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});

        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids,
                               position_ids};

        auto Constant1 = makeConst(element::f16, ov::Shape({51200, 4096}), MOCK_VALUE);
        auto Convert0 = makeOP<opset1::Convert>({Constant1}, {{"destination_type", "f32"}});
        auto Unsqueeze0 = makeOP<opset1::Unsqueeze>({input_ids, 1});
        auto Reshape0 = makeOP<opset1::Reshape>({Unsqueeze0, {-1, 0}}, {{"special_zero", true}});
        auto Convert1 = makeOP<opset1::Convert>({Reshape0}, {{"destination_type", "i32"}});
        auto Gather0 = makeOP<opset8::Gather>({Convert0, Convert1, 0}, {{"batch_dims", 0}});
        auto MVN0 = makeOP<opset6::MVN>({Gather0, {-1}},
                                        {{"eps", 0.000010}, {"normalize_variance", true}, {"eps_mode", "INSIDE_SQRT"}});
        auto Constant2 = makeConst(element::f16, ov::Shape({1, 1, 4096}), MOCK_VALUE);
        auto Convert2 = makeOP<opset1::Convert>({Constant2}, {{"destination_type", "f32"}});
        auto Multiply0 = makeOP<opset1::Multiply>({MVN0, Convert2}, {{"auto_broadcast", "numpy"}});
        auto Constant3 = makeConst(element::f16, ov::Shape({1, 1, 4096}), MOCK_VALUE);
        auto Convert3 = makeOP<opset1::Convert>({Constant3}, {{"destination_type", "f32"}});
        auto Add0 = makeOP<opset1::Add>({Multiply0, Convert3}, {{"auto_broadcast", "numpy"}});
        auto Constant4 = makeConst(element::f16, ov::Shape({12288, 4096}), MOCK_VALUE);
        auto Convert4 = makeOP<opset1::Convert>({Constant4}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<opset1::MatMul>({Add0, Convert4}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape1 = makeOP<opset1::Reshape>({MatMul0, {0, 0, 4, -1}}, {{"special_zero", true}});
        auto VariadicSplit0 = makeOP<opset1::VariadicSplit>({Reshape1, -1, {1024, 1024, -1}});
        auto Reshape2 =
            makeOP<opset1::Reshape>({VariadicSplit0->output(0), {0, 0, 0, 4, 256}}, {{"special_zero", true}});
        auto Reshape3 = makeOP<opset1::Reshape>({Reshape2, {0, 0, 16, 256}}, {{"special_zero", true}});
        auto Slice0 = makeOP<opset8::Slice>({Reshape3, {0}, {64}, {1}, {3}});
        auto Convert5 = makeOP<opset1::Convert>({max_context_len}, {{"destination_type", "i64"}});
        auto Range0 = makeOP<opset4::Range>({0, Convert5, 1}, {{"output_type", "f32"}});
        auto Constant5 = makeConst(element::f16, ov::Shape({1}), {10000});
        auto Convert6 = makeOP<opset1::Convert>({Constant5}, {{"destination_type", "f32"}});
        auto Reshape4 =
            makeOP<opset1::Reshape>({VariadicSplit0->output(2), {0, 0, 0, 4, 256}}, {{"special_zero", true}});
        auto Reshape5 = makeOP<opset1::Reshape>({Reshape4, {0, 0, 16, 256}}, {{"special_zero", true}});
        auto Slice1 = makeOP<opset8::Slice>({Reshape5, {0}, {64}, {1}, {3}});
        auto ShapeOf0 = makeOP<opset3::ShapeOf>({Slice1}, {{"output_type", "i64"}});
        auto Gather1 = makeOP<opset8::Gather>({ShapeOf0, 3, 0}, {{"batch_dims", 0}});
        auto Range1 = makeOP<opset4::Range>({0, Gather1, 2}, {{"output_type", "f32"}});
        auto Convert7 = makeOP<opset1::Convert>({Gather1}, {{"destination_type", "f32"}});
        auto Divide0 = makeOP<opset1::Divide>({Range1, Convert7}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Power0 = makeOP<opset1::Power>({Convert6, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Constant6 = makeConst(element::f16, ov::Shape({1}), {-1});
        auto Convert8 = makeOP<opset1::Convert>({Constant6}, {{"destination_type", "f32"}});
        auto Power1 = makeOP<opset1::Power>({Power0, Convert8}, {{"auto_broadcast", "numpy"}});
        auto Einsum0 = makeOP<opset7::Einsum>({Range0, Power1}, {{"equation", "i,j->ij"}});
        auto Cos0 = makeOP<opset1::Cos>({Einsum0});
        auto Reshape6 = makeOP<opset1::Reshape>({Cos0, {-1, 1}}, {{"special_zero", false}});
        auto Tile0 = makeOP<opset1::Tile>({Reshape6, {1, 2}});
        auto ShapeOf1 = makeOP<opset3::ShapeOf>({Cos0}, {{"output_type", "i64"}});
        auto Gather2 = makeOP<opset8::Gather>({ShapeOf1, {0}, 0}, {{"batch_dims", 0}});
        auto Concat0 = makeOP<opset1::Concat>({Gather2, {-1l}}, {{"axis", 0}});
        auto Reshape7 = makeOP<opset1::Reshape>({Tile0, Concat0}, {{"special_zero", false}});
        auto Unsqueeze1 = makeOP<opset1::Unsqueeze>({Reshape7, 0});
        auto Gather3 = makeOP<opset8::Gather>({Unsqueeze1, position_ids, 1}, {{"batch_dims", 0}});
        auto Transpose0 = makeOP<opset1::Transpose>({Gather3, {1, 0, 2}});
        auto Unsqueeze2 = makeOP<opset1::Unsqueeze>({Transpose0, 2});
        auto Multiply1 = makeOP<opset1::Multiply>({Slice0, Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Slice2 = makeOP<opset8::Slice>({Slice0, {1}, {LLONG_MAX}, {2}, {3}});
        auto Convert9 = makeOP<opset1::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply2 = makeOP<opset1::Multiply>({Slice2, Convert9}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze3 = makeOP<opset1::Unsqueeze>({Multiply2, -1});
        auto Slice3 = makeOP<opset8::Slice>({Slice0, {0}, {LLONG_MAX}, {2}, {3}});
        auto Unsqueeze4 = makeOP<opset1::Unsqueeze>({Slice3, -1});
        auto Concat1 = makeOP<opset1::Concat>({Unsqueeze3, Unsqueeze4}, {{"axis", -1}});
        auto Reshape8 = makeOP<opset1::Reshape>({Concat1, {0, 0, 16, 64}}, {{"special_zero", true}});
        auto Sin0 = makeOP<opset1::Sin>({Einsum0});
        auto Reshape9 = makeOP<opset1::Reshape>({Sin0, {-1, 1}}, {{"special_zero", false}});
        auto Tile1 = makeOP<opset1::Tile>({Reshape9, {1, 2}});
        auto Reshape10 = makeOP<opset1::Reshape>({Tile1, Concat0}, {{"special_zero", false}});
        auto Unsqueeze5 = makeOP<opset1::Unsqueeze>({Reshape10, 0});
        auto Gather4 = makeOP<opset8::Gather>({Unsqueeze5, position_ids, 1}, {{"batch_dims", 0}});
        auto Transpose1 = makeOP<opset1::Transpose>({Gather4, {1, 0, 2}});
        auto Unsqueeze6 = makeOP<opset1::Unsqueeze>({Transpose1, 2});
        auto Multiply3 = makeOP<opset1::Multiply>({Reshape8, Unsqueeze6}, {{"auto_broadcast", "numpy"}});
        auto Add1 = makeOP<opset1::Add>({Multiply1, Multiply3}, {{"auto_broadcast", "numpy"}});
        auto Slice4 = makeOP<opset8::Slice>({Reshape3, {64}, {LLONG_MAX}, {1}, {3}});
        auto Concat2 = makeOP<opset1::Concat>({Add1, Slice4}, {{"axis", -1}});
        auto Transpose2 = makeOP<opset1::Transpose>({Concat2, {0, 2, 1, 3}});
        auto Transpose3 = makeOP<opset1::Transpose>({Transpose2, {0, 2, 1, 3}});
        auto Reshape11 = makeOP<opset1::Reshape>({Transpose3, {0, -1}}, {{"special_zero", true}});
        auto Multiply4 = makeOP<opset1::Multiply>({Slice1, Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Slice5 = makeOP<opset8::Slice>({Slice1, {1}, {LLONG_MAX}, {2}, {3}});
        auto Convert10 = makeOP<opset1::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply5 = makeOP<opset1::Multiply>({Slice5, Convert10}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze7 = makeOP<opset1::Unsqueeze>({Multiply5, -1});
        auto Slice6 = makeOP<opset8::Slice>({Slice1, {0}, {LLONG_MAX}, {2}, {3}});
        auto Unsqueeze8 = makeOP<opset1::Unsqueeze>({Slice6, -1});
        auto Concat3 = makeOP<opset1::Concat>({Unsqueeze7, Unsqueeze8}, {{"axis", -1}});
        auto Reshape12 = makeOP<opset1::Reshape>({Concat3, {0, 0, 16, 64}}, {{"special_zero", true}});
        auto Multiply6 = makeOP<opset1::Multiply>({Reshape12, Unsqueeze6}, {{"auto_broadcast", "numpy"}});
        auto Add2 = makeOP<opset1::Add>({Multiply4, Multiply6}, {{"auto_broadcast", "numpy"}});
        auto Slice7 = makeOP<opset8::Slice>({Reshape5, {64}, {LLONG_MAX}, {1}, {3}});
        auto Concat4 = makeOP<opset1::Concat>({Add2, Slice7}, {{"axis", -1}});
        auto Transpose4 = makeOP<opset1::Transpose>({Concat4, {0, 2, 1, 3}});
        auto Transpose5 = makeOP<opset1::Transpose>({Transpose4, {0, 2, 1, 3}});
        auto Reshape13 = makeOP<opset1::Reshape>({Transpose5, {0, -1}}, {{"special_zero", true}});
        auto Reshape14 =
            makeOP<opset1::Reshape>({VariadicSplit0->output(1), {0, 0, 0, 4, 256}}, {{"special_zero", true}});
        auto Reshape15 = makeOP<opset1::Reshape>({Reshape14, {0, 0, 16, 256}}, {{"special_zero", true}});
        auto Transpose6 = makeOP<opset1::Transpose>({Reshape15, {0, 2, 1, 3}});
        auto Transpose7 = makeOP<opset1::Transpose>({Transpose6, {0, 2, 1, 3}});
        auto Reshape16 = makeOP<opset1::Reshape>({Transpose7, {0, -1}}, {{"special_zero", true}});

        auto sliding_window = v0::Constant::create(element::i32, {}, {0});
        auto scale = v0::Constant::create(element::f32, {}, {0.062500f});
        auto alibi_slopes_stub = v0::Constant::create(element::f32, Shape{0}, {});
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto PagedAttentionExtension = std::make_shared<ov::op::PagedAttentionExtension>(
            OutputVector{Reshape11,
                         Reshape13,
                         Reshape16,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes_stub,
                         max_context_len,
                         score_aggregation_window,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         sinks,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});
        auto ShapeOf2 = makeOP<opset3::ShapeOf>({Transpose7}, {{"output_type", "i64"}});
        auto Gather5 = makeOP<opset8::Gather>({ShapeOf2, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze9 = makeOP<opset1::Unsqueeze>({Gather5, 0});
        auto Concat5 = makeOP<opset1::Concat>({{0l}, {1l}, {-1l}, Unsqueeze9}, {{"axis", 0}});
        auto Reshape17 =
            makeOP<opset1::Reshape>({PagedAttentionExtension->output(0), Concat5}, {{"special_zero", true}});
        auto Transpose8 = makeOP<opset1::Transpose>({Reshape17, {0, 2, 1, 3}});
        auto res = makeOP<opset1::Result>({Transpose8});

        model_ref = std::make_shared<ov::Model>(res, params);

        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

TEST_F(SDPAToPATest, SDPAToPA_gpt_oss_General) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{beam_idx, position_ids, attention_mask, input_ids};

        auto ShapeOf0 = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});
        auto Constant0 = makeConst(element::u8,
                                   ov::Shape({
                                       201088,
                                       2880,
                                   }),
                                   MOCK_VALUE);
        auto Convert0 = makeOP<v0::Convert>({Constant0}, {{"destination_type", "f16"}});
        auto Constant1 = makeConst(element::u8,
                                   ov::Shape({
                                       201088,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert1 = makeOP<v0::Convert>({Constant1}, {{"destination_type", "f16"}});
        auto Subtract0 = makeOP<v1::Subtract>({Convert0, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Constant2 = makeConst(element::f16,
                                   ov::Shape({
                                       201088,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Multiply0 = makeOP<v1::Multiply>({Subtract0, Constant2}, {{"auto_broadcast", "numpy"}});
        auto Convert2 = makeOP<v0::Convert>({Multiply0}, {{"destination_type", "f32"}});
        auto Convert3 = makeOP<v0::Convert>({input_ids}, {{"destination_type", "i32"}});
        auto Gather1 = makeOP<v8::Gather>({Convert2, Convert3, 0}, {{"batch_dims", 0}});
        auto Constant3 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       2880,
                                   }),
                                   MOCK_VALUE);
        auto Constant4 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {1.000000f});
        auto Constant5 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {2.000000f});
        auto Power0 = makeOP<v1::Power>({Gather1, Constant5}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Constant6 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {0.000010f});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, Constant6}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 = makeOP<v1::Divide>({Constant4, Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply1 = makeOP<v1::Multiply>({Gather1, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Multiply2 = makeOP<v1::Multiply>({Constant3, Multiply1}, {{"auto_broadcast", "numpy"}});
        auto Constant7 = makeConst(element::u8,
                                   ov::Shape({
                                       4096,
                                       2880,
                                   }),
                                   MOCK_VALUE);
        auto Convert4 = makeOP<v0::Convert>({Constant7}, {{"destination_type", "f16"}});
        auto Constant8 = makeConst(element::u8,
                                   ov::Shape({
                                       4096,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert5 = makeOP<v0::Convert>({Constant8}, {{"destination_type", "f16"}});
        auto Subtract1 = makeOP<v1::Subtract>({Convert4, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Constant9 = makeConst(element::f16,
                                   ov::Shape({
                                       4096,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Multiply3 = makeOP<v1::Multiply>({Subtract1, Constant9}, {{"auto_broadcast", "numpy"}});
        auto Convert6 = makeOP<v0::Convert>({Multiply3}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<v0::MatMul>({Multiply2, Convert6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Constant10 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        4096,
                                    }),
                                    MOCK_VALUE);
        auto Add1 = makeOP<v1::Add>({MatMul0, Constant10}, {{"auto_broadcast", "numpy"}});
        auto Reshape0 = makeOP<v1::Reshape>({Add1, {0, 0, 64, 64}}, {{"special_zero", true}});
        auto Transpose0 = makeOP<v1::Transpose>({Reshape0, {0, 2, 1, 3}});
        auto ShapeOf1 = makeOP<v3::ShapeOf>({Transpose0}, {{"output_type", "i32"}});
        auto Gather2 = makeOP<v8::Gather>({ShapeOf1, -1, {0}}, {{"batch_dims", 0}});
        auto Divide1 = makeOP<v1::Divide>({Gather2, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod0 = makeOP<v1::Mod>({Gather2, 2}, {{"auto_broadcast", "numpy"}});
        auto Greater0 = makeOP<v1::Greater>({Mod0, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert7 = makeOP<v0::Convert>({Greater0}, {{"destination_type", "i32"}});
        auto Add2 = makeOP<v1::Add>({Divide1, Convert7}, {{"auto_broadcast", "numpy"}});
        auto Concat0 = makeOP<v0::Concat>({Add2, {-1}}, {{"axis", 0}});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Transpose0, -1, Concat0});
        auto Constant11 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        32,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto ShapeOf2 = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
        auto Gather3 = makeOP<v8::Gather>({ShapeOf2, {0}, 0}, {{"batch_dims", 0}});
        auto Concat1 = makeOP<v0::Concat>({Gather3, {1l}, {1l}}, {{"axis", 0}});
        auto Broadcast0 = makeOP<v3::Broadcast>({Constant11, Concat1}, {{"mode", "bidirectional"}});
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({position_ids, 1});
        auto Convert8 = makeOP<v0::Convert>({Unsqueeze0}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<v0::MatMul>({Broadcast0, Convert8}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose1 = makeOP<v1::Transpose>({MatMul1, {0, 2, 1}});
        auto Cos0 = makeOP<v0::Cos>({Transpose1});
        auto Constant12 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.346574f});
        auto Multiply4 = makeOP<v1::Multiply>({Cos0, Constant12}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({Multiply4, 1});
        auto Multiply5 = makeOP<v1::Multiply>({VariadicSplit0->output(0), Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Sin0 = makeOP<v0::Sin>({Transpose1});
        auto Constant13 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.346574f});
        auto Multiply6 = makeOP<v1::Multiply>({Sin0, Constant13}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze2 = makeOP<v0::Unsqueeze>({Multiply6, 1});
        auto Multiply7 = makeOP<v1::Multiply>({VariadicSplit0->output(1), Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Subtract2 = makeOP<v1::Subtract>({Multiply5, Multiply7}, {{"auto_broadcast", "numpy"}});
        auto Multiply8 = makeOP<v1::Multiply>({VariadicSplit0->output(1), Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Multiply9 = makeOP<v1::Multiply>({VariadicSplit0->output(0), Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Add3 = makeOP<v1::Add>({Multiply8, Multiply9}, {{"auto_broadcast", "numpy"}});
        auto Concat2 = makeOP<v0::Concat>({Subtract2, Add3}, {{"axis", -1}});
        auto Concat3 = makeOP<v0::Concat>({Gather0, {8l}, {0l}, {64l}}, {{"axis", 0}});
        auto Broadcast1 = makeOP<v3::Broadcast>({0.000000f, Concat3}, {{"mode", "numpy"}});
        auto ReadValue0 = makeOP<v6::ReadValue>(
            {Broadcast1},
            {{"variable_id", "var1"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 8, DYN, 64}}});
        auto Gather4 = makeOP<v8::Gather>({ReadValue0, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant14 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        2880,
                                    }),
                                    MOCK_VALUE);
        auto Convert9 = makeOP<v0::Convert>({Constant14}, {{"destination_type", "f16"}});
        auto Constant15 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Convert10 = makeOP<v0::Convert>({Constant15}, {{"destination_type", "f16"}});
        auto Subtract3 = makeOP<v1::Subtract>({Convert9, Convert10}, {{"auto_broadcast", "numpy"}});
        auto Constant16 = makeConst(element::f16,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Multiply10 = makeOP<v1::Multiply>({Subtract3, Constant16}, {{"auto_broadcast", "numpy"}});
        auto Convert11 = makeOP<v0::Convert>({Multiply10}, {{"destination_type", "f32"}});
        auto MatMul2 = makeOP<v0::MatMul>({Multiply2, Convert11}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape1 = makeOP<v1::Reshape>({MatMul2, {0, 0, 8, 64}}, {{"special_zero", true}});
        auto Transpose2 = makeOP<v1::Transpose>({Reshape1, {0, 2, 1, 3}});
        auto ShapeOf3 = makeOP<v3::ShapeOf>({Transpose2}, {{"output_type", "i32"}});
        auto Gather5 = makeOP<v8::Gather>({ShapeOf3, -1, {0}}, {{"batch_dims", 0}});
        auto Divide2 = makeOP<v1::Divide>({Gather5, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod1 = makeOP<v1::Mod>({Gather5, 2}, {{"auto_broadcast", "numpy"}});
        auto Greater1 = makeOP<v1::Greater>({Mod1, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert12 = makeOP<v0::Convert>({Greater1}, {{"destination_type", "i32"}});
        auto Add4 = makeOP<v1::Add>({Divide2, Convert12}, {{"auto_broadcast", "numpy"}});
        auto Concat4 = makeOP<v0::Concat>({Add4, {-1}}, {{"axis", 0}});
        auto VariadicSplit1 = makeOP<v1::VariadicSplit>({Transpose2, -1, Concat4});
        auto Multiply11 = makeOP<v1::Multiply>({VariadicSplit1->output(0), Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Multiply12 = makeOP<v1::Multiply>({VariadicSplit1->output(1), Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Subtract4 = makeOP<v1::Subtract>({Multiply11, Multiply12}, {{"auto_broadcast", "numpy"}});
        auto Multiply13 = makeOP<v1::Multiply>({VariadicSplit1->output(1), Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Multiply14 = makeOP<v1::Multiply>({VariadicSplit1->output(0), Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Add5 = makeOP<v1::Add>({Multiply13, Multiply14}, {{"auto_broadcast", "numpy"}});
        auto Concat5 = makeOP<v0::Concat>({Subtract4, Add5}, {{"axis", -1}});
        auto Concat6 = makeOP<v0::Concat>({Gather4, Concat5}, {{"axis", -2}});
        auto Unsqueeze3 = makeOP<v0::Unsqueeze>({Concat6, 2});
        auto ShapeOf4 = makeOP<v3::ShapeOf>({Concat6}, {{"output_type", "i64"}});
        auto Gather6 = makeOP<v8::Gather>({ShapeOf4, {0, 1}, 0}, {{"batch_dims", 0}});
        auto Gather7 = makeOP<v8::Gather>({ShapeOf4, {2, 3}, 0}, {{"batch_dims", 0}});
        auto Concat7 = makeOP<v0::Concat>({Gather6, {8l}, Gather7}, {{"axis", 0}});
        auto Broadcast2 = makeOP<v3::Broadcast>({Unsqueeze3, Concat7}, {{"mode", "bidirectional"}});
        auto Reshape2 = makeOP<v1::Reshape>({Broadcast2, {0, 64, -1, 64}}, {{"special_zero", true}});
        auto Concat8 = makeOP<v0::Concat>({Gather0, {8l}, {0l}, {64l}}, {{"axis", 0}});
        auto Broadcast3 = makeOP<v3::Broadcast>({0.0f, Concat8}, {{"mode", "numpy"}});
        auto ReadValue1 = makeOP<v6::ReadValue>(
            {Broadcast3},
            {{"variable_id", "var2"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 8, DYN, 64}}});
        auto Gather8 = makeOP<v8::Gather>({ReadValue1, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant17 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        2880,
                                    }),
                                    MOCK_VALUE);
        auto Convert13 = makeOP<v0::Convert>({Constant17}, {{"destination_type", "f16"}});
        auto Constant18 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Convert14 = makeOP<v0::Convert>({Constant18}, {{"destination_type", "f16"}});
        auto Subtract5 = makeOP<v1::Subtract>({Convert13, Convert14}, {{"auto_broadcast", "numpy"}});
        auto Constant19 = makeConst(element::f16,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Multiply15 = makeOP<v1::Multiply>({Subtract5, Constant19}, {{"auto_broadcast", "numpy"}});
        auto Convert15 = makeOP<v0::Convert>({Multiply15}, {{"destination_type", "f32"}});
        auto MatMul3 = makeOP<v0::MatMul>({Multiply2, Convert15}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Constant20 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        512,
                                    }),
                                    MOCK_VALUE);
        auto Add6 = makeOP<v1::Add>({MatMul3, Constant20}, {{"auto_broadcast", "numpy"}});
        auto Reshape3 = makeOP<v1::Reshape>({Add6, {0, 0, 8, 64}}, {{"special_zero", true}});
        auto Transpose3 = makeOP<v1::Transpose>({Reshape3, {0, 2, 1, 3}});
        auto Concat9 = makeOP<v0::Concat>({Gather8, Transpose3}, {{"axis", -2}});
        auto Unsqueeze4 = makeOP<v0::Unsqueeze>({Concat9, 2});
        auto Broadcast4 = makeOP<v3::Broadcast>({Unsqueeze4, Concat7}, {{"mode", "bidirectional"}});
        auto Reshape4 = makeOP<v1::Reshape>({Broadcast4, {0, 64, -1, 64}}, {{"special_zero", true}});
        auto Constant21 = makeConst(element::boolean, ov::Shape({}), {1});
        auto Constant22 = makeConst(element::boolean, ov::Shape({}), {1});
        auto Gather9 = makeOP<v8::Gather>({ShapeOf2, 1, 0}, {{"batch_dims", 0}});
        auto Reshape5 = makeOP<v1::Reshape>({Gather9, {1}}, {{"special_zero", false}});
        auto Squeeze0 = makeOP<v0::Squeeze>({Reshape5, 0});
        auto ShapeOf5 = makeOP<v3::ShapeOf>({Gather4}, {{"output_type", "i64"}});
        auto Gather10 = makeOP<v8::Gather>({ShapeOf5, 2, 0}, {{"batch_dims", 0}});
        auto Add7 = makeOP<v1::Add>({Squeeze0, Gather10}, {{"auto_broadcast", "numpy"}});
        auto Range0 = makeOP<v4::Range>({0, Add7, 1}, {{"output_type", "i64"}});
        auto Unsqueeze5 = makeOP<v0::Unsqueeze>({Range0, 0});
        auto Unsqueeze6 = makeOP<v0::Unsqueeze>({Unsqueeze5, 1});
        auto Unsqueeze7 = makeOP<v0::Unsqueeze>({Unsqueeze6, 2});
        auto Convert16 = makeOP<v0::Convert>({Unsqueeze7}, {{"destination_type", "f32"}});
        auto Add8 = makeOP<v1::Add>({Gather10, Gather9}, {{"auto_broadcast", "numpy"}});
        auto Range1 = makeOP<v4::Range>({Gather10, Add8, 1}, {{"output_type", "f32"}});
        auto Unsqueeze8 = makeOP<v0::Unsqueeze>({Range1, 0});
        auto Unsqueeze9 = makeOP<v0::Unsqueeze>({Unsqueeze8, 1});
        auto Unsqueeze10 = makeOP<v0::Unsqueeze>({Unsqueeze9, 3});
        auto Constant23 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {-128.000000f});
        auto Add9 = makeOP<v1::Add>({Unsqueeze10, Constant23}, {{"auto_broadcast", "numpy"}});
        auto Greater2 = makeOP<v1::Greater>({Convert16, Add9}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd0 = makeOP<v13::BitwiseAnd>({Constant22, Greater2}, {{"auto_broadcast", "numpy"}});
        auto LessEqual0 = makeOP<v1::LessEqual>({Convert16, Unsqueeze10}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd1 = makeOP<v13::BitwiseAnd>({BitwiseAnd0, LessEqual0}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd2 = makeOP<v13::BitwiseAnd>({Constant21, BitwiseAnd1}, {{"auto_broadcast", "numpy"}});
        auto Convert17 = makeOP<v0::Convert>({attention_mask}, {{"destination_type", "boolean"}});
        auto ShapeOf6 = makeOP<v3::ShapeOf>({Convert17}, {{"output_type", "i32"}});
        auto ReduceProd0 = makeOP<v1::ReduceProd>({ShapeOf6, 0}, {{"keep_dims", true}});
        auto Concat10 = makeOP<v0::Concat>({ReduceProd0, {-1}}, {{"axis", 0}});
        auto Reshape6 = makeOP<v1::Reshape>({Convert17, Concat10}, {{"special_zero", true}});
        auto Convert18 = makeOP<v0::Convert>({Unsqueeze7}, {{"destination_type", "i32"}});
        auto Squeeze1 = makeOP<v0::Squeeze>({Gather3});
        auto Range2 = makeOP<v4::Range>({0, Squeeze1, 1}, {{"output_type", "i64"}});
        auto Unsqueeze11 = makeOP<v0::Unsqueeze>({Range2, 1});
        auto Unsqueeze12 = makeOP<v0::Unsqueeze>({Unsqueeze11, 2});
        auto Unsqueeze13 = makeOP<v0::Unsqueeze>({Unsqueeze12, 3});
        auto Convert19 = makeOP<v0::Convert>({Unsqueeze13}, {{"destination_type", "i32"}});
        auto Split0 = makeOP<v1::Split>({ShapeOf6, 0}, {{"num_splits", 2}});
        auto Multiply16 = makeOP<v1::Multiply>({Convert19, Split0->output(1)}, {{"auto_broadcast", "numpy"}});
        auto Add10 = makeOP<v1::Add>({Convert18, Multiply16}, {{"auto_broadcast", "numpy"}});
        auto Gather11 = makeOP<v8::Gather>({Reshape6, Add10, 0}, {{"batch_dims", 0}});
        auto Reshape7 = makeOP<v1::Reshape>({Gather11, {-1}}, {{"special_zero", false}});
        auto ShapeOf7 = makeOP<v3::ShapeOf>({Add10}, {{"output_type", "i32"}});
        auto Reshape8 = makeOP<v1::Reshape>({Reshape7, ShapeOf7}, {{"special_zero", false}});
        auto BitwiseAnd3 = makeOP<v13::BitwiseAnd>({BitwiseAnd2, Reshape8}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze14 = makeOP<v0::Unsqueeze>({Add7, 0});
        auto Concat11 = makeOP<v0::Concat>({Gather3, {1l}, Reshape5, Unsqueeze14}, {{"axis", 0}});
        auto Broadcast5 = makeOP<v3::Broadcast>({BitwiseAnd3, Concat11}, {{"mode", "bidirectional"}});
        auto Select0 = makeOP<v1::Select>({Broadcast5, 0.000000f, -65504.000000f}, {{"auto_broadcast", "numpy"}});
        auto Reshape9 = makeOP<v1::Reshape>({Gather10, {1}}, {{"special_zero", false}});
        auto Add11 = makeOP<v1::Add>({Reshape9, Reshape5}, {{"auto_broadcast", "numpy"}});
        auto Slice0 = makeOP<v8::Slice>({Select0, {0}, Add11, {1}, {3}});
        auto Constant24 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        64,
                                        1,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto ScaledDotProductAttention =
            makeOP<v13::ScaledDotProductAttention>({Concat2, Reshape2, Reshape4, Slice0, 0.125000f, Constant24},
                                                   {{"causal", false}});

        auto res = make_shared<v0::Result>(ScaledDotProductAttention);

        model = std::make_shared<ov::Model>(OutputVector{res}, params);

        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }

    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "inputs_ids");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");

        auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), {0});
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), {0});
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});

        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids,
                               position_ids};

        auto Constant0 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       2880,
                                   }),
                                   MOCK_VALUE);
        auto Constant1 = makeConst(element::u8,
                                   ov::Shape({
                                       201088,
                                       2880,
                                   }),
                                   MOCK_VALUE);
        auto Convert0 = makeOP<v0::Convert>({Constant1}, {{"destination_type", "f16"}});
        auto Constant2 = makeConst(element::u8,
                                   ov::Shape({
                                       201088,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert1 = makeOP<v0::Convert>({Constant2}, {{"destination_type", "f16"}});
        auto Subtract0 = makeOP<v1::Subtract>({Convert0, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Constant3 = makeConst(element::f16,
                                   ov::Shape({
                                       201088,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Multiply0 = makeOP<v1::Multiply>({Subtract0, Constant3}, {{"auto_broadcast", "numpy"}});
        auto Convert2 = makeOP<v0::Convert>({Multiply0}, {{"destination_type", "f32"}});
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({input_ids, 1});
        auto Convert3 = makeOP<v0::Convert>({Unsqueeze0}, {{"destination_type", "i32"}});
        auto Gather0 = makeOP<v8::Gather>({Convert2, Convert3, 0}, {{"batch_dims", 0}});
        auto Constant4 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       2880,
                                   }),
                                   MOCK_VALUE);
        auto Constant5 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {1.000000f});
        auto Constant6 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {2.000000f});
        auto Power0 = makeOP<v1::Power>({Gather0, Constant6}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Constant7 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {0.000010f});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, Constant7}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 = makeOP<v1::Divide>({Constant5, Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply1 = makeOP<v1::Multiply>({Gather0, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Multiply2 = makeOP<v1::Multiply>({Constant4, Multiply1}, {{"auto_broadcast", "numpy"}});
        auto Constant8 = makeConst(element::u8,
                                   ov::Shape({
                                       4096,
                                       2880,
                                   }),
                                   MOCK_VALUE);
        auto Convert4 = makeOP<v0::Convert>({Constant8}, {{"destination_type", "f16"}});
        auto Constant9 = makeConst(element::u8,
                                   ov::Shape({
                                       4096,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert5 = makeOP<v0::Convert>({Constant9}, {{"destination_type", "f16"}});
        auto Subtract1 = makeOP<v1::Subtract>({Convert4, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Constant10 = makeConst(element::f16,
                                    ov::Shape({
                                        4096,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Multiply3 = makeOP<v1::Multiply>({Subtract1, Constant10}, {{"auto_broadcast", "numpy"}});
        auto Convert6 = makeOP<v0::Convert>({Multiply3}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<v0::MatMul>({Multiply2, Convert6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Constant11 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        4096,
                                    }),
                                    MOCK_VALUE);
        auto Add1 = makeOP<v1::Add>({MatMul0, Constant11}, {{"auto_broadcast", "numpy"}});
        auto Reshape0 = makeOP<v1::Reshape>({Add1, {0, 0, 64, 64}}, {{"special_zero", true}});
        auto Transpose0 = makeOP<v1::Transpose>({Reshape0, {0, 2, 1, 3}});
        auto ShapeOf0 = makeOP<v3::ShapeOf>({Transpose0}, {{"output_type", "i32"}});
        auto Gather1 = makeOP<v8::Gather>({ShapeOf0, -1, {0}}, {{"batch_dims", 0}});
        auto Divide1 = makeOP<v1::Divide>({Gather1, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod0 = makeOP<v1::Mod>({Gather1, 2}, {{"auto_broadcast", "numpy"}});
        auto Greater0 = makeOP<v1::Greater>({Mod0, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert7 = makeOP<v0::Convert>({Greater0}, {{"destination_type", "i32"}});
        auto Add2 = makeOP<v1::Add>({Divide1, Convert7}, {{"auto_broadcast", "numpy"}});
        auto Concat0 = makeOP<v0::Concat>({Add2, {-1}}, {{"axis", 0}});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Transpose0, -1, Concat0});
        auto Constant12 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        32,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({position_ids, 1});
        auto ShapeOf1 = makeOP<v3::ShapeOf>({Unsqueeze1}, {{"output_type", "i64"}});
        auto Gather2 = makeOP<v8::Gather>({ShapeOf1, {0}, 0}, {{"batch_dims", 0}});
        auto Concat1 = makeOP<v0::Concat>({Gather2, {1l}, {1l}}, {{"axis", 0}});
        auto Broadcast0 = makeOP<v3::Broadcast>({Constant12, Concat1}, {{"mode", "bidirectional"}});
        auto Unsqueeze2 = makeOP<v0::Unsqueeze>({Unsqueeze1, 1});
        auto Convert8 = makeOP<v0::Convert>({Unsqueeze2}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<v0::MatMul>({Broadcast0, Convert8}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose1 = makeOP<v1::Transpose>({MatMul1, {0, 2, 1}});
        auto Cos0 = makeOP<v0::Cos>({Transpose1});
        auto Constant13 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.346574f});
        auto Multiply4 = makeOP<v1::Multiply>({Cos0, Constant13}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze3 = makeOP<v0::Unsqueeze>({Multiply4, 1});
        auto Multiply5 = makeOP<v1::Multiply>({VariadicSplit0->output(0), Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Sin0 = makeOP<v0::Sin>({Transpose1});
        auto Constant14 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.346574f});
        auto Multiply6 = makeOP<v1::Multiply>({Sin0, Constant14}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze4 = makeOP<v0::Unsqueeze>({Multiply6, 1});
        auto Multiply7 = makeOP<v1::Multiply>({VariadicSplit0->output(1), Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Subtract2 = makeOP<v1::Subtract>({Multiply5, Multiply7}, {{"auto_broadcast", "numpy"}});
        auto Multiply8 = makeOP<v1::Multiply>({VariadicSplit0->output(1), Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Multiply9 = makeOP<v1::Multiply>({VariadicSplit0->output(0), Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Add3 = makeOP<v1::Add>({Multiply8, Multiply9}, {{"auto_broadcast", "numpy"}});
        auto Concat2 = makeOP<v0::Concat>({Subtract2, Add3}, {{"axis", -1}});
        auto Transpose2 = makeOP<v1::Transpose>({Concat2, {0, 2, 1, 3}});
        auto Reshape1 = makeOP<v1::Reshape>({Transpose2, {0, -1}}, {{"special_zero", true}});
        auto Constant15 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        2880,
                                    }),
                                    MOCK_VALUE);
        auto Convert9 = makeOP<v0::Convert>({Constant15}, {{"destination_type", "f16"}});
        auto Constant16 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Convert10 = makeOP<v0::Convert>({Constant16}, {{"destination_type", "f16"}});
        auto Subtract3 = makeOP<v1::Subtract>({Convert9, Convert10}, {{"auto_broadcast", "numpy"}});
        auto Constant17 = makeConst(element::f16,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Multiply10 = makeOP<v1::Multiply>({Subtract3, Constant17}, {{"auto_broadcast", "numpy"}});
        auto Convert11 = makeOP<v0::Convert>({Multiply10}, {{"destination_type", "f32"}});
        auto MatMul2 = makeOP<v0::MatMul>({Multiply2, Convert11}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape2 = makeOP<v1::Reshape>({MatMul2, {0, 0, 8, 64}}, {{"special_zero", true}});
        auto Transpose3 = makeOP<v1::Transpose>({Reshape2, {0, 2, 1, 3}});
        auto ShapeOf2 = makeOP<v3::ShapeOf>({Transpose3}, {{"output_type", "i32"}});
        auto Gather3 = makeOP<v8::Gather>({ShapeOf2, -1, {0}}, {{"batch_dims", 0}});
        auto Divide2 = makeOP<v1::Divide>({Gather3, 2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod1 = makeOP<v1::Mod>({Gather3, 2}, {{"auto_broadcast", "numpy"}});
        auto Greater1 = makeOP<v1::Greater>({Mod1, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert12 = makeOP<v0::Convert>({Greater1}, {{"destination_type", "i32"}});
        auto Add4 = makeOP<v1::Add>({Divide2, Convert12}, {{"auto_broadcast", "numpy"}});
        auto Concat3 = makeOP<v0::Concat>({Add4, {-1}}, {{"axis", 0}});
        auto VariadicSplit1 = makeOP<v1::VariadicSplit>({Transpose3, -1, Concat3});
        auto Multiply11 = makeOP<v1::Multiply>({VariadicSplit1->output(0), Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Multiply12 = makeOP<v1::Multiply>({VariadicSplit1->output(1), Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Subtract4 = makeOP<v1::Subtract>({Multiply11, Multiply12}, {{"auto_broadcast", "numpy"}});
        auto Multiply13 = makeOP<v1::Multiply>({VariadicSplit1->output(1), Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Multiply14 = makeOP<v1::Multiply>({VariadicSplit1->output(0), Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Add5 = makeOP<v1::Add>({Multiply13, Multiply14}, {{"auto_broadcast", "numpy"}});
        auto Concat4 = makeOP<v0::Concat>({Subtract4, Add5}, {{"axis", -1}});
        auto Transpose4 = makeOP<v1::Transpose>({Concat4, {0, 2, 1, 3}});
        auto Reshape3 = makeOP<v1::Reshape>({Transpose4, {0, -1}}, {{"special_zero", true}});
        auto Constant18 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        2880,
                                    }),
                                    MOCK_VALUE);
        auto Convert13 = makeOP<v0::Convert>({Constant18}, {{"destination_type", "f16"}});
        auto Constant19 = makeConst(element::u8,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Convert14 = makeOP<v0::Convert>({Constant19}, {{"destination_type", "f16"}});
        auto Subtract5 = makeOP<v1::Subtract>({Convert13, Convert14}, {{"auto_broadcast", "numpy"}});
        auto Constant20 = makeConst(element::f16,
                                    ov::Shape({
                                        512,
                                        1,
                                    }),
                                    MOCK_VALUE);
        auto Multiply15 = makeOP<v1::Multiply>({Subtract5, Constant20}, {{"auto_broadcast", "numpy"}});
        auto Convert15 = makeOP<v0::Convert>({Multiply15}, {{"destination_type", "f32"}});
        auto MatMul3 = makeOP<v0::MatMul>({Multiply2, Convert15}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Constant21 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        512,
                                    }),
                                    MOCK_VALUE);
        auto Add6 = makeOP<v1::Add>({MatMul3, Constant21}, {{"auto_broadcast", "numpy"}});
        auto Reshape4 = makeOP<v1::Reshape>({Add6, {0, 0, 8, 64}}, {{"special_zero", true}});
        auto Transpose5 = makeOP<v1::Transpose>({Reshape4, {0, 2, 1, 3}});
        auto Transpose6 = makeOP<v1::Transpose>({Transpose5, {0, 2, 1, 3}});
        auto Reshape5 = makeOP<v1::Reshape>({Transpose6, {0, -1}}, {{"special_zero", true}});
        auto Constant22 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        64,
                                        1,
                                        1,
                                    }),
                                    MOCK_VALUE);

        auto sliding_window_neg = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-128.0f});
        auto Squeeze2 = makeOP<ov::op::v15::Squeeze>({sliding_window_neg}, {{"allow_axis_skip", false}});
        auto Convert16 = makeOP<v0::Convert>({Squeeze2}, {{"destination_type", "i32"}});
        auto sliding_window = makeOP<v1::Multiply>({Convert16, -1}, {{"auto_broadcast", "numpy"}});
        auto scale = v0::Constant::create(element::f32, {}, {0.1250f});
        auto alibi_slopes_stub = v0::Constant::create(element::f32, Shape{0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto PagedAttentionExtension = std::make_shared<ov::op::PagedAttentionExtension>(
            OutputVector{Reshape1,
                         Reshape3,
                         Reshape5,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes_stub,
                         max_context_len,
                         score_aggregation_window,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         Constant22,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});
        auto ShapeOf3 = makeOP<v3::ShapeOf>({Transpose6}, {{"output_type", "i64"}});
        auto Gather4 = makeOP<v8::Gather>({ShapeOf3, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze5 = makeOP<v0::Unsqueeze>({Gather4, 0});
        auto Concat5 = makeOP<v0::Concat>({{0l}, {1l}, {-1l}, Unsqueeze5}, {{"axis", 0}});
        auto Reshape6 = makeOP<v1::Reshape>({PagedAttentionExtension->output(0), Concat5}, {{"special_zero", true}});
        auto Transpose7 = makeOP<v1::Transpose>({Reshape6, {0, 2, 1, 3}});

        auto res = makeOP<v0::Result>({Transpose7});

        model_ref = std::make_shared<ov::Model>(res, params);

        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

TEST_F(SDPAToPATest, SDPAToPA_LFM2) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{beam_idx, attention_mask, input_ids};

        auto ShapeOf0 = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});
        auto Concat0 = makeOP<v0::Concat>({Gather0, {16l}, {3l}}, {{"axis", 0}});
        auto Broadcast0 = makeOP<v3::Broadcast>({0.000000f, Concat0}, {{"mode", "numpy"}});
        auto conv_var_2 = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 16, 3},
                                       element::f32,
                                       "cache_params.past.conv.2cache_params.present.conv.2"});
        std::shared_ptr<ov::Node> ReadValue0 = std::make_shared<v6::ReadValue>(Broadcast0, conv_var_2);
        auto Roll0 = makeOP<ov::op::v7::Roll>({ReadValue0, {-1}, {-1}});
        auto Reshape0 = makeOP<v1::Reshape>({Roll0, {-1}}, {{"special_zero", false}});
        auto ShapeOf1 = makeOP<v3::ShapeOf>({Roll0}, {{"output_type", "i64"}});
        auto ReduceProd0 = makeOP<v1::ReduceProd>({ShapeOf1, 0}, {{"keep_dims", false}});
        auto Range0 = makeOP<v4::Range>({0, ReduceProd0, 1}, {{"output_type", "i64"}});
        auto Reshape1 = makeOP<v1::Reshape>({Range0, ShapeOf1}, {{"special_zero", false}});
        auto Reshape2 = makeOP<v1::Reshape>({Reshape1, {-1, 1}}, {{"special_zero", false}});
        auto Transpose0 = makeOP<v1::Transpose>({Roll0, {2, 0, 1}});
        auto Concat1 = makeOP<v0::Concat>({Gather0, {4l}, {0l}, {4l}}, {{"axis", 0}});
        auto Broadcast1 = makeOP<v3::Broadcast>({0.000000f, Concat1}, {{"mode", "numpy"}});
        auto key_var = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 4, DYN, 4},
                                       element::f32,
                                       "cache_params.past.key.0cache_params.present.key.0"});
        std::shared_ptr<ov::Node> ReadValue1 = std::make_shared<v6::ReadValue>(Broadcast1, key_var);
        auto Gather1 = makeOP<v8::Gather>({ReadValue1, beam_idx, 0}, {{"batch_dims", 0}});
        auto ShapeOf2 = makeOP<v3::ShapeOf>({Gather1}, {{"output_type", "i64"}});
        auto Gather2 = makeOP<v8::Gather>({ShapeOf2, 2, 0}, {{"batch_dims", 0}});
        auto Constant0 = makeConst(element::bf16,
                                   ov::Shape({
                                       65536,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto Convert0 = makeOP<v0::Convert>({Constant0}, {{"destination_type", "f32"}});
        auto Convert1 = makeOP<v0::Convert>({input_ids}, {{"destination_type", "i32"}});
        auto Gather3 = makeOP<v8::Gather>({Convert0, Convert1, 0}, {{"batch_dims", 0}});
        auto Constant1 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {1.000000f});
        auto Constant2 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {2.000000f});
        auto Power0 = makeOP<v1::Power>({Gather3, Constant2}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Constant3 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {0.000010f});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, Constant3}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 = makeOP<v1::Divide>({Constant1, Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply0 = makeOP<v1::Multiply>({Gather3, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Constant4 = makeConst(element::bf16,
                                   ov::Shape({
                                       48,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto Convert2 = makeOP<v0::Convert>({Constant4}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<v0::MatMul>({Multiply0, Convert2}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Transpose1 = makeOP<v1::Transpose>({MatMul0, {0, 2, 1}});
        auto ShapeOf3 = makeOP<v3::ShapeOf>({Transpose1}, {{"output_type", "i64"}});
        auto Gather4 = makeOP<v8::Gather>({ShapeOf3, 2, 0}, {{"batch_dims", 0}});
        auto Add1 = makeOP<v1::Add>({Gather2, Gather4}, {{"auto_broadcast", "numpy"}});
        auto Range1 = makeOP<v4::Range>({Gather2, Add1, 1}, {{"output_type", "i64"}});
        auto Clamp0 = makeOP<v0::Clamp>({Range1}, {{"min", 0.000000}, {"max", 2.000000}});
        auto ShapeOf4 = makeOP<v3::ShapeOf>({Transpose0}, {{"output_type", "i32"}});
        auto Gather5 = makeOP<v8::Gather>({ShapeOf4, 0, 0}, {{"batch_dims", 0}});
        auto Convert3 = makeOP<v0::Convert>({Gather5}, {{"destination_type", "i64"}});
        auto Add2 = makeOP<v1::Add>({Clamp0, Convert3}, {{"auto_broadcast", "numpy"}});
        auto Mod0 = makeOP<v1::Mod>({Add2, Convert3}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({Mod0, -1});
        auto ShapeOf5 = makeOP<v3::ShapeOf>({Transpose1}, {{"output_type", "i32"}});
        auto Gather6 = makeOP<v8::Gather>({ShapeOf5, -2, {0}}, {{"batch_dims", 0}});
        auto Divide1 = makeOP<v1::Divide>({Gather6, 3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod1 = makeOP<v1::Mod>({Gather6, 3}, {{"auto_broadcast", "numpy"}});
        auto Greater0 = makeOP<v1::Greater>({Mod1, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert4 = makeOP<v0::Convert>({Greater0}, {{"destination_type", "i32"}});
        auto Add3 = makeOP<v1::Add>({Divide1, Convert4}, {{"auto_broadcast", "numpy"}});
        auto Broadcast2 = makeOP<v3::Broadcast>({Add3, {2}}, {{"mode", "numpy"}});
        auto Concat2 = makeOP<v0::Concat>({Broadcast2, {-1}}, {{"axis", 0}});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Transpose1, -2, Concat2});
        auto Concat3 = makeOP<v0::Concat>({Gather0, {16l}, {3l}}, {{"axis", 0}});
        auto Broadcast3 = makeOP<v3::Broadcast>({0.000000f, Concat3}, {{"mode", "numpy"}});
        auto conv_var_0 = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 16, 3},
                                       element::f32,
                                       "cache_params.past.conv.0cache_params.present.conv.0"});
        std::shared_ptr<ov::Node> ReadValue2 = std::make_shared<v6::ReadValue>(Broadcast3, conv_var_0);
        auto Roll1 = makeOP<ov::op::v7::Roll>({ReadValue2, {-1}, {-1}});
        auto Reshape3 = makeOP<v1::Reshape>({Roll1, {-1}}, {{"special_zero", false}});
        auto ShapeOf6 = makeOP<v3::ShapeOf>({Roll1}, {{"output_type", "i64"}});
        auto ReduceProd1 = makeOP<v1::ReduceProd>({ShapeOf6, 0}, {{"keep_dims", false}});
        auto Range2 = makeOP<v4::Range>({0, ReduceProd1, 1}, {{"output_type", "i64"}});
        auto Reshape4 = makeOP<v1::Reshape>({Range2, ShapeOf6}, {{"special_zero", false}});
        auto Reshape5 = makeOP<v1::Reshape>({Reshape4, {-1, 1}}, {{"special_zero", false}});
        auto Transpose2 = makeOP<v1::Transpose>({Roll1, {2, 0, 1}});
        auto ShapeOf7 = makeOP<v3::ShapeOf>({Transpose2}, {{"output_type", "i32"}});
        auto Gather7 = makeOP<v8::Gather>({ShapeOf7, 0, 0}, {{"batch_dims", 0}});
        auto Convert5 = makeOP<v0::Convert>({Gather7}, {{"destination_type", "i64"}});
        auto Add4 = makeOP<v1::Add>({Clamp0, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Mod2 = makeOP<v1::Mod>({Add4, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({Mod2, -1});
        auto Multiply1 =
            makeOP<v1::Multiply>({VariadicSplit0->output(0), VariadicSplit0->output(2)}, {{"auto_broadcast", "numpy"}});
        auto Transpose3 = makeOP<v1::Transpose>({Multiply1, {2, 0, 1}});
        auto Reshape6 = makeOP<v1::Reshape>({Gather4, {1}}, {{"special_zero", false}});
        auto Convert6 = makeOP<v0::Convert>({Reshape6}, {{"destination_type", "i32"}});
        auto Slice0 = makeOP<v8::Slice>({ShapeOf7, {1}, {INT_MAX}, {1}, {0}});
        auto Concat4 = makeOP<v0::Concat>({Convert6, Slice0}, {{"axis", 0}});
        auto Broadcast4 = makeOP<v3::Broadcast>({Transpose3, Concat4}, {{"mode", "numpy"}});
        auto ScatterNDUpdate0 = makeOP<ov::op::v3::ScatterNDUpdate>({Transpose2, Unsqueeze1, Broadcast4});
        auto Transpose4 = makeOP<v1::Transpose>({ScatterNDUpdate0, {1, 2, 0}});
        auto Reshape7 = makeOP<v1::Reshape>({Transpose4, {-1}}, {{"special_zero", false}});
        auto ScatterNDUpdate1 = makeOP<ov::op::v3::ScatterNDUpdate>({Reshape3, Reshape5, Reshape7});
        auto Reshape8 = makeOP<v1::Reshape>({ScatterNDUpdate1, ShapeOf6}, {{"special_zero", false}});
        auto Constant5 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       16,
                                       3,
                                   }),
                                   MOCK_VALUE);
        auto Multiply2 = makeOP<v1::Multiply>({Reshape8, Constant5}, {{"auto_broadcast", "numpy"}});
        auto ReduceSum0 = makeOP<v1::ReduceSum>({Multiply2, {-1}}, {{"keep_dims", false}});
        auto Unsqueeze2 = makeOP<v0::Unsqueeze>({ReduceSum0, -1});
        auto Equal0 = makeOP<v1::Equal>({Gather4, 1ll}, {{"auto_broadcast", "numpy"}});
        auto Convert7 = makeOP<v0::Convert>({Equal0}, {{"destination_type", "f32"}});
        auto Multiply3 = makeOP<v1::Multiply>({Unsqueeze2, Convert7}, {{"auto_broadcast", "numpy"}});
        auto Reshape9 = makeConst(element::f32,
                                  ov::Shape({
                                      16,
                                      1,
                                      1,
                                      3,
                                  }),
                                  MOCK_VALUE);
        auto GroupConvolution0 = makeOP<v1::GroupConvolution>(
            {Multiply1, Reshape9},
            {{"strides", {1}}, {"pads_begin", {2}}, {"pads_end", {2}}, {"dilations", {1}}, {"auto_pad", "explicit"}});
        auto Slice1 = makeOP<v8::Slice>({GroupConvolution0, {0}, Reshape6, {1}, {2}});
        auto Multiply4 = makeOP<v1::Multiply>({Convert7, 1.000000f}, {{"auto_broadcast", "numpy"}});
        auto Subtract0 = makeOP<v1::Subtract>({1.000000f, Multiply4}, {{"auto_broadcast", "numpy"}});
        auto Multiply5 = makeOP<v1::Multiply>({Slice1, Subtract0}, {{"auto_broadcast", "numpy"}});
        auto Add5 = makeOP<v1::Add>({Multiply3, Multiply5}, {{"auto_broadcast", "numpy"}});
        auto Multiply6 = makeOP<v1::Multiply>({VariadicSplit0->output(1), Add5}, {{"auto_broadcast", "numpy"}});
        auto Constant6 = makeConst(element::bf16,
                                   ov::Shape({
                                       16,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto Convert8 = makeOP<v0::Convert>({Constant6}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<v0::MatMul>({Multiply6, Convert8}, {{"transpose_a", true}, {"transpose_b", true}});
        auto Add6 = makeOP<v1::Add>({MatMul1, Gather3}, {{"auto_broadcast", "numpy"}});
        auto Constant7 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {1.000000f});
        auto Constant8 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {2.000000f});
        auto Power1 = makeOP<v1::Power>({Add6, Constant8}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean1 = makeOP<v1::ReduceMean>({Power1, {-1}}, {{"keep_dims", true}});
        auto Constant9 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {0.000010f});
        auto Add7 = makeOP<v1::Add>({ReduceMean1, Constant9}, {{"auto_broadcast", "numpy"}});
        auto Sqrt1 = makeOP<v0::Sqrt>({Add7});
        auto Divide2 = makeOP<v1::Divide>({Constant7, Sqrt1}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply7 = makeOP<v1::Multiply>({Add6, Divide2}, {{"auto_broadcast", "numpy"}});
        auto Constant10 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert9 = makeOP<v0::Convert>({Constant10}, {{"destination_type", "f32"}});
        auto MatMul2 = makeOP<v0::MatMul>({Multiply7, Convert9}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Swish0 = makeOP<v4::Swish>({MatMul2});
        auto Constant11 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert10 = makeOP<v0::Convert>({Constant11}, {{"destination_type", "f32"}});
        auto MatMul3 = makeOP<v0::MatMul>({Multiply7, Convert10}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Multiply8 = makeOP<v1::Multiply>({Swish0, MatMul3}, {{"auto_broadcast", "numpy"}});
        auto Constant12 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        4440,
                                    }),
                                    MOCK_VALUE);
        auto Convert11 = makeOP<v0::Convert>({Constant12}, {{"destination_type", "f32"}});
        auto MatMul4 = makeOP<v0::MatMul>({Multiply8, Convert11}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add8 = makeOP<v1::Add>({Add6, MatMul4}, {{"auto_broadcast", "numpy"}});
        auto Constant13 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant14 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power2 = makeOP<v1::Power>({Add8, Constant14}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean2 = makeOP<v1::ReduceMean>({Power2, {-1}}, {{"keep_dims", true}});
        auto Constant15 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add9 = makeOP<v1::Add>({ReduceMean2, Constant15}, {{"auto_broadcast", "numpy"}});
        auto Sqrt2 = makeOP<v0::Sqrt>({Add9});
        auto Divide3 = makeOP<v1::Divide>({Constant13, Sqrt2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply9 = makeOP<v1::Multiply>({Add8, Divide3}, {{"auto_broadcast", "numpy"}});
        auto Constant16 = makeConst(element::bf16,
                                    ov::Shape({
                                        48,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert12 = makeOP<v0::Convert>({Constant16}, {{"destination_type", "f32"}});
        auto MatMul5 = makeOP<v0::MatMul>({Multiply9, Convert12}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Transpose5 = makeOP<v1::Transpose>({MatMul5, {0, 2, 1}});
        auto ShapeOf8 = makeOP<v3::ShapeOf>({Transpose5}, {{"output_type", "i32"}});
        auto Gather8 = makeOP<v8::Gather>({ShapeOf8, -2, {0}}, {{"batch_dims", 0}});
        auto Divide4 = makeOP<v1::Divide>({Gather8, 3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod3 = makeOP<v1::Mod>({Gather8, 3}, {{"auto_broadcast", "numpy"}});
        auto Greater1 = makeOP<v1::Greater>({Mod3, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert13 = makeOP<v0::Convert>({Greater1}, {{"destination_type", "i32"}});
        auto Add10 = makeOP<v1::Add>({Divide4, Convert13}, {{"auto_broadcast", "numpy"}});
        auto Broadcast5 = makeOP<v3::Broadcast>({Add10, {2}}, {{"mode", "numpy"}});
        auto Concat5 = makeOP<v0::Concat>({Broadcast5, {-1}}, {{"axis", 0}});
        auto VariadicSplit1 = makeOP<v1::VariadicSplit>({Transpose5, -2, Concat5});
        auto Concat6 = makeOP<v0::Concat>({Gather0, {16l}, {3l}}, {{"axis", 0}});
        auto Broadcast6 = makeOP<v3::Broadcast>({0.000000f, Concat6}, {{"mode", "numpy"}});
        auto conv_var_1 = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 16, 3},
                                       element::f32,
                                       "cache_params.past.conv.1cache_params.present.conv.1"});
        std::shared_ptr<ov::Node> ReadValue3 = std::make_shared<v6::ReadValue>(Broadcast6, conv_var_1);
        auto Roll2 = makeOP<ov::op::v7::Roll>({ReadValue3, {-1}, {-1}});
        auto Reshape10 = makeOP<v1::Reshape>({Roll2, {-1}}, {{"special_zero", false}});
        auto ShapeOf9 = makeOP<v3::ShapeOf>({Roll2}, {{"output_type", "i64"}});
        auto ReduceProd2 = makeOP<v1::ReduceProd>({ShapeOf9, 0}, {{"keep_dims", false}});
        auto Range3 = makeOP<v4::Range>({0, ReduceProd2, 1}, {{"output_type", "i64"}});
        auto Reshape11 = makeOP<v1::Reshape>({Range3, ShapeOf9}, {{"special_zero", false}});
        auto Reshape12 = makeOP<v1::Reshape>({Reshape11, {-1, 1}}, {{"special_zero", false}});
        auto Transpose6 = makeOP<v1::Transpose>({Roll2, {2, 0, 1}});
        auto ShapeOf10 = makeOP<v3::ShapeOf>({Transpose6}, {{"output_type", "i32"}});
        auto Gather9 = makeOP<v8::Gather>({ShapeOf10, 0, 0}, {{"batch_dims", 0}});
        auto Convert14 = makeOP<v0::Convert>({Gather9}, {{"destination_type", "i64"}});
        auto Add11 = makeOP<v1::Add>({Clamp0, Convert14}, {{"auto_broadcast", "numpy"}});
        auto Mod4 = makeOP<v1::Mod>({Add11, Convert14}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze3 = makeOP<v0::Unsqueeze>({Mod4, -1});
        auto Multiply10 =
            makeOP<v1::Multiply>({VariadicSplit1->output(0), VariadicSplit1->output(2)}, {{"auto_broadcast", "numpy"}});
        auto Transpose7 = makeOP<v1::Transpose>({Multiply10, {2, 0, 1}});
        auto Slice2 = makeOP<v8::Slice>({ShapeOf10, {1}, {INT_MAX}, {1}, {0}});
        auto Concat7 = makeOP<v0::Concat>({Convert6, Slice2}, {{"axis", 0}});
        auto Broadcast7 = makeOP<v3::Broadcast>({Transpose7, Concat7}, {{"mode", "numpy"}});
        auto ScatterNDUpdate2 = makeOP<ov::op::v3::ScatterNDUpdate>({Transpose6, Unsqueeze3, Broadcast7});
        auto Transpose8 = makeOP<v1::Transpose>({ScatterNDUpdate2, {1, 2, 0}});
        auto Reshape13 = makeOP<v1::Reshape>({Transpose8, {-1}}, {{"special_zero", false}});
        auto ScatterNDUpdate3 = makeOP<ov::op::v3::ScatterNDUpdate>({Reshape10, Reshape12, Reshape13});
        auto Reshape14 = makeOP<v1::Reshape>({ScatterNDUpdate3, ShapeOf9}, {{"special_zero", false}});
        auto Constant17 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        16,
                                        3,
                                    }),
                                    MOCK_VALUE);
        auto Multiply11 = makeOP<v1::Multiply>({Reshape14, Constant17}, {{"auto_broadcast", "numpy"}});
        auto ReduceSum1 = makeOP<v1::ReduceSum>({Multiply11, {-1}}, {{"keep_dims", false}});
        auto Unsqueeze4 = makeOP<v0::Unsqueeze>({ReduceSum1, -1});
        auto ShapeOf11 = makeOP<v3::ShapeOf>({Transpose5}, {{"output_type", "i64"}});
        auto Gather10 = makeOP<v8::Gather>({ShapeOf11, 2, 0}, {{"batch_dims", 0}});
        auto Equal1 = makeOP<v1::Equal>({Gather10, 1ll}, {{"auto_broadcast", "numpy"}});
        auto Convert15 = makeOP<v0::Convert>({Equal1}, {{"destination_type", "f32"}});
        auto Multiply12 = makeOP<v1::Multiply>({Unsqueeze4, Convert15}, {{"auto_broadcast", "numpy"}});
        auto Reshape15 = makeConst(element::f32,
                                   ov::Shape({
                                       16,
                                       1,
                                       1,
                                       3,
                                   }),
                                   MOCK_VALUE);
        auto GroupConvolution1 = makeOP<v1::GroupConvolution>(
            {Multiply10, Reshape15},
            {{"strides", {1}}, {"pads_begin", {2}}, {"pads_end", {2}}, {"dilations", {1}}, {"auto_pad", "explicit"}});
        auto Reshape16 = makeOP<v1::Reshape>({Gather10, {1}}, {{"special_zero", false}});
        auto Slice3 = makeOP<v8::Slice>({GroupConvolution1, {0}, Reshape16, {1}, {2}});
        auto Multiply13 = makeOP<v1::Multiply>({Convert15, 1.000000f}, {{"auto_broadcast", "numpy"}});
        auto Subtract1 = makeOP<v1::Subtract>({1.000000f, Multiply13}, {{"auto_broadcast", "numpy"}});
        auto Multiply14 = makeOP<v1::Multiply>({Slice3, Subtract1}, {{"auto_broadcast", "numpy"}});
        auto Add12 = makeOP<v1::Add>({Multiply12, Multiply14}, {{"auto_broadcast", "numpy"}});
        auto Multiply15 = makeOP<v1::Multiply>({VariadicSplit1->output(1), Add12}, {{"auto_broadcast", "numpy"}});
        auto Constant18 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert16 = makeOP<v0::Convert>({Constant18}, {{"destination_type", "f32"}});
        auto MatMul6 = makeOP<v0::MatMul>({Multiply15, Convert16}, {{"transpose_a", true}, {"transpose_b", true}});
        auto Add13 = makeOP<v1::Add>({MatMul6, Add8}, {{"auto_broadcast", "numpy"}});
        auto Constant19 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant20 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power3 = makeOP<v1::Power>({Add13, Constant20}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean3 = makeOP<v1::ReduceMean>({Power3, {-1}}, {{"keep_dims", true}});
        auto Constant21 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add14 = makeOP<v1::Add>({ReduceMean3, Constant21}, {{"auto_broadcast", "numpy"}});
        auto Sqrt3 = makeOP<v0::Sqrt>({Add14});
        auto Divide5 = makeOP<v1::Divide>({Constant19, Sqrt3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply16 = makeOP<v1::Multiply>({Add13, Divide5}, {{"auto_broadcast", "numpy"}});
        auto Constant22 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert17 = makeOP<v0::Convert>({Constant22}, {{"destination_type", "f32"}});
        auto MatMul7 = makeOP<v0::MatMul>({Multiply16, Convert17}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Swish1 = makeOP<v4::Swish>({MatMul7});
        auto Constant23 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert18 = makeOP<v0::Convert>({Constant23}, {{"destination_type", "f32"}});
        auto MatMul8 = makeOP<v0::MatMul>({Multiply16, Convert18}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Multiply17 = makeOP<v1::Multiply>({Swish1, MatMul8}, {{"auto_broadcast", "numpy"}});
        auto Constant24 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        4440,
                                    }),
                                    MOCK_VALUE);
        auto Convert19 = makeOP<v0::Convert>({Constant24}, {{"destination_type", "f32"}});
        auto MatMul9 = makeOP<v0::MatMul>({Multiply17, Convert19}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add15 = makeOP<v1::Add>({Add13, MatMul9}, {{"auto_broadcast", "numpy"}});
        auto Constant25 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant26 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power4 = makeOP<v1::Power>({Add15, Constant26}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean4 = makeOP<v1::ReduceMean>({Power4, {-1}}, {{"keep_dims", true}});
        auto Constant27 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add16 = makeOP<v1::Add>({ReduceMean4, Constant27}, {{"auto_broadcast", "numpy"}});
        auto Sqrt4 = makeOP<v0::Sqrt>({Add16});
        auto Divide6 = makeOP<v1::Divide>({Constant25, Sqrt4}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply18 = makeOP<v1::Multiply>({Add15, Divide6}, {{"auto_broadcast", "numpy"}});
        auto Constant28 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert20 = makeOP<v0::Convert>({Constant28}, {{"destination_type", "f32"}});
        auto MatMul10 = makeOP<v0::MatMul>({Multiply18, Convert20}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape17 = makeOP<v1::Reshape>({MatMul10, {0, 0, 4, 4}}, {{"special_zero", true}});
        auto Constant29 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant30 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power5 = makeOP<v1::Power>({Reshape17, Constant30}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean5 = makeOP<v1::ReduceMean>({Power5, {-1}}, {{"keep_dims", true}});
        auto Constant31 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add17 = makeOP<v1::Add>({ReduceMean5, Constant31}, {{"auto_broadcast", "numpy"}});
        auto Sqrt5 = makeOP<v0::Sqrt>({Add17});
        auto Divide7 = makeOP<v1::Divide>({Constant29, Sqrt5}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply19 = makeOP<v1::Multiply>({Reshape17, Divide7}, {{"auto_broadcast", "numpy"}});
        auto Transpose9 = makeOP<v1::Transpose>({Multiply19, {0, 2, 1, 3}});
        auto Convert21 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       2,
                                       1,
                                   }),
                                   {1.000000f, 0.001000f});
        auto Unsqueeze5 = makeOP<v0::Unsqueeze>({Range1, 0});
        auto Unsqueeze6 = makeOP<v0::Unsqueeze>({Unsqueeze5, 1});
        auto Convert22 = makeOP<v0::Convert>({Unsqueeze6}, {{"destination_type", "f32"}});
        auto MatMul11 = makeOP<v0::MatMul>({Convert21, Convert22}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose10 = makeOP<v1::Transpose>({MatMul11, {0, 2, 1}});
        auto Concat8 = makeOP<v0::Concat>({Transpose10, Transpose10}, {{"axis", -1}});
        auto Transpose11_rope = makeOP<v1::Transpose>({Concat8, {1, 0, 2}});
        auto Cos0 = makeOP<v0::Cos>({Transpose11_rope});
        auto Unsqueeze7 = makeOP<v0::Unsqueeze>({Cos0, 1});
        auto Multiply20 = makeOP<v1::Multiply>({Transpose9, Unsqueeze7}, {{"auto_broadcast", "numpy"}});
        auto Slice4 = makeOP<v8::Slice>({Transpose9, {2}, {LLONG_MAX}, {1}, {3}});
        auto Convert23 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply21 = makeOP<v1::Multiply>({Slice4, Convert23}, {{"auto_broadcast", "numpy"}});
        auto Slice5 = makeOP<v8::Slice>({Transpose9, {0}, {2}, {1}, {3}});
        auto Concat9 = makeOP<v0::Concat>({Multiply21, Slice5}, {{"axis", -1}});
        auto Sin0 = makeOP<v0::Sin>({Transpose11_rope});
        auto Unsqueeze8 = makeOP<v0::Unsqueeze>({Sin0, 1});
        auto Multiply22 = makeOP<v1::Multiply>({Concat9, Unsqueeze8}, {{"auto_broadcast", "numpy"}});
        auto Add18 = makeOP<v1::Add>({Multiply20, Multiply22}, {{"auto_broadcast", "numpy"}});
        auto Constant32 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert24 = makeOP<v0::Convert>({Constant32}, {{"destination_type", "f32"}});
        auto MatMul12 = makeOP<v0::MatMul>({Multiply18, Convert24}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape18 = makeOP<v1::Reshape>({MatMul12, {0, 0, 4, 4}}, {{"special_zero", true}});
        auto Constant33 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant34 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power6 = makeOP<v1::Power>({Reshape18, Constant34}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean6 = makeOP<v1::ReduceMean>({Power6, {-1}}, {{"keep_dims", true}});
        auto Constant35 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add19 = makeOP<v1::Add>({ReduceMean6, Constant35}, {{"auto_broadcast", "numpy"}});
        auto Sqrt6 = makeOP<v0::Sqrt>({Add19});
        auto Divide8 = makeOP<v1::Divide>({Constant33, Sqrt6}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply23 = makeOP<v1::Multiply>({Reshape18, Divide8}, {{"auto_broadcast", "numpy"}});
        auto Transpose11 = makeOP<v1::Transpose>({Multiply23, {0, 2, 1, 3}});
        auto Multiply24 = makeOP<v1::Multiply>({Transpose11, Unsqueeze7}, {{"auto_broadcast", "numpy"}});
        auto Slice6 = makeOP<v8::Slice>({Transpose11, {2}, {LLONG_MAX}, {1}, {3}});
        auto Convert25 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply25 = makeOP<v1::Multiply>({Slice6, Convert25}, {{"auto_broadcast", "numpy"}});
        auto Slice7 = makeOP<v8::Slice>({Transpose11, {0}, {2}, {1}, {3}});
        auto Concat10 = makeOP<v0::Concat>({Multiply25, Slice7}, {{"axis", -1}});
        auto Multiply26 = makeOP<v1::Multiply>({Concat10, Unsqueeze8}, {{"auto_broadcast", "numpy"}});
        auto Add20 = makeOP<v1::Add>({Multiply24, Multiply26}, {{"auto_broadcast", "numpy"}});
        auto Concat11 = makeOP<v0::Concat>({Gather1, Add20}, {{"axis", -2}});
        auto Concat12 = makeOP<v0::Concat>({Gather0, {4l}, {0l}, {4l}}, {{"axis", 0}});
        auto Broadcast8 = makeOP<v3::Broadcast>({0.000000f, Concat12}, {{"mode", "numpy"}});
        auto value_var = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 4, DYN, 4},
                                       element::f32,
                                       "cache_params.past.value.0cache_params.present.value.0"});
        std::shared_ptr<ov::Node> ReadValue4 = std::make_shared<v6::ReadValue>(Broadcast8, value_var);
        auto Gather11 = makeOP<v8::Gather>({ReadValue4, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant36 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert26 = makeOP<v0::Convert>({Constant36}, {{"destination_type", "f32"}});
        auto MatMul13 = makeOP<v0::MatMul>({Multiply18, Convert26}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape19 = makeOP<v1::Reshape>({MatMul13, {0, 0, 4, 4}}, {{"special_zero", true}});
        auto Transpose12 = makeOP<v1::Transpose>({Reshape19, {0, 2, 1, 3}});
        auto Concat13 = makeOP<v0::Concat>({Gather11, Transpose12}, {{"axis", -2}});
        auto Broadcast9 = makeConst(element::boolean, ov::Shape({}), {1});
        auto Gather12 = makeOP<v0::Squeeze>({Reshape6, 0});
        auto Add21 = makeOP<v1::Add>({Gather12, Gather2}, {{"auto_broadcast", "numpy"}});
        auto Range4 = makeOP<v4::Range>({0, Add21, 1}, {{"output_type", "i64"}});
        auto Unsqueeze9 = makeOP<v0::Unsqueeze>({Range4, 0});
        auto Unsqueeze10 = makeOP<v0::Unsqueeze>({Unsqueeze9, 1});
        auto Unsqueeze11 = makeOP<v0::Unsqueeze>({Unsqueeze10, 2});
        auto Unsqueeze12 = makeOP<v0::Unsqueeze>({Unsqueeze6, 3});
        auto LessEqual0 = makeOP<v1::LessEqual>({Unsqueeze11, Unsqueeze12}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd0 = makeOP<v13::BitwiseAnd>({Broadcast9, LessEqual0}, {{"auto_broadcast", "numpy"}});
        auto Convert27 = makeOP<v0::Convert>({attention_mask}, {{"destination_type", "boolean"}});
        auto Subtract2 = makeOP<v1::Subtract>({Add21, Gather4}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze13 = makeOP<v0::Unsqueeze>({Subtract2, 0});
        auto Concat25 = makeOP<v0::Concat>({{0l}, Unsqueeze13}, {{"axis", 0}});
        auto Reshape20 = makeOP<v1::Reshape>({Concat25, {-1, 2}}, {{"special_zero", false}});
        auto Split0 = makeOP<v1::Split>({Reshape20, 1}, {{"num_splits", 2}});
        auto Squeeze0 = makeOP<v0::Squeeze>({Split0->output(0), 1});
        auto Concat14 = makeOP<v0::Concat>({{0l}, Squeeze0}, {{"axis", 0}});
        auto Squeeze1 = makeOP<v0::Squeeze>({Split0->output(1), 1});
        auto Concat15 = makeOP<v0::Concat>({{0l}, Squeeze1}, {{"axis", 0}});
        auto Convert28 = makeConst(element::boolean, ov::Shape({}), {0});
        auto Pad0 = makeOP<v12::Pad>({Convert27, Concat14, Concat15, Convert28}, {{"pad_mode", "constant"}});
        auto ShapeOf12 = makeOP<v3::ShapeOf>({Pad0}, {{"output_type", "i32"}});
        auto ReduceProd3 = makeOP<v1::ReduceProd>({ShapeOf12, 0}, {{"keep_dims", true}});
        auto Concat16 = makeOP<v0::Concat>({ReduceProd3, {-1}}, {{"axis", 0}});
        auto Reshape21 = makeOP<v1::Reshape>({Pad0, Concat16}, {{"special_zero", true}});
        auto Convert29 = makeOP<v0::Convert>({Unsqueeze11}, {{"destination_type", "i32"}});
        auto Gather13 = makeOP<v8::Gather>({ShapeOf3, 0, 0}, {{"batch_dims", 0}});
        auto Range5 = makeOP<v4::Range>({0, Gather13, 1}, {{"output_type", "i64"}});
        auto Unsqueeze14 = makeOP<v0::Unsqueeze>({Range5, 1});
        auto Unsqueeze15 = makeOP<v0::Unsqueeze>({Unsqueeze14, 2});
        auto Unsqueeze16 = makeOP<v0::Unsqueeze>({Unsqueeze15, 3});
        auto Convert30 = makeOP<v0::Convert>({Unsqueeze16}, {{"destination_type", "i32"}});
        auto Split1 = makeOP<v1::Split>({ShapeOf12, 0}, {{"num_splits", 2}});
        auto Multiply27 = makeOP<v1::Multiply>({Convert30, Split1->output(1)}, {{"auto_broadcast", "numpy"}});
        auto Add22 = makeOP<v1::Add>({Convert29, Multiply27}, {{"auto_broadcast", "numpy"}});
        auto Gather14 = makeOP<v8::Gather>({Reshape21, Add22, 0}, {{"batch_dims", 0}});
        auto Reshape22 = makeOP<v1::Reshape>({Gather14, {-1}}, {{"special_zero", false}});
        auto ShapeOf13 = makeOP<v3::ShapeOf>({Add22}, {{"output_type", "i32"}});
        auto Reshape23 = makeOP<v1::Reshape>({Reshape22, ShapeOf13}, {{"special_zero", false}});
        auto BitwiseAnd1 = makeOP<v13::BitwiseAnd>({BitwiseAnd0, Reshape23}, {{"auto_broadcast", "numpy"}});
        auto Reshape24 = makeOP<v1::Reshape>({Gather13, {1}}, {{"special_zero", false}});
        auto Unsqueeze17 = makeOP<v0::Unsqueeze>({Add21, 0});
        auto Concat26 = makeOP<v0::Concat>({Reshape24, {1l}, Reshape6, Unsqueeze17}, {{"axis", 0}});
        auto Broadcast10 = makeOP<v3::Broadcast>({BitwiseAnd1, Concat26}, {{"mode", "bidirectional"}});
        auto Reshape25 = makeOP<v1::Reshape>({Gather2, {1}}, {{"special_zero", false}});
        auto ShapeOf14 = makeOP<v3::ShapeOf>({Add20}, {{"output_type", "i64"}});
        auto Gather15 = makeOP<v8::Gather>({ShapeOf14, {2}, 0}, {{"batch_dims", 0}});
        auto Add23 = makeOP<v1::Add>({Reshape25, Gather15}, {{"auto_broadcast", "numpy"}});
        auto Slice8 = makeOP<v8::Slice>({Broadcast10, {0}, Add23, {1}, {3}});
        auto ScaledDotProductAttention =
            makeOP<v13::ScaledDotProductAttention>({Add18, Concat11, Concat13, Slice8, 0.500000f}, {{"causal", false}});
        auto Transpose13 = makeOP<v1::Transpose>({ScaledDotProductAttention, {0, 2, 1, 3}});
        auto ShapeOf15 = makeOP<v3::ShapeOf>({Multiply18}, {{"output_type", "i64"}});
        auto Gather16 = makeOP<v8::Gather>({ShapeOf15, {0, 1}, 0}, {{"batch_dims", 0}});
        auto Concat27 = makeOP<v0::Concat>({Gather16, {-1l}}, {{"axis", 0}});
        auto Reshape26 = makeOP<v1::Reshape>({Transpose13, Concat27}, {{"special_zero", false}});
        auto Constant37 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert31 = makeOP<v0::Convert>({Constant37}, {{"destination_type", "f32"}});
        auto MatMul14 = makeOP<v0::MatMul>({Reshape26, Convert31}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add24 = makeOP<v1::Add>({MatMul14, Add15}, {{"auto_broadcast", "numpy"}});
        auto Constant38 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant39 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power7 = makeOP<v1::Power>({Add24, Constant39}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean7 = makeOP<v1::ReduceMean>({Power7, {-1}}, {{"keep_dims", true}});
        auto Constant40 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add25 = makeOP<v1::Add>({ReduceMean7, Constant40}, {{"auto_broadcast", "numpy"}});
        auto Sqrt7 = makeOP<v0::Sqrt>({Add25});
        auto Divide9 = makeOP<v1::Divide>({Constant38, Sqrt7}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply28 = makeOP<v1::Multiply>({Add24, Divide9}, {{"auto_broadcast", "numpy"}});
        auto Constant41 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert32 = makeOP<v0::Convert>({Constant41}, {{"destination_type", "f32"}});
        auto MatMul15 = makeOP<v0::MatMul>({Multiply28, Convert32}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Swish2 = makeOP<v4::Swish>({MatMul15});
        auto Constant42 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert33 = makeOP<v0::Convert>({Constant42}, {{"destination_type", "f32"}});
        auto MatMul16 = makeOP<v0::MatMul>({Multiply28, Convert33}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Multiply29 = makeOP<v1::Multiply>({Swish2, MatMul16}, {{"auto_broadcast", "numpy"}});
        auto Constant43 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        4440,
                                    }),
                                    MOCK_VALUE);
        auto Convert34 = makeOP<v0::Convert>({Constant43}, {{"destination_type", "f32"}});
        auto MatMul17 = makeOP<v0::MatMul>({Multiply29, Convert34}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add26 = makeOP<v1::Add>({Add24, MatMul17}, {{"auto_broadcast", "numpy"}});
        auto Constant44 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant45 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power8 = makeOP<v1::Power>({Add26, Constant45}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean8 = makeOP<v1::ReduceMean>({Power8, {-1}}, {{"keep_dims", true}});
        auto Constant46 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add27 = makeOP<v1::Add>({ReduceMean8, Constant46}, {{"auto_broadcast", "numpy"}});
        auto Sqrt8 = makeOP<v0::Sqrt>({Add27});
        auto Divide10 = makeOP<v1::Divide>({Constant44, Sqrt8}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply30 = makeOP<v1::Multiply>({Add26, Divide10}, {{"auto_broadcast", "numpy"}});
        auto Constant47 = makeConst(element::bf16,
                                    ov::Shape({
                                        48,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert35 = makeOP<v0::Convert>({Constant47}, {{"destination_type", "f32"}});
        auto MatMul18 = makeOP<v0::MatMul>({Multiply30, Convert35}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Transpose14 = makeOP<v1::Transpose>({MatMul18, {0, 2, 1}});
        auto ShapeOf16 = makeOP<v3::ShapeOf>({Transpose14}, {{"output_type", "i32"}});
        auto Gather17 = makeOP<v8::Gather>({ShapeOf16, -2, {0}}, {{"batch_dims", 0}});
        auto Divide11 = makeOP<v1::Divide>({Gather17, 3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod5 = makeOP<v1::Mod>({Gather17, 3}, {{"auto_broadcast", "numpy"}});
        auto Greater2 = makeOP<v1::Greater>({Mod5, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert36 = makeOP<v0::Convert>({Greater2}, {{"destination_type", "i32"}});
        auto Add28 = makeOP<v1::Add>({Divide11, Convert36}, {{"auto_broadcast", "numpy"}});
        auto Broadcast11 = makeOP<v3::Broadcast>({Add28, {2}}, {{"mode", "numpy"}});
        auto Concat17 = makeOP<v0::Concat>({Broadcast11, {-1}}, {{"axis", 0}});
        auto VariadicSplit2 = makeOP<v1::VariadicSplit>({Transpose14, -2, Concat17});
        auto Multiply31 =
            makeOP<v1::Multiply>({VariadicSplit2->output(0), VariadicSplit2->output(2)}, {{"auto_broadcast", "numpy"}});
        auto Transpose15 = makeOP<v1::Transpose>({Multiply31, {2, 0, 1}});
        auto Slice9 = makeOP<v8::Slice>({ShapeOf4, {1}, {INT_MAX}, {1}, {0}});
        auto Concat18 = makeOP<v0::Concat>({Convert6, Slice9}, {{"axis", 0}});
        auto Broadcast12 = makeOP<v3::Broadcast>({Transpose15, Concat18}, {{"mode", "numpy"}});
        auto ScatterNDUpdate4 = makeOP<ov::op::v3::ScatterNDUpdate>({Transpose0, Unsqueeze0, Broadcast12});
        auto Transpose16 = makeOP<v1::Transpose>({ScatterNDUpdate4, {1, 2, 0}});
        auto Reshape27 = makeOP<v1::Reshape>({Transpose16, {-1}}, {{"special_zero", false}});
        auto ScatterNDUpdate5 = makeOP<ov::op::v3::ScatterNDUpdate>({Reshape0, Reshape2, Reshape27});
        auto Reshape28 = makeOP<v1::Reshape>({ScatterNDUpdate5, ShapeOf1}, {{"special_zero", false}});
        auto Gather18 = makeOP<v8::Gather>({ShapeOf15, 1, 0}, {{"batch_dims", 0}});
        auto Equal2 = makeOP<v1::Equal>({Gather18, 1ll}, {{"auto_broadcast", "numpy"}});
        auto Convert37 = makeOP<v0::Convert>({Equal2}, {{"destination_type", "f32"}});
        auto Multiply32 = makeOP<v1::Multiply>({Reshape28, Convert37}, {{"auto_broadcast", "numpy"}});
        auto Subtract3 = makeOP<v1::Subtract>({3ll, Gather18}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze18 = makeOP<v0::Unsqueeze>({Subtract3, 0});
        auto Concat28 = makeOP<v0::Concat>({Unsqueeze18, {0l}}, {{"axis", 0}});
        auto Reshape29 = makeOP<v1::Reshape>({Concat28, {-1, 2}}, {{"special_zero", false}});
        auto Split2 = makeOP<v1::Split>({Reshape29, 1}, {{"num_splits", 2}});
        auto Squeeze2 = makeOP<v0::Squeeze>({Split2->output(0), 1});
        auto Concat19 = makeOP<v0::Concat>({{0l, 0l}, Squeeze2}, {{"axis", 0}});
        auto Squeeze3 = makeOP<v0::Squeeze>({Split2->output(1), 1});
        auto Concat20 = makeOP<v0::Concat>({{0l, 0l}, Squeeze3}, {{"axis", 0}});
        auto Pad1 = makeOP<v12::Pad>({Multiply31, Concat19, Concat20, 0.000000f}, {{"pad_mode", "constant"}});
        auto Multiply33 = makeOP<v1::Multiply>({Convert37, 1.000000f}, {{"auto_broadcast", "numpy"}});
        auto Subtract4 = makeOP<v1::Subtract>({1.000000f, Multiply33}, {{"auto_broadcast", "numpy"}});
        auto Multiply34 = makeOP<v1::Multiply>({Pad1, Subtract4}, {{"auto_broadcast", "numpy"}});
        auto Add29 = makeOP<v1::Add>({Multiply32, Multiply34}, {{"auto_broadcast", "numpy"}});
        auto Broadcast13 = makeOP<v3::Broadcast>({Add29, ShapeOf1}, {{"mode", "numpy"}});
        auto Multiply35 = makeOP<v1::Multiply>({Reshape14, Convert15}, {{"auto_broadcast", "numpy"}});
        auto Subtract5 = makeOP<v1::Subtract>({3ll, Gather10}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze19 = makeOP<v0::Unsqueeze>({Subtract5, 0});
        auto Concat29 = makeOP<v0::Concat>({Unsqueeze19, {0l}}, {{"axis", 0}});
        auto Reshape30 = makeOP<v1::Reshape>({Concat29, {-1, 2}}, {{"special_zero", false}});
        auto Split3 = makeOP<v1::Split>({Reshape30, 1}, {{"num_splits", 2}});
        auto Squeeze4 = makeOP<v0::Squeeze>({Split3->output(0), 1});
        auto Concat21 = makeOP<v0::Concat>({{0l, 0l}, Squeeze4}, {{"axis", 0}});
        auto Squeeze5 = makeOP<v0::Squeeze>({Split3->output(1), 1});
        auto Concat22 = makeOP<v0::Concat>({{0l, 0l}, Squeeze5}, {{"axis", 0}});
        auto Pad2 = makeOP<v12::Pad>({Multiply10, Concat21, Concat22, 0.000000f}, {{"pad_mode", "constant"}});
        auto Multiply36 = makeOP<v1::Multiply>({Pad2, Subtract1}, {{"auto_broadcast", "numpy"}});
        auto Add30 = makeOP<v1::Add>({Multiply35, Multiply36}, {{"auto_broadcast", "numpy"}});
        auto Broadcast14 = makeOP<v3::Broadcast>({Add30, ShapeOf9}, {{"mode", "numpy"}});
        auto Multiply37 = makeOP<v1::Multiply>({Reshape8, Convert7}, {{"auto_broadcast", "numpy"}});
        auto Subtract6 = makeOP<v1::Subtract>({3ll, Gather4}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze20 = makeOP<v0::Unsqueeze>({Subtract6, 0});
        auto Concat30 = makeOP<v0::Concat>({Unsqueeze20, {0l}}, {{"axis", 0}});
        auto Reshape31 = makeOP<v1::Reshape>({Concat30, {-1, 2}}, {{"special_zero", false}});
        auto Split4 = makeOP<v1::Split>({Reshape31, 1}, {{"num_splits", 2}});
        auto Squeeze6 = makeOP<v0::Squeeze>({Split4->output(0), 1});
        auto Concat23 = makeOP<v0::Concat>({{0l, 0l}, Squeeze6}, {{"axis", 0}});
        auto Squeeze7 = makeOP<v0::Squeeze>({Split4->output(1), 1});
        auto Concat24 = makeOP<v0::Concat>({{0l, 0l}, Squeeze7}, {{"axis", 0}});
        auto Pad3 = makeOP<v12::Pad>({Multiply1, Concat23, Concat24, 0.000000f}, {{"pad_mode", "constant"}});
        auto Multiply38 = makeOP<v1::Multiply>({Pad3, Subtract0}, {{"auto_broadcast", "numpy"}});
        auto Add31 = makeOP<v1::Add>({Multiply37, Multiply38}, {{"auto_broadcast", "numpy"}});
        auto Broadcast15 = makeOP<v3::Broadcast>({Add31, ShapeOf6}, {{"mode", "numpy"}});

        auto Assign0 = std::make_shared<v6::Assign>(Broadcast14, conv_var_1);
        auto Assign1 = std::make_shared<v6::Assign>(Broadcast13, conv_var_2);
        auto Assign2 = std::make_shared<v6::Assign>(Broadcast15, conv_var_0);
        auto Assign3 = std::make_shared<v6::Assign>(Concat13, value_var);
        auto Assign4 = std::make_shared<v6::Assign>(Concat11, key_var);

        auto res = make_shared<v0::Result>(ScaledDotProductAttention);
        model = std::make_shared<ov::Model>(OutputVector{res},
                                            SinkVector{Assign0, Assign1, Assign2, Assign3, Assign4},
                                            params);
        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "inputs_ids");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");

        auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), {0});
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), {0});
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), {0});
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});
        auto qq_bias = makeConst(element::u8, ov::Shape({0}), {0});
        auto qq_bias_begins = makeConst(element::i32, ov::Shape({0}), {0});
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({input_ids, 1});
        auto ShapeOf0 = makeOP<v3::ShapeOf>({Unsqueeze0}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});
        auto Concat0 = makeOP<v0::Concat>({Gather0, {16l}, {3l}}, {{"axis", 0}});
        auto Broadcast0 = makeOP<v3::Broadcast>({0.000000f, Concat0}, {{"mode", "numpy"}});
        auto conv_var_2 = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 16, 3},
                                       element::f32,
                                       "cache_params.past.conv.2cache_params.present.conv.2"});
        std::shared_ptr<ov::Node> ReadValue0 = std::make_shared<v6::ReadValue>(Broadcast0, conv_var_2);
        auto Roll0 = makeOP<ov::op::v7::Roll>({ReadValue0, {-1}, {-1}});
        auto Reshape0 = makeOP<v1::Reshape>({Roll0, {-1}}, {{"special_zero", false}});
        auto ShapeOf1 = makeOP<v3::ShapeOf>({Roll0}, {{"output_type", "i64"}});
        auto ReduceProd0 = makeOP<v1::ReduceProd>({ShapeOf1, 0}, {{"keep_dims", false}});
        auto Range0 = makeOP<v4::Range>({0, ReduceProd0, 1}, {{"output_type", "i64"}});
        auto Reshape1 = makeOP<v1::Reshape>({Range0, ShapeOf1}, {{"special_zero", false}});
        auto Reshape2 = makeOP<v1::Reshape>({Reshape1, {-1, 1}}, {{"special_zero", false}});
        auto Transpose0 = makeOP<v1::Transpose>({Roll0, {2, 0, 1}});
        auto ShapeOf2 = makeOP<v3::ShapeOf>({Unsqueeze0}, {{"output_type", "i64"}});
        auto Gather1 = makeOP<v8::Gather>({ShapeOf2, 1, 0}, {{"batch_dims", 0}});
        auto Convert0 = makeOP<v0::Convert>({Gather1}, {{"destination_type", "i32"}});
        auto Subtract0 = makeOP<v1::Subtract>({max_context_len, Convert0}, {{"auto_broadcast", "numpy"}});
        auto Convert1 = makeOP<v0::Convert>({Subtract0}, {{"destination_type", "i64"}});
        auto Constant0 = makeConst(element::bf16,
                                   ov::Shape({
                                       65536,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto Convert2 = makeOP<v0::Convert>({Constant0}, {{"destination_type", "f32"}});
        auto Convert3 = makeOP<v0::Convert>({Unsqueeze0}, {{"destination_type", "i32"}});
        auto Gather2 = makeOP<v8::Gather>({Convert2, Convert3, 0}, {{"batch_dims", 0}});
        auto Constant1 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {1.000000f});
        auto Constant2 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {2.000000f});
        auto Power0 = makeOP<v1::Power>({Gather2, Constant2}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Constant3 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {0.000010f});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, Constant3}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 = makeOP<v1::Divide>({Constant1, Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply0 = makeOP<v1::Multiply>({Gather2, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Constant4 = makeConst(element::bf16,
                                   ov::Shape({
                                       48,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto Convert4 = makeOP<v0::Convert>({Constant4}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<v0::MatMul>({Multiply0, Convert4}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Transpose1 = makeOP<v1::Transpose>({MatMul0, {0, 2, 1}});
        auto ShapeOf3 = makeOP<v3::ShapeOf>({Transpose1}, {{"output_type", "i64"}});
        auto Gather3 = makeOP<v8::Gather>({ShapeOf3, 2, 0}, {{"batch_dims", 0}});
        auto Add1 = makeOP<v1::Add>({Convert1, Gather3}, {{"auto_broadcast", "numpy"}});
        auto Range1 = makeOP<v4::Range>({Convert1, Add1, 1}, {{"output_type", "i64"}});
        auto Clamp0 = makeOP<v0::Clamp>({Range1}, {{"min", 0.000000}, {"max", 2.000000}});
        auto ShapeOf4 = makeOP<v3::ShapeOf>({Transpose0}, {{"output_type", "i32"}});
        auto Gather4 = makeOP<v8::Gather>({ShapeOf4, 0, 0}, {{"batch_dims", 0}});
        auto Convert5 = makeOP<v0::Convert>({Gather4}, {{"destination_type", "i64"}});
        auto Add2 = makeOP<v1::Add>({Clamp0, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Mod0 = makeOP<v1::Mod>({Add2, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({Mod0, -1});
        auto ShapeOf5 = makeOP<v3::ShapeOf>({Transpose1}, {{"output_type", "i32"}});
        auto Gather5 = makeOP<v8::Gather>({ShapeOf5, -2, {0}}, {{"batch_dims", 0}});
        auto Divide1 = makeOP<v1::Divide>({Gather5, 3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod1 = makeOP<v1::Mod>({Gather5, 3}, {{"auto_broadcast", "numpy"}});
        auto Greater0 = makeOP<v1::Greater>({Mod1, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert6 = makeOP<v0::Convert>({Greater0}, {{"destination_type", "i32"}});
        auto Add3 = makeOP<v1::Add>({Divide1, Convert6}, {{"auto_broadcast", "numpy"}});
        auto Broadcast1 = makeOP<v3::Broadcast>({Add3, {2}}, {{"mode", "numpy"}});
        auto Concat1 = makeOP<v0::Concat>({Broadcast1, {-1}}, {{"axis", 0}});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Transpose1, -2, Concat1});
        auto Concat2 = makeOP<v0::Concat>({Gather0, {16l}, {3l}}, {{"axis", 0}});
        auto Broadcast2 = makeOP<v3::Broadcast>({0.000000f, Concat2}, {{"mode", "numpy"}});
        auto conv_var_0 = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 16, 3},
                                       element::f32,
                                       "cache_params.past.conv.0cache_params.present.conv.0"});
        std::shared_ptr<ov::Node> ReadValue1 = std::make_shared<v6::ReadValue>(Broadcast2, conv_var_0);
        auto Roll1 = makeOP<ov::op::v7::Roll>({ReadValue1, {-1}, {-1}});
        auto Reshape3 = makeOP<v1::Reshape>({Roll1, {-1}}, {{"special_zero", false}});
        auto ShapeOf6 = makeOP<v3::ShapeOf>({Roll1}, {{"output_type", "i64"}});
        auto ReduceProd1 = makeOP<v1::ReduceProd>({ShapeOf6, 0}, {{"keep_dims", false}});
        auto Range2 = makeOP<v4::Range>({0, ReduceProd1, 1}, {{"output_type", "i64"}});
        auto Reshape4 = makeOP<v1::Reshape>({Range2, ShapeOf6}, {{"special_zero", false}});
        auto Reshape5 = makeOP<v1::Reshape>({Reshape4, {-1, 1}}, {{"special_zero", false}});
        auto Transpose2 = makeOP<v1::Transpose>({Roll1, {2, 0, 1}});
        auto ShapeOf7 = makeOP<v3::ShapeOf>({Transpose2}, {{"output_type", "i32"}});
        auto Gather6 = makeOP<v8::Gather>({ShapeOf7, 0, 0}, {{"batch_dims", 0}});
        auto Convert7 = makeOP<v0::Convert>({Gather6}, {{"destination_type", "i64"}});
        auto Add4 = makeOP<v1::Add>({Clamp0, Convert7}, {{"auto_broadcast", "numpy"}});
        auto Mod2 = makeOP<v1::Mod>({Add4, Convert7}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze2 = makeOP<v0::Unsqueeze>({Mod2, -1});
        auto Multiply1 =
            makeOP<v1::Multiply>({VariadicSplit0->output(0), VariadicSplit0->output(2)}, {{"auto_broadcast", "numpy"}});
        auto Transpose3 = makeOP<v1::Transpose>({Multiply1, {2, 0, 1}});
        auto Reshape6 = makeOP<v1::Reshape>({Gather3, {1}}, {{"special_zero", false}});
        auto Convert8 = makeOP<v0::Convert>({Reshape6}, {{"destination_type", "i32"}});
        auto Slice0 = makeOP<v8::Slice>({ShapeOf7, {1}, {INT_MAX}, {1}, {0}});
        auto Concat3 = makeOP<v0::Concat>({Convert8, Slice0}, {{"axis", 0}});
        auto Broadcast3 = makeOP<v3::Broadcast>({Transpose3, Concat3}, {{"mode", "numpy"}});
        auto ScatterNDUpdate0 = makeOP<ov::op::v3::ScatterNDUpdate>({Transpose2, Unsqueeze2, Broadcast3});
        auto Transpose4 = makeOP<v1::Transpose>({ScatterNDUpdate0, {1, 2, 0}});
        auto Reshape7 = makeOP<v1::Reshape>({Transpose4, {-1}}, {{"special_zero", false}});
        auto ScatterNDUpdate1 = makeOP<ov::op::v3::ScatterNDUpdate>({Reshape3, Reshape5, Reshape7});
        auto Reshape8 = makeOP<v1::Reshape>({ScatterNDUpdate1, ShapeOf6}, {{"special_zero", false}});
        auto Constant5 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       16,
                                       3,
                                   }),
                                   MOCK_VALUE);
        auto Multiply2 = makeOP<v1::Multiply>({Reshape8, Constant5}, {{"auto_broadcast", "numpy"}});
        auto ReduceSum0 = makeOP<v1::ReduceSum>({Multiply2, {-1}}, {{"keep_dims", false}});
        auto Unsqueeze3 = makeOP<v0::Unsqueeze>({ReduceSum0, -1});
        auto Equal0 = makeOP<v1::Equal>({Gather3, 1ll}, {{"auto_broadcast", "numpy"}});
        auto Convert9 = makeOP<v0::Convert>({Equal0}, {{"destination_type", "f32"}});
        auto Multiply3 = makeOP<v1::Multiply>({Unsqueeze3, Convert9}, {{"auto_broadcast", "numpy"}});
        auto Reshape9 = makeConst(element::f32,
                                  ov::Shape({
                                      16,
                                      1,
                                      1,
                                      3,
                                  }),
                                  MOCK_VALUE);
        auto GroupConvolution0 = makeOP<v1::GroupConvolution>(
            {Multiply1, Reshape9},
            {{"strides", {1}}, {"pads_begin", {2}}, {"pads_end", {2}}, {"dilations", {1}}, {"auto_pad", "explicit"}});
        auto Slice1 = makeOP<v8::Slice>({GroupConvolution0, {0}, Reshape6, {1}, {2}});
        auto Multiply4 = makeOP<v1::Multiply>({Convert9, 1.000000f}, {{"auto_broadcast", "numpy"}});
        auto Subtract1 = makeOP<v1::Subtract>({1.000000f, Multiply4}, {{"auto_broadcast", "numpy"}});
        auto Multiply5 = makeOP<v1::Multiply>({Slice1, Subtract1}, {{"auto_broadcast", "numpy"}});
        auto Add5 = makeOP<v1::Add>({Multiply3, Multiply5}, {{"auto_broadcast", "numpy"}});
        auto Multiply6 = makeOP<v1::Multiply>({VariadicSplit0->output(1), Add5}, {{"auto_broadcast", "numpy"}});
        auto Constant6 = makeConst(element::bf16,
                                   ov::Shape({
                                       16,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto Convert10 = makeOP<v0::Convert>({Constant6}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<v0::MatMul>({Multiply6, Convert10}, {{"transpose_a", true}, {"transpose_b", true}});
        auto Add6 = makeOP<v1::Add>({MatMul1, Gather2}, {{"auto_broadcast", "numpy"}});
        auto Constant7 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {1.000000f});
        auto Constant8 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {2.000000f});
        auto Power1 = makeOP<v1::Power>({Add6, Constant8}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean1 = makeOP<v1::ReduceMean>({Power1, {-1}}, {{"keep_dims", true}});
        auto Constant9 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {0.000010f});
        auto Add7 = makeOP<v1::Add>({ReduceMean1, Constant9}, {{"auto_broadcast", "numpy"}});
        auto Sqrt1 = makeOP<v0::Sqrt>({Add7});
        auto Divide2 = makeOP<v1::Divide>({Constant7, Sqrt1}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply7 = makeOP<v1::Multiply>({Add6, Divide2}, {{"auto_broadcast", "numpy"}});
        auto Constant10 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert11 = makeOP<v0::Convert>({Constant10}, {{"destination_type", "f32"}});
        auto MatMul2 = makeOP<v0::MatMul>({Multiply7, Convert11}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Swish0 = makeOP<v4::Swish>({MatMul2});
        auto Constant11 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert12 = makeOP<v0::Convert>({Constant11}, {{"destination_type", "f32"}});
        auto MatMul3 = makeOP<v0::MatMul>({Multiply7, Convert12}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Multiply8 = makeOP<v1::Multiply>({Swish0, MatMul3}, {{"auto_broadcast", "numpy"}});
        auto Constant12 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        4440,
                                    }),
                                    MOCK_VALUE);
        auto Convert13 = makeOP<v0::Convert>({Constant12}, {{"destination_type", "f32"}});
        auto MatMul4 = makeOP<v0::MatMul>({Multiply8, Convert13}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add8 = makeOP<v1::Add>({Add6, MatMul4}, {{"auto_broadcast", "numpy"}});
        auto Constant13 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant14 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power2 = makeOP<v1::Power>({Add8, Constant14}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean2 = makeOP<v1::ReduceMean>({Power2, {-1}}, {{"keep_dims", true}});
        auto Constant15 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add9 = makeOP<v1::Add>({ReduceMean2, Constant15}, {{"auto_broadcast", "numpy"}});
        auto Sqrt2 = makeOP<v0::Sqrt>({Add9});
        auto Divide3 = makeOP<v1::Divide>({Constant13, Sqrt2}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply9 = makeOP<v1::Multiply>({Add8, Divide3}, {{"auto_broadcast", "numpy"}});
        auto Constant16 = makeConst(element::bf16,
                                    ov::Shape({
                                        48,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert14 = makeOP<v0::Convert>({Constant16}, {{"destination_type", "f32"}});
        auto MatMul5 = makeOP<v0::MatMul>({Multiply9, Convert14}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Transpose5 = makeOP<v1::Transpose>({MatMul5, {0, 2, 1}});
        auto ShapeOf8 = makeOP<v3::ShapeOf>({Transpose5}, {{"output_type", "i32"}});
        auto Gather7 = makeOP<v8::Gather>({ShapeOf8, -2, {0}}, {{"batch_dims", 0}});
        auto Divide4 = makeOP<v1::Divide>({Gather7, 3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod3 = makeOP<v1::Mod>({Gather7, 3}, {{"auto_broadcast", "numpy"}});
        auto Greater1 = makeOP<v1::Greater>({Mod3, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert15 = makeOP<v0::Convert>({Greater1}, {{"destination_type", "i32"}});
        auto Add10 = makeOP<v1::Add>({Divide4, Convert15}, {{"auto_broadcast", "numpy"}});
        auto Broadcast4 = makeOP<v3::Broadcast>({Add10, {2}}, {{"mode", "numpy"}});
        auto Concat4 = makeOP<v0::Concat>({Broadcast4, {-1}}, {{"axis", 0}});
        auto VariadicSplit1 = makeOP<v1::VariadicSplit>({Transpose5, -2, Concat4});
        auto Concat5 = makeOP<v0::Concat>({Gather0, {16l}, {3l}}, {{"axis", 0}});
        auto Broadcast5 = makeOP<v3::Broadcast>({0.000000f, Concat5}, {{"mode", "numpy"}});
        auto conv_var_1 = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, 16, 3},
                                       element::f32,
                                       "cache_params.past.conv.1cache_params.present.conv.1"});
        std::shared_ptr<ov::Node> ReadValue2 = std::make_shared<v6::ReadValue>(Broadcast5, conv_var_1);
        auto Roll2 = makeOP<ov::op::v7::Roll>({ReadValue2, {-1}, {-1}});
        auto Reshape10 = makeOP<v1::Reshape>({Roll2, {-1}}, {{"special_zero", false}});
        auto ShapeOf9 = makeOP<v3::ShapeOf>({Roll2}, {{"output_type", "i64"}});
        auto ReduceProd2 = makeOP<v1::ReduceProd>({ShapeOf9, 0}, {{"keep_dims", false}});
        auto Range3 = makeOP<v4::Range>({0, ReduceProd2, 1}, {{"output_type", "i64"}});
        auto Reshape11 = makeOP<v1::Reshape>({Range3, ShapeOf9}, {{"special_zero", false}});
        auto Reshape12 = makeOP<v1::Reshape>({Reshape11, {-1, 1}}, {{"special_zero", false}});
        auto Transpose6 = makeOP<v1::Transpose>({Roll2, {2, 0, 1}});
        auto ShapeOf10 = makeOP<v3::ShapeOf>({Transpose6}, {{"output_type", "i32"}});
        auto Gather8 = makeOP<v8::Gather>({ShapeOf10, 0, 0}, {{"batch_dims", 0}});
        auto Convert16 = makeOP<v0::Convert>({Gather8}, {{"destination_type", "i64"}});
        auto Add11 = makeOP<v1::Add>({Clamp0, Convert16}, {{"auto_broadcast", "numpy"}});
        auto Mod4 = makeOP<v1::Mod>({Add11, Convert16}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze4 = makeOP<v0::Unsqueeze>({Mod4, -1});
        auto Multiply10 =
            makeOP<v1::Multiply>({VariadicSplit1->output(0), VariadicSplit1->output(2)}, {{"auto_broadcast", "numpy"}});
        auto Transpose7 = makeOP<v1::Transpose>({Multiply10, {2, 0, 1}});
        auto Slice2 = makeOP<v8::Slice>({ShapeOf10, {1}, {INT_MAX}, {1}, {0}});
        auto Concat6 = makeOP<v0::Concat>({Convert8, Slice2}, {{"axis", 0}});
        auto Broadcast6 = makeOP<v3::Broadcast>({Transpose7, Concat6}, {{"mode", "numpy"}});
        auto ScatterNDUpdate2 = makeOP<ov::op::v3::ScatterNDUpdate>({Transpose6, Unsqueeze4, Broadcast6});
        auto Transpose8 = makeOP<v1::Transpose>({ScatterNDUpdate2, {1, 2, 0}});
        auto Reshape13 = makeOP<v1::Reshape>({Transpose8, {-1}}, {{"special_zero", false}});
        auto ScatterNDUpdate3 = makeOP<ov::op::v3::ScatterNDUpdate>({Reshape10, Reshape12, Reshape13});
        auto Reshape14 = makeOP<v1::Reshape>({ScatterNDUpdate3, ShapeOf9}, {{"special_zero", false}});
        auto Constant17 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        16,
                                        3,
                                    }),
                                    MOCK_VALUE);
        auto Multiply11 = makeOP<v1::Multiply>({Reshape14, Constant17}, {{"auto_broadcast", "numpy"}});
        auto ReduceSum1 = makeOP<v1::ReduceSum>({Multiply11, {-1}}, {{"keep_dims", false}});
        auto Unsqueeze5 = makeOP<v0::Unsqueeze>({ReduceSum1, -1});
        auto ShapeOf11 = makeOP<v3::ShapeOf>({Transpose5}, {{"output_type", "i64"}});
        auto Gather9 = makeOP<v8::Gather>({ShapeOf11, 2, 0}, {{"batch_dims", 0}});
        auto Equal1 = makeOP<v1::Equal>({Gather9, 1ll}, {{"auto_broadcast", "numpy"}});
        auto Convert17 = makeOP<v0::Convert>({Equal1}, {{"destination_type", "f32"}});
        auto Multiply12 = makeOP<v1::Multiply>({Unsqueeze5, Convert17}, {{"auto_broadcast", "numpy"}});
        auto Reshape15 = makeConst(element::f32,
                                   ov::Shape({
                                       16,
                                       1,
                                       1,
                                       3,
                                   }),
                                   MOCK_VALUE);
        auto GroupConvolution1 = makeOP<v1::GroupConvolution>(
            {Multiply10, Reshape15},
            {{"strides", {1}}, {"pads_begin", {2}}, {"pads_end", {2}}, {"dilations", {1}}, {"auto_pad", "explicit"}});
        auto Reshape16 = makeOP<v1::Reshape>({Gather9, {1}}, {{"special_zero", false}});
        auto Slice3 = makeOP<v8::Slice>({GroupConvolution1, {0}, Reshape16, {1}, {2}});
        auto Multiply13 = makeOP<v1::Multiply>({Convert17, 1.000000f}, {{"auto_broadcast", "numpy"}});
        auto Subtract2 = makeOP<v1::Subtract>({1.000000f, Multiply13}, {{"auto_broadcast", "numpy"}});
        auto Multiply14 = makeOP<v1::Multiply>({Slice3, Subtract2}, {{"auto_broadcast", "numpy"}});
        auto Add12 = makeOP<v1::Add>({Multiply12, Multiply14}, {{"auto_broadcast", "numpy"}});
        auto Multiply15 = makeOP<v1::Multiply>({VariadicSplit1->output(1), Add12}, {{"auto_broadcast", "numpy"}});
        auto Constant18 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert18 = makeOP<v0::Convert>({Constant18}, {{"destination_type", "f32"}});
        auto MatMul6 = makeOP<v0::MatMul>({Multiply15, Convert18}, {{"transpose_a", true}, {"transpose_b", true}});
        auto Add13 = makeOP<v1::Add>({MatMul6, Add8}, {{"auto_broadcast", "numpy"}});
        auto Constant19 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant20 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power3 = makeOP<v1::Power>({Add13, Constant20}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean3 = makeOP<v1::ReduceMean>({Power3, {-1}}, {{"keep_dims", true}});
        auto Constant21 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add14 = makeOP<v1::Add>({ReduceMean3, Constant21}, {{"auto_broadcast", "numpy"}});
        auto Sqrt3 = makeOP<v0::Sqrt>({Add14});
        auto Divide5 = makeOP<v1::Divide>({Constant19, Sqrt3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply16 = makeOP<v1::Multiply>({Add13, Divide5}, {{"auto_broadcast", "numpy"}});
        auto Constant22 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert19 = makeOP<v0::Convert>({Constant22}, {{"destination_type", "f32"}});
        auto MatMul7 = makeOP<v0::MatMul>({Multiply16, Convert19}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Swish1 = makeOP<v4::Swish>({MatMul7});
        auto Constant23 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert20 = makeOP<v0::Convert>({Constant23}, {{"destination_type", "f32"}});
        auto MatMul8 = makeOP<v0::MatMul>({Multiply16, Convert20}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Multiply17 = makeOP<v1::Multiply>({Swish1, MatMul8}, {{"auto_broadcast", "numpy"}});
        auto Constant24 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        4440,
                                    }),
                                    MOCK_VALUE);
        auto Convert21 = makeOP<v0::Convert>({Constant24}, {{"destination_type", "f32"}});
        auto MatMul9 = makeOP<v0::MatMul>({Multiply17, Convert21}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add15 = makeOP<v1::Add>({Add13, MatMul9}, {{"auto_broadcast", "numpy"}});
        auto Constant25 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant26 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power4 = makeOP<v1::Power>({Add15, Constant26}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean4 = makeOP<v1::ReduceMean>({Power4, {-1}}, {{"keep_dims", true}});
        auto Constant27 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add16 = makeOP<v1::Add>({ReduceMean4, Constant27}, {{"auto_broadcast", "numpy"}});
        auto Sqrt4 = makeOP<v0::Sqrt>({Add16});
        auto Divide6 = makeOP<v1::Divide>({Constant25, Sqrt4}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply18 = makeOP<v1::Multiply>({Add15, Divide6}, {{"auto_broadcast", "numpy"}});
        auto Constant28 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert22 = makeOP<v0::Convert>({Constant28}, {{"destination_type", "f32"}});
        auto MatMul10 = makeOP<v0::MatMul>({Multiply18, Convert22}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape17 = makeOP<v1::Reshape>({MatMul10, {0, 0, 4, 4}}, {{"special_zero", true}});
        auto Constant29 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant30 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power5 = makeOP<v1::Power>({Reshape17, Constant30}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean5 = makeOP<v1::ReduceMean>({Power5, {-1}}, {{"keep_dims", true}});
        auto Constant31 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add17 = makeOP<v1::Add>({ReduceMean5, Constant31}, {{"auto_broadcast", "numpy"}});
        auto Sqrt5 = makeOP<v0::Sqrt>({Add17});
        auto Divide7 = makeOP<v1::Divide>({Constant29, Sqrt5}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply19 = makeOP<v1::Multiply>({Reshape17, Divide7}, {{"auto_broadcast", "numpy"}});
        auto Transpose9 = makeOP<v1::Transpose>({Multiply19, {0, 2, 1, 3}});
        auto Convert23 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       2,
                                       1,
                                   }),
                                   {1.000000f, 0.001000f});
        auto Unsqueeze6 = makeOP<v0::Unsqueeze>({Range1, 0});
        auto Unsqueeze7 = makeOP<v0::Unsqueeze>({Unsqueeze6, 1});
        auto Convert24 = makeOP<v0::Convert>({Unsqueeze7}, {{"destination_type", "f32"}});
        auto MatMul11 = makeOP<v0::MatMul>({Convert23, Convert24}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose10 = makeOP<v1::Transpose>({MatMul11, {0, 2, 1}});
        auto Concat7 = makeOP<v0::Concat>({Transpose10, Transpose10}, {{"axis", -1}});
        auto Transpose10_rope = makeOP<v1::Transpose>({Concat7, {1, 0, 2}});
        auto Cos0 = makeOP<v0::Cos>({Transpose10_rope});
        auto Unsqueeze8 = makeOP<v0::Unsqueeze>({Cos0, 1});
        auto Multiply20 = makeOP<v1::Multiply>({Transpose9, Unsqueeze8}, {{"auto_broadcast", "numpy"}});
        auto Slice4 = makeOP<v8::Slice>({Transpose9, {2}, {LLONG_MAX}, {1}, {3}});
        auto Convert25 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply21 = makeOP<v1::Multiply>({Slice4, Convert25}, {{"auto_broadcast", "numpy"}});
        auto Slice5 = makeOP<v8::Slice>({Transpose9, {0}, {2}, {1}, {3}});
        auto Concat8 = makeOP<v0::Concat>({Multiply21, Slice5}, {{"axis", -1}});
        auto Sin0 = makeOP<v0::Sin>({Transpose10_rope});
        auto Unsqueeze9 = makeOP<v0::Unsqueeze>({Sin0, 1});
        auto Multiply22 = makeOP<v1::Multiply>({Concat8, Unsqueeze9}, {{"auto_broadcast", "numpy"}});
        auto Add18 = makeOP<v1::Add>({Multiply20, Multiply22}, {{"auto_broadcast", "numpy"}});
        auto Transpose11 = makeOP<v1::Transpose>({Add18, {0, 2, 1, 3}});
        auto Reshape18 = makeOP<v1::Reshape>({Transpose11, {0, -1}}, {{"special_zero", true}});
        auto Constant32 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert26 = makeOP<v0::Convert>({Constant32}, {{"destination_type", "f32"}});
        auto MatMul12 = makeOP<v0::MatMul>({Multiply18, Convert26}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape19 = makeOP<v1::Reshape>({MatMul12, {0, 0, 4, 4}}, {{"special_zero", true}});
        auto Constant33 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant34 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power6 = makeOP<v1::Power>({Reshape19, Constant34}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean6 = makeOP<v1::ReduceMean>({Power6, {-1}}, {{"keep_dims", true}});
        auto Constant35 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add19 = makeOP<v1::Add>({ReduceMean6, Constant35}, {{"auto_broadcast", "numpy"}});
        auto Sqrt6 = makeOP<v0::Sqrt>({Add19});
        auto Divide8 = makeOP<v1::Divide>({Constant33, Sqrt6}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply23 = makeOP<v1::Multiply>({Reshape19, Divide8}, {{"auto_broadcast", "numpy"}});
        auto Transpose12 = makeOP<v1::Transpose>({Multiply23, {0, 2, 1, 3}});
        auto Multiply24 = makeOP<v1::Multiply>({Transpose12, Unsqueeze8}, {{"auto_broadcast", "numpy"}});
        auto Slice6 = makeOP<v8::Slice>({Transpose12, {2}, {LLONG_MAX}, {1}, {3}});
        auto Convert27 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply25 = makeOP<v1::Multiply>({Slice6, Convert27}, {{"auto_broadcast", "numpy"}});
        auto Slice7 = makeOP<v8::Slice>({Transpose12, {0}, {2}, {1}, {3}});
        auto Concat9 = makeOP<v0::Concat>({Multiply25, Slice7}, {{"axis", -1}});
        auto Multiply26 = makeOP<v1::Multiply>({Concat9, Unsqueeze9}, {{"auto_broadcast", "numpy"}});
        auto Add20 = makeOP<v1::Add>({Multiply24, Multiply26}, {{"auto_broadcast", "numpy"}});
        auto Transpose13 = makeOP<v1::Transpose>({Add20, {0, 2, 1, 3}});
        auto Reshape20 = makeOP<v1::Reshape>({Transpose13, {0, -1}}, {{"special_zero", true}});
        auto Constant36 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert28 = makeOP<v0::Convert>({Constant36}, {{"destination_type", "f32"}});
        auto MatMul13 = makeOP<v0::MatMul>({Multiply18, Convert28}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape21 = makeOP<v1::Reshape>({MatMul13, {0, 0, 4, 4}}, {{"special_zero", true}});
        auto Transpose14 = makeOP<v1::Transpose>({Reshape21, {0, 2, 1, 3}});
        auto Transpose15 = makeOP<v1::Transpose>({Transpose14, {0, 2, 1, 3}});
        auto Reshape22 = makeOP<v1::Reshape>({Transpose15, {0, -1}}, {{"special_zero", true}});
        auto Constant37 = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});
        auto scale = v0::Constant::create(element::f32, {}, {0.500000f});
        auto sliding_window = v0::Constant::create(element::i32, {}, {0});
        auto alibi_slopes_stub = v0::Constant::create(element::f32, Shape{0}, {});
        auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
        auto PagedAttentionExtension0 = std::make_shared<ov::op::PagedAttentionExtension>(
            OutputVector{Reshape18,
                         Reshape20,
                         Reshape22,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes_stub,
                         max_context_len,
                         score_aggregation_window,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         Constant37,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});
        auto ShapeOf12 = makeOP<v3::ShapeOf>({Transpose15}, {{"output_type", "i64"}});
        auto Gather10 = makeOP<v8::Gather>({ShapeOf12, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze10 = makeOP<v0::Unsqueeze>({Gather10, 0});
        auto Concat10 = makeOP<v0::Concat>({{0l}, {1l}, {-1l}, Unsqueeze10}, {{"axis", 0}});
        auto Reshape23 = makeOP<v1::Reshape>({PagedAttentionExtension0->output(0), Concat10}, {{"special_zero", true}});
        auto Transpose20 = makeOP<v1::Transpose>({Reshape23, {0, 2, 1, 3}});
        auto Transpose16 = makeOP<v1::Transpose>({Transpose20, {0, 2, 1, 3}});
        auto ShapeOf13 = makeOP<v3::ShapeOf>({Multiply18}, {{"output_type", "i64"}});
        auto Gather11 = makeOP<v8::Gather>({ShapeOf13, {0, 1}, 0}, {{"batch_dims", 0}});
        auto Concat19 = makeOP<v0::Concat>({Gather11, {-1l}}, {{"axis", 0}});
        auto Reshape24 = makeOP<v1::Reshape>({Transpose16, Concat19}, {{"special_zero", false}});
        auto Constant38 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert29 = makeOP<v0::Convert>({Constant38}, {{"destination_type", "f32"}});
        auto MatMul14 = makeOP<v0::MatMul>({Reshape24, Convert29}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add21 = makeOP<v1::Add>({MatMul14, Add15}, {{"auto_broadcast", "numpy"}});
        auto Constant39 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant40 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power7 = makeOP<v1::Power>({Add21, Constant40}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean7 = makeOP<v1::ReduceMean>({Power7, {-1}}, {{"keep_dims", true}});
        auto Constant41 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add22 = makeOP<v1::Add>({ReduceMean7, Constant41}, {{"auto_broadcast", "numpy"}});
        auto Sqrt7 = makeOP<v0::Sqrt>({Add22});
        auto Divide9 = makeOP<v1::Divide>({Constant39, Sqrt7}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply27 = makeOP<v1::Multiply>({Add21, Divide9}, {{"auto_broadcast", "numpy"}});
        auto Constant42 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert30 = makeOP<v0::Convert>({Constant42}, {{"destination_type", "f32"}});
        auto MatMul15 = makeOP<v0::MatMul>({Multiply27, Convert30}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Swish2 = makeOP<v4::Swish>({MatMul15});
        auto Constant43 = makeConst(element::bf16,
                                    ov::Shape({
                                        4440,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert31 = makeOP<v0::Convert>({Constant43}, {{"destination_type", "f32"}});
        auto MatMul16 = makeOP<v0::MatMul>({Multiply27, Convert31}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Multiply28 = makeOP<v1::Multiply>({Swish2, MatMul16}, {{"auto_broadcast", "numpy"}});
        auto Constant44 = makeConst(element::bf16,
                                    ov::Shape({
                                        16,
                                        4440,
                                    }),
                                    MOCK_VALUE);
        auto Convert32 = makeOP<v0::Convert>({Constant44}, {{"destination_type", "f32"}});
        auto MatMul17 = makeOP<v0::MatMul>({Multiply28, Convert32}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add23 = makeOP<v1::Add>({Add21, MatMul17}, {{"auto_broadcast", "numpy"}});
        auto Constant45 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Constant46 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {2.000000f});
        auto Power8 = makeOP<v1::Power>({Add23, Constant46}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean8 = makeOP<v1::ReduceMean>({Power8, {-1}}, {{"keep_dims", true}});
        auto Constant47 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                    }),
                                    {0.000010f});
        auto Add24 = makeOP<v1::Add>({ReduceMean8, Constant47}, {{"auto_broadcast", "numpy"}});
        auto Sqrt8 = makeOP<v0::Sqrt>({Add24});
        auto Divide10 = makeOP<v1::Divide>({Constant45, Sqrt8}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply29 = makeOP<v1::Multiply>({Add23, Divide10}, {{"auto_broadcast", "numpy"}});
        auto Constant48 = makeConst(element::bf16,
                                    ov::Shape({
                                        48,
                                        16,
                                    }),
                                    MOCK_VALUE);
        auto Convert33 = makeOP<v0::Convert>({Constant48}, {{"destination_type", "f32"}});
        auto MatMul18 = makeOP<v0::MatMul>({Multiply29, Convert33}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Transpose17 = makeOP<v1::Transpose>({MatMul18, {0, 2, 1}});
        auto ShapeOf14 = makeOP<v3::ShapeOf>({Transpose17}, {{"output_type", "i32"}});
        auto Gather12 = makeOP<v8::Gather>({ShapeOf14, -2, {0}}, {{"batch_dims", 0}});
        auto Divide11 = makeOP<v1::Divide>({Gather12, 3}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Mod5 = makeOP<v1::Mod>({Gather12, 3}, {{"auto_broadcast", "numpy"}});
        auto Greater2 = makeOP<v1::Greater>({Mod5, {0}}, {{"auto_broadcast", "numpy"}});
        auto Convert34 = makeOP<v0::Convert>({Greater2}, {{"destination_type", "i32"}});
        auto Add25 = makeOP<v1::Add>({Divide11, Convert34}, {{"auto_broadcast", "numpy"}});
        auto Broadcast7 = makeOP<v3::Broadcast>({Add25, {2}}, {{"mode", "numpy"}});
        auto Concat11 = makeOP<v0::Concat>({Broadcast7, {-1}}, {{"axis", 0}});
        auto VariadicSplit2 = makeOP<v1::VariadicSplit>({Transpose17, -2, Concat11});
        auto Multiply30 =
            makeOP<v1::Multiply>({VariadicSplit2->output(0), VariadicSplit2->output(2)}, {{"auto_broadcast", "numpy"}});
        auto Transpose18 = makeOP<v1::Transpose>({Multiply30, {2, 0, 1}});
        auto Slice8 = makeOP<v8::Slice>({ShapeOf4, {1}, {INT_MAX}, {1}, {0}});
        auto Concat12 = makeOP<v0::Concat>({Convert8, Slice8}, {{"axis", 0}});
        auto Broadcast8 = makeOP<v3::Broadcast>({Transpose18, Concat12}, {{"mode", "numpy"}});
        auto ScatterNDUpdate4 = makeOP<ov::op::v3::ScatterNDUpdate>({Transpose0, Unsqueeze1, Broadcast8});
        auto Transpose19 = makeOP<v1::Transpose>({ScatterNDUpdate4, {1, 2, 0}});
        auto Reshape25 = makeOP<v1::Reshape>({Transpose19, {-1}}, {{"special_zero", false}});
        auto ScatterNDUpdate5 = makeOP<ov::op::v3::ScatterNDUpdate>({Reshape0, Reshape2, Reshape25});
        auto Reshape26 = makeOP<v1::Reshape>({ScatterNDUpdate5, ShapeOf1}, {{"special_zero", false}});
        auto Gather13 = makeOP<v8::Gather>({ShapeOf13, 1, 0}, {{"batch_dims", 0}});
        auto Equal2 = makeOP<v1::Equal>({Gather13, 1ll}, {{"auto_broadcast", "numpy"}});
        auto Convert35 = makeOP<v0::Convert>({Equal2}, {{"destination_type", "f32"}});
        auto Multiply31 = makeOP<v1::Multiply>({Reshape26, Convert35}, {{"auto_broadcast", "numpy"}});
        auto Subtract3 = makeOP<v1::Subtract>({3ll, Gather13}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze11 = makeOP<v0::Unsqueeze>({Subtract3, 0});
        auto Concat20 = makeOP<v0::Concat>({Unsqueeze11, {0l}}, {{"axis", 0}});
        auto Reshape27 = makeOP<v1::Reshape>({Concat20, {-1, 2}}, {{"special_zero", false}});
        auto Split0 = makeOP<v1::Split>({Reshape27, 1}, {{"num_splits", 2}});
        auto Squeeze0 = makeOP<v0::Squeeze>({Split0->output(0), 1});
        auto Concat13 = makeOP<v0::Concat>({{0l, 0l}, Squeeze0}, {{"axis", 0}});
        auto Squeeze1 = makeOP<v0::Squeeze>({Split0->output(1), 1});
        auto Concat14 = makeOP<v0::Concat>({{0l, 0l}, Squeeze1}, {{"axis", 0}});
        auto Pad0 = makeOP<v12::Pad>({Multiply30, Concat13, Concat14, 0.000000f}, {{"pad_mode", "constant"}});
        auto Multiply32 = makeOP<v1::Multiply>({Convert35, 1.000000f}, {{"auto_broadcast", "numpy"}});
        auto Subtract4 = makeOP<v1::Subtract>({1.000000f, Multiply32}, {{"auto_broadcast", "numpy"}});
        auto Multiply33 = makeOP<v1::Multiply>({Pad0, Subtract4}, {{"auto_broadcast", "numpy"}});
        auto Add26 = makeOP<v1::Add>({Multiply31, Multiply33}, {{"auto_broadcast", "numpy"}});
        auto Broadcast9 = makeOP<v3::Broadcast>({Add26, ShapeOf1}, {{"mode", "numpy"}});
        auto Multiply34 = makeOP<v1::Multiply>({Reshape14, Convert17}, {{"auto_broadcast", "numpy"}});
        auto Subtract5 = makeOP<v1::Subtract>({3ll, Gather9}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze12 = makeOP<v0::Unsqueeze>({Subtract5, 0});
        auto Concat21 = makeOP<v0::Concat>({Unsqueeze12, {0l}}, {{"axis", 0}});
        auto Reshape28 = makeOP<v1::Reshape>({Concat21, {-1, 2}}, {{"special_zero", false}});
        auto Split1 = makeOP<v1::Split>({Reshape28, 1}, {{"num_splits", 2}});
        auto Squeeze2 = makeOP<v0::Squeeze>({Split1->output(0), 1});
        auto Concat15 = makeOP<v0::Concat>({{0l, 0l}, Squeeze2}, {{"axis", 0}});
        auto Squeeze3 = makeOP<v0::Squeeze>({Split1->output(1), 1});
        auto Concat16 = makeOP<v0::Concat>({{0l, 0l}, Squeeze3}, {{"axis", 0}});
        auto Pad1 = makeOP<v12::Pad>({Multiply10, Concat15, Concat16, 0.000000f}, {{"pad_mode", "constant"}});
        auto Multiply35 = makeOP<v1::Multiply>({Pad1, Subtract2}, {{"auto_broadcast", "numpy"}});
        auto Add27 = makeOP<v1::Add>({Multiply34, Multiply35}, {{"auto_broadcast", "numpy"}});
        auto Broadcast10 = makeOP<v3::Broadcast>({Add27, ShapeOf9}, {{"mode", "numpy"}});
        auto Multiply36 = makeOP<v1::Multiply>({Reshape8, Convert9}, {{"auto_broadcast", "numpy"}});
        auto Subtract6 = makeOP<v1::Subtract>({3ll, Gather3}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze13 = makeOP<v0::Unsqueeze>({Subtract6, 0});
        auto Concat22 = makeOP<v0::Concat>({Unsqueeze13, {0l}}, {{"axis", 0}});
        auto Reshape29 = makeOP<v1::Reshape>({Concat22, {-1, 2}}, {{"special_zero", false}});
        auto Split2 = makeOP<v1::Split>({Reshape29, 1}, {{"num_splits", 2}});
        auto Squeeze4 = makeOP<v0::Squeeze>({Split2->output(0), 1});
        auto Concat17 = makeOP<v0::Concat>({{0l, 0l}, Squeeze4}, {{"axis", 0}});
        auto Squeeze5 = makeOP<v0::Squeeze>({Split2->output(1), 1});
        auto Concat18 = makeOP<v0::Concat>({{0l, 0l}, Squeeze5}, {{"axis", 0}});
        auto Pad2 = makeOP<v12::Pad>({Multiply1, Concat17, Concat18, 0.000000f}, {{"pad_mode", "constant"}});
        auto Multiply37 = makeOP<v1::Multiply>({Pad2, Subtract1}, {{"auto_broadcast", "numpy"}});
        auto Add28 = makeOP<v1::Add>({Multiply36, Multiply37}, {{"auto_broadcast", "numpy"}});
        auto Broadcast11 = makeOP<v3::Broadcast>({Add28, ShapeOf6}, {{"mode", "numpy"}});

        auto Assign0 = std::make_shared<v6::Assign>(Broadcast11, conv_var_0);
        auto Assign1 = std::make_shared<v6::Assign>(Broadcast9, conv_var_2);
        auto Assign2 = std::make_shared<v6::Assign>(Broadcast10, conv_var_1);

        auto res = make_shared<v0::Result>(Transpose20);
        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids,
                               position_ids};

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, SinkVector{Assign0, Assign1, Assign2}, params);

        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

TEST_F(SDPAToPATest, SDPAToPA_jais_13b_General) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        ParameterVector params{beam_idx, position_ids, attention_mask, input_ids};
        auto ShapeOf0 = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});
        auto Concat0 = makeOP<v0::Concat>({Gather0, {40l}, {0l}, {128l}}, {{"axis", 0}});
        auto Broadcast0 = makeOP<v3::Broadcast>({0.000000f, Concat0}, {{"mode", "numpy"}});
        auto ReadValue0 = makeOP<v6::ReadValue>(
            {Broadcast0},
            {{"variable_id", "var1"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 40, DYN, 128}}});
        auto Gather1 = makeOP<v8::Gather>({ReadValue0, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant0 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       15360,
                                   }),
                                   MOCK_VALUE);
        auto Constant1 = makeConst(element::u8,
                                   ov::Shape({
                                       84992,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Convert0 = makeOP<v0::Convert>({Constant1}, {{"destination_type", "f16"}});
        auto Constant2 = makeConst(element::u8,
                                   ov::Shape({
                                       84992,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert1 = makeOP<v0::Convert>({Constant2}, {{"destination_type", "f16"}});
        auto Subtract0 = makeOP<v1::Subtract>({Convert0, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Constant3 = makeConst(element::f16,
                                   ov::Shape({
                                       84992,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Multiply0 = makeOP<v1::Multiply>({Subtract0, Constant3}, {{"auto_broadcast", "numpy"}});
        auto Convert2 = makeOP<v0::Convert>({Multiply0}, {{"destination_type", "f32"}});
        auto Reshape0 = makeOP<v1::Reshape>({input_ids, {-1, 0}}, {{"special_zero", true}});
        auto Convert3 = makeOP<v0::Convert>({Reshape0}, {{"destination_type", "i32"}});
        auto Gather2 = makeOP<v8::Gather>({Convert2, Convert3, 0}, {{"batch_dims", 0}});
        auto Constant4 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {14.600000f});
        auto Multiply1 = makeOP<v1::Multiply>({Gather2, Constant4}, {{"auto_broadcast", "numpy"}});
        auto MVN0 = makeOP<v6::MVN>({Multiply1, {-1}},
                                    {{"eps", 0.000010}, {"normalize_variance", true}, {"eps_mode", "INSIDE_SQRT"}});
        auto Constant5 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Multiply2 = makeOP<v1::Multiply>({MVN0, Constant5}, {{"auto_broadcast", "numpy"}});
        auto Constant6 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Add0 = makeOP<v1::Add>({Multiply2, Constant6}, {{"auto_broadcast", "numpy"}});
        auto Reshape1 = makeOP<v1::Reshape>({Add0, {-1, 5120}}, {{"special_zero", false}});
        auto Constant7 = makeConst(element::u8,
                                   ov::Shape({
                                       15360,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Convert4 = makeOP<v0::Convert>({Constant7}, {{"destination_type", "f16"}});
        auto Constant8 = makeConst(element::u8,
                                   ov::Shape({
                                       15360,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert5 = makeOP<v0::Convert>({Constant8}, {{"destination_type", "f16"}});
        auto Subtract1 = makeOP<v1::Subtract>({Convert4, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Constant9 = makeConst(element::f16,
                                   ov::Shape({
                                       15360,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Multiply3 = makeOP<v1::Multiply>({Subtract1, Constant9}, {{"auto_broadcast", "numpy"}});
        auto Convert6 = makeOP<v0::Convert>({Multiply3}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<v0::MatMul>({Reshape1, Convert6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add1 = makeOP<v1::Add>({Constant0, MatMul0}, {{"auto_broadcast", "numpy"}});
        auto ShapeOf1 = makeOP<v3::ShapeOf>({Add0}, {{"output_type", "i64"}});
        auto Gather3 = makeOP<v8::Gather>({ShapeOf1, {0, 1}, 0}, {{"batch_dims", 0}});
        auto Concat1 = makeOP<v0::Concat>({Gather3, {15360l}}, {{"axis", 0}});
        auto Reshape2 = makeOP<v1::Reshape>({Add1, Concat1}, {{"special_zero", false}});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Reshape2, 2, {5120, 5120, -1}});
        auto Reshape3 = makeOP<v1::Reshape>({VariadicSplit0->output(0), {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose0 = makeOP<v1::Transpose>({Reshape3, {0, 2, 1, 3}});
        auto Concat2 = makeOP<v0::Concat>({Gather0, {40l}, {0l}, {128l}}, {{"axis", 0}});
        auto Broadcast1 = makeOP<v3::Broadcast>({0.000000f, Concat2}, {{"mode", "numpy"}});
        auto ReadValue1 = makeOP<v6::ReadValue>(
            {Broadcast1},
            {{"variable_id", "var2"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 40, DYN, 128}}});
        auto Gather4 = makeOP<v8::Gather>({ReadValue1, beam_idx, 0}, {{"batch_dims", 0}});
        auto Reshape4 = makeOP<v1::Reshape>({VariadicSplit0->output(1), {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose1 = makeOP<v1::Transpose>({Reshape4, {0, 2, 1, 3}});
        auto Concat3 = makeOP<v0::Concat>({Gather4, Transpose1}, {{"axis", -2}});
        auto Concat4 = makeOP<v0::Concat>({Gather0, {40l}, {0l}, {128l}}, {{"axis", 0}});
        auto Broadcast2 = makeOP<v3::Broadcast>({0.000000f, Concat4}, {{"mode", "numpy"}});
        auto ReadValue2 = makeOP<v6::ReadValue>(
            {Broadcast2},
            {{"variable_id", "var3"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 40, DYN, 128}}});
        auto Gather5 = makeOP<v8::Gather>({ReadValue2, beam_idx, 0}, {{"batch_dims", 0}});
        auto Reshape5 = makeOP<v1::Reshape>({VariadicSplit0->output(2), {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose2 = makeOP<v1::Transpose>({Reshape5, {0, 2, 1, 3}});
        auto Concat5 = makeOP<v0::Concat>({Gather5, Transpose2}, {{"axis", -2}});
        auto Constant10 = makeConst(element::boolean,
                                    ov::Shape({
                                        1,
                                        1,
                                        2048,
                                        2048,
                                    }),
                                    MOCK_VALUE);
        auto ShapeOf2 = makeOP<v3::ShapeOf>({Gather4}, {{"output_type", "i64"}});
        auto Gather6 = makeOP<v8::Gather>({ShapeOf2, {2}, 0}, {{"batch_dims", 0}});
        auto Gather7 = makeOP<v8::Gather>({ShapeOf1, {1}, 0}, {{"batch_dims", 0}});
        auto Add2 = makeOP<v1::Add>({Gather6, Gather7}, {{"auto_broadcast", "numpy"}});
        auto Subtract2 = makeOP<v1::Subtract>({Add2, Gather7}, {{"auto_broadcast", "numpy"}});
        auto Concat6 = makeOP<v0::Concat>({Subtract2, {0l}}, {{"axis", 0}});
        auto Broadcast3 = makeOP<v3::Broadcast>({Add2, {2}}, {{"mode", "numpy"}});
        auto Slice0 = makeOP<v8::Slice>({Constant10, Concat6, Broadcast3, {1, 1}, {2, 3}});
        auto BitwiseNot0 = makeOP<v13::BitwiseNot>({Slice0});
        auto Gather8 = makeOP<v8::Gather>({ShapeOf1, {0}, 0}, {{"batch_dims", 0}});
        auto Concat7 = makeOP<v0::Concat>({Gather8, {40l}, Gather7, Add2}, {{"axis", 0}});
        auto Broadcast4 = makeOP<v3::Broadcast>({1.000000f, Concat7}, {{"mode", "numpy"}});
        auto Select0 = makeOP<v1::Select>({BitwiseNot0, -65504.000000f, Broadcast4}, {{"auto_broadcast", "numpy"}});
        auto Constant11 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Reshape6 = makeOP<v1::Reshape>({attention_mask, {0, 0}}, {{"special_zero", true}});
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({Reshape6, 1});
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({Unsqueeze0, 2});
        auto Convert7 = makeOP<v0::Convert>({Unsqueeze1}, {{"destination_type", "f32"}});
        auto Constant12 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {1.000000f});
        auto Multiply4 = makeOP<v1::Multiply>({Convert7, Constant12}, {{"auto_broadcast", "numpy"}});
        auto Subtract3 = makeOP<v1::Subtract>({Constant11, Multiply4}, {{"auto_broadcast", "numpy"}});
        auto Constant13 = makeConst(element::f32,
                                    ov::Shape({
                                        1,
                                        1,
                                        1,
                                        1,
                                    }),
                                    {-FLT_MAX});
        auto Multiply5 = makeOP<v1::Multiply>({Subtract3, Constant13}, {{"auto_broadcast", "numpy"}});
        auto Add3 = makeOP<v1::Add>({Select0, Multiply5}, {{"auto_broadcast", "numpy"}});
        auto alibi_slopes = makeConst(element::f32,
                                      ov::Shape({
                                          40,
                                          1,
                                          1,
                                      }),
                                      {-1});
        auto Squeeze0 = makeOP<v15::Squeeze>({Gather7}, {{"allow_axis_skip", false}});
        auto Squeeze1 = makeOP<v15::Squeeze>({Gather6}, {{"allow_axis_skip", false}});
        auto Add4 = makeOP<v1::Add>({Squeeze0, Squeeze1}, {{"auto_broadcast", "numpy"}});
        auto Range0 = makeOP<v4::Range>({0, Add4, 1}, {{"output_type", "i64"}});
        auto Unsqueeze2 = makeOP<v0::Unsqueeze>({Range0, 0});
        auto Add5 = makeOP<v1::Add>({Squeeze1, Squeeze0}, {{"auto_broadcast", "numpy"}});
        auto Range1 = makeOP<v4::Range>({Squeeze1, Add5, 1}, {{"output_type", "i64"}});
        auto Unsqueeze3 = makeOP<v0::Unsqueeze>({Range1, 1});
        auto Subtract4 = makeOP<v1::Subtract>({Unsqueeze2, Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Abs0 = makeOP<v0::Abs>({Subtract4});
        auto Unsqueeze4 = makeOP<v0::Unsqueeze>({Abs0, 0});
        auto Broadcast5 = makeOP<v3::Broadcast>({Unsqueeze4, {40, 1, 1}}, {{"mode", "bidirectional"}});
        auto Convert8 = makeOP<v0::Convert>({Broadcast5}, {{"destination_type", "f32"}});
        auto Multiply6 = makeOP<v1::Multiply>({alibi_slopes, Convert8}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze5 = makeOP<v0::Unsqueeze>({Multiply6, 0});
        auto Add6 = makeOP<v1::Add>({Add3, Unsqueeze5}, {{"auto_broadcast", "numpy"}});
        auto ScaledDotProductAttention =
            makeOP<v13::ScaledDotProductAttention>({Transpose0, Concat3, Concat5, Add6, 0.007812f},
                                                   {{"causal", false}});
        auto res = make_shared<v0::Result>(ScaledDotProductAttention);

        model = std::make_shared<ov::Model>(OutputVector{res}, params);
        manager.register_pass<ov::pass::SDPAToPagedAttention>(/*use_per_layer_block_indices_inputs*/ false,
                                                              /*use_score_outputs*/ false,
                                                              /*allow_score_aggregation*/ true,
                                                              /*allow_cache_rotation*/ false,
                                                              /*allow_xattention*/ false,
                                                              /*allow_adaptive_rkv*/ false);
    }
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "inputs_ids");
        auto score_aggregation_window =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "score_aggregation_window");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto Constant0 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       15360,
                                   }),
                                   MOCK_VALUE);
        auto Constant1 = makeConst(element::u8,
                                   ov::Shape({
                                       84992,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Convert0 = makeOP<v0::Convert>({Constant1}, {{"destination_type", "f16"}});
        auto Constant2 = makeConst(element::u8,
                                   ov::Shape({
                                       84992,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert1 = makeOP<v0::Convert>({Constant2}, {{"destination_type", "f16"}});
        auto Subtract0 = makeOP<v1::Subtract>({Convert0, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Constant3 = makeConst(element::f16,
                                   ov::Shape({
                                       84992,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Multiply0 = makeOP<v1::Multiply>({Subtract0, Constant3}, {{"auto_broadcast", "numpy"}});
        auto Convert2 = makeOP<v0::Convert>({Multiply0}, {{"destination_type", "f32"}});
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({input_ids, 1});
        auto Reshape0 = makeOP<v1::Reshape>({Unsqueeze0, {-1, 0}}, {{"special_zero", true}});
        auto Convert3 = makeOP<v0::Convert>({Reshape0}, {{"destination_type", "i32"}});
        auto Gather0 = makeOP<v8::Gather>({Convert2, Convert3, 0}, {{"batch_dims", 0}});
        auto Constant4 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {14.600000f});
        auto Multiply1 = makeOP<v1::Multiply>({Gather0, Constant4}, {{"auto_broadcast", "numpy"}});
        auto MVN0 = makeOP<v6::MVN>({Multiply1, {-1}},
                                    {{"eps", 0.000010}, {"normalize_variance", true}, {"eps_mode", "INSIDE_SQRT"}});
        auto Constant5 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Multiply2 = makeOP<v1::Multiply>({MVN0, Constant5}, {{"auto_broadcast", "numpy"}});
        auto Constant6 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Add0 = makeOP<v1::Add>({Multiply2, Constant6}, {{"auto_broadcast", "numpy"}});
        auto Reshape1 = makeOP<v1::Reshape>({Add0, {-1, 5120}}, {{"special_zero", false}});
        auto Constant7 = makeConst(element::u8,
                                   ov::Shape({
                                       15360,
                                       5120,
                                   }),
                                   MOCK_VALUE);
        auto Convert4 = makeOP<v0::Convert>({Constant7}, {{"destination_type", "f16"}});
        auto Constant8 = makeConst(element::u8,
                                   ov::Shape({
                                       15360,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Convert5 = makeOP<v0::Convert>({Constant8}, {{"destination_type", "f16"}});
        auto Subtract1 = makeOP<v1::Subtract>({Convert4, Convert5}, {{"auto_broadcast", "numpy"}});
        auto Constant9 = makeConst(element::f16,
                                   ov::Shape({
                                       15360,
                                       1,
                                   }),
                                   MOCK_VALUE);
        auto Multiply3 = makeOP<v1::Multiply>({Subtract1, Constant9}, {{"auto_broadcast", "numpy"}});
        auto Convert6 = makeOP<v0::Convert>({Multiply3}, {{"destination_type", "f32"}});
        auto MatMul0 = makeOP<v0::MatMul>({Reshape1, Convert6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Add1 = makeOP<v1::Add>({Constant0, MatMul0}, {{"auto_broadcast", "numpy"}});
        auto ShapeOf0 = makeOP<v3::ShapeOf>({Add0}, {{"output_type", "i64"}});
        auto Gather1 = makeOP<v8::Gather>({ShapeOf0, {0, 1}, 0}, {{"batch_dims", 0}});
        auto Concat0 = makeOP<v0::Concat>({Gather1, {15360l}}, {{"axis", 0}});
        auto Reshape2 = makeOP<v1::Reshape>({Add1, Concat0}, {{"special_zero", false}});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Reshape2, 2, {5120, 5120, -1}});
        auto Reshape3 = makeOP<v1::Reshape>({VariadicSplit0->output(0), {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose0 = makeOP<v1::Transpose>({Reshape3, {0, 2, 1, 3}});
        auto Transpose1 = makeOP<v1::Transpose>({Transpose0, {0, 2, 1, 3}});
        auto Reshape4 = makeOP<v1::Reshape>({Transpose1, {0, -1}}, {{"special_zero", true}});
        auto Reshape5 = makeOP<v1::Reshape>({VariadicSplit0->output(1), {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose2 = makeOP<v1::Transpose>({Reshape5, {0, 2, 1, 3}});
        auto Transpose3 = makeOP<v1::Transpose>({Transpose2, {0, 2, 1, 3}});
        auto Reshape6 = makeOP<v1::Reshape>({Transpose3, {0, -1}}, {{"special_zero", true}});
        auto Reshape7 = makeOP<v1::Reshape>({VariadicSplit0->output(2), {0, 0, 40, 128}}, {{"special_zero", true}});
        auto Transpose4 = makeOP<v1::Transpose>({Reshape7, {0, 2, 1, 3}});
        auto Transpose5 = makeOP<v1::Transpose>({Transpose4, {0, 2, 1, 3}});
        auto Reshape8 = makeOP<v1::Reshape>({Transpose5, {0, -1}}, {{"special_zero", true}});
        auto alibi_slopes = makeConst(element::f32,
                                      ov::Shape({
                                          40,
                                          1,
                                          1,
                                      }),
                                      MOCK_VALUE);
        auto Reshape9 = makeOP<v1::Reshape>({alibi_slopes, {-1}}, {{"special_zero", false}});
        auto Multiply4 = makeOP<v1::Multiply>({Reshape9, -1.000000f}, {{"auto_broadcast", "numpy"}});
        auto Constant11 = makeConst(element::f32,
                                    ov::Shape({
                                        0,
                                        0,
                                        0,
                                        0,
                                    }),
                                    MOCK_VALUE);
        auto Constant12 = v0::Constant::create(element::f32, {}, {0.007812f});
        auto Constant13 = v0::Constant::create(element::i32, {}, {0});
        auto Constant14 = makeConst(element::i32, ov::Shape({0}), {0});
        auto Constant15 = makeConst(element::i32, ov::Shape{0}, {0});
        auto Constant16 = makeConst(element::f32, ov::Shape({0}), {0});
        auto Constant17 = makeConst(element::f32, ov::Shape({0}), {0});
        auto Constant18 = makeConst(element::i32, ov::Shape({}), {0});
        auto Constant19 = makeConst(element::i32, ov::Shape({}), {0});
        auto Constant20 = makeConst(element::i32, ov::Shape({}), {0});
        auto Constant21 = makeConst(element::i32, ov::Shape({0}), {0});
        auto Constant22 = makeConst(element::i32, ov::Shape({0}), {0});
        auto Constant23 = makeConst(element::i32, ov::Shape({0}), {0});
        auto Constant24 = v0::Constant::create(element::i32, Shape{0}, {});
        auto Constant25 = makeConst(element::u8, ov::Shape({0}), {0});
        auto Constant26 = makeConst(element::i32, ov::Shape({0}), {0});
        auto PagedAttentionExtension0 = make_shared<ov::op::PagedAttentionExtension>(
            OutputVector{Reshape4,
                         Reshape6,
                         Reshape8,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         Constant12,
                         Constant13,
                         Multiply4,
                         max_context_len,
                         score_aggregation_window,
                         Constant14,
                         Constant15,
                         Constant16,
                         Constant17,
                         Constant18,
                         Constant19,
                         Constant11,
                         Constant20,
                         Constant21,
                         Constant22,
                         Constant23,
                         Constant24,
                         Constant25,
                         Constant26,
                         v0::Constant::create(element::f32, Shape{0}, {})});
        auto ShapeOf1 = makeOP<v3::ShapeOf>({Transpose5}, {{"output_type", "i64"}});
        auto Gather2 = makeOP<v8::Gather>({ShapeOf1, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({Gather2, 0});
        auto Concat1 = makeOP<v0::Concat>({{0l}, {1l}, {-1l}, Unsqueeze1}, {{"axis", 0}});
        auto Reshape10 = makeOP<v1::Reshape>({PagedAttentionExtension0->output(0), Concat1}, {{"special_zero", true}});
        auto Transpose6 = makeOP<v1::Transpose>({Reshape10, {0, 2, 1, 3}});

        auto res = make_shared<v0::Result>(Transpose6);
        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids,
                               score_aggregation_window,
                               position_ids};

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, params);

        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

TEST_F(SDPAToPATest, SDPATOPATest_Qwen2_5_VL_General) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto inputs_embeds = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, 16}, "inputs_embeds");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{3, DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        ParameterVector params{beam_idx, position_ids, attention_mask, inputs_embeds};

        auto ShapeOf0 = makeOP<v3::ShapeOf>({inputs_embeds}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});
        auto Constant0 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto Constant1 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {1.000000f});
        auto Constant2 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {2.000000f});
        auto Power0 = makeOP<v1::Power>({inputs_embeds, Constant2}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Constant3 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       1,
                                   }),
                                   {0.000001f});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, Constant3}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 = makeOP<v1::Divide>({Constant1, Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply0 = makeOP<v1::Multiply>({inputs_embeds, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Multiply1 = makeOP<v1::Multiply>({Constant0, Multiply0}, {{"auto_broadcast", "numpy"}});
        auto Constant4 = makeConst(element::f32,
                                   ov::Shape({
                                       16,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto MatMul0 = makeOP<v0::MatMul>({Multiply1, Constant4}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape0 = makeOP<v1::Reshape>({MatMul0, {0, 0, 2, 8}}, {{"special_zero", true}});
        auto Transpose0 = makeOP<v1::Transpose>({Reshape0, {0, 2, 1, 3}});
        auto Constant5 = makeConst(element::f32,
                                   ov::Shape({
                                       1,
                                       1,
                                       4,
                                       1,
                                   }),
                                   {1.000000f, 0.031623f, 0.001000f, 0.000032f});
        auto ShapeOf1 = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
        auto Gather2 = makeOP<v8::Gather>({ShapeOf1, {1}, 0}, {{"batch_dims", 0}});
        auto Concat1 = makeOP<v0::Concat>({{3l}, Gather2, {1l}, {1l}}, {{"axis", 0}});
        auto Broadcast1 = makeOP<v3::Broadcast>({Constant5, Concat1}, {{"mode", "bidirectional"}});
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({position_ids, 2});
        auto Convert0 = makeOP<v0::Convert>({Unsqueeze0}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<v0::MatMul>({Broadcast1, Convert0}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose1 = makeOP<v1::Transpose>({MatMul1, {0, 1, 3, 2}});
        auto Concat2 = makeOP<v0::Concat>({Transpose1, Transpose1}, {{"axis", -1}});
        auto Cos0 = makeOP<v0::Cos>({Concat2});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Cos0, -1, {1, 1, 2, 1, 1, 2}});
        auto Gather3 = makeOP<v8::Gather>({VariadicSplit0->output(0), 0, 0}, {{"batch_dims", 0}});
        auto Gather4 = makeOP<v8::Gather>({VariadicSplit0->output(1), 1, 0}, {{"batch_dims", 0}});
        auto Gather5 = makeOP<v8::Gather>({VariadicSplit0->output(2), 2, 0}, {{"batch_dims", 0}});
        auto Gather6 = makeOP<v8::Gather>({VariadicSplit0->output(3), 0, 0}, {{"batch_dims", 0}});
        auto Gather7 = makeOP<v8::Gather>({VariadicSplit0->output(4), 1, 0}, {{"batch_dims", 0}});
        auto Gather8 = makeOP<v8::Gather>({VariadicSplit0->output(5), 2, 0}, {{"batch_dims", 0}});
        auto Concat3 = makeOP<v0::Concat>({Gather3, Gather4, Gather5, Gather6, Gather7, Gather8}, {{"axis", -1}});
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({Concat3, 1});
        auto Multiply2 = makeOP<v1::Multiply>({Transpose0, Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Slice0 = makeOP<v8::Slice>({Transpose0, {4}, {LLONG_MAX}, {1}, {3}});
        auto Convert1 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply3 = makeOP<v1::Multiply>({Slice0, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Slice1 = makeOP<v8::Slice>({Transpose0, {0}, {4}, {1}, {3}});
        auto Concat4 = makeOP<v0::Concat>({Multiply3, Slice1}, {{"axis", -1}});
        auto Sin0 = makeOP<v0::Sin>({Concat2});
        auto VariadicSplit1 = makeOP<v1::VariadicSplit>({Sin0, -1, {1, 1, 2, 1, 1, 2}});
        auto Gather9 = makeOP<v8::Gather>({VariadicSplit1->output(0), 0, 0}, {{"batch_dims", 0}});
        auto Gather10 = makeOP<v8::Gather>({VariadicSplit1->output(1), 1, 0}, {{"batch_dims", 0}});
        auto Gather11 = makeOP<v8::Gather>({VariadicSplit1->output(2), 2, 0}, {{"batch_dims", 0}});
        auto Gather12 = makeOP<v8::Gather>({VariadicSplit1->output(3), 0, 0}, {{"batch_dims", 0}});
        auto Gather13 = makeOP<v8::Gather>({VariadicSplit1->output(4), 1, 0}, {{"batch_dims", 0}});
        auto Gather14 = makeOP<v8::Gather>({VariadicSplit1->output(5), 2, 0}, {{"batch_dims", 0}});
        auto Concat5 = makeOP<v0::Concat>({Gather9, Gather10, Gather11, Gather12, Gather13, Gather14}, {{"axis", -1}});
        auto Unsqueeze2 = makeOP<v0::Unsqueeze>({Concat5, 1});
        auto Multiply4 = makeOP<v1::Multiply>({Concat4, Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Add1 = makeOP<v1::Add>({Multiply2, Multiply4}, {{"auto_broadcast", "numpy"}});
        auto Concat6 = makeOP<v0::Concat>({Gather0, {1l}, {0l}, {8l}}, {{"axis", 0}});
        auto Broadcast2 = makeOP<v3::Broadcast>({0.000000f, Concat6}, {{"mode", "numpy"}});
        auto ReadValue0 = makeOP<v6::ReadValue>(
            {Broadcast2},
            {{"variable_id", "var1"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 1, DYN, 8}}});
        auto Gather15 = makeOP<v8::Gather>({ReadValue0, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant6 = makeConst(element::f32,
                                   ov::Shape({
                                       8,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto MatMul2 = makeOP<v0::MatMul>({Multiply1, Constant6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape1 = makeOP<v1::Reshape>({MatMul2, {0, 0, 1, 8}}, {{"special_zero", true}});
        auto Reshape2 = makeOP<v1::Reshape>({Reshape1, {0, 1, -1, 0}}, {{"special_zero", true}});
        auto Multiply5 = makeOP<v1::Multiply>({Reshape2, Unsqueeze1}, {{"auto_broadcast", "numpy"}});
        auto Slice2 = makeOP<v8::Slice>({Reshape2, {4}, {LLONG_MAX}, {1}, {3}});
        auto Convert2 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply6 = makeOP<v1::Multiply>({Slice2, Convert2}, {{"auto_broadcast", "numpy"}});
        auto Slice3 = makeOP<v8::Slice>({Reshape2, {0}, {4}, {1}, {3}});
        auto Concat7 = makeOP<v0::Concat>({Multiply6, Slice3}, {{"axis", -1}});
        auto Multiply7 = makeOP<v1::Multiply>({Concat7, Unsqueeze2}, {{"auto_broadcast", "numpy"}});
        auto Add2 = makeOP<v1::Add>({Multiply5, Multiply7}, {{"auto_broadcast", "numpy"}});
        auto Concat8 = makeOP<v0::Concat>({Gather15, Add2}, {{"axis", -2}});
        auto Unsqueeze3 = makeOP<v0::Unsqueeze>({Concat8, 2});
        auto ShapeOf2 = makeOP<v3::ShapeOf>({Concat8}, {{"output_type", "i64"}});
        auto Gather16 = makeOP<v8::Gather>({ShapeOf2, {0, 1}, 0}, {{"batch_dims", 0}});
        auto ShapeOf3 = makeOP<v3::ShapeOf>({Gather15}, {{"output_type", "i64"}});
        auto Gather17 = makeOP<v8::Gather>({ShapeOf3, 2, 0}, {{"batch_dims", 0}});
        auto Reshape3 = makeOP<v1::Reshape>({Gather17, {1}}, {{"special_zero", false}});
        auto Gather18 = makeOP<v8::Gather>({ShapeOf1, 2, 0}, {{"batch_dims", 0}});
        auto Reshape4 = makeOP<v1::Reshape>({Gather18, {1}}, {{"special_zero", false}});
        auto Add3 = makeOP<v1::Add>({Reshape3, Reshape4}, {{"auto_broadcast", "numpy"}});
        auto Concat9 = makeOP<v0::Concat>({Gather16, {2l}, Add3, {8l}}, {{"axis", 0}});
        auto Broadcast3 = makeOP<v3::Broadcast>({Unsqueeze3, Concat9}, {{"mode", "bidirectional"}});
        auto Reshape5 = makeOP<v1::Reshape>({Broadcast3, {0, 2, -1, 8}}, {{"special_zero", true}});
        auto Concat10 = makeOP<v0::Concat>({Gather0, {1l}, {0l}, {8l}}, {{"axis", 0}});
        auto Broadcast4 = makeOP<v3::Broadcast>({0.000000f, Concat10}, {{"mode", "numpy"}});
        auto ReadValue1 = makeOP<v6::ReadValue>(
            {Broadcast4},
            {{"variable_id", "var2"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 1, DYN, 8}}});
        auto Gather19 = makeOP<v8::Gather>({ReadValue1, beam_idx, 0}, {{"batch_dims", 0}});
        auto Constant7 = makeConst(element::f32,
                                   ov::Shape({
                                       8,
                                       16,
                                   }),
                                   MOCK_VALUE);
        auto MatMul3 = makeOP<v0::MatMul>({Multiply1, Constant7}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape6 = makeOP<v1::Reshape>({MatMul3, {0, 0, 1, 8}}, {{"special_zero", true}});
        auto Reshape7 = makeOP<v1::Reshape>({Reshape6, {0, 1, -1, 0}}, {{"special_zero", true}});
        auto Concat11 = makeOP<v0::Concat>({Gather19, Reshape7}, {{"axis", -2}});
        auto Unsqueeze4 = makeOP<v0::Unsqueeze>({Concat11, 2});
        auto Broadcast5 = makeOP<v3::Broadcast>({Unsqueeze4, Concat9}, {{"mode", "bidirectional"}});
        auto Reshape8 = makeOP<v1::Reshape>({Broadcast5, {0, 2, -1, 8}}, {{"special_zero", true}});
        auto Constant8 = makeConst(element::boolean, ov::Shape({}), {1});
        auto Squeeze0 = makeOP<v15::Squeeze>({Reshape4}, {{"allow_axis_skip", false}});
        auto Add4 = makeOP<v1::Add>({Gather17, Squeeze0}, {{"auto_broadcast", "numpy"}});
        auto Range0 = makeOP<v4::Range>({0, Add4, 1}, {{"output_type", "i64"}});
        auto Unsqueeze5 = makeOP<v0::Unsqueeze>({Range0, 0});
        auto Unsqueeze6 = makeOP<v0::Unsqueeze>({Unsqueeze5, 1});
        auto Unsqueeze7 = makeOP<v0::Unsqueeze>({Unsqueeze6, 2});
        auto Add5 = makeOP<v1::Add>({Gather17, Gather18}, {{"auto_broadcast", "numpy"}});
        auto Range1 = makeOP<v4::Range>({Gather17, Add5, 1}, {{"output_type", "i64"}});
        auto Unsqueeze8 = makeOP<v0::Unsqueeze>({Range1, 0});
        auto Unsqueeze9 = makeOP<v0::Unsqueeze>({Unsqueeze8, 1});
        auto Unsqueeze10 = makeOP<v0::Unsqueeze>({Unsqueeze9, 3});
        auto LessEqual0 = makeOP<v1::LessEqual>({Unsqueeze7, Unsqueeze10}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd0 = makeOP<v13::BitwiseAnd>({Constant8, LessEqual0}, {{"auto_broadcast", "numpy"}});
        auto Convert3 = makeOP<v0::Convert>({attention_mask}, {{"destination_type", "boolean"}});
        auto ShapeOf4 = makeOP<v3::ShapeOf>({Convert3}, {{"output_type", "i32"}});
        auto ReduceProd0 = makeOP<v1::ReduceProd>({ShapeOf4, 0}, {{"keep_dims", true}});
        auto Concat12 = makeOP<v0::Concat>({ReduceProd0, {-1}}, {{"axis", 0}});
        auto Reshape9 = makeOP<v1::Reshape>({Convert3, Concat12}, {{"special_zero", true}});
        auto Convert4 = makeOP<v0::Convert>({Unsqueeze7}, {{"destination_type", "i32"}});
        auto Squeeze1 = makeOP<v15::Squeeze>({Gather2}, {{"allow_axis_skip", false}});
        auto Range2 = makeOP<v4::Range>({0, Squeeze1, 1}, {{"output_type", "i64"}});
        auto Unsqueeze11 = makeOP<v0::Unsqueeze>({Range2, 1});
        auto Unsqueeze12 = makeOP<v0::Unsqueeze>({Unsqueeze11, 2});
        auto Unsqueeze13 = makeOP<v0::Unsqueeze>({Unsqueeze12, 3});
        auto Convert5 = makeOP<v0::Convert>({Unsqueeze13}, {{"destination_type", "i32"}});
        auto Split0 = makeOP<v1::Split>({ShapeOf4, 0}, {{"num_splits", 2}});
        auto Multiply8 = makeOP<v1::Multiply>({Convert5, Split0->output(1)}, {{"auto_broadcast", "numpy"}});
        auto Add6 = makeOP<v1::Add>({Convert4, Multiply8}, {{"auto_broadcast", "numpy"}});
        auto Gather20 = makeOP<v8::Gather>({Reshape9, Add6, 0}, {{"batch_dims", 0}});
        auto Reshape10 = makeOP<v1::Reshape>({Gather20, {-1}}, {{"special_zero", false}});
        auto ShapeOf5 = makeOP<v3::ShapeOf>({Add6}, {{"output_type", "i32"}});
        auto Reshape11 = makeOP<v1::Reshape>({Reshape10, ShapeOf5}, {{"special_zero", false}});
        auto BitwiseAnd1 = makeOP<v13::BitwiseAnd>({BitwiseAnd0, Reshape11}, {{"auto_broadcast", "numpy"}});
        auto Unsqueeze14 = makeOP<v0::Unsqueeze>({Add4, 0});
        auto Concat13 = makeOP<v0::Concat>({Gather2, {1L}, Reshape4, Unsqueeze14}, {{"axis", 0}});
        auto Broadcast6 = makeOP<v3::Broadcast>({BitwiseAnd1, Concat13}, {{"mode", "bidirectional"}});
        auto Select0 = makeOP<v1::Select>({Broadcast6, 0.000000f, -65504.000000f}, {{"auto_broadcast", "numpy"}});
        auto Slice4 = makeOP<v8::Slice>({Select0, {0}, Add3, {1}, {3}});
        auto ScaledDotProductAttention =
            makeOP<v13::ScaledDotProductAttention>({Add1, Reshape5, Reshape8, Slice4, 0.353553f}, {{"causal", false}});
        auto res = make_shared<v0::Result>(ScaledDotProductAttention);

        model = std::make_shared<ov::Model>(OutputVector{res}, params);
        manager.register_pass<ov::pass::SDPAToPagedAttention>(/*use_per_layer_block_indices_inputs*/ false,
                                                              /*use_score_outputs*/ false,
                                                              /*allow_score_aggregation*/ true,
                                                              /*allow_cache_rotation*/ false,
                                                              /*allow_xattention*/ false,
                                                              /*allow_adaptive_rkv*/ false);
    }
    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto score_aggregation_window =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "score_aggregation_window");
        auto inputs_embeds = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN}, "inputs_embeds");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{3, DYN}, "position_ids");
        auto Unsqueeze0 = makeOP<v0::Unsqueeze>({inputs_embeds, 1});
        auto Const0 = makeConst(element::f32,
                                ov::Shape({
                                    1,
                                    1,
                                    16,
                                }),
                                MOCK_VALUE);
        auto Const1 = makeConst(element::f32,
                                ov::Shape({
                                    1,
                                    1,
                                    1,
                                }),
                                {1.000000f});
        auto Const2 = makeConst(element::f32,
                                ov::Shape({
                                    1,
                                    1,
                                    1,
                                }),
                                {2.000000f});
        auto Power0 = makeOP<v1::Power>({Unsqueeze0, Const2}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Const3 = makeConst(element::f32,
                                ov::Shape({
                                    1,
                                    1,
                                    1,
                                }),
                                {0.000001f});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, Const3}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 = makeOP<v1::Divide>({Const1, Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply0 = makeOP<v1::Multiply>({Unsqueeze0, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Multiply1 = makeOP<v1::Multiply>({Const0, Multiply0}, {{"auto_broadcast", "numpy"}});
        auto Const4 = makeConst(element::f32,
                                ov::Shape({
                                    16,
                                    16,
                                }),
                                MOCK_VALUE);
        auto MatMul0 = makeOP<v0::MatMul>({Multiply1, Const4}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape0 = makeOP<v1::Reshape>({MatMul0, {0, 0, 2, 8}}, {{"special_zero", true}});
        auto Transpose0 = makeOP<v1::Transpose>({Reshape0, {0, 2, 1, 3}});
        auto Const5 = makeConst(element::f32,
                                ov::Shape({
                                    1,
                                    1,
                                    4,
                                    1,
                                }),
                                {1.000000f, 0.031623f, 0.001000f, 0.000032f});
        auto Unsqueeze1 = makeOP<v0::Unsqueeze>({position_ids, -1});
        auto ShapeOf0 = makeOP<v3::ShapeOf>({Unsqueeze1}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {1}, 0}, {{"batch_dims", 0}});
        auto Concat0 = makeOP<v0::Concat>({{3l}, Gather0, {1l}, {1l}}, {{"axis", 0}});
        auto Broadcast0 = makeOP<v3::Broadcast>({Const5, Concat0}, {{"mode", "bidirectional"}});
        auto Unsqueeze2 = makeOP<v0::Unsqueeze>({Unsqueeze1, 2});
        auto Convert0 = makeOP<v0::Convert>({Unsqueeze2}, {{"destination_type", "f32"}});
        auto MatMul1 = makeOP<v0::MatMul>({Broadcast0, Convert0}, {{"transpose_a", false}, {"transpose_b", false}});
        auto Transpose1 = makeOP<v1::Transpose>({MatMul1, {0, 1, 3, 2}});
        auto Concat1 = makeOP<v0::Concat>({Transpose1, Transpose1}, {{"axis", -1}});
        auto Cos0 = makeOP<v0::Cos>({Concat1});
        auto VariadicSplit0 = makeOP<v1::VariadicSplit>({Cos0, -1, {1, 1, 2, 1, 1, 2}});
        auto Gather1 = makeOP<v8::Gather>({VariadicSplit0->output(0), 0, 0}, {{"batch_dims", 0}});
        auto Gather2 = makeOP<v8::Gather>({VariadicSplit0->output(1), 1, 0}, {{"batch_dims", 0}});
        auto Gather3 = makeOP<v8::Gather>({VariadicSplit0->output(2), 2, 0}, {{"batch_dims", 0}});
        auto Gather4 = makeOP<v8::Gather>({VariadicSplit0->output(3), 0, 0}, {{"batch_dims", 0}});
        auto Gather5 = makeOP<v8::Gather>({VariadicSplit0->output(4), 1, 0}, {{"batch_dims", 0}});
        auto Gather6 = makeOP<v8::Gather>({VariadicSplit0->output(5), 2, 0}, {{"batch_dims", 0}});
        auto Concat2 = makeOP<v0::Concat>({Gather1, Gather2, Gather3, Gather4, Gather5, Gather6}, {{"axis", -1}});
        auto Unsqueeze3 = makeOP<v0::Unsqueeze>({Concat2, 1});
        auto Multiply2 = makeOP<v1::Multiply>({Transpose0, Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Slice0 = makeOP<v8::Slice>({Transpose0, {4}, {LLONG_MAX}, {1}, {3}});
        auto Convert1 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply3 = makeOP<v1::Multiply>({Slice0, Convert1}, {{"auto_broadcast", "numpy"}});
        auto Slice1 = makeOP<v8::Slice>({Transpose0, {0}, {4}, {1}, {3}});
        auto Concat3 = makeOP<v0::Concat>({Multiply3, Slice1}, {{"axis", -1}});
        auto Sin0 = makeOP<v0::Sin>({Concat1});
        auto VariadicSplit1 = makeOP<v1::VariadicSplit>({Sin0, -1, {1, 1, 2, 1, 1, 2}});
        auto Gather7 = makeOP<v8::Gather>({VariadicSplit1->output(0), 0, 0}, {{"batch_dims", 0}});
        auto Gather8 = makeOP<v8::Gather>({VariadicSplit1->output(1), 1, 0}, {{"batch_dims", 0}});
        auto Gather9 = makeOP<v8::Gather>({VariadicSplit1->output(2), 2, 0}, {{"batch_dims", 0}});
        auto Gather10 = makeOP<v8::Gather>({VariadicSplit1->output(3), 0, 0}, {{"batch_dims", 0}});
        auto Gather11 = makeOP<v8::Gather>({VariadicSplit1->output(4), 1, 0}, {{"batch_dims", 0}});
        auto Gather12 = makeOP<v8::Gather>({VariadicSplit1->output(5), 2, 0}, {{"batch_dims", 0}});
        auto Concat4 = makeOP<v0::Concat>({Gather7, Gather8, Gather9, Gather10, Gather11, Gather12}, {{"axis", -1}});
        auto Unsqueeze4 = makeOP<v0::Unsqueeze>({Concat4, 1});
        auto Multiply4 = makeOP<v1::Multiply>({Concat3, Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Add1 = makeOP<v1::Add>({Multiply2, Multiply4}, {{"auto_broadcast", "numpy"}});
        auto Transpose2 = makeOP<v1::Transpose>({Add1, {0, 2, 1, 3}});
        auto Reshape1 = makeOP<v1::Reshape>({Transpose2, {0, -1}}, {{"special_zero", true}});
        auto Const6 = makeConst(element::f32,
                                ov::Shape({
                                    8,
                                    16,
                                }),
                                MOCK_VALUE);
        auto MatMul2 = makeOP<v0::MatMul>({Multiply1, Const6}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape2 = makeOP<v1::Reshape>({MatMul2, {0, 0, 1, 8}}, {{"special_zero", true}});
        auto Reshape3 = makeOP<v1::Reshape>({Reshape2, {0, 1, -1, 0}}, {{"special_zero", true}});
        auto Multiply5 = makeOP<v1::Multiply>({Reshape3, Unsqueeze3}, {{"auto_broadcast", "numpy"}});
        auto Slice2 = makeOP<v8::Slice>({Reshape3, {4}, {LLONG_MAX}, {1}, {3}});
        auto Convert2 = makeOP<v0::Convert>({-1}, {{"destination_type", "f32"}});
        auto Multiply6 = makeOP<v1::Multiply>({Slice2, Convert2}, {{"auto_broadcast", "numpy"}});
        auto Slice3 = makeOP<v8::Slice>({Reshape3, {0}, {4}, {1}, {3}});
        auto Concat5 = makeOP<v0::Concat>({Multiply6, Slice3}, {{"axis", -1}});
        auto Multiply7 = makeOP<v1::Multiply>({Concat5, Unsqueeze4}, {{"auto_broadcast", "numpy"}});
        auto Add2 = makeOP<v1::Add>({Multiply5, Multiply7}, {{"auto_broadcast", "numpy"}});
        auto Transpose3 = makeOP<v1::Transpose>({Add2, {0, 2, 1, 3}});
        auto Reshape4 = makeOP<v1::Reshape>({Transpose3, {0, -1}}, {{"special_zero", true}});
        auto Const7 = makeConst(element::f32,
                                ov::Shape({
                                    8,
                                    16,
                                }),
                                MOCK_VALUE);
        auto MatMul3 = makeOP<v0::MatMul>({Multiply1, Const7}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape5 = makeOP<v1::Reshape>({MatMul3, {0, 0, 1, 8}}, {{"special_zero", true}});
        auto Reshape6 = makeOP<v1::Reshape>({Reshape5, {0, 1, -1, 0}}, {{"special_zero", true}});
        auto Transpose4 = makeOP<v1::Transpose>({Reshape6, {0, 2, 1, 3}});
        auto Reshape7 = makeOP<v1::Reshape>({Transpose4, {0, -1}}, {{"special_zero", true}});
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});

        auto scale = makeConst(element::f32, ov::Shape{}, {0.353553f});
        auto sliding_window = makeConst(element::i32, ov::Shape{}, {0});
        auto alibi_slopes = v0::Constant::create(element::f32, Shape{0}, {});
        auto rotated_block_indices = v0::Constant::create(element::i32, Shape{0}, {});
        auto rotation_deltas = v0::Constant::create(element::i32, Shape{0}, {});
        auto rotation_trig_lut = v0::Constant::create(element::f32, Shape{0}, {});
        auto xattention_threshold = v0::Constant::create(element::f32, Shape{0}, {});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), {0});
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), {0});
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = v0::Constant::create(element::i32, Shape{0}, {});
        auto adaptive_rkv_diversity_block_set_indices = v0::Constant::create(element::i32, Shape{0}, {});
        auto adaptive_rkv_diversity_block_set_indices_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto token_type_ids_stub = v0::Constant::create(element::i32, Shape{0}, {});

        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto PagedAttentionExtension0 = make_shared<ov::op::PagedAttentionExtension>(
            OutputVector{Reshape1,
                         Reshape4,
                         Reshape7,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes,
                         max_context_len,
                         score_aggregation_window,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         sinks,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids_stub,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});

        auto ShapeOf1 = makeOP<opset3::ShapeOf>({Transpose4}, {{"output_type", "i64"}});
        auto Gather13 = makeOP<opset8::Gather>({ShapeOf1, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze5 = makeOP<opset1::Unsqueeze>({Gather13, 0});
        auto Concat6 = makeOP<opset1::Concat>({{0l}, {1l}, {-1l}, Unsqueeze5}, {{"axis", 0}});
        auto Reshape8 =
            makeOP<opset1::Reshape>({PagedAttentionExtension0->output(0), Concat6}, {{"special_zero", true}});
        auto Transpose5 = makeOP<opset1::Transpose>({Reshape8, {0, 2, 1, 3}});
        auto res = make_shared<v0::Result>(Transpose5);

        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               inputs_embeds,
                               score_aggregation_window,
                               position_ids};

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, params);

        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

// Gemma test: Because the mask depends on token_type_ids, the
// transformation must forward token_type_ids to the resulting PagedAttention node.
TEST_F(SDPAToPATest, SDPAToPA_Gemma3_TokenTypeIds) {
    {
        auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
        auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
        auto token_type_ids = ov::test::utils::make_param(element::i64, PartialShape{1, DYN}, "token_type_ids");
        ParameterVector params{beam_idx, position_ids, attention_mask, input_ids, token_type_ids};

        auto ShapeOf0 = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
        auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});

        auto Constant0 = makeConst(element::f32, ov::Shape({32000, 128}), MOCK_VALUE);
        auto Convert3 = makeOP<v0::Convert>({input_ids}, {{"destination_type", "i32"}});
        auto Gather1 = makeOP<v8::Gather>({Constant0, Convert3, 0}, {{"batch_dims", 0}});
        auto Power0 = makeOP<v1::Power>({Gather1, single_val(3, 2.0f)}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, single_val(3, 1e-6f)}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 =
            makeOP<v1::Divide>({single_val(3, 1.0f), Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply1 = makeOP<v1::Multiply>({Gather1, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Constant_w = makeConst(element::f32, ov::Shape({1, 1, 128}), MOCK_VALUE);
        auto Multiply2 = makeOP<v1::Multiply>({Constant_w, Multiply1}, {{"auto_broadcast", "numpy"}});

        auto q_weight = makeConst(element::f32, ov::Shape({512, 128}), MOCK_VALUE);
        auto MatMul_q = makeOP<v0::MatMul>({Multiply2, q_weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape_q = makeOP<v1::Reshape>({MatMul_q, {0, 0, 4, 128}}, {{"special_zero", true}});
        auto Q = makeOP<v1::Transpose>({Reshape_q, {0, 2, 1, 3}});

        auto k_weight = makeConst(element::f32, ov::Shape({128, 128}), MOCK_VALUE);
        auto MatMul_k = makeOP<v0::MatMul>({Multiply2, k_weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape_k = makeOP<v1::Reshape>({MatMul_k, {0, 0, 1, 128}}, {{"special_zero", true}});
        auto K_cur = makeOP<v1::Transpose>({Reshape_k, {0, 2, 1, 3}});

        auto v_weight = makeConst(element::f32, ov::Shape({128, 128}), MOCK_VALUE);
        auto MatMul_v = makeOP<v0::MatMul>({Multiply2, v_weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape_v = makeOP<v1::Reshape>({MatMul_v, {0, 0, 1, 128}}, {{"special_zero", true}});
        auto V_cur = makeOP<v1::Transpose>({Reshape_v, {0, 2, 1, 3}});

        auto k_init_shape = makeOP<v0::Concat>({Gather0, {1l}, {0l}, {128l}}, {{"axis", 0}});
        auto k_init = makeOP<v3::Broadcast>({0.0f, k_init_shape}, {{"mode", "numpy"}});
        auto k_read = makeOP<v6::ReadValue>(
            {k_init},
            {{"variable_id", "k_cache"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 1, DYN, 128}}});
        auto k_past = makeOP<v8::Gather>({k_read, beam_idx, 0}, {{"batch_dims", 0}});
        auto k_concat = makeOP<v0::Concat>({k_past, K_cur}, {{"axis", -2}});

        auto v_init_shape = makeOP<v0::Concat>({Gather0, {1l}, {0l}, {128l}}, {{"axis", 0}});
        auto v_init = makeOP<v3::Broadcast>({0.0f, v_init_shape}, {{"mode", "numpy"}});
        auto v_read = makeOP<v6::ReadValue>(
            {v_init},
            {{"variable_id", "v_cache"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 1, DYN, 128}}});
        auto v_past = makeOP<v8::Gather>({v_read, beam_idx, 0}, {{"batch_dims", 0}});
        auto v_concat = makeOP<v0::Concat>({v_past, V_cur}, {{"axis", -2}});

        auto k_unsqueeze = makeOP<v0::Unsqueeze>({k_concat, 2});
        auto k_shape = makeOP<v3::ShapeOf>({k_concat}, {{"output_type", "i64"}});
        auto k_gather_dims = makeOP<v8::Gather>({k_shape, {0, 1}, 0}, {{"batch_dims", 0}});
        auto k_gather_dims2 = makeOP<v8::Gather>({k_shape, {2, 3}, 0}, {{"batch_dims", 0}});
        auto k_bcast_shape = makeOP<v0::Concat>({k_gather_dims, {4l}, k_gather_dims2}, {{"axis", 0}});
        auto k_broadcast = makeOP<v3::Broadcast>({k_unsqueeze, k_bcast_shape}, {{"mode", "bidirectional"}});
        auto K = makeOP<v1::Reshape>({k_broadcast, {0, 4, -1, 128}}, {{"special_zero", true}});

        auto v_unsqueeze = makeOP<v0::Unsqueeze>({v_concat, 2});
        auto V = makeOP<v1::Reshape>(
            {makeOP<v3::Broadcast>({v_unsqueeze, k_bcast_shape}, {{"mode", "bidirectional"}}), {0, 4, -1, 128}},
            {{"special_zero", true}});

        auto Constant_true1 = makeConst(element::boolean, ov::Shape({}), {1});
        auto Constant_true2 = makeConst(element::boolean, ov::Shape({}), {1});

        auto ShapeOf_pos = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
        auto Gather_cur = makeOP<v8::Gather>({ShapeOf_pos, 1, 0}, {{"batch_dims", 0}});
        auto Reshape_cur = makeOP<v1::Reshape>({Gather_cur, {1}}, {{"special_zero", false}});
        auto Squeeze_cur = makeOP<v0::Squeeze>({Reshape_cur, 0});

        auto ShapeOf_past = makeOP<v3::ShapeOf>({k_past}, {{"output_type", "i64"}});
        auto Gather_past = makeOP<v8::Gather>({ShapeOf_past, 2, 0}, {{"batch_dims", 0}});

        auto total_len = makeOP<v1::Add>({Squeeze_cur, Gather_past}, {{"auto_broadcast", "numpy"}});
        auto Range_kv = makeOP<v4::Range>({0, total_len, 1}, {{"output_type", "i64"}});
        auto Unsqueeze_kv0 = makeOP<v0::Unsqueeze>({Range_kv, 0});
        auto Unsqueeze_kv1 = makeOP<v0::Unsqueeze>({Unsqueeze_kv0, 1});
        auto Unsqueeze_kv2 = makeOP<v0::Unsqueeze>({Unsqueeze_kv1, 2});
        auto kv_idx = makeOP<v0::Convert>({Unsqueeze_kv2}, {{"destination_type", "f32"}});

        auto Range_q_start = makeOP<v1::Add>({Gather_past, Gather_cur}, {{"auto_broadcast", "numpy"}});
        auto Range_q = makeOP<v4::Range>({Gather_past, Range_q_start, 1}, {{"output_type", "f32"}});
        auto Unsqueeze_q0 = makeOP<v0::Unsqueeze>({Range_q, 0});
        auto Unsqueeze_q1 = makeOP<v0::Unsqueeze>({Unsqueeze_q0, 1});
        auto q_idx = makeOP<v0::Unsqueeze>({Unsqueeze_q1, 3});

        auto sw_offset = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1024.0f});
        auto sw_add = makeOP<v1::Add>({q_idx, sw_offset}, {{"auto_broadcast", "numpy"}});
        auto sw_greater = makeOP<v1::Greater>({kv_idx, sw_add}, {{"auto_broadcast", "numpy"}});

        auto causal_le = makeOP<v1::LessEqual>({kv_idx, q_idx}, {{"auto_broadcast", "numpy"}});
        auto tti_q = makeOP<v1::Reshape>({token_type_ids, {1, 1, -1, 1}}, {{"special_zero", false}});
        auto tti_kv = makeOP<v1::Reshape>({token_type_ids, {1, 1, 1, -1}}, {{"special_zero", false}});
        auto same_group = makeOP<v1::Equal>({tti_q, tti_kv}, {{"auto_broadcast", "numpy"}});
        auto causal_or_block = makeOP<v13::BitwiseOr>({causal_le, same_group}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd0 = makeOP<v13::BitwiseAnd>({Constant_true2, sw_greater}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd1 = makeOP<v13::BitwiseAnd>({BitwiseAnd0, causal_or_block}, {{"auto_broadcast", "numpy"}});
        auto BitwiseAnd2 = makeOP<v13::BitwiseAnd>({Constant_true1, BitwiseAnd1}, {{"auto_broadcast", "numpy"}});

        auto Convert_am = makeOP<v0::Convert>({attention_mask}, {{"destination_type", "boolean"}});
        auto ShapeOf_am = makeOP<v3::ShapeOf>({Convert_am}, {{"output_type", "i32"}});
        auto ReduceProd_am = makeOP<v1::ReduceProd>({ShapeOf_am, 0}, {{"keep_dims", true}});
        auto Concat_am = makeOP<v0::Concat>({ReduceProd_am, {-1}}, {{"axis", 0}});
        auto Reshape_am = makeOP<v1::Reshape>({Convert_am, Concat_am}, {{"special_zero", true}});
        auto kv_idx_i32 = makeOP<v0::Convert>({Unsqueeze_kv2}, {{"destination_type", "i32"}});
        auto Gather0_batch = makeOP<v8::Gather>({ShapeOf_pos, {0}, 0}, {{"batch_dims", 0}});
        auto Squeeze_batch = makeOP<v0::Squeeze>({Gather0_batch});
        auto Range_batch = makeOP<v4::Range>({0, Squeeze_batch, 1}, {{"output_type", "i64"}});
        auto Unsq_b0 = makeOP<v0::Unsqueeze>({Range_batch, 1});
        auto Unsq_b1 = makeOP<v0::Unsqueeze>({Unsq_b0, 2});
        auto Unsq_b2 = makeOP<v0::Unsqueeze>({Unsq_b1, 3});
        auto batch_idx = makeOP<v0::Convert>({Unsq_b2}, {{"destination_type", "i32"}});
        auto Split_am = makeOP<v1::Split>({ShapeOf_am, 0}, {{"num_splits", 2}});
        auto Multiply_idx = makeOP<v1::Multiply>({batch_idx, Split_am->output(1)}, {{"auto_broadcast", "numpy"}});
        auto flat_idx = makeOP<v1::Add>({kv_idx_i32, Multiply_idx}, {{"auto_broadcast", "numpy"}});
        auto Gather_am = makeOP<v8::Gather>({Reshape_am, flat_idx, 0}, {{"batch_dims", 0}});
        auto Reshape_am2 = makeOP<v1::Reshape>({Gather_am, {-1}}, {{"special_zero", false}});
        auto ShapeOf_idx = makeOP<v3::ShapeOf>({flat_idx}, {{"output_type", "i32"}});
        auto Reshape_am3 = makeOP<v1::Reshape>({Reshape_am2, ShapeOf_idx}, {{"special_zero", false}});

        auto BitwiseAnd3 = makeOP<v13::BitwiseAnd>({BitwiseAnd2, Reshape_am3}, {{"auto_broadcast", "numpy"}});
        auto total_len_unsq = makeOP<v0::Unsqueeze>({total_len, 0});
        auto bcast_shape = makeOP<v0::Concat>({Gather0_batch, {1l}, Reshape_cur, total_len_unsq}, {{"axis", 0}});
        auto Broadcast_mask = makeOP<v3::Broadcast>({BitwiseAnd3, bcast_shape}, {{"mode", "bidirectional"}});
        auto Select_mask = makeOP<v1::Select>({Broadcast_mask, 0.0f, -65504.0f}, {{"auto_broadcast", "numpy"}});
        auto past_len_reshape = makeOP<v1::Reshape>({Gather_past, {1}}, {{"special_zero", false}});
        auto slice_end = makeOP<v1::Add>({past_len_reshape, Reshape_cur}, {{"auto_broadcast", "numpy"}});
        auto Slice_mask = makeOP<v8::Slice>({Select_mask, {0}, slice_end, {1}, {3}});

        auto ScaledDotProductAttention =
            makeOP<v13::ScaledDotProductAttention>({Q, K, V, Slice_mask, 0.125f}, {{"causal", false}});
        auto res = make_shared<v0::Result>(ScaledDotProductAttention);

        model = std::make_shared<ov::Model>(OutputVector{res}, params);
        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }

    {
        auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
        auto block_indices_begins =
            ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
        auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
        auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
        auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
        auto value_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "value_cache.0");
        auto key_cache_0 =
            ov::test::utils::make_param(element::dynamic, PartialShape{DYN, DYN, DYN, DYN}, "key_cache.0");
        auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "input_ids");
        auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
        auto token_type_ids_param = ov::test::utils::make_param(element::i64, PartialShape{1, DYN}, "token_type_ids");

        auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto rotation_deltas = makeConst(element::i32, ov::Shape{0}, {0});
        auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), {0});
        auto xattention_block_size = makeConst(element::i32, ov::Shape({}), {0});
        auto xattention_stride = makeConst(element::i32, ov::Shape({}), {0});
        auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
        auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), {0});
        auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), {0});

        ParameterVector params{max_context_len,
                               block_indices_begins,
                               block_indices,
                               subsequence_begins,
                               past_lens,
                               value_cache_0,
                               key_cache_0,
                               input_ids,
                               position_ids,
                               token_type_ids_param};

        auto Constant0 = makeConst(element::f32, ov::Shape({32000, 128}), MOCK_VALUE);
        auto Unsqueeze_ids = makeOP<v0::Unsqueeze>({input_ids, 1});
        auto Convert3 = makeOP<v0::Convert>({Unsqueeze_ids}, {{"destination_type", "i32"}});
        auto Gather1 = makeOP<v8::Gather>({Constant0, Convert3, 0}, {{"batch_dims", 0}});
        auto Power0 = makeOP<v1::Power>({Gather1, single_val(3, 2.0f)}, {{"auto_broadcast", "numpy"}});
        auto ReduceMean0 = makeOP<v1::ReduceMean>({Power0, {-1}}, {{"keep_dims", true}});
        auto Add0 = makeOP<v1::Add>({ReduceMean0, single_val(3, 1e-6f)}, {{"auto_broadcast", "numpy"}});
        auto Sqrt0 = makeOP<v0::Sqrt>({Add0});
        auto Divide0 =
            makeOP<v1::Divide>({single_val(3, 1.0f), Sqrt0}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto Multiply1 = makeOP<v1::Multiply>({Gather1, Divide0}, {{"auto_broadcast", "numpy"}});
        auto Constant_w = makeConst(element::f32, ov::Shape({1, 1, 128}), MOCK_VALUE);
        auto Multiply2 = makeOP<v1::Multiply>({Constant_w, Multiply1}, {{"auto_broadcast", "numpy"}});

        auto q_weight = makeConst(element::f32, ov::Shape({512, 128}), MOCK_VALUE);
        auto MatMul_q = makeOP<v0::MatMul>({Multiply2, q_weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape_q = makeOP<v1::Reshape>({MatMul_q, {0, 0, 4, 128}}, {{"special_zero", true}});
        auto Transpose_q = makeOP<v1::Transpose>({Reshape_q, {0, 2, 1, 3}});
        auto Transpose_q2 = makeOP<v1::Transpose>({Transpose_q, {0, 2, 1, 3}});
        auto Q_flat = makeOP<v1::Reshape>({Transpose_q2, {0, -1}}, {{"special_zero", true}});

        auto k_weight = makeConst(element::f32, ov::Shape({128, 128}), MOCK_VALUE);
        auto MatMul_k = makeOP<v0::MatMul>({Multiply2, k_weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape_k = makeOP<v1::Reshape>({MatMul_k, {0, 0, 1, 128}}, {{"special_zero", true}});
        auto Transpose_k = makeOP<v1::Transpose>({Reshape_k, {0, 2, 1, 3}});
        auto Transpose_k2 = makeOP<v1::Transpose>({Transpose_k, {0, 2, 1, 3}});
        auto K_flat = makeOP<v1::Reshape>({Transpose_k2, {0, -1}}, {{"special_zero", true}});

        auto MatMul_v = makeOP<v0::MatMul>({Multiply2, makeConst(element::f32, ov::Shape({128, 128}), MOCK_VALUE)},
                                           {{"transpose_a", false}, {"transpose_b", true}});
        auto Reshape_v = makeOP<v1::Reshape>({MatMul_v, {0, 0, 1, 128}}, {{"special_zero", true}});
        auto Transpose_v = makeOP<v1::Transpose>({Reshape_v, {0, 2, 1, 3}});
        auto Transpose_v2 = makeOP<v1::Transpose>({Transpose_v, {0, 2, 1, 3}});
        auto V_flat = makeOP<v1::Reshape>({Transpose_v2, {0, -1}}, {{"special_zero", true}});

        auto sw_neg = makeConst(element::f32, ov::Shape({1, 1, 1, 1}), {-1024.0f});
        auto Squeeze_sw = makeOP<v15::Squeeze>({sw_neg}, {{"allow_axis_skip", false}});
        auto Convert_sw = makeOP<v0::Convert>({Squeeze_sw}, {{"destination_type", "i32"}});
        auto sliding_window = makeOP<v1::Multiply>({Convert_sw, -1}, {{"auto_broadcast", "numpy"}});

        auto scale = v0::Constant::create(element::f32, Shape{}, {0.125f});
        auto alibi_slopes = v0::Constant::create(element::f32, Shape{0}, {});
        auto sinks = v0::Constant::create(element::f32, Shape{0, 0, 0, 0}, {});

        auto token_type_ids_i32 = makeOP<v0::Convert>({token_type_ids_param}, {{"destination_type", "i32"}});
        auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
        auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
        auto PA = std::make_shared<ov::op::PagedAttentionExtension>(
            OutputVector{Q_flat,
                         K_flat,
                         V_flat,
                         key_cache_0,
                         value_cache_0,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         scale,
                         sliding_window,
                         alibi_slopes,
                         max_context_len,
                         score_aggregation_window,
                         rotated_block_indices,
                         rotation_deltas,
                         rotation_trig_lut,
                         xattention_threshold,
                         xattention_block_size,
                         xattention_stride,
                         sinks,
                         adaptive_rkv_start_size,
                         adaptive_rkv_evictable_sizes,
                         adaptive_rkv_diversity_block_set_indices,
                         adaptive_rkv_diversity_block_set_indices_begins,
                         token_type_ids_i32,
                         qq_bias,
                         qq_bias_begins,
                         v0::Constant::create(element::f32, Shape{0}, {})});

        auto ShapeOf_v = makeOP<v3::ShapeOf>({Transpose_v2}, {{"output_type", "i64"}});
        auto Gather_dim = makeOP<v8::Gather>({ShapeOf_v, -1, 0}, {{"batch_dims", 0}});
        auto Unsqueeze_dim = makeOP<v0::Unsqueeze>({Gather_dim, 0});
        auto pa_shape = makeOP<v0::Concat>({{0l}, {1l}, {-1l}, Unsqueeze_dim}, {{"axis", 0}});
        auto pa_reshape = makeOP<v1::Reshape>({PA->output(0), pa_shape}, {{"special_zero", true}});
        auto pa_transpose = makeOP<v1::Transpose>({pa_reshape, {0, 2, 1, 3}});

        auto res = makeOP<v0::Result>({pa_transpose});

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, params);

        comparator.disable(FunctionsComparator::PRECISIONS);
        disable_result_friendly_names_check();
        disable_rt_info_check();
    }
}

TEST(SDPAToPA, FullAttention_TokenTypeIdsNotForwarded) {
    // When token_type_ids is a model parameter but NOT referenced in the attention
    // mask (purely causal mask), SDPAToPagedAttention mustn't forward it to PA.

    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
    auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
    auto token_type_ids = ov::test::utils::make_param(element::i64, PartialShape{1, DYN}, "token_type_ids");
    ParameterVector params{beam_idx, position_ids, attention_mask, input_ids, token_type_ids};

    // Batch size for KV-cache init shape
    auto shape_ids = makeOP<v3::ShapeOf>({input_ids}, {{"output_type", "i64"}});
    auto batch_dim = makeOP<v8::Gather>({shape_ids, {0}, 0}, {{"batch_dims", 0}});

    // Embedding: input_ids → hidden [B, S, 128]
    auto embed_w = makeConst(element::f32, ov::Shape({32000, 128}), MOCK_VALUE);
    auto hidden = makeOP<v8::Gather>({embed_w, makeOP<v0::Convert>({input_ids}, {{"destination_type", "i32"}}), 0},
                                     {{"batch_dims", 0}});

    // Q [B, 4, S, 128], K_cur/V_cur [B, 1, S, 128] via MatMul + Reshape + Transpose
    auto Q_mm = makeOP<v0::MatMul>({hidden, makeConst(element::f32, ov::Shape({512, 128}), MOCK_VALUE)},
                                   {{"transpose_a", false}, {"transpose_b", true}});
    auto Q =
        makeOP<v1::Transpose>({makeOP<v1::Reshape>({Q_mm, {0, 0, 4, 128}}, {{"special_zero", true}}), {0, 2, 1, 3}});
    auto K_mm = makeOP<v0::MatMul>({hidden, makeConst(element::f32, ov::Shape({128, 128}), MOCK_VALUE)},
                                   {{"transpose_a", false}, {"transpose_b", true}});
    auto K_cur =
        makeOP<v1::Transpose>({makeOP<v1::Reshape>({K_mm, {0, 0, 1, 128}}, {{"special_zero", true}}), {0, 2, 1, 3}});
    auto V_mm = makeOP<v0::MatMul>({hidden, makeConst(element::f32, ov::Shape({128, 128}), MOCK_VALUE)},
                                   {{"transpose_a", false}, {"transpose_b", true}});
    auto V_cur =
        makeOP<v1::Transpose>({makeOP<v1::Reshape>({V_mm, {0, 0, 1, 128}}, {{"special_zero", true}}), {0, 2, 1, 3}});

    // KV cache: ReadValue(init) → Gather(beam_idx) → Concat(cur)
    auto k_init_shape = makeOP<v0::Concat>({batch_dim, {1l}, {0l}, {128l}}, {{"axis", 0}});
    auto k_read = makeOP<v6::ReadValue>(
        {makeOP<v3::Broadcast>({0.0f, k_init_shape}, {{"mode", "numpy"}})},
        {{"variable_id", "k_cache"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 1, DYN, 128}}});
    auto k_past = makeOP<v8::Gather>({k_read, beam_idx, 0}, {{"batch_dims", 0}});
    auto k_concat = makeOP<v0::Concat>({k_past, K_cur}, {{"axis", -2}});

    auto v_init_shape = makeOP<v0::Concat>({batch_dim, {1l}, {0l}, {128l}}, {{"axis", 0}});
    auto v_read = makeOP<v6::ReadValue>(
        {makeOP<v3::Broadcast>({0.0f, v_init_shape}, {{"mode", "numpy"}})},
        {{"variable_id", "v_cache"}, {"variable_type", "f32"}, {"variable_shape", PartialShape{DYN, 1, DYN, 128}}});
    auto v_past = makeOP<v8::Gather>({v_read, beam_idx, 0}, {{"batch_dims", 0}});
    auto v_concat = makeOP<v0::Concat>({v_past, V_cur}, {{"axis", -2}});

    // GQA broadcast: K/V [B, 1, S, 128] → [B, 4, S, 128]
    auto k_unsqueeze = makeOP<v0::Unsqueeze>({k_concat, 2});
    auto k_shape = makeOP<v3::ShapeOf>({k_concat}, {{"output_type", "i64"}});
    auto k_gather_dims = makeOP<v8::Gather>({k_shape, {0, 1}, 0}, {{"batch_dims", 0}});
    auto k_gather_dims2 = makeOP<v8::Gather>({k_shape, {2, 3}, 0}, {{"batch_dims", 0}});
    auto k_bcast_shape = makeOP<v0::Concat>({k_gather_dims, {4l}, k_gather_dims2}, {{"axis", 0}});
    auto K = makeOP<v1::Reshape>(
        {makeOP<v3::Broadcast>({k_unsqueeze, k_bcast_shape}, {{"mode", "bidirectional"}}), {0, 4, -1, 128}},
        {{"special_zero", true}});
    auto V = makeOP<v1::Reshape>(
        {makeOP<v3::Broadcast>({makeOP<v0::Unsqueeze>({v_concat, 2}), k_bcast_shape}, {{"mode", "bidirectional"}}),
         {0, 4, -1, 128}},
        {{"special_zero", true}});

    // Purely causal + attention_mask (token_type_ids is NOT used in the mask)
    auto ShapeOf_pos = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
    auto Gather_cur = makeOP<v8::Gather>({ShapeOf_pos, 1, 0}, {{"batch_dims", 0}});
    auto Reshape_cur = makeOP<v1::Reshape>({Gather_cur, {1}}, {{"special_zero", false}});
    auto Squeeze_cur = makeOP<v0::Squeeze>({Reshape_cur, 0});
    auto Gather_past =
        makeOP<v8::Gather>({makeOP<v3::ShapeOf>({k_past}, {{"output_type", "i64"}}), 2, 0}, {{"batch_dims", 0}});
    auto total_len = makeOP<v1::Add>({Squeeze_cur, Gather_past}, {{"auto_broadcast", "numpy"}});

    auto Range_kv = makeOP<v4::Range>({0, total_len, 1}, {{"output_type", "i64"}});
    auto Unsqueeze_kv2 = makeOP<v0::Unsqueeze>({makeOP<v0::Unsqueeze>({makeOP<v0::Unsqueeze>({Range_kv, 0}), 1}), 2});
    auto kv_idx = makeOP<v0::Convert>({Unsqueeze_kv2}, {{"destination_type", "f32"}});
    auto kv_idx_i32 = makeOP<v0::Convert>({Unsqueeze_kv2}, {{"destination_type", "i32"}});

    auto Range_q_start = makeOP<v1::Add>({Gather_past, Gather_cur}, {{"auto_broadcast", "numpy"}});
    auto Range_q = makeOP<v4::Range>({Gather_past, Range_q_start, 1}, {{"output_type", "f32"}});
    auto q_idx = makeOP<v0::Unsqueeze>({makeOP<v0::Unsqueeze>({makeOP<v0::Unsqueeze>({Range_q, 0}), 1}), 3});

    auto causal_le = makeOP<v1::LessEqual>({kv_idx, q_idx}, {{"auto_broadcast", "numpy"}});
    auto BitwiseAnd0 = makeOP<v13::BitwiseAnd>({makeConst(element::boolean, ov::Shape({}), {1}), causal_le},
                                               {{"auto_broadcast", "numpy"}});

    auto Convert_am = makeOP<v0::Convert>({attention_mask}, {{"destination_type", "boolean"}});
    auto ShapeOf_am = makeOP<v3::ShapeOf>({Convert_am}, {{"output_type", "i32"}});
    auto ReduceProd_am = makeOP<v1::ReduceProd>({ShapeOf_am, 0}, {{"keep_dims", true}});
    auto Reshape_am = makeOP<v1::Reshape>({Convert_am, makeOP<v0::Concat>({ReduceProd_am, {-1}}, {{"axis", 0}})},
                                          {{"special_zero", true}});
    auto Gather0_batch = makeOP<v8::Gather>({ShapeOf_pos, {0}, 0}, {{"batch_dims", 0}});
    auto Range_batch = makeOP<v4::Range>({0, makeOP<v0::Squeeze>({Gather0_batch}), 1}, {{"output_type", "i64"}});
    auto b_unsq2 = makeOP<v0::Unsqueeze>({makeOP<v0::Unsqueeze>({makeOP<v0::Unsqueeze>({Range_batch, 1}), 2}), 3});
    auto batch_idx = makeOP<v0::Convert>({b_unsq2}, {{"destination_type", "i32"}});
    auto Split_am = makeOP<v1::Split>({ShapeOf_am, 0}, {{"num_splits", 2}});
    auto flat_idx = makeOP<v1::Add>(
        {kv_idx_i32, makeOP<v1::Multiply>({batch_idx, Split_am->output(1)}, {{"auto_broadcast", "numpy"}})},
        {{"auto_broadcast", "numpy"}});
    auto Gather_am = makeOP<v8::Gather>({Reshape_am, flat_idx, 0}, {{"batch_dims", 0}});
    auto Reshape_am3 = makeOP<v1::Reshape>({makeOP<v1::Reshape>({Gather_am, {-1}}, {{"special_zero", false}}),
                                            makeOP<v3::ShapeOf>({flat_idx}, {{"output_type", "i32"}})},
                                           {{"special_zero", false}});

    auto BitwiseAnd3 = makeOP<v13::BitwiseAnd>({BitwiseAnd0, Reshape_am3}, {{"auto_broadcast", "numpy"}});
    auto total_len_unsq = makeOP<v0::Unsqueeze>({total_len, 0});
    auto bcast_shape = makeOP<v0::Concat>({Gather0_batch, {1l}, Reshape_cur, total_len_unsq}, {{"axis", 0}});
    auto Broadcast_mask = makeOP<v3::Broadcast>({BitwiseAnd3, bcast_shape}, {{"mode", "bidirectional"}});
    auto Select_mask = makeOP<v1::Select>({Broadcast_mask, 0.0f, -65504.0f}, {{"auto_broadcast", "numpy"}});
    auto past_len_rs = makeOP<v1::Reshape>({Gather_past, {1}}, {{"special_zero", false}});
    auto slice_end = makeOP<v1::Add>({past_len_rs, Reshape_cur}, {{"auto_broadcast", "numpy"}});
    auto Slice_mask = makeOP<v8::Slice>({Select_mask, {0}, slice_end, {1}, {3}});

    auto sdpa = makeOP<v13::ScaledDotProductAttention>({Q, K, V, Slice_mask, 0.125f}, {{"causal", false}});
    auto model = std::make_shared<ov::Model>(OutputVector{std::make_shared<v0::Result>(sdpa)}, params);

    ov::pass::Manager pass_manager;
    pass_manager.register_pass<ov::pass::SDPAToPagedAttention>();
    pass_manager.run_passes(model);

    std::shared_ptr<ov::op::PagedAttentionExtension> pa;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto node = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op)) {
            pa = node;
        }
    }
    ASSERT_NE(pa, nullptr) << "SDPAToPagedAttention did not produce PagedAttentionExtension";

    auto tti_source = pa->input_value(25).get_node_shared_ptr();
    auto tti_param = ov::as_type_ptr<v0::Parameter>(tti_source);
    EXPECT_EQ(tti_param, nullptr) << "token_type_ids parameter must not be wired to PA when not in mask";
    auto tti_const = ov::as_type_ptr<v0::Constant>(tti_source);
    ASSERT_NE(tti_const, nullptr) << "PA token_type_ids (port 25) should be a Constant";
    EXPECT_EQ(tti_const->get_shape(), ov::Shape{0}) << "PA token_type_ids disabled sentinel must have Shape{0}";
}

TEST(SDPAToPA, Gemma3n_SharedKVCache_TwoLayersSameReadValue) {
    // Replicates real Gemma 3n architecture:
    // - inputs_embeds [?,?,2048], 2 KV heads, 8 Q heads, head_dim=256, GQA ratio=4
    // - RMSNorm → K/V/Q projections → KV cache → GQA broadcast → SDPA
    // - Layers 18 and 20 share the same K/V cache (same ReadValue variable_id)

    const int hidden_size = 2048;
    const int kv_heads = 2;
    const int q_heads = 8;
    const int head_dim = 256;
    const int kv_proj_size = kv_heads * head_dim;  // 512
    const int q_proj_size = q_heads * head_dim;    // 2048
    const int gqa_ratio = q_heads / kv_heads;      // 4

    // Linear projection (MatMul → Reshape → Transpose)
    // Returns transposed output with shape [batch, heads, seq, head_dim]
    auto make_projection = [&](std::shared_ptr<ov::Node> input, int out_size, int heads) {
        auto weight = makeConst(element::f32, ov::Shape({(size_t)out_size, (size_t)hidden_size}), MOCK_VALUE);
        auto matmul = makeOP<v0::MatMul>({input, weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto reshape = makeOP<v1::Reshape>({matmul, {0, 0, heads, head_dim}}, {{"special_zero", true}});
        return makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    };

    // KV cache path (Variable → ReadValue → Gather(beam_idx) → Concat(past, cur))
    // Returns {concat, past, assign, variable}
    struct KVCacheResult {
        std::shared_ptr<ov::Node> concat;
        std::shared_ptr<ov::Node> past;
        std::shared_ptr<v6::Assign> assign;
    };
    auto make_kv_cache = [&](std::shared_ptr<ov::Node> cur,
                             const std::string& var_id,
                             std::shared_ptr<ov::Node> batch_gather,
                             std::shared_ptr<ov::Node> beam) -> KVCacheResult {
        auto var = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, kv_heads, DYN, head_dim}, element::f32, var_id});
        auto init_shape =
            makeOP<v0::Concat>({batch_gather, {(int64_t)kv_heads}, {0l}, {(int64_t)head_dim}}, {{"axis", 0}});
        auto init = makeOP<v3::Broadcast>({0.0f, init_shape}, {{"mode", "numpy"}});
        std::shared_ptr<ov::Node> read = std::make_shared<v6::ReadValue>(init, var);
        auto past = makeOP<v8::Gather>({read, beam, 0}, {{"batch_dims", 0}});
        auto concat = makeOP<v0::Concat>({past, cur}, {{"axis", -2}});
        auto assign = std::make_shared<v6::Assign>(concat, var);
        return {concat, past, assign};
    };

    // GQA broadcast (Unsqueeze → Broadcast → Reshape to expand KV heads to Q heads)
    auto make_gqa_broadcast = [&](std::shared_ptr<ov::Node> kv_concat, std::shared_ptr<ov::Node> bcast_shape) {
        auto unsqueeze = makeOP<v0::Unsqueeze>({kv_concat, 2});
        auto broadcast = makeOP<v3::Broadcast>({unsqueeze, bcast_shape}, {{"mode", "bidirectional"}});
        return makeOP<v1::Reshape>({broadcast, {0, q_heads, -1, head_dim}}, {{"special_zero", true}});
    };

    // Stub mask subgraph: only ensures position_ids and attention_mask are connected to the graph.
    // The transformation removes attention_mask and rewires position_ids, so it doesn't inspect mask internals.
    auto make_attn_mask =
        [&](std::shared_ptr<ov::Node> pos_ids, std::shared_ptr<ov::Node> attn_mask, std::shared_ptr<ov::Node> kv_past) {
            auto shape_pos = makeOP<v3::ShapeOf>({pos_ids}, {{"output_type", "i64"}});
            auto cur_len = makeOP<v8::Gather>({shape_pos, 1, 0}, {{"batch_dims", 0}});
            auto cur_len_1d = makeOP<v1::Reshape>({cur_len, {1}}, {{"special_zero", false}});
            auto cur_len_scalar = makeOP<v0::Squeeze>({cur_len_1d, 0});

            auto shape_past = makeOP<v3::ShapeOf>({kv_past}, {{"output_type", "i64"}});
            auto past_len = makeOP<v8::Gather>({shape_past, 2, 0}, {{"batch_dims", 0}});

            auto total_len = makeOP<v1::Add>({cur_len_scalar, past_len}, {{"auto_broadcast", "numpy"}});
            auto total_len_unsq = makeOP<v0::Unsqueeze>({total_len, 0});
            auto batch_dim = makeOP<v8::Gather>({shape_pos, {0}, 0}, {{"batch_dims", 0}});
            auto bcast_shape = makeOP<v0::Concat>({batch_dim, {1l}, cur_len_1d, total_len_unsq}, {{"axis", 0}});

            auto mask_f32 = makeOP<v0::Convert>({attn_mask}, {{"destination_type", "f32"}});
            auto mask_bcast = makeOP<v3::Broadcast>({mask_f32, bcast_shape}, {{"mode", "bidirectional"}});
            auto past_len_1d = makeOP<v1::Reshape>({past_len, {1}}, {{"special_zero", false}});
            auto slice_end = makeOP<v1::Add>({past_len_1d, cur_len_1d}, {{"auto_broadcast", "numpy"}});
            return makeOP<v8::Slice>({mask_bcast, {0}, slice_end, {1}, {3}});
        };

    // RMSNorm: x / sqrt(mean(x^2) + eps) * weight
    auto make_rms_norm = [&](std::shared_ptr<ov::Node> input, int size) {
        auto power = makeOP<v1::Power>({input, single_val(3, 2.0f)}, {{"auto_broadcast", "numpy"}});
        auto mean = makeOP<v1::ReduceMean>({power, {-1}}, {{"keep_dims", true}});
        auto add_eps = makeOP<v1::Add>({mean, single_val(3, 1e-6f)}, {{"auto_broadcast", "numpy"}});
        auto sqrt = makeOP<v0::Sqrt>({add_eps});
        auto div = makeOP<v1::Divide>({input, sqrt}, {{"auto_broadcast", "numpy"}, {"m_pythondiv", true}});
        auto weight = makeConst(element::f32, ov::Shape({1, 1, (size_t)size}), MOCK_VALUE);
        return makeOP<v1::Multiply>({div, weight}, {{"auto_broadcast", "numpy"}});
    };

    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
    auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto inputs_embeds =
        ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, hidden_size}, "inputs_embeds");
    ParameterVector params{beam_idx, position_ids, attention_mask, inputs_embeds};

    auto ShapeOf0 = makeOP<v3::ShapeOf>({inputs_embeds}, {{"output_type", "i64"}});
    auto Gather0 = makeOP<v8::Gather>({ShapeOf0, {0}, 0}, {{"batch_dims", 0}});

    auto ln_out = make_rms_norm(inputs_embeds, hidden_size);

    // K/V projections and cache
    auto K_cur = make_projection(ln_out, kv_proj_size, kv_heads);
    auto V_cur = make_projection(ln_out, kv_proj_size, kv_heads);

    auto [k_concat, k_past, k_assign] = make_kv_cache(K_cur, "past_key_values.18.keypresent.18.key", Gather0, beam_idx);
    auto [v_concat, v_past, v_assign] =
        make_kv_cache(V_cur, "past_key_values.18.valuepresent.18.value", Gather0, beam_idx);

    // GQA broadcast shape (shared between K and V)
    auto k_shape = makeOP<v3::ShapeOf>({k_concat}, {{"output_type", "i64"}});
    auto k_gather_dims = makeOP<v8::Gather>({k_shape, {0, 1}, 0}, {{"batch_dims", 0}});
    auto k_gather_dims2 = makeOP<v8::Gather>({k_shape, {2, 3}, 0}, {{"batch_dims", 0}});
    auto bcast_shape_kv = makeOP<v0::Concat>({k_gather_dims, {(int64_t)gqa_ratio}, k_gather_dims2}, {{"axis", 0}});

    auto K_shared = make_gqa_broadcast(k_concat, bcast_shape_kv);
    auto V_shared = make_gqa_broadcast(v_concat, bcast_shape_kv);

    auto Slice_mask = make_attn_mask(position_ids, attention_mask, k_past);

    // Two SDPA layers sharing the same K/V, each with own Q projection
    auto Q_18 = make_projection(ln_out, q_proj_size, q_heads);
    auto sdpa_18 =
        makeOP<v13::ScaledDotProductAttention>({Q_18, K_shared, V_shared, Slice_mask, 1.0f}, {{"causal", false}});

    auto Q_20 = make_projection(ln_out, q_proj_size, q_heads);
    auto sdpa_20 =
        makeOP<v13::ScaledDotProductAttention>({Q_20, K_shared, V_shared, Slice_mask, 1.0f}, {{"causal", false}});

    auto add_outputs = makeOP<v1::Add>({sdpa_18, sdpa_20}, {numpy_broadcast});
    auto res = make_shared<v0::Result>(add_outputs);

    auto model = std::make_shared<ov::Model>(OutputVector{res}, SinkVector{k_assign, v_assign}, params);

    ov::pass::Manager pass_manager;
    pass_manager.register_pass<ov::pass::SDPAToPagedAttention>();
    pass_manager.run_passes(model);

    std::vector<std::shared_ptr<ov::op::PagedAttentionExtension>> pa_nodes;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op)) {
            pa_nodes.push_back(pa);
        }
    }

    ASSERT_EQ(pa_nodes.size(), 2u) << "Expected 2 PagedAttention nodes (owner + shared)";

    // Identify owner and shared by write_kv_cache attribute
    std::shared_ptr<ov::op::PagedAttentionExtension> owner_pa, shared_pa;
    for (const auto& pa : pa_nodes) {
        if (pa->get_write_kv_cache()) {
            ASSERT_EQ(owner_pa, nullptr) << "Expected exactly one owner PA (write_kv_cache=true)";
            owner_pa = pa;
        } else {
            ASSERT_EQ(shared_pa, nullptr) << "Expected exactly one shared PA (write_kv_cache=false)";
            shared_pa = pa;
        }
    }
    ASSERT_NE(owner_pa, nullptr) << "No owner PA found (write_kv_cache=true)";
    ASSERT_NE(shared_pa, nullptr) << "No shared PA found (write_kv_cache=false)";

    // Both PAs must reference the SAME key_cache and value_cache Parameters
    auto owner_k = owner_pa->input(3).get_source_output().get_node_shared_ptr();
    auto owner_v = owner_pa->input(4).get_source_output().get_node_shared_ptr();
    auto shared_k = shared_pa->input(3).get_source_output().get_node_shared_ptr();
    auto shared_v = shared_pa->input(4).get_source_output().get_node_shared_ptr();
    EXPECT_EQ(owner_k, shared_k) << "Owner and shared PA should share the same key_cache Parameter";
    EXPECT_EQ(owner_v, shared_v) << "Owner and shared PA should share the same value_cache Parameter";

    // Only 1 unique key_cache and 1 unique value_cache Parameter should exist
    size_t key_cache_count = 0, value_cache_count = 0;
    for (const auto& param : model->get_parameters()) {
        if (param->get_friendly_name().find("key_cache") != std::string::npos)
            key_cache_count++;
        if (param->get_friendly_name().find("value_cache") != std::string::npos)
            value_cache_count++;
    }
    EXPECT_EQ(key_cache_count, 1u) << "Expected 1 key_cache parameter (shared)";
    EXPECT_EQ(value_cache_count, 1u) << "Expected 1 value_cache parameter (shared)";
}

TEST(SDPAToPA, SingleLayerSlidingWindow) {
    // Simplified Gemma3-270 model with a single attention layer.
    // The key part is the sliding window mask subgraph (BitwiseAnd chain)
    // that gptoss_gemma3_sliding_window_pattern() must match to extract the window size.

    const int num_heads = 4;
    const int head_dim = 256;
    const int hidden_size = num_heads * head_dim;  // 1024
    const int64_t sliding_window_offset = -512;

    auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
    auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    ParameterVector params{input_ids, attention_mask, position_ids, beam_idx};

    // Embedding (simplified)
    auto embed_weight = makeConst(element::f32, ov::Shape{32000, (size_t)hidden_size}, MOCK_VALUE);
    auto embeddings = makeOP<v8::Gather>({embed_weight, input_ids, 0}, {{"batch_dims", 0}});

    // Shared shape info (used by mask and KV cache helpers)
    auto shape_pos = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
    auto batch_dim = makeOP<v8::Gather>({shape_pos, {0}, 0}, {{"batch_dims", 0}});

    // Gemma3 sliding window mask subgraph
    auto make_gemma3_sliding_window_mask = [&](std::shared_ptr<ov::Node> pos_ids,
                                               std::shared_ptr<ov::Node> attn_mask,
                                               int64_t sw_offset) {
        auto shape_pos = makeOP<v3::ShapeOf>({pos_ids}, {{"output_type", "i64"}});
        auto batch_dim = makeOP<v8::Gather>({shape_pos, {0}, 0}, {{"batch_dims", 0}});
        auto cur_len_scalar = makeOP<v8::Gather>({shape_pos, 1, 0}, {{"batch_dims", 0}});

        // kv_idx: [1, 1, total_len]
        auto kv_range = makeOP<v4::Range>({0, cur_len_scalar, 1}, {{"output_type", "i64"}});
        auto kv_unsq1 = makeOP<v0::Unsqueeze>({kv_range, 0});
        auto kv_idx = makeOP<v0::Unsqueeze>({kv_unsq1, 0});

        // q_idx: [1, 1, cur_len, 1]
        auto q_range = makeOP<v4::Range>({0, cur_len_scalar, 1}, {{"output_type", "i64"}});
        auto q_unsq1 = makeOP<v0::Unsqueeze>({q_range, 0});
        auto q_unsq2 = makeOP<v0::Unsqueeze>({q_unsq1, 0});
        auto q_idx = makeOP<v0::Unsqueeze>({q_unsq2, 3});

        // Causal mask: LessEqual(kv_idx, q_idx)
        auto less_equal = makeOP<v1::LessEqual>({kv_idx, q_idx}, {numpy_broadcast});

        // Sliding window: Greater(kv_idx, q_idx + offset)
        auto offset_const = makeConst(element::i64, ov::Shape({1, 1, 1, 1}), {(int)sw_offset});
        auto add_offset = makeOP<v1::Add>({q_idx, offset_const}, {numpy_broadcast});
        auto greater = makeOP<v1::Greater>({kv_idx, add_offset}, {numpy_broadcast});

        // BitwiseAnd chain for sliding window
        auto const_true_1 = makeConst(element::boolean, ov::Shape({}), {1});
        auto bitwise_and_0 = makeOP<v13::BitwiseAnd>({const_true_1, greater}, {{"auto_broadcast", "numpy"}});
        auto bitwise_and_1 = makeOP<v13::BitwiseAnd>({bitwise_and_0, less_equal}, {{"auto_broadcast", "numpy"}});
        auto const_true_2 = makeConst(element::boolean, ov::Shape({}), {1});
        auto bitwise_and_2 = makeOP<v13::BitwiseAnd>({const_true_2, bitwise_and_1}, {{"auto_broadcast", "numpy"}});

        // attention_mask → boolean reshape [batch, 1, 1, seq]
        auto attn_mask_bool = makeOP<v0::Convert>({attn_mask}, {{"destination_type", "boolean"}});
        auto attn_mask_reshape = makeOP<v1::Reshape>({attn_mask_bool, {0, 1, 1, -1}}, {{"special_zero", true}});

        // Sliding window mask: combined with attention_mask
        auto bitwise_and_3 = makeOP<v13::BitwiseAnd>({bitwise_and_2, attn_mask_reshape}, {{"auto_broadcast", "numpy"}});

        // Broadcast shape [batch, 1, cur_len, total_len]
        auto cur_len_unsq = makeOP<v0::Unsqueeze>({cur_len_scalar, 0});
        auto bcast_shape = makeOP<v0::Concat>({batch_dim, {1l}, cur_len_unsq, cur_len_unsq}, {{"axis", 0}});

        auto sw_broadcast = makeOP<v3::Broadcast>({bitwise_and_3, bcast_shape}, {{"mode", "bidirectional"}});
        return makeOP<v1::Select>({sw_broadcast, 0.0f, -65504.0f}, {numpy_broadcast});
    };

    auto sw_select = make_gemma3_sliding_window_mask(position_ids, attention_mask, sliding_window_offset);

    struct KVCacheResult {
        std::shared_ptr<ov::Node> concat;
        std::shared_ptr<v6::Assign> assign;
    };
    auto make_kv_cache = [&](std::shared_ptr<ov::Node> cur, const std::string& var_id) -> KVCacheResult {
        auto var = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, num_heads, DYN, head_dim}, element::f32, var_id});
        auto init_shape =
            makeOP<v0::Concat>({batch_dim, {(int64_t)num_heads}, {0l}, {(int64_t)head_dim}}, {{"axis", 0}});
        auto init = makeOP<v3::Broadcast>({0.0f, init_shape}, {{"mode", "numpy"}});
        std::shared_ptr<ov::Node> read = std::make_shared<v6::ReadValue>(init, var);
        auto past = makeOP<v8::Gather>({read, beam_idx, 0}, {{"batch_dims", 0}});
        auto concat = makeOP<v0::Concat>({past, cur}, {{"axis", -2}});
        auto assign = std::make_shared<v6::Assign>(concat, var);
        return {concat, assign};
    };

    // Projection helper (simplified: no RoPE, no GQA, no bias)
    auto make_projection = [&](std::shared_ptr<ov::Node> input, int out_size, int heads) {
        auto weight = makeConst(element::f32, ov::Shape({(size_t)out_size, (size_t)hidden_size}), MOCK_VALUE);
        auto matmul = makeOP<v0::MatMul>({input, weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto reshape = makeOP<v1::Reshape>({matmul, {0, 0, heads, head_dim}}, {{"special_zero", true}});
        return makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    };

    // Single layer: Sliding window attention
    auto Q_0 = make_projection(embeddings, hidden_size, num_heads);
    auto K_0 = make_projection(embeddings, hidden_size, num_heads);
    auto V_0 = make_projection(embeddings, hidden_size, num_heads);

    auto kv_0 = make_kv_cache(K_0, "past_key_values.0.key");
    auto vv_0 = make_kv_cache(V_0, "past_key_values.0.value");

    auto sdpa_0 =
        makeOP<v13::ScaledDotProductAttention>({Q_0, kv_0.concat, vv_0.concat, sw_select, 1.0f}, {{"causal", false}});

    // Output (simplified: no output projection, no residual, no MLP)
    auto res = std::make_shared<v0::Result>(sdpa_0);

    auto model = std::make_shared<ov::Model>(OutputVector{res}, SinkVector{kv_0.assign, vv_0.assign}, params);

    ov::pass::Manager pass_manager;
    pass_manager.register_pass<ov::pass::SDPAToPagedAttention>();
    pass_manager.run_passes(model);

    std::shared_ptr<ov::op::PagedAttentionExtension> pa;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto node = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op)) {
            pa = node;
        }
    }
    ASSERT_NE(pa, nullptr);

    // Check sliding_window value (input port 10)
    // Should have offset * -1 = 512
    auto sw_input = pa->input_value(10);
    auto mul = ov::as_type_ptr<v1::Multiply>(sw_input.get_node_shared_ptr());
    ASSERT_NE(mul, nullptr) << "PA sliding_window should be Multiply node (offset * -1)";

    // Verify the -1 constant
    auto neg_one = ov::as_type_ptr<v0::Constant>(mul->input_value(1).get_node_shared_ptr());
    ASSERT_NE(neg_one, nullptr);
    EXPECT_EQ(neg_one->cast_vector<int32_t>()[0], -1);

    // Trace through Convert → Squeeze → original constant
    auto convert_node = mul->input_value(0).get_node_shared_ptr();
    std::shared_ptr<ov::Node> squeeze_node;
    if (ov::as_type_ptr<v0::Convert>(convert_node)) {
        squeeze_node = convert_node->input_value(0).get_node_shared_ptr();
    } else {
        squeeze_node = convert_node;
    }

    std::shared_ptr<v0::Constant> offset_node;
    if (auto sq = ov::as_type_ptr<v15::Squeeze>(squeeze_node)) {
        offset_node = ov::as_type_ptr<v0::Constant>(sq->input_value(0).get_node_shared_ptr());
    } else {
        offset_node = ov::as_type_ptr<v0::Constant>(squeeze_node);
    }
    ASSERT_NE(offset_node, nullptr) << "Could not find original offset constant";
    EXPECT_EQ(offset_node->cast_vector<int64_t>()[0], sliding_window_offset);
}

TEST(SDPAToPA, Gemma4_PerLayerSlidingWindow) {
    // Gemma4 model with 2 layers: one sliding (sw=1024), one global (sw=0).
    // Verifies that gemma4_sliding_window_pattern() correctly extracts per-layer sliding window values.

    const int num_heads = 4;
    const int head_dim = 128;
    const int hidden_size = num_heads * head_dim;
    const int64_t sliding_window_size = 1024;

    auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
    auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    ParameterVector params{input_ids, attention_mask, position_ids, beam_idx};

    auto embed_weight = makeConst(element::f32, ov::Shape{32000, (size_t)hidden_size}, MOCK_VALUE);
    auto embeddings = makeOP<v8::Gather>({embed_weight, input_ids, 0}, {{"batch_dims", 0}});

    auto shape_pos = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
    auto batch_dim = makeOP<v8::Gather>({shape_pos, {0}, 0}, {{"batch_dims", 0}});

    auto make_gemma4_sliding_mask = [&](std::shared_ptr<ov::Node> pos_ids, int64_t sw_size) {
        auto shape_pos = makeOP<v3::ShapeOf>({pos_ids}, {{"output_type", "i64"}});
        auto cur_len = makeOP<v8::Gather>({shape_pos, 1, 0}, {{"batch_dims", 0}});

        // q_idx and kv_idx ranges
        auto q_range = makeOP<v4::Range>({0, cur_len, 1}, {{"output_type", "i64"}});
        auto q_unsq = makeOP<v0::Unsqueeze>({q_range, 1});
        auto kv_range = makeOP<v4::Range>({0, cur_len, 1}, {{"output_type", "i64"}});
        auto kv_unsq = makeOP<v0::Unsqueeze>({kv_range, 0});

        // distance = q_idx - kv_idx
        auto subtract = makeOP<v1::Subtract>({q_unsq, kv_unsq}, {numpy_broadcast});

        // GreaterEqual(distance, sw_const) -> true where distance >= sw (out of window)
        auto sw_const = makeConst(element::i64, ov::Shape({}), {sw_size});
        auto ge = makeOP<v1::GreaterEqual>({subtract, sw_const}, {numpy_broadcast});

        // Unsqueeze twice to get [1, 1, seq, seq] shape
        auto unsq_0 = makeOP<v0::Unsqueeze>({ge, 0});
        auto unsq_1 = makeOP<v0::Unsqueeze>({unsq_0, 0});

        // inner Select: where(ge, -inf, 0) -> mask out tokens outside window
        auto inner_select = makeOP<v1::Select>({unsq_1, -65504.0f, 0.0f}, {numpy_broadcast});

        // outer Select: combine with causal mask
        auto causal = makeConst(element::boolean, ov::Shape({}), {1});
        auto outer_select = makeOP<v1::Select>({causal, 0.0f, inner_select}, {numpy_broadcast});

        // Slice (identity slice to match pattern)
        auto cur_len_unsq = makeOP<v0::Unsqueeze>({cur_len, 0});
        return makeOP<v8::Slice>({outer_select, {0}, cur_len_unsq, {1}, {3}});
    };

    // Gemma4 global layer mask: Slice(Broadcast(...)) - no GreaterEqual pattern
    auto make_gemma4_global_mask = [&](std::shared_ptr<ov::Node> pos_ids, std::shared_ptr<ov::Node> attn_mask) {
        auto shape_pos = makeOP<v3::ShapeOf>({pos_ids}, {{"output_type", "i64"}});
        auto cur_len = makeOP<v8::Gather>({shape_pos, 1, 0}, {{"batch_dims", 0}});
        auto batch = makeOP<v8::Gather>({shape_pos, {0}, 0}, {{"batch_dims", 0}});

        auto attn_bool = makeOP<v0::Convert>({attn_mask}, {{"destination_type", "boolean"}});
        auto cur_len_unsq = makeOP<v0::Unsqueeze>({cur_len, 0});
        auto bcast_shape = makeOP<v0::Concat>({batch, {1l}, cur_len_unsq, cur_len_unsq}, {{"axis", 0}});
        auto bcast = makeOP<v3::Broadcast>({attn_bool, bcast_shape}, {{"mode", "bidirectional"}});
        return makeOP<v8::Slice>({bcast, {0}, cur_len_unsq, {1}, {3}});
    };

    auto make_kv_cache = [&](std::shared_ptr<ov::Node> cur, const std::string& var_id) {
        auto var = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, num_heads, DYN, head_dim}, element::f32, var_id});
        auto init_shape =
            makeOP<v0::Concat>({batch_dim, {(int64_t)num_heads}, {0l}, {(int64_t)head_dim}}, {{"axis", 0}});
        auto init = makeOP<v3::Broadcast>({0.0f, init_shape}, {{"mode", "numpy"}});
        std::shared_ptr<ov::Node> read = std::make_shared<v6::ReadValue>(init, var);
        auto past = makeOP<v8::Gather>({read, beam_idx, 0}, {{"batch_dims", 0}});
        auto concat = makeOP<v0::Concat>({past, cur}, {{"axis", -2}});
        auto assign = std::make_shared<v6::Assign>(concat, var);
        return std::make_pair(concat, assign);
    };

    auto make_projection = [&](std::shared_ptr<ov::Node> input, int out_size, int heads) {
        auto weight = makeConst(element::f32, ov::Shape({(size_t)out_size, (size_t)hidden_size}), MOCK_VALUE);
        auto matmul = makeOP<v0::MatMul>({input, weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto reshape = makeOP<v1::Reshape>({matmul, {0, 0, heads, head_dim}}, {{"special_zero", true}});
        return makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    };

    auto merge_heads_to_hidden = [&](std::shared_ptr<ov::Node> x) {
        auto transposed = makeOP<v1::Transpose>({x, {0, 2, 1, 3}});
        return makeOP<v1::Reshape>({transposed, {0, 0, hidden_size}}, {{"special_zero", true}});
    };

    // Layer 0: Sliding window (sw=1024)
    auto Q_0 = make_projection(embeddings, hidden_size, num_heads);
    auto K_0 = make_projection(embeddings, hidden_size, num_heads);
    auto V_0 = make_projection(embeddings, hidden_size, num_heads);
    auto [k_concat_0, k_assign_0] = make_kv_cache(K_0, "past_key_values.0.key");
    auto [v_concat_0, v_assign_0] = make_kv_cache(V_0, "past_key_values.0.value");
    auto mask_0 = make_gemma4_sliding_mask(position_ids, sliding_window_size);
    auto sdpa_0 =
        makeOP<v13::ScaledDotProductAttention>({Q_0, k_concat_0, v_concat_0, mask_0, 1.0f}, {{"causal", false}});
    auto sdpa_0_hidden = merge_heads_to_hidden(sdpa_0);

    // Layer 1: Global attention (sw=0)
    auto Q_1 = make_projection(sdpa_0_hidden, hidden_size, num_heads);
    auto K_1 = make_projection(sdpa_0_hidden, hidden_size, num_heads);
    auto V_1 = make_projection(sdpa_0_hidden, hidden_size, num_heads);
    auto [k_concat_1, k_assign_1] = make_kv_cache(K_1, "past_key_values.1.key");
    auto [v_concat_1, v_assign_1] = make_kv_cache(V_1, "past_key_values.1.value");
    auto mask_1 = make_gemma4_global_mask(position_ids, attention_mask);
    auto sdpa_1 =
        makeOP<v13::ScaledDotProductAttention>({Q_1, k_concat_1, v_concat_1, mask_1, 1.0f}, {{"causal", false}});

    auto res = std::make_shared<v0::Result>(sdpa_1);
    auto model = std::make_shared<ov::Model>(OutputVector{res},
                                             SinkVector{k_assign_0, v_assign_0, k_assign_1, v_assign_1},
                                             params);

    ov::pass::Manager pass_manager;
    pass_manager.register_pass<ov::pass::SDPAToPagedAttention>();
    pass_manager.run_passes(model);

    // Find all PagedAttention nodes
    std::vector<std::shared_ptr<ov::op::PagedAttentionExtension>> pa_nodes;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto node = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op)) {
            pa_nodes.push_back(node);
        }
    }
    ASSERT_EQ(pa_nodes.size(), 2u) << "Expected 2 PA nodes (sliding + global)";

    // PA input port 10 is sliding_window
    // Layer 0 (sliding): Trace through Convert -> Squeeze -> original Constant
    auto trace_to_const = [](const ov::Output<ov::Node>& output) -> std::shared_ptr<v0::Constant> {
        auto node = output.get_node_shared_ptr();
        if (ov::as_type_ptr<v0::Convert>(node))
            node = node->input_value(0).get_node_shared_ptr();
        if (ov::as_type_ptr<v15::Squeeze>(node))
            node = node->input_value(0).get_node_shared_ptr();
        return ov::as_type_ptr<v0::Constant>(node);
    };

    auto sw_0 = trace_to_const(pa_nodes[0]->input_value(10));
    ASSERT_NE(sw_0, nullptr) << "Layer 0 sliding_window should trace to a Constant";
    EXPECT_EQ(sw_0->cast_vector<int64_t>()[0], sliding_window_size);

    // Layer 1 (global): should be Constant(0)
    auto sw_1 = ov::as_type_ptr<v0::Constant>(pa_nodes[1]->input_value(10).get_node_shared_ptr());
    ASSERT_NE(sw_1, nullptr) << "Layer 1 sliding_window should be a Constant";
    EXPECT_EQ(sw_1->cast_vector<int32_t>()[0], 0);
}

TEST_F(SDPAToPATest, SDPAToPA_LFM2_EliminateConvPaddingMaskGating) {
    {
        auto attention_mask = ov::test::utils::make_param(element::i32, PartialShape{DYN, DYN}, "attention_mask");
        auto slice = makeOP<v8::Slice>({attention_mask, {0}, {1}, {1}, {1}});
        auto unsqueeze = makeOP<v0::Unsqueeze>({slice, 1});
        auto convert = makeOP<v0::Convert>({unsqueeze}, {{"destination_type", "f32"}});
        auto multiply = makeOP<v1::Multiply>({convert, 1024.0f}, {{"auto_broadcast", "numpy"}});
        auto add = makeOP<v1::Add>({multiply, 1024.0f}, {{"auto_broadcast", "numpy"}});
        auto multiply_gate_param = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, DYN}, "gate_param");
        auto multiply_gate = makeOP<v1::Multiply>({multiply_gate_param, add}, {{"auto_broadcast", "numpy"}});

        auto matmul_param = ov::test::utils::make_param(element::f32, PartialShape{48, 16}, "weights");
        auto matmul =
            makeOP<v0::MatMul>({matmul_param, multiply_gate}, {{"transpose_a", false}, {"transpose_b", true}});
        auto res = makeOP<v0::Result>({matmul});

        ParameterVector params{attention_mask, matmul_param, multiply_gate_param};
        model = std::make_shared<ov::Model>(OutputVector{res}, ParameterVector{params});

        ov::pass::Manager pass_manager;
        pass_manager.set_per_pass_validation(false);
        pass_manager.register_pass<ov::pass::EliminateConvPaddingMaskGating>();
        pass_manager.run_passes(model);

        model->remove_parameter(params[0]);
    }
    {
        auto multiply_gate_param = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, DYN}, "gate_param");
        auto matmul_param = ov::test::utils::make_param(element::f32, PartialShape{48, 16}, "weights");
        auto matmul =
            makeOP<v0::MatMul>({matmul_param, multiply_gate_param}, {{"transpose_a", false}, {"transpose_b", true}});
        auto res = makeOP<v0::Result>({matmul});

        ParameterVector params{multiply_gate_param, matmul_param};

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, ParameterVector{params});
    }
}
// Scale without shift (synthetic): the mask-scale Multiply is structurally identical to a collapsed
// gate, so this checks the gate is still found while the inner Multiply (consumer = gate Multiply)
// is not mistaken for it.
TEST_F(SDPAToPATest, SDPAToPA_LFM2_EliminateConvPaddingMaskGating_NoAdd) {
    {
        auto attention_mask = ov::test::utils::make_param(element::i32, PartialShape{DYN, DYN}, "attention_mask");
        auto slice = makeOP<v8::Slice>({attention_mask, {0}, {1}, {1}, {1}});
        auto unsqueeze = makeOP<v0::Unsqueeze>({slice, 1});
        auto convert = makeOP<v0::Convert>({unsqueeze}, {{"destination_type", "f32"}});
        auto multiply = makeOP<v1::Multiply>({convert, 1024.0f}, {{"auto_broadcast", "numpy"}});
        auto multiply_gate_param = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, DYN}, "gate_param");
        auto multiply_gate = makeOP<v1::Multiply>({multiply_gate_param, multiply}, {{"auto_broadcast", "numpy"}});

        auto matmul_param = ov::test::utils::make_param(element::f32, PartialShape{48, 16}, "weights");
        auto matmul =
            makeOP<v0::MatMul>({matmul_param, multiply_gate}, {{"transpose_a", false}, {"transpose_b", true}});
        auto res = makeOP<v0::Result>({matmul});

        ParameterVector params{attention_mask, matmul_param, multiply_gate_param};
        model = std::make_shared<ov::Model>(OutputVector{res}, ParameterVector{params});

        ov::pass::Manager pass_manager;
        pass_manager.set_per_pass_validation(false);
        pass_manager.register_pass<ov::pass::EliminateConvPaddingMaskGating>();
        pass_manager.run_passes(model);

        model->remove_parameter(params[0]);
    }
    {
        auto multiply_gate_param = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, DYN}, "gate_param");
        auto matmul_param = ov::test::utils::make_param(element::f32, PartialShape{48, 16}, "weights");
        auto matmul =
            makeOP<v0::MatMul>({matmul_param, multiply_gate_param}, {{"transpose_a", false}, {"transpose_b", true}});
        auto res = makeOP<v0::Result>({matmul});

        ParameterVector params{matmul_param, multiply_gate_param};

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, ParameterVector{params});
    }
}

// granite-4.0-h-micro shape: hidden_states is gated with the Converted mask directly
// (no scale Multiply, no shift Add), so mask_expr ends at Convert.
TEST_F(SDPAToPATest, SDPAToPA_EliminateConvPaddingMaskGating_GraniteMamba) {
    {
        auto attention_mask = ov::test::utils::make_param(element::i32, PartialShape{DYN, DYN}, "attention_mask");
        auto slice = makeOP<v8::Slice>({attention_mask, {0}, {1}, {1}, {1}});
        auto unsqueeze = makeOP<v0::Unsqueeze>({slice, 1});
        auto convert = makeOP<v0::Convert>({unsqueeze}, {{"destination_type", "f32"}});
        auto multiply_gate_param = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, DYN}, "gate_param");
        auto multiply_gate = makeOP<v1::Multiply>({multiply_gate_param, convert}, {{"auto_broadcast", "numpy"}});

        auto matmul_param = ov::test::utils::make_param(element::f32, PartialShape{48, 16}, "weights");
        auto matmul =
            makeOP<v0::MatMul>({matmul_param, multiply_gate}, {{"transpose_a", false}, {"transpose_b", true}});
        auto res = makeOP<v0::Result>({matmul});

        ParameterVector params{attention_mask, matmul_param, multiply_gate_param};
        model = std::make_shared<ov::Model>(OutputVector{res}, ParameterVector{params});

        ov::pass::Manager pass_manager;
        pass_manager.set_per_pass_validation(false);
        pass_manager.register_pass<ov::pass::EliminateConvPaddingMaskGating>();
        pass_manager.run_passes(model);

        model->remove_parameter(params[0]);
    }
    {
        auto multiply_gate_param = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN, DYN}, "gate_param");
        auto matmul_param = ov::test::utils::make_param(element::f32, PartialShape{48, 16}, "weights");
        auto matmul =
            makeOP<v0::MatMul>({matmul_param, multiply_gate_param}, {{"transpose_a", false}, {"transpose_b", true}});
        auto res = makeOP<v0::Result>({matmul});

        ParameterVector params{matmul_param, multiply_gate_param};

        model_ref = std::make_shared<ov::Model>(OutputVector{res}, ParameterVector{params});
    }
}

// Minimal single-layer stateful SDPA model. With fq_on_k / fq_on_v, a 5-input v0::FakeQuantize is
// inserted after the KV-cache Concat (the a8w8 / SmoothQuant location) - feeding SDPA directly
// (non-GQA) or the repeat_kv Unsqueeze-Broadcast-Reshape expansion (gqa == true). With per_channel,
// the FakeQuantize limits are per-channel (not scalar) instead of the a8w8 per-tensor limits.
static std::shared_ptr<ov::Model> make_single_layer_sdpa_model(bool fq_on_k,
                                                               bool fq_on_v,
                                                               bool gqa,
                                                               bool per_channel = false) {
    const int num_q_heads = 4;
    const int num_kv_heads = gqa ? 2 : 4;
    const int head_dim = 128;
    const int hidden_size = num_q_heads * head_dim;  // 512

    auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
    auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    ParameterVector params{input_ids, attention_mask, position_ids, beam_idx};

    // Embedding
    auto embed_weight = makeConst(element::f32, ov::Shape{32000, (size_t)hidden_size}, MOCK_VALUE);
    auto embeddings = makeOP<v8::Gather>({embed_weight, input_ids, 0}, {{"batch_dims", 0}});

    auto shape_pos = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
    auto batch_dim = makeOP<v8::Gather>({shape_pos, {0}, 0}, {{"batch_dims", 0}});

    // Linear projection: MatMul(transpose_b) -> Reshape -> Transpose(0,2,1,3) => [batch, heads, seq, head_dim].
    auto make_projection = [&](const std::shared_ptr<ov::Node>& input, int out_size, int heads) {
        auto weight = makeConst(element::f32, ov::Shape({(size_t)out_size, (size_t)hidden_size}), MOCK_VALUE);
        auto matmul = makeOP<v0::MatMul>({input, weight}, {{"transpose_a", false}, {"transpose_b", true}});
        auto reshape = makeOP<v1::Reshape>({matmul, {0, 0, heads, head_dim}}, {special_zero_true});
        return makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    };

    // KV-cache path: Variable-backed ReadValue -> Gather(beam_idx) -> Concat(past, current) + Assign.
    struct KVCache {
        std::shared_ptr<ov::Node> concat;
        std::shared_ptr<ov::Node> past;
        std::shared_ptr<v6::Assign> assign;
    };
    auto make_kv_cache = [&](const std::shared_ptr<ov::Node>& cur, const std::string& var_id) -> KVCache {
        auto var = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, num_kv_heads, DYN, head_dim}, element::f32, var_id});
        auto init_shape =
            makeOP<v0::Concat>({batch_dim, {(int64_t)num_kv_heads}, {0l}, {(int64_t)head_dim}}, {{"axis", 0}});
        auto init = makeOP<v3::Broadcast>({0.0f, init_shape}, {{"mode", "numpy"}});
        std::shared_ptr<ov::Node> read = std::make_shared<v6::ReadValue>(init, var);
        auto past = makeOP<v8::Gather>({read, beam_idx, 0}, {{"batch_dims", 0}});
        auto concat = makeOP<v0::Concat>({past, cur}, {{"axis", -2}});
        auto assign = std::make_shared<v6::Assign>(concat, var);
        return {concat, past, assign};
    };

    // Minimal mask subgraph consuming attention_mask + position_ids so the pass has something to rewire.
    auto make_attn_mask = [&](const std::shared_ptr<ov::Node>& attn_mask, const std::shared_ptr<ov::Node>& kv_past) {
        auto cur_len = makeOP<v8::Gather>({shape_pos, 1, 0}, {{"batch_dims", 0}});
        auto cur_len_1d = makeOP<v1::Reshape>({cur_len, {1}}, {{"special_zero", false}});
        auto cur_len_scalar = makeOP<v0::Squeeze>({cur_len_1d, 0});
        auto shape_past = makeOP<v3::ShapeOf>({kv_past}, {{"output_type", "i64"}});
        auto past_len = makeOP<v8::Gather>({shape_past, 2, 0}, {{"batch_dims", 0}});
        auto total_len = makeOP<v1::Add>({cur_len_scalar, past_len}, {numpy_broadcast});
        auto total_len_unsq = makeOP<v0::Unsqueeze>({total_len, 0});
        auto bcast_shape = makeOP<v0::Concat>({batch_dim, {1l}, cur_len_1d, total_len_unsq}, {{"axis", 0}});
        // Lift the rank-2 [batch, seq] mask to rank-4 [batch, 1, 1, seq] before broadcasting to
        // [batch, 1, cur_len, total_len], matching the other mask builders in this file.
        auto mask_f32 = makeOP<v0::Convert>({attn_mask}, {dest_type_f32});
        auto mask_unsq = makeOP<v0::Unsqueeze>({mask_f32, 1});
        mask_unsq = makeOP<v0::Unsqueeze>({mask_unsq, 2});
        return makeOP<v3::Broadcast>({mask_unsq, bcast_shape}, {{"mode", "bidirectional"}});
    };

    // GQA "repeat_kv" expansion (Unsqueeze -> Broadcast -> Reshape), matching kv_shaping in the pass.
    auto make_repeat_kv = [&](const std::shared_ptr<ov::Node>& kv) {
        const int repeat = num_q_heads / num_kv_heads;
        auto sh = makeOP<v3::ShapeOf>({kv}, {{"output_type", "i64"}});
        auto b_dim = makeOP<v8::Gather>({sh, {0}, 0}, {{"batch_dims", 0}});
        auto s_dim = makeOP<v8::Gather>({sh, {2}, 0}, {{"batch_dims", 0}});
        auto unsq = makeOP<v0::Unsqueeze>({kv, 2});
        auto bcast_target =
            makeOP<v0::Concat>({b_dim, {(int64_t)num_kv_heads}, {(int64_t)repeat}, s_dim, {(int64_t)head_dim}},
                               {{"axis", 0}});
        auto bcast = makeOP<v3::Broadcast>({unsq, bcast_target}, {{"mode", "bidirectional"}});
        auto reshape_target =
            makeOP<v0::Concat>({b_dim, {(int64_t)num_q_heads}, s_dim, {(int64_t)head_dim}}, {{"axis", 0}});
        return makeOP<v1::Reshape>({bcast, reshape_target}, {{"special_zero", false}});
    };

    // a8w8 activation FakeQuantize: 5 inputs. Per-tensor scalar limits by default; per-channel limits
    // (shape [1, num_kv_heads, 1, 1]) when per_channel is set - such an FQ is not tolerated by the pass.
    auto make_fq = [&](const std::shared_ptr<ov::Node>& data) -> std::shared_ptr<ov::Node> {
        if (per_channel) {
            const ov::Shape limit_shape{1, (size_t)num_kv_heads, 1, 1};
            auto in_low = makeConst(element::f32, limit_shape, std::vector<float>(num_kv_heads, -8.0f));
            auto in_high = makeConst(element::f32, limit_shape, std::vector<float>(num_kv_heads, 8.0f));
            auto out_low = makeConst(element::f32, limit_shape, std::vector<float>(num_kv_heads, -8.0f));
            auto out_high = makeConst(element::f32, limit_shape, std::vector<float>(num_kv_heads, 8.0f));
            return std::make_shared<v0::FakeQuantize>(data, in_low, in_high, out_low, out_high, 256);
        }
        auto in_low = makeConst(element::f32, ov::Shape{}, std::vector<float>{-8.0f});
        auto in_high = makeConst(element::f32, ov::Shape{}, std::vector<float>{8.0f});
        auto out_low = makeConst(element::f32, ov::Shape{}, std::vector<float>{-8.0f});
        auto out_high = makeConst(element::f32, ov::Shape{}, std::vector<float>{8.0f});
        return std::make_shared<v0::FakeQuantize>(data, in_low, in_high, out_low, out_high, 256);
    };

    auto Q_0 = make_projection(embeddings, num_q_heads * head_dim, num_q_heads);
    auto K_0 = make_projection(embeddings, num_kv_heads * head_dim, num_kv_heads);
    auto V_0 = make_projection(embeddings, num_kv_heads * head_dim, num_kv_heads);

    auto kv_0 = make_kv_cache(K_0, "past_key_values.0.key");
    auto vv_0 = make_kv_cache(V_0, "past_key_values.0.value");

    // Optionally insert a FakeQuantize right after the KV-cache Concat (the NNCF a8w8 location).
    std::shared_ptr<ov::Node> k_post = fq_on_k ? make_fq(kv_0.concat) : kv_0.concat;
    std::shared_ptr<ov::Node> v_post = fq_on_v ? make_fq(vv_0.concat) : vv_0.concat;

    // For GQA the FakeQuantize sits before the repeat_kv head expansion; otherwise it feeds SDPA.
    std::shared_ptr<ov::Node> k_to_sdpa = gqa ? make_repeat_kv(k_post) : k_post;
    std::shared_ptr<ov::Node> v_to_sdpa = gqa ? make_repeat_kv(v_post) : v_post;

    auto mask = make_attn_mask(attention_mask, kv_0.past);

    auto sdpa_0 = makeOP<v13::ScaledDotProductAttention>({Q_0, k_to_sdpa, v_to_sdpa, mask, 1.0f}, {{"causal", false}});
    auto res = std::make_shared<v0::Result>(sdpa_0);

    return std::make_shared<ov::Model>(OutputVector{res}, SinkVector{kv_0.assign, vv_0.assign}, params);
}

// a8w8 (SmoothQuant) inserts a FakeQuantize after the KV-cache Concat. Without tolerating it, SDPA is
// not converted and beam_idx / attention_mask survive -> "Model references undeclared parameters".
// The FakeQuantize is preserved: re-applied on the PagedAttention K/V feed (input 1 = K, input 2 = V).
// Params {fq_on_k, fq_on_v, gqa}: {false,false,*} is the negative control; gqa == true is the
// meta-llama / TinyLlama case (FQ before repeat_kv).
class SDPAToPA_ActivationFakeQuantizeOnKV : public TransformationTestsF,
                                            public ::testing::WithParamInterface<std::tuple<bool, bool, bool>> {};

TEST_P(SDPAToPA_ActivationFakeQuantizeOnKV, KVFakeQuantizePreserved) {
    const bool fq_on_k = std::get<0>(GetParam());
    const bool fq_on_v = std::get<1>(GetParam());
    const bool gqa = std::get<2>(GetParam());

    {
        model = make_single_layer_sdpa_model(fq_on_k, fq_on_v, gqa);
        manager.register_pass<ov::pass::SDPAToPagedAttention>();
    }

    {
        // Reference: an independent conversion of the same model (comparator checks it is deterministic).
        auto ref_input = make_single_layer_sdpa_model(fq_on_k, fq_on_v, gqa);
        ov::pass::Manager ref_manager;
        ref_manager.register_pass<ov::pass::SDPAToPagedAttention>();
        ref_manager.run_passes(ref_input);
        model_ref = ref_input;

        // Exactly one PagedAttention, with beam_idx / attention_mask removed.
        EXPECT_EQ(count_ops_of_type<ov::op::PagedAttentionExtension>(model_ref), 1u);
        for (const auto& param : model_ref->get_parameters()) {
            const auto& name = param->get_friendly_name();
            EXPECT_NE(name, "beam_idx") << "beam_idx parameter should have been removed";
            EXPECT_NE(name, "attention_mask") << "attention_mask parameter should have been removed";
        }

        // One surviving FakeQuantize per quantized input, re-applied on the PA K/V feed.
        const size_t expected_fq = (fq_on_k ? 1u : 0u) + (fq_on_v ? 1u : 0u);
        EXPECT_EQ(count_ops_of_type<ov::op::v0::FakeQuantize>(model_ref), expected_fq);

        std::shared_ptr<ov::Node> pa;
        for (const auto& op : model_ref->get_ops()) {
            if (ov::is_type<ov::op::PagedAttentionExtension>(op)) {
                pa = op;
                break;
            }
        }
        ASSERT_NE(pa, nullptr);
        auto producer = [&](size_t input_index) {
            return pa->get_input_node_shared_ptr(input_index);
        };
        if (fq_on_k) {
            EXPECT_TRUE(ov::is_type<ov::op::v0::FakeQuantize>(producer(1)))
                << "K FakeQuantize should be re-applied on PagedAttention input 1";
        }
        if (fq_on_v) {
            EXPECT_TRUE(ov::is_type<ov::op::v0::FakeQuantize>(producer(2)))
                << "V FakeQuantize should be re-applied on PagedAttention input 2";
        }
    }

    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

INSTANTIATE_TEST_SUITE_P(SDPAToPATest_ActivationFakeQuantize,
                         SDPAToPA_ActivationFakeQuantizeOnKV,
                         ::testing::Values(std::make_tuple(false, false, false),  // non-GQA control
                                           std::make_tuple(true, false, false),   // non-GQA, FQ on K
                                           std::make_tuple(false, true, false),   // non-GQA, FQ on V
                                           std::make_tuple(true, true, false),    // non-GQA a8w8
                                           std::make_tuple(false, false, true),   // GQA control
                                           std::make_tuple(true, false, true),    // GQA, FQ on K
                                           std::make_tuple(false, true, true),    // GQA, FQ on V
                                           std::make_tuple(true, true, true)));   // GQA a8w8

// A per-channel FakeQuantize on the KV-cache concat cannot be re-applied equivalently onto the
// flattened PagedAttention feed, so it is deliberately not tolerated: the pattern does not bind, SDPA
// is not converted, and beam_idx / attention_mask survive -> "Model references undeclared parameters"
// (the same behavior as before FakeQuantize support was added). This guards against silently dropping
// a quantization the pass cannot preserve.
TEST(SDPAToPA_ActivationFakeQuantizeOnKV_PerChannel, NotTolerated) {
    auto model = make_single_layer_sdpa_model(/*fq_on_k=*/true,
                                              /*fq_on_v=*/false,
                                              /*gqa=*/false,
                                              /*per_channel=*/true);
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::SDPAToPagedAttention>();
    OV_EXPECT_THROW(manager.run_passes(model), ov::Exception, ::testing::HasSubstr("undeclared parameters"));
}

TEST(SDPAToPA_SelectiveSSM_Unconvertible, DoesNotPreventAttentionConversion) {
    auto model = make_single_layer_sdpa_model(/*fq_on_k=*/false, /*fq_on_v=*/false, /*gqa=*/false);

    // plain_parameter_state=true keeps the fused SelectiveSSM unconvertible by PagedSelectiveSSMFusion.
    auto ssm_model = ov::test::ssm::build_looped_ssm(/*num_heads=*/4,
                                                     /*num_groups=*/2,
                                                     /*head_dim=*/8,
                                                     /*state_size=*/16,
                                                     /*with_post_loop=*/false,
                                                     /*break_body=*/false,
                                                     /*plain_parameter_state=*/true);
    model->add_parameters(ssm_model->get_parameters());
    model->add_results(ssm_model->get_results());

    ov::pass::Manager manager;
    manager.register_pass<ov::pass::SDPAToPagedAttention>();
    OV_ASSERT_NO_THROW(manager.run_passes(model));
    EXPECT_EQ(count_ops_of_type<ov::op::PagedAttentionExtension>(model), 1u);
    EXPECT_EQ(count_ops_of_type<ov::op::internal::SelectiveSSM>(model), 1u);
    EXPECT_EQ(count_ops_of_type<ov::op::internal::PagedSelectiveSSM>(model), 0u);
}

// Frontends such as GGUF emit SelectiveSSM directly.
TEST(SDPAToPA_SelectiveSSM_Existing, ConvertsWithoutFusion) {
    auto model = make_single_layer_sdpa_model(/*fq_on_k=*/false, /*fq_on_v=*/false, /*gqa=*/false);
    auto ssm_model = ov::test::ssm::build_looped_ssm(/*num_heads=*/4,
                                                     /*num_groups=*/2,
                                                     /*head_dim=*/8,
                                                     /*state_size=*/16);
    ov::pass::Manager fusion;
    fusion.register_pass<ov::pass::SelectiveSSMFusion>();
    fusion.run_passes(ssm_model);
    ASSERT_EQ(count_ops_of_type<ov::op::internal::SelectiveSSM>(ssm_model), 1u);
    model->add_parameters(ssm_model->get_parameters());
    model->add_results(ssm_model->get_results());
    model->add_sinks(ssm_model->get_sinks());
    model->add_variables(ssm_model->get_variables());

    ov::pass::Manager manager;
    manager.register_pass<ov::pass::SDPAToPagedAttention>();
    OV_ASSERT_NO_THROW(manager.run_passes(model));
    EXPECT_EQ(count_ops_of_type<ov::op::internal::SelectiveSSM>(model), 0u);
    EXPECT_EQ(count_ops_of_type<ov::op::internal::PagedSelectiveSSM>(model), 1u);
}

// gemma-4-e2b-it-assistant (MTP draft): no K/V projections and no state, K/V arrive as model inputs holding the
// target model's cache. Layers 0-2 are sliding-window and share one repeat_kv chain, layer 3 is full attention.
namespace {
namespace gemma4_mtp {
constexpr int hidden_size = 16;
constexpr int num_heads = 4;
constexpr int num_kv_heads = 1;
constexpr int sliding_head_size = 256;
constexpr int full_head_size = 512;
constexpr int sliding_window = 512;

std::shared_ptr<Node> make_query(const Output<Node>& inputs_embeds, int head_size) {
    auto weights = makeConst(element::f32, ov::Shape{size_t(num_heads * head_size), size_t(hidden_size)}, MOCK_VALUE);
    auto proj = makeOP<v0::MatMul>({inputs_embeds, weights}, {{"transpose_a", false}, {"transpose_b", true}});
    auto heads = makeOP<v1::Reshape>({proj, {0, 0, num_heads, head_size}}, {special_zero_true});
    return makeOP<v1::Transpose>({heads, {0, 2, 1, 3}});
}

std::shared_ptr<ov::Model> make_sdpa_model(int full_v_head_size = full_head_size,
                                           bool include_scale_input = true,
                                           bool is_scale_rank1 = false) {
    using ov::test::utils::make_param;
    auto inputs_embeds = make_param(element::f32, PartialShape{DYN, DYN, hidden_size}, "inputs_embeds");
    auto attention_mask = make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto full_key =
        make_param(element::f32, PartialShape{DYN, num_kv_heads, DYN, full_head_size}, "full_attention_key");
    auto full_value =
        make_param(element::f32, PartialShape{DYN, num_kv_heads, DYN, full_v_head_size}, "full_attention_value");
    auto sliding_key =
        make_param(element::f32, PartialShape{DYN, num_kv_heads, DYN, sliding_head_size}, "sliding_attention_key");
    auto sliding_value =
        make_param(element::f32, PartialShape{DYN, num_kv_heads, DYN, sliding_head_size}, "sliding_attention_value");

    auto input_shape = makeOP<v3::ShapeOf>({inputs_embeds}, {{"output_type", "i64"}});
    auto seq_len = makeOP<v8::Gather>({input_shape, 1, 0}, {{"batch_dims", 0}});
    auto positions = makeOP<v4::Range>({0, seq_len, 1}, {{"output_type", "i64"}});
    auto q_idx = makeOP<v0::Unsqueeze>({positions, {0, 1, 3}});
    auto kv_idx = makeOP<v0::Unsqueeze>({positions, {0, 1, 2}});
    auto causal = makeOP<v1::GreaterEqual>({q_idx, kv_idx}, {numpy_broadcast});
    auto attention_mask_bool = makeOP<v0::Convert>({attention_mask}, {{"destination_type", "boolean"}});
    auto padding = makeOP<v1::Reshape>({attention_mask_bool, {0, 1, 1, -1}}, {special_zero_true});
    auto all_true = makeConst(element::boolean, ov::Shape{}, {1});

    auto distance = makeOP<v0::Abs>({makeOP<v1::Subtract>({q_idx, kv_idx}, {numpy_broadcast})});
    auto window = makeConst(element::i64, ov::Shape{1, 1, 1, 1}, {sliding_window});
    auto in_window = makeOP<v1::LessEqual>({distance, window}, {numpy_broadcast});
    auto and_0 = makeOP<v13::BitwiseAnd>({all_true, in_window}, {numpy_broadcast});
    auto and_1 = makeOP<v13::BitwiseAnd>({and_0, causal}, {numpy_broadcast});
    auto and_2 = makeOP<v13::BitwiseAnd>({all_true, and_1}, {numpy_broadcast});
    auto and_3 = makeOP<v13::BitwiseAnd>({and_2, padding}, {numpy_broadcast});
    auto sliding_broadcast = makeOP<v3::Broadcast>({and_3, {1, 1, 1, 1}}, {{"mode", "bidirectional"}});
    auto sliding_mask = makeOP<v8::Slice>({sliding_broadcast, {0}, {std::numeric_limits<int>::max()}, {1}, {3}});
    auto full_and = makeOP<v13::BitwiseAnd>({causal, padding}, {numpy_broadcast});
    auto full_mask = makeOP<v3::Broadcast>({full_and, {1, 1, 1, 1}}, {{"mode", "bidirectional"}});

    // [B, 1, L, S] -> [B, num_heads, L, S]
    auto repeat_kv = [&](const std::shared_ptr<v0::Parameter>& kv, int head_size) {
        auto unsqueeze = makeOP<v0::Unsqueeze>({kv, 2});
        auto broadcast = makeOP<v3::Broadcast>({unsqueeze, {1, 1, num_heads, 1, 1}}, {{"mode", "bidirectional"}});
        return makeOP<v1::Reshape>({broadcast, {0, num_heads, -1, head_size}}, {special_zero_true});
    };
    auto sliding_k = repeat_kv(sliding_key, sliding_head_size);
    auto sliding_v = repeat_kv(sliding_value, sliding_head_size);
    auto full_k = repeat_kv(full_key, full_head_size);
    auto full_v = repeat_kv(full_value, full_v_head_size);
    auto scale =
        is_scale_rank1 ? makeConst(element::f32, ov::Shape{1}, {1.0f}) : makeConst(element::f32, ov::Shape{}, {1.0f});

    OutputVector outputs;
    for (int layer = 0; layer < 3; ++layer) {
        auto query = make_query(inputs_embeds, sliding_head_size);
        outputs.push_back(
            include_scale_input
                ? makeOP<v13::ScaledDotProductAttention>({query, sliding_k, sliding_v, sliding_mask, scale},
                                                         {{"causal", false}})
                : makeOP<v13::ScaledDotProductAttention>({query, sliding_k, sliding_v, sliding_mask},
                                                         {{"causal", false}}));
    }
    auto full_query = make_query(inputs_embeds, full_head_size);
    outputs.push_back(
        include_scale_input
            ? makeOP<v13::ScaledDotProductAttention>({full_query, full_k, full_v, full_mask, scale},
                                                     {{"causal", false}})
            : makeOP<v13::ScaledDotProductAttention>({full_query, full_k, full_v, full_mask}, {{"causal", false}}));
    return std::make_shared<ov::Model>(
        outputs,
        ParameterVector{inputs_embeds, attention_mask, full_key, full_value, sliding_key, sliding_value});
}

std::shared_ptr<ov::Model> make_pa_model(int full_v_head_size = full_head_size, bool is_scale_rank1 = false) {
    auto inputs_embeds = ov::test::utils::make_param(element::f32, PartialShape{DYN, DYN}, "inputs_embeds");
    auto processed_inputs_embeds = makeOP<v0::Unsqueeze>({inputs_embeds, 1});
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
    auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
    auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
    auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
    auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
    auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
    auto make_cache = [](const std::string& name) {
        auto cache = ov::test::utils::make_param(element::dynamic, PartialShape::dynamic(4), name);
        enable_keep_const_precision(cache);
        return cache;
    };
    auto key_cache_0 = make_cache("key_cache.0");
    auto value_cache_0 = make_cache("value_cache.0");
    auto key_cache_3 = make_cache("key_cache.3");
    auto value_cache_3 = make_cache("value_cache.3");
    auto scale = is_scale_rank1 ? makeOP<v15::Squeeze>({makeConst(element::f32, ov::Shape{1}, {1.0f})},
                                                       {{"allow_axis_skip", false}})
                                : makeConst(element::f32, ov::Shape{}, {1.0f});

    auto alibi_slopes = makeConst(element::f32, ov::Shape({0}), MOCK_VALUE);
    auto score_aggregation_window = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
    auto rotated_block_indices = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
    auto rotation_deltas = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
    auto rotation_trig_lut = makeConst(element::f32, ov::Shape({0}), MOCK_VALUE);
    auto xattention_threshold = makeConst(element::f32, ov::Shape({0}), MOCK_VALUE);
    auto xattention_block_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
    auto xattention_stride = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
    auto sinks = makeConst(element::f32, ov::Shape({0, 0, 0, 0}), MOCK_VALUE);
    auto adaptive_rkv_start_size = makeConst(element::i32, ov::Shape({}), MOCK_VALUE);
    auto adaptive_rkv_evictable_sizes = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
    auto adaptive_rkv_diversity_block_set_indices = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
    auto adaptive_rkv_diversity_block_set_indices_begins = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
    auto token_type_ids = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);
    auto qq_bias = makeConst(element::u8, ov::Shape({0}), MOCK_VALUE);
    auto qq_bias_begins = makeConst(element::i32, ov::Shape({0}), MOCK_VALUE);

    auto make_pa = [&](const Output<Node>& query,
                       const std::shared_ptr<v0::Parameter>& key_cache,
                       const std::shared_ptr<v0::Parameter>& value_cache,
                       int k_head_size,
                       int v_head_size,
                       const Output<Node>& window) {
        auto q_to_pa =
            makeOP<v1::Reshape>({makeOP<v1::Transpose>({query, {0l, 2l, 1l, 3l}}), {0l, -1l}}, {special_zero_true});

        auto past_lens_minus_one = makeOP<v1::Subtract>({past_lens, 1}, {numpy_broadcast});

        auto total_token_count =
            makeOP<v8::Gather>({makeOP<v3::ShapeOf>({q_to_pa}, {{"output_type", "i64"}}), 0, 0}, {{"batch_dims", 0}});
        auto kv_placeholder = [&](int width) {
            auto shape = makeOP<v0::Concat>(
                {makeOP<v0::Unsqueeze>({total_token_count, 0}), makeConst(element::i64, ov::Shape{1}, {width})},
                {{"axis", 0}});
            return makeOP<v3::Broadcast>({0.0f, shape}, {{"mode", "numpy"}});
        };
        // The pass reuses the K placeholder for V when their widths match.
        auto k_placeholder = kv_placeholder(k_head_size);
        auto v_placeholder = v_head_size == k_head_size ? k_placeholder : kv_placeholder(v_head_size);

        OutputVector args{q_to_pa,
                          k_placeholder,
                          v_placeholder,
                          key_cache,
                          value_cache,
                          past_lens_minus_one,
                          subsequence_begins,
                          block_indices,
                          block_indices_begins,
                          scale,
                          window,
                          alibi_slopes,
                          max_context_len,
                          score_aggregation_window,
                          rotated_block_indices,
                          rotation_deltas,
                          rotation_trig_lut,
                          xattention_threshold,
                          xattention_block_size,
                          xattention_stride,
                          sinks,
                          adaptive_rkv_start_size,
                          adaptive_rkv_evictable_sizes,
                          adaptive_rkv_diversity_block_set_indices,
                          adaptive_rkv_diversity_block_set_indices_begins,
                          token_type_ids,
                          qq_bias,
                          qq_bias_begins,
                          v0::Constant::create(element::f32, Shape{0}, {})};
        auto pa = std::make_shared<ov::op::PagedAttentionExtension>(args, /*write_kv_cache=*/false);
        pa->get_rt_info()["num_k_heads"] = int64_t{num_kv_heads};
        pa->get_rt_info()["k_head_size"] = int64_t{k_head_size};
        pa->get_rt_info()["num_v_heads"] = int64_t{num_kv_heads};
        pa->get_rt_info()["v_head_size"] = int64_t{v_head_size};

        auto pa_reshape =
            makeOP<v1::Reshape>({pa->output(0), makeConst(element::i64, ov::Shape{4}, {0, 1, -1, v_head_size})},
                                {special_zero_true});
        return makeOP<v1::Transpose>({pa_reshape, {0l, 2l, 1l, 3l}});
    };
    auto sliding_window_i32 = [&]() {
        auto window = makeConst(element::i64, ov::Shape{1, 1, 1, 1}, {sliding_window});
        auto squeeze = makeOP<v15::Squeeze>({window}, {{"allow_axis_skip", false}});
        auto converted = makeOP<v0::Convert>({squeeze}, {{"destination_type", "i32"}});
        return makeOP<v1::Add>({converted, 1}, {numpy_broadcast});
    };

    OutputVector outputs;
    for (int layer = 0; layer < 3; ++layer) {
        outputs.push_back(make_pa(make_query(processed_inputs_embeds, sliding_head_size),
                                  key_cache_0,
                                  value_cache_0,
                                  sliding_head_size,
                                  sliding_head_size,
                                  sliding_window_i32()));
    }
    outputs.push_back(make_pa(make_query(processed_inputs_embeds, full_head_size),
                              key_cache_3,
                              value_cache_3,
                              full_head_size,
                              full_v_head_size,
                              makeConst(element::i32, ov::Shape({}), MOCK_VALUE)));
    return std::make_shared<ov::Model>(outputs,
                                       ParameterVector{inputs_embeds,
                                                       position_ids,
                                                       max_context_len,
                                                       past_lens,
                                                       subsequence_begins,
                                                       block_indices_begins,
                                                       block_indices,
                                                       key_cache_0,
                                                       value_cache_0,
                                                       key_cache_3,
                                                       value_cache_3});
}
}  // namespace gemma4_mtp
}  // namespace

TEST_F(SDPAToPATest, SDPAToPA_Gemma4MTP_Gemma4MTPStateManagementPattern) {
    model = gemma4_mtp::make_sdpa_model();
    ov::pass::SDPAToPagedAttention(/*use_per_layer_block_indices_inputs*/ false,
                                   /*use_score_outputs*/ false,
                                   /*allow_score_aggregation*/ false,
                                   /*allow_cache_rotation*/ false,
                                   /*allow_xattention*/ false,
                                   /*allow_adaptive_rkv*/ false,
                                   /*allow_qq_bias*/ false,
                                   /*is_draft_model*/ true)
        .run_on_model(model);

    model_ref = gemma4_mtp::make_pa_model();

    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

TEST_F(SDPAToPATest, SDPAToPA_Gemma4MTP_Gemma4MTPStateManagementPattern_DifferentKVHeadSizes) {
    constexpr int full_v_head_size = 256;
    model = gemma4_mtp::make_sdpa_model(full_v_head_size);
    ov::pass::SDPAToPagedAttention(/*use_per_layer_block_indices_inputs*/ false,
                                   /*use_score_outputs*/ false,
                                   /*allow_score_aggregation*/ false,
                                   /*allow_cache_rotation*/ false,
                                   /*allow_xattention*/ false,
                                   /*allow_adaptive_rkv*/ false,
                                   /*allow_qq_bias*/ false,
                                   /*is_draft_model=*/true)
        .run_on_model(model);
    model_ref = gemma4_mtp::make_pa_model(full_v_head_size);

    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

TEST_F(SDPAToPATest, SDPAToPA_Gemma4MTP_Gemma4MTPStateManagementPattern_DefaultScale) {
    model = gemma4_mtp::make_sdpa_model(gemma4_mtp::full_head_size, /*include_scale_input=*/false);
    ov::pass::SDPAToPagedAttention(/*use_per_layer_block_indices_inputs*/ false,
                                   /*use_score_outputs*/ false,
                                   /*allow_score_aggregation*/ false,
                                   /*allow_cache_rotation*/ false,
                                   /*allow_xattention*/ false,
                                   /*allow_adaptive_rkv*/ false,
                                   /*allow_qq_bias*/ false,
                                   /*is_draft_model=*/true)
        .run_on_model(model);
    model_ref = gemma4_mtp::make_pa_model();

    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

TEST_F(SDPAToPATest, SDPAToPA_Gemma4MTP_Gemma4MTPStateManagementPattern_Rank1Scale) {
    model = gemma4_mtp::make_sdpa_model(gemma4_mtp::full_head_size,
                                        /*include_scale_input=*/true,
                                        /*is_scale_rank1=*/true);
    ov::pass::SDPAToPagedAttention(/*use_per_layer_block_indices_inputs*/ false,
                                   /*use_score_outputs*/ false,
                                   /*allow_score_aggregation*/ false,
                                   /*allow_cache_rotation*/ false,
                                   /*allow_xattention*/ false,
                                   /*allow_adaptive_rkv*/ false,
                                   /*allow_qq_bias*/ false,
                                   /*is_draft_model=*/true)
        .run_on_model(model);
    model_ref = gemma4_mtp::make_pa_model(gemma4_mtp::full_head_size, /*is_scale_rank1=*/true);

    comparator.disable(FunctionsComparator::PRECISIONS);
    disable_rt_info_check();
}

// The subgraph matched by PagedSparseAttentionFusion, with the shapes of tiny-random-qwen38-flash-next layer 3.
// Q/K/V are projected from inputs_embeds, so SDPAToPagedAttention packs the tokens as in the exported model:
//   inputs_embeds -> MatMul -> Reshape -> Transpose -> Q, current K/V
//   ReadValue -> Gather(beam_idx) -> Concat(current K/V, axis 2) -> SparseAttention <- Q, selection, key_length
// The optional scale and sinks inputs and the selection element type vary between the test cases.
namespace paged_sparse_attention_pattern {
constexpr int64_t hidden_size = 16;
constexpr int64_t num_heads = 4;
constexpr int64_t num_kv_heads = 2;
constexpr int64_t head_size = 64;
constexpr float explicit_scale = 0.1f;

enum class Scale { Absent, Scalar, Vector1 };

struct Case {
    std::string name;
    element::Type data_type = element::f32;  // Q/K/V, the K/V states and the scale
    element::Type selection_type = element::i32;
    Scale scale = Scale::Absent;
    element::Type sinks_type = element::dynamic;  // dynamic: no sinks input
};

void PrintTo(const Case& test_case, std::ostream* os) {
    *os << test_case.name;
}

// [B, L, hidden] -> [B, L, heads * S] -> [B, L, heads, S] -> [B, heads, L, S]
Output<Node> project_heads(const Output<Node>& inputs_embeds, int64_t heads, const element::Type& data_type) {
    auto weights = v0::Constant::create(data_type,
                                        Shape{static_cast<size_t>(hidden_size), static_cast<size_t>(heads * head_size)},
                                        {0.1f});
    auto projection = std::make_shared<v0::MatMul>(inputs_embeds, weights);
    auto reshape = std::make_shared<v1::Reshape>(
        projection,
        v0::Constant::create(element::i64, Shape{4}, {int64_t{0}, int64_t{0}, heads, head_size}),
        true);
    return std::make_shared<v1::Transpose>(reshape, v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3}));
}

// The explicit SparseAttention scale: a scalar or a single-element vector of the Q/K/V type.
std::shared_ptr<Node> make_scale(const Case& test_case) {
    const auto shape = test_case.scale == Scale::Vector1 ? Shape{1} : Shape{};
    return v0::Constant::create(test_case.data_type, shape, {explicit_scale});
}

// One sink logit per query head, possibly of a higher precision than Q/K/V.
std::shared_ptr<Node> make_sinks(const Case& test_case) {
    return v0::Constant::create(test_case.sinks_type, Shape{num_heads}, {0.5f, 1.0f, 1.5f, 2.0f});
}

std::shared_ptr<ov::op::util::Variable> make_kv_variable(const std::string& name, const element::Type& data_type) {
    return std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{PartialShape{DYN, num_kv_heads, DYN, head_size}, data_type, name});
}

std::shared_ptr<ov::Model> make_model(const Case& test_case,
                                      const PartialShape& inputs_embeds_shape = PartialShape{DYN, DYN, hidden_size}) {
    OPENVINO_ASSERT(test_case.sinks_type.is_dynamic() || test_case.scale != Scale::Absent,
                    "SparseAttention inputs are positional: sinks require an explicit scale.");
    const auto& data_type = test_case.data_type;
    auto inputs_embeds = ov::test::utils::make_param(data_type, inputs_embeds_shape, "inputs_embeds");
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    auto block_indices =
        ov::test::utils::make_param(test_case.selection_type, PartialShape{DYN, 1, DYN, 2}, "selected_block_indices");
    auto block_count =
        ov::test::utils::make_param(test_case.selection_type, PartialShape{DYN, 1, DYN}, "selected_block_count");
    auto key_length = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "key_length");

    auto make_cache = [&](const std::string& name, const Output<Node>& current) {
        auto variable = make_kv_variable(name, data_type);
        auto read_value = std::make_shared<v6::ReadValue>(variable);
        auto past =
            std::make_shared<v8::Gather>(read_value, beam_idx, v0::Constant::create(element::i64, Shape{}, {0}));
        auto concat = std::make_shared<v0::Concat>(OutputVector{past, current}, 2);
        return std::make_pair(concat, std::make_shared<v6::Assign>(concat, variable));
    };

    auto query = project_heads(inputs_embeds, num_heads, data_type);
    const auto [key_concat, key_assign] = make_cache("key.0", project_heads(inputs_embeds, num_kv_heads, data_type));
    const auto [value_concat, value_assign] =
        make_cache("value.0", project_heads(inputs_embeds, num_kv_heads, data_type));

    OutputVector inputs{query, key_concat, value_concat, block_indices, block_count, key_length};
    if (test_case.scale != Scale::Absent) {
        inputs.push_back(make_scale(test_case));
    }
    if (!test_case.sinks_type.is_dynamic()) {
        inputs.push_back(make_sinks(test_case));
    }
    auto sparse_attention = std::make_shared<ov::op::v17::SparseAttention>(inputs, /*key_block_size=*/4);
    return std::make_shared<ov::Model>(
        OutputVector{sparse_attention},
        SinkVector{key_assign, value_assign},
        ParameterVector{inputs_embeds, beam_idx, block_indices, block_count, key_length});
}

// Q/K/V: [B_token, H, 1, S] -> [B_token, 1, H, S] -> [B_token, H * S]
Output<Node> pack_heads(const Output<Node>& input) {
    auto transpose = std::make_shared<v1::Transpose>(input, v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3}));
    return std::make_shared<v1::Reshape>(transpose, v0::Constant::create(element::i64, Shape{2}, {0, -1}), true);
}

// Selection: [B_token, Hs, 1, KB] -> [B_token, Hs, KB] and [B_token, Hs, 1] -> [B_token, Hs], converted to the i32
// required by PagedSparseAttention when SparseAttention gets i64 selections.
Output<Node> squeeze_query_axis(const Output<Node>& input) {
    Output<Node> squeezed = std::make_shared<v15::Squeeze>(input, v0::Constant::create(element::i64, Shape{1}, {2}));
    if (input.get_element_type() != element::i32) {
        squeezed = std::make_shared<v0::Convert>(squeezed, element::i32);
    }
    return squeezed;
}

// PagedSparseAttention as created by the fusion, with its output restored to the [B_token, H, 1, Sv] layout.
// paging holds key_cache, value_cache, past_lens, subsequence_begins, block_indices and block_indices_begins.
Output<Node> make_paged_sparse_attention(const Case& test_case,
                                         const Output<Node>& query,
                                         const Output<Node>& key,
                                         const Output<Node>& value,
                                         const OutputVector& paging,
                                         const Output<Node>& selected_block_indices,
                                         const Output<Node>& selected_block_count) {
    // The scale is kept, a single-element constant one is folded to a scalar, and an absent one defaults to
    // 1 / sqrt(S).
    Output<Node> scale;
    switch (test_case.scale) {
    case Scale::Absent:
        scale = v0::Constant::create(test_case.data_type, Shape{}, {1.0f / std::sqrt(static_cast<float>(head_size))});
        break;
    case Scale::Scalar:
    case Scale::Vector1:
        scale = v0::Constant::create(test_case.data_type, Shape{}, {explicit_scale});
        break;
    }
    // The sinks are kept with their own precision; absent sinks become an empty tensor of the Q/K/V type.
    Output<Node> sinks = test_case.sinks_type.is_dynamic()
                             ? v0::Constant::create(test_case.data_type, Shape{0}, std::vector<float>{})
                             : make_sinks(test_case);

    OutputVector inputs{pack_heads(query), pack_heads(key), pack_heads(value)};
    inputs.insert(inputs.end(), paging.begin(), paging.end());
    inputs.insert(inputs.end(),
                  {squeeze_query_axis(selected_block_indices), squeeze_query_axis(selected_block_count), scale, sinks});
    auto paged_sparse_attention =
        std::make_shared<ov::op::internal::PagedSparseAttention>(inputs, /*key_block_size=*/4);
    auto& rt_info = paged_sparse_attention->get_rt_info();
    rt_info["num_k_heads"] = num_kv_heads;
    rt_info["k_head_size"] = head_size;
    rt_info["num_v_heads"] = num_kv_heads;
    rt_info["v_head_size"] = head_size;

    // [B_token, H * Sv] -> [B_token, 1, H, Sv] -> [B_token, H, 1, Sv]
    auto reshape = std::make_shared<v1::Reshape>(
        paged_sparse_attention,
        v0::Constant::create(element::i64, Shape{4}, {int64_t{0}, int64_t{1}, int64_t{-1}, head_size}),
        true);
    return std::make_shared<v1::Transpose>(reshape, v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3}));
}

// The model after the whole SDPAToPagedAttention: inputs_embeds is packed to [B_token, hidden], the K/V states and
// beam_idx are gone, and the inputs created by the pass are added in its order.
std::shared_ptr<ov::Model> make_model_ref(const Case& test_case) {
    const auto& data_type = test_case.data_type;
    auto inputs_embeds = ov::test::utils::make_param(data_type, PartialShape{DYN, DYN}, "inputs_embeds");
    auto selected_block_indices =
        ov::test::utils::make_param(test_case.selection_type, PartialShape{DYN, 1, DYN, 2}, "selected_block_indices");
    auto selected_block_count =
        ov::test::utils::make_param(test_case.selection_type, PartialShape{DYN, 1, DYN}, "selected_block_count");
    auto key_length = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "key_length");

    auto max_context_len = ov::test::utils::make_param(element::i32, PartialShape{}, "max_context_len");
    auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
    auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
    auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");
    auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "position_ids");
    auto key_cache = ov::test::utils::make_param(element::dynamic, PartialShape::dynamic(4), "key_cache.0");
    auto value_cache = ov::test::utils::make_param(element::dynamic, PartialShape::dynamic(4), "value_cache.0");
    ov::enable_keep_const_precision(key_cache);
    ov::enable_keep_const_precision(value_cache);

    // [B_token, hidden] -> [B_token, 1, hidden]
    auto tokens = std::make_shared<v0::Unsqueeze>(inputs_embeds, v0::Constant::create(element::i32, Shape{}, {1}));

    auto output = make_paged_sparse_attention(
        test_case,
        project_heads(tokens, num_heads, data_type),
        project_heads(tokens, num_kv_heads, data_type),
        project_heads(tokens, num_kv_heads, data_type),
        {key_cache, value_cache, past_lens, subsequence_begins, block_indices, block_indices_begins},
        selected_block_indices,
        selected_block_count);

    return std::make_shared<ov::Model>(OutputVector{output},
                                       ParameterVector{inputs_embeds,
                                                       selected_block_indices,
                                                       selected_block_count,
                                                       key_length,
                                                       max_context_len,
                                                       past_lens,
                                                       subsequence_begins,
                                                       block_indices_begins,
                                                       block_indices,
                                                       position_ids,
                                                       key_cache,
                                                       value_cache});
}

// The model right after PagedSparseAttentionFusion alone, for the packed make_model([B_token, 1, hidden]):
// SparseAttention is replaced by PagedSparseAttention, while the K/V states stay in the graph, because removing
// their Assigns and registering the new inputs are done by SDPAToPagedAttention after its matcher passes.
std::shared_ptr<ov::Model> make_fusion_model_ref(const Case& test_case) {
    const auto& data_type = test_case.data_type;
    auto inputs_embeds = ov::test::utils::make_param(data_type, PartialShape{DYN, 1, hidden_size}, "inputs_embeds");
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    auto selected_block_indices =
        ov::test::utils::make_param(test_case.selection_type, PartialShape{DYN, 1, DYN, 2}, "selected_block_indices");
    auto selected_block_count =
        ov::test::utils::make_param(test_case.selection_type, PartialShape{DYN, 1, DYN}, "selected_block_count");
    auto key_length = ov::test::utils::make_param(element::i64, PartialShape{DYN}, "key_length");

    // Inputs created by the fusion, in the order it adds them to PaParams.
    auto key_cache = ov::test::utils::make_param(element::dynamic, PartialShape::dynamic(4), "key_cache.0");
    auto value_cache = ov::test::utils::make_param(element::dynamic, PartialShape::dynamic(4), "value_cache.0");
    ov::enable_keep_const_precision(key_cache);
    ov::enable_keep_const_precision(value_cache);
    auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "past_lens");
    auto subsequence_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "subsequence_begins");
    auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices");
    auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "block_indices_begins");

    // The current K/V feed both the remaining state chain and PagedSparseAttention.
    auto query = project_heads(inputs_embeds, num_heads, data_type);
    auto key = project_heads(inputs_embeds, num_kv_heads, data_type);
    auto value = project_heads(inputs_embeds, num_kv_heads, data_type);
    auto make_cache = [&](const std::string& name, const Output<Node>& current) {
        auto variable = make_kv_variable(name, data_type);
        auto read_value = std::make_shared<v6::ReadValue>(variable);
        auto past =
            std::make_shared<v8::Gather>(read_value, beam_idx, v0::Constant::create(element::i64, Shape{}, {0}));
        auto concat = std::make_shared<v0::Concat>(OutputVector{past, current}, 2);
        return std::make_shared<v6::Assign>(concat, variable);
    };
    auto key_assign = make_cache("key.0", key);
    auto value_assign = make_cache("value.0", value);

    auto output = make_paged_sparse_attention(
        test_case,
        query,
        key,
        value,
        {key_cache, value_cache, past_lens, subsequence_begins, block_indices, block_indices_begins},
        selected_block_indices,
        selected_block_count);

    return std::make_shared<ov::Model>(OutputVector{output},
                                       SinkVector{key_assign, value_assign},
                                       ParameterVector{inputs_embeds,
                                                       beam_idx,
                                                       selected_block_indices,
                                                       selected_block_count,
                                                       key_length,
                                                       key_cache,
                                                       value_cache,
                                                       past_lens,
                                                       subsequence_begins,
                                                       block_indices,
                                                       block_indices_begins});
}

const std::vector<Case> cases = {
    {"default_scale"},
    {"i64_selection", element::f32, element::i64},
    {"scalar_scale", element::f32, element::i32, Scale::Scalar},
    {"vector_scale", element::f32, element::i32, Scale::Vector1},
    {"sinks", element::f32, element::i32, Scale::Scalar, element::f32},
    {"f16_with_f32_sinks", element::f16, element::i32, Scale::Scalar, element::f32},
};
}  // namespace paged_sparse_attention_pattern

class PagedSparseAttentionFusionTest : public TransformationTestsF,
                                       public WithParamInterface<paged_sparse_attention_pattern::Case> {
public:
    static std::string getTestCaseName(const TestParamInfo<paged_sparse_attention_pattern::Case>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::PagedSparseAttentionFusion>(pa_params, options, var_ids_to_remove);
    }

    // The fusion keeps references to these until the passes run in TearDown.
    ov::pass::paged_attention::PaParams pa_params;
    ov::pass::paged_attention::Options options{};
    std::unordered_set<std::string> var_ids_to_remove;
};

TEST_P(PagedSparseAttentionFusionTest, SDPAToPA_Qwen38FlashNext_PagedSparseAttentionFusion) {
    // Packed shapes, as the fusion sees them inside SDPAToPagedAttention.
    model =
        paged_sparse_attention_pattern::make_model(GetParam(),
                                                   PartialShape{DYN, 1, paged_sparse_attention_pattern::hidden_size});
    model_ref = paged_sparse_attention_pattern::make_fusion_model_ref(GetParam());

    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    disable_rt_info_check();
}

class SDPAToPAPagedSparseAttentionTest : public TransformationTestsF,
                                         public WithParamInterface<paged_sparse_attention_pattern::Case> {};

TEST_P(SDPAToPAPagedSparseAttentionTest, SDPAToPA_Qwen38FlashNext_PagedSparseAttentionFusionPattern) {
    model = paged_sparse_attention_pattern::make_model(GetParam());
    model_ref = paged_sparse_attention_pattern::make_model_ref(GetParam());
    manager.register_pass<ov::pass::SDPAToPagedAttention>();

    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    disable_rt_info_check();
}

INSTANTIATE_TEST_SUITE_P(SDPAToPA,
                         PagedSparseAttentionFusionTest,
                         ValuesIn(paged_sparse_attention_pattern::cases),
                         PagedSparseAttentionFusionTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(SDPAToPA,
                         SDPAToPAPagedSparseAttentionTest,
                         ValuesIn(paged_sparse_attention_pattern::cases),
                         PagedSparseAttentionFusionTest::getTestCaseName);

/*
As there's often a need to cover specific model's architecutres in these
tests, please, make sure you name the tests in the following manner:
SDPAToPA_MODELNAME_PATTERNYOUCOVER:
i.e. SDPAToPA_Qwen7bChat_TotalSequenceLengthPattern or
SDPAToPA_Baichuan2_13b_General if this is a test for the
entire SDPAToPA transformation
*/

const std::vector<element::Type> element_types = {element::f16, element::f32};

INSTANTIATE_TEST_SUITE_P(SDPAToPATest_Conversion, SDPAToPATest, testing::ValuesIn(element_types));

namespace {

enum class RelativeBiasVariant { Full, Sliding, WrongFallback, WrongLowerBound, UnrelatedIndex };

std::shared_ptr<ov::Model> make_relative_bias_model(RelativeBiasVariant variant, int64_t window_offset = -512) {
    const int heads = 2, head_dim = 8, hidden = heads * head_dim, rel = 4, span = 6;
    auto input_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "input_ids");
    auto attention_mask = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "attention_mask");
    auto position_ids = ov::test::utils::make_param(element::i64, PartialShape{DYN, DYN}, "position_ids");
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{DYN}, "beam_idx");
    ParameterVector params{input_ids, attention_mask, position_ids, beam_idx};

    auto embed = makeOP<v8::Gather>({makeConst(element::f32, ov::Shape{32, (size_t)hidden}, MOCK_VALUE), input_ids, 0},
                                    {{"batch_dims", 0}});
    auto shape_pos = makeOP<v3::ShapeOf>({position_ids}, {{"output_type", "i64"}});
    auto batch_dim = makeOP<v8::Gather>({shape_pos, {0}, 0}, {{"batch_dims", 0}});
    auto projection = [&](int out, int h, int d) {
        auto w = makeConst(element::f32, ov::Shape{(size_t)out, (size_t)hidden}, MOCK_VALUE);
        auto mm = makeOP<v0::MatMul>({embed, w}, {{"transpose_a", false}, {"transpose_b", true}});
        auto reshape = makeOP<v1::Reshape>({mm, {0, 0, h, d}}, {{"special_zero", true}});
        return makeOP<v1::Transpose>({reshape, {0, 2, 1, 3}});
    };
    SinkVector sinks;
    auto kv_cache = [&](std::shared_ptr<ov::Node> cur, const std::string& id) {
        auto var = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{DYN, heads, DYN, head_dim}, element::f32, id});
        auto init = makeOP<v3::Broadcast>(
            {0.0f, makeOP<v0::Concat>({batch_dim, {(int64_t)heads}, {0l}, {(int64_t)head_dim}}, {{"axis", 0}})},
            {{"mode", "numpy"}});
        std::shared_ptr<ov::Node> read = std::make_shared<v6::ReadValue>(init, var);
        auto past = makeOP<v8::Gather>({read, beam_idx, 0}, {{"batch_dims", 0}});
        auto concat = makeOP<v0::Concat>({past, cur}, {{"axis", -2}});
        sinks.push_back(std::make_shared<v6::Assign>(concat, var));
        return concat;
    };
    auto q = projection(hidden, heads, head_dim);
    auto k = kv_cache(projection(hidden, heads, head_dim), "past_key_values.0.key");
    auto v = kv_cache(projection(hidden, heads, head_dim), "past_key_values.0.value");

    // Cached key positions: i32 state reordered by beam_idx and appended with the current positions.
    auto pos_var = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape{DYN, DYN, 1, 1}, element::i32, "cache_positions"});
    auto pos_init = makeOP<v3::Broadcast>({0, makeOP<v0::Concat>({batch_dim, {0l}, {1l}, {1l}}, {{"axis", 0}})},
                                          {{"mode", "numpy"}});
    std::shared_ptr<ov::Node> pos_read = std::make_shared<v6::ReadValue>(pos_init, pos_var);
    auto pos_past = makeOP<v8::Gather>({pos_read, beam_idx, 0}, {{"batch_dims", 0}});
    auto pos_i32 = makeOP<v0::Convert>({position_ids}, {{"destination_type", "i32"}});
    auto pos_cur = makeOP<v1::Reshape>({pos_i32, {1, -1, 1, 1}}, {{"special_zero", false}});
    auto cached = makeOP<v0::Concat>({pos_past, pos_cur}, {{"axis", 1}});
    sinks.push_back(std::make_shared<v6::Assign>(cached, pos_var));
    auto key_pos = makeOP<v1::Reshape>({makeOP<v0::Convert>({cached}, {{"destination_type", "i64"}}), {0, 1, 1, -1}},
                                       {{"special_zero", true}});
    auto query_src = makeOP<v1::Reshape>({position_ids, {0, 1, 1, -1}}, {{"special_zero", true}});
    auto query_pos = makeOP<v1::Reshape>({query_src, {0, 1, -1, 1}}, {{"special_zero", true}});
    auto distance = makeOP<v1::Subtract>({query_pos, key_pos}, {numpy_broadcast});
    const int64_t fallback = variant == RelativeBiasVariant::WrongFallback ? span - 1 : span;
    const int64_t lower_bound = variant == RelativeBiasVariant::WrongLowerBound ? 1 : 0;
    auto valid = makeOP<v1::LogicalAnd>({makeOP<v1::GreaterEqual>({distance, {lower_bound}}, {numpy_broadcast}),
                                         makeOP<v1::Less>({distance, {(int64_t)span}}, {numpy_broadcast})},
                                        {numpy_broadcast});
    std::shared_ptr<ov::Node> index = makeOP<v1::Select>({valid, distance, {fallback}}, {numpy_broadcast});
    if (variant == RelativeBiasVariant::UnrelatedIndex) {
        auto index_param = ov::test::utils::make_param(element::i64, PartialShape{DYN, 1, DYN, DYN}, "bias_index");
        params.push_back(index_param);
        index = index_param;
    }
    auto distance_shape = makeOP<v3::ShapeOf>({distance}, {{"output_type", "i64"}});
    auto index_shape = makeOP<v0::Concat>({makeOP<v8::Gather>({distance_shape, {0}, 0}, {{"batch_dims", 0}}),
                                           {(int64_t)heads},
                                           makeOP<v8::Gather>({distance_shape, {2, 3}, 0}, {{"batch_dims", 0}})},
                                          {{"axis", 0}});
    auto broadcast = makeOP<v3::Broadcast>({index, index_shape}, {{"mode", "numpy"}});
    auto rel_states = projection(heads * rel, heads, rel);
    auto table =
        makeOP<v0::MatMul>({rel_states, makeConst(element::f32, ov::Shape{(size_t)span + 1, (size_t)rel}, MOCK_VALUE)},
                           {{"transpose_a", false}, {"transpose_b", true}});
    auto gathered = makeOP<v6::GatherElements>({table, broadcast}, {{"axis", 3}});
    auto sink = projection(heads, heads, 1);
    auto shifted = makeOP<v1::Subtract>({gathered, sink}, {numpy_broadcast});

    std::shared_ptr<ov::Node> mask;
    if (variant == RelativeBiasVariant::Sliding) {
        auto len = makeOP<v8::Gather>({shape_pos, 1, 0}, {{"batch_dims", 0}});
        auto kv_idx = makeOP<v0::Unsqueeze>(
            {makeOP<v0::Unsqueeze>({makeOP<v4::Range>({0, len, 1}, {{"output_type", "i64"}}), 0}), 0});
        auto q_idx = makeOP<v0::Unsqueeze>(
            {makeOP<v0::Unsqueeze>(
                 {makeOP<v0::Unsqueeze>({makeOP<v4::Range>({0, len, 1}, {{"output_type", "i64"}}), 0}), 0}),
             3});
        auto causal = makeOP<v1::LessEqual>({kv_idx, q_idx}, {numpy_broadcast});
        auto offset = makeConst(element::i64, ov::Shape({1, 1, 1, 1}), {(int)window_offset});
        auto greater =
            makeOP<v1::Greater>({kv_idx, makeOP<v1::Add>({q_idx, offset}, {numpy_broadcast})}, {numpy_broadcast});
        auto true_c = makeConst(element::boolean, ov::Shape({}), {1});
        auto and0 = makeOP<v13::BitwiseAnd>({true_c, greater}, {{"auto_broadcast", "numpy"}});
        auto and1 = makeOP<v13::BitwiseAnd>({and0, causal}, {{"auto_broadcast", "numpy"}});
        auto and2 = makeOP<v13::BitwiseAnd>({true_c, and1}, {{"auto_broadcast", "numpy"}});
        auto attn = makeOP<v1::Reshape>(
            {makeOP<v0::Convert>({attention_mask}, {{"destination_type", "boolean"}}), {0, 1, 1, -1}},
            {{"special_zero", true}});
        auto and3 = makeOP<v13::BitwiseAnd>({and2, attn}, {{"auto_broadcast", "numpy"}});
        auto len_unsq = makeOP<v0::Unsqueeze>({len, 0});
        auto shape = makeOP<v0::Concat>({batch_dim, {1l}, len_unsq, len_unsq}, {{"axis", 0}});
        auto select =
            makeOP<v1::Select>({makeOP<v3::Broadcast>({and3, shape}, {{"mode", "bidirectional"}}), 0.0f, -65504.0f},
                               {numpy_broadcast});
        auto squeezed = makeOP<v0::Squeeze>({select, {1l}});
        mask = makeOP<v0::Unsqueeze>({makeOP<v1::Multiply>({squeezed, 0.5f}, {numpy_broadcast}), {1l}});
    } else {
        mask = ov::test::utils::make_param(element::f32, PartialShape{DYN, 1, DYN, DYN}, "causal_mask");
        params.push_back(ov::as_type_ptr<v0::Parameter>(mask));
    }
    auto bias = makeOP<v1::Add>({shifted, mask}, {numpy_broadcast});
    auto sdpa = makeOP<v13::ScaledDotProductAttention>({q, k, v, bias, 0.5f}, {{"causal", false}});
    return std::make_shared<ov::Model>(OutputVector{std::make_shared<v0::Result>(sdpa)}, sinks, params);
}

std::shared_ptr<ov::op::PagedAttentionExtension> single_pa(const std::shared_ptr<ov::Model>& model) {
    std::shared_ptr<ov::op::PagedAttentionExtension> pa;
    for (const auto& op : model->get_ordered_ops())
        if (auto node = ov::as_type_ptr<ov::op::PagedAttentionExtension>(op))
            pa = node;
    return pa;
}

}  // namespace

TEST(SDPAToPA, RelativeBias_FullAttention) {
    auto model = make_relative_bias_model(RelativeBiasVariant::Full);
    ov::pass::SDPAToPagedAttention().run_on_model(model);
    const auto pa = single_pa(model);
    ASSERT_NE(pa, nullptr);
    ASSERT_EQ(pa->get_input_size(), 29);
    EXPECT_EQ(pa->get_input_partial_shape(28), (PartialShape{DYN, 2, 7}));
    const auto window = ov::as_type_ptr<v0::Constant>(pa->get_input_node_shared_ptr(10));
    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->cast_vector<int32_t>()[0], 0);
    for (const auto& op : model->get_ops())
        EXPECT_FALSE(ov::is_type<ov::op::util::ReadValueBase>(op)) << op->get_friendly_name();
}

TEST(SDPAToPA, RelativeBias_SlidingWindow) {
    auto model = make_relative_bias_model(RelativeBiasVariant::Sliding, -512);
    ov::pass::SDPAToPagedAttention().run_on_model(model);
    const auto pa = single_pa(model);
    ASSERT_NE(pa, nullptr);
    const auto window = ov::as_type_ptr<v0::Constant>(pa->get_input_node_shared_ptr(10));
    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->cast_vector<int32_t>()[0], 512);
}

TEST(SDPAToPA, RelativeBias_WrongFallbackThrows) {
    auto model = make_relative_bias_model(RelativeBiasVariant::WrongFallback);
    OV_EXPECT_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model),
                    ov::Exception,
                    testing::HasSubstr("clamped distance"));
}

TEST(SDPAToPA, RelativeBias_WrongLowerBoundThrows) {
    auto model = make_relative_bias_model(RelativeBiasVariant::WrongLowerBound);
    OV_EXPECT_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model),
                    ov::Exception,
                    testing::HasSubstr("clamped distance"));
}

TEST(SDPAToPA, RelativeBias_UnmatchedGatheredBiasThrows) {
    auto model = make_relative_bias_model(RelativeBiasVariant::UnrelatedIndex);
    OV_EXPECT_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model),
                    ov::Exception,
                    testing::HasSubstr("does not match the relative-bias contract"));
}

TEST(SDPAToPA, RelativeBias_IncompatibleOptionsThrow) {
    for (const auto& [per_layer, scores] : std::vector<std::pair<bool, bool>>{{true, false}, {false, true}}) {
        auto model = make_relative_bias_model(RelativeBiasVariant::Full);
        OV_EXPECT_THROW(ov::pass::SDPAToPagedAttention(per_layer, scores).run_on_model(model),
                        ov::Exception,
                        testing::HasSubstr("incompatible with cache rotation"));
    }
}
