// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_test_utils.hpp"

#include "ov_ops/rotary_positional_embeddings.hpp"

#include "openvino/core/model.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/concat.hpp"

#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/op/read_value.hpp"
#include "intel_gpu/op/kv_cache.hpp"

#include "plugin/transformations/expand_broadcast_reshape_sdpa_fusion.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"

#include <memory>
#include <openvino/op/variadic_split.hpp>
#include <openvino/op/scatter_update.hpp>

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

class ExpandBroadReshapeSDPAFusionUnsqueeze : public TransformationTestsF, public WithParamInterface<bool> {};

TEST_P(ExpandBroadReshapeSDPAFusionUnsqueeze, BypassesOnlyTheExpandedAxis) {
    const bool expands_inserted_axis = GetParam();
    std::vector<int64_t> in0_order = {0, 2, 1, 3};
    std::vector<int64_t> in1_order = {0, 2, 1, 3};
    std::vector<int64_t> in2_order = {0, 2, 1, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    const std::vector<int64_t> axes_val = {expands_inserted_axis ? -2 : 0};
    const std::vector<int32_t> target_shape_kv = expands_inserted_axis ? std::vector<int32_t>{1, 1, 1, 16, 1}
                                                                     : std::vector<int32_t>{1, 16, 1, 1, 1};
    const std::vector<int64_t> pattern_shape = expands_inserted_axis ? std::vector<int64_t>{0, 0, 32, 32}
                                                                    : std::vector<int64_t>{0, -1, 2, 32};
    const bool is_causal = true;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto key_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, -1, 2, 32}, ov::element::f32, "v0"});
        auto value_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, -1, 2, 32}, ov::element::f32, "v1"});
        auto key_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2, 32});
        auto value_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2, 32});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto key_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto value_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto key_gather_past = std::make_shared<ov::op::v8::Gather>(key_past, beam_idx, axis);
        auto value_gather_past = std::make_shared<ov::op::v8::Gather>(value_past, beam_idx, axis);
        auto key_cache = std::make_shared<ov::intel_gpu::op::KVCache>(key_gather_past, key_token_param, key_variable, 2, ov::element::f32);
        auto value_cache = std::make_shared<ov::intel_gpu::op::KVCache>(value_gather_past, value_token_param, value_variable, 2, ov::element::f32);
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, axes_val);
        auto key_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(key_cache, axes);
        auto value_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(value_cache, axes);
        auto target_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_kv);
        auto key_broadcast = std::make_shared<ov::op::v3::Broadcast>(key_unsqueeze, target_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto value_broadcast = std::make_shared<ov::op::v3::Broadcast>(value_unsqueeze, target_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, pattern_shape);
        auto key_reshape = std::make_shared<ov::op::v1::Reshape>(key_broadcast, pattern, true);
        auto value_reshape = std::make_shared<ov::op::v1::Reshape>(value_broadcast, pattern, true);
        auto inputs = ov::OutputVector{input_q, key_reshape, value_reshape};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, key_token_param, value_token_param, beam_idx});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    if (!expands_inserted_axis) {
        return;
    }
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto key_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, -1, 2, 32}, ov::element::f32, "v0"});
        auto value_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, -1, 2, 32}, ov::element::f32, "v1"});
        auto key_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2, 32});
        auto value_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2, 32});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto key_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto value_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto key_gather_past = std::make_shared<ov::op::v8::Gather>(key_past, beam_idx, axis);
        auto value_gather_past = std::make_shared<ov::op::v8::Gather>(value_past, beam_idx, axis);
        auto key_cache = std::make_shared<ov::intel_gpu::op::KVCache>(key_gather_past, key_token_param, key_variable, 2, ov::element::f32);
        auto value_cache = std::make_shared<ov::intel_gpu::op::KVCache>(value_gather_past, value_token_param, value_variable, 2, ov::element::f32);
        auto inputs = ov::OutputVector{input_q, key_cache, value_cache};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, key_token_param, value_token_param, beam_idx});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, ExpandBroadReshapeSDPAFusionUnsqueeze, Values(false, true));

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion2) {
    std::vector<int64_t> in0_order = {0, 2, 1, 3};
    std::vector<int64_t> in1_order = {0, 2, 1, 3};
    std::vector<int64_t> in2_order = {0, 2, 1, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    std::vector<int64_t> axes_val = {2};
    std::vector<int64_t> pattern_shape = {0, 32, -1, 32};
    const bool is_causal = true;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto key_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, 8, -1, 32}, ov::element::f32, "v0"});
        auto value_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, 8, -1, 32}, ov::element::f32, "v1"});
        auto key_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 8, -1, 32});
        auto value_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 8, -1, 32});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto key_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto value_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto key_gather_past = std::make_shared<ov::op::v8::Gather>(key_past, beam_idx, axis);
        auto value_gather_past = std::make_shared<ov::op::v8::Gather>(value_past, beam_idx, axis);
        auto key_cache = std::make_shared<ov::intel_gpu::op::KVCache>(key_gather_past, key_token_param, key_variable, 2, ov::element::f32);
        auto value_cache = std::make_shared<ov::intel_gpu::op::KVCache>(value_gather_past, value_token_param, value_variable, 2, ov::element::f32);
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, axes_val);
        auto key_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(key_cache, axes);
        auto value_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(value_cache, axes);
        auto abs_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{5});
        auto abs = std::make_shared<ov::op::v0::Abs>(abs_param);
        auto key_broadcast = std::make_shared<ov::op::v3::Broadcast>(key_unsqueeze, abs, ov::op::BroadcastType::BIDIRECTIONAL);
        auto value_broadcast = std::make_shared<ov::op::v3::Broadcast>(value_unsqueeze, abs, ov::op::BroadcastType::BIDIRECTIONAL);
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, pattern_shape);
        auto key_reshape = std::make_shared<ov::op::v1::Reshape>(key_broadcast, pattern, true);
        auto value_reshape = std::make_shared<ov::op::v1::Reshape>(value_broadcast, pattern, true);
        auto inputs = ov::OutputVector{input_q, key_cache, value_cache};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, key_token_param, value_token_param, beam_idx});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto key_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, 8, -1, 32}, ov::element::f32, "v0"});
        auto value_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, 8, -1, 32}, ov::element::f32, "v1"});
        auto key_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 8, -1, 32});
        auto value_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 8, -1, 32});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto key_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto value_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto key_gather_past = std::make_shared<ov::op::v8::Gather>(key_past, beam_idx, axis);
        auto value_gather_past = std::make_shared<ov::op::v8::Gather>(value_past, beam_idx, axis);
        auto key_cache = std::make_shared<ov::intel_gpu::op::KVCache>(key_gather_past, key_token_param, key_variable, 2, ov::element::f32);
        auto value_cache = std::make_shared<ov::intel_gpu::op::KVCache>(value_gather_past, value_token_param, value_variable, 2, ov::element::f32);
        auto inputs = ov::OutputVector{input_q, key_cache, value_cache};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, key_token_param, value_token_param, beam_idx});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion3) {
    std::vector<int64_t> in0_order = {0, 2, 1, 3};
    std::vector<int64_t> in1_order = {0, 2, 1, 3};
    std::vector<int64_t> in2_order = {0, 2, 1, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    std::vector<int64_t> axes_val = {-2};
    std::vector<int32_t> target_shape_kv = {1, 1, 1, 16, 1};
    std::vector<int64_t> pattern_shape = {0, 0, -1, 32};
    const bool is_causal = true;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, -1, 32});
        auto input_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, -1, 32});
        auto unsqueeze_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, axes_val);
        auto key_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(input_k, unsqueeze_const);
        auto value_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(input_v, unsqueeze_const);
        auto broadcast_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_kv);
        auto key_broadcast = std::make_shared<ov::op::v3::Broadcast>(key_unsqueeze, broadcast_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto value_broadcast = std::make_shared<ov::op::v3::Broadcast>(value_unsqueeze, broadcast_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto reshape_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, pattern_shape);
        auto key_reshape = std::make_shared<ov::op::v1::Reshape>(key_broadcast, reshape_const, true);
        auto value_reshape = std::make_shared<ov::op::v1::Reshape>(value_broadcast, reshape_const, true);
        auto inputs = ov::OutputVector{input_q, key_reshape, value_reshape};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, input_k, input_v});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        model_ref = model->clone();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion4) {
    std::vector<int64_t> in0_order = {0, 2, 1, 3};
    std::vector<int64_t> in1_order = {0, 2, 1, 3};
    std::vector<int64_t> in2_order = {0, 2, 1, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    std::vector<int64_t> axes_val = {-2};
    std::vector<int32_t> target_shape_k = {1, 1, 1, 16, 1};
    std::vector<int32_t> target_shape_v = {1, 1, 1, 32, 1};
    std::vector<int64_t> pattern_shape = {0, 0, 32, 32};
    const bool is_causal = true;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto key_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, -1, 2, 32}, ov::element::f32, "v0"});
        auto value_variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{-1, -1, 2, 32}, ov::element::f32, "v1"});
        auto key_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2, 32});
        auto value_token_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2, 32});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto key_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto value_past = std::make_shared<ov::intel_gpu::op::ReadValue>(key_variable);
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto key_gather_past = std::make_shared<ov::op::v8::Gather>(key_past, beam_idx, axis);
        auto value_gather_past = std::make_shared<ov::op::v8::Gather>(value_past, beam_idx, axis);
        auto key_cache = std::make_shared<ov::intel_gpu::op::KVCache>(key_gather_past, key_token_param, key_variable, 2, ov::element::f32);
        auto value_cache = std::make_shared<ov::intel_gpu::op::KVCache>(value_gather_past, value_token_param, value_variable, 2, ov::element::f32);
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, axes_val);
        auto key_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(key_cache, axes);
        auto value_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(value_cache, axes);
        auto target_shape_key = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_k);
        auto target_shape_value = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_v);
        auto key_broadcast = std::make_shared<ov::op::v3::Broadcast>(key_unsqueeze, target_shape_key, ov::op::BroadcastType::BIDIRECTIONAL);
        auto value_broadcast = std::make_shared<ov::op::v3::Broadcast>(value_unsqueeze, target_shape_value, ov::op::BroadcastType::BIDIRECTIONAL);
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, pattern_shape);
        auto key_reshape = std::make_shared<ov::op::v1::Reshape>(key_broadcast, pattern, true);
        auto value_reshape = std::make_shared<ov::op::v1::Reshape>(value_broadcast, pattern, true);
        auto inputs = ov::OutputVector{input_q, key_reshape, value_reshape};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, key_token_param, value_token_param, beam_idx});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        model_ref = model->clone();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion5) {
    std::vector<int64_t> in0_order = {0, 1, 2, 3};
    std::vector<int64_t> in1_order = {0, 1, 2, 3};
    std::vector<int64_t> in2_order = {0, 1, 2, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    std::vector<int32_t> shape_val = {1, 8, 1, 256, 128};
    std::vector<int32_t> pattern_shape = {0, 16, -1, 128};
    std::vector<int32_t> target_shape_kv = {1, 8, 2, 256, 128};
    const bool is_causal = true;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 16, 256, 128});
        auto rope_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 256, 128});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 256, 128});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 256, 128});
        auto key_rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_input, cos, sin}, ov::op::internal::RoPE::Config());
        auto transpose_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 256, 8, 128});
        auto value_transpose = std::make_shared<ov::op::v1::Transpose>(transpose_input, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 2, 1, 3}));
        auto shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_val);
        auto key_pre_reshape = std::make_shared<ov::op::v1::Reshape>(key_rope, shape, false);
        auto value_pre_reshape = std::make_shared<ov::op::v1::Reshape>(value_transpose, shape, false);
        auto broadcast_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_kv);
        auto key_broadcast = std::make_shared<ov::op::v3::Broadcast>(key_pre_reshape, broadcast_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto value_broadcast = std::make_shared<ov::op::v3::Broadcast>(value_pre_reshape, broadcast_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto pattern = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, pattern_shape);
        auto key_reshape = std::make_shared<ov::op::v1::Reshape>(key_broadcast, pattern, true);
        auto value_reshape = std::make_shared<ov::op::v1::Reshape>(value_broadcast, pattern, true);
        auto inputs = ov::OutputVector{input_q, key_reshape, value_reshape};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_input, cos, sin, transpose_input});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 16, 256, 128});
        auto rope_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 256, 128});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 256, 128});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 256, 128});
        auto input_k = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_input, cos, sin}, ov::op::internal::RoPE::Config());
        auto transpose_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 256, 8, 128});
        auto input_v = std::make_shared<ov::op::v1::Transpose>(transpose_input, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 2, 1, 3}));
        auto inputs = ov::OutputVector{input_q, input_k, input_v};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_input, cos, sin, transpose_input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion6) {
    std::vector<int64_t> in0_order = {0, 1, 2, 3};
    std::vector<int64_t> in1_order = {0, 1, 2, 3};
    std::vector<int64_t> in2_order = {0, 1, 2, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    std::vector<int32_t> shape_k_val = {1, 8, 1, 256, 128};
    std::vector<int32_t> shape_v_val = {1, 1, 8, 256, 128};
    std::vector<int32_t> pattern_shape = {0, 16, -1, 128};
    std::vector<int32_t> target_shape_k = {1, 8, 2, 256, 128};
    std::vector<int32_t> target_shape_v = {1, 2, 8, 256, 128};
    const bool is_causal = true;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 16, 256, 128});
        auto rope_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 256, 8, 128});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 256, 128});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 256, 128});
        auto key_rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_input, cos, sin}, ov::op::internal::RoPE::Config());
        auto transpose_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 256, 8, 128});
        auto value_transpose = std::make_shared<ov::op::v1::Transpose>(transpose_input, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 2, 1, 3}));
        auto shape_k = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_k_val);
        auto key_pre_reshape = std::make_shared<ov::op::v1::Reshape>(key_rope, shape_k, false);
        auto shape_v = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_v_val);
        auto value_pre_reshape = std::make_shared<ov::op::v1::Reshape>(value_transpose, shape_v, false);
        auto broadcast_k_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_k);
        auto key_broadcast = std::make_shared<ov::op::v3::Broadcast>(key_pre_reshape, broadcast_k_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto broadcast_v_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_v);
        auto value_broadcast = std::make_shared<ov::op::v3::Broadcast>(value_pre_reshape, broadcast_v_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto pattern = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, pattern_shape);
        auto key_reshape = std::make_shared<ov::op::v1::Reshape>(key_broadcast, pattern, true);
        auto value_reshape = std::make_shared<ov::op::v1::Reshape>(value_broadcast, pattern, true);
        auto inputs = ov::OutputVector{input_q, key_reshape, value_reshape};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_input, cos, sin, transpose_input});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        model_ref = model->clone();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion7) {
    std::vector<int64_t> in0_order = {0, 1, 2, 3};
    std::vector<int64_t> in1_order = {0, 1, 2, 3};
    std::vector<int64_t> in2_order = {0, 1, 2, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    std::vector<int32_t> shape_k_val = {1, 1, 1, 842, 256};
    std::vector<int32_t> shape_v_val = {1, 1, 1, 842, 256};
    std::vector<int32_t> pattern_shape = {0, 8, -1, 256};
    std::vector<int32_t> target_shape_k = {1, 1, 8, 842, 256};
    std::vector<int32_t> target_shape_v = {1, 2, 8, 842, 256};
    const bool is_causal = true;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 10, 256});
        auto rope_key_input_1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 10, 256});
        auto rope_key_input_2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 832, 256});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 1, 256});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 1, 256});
        auto key_rope_1 = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_key_input_1, cos, sin}, ov::op::internal::RoPE::Config());
        auto key_rope_2 = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_key_input_2, cos, sin}, ov::op::internal::RoPE::Config());
        auto key_concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{key_rope_1, key_rope_2}, 2);
        auto pre_reshape_value_input_1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 10, 256});
        auto pre_reshape_value_input_2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 832, 256});
        auto value_pre_reshape_1 = std::make_shared<ov::op::v1::Reshape>(pre_reshape_value_input_1, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {1, 1, 10, 256}), false);
        auto value_pre_reshape_2 = std::make_shared<ov::op::v1::Reshape>(pre_reshape_value_input_2, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {1, 1, 832, 256}), false);
        auto value_concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{value_pre_reshape_1, value_pre_reshape_2}, 2);

        auto shape_v = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_v_val);
        auto shape_k = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_k_val);
        auto key_pre_reshape = std::make_shared<ov::op::v1::Reshape>(key_concat, shape_k, false);
        auto broadcast_k_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_k);
        auto key_broadcast = std::make_shared<ov::op::v3::Broadcast>(key_pre_reshape, broadcast_k_const, ov::op::BroadcastType::BIDIRECTIONAL);

        auto value_pre_reshape = std::make_shared<ov::op::v1::Reshape>(value_concat, shape_v, false);
        auto broadcast_v_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_v);
        auto value_broadcast = std::make_shared<ov::op::v3::Broadcast>(value_pre_reshape, broadcast_v_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto pattern = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, pattern_shape);
        auto key_reshape = std::make_shared<ov::op::v1::Reshape>(key_broadcast, pattern, true);
        auto value_reshape = std::make_shared<ov::op::v1::Reshape>(value_broadcast, pattern, true);
        auto inputs = ov::OutputVector{input_q, key_reshape, value_reshape};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_key_input_1, rope_key_input_2, cos, sin, pre_reshape_value_input_1, pre_reshape_value_input_2});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        model_ref = model->clone();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion8) {
    std::vector<int64_t> in0_order = {0, 1, 2, 3};
    std::vector<int64_t> in1_order = {0, 1, 2, 3};
    std::vector<int64_t> in2_order = {0, 1, 2, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    std::vector<int32_t> shape_5d_val = {1, 1, 1, 968, 256};
    std::vector<int32_t> target_shape_bc = {1, 1, 8, 968, 256};
    std::vector<int32_t> pattern_4d = {0, 8, -1, 256};
    const bool is_causal = true;

    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 968, 256});
        auto rope_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto input_k_3d = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_input, cos, sin}, ov::op::internal::RoPE::Config());
        auto k_shape_5d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_5d_val);
        auto k_5d = std::make_shared<ov::op::v1::Reshape>(input_k_3d, k_shape_5d, false);
        auto bc_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_bc);
        auto k_bc = std::make_shared<ov::op::v3::Broadcast>(k_5d, bc_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto k_shape_4d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, pattern_4d);
        auto k_4d = std::make_shared<ov::op::v1::Reshape>(k_bc, k_shape_4d, true);
        auto v_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto v_trans_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 1, 2});
        auto input_v_3d = std::make_shared<ov::op::v1::Transpose>(v_input, v_trans_const);
        auto v_shape_5d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_5d_val);
        auto v_5d = std::make_shared<ov::op::v1::Reshape>(input_v_3d, v_shape_5d, false);
        auto v_bc = std::make_shared<ov::op::v3::Broadcast>(v_5d, bc_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto v_shape_4d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, pattern_4d);
        auto v_4d = std::make_shared<ov::op::v1::Reshape>(v_bc, v_shape_4d, true);
        auto inputs = ov::OutputVector{input_q, k_4d, v_4d};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_input, cos, sin, v_input});
        manager.register_pass<ov::intel_gpu::ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 968, 256});
        auto rope_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto input_k_3d = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_input, cos, sin}, ov::op::internal::RoPE::Config());
        auto v_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 968, 256});
        auto v_trans_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 1, 2});
        auto input_v_3d = std::make_shared<ov::op::v1::Transpose>(v_input, v_trans_const);
        std::vector<int64_t> ref_4d_shape_val = {1, 1, 968, 256};
        auto k_ref_shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, ref_4d_shape_val);
        auto v_ref_shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, ref_4d_shape_val);
        auto k_ref_4d = std::make_shared<ov::op::v1::Reshape>(input_k_3d, k_ref_shape_4d, false);
        auto v_ref_4d = std::make_shared<ov::op::v1::Reshape>(input_v_3d, v_ref_shape_4d, false);

        auto inputs = ov::OutputVector{input_q, k_ref_4d, v_ref_4d};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_input, cos, sin, v_input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion9) {
    std::vector<int64_t> in0_order = {0, 1, 2, 3};
    std::vector<int64_t> in1_order = {0, 1, 2, 3};
    std::vector<int64_t> in2_order = {0, 1, 2, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};

    // GQA 16x Broadcast Logic (32 Q heads, 2 KV heads)
    std::vector<int32_t> shape_5d_val = {-1, 1, 2, 1, 128};
    std::vector<int32_t> target_shape_bc = {1, 1, 1, 16, 1}; // Broadcast by 16x
    std::vector<int32_t> pattern_4d = {0, 0, 32, 128};
    const bool is_causal = true;

    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 32, 128});
        auto rope_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto input_k = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_input, cos, sin}, ov::op::internal::RoPE::Config());
        auto k_shape_5d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_5d_val);
        auto k_5d = std::make_shared<ov::op::v1::Reshape>(input_k, k_shape_5d, true);
        auto bc_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, target_shape_bc);
        auto k_bc = std::make_shared<ov::op::v3::Broadcast>(k_5d, bc_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto k_shape_4d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, pattern_4d);
        auto k_4d = std::make_shared<ov::op::v1::Reshape>(k_bc, k_shape_4d, true);

        auto v_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto v_trans_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 1, 2});
        auto input_v = std::make_shared<ov::op::v1::Transpose>(v_input, v_trans_const);
        auto v_shape_5d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_5d_val);
        auto v_5d = std::make_shared<ov::op::v1::Reshape>(input_v, v_shape_5d, true);
        auto v_bc = std::make_shared<ov::op::v3::Broadcast>(v_5d, bc_const, ov::op::BroadcastType::BIDIRECTIONAL);
        auto v_shape_4d = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, pattern_4d);
        auto v_4d = std::make_shared<ov::op::v1::Reshape>(v_bc, v_shape_4d, true);

        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(
            ov::OutputVector{input_q, k_4d, v_4d}, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_input, cos, sin, v_input});
        manager.register_pass<ov::intel_gpu::ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 32, 128});
        auto rope_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto input_k = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rope_input, cos, sin}, ov::op::internal::RoPE::Config());
        auto v_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 256});
        auto v_trans_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 1, 2});
        auto input_v = std::make_shared<ov::op::v1::Transpose>(v_input, v_trans_const);
        auto ref_5d_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{5}, shape_5d_val);
        auto squeeze_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3});
        auto k_ref_5d = std::make_shared<ov::op::v1::Reshape>(input_k, ref_5d_shape, true);
        auto v_ref_5d = std::make_shared<ov::op::v1::Reshape>(input_v, ref_5d_shape, true);
        auto k_ref_4d = std::make_shared<ov::op::v0::Squeeze>(k_ref_5d, squeeze_axis);
        auto v_ref_4d = std::make_shared<ov::op::v0::Squeeze>(v_ref_5d, squeeze_axis);

        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(
            ov::OutputVector{input_q, k_ref_4d, v_ref_4d}, is_causal, in0_order, in1_order, in2_order, out_order);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, rope_input, cos, sin, v_input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion10) {
    std::vector<int64_t> in0_order = {0, 1, 2, 3};
    std::vector<int64_t> in1_order = {0, 1, 2, 3};
    std::vector<int64_t> in2_order = {0, 1, 2, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    const bool is_causal = false;
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 8, 16});
        auto input_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});
        auto input_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});

        auto indices = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        auto split_lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 1});
        auto k_updates = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 8, 16}, {0.0f});
        auto v_updates = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 8, 16}, {0.0f});

        auto scatter_k = std::make_shared<ov::op::v3::ScatterUpdate>(input_k, indices, k_updates, axis);
        auto scatter_v = std::make_shared<ov::op::v3::ScatterUpdate>(input_v, indices, v_updates, axis);
        auto split_k = std::make_shared<ov::op::v1::VariadicSplit>(scatter_k, axis, split_lengths);
        auto split_v = std::make_shared<ov::op::v1::VariadicSplit>(scatter_v, axis, split_lengths);
        auto split_k_out = split_k->output(0);
        auto split_v_out = split_v->output(0);

        auto reshape_k_5d_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 8, 16});
        auto reshape_v_5d_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 8, 16});

        auto reshape_k_5d = std::make_shared<ov::op::v1::Reshape>(split_k_out, reshape_k_5d_pattern, false);
        auto reshape_v_5d = std::make_shared<ov::op::v1::Reshape>(split_v_out, reshape_v_5d_pattern, false);

        auto concat_k = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{reshape_k_5d, reshape_k_5d, reshape_k_5d, reshape_k_5d}, 2);
        auto concat_v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{reshape_v_5d, reshape_v_5d, reshape_v_5d, reshape_v_5d}, 2);

        auto reshape_k_4d_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 8, 16});
        auto reshape_v_4d_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 8, 16});

        auto reshape_k_4d = std::make_shared<ov::op::v1::Reshape>(concat_k, reshape_k_4d_pattern, false);
        auto reshape_v_4d = std::make_shared<ov::op::v1::Reshape>(concat_v, reshape_v_4d_pattern, false);

        auto inputs = ov::OutputVector{input_q, reshape_k_4d, reshape_v_4d};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, input_k, input_v});
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 8, 16});
        auto input_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});
        auto input_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});

        auto indices = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        auto split_lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 1});
        auto k_updates = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 8, 16}, {0.0f});
        auto v_updates = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 8, 16}, {0.0f});

        auto scatter_k = std::make_shared<ov::op::v3::ScatterUpdate>(input_k, indices, k_updates, axis);
        auto scatter_v = std::make_shared<ov::op::v3::ScatterUpdate>(input_v, indices, v_updates, axis);
        auto split_k = std::make_shared<ov::op::v1::VariadicSplit>(scatter_k, axis, split_lengths);
        auto split_v = std::make_shared<ov::op::v1::VariadicSplit>(scatter_v, axis, split_lengths);

        auto inputs = ov::OutputVector{input_q, split_k->output(0), split_v->output(0)};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(inputs, is_causal, in0_order, in1_order, in2_order, out_order);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, input_k, input_v});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion11) {
    std::vector<int64_t> in0_order = {0, 2, 1, 3};
    std::vector<int64_t> in1_order = {0, 2, 1, 3};
    std::vector<int64_t> in2_order = {0, 2, 1, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    const bool is_causal = false;

    auto build_model = [&]() {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 8, 256});
        auto input_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 256});
        auto input_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 256});
        auto k_5d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 8, 256});
        auto v_5d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 8, 256});
        auto k_5d = std::make_shared<ov::op::v1::Reshape>(input_k, k_5d_pat, false);
        auto v_5d = std::make_shared<ov::op::v1::Reshape>(input_v, v_5d_pat, false);
        auto concat_k = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{k_5d, k_5d, k_5d, k_5d}, 2);
        auto concat_v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{v_5d, v_5d, v_5d, v_5d}, 2);
        auto k_4d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 8, 256});
        auto v_4d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 8, 256});
        auto k_4d = std::make_shared<ov::op::v1::Reshape>(concat_k, k_4d_pat, false);
        auto v_4d = std::make_shared<ov::op::v1::Reshape>(concat_v, v_4d_pat, false);

        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(
            ov::OutputVector{input_q, k_4d, v_4d}, is_causal, in0_order, in1_order, in2_order, out_order);
        return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, input_k, input_v});
    };

    {
        model = build_model();
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        model_ref = build_model();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ExpandBroadReshapeSDPAFusion12) {
    // Dynamic-rank K/V sources: the rank guard must decline the Pattern B rewire
    // (rank.is_static() == false), leaving the broadcast/concat expand chain in place.
    std::vector<int64_t> in0_order = {0, 2, 1, 3};
    std::vector<int64_t> in1_order = {0, 2, 1, 3};
    std::vector<int64_t> in2_order = {0, 2, 1, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    const bool is_causal = false;

    auto build_model = [&]() {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 8, 256});
        auto input_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape::dynamic());
        auto input_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape::dynamic());
        auto k_5d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 8, 256});
        auto v_5d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 8, 256});
        auto k_5d = std::make_shared<ov::op::v1::Reshape>(input_k, k_5d_pat, false);
        auto v_5d = std::make_shared<ov::op::v1::Reshape>(input_v, v_5d_pat, false);
        auto concat_k = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{k_5d, k_5d, k_5d, k_5d}, 2);
        auto concat_v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{v_5d, v_5d, v_5d, v_5d}, 2);
        auto k_4d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 8, 256});
        auto v_4d_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 8, 256});
        auto k_4d = std::make_shared<ov::op::v1::Reshape>(concat_k, k_4d_pat, false);
        auto v_4d = std::make_shared<ov::op::v1::Reshape>(concat_v, v_4d_pat, false);

        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(
            ov::OutputVector{input_q, k_4d, v_4d}, is_causal, in0_order, in1_order, in2_order, out_order);
        return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, input_k, input_v});
    };

    {
        model = build_model();
        manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    }
    {
        model_ref = build_model();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// The 5D Reshape both unflattens [1, 1, L*H_kv, S] cache rows into [1, L, H_kv, 1, S] and inserts the
// broadcast axis, so SDPA must not read the rank-4 flat source directly.
class ExpandBroadReshapeSDPAFusionFlatKV : public TransformationTestsF,
                                           public WithParamInterface<std::tuple<bool, bool, bool>> {};

TEST_P(ExpandBroadReshapeSDPAFusionFlatKV, KeepsUnflatteningReshape) {
    const auto& params = GetParam();
    const bool shared_5d_reshape = std::get<0>(params);
    const bool special_zero = std::get<1>(params);
    const bool copy_batch = std::get<2>(params);
    std::vector<int64_t> order = {0, 2, 1, 3};
    std::vector<int64_t> out_order = {0, 1, 2, 3};
    auto q_shape = copy_batch ? ov::PartialShape{-1, 1, 16, 256} : ov::PartialShape{1, -1, 16, 256};
    auto flat_shape = copy_batch ? ov::PartialShape{-1, 1, -1, 256} : ov::PartialShape{1, 1, -1, 256};
    const std::vector<int64_t> target_5d = copy_batch ? std::vector<int64_t>{0, 1, 8, 1, 256}
                                                       : std::vector<int64_t>{1, -1, 8, 1, 256};

    auto build_model = [&]() {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, q_shape);
        auto flat_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, flat_shape);
        auto flat_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, flat_shape);
        auto shape_5d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, target_5d);
        auto bc_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 2, 1});
        auto shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 16, 256});
        ov::OutputVector extra_outputs;
        auto expand = [&](const std::shared_ptr<ov::Node>& flat) {
            auto kv_5d = std::make_shared<ov::op::v1::Reshape>(flat, shape_5d, special_zero);
            if (shared_5d_reshape) {
                extra_outputs.push_back(kv_5d);
            }
            auto bc = std::make_shared<ov::op::v3::Broadcast>(kv_5d, bc_shape, ov::op::BroadcastType::BIDIRECTIONAL);
            return std::make_shared<ov::op::v1::Reshape>(bc, shape_4d, true);
        };
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_q, expand(flat_k), expand(flat_v)}, false, order, order, order, out_order);
        extra_outputs.insert(extra_outputs.begin(), sdpa);
        return std::make_shared<ov::Model>(extra_outputs, ov::ParameterVector{input_q, flat_k, flat_v});
    };

    model = build_model();
    manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    if (shared_5d_reshape) {
        model_ref = build_model();
    } else {
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, q_shape);
        auto flat_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, flat_shape);
        auto flat_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, flat_shape);
        ov::Output<ov::Node> k_4d;
        ov::Output<ov::Node> v_4d;
        if (special_zero) {
            auto shape_5d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, target_5d);
            auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3});
            auto k_5d = std::make_shared<ov::op::v1::Reshape>(flat_k, shape_5d, true);
            auto v_5d = std::make_shared<ov::op::v1::Reshape>(flat_v, shape_5d, true);
            k_4d = std::make_shared<ov::op::v0::Squeeze>(k_5d, axis);
            v_4d = std::make_shared<ov::op::v0::Squeeze>(v_5d, axis);
        } else {
            auto shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, -1, 8, 256});
            k_4d = std::make_shared<ov::op::v1::Reshape>(flat_k, shape_4d, false);
            v_4d = std::make_shared<ov::op::v1::Reshape>(flat_v, shape_4d, false);
        }
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_q, k_4d, v_4d}, false, order, order, order, out_order);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_q, flat_k, flat_v});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         ExpandBroadReshapeSDPAFusionFlatKV,
                         Values(std::make_tuple(false, false, false),
                                std::make_tuple(false, true, false),
                                std::make_tuple(true, false, false),
                                std::make_tuple(true, true, false),
                                std::make_tuple(false, true, true),
                                std::make_tuple(true, true, true)));

class ExpandBroadReshapeSDPAFusionDynamic : public TransformationTestsF, public WithParamInterface<bool> {};

TEST_P(ExpandBroadReshapeSDPAFusionDynamic, RejectsSwappedDynamicDimensions) {
    const bool shared_5d_reshape = GetParam();
    const std::vector<int64_t> order = {0, 2, 1, 3};
    const std::vector<int64_t> out_order = {0, 1, 2, 3};
    auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 16, -1});
    auto input_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8, -1});
    auto input_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8, -1});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto first = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 3, 2});
    auto last = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto one = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto bc_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 2, 1});
    auto shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 16, -1});
    ov::OutputVector outputs;
    auto expand = [&](const std::shared_ptr<ov::Node>& input) {
        auto shape = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
        auto leading = std::make_shared<ov::op::v8::Gather>(shape, first, axis);
        auto trailing = std::make_shared<ov::op::v8::Gather>(shape, last, axis);
        auto target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{leading, one, trailing}, 0);
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, target, false);
        if (shared_5d_reshape) {
            outputs.push_back(reshape);
        }
        auto bc = std::make_shared<ov::op::v3::Broadcast>(reshape, bc_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        return std::make_shared<ov::op::v1::Reshape>(bc, shape_4d, true);
    };
    auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(
        ov::OutputVector{input_q, expand(input_k), expand(input_v)}, false, order, order, order, out_order);
    outputs.insert(outputs.begin(), sdpa);
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input_q, input_k, input_v});
    manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
}

TEST_P(ExpandBroadReshapeSDPAFusionDynamic, FusesProvenDynamicUnitAxis) {
    const bool shared_5d_reshape = GetParam();
    const std::vector<int64_t> order = {0, 2, 1, 3};
    const std::vector<int64_t> out_order = {0, 1, 2, 3};
    auto build_model = [&](bool reference) {
        ov::PartialShape kv_shape{1, -1, 8, 256};
        auto input_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 16, 256});
        auto input_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
        auto input_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
        auto shape_5d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {0, 0, 8, 1, 256});
        auto bc_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 1, 1, 2, 1});
        auto shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 16, 256});
        ov::OutputVector outputs;
        auto expand = [&](const std::shared_ptr<ov::Node>& input) -> ov::Output<ov::Node> {
            auto reshape = std::make_shared<ov::op::v1::Reshape>(input, shape_5d, true);
            if (shared_5d_reshape) {
                outputs.push_back(reshape);
            }
            if (reference) {
                return input->output(0);
            }
            auto bc = std::make_shared<ov::op::v3::Broadcast>(reshape, bc_shape, ov::op::BroadcastType::BIDIRECTIONAL);
            return std::make_shared<ov::op::v1::Reshape>(bc, shape_4d, true)->output(0);
        };
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(
            ov::OutputVector{input_q, expand(input_k), expand(input_v)}, false, order, order, order, out_order);
        outputs.insert(outputs.begin(), sdpa);
        return std::make_shared<ov::Model>(outputs, ov::ParameterVector{input_q, input_k, input_v});
    };
    model = build_model(false);
    model_ref = build_model(true);
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::SymbolicPropagation>();
    manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
}

INSTANTIATE_TEST_SUITE_P(smoke, ExpandBroadReshapeSDPAFusionDynamic, Values(false, true));

enum class ExpandKind { Broadcast, SharedBroadcast, Concat };

class ExpandBroadReshapeSDPAFusionWrongAxis : public TransformationTestsF, public WithParamInterface<ExpandKind> {};

TEST_P(ExpandBroadReshapeSDPAFusionWrongAxis, KeepsReshapeWhenAnotherUnitAxisWasInserted) {
    const auto kind = GetParam();
    const std::vector<int64_t> order = {0, 1, 2, 3};
    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8, 8, 128});
    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, 1, 8, 128});
    auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, 1, 8, 128});
    auto shape_5d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 2, 1, 8, 128});
    auto target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {1, 2, 4, 8, 128});
    auto shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 8, 8, 128});
    ov::OutputVector outputs;
    auto expand = [&](const ov::Output<ov::Node>& input) {
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, shape_5d, false);
        ov::Output<ov::Node> expanded;
        if (kind == ExpandKind::Concat) {
            expanded = std::make_shared<ov::op::v0::Concat>(ov::OutputVector(4, reshape->output(0)), 2);
        } else {
            if (kind == ExpandKind::SharedBroadcast) {
                outputs.push_back(reshape);
            }
            expanded = std::make_shared<ov::op::v3::Broadcast>(reshape, target, ov::op::BroadcastType::BIDIRECTIONAL);
        }
        return std::make_shared<ov::op::v1::Reshape>(expanded, shape_4d, false);
    };
    auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(
        ov::OutputVector{query, expand(key), expand(value)}, false, order, order, order, order);
    outputs.insert(outputs.begin(), sdpa);
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{query, key, value});
    manager.register_pass<ExpandBroadcastReshapeSDPAFusion>();
    if (kind == ExpandKind::Broadcast) {
        auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 2, 8, 128});
        auto key_4d = std::make_shared<ov::op::v1::Reshape>(key, shape, false);
        auto value_4d = std::make_shared<ov::op::v1::Reshape>(value, shape, false);
        auto fused = std::make_shared<ov::intel_gpu::op::SDPA>(
            ov::OutputVector{query, key_4d, value_4d}, false, order, order, order, order);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fused}, ov::ParameterVector{query, key, value})->clone();
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         ExpandBroadReshapeSDPAFusionWrongAxis,
                         Values(ExpandKind::Broadcast, ExpandKind::SharedBroadcast, ExpandKind::Concat));

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
