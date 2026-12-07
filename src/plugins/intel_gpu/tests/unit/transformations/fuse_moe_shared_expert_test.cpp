// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "plugin/transformations/fuse_moe_shared_expert.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

// Helper to create a weight decompression chain: Const(u4) -> Convert(f16) -> Sub(zp) -> Mul(scale) -> Reshape -> Convert(f32)
static ov::Output<ov::Node> create_decompression_chain(
    ov::element::Type wei_type,
    const ov::Shape& wei_shape,
    const ov::Shape& zp_shape,
    const ov::Shape& scale_shape,
    const ov::Shape& reshape_target,
    float wei_val = 1.0f,
    float zp_val = 0.0f,
    float scale_val = 0.01f) {
    auto wei = op::v0::Constant::create(wei_type, wei_shape, {wei_val});
    auto zp = op::v0::Constant::create(wei_type, zp_shape, {zp_val});
    auto scale = op::v0::Constant::create(element::f16, scale_shape, {scale_val});
    auto reshape_const = op::v0::Constant::create(element::i32, Shape{reshape_target.size()}, reshape_target);

    auto w_f16 = std::make_shared<op::v0::Convert>(wei, element::f16);
    auto zp_f16 = std::make_shared<op::v0::Convert>(zp, element::f16);
    auto sub = std::make_shared<op::v1::Subtract>(w_f16, zp_f16);
    auto mul = std::make_shared<op::v1::Multiply>(sub, scale);
    auto reshape = std::make_shared<op::v1::Reshape>(mul, reshape_const, false);
    auto convert = std::make_shared<op::v0::Convert>(reshape, element::f32);
    return convert;
}

// Helper to create a symmetric weight decompression chain: Const -> Convert(f16) -> Mul(scale) -> Reshape -> Convert(f32)
static ov::Output<ov::Node> create_sym_decompression_chain(
    ov::element::Type wei_type,
    const ov::Shape& wei_shape,
    const ov::Shape& scale_shape,
    const ov::Shape& reshape_target,
    float wei_val = 1.0f,
    float scale_val = 0.01f) {
    auto wei = op::v0::Constant::create(wei_type, wei_shape, {wei_val});
    auto scale = op::v0::Constant::create(element::f16, scale_shape, {scale_val});
    auto reshape_const = op::v0::Constant::create(element::i32, Shape{reshape_target.size()}, reshape_target);

    auto w_f16 = std::make_shared<op::v0::Convert>(wei, element::f16);
    auto mul = std::make_shared<op::v1::Multiply>(w_f16, scale);
    auto reshape = std::make_shared<op::v1::Reshape>(mul, reshape_const, false);
    auto convert = std::make_shared<op::v0::Convert>(reshape, element::f32);
    return convert;
}

TEST_F(TransformationTestsF, FuseMOESharedExpertWithSigmoidGating) {
    disable_rt_info_check();
    {
        // tokens:32, hidden_size:2048, inter_size:768, experts:128, topk:8
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 2048});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 8});
        auto routing_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, Shape{32, 8});

        // MOE expert decompression chains
        auto gate_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto up_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto down_decompressed = create_decompression_chain(
            element::u4, {128, 2048, 6, 128}, {128, 2048, 6, 1}, {128, 2048, 6, 1}, {128, 2048, 768});

        // MOE node
        ov::op::internal::MOE::Config config;
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
        auto hidden_states_f32 = std::make_shared<ov::op::v0::Convert>(hidden_states, element::f32);
        auto moe = std::make_shared<ov::op::internal::MOE>(
            ov::OutputVector{hidden_states_f32, routing_weights, routing_idx,
                             gate_decompressed, up_decompressed, down_decompressed}, config);

        // Shared expert (uses reshaped hidden_states, separate from MOE's input)
        auto reshape_const_hs = op::v0::Constant::create(element::i64, Shape{2}, {32, 2048});
        auto hidden_states_reshaped = std::make_shared<ov::op::v1::Reshape>(hidden_states_f32, reshape_const_hs, false);

        auto sh_gate_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_up_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_down_decompressed = create_decompression_chain(
            element::u4, {2048, 6, 128}, {2048, 6, 1}, {2048, 6, 1}, {2048, 768}, 2.0f, 1.0f, 0.02f);

        auto shared_gate_m = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, sh_gate_decompressed, false, true);
        auto shared_swish_m = std::make_shared<ov::op::v4::Swish>(shared_gate_m);
        auto shared_up_m = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, sh_up_decompressed, false, true);
        auto shared_mul_m = std::make_shared<ov::op::v1::Multiply>(shared_swish_m, shared_up_m);
        auto shared_down_m = std::make_shared<ov::op::v0::MatMul>(shared_mul_m, sh_down_decompressed, false, true);

        // Sigmoid gating
        auto gate_gate_wei = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{2048, 1}, std::vector<float>(2048, 1.0f));
        auto gate_gate_mm = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, gate_gate_wei);
        auto gate_sigmoid = std::make_shared<ov::op::v0::Sigmoid>(gate_gate_mm);
        auto shared_gated = std::make_shared<ov::op::v1::Multiply>(gate_sigmoid, shared_down_m);

        // Reshape + Add
        auto reshape_const_output = op::v0::Constant::create(element::i64, Shape{2}, {32, 2048});
        auto shared_reshaped = std::make_shared<ov::op::v1::Reshape>(shared_gated, reshape_const_output, false);
        auto add_m = std::make_shared<ov::op::v1::Add>(shared_reshaped, moe);

        model = std::make_shared<ov::Model>(add_m, ov::ParameterVector{hidden_states, routing_weights, routing_idx});
        manager.register_pass<FuseMOESharedExpert>();
    }
    {
        // Expected: MOE with 10 inputs (shared expert weights absorbed)
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 2048});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 8});
        auto routing_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, Shape{32, 8});

        auto hidden_states_f32 = std::make_shared<ov::op::v0::Convert>(hidden_states, element::f32);

        // Same decompression chains as input — FuseMOESharedExpert doesn't modify them
        auto gate_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto up_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto down_decompressed = create_decompression_chain(
            element::u4, {128, 2048, 6, 128}, {128, 2048, 6, 1}, {128, 2048, 6, 1}, {128, 2048, 768});

        auto sh_gate_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_up_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_down_decompressed = create_decompression_chain(
            element::u4, {2048, 6, 128}, {2048, 6, 1}, {2048, 6, 1}, {2048, 768}, 2.0f, 1.0f, 0.02f);

        auto gate_gate_wei = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{2048, 1}, std::vector<float>(2048, 1.0f));

        ov::op::internal::MOE::Config config;
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
        auto moe_expected = std::make_shared<ov::op::internal::MOE>(
            ov::OutputVector{hidden_states_f32, routing_weights, routing_idx,
                             gate_decompressed, up_decompressed, down_decompressed,
                             sh_gate_decompressed, sh_up_decompressed, sh_down_decompressed,
                             gate_gate_wei}, config);

        model_ref = std::make_shared<ov::Model>(moe_expected, ov::ParameterVector{hidden_states, routing_weights, routing_idx});
    }
}

TEST_F(TransformationTestsF, FuseMOESharedExpertWithoutGating) {
    disable_rt_info_check();
    {
        // Same as above but without sigmoid gating (shared_down output goes through Add directly)
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 2048});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 8});
        auto routing_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, Shape{32, 8});

        auto gate_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto up_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto down_decompressed = create_decompression_chain(
            element::u4, {128, 2048, 6, 128}, {128, 2048, 6, 1}, {128, 2048, 6, 1}, {128, 2048, 768});

        ov::op::internal::MOE::Config config;
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
        auto hidden_states_f32 = std::make_shared<ov::op::v0::Convert>(hidden_states, element::f32);
        auto moe = std::make_shared<ov::op::internal::MOE>(
            ov::OutputVector{hidden_states_f32, routing_weights, routing_idx,
                             gate_decompressed, up_decompressed, down_decompressed}, config);

        auto reshape_const_hs = op::v0::Constant::create(element::i64, Shape{2}, {32, 2048});
        auto hidden_states_reshaped = std::make_shared<ov::op::v1::Reshape>(hidden_states_f32, reshape_const_hs, false);

        auto sh_gate_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_up_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_down_decompressed = create_decompression_chain(
            element::u4, {2048, 6, 128}, {2048, 6, 1}, {2048, 6, 1}, {2048, 768}, 2.0f, 1.0f, 0.02f);

        auto shared_gate_m = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, sh_gate_decompressed, false, true);
        auto shared_swish_m = std::make_shared<ov::op::v4::Swish>(shared_gate_m);
        auto shared_up_m = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, sh_up_decompressed, false, true);
        auto shared_mul_m = std::make_shared<ov::op::v1::Multiply>(shared_swish_m, shared_up_m);
        auto shared_down_m = std::make_shared<ov::op::v0::MatMul>(shared_mul_m, sh_down_decompressed, false, true);

        // No sigmoid gating — shared_down goes directly to Add
        auto add_m = std::make_shared<ov::op::v1::Add>(moe, shared_down_m);

        model = std::make_shared<ov::Model>(add_m, ov::ParameterVector{hidden_states, routing_weights, routing_idx});
        manager.register_pass<FuseMOESharedExpert>();
    }
    {
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 2048});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 8});
        auto routing_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, Shape{32, 8});

        auto hidden_states_f32 = std::make_shared<ov::op::v0::Convert>(hidden_states, element::f32);

        auto gate_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto up_decompressed = create_decompression_chain(
            element::u4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 16, 1}, {128, 768, 2048});
        auto down_decompressed = create_decompression_chain(
            element::u4, {128, 2048, 6, 128}, {128, 2048, 6, 1}, {128, 2048, 6, 1}, {128, 2048, 768});

        auto sh_gate_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_up_decompressed = create_decompression_chain(
            element::u4, {768, 16, 128}, {768, 16, 1}, {768, 16, 1}, {768, 2048}, 2.0f, 1.0f, 0.02f);
        auto sh_down_decompressed = create_decompression_chain(
            element::u4, {2048, 6, 128}, {2048, 6, 1}, {2048, 6, 1}, {2048, 768}, 2.0f, 1.0f, 0.02f);

        // Without gating, FuseMOESharedExpert inserts a dummy gate_gate constant (f16 to match ConvertMOEToMOECompressed)
        auto dummy_gate_gate = ov::op::v0::Constant::create(element::f16, Shape{2048, 1}, std::vector<float>(2048, 0.0f));

        ov::op::internal::MOE::Config config;
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
        auto moe_expected = std::make_shared<ov::op::internal::MOE>(
            ov::OutputVector{hidden_states_f32, routing_weights, routing_idx,
                             gate_decompressed, up_decompressed, down_decompressed,
                             sh_gate_decompressed, sh_up_decompressed, sh_down_decompressed,
                             dummy_gate_gate}, config);

        model_ref = std::make_shared<ov::Model>(moe_expected, ov::ParameterVector{hidden_states, routing_weights, routing_idx});
    }
}

// Test FuseMOESharedExpert with symmetric quantization (Convert -> Multiply, no Subtract)
TEST_F(TransformationTestsF, FuseMOESharedExpertSymmetricWithGating) {
    disable_rt_info_check();
    {
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 2048});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 8});
        auto routing_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, Shape{32, 8});

        // MOE expert sym-quant decompression chains (no Subtract)
        auto gate_decompressed = create_sym_decompression_chain(
            element::i4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 2048});
        auto up_decompressed = create_sym_decompression_chain(
            element::i4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 2048});
        auto down_decompressed = create_sym_decompression_chain(
            element::i4, {128, 2048, 6, 128}, {128, 2048, 6, 1}, {128, 2048, 768});

        ov::op::internal::MOE::Config config;
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
        auto hidden_states_f32 = std::make_shared<ov::op::v0::Convert>(hidden_states, element::f32);
        auto moe = std::make_shared<ov::op::internal::MOE>(
            ov::OutputVector{hidden_states_f32, routing_weights, routing_idx,
                             gate_decompressed, up_decompressed, down_decompressed}, config);

        // Shared expert with sym-quant decompression chains
        auto reshape_const_hs = op::v0::Constant::create(element::i64, Shape{2}, {32, 2048});
        auto hidden_states_reshaped = std::make_shared<ov::op::v1::Reshape>(hidden_states_f32, reshape_const_hs, false);

        auto sh_gate_decompressed = create_sym_decompression_chain(
            element::i4, {768, 16, 128}, {768, 16, 1}, {768, 2048}, 2.0f, 0.02f);
        auto sh_up_decompressed = create_sym_decompression_chain(
            element::i4, {768, 16, 128}, {768, 16, 1}, {768, 2048}, 2.0f, 0.02f);
        auto sh_down_decompressed = create_sym_decompression_chain(
            element::i4, {2048, 6, 128}, {2048, 6, 1}, {2048, 768}, 2.0f, 0.02f);

        auto shared_gate_m = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, sh_gate_decompressed, false, true);
        auto shared_swish_m = std::make_shared<ov::op::v4::Swish>(shared_gate_m);
        auto shared_up_m = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, sh_up_decompressed, false, true);
        auto shared_mul_m = std::make_shared<ov::op::v1::Multiply>(shared_swish_m, shared_up_m);
        auto shared_down_m = std::make_shared<ov::op::v0::MatMul>(shared_mul_m, sh_down_decompressed, false, true);

        // Sigmoid gating
        auto gate_gate_wei = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{2048, 1}, std::vector<float>(2048, 1.0f));
        auto gate_gate_mm = std::make_shared<ov::op::v0::MatMul>(hidden_states_reshaped, gate_gate_wei);
        auto gate_sigmoid = std::make_shared<ov::op::v0::Sigmoid>(gate_gate_mm);
        auto shared_gated = std::make_shared<ov::op::v1::Multiply>(gate_sigmoid, shared_down_m);

        auto reshape_const_output = op::v0::Constant::create(element::i64, Shape{2}, {32, 2048});
        auto shared_reshaped = std::make_shared<ov::op::v1::Reshape>(shared_gated, reshape_const_output, false);
        auto add_m = std::make_shared<ov::op::v1::Add>(moe, shared_reshaped);

        model = std::make_shared<ov::Model>(add_m, ov::ParameterVector{hidden_states, routing_weights, routing_idx});
        manager.register_pass<FuseMOESharedExpert>();
    }
    {
        auto hidden_states = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 2048});
        auto routing_weights = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{32, 8});
        auto routing_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, Shape{32, 8});

        auto hidden_states_f32 = std::make_shared<ov::op::v0::Convert>(hidden_states, element::f32);

        auto gate_decompressed = create_sym_decompression_chain(
            element::i4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 2048});
        auto up_decompressed = create_sym_decompression_chain(
            element::i4, {128, 768, 16, 128}, {128, 768, 16, 1}, {128, 768, 2048});
        auto down_decompressed = create_sym_decompression_chain(
            element::i4, {128, 2048, 6, 128}, {128, 2048, 6, 1}, {128, 2048, 768});

        auto sh_gate_decompressed = create_sym_decompression_chain(
            element::i4, {768, 16, 128}, {768, 16, 1}, {768, 2048}, 2.0f, 0.02f);
        auto sh_up_decompressed = create_sym_decompression_chain(
            element::i4, {768, 16, 128}, {768, 16, 1}, {768, 2048}, 2.0f, 0.02f);
        auto sh_down_decompressed = create_sym_decompression_chain(
            element::i4, {2048, 6, 128}, {2048, 6, 1}, {2048, 768}, 2.0f, 0.02f);

        auto gate_gate_wei = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{2048, 1}, std::vector<float>(2048, 1.0f));

        ov::op::internal::MOE::Config config;
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
        auto moe_expected = std::make_shared<ov::op::internal::MOE>(
            ov::OutputVector{hidden_states_f32, routing_weights, routing_idx,
                             gate_decompressed, up_decompressed, down_decompressed,
                             sh_gate_decompressed, sh_up_decompressed, sh_down_decompressed,
                             gate_gate_wei}, config);

        model_ref = std::make_shared<ov::Model>(moe_expected, ov::ParameterVector{hidden_states, routing_weights, routing_idx});
    }
}

// Compressed MOE tests use small shapes: 8 tokens, hidden 512, group size 128, 4 experts, top-2.
struct SharedExpertConfig {
    size_t inter = 256;
    bool sym = false;              // no zero points
    bool sym_down = false;         // no zero points in the down projection only
    bool gated = true;             // sigmoid(dot(x, gate_gate)) * down
    bool quantized_gate = true;    // gate_gate is a compressed weight, otherwise an f32 constant
    bool gate_transpose_b = true;  // MatMul of the shared gate projection

    // gemm: 0 gate, 1 up, 2 down
    bool is_sym(size_t gemm) const {
        return sym || (gemm == 2 && sym_down);
    }
};

static ov::element::Type weight_type(bool sym) {
    return sym ? element::i4 : element::u4;
}

static ov::Output<ov::Node> make_chain(bool sym, const ov::Shape& wei_shape, const ov::Shape& scale_shape, const ov::Shape& reshape_target) {
    if (sym) {
        return create_sym_decompression_chain(weight_type(sym), wei_shape, scale_shape, reshape_target, 2.0F, 0.02F);
    }
    return create_decompression_chain(weight_type(sym), wei_shape, scale_shape, scale_shape, reshape_target, 2.0F, 1.0F, 0.02F);
}

// Shared expert on a [8, 512] input; the weights are decompression chains matching the routed experts' layout.
static ov::Output<ov::Node> make_shared_expert(const ov::Output<ov::Node>& hidden, const SharedExpertConfig& cfg) {
    const size_t inter = cfg.inter;
    const auto gate_w = make_chain(cfg.is_sym(0), {inter, 4, 128}, {inter, 4, 1}, {inter, 512});
    const auto up_w = make_chain(cfg.is_sym(1), {inter, 4, 128}, {inter, 4, 1}, {inter, 512});
    const auto down_w = make_chain(cfg.is_sym(2), {512, inter / 128, 128}, {512, inter / 128, 1}, {512, inter});

    auto gate = std::make_shared<ov::op::v0::MatMul>(hidden, gate_w, false, cfg.gate_transpose_b);
    auto swish = std::make_shared<ov::op::v4::Swish>(gate);
    auto up = std::make_shared<ov::op::v0::MatMul>(hidden, up_w, false, true);
    auto mul = std::make_shared<ov::op::v1::Multiply>(swish, up);
    auto down = std::make_shared<ov::op::v0::MatMul>(mul, down_w, false, true);
    if (!cfg.gated) {
        return down;
    }
    std::shared_ptr<ov::Node> gate_gate;
    if (cfg.quantized_gate) {
        gate_gate = std::make_shared<ov::op::v0::MatMul>(hidden, make_chain(cfg.is_sym(0), {1, 4, 128}, {1, 4, 1}, {1, 512}), false, true);
    } else {
        auto wei = op::v0::Constant::create(element::f32, Shape{512, 1}, std::vector<float>(512, 1.0F));
        gate_gate = std::make_shared<ov::op::v0::MatMul>(hidden, wei);
    }
    auto sigmoid = std::make_shared<ov::op::v0::Sigmoid>(gate_gate);
    return std::make_shared<ov::op::v1::Multiply>(sigmoid, down);
}

// MOECompressed with the routed experts only, or the 22-input form the shared expert of make_shared_expert() is fused into.
static std::shared_ptr<ov::op::internal::MOECompressed> make_moe_compressed(const ov::Output<ov::Node>& hidden,
                                                                            const ov::Output<ov::Node>& routing,
                                                                            const ov::Output<ov::Node>& routing_idx,
                                                                            ov::element::Type out_type,
                                                                            const SharedExpertConfig& cfg,
                                                                            bool fused_shared) {
    const size_t inter = cfg.inter;
    const auto zp_or_placeholder = [&](size_t gemm, const ov::Shape& shape, float value) -> ov::Output<ov::Node> {
        if (cfg.is_sym(gemm)) {
            return std::make_shared<op::v0::Constant>(element::dynamic, Shape{0})->output(0);
        }
        return op::v0::Constant::create(weight_type(false), shape, {value})->output(0);
    };
    const auto wei = [&](size_t gemm, const ov::Shape& shape, float value) {
        return op::v0::Constant::create(weight_type(cfg.is_sym(gemm)), shape, {value})->output(0);
    };
    const auto scale = [&](const ov::Shape& shape, float value) {
        return op::v0::Constant::create(element::f16, shape, {value})->output(0);
    };

    ov::OutputVector inputs{hidden,
                            routing,
                            routing_idx,
                            wei(0, {4, inter, 4, 128}, 1),
                            scale({4, inter, 4, 1}, 0.01F),
                            zp_or_placeholder(0, {4, inter, 4, 1}, 0),
                            wei(1, {4, inter, 4, 128}, 1),
                            scale({4, inter, 4, 1}, 0.01F),
                            zp_or_placeholder(1, {4, inter, 4, 1}, 0),
                            wei(2, {4, 512, inter / 128, 128}, 1),
                            scale({4, 512, inter / 128, 1}, 0.01F),
                            zp_or_placeholder(2, {4, 512, inter / 128, 1}, 0)};
    if (fused_shared) {
        // Shared weights are views of the decompression chain constants: 2 / 0.02 / 1.
        inputs.insert(inputs.end(),
                      {wei(0, {1, inter, 4, 128}, 2),
                       scale({1, inter, 4, 1}, 0.02F),
                       zp_or_placeholder(0, {1, inter, 4, 1}, 1),
                       wei(1, {1, inter, 4, 128}, 2),
                       scale({1, inter, 4, 1}, 0.02F),
                       zp_or_placeholder(1, {1, inter, 4, 1}, 1),
                       wei(2, {1, 512, inter / 128, 128}, 2),
                       scale({1, 512, inter / 128, 1}, 0.02F),
                       zp_or_placeholder(2, {1, 512, inter / 128, 1}, 1)});
        // The plain weight, or the dequantized one: (2 - 1) * 0.02, or 2 * 0.02 without zero points
        float gate_value = 1.0F;
        if (cfg.quantized_gate) {
            gate_value = cfg.is_sym(0) ? 0.04F : 0.02F;
        }
        inputs.push_back(op::v0::Constant::create(element::f16, Shape{512}, {gate_value}));
    }

    ov::op::internal::MOECompressed::Config config;
    config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
    config.has_zp = !cfg.is_sym(0) || !cfg.is_sym(1) || !cfg.is_sym(2);
    config.hidden_size = 512;
    config.inter_size = inter;
    config.num_expert = 4;
    config.num_shared_expert = fused_shared ? 1 : 0;
    config.group_size = 128;
    config.top_k = 2;
    config.out_type = out_type;
    return std::make_shared<ov::op::internal::MOECompressed>(inputs, config);
}

static std::shared_ptr<ov::op::v1::Reshape> reshape_to(const ov::Output<ov::Node>& input, const std::vector<int64_t>& shape) {
    return std::make_shared<ov::op::v1::Reshape>(input, op::v0::Constant::create(element::i64, Shape{shape.size()}, shape), false);
}

struct MoeParams {
    std::shared_ptr<ov::op::v0::Parameter> hidden;
    std::shared_ptr<ov::op::v0::Parameter> routing = std::make_shared<ov::op::v0::Parameter>(element::f16, Shape{8, 2});
    std::shared_ptr<ov::op::v0::Parameter> routing_idx = std::make_shared<ov::op::v0::Parameter>(element::i32, Shape{8, 2});

    explicit MoeParams(ov::element::Type type, const ov::Shape& shape) : hidden(std::make_shared<ov::op::v0::Parameter>(type, shape)) {}

    ov::ParameterVector all() const {
        return {hidden, routing, routing_idx};
    }
};

// Shared expert with a plain f32 gate on the MOE input, Add(Reshape(shared), MOE)
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertWithSigmoidGating) {
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    SharedExpertConfig cfg;
    cfg.quantized_gate = false;
    {
        MoeParams p(element::f32, Shape{8, 512});
        auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f32, cfg, false);
        auto shared = reshape_to(make_shared_expert(p.hidden, cfg), {8, 512});
        model = std::make_shared<ov::Model>(std::make_shared<ov::op::v1::Add>(shared, moe), p.all());
        manager.register_pass<FuseMOESharedExpert>();
    }
    {
        MoeParams p(element::f32, Shape{8, 512});
        auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f32, cfg, true);
        model_ref = std::make_shared<ov::Model>(moe, p.all());
    }
}

// MOECompressed followed by Convert + Reshape (as produced by MoeOpFusion) and a compressed gate: both stay after the fused node
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertThroughConvertReshape) {
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    const SharedExpertConfig cfg;
    const auto build = [&](bool fuse) {
        MoeParams p(element::f32, Shape{1, 8, 512});
        auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f16, cfg, fuse);
        auto moe_reshaped = reshape_to(std::make_shared<ov::op::v0::Convert>(moe, element::f32), {-1, 512});
        ov::Output<ov::Node> out = moe_reshaped;
        if (!fuse) {
            out = std::make_shared<ov::op::v1::Add>(moe_reshaped, make_shared_expert(reshape_to(p.hidden, {8, 512}), cfg));
        }
        return std::make_shared<ov::Model>(ov::OutputVector{out}, p.all());
    };
    model = build(false);
    model_ref = build(true);
    manager.register_pass<FuseMOESharedExpert>();
}

// Without zero points the shared expert gets a symmetric placeholder like the routed experts
// (no CONST_VALUES: the comparator cannot compare the dynamic-typed placeholders)
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertSymmetric) {
    SharedExpertConfig cfg;
    cfg.sym = true;
    const auto build = [&](bool fuse) {
        MoeParams p(element::f32, Shape{8, 512});
        auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f32, cfg, fuse);
        ov::Output<ov::Node> out = moe;
        if (!fuse) {
            out = std::make_shared<ov::op::v1::Add>(moe, make_shared_expert(p.hidden, cfg));
        }
        return std::make_shared<ov::Model>(ov::OutputVector{out}, p.all());
    };
    model = build(false);
    model_ref = build(true);
    manager.register_pass<FuseMOESharedExpert>();
}

// Zero points are per GEMM: asymmetric gate / up with a symmetric (signed) down projection
// (no CONST_VALUES: the comparator cannot compare the dynamic-typed placeholders)
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertMixedZeroPoints) {
    SharedExpertConfig cfg;
    cfg.sym_down = true;
    const auto build = [&](bool fuse) {
        MoeParams p(element::f32, Shape{8, 512});
        auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f32, cfg, fuse);
        ov::Output<ov::Node> out = moe;
        if (!fuse) {
            out = std::make_shared<ov::op::v1::Add>(moe, make_shared_expert(p.hidden, cfg));
        }
        return std::make_shared<ov::Model>(ov::OutputVector{out}, p.all());
    };
    model = build(false);
    model_ref = build(true);
    manager.register_pass<FuseMOESharedExpert>();
}

// Builds Add(MOECompressed, shared expert) on a shared f32 input; negative tests leave the graph unchanged.
static void build_unfused_model(TransformationTestsF& test, const SharedExpertConfig& cfg, bool moe_has_second_consumer = false) {
    MoeParams p(element::f32, Shape{8, 512});
    auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f32, cfg, false);
    ov::OutputVector outputs{std::make_shared<ov::op::v1::Add>(moe, make_shared_expert(p.hidden, cfg))};
    if (moe_has_second_consumer) {
        outputs.push_back(moe);
    }
    test.model = std::make_shared<ov::Model>(outputs, p.all());
    test.manager.register_pass<FuseMOESharedExpert>();
}

// The kernels cannot run a shared expert without the sigmoid gate: it must not be fused.
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertWithoutGatingNotFused) {
    SharedExpertConfig cfg;
    cfg.gated = false;
    build_unfused_model(*this, cfg);
}

// The shared MatMuls must have transposed weights ([N, K]) like the routed experts. With inter == hidden the weight
// shapes still fit, so only the transpose_b check rejects it.
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertWithoutTransposeBNotFused) {
    SharedExpertConfig cfg;
    cfg.inter = 512;
    cfg.gate_transpose_b = false;
    build_unfused_model(*this, cfg);
}

// Another consumer of the MOE would keep it alive next to the fused node, computing the experts twice.
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertMoeWithSecondConsumerNotFused) {
    build_unfused_model(*this, SharedExpertConfig{}, true);
}

// The shared expert reads a different tensor than the routed experts: it must not be fused.
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertDifferentHiddenStates) {
    const SharedExpertConfig cfg;
    MoeParams p(element::f16, Shape{8, 512});
    auto other_hidden = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{8, 512});
    auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f16, cfg, false);
    auto add = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v0::Convert>(moe, element::f32), make_shared_expert(other_hidden, cfg));
    auto params = p.all();
    params.push_back(other_hidden);
    model = std::make_shared<ov::Model>(add, params);
    manager.register_pass<FuseMOESharedExpert>();
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
