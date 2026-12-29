// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_moe_shared_expert.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <string>
#include <utility>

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

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

// Helper to create a weight decompression chain: Const(u4) -> Convert(f16) -> Sub(zp) -> Mul(scale) -> Reshape -> Convert(f32)
static ov::Output<ov::Node> create_decompression_chain(ov::element::Type wei_type,
                                                       const ov::Shape& wei_shape,
                                                       const ov::Shape& zp_shape,
                                                       const ov::Shape& scale_shape,
                                                       const ov::Shape& reshape_target,
                                                       float wei_val = 1.0F,
                                                       float zp_val = 0.0F,
                                                       float scale_val = 0.01F,
                                                       ov::element::Type zp_type = element::dynamic) {
    auto wei = op::v0::Constant::create(wei_type, wei_shape, {wei_val});
    auto zp = op::v0::Constant::create(zp_type == element::dynamic ? wei_type : zp_type, zp_shape, {zp_val});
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
// Compression of one GEMM: symmetric weights have no zero point, group size 0 compresses per output channel.
struct GemmCompression {
    ov::element::Type type = element::u4;
    bool zp = true;
    size_t group_size = 128;
    ov::element::Type zp_type = element::dynamic;
    bool zp_scalar = false;  // one zero point for all the weights
    // Scales of a model whose weights are not compressed to f16 yet keep f32; the per-channel chain then decompresses in f32
    ov::element::Type scale_type = element::f16;

    GemmCompression with_scale_type(ov::element::Type type_) const {
        auto c = *this;
        c.scale_type = type_;
        return c;
    }
    ov::element::Type get_zp_type() const {
        return zp_type == element::dynamic ? type : zp_type;
    }
    // The zero point type of the fused node: u3 zero points of u3 weights become u8
    ov::element::Type fused_zp_type() const {
        return type == element::u3 && get_zp_type() == element::u3 ? element::u8 : get_zp_type();
    }
};
using ExpertCompression = std::array<GemmCompression, 3>;  // gate, up, down

static const ExpertCompression symmetric{GemmCompression{element::i4, false}, GemmCompression{element::i4, false}, GemmCompression{element::i4, false}};

static ExpertCompression all_gemms(const GemmCompression& c) {
    return {c, c, c};
}

struct SharedExpertConfig {
    size_t inter = 256;
    ExpertCompression routed{};
    ExpertCompression shared{};
    bool gated = true;             // sigmoid(dot(x, gate_gate)) * down
    bool quantized_gate = true;    // gate_gate is a compressed weight like the shared gate, otherwise an f32 constant
    bool gate_transpose_b = true;  // MatMul of the shared gate projection
};

// [n, k] weight as a decompression chain of 2 * 0.02, minus the zero point 1 if any.
static ov::Output<ov::Node> make_chain(const GemmCompression& c, size_t n, size_t k) {
    if (c.group_size == 0) {
        // Per output channel: [n, k] weights and [n, 1] scale / zero point, no Reshape.
        std::shared_ptr<ov::Node> weights = std::make_shared<op::v0::Convert>(op::v0::Constant::create(c.type, Shape{n, k}, {2.0F}), c.scale_type);
        if (c.zp) {
            auto zp = std::make_shared<op::v0::Convert>(op::v0::Constant::create(c.get_zp_type(), Shape{n, 1}, {1.0F}), c.scale_type);
            weights = std::make_shared<op::v1::Subtract>(weights, zp);
        }
        std::shared_ptr<ov::Node> scaled = std::make_shared<op::v1::Multiply>(weights, op::v0::Constant::create(c.scale_type, Shape{n, 1}, {0.02F}));
        if (c.scale_type != element::f32) {
            scaled = std::make_shared<op::v0::Convert>(scaled, element::f32);
        }
        return scaled;
    }
    const ov::Shape wei_shape{n, k / c.group_size, c.group_size};
    const ov::Shape scale_shape{n, k / c.group_size, 1};
    if (!c.zp) {
        return create_sym_decompression_chain(c.type, wei_shape, scale_shape, {n, k}, 2.0F, 0.02F);
    }
    return create_decompression_chain(c.type, wei_shape, c.zp_scalar ? Shape{} : scale_shape, scale_shape, {n, k}, 2.0F, 1.0F, 0.02F, c.get_zp_type());
}

// Shared expert on a [tokens, 512] input with cfg.shared compressed weights.
static ov::Output<ov::Node> make_shared_expert(const ov::Output<ov::Node>& hidden, const SharedExpertConfig& cfg) {
    const auto& c = cfg.shared;
    const auto gate_w = make_chain(c[0], cfg.inter, 512);
    const auto up_w = make_chain(c[1], cfg.inter, 512);
    const auto down_w = make_chain(c[2], 512, cfg.inter);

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
        gate_gate = std::make_shared<ov::op::v0::MatMul>(hidden, make_chain(c[0], 1, 512), false, true);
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
    ov::OutputVector inputs{hidden, routing, routing_idx};
    // Weights, scale and zero point (or the symmetric placeholder) of each GEMM of the experts.
    const auto add_gemms = [&](const ExpertCompression& gemms, size_t experts, float wei, float scale, float zp) {
        const std::array<std::pair<size_t, size_t>, 3> n_k{{{inter, 512}, {inter, 512}, {512, inter}}};
        for (size_t i = 0; i < gemms.size(); ++i) {
            const auto& c = gemms[i];
            const auto [n, k] = n_k[i];
            const size_t group_size = c.group_size == 0 ? k : c.group_size;
            const ov::Shape scale_shape{experts, n, k / group_size, 1};
            inputs.push_back(op::v0::Constant::create(c.type, Shape{experts, n, k / group_size, group_size}, {wei}));
            inputs.push_back(op::v0::Constant::create(c.scale_type, scale_shape, {scale}));
            if (c.zp) {
                inputs.push_back(op::v0::Constant::create(c.fused_zp_type(), c.zp_scalar ? Shape{1, 1, 1, 1} : scale_shape, {zp}));
            } else {
                inputs.push_back(std::make_shared<op::v0::Constant>(element::dynamic, Shape{0}));
            }
        }
    };
    add_gemms(cfg.routed, 4, 1.0F, 0.01F, 0.0F);
    if (fused_shared) {
        // Shared weights are views of the decompression chain constants: 2 / 0.02 / 1.
        add_gemms(cfg.shared, 1, 2.0F, 0.02F, 1.0F);
        // The plain weight, or the dequantized one: (2 - 1) * 0.02, or 2 * 0.02 without zero points
        float gate_value = 1.0F;
        if (cfg.quantized_gate) {
            gate_value = cfg.shared[0].zp ? 0.02F : 0.04F;
        }
        inputs.push_back(op::v0::Constant::create(element::f16, Shape{512}, {gate_value}));
    }

    ov::op::internal::MOECompressed::Config config;
    config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
    const auto has_zp = [](const GemmCompression& c) {
        return c.zp;
    };
    config.has_zp = std::any_of(cfg.routed.begin(), cfg.routed.end(), has_zp) || (fused_shared && std::any_of(cfg.shared.begin(), cfg.shared.end(), has_zp));
    config.hidden_size = 512;
    config.inter_size = inter;
    config.num_expert = 4;
    config.num_shared_expert = fused_shared ? 1 : 0;
    config.group_size = std::numeric_limits<size_t>::max();
    for (const auto& c : cfg.routed) {
        if (c.group_size != 0) {
            config.group_size = c.group_size;
            break;
        }
    }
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

    explicit MoeParams(ov::element::Type type, const ov::PartialShape& shape) : hidden(std::make_shared<ov::op::v0::Parameter>(type, shape)) {}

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
    {
        MoeParams p(element::f32, Shape{1, 8, 512});
        auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f16, cfg, false);
        auto moe_reshaped = reshape_to(std::make_shared<ov::op::v0::Convert>(moe, element::f32), {-1, 512});
        auto add = std::make_shared<ov::op::v1::Add>(moe_reshaped, make_shared_expert(reshape_to(p.hidden, {8, 512}), cfg));
        model = std::make_shared<ov::Model>(add, p.all());
        manager.register_pass<FuseMOESharedExpert>();
    }
    {
        MoeParams p(element::f32, Shape{1, 8, 512});
        auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f16, cfg, true);
        model_ref = std::make_shared<ov::Model>(reshape_to(std::make_shared<ov::op::v0::Convert>(moe, element::f32), {-1, 512}), p.all());
    }
}

// Add(MOECompressed, shared expert) on one f32 input
static std::shared_ptr<ov::Model> get_model(const SharedExpertConfig& cfg, const ov::PartialShape& hidden_shape, bool moe_has_second_consumer = false) {
    MoeParams p(element::f32, hidden_shape);
    auto moe = make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f32, cfg, false);
    ov::OutputVector outputs{std::make_shared<ov::op::v1::Add>(moe, make_shared_expert(p.hidden, cfg))};
    if (moe_has_second_consumer) {
        outputs.push_back(moe);
    }
    return std::make_shared<ov::Model>(outputs, p.all());
}

static std::shared_ptr<ov::Model> get_model_ref(const SharedExpertConfig& cfg, const ov::PartialShape& hidden_shape) {
    MoeParams p(element::f32, hidden_shape);
    return std::make_shared<ov::Model>(make_moe_compressed(p.hidden, p.routing, p.routing_idx, element::f32, cfg, true), p.all());
}

struct SharedExpertCase {
    std::string name;
    SharedExpertConfig cfg;
    ov::PartialShape hidden_shape{8, 512};
};

static SharedExpertConfig with_compression(const ExpertCompression& routed, const ExpertCompression& shared) {
    SharedExpertConfig cfg;
    cfg.routed = routed;
    cfg.shared = shared;
    return cfg;
}

static std::string case_name(const testing::TestParamInfo<SharedExpertCase>& info) {
    return info.param.name;
}

class FuseMOECompressedSharedExpertTest : public testing::WithParamInterface<SharedExpertCase>, public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [name, cfg, hidden_shape] = GetParam();
        model = get_model(cfg, hidden_shape);
        model_ref = get_model_ref(cfg, hidden_shape);
        manager.register_pass<FuseMOESharedExpert>();
        // The comparator cannot compare the dynamic-typed placeholders of symmetric GEMMs.
        const auto has_zp = [](const GemmCompression& c) {
            return c.zp;
        };
        if (std::all_of(cfg.routed.begin(), cfg.routed.end(), has_zp) && std::all_of(cfg.shared.begin(), cfg.shared.end(), has_zp)) {
            comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        }
    }
};

TEST_P(FuseMOECompressedSharedExpertTest, Fused) {}

// Zero points are per GEMM: a symmetric GEMM gets the placeholder in both the routed and the shared experts. The shared expert
// may be compressed otherwise than the routed ones: other weight types, zero point forms and group size.
static const ExpertCompression mixed_zero_points{GemmCompression{}, GemmCompression{}, symmetric[2]};
// u3 routed experts as MoeOpFusion makes them, with u8 zero points
static const ExpertCompression routed_u3 = all_gemms({element::u3, true, 128, element::u8});

INSTANTIATE_TEST_SUITE_P(
    FuseMOECompressedSharedExpert,
    FuseMOECompressedSharedExpertTest,
    testing::Values(SharedExpertCase{"Symmetric", with_compression(symmetric, symmetric)},
                    SharedExpertCase{"MixedZeroPoints", with_compression(mixed_zero_points, mixed_zero_points)},
                    SharedExpertCase{"U8ZeroPointsWithU4Weights", with_compression(all_gemms({element::u4, true, 128, element::u8}), {})},
                    SharedExpertCase{"DynamicTokens", SharedExpertConfig{}, ov::PartialShape{-1, 512}},
                    SharedExpertCase{"SharedU4PerChannel", with_compression({}, all_gemms(GemmCompression{element::u4, true, 0}))},
                    SharedExpertCase{"SharedU8PerChannel", with_compression({}, all_gemms(GemmCompression{element::u8, true, 0}))},
                    SharedExpertCase{"SharedI8PerChannelSymmetric", with_compression(symmetric, all_gemms(GemmCompression{element::i8, false, 0}))},
                    SharedExpertCase{"SharedU8NextToSymmetric", with_compression(symmetric, all_gemms(GemmCompression{element::u8}))},
                    SharedExpertCase{"SharedSymmetricNextToMixedZeroPoints", with_compression(mixed_zero_points, symmetric)},
                    SharedExpertCase{"SharedUnsignedNextToSignedRouted", with_compression(symmetric, all_gemms({element::u4, false}))},
                    SharedExpertCase{"RoutedU8SharedU4", with_compression(all_gemms({element::u8}), {})},
                    SharedExpertCase{"SharedGroupSize64", with_compression({}, all_gemms(GemmCompression{element::u4, true, 64}))},
                    SharedExpertCase{"SharedGroupSize32", with_compression({}, all_gemms(GemmCompression{element::u4, true, 32}))},
                    SharedExpertCase{"RoutedU3SharedU3", with_compression(routed_u3, all_gemms({element::u3}))},
                    SharedExpertCase{"RoutedU3SharedU3PerChannel", with_compression(routed_u3, all_gemms({element::u3, true, 0}))},
                    SharedExpertCase{"RoutedU3SharedU3ScalarZeroPoint", with_compression(routed_u3, all_gemms({element::u3, true, 128, element::u3, true}))},
                    SharedExpertCase{"RoutedU3SharedU4", with_compression(routed_u3, {})},
                    // u3 gate and up next to a down of another type run on the OneDNN grouped GEMM, in the routed experts (e.g.
                    // int3/int4 mixed precision, one group size) and in the shared one
                    SharedExpertCase{"RoutedU3GateUpU4Down",
                                     with_compression({GemmCompression{element::u3, true, 128, element::u8},
                                                       GemmCompression{element::u3, true, 128, element::u8},
                                                       GemmCompression{element::u4, true, 128, element::u4}},
                                                      {})},
                    SharedExpertCase{"RoutedU3SharedU3GateUpU8Down",
                                     with_compression(routed_u3, {GemmCompression{element::u3}, GemmCompression{element::u3}, GemmCompression{element::u8}})},
                    // f32 scales: the fusion runs before ConvertPrecision, and the shared scales have the routed type
                    SharedExpertCase{"F32Scales",
                                     with_compression(all_gemms(GemmCompression{}.with_scale_type(element::f32)),
                                                      all_gemms(GemmCompression{element::u8, true, 0}.with_scale_type(element::f32)))},
                    SharedExpertCase{"RoutedU3SharedU8PerChannel", with_compression(routed_u3, all_gemms({element::u8, true, 0}))},
                    SharedExpertCase{"RoutedU3SharedI8Symmetric", with_compression(routed_u3, all_gemms({element::i8, false, 0}))},
                    SharedExpertCase{"SharedDownWeightWidth", with_compression({}, {GemmCompression{}, GemmCompression{}, GemmCompression{element::u8}})},
                    SharedExpertCase{"RoutedDownZeroPointPacking",
                                     with_compression({GemmCompression{}, GemmCompression{}, {element::u4, true, 128, element::u8}}, all_gemms({element::u8}))},
                    SharedExpertCase{"RoutedDownWeightType",
                                     with_compression({symmetric[0], symmetric[1], {element::i8, false}}, all_gemms({element::i8, false}))},
                    SharedExpertCase{"SharedMixedPerChannelAndGrouped",
                                     with_compression({}, {GemmCompression{element::u4, true, 0}, GemmCompression{element::u4, true, 0}, GemmCompression{}})},
                    SharedExpertCase{"SharedGroupSizeNextToPerChannel",
                                     with_compression({}, {GemmCompression{}, GemmCompression{}, GemmCompression{element::u4, true, 0}})},
                    SharedExpertCase{"SharedGateUpWeightWidth",
                                     with_compression({}, {GemmCompression{element::u4}, GemmCompression{element::u8}, GemmCompression{element::u4}})},
                    SharedExpertCase{"SharedGateUpWeightWidthReversed",
                                     with_compression({}, {GemmCompression{element::u8}, GemmCompression{element::u4}, GemmCompression{element::u8}})},
                    SharedExpertCase{"RoutedGateUpWeightWidth",
                                     with_compression({GemmCompression{element::u4}, GemmCompression{element::u8}, GemmCompression{element::u4}}, {})},
                    SharedExpertCase{"RoutedMixedPerChannelU8AndGroupedU4",
                                     with_compression({GemmCompression{element::u8, true, 0},
                                                       GemmCompression{element::u4, true, 32},
                                                       GemmCompression{element::u4, true, 32}},
                                                      all_gemms({element::u8, true, 0}))}),
    case_name);

class FuseMOECompressedSharedExpertNotFusedTest : public testing::WithParamInterface<SharedExpertCase>, public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [name, cfg, hidden_shape] = GetParam();
        model = get_model(cfg, hidden_shape);
        manager.register_pass<FuseMOESharedExpert>();
    }
};

TEST_P(FuseMOECompressedSharedExpertNotFusedTest, NotFused) {}

static SharedExpertConfig without_gating() {
    SharedExpertConfig cfg;
    cfg.gated = false;
    return cfg;
}

// With inter == hidden the weight shapes still fit, so only the transpose_b check rejects it.
static SharedExpertConfig without_transpose_b() {
    SharedExpertConfig cfg;
    cfg.inter = 512;
    cfg.gate_transpose_b = false;
    return cfg;
}

// Ineligible expert combinations must keep the original shared branch. Each case breaks one condition: the others hold in
// the positive cases of the same configuration.
INSTANTIATE_TEST_SUITE_P(
    FuseMOECompressedSharedExpert,
    FuseMOECompressedSharedExpertNotFusedTest,
    testing::Values(
        SharedExpertCase{"WithoutGating", without_gating()},
        SharedExpertCase{"WithoutTransposeB", without_transpose_b()},
        SharedExpertCase{"SharedGateUpSignedness",
                         with_compression({}, {GemmCompression{element::i4, false}, GemmCompression{element::u4, false}, GemmCompression{element::u4, false}})},
        // The OneDNN path that decodes the shared expert where no GEMV kernel does takes groups of a multiple of 32 values only
        SharedExpertCase{"SharedGroupSize16", with_compression({}, all_gemms(GemmCompression{element::u4, true, 16}))},
        SharedExpertCase{"SharedGroupSize8", with_compression({}, all_gemms(GemmCompression{element::u8, true, 8}))},
        // At most one grouped group_size across the three shared GEMMs (two different grouped sizes are rejected)
        SharedExpertCase{"SharedDownGroupSizeDiffers", with_compression({}, {GemmCompression{}, GemmCompression{}, GemmCompression{element::u4, true, 64}})},
        SharedExpertCase{"SharedGateUpZeroPoint", with_compression({}, {GemmCompression{}, GemmCompression{element::u4, false}, GemmCompression{}})},
        SharedExpertCase{"SharedZeroPointWidth", with_compression({}, all_gemms({element::u8, true, 128, element::u4}))},
        // The u3 kernels take 8-bit zero points only
        SharedExpertCase{"SharedU3ZeroPointWidth", with_compression(routed_u3, all_gemms({element::u3, true, 128, element::u4}))},
        SharedExpertCase{"SharedFloatingZeroPoint", with_compression({}, all_gemms({element::u8, true, 128, element::f8e4m3}))},
        SharedExpertCase{"RoutedGateUpSignedness",
                         with_compression({symmetric[0], GemmCompression{element::u4, false}, GemmCompression{element::u4, false}}, {})},
        SharedExpertCase{"SharedU3NextToU4Routed", with_compression({}, all_gemms({element::u3}))},
        SharedExpertCase{"SharedU8ScalarZeroPoint", with_compression({}, all_gemms({element::u8, true, 128, element::u8, true}))},
        // no u3 GEMM next to a non-u3 gate: the decode path follows the gate's weight type
        SharedExpertCase{"SharedU3DownOnly",
                         with_compression(routed_u3, {GemmCompression{element::u8}, GemmCompression{element::u8}, GemmCompression{element::u3}})},
        SharedExpertCase{"RoutedPartlyU3",
                         with_compression({GemmCompression{element::u8}, GemmCompression{element::u8}, GemmCompression{element::u3, true, 128, element::u8}},
                                          all_gemms({element::u8}))},
        SharedExpertCase{"SharedScaleTypeDiffers",
                         with_compression(all_gemms(GemmCompression{}.with_scale_type(element::f32)), all_gemms(GemmCompression{element::u8, true, 0}))}),
    case_name);

// Another consumer of the MOE would keep it alive next to the fused node, computing the experts twice.
TEST_F(TransformationTestsF, FuseMOECompressedSharedExpertMoeWithSecondConsumerNotFused) {
    model = get_model(SharedExpertConfig{}, ov::PartialShape{8, 512}, true);
    manager.register_pass<FuseMOESharedExpert>();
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
