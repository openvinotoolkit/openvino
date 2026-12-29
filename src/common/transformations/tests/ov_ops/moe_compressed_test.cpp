// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/moe_compressed.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <utility>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"

namespace {

using ov::op::internal::MOE;
using ov::op::internal::MOECompressed;

constexpr size_t kTokens = 2;
constexpr size_t kHiddenSize = 8;
constexpr size_t kInterSize = 8;
constexpr size_t kNumExperts = 2;
constexpr size_t kTopK = 2;

// Builds a minimal valid GEMM3_SWIGLU MOECompressed model (12 inputs, no zero-points) with a config whose
// MOE-base fields (expert_type/expert_alpha/expert_beta/gate_idx/activation_type) are set to non-default
// values, so that a bug losing them on serialize/deserialize or clone would be observable.
std::shared_ptr<ov::Model> build_moe_compressed_model(MOECompressed::Config& config_out) {
    using ov::element::f16;
    using ov::element::u4;
    using ov::op::v0::Constant;
    using ov::op::v0::Parameter;
    using ov::op::v0::Result;

    auto hidden_states = std::make_shared<Parameter>(f16, ov::Shape{kTokens, kHiddenSize});
    auto routing_weights = std::make_shared<Parameter>(f16, ov::Shape{kTokens, kTopK});
    auto topk_idx = std::make_shared<Parameter>(ov::element::i32, ov::Shape{kTokens, kTopK});

    auto make_weight = [](size_t ofm, size_t k) {
        return Constant::create(u4, ov::Shape{kNumExperts, ofm, 1, k}, {1});
    };
    auto make_scale = [](size_t ofm) {
        return Constant::create(f16, ov::Shape{kNumExperts, ofm, 1, 1}, {0.01f});
    };
    // has_zp == false, so zero-point placeholders must carry a dynamic element type and be empty
    // (count == 0), which is how MOECompressed::validate_and_infer_types() recognizes an absent input.
    // They must still be declared as model Parameters, since ov::Model rejects dangling ones.
    ov::ParameterVector zp_placeholders;
    auto make_zp_placeholder = [&zp_placeholders] {
        auto zp = std::make_shared<Parameter>(ov::element::dynamic, ov::Shape{0});
        zp_placeholders.push_back(zp);
        return zp;
    };

    ov::OutputVector args{hidden_states->output(0),
                          routing_weights->output(0),
                          topk_idx->output(0),
                          make_weight(kHiddenSize, kHiddenSize),
                          make_scale(kHiddenSize),
                          make_zp_placeholder()->output(0),
                          make_weight(kHiddenSize, kHiddenSize),
                          make_scale(kHiddenSize),
                          make_zp_placeholder()->output(0),
                          make_weight(kInterSize, kInterSize),
                          make_scale(kInterSize),
                          make_zp_placeholder()->output(0)};

    MOECompressed::Config config;
    config.expert_type = MOE::Expert_type::GEMM3_SWIGLU;
    config.activation_type = MOE::Activation_type::SWIGLU;
    config.expert_alpha = 0.5f;
    config.expert_beta = 1.5f;
    config.gate_idx = 1;
    config.hidden_size = kHiddenSize;
    config.inter_size = kInterSize;
    config.num_expert = kNumExperts;
    config.top_k = kTopK;
    config.group_size = kHiddenSize;
    config.has_zp = false;
    config.out_type = ov::element::dynamic;

    auto moe = std::make_shared<MOECompressed>(args, config);
    config_out = config;

    ov::ParameterVector params{hidden_states, routing_weights, topk_idx};
    params.insert(params.end(), zp_placeholders.begin(), zp_placeholders.end());
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<Result>(moe->output(0))}, params);
}

std::shared_ptr<MOECompressed> find_moe_compressed(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (auto moe = std::dynamic_pointer_cast<MOECompressed>(node)) {
            return moe;
        }
    }
    return nullptr;
}

void expect_config_eq(const MOE::Config& actual, const MOE::Config& expected) {
    EXPECT_EQ(actual.expert_type, expected.expert_type);
    EXPECT_EQ(actual.activation_type, expected.activation_type);
    EXPECT_FLOAT_EQ(actual.expert_alpha, expected.expert_alpha);
    EXPECT_FLOAT_EQ(actual.expert_beta, expected.expert_beta);
    EXPECT_EQ(actual.gate_idx, expected.gate_idx);
}

ov::Tensor make_weights_tensor(const std::string& bin) {
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.size()});
    std::memcpy(weights.data(), bin.data(), bin.size());
    return weights;
}

}  // namespace

// Regression test for a bug where MOECompressed::m_config (its own Config, returned by get_config()) shadowed
// rather than shared MOE's base Config. XML deserialization only ever populated the base copy (via
// MOECompressed::visit_attributes() delegating to the non-virtual MOE::visit_attributes()), so
// MOECompressed::get_config() silently returned default values (e.g. expert_type/activation_type == 0) for any
// node loaded from an IR, and any later clone_with_new_inputs() (which copies from the own, broken copy) made
// the loss permanent.
TEST(MOECompressedConfigTest, SurvivesSerializeDeserializeRoundTrip) {
    MOECompressed::Config original_config;
    auto model = build_moe_compressed_model(original_config);

    std::stringstream xml;
    std::stringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);

    ov::Core core;
    core.add_extension(ov::OpExtension<MOE>());
    core.add_extension(ov::OpExtension<MOECompressed>());
    auto loaded_model = core.read_model(xml.str(), make_weights_tensor(bin.str()));

    auto loaded_moe = find_moe_compressed(loaded_model);
    ASSERT_NE(loaded_moe, nullptr);

    expect_config_eq(loaded_moe->get_config(), original_config);
    // MOE::get_config() is a different, non-virtual override reading a separate storage; it must agree too.
    expect_config_eq(static_cast<const MOE&>(*loaded_moe).get_config(), original_config);
}

TEST(MOECompressedConfigTest, SurvivesCloneAfterDeserialize) {
    MOECompressed::Config original_config;
    auto model = build_moe_compressed_model(original_config);

    std::stringstream xml;
    std::stringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);

    ov::Core core;
    core.add_extension(ov::OpExtension<MOE>());
    core.add_extension(ov::OpExtension<MOECompressed>());
    auto loaded_model = core.read_model(xml.str(), make_weights_tensor(bin.str()));

    auto loaded_moe = find_moe_compressed(loaded_model);
    ASSERT_NE(loaded_moe, nullptr);

    auto cloned = loaded_moe->clone_with_new_inputs(loaded_moe->input_values());
    auto cloned_moe = std::dynamic_pointer_cast<MOECompressed>(cloned);
    ASSERT_NE(cloned_moe, nullptr);

    expect_config_eq(cloned_moe->get_config(), original_config);
    expect_config_eq(static_cast<const MOE&>(*cloned_moe).get_config(), original_config);
}

namespace {

// Distinct hidden and intermediate sizes, so that a dimension checked against the wrong one is caught
constexpr size_t kGeometryHidden = 16;
constexpr size_t kGeometryInter = 48;

ov::OutputVector make_moe_data_inputs(const ov::PartialShape& hidden_states_shape) {
    using ov::op::v0::Parameter;
    return {std::make_shared<Parameter>(ov::element::f16, hidden_states_shape),
            std::make_shared<Parameter>(ov::element::f16, ov::Shape{kTokens, kTopK}),
            std::make_shared<Parameter>(ov::element::i32, ov::Shape{kTokens, kTopK})};
}

// Per-channel u8 expert weight [E, ofm, k] and its f16 scale [E, ofm, 1]
void add_expert_weight(ov::OutputVector& args, size_t ofm, size_t k) {
    using ov::op::v0::Constant;
    args.push_back(Constant::create(ov::element::u8, ov::Shape{kNumExperts, ofm, k}, {1}));
    args.push_back(Constant::create(ov::element::f16, ov::Shape{kNumExperts, ofm, 1}, {0.01f}));
}

MOECompressed::Config make_geometry_config(MOE::Expert_type expert_type, size_t inter_size) {
    MOECompressed::Config config;
    config.expert_type = expert_type;
    config.activation_type = MOE::Activation_type::SWIGLU;
    config.hidden_size = kGeometryHidden;
    config.inter_size = inter_size;
    config.num_expert = kNumExperts;
    config.top_k = kTopK;
    config.group_size = std::numeric_limits<size_t>::max();  // per-channel
    config.has_zp = false;
    return config;
}

// GEMM3_SWIGLU (12 inputs, no zero points): gate and up [E, inter, hidden], down [E, hidden, inter] by default
std::shared_ptr<MOECompressed> make_gemm3_moe(const ov::PartialShape& hidden_states_shape,
                                              size_t gate_ofm = kGeometryInter,
                                              size_t up_ofm = kGeometryInter,
                                              size_t down_ofm = kGeometryHidden) {
    auto args = make_moe_data_inputs(hidden_states_shape);
    for (const auto& [ofm, k] : {std::pair{gate_ofm, kGeometryHidden},
                                 std::pair{up_ofm, kGeometryHidden},
                                 std::pair{down_ofm, kGeometryInter}}) {
        add_expert_weight(args, ofm, k);
        args.push_back(std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}));
    }
    return std::make_shared<MOECompressed>(args, make_geometry_config(MOE::Expert_type::GEMM3_SWIGLU, kGeometryInter));
}

// GEMM2_BIAS_SWIGLU_CLAMP (9 inputs, no zero points): fused gate_up [E, 2 * inter, hidden], down [E, hidden, inter]
// by default
std::shared_ptr<MOECompressed> make_gemm2_moe(const ov::PartialShape& hidden_states_shape,
                                              size_t down_ofm = kGeometryHidden) {
    auto args = make_moe_data_inputs(hidden_states_shape);
    for (const auto& [ofm, k] : {std::pair{2 * kGeometryInter, kGeometryHidden}, std::pair{down_ofm, kGeometryInter}}) {
        add_expert_weight(args, ofm, k);
        args.push_back(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{kNumExperts, 1, ofm}, {0.0f}));
    }
    return std::make_shared<MOECompressed>(
        args,
        make_geometry_config(MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP, 2 * kGeometryInter));
}

}  // namespace

// The output takes the shape of hidden_states and the kernels take the dimensions from the config, so the expert
// weights and hidden_states must match the config
TEST(MOECompressedGeometryTest, Gemm3AcceptsMatchingShapes) {
    for (const auto& hidden_states :
         {ov::PartialShape{kTokens, kGeometryHidden}, ov::PartialShape{-1, kGeometryHidden}}) {
        std::shared_ptr<MOECompressed> moe;
        OV_ASSERT_NO_THROW(moe = make_gemm3_moe(hidden_states));
        EXPECT_EQ(moe->get_output_partial_shape(0), hidden_states);
    }
}

TEST(MOECompressedGeometryTest, Gemm3RejectsDownWeightOtherThanHiddenSize) {
    const ov::PartialShape hidden_states{kTokens, kGeometryHidden};
    for (const size_t down_ofm : {kGeometryHidden * 2, kGeometryHidden / 2}) {
        OV_EXPECT_THROW(make_gemm3_moe(hidden_states, kGeometryInter, kGeometryInter, down_ofm),
                        ov::NodeValidationFailure,
                        testing::AllOf(testing::HasSubstr("GEMM3 down"), testing::HasSubstr("ofm=")));
    }
}

TEST(MOECompressedGeometryTest, Gemm3RejectsGateOrUpWeightOtherThanInterSize) {
    const ov::PartialShape hidden_states{kTokens, kGeometryHidden};
    OV_EXPECT_THROW(make_gemm3_moe(hidden_states, kGeometryHidden, kGeometryInter, kGeometryHidden),
                    ov::NodeValidationFailure,
                    testing::AllOf(testing::HasSubstr("GEMM3 gate"), testing::HasSubstr("ofm=")));
    OV_EXPECT_THROW(make_gemm3_moe(hidden_states, kGeometryInter, 1, kGeometryHidden),
                    ov::NodeValidationFailure,
                    testing::AllOf(testing::HasSubstr("GEMM3 up"), testing::HasSubstr("ofm=")));
}

TEST(MOECompressedGeometryTest, Gemm3RejectsHiddenStatesOtherThanHiddenSize) {
    // Same element count as [kTokens, kGeometryHidden]
    const ov::PartialShape hidden_states{kTokens * 2, kGeometryHidden / 2};
    OV_EXPECT_THROW(make_gemm3_moe(hidden_states),
                    ov::NodeValidationFailure,
                    testing::HasSubstr("hidden_states shape"));
}

TEST(MOECompressedGeometryTest, Gemm2AcceptsMatchingShapes) {
    for (const auto& hidden_states :
         {ov::PartialShape{kTokens, kGeometryHidden}, ov::PartialShape{-1, kGeometryHidden}}) {
        std::shared_ptr<MOECompressed> moe;
        OV_ASSERT_NO_THROW(moe = make_gemm2_moe(hidden_states));
        EXPECT_EQ(moe->get_output_partial_shape(0), hidden_states);
    }
}

TEST(MOECompressedGeometryTest, Gemm2RejectsDownWeightOtherThanHiddenSize) {
    const ov::PartialShape hidden_states{kTokens, kGeometryHidden};
    for (const size_t down_ofm : {kGeometryHidden * 2, kGeometryHidden / 2}) {
        OV_EXPECT_THROW(make_gemm2_moe(hidden_states, down_ofm),
                        ov::NodeValidationFailure,
                        testing::AllOf(testing::HasSubstr("GEMM2 down"), testing::HasSubstr("ofm=")));
    }
}

TEST(MOECompressedGeometryTest, Gemm2RejectsHiddenStatesOtherThanHiddenSize) {
    const ov::PartialShape hidden_states{kTokens * 2, kGeometryHidden / 2};
    OV_EXPECT_THROW(make_gemm2_moe(hidden_states),
                    ov::NodeValidationFailure,
                    testing::HasSubstr("hidden_states shape"));
}
