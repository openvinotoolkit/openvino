// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/keep_moe_3gemm_const_precision.hpp"

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace {

using ov::op::internal::MOECompressed;

constexpr size_t num_experts = 2;
constexpr size_t hidden_size = 64;
constexpr size_t inter_size = 32;
constexpr size_t group_size = 32;

// An element::dynamic zero-point type builds the symmetric placeholder (has_zp=false). A shared expert of
// shared_weight_type, with zero points of that type, is added unless it is element::dynamic; mark_shared marks its
// weights and zero points. gateless builds the empty gate inputs of GEMM2_ACT.
std::shared_ptr<ov::Model> make_moe_model(ov::element::Type weight_type,
                                          ov::element::Type zp_type,
                                          bool mark_weights = false,
                                          bool mark_zero_points = false,
                                          ov::element::Type shared_weight_type = ov::element::dynamic,
                                          bool mark_shared = false,
                                          bool gateless = false) {
    const bool has_zp = zp_type != ov::element::dynamic;
    const bool has_shared = shared_weight_type != ov::element::dynamic;
    auto hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, hidden_size});
    auto routing_weights = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 1});
    auto topk_indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{4, 1});

    ov::OutputVector args{hidden_states, routing_weights, topk_indices};
    // {ofm, K} of gate, up and down.
    std::vector<std::pair<size_t, size_t>> gemms{{inter_size, hidden_size}, {inter_size, hidden_size}, {hidden_size, inter_size}};
    if (gateless) {
        gemms.erase(gemms.begin());
        for (size_t i = 0; i < 3; ++i) {
            args.push_back(ov::op::v0::Constant::create(ov::element::dynamic, ov::Shape{0}, {}));
        }
    }
    for (const auto& [ofm, k] : gemms) {
        const size_t groups = k / group_size;
        auto weights = ov::op::v0::Constant::create(weight_type, ov::Shape{num_experts, ofm, groups, group_size}, {1});
        auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{num_experts, ofm, groups}, {0.01f});
        auto zp = has_zp ? ov::op::v0::Constant::create(zp_type, ov::Shape{num_experts, ofm, groups}, {1})
                         : ov::op::v0::Constant::create(ov::element::dynamic, ov::Shape{0}, {});
        if (mark_weights) {
            ov::enable_keep_const_precision(weights);
        }
        if (mark_zero_points) {
            ov::enable_keep_const_precision(zp);
        }
        args.insert(args.end(), {weights, scale, zp});
    }
    if (has_shared) {
        for (const auto& [ofm, k] : {std::pair{inter_size, hidden_size}, std::pair{inter_size, hidden_size}, std::pair{hidden_size, inter_size}}) {
            const size_t groups = k / group_size;
            auto weights = ov::op::v0::Constant::create(shared_weight_type, ov::Shape{1, ofm, groups, group_size}, {1});
            auto zp = ov::op::v0::Constant::create(shared_weight_type, ov::Shape{1, ofm, groups, 1}, {1});
            if (mark_shared) {
                ov::enable_keep_const_precision(weights);
                ov::enable_keep_const_precision(zp);
            }
            args.insert(args.end(), {weights, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, ofm, groups, 1}, {0.01F}), zp});
        }
        args.push_back(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{hidden_size}, {0.01F}));
    }

    MOECompressed::Config config;
    config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
    if (gateless) {
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM2_ACT;
        config.activation_type = ov::op::internal::MOE::Activation_type::RELU_SQUARED;
    }
    config.hidden_size = hidden_size;
    config.inter_size = inter_size;
    config.num_expert = num_experts;
    config.num_shared_expert = has_shared ? 1 : 0;
    config.group_size = group_size;
    config.top_k = 1;
    config.has_zp = has_zp || has_shared;
    config.out_type = ov::element::f16;
    auto moe = std::make_shared<MOECompressed>(args, config);
    return std::make_shared<ov::Model>(moe->outputs(), ov::ParameterVector{hidden_states, routing_weights, topk_indices});
}

std::shared_ptr<ov::Node> moe_input(const std::shared_ptr<ov::Model>& model, size_t index) {
    return model->get_results().at(0)->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(index);
}

// Routed weight and zero point types, and the type of a shared expert's weights and zero points (element::dynamic: none,
// as the zero point type for a symmetric placeholder). The GPU ConvertPrecision converts i4/u4 constants to 8 bits, so
// exactly the 4-bit ones are marked.
struct KeepPrecisionCase {
    std::string name;
    ov::element::Type weights;
    ov::element::Type zero_points;
    ov::element::Type shared = ov::element::dynamic;
    bool gateless = false;
};

bool is_4bit(ov::element::Type type) {
    return type == ov::element::u4 || type == ov::element::i4;
}

std::shared_ptr<ov::Model> make_moe_model(const KeepPrecisionCase& c, bool marked) {
    return make_moe_model(c.weights,
                          c.zero_points,
                          marked && is_4bit(c.weights),
                          marked && is_4bit(c.zero_points),
                          c.shared,
                          marked && is_4bit(c.shared),
                          c.gateless);
}

std::string case_name(const testing::TestParamInfo<KeepPrecisionCase>& info) {
    return info.param.name;
}

// The fixture catches a missing mark but not an extra one, so Constants that must stay unmarked are checked by
// KeepMOE3GemmConstPrecisionUnmarkedTest.
class KeepMOE3GemmConstPrecisionTest : public testing::WithParamInterface<KeepPrecisionCase>, public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        model = make_moe_model(GetParam(), false);
        model_ref = make_moe_model(GetParam(), true);
        manager.register_pass<KeepMOE3GemmConstPrecision>();
    }
};

class KeepMOE3GemmConstPrecisionUnmarkedTest : public testing::TestWithParam<KeepPrecisionCase> {};

}  // namespace

TEST_P(KeepMOE3GemmConstPrecisionTest, Marked) {}

TEST_P(KeepMOE3GemmConstPrecisionUnmarkedTest, Unmarked) {
    const auto& c = GetParam();
    const auto model = make_moe_model(c, false);
    ov::pass::Manager manager;
    manager.register_pass<KeepMOE3GemmConstPrecision>();
    manager.run_passes(model);

    // MOECompressed GEMM3 inputs: routed gate/up/down weights at 3/6/9 and zero points at 5/8/11, the shared expert's at
    // 12/15/18 and 14/17/20.
    const auto expect_unmarked_if_not_4bit = [&](ov::element::Type type, const std::vector<size_t>& inputs) {
        if (is_4bit(type)) {
            return;
        }
        for (const auto index : inputs) {
            EXPECT_FALSE(ov::is_keep_const_precision(moe_input(model, index))) << "MOECompressed input " << index;
        }
    };
    if (c.gateless) {
        expect_unmarked_if_not_4bit(ov::element::dynamic, {3, 5});
    }
    expect_unmarked_if_not_4bit(c.weights, {3, 6, 9});
    expect_unmarked_if_not_4bit(c.zero_points, {5, 8, 11});
    if (c.shared != ov::element::dynamic) {
        expect_unmarked_if_not_4bit(c.shared, {12, 15, 18, 14, 17, 20});
    }
}

const std::vector<KeepPrecisionCase> keep_precision_cases{
    // GGUF Q4_1/Q4_K import: u4 weights with u8 zero points
    {"U4WeightsWithU8ZeroPoints", ov::element::u4, ov::element::u8},
    {"U4WeightsWithU4ZeroPoints", ov::element::u4, ov::element::u4},
    {"SymmetricI4Weights", ov::element::i4, ov::element::dynamic},
    {"U8Weights", ov::element::u8, ov::element::u8},
    {"U3Weights", ov::element::u3, ov::element::u8},
    // The routed and the shared experts are marked independently
    {"I4WeightsWithU8SharedExpert", ov::element::i4, ov::element::dynamic, ov::element::u8},
    {"U4SharedExpertNextToU8Weights", ov::element::u8, ov::element::u8, ov::element::u4},
    {"U4SharedExpertNextToU3Weights", ov::element::u3, ov::element::u8, ov::element::u4},
    // GEMM2_ACT: the empty gate inputs stay unmarked
    {"GatelessU4WeightsWithU4ZeroPoints", ov::element::u4, ov::element::u4, ov::element::dynamic, true},
};

INSTANTIATE_TEST_SUITE_P(KeepMOE3GemmConstPrecision, KeepMOE3GemmConstPrecisionTest, testing::ValuesIn(keep_precision_cases), case_name);
INSTANTIATE_TEST_SUITE_P(KeepMOE3GemmConstPrecision, KeepMOE3GemmConstPrecisionUnmarkedTest, testing::ValuesIn(keep_precision_cases), case_name);
