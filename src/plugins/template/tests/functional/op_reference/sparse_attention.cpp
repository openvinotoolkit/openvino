// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "openvino/op/sparse_attention.hpp"

#include <gtest/gtest.h>

#include <cmath>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"
#include "openvino/openvino.hpp"

namespace {
using ov::op::v0::Constant;
std::vector<float> run_attention(bool causal,
                                 int64_t count = 1,
                                 bool half = false,
                                 bool sink = false,
                                 int32_t valid_length = 2) {
    auto type = half ? ov::element::f16 : ov::element::f32;
    auto q = Constant::create(type, ov::Shape{1, 1, 2, 1}, std::vector<float>{0, 0});
    auto k = Constant::create(type, ov::Shape{1, 1, 2, 1}, std::vector<float>{0, 0});
    auto v = Constant::create(type, ov::Shape{1, 1, 2, 1}, std::vector<float>{1, 3});
    auto ids = Constant::create(ov::element::i32, ov::Shape{1, 1, 2, 1}, std::vector<int32_t>{0, 0});
    auto counts = Constant::create(ov::element::i64, ov::Shape{1, 1, 2}, std::vector<int64_t>{count, count});
    ov::OutputVector inputs{q, k, v, ids, counts};
    inputs.push_back(Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{valid_length}));
    if (sink) {
        inputs.push_back(Constant::create(type, ov::Shape{}, std::vector<float>{1}));
        inputs.push_back(Constant::create(ov::element::f32, ov::Shape{1}, std::vector<float>{0.12345f}));
    }
    auto op = std::make_shared<ov::op::v17::SparseAttention>(inputs, 2, 1, causal);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{});
    auto core = ov::test::utils::create_core("TEMPLATE");
    auto request = core.compile_model(model, "TEMPLATE").create_infer_request();
    request.infer();
    auto out = request.get_output_tensor();
    if (half) {
        const auto* data = out.data<const ov::float16>();
        return {float(data[0]), float(data[1])};
    }
    const auto* data = out.data<const float>();
    return {data[0], data[1]};
}
TEST(SparseAttentionTemplate, NoncausalSelectedBlockIncludesFutureKeys) {
    EXPECT_EQ(run_attention(false), (std::vector<float>{2, 2}));
}
TEST(SparseAttentionTemplate, CausalSelectedBlockClipsAtQuery) {
    EXPECT_EQ(run_attention(true), (std::vector<float>{1, 2}));
}
TEST(SparseAttentionTemplate, RejectsInvalidCountsBeforeNarrowing) {
    for (int64_t count : {int64_t{-1}, int64_t{2}, int64_t{1} << 32}) {
        try {
            run_attention(false, count);
            FAIL() << "Invalid block count was accepted";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("block_count"), std::string::npos);
        }
    }
}
TEST(SparseAttentionTemplate, HalfActivationsWithFloatSinks) {
    auto out = run_attention(false, 1, true, true);
    const float expected = 4 / (2 + std::exp(0.12345f));
    EXPECT_NEAR(out[0], expected, 0.001);
    EXPECT_NEAR(out[1], expected, 0.001);
}
TEST(SparseAttentionTemplate, LeftPaddingUsesLogicalKeyPositions) {
    EXPECT_EQ(run_attention(false, 1, false, false, 1), (std::vector<float>{3, 3}));
}
TEST(SparseAttentionTemplate, IndexerTiesPreferLowerBlockAndPadUnusedSlots) {
    auto q = Constant::create(ov::element::f32, ov::Shape{1, 1, 2, 1}, std::vector<float>{0, 0});
    auto k = Constant::create(ov::element::f32, ov::Shape{1, 2, 1}, std::vector<float>{0, 0});
    auto length = Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{2});
    auto op = std::make_shared<ov::op::v17::SparseAttentionIndexer>(q, k, length, 1, 2);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op->output(0), op->output(1)}, ov::ParameterVector{});
    auto core = ov::test::utils::create_core("TEMPLATE");
    auto request = core.compile_model(model, "TEMPLATE").create_infer_request();
    request.infer();
    auto indices = request.get_output_tensor(0);
    auto counts = request.get_output_tensor(1);
    EXPECT_EQ((std::vector<int32_t>(indices.data<const int32_t>(), indices.data<const int32_t>() + 4)),
              (std::vector<int32_t>{0, -1, 0, 1}));
    EXPECT_EQ((std::vector<int32_t>(counts.data<const int32_t>(), counts.data<const int32_t>() + 2)),
              (std::vector<int32_t>{1, 2}));
}
}  // namespace
