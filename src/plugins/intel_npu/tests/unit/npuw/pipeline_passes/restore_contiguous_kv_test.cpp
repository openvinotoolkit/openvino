// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/restore_contiguous_kv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "openvino/op/ops.hpp"
#include "openvino/openvino.hpp"

namespace {

using ov::element::i64;

std::shared_ptr<ov::op::v0::Constant> scalar(int64_t value, ov::Shape shape = {1}) {
    return ov::op::v0::Constant::create(i64, shape, {value});
}

// Mirrors the exported graph: distance from KV slot indices, window mask and trimmed present.
std::shared_ptr<ov::Model> make_model(int64_t window, int64_t kept, bool with_window_mask = true) {
    const auto past = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, -1, 4});
    const auto keys = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, -1, 4});
    const auto position_ids = std::make_shared<ov::op::v0::Parameter>(i64, ov::PartialShape{1, -1});
    past->set_friendly_name("past");
    keys->set_friendly_name("keys");
    position_ids->set_friendly_name("position_ids");
    const auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, keys}, 2);

    const auto shape = std::make_shared<ov::op::v3::ShapeOf>(concat, i64);
    const auto bl = std::make_shared<ov::op::v8::Gather>(shape,
                                                         ov::op::v0::Constant::create(i64, ov::Shape{2}, {0, 2}),
                                                         scalar(0, {}));
    const auto ones = std::make_shared<ov::op::v3::Broadcast>(scalar(1, {}), bl);
    const auto flip = [](const ov::Output<ov::Node>& value) {
        return std::make_shared<ov::op::v8::Slice>(value,
                                                   scalar(-1),
                                                   scalar(std::numeric_limits<int64_t>::min()),
                                                   scalar(-1),
                                                   scalar(1));
    };
    const auto cumsum = std::make_shared<ov::op::v0::CumSum>(flip(ones), scalar(1, {}));
    const auto reversed = std::make_shared<ov::op::v1::Add>(flip(cumsum), scalar(-1, {1, 1}));

    const auto query = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, scalar(2, {}));
    const auto last = std::make_shared<ov::op::v8::Slice>(position_ids,
                                                          scalar(-1),
                                                          scalar(std::numeric_limits<int64_t>::max()),
                                                          scalar(1),
                                                          scalar(1));
    const auto offset =
        std::make_shared<ov::op::v1::Subtract>(query, std::make_shared<ov::op::v0::Unsqueeze>(last, scalar(2, {})));
    const auto distance =
        std::make_shared<ov::op::v1::Add>(offset, std::make_shared<ov::op::v0::Unsqueeze>(reversed, scalar(1, {})));

    ov::Output<ov::Node> observed = distance;
    if (with_window_mask) {
        // Keep both the distance and the mask observable
        const auto mask = std::make_shared<ov::op::v1::Less>(distance, scalar(window, {1, 1, 1}));
        observed =
            std::make_shared<ov::op::v1::Add>(distance, std::make_shared<ov::op::v0::Convert>(mask, i64)->output(0));
    }
    const auto present = std::make_shared<ov::op::v8::Slice>(concat,
                                                             scalar(-kept),
                                                             scalar(std::numeric_limits<int64_t>::max()),
                                                             scalar(1),
                                                             scalar(2));
    present->output(0).set_names({"present"});
    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(present), std::make_shared<ov::op::v0::Result>(observed)},
        ov::ParameterVector{past, keys, position_ids});
}

// Returns the second output for the given KV length and current-token positions.
std::vector<int64_t> evaluate_distance(const std::shared_ptr<ov::Model>& model,
                                       size_t past_size,
                                       const std::vector<int64_t>& positions) {
    const size_t tokens = positions.size();
    // Reshape so that an empty past has a defined shape for every backend
    const auto static_model = model->clone();
    static_model->reshape({{0, ov::PartialShape{1, 2, static_cast<int64_t>(past_size), 4}},
                           {1, ov::PartialShape{1, 2, static_cast<int64_t>(tokens), 4}},
                           {2, ov::PartialShape{1, static_cast<int64_t>(tokens)}}});
    ov::Core core;
    auto request = core.compile_model(static_model, "CPU").create_infer_request();

    ov::Tensor past(ov::element::f32, {1, 2, past_size, 4});
    ov::Tensor keys(ov::element::f32, {1, 2, tokens, 4});
    std::fill_n(past.data<float>(), past.get_size(), 0.f);
    std::fill_n(keys.data<float>(), keys.get_size(), 0.f);
    ov::Tensor position_ids(i64, {1, tokens});
    std::copy(positions.begin(), positions.end(), position_ids.data<int64_t>());

    request.set_input_tensor(0, past);
    request.set_input_tensor(1, keys);
    request.set_input_tensor(2, position_ids);
    request.infer();
    const auto output = request.get_output_tensor(1);
    const auto* data = output.data<int64_t>();
    return {data, data + output.get_size()};
}

// With `history` tokens left-aligned in `past_size` slots, every valid slot must see the same
// distance as in the original graph run on a contiguous cache.
void check_gapped_layout(size_t history, size_t past_size, const std::vector<int64_t>& positions) {
    constexpr int64_t window = 8;
    const auto original = make_model(window, window - 1);
    const auto rewritten = make_model(window, window - 1);
    ov::npuw::RestoreContiguousKV pass;
    ASSERT_TRUE(pass.run_on_model(rewritten));

    const size_t tokens = positions.size();
    const auto expected = evaluate_distance(original, history, positions);
    const auto actual = evaluate_distance(rewritten, past_size, positions);
    for (size_t q = 0; q < tokens; ++q) {
        const auto* want = expected.data() + q * (history + tokens);
        const auto* got = actual.data() + q * (past_size + tokens);
        for (size_t k = 0; k < history; ++k) {
            EXPECT_EQ(got[k], want[k]) << "query " << q << " past slot " << k;
        }
        for (size_t k = 0; k < tokens; ++k) {
            EXPECT_EQ(got[past_size + k], want[history + k]) << "query " << q << " current slot " << k;
        }
    }
}

TEST(RestoreContiguousKVTest, DecodeStepWithUnusedSlots) {
    check_gapped_layout(5, 30, {5});
}

TEST(RestoreContiguousKVTest, ChunkAfterPartiallyFilledCache) {
    check_gapped_layout(6, 16, {6, 7, 8, 9});
}

TEST(RestoreContiguousKVTest, PromptWithoutPast) {
    check_gapped_layout(0, 0, {0, 1, 2, 3});
}

TEST(RestoreContiguousKVTest, RemovesTrimCoveredByMask) {
    const auto model = make_model(8, 7);
    ov::npuw::RestoreContiguousKV pass;
    ASSERT_TRUE(pass.run_on_model(model));
    EXPECT_EQ(pass.rewritten_distances(), 1u);
    // The NPU computes integer [1, N] GatherElements wrongly, so the rewrite must not introduce one
    for (const auto& node : model->get_ops()) {
        EXPECT_STRNE(node->get_type_name(), "GatherElements");
    }
    EXPECT_EQ(pass.removed_trims(), 1u);
    const auto present = model->get_results()[0];
    EXPECT_TRUE(ov::is_type<ov::op::v0::Concat>(present->input_value(0).get_node()));
    EXPECT_EQ(present->input_value(0).get_names().count("present"), 1u);
}

TEST(RestoreContiguousKVTest, KeepsTrimNotCoveredByMask) {
    for (const auto& model : {make_model(8, 5), make_model(8, 7, false)}) {
        ov::npuw::RestoreContiguousKV pass;
        ASSERT_TRUE(pass.run_on_model(model));
        EXPECT_EQ(pass.removed_trims(), 0u);
        EXPECT_TRUE(ov::is_type<ov::op::v8::Slice>(model->get_results()[0]->input_value(0).get_node()));
    }
}

TEST(RestoreContiguousKVTest, IgnoresModelWithoutSlotDistance) {
    const auto data = std::make_shared<ov::op::v0::Parameter>(i64, ov::PartialShape{1, 4});
    const auto sum = std::make_shared<ov::op::v1::Add>(data, scalar(1, {1, 1}));
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sum)},
                                                   ov::ParameterVector{data});
    ov::npuw::RestoreContiguousKV pass;
    EXPECT_FALSE(pass.run_on_model(model));
}

}  // namespace
