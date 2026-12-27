// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/type_prop.hpp"
#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_compressor.hpp"
#include "openvino/op/dsv4_indexer.hpp"
#include "openvino/op/parameter.hpp"

using namespace ov;
using op::internal::DSV4Attention;
using op::internal::DSV4AttentionConfig;
using op::internal::DSV4Compressor;
using op::internal::DSV4Indexer;
using op::internal::DSV4IndexerConfig;
using op::internal::PagedDSV4Attention;
using op::internal::PagedDSV4Compressor;
using op::internal::PagedDSV4Indexer;

namespace {

std::shared_ptr<op::v0::Parameter> param(element::Type type, PartialShape shape) {
    return std::make_shared<op::v0::Parameter>(type, std::move(shape));
}

OutputVector paging() {
    return {param(element::i32, {-1}), param(element::i32, {-1}), param(element::i32, {-1}), param(element::i32, {-1})};
}

}  // namespace

TEST(type_prop, dsv4_compressor_pools_complete_blocks) {
    const auto op = std::make_shared<DSV4Compressor>(OutputVector{param(element::f32, {1, 5, 8}),
                                                                  param(element::f32, {1, 5, 8}),
                                                                  param(element::i32, {1, 5}),
                                                                  param(element::f32, {1, 1, 16})},
                                                     2);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 3, 8}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{1, 3}));
    EXPECT_EQ(op->get_output_element_type(1), element::i32);
    EXPECT_EQ(op->get_output_partial_shape(2), (PartialShape{1, 0, 16}));
}

TEST(type_prop, dsv4_compressor_rejects_ratio_below_two) {
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSV4Compressor>(OutputVector{param(element::f32, {1, 5, 8}),
                                                                                param(element::f32, {1, 5, 8}),
                                                                                param(element::i32, {1, 5}),
                                                                                param(element::f32, {1, 0, 16})},
                                                                   1),
                    NodeValidationFailure,
                    testing::HasSubstr("ratio must be at least 2"));
}

TEST(type_prop, paged_dsv4_compressor_has_dynamic_rows) {
    OutputVector inputs{param(element::f32, {-1, 8}), param(element::f32, {-1, 8})};
    const auto pages = paging();
    inputs.insert(inputs.end(), pages.begin(), pages.end());
    inputs.push_back(param(element::f32, {-1, 1, 32, 16}));
    const auto op = std::make_shared<PagedDSV4Compressor>(inputs, 2);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{-1, 8}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{-1}));
}

TEST(type_prop, dsv4_indexer_select_mode_returns_candidates) {
    DSV4IndexerConfig config;
    config.key_offset = 16;
    config.top_k = 4;
    config.candidate_mode = DSV4IndexerConfig::CandidateMode::select;
    config.candidate_block = 8;
    config.candidate_top_k = 3;
    const auto op = std::make_shared<DSV4Indexer>(OutputVector{param(element::f32, {1, 6, 2, 8}),
                                                               param(element::f32, {1, 6, 2}),
                                                               param(element::f16, {1, -1, 24}),
                                                               param(element::i32, {1, 6})},
                                                  config);
    ASSERT_EQ(op->get_output_size(), 2);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 6, 4}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{1, 6, 3}));
}

TEST(type_prop, dsv4_indexer_rejects_keys_outside_rows) {
    DSV4IndexerConfig config;
    config.key_offset = 20;
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSV4Indexer>(OutputVector{param(element::f32, {1, 6, 2, 8}),
                                                                             param(element::f32, {1, 6, 2}),
                                                                             param(element::f16, {1, -1, 24}),
                                                                             param(element::i32, {1, 6})},
                                                                config),
                    NodeValidationFailure,
                    testing::HasSubstr("index keys exceed"));
}

TEST(type_prop, paged_dsv4_indexer_restrict_mode) {
    DSV4IndexerConfig config;
    config.top_k = 4;
    config.candidate_mode = DSV4IndexerConfig::CandidateMode::restrict;
    config.candidate_top_k = 3;
    OutputVector inputs{param(element::f32, {-1, 2, 8}), param(element::f32, {-1, 2})};
    const auto pages = paging();
    inputs.insert(inputs.end(), pages.begin(), pages.end());
    inputs.push_back(param(element::f16, {-1, 1, 32, 24}));
    inputs.push_back(param(element::f16, {-1, 24}));
    inputs.push_back(param(element::i32, {-1, 3}));
    const auto op = std::make_shared<PagedDSV4Indexer>(inputs, config);
    EXPECT_EQ(op->get_output_size(), 1);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{-1, 4}));
}

TEST(type_prop, dsv4_attention_grows_raw_cache) {
    DSV4AttentionConfig config{0.125f, 4, 2};
    const auto op = std::make_shared<DSV4Attention>(OutputVector{param(element::f32, {1, 3, 4, 8}),
                                                                 param(element::f32, {1, 3, 8}),
                                                                 param(element::f16, {1, 5, 8}),
                                                                 param(element::f16, {1, -1, 24}),
                                                                 param(element::i32, {1, 3, 2}),
                                                                 param(element::f32, {4}),
                                                                 param(element::i32, {1, 3})},
                                                    config);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 3, 4, 8}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{1, 8, 8}));
    EXPECT_EQ(op->get_output_element_type(1), element::f16);
}

TEST(type_prop, paged_dsv4_attention_output_follows_query) {
    DSV4AttentionConfig config{0.125f, 4, 1};
    OutputVector inputs{param(element::f32, {-1, 4, 8}), param(element::f32, {-1, 8})};
    const auto pages = paging();
    inputs.insert(inputs.end(), pages.begin(), pages.end());
    inputs.push_back(param(element::f16, {-1, 1, 32, 8}));
    inputs.push_back(param(element::f16, {-1, 1, 32, 24}));
    inputs.push_back(param(element::f16, {-1, 24}));
    inputs.push_back(param(element::i32, {-1, 2}));
    inputs.push_back(param(element::f32, {4}));
    const auto op = std::make_shared<PagedDSV4Attention>(inputs, config);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{-1, 4, 8}));
}
