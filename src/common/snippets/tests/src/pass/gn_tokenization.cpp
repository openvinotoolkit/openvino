// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <pass/gn_tokenization.hpp>
#include "snippets/pass/gn_tokenization.hpp"
#include "snippets/pass/collapse_subgraph.hpp"
#include "snippets/pass/tokenization.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "utils.hpp"
#include "common_test_utils/common_utils.hpp"

namespace ov {
namespace test {
namespace snippets {

std::string TokenizeGNSnippetsTests::getTestCaseName(testing::TestParamInfo<GroupNormalizationParams> obj) {
    const auto& [input_shape, num_group, eps, residual] = obj.param;
    std::ostringstream result;
    result << "IS=" << ov::test::utils::partialShape2str({input_shape}) << "_";
    result << "num_group=" << num_group << "_";
    result << "eps=" << eps << "_";
    result << "residual=" << residual;
    return result.str();
}

void TokenizeGNSnippetsTests::SetUp() {
    TransformationTestsF::SetUp();

    const auto& [data_shape, num_group, eps, residual] = this->GetParam();
    OPENVINO_ASSERT(data_shape.size() >= 2, "First input rank for group normalization op should be greater than 1");
    PartialShape scaleShiftShape = PartialShape{data_shape[1]};
    std::vector<PartialShape> input_shapes = { data_shape, scaleShiftShape, scaleShiftShape};
    snippets_model = std::make_shared<GroupNormalizationFunction>(input_shapes, num_group, eps, residual);
    manager.register_pass<ov::snippets::pass::EnumerateNodes>();
    auto tokenization_passes = manager.register_pass<ov::pass::GraphRewrite>();
    tokenization_passes->add_matcher<ov::snippets::pass::TokenizeGNSnippets>();
    tokenization_passes->add_matcher<ov::snippets::pass::TokenizeSnippets>(get_default_tokenization_config());
}

TEST_P(TokenizeGNSnippetsTests, smoke_TokenizeGNSnippets) {
    model = snippets_model->getOriginal();
    model_ref = snippets_model->getReference();
}

namespace TokenizeGNSnippetsTestsInstantiation {

static const std::vector<ov::PartialShape> input_shapes{{3, 10},
                                                        {3, 10, 1},
                                                        {3, 10, 2, 2},
                                                        {1, 20, 2, 2, 3},
                                                        {1, 20, 2, 2, 3, 3}};

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_GNTokenize,
                         TokenizeGNSnippetsTests,
                         ::testing::Combine(::testing::ValuesIn(input_shapes),
                                            ::testing::Values(5),
                                            ::testing::Values(0.0001),
                                            ::testing::Values(false, true)),
                         TokenizeGNSnippetsTests::getTestCaseName);

}  // namespace TokenizeGNSnippetsTestsInstantiation
}  // namespace snippets
}  // namespace test
}  // namespace ov
