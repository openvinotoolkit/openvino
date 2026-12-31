// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "lowering_utils.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/parameter.hpp"
#include "snippets/op/convert_truncation.hpp"
#include "snippets/op/rank_normalization.hpp"
#include "snippets/op/result.hpp"
#include "snippets/op/subgraph.hpp"

namespace ov::test::snippets {

using ov::snippets::op::ConvertTruncation;
using ov::snippets::op::RankNormalization;
using ov::snippets::op::Subgraph;

// EliminateConvert is checked as a part of the data flow pipeline, since the result depends on the order of passes.
// Parameters have different ranks, so Canonicalization inserts RankNormalization after the second one.
class SnippetsEliminateConvertTests : public ::testing::Test {
protected:
    void SetUp() override {
        data0 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{2, 3, 4, 18});
        data1 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{4, 18});
    }

    // Returns the node before the first Result after the data flow transformations
    std::shared_ptr<ov::Node> get_first_output(const std::shared_ptr<ov::Node>& convert) {
        const auto add = std::make_shared<ov::op::v1::Add>(data0, convert);
        const auto body = std::make_shared<Model>(ResultVector{std::make_shared<ov::snippets::op::Result>(convert),
                                                               std::make_shared<ov::snippets::op::Result>(add)},
                                                  ParameterVector{data0, data1});
        subgraph = std::make_shared<Subgraph>(OutputVector{data0, data1}, body);
        const std::vector<ov::Node::type_info_t> custom_opset{ov::op::v0::Abs::get_type_info_static(),
                                                              RankNormalization::get_type_info_static(),
                                                              ConvertTruncation::get_type_info_static()};
        subgraph->set_generator(std::make_shared<DummyGenerator>(std::make_shared<DummyTargetMachine>(custom_opset)));
        subgraph->data_flow_transformations({{{2, 3, 4, 18}, {0, 1, 2, 3}}, {{4, 18}, {0, 1}}},
                                            {element::f32, element::f32},
                                            {element::f32, element::f32});
        return subgraph->body_ptr()->get_results()[0]->get_input_node_shared_ptr(0);
    }

    std::shared_ptr<ov::op::v0::Parameter> data0, data1;
    std::shared_ptr<Subgraph> subgraph;
};

TEST_F(SnippetsEliminateConvertTests, KeepBetweenParameterAndResult) {
    const auto output = get_first_output(std::make_shared<ConvertTruncation>(data1, element::f32));
    ASSERT_TRUE(ov::is_type<ConvertTruncation>(output)) << output->get_type_name();
    ASSERT_TRUE(ov::is_type<RankNormalization>(output->get_input_node_shared_ptr(0)));
}

TEST_F(SnippetsEliminateConvertTests, KeepOneOfSeveralBetweenParameterAndResult) {
    const auto convert = std::make_shared<ConvertTruncation>(data1, element::f32);
    const auto output = get_first_output(std::make_shared<ConvertTruncation>(convert, element::f32));
    ASSERT_TRUE(ov::is_type<ConvertTruncation>(output)) << output->get_type_name();
    ASSERT_TRUE(ov::is_type<RankNormalization>(output->get_input_node_shared_ptr(0)));
}

TEST_F(SnippetsEliminateConvertTests, RemoveAfterCalculation) {
    const auto abs = std::make_shared<ov::op::v0::Abs>(data1);
    const auto output = get_first_output(std::make_shared<ConvertTruncation>(abs, element::f32));
    ASSERT_TRUE(ov::is_type<ov::op::v0::Abs>(output)) << output->get_type_name();
}

}  // namespace ov::test::snippets
