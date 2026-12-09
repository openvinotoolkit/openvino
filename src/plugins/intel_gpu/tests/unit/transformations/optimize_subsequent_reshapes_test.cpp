// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <limits>
#include <string>
#include <memory>

#include "openvino/pass/manager.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/core/coordinate_diff.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"

#include <plugin/transformations/optimize_subsequent_reshapes.hpp>
#include <transformations/init_node_info.hpp>
#include <transformations/utils/utils.hpp>

#include "common_test_utils/ov_test_utils.hpp"

using namespace testing;
using namespace ov::intel_gpu;

TEST_F(TransformationTestsF, OptimizeSubsequentReshapes1) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ -1, 1, 4096 });
        auto first_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ 0, 0, 32, 128 });
        auto first_reshape = std::make_shared<ov::op::v1::Reshape>(input, first_reshape_pattern, true);

        auto second_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{ 0, -1 });
        auto second_reshape = std::make_shared<ov::op::v1::Reshape>(first_reshape, second_reshape_pattern, true);
        auto result = std::make_shared<ov::op::v0::Result>(second_reshape);

        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
        manager.register_pass<OptimizeSubsequentReshapes>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ -1, 1, 4096 });
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{ -1, 4096 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(reshape);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, OptimizeSubsequentReshapes2) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ -1, 1, 4096 });
        auto first_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ 0, 0, 32, 128 });
        auto first_reshape = std::make_shared<ov::op::v1::Reshape>(input, first_reshape_pattern, true);

        auto second_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ 0, 32, 1, 0 });
        auto second_reshape = std::make_shared<ov::op::v1::Reshape>(first_reshape, second_reshape_pattern, true);
        auto result = std::make_shared<ov::op::v0::Result>(second_reshape);

        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
        manager.register_pass<OptimizeSubsequentReshapes>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ -1, 1, 4096 });
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ -1, 32, 1, 128 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(reshape);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, OptimizeSubsequentReshapes3) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ -1, 32, 1, 128 });
        auto first_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ 0, 1, 32, 0 });
        auto first_reshape = std::make_shared<ov::op::v1::Reshape>(input, first_reshape_pattern, true);

        auto second_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{ 0, -1 });
        auto second_reshape = std::make_shared<ov::op::v1::Reshape>(first_reshape, second_reshape_pattern, true);
        auto result = std::make_shared<ov::op::v0::Result>(second_reshape);

        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
        manager.register_pass<OptimizeSubsequentReshapes>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ -1, 32, 1, 128 });
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{ -1, 4096 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(reshape);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, OptimizeSubsequentReshapes4) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ 1, -1, 256 });
        auto first_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ 0, 0, 2, 128 });
        auto first_reshape = std::make_shared<ov::op::v1::Reshape>(input, first_reshape_pattern, true);

        auto second_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{ -1, 256 });
        auto second_reshape = std::make_shared<ov::op::v1::Reshape>(first_reshape, second_reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(second_reshape);

        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
        manager.register_pass<OptimizeSubsequentReshapes>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ 1, -1, 256 });
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{ -1, 256 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(reshape);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, OptimizeSubsequentReshapes5) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ 1, 256, -1 });
        auto first_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ 0, 64, 4, -1 });
        auto first_reshape = std::make_shared<ov::op::v1::Reshape>(input, first_reshape_pattern, true);

        auto second_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ -1, 32, 2, 4 });
        auto second_reshape = std::make_shared<ov::op::v1::Reshape>(first_reshape, second_reshape_pattern, true);
        auto result = std::make_shared<ov::op::v0::Result>(second_reshape);

        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
        manager.register_pass<OptimizeSubsequentReshapes>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{ 1, 256, -1 });
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{ -1, 32, 2, 4 });
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(reshape);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, OptimizeSubsequentReshapes_DynamicConcatPattern) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 4096});
        auto first_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{0, 1, -1, 256});
        auto first_reshape = std::make_shared<ov::op::v1::Reshape>(input, first_reshape_pattern, true);

        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(first_reshape, ov::element::i32);
        auto gather_idx = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{0, 1});
        auto gather_axis = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{0});
        auto prefix_dims = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx, gather_axis);
        auto minus_one = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{-1});
        auto second_reshape_pattern = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix_dims, minus_one}, 0);
        auto second_reshape = std::make_shared<ov::op::v1::Reshape>(first_reshape, second_reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(second_reshape);

        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
        manager.register_pass<OptimizeSubsequentReshapes>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 4096});
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{-1, 1, 4096});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_pattern, false);
        auto result = std::make_shared<ov::op::v0::Result>(reshape);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, OptimizeSubsequentReshapes_DynamicConcatExternalSymbol) {
    auto seq_symbol = std::make_shared<ov::Symbol>();
    ov::Dimension seq_dim = ov::Dimension::dynamic();
    seq_dim.set_symbol(seq_symbol);
    ov::Dimension aux_dyn = ov::Dimension::dynamic();
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{seq_dim, 4096});
        auto aux = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{seq_dim, 1, aux_dyn});
        auto first_reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{0, 1, -1, 256});
        auto first_reshape = std::make_shared<ov::op::v1::Reshape>(input, first_reshape_pattern, true);

        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(aux, ov::element::i32);
        auto gather_idx = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{0, 1});
        auto gather_axis = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{0});
        auto prefix_dims = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx, gather_axis);
        auto minus_one = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{-1});
        auto second_reshape_pattern = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix_dims, minus_one}, 0);
        auto second_reshape = std::make_shared<ov::op::v1::Reshape>(first_reshape, second_reshape_pattern, false);
        auto result0 = std::make_shared<ov::op::v0::Result>(second_reshape);
        auto result1 = std::make_shared<ov::op::v0::Result>(aux);

        model = std::make_shared<ov::Model>(ov::OutputVector{result0, result1}, ov::ParameterVector{input, aux});
        manager.register_pass<OptimizeSubsequentReshapes>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{seq_dim, 4096});
        auto aux = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{seq_dim, 1, aux_dyn});
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{-1, 1, 4096});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, reshape_pattern, false);
        auto result0 = std::make_shared<ov::op::v0::Result>(reshape);
        auto result1 = std::make_shared<ov::op::v0::Result>(aux);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result0, result1}, ov::ParameterVector{input, aux});
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}
