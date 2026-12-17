// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/manager.hpp"
#include "plugin/transformations/flatten_variadic_split.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

namespace {

std::shared_ptr<ov::op::v1::VariadicSplit> make_split(const ov::Output<ov::Node>& data, int64_t axis, const std::vector<int64_t>& lengths) {
    auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    auto lengths_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{lengths.size()}, lengths);
    return std::make_shared<ov::op::v1::VariadicSplit>(data, axis_const, lengths_const);
}

}  // namespace

// The horizontal FC fusion splits [q | k | v | idx]; the indexer piece is split again into its query and key.
TEST_F(TransformationTestsF, FlattenVariadicSplitMergesNestedSplit) {
    // The results of the nested split's pieces are produced by the merged split afterwards.
    disable_result_friendly_names_check();
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 22});
        auto outer = make_split(input, -1, {8, 2, 2, 10});
        auto inner = make_split(outer->output(3), 2, {8, 2});
        model = std::make_shared<ov::Model>(ov::OutputVector{outer->output(0),
                                                             outer->output(1),
                                                             outer->output(2),
                                                             inner->output(0),
                                                             inner->output(1)},
                                            ov::ParameterVector{input});
        manager.register_pass<FlattenVariadicSplit>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 22});
        auto merged = make_split(input, 2, {8, 2, 2, 8, 2});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{merged->output(0), merged->output(1), merged->output(2), merged->output(3), merged->output(4)},
                                                ov::ParameterVector{input});
    }
}

// A piece that is also read by another node cannot be replaced by the pieces of the nested split.
TEST_F(TransformationTestsF, FlattenVariadicSplitKeepsSharedPiece) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 12});
        auto outer = make_split(input, 2, {8, 4});
        auto inner = make_split(outer->output(1), 2, {3, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{outer->output(0), outer->output(1), inner->output(0), inner->output(1)},
                                            ov::ParameterVector{input});
        manager.register_pass<FlattenVariadicSplit>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 12});
        auto outer = make_split(input, 2, {8, 4});
        auto inner = make_split(outer->output(1), 2, {3, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{outer->output(0), outer->output(1), inner->output(0), inner->output(1)},
                                                ov::ParameterVector{input});
    }
}

// Splits along different axes are not nested pieces of one axis.
TEST_F(TransformationTestsF, FlattenVariadicSplitKeepsDifferentAxes) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 6, 12});
        auto outer = make_split(input, 2, {8, 4});
        auto inner = make_split(outer->output(1), 1, {2, 4});
        model = std::make_shared<ov::Model>(ov::OutputVector{outer->output(0), inner->output(0), inner->output(1)}, ov::ParameterVector{input});
        manager.register_pass<FlattenVariadicSplit>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 6, 12});
        auto outer = make_split(input, 2, {8, 4});
        auto inner = make_split(outer->output(1), 1, {2, 4});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{outer->output(0), inner->output(0), inner->output(1)}, ov::ParameterVector{input});
    }
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
