// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/batch_to_space_fusion.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <queue>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/batch_to_space.hpp"
#include "openvino/op/depth_to_space.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/opsets/opset6_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;

TEST_F(TransformationTestsF, BatchToSpaceFusionTranspose) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 2, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {3, 3, -1, 2}),
                                                   std::vector<int64_t>{0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0});
        auto trans_after =
            std::make_shared<opset6::Transpose>(slice, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
        manager.register_pass<ov::pass::BatchToSpaceFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto batch_to_space =
            std::make_shared<opset6::BatchToSpace>(data,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 2, 2}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 2, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 14}));
        model_ref = std::make_shared<Model>(OutputVector{batch_to_space}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, BatchToSpaceFusionReshape) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{4, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 0}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {3, 1, 7, -2}),
                                                   std::vector<int64_t>{0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0});
        auto reshape_after =
            std::make_shared<opset6::Reshape>(slice,
                                              op::v0::Constant::create(element::i64, Shape{4}, {1, 3, 4, 14}),
                                              false);
        model = std::make_shared<Model>(OutputVector{reshape_after}, ParameterVector{data});
        manager.register_pass<ov::pass::BatchToSpaceFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{4, 3, 4, 8});
        auto batch_to_space =
            std::make_shared<opset6::BatchToSpace>(data,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 2, 2}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 0}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 2}));
        model_ref = std::make_shared<Model>(OutputVector{batch_to_space}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionInvalidTransposePerm) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {2, 0, 1, 3}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 2, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {2, 1, -1, 2}),
                                                   std::vector<int64_t>{0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0});
        auto trans_after =
            std::make_shared<opset6::Transpose>(slice, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
        manager.register_pass<ov::pass::BatchToSpaceFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {2, 0, 1, 3}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 2, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {2, 1, -1, 2}),
                                                   std::vector<int64_t>{0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0});
        auto trans_after =
            std::make_shared<opset6::Transpose>(slice, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model_ref = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionInvalidMode) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::DEPTH_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 2, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {2, 1, -1, 2}),
                                                   std::vector<int64_t>{0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0});
        auto trans_after =
            std::make_shared<opset6::Transpose>(slice, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
        manager.register_pass<ov::pass::BatchToSpaceFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::DEPTH_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 2, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {2, 1, -1, 2}),
                                                   std::vector<int64_t>{0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0});
        auto trans_after =
            std::make_shared<opset6::Transpose>(slice, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model_ref = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionInvalidRank) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{16, 3, 4, 8, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{5}, {0, 0, 2, 1, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{5}, {2, 1, -1, 2, 2}),
                                                   std::vector<int64_t>{0, 0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0, 0});
        auto trans_after =
            std::make_shared<opset6::Transpose>(slice,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
        manager.register_pass<ov::pass::BatchToSpaceFusion>();
    }
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{16, 3, 4, 8, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        auto depth_to_space =
            std::make_shared<opset6::DepthToSpace>(trans_before,
                                                   opset6::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST,
                                                   2);
        auto slice =
            std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                   op::v0::Constant::create(element::i64, Shape{5}, {0, 0, 2, 1, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{5}, {2, 1, -1, 2, 2}),
                                                   std::vector<int64_t>{0, 0, 0, 0, 0},
                                                   std::vector<int64_t>{0, 0, 0, 0, 0});
        auto trans_after =
            std::make_shared<opset6::Transpose>(slice,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        model_ref = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
        manager.register_pass<ov::pass::BatchToSpaceFusion>();
    }
}

namespace {

// Builds Transpose([1, 0, 2, 3]) -> DepthToSpace(BLOCKS_FIRST, 2) -> StridedSlice -> after(...).
std::shared_ptr<Model> getModel(const Shape& data_shape,
                                const std::vector<int64_t>& begin,
                                const std::vector<int64_t>& end,
                                const std::vector<int64_t>& strides,
                                const std::vector<int64_t>& begin_mask,
                                const std::function<std::shared_ptr<Node>(const Output<Node>&)>& make_after) {
    auto data = std::make_shared<opset6::Parameter>(element::f32, data_shape);
    auto trans_before =
        std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
    auto depth_to_space =
        std::make_shared<opset6::DepthToSpace>(trans_before, opset6::DepthToSpace::DepthToSpaceMode::BLOCKS_FIRST, 2);
    auto slice = std::make_shared<opset6::StridedSlice>(depth_to_space,
                                                        op::v0::Constant::create(element::i64, Shape{4}, begin),
                                                        op::v0::Constant::create(element::i64, Shape{4}, end),
                                                        op::v0::Constant::create(element::i64, Shape{4}, strides),
                                                        begin_mask,
                                                        std::vector<int64_t>{0, 0, 0, 0});
    return std::make_shared<Model>(OutputVector{make_after(slice)}, ParameterVector{data});
}

std::shared_ptr<Node> make_transpose_after(const Output<Node>& input, const std::vector<int64_t>& perm) {
    return std::make_shared<opset6::Transpose>(input, op::v0::Constant::create(element::i64, Shape{4}, perm));
}

std::shared_ptr<Node> make_default_transpose_after(const Output<Node>& input) {
    return make_transpose_after(input, {1, 0, 2, 3});
}

}  // namespace

// The slice keeps 2 of the 16 entries of dimension 1 (batch after DepthToSpace). Fusing it would crop the channel
// dimension of BatchToSpace instead and produce [16, 2, 8, 8] rather than [2, 16, 8, 8].
TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionSliceDim1) {
    model = getModel(Shape{64, 16, 4, 4},
                     {0, 0, 0, 0},
                     {16, 2, 8, 8},
                     {1, 1, 1, 1},
                     {0, 0, 0, 0},
                     make_default_transpose_after);
    manager.register_pass<ov::pass::BatchToSpaceFusion>();
}

TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionSliceDim0) {
    model = getModel(Shape{12, 3, 4, 8},
                     {0, 0, 0, 0},
                     {2, 3, 8, 16},
                     {1, 1, 1, 1},
                     {0, 0, 0, 0},
                     make_default_transpose_after);
    manager.register_pass<ov::pass::BatchToSpaceFusion>();
}

TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionNonUnitStride) {
    model = getModel(Shape{12, 3, 4, 8},
                     {0, 0, 0, 0},
                     {3, 3, 8, 16},
                     {1, 1, 2, 1},
                     {0, 0, 0, 0},
                     make_default_transpose_after);
    manager.register_pass<ov::pass::BatchToSpaceFusion>();
}

TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionNonZeroMask) {
    model = getModel(Shape{12, 3, 4, 8},
                     {0, 0, 2, 0},
                     {3, 3, 8, 16},
                     {1, 1, 1, 1},
                     {0, 0, 1, 0},
                     make_default_transpose_after);
    manager.register_pass<ov::pass::BatchToSpaceFusion>();
}

TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionEmptySlice) {
    model = getModel(Shape{12, 3, 4, 8},
                     {0, 0, 5, 0},
                     {3, 3, 3, 16},
                     {1, 1, 1, 1},
                     {0, 0, 0, 0},
                     make_default_transpose_after);
    manager.register_pass<ov::pass::BatchToSpaceFusion>();
}

// [1, 0, 3, 2] keeps the shape when the spatial dimensions are equal, but is not the [1, 0, 2, 3] transposition.
TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionInvalidTransposeAfterPerm) {
    model = getModel(Shape{12, 3, 4, 4},
                     {0, 0, 0, 0},
                     {3, 3, 8, 8},
                     {1, 1, 1, 1},
                     {0, 0, 0, 0},
                     [](const Output<Node>& input) {
                         return make_transpose_after(input, {1, 0, 3, 2});
                     });
    manager.register_pass<ov::pass::BatchToSpaceFusion>();
}

// A Reshape that swaps the sizes of two leading dimensions larger than 1 does not move elements like a transposition.
TEST_F(TransformationTestsF, NegativeBatchToSpaceFusionReshapeAfterNotTranspose) {
    model = getModel(Shape{12, 3, 4, 8},
                     {0, 0, 1, 0},
                     {3, 3, 8, 16},
                     {1, 1, 1, 1},
                     {0, 0, 0, 0},
                     [](const Output<Node>& input) -> std::shared_ptr<Node> {
                         return std::make_shared<opset6::Reshape>(
                             input,
                             op::v0::Constant::create(element::i64, Shape{4}, {3, 3, 7, 16}),
                             false);
                     });
    manager.register_pass<ov::pass::BatchToSpaceFusion>();
}
