// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/space_to_batch_fusion.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <queue>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/space_to_batch.hpp"
#include "openvino/op/space_to_depth.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/opsets/opset6_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;

TEST_F(TransformationTestsF, SpaceToBatchFusionTranspose) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 1}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 3}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto space_to_batch =
            std::make_shared<opset6::SpaceToBatch>(data,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 2, 2}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 3}));

        model_ref = std::make_shared<Model>(OutputVector{space_to_batch}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, SpaceToBatchFusionTransposePad12) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto pad = std::make_shared<op::v12::Pad>(trans_before,
                                                  op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 1}),
                                                  op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 3}),
                                                  op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                  op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto space_to_batch =
            std::make_shared<opset6::SpaceToBatch>(data,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 2, 2}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 3}));

        model_ref = std::make_shared<Model>(OutputVector{space_to_batch}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, SpaceToBatchFusionTransposeNegativePads) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto pad = std::make_shared<op::v12::Pad>(trans_before,
                                                  op::v0::Constant::create(element::i64, Shape{4}, {1, 1, -1, -1}),
                                                  op::v0::Constant::create(element::i64, Shape{4}, {2, 2, -3, -3}),
                                                  op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                  op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 4);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }
}

TEST_F(TransformationTestsF, SpaceToBatchFusionReshape) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{1, 3, 4, 8});
        auto reshape_before =
            std::make_shared<opset6::Reshape>(data,
                                              op::v0::Constant::create(element::i64, Shape{4}, {3, 1, 4, 8}),
                                              false);
        auto pad = std::make_shared<opset6::Pad>(reshape_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 1}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 3}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{1, 3, 4, 8});
        auto space_to_batch =
            std::make_shared<opset6::SpaceToBatch>(data,
                                                   op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 2, 2}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 1}),
                                                   op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 3}));

        model_ref = std::make_shared<Model>(OutputVector{space_to_batch}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionInvalidTransposePerm) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {3, 0, 2, 1}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 1, 1}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 3, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {3, 0, 2, 1}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 1, 1}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 3, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model_ref = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionInvalidPad) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 1, 1, 0}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 3, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {1}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 1, 1, 0}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 3, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {1}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model_ref = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionInvalidMode) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 1, 1, 0}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 3, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::DEPTH_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 1, 1, 0}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {1, 1, 3, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::DEPTH_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model_ref = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionInvalidRank) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{5}, {0, 1, 1, 0, 0}),
                                                 op::v0::Constant::create(element::i64, Shape{5}, {1, 1, 3, 2, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});

        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }

    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8, 8});
        auto trans_before =
            std::make_shared<opset6::Transpose>(data,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        auto pad = std::make_shared<opset6::Pad>(trans_before,
                                                 op::v0::Constant::create(element::i64, Shape{5}, {0, 1, 1, 0, 0}),
                                                 op::v0::Constant::create(element::i64, Shape{5}, {1, 1, 3, 2, 2}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{5}, {1, 0, 2, 3, 4}));
        model_ref = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
    }
}

namespace {

// Builds Transpose([1, 0, 2, 3]) -> Pad(constant 0) -> SpaceToDepth(BLOCKS_FIRST, 2) -> after(...).
std::shared_ptr<Model> getModel(const Shape& data_shape,
                                const std::vector<int64_t>& pads_begin,
                                const std::vector<int64_t>& pads_end,
                                const std::function<std::shared_ptr<Node>(const Output<Node>&)>& make_after) {
    auto data = std::make_shared<opset6::Parameter>(element::f32, data_shape);
    auto trans_before =
        std::make_shared<opset6::Transpose>(data, op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
    auto pad = std::make_shared<opset6::Pad>(trans_before,
                                             op::v0::Constant::create(element::i64, Shape{4}, pads_begin),
                                             op::v0::Constant::create(element::i64, Shape{4}, pads_end),
                                             op::v0::Constant::create(element::f32, Shape{}, {0}),
                                             op::PadMode::CONSTANT);
    auto space_to_depth =
        std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
    return std::make_shared<Model>(OutputVector{make_after(space_to_depth)}, ParameterVector{data});
}

std::shared_ptr<Node> make_s2b_transpose_after(const Output<Node>& input, const std::vector<int64_t>& perm) {
    return std::make_shared<opset6::Transpose>(input, op::v0::Constant::create(element::i64, Shape{4}, perm));
}

std::shared_ptr<Node> make_s2b_default_transpose_after(const Output<Node>& input) {
    return make_s2b_transpose_after(input, {1, 0, 2, 3});
}

}  // namespace

// The Pad adds 3 entries to dimension 1 (batch after the Transpose). Fusing it would pad the channel dimension of
// SpaceToBatch instead and produce [8, 6, 2, 2] rather than [20, 3, 2, 2].
TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionPadDim1) {
    model = getModel(Shape{2, 3, 4, 4}, {0, 0, 0, 0}, {0, 3, 0, 0}, make_s2b_default_transpose_after);
    manager.register_pass<ov::pass::SpaceToBatchFusion>();
}

TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionPadDim0) {
    model = getModel(Shape{2, 3, 4, 4}, {1, 0, 0, 0}, {0, 0, 0, 0}, make_s2b_default_transpose_after);
    manager.register_pass<ov::pass::SpaceToBatchFusion>();
}

// [1, 0, 3, 2] keeps the shape when the spatial dimensions are equal, but is not the [1, 0, 2, 3] transposition.
TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionInvalidTransposeAfterPerm) {
    model = getModel(Shape{2, 3, 4, 4}, {0, 0, 0, 0}, {0, 0, 0, 0}, [](const Output<Node>& input) {
        return make_s2b_transpose_after(input, {1, 0, 3, 2});
    });
    manager.register_pass<ov::pass::SpaceToBatchFusion>();
}

// A Reshape that swaps the sizes of two leading dimensions larger than 1 does not move elements like a transposition.
TEST_F(TransformationTestsF, NegativeSpaceToBatchFusionReshapeBeforeNotTranspose) {
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, Shape{12, 3, 4, 8});
        auto reshape_before =
            std::make_shared<opset6::Reshape>(data,
                                              op::v0::Constant::create(element::i64, Shape{4}, {3, 12, 4, 8}),
                                              false);
        auto pad = std::make_shared<opset6::Pad>(reshape_before,
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 1, 1}),
                                                 op::v0::Constant::create(element::i64, Shape{4}, {0, 0, 3, 3}),
                                                 op::v0::Constant::create(element::f32, Shape{}, {0}),
                                                 op::PadMode::CONSTANT);
        auto space_to_depth =
            std::make_shared<opset6::SpaceToDepth>(pad, opset6::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST, 2);
        auto trans_after =
            std::make_shared<opset6::Transpose>(space_to_depth,
                                                op::v0::Constant::create(element::i64, Shape{4}, {1, 0, 2, 3}));
        model = std::make_shared<Model>(OutputVector{trans_after}, ParameterVector{data});
        manager.register_pass<ov::pass::SpaceToBatchFusion>();
    }
}
