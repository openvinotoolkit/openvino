// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/tile.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {
// With C == 1 the plain output of Broadcast is compatible with the nspc layout selected by Tile, so no Reorder is
// inserted on the edge. Tile must still compute its blocked dims in its own (nspc) layout, otherwise the repeats
// along C are applied to the wrong axis.
/*
 *        Parameter [1, 1, ?, ?]
 *          |      \
 *          |    ShapeOf
 *          |      /
 *        Broadcast
 *            |
 *        Tile [1, 16, 1, 1]
 *            |
 *          Result
 */

class BroadcastTileSingleChannelTest : public testing::WithParamInterface<ElementType>, virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ElementType>& obj) {
        std::ostringstream result;
        result << "BroadcastTileSingleChannelTest_prc=" << obj.param;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto prc = GetParam();
        configuration.insert({ov::hint::inference_precision.name(), prc});

        const InputShape inputShape = {{1, 1, -1, -1}, {{1, 1, 5, 5}, {1, 1, 3, 3}, {1, 1, 7, 7}, {1, 1, 5, 5}}};
        init_input_shapes({inputShape});

        auto param = std::make_shared<ov::op::v0::Parameter>(prc, inputDynamicShapes.front());
        auto shapeOf = std::make_shared<ov::op::v3::ShapeOf>(param, ov::element::i32);
        auto broadcast = std::make_shared<ov::op::v1::Broadcast>(param, shapeOf);
        auto repeats = ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 16, 1, 1});
        auto tile = std::make_shared<ov::op::v0::Tile>(broadcast, repeats);

        function = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(tile)},
                                               ov::ParameterVector{param},
                                               "BroadcastTileSingleChannel");
    }
};

namespace {
TEST_P(BroadcastTileSingleChannelTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_BroadcastTileSingleChannel_CPU,
                         BroadcastTileSingleChannelTest,
                         testing::Values(ov::element::f32, ov::element::f16),
                         BroadcastTileSingleChannelTest::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
