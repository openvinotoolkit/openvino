// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/base/ov_subgraph.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/topk.hpp"

namespace ov {
namespace test {
//   ┌────────┐
//   │ Param  │
//   └───┬────┘
//       │ f32
//       │
//   ┌───┴────┐
//   │Convert │
//   └───┬────┘
//       │ bool
//       │
//   ┌───┴────┐
//   │Reshape │
//   └───┬────┘
//       │ bool
//       │
//   ┌───┴────┐         ┌────────┐
//   │Convert │         │ Param  │
//   └───┬────┘         └───┬────┘
//       │ f32              │ f32
//       │                  │
//       │     ┌────────┐   │
//       └─────┤ Add    ├───┘
//             └───┬────┘
//                 │ f32
//                 │
//             ┌───┴────┐
//             │Reshape │
//             └────────┘

class ConvertBoolMathTest : public SubgraphBaseStaticTest {
public:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;

        ov::ParameterVector inputParams{std::make_shared<ov::opset10::Parameter>(ov::element::f32, ov::Shape{24, 7}),
                                        std::make_shared<ov::opset10::Parameter>(ov::element::f32, ov::Shape{3, 8, 7})};

        auto inputConvert = std::make_shared<ov::opset10::Convert>(inputParams.front(), ov::element::boolean);

        auto reshapeConst = ov::opset10::Constant::create<int32_t>(ov::element::i32, ov::Shape{3}, {3, 8, 7});
        auto reshape = std::make_shared<ov::opset10::Reshape>(inputConvert, reshapeConst, false);

        auto secondConvert = std::make_shared<ov::opset10::Convert>(reshape, ov::element::f32);
        auto add = std::make_shared<ov::opset10::Add>(secondConvert, inputParams.back());

        ov::ResultVector results{std::make_shared<ov::opset10::Result>(add)};
        function = std::make_shared<ov::Model>(results, inputParams, "ConvertBoolMath");
    }
};

TEST_F(ConvertBoolMathTest, smoke_CompareWithRefs) {
    run();
}

// Regression test for https://github.com/openvinotoolkit/openvino/issues/40893
//   ┌────────┐
//   │ Param  │
//   └───┬────┘
//       │ f32
//   ┌───┴────┐
//   │  TopK  │
//   └───┬────┘
//       │ i64 (indices, output port 1)
//   ┌───┴────┐
//   │Convert │
//   └───┬────┘
//       │ bool
//   ┌───┴────┐
//   │ Result │
//   └────────┘
// The bool -> u8 precision conversion inserts Abs/Clamp in front of the Convert. It must keep the
// TopK indices port instead of falling back to the producer's default output, which TopK does not have.

class ConvertBoolFromTopKIndicesTest : public SubgraphBaseStaticTest {
public:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;

        ov::ParameterVector inputParams{std::make_shared<ov::opset10::Parameter>(ov::element::f32, ov::Shape{2, 10})};
        auto k = ov::opset10::Constant::create<int64_t>(ov::element::i64, ov::Shape{}, {5});
        auto topk = std::make_shared<ov::op::v11::TopK>(inputParams.front(),
                                                        k,
                                                        1,
                                                        ov::op::TopKMode::MAX,
                                                        ov::op::TopKSortType::SORT_VALUES,
                                                        ov::element::i64,
                                                        true);
        auto convert = std::make_shared<ov::opset10::Convert>(topk->output(1), ov::element::boolean);

        ov::ResultVector results{std::make_shared<ov::opset10::Result>(convert)};
        function = std::make_shared<ov::Model>(results, inputParams, "ConvertBoolFromTopKIndices");
    }
};

TEST_F(ConvertBoolFromTopKIndicesTest, smoke_CompareWithRefs) {
    run();
}

} // namespace test
} // namespace ov
