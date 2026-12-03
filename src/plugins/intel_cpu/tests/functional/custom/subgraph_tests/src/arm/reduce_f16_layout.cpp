// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/precision_support.h"

namespace ov::test {

// Under f16, Sum/Mean/Prod accumulate in f32. When the reduced axes are adjacent in memory, the AArch64 f16 executor
// reads the f16 producer directly. Otherwise the Reduce runs on f32 ACL descriptors and must keep the layout of its
// producer, so that the Reorder in front of it only converts the precision and does not transpose the tensor. The
// Multiply gives the Reduce an f16 producer. Sum and Prod reduce a single axis of 4 elements: a longer product of the
// [0, 5) inputs, scaled to [0, 2.5), overflows f16, and ConvertReduceMultiAxis splits a multi-axis Sum/Prod into
// several nodes unless the f16 executor takes its axes in both layouts (see reduce_f16_accuracy.cpp).
// The last element: whether the reduced axes are adjacent in memory (in both the planar and channels-last layouts)
using ReduceF16LayoutParams = std::tuple<ov::NodeTypeInfo, std::vector<int64_t>, ov::Shape, bool>;

class ReduceF16LayoutCPUTest : public SubgraphBaseStaticTest,
                               public testing::WithParamInterface<ReduceF16LayoutParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceF16LayoutParams>& obj) {
        const auto& [type, axes, shape, adjacent] = obj.param;
        return std::string(type.name) + "_axes=" + ov::test::utils::vec2str(axes) +
               "_IS=" + ov::test::utils::vec2str(shape) + (adjacent ? "_adjacent" : "_notAdjacent");
    }

protected:
    void SetUp() override {
        const auto& [type, axes, shape, adjacent] = GetParam();
        axesAdjacent = adjacent;
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f16});
        abs_threshold = 1e-2;

        init_input_shapes(static_shapes_to_test_representation({shape}));
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto scaled = std::make_shared<ov::op::v1::Multiply>(
            input,
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{0.5f}));
        const auto axes_const = utils::make_constant(ov::element::i64, ov::Shape{axes.size()}, axes);
        std::shared_ptr<ov::Node> reduce;
        if (type == ov::op::v1::ReduceSum::get_type_info_static()) {
            reduce = std::make_shared<ov::op::v1::ReduceSum>(scaled, axes_const, true);
        } else if (type == ov::op::v1::ReduceProd::get_type_info_static()) {
            reduce = std::make_shared<ov::op::v1::ReduceProd>(scaled, axes_const, true);
        } else {
            reduce = std::make_shared<ov::op::v1::ReduceMean>(scaled, axes_const, true);
        }
        function = std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{input}, "ReduceF16Layout");
    }

    // Adjacent axes: the Reduce runs on the f16 executor and reads the f16 producer, without Reorder. Otherwise it runs
    // on f32 ACL descriptors and reads the f16 producer through a Reorder; the Reorder and the Reduce keep the layout
    // of the producer: the Reorder only converts the precision. The nodes after the Reduce are not checked: their
    // layout is chosen by the consumer.
    void validate() override {
        SubgraphBaseStaticTest::validate();
        const auto info = [](const std::shared_ptr<ov::Node>& node, const std::string& key) {
            return node->get_rt_info().at(key).as<std::string>();
        };
        std::shared_ptr<ov::Node> reduce;
        for (const auto& node : compiledModel.get_runtime_model()->get_ordered_ops()) {
            if (info(node, ov::exec_model_info::LAYER_TYPE) == "Reduce") {
                reduce = node;
            }
        }
        ASSERT_NE(reduce, nullptr);
        auto producer = reduce->get_input_node_shared_ptr(0);
        if (axesAdjacent) {
            EXPECT_EQ(info(reduce, ov::exec_model_info::IMPL_TYPE), "asimd_f16");
            ASSERT_NE(info(producer, ov::exec_model_info::LAYER_TYPE), "Reorder");
            EXPECT_EQ(info(reduce, ov::exec_model_info::OUTPUT_PRECISIONS), "f16");
        } else {
            EXPECT_EQ(info(reduce, ov::exec_model_info::IMPL_TYPE), "acl_f32");
            const auto reorder = producer;
            ASSERT_EQ(info(reorder, ov::exec_model_info::LAYER_TYPE), "Reorder");
            producer = reorder->get_input_node_shared_ptr(0);
            EXPECT_EQ(info(reorder, ov::exec_model_info::OUTPUT_LAYOUTS),
                      info(producer, ov::exec_model_info::OUTPUT_LAYOUTS));
        }
        EXPECT_EQ(info(producer, ov::exec_model_info::OUTPUT_PRECISIONS), "f16");
        EXPECT_EQ(info(reduce, ov::exec_model_info::OUTPUT_LAYOUTS),
                  info(producer, ov::exec_model_info::OUTPUT_LAYOUTS));
    }

private:
    bool axesAdjacent = true;
};

TEST_P(ReduceF16LayoutCPUTest, CompareWithRefs) {
    if (!ov::intel_cpu::hasHardwareSupport(ov::element::f16)) {
        GTEST_SKIP() << "f16 inference precision is not supported on this platform";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_ReduceF16Layout,
    ReduceF16LayoutCPUTest,
    testing::Values(
        ReduceF16LayoutParams{ov::op::v1::ReduceMean::get_type_info_static(), {2, 3}, {1, 64, 16, 16}, true},
        ReduceF16LayoutParams{ov::op::v1::ReduceSum::get_type_info_static(), {3}, {1, 64, 16, 4}, true},
        ReduceF16LayoutParams{ov::op::v1::ReduceProd::get_type_info_static(), {3}, {1, 64, 16, 4}, true},
        // N and W are not adjacent in memory in the planar layout (C and H between) nor in the channels-last one (H)
        ReduceF16LayoutParams{ov::op::v1::ReduceMean::get_type_info_static(), {0, 3}, {2, 64, 16, 4}, false}),
    ReduceF16LayoutCPUTest::getTestCaseName);

}  // namespace ov::test
