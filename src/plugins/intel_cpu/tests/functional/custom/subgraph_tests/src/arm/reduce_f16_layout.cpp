// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/node_builders/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/precision_support.h"

namespace ov::test {

// Under f16 the ACL Reduce runs Sum/Mean/Prod on f32 descriptors (ReduceMean here): the Reduce must keep the planar
// layout of its producer, so that the Reorder in front of it only converts the precision and does not transpose the
// tensor.
class ReduceF16LayoutCPUTest : public SubgraphBaseStaticTest {
protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f16});
        abs_threshold = 1e-2;

        init_input_shapes(static_shapes_to_test_representation({{1, 64, 16, 16}}));
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto scaled = std::make_shared<ov::op::v1::Multiply>(
            input,
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{0.5f}));
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(
            scaled,
            utils::make_constant(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{2, 3}),
            true);
        function = std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{input}, "ReduceF16Layout");
    }

    // The Reduce runs on f32 ACL descriptors and reads the f16 producer through a Reorder. The Reorder and the Reduce
    // keep the layout of the producer: the Reorder only converts the precision. The nodes after the Reduce are not
    // checked: their layout is chosen by the consumer.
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
        EXPECT_EQ(info(reduce, ov::exec_model_info::IMPL_TYPE), "acl_f32");
        const auto reorder = reduce->get_input_node_shared_ptr(0);
        ASSERT_EQ(info(reorder, ov::exec_model_info::LAYER_TYPE), "Reorder");
        const auto producer = reorder->get_input_node_shared_ptr(0);
        EXPECT_EQ(info(producer, ov::exec_model_info::OUTPUT_PRECISIONS), "f16");
        const auto producer_layout = info(producer, ov::exec_model_info::OUTPUT_LAYOUTS);
        EXPECT_EQ(info(reorder, ov::exec_model_info::OUTPUT_LAYOUTS), producer_layout);
        EXPECT_EQ(info(reduce, ov::exec_model_info::OUTPUT_LAYOUTS), producer_layout);
    }
};

TEST_F(ReduceF16LayoutCPUTest, smoke_CompareWithRefs) {
    if (!ov::intel_cpu::hasHardwareSupport(ov::element::f16)) {
        GTEST_SKIP() << "f16 inference precision is not supported on this platform";
    }
    run();
}

}  // namespace ov::test
