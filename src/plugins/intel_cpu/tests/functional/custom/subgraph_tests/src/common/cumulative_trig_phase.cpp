// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>

#include "openvino/op/constant.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/precision_support.h"

namespace ov::test {
namespace {

class smoke_CumulativeTrigPhaseCPU : public SubgraphBaseTest {
protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        if (!intel_cpu::hasHardwareSupport(element::f16)) {
            GTEST_SKIP() << "CPU does not support FP16 inference";
        }

        configuration.insert(hint::inference_precision(element::f16));
        abs_threshold = 5e-4;
        rel_threshold = 0.0;
        init_input_shapes({{{1, -1, 2}, {{1, 4, 2}, {1, 8, 2}}}});

        const auto input = std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes.front());
        const auto sequence_axis = op::v0::Constant::create(element::i64, Shape{}, {1});
        const auto sum = std::make_shared<op::v0::CumSum>(input, sequence_axis);
        const auto scale = op::v0::Constant::create(element::f32, Shape{}, {300.0f});
        const auto phase = std::make_shared<op::v1::Multiply>(sum, scale);
        const auto order = op::v0::Constant::create(element::i64, Shape{3}, {0, 2, 1});
        const auto transposed = std::make_shared<op::v1::Transpose>(phase, order);
        const auto size = op::v0::Constant::create(element::i64, Shape{1}, {16});
        const auto axis = op::v0::Constant::create(element::i64, Shape{1}, {2});
        op::v11::Interpolate::InterpolateAttrs attrs;
        attrs.mode = op::v11::Interpolate::InterpolateMode::LINEAR;
        attrs.shape_calculation_mode = op::v11::Interpolate::ShapeCalcMode::SIZES;
        const auto resized = std::make_shared<op::v11::Interpolate>(transposed, size, axis, attrs);
        const auto sin = std::make_shared<op::v0::Sin>(resized);
        const auto cos = std::make_shared<op::v0::Cos>(resized);
        function = std::make_shared<Model>(OutputVector{sin, cos}, ParameterVector{input});
    }

    void generate_inputs(const std::vector<Shape>& target_shapes) override {
        const auto input = function->input();
        Tensor tensor(input.get_element_type(), target_shapes.front());
        // Even the first cumulative phase is 300 * 300 = 90,000, above the FP16 maximum.
        std::fill_n(tensor.data<float>(), tensor.get_size(), 300.0f);
        inputs = {{input.get_node_shared_ptr(), tensor}};
    }

    void validate() override {
        SubgraphBaseTest::validate();
        EXPECT_EQ(compiledModel.get_property(hint::inference_precision), element::f16);
        for (const auto& output : function->outputs()) {
            const auto tensor = inferRequest.get_tensor(output);
            const auto* data = tensor.data<const float>();
            EXPECT_TRUE(std::all_of(data, data + tensor.get_size(), [](float value) {
                return std::isfinite(value);
            }));
        }
    }
};

TEST_F(smoke_CumulativeTrigPhaseCPU, LargePhaseMatchesFP32Reference) {
    run();
}

}  // namespace
}  // namespace ov::test
