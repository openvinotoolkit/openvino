// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov::test {

#if defined(OPENVINO_ARCH_ARM64)
TEST(smoke_SdotConvolutionCPU, SelectsJitOnlyForZeroPointZero) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    ov::Core core;
    for (const float low : {0.F, -0.32F}) {
        SCOPED_TRACE(low);
        const auto scalar = [](float value) {
            return ov::op::v0::Constant::create(element::f32, Shape{}, {value});
        };
        const auto param = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 3, 32, 65});
        const auto lo = scalar(low);
        const auto hi = scalar(low + 2.55F);
        const auto data = std::make_shared<ov::op::v0::FakeQuantize>(param, lo, hi, lo, hi, 256);
        const auto weights = ov::op::v0::Constant::create(element::i8, Shape{16, 3, 3, 3}, {1});
        const auto convert = std::make_shared<ov::op::v0::Convert>(weights, element::f32);
        const auto scaled = std::make_shared<ov::op::v1::Multiply>(convert, scalar(0.02F));
        const auto conv = std::make_shared<ov::op::v1::Convolution>(data,
                                                                    scaled,
                                                                    Strides{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    Strides{1, 1});
        const auto bias = std::make_shared<ov::op::v1::Add>(conv, scalar(-0.2F));
        const auto prelu = std::make_shared<ov::op::v0::PRelu>(bias, scalar(0.1F));
        const auto model = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{param});
        const auto compiled = core.compile_model(model,
                                                 utils::DEVICE_CPU,
                                                 ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        auto request = compiled.create_infer_request();
        auto input = request.get_input_tensor();
        std::fill_n(input.data<float>(), input.get_size(), 1.F);
        request.infer();

        const auto convolutions = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto impl = convolutions.front()->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_EQ(impl == "jit_I8", low == 0.F);
        const auto outputTensor = request.get_output_tensor();
        const auto* output = outputTensor.data<float>();
        EXPECT_NEAR(output[0], 0.04F, 0.002F);
        EXPECT_NEAR(output[66], 0.34F, 0.002F);
    }
}
#endif

}  // namespace ov::test
