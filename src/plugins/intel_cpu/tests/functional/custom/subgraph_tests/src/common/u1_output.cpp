// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"

namespace ov::test {

class U1OutputTest : public ::testing::TestWithParam<ov::PartialShape> {
protected:
    // 0xA5, 0x3C as bits, LSB of each byte first
    std::vector<float> m_bits{1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0};

    ov::InferRequest create_request() {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, GetParam());
        auto convert = std::make_shared<ov::op::v0::Convert>(param, ov::element::u1);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{convert}, ov::ParameterVector{param});
        auto core = ov::test::utils::PluginCache::get().core();
        auto request = core->compile_model(model, "CPU").create_infer_request();
        request.set_input_tensor(ov::Tensor(ov::element::f32, ov::Shape{2, 8}, m_bits.data()));
        return request;
    }

    static void expect_packed_output(const ov::Tensor& output) {
        ASSERT_EQ(output.get_shape(), ov::Shape({2, 8}));
        ASSERT_EQ(output.get_byte_size(), 2U);
        EXPECT_EQ(static_cast<const uint8_t*>(output.data())[0], 0xA5);
        EXPECT_EQ(static_cast<const uint8_t*>(output.data())[1], 0x3C);
    }
};

TEST_P(U1OutputTest, PluginAllocatedOutputHasPackedSize) {
    auto request = create_request();
    request.infer();
    expect_packed_output(request.get_output_tensor());
}

TEST_P(U1OutputTest, UserOutputTensorReceivesPackedData) {
    auto request = create_request();
    ov::Tensor output(ov::element::u1, ov::Shape{2, 8});
    request.set_output_tensor(output);
    request.infer();
    expect_packed_output(output);
}

INSTANTIATE_TEST_SUITE_P(smoke_U1Output,
                         U1OutputTest,
                         ::testing::Values(ov::PartialShape{2, 8}, ov::PartialShape{-1, 8}),
                         [](const ::testing::TestParamInfo<ov::PartialShape>& info) {
                             return info.param.is_static() ? "static" : "dynamic";
                         });

}  // namespace ov::test
