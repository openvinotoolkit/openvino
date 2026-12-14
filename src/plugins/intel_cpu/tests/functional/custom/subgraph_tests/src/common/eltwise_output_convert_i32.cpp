// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::test {
namespace {

template <typename DstT>
void run_add_convert_i32_test(const element::Type& dst_type, const std::vector<DstT>& expected) {
    auto a = std::make_shared<op::v0::Parameter>(element::i32, Shape{4});
    auto b = std::make_shared<op::v0::Parameter>(element::i32, Shape{4});
    auto add = std::make_shared<op::v1::Add>(a, b);
    auto convert = std::make_shared<op::v0::Convert>(add, dst_type);
    auto model = std::make_shared<Model>(OutputVector{convert}, ParameterVector{a, b});

    auto compiled = Core().compile_model(model, "CPU");
    auto request = compiled.create_infer_request();

    Tensor t_a(element::i32, Shape{4});
    Tensor t_b(element::i32, Shape{4});
    auto* p_a = t_a.data<int32_t>();
    auto* p_b = t_b.data<int32_t>();

    // Alternating 2^24 + 1 (16777217) and -1 in Add result:
    // 16777217 = 0x1000001 -> low byte 1 (f32 rounds to 16777216 -> 0)
    // -1       = 0xFFFFFFFF -> low byte -1 (i8) / 255 (u8) (fcvtmu clamps to 0)
    p_a[0] = 16777216;
    p_b[0] = 1;
    p_a[1] = -2;
    p_b[1] = 1;
    p_a[2] = 16777217;
    p_b[2] = 0;
    p_a[3] = 0;
    p_b[3] = -1;

    request.set_input_tensor(0, t_a);
    request.set_input_tensor(1, t_b);
    request.infer();

    const auto out = request.get_output_tensor(0);
    ASSERT_EQ(out.get_element_type(), dst_type);
    ASSERT_EQ(out.get_size(), expected.size());
    const auto* out_ptr = out.data<const DstT>();
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(out_ptr[i], expected[i]) << "at index " << i;
    }
}

TEST(smoke_EltwiseOutputConvertI32CPUTest, PreservesModuloWrappingForI8AndU8) {
    run_add_convert_i32_test<int8_t>(element::i8, {1, -1, 1, -1});
    run_add_convert_i32_test<uint8_t>(element::u8, {1, 255, 1, 255});
}

}  // namespace
}  // namespace ov::test
