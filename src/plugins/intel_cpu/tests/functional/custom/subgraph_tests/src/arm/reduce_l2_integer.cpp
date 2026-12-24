// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "functional_test_utils/skip_tests_config.hpp"
#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/openvino.hpp"

namespace ov::test {
namespace {

// ReduceL2 of integers whose squares do not fit the input type although the norm does. The expected values are
// computed here: the reference implementation accumulates the squares in the input type, so it overflows as well.
// The norm is rounded to the nearest integer.
using ReduceL2IntegerParams = std::tuple<ov::element::Type, bool, bool>;  // input type, dynamic shape, keep_dims

class ReduceL2IntegerCPUTest : public testing::TestWithParam<ReduceL2IntegerParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceL2IntegerParams>& info) {
        const auto& [type, dynamic, keepDims] = info.param;
        std::ostringstream name;
        name << type << (dynamic ? "_dynamic" : "_static") << (keepDims ? "_keepDims" : "_dropDims");
        return name.str();
    }

protected:
    template <ov::element::Type_t ET>
    void run(const std::vector<std::vector<int64_t>>& rows) {
        using T = ov::fundamental_type_for<ET>;
        const auto& [type, dynamic, keepDims] = GetParam();
        const ov::Shape shape{rows.size(), rows.front().size()};

        const auto data =
            std::make_shared<ov::op::v0::Parameter>(type,
                                                    dynamic ? ov::PartialShape::dynamic(2) : ov::PartialShape(shape));
        const auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        const auto reduce = std::make_shared<ov::op::v4::ReduceL2>(data, axes, keepDims);
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{data});

        ov::Tensor input(type, shape);
        std::vector<T> expected;
        auto* in = input.data<T>();
        for (const auto& row : rows) {
            double sum = 0;
            for (const auto value : row) {
                *in++ = static_cast<T>(value);
                sum += static_cast<double>(value) * static_cast<double>(value);
            }
            expected.push_back(static_cast<T>(std::round(std::sqrt(sum))));
        }

        ov::Core core;
        auto request = core.compile_model(model, "CPU").create_infer_request();
        request.set_input_tensor(input);
        request.infer();

        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), type);
        ASSERT_EQ(output.get_shape(), keepDims ? (ov::Shape{rows.size(), 1}) : (ov::Shape{rows.size()}));
        const auto* out = output.data<const T>();
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(static_cast<int64_t>(out[i]), static_cast<int64_t>(expected[i])) << "row " << i;
        }
    }
};

TEST_P(ReduceL2IntegerCPUTest, smoke_SquaresOutOfInputTypeRange) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const auto type = std::get<0>(GetParam());
    // sqrt(3) is rounded up to 2, sqrt(2) down to 1
    std::vector<std::vector<int64_t>> rows{{20, 30, 35, 10}, {1, 1, 1, 0}, {1, 1, 0, 0}, {3, 4, 0, 0}, {0, 0, 0, 0}};
    if (type == ov::element::u8) {
        for (int64_t value = 0; value <= 255; ++value) {
            rows.push_back({0, value, 0, 0});
        }
        run<ov::element::u8>(rows);
    } else if (type == ov::element::i8) {
        for (int64_t value = -127; value <= 127; ++value) {
            rows.push_back({0, value, 0, 0});
        }
        run<ov::element::i8>(rows);
    } else {
        rows.push_back({30000, -40000, 0, 0});
        rows.push_back({0, 1 << 20, 0, 0});
        // the norm is 24583, slightly less when computed in f32
        rows.push_back({4433, 24180, 0, 0});
        if (type == ov::element::i32) {
            run<ov::element::i32>(rows);
        } else {
            run<ov::element::i64>(rows);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke_ReduceL2Integer,
    ReduceL2IntegerCPUTest,
    testing::Combine(testing::Values(ov::element::u8, ov::element::i8, ov::element::i32, ov::element::i64),
                     testing::Bool(),
                     testing::Bool()),
    ReduceL2IntegerCPUTest::getTestCaseName);

}  // namespace
}  // namespace ov::test
