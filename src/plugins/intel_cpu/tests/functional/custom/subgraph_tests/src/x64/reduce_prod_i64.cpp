// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Integer ReduceProd must be computed in i64 (PyTorch promotes integer prod to int64), so products that do not fit
// into i32 stay exact on CPU (openvinotoolkit/openvino#38719). x64 only, like the KeepReduceProdI64 pass:
//
//   Parameter(i32) -> Convert(i64) -> ReduceProd -> Result
//   Parameter(i64) -> ReduceProd -> Result

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

using ReduceProdI64Params = std::tuple<ov::element::Type,     // input type
                                       ov::Shape,             // input shape
                                       std::vector<int64_t>,  // axes
                                       bool>;                 // keep dims

class ReduceProdI64CPUTest : public testing::WithParamInterface<ReduceProdI64Params>, public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceProdI64Params>& obj) {
        const auto& [type, shape, axes, keep_dims] = obj.param;
        std::ostringstream result;
        result << "IT=" << type << "_IS=" << ov::test::utils::vec2str(shape)
               << "_axes=" << ov::test::utils::vec2str(axes) << "_keepDims=" << keep_dims;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [type, shape, axes, keep_dims] = GetParam();

        auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
        ov::Output<ov::Node> data = param;
        if (type != ov::element::i64) {
            data = std::make_shared<ov::op::v0::Convert>(param, ov::element::i64);
        }
        auto axes_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
        auto prod = std::make_shared<ov::op::v1::ReduceProd>(data, axes_const, keep_dims);
        function = std::make_shared<ov::Model>(ov::OutputVector{prod}, ov::ParameterVector{param}, "ReduceProdI64");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInput = function->input(0);
        const auto& shape = targetInputStaticShapes[0];
        const auto& axes = std::get<2>(GetParam());

        // Fixed inputs whose products overflow i32 but stay within i64, so the reference never overflows:
        // every element has magnitude in [m / 2, m], where m^k <= INT64_MAX for k reduced elements.
        size_t reduced = 1;
        for (const auto axis : axes) {
            reduced *= shape[axis];
        }
        const auto fits_i64 = [reduced](int64_t m) {
            int64_t product = 1;
            for (size_t i = 0; i < reduced; ++i) {
                if (product > std::numeric_limits<int64_t>::max() / m) {
                    return false;
                }
                product *= m;
            }
            return true;
        };
        int64_t m = std::numeric_limits<int32_t>::max();
        if (reduced > 1) {
            // Start just above the k-th root of INT64_MAX and step down to the exact bound.
            const auto root = std::pow(static_cast<double>(std::numeric_limits<int64_t>::max()), 1.0 / reduced);
            m = std::min<int64_t>(m, static_cast<int64_t>(root) + 1);
            while (!fits_i64(m)) {
                --m;
            }
        }
        const int64_t low = m / 2;

        ov::Tensor tensor(funcInput.get_element_type(), shape);
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            const auto magnitude = low + static_cast<int64_t>(i) % (m - low + 1);
            const auto value = i % 3 == 0 ? -magnitude : magnitude;
            if (tensor.get_element_type() == ov::element::i64) {
                tensor.data<int64_t>()[i] = value;
            } else {
                tensor.data<int32_t>()[i] = static_cast<int32_t>(value);
            }
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }

    // The default comparator converts values to double, which cannot represent every i64 above 2^53 exactly.
    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        ASSERT_EQ(expected.size(), 1U);
        ASSERT_EQ(actual.size(), 1U);
        ASSERT_EQ(expected[0].get_element_type(), ov::element::i64);
        ASSERT_EQ(actual[0].get_element_type(), ov::element::i64);
        ASSERT_EQ(actual[0].get_shape(), expected[0].get_shape());
        const auto* expected_data = expected[0].data<const int64_t>();
        const auto* actual_data = actual[0].data<const int64_t>();
        for (size_t i = 0; i < expected[0].get_size(); ++i) {
            EXPECT_EQ(actual_data[i], expected_data[i]) << "Output index: " << i;
        }
    }

    void check_reduce_runs_in_i64() {
        for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
            const auto& rt_info = node->get_rt_info();
            if (rt_info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>() == "Reduce") {
                ASSERT_EQ(rt_info.at(ov::exec_model_info::RUNTIME_PRECISION).as<std::string>(), "i64");
            }
        }
    }
};

TEST_P(ReduceProdI64CPUTest, CompareWithRefs) {
    run();
    check_reduce_runs_in_i64();
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceProdI64,
                         ReduceProdI64CPUTest,
                         ::testing::Values(ReduceProdI64Params{ov::element::i32, {8}, {0}, false},
                                           ReduceProdI64Params{ov::element::i32, {2, 5}, {1}, false},
                                           ReduceProdI64Params{ov::element::i32, {3, 4, 5}, {0, 2}, true},
                                           ReduceProdI64Params{ov::element::i32, {2, 3, 4, 5}, {1}, false},
                                           ReduceProdI64Params{ov::element::i32, {2, 0, 4}, {1}, false},  // empty -> 1
                                           ReduceProdI64Params{ov::element::i64, {8}, {0}, false},
                                           ReduceProdI64Params{ov::element::i64, {3, 4, 5}, {0, 2}, true}),
                         ReduceProdI64CPUTest::getTestCaseName);

}  // namespace test
}  // namespace ov
