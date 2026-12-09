// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "internal_properties.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/runtime/tensor.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

/*
 * A u8 AvgPool followed by a FakeQuantize that can be fused into it:
 *
 *    Parameter (u8)
 *        |
 *    AvgPool-16 (kernel 2, stride 2)
 *        |
 *    Convert (f32)
 *        |
 *    FakeQuantize (input range [0, 127], output range [0, 255])
 *        |
 *    Convert (u8)
 *
 * The input and output ranges of the FakeQuantize differ, so applying it twice gives wrong values.
 * Snippets are disabled, so that they do not take the FakeQuantize before it can be fused into the AvgPool.
 */
using AvgPoolFakeQuantizeParams = std::tuple<ov::Shape,              // input shape
                                             ov::Strides,            // dilations
                                             ov::op::RoundingType>;  // rounding type

class AvgPoolFakeQuantizeTest : public testing::WithParamInterface<AvgPoolFakeQuantizeParams>,
                                virtual public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<AvgPoolFakeQuantizeParams>& obj) {
        const auto& [input_shape, dilations, rounding] = obj.param;
        std::ostringstream result;
        result << "IS=" << input_shape << "_dilations=" << ov::test::utils::vec2str(dilations)
               << "_rounding=" << rounding;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        const auto& [input_shape, dilations, rounding] = GetParam();
        const size_t spatial_dims = input_shape.size() - 2;

        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, input_shape);
        auto pool = std::make_shared<ov::op::v16::AvgPool>(param,
                                                           ov::Strides(spatial_dims, 2),
                                                           dilations,
                                                           ov::Shape(spatial_dims, 0),
                                                           ov::Shape(spatial_dims, 0),
                                                           ov::Shape(spatial_dims, 2),
                                                           true,
                                                           rounding,
                                                           ov::op::PadType::EXPLICIT);
        auto convert = std::make_shared<ov::op::v0::Convert>(pool, ov::element::f32);
        auto fq =
            ov::test::utils::make_fake_quantize(convert, ov::element::f32, 256, {}, {0.0f}, {127.0f}, {0.0f}, {255.0f});
        auto convert_u8 = std::make_shared<ov::op::v0::Convert>(fq, ov::element::u8);
        function = std::make_shared<ov::Model>(ov::OutputVector{convert_u8},
                                               ov::ParameterVector{param},
                                               "AvgPoolFakeQuantize");
    }

    // The reference AvgPool adds up the window in the input type, so the sum must stay below 256.
    // Multiples of 8 keep the average of a 2x2 or 2x2x2 window an integer, so the result does not depend
    // on how the pooling rounds.
    void generate_inputs(const std::vector<ov::Shape>& target_shapes) override {
        inputs.clear();
        ov::Tensor tensor(ov::element::u8, target_shapes[0]);
        auto* data = tensor.data<uint8_t>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            data[i] = static_cast<uint8_t>(8 * ((i * 7) % 4));
        }
        inputs.insert({function->get_parameters()[0], tensor});
    }
};

TEST_P(AvgPoolFakeQuantizeTest, CompareWithRefs) {
    run();
}

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolFakeQuantize,
                         AvgPoolFakeQuantizeTest,
                         ::testing::Values(
                             // An odd input size gives the same output shape with and without dilation
                             AvgPoolFakeQuantizeParams{{1, 3, 9, 9}, {2, 2}, ov::op::RoundingType::FLOOR},
                             AvgPoolFakeQuantizeParams{{1, 3, 9, 9}, {1, 1}, ov::op::RoundingType::FLOOR},
                             // ACL does not run an AvgPool with CEIL rounding in NCHW
                             AvgPoolFakeQuantizeParams{{1, 1, 8, 8}, {1, 1}, ov::op::RoundingType::CEIL},
                             AvgPoolFakeQuantizeParams{{1, 3, 4, 8, 8}, {1, 1, 1}, ov::op::RoundingType::FLOOR},
                             AvgPoolFakeQuantizeParams{{1, 3, 5, 9, 9}, {2, 2, 2}, ov::op::RoundingType::FLOOR}),
                         AvgPoolFakeQuantizeTest::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
