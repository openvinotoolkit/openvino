// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/tensor.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

#if defined(OPENVINO_ARCH_X86_64)
#    include <cpu/x64/cpu_isa_traits.hpp>
#endif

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
 * On ARM the test also checks that the FakeQuantize is fused only when the AvgPool runs on ACL.
 * On x64 the test also checks the FakeQuantize is fused only when the AvgPool runs on the int8 jit pooling.
 */
using AvgPoolFakeQuantizeParams = std::tuple<InputShape,            // input shape
                                             ov::Strides,           // dilations
                                             ov::op::RoundingType,  // rounding type
                                             std::optional<bool>>;  // fused into acl_I8 on ARM, if checked

class AvgPoolFakeQuantizeTest : public testing::WithParamInterface<AvgPoolFakeQuantizeParams>,
                                virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<AvgPoolFakeQuantizeParams>& obj) {
        const auto& [input_shape, dilations, rounding, fused_on_arm] = obj.param;
        std::ostringstream result;
        result << "IS=" << ov::test::utils::partialShape2str({input_shape.first}) << "_TS=";
        for (const auto& shape : input_shape.second) {
            result << ov::test::utils::vec2str(shape) << "_";
        }
        result << "dilations=" << ov::test::utils::vec2str(dilations)
               << "_rounding=" << rounding << "_fusedOnARM=" << (fused_on_arm ? std::to_string(*fused_on_arm) : "any");
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        const auto& [input_shape, dilations, rounding, fused_on_arm] = GetParam();
        init_input_shapes({input_shape});
        const size_t spatial_dims = inputDynamicShapes.front().size() - 2;

        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, inputDynamicShapes.front());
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
#if defined(OPENVINO_ARCH_ARM64)
    const auto& fused_on_arm = std::get<3>(GetParam());
    const auto pools = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Pooling"});
    ASSERT_EQ(pools.size(), 1U);
    const auto impl_type = pools.front()->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
    if (!fused_on_arm.has_value()) {
        return;
    }
    if (*fused_on_arm) {
        EXPECT_EQ(impl_type, "acl_I8");
        CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", 0);
    } else {
        EXPECT_NE(impl_type, "acl_I8");
        CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", 1);
    }
#endif
#if defined(OPENVINO_ARCH_X86_64)
    // Mirrors Pooling::canFuse
    const auto& dilations = std::get<1>(GetParam());
    const bool dilated = std::any_of(dilations.begin(), dilations.end(), [](const size_t d) {
        return d != 1;
    });
    const auto in_dims = function->get_parameters()[0]->get_partial_shape().get_min_shape();
    const auto out_dims = function->get_results()[0]->get_input_partial_shape(0).get_min_shape();
    auto at_least_one = [](const size_t d) {
        return std::max<size_t>(d, 1);
    };
    size_t work = at_least_one(in_dims[0]) * at_least_one(in_dims[1]);
    for (size_t i = 2; i < in_dims.size(); i++) {
        work *= std::min(at_least_one(in_dims[i]), at_least_one(out_dims[i]));
    }
    const bool fused = !dilated && (dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core) || work >= 16);
    CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", fused ? 0 : 1);
#endif
}

namespace {

// The ARM fusion of the small cases below is not checked
const std::optional<bool> unchecked = std::nullopt;

InputShape static_shape(const ov::Shape& shape) {
    return {{}, {shape}};
}

using Params = AvgPoolFakeQuantizeParams;
constexpr auto FLOOR = ov::op::RoundingType::FLOOR;
constexpr auto CEIL = ov::op::RoundingType::CEIL;

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolFakeQuantize,
                         AvgPoolFakeQuantizeTest,
                         ::testing::Values(
                             // An odd input size gives the same output shape with and without dilation
                             Params{static_shape({1, 3, 9, 9}), {2, 2}, FLOOR, false},
                             // Runs on ACL on ARM, so the FakeQuantize stays fused
                             Params{static_shape({1, 3, 9, 9}), {1, 1}, FLOOR, true},
                             // ACL does not run an AvgPool with CEIL rounding in NCHW
                             Params{static_shape({1, 1, 8, 8}), {1, 1}, CEIL, false},
                             Params{static_shape({1, 3, 4, 8, 8}), {1, 1, 1}, FLOOR, false},
                             Params{static_shape({1, 3, 5, 9, 9}), {2, 2, 2}, FLOOR, false},
                             // < 16 elements: not fused on x64 without AVX-512 (openvinotoolkit/openvino#41022)
                             Params{static_shape({1, 3, 2, 2}), {1, 1}, FLOOR, unchecked},
                             Params{static_shape({1, 15, 2, 2}), {1, 1}, FLOOR, unchecked},
                             Params{static_shape({1, 1, 2, 16}), {1, 1}, FLOOR, unchecked},
                             // 16 elements: fused
                             Params{static_shape({1, 16, 2, 2}), {1, 1}, FLOOR, unchecked},
                             // Dynamic, min < 16 elements: not fused
                             Params{{{{1, 4}, 3, {2, 4}, {2, 4}}, {{1, 3, 2, 2}, {2, 3, 4, 4}, {1, 3, 2, 2}}},
                                    {1, 1},
                                    FLOOR,
                                    unchecked},
                             // Dynamic, min >= 16 elements: fused
                             Params{{{{1, 4}, 16, {2, 4}, {2, 4}}, {{1, 16, 2, 2}, {2, 16, 4, 4}, {1, 16, 2, 2}}},
                                    {1, 1},
                                    FLOOR,
                                    unchecked}),
                         AvgPoolFakeQuantizeTest::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
