// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/single_op/inverse.hpp"

#include <numeric>
#include <random>
#include <type_traits>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/inverse.hpp"

using namespace ov::test;

namespace ov {
namespace test {
std::string InverseLayerTest::getTestCaseName(const testing::TestParamInfo<InverseTestParams>& obj) {
    const auto& [input_shape, element_type, adjoint, seed, device_name] = obj.param;

    const char separator = '_';
    std::ostringstream result;
    result << "IS=" << input_shape[0].first.to_string() << separator;
    result << "dtype=" << element_type.to_string() << separator;
    result << "adjoint=" << ov::test::utils::bool2str(adjoint) << separator;
    result << "seed=" << seed << separator;
    result << "device=" << device_name;

    return result.str();
}

void InverseLayerTest::SetUp() {
    const auto& [input_shape, element_type, adjoint, _m_seed, _targetDevice] = GetParam();
    m_seed = _m_seed;
    targetDevice = _targetDevice;

    init_input_shapes(input_shape);

    const auto data = std::make_shared<ov::op::v0::Parameter>(element_type, input_shape[0].first);
    data->set_friendly_name("data");

    const auto inverse = std::make_shared<ov::op::v14::Inverse>(data, adjoint);

    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(inverse)};
    function = std::make_shared<ov::Model>(results, ParameterVector{data}, "InverseTestCPU");
}

void InverseLayerTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto& func_inputs = function->inputs();
    const auto& func_input = func_inputs[0];
    const auto& name = func_input.get_node()->get_friendly_name();
    const auto& in_prc = func_input.get_element_type();

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = 5;
    in_data.range = 5;
    in_data.resolution = 1;
    in_data.seed = m_seed;
    const auto& shape = targetInputStaticShapes[0];
    auto tensor = ov::test::utils::create_and_fill_tensor(in_prc, shape, in_data);

    // Purely random matrices can be close to singular, and then rounding differences between compilers and platforms
    // decide the result. A dominant value in every row makes the matrices well-conditioned. It is placed off the
    // diagonal, so pivoting is still needed.
    const auto add_dominant_values = [&](auto* values) {
        const auto side = shape.back();
        for (size_t row = 0; row < ov::shape_size(shape) / side; ++row) {
            auto& value = values[row * side + (row + 1) % side];
            value = static_cast<std::decay_t<decltype(value)>>(static_cast<float>(value) + 10.0f * side);
        }
    };
    if (in_prc == ov::element::f32) {
        add_dominant_values(tensor.data<float>());
    } else if (in_prc == ov::element::f16) {
        add_dominant_values(tensor.data<ov::float16>());
    } else if (in_prc == ov::element::bf16) {
        add_dominant_values(tensor.data<ov::bfloat16>());
    } else {
        OPENVINO_THROW("Unsupported element type: ", in_prc);
    }
    inputs.insert({func_input.get_node_shared_ptr(), tensor});
}
}  // namespace test
}  // namespace ov
