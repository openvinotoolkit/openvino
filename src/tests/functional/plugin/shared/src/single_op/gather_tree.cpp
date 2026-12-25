// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/single_op/gather_tree.hpp"

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/gather_tree.hpp"

namespace ov {
namespace test {
using ov::test::utils::InputLayerType;

std::string GatherTreeLayerTest::getTestCaseName(const testing::TestParamInfo<GatherTreeParamsTuple> &obj) {
    const auto& [input_shape, secondary_input_type, model_type, device_name] = obj.param;

    std::ostringstream result;
    result << "IS=" << ov::test::utils::vec2str(input_shape) << "_";
    result << "secondary_input_type=" << secondary_input_type << "_";
    result << "netPRC=" << model_type.get_type_name() << "_";
    result << "trgDev=" << device_name;
    return result.str();
}

void GatherTreeLayerTest::SetUp() {
    const auto& [input_shape, secondary_input_type, model_type, _targetDevice] = GetParam();
    targetDevice = _targetDevice;

    std::vector<ov::Shape> input_shapes_static {input_shape};
    std::vector<ov::Shape> constant_shapes_static;
    if (InputLayerType::PARAMETER == secondary_input_type) {
        input_shapes_static.push_back(input_shape);
        input_shapes_static.push_back(ov::Shape{input_shape.at(1)});
        input_shapes_static.push_back(ov::Shape());
    } else {
        constant_shapes_static.push_back(input_shape);
        constant_shapes_static.push_back(ov::Shape{input_shape.at(1)});
        constant_shapes_static.push_back(ov::Shape());
    }
    init_input_shapes(ov::test::static_shapes_to_test_representation(input_shapes_static));

    ov::ParameterVector params;
    ov::NodeVector inputs;
    for (const auto& shape : inputDynamicShapes) {
        auto param = std::make_shared<ov::op::v0::Parameter>(model_type, shape);
        params.push_back(param);
        inputs.push_back(param);
    }

    for (const auto& shape : constant_shapes_static) {
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = 1;
        in_data.range = input_shape.at(2) - 2;
        auto tensor = ov::test::utils::create_and_fill_tensor(model_type, shape, in_data);
        auto constant = std::make_shared<ov::op::v0::Constant>(tensor);
        inputs.push_back(constant);
    }

    auto gt = std::make_shared<ov::op::v1::GatherTree>(inputs[0], inputs[1], inputs[2], inputs[3]);

    auto result = std::make_shared<ov::op::v0::Result>(gt);

    function = std::make_shared<ov::Model>(result, params, "GatherTree");
}

namespace {
double get_value(const ov::Tensor& tensor, size_t idx) {
    switch (tensor.get_element_type()) {
    case ov::element::f32:
        return tensor.data<const float>()[idx];
    case ov::element::f16:
        return static_cast<float>(tensor.data<const ov::float16>()[idx]);
    case ov::element::i32:
        return tensor.data<const int32_t>()[idx];
    default:
        OPENVINO_THROW("Unsupported element type: ", tensor.get_element_type());
    }
}

void set_value(ov::Tensor& tensor, size_t idx, size_t value) {
    switch (tensor.get_element_type()) {
    case ov::element::f32:
        tensor.data<float>()[idx] = static_cast<float>(value);
        break;
    case ov::element::f16:
        tensor.data<ov::float16>()[idx] = static_cast<float>(value);
        break;
    case ov::element::i32:
        tensor.data<int32_t>()[idx] = static_cast<int32_t>(value);
        break;
    default:
        OPENVINO_THROW("Unsupported element type: ", tensor.get_element_type());
    }
}
}  // namespace

void GatherTreeZeroSeqLenLayerTest::SetUp() {
    GatherTreeLayerTest::SetUp();
    ASSERT_EQ(function->get_parameters().size(), 4)
        << "GatherTreeZeroSeqLenLayerTest requires InputLayerType::PARAMETER";
}

void GatherTreeZeroSeqLenLayerTest::infer_and_compare() {
    for (const auto& input : inputs) {
        inferRequest.set_tensor(input.first, input.second);
    }
    inferRequest.infer();
    std::vector<ov::Tensor> actual_outputs;
    for (const auto& output : function->outputs()) {
        actual_outputs.push_back(inferRequest.get_tensor(output));
    }
    compare(calculate_refs(), actual_outputs);
}

void GatherTreeZeroSeqLenLayerTest::run_with_reused_request() {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    compile_model();
    inferRequest = compiledModel.create_infer_request();

    // step_ids: [MAX_TIME, BATCH_SIZE, BEAM_WIDTH]
    const auto& shape = targetStaticShapes.front().front();
    const size_t max_time = shape.at(0);
    const size_t batch_size = shape.at(1);
    const size_t beam_width = shape.at(2);
    const auto& params = function->get_parameters();

    generate_inputs(targetStaticShapes.front());
    // step_ids are in [0, BEAM_WIDTH - 1], so with an end_token outside that range and every max_seq_len set to
    // MAX_TIME, no output of the first inference is end_token.
    set_value(inputs.at(params[3]), 0, beam_width + 1);
    auto& max_seq_len = inputs.at(params[2]);
    for (size_t batch = 0; batch < batch_size; batch++) {
        set_value(max_seq_len, batch, max_time);
    }
    infer_and_compare();

    // Same request: the beams of every other batch now have no decoded steps.
    ov::Tensor zero_seq_len(max_seq_len.get_element_type(), max_seq_len.get_shape());
    max_seq_len.copy_to(zero_seq_len);
    for (size_t batch = 0; batch < batch_size; batch += 2) {
        set_value(zero_seq_len, batch, 0);
    }
    inputs[params[2]] = zero_seq_len;
    infer_and_compare();

    const auto end_token = get_value(inputs.at(params[3]), 0);
    const auto output = inferRequest.get_tensor(function->output(0));
    for (size_t time = 0; time < max_time; time++) {
        for (size_t batch = 0; batch < batch_size; batch += 2) {
            for (size_t beam = 0; beam < beam_width; beam++) {
                const size_t idx = (time * batch_size + batch) * beam_width + beam;
                ASSERT_EQ(get_value(output, idx), end_token)
                    << "time " << time << ", batch " << batch << ", beam " << beam;
            }
        }
    }
}
} // namespace test
} // namespace ov
