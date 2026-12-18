// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exception.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::test {

namespace {

constexpr char execution_failure[] = "Injected failure after evaluating the dynamic prefix";
constexpr float failing_input_sum = 36.0f;

class ThrowOnSum : public ov::op::Op {
public:
    const ov::DiscreteTypeInfo& get_type_info() const override {
        static const ov::DiscreteTypeInfo type_info{"ThrowOnSum", "extension", &ov::op::Op::get_type_info_static()};
        return type_info;
    }

    explicit ThrowOnSum(const ov::Output<ov::Node>& input) : Op({input}) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        check_new_args_count(this, inputs);
        return std::make_shared<ThrowOnSum>(inputs[0]);
    }

    bool has_evaluate() const override {
        return true;
    }

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
        OPENVINO_ASSERT(inputs[0].data<const float>()[0] != failing_input_sum, execution_failure);
        inputs[0].copy_to(outputs[0]);
        return true;
    }
};

// ReadyDynamic requires at least 10 executable nodes per sync point and two available threads.
// Keep the Softmax chains and thread configuration below to exercise that path. With fewer
// available threads or a sequential backend, ParallelUpdate still tests recovery, but not parallel preparation.
constexpr size_t parallel_padding_nodes = 12;
const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32),
                        ov::inference_num_threads(2),
                        ov::streams::num(1)};

std::shared_ptr<ov::Node> sum(const ov::Output<ov::Node>& input) {
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 1});
    return std::make_shared<ov::op::v1::ReduceSum>(input, axes);
}

std::shared_ptr<ov::Node> zero_sum(const ov::Output<ov::Node>& input) {
    auto zero = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f});
    return std::make_shared<ov::op::v1::Multiply>(sum(input), zero);
}

std::shared_ptr<ov::Model> make_model(bool parallel_update) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto trigger = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1});
    auto relu = std::make_shared<ov::op::v0::Relu>(data);
    auto scalar_shape = ov::op::v0::Constant::create(ov::element::i64, {2}, {1, 1});
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(sum(relu), scalar_shape, false);
    auto probe = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{trigger, reshaped}, 1);
    std::shared_ptr<ov::Node> output = std::make_shared<ov::op::v1::Add>(relu, zero_sum(probe));
    if (parallel_update) {
        ov::Output<ov::Node> padding = data;
        for (size_t index = 0; index < parallel_padding_nodes; ++index) {
            padding = std::make_shared<ov::op::v8::Softmax>(padding, 1);
        }
        output = std::make_shared<ov::op::v1::Add>(output, zero_sum(padding));
    }
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{data, trigger});
}

void set_data(ov::InferRequest& request, size_t rows) {
    auto data = request.get_input_tensor(0);
    data.set_shape({rows, 4});
    for (size_t index = 0; index < data.get_size(); ++index) {
        data.data<float>()[index] = static_cast<float>(index + 1);
    }
}

ov::Tensor infer(ov::InferRequest& request, size_t rows) {
    set_data(request, rows);
    auto trigger = request.get_input_tensor(1);
    trigger.set_shape({rows, 1});
    std::fill_n(trigger.data<float>(), rows, 0.0f);
    request.infer();
    return request.get_output_tensor();
}

class FailedInferRecoveryCPUTest : public testing::TestWithParam<bool> {};

TEST_P(FailedInferRecoveryCPUTest, ValidInferenceAfterShapeInferenceFailure) {
    ov::Core core;
    const auto model = make_model(GetParam());
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_CPU, config);
    auto request = compiled.create_infer_request();
    auto reference = core.compile_model(model, ov::test::utils::DEVICE_CPU, config).create_infer_request();
    const auto expected = infer(reference, 1);

    ov::test::utils::compare(expected, infer(request, 1), 0.0, 0.0);
    ASSERT_THROW(infer(request, 2), ov::Exception);
    ov::test::utils::compare(expected, infer(request, 1), 0.0, 0.0);

    ASSERT_THROW(infer(request, 2), ov::Exception);
    auto new_request = compiled.create_infer_request();
    ov::test::utils::compare(expected, infer(new_request, 1), 0.0, 0.0);
}

TEST_P(FailedInferRecoveryCPUTest, ValidInferenceAfterExecutionFailure) {
    ov::Core core;
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto relu = std::make_shared<ov::op::v0::Relu>(data);
    auto checked_sum = std::make_shared<ThrowOnSum>(sum(relu));
    ov::Output<ov::Node> output = std::make_shared<ov::op::v1::Add>(data, checked_sum);
    if (GetParam()) {
        for (size_t index = 0; index < parallel_padding_nodes; ++index) {
            output = std::make_shared<ov::op::v8::Softmax>(output, 1);
        }
    }
    auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{data});
    auto request = core.compile_model(model, ov::test::utils::DEVICE_CPU, config).create_infer_request();
    auto reference = core.compile_model(model, ov::test::utils::DEVICE_CPU, config).create_infer_request();
    set_data(reference, 1);
    reference.infer();
    const auto expected = reference.get_output_tensor();

    set_data(request, 1);
    request.infer();
    ov::test::utils::compare(expected, request.get_output_tensor(), 0.0, 0.0);

    set_data(request, 2);
    try {
        request.infer();
        FAIL() << "Expected an execution failure";
    } catch (const ov::Exception& error) {
        ASSERT_NE(std::string(error.what()).find(execution_failure), std::string::npos) << error.what();
    }

    set_data(request, 1);
    request.infer();
    ASSERT_EQ(expected.get_shape(), request.get_output_tensor().get_shape());
    ov::test::utils::compare(expected, request.get_output_tensor(), 0.0, 0.0);
}

INSTANTIATE_TEST_SUITE_P(smoke_FailedInferRecovery,
                         FailedInferRecoveryCPUTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "ParallelUpdate" : "SequentialUpdate";
                         });

}  // namespace
}  // namespace ov::test
