// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <utility>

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
#include "shared_test_classes/base/ov_subgraph.hpp"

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

    explicit ThrowOnSum(const ov::Output<ov::Node>& input, std::function<void()> cancel = {})
        : Op({input}),
          cancel(std::move(cancel)) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        check_new_args_count(this, inputs);
        return std::make_shared<ThrowOnSum>(inputs[0], cancel);
    }

    bool has_evaluate() const override {
        return true;
    }

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
        if (inputs[0].data<const float>()[0] == failing_input_sum) {
            OPENVINO_ASSERT(cancel, execution_failure);
            cancel();
        }
        inputs[0].copy_to(outputs[0]);
        return true;
    }

private:
    std::function<void()> cancel;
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

ov::Tensor infer_with_trigger(ov::InferRequest& request, size_t rows) {
    set_data(request, rows);
    auto trigger = request.get_input_tensor(1);
    trigger.set_shape({rows, 1});
    std::fill_n(trigger.data<float>(), rows, 0.0f);
    request.infer();
    return request.get_output_tensor();
}

class FailedInferRecoveryCPUTest : public testing::WithParamInterface<bool>, public SubgraphBaseTest {
protected:
    ov::InferRequest prepare_requests(const std::shared_ptr<ov::Model>& model) {
        function = model;
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration = config;
        abs_threshold = 0.0;
        rel_threshold = 0.0;
        compile_model();
        inferRequest = compiledModel.create_infer_request();
        return core->compile_model(function, targetDevice, configuration).create_infer_request();
    }

    void compare_output(const ov::Tensor& expected, const ov::Tensor& actual) {
        ASSERT_EQ(expected.get_shape(), actual.get_shape());
        compare({expected}, {actual});
    }
};

TEST_P(FailedInferRecoveryCPUTest, ValidInferenceAfterShapeInferenceFailure) {
    auto reference = prepare_requests(make_model(GetParam()));
    const auto expected = infer_with_trigger(reference, 1);

    compare_output(expected, infer_with_trigger(inferRequest, 1));
    ASSERT_THROW(infer_with_trigger(inferRequest, 2), ov::Exception);
    compare_output(expected, infer_with_trigger(inferRequest, 1));

    ASSERT_THROW(infer_with_trigger(inferRequest, 2), ov::Exception);
    auto new_request = compiledModel.create_infer_request();
    compare_output(expected, infer_with_trigger(new_request, 1));
}

std::shared_ptr<ov::Model> make_execution_model(bool parallel_update, const std::function<void()>& cancel = {}) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto relu = std::make_shared<ov::op::v0::Relu>(data);
    auto checked_sum = std::make_shared<ThrowOnSum>(sum(relu), cancel);
    ov::Output<ov::Node> output = std::make_shared<ov::op::v1::Add>(data, checked_sum);
    if (parallel_update) {
        for (size_t index = 0; index < parallel_padding_nodes; ++index) {
            output = std::make_shared<ov::op::v8::Softmax>(output, 1);
        }
    }
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{data});
}

TEST_P(FailedInferRecoveryCPUTest, ValidInferenceAfterExecutionFailure) {
    auto reference = prepare_requests(make_execution_model(GetParam()));
    set_data(reference, 1);
    reference.infer();
    const auto expected = reference.get_output_tensor();

    set_data(inferRequest, 1);
    inferRequest.infer();
    compare_output(expected, inferRequest.get_output_tensor());

    set_data(inferRequest, 2);
    try {
        inferRequest.infer();
        FAIL() << "Expected an execution failure";
    } catch (const ov::Exception& error) {
        ASSERT_NE(std::string(error.what()).find(execution_failure), std::string::npos) << error.what();
    }

    set_data(inferRequest, 1);
    inferRequest.infer();
    compare_output(expected, inferRequest.get_output_tensor());
}

TEST_P(FailedInferRecoveryCPUTest, ValidInferenceAfterCancellation) {
    auto reference = prepare_requests(make_execution_model(GetParam(), [this] {
        inferRequest.cancel();
    }));
    set_data(reference, 1);
    reference.infer();
    const auto expected = reference.get_output_tensor();

    set_data(inferRequest, 1);
    inferRequest.infer();
    compare_output(expected, inferRequest.get_output_tensor());

    set_data(inferRequest, 2);
    inferRequest.start_async();
    ASSERT_THROW(inferRequest.wait(), ov::Cancelled);

    set_data(inferRequest, 1);
    inferRequest.infer();
    compare_output(expected, inferRequest.get_output_tensor());
}

// Single stream with a single thread runs infer() on the caller thread through the optimized path.
const ov::AnyMap single_thread_config{ov::hint::inference_precision(ov::element::f32),
                                      ov::inference_num_threads(1),
                                      ov::streams::num(1)};

TEST(smoke_FailedInferRecoverySingleThreadCPUTest, ValidInferenceAfterShapeInferenceFailure) {
    ov::Core core;
    auto compiled = core.compile_model(make_model(false), ov::test::utils::DEVICE_CPU, single_thread_config);
    auto request1 = compiled.create_infer_request();
    auto request2 = compiled.create_infer_request();

    const auto result = infer_with_trigger(request1, 1);
    ov::Tensor expected(result.get_element_type(), result.get_shape());
    result.copy_to(expected);

    ASSERT_THROW(infer_with_trigger(request1, 2), ov::Exception);

    for (auto* request : {&request2, &request1}) {
        const auto actual = infer_with_trigger(*request, 1);
        ASSERT_EQ(expected.get_shape(), actual.get_shape());
        for (size_t i = 0; i < expected.get_size(); ++i) {
            ASSERT_EQ(expected.data<float>()[i], actual.data<float>()[i]);
        }
    }
}

TEST(smoke_FailedInferRecoverySingleThreadCPUTest, ValidInferenceAfterExecutionFailure) {
    ov::Core core;
    auto compiled = core.compile_model(make_execution_model(false), ov::test::utils::DEVICE_CPU, single_thread_config);
    auto request1 = compiled.create_infer_request();
    auto request2 = compiled.create_infer_request();

    auto infer_with = [](ov::InferRequest& request, float value) {
        auto data = request.get_input_tensor(0);
        data.set_shape({1, 4});
        std::fill_n(data.data<float>(), 4, value);
        request.infer();
    };
    // Output is data + sum(data), see make_execution_model().
    auto check_output = [](ov::InferRequest& request, float value) {
        auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (ov::Shape{1, 4}));
        for (size_t i = 0; i < output.get_size(); ++i) {
            ASSERT_EQ(output.data<float>()[i], value + 4 * value);
        }
    };

    infer_with(request1, 1.0f);
    check_output(request1, 1.0f);

    // 4 * 9 == failing_input_sum
    ASSERT_THROW(infer_with(request1, 9.0f), ov::Exception);

    infer_with(request2, 2.0f);
    check_output(request2, 2.0f);

    infer_with(request1, 3.0f);
    check_output(request1, 3.0f);
}

INSTANTIATE_TEST_SUITE_P(smoke_FailedInferRecovery,
                         FailedInferRecoveryCPUTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "ParallelUpdate" : "SequentialUpdate";
                         });

}  // namespace
}  // namespace ov::test
