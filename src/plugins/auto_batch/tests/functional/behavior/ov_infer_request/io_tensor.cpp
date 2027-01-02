// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/ov_infer_request/io_tensor.hpp"

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"

using namespace ov::test::behavior;

namespace {
auto AutoBatchConfigs = []() {
    return std::vector<ov::AnyMap>{
        // explicit batch size 4 to avoid fallback to no auto-batching
        {{ov::device::priorities.name(), std::string(ov::test::utils::DEVICE_TEMPLATE) + "(4)"},
         // no timeout to avoid increasing the test time
         {ov::auto_batch_timeout(0)}}};
};

std::vector<ov::element::Type> prcs = {
    ov::element::boolean,
    ov::element::bf16,
    ov::element::f16,
    ov::element::f32,
    ov::element::f64,
    ov::element::i4,
    ov::element::i8,
    ov::element::i16,
    ov::element::i32,
    ov::element::i64,
    ov::element::u1,
    ov::element::u4,
    ov::element::u8,
    ov::element::u16,
    ov::element::u32,
    ov::element::u64,
};

std::vector<ov::element::Type> supported_input_prcs = {ov::element::boolean,
                                                       ov::element::f16,
                                                       ov::element::f32,
                                                       ov::element::f64,
                                                       ov::element::i8,
                                                       ov::element::i16,
                                                       ov::element::i32,
                                                       ov::element::i64,
                                                       ov::element::u8,
                                                       ov::element::u16,
                                                       ov::element::u32,
                                                       ov::element::u64};

INSTANTIATE_TEST_SUITE_P(smoke_AutoBatch_BehaviorTests,
                         OVInferRequestIOTensorTest,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_BATCH),
                                            ::testing::ValuesIn(AutoBatchConfigs())),
                         OVInferRequestIOTensorTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AutoBatch_BehaviorTests,
                         OVInferRequestIOTensorSetPrecisionTest,
                         ::testing::Combine(::testing::ValuesIn(prcs),
                                            ::testing::Values(ov::test::utils::DEVICE_BATCH),
                                            ::testing::ValuesIn(AutoBatchConfigs())),
                         OVInferRequestIOTensorSetPrecisionTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AutoBatch_BehaviorTests,
                         OVInferRequestCheckTensorPrecision,
                         ::testing::Combine(::testing::ValuesIn(supported_input_prcs),
                                            ::testing::Values(ov::test::utils::DEVICE_BATCH),
                                            ::testing::ValuesIn(AutoBatchConfigs())),
                         OVInferRequestCheckTensorPrecision::getTestCaseName);

// The instances above run one request, so they end by the batch timeout and never run a full batch.
TEST(smoke_AutoBatchPassThroughTest, OutputsOfFullBatch) {
    constexpr size_t batch_size = 4;
    const ov::Shape shape{1, 2, 2, 2};
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    // outputs: 0 = x (not set), 1 = x (set), 2 = relu(x)
    auto model = std::make_shared<ov::Model>(ov::OutputVector{param->output(0), param->output(0), relu->output(0)},
                                             ov::ParameterVector{param});
    const ov::AnyMap config{{ov::device::priorities.name(), std::string(ov::test::utils::DEVICE_TEMPLATE) + "(4)"},
                            {ov::auto_batch_timeout(5000)}};
    auto compiled_model =
        ov::test::utils::PluginCache::get().core()->compile_model(model, ov::test::utils::DEVICE_BATCH, config);
    std::vector<ov::InferRequest> requests;
    for (size_t i = 0; i < batch_size; ++i) {
        requests.push_back(compiled_model.create_infer_request());
    }

    const auto to_dense = [&shape](const ov::Tensor& tensor) {
        ov::Tensor dense(ov::element::f32, shape);
        tensor.copy_to(dense);
        return dense;
    };

    // the second iteration sets other tensors, which have gaps between the rows
    for (size_t iteration = 0; iteration < 2; ++iteration) {
        const ov::Shape storage_shape{1, 2, 2, iteration == 0 ? 2u : 4u};
        const ov::Coordinate begin{0, 0, 0, 0}, end{1, 2, 2, 2};
        std::vector<ov::Tensor> inputs, input_copies, outputs;
        for (size_t i = 0; i < batch_size; ++i) {
            const auto seed = static_cast<int>(iteration * batch_size + i) + 1;
            input_copies.push_back(
                ov::test::utils::create_and_fill_tensor(ov::element::f32,
                                                        shape,
                                                        ov::test::utils::InputGenerateData(-5, 10, 1, seed)));
            inputs.emplace_back(ov::Tensor(ov::element::f32, storage_shape), begin, end);
            input_copies[i].copy_to(inputs[i]);
            ov::Tensor output_storage(ov::element::f32, storage_shape);
            std::fill_n(output_storage.data<float>(), output_storage.get_size(), -100.f);
            outputs.emplace_back(output_storage, begin, end);
            requests[i].set_input_tensor(inputs[i]);
            requests[i].set_output_tensor(1, outputs[i]);
            requests[i].start_async();
        }
        for (size_t i = 0; i < batch_size; ++i) {
            // shorter than the batch timeout, so it passes only if the requests run as one batch
            ASSERT_TRUE(requests[i].wait_for(std::chrono::seconds(3)));
            ov::TensorVector expected(model->get_results().size());
            ASSERT_TRUE(model->evaluate(expected, {input_copies[i]}));

            EXPECT_EQ(requests[i].get_output_tensor(0).data(), inputs[i].data());
            EXPECT_EQ(requests[i].get_output_tensor(1).data(), outputs[i].data());
            ov::test::utils::compare(input_copies[i], to_dense(inputs[i]), 0.0, 0.0);
            ov::test::utils::compare(expected[0], to_dense(requests[i].get_output_tensor(0)), 0.0, 0.0);
            ov::test::utils::compare(expected[1], to_dense(outputs[i]), 0.0, 0.0);
            ov::test::utils::compare(expected[2], requests[i].get_output_tensor(2));
        }
    }
}

TEST(smoke_AutoBatchPassThroughTest, OutputSetWithOtherStridesAtSameAddress) {
    const ov::Shape shape{1, 2, 2};
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{param}, ov::ParameterVector{param});
    // one request, so the batch is not collected and the request without batching is used
    const ov::AnyMap config{{ov::device::priorities.name(), std::string(ov::test::utils::DEVICE_TEMPLATE) + "(4)"},
                            {ov::auto_batch_timeout(0)}};
    auto request = ov::test::utils::PluginCache::get()
                       .core()
                       ->compile_model(model, ov::test::utils::DEVICE_BATCH, config)
                       .create_infer_request();
    std::vector<float> values{1, 2, 3, 4};
    std::vector<float> memory(8, -100.f);
    request.set_input_tensor(ov::Tensor(ov::element::f32, shape, values.data()));
    request.set_output_tensor(
        ov::Tensor(ov::element::f32, shape, memory.data(), {6 * sizeof(float), 3 * sizeof(float), sizeof(float)}));
    request.infer();

    request.set_output_tensor(ov::Tensor(ov::element::f32, shape, memory.data()));
    request.infer();

    EXPECT_EQ(std::vector<float>(memory.begin(), memory.begin() + values.size()), values);
}

}  // namespace
