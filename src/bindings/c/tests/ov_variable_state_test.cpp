// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/ops.hpp"
#include "openvino/pass/serialize.hpp"
#include "ov_test.hpp"

namespace {
const std::string stateful_xml_name = "test_stateful_model.xml";
const std::string stateful_bin_name = "test_stateful_model.bin";
const std::string state_name = "state_0";
constexpr size_t state_size = 4;

// state = state + input; the model output is the updated state.
void generate_stateful_model() {
    auto variable = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::Shape{1, state_size}, ov::element::f32, state_name});
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, state_size});
    auto init =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, state_size}, std::vector<float>(state_size));
    auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
    auto add = std::make_shared<ov::op::v1::Add>(read, param);
    auto assign = std::make_shared<ov::op::v6::Assign>(add, variable);
    auto result = std::make_shared<ov::op::v0::Result>(add);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result},
                                             ov::SinkVector{assign},
                                             ov::ParameterVector{param},
                                             "stateful");
    ov::serialize(model, stateful_xml_name, stateful_bin_name);
}

ov_tensor_t* create_filled_tensor(float value) {
    int64_t dims[] = {1, static_cast<int64_t>(state_size)};
    ov_shape_t shape = {0, nullptr};
    EXPECT_EQ(ov_status_e::OK, ov_shape_create(2, dims, &shape));
    ov_tensor_t* tensor = nullptr;
    EXPECT_EQ(ov_status_e::OK, ov_tensor_create(ov_element_type_e::F32, shape, &tensor));
    ov_shape_free(&shape);
    void* data = nullptr;
    EXPECT_EQ(ov_status_e::OK, ov_tensor_data(tensor, &data));
    std::fill_n(static_cast<float*>(data), state_size, value);
    return tensor;
}

void expect_tensor_filled(const ov_tensor_t* tensor, float value) {
    void* data = nullptr;
    ASSERT_EQ(ov_status_e::OK, ov_tensor_data(tensor, &data));
    for (size_t i = 0; i < state_size; i++) {
        EXPECT_EQ(value, static_cast<const float*>(data)[i]);
    }
}
}  // namespace

class ov_variable_state_test : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        generate_stateful_model();
        OV_ASSERT_OK(ov_core_create(&core));
        OV_ASSERT_OK(ov_core_read_model(core, stateful_xml_name.c_str(), stateful_bin_name.c_str(), &model));
        OV_ASSERT_OK(ov_core_compile_model(core, model, GetParam().c_str(), 0, &compiled_model));
        OV_ASSERT_OK(ov_compiled_model_create_infer_request(compiled_model, &infer_request));
        input_tensor = create_filled_tensor(1.0f);
        OV_ASSERT_OK(ov_infer_request_set_input_tensor(infer_request, input_tensor));
    }

    void TearDown() override {
        ov_variable_state_list_free(&states);
        ov_tensor_free(input_tensor);
        ov_infer_request_free(infer_request);
        ov_compiled_model_free(compiled_model);
        ov_model_free(model);
        ov_core_free(core);
        std::remove(stateful_xml_name.c_str());
        std::remove(stateful_bin_name.c_str());
    }

    ov_core_t* core = nullptr;
    ov_model_t* model = nullptr;
    ov_compiled_model_t* compiled_model = nullptr;
    ov_infer_request_t* infer_request = nullptr;
    ov_tensor_t* input_tensor = nullptr;
    ov_variable_state_list_t states = {nullptr, 0};
};

INSTANTIATE_TEST_SUITE_P(ov_variable_state, ov_variable_state_test, ::testing::Values("CPU"));

TEST_P(ov_variable_state_test, query_state_and_get_name) {
    OV_ASSERT_OK(ov_infer_request_query_state(infer_request, &states));
    ASSERT_EQ(1u, states.size);
    char* name = nullptr;
    OV_EXPECT_OK(ov_variable_state_get_name(states.states[0], &name));
    EXPECT_EQ(state_name, name);
    ov_free(name);
}

TEST_P(ov_variable_state_test, get_set_and_reset_state) {
    OV_ASSERT_OK(ov_infer_request_query_state(infer_request, &states));
    ASSERT_EQ(1u, states.size);

    OV_ASSERT_OK(ov_infer_request_infer(infer_request));
    OV_ASSERT_OK(ov_infer_request_infer(infer_request));
    ov_tensor_t* state_tensor = nullptr;
    OV_ASSERT_OK(ov_variable_state_get_state(states.states[0], &state_tensor));
    expect_tensor_filled(state_tensor, 2.0f);
    ov_tensor_free(state_tensor);

    OV_ASSERT_OK(ov_variable_state_reset(states.states[0]));
    OV_ASSERT_OK(ov_variable_state_get_state(states.states[0], &state_tensor));
    expect_tensor_filled(state_tensor, 0.0f);
    ov_tensor_free(state_tensor);

    ov_tensor_t* new_state = create_filled_tensor(5.0f);
    OV_ASSERT_OK(ov_variable_state_set_state(states.states[0], new_state));
    ov_tensor_free(new_state);
    OV_ASSERT_OK(ov_infer_request_infer(infer_request));
    OV_ASSERT_OK(ov_variable_state_get_state(states.states[0], &state_tensor));
    expect_tensor_filled(state_tensor, 6.0f);
    ov_tensor_free(state_tensor);
}

TEST_P(ov_variable_state_test, infer_request_reset_state) {
    OV_ASSERT_OK(ov_infer_request_query_state(infer_request, &states));
    ASSERT_EQ(1u, states.size);

    OV_ASSERT_OK(ov_infer_request_infer(infer_request));
    OV_ASSERT_OK(ov_infer_request_reset_state(infer_request));
    ov_tensor_t* state_tensor = nullptr;
    OV_ASSERT_OK(ov_variable_state_get_state(states.states[0], &state_tensor));
    expect_tensor_filled(state_tensor, 0.0f);
    ov_tensor_free(state_tensor);
}

TEST(ov_variable_state_invalid_args, null_arguments) {
    ov_variable_state_list_t list = {nullptr, 0};
    char* name = nullptr;
    ov_tensor_t* tensor = nullptr;
    OV_EXPECT_NOT_OK(ov_infer_request_query_state(nullptr, &list));
    OV_EXPECT_NOT_OK(ov_variable_state_get_name(nullptr, &name));
    OV_EXPECT_NOT_OK(ov_variable_state_get_state(nullptr, &tensor));
    OV_EXPECT_NOT_OK(ov_variable_state_set_state(nullptr, nullptr));
    OV_EXPECT_NOT_OK(ov_variable_state_reset(nullptr));
    ov_variable_state_list_free(nullptr);
    ov_variable_state_list_free(&list);
}
