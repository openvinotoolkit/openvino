// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "convert_model.hpp"
#include "openvino/frontend/exception.hpp"
#include "tf_utils.hpp"
#include "utils.hpp"

using namespace std;
using namespace ov::frontend;

// extract_subgraph() must reset the input index of previously-registered input places that are
// dropped while preserving is_input() on retained inputs and is_output() on retained outputs.
TEST(TensorFlowLiteExtractSubgraph, resets_old_input_places) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    auto model_filename =
        FrontEndTestUtils::make_model_path(string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + "2in_2out/2in_2out.tflite");
    InputModel::Ptr input_model;
    OV_ASSERT_NO_THROW(input_model = fe->load(model_filename));
    ASSERT_NE(input_model, nullptr);

    auto dropped = input_model->get_place_by_tensor_name("inputX1");
    auto kept = input_model->get_place_by_tensor_name("inputX2");
    ASSERT_NE(dropped, nullptr);
    ASSERT_NE(kept, nullptr);
    EXPECT_TRUE(dropped->is_input());
    EXPECT_TRUE(kept->is_input());

    // Re-root the model on inputX2 alone; inputX1 is dropped from the inputs.
    OV_ASSERT_NO_THROW(input_model->extract_subgraph({kept}, input_model->get_outputs()));

    EXPECT_FALSE(dropped->is_input()) << "extract_subgraph did not reset the dropped input place";
    EXPECT_TRUE(kept->is_input()) << "extract_subgraph cleared is_input() on the retained input place";
    const auto inputs = input_model->get_inputs();
    ASSERT_EQ(inputs.size(), 1u);
    EXPECT_EQ(inputs[0], kept);
    const auto outputs = input_model->get_outputs();
    ASSERT_FALSE(outputs.empty());
    for (const auto& out : outputs)
        EXPECT_TRUE(out->is_output()) << "extract_subgraph cleared is_output() on a retained output place";
}

// extract_subgraph() and override_all_inputs/outputs() must update both input and output place
// indices so dropped places stop reporting is_input()/is_output() and replacement places report
// true in the assigned sequential order.
TEST(TensorFlowLiteExtractSubgraph, updates_output_places_and_override_all) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    auto model_filename =
        FrontEndTestUtils::make_model_path(string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + "2in_2out/2in_2out.tflite");
    InputModel::Ptr input_model;
    OV_ASSERT_NO_THROW(input_model = fe->load(model_filename));
    ASSERT_NE(input_model, nullptr);

    auto input1 = input_model->get_place_by_tensor_name("inputX1");
    auto input2 = input_model->get_place_by_tensor_name("inputX2");
    auto dropped_out = input_model->get_place_by_tensor_name("pad");
    auto kept_out = input_model->get_place_by_tensor_name("sigmoid3b");
    ASSERT_NE(input1, nullptr);
    ASSERT_NE(input2, nullptr);
    ASSERT_NE(dropped_out, nullptr);
    ASSERT_NE(kept_out, nullptr);
    EXPECT_TRUE(dropped_out->is_output());
    EXPECT_TRUE(kept_out->is_output());

    OV_ASSERT_NO_THROW(input_model->extract_subgraph({input2}, {kept_out}));
    EXPECT_FALSE(input1->is_input());
    EXPECT_TRUE(input2->is_input());
    EXPECT_FALSE(dropped_out->is_output());
    EXPECT_TRUE(kept_out->is_output());
    const auto outputs = input_model->get_outputs();
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0], kept_out);

    // Override inputs and outputs in swapped order and verify sequential parameter/result order.
    OV_ASSERT_NO_THROW(input_model->override_all_inputs({input2, input1}));
    EXPECT_TRUE(input1->is_input());
    EXPECT_TRUE(input2->is_input());
    const auto reordered_inputs = input_model->get_inputs();
    ASSERT_EQ(reordered_inputs.size(), 2u);
    EXPECT_EQ(reordered_inputs[0], input2);
    EXPECT_EQ(reordered_inputs[1], input1);

    OV_ASSERT_NO_THROW(input_model->override_all_outputs({kept_out, dropped_out}));
    EXPECT_TRUE(dropped_out->is_output());
    EXPECT_TRUE(kept_out->is_output());
    const auto reordered_outputs = input_model->get_outputs();
    ASSERT_EQ(reordered_outputs.size(), 2u);
    EXPECT_EQ(reordered_outputs[0], kept_out);
    EXPECT_EQ(reordered_outputs[1], dropped_out);

    std::shared_ptr<ov::Model> model;
    OV_ASSERT_NO_THROW(model = fe->convert(input_model));
    ASSERT_NE(model, nullptr);
    ASSERT_EQ(model->inputs().size(), 2u);
    EXPECT_EQ(model->input(0).get_any_name(), "inputX2");
    EXPECT_EQ(model->input(1).get_any_name(), "inputX1");
    ASSERT_EQ(model->outputs().size(), 2u);
    EXPECT_EQ(model->output(0).get_any_name(), "sigmoid3b");
    EXPECT_EQ(model->output(1).get_any_name(), "pad");
}

// override_all_inputs() and override_all_outputs() must validate replacement places before
// clearing existing place indices, rejecting null/unexpected places without mutating model state.
TEST(TensorFlowLiteExtractSubgraph, rejects_invalid_place_without_mutating_existing_places) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    auto model_filename =
        FrontEndTestUtils::make_model_path(string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + "2in_2out/2in_2out.tflite");
    InputModel::Ptr input_model;
    OV_ASSERT_NO_THROW(input_model = fe->load(model_filename));
    ASSERT_NE(input_model, nullptr);

    auto input1 = input_model->get_place_by_tensor_name("inputX1");
    auto input2 = input_model->get_place_by_tensor_name("inputX2");
    auto out1 = input_model->get_place_by_tensor_name("pad");
    auto out2 = input_model->get_place_by_tensor_name("sigmoid3b");
    ASSERT_NE(input1, nullptr);
    ASSERT_NE(input2, nullptr);
    ASSERT_NE(out1, nullptr);
    ASSERT_NE(out2, nullptr);

    ASSERT_THROW(input_model->override_all_inputs({input2, nullptr}), ov::frontend::GeneralFailure);
    EXPECT_TRUE(input1->is_input());
    EXPECT_TRUE(input2->is_input());
    ASSERT_EQ(input_model->get_inputs().size(), 2u);
    EXPECT_EQ(input_model->get_inputs()[0], input1);
    EXPECT_EQ(input_model->get_inputs()[1], input2);

    ASSERT_THROW(input_model->override_all_outputs({out2, nullptr}), ov::frontend::GeneralFailure);
    EXPECT_TRUE(out1->is_output());
    EXPECT_TRUE(out2->is_output());
    ASSERT_EQ(input_model->get_outputs().size(), 2u);
    EXPECT_EQ(input_model->get_outputs()[0], out1);
    EXPECT_EQ(input_model->get_outputs()[1], out2);
}

TEST(TensorFlowLiteExtractSubgraph, rejects_places_from_another_model) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    const auto model_filename =
        FrontEndTestUtils::make_model_path(string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + "2in_2out/2in_2out.tflite");
    const auto model = fe->load(model_filename);
    const auto other_model = fe->load(model_filename);
    ASSERT_NE(model, nullptr);
    ASSERT_NE(other_model, nullptr);
    const auto inputs = model->get_inputs();
    const auto outputs = model->get_outputs();
    ASSERT_EQ(inputs.size(), 2u);
    ASSERT_EQ(outputs.size(), 2u);
    const auto other_inputs = other_model->get_inputs();
    const auto other_outputs = other_model->get_outputs();
    ASSERT_EQ(other_inputs.size(), 2u);
    ASSERT_EQ(other_outputs.size(), 2u);

    // The two loads have identical names, but each owns its own places.
    EXPECT_THROW(model->override_all_inputs({inputs[1], other_outputs[1]}), GeneralFailure);
    EXPECT_THROW(model->override_all_outputs({outputs[1], other_inputs[1]}), GeneralFailure);
    EXPECT_EQ(model->get_inputs(), inputs);
    EXPECT_EQ(model->get_outputs(), outputs);
    EXPECT_EQ(other_model->get_inputs(), other_inputs);
    EXPECT_EQ(other_model->get_outputs(), other_outputs);
    for (const auto& input : inputs) {
        EXPECT_TRUE(input->is_input());
    }
    for (const auto& output : outputs) {
        EXPECT_TRUE(output->is_output());
    }
    EXPECT_TRUE(other_inputs[1]->is_input());
    EXPECT_FALSE(other_inputs[1]->is_output());
    EXPECT_TRUE(other_outputs[1]->is_output());
    EXPECT_FALSE(other_outputs[1]->is_input());
}

TEST(TensorFlowLiteExtractSubgraph, rejects_invalid_outputs_before_changing_inputs) {
    FrontEndManager fem;
    auto fe = fem.load_by_framework(TF_LITE_FE);
    ASSERT_NE(fe, nullptr);
    const auto model_filename =
        FrontEndTestUtils::make_model_path(string(TEST_TENSORFLOW_LITE_MODELS_DIRNAME) + "2in_2out/2in_2out.tflite");
    const auto model = fe->load(model_filename);
    const auto other_model = fe->load(model_filename);
    ASSERT_NE(model, nullptr);
    ASSERT_NE(other_model, nullptr);
    const auto inputs = model->get_inputs();
    const auto outputs = model->get_outputs();
    const auto other_outputs = other_model->get_outputs();
    ASSERT_EQ(inputs.size(), 2u);
    ASSERT_EQ(outputs.size(), 2u);
    ASSERT_EQ(other_outputs.size(), 2u);

    for (const auto& invalid_output : std::vector<Place::Ptr>{nullptr, std::make_shared<Place>(), other_outputs[1]}) {
        EXPECT_THROW(model->extract_subgraph({inputs[1]}, {outputs[1], invalid_output}), GeneralFailure);
        EXPECT_EQ(model->get_inputs(), inputs);
        EXPECT_EQ(model->get_outputs(), outputs);
        for (const auto& input : inputs) {
            EXPECT_TRUE(input->is_input());
        }
        for (const auto& output : outputs) {
            EXPECT_TRUE(output->is_output());
        }
        EXPECT_EQ(other_model->get_outputs(), other_outputs);
        EXPECT_TRUE(other_outputs[1]->is_output());
    }
}
