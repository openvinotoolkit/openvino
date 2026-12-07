// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>
#include <memory>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include <openvino/core/model.hpp>
#include <openvino/pass/manager.hpp>
#include <transformations/utils/utils.hpp>
#include <transformations/convert_precision.hpp>
#include <transformations/rt_info/disable_precision_conversion.hpp>

#include "plugin/transformations/disable_fp16_comp_rms.hpp"
#include "ov_ops/rms.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/unsqueeze.hpp"

using namespace testing;
using namespace ov::intel_gpu;

static const std::string name_rms_1 = "rms_1";
static const std::string name_rms_2 = "rms_2";
static const std::string name_previous_rms = "gather_previous_rms";
static const std::string name_previous_add = "gather_previous_add";
static const std::string name_previous_residual_add = "gather_residual_add";
static const std::string name_data_reshape = "gather_data_reshape";
static const std::string name_gather = "gemma_gather";
static const std::string name_gather_unsqueeze = "gather_output_unsqueeze";
static const std::string name_attention_rms = "gather_attention_rms";
static const std::string name_final_add = "gather_final_add";
static const std::string name_final_rms = "gather_final_rms";
static const std::string name_unprotected_add = "unprotected_add";
static const std::string name_fp32_consumer = "unprotected_fp32_consumer";

// This model creates the exact pattern that DisableFP16CompForGemma3RMSPattern is looking for.
// (Add, RMS) -> Add -> RMS
static std::shared_ptr<ov::Model> create_model_to_match(bool use_convert = false) {
    auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 32, 128});
    auto input2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 32, 128});
    auto input3 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 32, 128});

    // Pattern part 1: add_m
    auto add_m = std::make_shared<ov::op::v1::Add>(input1, input2);

    // Pattern part 2: rms_post_m
    std::shared_ptr<ov::Node> rms_const_or_convert_1;
    if (use_convert) {
        auto const_node_1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{128}, {1.0f});
        rms_const_or_convert_1 = std::make_shared<ov::op::v0::Convert>(const_node_1, ov::element::f32);
    } else {
        rms_const_or_convert_1 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128}, {1.0f});
    }
    auto rms_post_m = std::make_shared<ov::op::internal::RMS>(input3, rms_const_or_convert_1, 1e-5);
    rms_post_m->set_friendly_name(name_rms_1);

    // Pattern part 3: add_1_m
    auto add_1_m = std::make_shared<ov::op::v1::Add>(add_m, rms_post_m);

    // Pattern part 4: rms_m
    std::shared_ptr<ov::Node> rms_const_or_convert_2;
    if (use_convert) {
        auto const_node_2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{128}, {1.0f});
        rms_const_or_convert_2 = std::make_shared<ov::op::v0::Convert>(const_node_2, ov::element::f32);
    } else {
        rms_const_or_convert_2 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128}, {1.0f});
    }
    auto rms_m = std::make_shared<ov::op::internal::RMS>(add_1_m, rms_const_or_convert_2, 1e-5);
    rms_m->set_friendly_name(name_rms_2);

    return std::make_shared<ov::Model>(ov::OutputVector{rms_m}, ov::ParameterVector{input1, input2, input3});
}

// This model has a similar structure but doesn't match the specific pattern.
static std::shared_ptr<ov::Model> create_model_not_to_match() {
    auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 32, 128});

    auto rms_const_1 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128}, {1.0f});
    auto rms_1 = std::make_shared<ov::op::internal::RMS>(input1, rms_const_1, 1e-5);
    rms_1->set_friendly_name(name_rms_1);

    auto some_other_op = std::make_shared<ov::op::v1::Add>(rms_1, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f}));

    auto rms_const_2 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128}, {1.0f});
    auto rms_2 = std::make_shared<ov::op::internal::RMS>(some_other_op, rms_const_2, 1e-5);
    rms_2->set_friendly_name(name_rms_2);

    return std::make_shared<ov::Model>(ov::OutputVector{rms_2}, ov::ParameterVector{input1});
}

static std::shared_ptr<ov::Model> create_model_to_match_gather_topology() {
    auto previous_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 2, 4});
    auto residual_input_1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 2, 4});
    auto residual_input_2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 2, 4});
    auto attention_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 4});

    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.0f});
    auto previous_rms = std::make_shared<ov::op::internal::RMS>(previous_input, scale, 1e-5);
    previous_rms->set_friendly_name(name_previous_rms);

    auto previous_add = std::make_shared<ov::op::v1::Add>(residual_input_1, residual_input_2);
    previous_add->set_friendly_name(name_previous_add);
    auto previous_residual_add = std::make_shared<ov::op::v1::Add>(previous_rms, previous_add);
    previous_residual_add->set_friendly_name(name_previous_residual_add);

    auto data_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {2, 4});
    auto data_reshape = std::make_shared<ov::op::v1::Reshape>(previous_residual_add, data_shape, false);
    data_reshape->set_friendly_name(name_data_reshape);
    auto indices = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1, 2}, {0, 1});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(data_reshape, indices, axis);
    gather->set_friendly_name(name_gather);

    auto unsqueeze_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto gather_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(gather, unsqueeze_axis);
    gather_unsqueeze->set_friendly_name(name_gather_unsqueeze);

    auto attention_rms = std::make_shared<ov::op::internal::RMS>(attention_input, scale, 1e-5);
    attention_rms->set_friendly_name(name_attention_rms);
    auto final_add = std::make_shared<ov::op::v1::Add>(attention_rms, gather_unsqueeze);
    final_add->set_friendly_name(name_final_add);
    auto final_rms = std::make_shared<ov::op::internal::RMS>(final_add, scale, 1e-5);
    final_rms->set_friendly_name(name_final_rms);

    return std::make_shared<ov::Model>(ov::OutputVector{final_rms},
                                       ov::ParameterVector{previous_input, residual_input_1, residual_input_2, attention_input});
}

static std::shared_ptr<ov::Model> create_model_to_match_gather_topology_with_unprotected_add() {
    auto model = create_model_to_match_gather_topology();
    auto unprotected_input_1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 4});
    auto unprotected_input_2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 4});
    auto unprotected_add = std::make_shared<ov::op::v1::Add>(unprotected_input_1, unprotected_input_2);
    unprotected_add->set_friendly_name(name_unprotected_add);
    auto fp32_consumer = std::make_shared<ov::op::v0::Convert>(unprotected_add, ov::element::f32);
    fp32_consumer->set_friendly_name(name_fp32_consumer);
    ov::disable_conversion(fp32_consumer, ov::element::f16);

    std::shared_ptr<ov::Node> replaced_attention_input;
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == name_attention_rms) {
            replaced_attention_input = node->input_value(0).get_node_shared_ptr();
            node->input(0).replace_source_output(fp32_consumer->output(0));
            break;
        }
    }

    ov::ParameterVector parameters;
    for (const auto& parameter : model->get_parameters()) {
        if (parameter.get() != replaced_attention_input.get()) {
            parameters.push_back(parameter);
        }
    }
    parameters.push_back(unprotected_input_1);
    parameters.push_back(unprotected_input_2);

    ov::OutputVector outputs;
    for (const auto& result : model->get_results()) {
        outputs.push_back(result->input_value(0));
    }
    auto converted_model = std::make_shared<ov::Model>(outputs, parameters);
    return converted_model;
}

static std::shared_ptr<ov::Model> create_model_with_residual_only_in_gather_indices() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 4});
    auto index_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 1});
    auto index_add_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 1});
    auto attention_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 1, 4});

    auto index_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f});
    auto index_rms = std::make_shared<ov::op::internal::RMS>(index_input, index_scale, 1e-5);
    index_rms->set_friendly_name(name_previous_rms);
    auto index_residual = std::make_shared<ov::op::v1::Add>(index_rms, index_add_input);
    index_residual->set_friendly_name(name_previous_residual_add);
    auto indices = std::make_shared<ov::op::v0::Convert>(index_residual, ov::element::i64);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(data, indices, axis);
    gather->set_friendly_name(name_gather);

    auto attention_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.0f});
    auto attention_rms = std::make_shared<ov::op::internal::RMS>(attention_input, attention_scale, 1e-5);
    attention_rms->set_friendly_name(name_attention_rms);
    auto final_add = std::make_shared<ov::op::v1::Add>(attention_rms, gather);
    final_add->set_friendly_name(name_final_add);
    auto final_rms = std::make_shared<ov::op::internal::RMS>(final_add, attention_scale, 1e-5);
    final_rms->set_friendly_name(name_final_rms);

    return std::make_shared<ov::Model>(ov::OutputVector{final_rms},
                                       ov::ParameterVector{data, index_input, index_add_input, attention_input});
}

static std::shared_ptr<ov::Model> create_model_with_non_row_gather(int64_t batch_dims) {
    const auto input_shape = batch_dims == 0 ? ov::PartialShape{1, 1, 2, 4} : ov::PartialShape{1, 1, 1, 4};
    const auto data_shape = batch_dims == 0 ? ov::Shape{2, 4} : ov::Shape{1, 4};
    const auto indices_shape = batch_dims == 0 ? ov::Shape{1, 2} : ov::Shape{1, 4};
    const std::vector<int32_t> indices_values = batch_dims == 0 ? std::vector<int32_t>{0, 1}
                                                                 : std::vector<int32_t>{0, 1, 2, 3};
    auto previous_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto residual_input_1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto residual_input_2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto attention_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 4});

    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.0f});
    auto previous_rms = std::make_shared<ov::op::internal::RMS>(previous_input, scale, 1e-5);
    previous_rms->set_friendly_name(name_previous_rms);
    auto previous_add = std::make_shared<ov::op::v1::Add>(residual_input_1, residual_input_2);
    previous_add->set_friendly_name(name_previous_add);
    auto previous_residual_add = std::make_shared<ov::op::v1::Add>(previous_rms, previous_add);
    previous_residual_add->set_friendly_name(name_previous_residual_add);

    auto data_shape_const = ov::op::v0::Constant::create(
        ov::element::i32, ov::Shape{data_shape.size()}, std::vector<int32_t>(data_shape.begin(), data_shape.end()));
    auto data_reshape = std::make_shared<ov::op::v1::Reshape>(previous_residual_add, data_shape_const, false);
    data_reshape->set_friendly_name(name_data_reshape);
    auto indices = ov::op::v0::Constant::create(ov::element::i32, indices_shape, indices_values);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    auto gather = std::make_shared<ov::op::v8::Gather>(data_reshape, indices, axis, batch_dims);
    gather->set_friendly_name(name_gather);

    auto gather_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {1, 1, 1, 4});
    auto gather_reshape = std::make_shared<ov::op::v1::Reshape>(gather, gather_shape, false);
    auto attention_rms = std::make_shared<ov::op::internal::RMS>(attention_input, scale, 1e-5);
    attention_rms->set_friendly_name(name_attention_rms);
    auto final_add = std::make_shared<ov::op::v1::Add>(attention_rms, gather_reshape);
    final_add->set_friendly_name(name_final_add);
    auto final_rms = std::make_shared<ov::op::internal::RMS>(final_add, scale, 1e-5);
    final_rms->set_friendly_name(name_final_rms);

    return std::make_shared<ov::Model>(ov::OutputVector{final_rms},
                                       ov::ParameterVector{previous_input,
                                                           residual_input_1,
                                                           residual_input_2,
                                                           attention_input});
}

static void disable_fp16_conversion_on_gather_residual_path(const std::shared_ptr<ov::Model>& model) {
    const std::unordered_set<std::string> protected_names = {
        name_previous_rms,
        name_previous_add,
        name_previous_residual_add,
        name_data_reshape,
        name_gather,
        name_gather_unsqueeze,
        name_attention_rms,
        name_final_add,
        name_final_rms
    };

    for (const auto& node : model->get_ops()) {
        if (protected_names.count(node->get_friendly_name())) {
            ov::disable_conversion(node, ov::element::f16);
        }
    }
}

static std::shared_ptr<ov::Model> create_fp16_converted_gather_reference() {
    auto model = create_model_to_match_gather_topology_with_unprotected_add();
    disable_fp16_conversion_on_gather_residual_path(model);

    const precisions_map fp_convert_precision_map = {
        {ov::element::f32, ov::element::f16}
    };
    const type_to_fuse_map empty_fuse_map;
    ov::pass::ConvertPrecision convert_precision(fp_convert_precision_map, empty_fuse_map, true, false, true);
    convert_precision.run_on_model(model);
    return model;
}

static std::shared_ptr<ov::Node> find_node_by_friendly_name(const std::shared_ptr<ov::Model>& model,
                                                            const std::string& friendly_name) {
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == friendly_name) {
            return node;
        }
    }
    return nullptr;
}

static void run_test(std::shared_ptr<ov::Model> model,
                     const std::unordered_map<std::string, bool>& expected_fp16_disabled_status) {
    ov::pass::Manager manager;
    manager.register_pass<DisableFP16CompForGemma3RMSPattern>();

    precisions_map fp_convert_precision_map = {
        {ov::element::f32, ov::element::f16}
    };
    manager.register_pass<ov::pass::ConvertPrecision>(fp_convert_precision_map);

    manager.run_passes(model);

    for (const auto& op : model->get_ops()) {
        auto it = expected_fp16_disabled_status.find(op->get_friendly_name());
        if (it != expected_fp16_disabled_status.end()) {
            bool expected_status = it->second;
            if (expected_status) {
                ASSERT_TRUE(ov::is_conversion_disabled(op, ov::element::f16))
                    << "FP16 compression is not disabled for node: " << op->get_friendly_name();
                ASSERT_EQ(op->get_output_element_type(0), ov::element::f32)
                    << "Protected node was converted from FP32: " << op->get_friendly_name();
            } else {
                ASSERT_FALSE(ov::is_conversion_disabled(op, ov::element::f16))
                    << "FP16 compression is unexpectedly disabled for node: " << op->get_friendly_name();
            }
        }
    }
}

TEST(TransformationTests, DisableFP16CompForRMS_Positive) {
    auto model = create_model_to_match();
    // In the matching pattern, both rms_1 (rms_post_m) and rms_2 (rms_m) should have FP16 compression disabled.
    std::unordered_map<std::string, bool> expected_status = {
        {name_rms_1, true},
        {name_rms_2, true}
    };
    run_test(model, expected_status);
}

TEST(TransformationTests, DisableFP16CompForRMS_PositiveConvert) {
    auto model = create_model_to_match(true);
    // In the matching pattern, both rms_1 (rms_post_m) and rms_2 (rms_m) should have FP16 compression disabled.
    std::unordered_map<std::string, bool> expected_status = {
        {name_rms_1, true},
        {name_rms_2, true}
    };
    run_test(model, expected_status);
}

TEST(TransformationTests, DisableFP16CompForRMS_Negative) {
    auto model = create_model_not_to_match();
    // In the non-matching model, no RMS node should have FP16 compression disabled by the pass.
    std::unordered_map<std::string, bool> expected_status = {
        {name_rms_1, false},
        {name_rms_2, false}
    };
    run_test(model, expected_status);
}

TEST_F(TransformationTestsF, GatherResidualDisablesFP16Conversion) {
    model = create_model_to_match_gather_topology();
    model_ref = create_model_to_match_gather_topology();
    disable_fp16_conversion_on_gather_residual_path(model_ref);
    manager.register_pass<DisableFP16CompForGemma3RMSGatherPattern>();
}

TEST_F(TransformationTestsF, GatherIndicesDoNotDisableFP16Conversion) {
    model = create_model_with_residual_only_in_gather_indices();
    manager.register_pass<DisableFP16CompForGemma3RMSGatherPattern>();
}

TEST_F(TransformationTestsF, GatherRequiresRowAxis) {
    model = create_model_with_non_row_gather(0);
    manager.register_pass<DisableFP16CompForGemma3RMSGatherPattern>();
}

TEST_F(TransformationTestsF, GatherRequiresZeroBatchDims) {
    model = create_model_with_non_row_gather(1);
    manager.register_pass<DisableFP16CompForGemma3RMSGatherPattern>();
}

TEST_F(TransformationTestsF, OriginalRmsMatcherDoesNotProtectGatherResidual) {
    model = create_model_to_match_gather_topology();
    manager.register_pass<DisableFP16CompForGemma3RMSPattern>();
}

TEST_F(TransformationTestsF, GatherResidualStaysFP32DuringConversion) {
    model = create_model_to_match_gather_topology_with_unprotected_add();
    model_ref = create_fp16_converted_gather_reference();

    const auto reference_gather = find_node_by_friendly_name(model_ref, name_gather);
    const auto reference_final_rms = find_node_by_friendly_name(model_ref, name_final_rms);
    const auto reference_unprotected_add = find_node_by_friendly_name(model_ref, name_unprotected_add);
    const auto reference_fp32_consumer = find_node_by_friendly_name(model_ref, name_fp32_consumer);
    ASSERT_NE(reference_gather, nullptr);
    ASSERT_NE(reference_final_rms, nullptr);
    ASSERT_NE(reference_unprotected_add, nullptr);
    ASSERT_NE(reference_fp32_consumer, nullptr);
    EXPECT_EQ(reference_gather->get_output_element_type(0), ov::element::f32);
    EXPECT_EQ(reference_final_rms->get_output_element_type(0), ov::element::f32);
    EXPECT_EQ(reference_unprotected_add->get_output_element_type(0), ov::element::f16);
    EXPECT_EQ(reference_fp32_consumer->get_input_element_type(0), ov::element::f16);
    EXPECT_EQ(reference_fp32_consumer->get_output_element_type(0), ov::element::f32);

    manager.register_pass<DisableFP16CompForGemma3RMSGatherPattern>();
    manager.register_pass<ov::pass::InjectionPass>([](std::shared_ptr<ov::Model> model) {
        const auto unprotected_add = find_node_by_friendly_name(model, name_unprotected_add);
        ASSERT_NE(unprotected_add, nullptr);
        EXPECT_FALSE(ov::is_conversion_disabled(unprotected_add, ov::element::f16));
    });
    const precisions_map fp_convert_precision_map = {
        {ov::element::f32, ov::element::f16}
    };
    const type_to_fuse_map empty_fuse_map;
    manager.register_pass<ov::pass::ConvertPrecision>(fp_convert_precision_map, empty_fuse_map, true, false, true);
}
