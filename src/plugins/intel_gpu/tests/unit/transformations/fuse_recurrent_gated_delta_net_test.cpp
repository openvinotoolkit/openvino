// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdlib>
#include <tuple>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/openvino.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "plugin/transformations/fuse_recurrent_gated_delta_net.hpp"
#include "recurrent_gated_delta_net.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {

std::shared_ptr<ov::Model> reference_model(ov::element::Type type) {
    using namespace ov::opset13;
    using Value = ov::Output<ov::Node>;
    auto source = tests::recurrent_model({}, type);
    auto loop = source->get_results()[0]->input_value(0).get_node_shared_ptr();
    auto reshape = [](const Value& value, std::initializer_list<int64_t> shape) {
        return std::make_shared<Reshape>(
            value, Constant::create(ov::element::i64, {shape.size()}, shape), false);
    };
    auto metadata = [](std::initializer_list<int32_t> values) {
        return Constant::create(ov::element::i32, {values.size()}, values);
    };
    auto state = std::make_shared<Broadcast>(
        Constant::create(type, {}, {0}), Constant::create(ov::element::i64, {4}, {2, 3, 48, 32}));
    auto fused = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
        reshape(loop->input_value(7).get_node_shared_ptr()->input_value(0), {16, 3, 32}),
        reshape(loop->input_value(4), {16, 3, 32}),
        reshape(loop->input_value(5), {16, 3, 48}),
        state,
        reshape(loop->input_value(3).get_node_shared_ptr()->input_value(0), {16, 3}),
        reshape(loop->input_value(6), {16, 3}),
        metadata({0, 16}), metadata({0, 1}), metadata({0, 2}), metadata({0}), metadata({0}),
        false, 1e-6f, 1e-6f);
    fused->get_rt_info()[ov::intel_gpu::recurrent_gdn_stateless] = true;
    if (type == ov::element::f32)
        ov::disable_conversion(fused, ov::element::f16);
    return std::make_shared<ov::Model>(
        ov::OutputVector{reshape(fused, {1, 16, 3, 48})}, source->get_parameters());
}

class RecurrentGDNTransformationTest
    : public TransformationTestsF,
      public testing::WithParamInterface<std::tuple<ov::element::Type, int>> {};

TEST_P(RecurrentGDNTransformationTest, MatchesOnlyStatelessExportedRecurrence) {
    const auto& [type, variant] = GetParam();
    tests::RecurrentOptions options;
    options.wrong_delta = variant == 0;
    options.nonzero_state = variant == 1;
    options.short_trip_count = variant == 2;
    options.wrong_output_index = variant == 3;
    options.expose_state = variant == 4;
    model = tests::recurrent_model(options, type);
    model_ref = variant == -1 ? reference_model(type) : model->clone();
    manager.register_pass<ov::intel_gpu::FuseRecurrentGatedDeltaNet>();
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(
    RecurrentGatedDeltaNet,
    RecurrentGDNTransformationTest,
    testing::Combine(testing::Values(ov::element::f32, ov::element::f16), testing::Range(-1, 5)));

TEST(RecurrentGatedDeltaNetTransformation, MatchesRealPrefillWhenProvided) {
    const auto* path = std::getenv("KAIROS_PREFILL_IR");
    if (!path)
        GTEST_SKIP() << "Set KAIROS_PREFILL_IR to check the original action prefill IR";
    ov::Core core;
    auto model = core.read_model(path);
    const auto inputs = model->inputs();
    const auto outputs = model->outputs();
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRecurrentGatedDeltaNet>();
    manager.run_passes(model);
    size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        count += ov::is_type<ov::op::internal::PagedGatedDeltaNet>(node);
        EXPECT_NE(node->get_type_name(), std::string("Loop"));
    }
    EXPECT_EQ(count, 7);
    ASSERT_EQ(model->inputs().size(), inputs.size());
    ASSERT_EQ(model->outputs().size(), outputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        EXPECT_EQ(model->input(i).get_names(), inputs[i].get_names());
        EXPECT_EQ(model->input(i).get_partial_shape(), inputs[i].get_partial_shape());
        EXPECT_EQ(model->input(i).get_element_type(), inputs[i].get_element_type());
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        EXPECT_EQ(model->output(i).get_names(), outputs[i].get_names());
        EXPECT_EQ(model->output(i).get_partial_shape(), outputs[i].get_partial_shape());
        EXPECT_EQ(model->output(i).get_element_type(), outputs[i].get_element_type());
    }
}

}  // namespace
