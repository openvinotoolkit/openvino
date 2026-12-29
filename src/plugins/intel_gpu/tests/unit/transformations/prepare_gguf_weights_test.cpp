// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/prepare_gguf_weights.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "graph/impls/ocl_v2/gguf/fc_gguf_opt.hpp"
#include "graph/impls/ocl_v2/gguf/gguf_activation_quantize.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "graph/impls/ocl_v2/gguf/gguf_weight_shuffle.hpp"
#include "graph/impls/ocl_v2/gguf/gguf_weight_transcode.hpp"
#include "graph/include/primitive_inst.h"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "plugin/transformations/repack_gguf_moe_weights.hpp"
#include "test_utils.h"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace ov::intel_gpu {
namespace {

namespace gguf = ov::frontend::gguf;
using ov::op::internal::GGUFFileWeight;
using ov::op::v0::Constant;
using Types = std::vector<int64_t>;

std::shared_ptr<GGUFFileWeight> make_weight(gguf::GgufTensorType type) {
    const Shape shape{2, 256};
    std::vector<uint8_t> bytes(gguf::gguf_packed_byte_size(type, shape));
    if (type == gguf::GGUF_TYPE_Q8_0) {
        const auto block_size = gguf::gguf_block_layout(type).bytes_per_block;
        const auto row_size = bytes.size() / shape.front();
        for (size_t offset = 0; offset < bytes.size(); offset += block_size) {
            bytes[offset + 1] = 0x3c;
            std::fill_n(bytes.begin() + offset + 2, block_size - 2, static_cast<uint8_t>(1 + offset / row_size));
        }
    }
    const auto packed = std::make_shared<Constant>(gguf::gguf_native_element_type(type), shape, bytes.data());
    return std::make_shared<GGUFFileWeight>(packed, shape, type, "test.weight");
}

std::shared_ptr<Model> make_model(int64_t gather_axis = 0,
                                  gguf::GgufTensorType projection_type = gguf::GGUF_TYPE_Q4_K,
                                  gguf::GgufTensorType gather_type = gguf::GGUF_TYPE_Q8_0,
                                  const PartialShape& activation_shape = {1, 256}) {
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, activation_shape);
    const auto projection = std::make_shared<ov::op::v0::MatMul>(activation, make_weight(projection_type), false, true);
    const auto indices = Constant::create(element::i32, Shape{1}, {0});
    const auto axis = Constant::create(element::i64, Shape{}, {gather_axis});
    const auto gather = std::make_shared<ov::op::v8::Gather>(make_weight(gather_type), indices, axis);
    projection->set_friendly_name("gguf_projection");
    gather->set_friendly_name("gguf_gather");
    return std::make_shared<Model>(OutputVector{projection, gather}, ParameterVector{activation});
}

TEST(PrepareGGUFWeights, FuseExpertMajorLayouts) {
    namespace ops = ov::opset13;
    const auto dims = [](std::initializer_list<int64_t> values) {
        return Constant::create(element::i64, Shape{values.size()}, values);
    };
    const auto view = [&](const Output<Node>& data, std::initializer_list<int64_t> shape) {
        return std::make_shared<ops::Reshape>(data, dims(shape), false);
    };
    const auto weight = [](gguf::GgufTensorType type, const Shape& shape) {
        std::vector<uint8_t> bytes(gguf::gguf_packed_byte_size(type, shape));
        auto packed = std::make_shared<Constant>(gguf::gguf_native_element_type(type), shape, bytes.data());
        return std::make_shared<GGUFFileWeight>(packed, shape, type, "expert.weight");
    };
    enum class Layout { FourDimensional, SplitSqueeze, ProductSqueeze, TokenSqueeze, MixedGateUp, UnsharedInput, WrongHidden,
                        MissingSharedProjection, UnsupportedRemainingWeight, RoutedOnly, RoutedMixedGateUp,
                        RoutedFusedGateUp, SharedFusedGateUp, SwappedFusedGateUp };
    for (const auto layout : {Layout::FourDimensional, Layout::SplitSqueeze, Layout::ProductSqueeze,
                              Layout::TokenSqueeze, Layout::MixedGateUp, Layout::UnsharedInput, Layout::WrongHidden,
                              Layout::MissingSharedProjection, Layout::UnsupportedRemainingWeight, Layout::RoutedOnly,
                              Layout::RoutedMixedGateUp, Layout::RoutedFusedGateUp, Layout::SharedFusedGateUp,
                              Layout::SwappedFusedGateUp}) {
        SCOPED_TRACE(static_cast<int>(layout));
        const bool swapped_gate_up = layout == Layout::SwappedFusedGateUp;
        const bool fused_gate_up = layout == Layout::RoutedFusedGateUp || layout == Layout::SharedFusedGateUp ||
                       swapped_gate_up;
        const bool routed_only = layout == Layout::RoutedOnly || layout == Layout::RoutedMixedGateUp ||
                     layout == Layout::RoutedFusedGateUp || swapped_gate_up;
        const bool mixed_gate_up = layout == Layout::MixedGateUp || layout == Layout::RoutedMixedGateUp;
        const bool flat = layout != Layout::FourDimensional && !routed_only;
        const auto tokens = layout == Layout::TokenSqueeze ? Dimension(1) : Dimension::dynamic();
        auto hidden = std::make_shared<ops::Parameter>(element::f32, PartialShape{1, 1, tokens, 256});
        auto other_hidden = std::make_shared<ops::Parameter>(element::f32, PartialShape{1, 1, tokens, layout == Layout::WrongHidden ? 512 : 256});
        auto indices = std::make_shared<ops::Parameter>(element::i32, PartialShape{tokens, 2});
        auto probabilities = std::make_shared<ops::Parameter>(element::f32, PartialShape{tokens, 2});
        auto routed_input = std::make_shared<ops::Unsqueeze>(view(hidden, {-1, 256}), dims({0}));
        auto routed_ids = view(indices, {-1, 2});
        using GatherMM = ov::op::internal::GatherMatmul;
        Output<Node> gate;
        Output<Node> up;
        if (fused_gate_up) {
            const auto joint = std::make_shared<GatherMM>(routed_input,
                                                          weight(gguf::GGUF_TYPE_Q5_K, {2, 512, 256}),
                                                          routed_ids);
            const auto axis = Constant::create(element::i64, Shape{}, {2});
            const auto split = std::make_shared<ops::VariadicSplit>(joint, axis, dims({256, 256}));
            gate = split->output(swapped_gate_up ? 1 : 0);
            up = split->output(swapped_gate_up ? 0 : 1);
        } else {
            gate = std::make_shared<GatherMM>(routed_input, weight(gguf::GGUF_TYPE_Q4_K, {2, 256, 256}), routed_ids);
            up = std::make_shared<GatherMM>(
                routed_input, weight(mixed_gate_up ? gguf::GGUF_TYPE_Q5_K : gguf::GGUF_TYPE_Q4_K, {2, 256, 256}), routed_ids);
        }
        auto activation = std::make_shared<ops::Multiply>(std::make_shared<ops::Swish>(gate), up);
        auto down = std::make_shared<GatherMM>(activation, weight(gguf::GGUF_TYPE_Q6_K, {2, 256, 256}), routed_ids);
        auto routing = std::make_shared<ops::Transpose>(view(probabilities, {-1, 2}), dims({1, 0}));
        auto expanded = std::make_shared<ops::Unsqueeze>(routing, dims({-1}));
        auto sum = std::make_shared<ops::ReduceSum>(std::make_shared<ops::Multiply>(down, expanded), dims({0}), false);
        auto routed = flat ? view(sum, {1, -1, 256}) : view(sum, {1, 1, -1, 256});
        const auto project = [&](const Output<Node>& input) {
            return std::make_shared<ops::MatMul>(input, weight(gguf::GGUF_TYPE_Q8_0, {256, 256}), false, true);
        };
        const bool different_hidden = layout == Layout::UnsharedInput || layout == Layout::WrongHidden;
        auto shared_input = view(different_hidden ? other_hidden : hidden, {1, -1, 256});
        auto shared_activation = std::make_shared<ops::Multiply>(std::make_shared<ops::Swish>(project(shared_input)), project(shared_input));
        Output<Node> shared_view = layout == Layout::SplitSqueeze
                                       ? Output<Node>(std::make_shared<ops::Unsqueeze>(shared_activation, dims({0})))
                                       : Output<Node>(view(shared_activation, {1, 1, -1, 256}));
        Output<Node> shared_down = layout == Layout::MissingSharedProjection ? Output<Node>(shared_input)
                                                                              : Output<Node>(project(shared_view));
        if (layout == Layout::MissingSharedProjection) {
            shared_down = view(shared_down, {1, 1, -1, 256});
        }
        auto scalar_weight = view(Constant::create(element::f32, Shape{256}, {0.f}), {1, 1, 1, 256});
        Output<Node> sigmoid = std::make_shared<ops::Sigmoid>(std::make_shared<ops::MatMul>(hidden, scalar_weight, false, true));
        const auto squeeze = [&](const Output<Node>& data, int64_t axis) {
            return std::make_shared<ops::Squeeze>(data, dims({axis}));
        };
        if (layout == Layout::SplitSqueeze) {
            shared_down = squeeze(shared_down, 0);
            sigmoid = squeeze(sigmoid, 0);
        }
        Output<Node> shared = std::make_shared<ops::Multiply>(shared_down, sigmoid);
        if (flat && layout != Layout::SplitSqueeze) {
            shared = squeeze(shared, layout == Layout::TokenSqueeze ? 2 : 0);
        }
        OutputVector outputs{routed};
        if (!routed_only)
            outputs[0] = std::make_shared<ops::Add>(routed, shared);
        if (layout == Layout::UnsupportedRemainingWeight) {
            outputs.push_back(std::make_shared<ops::Add>(weight(gguf::GGUF_TYPE_Q8_0, {256, 256}),
                                                        Constant::create(element::f32, Shape{}, {1.f})));
        }
        auto model = std::make_shared<Model>(outputs, ParameterVector{hidden, other_hidden, indices, probabilities});
        const auto shape_before = model->get_output_partial_shape(0);
        const auto original_ops = model->get_ordered_ops();
        if (layout == Layout::UnsupportedRemainingWeight) {
            auto candidate = model->clone();
            ov::pass::Manager manager;
            manager.register_pass<FuseGGUFMoEShared>();
            manager.register_pass<FuseGGUFMoERouted>();
            manager.run_passes(candidate);
            EXPECT_EQ(get_gguf_weight_eligibility(*candidate), GgufWeightEligibility::Compatibility);
            EXPECT_FALSE(can_execute_native_gguf_weights(*candidate, true, true));
            EXPECT_EQ(model->get_ordered_ops(), original_ops);
            ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(model));
            EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::NoWeights);
            continue;
        }
        ov::pass::Manager manager;
        manager.register_pass<FuseGGUFMoEShared>();
        manager.register_pass<FuseGGUFMoERouted>();
        manager.run_passes(model);
        const auto graph = model->get_ordered_ops();
        const bool expect_fused = layout == Layout::FourDimensional || layout == Layout::SplitSqueeze ||
                                  layout == Layout::ProductSqueeze || layout == Layout::RoutedOnly ||
                                  (fused_gate_up && !swapped_gate_up);
        ASSERT_EQ(std::count_if(graph.begin(), graph.end(), [](const auto& node) {
                      return ov::is_type<ov::op::internal::MOECompressed>(node);
                  }), expect_fused ? 1 : 0);
        const auto num_file_weights = std::count_if(graph.begin(), graph.end(), [](const auto& node) {
                      return ov::is_type<GGUFFileWeight>(node);
                  });
        const int expected_file_weights = swapped_gate_up ? 2 :
                          (routed_only || layout == Layout::MissingSharedProjection ? 3 : 6);
        EXPECT_EQ(num_file_weights, expect_fused ? 0 : expected_file_weights);
        EXPECT_EQ(model->get_output_partial_shape(0), shape_before);
        if (expect_fused) {
            const auto fused = *std::find_if(graph.begin(), graph.end(), [](const auto& node) {
                return ov::is_type<ov::op::internal::MOECompressed>(node);
            });
            EXPECT_EQ(fused->get_input_size(), routed_only ? 12 : 22);
            for (size_t index = 3; index < (routed_only ? 12 : 21); index += 3) {
                auto packed = as_type_ptr<Constant>(fused->get_input_node_shared_ptr(index));
                ASSERT_TRUE(packed);
                EXPECT_EQ(packed->get_rt_info().count("intel_gpu_gguf_moe_weights_sg"), 1);
                if (fused_gate_up && index < 9) {
                    EXPECT_EQ(packed->get_shape(), (Shape{2, 256, 256}));
                    EXPECT_EQ(packed->get_element_type(), element::ggufq5k);
                }
                EXPECT_EQ(packed->get_byte_size(), ov::shape_size(packed->get_shape()) *
                              ov::element::gguf_block_byte_size(packed->get_element_type()) /
                              ov::element::gguf_block_elem_count(packed->get_element_type()));
            }
            auto route = fused->get_input_node_shared_ptr(1)->get_input_node_shared_ptr(0);
            EXPECT_EQ(route->get_input_node_shared_ptr(0)->input_value(0), probabilities->output(0));
            EXPECT_EQ(fused->get_input_node_shared_ptr(2)->input_value(0), routed_ids->output(0));
        } else {
            EXPECT_EQ(graph, original_ops);
        }
    }
}

TEST(PrepareGGUFWeights, NativeRawProjectionFollowsActivationPrecision) {
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 1, -1, 256});
    const auto history = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 1, 3, 2});
    const auto projection = std::make_shared<ov::op::v0::MatMul>(activation, make_weight(gguf::GGUF_TYPE_Q4_K), false, true);
    const auto joined = std::make_shared<ov::op::v0::Concat>(OutputVector{history, projection}, 2);
    const auto model = std::make_shared<Model>(OutputVector{joined}, ParameterVector{activation, history});
    ASSERT_TRUE(lower_native_gguf_weights(model));
    ASSERT_EQ(model->output(0).get_element_type(), element::f32);

    activation->set_element_type(element::f16);
    history->set_element_type(element::f16);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_EQ(model->output(0).get_element_type(), element::f16);
}

TEST(PrepareGGUFWeights, NativeSiblingProjectionsKeepPostOpsSeparate) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{Dimension::dynamic(), 256});
    OutputVector projections;
    for (size_t projection = 0; projection < 3; ++projection) {
        projections.push_back(std::make_shared<ov::op::v0::MatMul>(activation, make_weight(gguf::GGUF_TYPE_Q8_0), false, true));
    }
    const auto product = std::make_shared<ov::op::v1::Multiply>(projections[0], projections[1]);
    const auto model = std::make_shared<Model>(OutputVector{product, projections[2]}, ParameterVector{activation});
    ASSERT_TRUE(can_execute_native_gguf_weights(*model, true, true));
    ASSERT_TRUE(lower_native_gguf_weights(model));
    auto request = core.compile_model(model, "GPU", ov::hint::inference_precision(element::f32)).create_infer_request();
    Tensor input(element::f32, {2, 256});
    std::fill_n(input.data<float>(), 256, 1.f);
    std::fill_n(input.data<float>() + 256, 256, 2.f);
    request.set_input_tensor(input);
    request.infer();
    const auto multiplied = request.get_output_tensor(0);
    const auto projected = request.get_output_tensor(1);
    ASSERT_EQ(multiplied.get_shape(), (Shape{2, 2}));
    ASSERT_EQ(projected.get_shape(), (Shape{2, 2}));
    const std::array<float, 4> expected{256.f, 512.f, 512.f, 1024.f};
    for (size_t index = 0; index < expected.size(); ++index) {
        EXPECT_FLOAT_EQ(projected.data<const float>()[index], expected[index]);
        EXPECT_FLOAT_EQ(multiplied.data<const float>()[index], expected[index] * expected[index]);
    }
}

TEST(PrepareGGUFWeights, CrossChecksFileMetadataAgainstVisibleBlocks) {
    const auto model = make_model();
    EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::NativeCandidate);
    const auto set_types = [&](const Any& info) {
        model->set_rt_info(info, "quantized_types");
        return get_gguf_weight_eligibility(*model);
    };
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q6_K}),
              GgufWeightEligibility::NativeCandidate);
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K}), GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(Types{}), GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q2_K}),
              GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, -1}), GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(std::string("12 8")), GgufWeightEligibility::Compatibility);
}

TEST(PrepareGGUFWeights, AppliesWholeModelCompatibilityWhileNativeIsDisabled) {
    for (const int64_t axis : {0, 1}) {
        SCOPED_TRACE(axis);
        const auto model = make_model(axis);
        EXPECT_EQ(get_gguf_weight_eligibility(*model),
                  axis == 0 ? GgufWeightEligibility::NativeCandidate : GgufWeightEligibility::Compatibility);
        const auto before = model->get_ordered_ops();
        EXPECT_EQ(get_gguf_weight_eligibility(*model),
                  axis == 0 ? GgufWeightEligibility::NativeCandidate : GgufWeightEligibility::Compatibility);
        EXPECT_EQ(model->get_ordered_ops(), before);
        const auto expected = model->clone();
        ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(expected));
        prepare_gguf_weights(model);
        EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::NoWeights);
        ASSERT_EQ(model->get_output_size(), expected->get_output_size());
        for (size_t port = 0; port < model->get_output_size(); ++port) {
            EXPECT_EQ(model->get_output_shape(port), expected->get_output_shape(port));
            EXPECT_EQ(model->get_output_element_type(port), expected->get_output_element_type(port));
        }
        const auto lowered = model->get_ordered_ops();
        prepare_gguf_weights(model);
        EXPECT_EQ(model->get_ordered_ops(), lowered);
    }
}

TEST(PrepareGGUFWeights, ExpertGatherMatmulKeepsDenseProjectionOnCompatibilityPath) {
    const auto type = gguf::GGUF_TYPE_Q4_K;
    const Shape expert_shape{2, 64, 256};
    std::vector<uint8_t> bytes(gguf::gguf_packed_byte_size(type, expert_shape));
    const auto block_size = gguf::gguf_block_layout(type).bytes_per_block;
    for (size_t offset = 0; offset < bytes.size(); offset += block_size) {
        bytes[offset + 1] = 0x3c;
        std::fill_n(bytes.begin() + offset + 4, 4, 1);
        const auto level = static_cast<uint8_t>(1 + (offset / block_size) / expert_shape[1]);
        std::fill_n(bytes.begin() + offset + 16, block_size - 16, level | (level << 4));
    }
    const auto packed = std::make_shared<Constant>(gguf::gguf_native_element_type(type), expert_shape, bytes.data());
    const auto expert_weight = std::make_shared<GGUFFileWeight>(packed, expert_shape, type, "expert.weight");
    const auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 256});
    const auto projection =
        std::make_shared<ov::op::v0::MatMul>(input, make_weight(gguf::GGUF_TYPE_Q8_0), false, true);
    const auto expert_input =
        std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, Dimension::dynamic(), 256});
    const auto indices = std::make_shared<ov::op::v0::Parameter>(element::i32, PartialShape{Dimension::dynamic(), 1});
    const auto experts = std::make_shared<ov::op::internal::GatherMatmul>(expert_input, expert_weight, indices);
    const auto model =
        std::make_shared<Model>(OutputVector{projection, experts}, ParameterVector{input, expert_input, indices});

    EXPECT_TRUE(has_gguf_moe_candidate(*model));
    auto mismatched = model->clone();
    mismatched->get_rt_info()["quantized_types"] = std::vector<int64_t>{gguf::GGUF_TYPE_Q8_0};
    EXPECT_FALSE(has_gguf_moe_candidate(*mismatched));
    EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::Compatibility);
    EXPECT_FALSE(can_execute_native_gguf_weights(*model, true, true));
    const auto before = model->get_ordered_ops();
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);

    const auto compatible = model->clone();
    ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(compatible));
    EXPECT_EQ(get_gguf_weight_eligibility(*compatible), GgufWeightEligibility::NoWeights);

    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    const auto& device = ::tests::get_test_engine().get_device_info();
    if (!device.supports_immad) {
        GTEST_SKIP() << "GatherMatmul requires a GPU with IMMAD";
    }
    const auto config = AnyMap{ov::enable_profiling(true), ov::hint::inference_precision(element::f16)};
    auto expected = core.compile_model(compatible, "GPU", config).create_infer_request();
    auto actual = core.compile_model(model, "GPU", config).create_infer_request();
    EXPECT_EQ(model->get_ordered_ops(), before);
    for (auto* request : {&actual, &expected}) {
        Tensor dense_data(element::f32, {1, 256});
        Tensor expert_data(element::f32, {1, 1, 256});
        Tensor expert_ids(element::i32, {1, 1});
        std::fill_n(dense_data.data<float>(), dense_data.get_size(), 1.f);
        std::fill_n(expert_data.data<float>(), expert_data.get_size(), 1.f);
        expert_ids.data<int32_t>()[0] = 1;
        request->set_input_tensor(0, dense_data);
        request->set_input_tensor(1, expert_data);
        request->set_input_tensor(2, expert_ids);
        request->infer();
        const auto profile = request->get_profiling_info();
        EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
            return entry.status == ProfilingInfo::Status::EXECUTED;
        }));
        EXPECT_TRUE(std::none_of(profile.begin(), profile.end(), [](const auto& entry) {
            return entry.status == ProfilingInfo::Status::EXECUTED &&
                   (entry.exec_type.find("fc_gguf") != std::string::npos ||
                    entry.exec_type.find("gather_gguf") != std::string::npos);
        }));
    }
    for (size_t port = 0; port < model->get_output_size(); ++port) {
        const auto output = actual.get_output_tensor(port);
        const auto reference = expected.get_output_tensor(port);
        ASSERT_EQ(output.get_shape(), reference.get_shape());
        const auto* values = output.data<const float>();
        EXPECT_TRUE(std::equal(values, values + output.get_size(), reference.data<const float>()));
        EXPECT_GT(values[0], 0.f);
    }
}

TEST(PrepareGGUFWeights, NativeLoweringReusesPackedConstants) {
    for (const auto type : {gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q5_K, gguf::GGUF_TYPE_Q6_K, gguf::GGUF_TYPE_Q8_0}) {
        SCOPED_TRACE(type);
        const auto model = make_model(0, type, type);
        const auto projection = model->get_results()[0]->get_input_node_shared_ptr(0);
        const auto gather = model->get_results()[1]->get_input_node_shared_ptr(0);
        const auto projection_payload = projection->get_input_node_ptr(1)->get_input_node_ptr(0);
        const auto gather_payload = gather->get_input_node_ptr(0)->get_input_node_ptr(0);
        const auto shared_projection =
            std::make_shared<ov::op::v0::MatMul>(projection->input_value(0), projection->input_value(1), false, true);
        model->add_results({std::make_shared<ov::op::v0::Result>(shared_projection)});
        projection->output(0).set_names({"projection_out"});
        const auto reference = model->clone();

        ASSERT_TRUE(lower_native_gguf_weights(model));
        const auto lowered_projection = model->get_results()[0]->get_input_node_shared_ptr(0);
        const auto lowered_shared_projection = model->get_results()[2]->get_input_node_shared_ptr(0);
        const auto converted_gather = model->get_results()[1]->get_input_node_shared_ptr(0);
        const auto lowered_gather = converted_gather->get_input_node_shared_ptr(0);
        ASSERT_TRUE(is_type<op::FullyConnectedCompressed>(lowered_projection));
        ASSERT_TRUE(is_type<op::FullyConnectedCompressed>(lowered_shared_projection));
        ASSERT_TRUE(is_type<ov::op::internal::GatherCompressed>(lowered_gather));
        EXPECT_EQ(lowered_projection->get_input_node_ptr(1), projection_payload);
        EXPECT_EQ(lowered_shared_projection->get_input_node_ptr(1), projection_payload);
        EXPECT_EQ(lowered_gather->get_input_node_ptr(0), gather_payload);
        EXPECT_EQ(lowered_projection->output(0).get_names(), projection->output(0).get_names());
        EXPECT_EQ(converted_gather->get_friendly_name(), gather->get_friendly_name());
        EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::NoWeights);
        for (size_t port = 0; port < model->get_output_size(); ++port) {
            EXPECT_EQ(model->get_output_shape(port), reference->get_output_shape(port));
            EXPECT_EQ(model->get_output_element_type(port), reference->get_output_element_type(port));
        }
    }
}

TEST(PrepareGGUFWeights, NativeLoweringDoesNotModifyIneligibleModels) {
    const auto model = make_model(1);
    const auto before = model->get_ordered_ops();
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);
}

TEST(PrepareGGUFWeights, ExecutionGateMatchesCurrentFcAndGatherSupport) {
    const auto model = make_model(0, gguf::GGUF_TYPE_Q8_0);
    EXPECT_TRUE(can_execute_native_gguf_weights(*model, true, true));
    EXPECT_FALSE(can_execute_native_gguf_weights(*model, false, true));
    EXPECT_FALSE(can_execute_native_gguf_weights(*model, true, false));
    EXPECT_TRUE(can_execute_native_gguf_weights(*make_model(), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(*make_model(0, gguf::GGUF_TYPE_Q5_K), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(*make_model(0, gguf::GGUF_TYPE_Q6_K), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(
        *make_model(0, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q8_0, {Dimension(1, -1), 256}), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(
        *make_model(0, gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, {2, 1, 3, 256}), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(
        *make_model(0, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q8_0, {1, 1, 256}), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(
        *make_model(0, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q8_0, {-1, 256}), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(
        *make_model(0, gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, {-1, 1, 3, 256}), true, true));
    EXPECT_TRUE(can_execute_native_gguf_weights(
        *make_model(0, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q8_0, {2, 1, 256}), true, true));
    for (const auto& unsupported : {make_model(0, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q8_0, {0, 256}),
                                   make_model(0, gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, {0, 1, 3, 256}),
                                   make_model(0, gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, {32768, 32768, 3, 256}),
                                   make_model(0, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q8_0, {1, 0, 256}),
                                   make_model(0, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q8_0, {1, 1, 0, 256})}) {
        EXPECT_EQ(get_gguf_weight_eligibility(*unsupported), GgufWeightEligibility::NativeCandidate);
        EXPECT_FALSE(can_execute_native_gguf_weights(*unsupported, true, true));
    }
    const auto gather = model->get_results()[1]->get_input_node_shared_ptr(0);
    gather->get_rt_info()["dontReverseIndices"] = true;
    const auto before = model->get_ordered_ops();
    EXPECT_FALSE(can_execute_native_gguf_weights(*model, true, true));
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);
}

TEST(PrepareGGUFWeights, SegmentedDuplicateColumnsRequestAtomicCompatibilityFallback) {
    const auto contiguous = make_weight(gguf::GGUF_TYPE_Q8_0);
    const auto first = make_weight(gguf::GGUF_TYPE_Q8_0);
    const auto second = make_weight(gguf::GGUF_TYPE_Q8_0);
    std::vector<int64_t> columns(256);
    for (size_t index = 0; index < columns.size(); ++index) {
        columns[index] = static_cast<int64_t>(index % 32);
    }
    const auto segmented = std::make_shared<GGUFFileWeight>(OutputVector{first->input_value(0), second->input_value(0)},
                                                           Shape{4, 256},
                                                           gguf::GGUF_TYPE_Q8_0,
                                                           "segmented.weight",
                                                           columns);
    const auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, Dimension(1, -1), 256});
    const auto native_candidate = std::make_shared<ov::op::v0::MatMul>(input, contiguous, false, true);
    const auto needs_compatibility = std::make_shared<ov::op::v0::MatMul>(input, segmented, false, true);
    {
        const auto control = std::make_shared<Model>(OutputVector{native_candidate}, ParameterVector{input});
        ASSERT_TRUE(can_execute_native_gguf_weights(*control, true, true));
    }
    const auto model = std::make_shared<Model>(OutputVector{native_candidate, needs_compatibility}, ParameterVector{input});
    const auto before = model->get_ordered_ops();
    ASSERT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::Compatibility);
    EXPECT_FALSE(can_execute_native_gguf_weights(*model, true, true));
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);
    EXPECT_EQ(model->get_results()[0]->input_value(0).get_node_shared_ptr(), native_candidate);
    EXPECT_EQ(model->get_results()[1]->input_value(0).get_node_shared_ptr(), needs_compatibility);
}

TEST(PrepareGGUFWeights, PartialColumnSelectionRequestsCompatibilityFallback) {
    const auto original = make_weight(gguf::GGUF_TYPE_Q8_0);
    std::vector<int64_t> columns(128);
    for (size_t column = 0; column < columns.size(); ++column) {
        columns[column] = static_cast<int64_t>(column + 128);
    }
    const auto weight = std::make_shared<GGUFFileWeight>(original->input_value(0),
                                                        original->get_output_shape(0),
                                                        gguf::GGUF_TYPE_Q8_0,
                                                        "partial.weight",
                                                        columns);
    const auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 128});
    const auto projection = std::make_shared<ov::op::v0::MatMul>(input, weight, false, true);
    const auto model = std::make_shared<Model>(OutputVector{projection}, ParameterVector{input});
    const auto before = model->get_ordered_ops();
    EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::Compatibility);
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);
}

TEST(PrepareGGUFWeights, RowGatherWithColumnPermutationRequestsCompatibilityFallback) {
    const auto original = make_weight(gguf::GGUF_TYPE_Q8_0);
    const auto shape = original->get_output_shape(0);
    std::vector<int64_t> columns(shape.back());
    for (size_t column = 0; column < columns.size(); ++column) {
        columns[column] = static_cast<int64_t>((column + 32) % columns.size());
    }
    const auto weight = std::make_shared<GGUFFileWeight>(original->input_value(0),
                                                        shape,
                                                        gguf::GGUF_TYPE_Q8_0,
                                                        "permuted.weight",
                                                        columns);
    const auto indices = Constant::create(element::i32, Shape{1}, {0});
    const auto axis = Constant::create(element::i64, Shape{}, {0});
    const auto gather = std::make_shared<ov::op::v8::Gather>(weight, indices, axis);
    const auto model = std::make_shared<Model>(OutputVector{gather}, ParameterVector{});
    const auto before = model->get_ordered_ops();
    EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::Compatibility);
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);
}

void check_native_segmented_q80_projection(bool permute_columns) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    constexpr size_t width = 256;
    constexpr size_t channels = 3;
    constexpr size_t block_bytes = 34;
    constexpr size_t row_bytes = width / 32 * block_bytes;
    std::vector<uint8_t> packed(channels * row_bytes);
    for (size_t channel = 0; channel < channels; ++channel) {
        for (size_t offset = channel * row_bytes; offset < (channel + 1) * row_bytes; offset += block_bytes) {
            packed[offset + 1] = 0x3c;
            const auto block = offset % row_bytes / block_bytes;
            std::fill_n(packed.begin() + offset + 2, 32, static_cast<uint8_t>((channel + 1) * (block + 1)));
        }
    }
    const auto head = std::make_shared<Constant>(element::ggufq80, Shape{2, width}, packed.data());
    const auto tail = std::make_shared<Constant>(element::ggufq80, Shape{1, width}, packed.data() + 2 * row_bytes);
    std::vector<int64_t> columns;
    if (permute_columns) {
        for (size_t column = 0; column < width; ++column) {
            columns.push_back(static_cast<int64_t>(column < 96 ? (column + 32) % 96 : column));
        }
    }
    const auto weights = std::make_shared<GGUFFileWeight>(OutputVector{tail, head},
                                                         Shape{channels, width},
                                                         gguf::GGUF_TYPE_Q8_0,
                                                         "segmented.weight",
                                                         columns);
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, width});
    const auto matmul = std::make_shared<ov::op::v0::MatMul>(activation, weights, false, true);
    const auto model = std::make_shared<Model>(OutputVector{matmul}, ParameterVector{activation});
    ASSERT_TRUE(can_execute_native_gguf_weights(*model, true, true));
    ASSERT_TRUE(lower_native_gguf_weights(model));
    const auto fc = as_type_ptr<op::FullyConnectedCompressed>(model->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_TRUE(fc);
    EXPECT_EQ(is_type<ov::op::v8::Gather>(fc->get_input_node_ptr(0)), permute_columns);
    const auto combined = as_type_ptr<Constant>(fc->get_input_node_shared_ptr(1));
    ASSERT_TRUE(combined);
    ASSERT_EQ(combined->get_element_type(), element::ggufq80);
    ASSERT_EQ(combined->get_byte_size(), packed.size());
    const auto* bytes = combined->get_data_ptr<uint8_t>();
    EXPECT_TRUE(std::equal(packed.begin() + 2 * row_bytes, packed.end(), bytes));
    EXPECT_TRUE(std::equal(packed.begin(), packed.begin() + 2 * row_bytes, bytes + row_bytes));

    auto request = core.compile_model(model, "GPU", ov::enable_profiling(true), ov::hint::inference_precision(element::f32))
                       .create_infer_request();
    Tensor input(element::f32, {1, width});
    std::fill_n(input.data<float>(), width, permute_columns ? 0.f : 1.f);
    if (permute_columns) {
        input.data<float>()[0] = 1.f;
    }
    request.set_input_tensor(input);
    request.infer();
    const auto profile = request.get_profiling_info();
    EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
        return entry.status == ProfilingInfo::Status::EXECUTED && entry.exec_type.find("fc_gguf") != std::string::npos;
    }));
    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_shape(), (Shape{1, channels}));
    ASSERT_EQ(output.get_element_type(), element::f32);
    const auto* values = output.data<const float>();
    const auto expected = permute_columns ? 2.f : 32.f * (1 + 2 + 3 + 4 + 5 + 6 + 7 + 8);
    EXPECT_EQ(values[0], 3.f * expected);
    EXPECT_EQ(values[1], expected);
    EXPECT_EQ(values[2], 2.f * expected);
}

TEST(PrepareGGUFWeights, NativeSegmentedQ80ProjectionPreservesRowOrder) {
    check_native_segmented_q80_projection(false);
}

TEST(PrepareGGUFWeights, NativeSegmentedQ80ProjectionInvertsColumnPermutation) {
    check_native_segmented_q80_projection(true);
}

TEST(PrepareGGUFWeights, NativeLoweringLeavesOtherModelsSharingWeightsUnchanged) {
    const auto model = make_model(0, gguf::GGUF_TYPE_Q8_0);
    const auto projection = model->get_results()[0]->get_input_node_shared_ptr(0);
    const auto weight = projection->input_value(1);
    const auto indices = Constant::create(element::i32, Shape{1}, {0});
    const auto axis = Constant::create(element::i64, Shape{}, {1});
    const auto external_gather = std::make_shared<ov::op::v8::Gather>(weight, indices, axis);
    const auto other = std::make_shared<Model>(OutputVector{external_gather}, ParameterVector{});
    auto other_result = std::make_shared<ov::op::v0::Result>(projection);
    const auto before = model->get_ordered_ops();
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);
    other_result.reset();

    ASSERT_TRUE(lower_native_gguf_weights(model));
    EXPECT_EQ(other->get_results()[0]->get_input_node_ptr(0), external_gather.get());
    EXPECT_EQ(external_gather->input_value(0), weight);
}

TEST(PrepareGGUFWeights, NativeRankFourFcBindsRawBlockInputsAndRestoresShape) {
    for (const PartialShape shape : {PartialShape{2, 1, 3, 256}, PartialShape{-1, 1, -1, 256}}) {
        SCOPED_TRACE(shape);
        const auto model = make_model(0, gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, shape);
        const auto expected = model->get_output_partial_shape(0);
        ASSERT_TRUE(lower_native_gguf_weights(model));
        const auto restore = as_type_ptr<ov::op::v1::Reshape>(model->get_results()[0]->get_input_node_shared_ptr(0));
        ASSERT_TRUE(restore);
        const auto fc = as_type_ptr<op::FullyConnectedCompressed>(restore->get_input_node_shared_ptr(0));
        ASSERT_TRUE(fc);
        EXPECT_EQ(fc->get_input_partial_shape(0).rank(), 2);
        EXPECT_EQ(fc->get_weights_layout(), op::FcWeightsLayout::NK);
        EXPECT_EQ(fc->get_input_element_type(1), gguf::gguf_native_element_type(gguf::GGUF_TYPE_Q4_K));
        EXPECT_TRUE(is_type<op::Placeholder>(fc->get_input_node_shared_ptr(2)));
        const auto scale = as_type_ptr<Constant>(fc->get_input_node_shared_ptr(3));
        ASSERT_TRUE(scale);
        EXPECT_EQ(scale->get_element_type(), element::f16);
        EXPECT_EQ(scale->cast_vector<float>(), std::vector<float>{1.f});
        EXPECT_TRUE(is_type<op::Placeholder>(fc->get_input_node_shared_ptr(4)));
        EXPECT_EQ(model->get_output_partial_shape(0), expected);
    }
}

TEST(PrepareGGUFWeights, GpuCompileAndQueryPreserveCompatibility) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    const auto& engine = ::tests::get_test_engine();
    const auto& device = engine.get_device_info();
    const bool native_enabled = engine.runtime_type() == cldnn::runtime_types::ocl && device.gfx_ver.major == 30 &&
                                device.supports_fp16 && device.supports_immad && device.supports_intel_required_subgroup_size;
    const auto has_native_kernel = [](const auto& profile, const char* kernel) {
        return std::any_of(profile.begin(), profile.end(), [kernel](const auto& entry) {
            return entry.status == ProfilingInfo::Status::EXECUTED && entry.exec_type.find(kernel) != std::string::npos;
        });
    };
    for (const int64_t axis : {0, 1}) {
        SCOPED_TRACE(axis);
        const auto model = make_model(axis);
        const auto indices = std::make_shared<ov::op::v0::Parameter>(element::i32, PartialShape{1});
        model->get_results()[1]->get_input_node_shared_ptr(0)->input(1).replace_source_output(indices->output(0));
        model->add_parameters({indices});
        model->set_rt_info(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0}, "quantized_types");
        const auto original = model->get_ordered_ops();
        const auto supported = core.query_model(model, "GPU");
        EXPECT_EQ(supported.count("gguf_projection"), 1);
        EXPECT_EQ(supported.count("gguf_gather"), 1);

        const auto compatible = model->clone();
        ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(compatible));
        auto actual = core.compile_model(model, "GPU", ov::enable_profiling(true)).create_infer_request();
        auto expected = core.compile_model(compatible, "GPU", ov::enable_profiling(true)).create_infer_request();
        EXPECT_EQ(model->get_ordered_ops(), original);

        Tensor input(element::f32, {1, 256});
        std::fill_n(input.data<float>(), input.get_size(), 1.f);
        Tensor index_input(element::i32, {1});
        index_input.data<int32_t>()[0] = 0;
        actual.set_input_tensor(0, input);
        actual.set_input_tensor(1, index_input);
        expected.set_input_tensor(0, input);
        expected.set_input_tensor(1, index_input);
        actual.infer();
        expected.infer();
        const auto actual_profile = actual.get_profiling_info();
        const auto compatible_profile = expected.get_profiling_info();
        EXPECT_FALSE(actual_profile.empty());
        EXPECT_FALSE(compatible_profile.empty());
        for (const auto* kernel : {"fc_gguf", "gather_gguf"}) {
            SCOPED_TRACE(kernel);
            EXPECT_EQ(has_native_kernel(actual_profile, kernel), native_enabled && axis == 0);
            EXPECT_FALSE(has_native_kernel(compatible_profile, kernel));
        }
        for (size_t port = 0; port < model->get_output_size(); ++port) {
            const auto output = actual.get_output_tensor(port);
            const auto reference = expected.get_output_tensor(port);
            ASSERT_EQ(output.get_shape(), reference.get_shape());
            const auto* values = output.data<const float>();
            EXPECT_TRUE(std::equal(values, values + output.get_size(), reference.data<const float>()));
        }
        EXPECT_FLOAT_EQ(actual.get_output_tensor(1).data<const float>()[0], 1.f);
    }
}

void check_native_gather(bool dynamic) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    const auto indices = std::make_shared<ov::op::v0::Parameter>(element::i32,
                                                               dynamic ? PartialShape{-1} : PartialShape{2});
    const auto axis = Constant::create(element::i64, Shape{}, {0});
    const auto gather = std::make_shared<ov::op::v8::Gather>(make_weight(gguf::GGUF_TYPE_Q8_0), indices, axis);
    gather->set_friendly_name("native_gguf_embedding");
    const auto model = std::make_shared<Model>(OutputVector{gather}, ParameterVector{indices});
    const auto compatible = model->clone();
    ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(compatible));
    ASSERT_TRUE(can_execute_native_gguf_weights(*model, true, false));
    ASSERT_TRUE(lower_native_gguf_weights(model));

    auto actual = core.compile_model(model, "GPU", ov::enable_profiling(true)).create_infer_request();
    auto expected = core.compile_model(compatible, "GPU").create_infer_request();
    Tensor input(element::i32, {2});
    input.data<int32_t>()[0] = 1;
    input.data<int32_t>()[1] = 0;
    actual.set_input_tensor(input);
    expected.set_input_tensor(input);
    actual.infer();
    expected.infer();

    const auto profile = actual.get_profiling_info();
    EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
        return entry.status == ProfilingInfo::Status::EXECUTED &&
               entry.exec_type.find("gather_gguf") != std::string::npos;
    }));
    const auto output = actual.get_output_tensor();
    const auto reference = expected.get_output_tensor();
    ASSERT_EQ(output.get_element_type(), element::f32);
    ASSERT_EQ(reference.get_element_type(), output.get_element_type());
    ASSERT_EQ(output.get_shape(), (Shape{2, 256}));
    ASSERT_EQ(reference.get_shape(), output.get_shape());
    const auto* values = output.data<const float>();
    EXPECT_TRUE(std::equal(values, values + output.get_size(), reference.data<const float>()));
    EXPECT_FLOAT_EQ(values[0], 2.f);
    EXPECT_FLOAT_EQ(values[256], 1.f);

    if (!dynamic) {
        return;
    }
    Tensor repeated(element::i32, {3});
    std::fill_n(repeated.data<int32_t>(), repeated.get_size(), -1);
    actual.set_input_tensor(repeated);
    expected.set_input_tensor(repeated);
    actual.infer();
    expected.infer();
    const auto second_output = actual.get_output_tensor();
    const auto second_reference = expected.get_output_tensor();
    ASSERT_EQ(second_output.get_shape(), (Shape{3, 256}));
    ASSERT_EQ(second_reference.get_shape(), second_output.get_shape());
    const auto* second_values = second_output.data<const float>();
    EXPECT_TRUE(std::equal(second_values,
                           second_values + second_output.get_size(),
                           second_reference.data<const float>()));
    EXPECT_FLOAT_EQ(second_values[512], 2.f);
}

TEST(PrepareGGUFWeights, NativeStaticGatherCompilesPackedConstantAndMatchesCompatibility) {
    check_native_gather(false);
}

TEST(PrepareGGUFWeights, NativeGatherCompilesPackedConstantAndMatchesCompatibility) {
    check_native_gather(true);
}

void check_native_q8_fc(bool dynamic) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    constexpr size_t channels = 2;
    constexpr size_t width = 256;
    constexpr size_t block_elements = 32;
    constexpr size_t block_bytes = 34;
    const Shape weight_shape{channels, width};
    std::vector<uint8_t> bytes(channels * width / block_elements * block_bytes);
    std::vector<float> dense_weights(channels * width);
    for (size_t block = 0; block < dense_weights.size() / block_elements; ++block) {
        const auto scale = block % 2 == 0 ? 0.5f : 1.5f;
        bytes[block * block_bytes + 1] = block % 2 == 0 ? 0x38 : 0x3e;
        for (size_t index = 0; index < block_elements; ++index) {
            const auto quant = static_cast<int>((11 * block + 7 * index) % 29) - 14;
            bytes[block * block_bytes + 2 + index] = static_cast<uint8_t>(quant);
            dense_weights[block * block_elements + index] = scale * quant;
        }
    }
    const auto packed = std::make_shared<Constant>(element::ggufq80, weight_shape, bytes.data());
    const auto weight = std::make_shared<GGUFFileWeight>(packed, weight_shape, gguf::GGUF_TYPE_Q8_0, "fc.weight");
    const PartialShape activation_shape{dynamic ? Dimension(1, -1) : Dimension(3), width};
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, activation_shape);
    const auto projection = std::make_shared<ov::op::v0::MatMul>(activation, weight, false, true);
    const auto model = std::make_shared<Model>(OutputVector{projection}, ParameterVector{activation});
    const auto compatible = model->clone();
    ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(compatible));
    ASSERT_TRUE(can_execute_native_gguf_weights(*model, true, true));
    ASSERT_TRUE(lower_native_gguf_weights(model));

    InferRequest actual;
    InferRequest expected;
    ASSERT_NO_THROW(actual = core.compile_model(model, "GPU", ov::enable_profiling(true),
                                                ov::hint::inference_precision(element::f32)).create_infer_request());
    ASSERT_NO_THROW(expected = core.compile_model(compatible, "GPU", ov::hint::inference_precision(element::f32))
                                   .create_infer_request());
    for (const auto rows : dynamic ? std::vector<size_t>{1, 5, 2} : std::vector<size_t>{3}) {
        SCOPED_TRACE(rows);
        Tensor input(element::f32, {rows, width});
        auto* activation_values = input.data<float>();
        for (size_t index = 0; index < input.get_size(); ++index) {
            activation_values[index] = 0.25f * (static_cast<int>((5 * index + 3 * (index / width)) % 23) - 11);
        }
        actual.set_input_tensor(input);
        expected.set_input_tensor(input);
        actual.infer();
        expected.infer();

        const auto profile = actual.get_profiling_info();
        EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
            return entry.status == ProfilingInfo::Status::EXECUTED &&
                   entry.exec_type.find("fc_gguf") != std::string::npos;
        }));
        const auto output = actual.get_output_tensor();
        const auto reference = expected.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), element::f32);
        ASSERT_EQ(reference.get_element_type(), output.get_element_type());
        ASSERT_EQ(output.get_shape(), (Shape{rows, channels}));
        ASSERT_EQ(reference.get_shape(), output.get_shape());
        const auto* values = output.data<const float>();
        EXPECT_TRUE(std::equal(values, values + output.get_size(), reference.data<const float>()));
        for (size_t row = 0; row < rows; ++row) {
            for (size_t channel = 0; channel < channels; ++channel) {
                float dot = 0.f;
                for (size_t index = 0; index < width; ++index) {
                    dot += activation_values[row * width + index] * dense_weights[channel * width + index];
                }
                EXPECT_FLOAT_EQ(values[row * channels + channel], dot);
            }
        }
    }

    const auto unsupported = model->clone();
    const auto fc = as_type_ptr<op::FullyConnectedCompressed>(unsupported->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_TRUE(fc);
    fc->set_argument(3, Constant::create(element::f16, Shape{1}, {2.f}));
    EXPECT_THROW(core.compile_model(unsupported, "GPU"), ov::Exception);
}

TEST(PrepareGGUFWeights, NativeFcCompilesPackedConstantAndMatchesCompatibility) {
    check_native_q8_fc(false);
}

TEST(PrepareGGUFWeights, NativeDynamicQ8FcUpdatesRowsAndMatchesCompatibility) {
    check_native_q8_fc(true);
}

struct KQuantWeights {
    std::shared_ptr<GGUFFileWeight> packed;
    std::vector<float> dense;
};

KQuantWeights make_k_quant_weights(element::Type weight_type,
                                  decltype(gguf::GGUF_TYPE_Q4_K) gguf_type,
                                  size_t block_bytes,
                                  const Shape& weight_shape) {
    const size_t block_elements = element::gguf_block_elem_count(weight_type);
    constexpr size_t group_elements = 32;
    constexpr size_t groups = 256 / group_elements;
    std::vector<float> dense_weights(shape_size(weight_shape));
    std::vector<uint8_t> bytes(dense_weights.size() / block_elements * block_bytes);
    for (size_t block = 0; block < dense_weights.size() / block_elements; ++block) {
        auto* packed_block = bytes.data() + block * block_bytes;
        const auto scale = block % 2 == 0 ? 0.25f : 0.5f;
        if (weight_type == element::ggufq80) {
            packed_block[1] = block % 2 == 0 ? 0x34 : 0x38;
            for (size_t index = 0; index < block_elements; ++index) {
                const auto quant = static_cast<int>((13 * index + 11 * block) % 256) - 128;
                packed_block[2 + index] = static_cast<uint8_t>(quant);
                dense_weights[block * block_elements + index] = scale * quant;
            }
            continue;
        }
        if (weight_type == element::ggufq6k) {
            packed_block[209] = block % 2 == 0 ? 0x34 : 0x38;
            for (size_t index = 0; index < block_elements; ++index) {
                const auto group = index / 16;
                const auto signed_scale = static_cast<int>((29 * group + 11 * block + 5) % 256) - 128;
                packed_block[192 + group] = static_cast<uint8_t>(signed_scale);
                const auto quant = (13 * index + 7 * (index / 32) + 3 * block) % 64;
                const auto segment = (index % 128) / 32;
                const auto low_index = (index / 128) * 64 + (index % 64);
                const auto high_index = 128 + (index / 128) * 32 + index % 32;
                packed_block[low_index] |= static_cast<uint8_t>((quant & 0x0f) << (4 * (segment / 2)));
                packed_block[high_index] |= static_cast<uint8_t>((quant >> 4) << (2 * segment));
                dense_weights[block * block_elements + index] = scale * signed_scale * (static_cast<int>(quant) - 32);
            }
            continue;
        }

        const bool q5_k = weight_type == element::ggufq5k;
        const auto minimum_scale = block % 2 == 0 ? 0.5f : 0.25f;
        packed_block[1] = block % 2 == 0 ? 0x34 : 0x38;
        packed_block[3] = block % 2 == 0 ? 0x38 : 0x34;
        std::array<uint8_t, groups> scales{};
        std::array<uint8_t, groups> minima{};
        for (size_t group = 0; group < groups; ++group) {
            scales[group] = static_cast<uint8_t>((17 * group + 11 * block + 5) % 64);
            minima[group] = static_cast<uint8_t>((13 * group + 7 * block + 9) % 64);
            for (size_t lane = 0; lane < group_elements; ++lane) {
                const auto quant = (7 * lane + 5 * group + 3 * block) % (q5_k ? 32 : 16);
                const auto packed_index = (q5_k ? 48 : 16) + (group / 2) * group_elements + lane;
                packed_block[packed_index] |= static_cast<uint8_t>((quant & 0x0f) << (4 * (group % 2)));
                if (q5_k) {
                    packed_block[16 + lane] |= static_cast<uint8_t>((quant >> 4) << group);
                }
                dense_weights[block * block_elements + group * group_elements + lane] =
                    scale * scales[group] * quant - minimum_scale * minima[group];
            }
        }
        for (size_t group = 0; group < groups / 2; ++group) {
            const auto upper_group = group + groups / 2;
            packed_block[4 + group] = static_cast<uint8_t>(scales[group] | ((scales[upper_group] & 0x30) << 2));
            packed_block[8 + group] = static_cast<uint8_t>(minima[group] | ((minima[upper_group] & 0x30) << 2));
            packed_block[12 + group] = static_cast<uint8_t>((scales[upper_group] & 0x0f) |
                                                           ((minima[upper_group] & 0x0f) << 4));
        }
    }

    const auto packed = std::make_shared<Constant>(weight_type, weight_shape, bytes.data());
    return {std::make_shared<GGUFFileWeight>(packed, weight_shape, gguf_type, "k_quant.weight"),
            std::move(dense_weights)};
}

void check_fp16_transcode(element::Type type, gguf::GgufTensorType gguf_type, size_t block_bytes, const Shape& shape,
                          bool shuffled = false) {
    auto& engine = ::tests::get_test_engine();
    if (engine.runtime_type() != cldnn::runtime_types::ocl || !engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "Requires an FP16 OpenCL device";
    }
    const auto weights = make_k_quant_weights(type, gguf_type, block_bytes, shape);
    const auto packed = as_type_ptr<Constant>(weights.packed->get_input_node_shared_ptr(0));
    ASSERT_TRUE(packed);
    const auto raw = engine.allocate_memory({PartialShape(shape), type, cldnn::format::bfyx}, false);
    auto& stream = engine.get_service_stream();
    const auto copied = raw->copy_from(stream, packed->get_data_ptr(), 0, 0, packed->get_byte_size(), false);
    const auto transcoded = engine.allocate_memory({PartialShape(shape), element::f16, cldnn::format::bfyx}, false);
    ocl::GgufFp16TranscodeKernel kernel(engine, type, shuffled);
    if (shuffled) {
        copied->wait();
        cldnn::kernel::ptr shuffle_kernel;
        auto packed_weights = ocl::upload_shuffled_gguf_weights(engine, raw->get_layout(), type, shape,
                                                               packed->get_data_ptr(), shuffle_kernel);
        kernel.enqueue(stream, packed_weights, transcoded, {})->wait();
    } else {
        kernel.enqueue(stream, raw, transcoded, {copied})->wait();
    }
    const cldnn::mem_lock<ov::float16> values(transcoded, stream);
    for (size_t index = 0; index < weights.dense.size(); ++index) {
        ASSERT_EQ(values.data()[index], ov::float16(weights.dense[index])) << index;
    }
}

TEST(PrepareGGUFWeights, ActivationQuantizationMatchesIndependentInt8Reference) {
    auto& engine = ::tests::get_test_engine();
    if (engine.runtime_type() != cldnn::runtime_types::ocl || !engine.get_device_info().supports_fp16 ||
        engine.get_device_info().max_work_group_size < 256) {
        GTEST_SKIP() << "Requires FP16 OpenCL and 256 work items per group";
    }
    constexpr size_t rows = 4;
    constexpr size_t width = 2048;
    auto& stream = engine.get_service_stream();
    for (const auto configured_group : {size_t{0}, size_t{256}, size_t{128}}) {
        SCOPED_TRACE(configured_group);
        const auto group = configured_group == 0 ? width : configured_group;
        const auto groups = width / group;
        const Shape activation_shape{rows, width};
        auto input = engine.allocate_memory({activation_shape, element::f16, cldnn::format::bfyx});
        auto quantized = engine.allocate_memory({activation_shape, element::i8, cldnn::format::bfyx});
        auto scales = engine.allocate_memory({Shape{rows, groups}, element::f16, cldnn::format::bfyx});
        std::vector<float16> activation(rows * width);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < width; ++col) {
                const auto magnitude = static_cast<float>((13 * col + 7 * row + 5 * (col / group)) % 31);
                const std::array<float, rows> values{0.f, magnitude / 16.f, -magnitude / 4.f,
                                                     (magnitude - 17.f) / 16384.f};
                activation[row * width + col] = float16(values[row]);
            }
        }
        const auto copied = input->copy_from(stream, activation.data(), false);
        ocl::GgufActivationQuantizeKernel kernel(engine, width, configured_group);
        kernel.enqueue(stream, input, quantized, scales, {copied})->wait();
        const cldnn::mem_lock<int8_t> actual_quantized(quantized, stream);
        const cldnn::mem_lock<float16> actual_scales(scales, stream);
        for (size_t offset = 0; offset < activation.size(); offset += group) {
            float maximum = static_cast<float>(float16(0.003f));
            for (size_t index = offset; index < offset + group; ++index)
                maximum = std::max(maximum, std::abs(static_cast<float>(activation[index])));
            const auto inverse = static_cast<float>(float16(127.f / maximum));
            ASSERT_EQ(actual_scales.data()[offset / group], float16(1.f / inverse));
            for (size_t index = offset; index < offset + group; ++index) {
                const auto rounded = std::nearbyint(static_cast<float>(activation[index]) * inverse);
                const auto expected = static_cast<int>(std::clamp(rounded, -128.f, 127.f));
                ASSERT_EQ(static_cast<int>(actual_quantized.data()[index]), expected) << "index=" << index;
            }
        }
    }
}

TEST(PrepareGGUFWeights, RawQ4KTranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, {3, 768});
}

TEST(PrepareGGUFWeights, RawQ5KTranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, {3, 768});
}

TEST(PrepareGGUFWeights, RawQ6KTranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, {3, 768});
}

TEST(PrepareGGUFWeights, RawQ80TranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, {3, 96});
}

TEST(PrepareGGUFWeights, ShuffledQ4KTranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, {48, 768}, true);
}

TEST(PrepareGGUFWeights, ShuffledQ5KTranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, {48, 768}, true);
}

TEST(PrepareGGUFWeights, ShuffledQ6KTranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, {48, 768}, true);
}

TEST(PrepareGGUFWeights, ShuffledQ80TranscodeProducesContiguousFp16Weights) {
    check_fp16_transcode(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, {48, 768}, true);
}

void check_native_k_quant_fc(element::Type weight_type,
                             decltype(gguf::GGUF_TYPE_Q4_K) gguf_type,
                             size_t block_bytes,
                             bool dynamic = false,
                             size_t rank = 2,
                             bool test_empty_rows = false) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }

    constexpr size_t channels = 3;
    constexpr size_t width = 512;
    const auto weights = make_k_quant_weights(weight_type, gguf_type, block_bytes, {channels, width});
    std::vector<Dimension> dimensions(rank - 2, Dimension(1));
    dimensions.insert(dimensions.end(), {dynamic ? Dimension(test_empty_rows ? 0 : 1, -1) : Dimension(3), width});
    if (dynamic && rank == 3) {
        dimensions.front() = Dimension(2);
    } else if (dynamic && rank == 4 && !test_empty_rows) {
        dimensions.front() = Dimension(1, -1);
    }
    const auto activation_shape = !dynamic && rank == 4 ? PartialShape{2, 2, 3, width} : PartialShape(dimensions);
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, activation_shape);
    const auto projection = std::make_shared<ov::op::v0::MatMul>(activation, weights.packed, false, true);
    const auto model = std::make_shared<Model>(OutputVector{projection}, ParameterVector{activation});
    ASSERT_TRUE(can_execute_native_gguf_weights(*model, true, true));
    ASSERT_TRUE(lower_native_gguf_weights(model));

    const auto ops = model->get_ordered_ops();
    ASSERT_TRUE(std::none_of(ops.begin(), ops.end(), [](const auto& node) {
        return node->get_rt_info().count(gguf_shuffle_pending) != 0;
    }));
    auto request = core.compile_model(model, "GPU", ov::enable_profiling(true), ov::hint::inference_precision(element::f32))
                       .create_infer_request();
    std::vector<Shape> input_shapes;
    if (dynamic) {
        const auto sequence = test_empty_rows ? std::vector<size_t>{0, 1, 0, 33, 1} : std::vector<size_t>{1, 5, 2};
        for (const auto rows : sequence) {
            Shape shape(rank - 2, 1);
            shape.insert(shape.end(), {rows, width});
            if (rank == 3) {
                shape.front() = 2;
            } else if (rank == 4 && !test_empty_rows) {
                shape.front() = rows;
                shape[2] = rows == 5 ? 2 : 1;
            }
            input_shapes.push_back(shape);
        }
    } else {
        input_shapes.push_back(activation_shape.to_shape());
    }
    for (const auto& input_shape : input_shapes) {
        const auto rows = shape_size(input_shape) / width;
        SCOPED_TRACE(rows);
        Tensor input(element::f32, input_shape);
        auto* activation_values = rows == 0 ? nullptr : input.data<float>();
        for (size_t index = 0; index < input.get_size(); ++index) {
            activation_values[index] = 0.25f * (static_cast<int>((5 * index + 3 * (index / width) + rows) % 23) - 11);
        }
        request.set_input_tensor(input);
        request.infer();
        const auto profile = request.get_profiling_info();
        const auto native_fc = std::find_if(profile.begin(), profile.end(), [](const auto& entry) {
            return entry.exec_type.find("fc_gguf") != std::string::npos;
        });
        if (rows != 0) {
            ASSERT_NE(native_fc, profile.end());
            EXPECT_EQ(native_fc->status, ProfilingInfo::Status::EXECUTED);
        } else if (&input_shape == &input_shapes.front() && native_fc != profile.end()) {
            EXPECT_EQ(native_fc->real_time.count(), 0);
        }
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), element::f32);
        auto output_shape = input_shape;
        output_shape.back() = channels;
        ASSERT_EQ(output.get_shape(), output_shape);
        if (rows == 0) {
            EXPECT_EQ(output.get_size(), 0);
            continue;
        }
        const auto* values = output.data<const float>();
        for (size_t row = 0; row < rows; ++row) {
            for (size_t channel = 0; channel < channels; ++channel) {
                float dot = 0.f;
                for (size_t index = 0; index < width; ++index) {
                    dot += activation_values[row * width + index] * weights.dense[channel * width + index];
                }
                EXPECT_FLOAT_EQ(values[row * channels + channel], dot) << "row=" << row << ", channel=" << channel;
            }
        }
    }
}

TEST(PrepareGGUFWeights, NativeDynamicRawQ4KFcRecoversAfterEmptyRows) {
    check_native_k_quant_fc(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, true, 2, true);
}

TEST(PrepareGGUFWeights, NativeDynamicRawRank3Q4KFcRecoversAfterEmptyRows) {
    check_native_k_quant_fc(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, true, 3, true);
}

TEST(PrepareGGUFWeights, NativeDynamicRawRank4Q6KFcRecoversAfterEmptyRows) {
    check_native_k_quant_fc(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, true, 4, true);
}

TEST(PrepareGGUFWeights, NativeQ4KFcMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144);
}

TEST(PrepareGGUFWeights, NativeQ4KDecodeDispatchesExplicitShuffledWeights) {
    auto& engine = ::tests::get_test_engine();
    const auto& device = engine.get_device_info();
    if (!device.supports_fp16 || !device.supports_intel_required_subgroup_size ||
        !device.supports_intel_subgroups || !device.supports_intel_subgroups_short) {
        GTEST_SKIP() << "Requires Intel short subgroup block reads";
    }

    constexpr size_t channels = 32;
    constexpr size_t width = 512;
    const Shape weight_shape{channels, width};
    const auto weights = make_k_quant_weights(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, weight_shape);
    const auto bytes = as_type_ptr<Constant>(weights.packed->get_input_node_shared_ptr(0));
    ASSERT_TRUE(bytes);
    const cldnn::layout weight_layout{PartialShape(weight_shape), element::ggufq4k, cldnn::format::bfyx};
    const cldnn::layout input_layout{PartialShape{1, width}, element::f32, cldnn::format::bfyx};
    const auto input = engine.allocate_memory(input_layout);
    std::vector<float> activation(width);
    for (size_t index = 0; index < width; ++index) {
        activation[index] = 0.25f * (static_cast<int>(index % 23) - 11);
    }
    ::tests::set_values(input, activation);
    auto raw = engine.allocate_memory(weight_layout, false);
    raw->copy_from(engine.get_service_stream(), bytes->get_data_ptr(), 0, 0, bytes->get_byte_size(), true);
    cldnn::kernel::ptr shuffle_kernel;
    auto shuffled = ocl::upload_shuffled_gguf_weights(engine, weight_layout, element::ggufq4k, weight_shape,
                                                      bytes->get_data_ptr(), shuffle_kernel);
    ASSERT_NE(raw, shuffled);
    for (const bool use_shuffle : {false, true}) {
        SCOPED_TRACE(use_shuffle);
        auto fc = cldnn::fully_connected("fc", cldnn::input_info("input"), "weights");
        fc.gguf_weights_shuffled = use_shuffle;
        cldnn::topology topology(cldnn::input_layout("input", input_layout),
                                 cldnn::data("weights", use_shuffle ? shuffled : raw), fc);
        auto config = ::tests::get_test_default_config(engine);
        config.set_property(allow_new_shape_infer(true));
        cldnn::network network(engine, topology, config);
        network.set_input_data("input", input);
        const auto output = network.execute().at("fc").get_memory();
        const auto implementation = network.get_implementation_info("fc");
        EXPECT_TRUE(implementation.starts_with(use_shuffle ? "fc_gguf_q4k_sg__" : "ocl::fc_gguf::opt__")) << implementation;
        const cldnn::mem_lock<float> values(output, network.get_stream());
        ASSERT_EQ(values.size(), channels);
        for (size_t channel = 0; channel < channels; ++channel) {
            float expected = 0.f;
            for (size_t index = 0; index < width; ++index) {
                expected += activation[index] * weights.dense[channel * width + index];
            }
            EXPECT_FLOAT_EQ(values.data()[channel], expected) << "channel=" << channel;
        }
    }

    auto prefill = cldnn::fully_connected("fc", cldnn::input_info("input"), "weights");
    prefill.gguf_weights_shuffled = true;
    cldnn::topology unsupported(
        cldnn::input_layout("input", {PartialShape{Dimension(2, 64), width}, element::f32, cldnn::format::bfyx}),
        cldnn::data("weights", shuffled), prefill);
    auto config = ::tests::get_test_default_config(engine);
    config.set_property(allow_new_shape_infer(true));
    EXPECT_THROW(static_cast<void>(cldnn::network(engine, unsupported, config)), ov::Exception);
}

void check_static_shuffled_fc(element::Type output_type,
                              element::Type input_type = element::f16,
                              bool sg_fallback = false,
                              element::Type weight_type = element::ggufq4k,
                              gguf::GgufTensorType gguf_type = gguf::GGUF_TYPE_Q4_K,
                              size_t block_bytes = 144,
                              const std::string& format = "q4k") {
    auto& engine = ::tests::get_test_engine();
    constexpr size_t width = 512;
    if (!ocl::can_execute_gguf_prefill(engine, 1024, 128, width, weight_type)) {
        GTEST_SKIP() << "Requires FP16 GGUF prefill support for the selected format";
    }
    const bool fp32_output = output_type == element::f32;
    const bool fp32_input = input_type == element::f32;
    if ((fp32_input || fp32_output) && engine.get_device_info().gfx_ver.major != 30) {
        GTEST_SKIP() << "Requires Xe3 Q4_K mixed prefill support";
    }

    struct PrefillCase {
        size_t rows;
        size_t channels;
        std::string implementation;
    };
        const auto sg_impl = "fc_gguf_" + format + "_sg__";
        const auto cases = sg_fallback
                                                     ? std::vector<PrefillCase>{{1, 48, sg_impl}, {2, 48, sg_impl}, {8, 48, sg_impl}}
                                                     : std::vector<PrefillCase>{
                                                         {2, 128, "fc_gguf_gemm_q4k_small_m__"},
                             PrefillCase{33, 128, "fc_gguf_gemm_q4k_small_m__"},
                             PrefillCase{64, 128, "fc_gguf_gemm_q4k_small_m__"},
                             PrefillCase{65, 128, "fc_gguf_gemm_q4k__"},
                             PrefillCase{256, 128, "fc_gguf_gemm_q4k__"},
                             PrefillCase{288, 128, "fc_gguf_gemm_q4k_tail__"},
                             PrefillCase{289, 128, "fc_gguf_gemm_q4k__"},
                             PrefillCase{512, 256, "fc_gguf_gemm_q4k__"},
                             PrefillCase{792, 128, "fc_gguf_gemm_q4k_tail__"},
                             PrefillCase{1025, 128, "fc_gguf_gemm_q4k__"}};
    for (const auto& test : cases) {
        const auto [rows, channels, expected_impl] = test;
        SCOPED_TRACE(rows);
        if (sg_fallback)
            ASSERT_FALSE(ocl::can_execute_gguf_prefill(engine, 8, channels, width, weight_type));
        const Shape weight_shape{channels, width};
        const auto weights = make_k_quant_weights(weight_type, gguf_type, block_bytes, weight_shape);
        const auto bytes = as_type_ptr<Constant>(weights.packed->get_input_node_shared_ptr(0));
        ASSERT_TRUE(bytes);
        const cldnn::layout weight_layout{PartialShape(weight_shape), weight_type, cldnn::format::bfyx};
        const cldnn::layout input_layout{PartialShape{rows, width}, input_type, cldnn::format::bfyx};
        const auto input = engine.allocate_memory(input_layout);
        std::vector<ov::float16> activation(rows * width);
        std::vector<float> source(rows * width);
        for (size_t index = 0; index < activation.size(); ++index) {
            const auto base = 0.25f * (static_cast<int>((5 * index + 3 * (index / width)) % 23) - 11);
            source[index] = fp32_input && base != 0.f ? base + 0x1p-13f : base;
            activation[index] = ov::float16(source[index]);
        }
        if (fp32_input)
            ::tests::set_values(input, source);
        else
            ::tests::set_values(input, activation);
        cldnn::kernel::ptr shuffle_kernel;
        auto shuffled = ocl::upload_shuffled_gguf_weights(engine, weight_layout, weight_type, weight_shape,
                                                          bytes->get_data_ptr(), shuffle_kernel);
        ASSERT_TRUE(shuffled);

        auto fc = cldnn::fully_connected("fc", cldnn::input_info("input"), "weights");
        fc.gguf_weights_shuffled = true;
        fc.output_data_types = {output_type};
        auto config = ::tests::get_test_default_config(engine);
        config.set_property(allow_new_shape_infer(true));
        cldnn::topology topology(cldnn::input_layout("input", input_layout), cldnn::data("weights", shuffled), fc);
        cldnn::network network(engine, topology, config);
        network.set_input_data("input", input);
        const auto output = network.execute().at("fc").get_memory();
        const auto implementation = network.get_implementation_info("fc");
        ASSERT_TRUE(implementation.starts_with(expected_impl)) << implementation;
        ASSERT_EQ(output->get_layout().data_type, output_type);
        ASSERT_EQ(output->get_layout().get_shape(), (Shape{rows, channels}));
        const auto check = [&](const auto* values) {
            bool distinguishes_fp32 = false;
            for (size_t row = 0; row < rows; ++row) {
                for (size_t channel = 0; channel < channels; ++channel) {
                    float dot = 0.f;
                    for (size_t index = 0; index < width; ++index) {
                           const auto weight = weights.dense[channel * width + index];
                           dot += static_cast<float>(activation[row * width + index]) *
                               (sg_fallback ? weight : static_cast<float>(ov::float16(weight)));
                    }
                    const auto rounded = static_cast<float>(ov::float16(dot));
                    distinguishes_fp32 |= rounded != dot;
                    ASSERT_EQ(static_cast<float>(values[row * channels + channel]), fp32_output ? dot : rounded)
                        << "row=" << row << ", channel=" << channel;
                }
            }
            if (fp32_output)
                EXPECT_TRUE(distinguishes_fp32);
        };
        if (fp32_output) {
            const cldnn::mem_lock<float> values(output, network.get_stream());
            ASSERT_NO_FATAL_FAILURE(check(values.data()));
        } else {
            const cldnn::mem_lock<ov::float16> values(output, network.get_stream());
            ASSERT_NO_FATAL_FAILURE(check(values.data()));
        }
    }
}

TEST(PrepareGGUFWeights, NativeQ4KPrefillDispatchesExplicitShuffledWeights) {
    check_static_shuffled_fc(element::f16);
}

TEST(PrepareGGUFWeights, GpuNativePrefillKeepsUnsupportedSwishSeparate) {
    auto& engine = ::tests::get_test_engine();
    constexpr size_t rows = 65, channels = 128, width = 512;
    if (engine.get_device_info().gfx_ver.major != 30 ||
        !ocl::can_execute_gguf_prefill(engine, rows, channels, width, element::ggufq6k) ||
        !ocl::can_execute_gguf_prefill(engine, rows, channels, width, element::ggufq80)) {
        GTEST_SKIP() << "Requires Xe3 FP16 GGUF DPAS prefill";
    }
    Core core;
    const AnyMap properties{enable_profiling(true), ov::hint::inference_precision(element::f16),
                            ov::hint::dynamic_quantization_group_size(0), num_streams(1)};
    Tensor input(element::f32, {rows, width});
    for (size_t index = 0; index < input.get_size(); ++index) {
        input.data<float>()[index] = (static_cast<int>((5 * index + index / width) % 23) - 11) / 1024.f;
    }
    for (const auto type : {element::ggufq6k, element::ggufq80}) {
        SCOPED_TRACE(type);
        const bool q6 = type == element::ggufq6k;
        const auto weights = make_k_quant_weights(type, q6 ? gguf::GGUF_TYPE_Q6_K : gguf::GGUF_TYPE_Q8_0,
                                                  q6 ? 210 : 34, {channels, width});
        const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, input.get_shape());
        const auto matmul = std::make_shared<ov::op::v0::MatMul>(activation, weights.packed, false, true);
        const auto rounded = std::make_shared<ov::op::v0::Convert>(matmul, element::f16);
        const auto swish = std::make_shared<ov::op::v4::Swish>(rounded);
        swish->set_friendly_name("standalone_swish");
        const auto run = [&](const Output<Node>& output) {
            const auto model = std::make_shared<Model>(OutputVector{output}, ParameterVector{activation});
            auto request = core.compile_model(model, "GPU", properties).create_infer_request();
            request.set_input_tensor(input);
            request.infer();
            return request;
        };
        auto reference = run(rounded);
        auto actual = run(swish);
        const auto profile = actual.get_profiling_info();
        const auto executed = [&](const auto& predicate) {
            return std::any_of(profile.begin(), profile.end(), [&](const auto& entry) {
                return entry.status == ProfilingInfo::Status::EXECUTED && predicate(entry);
            });
        };
        EXPECT_TRUE(executed([](const auto& entry) { return entry.exec_type.find("fc_gguf_gemm_") != std::string::npos; }));
        EXPECT_TRUE(executed([](const auto& entry) { return entry.node_name == "standalone_swish"; }));
        const auto output = actual.get_output_tensor();
        const auto fc_output = reference.get_output_tensor();
        ASSERT_EQ(output.get_shape(), fc_output.get_shape());
        for (size_t index = 0; index < output.get_size(); ++index) {
            const float value = fc_output.data<const float16>()[index];
            const float expected = float16(value / (1.f + std::exp(-value)));
            ASSERT_NEAR(output.data<const float16>()[index], expected, std::max(0.001f, std::abs(expected) * 0.003f))
                << "index=" << index;
        }
    }
}

TEST(PrepareGGUFWeights, NativeQ4KPrefillFusesSameShapeBinaryEpilogue) {
    auto& engine = ::tests::get_test_engine();
    constexpr size_t rows = 65, width = 512, channels = 128;
    if (!ocl::can_execute_gguf_prefill(engine, rows, channels, width)) {
        GTEST_SKIP() << "Requires FP16 GGUF DPAS prefill";
    }
    const Shape weight_shape{channels, width};
    const auto weights = make_k_quant_weights(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, weight_shape);
    const auto packed = as_type_ptr<Constant>(weights.packed->get_input_node_shared_ptr(0));
    const cldnn::layout weight_layout{PartialShape(weight_shape), element::ggufq4k, cldnn::format::bfyx};
    const cldnn::layout input_layout{PartialShape{rows, width}, element::f16, cldnn::format::bfyx};
    const auto input = engine.allocate_memory(input_layout);
    std::vector<float16> activation(rows * width);
    for (size_t index = 0; index < activation.size(); ++index) {
        activation[index] = float16(0.125f * (static_cast<int>((5 * index + index / width) % 23) - 11));
    }
    ::tests::set_values(input, activation);
    cldnn::kernel::ptr shuffle_kernel;
    auto shuffled = ocl::upload_shuffled_gguf_weights(engine, weight_layout, element::ggufq4k, weight_shape,
                                                      packed->get_data_ptr(), shuffle_kernel);
    std::vector<float16> rounded(rows * channels);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t channel = 0; channel < channels; ++channel) {
            float dot = 0;
            for (size_t col = 0; col < width; ++col) {
                dot += static_cast<float>(activation[row * width + col]) *
                       static_cast<float>(float16(weights.dense[channel * width + col]));
            }
            rounded[row * channels + channel] = float16(dot);
        }
    }
    for (const auto mode : {cldnn::eltwise_mode::sum, cldnn::eltwise_mode::prod}) {
        for (const bool broadcast : {false, true}) {
            SCOPED_TRACE(static_cast<int>(mode));
            SCOPED_TRACE(broadcast);
            const cldnn::layout binary_layout{PartialShape{broadcast ? 1 : rows, channels}, element::f16, cldnn::format::bfyx};
            auto fc = cldnn::fully_connected("fc", cldnn::input_info("input"), "weights");
            fc.gguf_weights_shuffled = true;
            fc.output_data_types = {element::f16};
            cldnn::topology topology(cldnn::input_layout("input", input_layout), cldnn::data("weights", shuffled), fc,
                                     cldnn::input_layout("operand", binary_layout),
                                     cldnn::eltwise("binary", {cldnn::input_info("fc"), cldnn::input_info("operand")}, mode),
                                     cldnn::activation("output", cldnn::input_info("binary"), cldnn::activation_func::relu));
            auto config = ::tests::get_test_default_config(engine);
            config.set_property(allow_new_shape_infer(true));
            config.set_property(optimize_data(true));
            config.set_property(ov::hint::dynamic_quantization_group_size(0));
            const auto network = ::tests::get_network(engine, topology, config, ::tests::get_test_stream_ptr(config), !broadcast);
            ASSERT_EQ(network->get_program()->get_node("fc").get_fused_primitives().size(), broadcast ? 0 : 1);
            ASSERT_TRUE(network->get_implementation_info("fc").starts_with("fc_gguf_gemm_q4k__"));
            network->set_input_data("input", input);
            for (size_t iteration = 0; iteration < 2; ++iteration) {
                const auto operand = engine.allocate_memory(binary_layout);
                std::vector<float16> rhs(binary_layout.count());
                for (size_t index = 0; index < rhs.size(); ++index) {
                    rhs[index] = float16(0.125f * (static_cast<int>((index * 3 + index / channels + iteration * 5) % 19) - 9));
                }
                ::tests::set_values(operand, rhs);
                network->set_input_data("operand", operand);
                const auto result = network->execute().at("output").get_memory();
                const cldnn::mem_lock<float16> values(result, network->get_stream());
                ASSERT_EQ(values.size(), rounded.size());
                for (size_t index = 0; index < values.size(); ++index) {
                    const float lhs = rounded[index];
                    const float right = rhs[broadcast ? index % channels : index];
                    const auto reference = mode == cldnn::eltwise_mode::sum ? lhs + right : lhs * right;
                    ASSERT_EQ(values.data()[index], float16(std::max(0.f, reference))) << "index=" << index;
                }
            }
        }
    }
}

TEST(PrepareGGUFWeights, NativeQ4KPrefillWritesFp32WithoutFp16Rounding) {
    check_static_shuffled_fc(element::f32);
}

TEST(PrepareGGUFWeights, NativeQ4KPrefillRoundsFp32InputToFp16) {
    check_static_shuffled_fc(element::f16, element::f32);
}

TEST(PrepareGGUFWeights, NativeQ4KStaticShuffledUsesSgWhenPrefillIsUnavailable) {
    check_static_shuffled_fc(element::f16, element::f16, true);
}

TEST(PrepareGGUFWeights, NativeQ5KStaticShuffledUsesSgWhenPrefillIsUnavailable) {
    check_static_shuffled_fc(element::f16, element::f16, true, element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, "q5k");
}

TEST(PrepareGGUFWeights, NativeQ6KStaticShuffledUsesSgWhenPrefillIsUnavailable) {
    check_static_shuffled_fc(element::f16, element::f16, true, element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, "q6k");
}

TEST(PrepareGGUFWeights, NativeQ80StaticShuffledUsesSgWhenPrefillIsUnavailable) {
    check_static_shuffled_fc(element::f16, element::f16, true, element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, "q8_0");
}

void check_dynamic_shuffled_stages(element::Type weight_type,
                                   gguf::GgufTensorType gguf_type,
                                   size_t block_bytes,
                                   const std::string& format,
                                   size_t channels = 128,
                                   bool sg_only = false,
                                   bool compact = false,
                                   bool imported = false) {
    SCOPED_TRACE(format);
    SCOPED_TRACE(channels);
    auto& engine = ::tests::get_test_engine();
    constexpr size_t width = 512;
    const size_t max_rows = compact ? 1024 : 289;
    if (!ocl::can_execute_gguf_prefill(engine, max_rows, 128, width, weight_type)) {
        GTEST_SKIP() << "Requires FP16 GGUF prefill support for the selected format";
    }
    ASSERT_EQ(ocl::can_execute_gguf_prefill(engine, max_rows, channels, width, weight_type), !sg_only);

    const Shape weight_shape{channels, width};
    const auto weights = make_k_quant_weights(weight_type, gguf_type, block_bytes, weight_shape);
    auto compact_weights = weights.dense;
    if (compact && (weight_type == element::ggufq4k || weight_type == element::ggufq5k)) {
        const float max_code = weight_type == element::ggufq4k ? 15.f : 31.f;
        for (size_t offset = 0; offset < weights.dense.size(); offset += 128) {
            float peak = 0.f;
            std::array<float, 4> minima{};
            std::array<float, 4> steps{};
            for (size_t part = 0; part < 4; ++part) {
                const auto begin = weights.dense.begin() + offset + part * 32;
                const auto [low, high] = std::minmax_element(begin, begin + 32);
                minima[part] = *low;
                steps[part] = (*high - *low) / max_code;
                peak = std::max({peak, std::abs(*low), std::abs(*high)});
            }
            const auto scale = peak == 0.f ? 1.f : peak / 127.f;
            const auto inverse = 128.f / scale;
            for (size_t part = 0; part < 4; ++part) {
                const auto gain = static_cast<int>(std::nearbyint(steps[part] * inverse));
                const auto bias = static_cast<int>(std::nearbyint(16384.f + minima[part] * inverse)) + 64;
                for (size_t lane = 0; lane < 32; ++lane) {
                    const auto index = offset + part * 32 + lane;
                    const auto code = steps[part] == 0.f ? 0 :
                        static_cast<int>(std::nearbyint((weights.dense[index] - minima[part]) / steps[part]));
                    const auto quantized = ((code * gain + bias) / 128) % 256 - 128;
                    compact_weights[index] = scale * quantized;
                }
            }
        }
    }
    const auto bytes = as_type_ptr<Constant>(weights.packed->get_input_node_shared_ptr(0));
    ASSERT_TRUE(bytes);
    const cldnn::layout weight_layout{PartialShape(weight_shape), weight_type, cldnn::format::bfyx};
    cldnn::kernel::ptr shuffle_kernel;
    auto shuffled = ocl::upload_shuffled_gguf_weights(engine, weight_layout, weight_type, weight_shape,
                                                      bytes->get_data_ptr(), shuffle_kernel);
    auto fc = cldnn::fully_connected("fc", cldnn::input_info("input"), "weights");
    fc.gguf_weights_shuffled = true;
    const cldnn::layout dynamic_layout{PartialShape{Dimension(1, max_rows), width}, element::f16, cldnn::format::bfyx};
    auto config = ::tests::get_test_default_config(engine);
    config.set_property(allow_new_shape_infer(true));
    if (compact) {
        config.set_user_property(ov::hint::dynamic_quantization_group_size(128));
        config.set_property(ov::hint::execution_mode(ov::hint::ExecutionMode::PERFORMANCE));
    }
    cldnn::topology topology(cldnn::input_layout("input", dynamic_layout), cldnn::data("weights", shuffled), fc);
    auto owned_network = ::tests::get_network(engine, topology, config, ::tests::get_test_stream_ptr(), imported);
    auto& network = *owned_network;
    const auto instance = network.get_primitive("fc");
    size_t input_seed = 0;
    const std::vector<size_t> row_sequence = compact ? std::vector<size_t>{1, 64, 65, 1024, 2, 65}
                                                     : std::vector<size_t>{1, 64, 65, 288, 289, 2, 1, 288, 288};
    for (const auto rows : row_sequence) {
        SCOPED_TRACE(rows);
        auto input = engine.allocate_memory({PartialShape{rows, width}, element::f16, cldnn::format::bfyx});
        std::vector<ov::float16> activation(rows * width);
        for (size_t index = 0; index < activation.size(); ++index) {
            activation[index] = ov::float16(0.25f * (static_cast<int>((5 * index + 3 * (index / width) + input_seed) % 23) - 11));
        }
        ++input_seed;
        ::tests::set_values(input, activation);
        network.set_input_data("input", input);
        const auto output = network.execute().at("fc").get_memory();
        ASSERT_TRUE(instance->get_impl()->is_dynamic());
        const bool uses_sg = sg_only || rows == 1;
        const bool uses_compact = compact && rows > 64;
        ASSERT_TRUE(network.get_implementation_info("fc").starts_with("fc_gguf_" + format + (sg_only ? "_sg__" : "_dynamic__")));
        const auto dump = instance->get_impl()->get_kernels_dump_info(*instance->get_impl_params());
        const auto& entry = dump.get_entries();
        EXPECT_EQ(entry.find(' '), std::string::npos) << entry;
        EXPECT_TRUE(entry.starts_with(uses_sg ? "fc_gguf_" + format + "_sg" : "fc_gguf_gemm_opt")) << entry;
        EXPECT_EQ(entry.find("small_m") != std::string::npos, !uses_sg && rows <= 64) << entry;
        EXPECT_EQ(entry.find("tail") != std::string::npos, !uses_sg && rows == 288) << entry;
        ASSERT_EQ(entry.find("compact_s8") != std::string::npos, uses_compact) << entry;
        EXPECT_EQ(entry.find("m1024") != std::string::npos, uses_compact && rows == 1024) << entry;
        ASSERT_EQ(output->get_layout().get_shape(), (Shape{rows, channels}));
        const cldnn::mem_lock<ov::float16> values(output, network.get_stream());
        for (size_t row = 0; row < rows; ++row) {
            std::array<float, width> activation_reference;
            for (size_t group = 0; group < width; group += 128) {
                float maximum = static_cast<float>(float16(0.003f));
                for (size_t index = group; index < group + 128; ++index)
                    maximum = std::max(maximum, std::abs(static_cast<float>(activation[row * width + index])));
                const auto inverse = static_cast<float>(float16(127.f / maximum));
                const auto scale = static_cast<float>(float16(1.f / inverse));
                for (size_t index = group; index < group + 128; ++index) {
                    const auto value = static_cast<float>(activation[row * width + index]);
                    activation_reference[index] = uses_compact ? std::clamp(std::nearbyint(value * inverse), -128.f, 127.f) * scale : value;
                }
            }
            for (size_t channel = 0; channel < channels; ++channel) {
                double dot = 0.0;
                for (size_t index = 0; index < width; ++index) {
                    const auto offset = channel * width + index;
                    const auto weight = uses_compact ? compact_weights[offset] : weights.dense[offset];
                    dot += static_cast<double>(activation_reference[index]) *
                           (uses_sg || uses_compact ? weight : static_cast<float>(float16(weight)));
                }
                if (uses_compact) {
                    const auto expected = static_cast<float>(float16(dot));
                    ASSERT_NEAR(static_cast<float>(values.data()[row * channels + channel]), expected,
                                std::max(0.001f, std::abs(expected) / 1024)) << "row=" << row << ", channel=" << channel;
                } else {
                    ASSERT_EQ(values.data()[row * channels + channel], ov::float16(dot))
                        << "row=" << row << ", channel=" << channel;
                }
            }
        }
    }
}

TEST(PrepareGGUFWeights, NativeDynamicCompactS8UsesQuantizedActivation) {
    const auto& device = ::tests::get_test_engine().get_device_info();
    if (device.max_work_group_size < 256 || device.max_local_mem_size < 40960 ||
        std::find(device.supported_simd_sizes.begin(), device.supported_simd_sizes.end(), 16) == device.supported_simd_sizes.end()) {
        GTEST_SKIP() << "Requires Compact S8 work-group capabilities";
    }
    ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, "q4k", 128, false, true));
    ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, "q5k", 128, false, true));
    ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, "q6k", 128, false, true));
    ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, "q8_0", 64, false, true));
    ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, "q8_0", 128, false, true));
    check_dynamic_shuffled_stages(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, "q8_0", 128, false, true, true);
}

TEST(PrepareGGUFWeights, NativeQ4KDynamicShuffledUsesSgWhenPrefillIsUnavailable) {
    check_dynamic_shuffled_stages(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, "q4k", 48, true);
}

TEST(PrepareGGUFWeights, NativeQ4KDynamicPrefillSwitchesShuffledStages) {
    for (const size_t channels : {64, 128, 192}) {
        SCOPED_TRACE(channels);
        ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, "q4k", channels));
        if (::testing::Test::IsSkipped())
            return;
    }
}

void check_fused_q4k_projections(bool segmented) {
    const auto& engine = ::tests::get_test_engine();
    const auto& device = engine.get_device_info();
    if (engine.runtime_type() != cldnn::runtime_types::ocl || device.gfx_ver.major != 30 || !device.supports_immad ||
        !device.supports_fp16 || !device.supports_intel_required_subgroup_size) {
        GTEST_SKIP() << "Requires the native Xe3 GGUF graph path";
    }
    constexpr size_t width = 512;
    const std::array<size_t, 3> channels{7, 16, 25};
    const auto precision = segmented ? element::f16 : element::f32;
    auto activation = std::make_shared<ov::op::v0::Parameter>(precision, PartialShape{Dimension(1, 8), width});
    const auto absent = std::make_shared<ov::intel_gpu::op::Placeholder>();
    const auto scale = Constant::create(precision, Shape{}, {1.f});
    std::vector<KQuantWeights> weights;
    OutputVector outputs;
    for (const auto count : channels) {
        auto values = make_k_quant_weights(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, {count, width});
        std::shared_ptr<Node> projection;
        if (segmented) {
            projection = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
                activation, values.packed->input_value(0), absent, scale, absent, precision);
        } else {
            projection = std::make_shared<ov::op::v0::MatMul>(activation, values.packed, false, true);
        }
        projection->set_friendly_name("projection_" + std::to_string(count));
        outputs.push_back(projection);
        weights.push_back(std::move(values));
    }
    const auto model = std::make_shared<Model>(outputs, ParameterVector{activation});
    const AnyMap config{enable_profiling(true), ov::hint::inference_precision(element::f16),
                        ov::hint::dynamic_quantization_group_size(0)};
    Core core;
    const auto target = ::tests::get_engine_gpu_device_name();
    auto compiled = core.compile_model(model, target, config);
    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    compiled.export_model(blob);
    blob.seekg(0);
    auto imported = core.import_model(blob, target, config);
    for (auto executable : {compiled, imported}) {
        auto request = executable.create_infer_request();
        for (const size_t rows : {1, 3, 8, 1}) {
            SCOPED_TRACE(rows);
            Tensor input(precision, {rows, width});
            std::vector<float> values(input.get_size());
            for (size_t index = 0; index < input.get_size(); ++index) {
                values[index] = 0.125f * (static_cast<int>((13 * index + 3 * (index / width)) % 31) - 15);
                if (segmented) {
                    input.data<float16>()[index] = float16(values[index]);
                } else {
                    input.data<float>()[index] = values[index];
                }
            }
            request.set_input_tensor(input);
            request.infer();
            const auto profile = request.get_profiling_info();
            EXPECT_EQ(std::count_if(profile.begin(), profile.end(), [](const auto& entry) {
                return entry.status == ProfilingInfo::Status::EXECUTED && entry.exec_type.find("fc_gguf") != std::string::npos;
            }), 1);
            for (size_t projection = 0; projection < channels.size(); ++projection) {
                const auto tensor = request.get_output_tensor(projection);
                ASSERT_EQ(tensor.get_shape(), (Shape{rows, channels[projection]}));
                ASSERT_EQ(tensor.get_element_type(), precision);
                for (size_t row = 0; row < rows; ++row) {
                    for (size_t channel = 0; channel < channels[projection]; ++channel) {
                        float dot = 0.f;
                        for (size_t col = 0; col < width; ++col) {
                            dot += values[row * width + col] * weights[projection].dense[channel * width + col];
                        }
                        const auto index = row * channels[projection] + channel;
                        if (segmented) {
                            ASSERT_EQ(tensor.data<const float16>()[index], float16(dot));
                        } else {
                            ASSERT_EQ(tensor.data<const float>()[index], dot);
                        }
                    }
                }
            }
        }
    }
}

TEST(PrepareGGUFWeights, GpuCompileFusesRawQ4KProjectionsAndPreservesOutputs) {
    check_fused_q4k_projections(false);
}

TEST(PrepareGGUFWeights, GpuCompileFusesSegmentedQ4KProjectionsAndPreservesOutputs) {
    check_fused_q4k_projections(true);
}

TEST(PrepareGGUFWeights, NativeQ5KDynamicPrefillSwitchesShuffledStages) {
    for (const size_t channels : {64, 128, 192}) {
        SCOPED_TRACE(channels);
        ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, "q5k", channels));
        if (::testing::Test::IsSkipped())
            return;
    }
}

TEST(PrepareGGUFWeights, NativeQ6KDynamicPrefillSwitchesShuffledStages) {
    for (const size_t channels : {64, 128, 192}) {
        SCOPED_TRACE(channels);
        ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, "q6k", channels));
        if (::testing::Test::IsSkipped())
            return;
    }
}

TEST(PrepareGGUFWeights, NativeQ80DynamicPrefillSwitchesShuffledStages) {
    const auto& device = ::tests::get_test_engine().get_device_info();
    for (const size_t channels : {64, 96, 128, 192}) {
        if (channels == 96 && device.gfx_ver.major != 20)
            continue;
        SCOPED_TRACE(channels);
        ASSERT_NO_FATAL_FAILURE(check_dynamic_shuffled_stages(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, "q8_0", channels));
        if (::testing::Test::IsSkipped())
            return;
    }
}

void check_flattened_projection_uses_shuffled_weights(bool dynamic) {
    auto& engine = ::tests::get_test_engine();
    const auto& device = engine.get_device_info();
    constexpr size_t width = 512;
    constexpr size_t channels = 128;
    if (device.gfx_ver.major != 30 || !device.supports_intel_subgroups || !device.supports_intel_subgroups_short ||
        !ocl::can_execute_gguf_prefill(engine, 65, channels, width)) {
        GTEST_SKIP() << "Requires Xe3 FP16 GGUF prefill and shuffled decode";
    }

    const auto weights = make_k_quant_weights(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, {channels, width});
    const auto input_shape = dynamic ? PartialShape{-1, 1, 1, width} : PartialShape{2, 1, 33, width};
    auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, input_shape);
    auto projection = std::make_shared<ov::op::v0::MatMul>(input, weights.packed, false, true);
    auto model = std::make_shared<Model>(OutputVector{projection}, ParameterVector{input});
    model->set_rt_info(Types{gguf::GGUF_TYPE_Q4_K}, "quantized_types");
    Core core;
    auto request = core.compile_model(model, "GPU", enable_profiling(true), ov::hint::inference_precision(element::f16))
                       .create_infer_request();
    size_t input_seed = 0;
    const auto shapes = dynamic ? std::vector<Shape>{{1, 1, 1, width}, {65, 1, 1, width}, {1, 1, 1, width}}
                                : std::vector<Shape>{input_shape.to_shape()};
    for (const auto& shape : shapes) {
        SCOPED_TRACE(shape);
        const auto rows = shape[0] * shape[2];
        Tensor activation(element::f32, shape);
        auto* values = activation.data<float>();
        for (size_t index = 0; index < activation.get_size(); ++index) {
            values[index] = 0.25f * (static_cast<int>((index + input_seed) % 23) - 11);
        }
        ++input_seed;
        request.set_input_tensor(activation);
        request.infer();
        const auto profile = request.get_profiling_info();
        std::string implementations;
        for (const auto& entry : profile) {
            implementations += entry.node_name + ": " + entry.exec_type + "\n";
        }
        const auto expected_impl = dynamic ? "fc_gguf_q4k_dynamic__" : "fc_gguf_gemm_q4k__";
        EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [expected_impl](const auto& entry) {
            return entry.status == ProfilingInfo::Status::EXECUTED && entry.exec_type.starts_with(expected_impl);
        })) << implementations;
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), element::f32);
        ASSERT_EQ(output.get_shape(), (Shape{shape[0], 1, shape[2], channels}));
        for (size_t row = 0; row < rows; ++row) {
            for (size_t channel = 0; channel < channels; ++channel) {
                float dot = 0.f;
                for (size_t index = 0; index < width; ++index) {
                    const auto weight = weights.dense[channel * width + index];
                    dot += values[row * width + index] * (rows == 1 ? weight : static_cast<float>(ov::float16(weight)));
                }
                EXPECT_EQ(output.data<const float>()[row * channels + channel], static_cast<float>(ov::float16(dot)));
            }
        }
    }
}

TEST(PrepareGGUFWeights, GpuCompileDynamicFlattenedProjectionUsesShuffledWeights) {
    check_flattened_projection_uses_shuffled_weights(true);
}

TEST(PrepareGGUFWeights, GpuCompileStaticFlattenedProjectionUsesShuffledWeights) {
    check_flattened_projection_uses_shuffled_weights(false);
}

void check_native_q4k_shuffled_graph(bool with_gemm) {
    auto& engine = ::tests::get_test_engine();
    const auto& device = engine.get_device_info();
    if (!device.supports_fp16 || !device.supports_intel_required_subgroup_size ||
        !device.supports_intel_subgroups || !device.supports_intel_subgroups_short) {
        GTEST_SKIP() << "Requires Intel short subgroup block reads";
    }

    constexpr size_t width = 512;
    const size_t channels = with_gemm ? 128 : 32;
    const auto precision = with_gemm ? element::f16 : element::f32;
    if (with_gemm && !ocl::can_execute_gguf_prefill(engine, 256, channels, width)) {
        GTEST_SKIP() << "Requires Xe3 FP16 subgroup matrix multiply";
    }
    const auto weights = make_k_quant_weights(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, {channels, width});
    const auto row_counts = with_gemm ? std::vector<size_t>{1, 2, 33, 256, 280} : std::vector<size_t>{1, 2};
    std::vector<Shape> input_shapes;
    ParameterVector parameters;
    OutputVector outputs;
    for (const auto rows : row_counts) {
        input_shapes.push_back(with_gemm && rows == 2 ? Shape{1, 1, rows, width} : Shape{rows, width});
        auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, input_shapes.back());
        auto projection = std::make_shared<ov::op::v0::MatMul>(input, weights.packed, false, true);
        projection->set_friendly_name("projection_" + std::to_string(rows));
        parameters.push_back(input);
        outputs.push_back(projection);
    }
    const auto model = std::make_shared<Model>(outputs, parameters);
    const auto raw_model = model->clone();
    ASSERT_TRUE(lower_native_gguf_weights(raw_model));
    ASSERT_TRUE(lower_native_gguf_weights(model, true, with_gemm ? &engine : nullptr));
    const auto decode_weights = model->get_results()[0]->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(1);
    const auto raw_output = model->get_results()[1]->get_input_node_shared_ptr(0);
    const auto raw_fc = with_gemm ? raw_output->get_input_node_shared_ptr(0) : raw_output;
    const auto prefill_weights = raw_fc->get_input_node_shared_ptr(1);
    EXPECT_EQ(decode_weights->get_rt_info().count(gguf_shuffle_pending), 1u);
    EXPECT_EQ(prefill_weights, weights.packed->get_input_node_shared_ptr(0));
    EXPECT_EQ(prefill_weights->get_rt_info().count(gguf_shuffle_pending), 0u);
    if (with_gemm) {
        for (size_t port = 2; port < row_counts.size(); ++port) {
            const auto output_convert = model->get_results()[port]->get_input_node_shared_ptr(0);
            const auto gemm = as_type_ptr<op::FullyConnectedCompressed>(output_convert->get_input_node_shared_ptr(0));
            ASSERT_TRUE(gemm);
            EXPECT_EQ(gemm->get_input_node_shared_ptr(1), decode_weights);
            EXPECT_EQ(gemm->get_input_element_type(0), element::f16);
            EXPECT_EQ(gemm->get_output_element_type(0), element::f16);
            EXPECT_EQ(output_convert->get_output_element_type(0), element::f32);
        }
    }

    Core core;
    const AnyMap config{enable_profiling(true), ov::hint::inference_precision(precision)};
    auto compiled = core.compile_model(model, "GPU", config);
    const auto check = [&](CompiledModel executable, bool expect_shuffle = true) {
        auto request = executable.create_infer_request();
        std::vector<std::vector<float>> activations(row_counts.size());
        for (size_t port = 0; port < row_counts.size(); ++port) {
            Tensor input(element::f32, input_shapes[port]);
            auto& activation = activations[port];
            activation.resize(input.get_size());
            auto* values = input.data<float>();
            for (size_t index = 0; index < input.get_size(); ++index) {
                activation[index] = 0.25f * (static_cast<int>((index + 7 * port) % 23) - 11);
                values[index] = activation[index];
            }
            request.set_input_tensor(port, input);
        }
        request.infer();
        const auto profile = request.get_profiling_info();
        const auto executed = [&](const char* kernel) {
            return std::any_of(profile.begin(), profile.end(), [kernel](const auto& entry) {
                return entry.status == ProfilingInfo::Status::EXECUTED && entry.exec_type.find(kernel) != std::string::npos;
            });
        };
        EXPECT_EQ(executed("fc_gguf_q4k_sg"), expect_shuffle);
        const bool expect_gemm = with_gemm && expect_shuffle;
        EXPECT_EQ(executed("fc_gguf_gemm_q4k__"), expect_gemm);
        EXPECT_EQ(executed("fc_gguf_gemm_q4k_small_m__"), expect_gemm);
        EXPECT_EQ(executed("fc_gguf_gemm_q4k_tail__"), expect_gemm);
        EXPECT_TRUE(executed("ocl::fc_gguf::opt"));
        for (size_t port = 0; port < row_counts.size(); ++port) {
            const auto output = request.get_output_tensor(port);
            auto output_shape = input_shapes[port];
            output_shape.back() = channels;
            ASSERT_EQ(output.get_shape(), output_shape);
            ASSERT_EQ(output.get_element_type(), element::f32);
            const auto& activation = activations[port];
            const auto* values = output.data<const float>();
            for (size_t row = 0; row < row_counts[port]; ++row) {
                for (size_t channel = 0; channel < channels; ++channel) {
                    float expected = 0.f;
                    for (size_t index = 0; index < width; ++index) {
                        expected += activation[row * width + index] * weights.dense[channel * width + index];
                    }
                    const size_t offset = row * channels + channel;
                    if (expect_gemm && port >= 2) {
                        ASSERT_EQ(values[offset], static_cast<float>(ov::float16(expected)))
                            << "port=" << port << ", offset=" << offset;
                    } else {
                        EXPECT_FLOAT_EQ(values[offset], expected);
                    }
                }
            }
        }
    };
    check(compiled);
    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    compiled.export_model(blob);
    blob.seekg(0);
    check(core.import_model(blob, "GPU", config));

    struct CacheDirectory {
        std::filesystem::path path;
        ~CacheDirectory() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
            EXPECT_FALSE(error) << error.message();
        }
    } cache{std::filesystem::temp_directory_path() / ov::test::utils::generateTestFilePrefix()};
    ASSERT_FALSE(std::filesystem::exists(cache.path));
    auto cache_config = config;
    cache_config.insert(ov::cache_dir(cache.path.string()));
    auto raw_cache_config = cache_config;
    raw_cache_config[ov::hint::inference_precision.name()] = element::f32;
    auto raw_cached = core.compile_model(raw_model, "GPU", raw_cache_config);
    EXPECT_FALSE(raw_cached.get_property(ov::loaded_from_cache));
    check(raw_cached, false);
    for (const bool expected_hit : {false, true}) {
        auto cached = core.compile_model(model, "GPU", cache_config);
        EXPECT_EQ(cached.get_property(ov::loaded_from_cache), expected_hit);
        check(cached);
    }
}

TEST(PrepareGGUFWeights, NativeQ4KShuffledGraphPreservesSharedRawWeightsAfterImport) {
    check_native_q4k_shuffled_graph(false);
}

TEST(PrepareGGUFWeights, NativeQ4KPrefillGraphSharesDecodeWeightsAfterImport) {
    check_native_q4k_shuffled_graph(true);
}

struct DynamicPrefillFormat {
    element::Type weight_type;
    gguf::GgufTensorType gguf_type;
    size_t block_bytes;
    std::string name;
};

void check_dynamic_prefill_graph_after_import(const std::vector<DynamicPrefillFormat>& formats, size_t channels = 128) {
    auto& engine = ::tests::get_test_engine();
    constexpr size_t width = 512;
    constexpr size_t max_rows = 289;
    for (const auto& format : formats) {
        if (!ocl::can_execute_gguf_prefill(engine, max_rows, channels, width, format.weight_type)) {
            GTEST_SKIP() << "Requires FP16 GGUF prefill support for " << format.name;
        }
    }

    std::vector<KQuantWeights> weights;
    for (const auto& format : formats) {
        weights.push_back(make_k_quant_weights(format.weight_type, format.gguf_type, format.block_bytes, {channels, width}));
    }
    const auto make_model = [&](const PartialShape& shape) {
        auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, shape);
        OutputVector outputs;
        for (size_t index = 0; index < formats.size(); ++index) {
            auto projection = std::make_shared<ov::op::v0::MatMul>(input, weights[index].packed, false, true);
            projection->set_friendly_name("projection_" + formats[index].name);
            outputs.push_back(projection);
        }
        return std::make_shared<Model>(outputs, ParameterVector{input});
    };
    const auto unbounded = make_model({1, 1, Dimension::dynamic(), width});
    ASSERT_TRUE(lower_native_gguf_weights(unbounded, true, &engine));
    const auto model = make_model({Dimension(1, max_rows), width});
    ASSERT_TRUE(lower_native_gguf_weights(model, true, &engine));
    for (size_t index = 0; index < formats.size(); ++index) {
        SCOPED_TRACE(formats[index].name);
        const auto unbounded_convert = unbounded->get_results()[index]->get_input_node_shared_ptr(0);
        ASSERT_TRUE(is_type<ov::op::v0::Convert>(unbounded_convert));
        const auto restore = unbounded_convert->get_input_node_shared_ptr(0);
        const auto unbounded_fc = as_type_ptr<op::FullyConnectedCompressed>(restore->get_input_node_shared_ptr(0));
        ASSERT_TRUE(unbounded_fc);
        EXPECT_EQ(unbounded_fc->get_input_node_shared_ptr(1)->get_rt_info().count(gguf_shuffle_pending), 1u);
        const auto convert = model->get_results()[index]->get_input_node_shared_ptr(0);
        ASSERT_TRUE(is_type<ov::op::v0::Convert>(convert));
        const auto fc = as_type_ptr<op::FullyConnectedCompressed>(convert->get_input_node_shared_ptr(0));
        ASSERT_TRUE(fc);
        EXPECT_EQ(fc->get_input_node_shared_ptr(1)->get_rt_info().count(gguf_shuffle_pending), 1u);
        EXPECT_EQ(fc->get_output_element_type(0), element::f16);
    }

    Core core;
    const AnyMap config{enable_profiling(true), ov::hint::inference_precision(element::f16)};
    auto compiled = core.compile_model(model, "GPU", config);
    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    compiled.export_model(blob);
    blob.seekg(0);
    for (auto executable : {compiled, core.import_model(blob, "GPU", config), core.compile_model(unbounded, "GPU", config)}) {
        auto request = executable.create_infer_request();
        const bool high_rank = executable.input().get_partial_shape().rank() == 4;
        for (const size_t rows : {0, 1, 33, 65, 288, 0, 1}) {
            if (rows == 0 && !high_rank)
                continue;
            SCOPED_TRACE(rows);
            Tensor input(element::f32, high_rank ? Shape{1, 1, rows, width} : Shape{rows, width});
            auto* values = input.data<float>();
            for (size_t index = 0; index < input.get_size(); ++index) {
                values[index] = 0.25f * (static_cast<int>((index + 7 * rows) % 23) - 11);
            }
            request.set_input_tensor(input);
            request.infer();
            const auto profile = request.get_profiling_info();
            for (size_t index = 0; index < formats.size(); ++index) {
                const auto& format = formats[index].name;
                SCOPED_TRACE(format);
                ASSERT_TRUE(rows == 0 || std::any_of(profile.begin(), profile.end(), [&](const auto& entry) {
                    return entry.status == ProfilingInfo::Status::EXECUTED &&
                           entry.exec_type.starts_with("fc_gguf_" + format + "_dynamic__");
                }));
                const auto output = request.get_output_tensor(index);
                ASSERT_EQ(output.get_shape(), (high_rank ? Shape{1, 1, rows, channels} : Shape{rows, channels}));
                ASSERT_EQ(output.get_element_type(), element::f32);
                const auto* actual = output.data<const float>();
                for (size_t row = 0; row < rows; ++row) {
                    for (size_t channel = 0; channel < channels; ++channel) {
                        float dot = 0.f;
                        for (size_t column = 0; column < width; ++column) {
                            const auto weight = weights[index].dense[channel * width + column];
                            dot += values[row * width + column] *
                                   (rows == 1 ? weight : static_cast<float>(float16(weight)));
                        }
                        ASSERT_EQ(actual[row * channels + channel], static_cast<float>(ov::float16(dot)))
                            << "row=" << row << ", channel=" << channel;
                    }
                }
            }
        }
    }
}

TEST(PrepareGGUFWeights, NativeQ4KDynamicPrefillGraphAfterImport) {
    check_dynamic_prefill_graph_after_import({{element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, "q4k"}});
}

void check_dynamic_prefill_keeps_raw_weights_without_tile_alignment(element::Type weight_type,
                                                                    gguf::GgufTensorType gguf_type,
                                                                    size_t block_bytes,
                                                                    size_t width = 512,
                                                                    size_t channels = 48) {
    auto& engine = ::tests::get_test_engine();
    constexpr size_t rows = 65;
    const auto weights = make_k_quant_weights(weight_type, gguf_type, block_bytes, {channels, width});
    auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{Dimension(1, rows), width});
    auto projection = std::make_shared<ov::op::v0::MatMul>(input, weights.packed, false, true);
    auto model = std::make_shared<Model>(OutputVector{projection}, ParameterVector{input});
    EXPECT_FALSE(ocl::can_execute_gguf_prefill(engine, rows, channels, width, weight_type));
    ASSERT_TRUE(lower_native_gguf_weights(model, true, &engine));
    const auto fc = as_type_ptr<op::FullyConnectedCompressed>(model->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_TRUE(fc);
    EXPECT_EQ(fc->get_input_node_shared_ptr(1), weights.packed->get_input_node_shared_ptr(0));
    EXPECT_EQ(fc->get_input_node_shared_ptr(1)->get_rt_info().count(gguf_shuffle_pending), 0u);

    Core core;
    const AnyMap config{enable_profiling(true), ov::hint::inference_precision(element::f32)};
    auto request = core.compile_model(model, "GPU", config).create_infer_request();
    Tensor activation(element::f32, {rows, width});
    std::fill_n(activation.data<float>(), activation.get_size(), 1.f);
    request.set_input_tensor(activation);
    request.infer();
    const auto profile = request.get_profiling_info();
    EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
        return entry.status == ProfilingInfo::Status::EXECUTED &&
               entry.exec_type.find("fc_gguf") != std::string::npos &&
               entry.exec_type.find("_dynamic__") == std::string::npos;
    }));
    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_shape(), (Shape{rows, channels}));
    for (size_t channel = 0; channel < channels; ++channel) {
        float expected = 0.f;
        for (size_t column = 0; column < width; ++column)
            expected += weights.dense[channel * width + column];
        for (size_t row = 0; row < rows; ++row)
            ASSERT_FLOAT_EQ(output.data<const float>()[row * channels + channel], expected);
    }
}

TEST(PrepareGGUFWeights, NativeQ4KDynamicPrefillKeepsRawWeightsWithoutTileAlignment) {
    check_dynamic_prefill_keeps_raw_weights_without_tile_alignment(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144);
}

TEST(PrepareGGUFWeights, NativeQ5KDynamicPrefillKeepsRawWeightsWithoutTileAlignment) {
    check_dynamic_prefill_keeps_raw_weights_without_tile_alignment(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176);
}

TEST(PrepareGGUFWeights, NativeQ5KDynamicPrefillGraphAfterImport) {
    check_dynamic_prefill_graph_after_import({{element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, "q5k"}});
}

TEST(PrepareGGUFWeights, NativeQ6KDynamicPrefillGraphAfterImport) {
    check_dynamic_prefill_graph_after_import({{element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, "q6k"}});
}

TEST(PrepareGGUFWeights, NativeQ6KDynamicPrefillKeepsRawWeightsWithoutTileAlignment) {
    check_dynamic_prefill_keeps_raw_weights_without_tile_alignment(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210);
}

TEST(PrepareGGUFWeights, NativeQ80DynamicPrefillGraphAfterImport) {
    check_dynamic_prefill_graph_after_import({{element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, "q8_0"}}, 64);
}

TEST(PrepareGGUFWeights, NativeQ80DynamicPrefillKeepsRawWeightsWithoutTileAlignment) {
    ASSERT_NO_FATAL_FAILURE(check_dynamic_prefill_keeps_raw_weights_without_tile_alignment(element::ggufq80,
                                                                                            gguf::GGUF_TYPE_Q8_0,
                                                                                            34));
    check_dynamic_prefill_keeps_raw_weights_without_tile_alignment(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, 288, 128);
}

TEST(PrepareGGUFWeights, NativeMixedFormatsDynamicPrefillGraphAfterImport) {
    check_dynamic_prefill_graph_after_import({{element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, "q4k"},
                                              {element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, "q5k"},
                                              {element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, "q6k"},
                                              {element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, "q8_0"}});
}

TEST(PrepareGGUFWeights, NativeQ80DecodeKeepsRawWeightsWithoutShuffleAlignment) {
    constexpr size_t width = 288;
    constexpr size_t channels = 128;
    const auto weights = make_k_quant_weights(element::ggufq80, gguf::GGUF_TYPE_Q8_0, 34, {channels, width});
    auto input = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, width});
    auto projection = std::make_shared<ov::op::v0::MatMul>(input, weights.packed, false, true);
    auto model = std::make_shared<Model>(OutputVector{projection}, ParameterVector{input});
    ASSERT_TRUE(lower_native_gguf_weights(model, true));
    const auto fc = as_type_ptr<op::FullyConnectedCompressed>(model->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_TRUE(fc);
    EXPECT_EQ(fc->get_input_node_shared_ptr(1), weights.packed->get_input_node_shared_ptr(0));
    EXPECT_EQ(fc->get_input_node_shared_ptr(1)->get_rt_info().count(gguf_shuffle_pending), 0u);
}

TEST(PrepareGGUFWeights, NativeRankFourQ4KFcRestoresOutputAndMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, false, 4);
}

TEST(PrepareGGUFWeights, NativeDynamicRankThreeQ4KFcRestoresOutputAndMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, true, 3);
}

TEST(PrepareGGUFWeights, NativeDynamicRankFourQ6KFcRestoresOutputAndMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, true, 4);
}

TEST(PrepareGGUFWeights, NativeQ5KFcMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176);
}

TEST(PrepareGGUFWeights, NativeQ6KFcMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210);
}

TEST(PrepareGGUFWeights, NativeDynamicQ4KFcUpdatesRowsAndMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144, true);
}

TEST(PrepareGGUFWeights, NativeDynamicQ5KFcUpdatesRowsAndMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176, true);
}

TEST(PrepareGGUFWeights, NativeDynamicQ6KFcUpdatesRowsAndMatchesIndependentFp32Reference) {
    check_native_k_quant_fc(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210, true);
}

void check_native_k_quant_gather(element::Type weight_type,
                                 decltype(gguf::GGUF_TYPE_Q4_K) gguf_type,
                                 size_t block_bytes) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }

    constexpr size_t vocab_size = 3;
    constexpr size_t width = 512;
    const auto weights = make_k_quant_weights(weight_type, gguf_type, block_bytes, {vocab_size, width});
    const auto axis = Constant::create(element::i64, Shape{}, {0});
    for (const bool dynamic : {false, true}) {
        SCOPED_TRACE(dynamic);
        const auto indices_type = dynamic ? element::i64 : element::i32;
        const auto indices_shape = dynamic ? PartialShape{2, -1} : PartialShape{3};
        const auto indices = std::make_shared<ov::op::v0::Parameter>(indices_type, indices_shape);
        const auto gather = std::make_shared<ov::op::v8::Gather>(weights.packed, indices, axis);
        const auto model = std::make_shared<Model>(OutputVector{gather}, ParameterVector{indices});
        ASSERT_TRUE(can_execute_native_gguf_weights(*model, true, false));
        ASSERT_TRUE(lower_native_gguf_weights(model));
        auto request = core.compile_model(model, "GPU", ov::enable_profiling(true),
                                          ov::hint::inference_precision(element::f32)).create_infer_request();
        const auto input_shapes = dynamic ? std::vector<Shape>{{2, 1}, {2, 3}, {2, 2}} : std::vector<Shape>{{3}};
        for (const auto& input_shape : input_shapes) {
            Tensor input(indices_type, input_shape);
            constexpr std::array<int64_t, 6> tokens{-1, 0, -2, 2, -3, 1};
            for (size_t row = 0; row < input.get_size(); ++row) {
                if (dynamic) {
                    input.data<int64_t>()[row] = tokens[row];
                } else {
                    input.data<int32_t>()[row] = static_cast<int32_t>(tokens[row]);
                }
            }
            request.set_input_tensor(input);
            request.infer();
            const auto profile = request.get_profiling_info();
            EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
                return entry.status == ProfilingInfo::Status::EXECUTED &&
                       entry.exec_type.find("gather_gguf") != std::string::npos;
            }));
            const auto output = request.get_output_tensor();
            auto output_shape = input_shape;
            output_shape.push_back(width);
            ASSERT_EQ(output.get_shape(), output_shape);
            ASSERT_EQ(output.get_element_type(), element::f32);
            const auto* values = output.data<const float>();
            for (size_t row = 0; row < input.get_size(); ++row) {
                const auto token = tokens[row] < 0 ? tokens[row] + static_cast<int64_t>(vocab_size) : tokens[row];
                for (size_t column = 0; column < width; ++column) {
                    const auto reference = float16(weights.dense[static_cast<size_t>(token) * width + column]);
                    ASSERT_EQ(values[row * width + column], static_cast<float>(reference))
                        << "row=" << row << ", column=" << column;
                }
            }
        }
    }
}

TEST(PrepareGGUFWeights, NativeQ4KGatherMatchesIndependentReference) {
    check_native_k_quant_gather(element::ggufq4k, gguf::GGUF_TYPE_Q4_K, 144);
}

TEST(PrepareGGUFWeights, NativeQ5KGatherMatchesIndependentReference) {
    check_native_k_quant_gather(element::ggufq5k, gguf::GGUF_TYPE_Q5_K, 176);
}

TEST(PrepareGGUFWeights, NativeQ6KGatherMatchesIndependentReference) {
    check_native_k_quant_gather(element::ggufq6k, gguf::GGUF_TYPE_Q6_K, 210);
}

}  // namespace
}  // namespace ov::intel_gpu