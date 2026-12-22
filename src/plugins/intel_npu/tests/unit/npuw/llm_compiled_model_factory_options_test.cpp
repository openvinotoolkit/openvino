// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "infer_request_utils.hpp"
#include "intel_npu/config/npuw.hpp"
#include "llm_compiled_model_utils.hpp"
#include "llm_test_helpers.hpp"
#include "model_builder_moe.hpp"
#include "model_builder_weights.hpp"
#include "moe_transformations/llm_moe.hpp"
#include "moe_transformations/moe_topology.hpp"
#include "npuw_transformations/insert_vocab_sub128.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"
#include "openvino/pass/validate.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "serialization.hpp"
#include "transformations/common_optimizations/convert_tiled_moe_block_to_gather_matmuls.hpp"
#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "whisper/prepare_whisper_model.hpp"

namespace {
using MoEHint = intel_npu::npuw::llm::MoEHint;
using ov::test::npuw::CompileCall;
using ov::test::npuw::NullPlugin;
using ov::test::npuw::RecordingFactory;

std::string make_llm_header(const std::size_t claimed_version_size, const std::string& version) {
    std::ostringstream stream;
    ov::npuw::s11n::write(stream, NPUW_SERIALIZATION_INDICATOR);
    ov::npuw::s11n::write(stream, NPUW_LLM_COMPILED_MODEL_INDICATOR);
    ov::npuw::s11n::write(stream, OPENVINO_VERSION_MAJOR);
    ov::npuw::s11n::write(stream, OPENVINO_VERSION_MINOR);
    ov::npuw::s11n::write(stream, OPENVINO_VERSION_PATCH);
    ov::npuw::s11n::write(stream, claimed_version_size);
    stream.write(version.data(), static_cast<std::streamsize>(version.size()));
    return stream.str();
}

bool has_transposed_value_matmul(const std::shared_ptr<ov::Model>& model, std::string_view attention_kind) {
    for (const auto& op : model->get_ops()) {
        const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(op);
        if (matmul != nullptr && matmul->get_transpose_b() &&
            matmul->get_friendly_name().find(attention_kind) != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::shared_ptr<ov::Model> build_shared_kv_llm_model(bool with_per_layer_inputs) {
    auto cfg = ov::test::npuw::make_test_model_config_gqa();
    cfg.use_inputs_embeds = true;
    cfg.force_gqa_broadcast = true;
    auto model = with_per_layer_inputs ? ov::test::npuw::build_per_layer_inputs_probe_model(cfg)
                                       : ov::test::npuw::build_llm_test_model(cfg);
    std::vector<std::shared_ptr<ov::op::v13::ScaledDotProductAttention>> attentions;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
            attentions.push_back(sdpa);
        }
    }
    OPENVINO_ASSERT(attentions.size() == 2);
    for (const size_t port : {1u, 2u}) {
        attentions[1]->input(port).replace_source_output(attentions[0]->input_value(port));
    }
    model->validate_nodes_and_infer_types();
    return model;
}

std::vector<std::shared_ptr<ov::op::v1::Reshape>> past_kv_reshapes(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::shared_ptr<ov::op::v1::Reshape>> reshapes;
    for (const auto& op : model->get_ops()) {
        const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(op);
        if (!reshape) {
            continue;
        }
        auto source = reshape->get_input_node_shared_ptr(0);
        if (ov::is_type<ov::op::v1::Broadcast>(source) || ov::is_type<ov::op::v3::Broadcast>(source)) {
            source = source->get_input_node_shared_ptr(0);
        }
        if (ov::is_type<ov::op::v0::Unsqueeze>(source)) {
            source = source->get_input_node_shared_ptr(0);
        }
        const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(source);
        if (!concat || concat->get_input_size() < 2) {
            continue;
        }
        bool has_past_kv = true;
        for (size_t i = 0; i + 1 < concat->get_input_size(); ++i) {
            auto input = concat->get_input_node_shared_ptr(i);
            if (ov::is_type<ov::op::v0::Convert>(input)) {
                input = input->get_input_node_shared_ptr(0);
            }
            const auto param = ov::as_type_ptr<ov::op::v0::Parameter>(input);
            has_past_kv &= param && (ov::npuw::util::isPastKeyParam(param->get_friendly_name()) ||
                                     ov::npuw::util::isPastValueParam(param->get_friendly_name()));
        }
        if (has_past_kv) {
            reshapes.push_back(reshape);
        }
    }
    return reshapes;
}

std::map<std::string, size_t> op_histogram(const std::shared_ptr<ov::Model>& model) {
    std::map<std::string, size_t> histogram;
    for (const auto& op : model->get_ops()) {
        ++histogram[op->get_type_name()];
    }
    return histogram;
}

template <class T>
size_t count_nodes(const std::shared_ptr<ov::Model>& model) {
    size_t count = 0;
    for (const auto& op : model->get_ops()) {
        if (ov::as_type_ptr<T>(op)) {
            ++count;
        }
    }
    return count;
}

size_t count_moe_nodes(const std::shared_ptr<ov::Model>& model) {
    size_t count = 0;
    for (const auto& op : model->get_ops()) {
        if (ov::is_type<ov::op::internal::MOE>(op)) {
            ++count;
        }
    }
    return count;
}

void lower_experts_to_compressed_gather_matmuls(const std::shared_ptr<ov::Model>& model) {
    const std::vector<ov::element::Type> weights{ov::element::u4,
                                                 ov::element::i4,
                                                 ov::element::nf4,
                                                 ov::element::u8,
                                                 ov::element::i8};
    const std::vector<ov::element::Type> activations{ov::element::f32, ov::element::f16};
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::ConvertTiledMoeBlockToGatherMatmuls>(weights);
    manager.register_pass<ov::pass::Validate>();
    manager.register_pass<ov::pass::ConvertGatherMatmulToGatherMatmulCompressed>(activations, weights);
    manager.run_passes(model);
}

void make_interleaved_gpt_experts(const std::shared_ptr<ov::Model>& model, bool gate_even = true) {
    size_t slices = 0;
    for (const auto& node : model->get_ops()) {
        const auto& name = node->get_friendly_name();
        if (const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(node)) {
            const bool gate = name.find(".expert.slice_act") != std::string::npos;
            const bool up = name.find(".expert.slice_gate") != std::string::npos;
            if (gate || up) {
                slice->input(1).replace_source_output(
                    ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {gate == gate_even ? 0 : 1}));
                slice->input(2).replace_source_output(
                    ov::op::v0::Constant::create(ov::element::i32,
                                                 ov::Shape{1},
                                                 {std::numeric_limits<int32_t>::max()}));
                slice->input(3).replace_source_output(
                    ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {2}));
                ++slices;
            }
        } else if (const auto add = ov::as_type_ptr<ov::op::v1::Add>(node)) {
            if (name.find(".expert.gate_add") != std::string::npos) {
                add->input(1).replace_source_output(
                    ov::op::v0::Constant::create(add->get_output_element_type(0), ov::Shape{1}, {1.0f}));
            }
        } else if (const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(node)) {
            if (name.find(".expert.merge") != std::string::npos) {
                const auto first = multiply->input_value(0);
                multiply->input(0).replace_source_output(multiply->input_value(1));
                multiply->input(1).replace_source_output(first);
            }
        } else if (const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(node)) {
            if (name.find(".expert.clamp") != std::string::npos) {
                auto replacement = std::make_shared<ov::op::v0::Clamp>(clamp->input_value(0), -7.0, 7.0);
                replacement->set_friendly_name(name);
                ov::replace_node(clamp, replacement);
            }
        } else if (const auto minimum = ov::as_type_ptr<ov::op::v1::Minimum>(node)) {
            if (name.find(".expert.minimum") != std::string::npos) {
                minimum->input(1).replace_source_output(
                    ov::op::v0::Constant::create(minimum->get_output_element_type(0), ov::Shape{1}, {7.0f}));
            }
        } else if (const auto swish = ov::as_type_ptr<ov::op::v4::Swish>(node)) {
            if (name.find(".expert.swish") != std::string::npos && swish->get_input_size() == 2) {
                swish->input(1).replace_source_output(
                    ov::op::v0::Constant::create(swish->get_output_element_type(0), ov::Shape{}, {1.702f}));
            }
        } else if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            if (name.find(".expert.gate_up_bias") != std::string::npos ||
                name.find(".expert.down_bias") != std::string::npos) {
                const float bias = name.find(".expert.gate_up_bias") != std::string::npos ? 2.0f : -3.0f;
                auto replacement =
                    ov::op::v0::Constant::create(constant->get_element_type(), constant->get_shape(), {bias});
                replacement->set_friendly_name(name);
                ov::replace_node(constant, replacement);
            }
        }
    }
    OPENVINO_ASSERT(slices > 0);
    model->validate_nodes_and_infer_types();
}

class ArchAwarePlugin final : public NullPlugin {
public:
    ArchAwarePlugin(std::string arch,
                    int64_t max_tiles,
                    int64_t compiler_version = 0,
                    std::map<std::string, int64_t> compiler_version_by_type = {})
        : m_arch(std::move(arch)),
          m_max_tiles(max_tiles),
          m_compiler_version(compiler_version),
          m_compiler_version_by_type(std::move(compiler_version_by_type)) {}

    ov::Any get_property(const std::string& name, const ov::AnyMap& arguments) const override {
        if (name == ov::device::architecture.name()) {
            return m_arch;
        }
        if (name == ov::intel_npu::max_tiles.name()) {
            return m_max_tiles;
        }
        if (name == ov::intel_npu::compiler_version.name()) {
            const auto type = arguments.find(ov::intel_npu::compiler_type.name());
            if (type != arguments.end()) {
                const auto version = m_compiler_version_by_type.find(type->second.as<std::string>());
                if (version != m_compiler_version_by_type.end()) {
                    return version->second;
                }
            }
            return m_compiler_version;
        }
        if (name == ov::supported_properties.name()) {
            return std::vector<ov::PropertyName>{};
        }
        return {};
    }

private:
    std::string m_arch;
    int64_t m_max_tiles;
    int64_t m_compiler_version;
    std::map<std::string, int64_t> m_compiler_version_by_type;
};

std::shared_ptr<ov::MockICore> attach_mock_core_with_npu_device(
    const std::shared_ptr<ov::IPlugin>& plugin,
    std::vector<std::string> device_list = std::vector<std::string>{"0"}) {
    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    plugin->set_core(core);

    ON_CALL(*core,
            get_property(testing::StrEq("NPU"),
                         testing::StrEq(ov::available_devices.name()),
                         testing::An<const ov::AnyMap&>()))
        .WillByDefault([device_list](const std::string&, const std::string&, const ov::AnyMap&) -> ov::Any {
            return ov::Any(device_list);
        });
    return core;
}

TEST(LLMMoEAutoRoutingTest, UsesDeviceOnlyForSupportedSingleTokenGraphs) {
    constexpr int64_t compiler_8_3 = (8 << 16) | 3;
    auto plugin = std::make_shared<ArchAwarePlugin>("5010", 3, compiler_8_3);
    auto core = attach_mock_core_with_npu_device(plugin);
    for (const size_t tokens : {size_t{1}, size_t{8}}) {
        SCOPED_TRACE(tokens);
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", std::to_string(tokens)}};
        RecordingFactory recorder;
        ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                            plugin,
                                            props,
                                            recorder.make_factory());
        const auto* generate = recorder.find_contains("_kv");
        ASSERT_NE(generate, nullptr);
        EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(),
                  tokens == 1 ? MoEHint::DEVICE_ROUTED : MoEHint::HOST_ROUTED);
        EXPECT_EQ(generate->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), tokens == 1 ? "YES" : "NO");
        const ov::npuw::moe::BatchedMoEPattern pattern;
        const auto generate_ops = generate->model->get_ops();
        EXPECT_EQ(std::any_of(generate_ops.begin(),
                              generate_ops.end(),
                              [&](const auto& op) {
                                  return pattern.match(op).has_value();
                              }),
                  tokens != 1);
        if (tokens == 8) {
            props["NPUW_LLM_GENERATE_MOE_HINT"] = "DEVICE_ROUTED";
            EXPECT_THROW(ov::npuw::LLMCompiledModel(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                                    plugin,
                                                    props,
                                                    recorder.make_factory()),
                         ov::Exception);
        }
    }
}

TEST(LLMMoEAutoRoutingTest, LnlDefaultsToDeviceOnlyForSingleTokenGenerate) {
    auto plugin = std::make_shared<ArchAwarePlugin>("4000", 4, (7 << 16) | 29);
    auto core = attach_mock_core_with_npu_device(plugin);
    for (const size_t tokens : {size_t{1}, size_t{8}}) {
        SCOPED_TRACE(tokens);
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", std::to_string(tokens)}};
        RecordingFactory recorder;
        ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                            plugin,
                                            props,
                                            recorder.make_factory());
        const auto* generate = recorder.find_contains("_kv");
        const auto* prefill = recorder.find_suffix("_prefill");
        ASSERT_NE(generate, nullptr);
        ASSERT_NE(prefill, nullptr);
        EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(),
                  tokens == 1 ? MoEHint::DEVICE_ROUTED : MoEHint::HOST_ROUTED);
        EXPECT_EQ(generate->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), tokens == 1 ? "YES" : "NO");
        EXPECT_EQ(prefill->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
        const ov::npuw::moe::BatchedMoEPattern pattern;
        const auto generate_ops = generate->model->get_ops();
        EXPECT_EQ(std::any_of(generate_ops.begin(),
                              generate_ops.end(),
                              [&](const auto& op) {
                                  return pattern.match(op).has_value();
                              }),
                  tokens != 1);
    }
}

TEST(LLMMoEAutoRoutingTest, LnlRespectsExplicitGenerateRouting) {
    auto plugin = std::make_shared<ArchAwarePlugin>("4000", 4, (8 << 16) | 3);
    auto core = attach_mock_core_with_npu_device(plugin);
    for (const auto& test : {std::pair<const char*, MoEHint>{"HOST_ROUTED", MoEHint::HOST_ROUTED},
                             {"DEVICE_ROUTED", MoEHint::DEVICE_ROUTED}}) {
        SCOPED_TRACE(test.first);
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_PREFILL_MOE_HINT", "HOST_ROUTED"},
                         {"NPUW_LLM_GENERATE_MOE_HINT", test.first}};
        RecordingFactory recorder;
        ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                            plugin,
                                            props,
                                            recorder.make_factory());
        EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(), test.second);
        const auto* generate = recorder.find_contains("_kv");
        const auto* prefill = recorder.find_suffix("_prefill");
        ASSERT_NE(generate, nullptr);
        ASSERT_NE(prefill, nullptr);
        EXPECT_EQ(generate->props.at("NPUW_UNFOLD_IREQS").as<std::string>(),
                  test.second == MoEHint::DEVICE_ROUTED ? "YES" : "NO");
        EXPECT_EQ(prefill->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
    }
}

TEST(LLMMoEAutoRoutingTest, NameHintAloneDoesNotSelectDeviceRouting) {
    constexpr int64_t compiler_8_3 = (8 << 16) | 3;
    auto plugin = std::make_shared<ArchAwarePlugin>("5010", 3, compiler_8_3);
    auto core = attach_mock_core_with_npu_device(plugin);
    auto model = ov::test::npuw::build_llm_test_model();
    model->get_parameters()[0]->set_friendly_name("legacy.expert_name_without_supported_topology");
    ov::AnyMap props{{"NPUW_LLM", "YES"}, {"NPUW_LLM_MAX_PROMPT_LEN", "128"}, {"NPUW_LLM_MIN_RESPONSE_LEN", "64"}};
    RecordingFactory recorder;
    ov::npuw::LLMCompiledModel compiled(model, plugin, props, recorder.make_factory());
    const auto* generate = recorder.find_contains("_kv");
    ASSERT_NE(generate, nullptr);
    EXPECT_EQ(generate->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
}

TEST(LLMMoEAutoRoutingTest, RetainsArchitectureAndCompilerEligibilityGates) {
    struct Case {
        std::string arch;
        int64_t compiler;
        bool device_routed;
    };
    for (const auto& test : {Case{"5010", (7 << 16) | 28, false},
                             Case{"5010", (7 << 16) | 29, true},
                             Case{"6010", (7 << 16) | 28, false},
                             Case{"6010", (7 << 16) | 29, true},
                             Case{"NPU6010", (8 << 16) | 3, true},
                             Case{"4000", (7 << 16) | 28, false},
                             Case{"4000", (7 << 16) | 29, true},
                             Case{"4000", (8 << 16) | 3, true},
                             Case{"NPU4000", (8 << 16) | 3, true},
                             Case{"VPU4000", (8 << 16) | 3, true},
                             Case{"3720", (8 << 16) | 3, false},
                             Case{"5020", (8 << 16) | 3, false}}) {
        SCOPED_TRACE(test.arch + "/" + std::to_string(test.compiler));
        auto plugin = std::make_shared<ArchAwarePlugin>(test.arch, 3, test.compiler);
        auto core = attach_mock_core_with_npu_device(plugin);
        ov::AnyMap props{{"NPUW_LLM", "YES"}, {"NPUW_LLM_MAX_PROMPT_LEN", "128"}, {"NPUW_LLM_MIN_RESPONSE_LEN", "64"}};
        RecordingFactory recorder;
        ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                            plugin,
                                            props,
                                            recorder.make_factory());
        const auto* generate = recorder.find_contains("_kv");
        ASSERT_NE(generate, nullptr);
        EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(),
                  test.device_routed ? MoEHint::DEVICE_ROUTED : MoEHint::HOST_ROUTED);
        EXPECT_EQ(generate->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), test.device_routed ? "YES" : "NO");
        const auto* prefill = recorder.find_suffix("_prefill");
        ASSERT_NE(prefill, nullptr);
        EXPECT_EQ(prefill->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
    }
}

TEST(LLMMoEAutoRoutingTest, ExplicitHostHintPreservesOtherStageProperties) {
    auto plugin = std::make_shared<ArchAwarePlugin>("5010", 3, (8 << 16) | 3);
    auto core = attach_mock_core_with_npu_device(plugin);
    ov::AnyMap props{{"NPUW_LLM", "YES"},
                     {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                     {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                     {"NPUW_LLM_GENERATE_MOE_HINT", "HOST_ROUTED"},
                     {"NPUW_LLM_PREFILL_MOE_HINT", "HOST_ROUTED"},
                     {"NPUW_ONLINE_KEEP_BLOCKS_TAGGED", "attn,custom"},
                     {"NPUW_FALLBACK_EXEC", "NO"},
                     {"NPUW_FUNCALL_ASYNC", "NO"}};
    RecordingFactory recorder;
    ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                        plugin,
                                        props,
                                        recorder.make_factory());
    for (const auto* call : {recorder.find_suffix("_prefill"), recorder.find_contains("_kv")}) {
        ASSERT_NE(call, nullptr);
        EXPECT_EQ(call->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
        EXPECT_EQ(call->props.at("NPUW_ONLINE_KEEP_BLOCKS_TAGGED").as<std::string>(), "attn,custom,expert");
        EXPECT_EQ(call->props.at("NPUW_FALLBACK_EXEC").as<std::string>(), "NO");
        EXPECT_EQ(call->props.at("NPUW_FUNCALL_ASYNC").as<std::string>(), "NO");
    }
}

TEST(LLMMoEAutoRoutingTest, DoesNotDuplicateExistingExpertTag) {
    auto plugin = std::make_shared<NullPlugin>();
    for (const std::string tags : {"expert", "attn,expert,custom"}) {
        SCOPED_TRACE(tags);
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_GENERATE_MOE_HINT", "HOST_ROUTED"},
                         {"NPUW_ONLINE_KEEP_BLOCKS_TAGGED", tags}};
        RecordingFactory recorder;
        ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                            plugin,
                                            props,
                                            recorder.make_factory());
        for (const auto* call : {recorder.find_suffix("_prefill"), recorder.find_contains("_kv")}) {
            ASSERT_NE(call, nullptr);
            EXPECT_EQ(call->props.at("NPUW_ONLINE_KEEP_BLOCKS_TAGGED").as<std::string>(), tags);
        }
    }
}

void expect_mixed_unsupported_blocks_keep_host(const std::string& arch) {
    auto plugin = std::make_shared<ArchAwarePlugin>(arch, 3, (8 << 16) | 3);
    auto core = attach_mock_core_with_npu_device(plugin);
    auto model = ov::test::npuw::build_qwen3_moe_llm_test_model();
    const ov::npuw::moe::BatchedMoEPattern pattern;
    std::vector<ov::npuw::moe::BatchedMoE> blocks;
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto moe = pattern.match(op)) {
            blocks.push_back(*moe);
        }
    }
    ASSERT_GT(blocks.size(), 1u);
    const auto& block = blocks.front();
    bool modified = false;
    for (const auto& op : block.expert_nodes) {
        const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(op);
        if (!matmul) {
            continue;
        }
        const auto prefix = matmul->input_value(0).get_node_shared_ptr();
        if (prefix == block.tile ||
            (ov::is_type<ov::op::v1::Reshape>(prefix) && prefix->input_value(0).get_node_shared_ptr() == block.tile)) {
            auto relu = std::make_shared<ov::op::v0::Relu>(matmul->input_value(0));
            matmul->input(0).replace_source_output(relu);
            modified = true;
            break;
        }
    }
    ASSERT_TRUE(modified);
    model->validate_nodes_and_infer_types();
    ASSERT_FALSE(pattern.match(block.reduction));
    ASSERT_TRUE(pattern.match(blocks.back().reduction));
    ov::AnyMap props{{"NPUW_LLM", "YES"},
                     {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                     {"NPUW_LLM_MIN_RESPONSE_LEN", "128"},
                     {"NPUW_LLM_GENERATE_PYRAMID", "YES"}};
    RecordingFactory recorder;
    ov::npuw::LLMCompiledModel compiled(model, plugin, props, recorder.make_factory());
    EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(), MoEHint::HOST_ROUTED);
    ASSERT_EQ(recorder.count_contains("_kv"), 2u);
    for (const auto& call : recorder.calls()) {
        if (call.friendly_name.find("_kv") != std::string::npos) {
            EXPECT_EQ(call.props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
        }
    }
}

TEST(LLMMoEAutoRoutingTest, MixedSupportedAndUnsupportedBlocksKeepHostRouting) {
    for (const std::string arch : {"4000", "5010"}) {
        SCOPED_TRACE(arch);
        expect_mixed_unsupported_blocks_keep_host(arch);
    }
}

TEST(LLMMoEAutoRoutingTest, KeepsHostRoutingWithoutAnNpuDescriptor) {
    auto plugin = std::make_shared<NullPlugin>();
    ov::AnyMap props{{"NPUW_LLM", "YES"}, {"NPUW_LLM_MAX_PROMPT_LEN", "128"}, {"NPUW_LLM_MIN_RESPONSE_LEN", "64"}};
    RecordingFactory recorder;
    ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                        plugin,
                                        props,
                                        recorder.make_factory());
    EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(), MoEHint::HOST_ROUTED);
    const auto* generate = recorder.find_contains("_kv");
    ASSERT_NE(generate, nullptr);
    EXPECT_EQ(generate->props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
}

TEST(LLMMoEAutoRoutingTest, DetectsUnnamedTopologyAndPreparesEveryGenerateVariant) {
    auto plugin = std::make_shared<ArchAwarePlugin>("5010", 3, (8 << 16) | 3);
    auto core = attach_mock_core_with_npu_device(plugin);
    auto model = ov::test::npuw::build_qwen3_moe_llm_test_model();
    size_t renamed = 0;
    for (const auto& op : model->get_ops()) {
        const auto name = op->get_friendly_name();
        if (name.find(".expert") != std::string::npos || name.find(".router") != std::string::npos)
            op->set_friendly_name("unnamed_mlp_" + std::to_string(renamed++));
    }
    ASSERT_GT(renamed, 0u);
    ov::AnyMap props{{"NPUW_LLM", "YES"},
                     {"NPUW_LLM_SHARED_HEAD", "NO"},
                     {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                     {"NPUW_LLM_MIN_RESPONSE_LEN", "128"},
                     {"NPUW_LLM_GENERATE_PYRAMID", "YES"}};
    RecordingFactory recorder;
    ov::npuw::LLMCompiledModel compiled(model, plugin, props, recorder.make_factory());
    ASSERT_EQ(recorder.count_contains("_kv"), 2u);
    const auto* prefill = recorder.find_suffix("_prefill");
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(prefill->props.at("NPUW_ONLINE_KEEP_BLOCKS_TAGGED").as<std::string>(), "expert");
    EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(), MoEHint::DEVICE_ROUTED);
    const ov::npuw::moe::BatchedMoEPattern pattern;
    for (const auto& call : recorder.calls()) {
        if (call.model->get_friendly_name().find("_kv") != std::string::npos) {
            EXPECT_EQ(call.props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "YES");
            for (const auto& op : call.model->get_ops()) {
                EXPECT_FALSE(pattern.match(op));
            }
        }
    }
}

TEST(LLMMoEAutoRoutingTest, RejectsExplicitDevicePrefillAndUnsupportedDecode) {
    auto plugin = std::make_shared<ArchAwarePlugin>("5010", 3, (8 << 16) | 3);
    auto core = attach_mock_core_with_npu_device(plugin);
    ov::AnyMap props{{"NPUW_LLM", "YES"},
                     {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                     {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                     {"NPUW_LLM_PREFILL_MOE_HINT", "DEVICE_ROUTED"}};
    RecordingFactory recorder;
    EXPECT_THROW(ov::npuw::LLMCompiledModel(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                            plugin,
                                            props,
                                            recorder.make_factory()),
                 ov::Exception);
    props["NPUW_LLM_PREFILL_MOE_HINT"] = "HOST_ROUTED";
    props["NPUW_LLM_GENERATE_MOE_HINT"] = "DEVICE_ROUTED";
    auto model = ov::test::npuw::build_llm_test_model();
    model->get_parameters()[0]->set_friendly_name("legacy.expert_without_supported_topology");
    EXPECT_THROW(ov::npuw::LLMCompiledModel(model, plugin, props, recorder.make_factory()), ov::Exception);
}

class LLMCompiledModelFactoryOptionsTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_plugin = std::make_shared<NullPlugin>();
    }

    std::shared_ptr<ov::Model> build_llm_model() const {
        return ov::test::npuw::build_llm_test_model();
    }

    std::shared_ptr<ov::Model> build_moe_llm_model() const {
        return ov::test::npuw::build_moe_llm_test_model();
    }

    std::shared_ptr<ov::Model> build_qwen3_moe_llm_model() const {
        return ov::test::npuw::build_qwen3_moe_llm_test_model();
    }

    std::shared_ptr<ov::Model> build_mixed_precision_gemma4_moe_llm_model() const {
        using namespace ov::test::npuw;

        auto cfg = make_test_model_config();
        cfg.num_experts = 8;
        cfg.num_experts_per_tok = 2;

        const CompressedWeight symmetric_i4{ov::element::i4, 0, DCOffPattern::SYMM_NO_ZP};
        const WeightFn mixed_weights =
            [symmetric_i4](const std::string& name, const ov::Shape& shape, ov::element::Type precision) {
                if (name.find("down_proj") != std::string::npos) {
                    return symmetric_i4(name, shape, precision);
                }
                auto weight = ov::op::v0::Constant::create(ov::element::bf16, shape, {1.0f});
                weight->set_friendly_name(name);
                return std::make_shared<ov::op::v0::Convert>(weight, precision)->output(0);
            };
        cfg.moe_factory = [mixed_weights](size_t hidden_size,
                                          size_t intermediate_size,
                                          size_t num_experts,
                                          size_t top_k,
                                          ov::element::Type precision) {
            return Gemma4MoEFFN(hidden_size, intermediate_size, num_experts, top_k, precision, mixed_weights);
        };
        return ModelBuilder{}.build_llm(cfg);
    }

    std::shared_ptr<ov::Model> build_qwen3_moe_llm_model_with_scalar_i4_zero_point() const {
        using namespace ov::test::npuw;

        auto cfg = make_test_model_config();
        cfg.num_experts = 8;
        cfg.num_experts_per_tok = 2;

        const CompressedWeight symmetric_i4{ov::element::i4, 0, DCOffPattern::SYMM_NO_ZP};
        const WeightFn mixed_weights = [symmetric_i4](const std::string& name,
                                                      const ov::Shape& shape,
                                                      ov::element::Type precision) {
            auto output = symmetric_i4(name, shape, precision);
            if (name.find("model.layers.1.") == std::string::npos) {
                return output;
            }

            std::shared_ptr<ov::op::v1::Multiply> decompress;
            ov::traverse_nodes(ov::NodeVector{output.get_node_shared_ptr()}, [&decompress, &name](const auto& node) {
                if (node->get_friendly_name() == name + "_decompress") {
                    decompress = ov::as_type_ptr<ov::op::v1::Multiply>(node);
                }
            });
            OPENVINO_ASSERT(decompress != nullptr, "Missing decompression node for ", name);

            auto zero_point = ov::op::v0::Constant::create(ov::element::i4, ov::Shape{}, {0});
            auto zero_point_convert = std::make_shared<ov::op::v0::Convert>(zero_point, ov::element::f16);
            auto subtract = std::make_shared<ov::op::v1::Subtract>(decompress->input_value(0), zero_point_convert);
            decompress->input(0).replace_source_output(subtract->output(0));
            return output;
        };
        cfg.moe_factory = [mixed_weights](size_t hidden_size,
                                          size_t intermediate_size,
                                          size_t num_experts,
                                          size_t top_k,
                                          ov::element::Type precision) {
            return Qwen3MoEFFN(hidden_size, intermediate_size, num_experts, top_k, precision, mixed_weights);
        };

        ModelBuilder builder;
        return builder.build_llm(cfg);
    }

    std::shared_ptr<ov::Model> build_whisper_decoder_model() const {
        return ov::test::npuw::build_whisper_decoder_test_model();
    }

    std::shared_ptr<ov::Model> build_embedding_model() const {
        return ov::test::npuw::build_embedding_test_model();
    }

    std::shared_ptr<ov::Model> build_embedding_decoder_model() const {
        return ov::test::npuw::build_embedding_decoder_test_model();
    }

    static ov::AnyMap base_props() {
        return {{"NPUW_LLM", "YES"}, {"NPUW_LLM_MAX_PROMPT_LEN", "128"}, {"NPUW_LLM_MIN_RESPONSE_LEN", "64"}};
    }

    static void merge_props(ov::AnyMap& dst, const ov::AnyMap& src) {
        for (const auto& [key, value] : src) {
            dst[key] = value;
        }
    }

    std::unique_ptr<ov::npuw::LLMCompiledModel> create_compiled_model(const std::shared_ptr<ov::Model>& model,
                                                                      const ov::AnyMap& extra_props,
                                                                      RecordingFactory& recorder) const {
        auto props = base_props();
        merge_props(props, extra_props);
        return std::make_unique<ov::npuw::LLMCompiledModel>(model, m_plugin, props, recorder.make_factory());
    }

    static const CompileCall& require_call(const RecordingFactory& recorder, std::string_view suffix) {
        const auto* call = recorder.find_suffix(suffix);
        OPENVINO_ASSERT(call != nullptr, "Missing compile call with suffix: ", std::string(suffix));
        return *call;
    }

    static const CompileCall& require_call_containing(const RecordingFactory& recorder, std::string_view fragment) {
        const auto* call = recorder.find_contains(fragment);
        OPENVINO_ASSERT(call != nullptr, "Missing compile call containing: ", std::string(fragment));
        return *call;
    }

    static std::string prop_string(const ov::AnyMap& props, const std::string& key) {
        const auto it = props.find(key);
        OPENVINO_ASSERT(it != props.end(), "Missing property: ", key);
        return it->second.as<std::string>();
    }

    static int64_t prop_i64(const ov::AnyMap& props, const std::string& key) {
        const auto it = props.find(key);
        OPENVINO_ASSERT(it != props.end(), "Missing property: ", key);
        return it->second.as<int64_t>();
    }

    static void expect_prop(const ov::AnyMap& props, const std::string& key, const std::string& expected) {
        EXPECT_EQ(prop_string(props, key), expected);
    }

    static void expect_missing_prop(const ov::AnyMap& props, const std::string& key) {
        EXPECT_EQ(props.count(key), 0u) << "Unexpected property present: " << key;
    }

    static bool has_input_name(const std::shared_ptr<ov::Model>& model, const std::string& name) {
        const auto inputs = model->inputs();
        return std::any_of(inputs.begin(), inputs.end(), [&name](const auto& input) {
            const auto& names = input.get_names();
            return std::any_of(names.begin(), names.end(), [&name](const auto& candidate) {
                return candidate.find(name) != std::string::npos;
            });
        });
    }

    static bool has_output_name(const std::shared_ptr<ov::Model>& model, const std::string& name) {
        const auto outputs = model->outputs();
        return std::any_of(outputs.begin(), outputs.end(), [&name](const auto& output) {
            const auto& names = output.get_names();
            return std::any_of(names.begin(), names.end(), [&name](const auto& candidate) {
                return candidate.find(name) != std::string::npos;
            });
        });
    }

    std::shared_ptr<ov::IPlugin> m_plugin;
};

TEST_F(LLMCompiledModelFactoryOptionsTest, SharedHeadDisabledBuildsPrefillAndGenerateStagesOnly) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_LLM_SHARED_HEAD", "NO"}}, recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(recorder.calls().size(), 2u);
    EXPECT_EQ(recorder.count_contains("_kv"), 1u);
    EXPECT_EQ(recorder.count_suffix("_prefill"), 1u);
    EXPECT_EQ(recorder.find_suffix("_lm_head"), nullptr);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PrefillF16InputsKeepPublicAndGeneratePortsF32) {
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.use_inputs_embeds = true;
    for (const bool with_ple : {false, true}) {
        SCOPED_TRACE(with_ple);
        auto model = with_ple ? ov::test::npuw::build_per_layer_inputs_probe_model(cfg)
                              : ov::test::npuw::build_llm_test_model(cfg);
        RecordingFactory recorder;
        auto compiled = create_compiled_model(model, {}, recorder);
        const auto& prefill = require_call(recorder, "_prefill");
        for (const auto* name : {"inputs_embeds", "per_layer_inputs"}) {
            if (!with_ple && std::string(name) == "per_layer_inputs") {
                continue;
            }
            SCOPED_TRACE(name);
            const auto input = prefill.model->input(name);
            EXPECT_EQ(input.get_element_type(), ov::element::f16);
            ASSERT_FALSE(input.get_target_inputs().empty());
            for (const auto& target : input.get_target_inputs()) {
                const auto* convert = ov::as_type<ov::op::v0::Convert>(target.get_node());
                ASSERT_NE(convert, nullptr);
                EXPECT_EQ(convert->get_destination_type(), ov::element::f32);
            }
            const auto public_input = ov::npuw::util::find_port_by_name(compiled->inputs(), name);
            ASSERT_TRUE(public_input.has_value());
            EXPECT_EQ(public_input->get_element_type(), ov::element::f32);
            EXPECT_EQ(model->input(name).get_element_type(), ov::element::f32);
            ASSERT_GT(recorder.count_contains("_kv"), 0u);
            for (const auto& call : recorder.calls()) {
                if (call.friendly_name.find("_kv") != std::string::npos) {
                    EXPECT_EQ(call.model->input(name).get_element_type(), ov::element::f32);
                }
            }
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PrefillF16InputsConvertNamesAreStableAcrossCompiles) {
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.use_inputs_embeds = true;
    const auto model = ov::test::npuw::build_per_layer_inputs_probe_model(cfg);
    std::array<std::vector<std::string>, 2> names_by_compile;
    for (auto& names : names_by_compile) {
        RecordingFactory recorder;
        auto compiled =
            create_compiled_model(model, {{"NPUW_F16IC", "YES"}, {"NPUW_ONLINE_PIPELINE", "REP"}}, recorder);
        const auto& prefill = require_call(recorder, "_prefill");
        for (const auto* name : {"inputs_embeds", "per_layer_inputs"}) {
            SCOPED_TRACE(name);
            const auto input = prefill.model->input(name);
            ASSERT_EQ(input.get_element_type(), ov::element::f16);
            const auto targets = input.get_target_inputs();
            ASSERT_EQ(targets.size(), 1u);
            const auto* convert = ov::as_type<ov::op::v0::Convert>(targets.begin()->get_node());
            ASSERT_NE(convert, nullptr);
            EXPECT_EQ(convert->get_destination_type(), ov::element::f32);
            const std::string expected_name = std::string(name) + "/f16_to_f32";
            EXPECT_EQ(convert->get_friendly_name(), expected_name);
            const auto ops = prefill.model->get_ops();
            EXPECT_EQ(std::count_if(ops.begin(),
                                    ops.end(),
                                    [&](const auto& op) {
                                        return op->get_friendly_name() == expected_name;
                                    }),
                      1);
            names.push_back(convert->get_friendly_name());
        }
    }
    EXPECT_EQ(names_by_compile[0], names_by_compile[1]);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PrefillF16InputsRespectDisabledF16ICAndPipelineNone) {
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.use_inputs_embeds = true;
    const std::vector<ov::AnyMap> configs{
        {{"NPUW_F16IC", false}},
        {{"NPUW_F16IC", "NO"}},
        {{"NPUW_F16IC", "YES"}, {"++NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_F16IC", false}}}},
        {{"NPUW_F16IC", "YES"}, {"++NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_F16IC", "NO"}}}},
        {{"NPUW_ONLINE_PIPELINE", "REP"}, {"++NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_ONLINE_PIPELINE", "NONE"}}}}};
    for (size_t i = 0; i < configs.size(); ++i) {
        SCOPED_TRACE(i);
        RecordingFactory recorder;
        auto compiled =
            create_compiled_model(ov::test::npuw::build_per_layer_inputs_probe_model(cfg), configs[i], recorder);
        const auto& prefill = require_call(recorder, "_prefill");
        EXPECT_EQ(prefill.model->input("inputs_embeds").get_element_type(), ov::element::f32);
        EXPECT_EQ(prefill.model->input("per_layer_inputs").get_element_type(), ov::element::f32);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PrefillF16InputsUseFinalStageOverride) {
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.use_inputs_embeds = true;
    RecordingFactory recorder;
    auto compiled =
        create_compiled_model(ov::test::npuw::build_per_layer_inputs_probe_model(cfg),
                              {{"NPUW_F16IC", "NO"}, {"++NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_F16IC", true}}}},
                              recorder);
    const auto& prefill = require_call(recorder, "_prefill");
    EXPECT_EQ(prefill.model->input("inputs_embeds").get_element_type(), ov::element::f16);
    EXPECT_EQ(prefill.model->input("per_layer_inputs").get_element_type(), ov::element::f16);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PrefillF16InputsLeaveInputIdsUnchanged) {
    RecordingFactory recorder;
    auto compiled = create_compiled_model(build_llm_model(), {}, recorder);
    EXPECT_EQ(require_call(recorder, "_prefill").model->input("input_ids").get_element_type(), ov::element::i64);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PrefillF16InputsSkipDanglingPerLayerInputs) {
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.use_inputs_embeds = true;
    auto model = ov::test::npuw::build_llm_test_model(cfg);
    auto ple = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 0, 0});
    ple->output(0).set_names({"per_layer_inputs"});
    model->add_parameters({ple});
    RecordingFactory recorder;
    auto compiled = create_compiled_model(model, {}, recorder);
    const auto& prefill = require_call(recorder, "_prefill");
    EXPECT_EQ(prefill.model->input("inputs_embeds").get_element_type(), ov::element::f16);
    EXPECT_EQ(prefill.model->input("per_layer_inputs").get_element_type(), ov::element::f32);
}

class LLMCompiledModelPrefillF16InputsTest : public LLMCompiledModelFactoryOptionsTest,
                                             public ::testing::WithParamInterface<bool> {};

TEST_P(LLMCompiledModelPrefillF16InputsTest, PreserveDuplicatedSharedKVChains) {
    const bool with_per_layer_inputs = GetParam();
    const auto model = build_shared_kv_llm_model(with_per_layer_inputs);
    ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"},
                     {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                     {"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"},
                     {"NPUW_LLM_PREFILL_ATTENTION_HINT", "PYRAMID"},
                     {"NPUW_F16IC", "NO"}};
    RecordingFactory f32_recorder;
    auto f32_compiled = create_compiled_model(model, props, f32_recorder);
    const auto& f32_prefill = require_call(f32_recorder, "_prefill").model;
    props["NPUW_F16IC"] = "YES";
    RecordingFactory f16_recorder;
    auto f16_compiled = create_compiled_model(model, props, f16_recorder);
    const auto& f16_prefill = require_call(f16_recorder, "_prefill").model;

    const auto f32_chains = past_kv_reshapes(f32_prefill);
    const auto f16_chains = past_kv_reshapes(f16_prefill);
    ASSERT_EQ(f32_chains.size(), 4u);
    EXPECT_EQ(f16_chains.size(), f32_chains.size());
    for (const auto& prefill : {f32_prefill, f16_prefill}) {
        for (const auto& reshape : past_kv_reshapes(prefill)) {
            const auto targets = reshape->output(0).get_target_inputs();
            EXPECT_EQ(std::count_if(targets.begin(),
                                    targets.end(),
                                    [](const auto& target) {
                                        return ov::is_type<ov::op::v0::MatMul>(target.get_node()) ||
                                               ov::is_type<ov::op::v13::ScaledDotProductAttention>(target.get_node());
                                    }),
                      1)
                << reshape->get_friendly_name();
        }
    }

    auto expected_histogram = op_histogram(f32_prefill);
    expected_histogram["Convert"] += with_per_layer_inputs ? 2u : 1u;
    EXPECT_EQ(op_histogram(f16_prefill), expected_histogram);

    auto normalized = f16_prefill->clone();
    for (const auto* name : {"inputs_embeds", "per_layer_inputs"}) {
        if (!with_per_layer_inputs && std::string(name) == "per_layer_inputs") {
            continue;
        }
        const auto input = normalized->input(name);
        EXPECT_EQ(input.get_names(), f32_prefill->input(name).get_names());
        ASSERT_EQ(input.get_element_type(), ov::element::f16);
        auto param = ov::as_type_ptr<ov::op::v0::Parameter>(input.get_node_shared_ptr());
        ASSERT_NE(param, nullptr);
        const auto targets = input.get_target_inputs();
        ASSERT_EQ(targets.size(), 1u);
        auto convert = ov::as_type_ptr<ov::op::v0::Convert>(targets.begin()->get_node()->shared_from_this());
        ASSERT_NE(convert, nullptr);
        EXPECT_EQ(convert->get_destination_type(), ov::element::f32);
        EXPECT_EQ(convert->get_friendly_name(), std::string(name) + "/f16_to_f32");
        param->set_element_type(ov::element::f32);
        param->validate_and_infer_types();
        for (auto target : convert->output(0).get_target_inputs()) {
            target.replace_source_output(param->output(0));
        }
    }
    normalized->validate_nodes_and_infer_types();
    const auto comparison = FunctionsComparator::no_default()
                                .enable(FunctionsComparator::NODES)
                                .enable(FunctionsComparator::PRECISIONS)
                                .enable(FunctionsComparator::ATTRIBUTES)
                                .enable(FunctionsComparator::CONST_VALUES)
                                .enable(FunctionsComparator::CONSUMERS_COUNT)
                                .enable(FunctionsComparator::TENSOR_NAMES)
                                .compare(normalized, f32_prefill);
    EXPECT_TRUE(comparison.valid) << comparison.message;
}

INSTANTIATE_TEST_SUITE_P(SharedKV,
                         LLMCompiledModelPrefillF16InputsTest,
                         ::testing::Values(false, true),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "InputsEmbedsAndPerLayerInputs" : "InputsEmbeds";
                         });

TEST_F(LLMCompiledModelFactoryOptionsTest, SharedHeadEnabledBuildsPrefillGenerateAndHeadStages) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_LLM_SHARED_HEAD", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(recorder.calls().size(), 3u);
    EXPECT_EQ(recorder.count_suffix("_prefill"), 1u);
    EXPECT_EQ(recorder.count_suffix("_lm_head"), 1u);
    EXPECT_EQ(recorder.count_contains("_kv"), 1u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, GeneratePyramidBuildsExpectedGenerateStageCount) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ov::AnyMap props = {{"NPUW_LLM_SHARED_HEAD", "NO"},
                        {"NPUW_LLM_GENERATE_PYRAMID", "YES"},
                        {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                        {"NPUW_LLM_MIN_RESPONSE_LEN", "128"}};

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), props, recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(recorder.calls().size(), 3u);
    EXPECT_EQ(recorder.count_suffix("_prefill"), 1u);
    EXPECT_EQ(recorder.count_contains("_kv"), 2u);
    EXPECT_TRUE(compiled->get_property("NPUW_LLM_GENERATE_PYRAMID").as<bool>());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, ConfigOverridesAndAdditionsArePassedToFactory) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ov::AnyMap props = {
        {"NPUW_LLM_SHARED_HEAD", "YES"},
        {"NPUW_DEVICES", "CPU"},
        {"NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_ONLINE_PIPELINE", "NONE"}, {"NPUW_DEVICES", "CPU"}}},
        {"++NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_DEVICES", "CPU,NPU"}, {"NPUW_UNFOLD_IREQS", "YES"}}},
        {"NPUW_LLM_GENERATE_CONFIG", ov::AnyMap{{"NPUW_ONLINE_PIPELINE", "NONE"}, {"NPUW_FALLBACK_EXEC", "YES"}}},
        {"++NPUW_LLM_GENERATE_CONFIG", ov::AnyMap{{"NPUW_FALLBACK_EXEC", "NO"}, {"NPUW_FUNCALL_ASYNC", "NO"}}},
        {"NPUW_LLM_SHARED_HEAD_CONFIG", ov::AnyMap{{"NPUW_DEVICES", "CPU"}}},
        {"++NPUW_LLM_SHARED_HEAD_CONFIG", ov::AnyMap{{"NPUW_DEVICES", "NPU"}}},
    };

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), props, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    expect_prop(prefill.props, "NPUW_ONLINE_PIPELINE", "NONE");
    expect_prop(prefill.props, "NPUW_DEVICES", "CPU,NPU");
    expect_prop(prefill.props, "NPUW_UNFOLD_IREQS", "YES");

    const auto& generate = require_call_containing(recorder, "_kv");
    expect_prop(generate.props, "NPUW_ONLINE_PIPELINE", "NONE");
    expect_prop(generate.props, "NPUW_FALLBACK_EXEC", "NO");
    expect_prop(generate.props, "NPUW_FUNCALL_ASYNC", "NO");

    const auto& head = require_call(recorder, "_lm_head");
    expect_prop(head.props, "NPUW_DEVICES", "NPU");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, AttentionHintsPropagateToStageConfigs) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ov::AnyMap props = {{"NPUW_LLM_SHARED_HEAD", "NO"},
                        {"NPUW_LLM_PREFILL_ATTENTION_HINT", "PYRAMID"},
                        {"NPUW_LLM_GENERATE_ATTENTION_HINT", "DYNAMIC"},
                        {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                        {"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"}};

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), props, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    expect_prop(prefill.props, "NPUW_ATTN", "PYRAMID");
    expect_prop(prefill.props, "NPUW_ONLINE_PIPELINE", "REP");
    expect_prop(prefill.props, "NPUW_ONLINE_ISOLATE", "ATTN");
    expect_prop(prefill.props, "NPUW_ONLINE_KEEP_BLOCK_SIZE", "4");
    expect_prop(prefill.props, "NPUW_UNFOLD_IREQS", "NO");
    expect_prop(prefill.props, "NPUW_FALLBACK_EXEC", "NO");

    const auto& generate = require_call_containing(recorder, "_kv");
    expect_prop(generate.props, "NPUW_ATTN", "DYNAMIC");
    expect_prop(generate.props, "NPUW_ONLINE_PIPELINE", "REP");
    expect_prop(generate.props, "NPUW_ONLINE_ISOLATE", "ATTN");
    expect_prop(generate.props, "NPUW_ONLINE_KEEP_BLOCK_SIZE", "4");
    expect_prop(generate.props, "NPUW_UNFOLD_IREQS", "NO");
    expect_prop(generate.props, "NPUW_FALLBACK_EXEC", "NO");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, VisibleLlmPropertiesRoundTripThroughCompiledModel) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ov::AnyMap props = {{"NPUW_LLM_MAX_PROMPT_LEN", "160"},
                        {"NPUW_LLM_MIN_RESPONSE_LEN", "96"},
                        {"NPUW_LLM_GENERATE_PYRAMID", "YES"},
                        {"NPUW_LLM_PREFILL_HINT", "STATIC"},
                        {"NPUW_LLM_GENERATE_HINT", "BEST_PERF"},
                        {"NPUW_LLM_PREFILL_ATTENTION_HINT", "STATIC"},
                        {"NPUW_LLM_GENERATE_ATTENTION_HINT", "HFA"},
                        {"NPUW_LLM_SHARED_HEAD", "NO"},
                        {"NPUW_LLM_PREFILL_CHUNK_SIZE", "0"}};

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), props, recorder));
    ASSERT_NE(compiled, nullptr);

    EXPECT_TRUE(compiled->get_property("NPUW_LLM").as<bool>());
    EXPECT_EQ(compiled->get_property("NPUW_LLM_MAX_PROMPT_LEN").as<uint32_t>(), 160u);
    EXPECT_EQ(compiled->get_property("NPUW_LLM_MIN_RESPONSE_LEN").as<uint32_t>(), 96u);
    EXPECT_TRUE(compiled->get_property("NPUW_LLM_GENERATE_PYRAMID").as<bool>());
    EXPECT_EQ(compiled->get_property("NPUW_LLM_PREFILL_HINT").as<std::string>(), "STATIC");
    EXPECT_EQ(compiled->get_property("NPUW_LLM_GENERATE_HINT").as<std::string>(), "BEST_PERF");
    EXPECT_EQ(compiled->get_property("NPUW_LLM_PREFILL_ATTENTION_HINT").as<std::string>(), "STATIC");
    EXPECT_EQ(compiled->get_property("NPUW_LLM_GENERATE_ATTENTION_HINT").as<std::string>(), "HFA");
    EXPECT_FALSE(compiled->get_property("NPUW_LLM_SHARED_HEAD").as<bool>());
    EXPECT_EQ(compiled->get_property("NPUW_LLM_PREFILL_CHUNK_SIZE").as<uint64_t>(), 0u);
}

// The rerank tag only gates the batched wrapper at the entry point and must stay
// out of the submodel configs.
TEST_F(LLMCompiledModelFactoryOptionsTest, TextRerankTagKeptOutOfStageConfigs) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_TEXT_RERANK", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    expect_missing_prop(prefill.props, "NPUW_TEXT_RERANK");
    expect_missing_prop(generate.props, "NPUW_TEXT_RERANK");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PerLayerInputsModelAutoEnablesSwaShrinkAndPropagateSliceUp) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled =
                        create_compiled_model(ov::test::npuw::build_per_layer_inputs_probe_model(), {}, recorder));
    ASSERT_NE(compiled, nullptr);

    EXPECT_TRUE(compiled->get_property("NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK").as<bool>());
    EXPECT_TRUE(compiled->get_property("NPUW_LLM_PROPAGATE_SLICE_UP").as<bool>());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PerLayerInputsModelKeepsExplicitUserOverrides) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(
                        ov::test::npuw::build_per_layer_inputs_probe_model(),
                        {{"NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK", "NO"}, {"NPUW_LLM_PROPAGATE_SLICE_UP", "NO"}},
                        recorder));
    ASSERT_NE(compiled, nullptr);

    EXPECT_FALSE(compiled->get_property("NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK").as<bool>());
    EXPECT_FALSE(compiled->get_property("NPUW_LLM_PROPAGATE_SLICE_UP").as<bool>());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PerLayerInputsModelDoesNotOverridePrefixCaching) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    // Shrink must not be auto-enabled here: it is mutually exclusive with prefix caching
    // (see the assert in the ShrinkSlidingWindowKVCache application site), so silently
    // defaulting it to YES would turn this valid config into a compilation failure.
    ASSERT_NO_THROW(compiled = create_compiled_model(ov::test::npuw::build_per_layer_inputs_probe_model(),
                                                     {{"NPUW_LLM_ENABLE_PREFIX_CACHING", "YES"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    EXPECT_FALSE(compiled->get_property("NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK").as<bool>());
    EXPECT_TRUE(compiled->get_property("NPUW_LLM_PROPAGATE_SLICE_UP").as<bool>());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, PerLayerInputsModelDoesNotOverrideMultiTokenGeneration) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    // Generating more than 1 token per inference (e.g. speculative decoding) doesn't work
    // with a shrunk/sliding KV cache, so shrink must stay off here even though the model
    // has consumed per_layer_inputs.
    ASSERT_NO_THROW(compiled = create_compiled_model(ov::test::npuw::build_per_layer_inputs_probe_model(),
                                                     {{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", "8"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    EXPECT_FALSE(compiled->get_property("NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK").as<bool>());
    EXPECT_TRUE(compiled->get_property("NPUW_LLM_PROPAGATE_SLICE_UP").as<bool>());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, DefaultStageConfigsCarryBaselineNpuwOptions) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "YES"},
                                                      {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                                                      {"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    const auto& head = require_call(recorder, "_lm_head");

    for (const auto* call : {&prefill, &generate, &head}) {
        expect_prop(call->props, "NPU_USE_NPUW", "YES");
        expect_prop(call->props, "NPUW_DEVICES", "NPU");
        expect_prop(call->props, "NPUW_FOLD", "YES");
        expect_prop(call->props, "NPUW_DCOFF_TYPE", "f16");
        expect_prop(call->props, "NPUW_DCOFF_SCALE", "YES");
        EXPECT_FALSE(prop_string(call->props, "NPUW_WEIGHTS_BANK").empty());
    }

    // In three-model pipeline, `slice_out_embeds()` handles the slicing for the prefill model.
    expect_missing_prop(prefill.props, "NPUW_SLICE_OUT");
    expect_prop(prefill.props, "NPUW_FUNCALL_ASYNC", "YES");
    expect_prop(prefill.props, "NPUW_ATTN", "PYRAMID");
    expect_prop(prefill.props, "NPUW_ONLINE_PIPELINE", "REP");
    expect_prop(prefill.props, "NPUW_ONLINE_ISOLATE", "ATTN");
    expect_prop(prefill.props, "NPUW_ONLINE_KEEP_BLOCK_SIZE", "4");
    expect_prop(prefill.props, "NPUW_UNFOLD_IREQS", "NO");
    expect_missing_prop(prefill.props, "NPUW_FALLBACK_EXEC");

    expect_missing_prop(generate.props, "NPUW_SLICE_OUT");
    expect_prop(generate.props, "NPUW_FUNCALL_ASYNC", "YES");
    expect_missing_prop(generate.props, "NPUW_ATTN");

    expect_missing_prop(head.props, "NPUW_SLICE_OUT");
    expect_missing_prop(head.props, "NPUW_FUNCALL_ASYNC");
    expect_prop(head.props, "NPUW_ONLINE_PIPELINE", "NONE");

    EXPECT_EQ(prop_string(prefill.props, "NPUW_WEIGHTS_BANK"), prop_string(generate.props, "NPUW_WEIGHTS_BANK"));
    EXPECT_EQ(prop_string(prefill.props, "NPUW_WEIGHTS_BANK"), prop_string(head.props, "NPUW_WEIGHTS_BANK"));
}

TEST(NPUWAttentionHintOptionDefaultsTest, PrefillAndGenerateAttentionHintsHaveIndependentDefaults) {
    EXPECT_EQ(::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT::defaultValue(),
              ::intel_npu::npuw::llm::AttentionHint::PYRAMID);
    EXPECT_EQ(::intel_npu::NPUW_LLM_GENERATE_ATTENTION_HINT::defaultValue(),
              ::intel_npu::npuw::llm::AttentionHint::STATIC);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, CommonRuntimeAndDebugOptionsForwardToAllStages) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ov::AnyMap props = {
        {"NPUW_LLM_SHARED_HEAD", "YES"},    {"NPU_USE_NPUW", "YES"},
        {"NPUW_DEVICES", "CPU,NPU"},        {"NPUW_SUBMODEL_DEVICE", "0:CPU,last:NPU"},
        {"NPUW_WEIGHTS_BANK_ALLOC", "CPU"}, {"NPUW_CACHE_DIR", "/tmp/npuw-cache"},
        {"NPUW_PARALLEL_COMPILE", "YES"},   {"NPUW_FUNCALL_ASYNC", "NO"},
        {"NPUW_UNFOLD_IREQS", "YES"},       {"NPUW_FALLBACK_EXEC", "YES"},
        {"NPUW_ACC_CHECK", "YES"},          {"NPUW_ACC_THRESH", "0.25"},
        {"NPUW_ACC_DEVICE", "CPU"},         {"NPUW_DUMP_FULL", "YES"},
        {"NPUW_DUMP_SUBS", "YES"},          {"NPUW_DUMP_SUBS_DIR", "/tmp/npuw-dumps"},
        {"NPUW_DUMP_SUBS_ON_FAIL", "last"}, {"NPUW_DUMP_IO", "0,last"},
        {"NPUW_DUMP_IO_ITERS", "YES"},
    };

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), props, recorder));
    ASSERT_NE(compiled, nullptr);

    const std::array<const CompileCall*, 3> calls = {&require_call(recorder, "_prefill"),
                                                     &require_call_containing(recorder, "_kv"),
                                                     &require_call(recorder, "_lm_head")};
    for (const auto* call : calls) {
        expect_prop(call->props, "NPU_USE_NPUW", "YES");
        expect_prop(call->props, "NPUW_DEVICES", "CPU,NPU");
        expect_prop(call->props, "NPUW_SUBMODEL_DEVICE", "0:CPU,last:NPU");
        expect_prop(call->props, "NPUW_WEIGHTS_BANK_ALLOC", "CPU");
        expect_prop(call->props, "NPUW_CACHE_DIR", "/tmp/npuw-cache");
        expect_prop(call->props, "NPUW_PARALLEL_COMPILE", "YES");
        expect_prop(call->props, "NPUW_FUNCALL_ASYNC", "NO");
        expect_prop(call->props, "NPUW_UNFOLD_IREQS", "YES");
        expect_prop(call->props, "NPUW_FALLBACK_EXEC", "YES");
        expect_prop(call->props, "NPUW_ACC_CHECK", "YES");
        expect_prop(call->props, "NPUW_ACC_THRESH", "0.25");
        expect_prop(call->props, "NPUW_ACC_DEVICE", "CPU");
        expect_prop(call->props, "NPUW_DUMP_FULL", "YES");
        expect_prop(call->props, "NPUW_DUMP_SUBS", "YES");
        expect_prop(call->props, "NPUW_DUMP_SUBS_DIR", "/tmp/npuw-dumps");
        expect_prop(call->props, "NPUW_DUMP_SUBS_ON_FAIL", "last");
        expect_prop(call->props, "NPUW_DUMP_IO", "0,last");
        expect_prop(call->props, "NPUW_DUMP_IO_ITERS", "YES");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, ArchIn5000SeriesSetsNpuTilesInDefaultStageConfigs) {
    m_plugin = std::make_shared<ArchAwarePlugin>("5010", 3);
    const auto core = attach_mock_core_with_npu_device(m_plugin);

    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_LLM_SHARED_HEAD", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    const auto& head = require_call(recorder, "_lm_head");

    for (const auto* call : {&prefill, &generate, &head}) {
        EXPECT_EQ(prop_i64(call->props, "NPU_TILES"), 3);
        expect_prop(call->props,
                    "NPU_COMPILATION_MODE_PARAMS",
                    "compute-layers-with-higher-precision=Sqrt,Power,ReduceMean,Add_RMSNorm");
    }
}

struct UserStageConfigParam {
    std::string arch;
    int64_t max_tiles;   // reported by the plugin (arch default)
    int64_t user_tiles;  // NPU_TILES value explicitly provided by the user
    // Note: NPU_COMPILATION_MODE_PARAMS is a space-separated token string.
    // Supplying it here performs a *full replace* of the arch-computed value
    // (which may include tokens like optimization-level=3 or performance-hint-override=latency).
    // The production code emits a LOG_WARN when the user value differs from the arch-computed one
    // so the user is informed that arch-specific tokens will be lost unless explicitly repeated.
    // A proper additive mechanism (analogous to ++NPUW_LLM_PREFILL_CONFIG) does not yet exist
    // for this property.
    std::string user_compile_params;  // NPU_COMPILATION_MODE_PARAMS override; empty = not provided
};

class StageConfigUserOverrideTest : public LLMCompiledModelFactoryOptionsTest,
                                    public ::testing::WithParamInterface<UserStageConfigParam> {};

// User-provided NPU_TILES (and optionally NPU_COMPILATION_MODE_PARAMS) must take priority
// over the arch-computed defaults from set_max_tiles_based_on_arch, regardless of the NPU platform.
TEST_P(StageConfigUserOverrideTest, UserSettingsOverrideArchDefaults) {
    const auto& param = GetParam();
    m_plugin = std::make_shared<ArchAwarePlugin>(param.arch, param.max_tiles);
    const auto core = attach_mock_core_with_npu_device(m_plugin);

    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ov::AnyMap extra_props = {{"NPUW_LLM_SHARED_HEAD", "YES"}, {"NPU_TILES", param.user_tiles}};
    if (!param.user_compile_params.empty()) {
        extra_props["NPU_COMPILATION_MODE_PARAMS"] = param.user_compile_params;
    }

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), extra_props, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    const auto& head = require_call(recorder, "_lm_head");

    for (const auto* call : {&prefill, &generate, &head}) {
        EXPECT_EQ(call->props.count("NPU_TILES"), 1u) << "NPU_TILES must appear exactly once in compiled stage config";
        EXPECT_EQ(prop_i64(call->props, "NPU_TILES"), param.user_tiles);

        if (!param.user_compile_params.empty()) {
            EXPECT_EQ(call->props.count("NPU_COMPILATION_MODE_PARAMS"), 1u)
                << "NPU_COMPILATION_MODE_PARAMS must appear exactly once in compiled stage config";
            // Full replace: the user value entirely replaces the arch-computed string.
            expect_prop(call->props, "NPU_COMPILATION_MODE_PARAMS", param.user_compile_params);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    AllArchVariants,
    StageConfigUserOverrideTest,
    ::testing::Values(
        // NPU 2700: arch default sets no tiles; user overrides NPU_TILES with 1 and 2
        UserStageConfigParam{"2700", 2, 1, ""},
        UserStageConfigParam{"2700", 2, 2, ""},
        // NPU 4000: arch default is max_tiles=4 + optimization-level=3; user fully replaces compile params
        UserStageConfigParam{"4000", 4, 1, ""},
        UserStageConfigParam{"4000", 4, 2, "compute-layers-with-higher-precision=Sqrt,Power"},
        // NPU 5010: arch default is max_tiles=3; user overrides NPU_TILES and compile params
        UserStageConfigParam{"5010", 3, 1, ""},
        UserStageConfigParam{"5010", 3, 2, "compute-layers-with-higher-precision=Sqrt,Power"},
        // NPU 5020: arch default is max_tiles=3; user overrides NPU_TILES and compile params
        UserStageConfigParam{"5020", 3, 1, ""},
        UserStageConfigParam{"5020", 3, 2, "compute-layers-with-higher-precision=Sqrt,Power"},
        // AUTO_DETECT: arch default appends performance-hint-override=latency; user fully replaces
        UserStageConfigParam{"AUTO_DETECT", 4, 1, ""},
        UserStageConfigParam{"AUTO_DETECT", 4, 2, "compute-layers-with-higher-precision=Sqrt,Power"}),
    [](const ::testing::TestParamInfo<UserStageConfigParam>& info) {
        std::string name = info.param.arch;
        std::replace(name.begin(), name.end(), '_', 'x');
        name += "_tiles" + std::to_string(info.param.user_tiles);
        if (!info.param.user_compile_params.empty()) {
            name += "_with_compile_params";
        }
        return name;
    });

TEST_F(LLMCompiledModelFactoryOptionsTest, Arch2700SkipsNpuTilesInDefaultStageConfigs) {
    m_plugin = std::make_shared<ArchAwarePlugin>("2700", 2);
    const auto core = attach_mock_core_with_npu_device(m_plugin);

    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_LLM_SHARED_HEAD", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    const auto& head = require_call(recorder, "_lm_head");

    for (const auto* call : {&prefill, &generate, &head}) {
        expect_missing_prop(call->props, "NPU_TILES");
        expect_prop(call->props,
                    "NPU_COMPILATION_MODE_PARAMS",
                    "compute-layers-with-higher-precision=Sqrt,Power,ReduceMean,Add_RMSNorm");
    }
}
// avtual config for one of platform with embargo details.
TEST_F(LLMCompiledModelFactoryOptionsTest, ArchAutoDetectSkipsNpuTilesInDefaultStageConfigs) {
    m_plugin = std::make_shared<ArchAwarePlugin>("AUTO_DETECT", 4);
    const auto core = attach_mock_core_with_npu_device(m_plugin);

    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_LLM_SHARED_HEAD", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    const auto& head = require_call(recorder, "_lm_head");

    for (const auto* call : {&prefill, &generate, &head}) {
        expect_missing_prop(call->props, "NPU_TILES");
        expect_prop(call->props,
                    "NPU_COMPILATION_MODE_PARAMS",
                    "compute-layers-with-higher-precision=Sqrt,Power,ReduceMean,Add_RMSNorm");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, Arch4000AddsOptimizationLevelAndSetsNpuTiles) {
    m_plugin = std::make_shared<ArchAwarePlugin>("4000", 4);
    const auto core = attach_mock_core_with_npu_device(m_plugin);

    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_LLM_SHARED_HEAD", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    const auto& head = require_call(recorder, "_lm_head");

    for (const auto* call : {&prefill, &generate, &head}) {
        EXPECT_EQ(prop_i64(call->props, "NPU_TILES"), 4);
        expect_prop(call->props,
                    "NPU_COMPILATION_MODE_PARAMS",
                    "compute-layers-with-higher-precision=Sqrt,Power,ReduceMean,Add_RMSNorm optimization-level=3");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, ArchAtLeast6000UsesDefaultConfig) {
    m_plugin = std::make_shared<ArchAwarePlugin>("7000", 8);
    const auto core = attach_mock_core_with_npu_device(m_plugin);

    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(), {{"NPUW_LLM_SHARED_HEAD", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    const auto& head = require_call(recorder, "_lm_head");

    for (const auto* call : {&prefill, &generate, &head}) {
        expect_missing_prop(call->props, "NPU_TILES");
        expect_prop(call->props,
                    "NPU_COMPILATION_MODE_PARAMS",
                    "compute-layers-with-higher-precision=Sqrt,Power,ReduceMean,Add_RMSNorm");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, FastCompileGenerateHintKeepsCurrentGenerateDefaults) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(
        compiled = create_compiled_model(build_llm_model(),
                                         {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_GENERATE_HINT", "FAST_COMPILE"}},
                                         recorder));
    ASSERT_NE(compiled, nullptr);
    const auto& generate = require_call_containing(recorder, "_kv");
    expect_prop(generate.props, "NPUW_UNFOLD_IREQS", "YES");
    expect_prop(generate.props, "NPUW_DQ", "YES");
    expect_missing_prop(generate.props, "NPUW_SLICE_OUT");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MissingNpuBackendKeepsCurrentGenerateDefaults) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    m_plugin->set_core(core);
    ON_CALL(*core, get_property(testing::StrEq("NPU"), testing::StrEq(ov::available_devices.name()), testing::_))
        .WillByDefault([](const std::string&, const std::string&, const ov::AnyMap&) -> ov::Any {
            OPENVINO_THROW("No available backend");
        });

    ASSERT_NO_THROW(
        compiled = create_compiled_model(build_llm_model(),
                                         {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_GENERATE_HINT", "FAST_COMPILE"}},
                                         recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& generate = require_call_containing(recorder, "_kv");
    expect_prop(generate.props, "NPUW_UNFOLD_IREQS", "YES");
    expect_prop(generate.props, "NPUW_DQ", "YES");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, BestPerfGenerateHintForcesStandaloneGeneratePartitioning) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled =
                        create_compiled_model(build_llm_model(),
                                              {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_GENERATE_HINT", "BEST_PERF"}},
                                              recorder));
    ASSERT_NE(compiled, nullptr);
    const auto& generate = require_call_containing(recorder, "_kv");
    expect_prop(generate.props, "NPUW_ONLINE_PIPELINE", "NONE");
    expect_missing_prop(generate.props, "NPUW_SLICE_OUT");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, StaticAttentionHintsAvoidAttentionIsolationPipelineOverrides) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_PREFILL_ATTENTION_HINT", "STATIC"},
                                                      {"NPUW_LLM_GENERATE_ATTENTION_HINT", "STATIC"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);
    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    expect_missing_prop(prefill.props, "NPUW_ATTN");
    expect_missing_prop(generate.props, "NPUW_ATTN");
    // Static attention should leave partitioning defaults unchanged rather than forcing attention isolation.
    EXPECT_EQ(prefill.props.count("NPUW_ONLINE_PIPELINE"), 0u);
    EXPECT_EQ(generate.props.count("NPUW_ONLINE_PIPELINE"), 0u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, HfaAttentionHintsEnableAttentionIsolationSettings) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_PREFILL_ATTENTION_HINT", "HFA"},
                                                      {"NPUW_LLM_GENERATE_ATTENTION_HINT", "HFA"},
                                                      {"NPUW_ATTN_HFA_FUSED", "YES"},
                                                      {"NPUW_ATTN_DYN", "YES"},
                                                      {"NPUW_ATTN_NO_COPY", "YES"},
                                                      {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                                                      {"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);
    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    for (const auto* call : {&prefill, &generate}) {
        expect_prop(call->props, "NPUW_ATTN", "HFA");
        expect_prop(call->props, "NPUW_ONLINE_PIPELINE", "REP");
        expect_prop(call->props, "NPUW_ONLINE_ISOLATE", "ATTN");
        expect_prop(call->props, "NPUW_ONLINE_KEEP_BLOCK_SIZE", "4");
        expect_prop(call->props, "NPUW_UNFOLD_IREQS", "NO");
        expect_prop(call->props, "NPUW_ATTN_HFA_FUSED", "YES");
        expect_prop(call->props, "NPUW_ATTN_DYN", "YES");
        expect_prop(call->props, "NPUW_ATTN_NO_COPY", "YES");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeModelKeepsHostRoutedStageIntegration) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_moe_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_PREFILL_MOE_HINT", "HOST_ROUTED"},
                                                      {"NPUW_LLM_GENERATE_MOE_HINT", "HOST_ROUTED"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");

    for (const auto* call : {&prefill, &generate}) {
        expect_prop(call->props, "NPUW_ONLINE_PIPELINE", "REP");
        expect_prop(call->props, "NPUW_ONLINE_ISOLATE", "MOE");
        expect_prop(call->props, "NPUW_ONLINE_KEEP_BLOCK_SIZE", "4");
        expect_prop(call->props, "NPUW_UNFOLD_IREQS", "NO");
    }

    EXPECT_EQ(recorder.count_suffix("_prefill"), 1u);
    EXPECT_EQ(recorder.count_contains("_kv"), 1u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintCollapsesExpertsIntoMoeCompressedOp) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_qwen3_moe_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                                                      {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");

    for (const auto* call : {&prefill, &generate}) {
        EXPECT_EQ(count_nodes<ov::op::v0::Tile>(call->model), 0u) << "Expert Tile should be fused away";
        EXPECT_EQ(count_nodes<ov::op::v3::ScatterElementsUpdate>(call->model) +
                      count_nodes<ov::op::v12::ScatterElementsUpdate>(call->model),
                  0u)
            << "Expert routing scatter should be fused away";
        EXPECT_GE(count_moe_nodes(call->model), 1u) << "Expected at least one fused MOE(Compressed) op";
        // FUSED carries no per-expert partitioning hints: the block is already a single opaque op.
        expect_missing_prop(call->props, "NPUW_ONLINE_ISOLATE");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedPreservesRoutingSlices) {
    for (const auto& test :
         {std::pair{false, false}, std::pair{false, true}, std::pair{true, false}, std::pair{true, true}}) {
        const auto [two_gemm, reverse] = test;
        SCOPED_TRACE(std::string(two_gemm ? "two" : "three") + " reverse=" + std::to_string(reverse));
        auto model = two_gemm ? build_moe_llm_model() : build_qwen3_moe_llm_model();
        if (two_gemm) {
            make_interleaved_gpt_experts(model);
        }
        std::vector<std::shared_ptr<ov::op::v8::Slice>> slices;
        for (const auto& node : model->get_ops()) {
            if (node->get_friendly_name().find(".expert.router.scatter") == std::string::npos ||
                !(ov::is_type<ov::op::v3::ScatterElementsUpdate>(node) ||
                  ov::is_type<ov::op::v12::ScatterElementsUpdate>(node))) {
                continue;
            }
            const auto start = reverse ? ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1})
                                       : ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 0});
            ov::Output<ov::Node> stop;
            if (reverse) {
                stop =
                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {std::numeric_limits<int64_t>::min()});
            } else {
                stop = std::make_shared<ov::op::v3::ShapeOf>(node->input_value(1), ov::element::i32);
            }
            const auto step = reverse ? ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1})
                                      : ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 1});
            const auto axes = reverse ? ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1})
                                      : ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 1});
            auto slice = std::make_shared<ov::op::v8::Slice>(node->input_value(2), start, stop, step, axes);
            node->input(2).replace_source_output(slice);
            slices.push_back(slice);
        }
        ASSERT_FALSE(slices.empty());
        model->validate_nodes_and_infer_types();
        ASSERT_NO_THROW(ov::npuw::moe::apply_moe_fusion(model));

        size_t matched = 0;
        std::shared_ptr<ov::op::v1::StridedSlice> preserved;
        for (const auto& node : model->get_ops()) {
            const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(node);
            if (moe == nullptr) {
                continue;
            }
            const auto routing = ov::as_type_ptr<ov::op::v1::StridedSlice>(moe->input_value(1).get_node_shared_ptr());
            ASSERT_NE(routing, nullptr);
            const auto original = std::find_if(slices.begin(), slices.end(), [&](const auto& slice) {
                return slice->get_friendly_name() == routing->get_friendly_name();
            });
            ASSERT_NE(original, slices.end());
            EXPECT_EQ(routing->input_value(0), (*original)->input_value(0));
            if (!reverse) {
                EXPECT_EQ(routing->input_value(2), (*original)->input_value(2));
            }
            preserved = routing;
            ++matched;
        }
        ASSERT_EQ(matched, slices.size());
        ASSERT_NE(preserved, nullptr);

        auto scores = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2});
        ov::Output<ov::Node> stop = preserved->input_value(2);
        if (!reverse) {
            stop = std::make_shared<ov::op::v3::ShapeOf>(scores, ov::element::i32);
        }
        auto evaluate_slice =
            preserved->clone_with_new_inputs({scores, preserved->input_value(1), stop, preserved->input_value(3)});
        ov::Model evaluator(ov::OutputVector{evaluate_slice}, ov::ParameterVector{scores});
        ov::Tensor input(ov::element::f32, ov::Shape{1, 2});
        input.data<float>()[0] = 0.2f;
        input.data<float>()[1] = 0.8f;
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, ov::Shape{1, 2})};
        ASSERT_TRUE(evaluator.evaluate(outputs, {input}));
        EXPECT_EQ(outputs[0].get_shape(), ov::Shape({1, 2}));
        EXPECT_FLOAT_EQ(outputs[0].data<float>()[0], reverse ? 0.8f : 0.2f);
        EXPECT_FLOAT_EQ(outputs[0].data<float>()[1], reverse ? 0.2f : 0.8f);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedRejectsRoutingSliceWithDynamicAxes) {
    auto model = build_qwen3_moe_llm_model();
    auto axes = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1});
    bool updated = false;
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name().find(".expert.router.scatter") == std::string::npos ||
            !(ov::is_type<ov::op::v3::ScatterElementsUpdate>(node) ||
              ov::is_type<ov::op::v12::ScatterElementsUpdate>(node))) {
            continue;
        }
        auto slice = std::make_shared<ov::op::v8::Slice>(
            node->input_value(2),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {std::numeric_limits<int64_t>::max()}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
            axes);
        node->input(2).replace_source_output(slice);
        updated = true;
        break;
    }
    ASSERT_TRUE(updated);
    model->add_parameters({axes});
    model->validate_nodes_and_infer_types();
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::moe::apply_moe_fusion(model),
                                  ov::Exception,
                                  "cannot preserve routing Slice");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedRejectsNonzeroThreeGemmBias) {
    for (const auto& test : {std::pair<const char*, float>{".expert.gate_matmul", 0.0f},
                             {".expert.gate_matmul", 1.0f},
                             {".expert.up_matmul", 1.0f},
                             {".expert.down_matmul", 1.0f}}) {
        SCOPED_TRACE(std::string(test.first) + " bias=" + std::to_string(test.second));
        auto model = build_qwen3_moe_llm_model();
        lower_experts_to_compressed_gather_matmuls(model);
        size_t updated = 0;
        for (const auto& node : model->get_ops()) {
            const auto gather = ov::as_type_ptr<ov::op::internal::GatherMatmulCompressed>(node);
            if (gather == nullptr || gather->get_friendly_name().find(test.first) == std::string::npos) {
                continue;
            }
            gather->input(3).replace_source_output(
                ov::op::v0::Constant::create(gather->get_output_element_type(0), ov::Shape{1}, {test.second}));
            ++updated;
        }
        ASSERT_GT(updated, 0u);
        model->validate_nodes_and_infer_types();
        if (test.second == 0.0f) {
            ASSERT_NO_THROW(ov::npuw::moe::apply_moe_fusion(model));
            EXPECT_GT(count_nodes<ov::op::internal::MOECompressed>(model), 0u);
        } else {
            OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::moe::apply_moe_fusion(model), ov::Exception, "MoE hint FUSED");
            EXPECT_GT(count_nodes<ov::op::internal::GatherMatmulCompressed>(model), 0u);
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedRejectsUnexpectedThreeGemmRoutingLayout) {
    enum class Variant { Transpose, Unsqueeze, Reduction };
    for (const auto variant : {Variant::Transpose, Variant::Unsqueeze, Variant::Reduction}) {
        SCOPED_TRACE(static_cast<int>(variant));
        auto model = build_qwen3_moe_llm_model();
        lower_experts_to_compressed_gather_matmuls(model);
        size_t updated = 0;
        for (const auto& node : model->get_ops()) {
            if (variant == Variant::Reduction) {
                const auto reduce = ov::as_type_ptr<ov::op::v1::ReduceSum>(node);
                if (reduce != nullptr && reduce->get_friendly_name().find(".expert.reduced") != std::string::npos) {
                    reduce->input(1).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
                    ++updated;
                }
                continue;
            }
            const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(node);
            if (transpose == nullptr ||
                transpose->get_friendly_name().find(".expert.router.transpose") == std::string::npos) {
                continue;
            }
            if (variant == Variant::Transpose) {
                transpose->input(1).replace_source_output(
                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1}));
                ++updated;
            } else {
                for (const auto& input : transpose->output(0).get_target_inputs()) {
                    const auto unsqueeze = ov::as_type_ptr<ov::op::v0::Unsqueeze>(input.get_node()->shared_from_this());
                    if (unsqueeze != nullptr) {
                        unsqueeze->input(1).replace_source_output(
                            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}));
                        ++updated;
                    }
                }
            }
        }
        ASSERT_GT(updated, 0u);
        model->validate_nodes_and_infer_types();
        OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::moe::apply_moe_fusion(model), ov::Exception, "MoE hint FUSED");
        EXPECT_GT(count_nodes<ov::op::internal::GatherMatmulCompressed>(model), 0u);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintIsIndependentPerStage) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_qwen3_moe_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                                                      {"NPUW_LLM_GENERATE_MOE_HINT", "HOST_ROUTED"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");

    // PREFILL was fused: no decomposed expert scaffolding left.
    EXPECT_EQ(count_nodes<ov::op::v0::Tile>(prefill.model), 0u);
    EXPECT_GE(count_moe_nodes(prefill.model), 1u);
    expect_missing_prop(prefill.props, "NPUW_ONLINE_ISOLATE");

    // GENERATE stayed HOST_ROUTED: the decomposed block is untouched and isolated for the
    // online partitioner instead.
    EXPECT_GT(count_nodes<ov::op::v0::Tile>(generate.model), 0u);
    EXPECT_EQ(count_moe_nodes(generate.model), 0u);
    expect_prop(generate.props, "NPUW_ONLINE_ISOLATE", "MOE");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedSupportsGemma4ThreeGemmExperts) {
    auto model = ov::test::npuw::build_gemma4_moe_llm_test_model();

    ASSERT_NO_THROW(ov::npuw::moe::apply_moe_fusion(model));
    EXPECT_GT(count_nodes<ov::op::internal::MOECompressed>(model), 0u);
    EXPECT_EQ(count_nodes<ov::op::internal::GatherMatmulCompressed>(model), 0u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedRejectsMixedPrecisionGemma4Experts) {
    RecordingFactory recorder;
    EXPECT_THROW(create_compiled_model(build_mixed_precision_gemma4_moe_llm_model(),
                                       {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                        {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                                        {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                       recorder),
                 ov::Exception);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedSupportsBiasedTwoGemmExpertsInBothStages) {
    for (const bool gate_even : {true, false}) {
        SCOPED_TRACE(gate_even);
        auto model = build_moe_llm_model();
        make_interleaved_gpt_experts(model, gate_even);
        RecordingFactory recorder;
        std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
        ASSERT_NO_THROW(compiled = create_compiled_model(model,
                                                         {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                          {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                                                          {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                                         recorder));
        for (const char* hint : {"NPUW_LLM_PREFILL_MOE_HINT", "NPUW_LLM_GENERATE_MOE_HINT"}) {
            EXPECT_EQ(compiled->get_property(hint).as<MoEHint>(), MoEHint::FUSED);
        }
        const auto& prefill = require_call(recorder, "_prefill");
        const auto& generate = require_call_containing(recorder, "_kv");
        for (const auto* stage : {&prefill, &generate}) {
            size_t fused = 0;
            for (const auto& node : stage->model->get_ops()) {
                const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(node);
                if (!moe) {
                    continue;
                }
                EXPECT_EQ(moe->get_config().expert_type, ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP);
                EXPECT_EQ(moe->get_config().gate_idx, gate_even ? 0u : 1u);
                EXPECT_FLOAT_EQ(moe->get_config().expert_alpha, 7.0f);
                EXPECT_FLOAT_EQ(moe->get_config().expert_beta, 1.702f);
                ASSERT_EQ(moe->get_input_size(), 9u);
                for (const size_t index : {5u, 8u}) {
                    const auto bias = ov::util::get_constant_from_source(moe->input_value(index));
                    ASSERT_NE(bias, nullptr);
                    const auto values = bias->cast_vector<float>();
                    ASSERT_FALSE(values.empty());
                    const float expected = index == 5u ? 2.0f : -3.0f;
                    EXPECT_TRUE(std::all_of(values.begin(), values.end(), [expected](float value) {
                        return value == expected;
                    }));
                }
                ++fused;
            }
            EXPECT_GT(fused, 0u);
            EXPECT_EQ(count_nodes<ov::op::internal::GatherMatmulCompressed>(stage->model), 0u);
            expect_missing_prop(stage->props, "NPUW_ONLINE_ISOLATE");
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedRejectsUnsupportedTwoGemmActivation) {
    for (const auto& variant : {"offset", "bound", "slice"}) {
        SCOPED_TRACE(variant);
        auto model = build_moe_llm_model();
        make_interleaved_gpt_experts(model);
        size_t updated = 0;
        for (const auto& node : model->get_ops()) {
            const auto& name = node->get_friendly_name();
            if (std::string(variant) == "offset" && name.find(".expert.gate_add") != std::string::npos) {
                node->input(1).replace_source_output(
                    ov::op::v0::Constant::create(node->get_output_element_type(0), ov::Shape{1}, {0.0f}));
                ++updated;
            } else if (std::string(variant) == "bound" && name.find(".expert.minimum") != std::string::npos) {
                node->input(1).replace_source_output(
                    ov::op::v0::Constant::create(node->get_output_element_type(0), ov::Shape{1}, {19.0f}));
                ++updated;
            } else if (std::string(variant) == "slice" && name.find(".expert.slice_gate") != std::string::npos) {
                node->input(1).replace_source_output(ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {0}));
                ++updated;
            }
        }
        ASSERT_GT(updated, 0u);
        model->validate_nodes_and_infer_types();
        EXPECT_THROW(ov::npuw::moe::apply_moe_fusion(model), ov::Exception);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHandlesMixedTwoAndThreeGemmExperts) {
    using namespace ov::test::npuw;
    auto cfg = make_test_model_config();
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.moe_factory = [](size_t hidden, size_t intermediate, size_t experts, size_t topk, ov::element::Type precision) {
        const Qwen3MoEFFN qwen(hidden, intermediate, experts, topk, precision);
        const GPTOSSMoEFFN gpt(hidden, intermediate, experts, topk, precision);
        return FFNFn{[qwen, gpt](const ov::Output<ov::Node>& input, const std::string& name) {
            return name.find("layers.0.") != std::string::npos ? qwen(input, name) : gpt(input, name);
        }};
    };
    for (const bool unsupported_activation : {false, true}) {
        SCOPED_TRACE(unsupported_activation);
        auto model = ModelBuilder{}.build_llm(cfg);
        make_interleaved_gpt_experts(model);
        if (unsupported_activation) {
            size_t updated = 0;
            for (const auto& node : model->get_ops()) {
                if (node->get_friendly_name().find(".expert.swish") == std::string::npos ||
                    node->get_friendly_name().find("layers.0.") != std::string::npos) {
                    continue;
                }
                auto replacement = std::make_shared<ov::op::v0::Relu>(node->input_value(0));
                ov::replace_node(node, replacement);
                ++updated;
            }
            ASSERT_GT(updated, 0u);
            model->validate_nodes_and_infer_types();
        }
        if (unsupported_activation) {
            EXPECT_THROW(ov::npuw::moe::apply_moe_fusion(model), ov::Exception);
            EXPECT_GT(count_nodes<ov::op::internal::MOECompressed>(model), 0u);
        } else {
            ASSERT_NO_THROW(ov::npuw::moe::apply_moe_fusion(model));
            EXPECT_GE(count_nodes<ov::op::internal::MOECompressed>(model), 2u);
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, FusedHintIgnoresLegacyNamesOnDenseModels) {
    for (const char* name : {"dense.router", "dense.expert"}) {
        for (const char* stage_hint : {"NPUW_LLM_PREFILL_MOE_HINT", "NPUW_LLM_GENERATE_MOE_HINT"}) {
            SCOPED_TRACE(std::string(name) + " / " + stage_hint);
            auto model = build_llm_model();
            model->get_parameters()[0]->set_friendly_name(name);
            RecordingFactory recorder;
            ASSERT_NO_THROW(
                create_compiled_model(model, {{"NPUW_LLM_SHARED_HEAD", "NO"}, {stage_hint, "FUSED"}}, recorder));
            const auto& prefill = require_call(recorder, "_prefill");
            const auto& generate = require_call_containing(recorder, "_kv");
            EXPECT_EQ(count_moe_nodes(prefill.model), 0u);
            EXPECT_EQ(count_moe_nodes(generate.model), 0u);
            RecordingFactory baseline;
            ASSERT_NO_THROW(create_compiled_model(build_llm_model(),
                                                  {{"NPUW_LLM_SHARED_HEAD", "NO"}, {stage_hint, "FUSED"}},
                                                  baseline));
            const auto& baseline_generate = require_call_containing(baseline, "_kv");
            EXPECT_EQ(prop_string(generate.props, "NPUW_UNFOLD_IREQS"),
                      prop_string(baseline_generate.props, "NPUW_UNFOLD_IREQS"));
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintRejectsAccuracyCheck) {
    for (const auto& stage : {std::pair{"NPUW_LLM_PREFILL_MOE_HINT", "NPUW_LLM_PREFILL_CONFIG"},
                              std::pair{"NPUW_LLM_GENERATE_MOE_HINT", "NPUW_LLM_GENERATE_CONFIG"}}) {
        SCOPED_TRACE(stage.first);
        for (const auto& value :
             {ov::Any("YES"), ov::Any("ON"), ov::Any("TRUE"), ov::Any("yes"), ov::Any("1"), ov::Any(true)}) {
            RecordingFactory recorder;
            ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_ACC_CHECK", value}, {stage.first, "FUSED"}};
            OV_EXPECT_THROW_HAS_SUBSTRING(create_compiled_model(build_qwen3_moe_llm_model(), props, recorder),
                                          ov::Exception,
                                          "NPUW_ACC_CHECK is not supported with MoE hint FUSED");
            EXPECT_TRUE(recorder.calls().empty());
        }
        for (const auto& prefix : {std::string{}, std::string{"++"}}) {
            RecordingFactory recorder;
            ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"},
                             {stage.first, "FUSED"},
                             {prefix + stage.second, ov::AnyMap{{"NPUW_ACC_CHECK", "ON"}}}};
            OV_EXPECT_THROW_HAS_SUBSTRING(create_compiled_model(build_qwen3_moe_llm_model(), props, recorder),
                                          ov::Exception,
                                          "NPUW_ACC_CHECK is not supported with MoE hint FUSED");
            EXPECT_TRUE(recorder.calls().empty());
        }

        RecordingFactory recorder;
        ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"},
                         {"NPUW_ACC_CHECK", "YES"},
                         {stage.first, "FUSED"},
                         {std::string("++") + stage.second, ov::AnyMap{{"NPUW_ACC_CHECK", false}}}};

        ASSERT_NO_THROW(create_compiled_model(build_qwen3_moe_llm_model(), props, recorder));
        const auto& fused = std::string(stage.first) == "NPUW_LLM_PREFILL_MOE_HINT"
                                ? require_call(recorder, "_prefill")
                                : require_call_containing(recorder, "_kv");
        const auto& other = std::string(stage.first) == "NPUW_LLM_PREFILL_MOE_HINT"
                                ? require_call_containing(recorder, "_kv")
                                : require_call(recorder, "_prefill");
        EXPECT_FALSE(fused.props.at("NPUW_ACC_CHECK").as<bool>());
        expect_prop(other.props, "NPUW_ACC_CHECK", "YES");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintRejectsPartiallyLoweredBlocks) {
    auto model = build_qwen3_moe_llm_model_with_scalar_i4_zero_point();
    std::string error;
    try {
        ov::npuw::moe::apply_moe_fusion(model);
        FAIL() << "Expected FUSED MoE lowering to reject the residual compressed GatherMatmul.";
    } catch (const ov::Exception& ex) {
        error = ex.what();
    }

    EXPECT_NE(error.find("residual GatherMatmulCompressed"), std::string::npos) << error;
    EXPECT_GE(count_nodes<ov::op::internal::MOECompressed>(model), 1u);
    EXPECT_GT(count_nodes<ov::op::internal::GatherMatmulCompressed>(model), 0u);

    RecordingFactory recorder;
    OV_EXPECT_THROW_HAS_SUBSTRING(
        create_compiled_model(build_qwen3_moe_llm_model_with_scalar_i4_zero_point(),
                              {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                              recorder),
        ov::Exception,
        "MoE hint FUSED");
    EXPECT_TRUE(recorder.calls().empty());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, CacheRopeEnabledRoundsTripThroughCompiledModel) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_CACHE_ROPE", "YES"},
                                                      {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                                                      {"NPUW_LLM_GENERATE_PYRAMID", "NO"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_TRUE(compiled->get_property("NPUW_LLM_CACHE_ROPE").as<bool>());
    EXPECT_NE(recorder.find_suffix("_prefill"), nullptr);
    EXPECT_EQ(recorder.count_contains("_kv"), 1u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, CacheRopeDisabledRoundsTripThroughCompiledModel) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_CACHE_ROPE", "NO"},
                                                      {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                                                      {"NPUW_LLM_GENERATE_PYRAMID", "NO"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_FALSE(compiled->get_property("NPUW_LLM_CACHE_ROPE").as<bool>());
    EXPECT_NE(recorder.find_suffix("_prefill"), nullptr);
    EXPECT_EQ(recorder.count_contains("_kv"), 1u);
}

// RopeCache replaces Sin/Cos with a Gather-from-LUT. When enabled the prefill
// sub-model must have no Sin/Cos nodes left.
TEST_F(LLMCompiledModelFactoryOptionsTest, CacheRopeEnabledRemovesSinCosFromPrefill) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(
        compiled = create_compiled_model(
            build_llm_model(),
            {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_CACHE_ROPE", "YES"}, {"NPUW_LLM_MAX_PROMPT_LEN", "2048"}},
            recorder));
    ASSERT_NE(compiled, nullptr);

    const auto* prefill = recorder.find_suffix("_prefill");
    ASSERT_NE(prefill, nullptr);

    const auto& ops = prefill->model->get_ops();
    auto sin_count = std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<ov::op::v0::Sin>(op);
    });
    auto cos_count = std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<ov::op::v0::Cos>(op);
    });
    EXPECT_EQ(sin_count, 0) << "RopeCache should have replaced all Sin nodes in the prefill model";
    EXPECT_EQ(cos_count, 0) << "RopeCache should have replaced all Cos nodes in the prefill model";
}

// When rope caching is disabled the prefill model must still contain Sin/Cos
// (i.e. the RoPE pattern is present but untransformed).
TEST_F(LLMCompiledModelFactoryOptionsTest, CacheRopeDisabledKeepsSinCosInPrefill) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(
        compiled = create_compiled_model(
            build_llm_model(),
            {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_CACHE_ROPE", "NO"}, {"NPUW_LLM_MAX_PROMPT_LEN", "2048"}},
            recorder));
    ASSERT_NE(compiled, nullptr);

    const auto* prefill = recorder.find_suffix("_prefill");
    ASSERT_NE(prefill, nullptr);

    const auto& ops = prefill->model->get_ops();
    auto sin_count = std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<ov::op::v0::Sin>(op);
    });
    auto cos_count = std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<ov::op::v0::Cos>(op);
    });
    EXPECT_GT(sin_count, 0) << "Sin nodes must remain when rope caching is disabled";
    EXPECT_GT(cos_count, 0) << "Cos nodes must remain when rope caching is disabled";
}

TEST_F(LLMCompiledModelFactoryOptionsTest, WhisperOptionCompilesSyntheticDecoderModel) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_whisper_decoder_model(),
                                                     {{"NPUW_WHISPER", "YES"}, {"NPUW_WHISPER_EOS_TOKEN", "42"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_GE(recorder.calls().size(), 2u);
    EXPECT_NE(recorder.find_suffix("_prefill"), nullptr);
    EXPECT_EQ(recorder.count_contains("_kv"), 1u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, WhisperOptionOptimizesSelfAndCrossAttentionValueTensors) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_whisper_decoder_model(),
                                                     {{"NPUW_WHISPER", "YES"}, {"NPUW_WHISPER_EOS_TOKEN", "42"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto* prefill = recorder.find_suffix("_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    ASSERT_NE(prefill, nullptr);

    EXPECT_TRUE(has_transposed_value_matmul(prefill->model, "self_attn"));
    EXPECT_TRUE(has_transposed_value_matmul(prefill->model, "encoder_attn"));
    EXPECT_TRUE(has_transposed_value_matmul(generate.model, "self_attn"));
    EXPECT_TRUE(has_transposed_value_matmul(generate.model, "encoder_attn"));

    const auto whisper_config = ov::test::npuw::make_test_model_config<ov::test::npuw::WhisperConfig>();
    const auto& decoder_value = generate.model->input("past_key_values.0.decoder.value");
    const auto& decoder_value_shape = decoder_value.get_shape();
    ASSERT_EQ(decoder_value_shape.size(), 4u);
    EXPECT_EQ(decoder_value_shape[2], whisper_config.head_dim);

    const auto& encoder_value = generate.model->input("past_key_values.0.encoder.value");
    const auto& encoder_value_shape = encoder_value.get_shape();
    ASSERT_EQ(encoder_value_shape.size(), 4u);
    EXPECT_EQ(encoder_value_shape[2], whisper_config.head_dim);
    EXPECT_EQ(encoder_value_shape[3], whisper_config.get_encoder_seq_len());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, WhisperNonInt8PreservesFoldAndFuncallStageOptions) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
    auto model = build_whisper_decoder_model();
    model->set_rt_info("int4", "nncf", "weight_compression", "mode");

    ASSERT_NO_THROW(compiled = create_compiled_model(model,
                                                     {{"NPUW_WHISPER", "YES"},
                                                      {"NPUW_WHISPER_EOS_TOKEN", "42"},
                                                      {"NPUW_FOLD", "YES"},
                                                      {"NPUW_FUNCALL_FOR_ALL", "YES"},
                                                      {"NPUW_WEIGHTS_BANK", "whisper-shared"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    expect_prop(prefill.props, "NPUW_FOLD", "YES");
    expect_prop(prefill.props, "NPUW_FUNCALL_FOR_ALL", "YES");
    expect_prop(prefill.props, "NPUW_WEIGHTS_BANK", "whisper-shared");
    expect_prop(generate.props, "NPUW_FOLD", "YES");
    expect_prop(generate.props, "NPUW_FUNCALL_FOR_ALL", "YES");
    expect_prop(generate.props, "NPUW_WEIGHTS_BANK", "whisper-shared");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, WhisperInt8DisablesWsStageOptions) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
    auto model = build_whisper_decoder_model();
    model->set_rt_info("int8", "nncf", "weight_compression", "mode");

    ASSERT_NO_THROW(compiled = create_compiled_model(model,
                                                     {{"NPUW_WHISPER", "YES"},
                                                      {"NPUW_WHISPER_EOS_TOKEN", "42"},
                                                      {"NPUW_FOLD", "YES"},
                                                      {"NPUW_FOLD_ONLY", "YES"},
                                                      {"NPUW_FUNCALL_FOR_ALL", "YES"},
                                                      {"NPUW_CWAI", "YES"},
                                                      {"NPUW_WEIGHTS_BANK", "whisper-shared"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");
    for (const auto* call : {&prefill, &generate}) {
        expect_missing_prop(call->props, "NPUW_FOLD");
        expect_missing_prop(call->props, "NPUW_FOLD_ONLY");
        expect_missing_prop(call->props, "NPUW_FUNCALL_FOR_ALL");
        expect_missing_prop(call->props, "NPUW_CWAI");
        expect_prop(call->props, "NPUW_WEIGHTS_BANK", "whisper-shared");
    }
}

// u8 asymmetric weights with a per-channel zero point and scale, as in an INT4 IR.
// The dequantization runs in the scale precision and is converted to f32 if the scale is not f32.
struct U8AsymWeights {
    std::shared_ptr<ov::op::v0::Constant> weight;
    std::shared_ptr<ov::op::v0::Constant> zero_point;
    std::shared_ptr<ov::op::v0::Constant> scale;

    U8AsymWeights(const ov::Shape& shape, float scale_value, const ov::element::Type& scale_type = ov::element::f32) {
        const ov::Shape channel_shape{shape[0], 1};
        weight = ov::op::v0::Constant::create(ov::element::u8, shape, std::vector<uint8_t>(ov::shape_size(shape), 200));
        zero_point = ov::op::v0::Constant::create(ov::element::u8, channel_shape, std::vector<uint8_t>(shape[0], 128));
        scale = ov::op::v0::Constant::create(scale_type, channel_shape, std::vector<float>(shape[0], scale_value));
    }

    // A new dequantization of these constants, as each reader has in a real IR.
    ov::Output<ov::Node> dequantize() const {
        const auto type = scale->get_element_type();
        auto weight_converted = std::make_shared<ov::op::v0::Convert>(weight, type);
        auto zero_point_converted = std::make_shared<ov::op::v0::Convert>(zero_point, type);
        ov::mark_as_decompression(weight_converted);
        ov::mark_as_decompression(zero_point_converted);
        auto shifted = std::make_shared<ov::op::v1::Subtract>(weight_converted, zero_point_converted);
        ov::Output<ov::Node> scaled = std::make_shared<ov::op::v1::Multiply>(shifted, scale);
        if (type != ov::element::f32) {
            scaled = std::make_shared<ov::op::v0::Convert>(scaled, ov::element::f32);
        }
        return scaled;
    }
};

std::shared_ptr<ov::Node> find_lm_head_matmul(const std::shared_ptr<ov::Model>& model, const std::string& head_name) {
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::MatMul>(node) && node->get_friendly_name() == head_name + "/MatMul") {
            return node;
        }
    }
    return nullptr;
}

// Makes the embedding and the LM head of a synthetic model read one u8 asymmetric vocabulary, as in
// an INT4 model with tied weights.
void share_u8_asym_vocabulary(const std::shared_ptr<ov::Model>& model,
                              const std::string& embedding_weight_name,
                              const std::string& head_name) {
    std::shared_ptr<ov::Node> embedding_weight;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name() == embedding_weight_name) {
            embedding_weight = node;
        }
    }
    const auto head = find_lm_head_matmul(model, head_name);
    ASSERT_NE(embedding_weight, nullptr);
    ASSERT_NE(head, nullptr);
    const auto vocab_shape = embedding_weight->get_output_shape(0);
    ASSERT_EQ(head->get_input_shape(1), vocab_shape);

    const U8AsymWeights vocabulary(vocab_shape, 0.01f);
    for (const auto& reader : embedding_weight->output(0).get_target_inputs()) {
        reader.replace_source_output(vocabulary.dequantize());
    }
    head->input(1).replace_source_output(vocabulary.dequantize());
}

// Gives the LM head of a synthetic model its own u8 asymmetric weights, as in an INT4 model with untied
// weights. The embedding is not changed.
void make_untied_u8_asym_head(const std::shared_ptr<ov::Model>& model,
                              const std::string& head_name,
                              float scale,
                              const ov::element::Type& scale_type) {
    const auto head = find_lm_head_matmul(model, head_name);
    ASSERT_NE(head, nullptr);
    head->input(1).replace_source_output(U8AsymWeights(head->get_input_shape(1), scale, scale_type).dequantize());
}

std::size_t count_sub128_shifts(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ordered_ops();
    return std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return op->get_rt_info().count(ov::npuw::NPUW_SUB128_SHIFT_RT_INFO) > 0;
    });
}

struct Sub128Shifts {
    std::size_t prefill = 0;
    std::size_t generate = 0;
    std::size_t lm_head = 0;
    std::size_t generate_models = 0;
    std::size_t lm_head_models = 0;
};

class LLMCompiledModelSharedVocabularyTest : public LLMCompiledModelFactoryOptionsTest {
protected:
    // Compiles the model with a shared u8 asymmetric vocabulary and counts the Sub128 shifts in each stage.
    Sub128Shifts compile_with_shared_vocabulary(const std::shared_ptr<ov::Model>& model,
                                                const std::string& embedding_weight_name,
                                                const std::string& head_name,
                                                ov::AnyMap props) {
        share_u8_asym_vocabulary(model, embedding_weight_name, head_name);
        bool shared = false;
        ov::npuw::DetectVocabSharing(shared).run_on_model(model->clone());
        EXPECT_TRUE(shared) << "The test model must have a shared u8 asymmetric vocabulary";
        return compile_and_count_shifts(model, props);
    }

    // Compiles the model and counts the Sub128 shifts in each stage.
    Sub128Shifts compile_and_count_shifts(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& props) {
        RecordingFactory recorder;
        std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
        EXPECT_NO_THROW(compiled = create_compiled_model(model, props, recorder));
        EXPECT_NE(compiled, nullptr);
        Sub128Shifts shifts;
        for (const auto& call : recorder.calls()) {
            const auto count = count_sub128_shifts(call.model);
            const auto& name = call.model->get_friendly_name();
            if (name.find("_prefill") != std::string::npos) {
                shifts.prefill += count;
            } else if (name.find("_kv") != std::string::npos) {
                shifts.generate += count;
                ++shifts.generate_models;
            } else if (name.find("_lm_head") != std::string::npos) {
                shifts.lm_head += count;
                ++shifts.lm_head_models;
            }
        }
        return shifts;
    }

    Sub128Shifts compile_whisper(const ov::AnyMap& extra_props) {
        ov::AnyMap props = {{"NPUW_WHISPER", "YES"}, {"NPUW_WHISPER_EOS_TOKEN", "42"}};
        props.insert(extra_props.begin(), extra_props.end());
        return compile_with_shared_vocabulary(build_whisper_decoder_model(),
                                              "model.decoder.embed_tokens.weight",
                                              "proj_out",
                                              props);
    }

    Sub128Shifts compile_llm(const ov::AnyMap& extra_props) {
        ov::AnyMap props = {{"NPUW_LLM_SHARED_HEAD", "YES"}};
        props.insert(extra_props.begin(), extra_props.end());
        return compile_with_shared_vocabulary(build_llm_model(), "model.embed_tokens.weight", "lm_head", props);
    }
};

// GenAI compiles Whisper on NPU this way by default: the vocabulary is not a closure.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedWithoutFunctions) {
    const auto shifts = compile_whisper({{"NPUW_FOLD", "NO"}, {"NPUW_FUNCALL_FOR_ALL", "NO"}});
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

// Whisper has no separate LM head model, so the vocabulary is not shared even with functions.
TEST_F(LLMCompiledModelSharedVocabularyTest, WhisperDoesNotUseSharedVocabularyWithFunctions) {
    const auto shifts = compile_whisper({{"NPUW_FOLD", "YES"}, {"NPUW_FUNCALL_FOR_ALL", "YES"}});
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

// With the default stage configs the vocabulary is a closure. The LM head model and the embedding Gather in
// the prefill and generate models are all shifted, so that they share one i8 table.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsShiftedInAllStagesWithDefaultConfigs) {
    const auto shifts = compile_llm({});
    EXPECT_EQ(shifts.lm_head, 2u);
    EXPECT_EQ(shifts.prefill, 2u);
    EXPECT_EQ(shifts.generate_models, 1u);
    EXPECT_EQ(shifts.generate, 2u);
}

// Every generate model variant reads the vocabulary, so each of them is shifted.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsShiftedInEveryGenerateVariant) {
    const auto shifts = compile_llm({{"NPUW_LLM_GENERATE_PYRAMID", "YES"},
                                     {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                                     {"NPUW_LLM_MIN_RESPONSE_LEN", "128"}});
    EXPECT_EQ(shifts.lm_head, 2u);
    EXPECT_EQ(shifts.prefill, 2u);
    EXPECT_GT(shifts.generate_models, 1u);
    EXPECT_EQ(shifts.generate, 2u * shifts.generate_models);
}

// NPUW_CWAI is used only without NPUW_FOLD and does not run Partitioner::optimize(), which resolves the shifts.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedWithCwaiInsteadOfFold) {
    const auto shifts = compile_llm({{"NPUW_FOLD", "NO"}, {"NPUW_CWAI", "YES"}, {"NPUW_FUNCALL_FOR_ALL", "YES"}});
    EXPECT_EQ(shifts.lm_head, 0u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

// Without the separate LM head model the embedding and the LM head are in one model, where the quantized
// host gather can skip ConvertDQVocab. An explicit NPUW_LLM_VOCAB_ASYM_SHARED=YES does not change this.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedWithoutSharedHead) {
    for (const auto* explicit_value : {"", "YES"}) {
        ov::AnyMap props = {{"NPUW_LLM_SHARED_HEAD", "NO"}};
        if (*explicit_value) {
            props["NPUW_LLM_VOCAB_ASYM_SHARED"] = explicit_value;
        }
        const auto shifts =
            compile_with_shared_vocabulary(build_llm_model(), "model.embed_tokens.weight", "lm_head", props);
        EXPECT_EQ(shifts.lm_head, 0u);
        EXPECT_EQ(shifts.prefill, 0u);
        EXPECT_EQ(shifts.generate, 0u);
    }
}

// The LM head is still a weights-as-inputs closure, only the embedding is not shared.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedIfOneStageHasNoFunctions) {
    const auto shifts = compile_llm({{"++NPUW_LLM_GENERATE_CONFIG", ov::AnyMap{{"NPUW_FUNCALL_FOR_ALL", "NO"}}}});
    EXPECT_EQ(shifts.lm_head, 2u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedWithoutHostGather) {
    const auto shifts = compile_llm({{"NPUW_HOST_GATHER", "NO"}});
    EXPECT_EQ(shifts.lm_head, 0u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedWithOldCompiler) {
    m_plugin = std::make_shared<ArchAwarePlugin>("5020", 1, ONEAPI_MAKE_VERSION(8, 2));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({});
    EXPECT_EQ(shifts.lm_head, 0u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsUsedWithNewCompiler) {
    m_plugin = std::make_shared<ArchAwarePlugin>("5020", 1, ONEAPI_MAKE_VERSION(8, 5));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({});
    EXPECT_EQ(shifts.lm_head, 2u);
}

// NPU37XX (MTL) lowers the asymmetric weights-as-inputs LM head to SHAVE-only DynamicDequantize even with a
// new compiler, so the LM head weights-as-inputs is off there.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedOnNpu37xxEvenWithNewCompiler) {
    m_plugin = std::make_shared<ArchAwarePlugin>("3720", 1, ONEAPI_MAKE_VERSION(8, 6));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({});
    EXPECT_EQ(shifts.lm_head, 0u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

// An explicit NPUW_LLM_VOCAB_ASYM_SHARED=YES does not skip the compiler and platform checks.
TEST_F(LLMCompiledModelSharedVocabularyTest, ExplicitSharedVocabularyIsNotUsedWithOldCompilerOrOnNpu37xx) {
    for (const auto& [platform, compiler] :
         {std::pair{"5020", ONEAPI_MAKE_VERSION(8, 2)}, std::pair{"3720", ONEAPI_MAKE_VERSION(8, 6)}}) {
        m_plugin = std::make_shared<ArchAwarePlugin>(platform, 1, compiler);
        const auto core = attach_mock_core_with_npu_device(m_plugin);
        const auto shifts = compile_llm({{"NPUW_LLM_VOCAB_ASYM_SHARED", "YES"}});
        EXPECT_EQ(shifts.lm_head, 0u) << platform;
        EXPECT_EQ(shifts.prefill, 0u) << platform;
        EXPECT_EQ(shifts.generate, 0u) << platform;
    }
}

// The compiler that matters is the one of the final LM head config, not the top-level one: the plugin
// compiler is new (8.5), the driver compiler is old (8.2).
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedIfHeadOverridesCompilerWithOldOne) {
    m_plugin = std::make_shared<ArchAwarePlugin>(
        "5020",
        1,
        ONEAPI_MAKE_VERSION(8, 5),
        std::map<std::string, int64_t>{{"PLUGIN", ONEAPI_MAKE_VERSION(8, 5)}, {"DRIVER", ONEAPI_MAKE_VERSION(8, 2)}});
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({{"NPU_COMPILER_TYPE", "PLUGIN"},
                                     {"++NPUW_LLM_SHARED_HEAD_CONFIG", ov::AnyMap{{"NPU_COMPILER_TYPE", "DRIVER"}}}});
    EXPECT_EQ(shifts.lm_head, 0u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsUsedIfHeadOverridesCompilerWithNewOne) {
    m_plugin = std::make_shared<ArchAwarePlugin>(
        "5020",
        1,
        ONEAPI_MAKE_VERSION(8, 2),
        std::map<std::string, int64_t>{{"PLUGIN", ONEAPI_MAKE_VERSION(8, 5)}, {"DRIVER", ONEAPI_MAKE_VERSION(8, 2)}});
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({{"NPU_COMPILER_TYPE", "DRIVER"},
                                     {"++NPUW_LLM_SHARED_HEAD_CONFIG", ov::AnyMap{{"NPU_COMPILER_TYPE", "PLUGIN"}}}});
    EXPECT_EQ(shifts.lm_head, 2u);
}

TEST_F(LLMCompiledModelSharedVocabularyTest, SharedHeadModelIsNotShiftedIfHeadHasNoFunctions) {
    const auto shifts = compile_llm({{"++NPUW_LLM_SHARED_HEAD_CONFIG", ov::AnyMap{{"NPUW_FUNCALL_FOR_ALL", "NO"}}}});
    EXPECT_EQ(shifts.lm_head, 0u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

// Where the vocabulary closure options are set: for all stages or in the config of one stage.
enum class VocabOptionScope { AllStages, Prefill, Generate, LmHead };

struct VocabGateOptions {
    bool shared_head;  // NPUW_LLM_SHARED_HEAD
    VocabOptionScope scope;
    bool fold;
    bool funcall_for_all;
    bool host_gather;
    bool explicit_shared;  // NPUW_LLM_VOCAB_ASYM_SHARED=YES set by the user
};

using VocabGateParam = std::tuple<bool, VocabOptionScope, bool, bool, bool, bool>;

class LLMCompiledModelVocabGateOptionsTest : public LLMCompiledModelSharedVocabularyTest,
                                             public ::testing::WithParamInterface<VocabGateParam> {
protected:
    static VocabGateOptions options(const VocabGateParam& param) {
        return {std::get<0>(param),
                std::get<1>(param),
                std::get<2>(param),
                std::get<3>(param),
                std::get<4>(param),
                std::get<5>(param)};
    }

public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<VocabGateParam>& info) {
        const auto opts = options(info.param);
        static const std::map<VocabOptionScope, std::string> scope_names = {{VocabOptionScope::AllStages, "AllStages"},
                                                                            {VocabOptionScope::Prefill, "Prefill"},
                                                                            {VocabOptionScope::Generate, "Generate"},
                                                                            {VocabOptionScope::LmHead, "LmHead"}};
        const auto yes_no = [](bool value) {
            return value ? "YES" : "NO";
        };
        std::ostringstream name;
        name << "SharedHead" << yes_no(opts.shared_head) << "_" << scope_names.at(opts.scope) << "_Fold"
             << yes_no(opts.fold) << "_FuncallForAll" << yes_no(opts.funcall_for_all) << "_HostGather"
             << yes_no(opts.host_gather) << (opts.explicit_shared ? "_ExplicitShared" : "");
        return name.str();
    }
};

// The vocabulary is shared only with a separate LM head model (NPUW_LLM_SHARED_HEAD) and only if it is a
// closure in every stage: NPUW_FOLD, NPUW_FUNCALL_FOR_ALL and NPUW_HOST_GATHER in the prefill, generate and
// LM head configs. Any of them turned off, for all stages or in one stage config, keeps the Sub128 shifts out
// of the prefill and generate models, also with an explicit NPUW_LLM_VOCAB_ASYM_SHARED=YES. The LM head is
// not part of this all-or-none rule: it is shifted (weights-as-inputs) whenever its own config allows it.
TEST_P(LLMCompiledModelVocabGateOptionsTest, ShiftsEmbeddingInAllStagesOrNone) {
    const auto opts = options(GetParam());
    const auto yes_no = [](bool value) {
        return value ? "YES" : "NO";
    };
    const ov::AnyMap closure_options = {{"NPUW_FOLD", yes_no(opts.fold)},
                                        {"NPUW_FUNCALL_FOR_ALL", yes_no(opts.funcall_for_all)},
                                        {"NPUW_HOST_GATHER", yes_no(opts.host_gather)}};
    ov::AnyMap props = {{"NPUW_LLM_SHARED_HEAD", yes_no(opts.shared_head)}};
    switch (opts.scope) {
    case VocabOptionScope::AllStages:
        props.insert(closure_options.begin(), closure_options.end());
        break;
    case VocabOptionScope::Prefill:
        props["++NPUW_LLM_PREFILL_CONFIG"] = closure_options;
        break;
    case VocabOptionScope::Generate:
        props["++NPUW_LLM_GENERATE_CONFIG"] = closure_options;
        break;
    case VocabOptionScope::LmHead:
        props["++NPUW_LLM_SHARED_HEAD_CONFIG"] = closure_options;
        break;
    }
    if (opts.explicit_shared) {
        props["NPUW_LLM_VOCAB_ASYM_SHARED"] = "YES";
    }

    // compile_llm() always sets NPUW_LLM_SHARED_HEAD=YES, so the model is compiled directly.
    const auto shifts =
        compile_with_shared_vocabulary(build_llm_model(), "model.embed_tokens.weight", "lm_head", props);

    ASSERT_EQ(shifts.lm_head_models, opts.shared_head ? 1u : 0u);
    ASSERT_GE(shifts.generate_models, 1u);
    const bool closure = opts.fold && opts.funcall_for_all && opts.host_gather;
    const bool head_closure =
        closure || opts.scope == VocabOptionScope::Prefill || opts.scope == VocabOptionScope::Generate;
    EXPECT_EQ(shifts.lm_head, opts.shared_head && head_closure ? 2u : 0u);
    if (opts.shared_head && closure) {
        EXPECT_EQ(shifts.prefill, 2u);
        EXPECT_EQ(shifts.generate, 2u * shifts.generate_models);
    } else {
        EXPECT_EQ(shifts.prefill, 0u);
        EXPECT_EQ(shifts.generate, 0u);
    }
}

INSTANTIATE_TEST_SUITE_P(StagesAndOptions,
                         LLMCompiledModelVocabGateOptionsTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Values(VocabOptionScope::AllStages,
                                                              VocabOptionScope::Prefill,
                                                              VocabOptionScope::Generate,
                                                              VocabOptionScope::LmHead),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool()),
                         LLMCompiledModelVocabGateOptionsTest::getTestCaseName);

class LLMCompiledModelUntiedHeadWaiTest : public LLMCompiledModelSharedVocabularyTest {
protected:
    Sub128Shifts compile_untied(const ov::AnyMap& extra_props,
                                float scale = 0.01f,
                                const ov::element::Type& scale_type = ov::element::f16) {
        auto model = build_llm_model();
        make_untied_u8_asym_head(model, "lm_head", scale, scale_type);
        ov::AnyMap props = {{"NPUW_LLM_SHARED_HEAD", "YES"}};
        for (const auto& [key, value] : extra_props) {
            props[key] = value;
        }
        return compile_and_count_shifts(model, props);
    }
};

// EISW-246388: only the LM head model is shifted, the prefill and generate models keep their embedding.
TEST_F(LLMCompiledModelUntiedHeadWaiTest, OnlyLmHeadIsShifted) {
    const auto shifts = compile_untied({});
    EXPECT_EQ(shifts.lm_head, 2u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

TEST_F(LLMCompiledModelUntiedHeadWaiTest, NotShiftedWithSubnormalScale) {
    EXPECT_EQ(compile_untied({}, 1e-6f).lm_head, 0u);
}

// Only an f16 scale is checked for subnormals: the same value in an f32 scale keeps the shift.
TEST_F(LLMCompiledModelUntiedHeadWaiTest, F32ScaleIsNotCheckedForSubnormals) {
    EXPECT_EQ(compile_untied({}, 1e-6f, ov::element::f32).lm_head, 2u);
}

// The smallest normal f16 scale (2^-14) keeps the shift, the next smaller value is a subnormal.
TEST_F(LLMCompiledModelUntiedHeadWaiTest, SubnormalScaleBoundary) {
    EXPECT_EQ(compile_untied({}, 6.103515625e-05f).lm_head, 2u);
    EXPECT_EQ(compile_untied({}, static_cast<float>(ov::float16::from_bits(0x03ff))).lm_head, 0u);
}

TEST_F(LLMCompiledModelUntiedHeadWaiTest, NotShiftedWithoutHostGatherInHead) {
    EXPECT_EQ(compile_untied({{"++NPUW_LLM_SHARED_HEAD_CONFIG", ov::AnyMap{{"NPUW_HOST_GATHER", "NO"}}}}).lm_head, 0u);
}

TEST_F(LLMCompiledModelUntiedHeadWaiTest, NotShiftedOnNpu37xx) {
    m_plugin = std::make_shared<ArchAwarePlugin>("3720", 1, ONEAPI_MAKE_VERSION(8, 6));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    EXPECT_EQ(compile_untied({}).lm_head, 0u);
}

TEST_F(LLMCompiledModelUntiedHeadWaiTest, NotShiftedWithOldCompiler) {
    m_plugin = std::make_shared<ArchAwarePlugin>("5020", 1, ONEAPI_MAKE_VERSION(8, 2));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    EXPECT_EQ(compile_untied({}).lm_head, 0u);
}

// A tied vocabulary that is not shared: only the LM head is shifted, the embedding stays u8.
TEST_F(LLMCompiledModelUntiedHeadWaiTest, TiedVocabularyHeadIsShiftedAloneIfSharingIsOff) {
    const auto shifts = compile_llm({{"NPUW_LLM_VOCAB_ASYM_SHARED", "NO"}});
    EXPECT_EQ(shifts.lm_head, 2u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, WhisperPreparationAddsKvCacheInputsAndPresentOutputs) {
    auto model = build_whisper_decoder_model();
    ov::pass::StatefulToStateless().run_on_model(model);
    model = model->clone();

    const auto input_count_before = model->inputs().size();
    const auto output_count_before = model->outputs().size();

    EXPECT_TRUE(ov::npuw::util::PrepareWhisperKVCacheModel().run_on_model(model));
    auto prepared = model;

    EXPECT_GT(prepared->inputs().size(), input_count_before);
    EXPECT_EQ(prepared->outputs().size(), output_count_before);
    EXPECT_TRUE(has_input_name(prepared, "attention_mask"));
    EXPECT_TRUE(has_input_name(prepared, "cache_position"));
    EXPECT_TRUE(has_input_name(prepared, "past_key_values"));
    EXPECT_TRUE(has_output_name(prepared, "present"));
    EXPECT_EQ(prepared->input("input_ids").get_partial_shape()[1].get_length(), 1);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, WhisperPrefillPreparationAddsCrossAttentionMaskWithoutCachePosition) {
    auto model = build_whisper_decoder_model();
    ov::pass::StatefulToStateless().run_on_model(model);
    model = model->clone();

    EXPECT_TRUE(ov::npuw::util::PrepareWhisperPrefillModel(
                    128,
                    static_cast<uint32_t>(ov::test::npuw::WhisperConfig{}.max_source_positions),
                    false /*decompose_sdpa*/)
                    .run_on_model(model));
    auto prepared = model;

    EXPECT_TRUE(has_input_name(prepared, "attention_mask"));
    EXPECT_FALSE(has_input_name(prepared, "cache_position"));
    EXPECT_TRUE(has_output_name(prepared, "present"));
}

TEST_F(LLMCompiledModelFactoryOptionsTest, TextEmbedOptionCompilesEmbeddingDecoderModel) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_embedding_decoder_model(),
                                                     {{"NPUW_TEXT_EMBED", "YES"}, {"NPUW_LLM_SHARED_HEAD", "NO"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_GE(recorder.calls().size(), 1u);
    EXPECT_NE(recorder.find_suffix("_prefill"), nullptr);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, Gemma4MoEModelWithInputsEmbedsAndTokenTypeIdsCompilesWithChunkPrefill) {
    RecordingFactory recorder;
    auto model = ov::test::npuw::build_gemma4_moe_llm_test_model();
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(
        compiled = create_compiled_model(model,
                                         {{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "128"}},
                                         recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_NE(recorder.find_suffix("_prefill"), nullptr);
}

// is_encoder_embedding_model: a bidirectional encoder (BERT) embedding model has SDPA but no
// autoregressive KV-cache concat pattern, so it must be classified as an encoder. The
// autoregressive embedding decoder must NOT be classified as an encoder.
TEST_F(LLMCompiledModelFactoryOptionsTest, IsEncoderEmbeddingModelDistinguishesBertFromDecoder) {
    EXPECT_TRUE(ov::npuw::util::is_encoder_embedding_model(build_embedding_model()));
    EXPECT_FALSE(ov::npuw::util::is_encoder_embedding_model(build_embedding_decoder_model()));
}

// get_max_position_embeddings: the BERT test config uses a learned absolute position table of
// size 512; the helper must read it back from the position_embeddings Gather weight.
TEST_F(LLMCompiledModelFactoryOptionsTest, GetMaxPositionEmbeddingsReadsBertTableSize) {
    const auto max_pos = ov::npuw::util::get_max_position_embeddings(build_embedding_model());
    ASSERT_TRUE(max_pos.has_value());
    EXPECT_EQ(*max_pos, 512u);
}

// A bare embedding lookup: Gather(table[rows, hidden], indices, axis=0). `behind_convert` adds
// the Convert that a compressed weight leaves between the table and the Gather.
std::shared_ptr<ov::Model> build_embedding_lookup_model(const std::string& name, size_t rows, bool behind_convert) {
    constexpr size_t hidden = 4u;
    const std::vector<float> values(rows * hidden, 0.1f);

    auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    indices->set_friendly_name("input_ids");

    const auto weight_type = behind_convert ? ov::element::f16 : ov::element::f32;
    auto weight = ov::op::v0::Constant::create(weight_type, ov::Shape{rows, hidden}, values);
    weight->set_friendly_name(name + ".weight");

    std::shared_ptr<ov::Node> table = weight;
    if (behind_convert) {
        table = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32);
    }

    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, indices, axis);
    gather->set_friendly_name(name);

    return std::make_shared<ov::Model>(ov::OutputVector{gather->output(0)}, ov::ParameterVector{indices});
}

// A compressed position table sits behind the Convert that decompression leaves in place, so the
// table size has to be read through it rather than off the Gather's immediate input.
TEST_F(LLMCompiledModelFactoryOptionsTest, GetMaxPositionEmbeddingsReadsTableBehindConvert) {
    const auto model = build_embedding_lookup_model("embeddings.position_embeddings", 256u, true);
    const auto max_pos = ov::npuw::util::get_max_position_embeddings(model);
    ASSERT_TRUE(max_pos.has_value());
    EXPECT_EQ(*max_pos, 256u);
}

// What optimum leaves above the Gather for an int4 or nf4 table: the weight is dequantized in the
// compressed type and only then converted up, so there is a Convert on both sides of the
// Subtract/Multiply. Missing this leaves the prompt length unclamped and the model fails to
// compile on NPU with a position/token embedding broadcast mismatch.
TEST_F(LLMCompiledModelFactoryOptionsTest, GetMaxPositionEmbeddingsReadsCompressedTable) {
    constexpr size_t rows = 256u;
    constexpr size_t hidden = 4u;

    auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    auto weight =
        ov::op::v0::Constant::create(ov::element::u4, ov::Shape{rows, hidden}, std::vector<int32_t>(rows * hidden, 1));
    weight->set_friendly_name("embeddings.position_embeddings.weight");
    auto zero_point =
        ov::op::v0::Constant::create(ov::element::u4, ov::Shape{rows, hidden}, std::vector<int32_t>(rows * hidden, 0));
    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{rows, 1u}, std::vector<float>(rows, 0.1f));

    std::shared_ptr<ov::Node> table = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f16);
    table = std::make_shared<ov::op::v1::Subtract>(table,
                                                   std::make_shared<ov::op::v0::Convert>(zero_point, ov::element::f16));
    table = std::make_shared<ov::op::v1::Multiply>(table, scale);
    table = std::make_shared<ov::op::v0::Convert>(table, ov::element::f32);

    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, indices, axis);
    gather->set_friendly_name("embeddings.position_embeddings");
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{gather->output(0)}, ov::ParameterVector{indices});

    const auto max_pos = ov::npuw::util::get_max_position_embeddings(model);
    ASSERT_TRUE(max_pos.has_value());
    EXPECT_EQ(*max_pos, rows);
}

// The word and token-type tables are the same shape of lookup as the position table. Reading one
// of those by mistake would be worse than reading nothing: the token-type table has two rows and
// would clamp the sequence length to nothing at all.
TEST_F(LLMCompiledModelFactoryOptionsTest, GetMaxPositionEmbeddingsIgnoresOtherEmbeddingTables) {
    const auto words = build_embedding_lookup_model("embeddings.word_embeddings", 30522u, false);
    EXPECT_FALSE(ov::npuw::util::get_max_position_embeddings(words).has_value());

    const auto types = build_embedding_lookup_model("embeddings.token_type_embeddings", 2u, false);
    EXPECT_FALSE(ov::npuw::util::get_max_position_embeddings(types).has_value());
}

// A bidirectional encoder embedding model has no autoregressive generate step. It must compile
// the prefill (whole-sequence) model only and skip the generate/KV-cache variants entirely.
TEST_F(LLMCompiledModelFactoryOptionsTest, TextEmbedEncoderCompilesPrefillOnly) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_embedding_model(), {{"NPUW_TEXT_EMBED", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_NE(recorder.find_suffix("_prefill"), nullptr);
    // No generate variant should be produced for an encoder embedding model.
    EXPECT_EQ(recorder.count_suffix("_generate"), 0u);
}

// The default NPUW_LLM_MAX_PROMPT_LEN is sized for LLMs and can exceed a BERT encoder's
// max_position_embeddings (512). The encoder path must clamp the static sequence length to the
// position table size so the model compiles out of the box instead of failing with a
// position/token embedding shape mismatch.
TEST_F(LLMCompiledModelFactoryOptionsTest, TextEmbedEncoderClampsPromptLenToMaxPositionEmbeddings) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    // 1024 > BERT max_position_embeddings (512): must not throw, must clamp.
    ASSERT_NO_THROW(compiled = create_compiled_model(build_embedding_model(),
                                                     {{"NPUW_TEXT_EMBED", "YES"}, {"NPUW_LLM_MAX_PROMPT_LEN", "1024"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_NE(recorder.find_suffix("_prefill"), nullptr);

    // The clamped length is what got compiled, so it has to be what the property reports. GenAI
    // reads this back to decide how long a prompt it may submit.
    EXPECT_EQ(compiled->get_property("NPUW_LLM_MAX_PROMPT_LEN").as<uint32_t>(), 512u);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, ImportRejectsExcessiveSerializationVersionLengthBeforeAllocation) {
    const auto header = make_llm_header(std::numeric_limits<std::size_t>::max(), NPUW_SERIALIZATION_VERSION);
    std::istringstream stream(header);

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::LLMCompiledModel::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "the maximum is 64");
}

TEST_F(LLMCompiledModelFactoryOptionsTest, ImportReportsVersionMismatchForDifferentVersionLength) {
    const auto header = make_llm_header(3u, "0.3");
    std::istringstream stream(header);

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::LLMCompiledModel::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "NPUW serialized by version 0.3");
}

}  // namespace
