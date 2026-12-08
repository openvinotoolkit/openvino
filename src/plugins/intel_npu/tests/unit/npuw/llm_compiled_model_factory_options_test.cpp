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

#include "common_test_utils/test_assertions.hpp"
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
#include "openvino/op/clamp.hpp"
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
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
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

void expect_gptoss_fused_attributes(const std::shared_ptr<ov::Model>& model, size_t gate_idx) {
    size_t count = 0;
    for (const auto& node : model->get_ops()) {
        const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(node);
        if (!moe) {
            continue;
        }
        const auto& config = moe->get_config();
        EXPECT_EQ(config.expert_type, ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP);
        EXPECT_FLOAT_EQ(config.expert_alpha, 7.0f);
        EXPECT_FLOAT_EQ(config.expert_beta, 1.702f);
        EXPECT_EQ(config.gate_idx, gate_idx);
        ++count;
    }
    EXPECT_GT(count, 0u);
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

TEST(LLMMoEAutoRoutingTest, Npu6010PreservesFusedStageHints) {
    struct Case {
        bool fused_prefill;
        bool fused_generate;
        MoEHint expected_generate;
    };
    const auto plugin = std::make_shared<ArchAwarePlugin>("NPU6010", 3, (8 << 16) | 3);
    const auto core = attach_mock_core_with_npu_device(plugin);
    for (const auto& test : {Case{true, false, MoEHint::DEVICE_ROUTED},
                             Case{false, true, MoEHint::FUSED},
                             Case{true, true, MoEHint::FUSED}}) {
        SCOPED_TRACE(test.fused_prefill);
        SCOPED_TRACE(test.fused_generate);
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_SHARED_HEAD", "NO"}};
        if (test.fused_prefill) {
            props["NPUW_LLM_PREFILL_MOE_HINT"] = "FUSED";
        }
        if (test.fused_generate) {
            props["NPUW_LLM_GENERATE_MOE_HINT"] = "FUSED";
        }
        RecordingFactory recorder;
        ov::npuw::LLMCompiledModel compiled(ov::test::npuw::build_qwen3_moe_llm_test_model(),
                                            plugin,
                                            props,
                                            recorder.make_factory());
        const auto* prefill = recorder.find_suffix("_prefill");
        const auto* generate = recorder.find_contains("_kv");
        ASSERT_NE(prefill, nullptr);
        ASSERT_NE(generate, nullptr);
        EXPECT_EQ(compiled.get_property("NPUW_LLM_GENERATE_MOE_HINT").as<MoEHint>(), test.expected_generate);
        EXPECT_EQ(count_nodes<ov::op::internal::MOECompressed>(prefill->model) > 0, test.fused_prefill);
        EXPECT_EQ(count_nodes<ov::op::internal::MOECompressed>(generate->model) > 0, test.fused_generate);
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

    std::shared_ptr<ov::Model> build_gptoss_model_with_zero_points(bool gate_has_zp, bool down_has_zp) const {
        using namespace ov::test::npuw;
        auto cfg = make_test_model_config();
        cfg.num_experts = 8;
        cfg.num_experts_per_tok = 2;
        cfg.moe_factory = [gate_has_zp, down_has_zp](size_t hidden,
                                                     size_t intermediate,
                                                     size_t experts,
                                                     size_t topk,
                                                     ov::element::Type precision) -> FFNFn {
            const WeightFn weights =
                [gate_has_zp, down_has_zp](const std::string& name, const ov::Shape& shape, ov::element::Type type) {
                    const bool down = name.find(".expert.down_proj.weight") != std::string::npos;
                    const auto pattern =
                        (down ? down_has_zp : gate_has_zp) ? DCOffPattern::SYMM_ZP : DCOffPattern::SYMM_NO_ZP;
                    return CompressedWeight{ov::element::u4, 0, pattern}(name, shape, type);
                };
            return GPTOSSMoEFFN(hidden, intermediate, experts, topk, precision, weights);
        };
        ModelBuilder builder;
        auto model = builder.build_llm(cfg);
        for (const auto& node : model->get_ops()) {
            const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
            if (constant == nullptr) {
                continue;
            }
            const auto& name = constant->get_friendly_name();
            if (name.find(".expert.gate_up_proj.weight_zp") != std::string::npos) {
                auto shape = constant->get_shape();
                shape.insert(shape.begin(), cfg.num_experts);
                auto replacement = ov::op::v0::Constant::create(constant->get_element_type(),
                                                                shape,
                                                                {constant->cast_vector<int64_t>().front()});
                replacement->set_friendly_name(name);
                ov::replace_node(constant, replacement);
                continue;
            }
            const auto base = name.find(".expert.down_proj.weight");
            if (base == std::string::npos) {
                continue;
            }
            const auto suffix = name.substr(base + std::string(".expert.down_proj.weight").size());
            if (!suffix.empty() && suffix != "_zp" && suffix != "_scale") {
                continue;
            }
            auto shape = constant->get_shape();
            if (suffix == "_zp") {
                shape.insert(shape.begin(), cfg.num_experts);
            }
            auto replacement =
                ov::op::v0::Constant::create(constant->get_element_type(), shape, {suffix.empty() ? 3 : 1});
            replacement->set_friendly_name(name);
            ov::replace_node(constant, replacement);
        }
        model->validate_nodes_and_infer_types();
        return model;
    }

    std::shared_ptr<ov::Model> build_qwen3_moe_llm_model() const {
        return ov::test::npuw::build_qwen3_moe_llm_test_model();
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

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedPreservesReversedRoutingScores) {
    auto model = build_qwen3_moe_llm_model();
    std::vector<std::shared_ptr<ov::op::v8::Slice>> reversed_scores;
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name().find(".expert.router.scatter") == std::string::npos ||
            !(ov::is_type<ov::op::v3::ScatterElementsUpdate>(node) ||
              ov::is_type<ov::op::v12::ScatterElementsUpdate>(node))) {
            continue;
        }
        auto reverse = std::make_shared<ov::op::v8::Slice>(
            node->input_value(2),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {std::numeric_limits<int64_t>::min()}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
        node->input(2).replace_source_output(reverse);
        reversed_scores.push_back(reverse);
    }
    ASSERT_FALSE(reversed_scores.empty());
    model->validate_nodes_and_infer_types();

    ov::npuw::moe::apply_moe_fusion(model);
    size_t matched = 0;
    for (const auto& node : model->get_ops()) {
        const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(node);
        if (moe == nullptr) {
            continue;
        }
        const auto routing = moe->input_value(1).get_node_shared_ptr();
        ASSERT_NE(std::find(reversed_scores.begin(), reversed_scores.end(), routing), reversed_scores.end());
        ++matched;
    }
    EXPECT_EQ(matched, reversed_scores.size());

    const auto& slice = reversed_scores.front();
    auto scores = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2});
    auto evaluate_slice = slice->clone_with_new_inputs(
        {scores, slice->input_value(1), slice->input_value(2), slice->input_value(3), slice->input_value(4)});
    ov::Model evaluator(ov::OutputVector{evaluate_slice}, ov::ParameterVector{scores});
    ov::Tensor input(ov::element::f32, ov::Shape{1, 2});
    input.data<float>()[0] = 0.2f;
    input.data<float>()[1] = 0.8f;
    ov::TensorVector outputs{ov::Tensor(ov::element::f32, ov::Shape{1, 2})};
    ASSERT_TRUE(evaluator.evaluate(outputs, {input}));
    EXPECT_FLOAT_EQ(outputs[0].data<float>()[0], 0.8f);
    EXPECT_FLOAT_EQ(outputs[0].data<float>()[1], 0.2f);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedRejectsNonzeroThreeGemmBias) {
    for (const float bias : {0.0f, 1.0f}) {
        SCOPED_TRACE(bias);
        auto model = build_qwen3_moe_llm_model();
        lower_experts_to_compressed_gather_matmuls(model);
        size_t updated = 0;
        for (const auto& node : model->get_ops()) {
            const auto gather = ov::as_type_ptr<ov::op::internal::GatherMatmulCompressed>(node);
            if (gather == nullptr || gather->get_friendly_name().find(".expert.gate_matmul") == std::string::npos) {
                continue;
            }
            gather->input(3).replace_source_output(
                ov::op::v0::Constant::create(gather->get_output_element_type(0), ov::Shape{1}, {bias}));
            ++updated;
        }
        ASSERT_GT(updated, 0u);
        model->validate_nodes_and_infer_types();
        if (bias == 0.0f) {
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

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedReshapeCleanupOnlyTouchesMoeOutputs) {
    auto model = build_qwen3_moe_llm_model();
    ov::npuw::moe::apply_moe_fusion(model);
    std::shared_ptr<ov::op::internal::MOECompressed> moe;
    for (const auto& node : model->get_ops()) {
        moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(node);
        if (moe != nullptr) {
            break;
        }
    }
    ASSERT_NE(moe, nullptr);

    const auto flat_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    const auto moe_flat = std::make_shared<ov::op::v1::Reshape>(moe, flat_shape, false);
    const auto moe_shape = std::make_shared<ov::op::v3::ShapeOf>(moe, ov::element::i64);
    const auto moe_restore = std::make_shared<ov::op::v1::Reshape>(moe_flat, moe_shape, false);

    const auto unrelated = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 3});
    const auto unrelated_flat = std::make_shared<ov::op::v1::Reshape>(unrelated, flat_shape, false);
    const auto unrelated_shape = std::make_shared<ov::op::v3::ShapeOf>(unrelated, ov::element::i64);
    const auto unrelated_restore = std::make_shared<ov::op::v1::Reshape>(unrelated_flat, unrelated_shape, false);
    model->add_parameters({unrelated});
    model->add_results(
        {std::make_shared<ov::op::v0::Result>(moe_restore), std::make_shared<ov::op::v0::Result>(unrelated_restore)});
    model->validate_nodes_and_infer_types();

    ov::npuw::moe::apply_moe_fusion(model);
    EXPECT_EQ(moe_restore->get_input_node_shared_ptr(0), moe);
    EXPECT_EQ(unrelated_restore->get_input_node_shared_ptr(0), unrelated_flat);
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

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintFusesGptOssExpertsWithInterleavedActivation) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_moe_llm_model(),
                                                     {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                                      {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                                                      {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_call(recorder, "_prefill");
    const auto& generate = require_call_containing(recorder, "_kv");

    for (const auto* call : {&prefill, &generate}) {
        EXPECT_EQ(count_nodes<ov::op::v0::Tile>(call->model), 0u) << "Expert Tile should be fused away";
        EXPECT_GE(count_moe_nodes(call->model), 1u) << "Expected at least one fused MOE(Compressed) op";
        expect_gptoss_fused_attributes(call->model, 0);
        expect_missing_prop(call->props, "NPUW_ONLINE_ISOLATE");
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedRejectsMixedGptOssZeroPoints) {
    for (const auto& presence : {std::pair{false, true}, std::pair{true, false}}) {
        SCOPED_TRACE(std::string("gate=") + (presence.first ? "present" : "absent") +
                     ", down=" + (presence.second ? "present" : "absent"));
        auto model = build_gptoss_model_with_zero_points(presence.first, presence.second);
        OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::moe::apply_moe_fusion(model), ov::Exception, "MoE hint FUSED");
        EXPECT_EQ(count_nodes<ov::op::internal::MOECompressed>(model), 0u);
        EXPECT_GT(count_nodes<ov::op::internal::GatherMatmulCompressed>(model), 0u);
        if (presence.second) {
            size_t checked = 0;
            for (const auto& node : model->get_ops()) {
                const auto down = ov::as_type_ptr<ov::op::internal::GatherMatmulCompressed>(node);
                if (down == nullptr || down->get_friendly_name().find(".expert.down_matmul") == std::string::npos) {
                    continue;
                }
                const auto zp = ov::util::get_constant_from_source(down->input_value(5));
                const auto weight = ov::util::get_constant_from_source(down->input_value(1));
                const auto scale = ov::util::get_constant_from_source(down->input_value(4));
                ASSERT_NE(zp, nullptr);
                ASSERT_NE(weight, nullptr);
                ASSERT_NE(scale, nullptr);
                const auto zero_points = zp->cast_vector<int64_t>();
                const auto weights = weight->cast_vector<int64_t>();
                const auto scales = scale->cast_vector<float>();
                ASSERT_FALSE(zero_points.empty());
                ASSERT_FALSE(weights.empty());
                ASSERT_FALSE(scales.empty());
                EXPECT_TRUE(std::all_of(zero_points.begin(), zero_points.end(), [](int64_t value) {
                    return value == 1;
                }));
                EXPECT_EQ(weights.front(), 3);
                EXPECT_FLOAT_EQ(scales.front(), 1.0f);
                EXPECT_FLOAT_EQ(static_cast<float>(weights.front() - zero_points.front()) * scales.front(), 2.0f);
                ++checked;
            }
            EXPECT_GT(checked, 0u);
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedKeepsMatchingGptOssZeroPoints) {
    for (const bool has_zp : {false, true}) {
        SCOPED_TRACE(has_zp);
        auto model = build_gptoss_model_with_zero_points(has_zp, has_zp);
        ASSERT_NO_THROW(ov::npuw::moe::apply_moe_fusion(model));
        size_t count = 0;
        for (const auto& node : model->get_ops()) {
            const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(node);
            if (moe == nullptr) {
                continue;
            }
            EXPECT_EQ(moe->get_config().has_zp, has_zp);
            if (has_zp) {
                ASSERT_EQ(moe->get_input_size(), 11u);
                EXPECT_NE(moe->get_input_element_type(9), ov::element::dynamic);
                const auto down_zp = ov::util::get_constant_from_source(moe->input_value(9));
                ASSERT_NE(down_zp, nullptr);
                const auto values = down_zp->cast_vector<int64_t>();
                ASSERT_FALSE(values.empty());
                EXPECT_TRUE(std::all_of(values.begin(), values.end(), [](int64_t value) {
                    return value == 1;
                }));
            }
            ++count;
        }
        EXPECT_GT(count, 0u);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintFusesGptOssExpertsWithNegativeSliceAxis) {
    auto model = build_moe_llm_model();
    size_t updated_slices = 0;
    for (const auto& node : model->get_ops()) {
        auto slice = ov::as_type_ptr<ov::op::v8::Slice>(node);
        if (slice && (slice->get_friendly_name().find(".expert.slice_act") != std::string::npos ||
                      slice->get_friendly_name().find(".expert.slice_gate") != std::string::npos)) {
            slice->input(4).replace_source_output(ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1}));
            ++updated_slices;
        }
    }
    ASSERT_GE(updated_slices, 2u);
    model->validate_nodes_and_infer_types();

    RecordingFactory recorder;
    ASSERT_NO_THROW(create_compiled_model(model,
                                          {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                           {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                                           {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                          recorder));
    for (const auto* call : {&require_call(recorder, "_prefill"), &require_call_containing(recorder, "_kv")}) {
        EXPECT_GE(count_moe_nodes(call->model), 1u);
        EXPECT_EQ(count_nodes<ov::op::v0::Tile>(call->model), 0u);
        expect_gptoss_fused_attributes(call->model, 0);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintFusesGptOssExpertsWithSwappedLanes) {
    auto model = build_moe_llm_model();
    size_t updated_slices = 0;
    for (const auto& node : model->get_ops()) {
        auto slice = ov::as_type_ptr<ov::op::v8::Slice>(node);
        if (!slice) {
            continue;
        }
        const auto& name = slice->get_friendly_name();
        const bool swish_lane = name.find(".expert.slice_act") != std::string::npos;
        const bool clamp_lane = name.find(".expert.slice_gate") != std::string::npos;
        if (swish_lane || clamp_lane) {
            slice->input(1).replace_source_output(
                ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {swish_lane ? 1 : 0}));
            ++updated_slices;
        }
    }
    ASSERT_GE(updated_slices, 2u);
    model->validate_nodes_and_infer_types();

    RecordingFactory recorder;
    ASSERT_NO_THROW(create_compiled_model(model,
                                          {{"NPUW_LLM_SHARED_HEAD", "NO"},
                                           {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                                           {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                          recorder));
    for (const auto* call : {&require_call(recorder, "_prefill"), &require_call_containing(recorder, "_kv")}) {
        expect_gptoss_fused_attributes(call->model, 1);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintAcceptsExactGptOssLaneStops) {
    auto model = build_moe_llm_model();
    size_t updated_slices = 0;
    for (const auto& node : model->get_ops()) {
        const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(node);
        if (slice == nullptr) {
            continue;
        }
        const auto& name = slice->get_friendly_name();
        const bool swish_lane = name.find(".expert.slice_act") != std::string::npos;
        const bool clamp_lane = name.find(".expert.slice_gate") != std::string::npos;
        if (swish_lane || clamp_lane) {
            const auto width = slice->get_input_partial_shape(0)[2].get_length();
            const auto stop = width - 1 + (clamp_lane ? 1 : 0);
            slice->input(2).replace_source_output(ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {stop}));
            ++updated_slices;
        }
    }
    ASSERT_GE(updated_slices, 2u);
    model->validate_nodes_and_infer_types();

    RecordingFactory recorder;
    ASSERT_NO_THROW(create_compiled_model(model,
                                          {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                          recorder));
    expect_gptoss_fused_attributes(require_call_containing(recorder, "_kv").model, 0);
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintRejectsUnsafeGptOssActivations) {
    enum class Variant { Contiguous, SameLane, AsymmetricClamp, DifferentOffset, CroppedTokens, StridedTokens };
    for (const auto variant : {Variant::Contiguous,
                               Variant::SameLane,
                               Variant::AsymmetricClamp,
                               Variant::DifferentOffset,
                               Variant::CroppedTokens,
                               Variant::StridedTokens}) {
        SCOPED_TRACE(static_cast<int>(variant));
        auto model = build_moe_llm_model();
        size_t updated = 0;
        for (const auto& node : model->get_ops()) {
            const auto& name = node->get_friendly_name();
            const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(node);
            const bool swish_lane = name.find(".expert.slice_act") != std::string::npos;
            const bool clamp_lane = name.find(".expert.slice_gate") != std::string::npos;
            if (slice != nullptr && (swish_lane || clamp_lane)) {
                if (variant == Variant::Contiguous) {
                    const auto width = slice->get_input_partial_shape(0)[2].get_length();
                    const auto start = clamp_lane ? width / 2 : 0;
                    const auto stop = clamp_lane ? width : width / 2;
                    slice->input(1).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {start}));
                    slice->input(2).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {stop}));
                    slice->input(3).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
                    ++updated;
                } else if (variant == Variant::SameLane && clamp_lane) {
                    slice->input(1).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}));
                    ++updated;
                } else if (variant == Variant::CroppedTokens || variant == Variant::StridedTokens) {
                    const int64_t stop = variant == Variant::CroppedTokens ? 1 : std::numeric_limits<int64_t>::max();
                    const int64_t step = variant == Variant::StridedTokens ? 2 : 1;
                    const int64_t lane = clamp_lane ? 1 : 0;
                    slice->input(1).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, lane}));
                    slice->input(2).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64,
                                                     ov::Shape{2},
                                                     {stop, std::numeric_limits<int64_t>::max()}));
                    slice->input(3).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{step, 2}));
                    slice->input(4).replace_source_output(
                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 2}));
                    ++updated;
                }
            }
            if (variant == Variant::AsymmetricClamp && name.find(".expert.clamp") != std::string::npos) {
                const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(node);
                ASSERT_NE(clamp, nullptr);
                auto replacement = std::make_shared<ov::op::v0::Clamp>(clamp->input_value(0), -6.0, 7.0);
                replacement->set_friendly_name(name);
                ov::replace_node(clamp, replacement);
                ++updated;
            }
            if (variant == Variant::DifferentOffset && name.find(".expert.gate_add") != std::string::npos) {
                const auto add = ov::as_type_ptr<ov::op::v1::Add>(node);
                ASSERT_NE(add, nullptr);
                add->input(1).replace_source_output(
                    ov::op::v0::Constant::create(add->get_element_type(), ov::Shape{1}, {2.0f}));
                ++updated;
            }
        }
        ASSERT_GT(updated, 0u);
        model->validate_nodes_and_infer_types();
        RecordingFactory recorder;
        OV_EXPECT_THROW_HAS_SUBSTRING(
            create_compiled_model(model,
                                  {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                                  recorder),
            ov::Exception,
            "MoE hint FUSED");
        EXPECT_TRUE(recorder.calls().empty());
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintRejectsDifferentGptOssActivationBounds) {
    auto model = build_moe_llm_model();
    size_t updated = 0;
    for (const auto& node : model->get_ops()) {
        auto minimum = ov::as_type_ptr<ov::op::v1::Minimum>(node);
        if (minimum && minimum->get_friendly_name().find(".expert.minimum") != std::string::npos) {
            minimum->input(1).replace_source_output(
                ov::op::v0::Constant::create(minimum->get_element_type(), ov::Shape{1}, {10.0f}));
            ++updated;
        }
    }
    ASSERT_GT(updated, 0u);
    model->validate_nodes_and_infer_types();
    RecordingFactory recorder;
    OV_EXPECT_THROW_HAS_SUBSTRING(
        create_compiled_model(model,
                              {{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"}},
                              recorder),
        ov::Exception,
        "MoE hint FUSED");
    EXPECT_TRUE(recorder.calls().empty());
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintReportsBackendFailureForEachStage) {
    for (const auto& stage : {std::pair{"PREFILL", "_prefill"}, std::pair{"GENERATE", "_kv"}}) {
        SCOPED_TRACE(stage.first);
        auto props = base_props();
        props["NPUW_LLM_SHARED_HEAD"] = "NO";
        props[std::string("NPUW_LLM_") + stage.first + "_MOE_HINT"] = "FUSED";
        bool rejected_fused_model = false;
        const auto factory = [&](const std::shared_ptr<ov::Model>& model,
                                 const std::shared_ptr<const ov::IPlugin>& plugin,
                                 const ov::AnyMap& config) -> std::shared_ptr<ov::npuw::ICompiledModel_v0> {
            if (model->get_friendly_name().find(stage.second) != std::string::npos) {
                EXPECT_GT(count_nodes<ov::op::internal::MOECompressed>(model), 0u);
                rejected_fused_model = true;
                OPENVINO_THROW("Simulated backend: unsupported MOECompressed configuration");
            }
            return std::make_shared<ov::test::npuw::MockSubCompiledModel>(model, plugin, config);
        };
        try {
            ov::npuw::LLMCompiledModel compiled(build_qwen3_moe_llm_model(), m_plugin, props, factory);
            FAIL() << "Expected backend compilation failure";
        } catch (const ov::Exception& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find(std::string("NPUW_LLM_") + stage.first + "_MOE_HINT=FUSED"), std::string::npos);
            EXPECT_NE(message.find("Simulated backend: unsupported MOECompressed configuration"), std::string::npos);
        }
        EXPECT_TRUE(rejected_fused_model);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, FusedHintDoesNotRelabelNonMoeBackendFailure) {
    auto props = base_props();
    props["NPUW_LLM_SHARED_HEAD"] = "NO";
    props["NPUW_LLM_GENERATE_MOE_HINT"] = "FUSED";
    const auto factory = [](const std::shared_ptr<ov::Model>&,
                            const std::shared_ptr<const ov::IPlugin>&,
                            const ov::AnyMap&) -> std::shared_ptr<ov::npuw::ICompiledModel_v0> {
        OPENVINO_THROW("Simulated unrelated backend failure");
    };
    try {
        ov::npuw::LLMCompiledModel compiled(build_llm_model(), m_plugin, props, factory);
        FAIL() << "Expected backend compilation failure";
    } catch (const ov::Exception& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("Simulated unrelated backend failure"), std::string::npos);
        EXPECT_EQ(message.find("NPUW_LLM_GENERATE_MOE_HINT=FUSED"), std::string::npos);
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
    for (const auto& acc_check :
         {ov::Any("YES"), ov::Any("ON"), ov::Any("TRUE"), ov::Any("yes"), ov::Any("1"), ov::Any(true)}) {
        for (const char* stage_hint : {"NPUW_LLM_PREFILL_MOE_HINT", "NPUW_LLM_GENERATE_MOE_HINT"}) {
            SCOPED_TRACE(std::string(stage_hint) + "=" + acc_check.as<std::string>());
            RecordingFactory recorder;
            ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"}, {"NPUW_ACC_CHECK", acc_check}, {stage_hint, "FUSED"}};
            OV_EXPECT_THROW_HAS_SUBSTRING(create_compiled_model(build_qwen3_moe_llm_model(), props, recorder),
                                          ov::Exception,
                                          "NPUW_ACC_CHECK is not supported with MoE hint FUSED");
            EXPECT_TRUE(recorder.calls().empty());
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintAllowsDisabledAccuracyCheck) {
    for (const auto& acc_check :
         {ov::Any("NO"), ov::Any("OFF"), ov::Any("FALSE"), ov::Any("no"), ov::Any("0"), ov::Any(false)}) {
        SCOPED_TRACE(acc_check.as<std::string>());
        RecordingFactory recorder;
        ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"},
                         {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                         {"NPUW_LLM_GENERATE_MOE_HINT", "FUSED"},
                         {"NPUW_ACC_CHECK", acc_check}};
        ASSERT_NO_THROW(create_compiled_model(build_qwen3_moe_llm_model(), props, recorder));
        EXPECT_EQ(recorder.count_suffix("_prefill"), 1u);
        EXPECT_GT(recorder.count_contains("_kv"), 0u);
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintRejectsStageSpecificAccuracyCheck) {
    for (const auto& stage : {std::pair{"NPUW_LLM_PREFILL_MOE_HINT", "NPUW_LLM_PREFILL_CONFIG"},
                              std::pair{"NPUW_LLM_GENERATE_MOE_HINT", "NPUW_LLM_GENERATE_CONFIG"}}) {
        for (const auto& prefix : {std::string{}, std::string{"++"}}) {
            for (const auto& value : {ov::Any("ON"), ov::Any(true)}) {
                SCOPED_TRACE(std::string(stage.first) + " / " + prefix + stage.second);
                RecordingFactory recorder;
                ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"},
                                 {stage.first, "FUSED"},
                                 {prefix + stage.second, ov::AnyMap{{"NPUW_ACC_CHECK", value}}}};
                OV_EXPECT_THROW_HAS_SUBSTRING(create_compiled_model(build_qwen3_moe_llm_model(), props, recorder),
                                              ov::Exception,
                                              "NPUW_ACC_CHECK is not supported with MoE hint FUSED");
                EXPECT_TRUE(recorder.calls().empty());
            }
        }
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintUsesEffectiveStageAccuracyCheck) {
    for (const auto& stage : {std::pair{"NPUW_LLM_PREFILL_MOE_HINT", "NPUW_LLM_PREFILL_CONFIG"},
                              std::pair{"NPUW_LLM_GENERATE_MOE_HINT", "NPUW_LLM_GENERATE_CONFIG"}}) {
        SCOPED_TRACE(stage.first);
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

        RecordingFactory root_override_recorder;
        ov::AnyMap root_override{{"NPUW_LLM_SHARED_HEAD", "NO"},
                                 {"NPUW_ACC_CHECK", "NO"},
                                 {stage.first, "FUSED"},
                                 {stage.second, ov::AnyMap{{"NPUW_ACC_CHECK", "YES"}}}};
        ASSERT_NO_THROW(create_compiled_model(build_qwen3_moe_llm_model(), root_override, root_override_recorder));
        const auto& root_overridden = std::string(stage.first) == "NPUW_LLM_PREFILL_MOE_HINT"
                                          ? require_call(root_override_recorder, "_prefill")
                                          : require_call_containing(root_override_recorder, "_kv");
        expect_prop(root_overridden.props, "NPUW_ACC_CHECK", "NO");

        RecordingFactory addition_override_recorder;
        ov::AnyMap addition_override{{"NPUW_LLM_SHARED_HEAD", "NO"},
                                     {"NPUW_ACC_CHECK", "NO"},
                                     {stage.first, "FUSED"},
                                     {stage.second, ov::AnyMap{{"NPUW_ACC_CHECK", "NO"}}},
                                     {std::string("++") + stage.second, ov::AnyMap{{"NPUW_ACC_CHECK", "YES"}}}};
        OV_EXPECT_THROW_HAS_SUBSTRING(
            create_compiled_model(build_qwen3_moe_llm_model(), addition_override, addition_override_recorder),
            ov::Exception,
            "NPUW_ACC_CHECK is not supported with MoE hint FUSED");
        EXPECT_TRUE(addition_override_recorder.calls().empty());
    }
}

TEST_F(LLMCompiledModelFactoryOptionsTest, MoeFusedHintRejectsInvalidAccuracyCheck) {
    RecordingFactory recorder;
    ov::AnyMap props{{"NPUW_LLM_SHARED_HEAD", "NO"},
                     {"NPUW_LLM_PREFILL_MOE_HINT", "FUSED"},
                     {"NPUW_ACC_CHECK", "invalid"}};
    OV_EXPECT_THROW_HAS_SUBSTRING(create_compiled_model(build_qwen3_moe_llm_model(), props, recorder),
                                  ov::Exception,
                                  "Failed to parse 'NPUW_ACC_CHECK'");
    EXPECT_TRUE(recorder.calls().empty());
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
}

TEST_F(LLMCompiledModelFactoryOptionsTest, FusedHintStillRejectsUnsupportedExpertGraphs) {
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

// Makes the embedding and the LM head of a synthetic model read one u8 asymmetric vocabulary, as in
// an INT4 model with tied weights. As in a real IR, each reader
// has its own dequantization over the same constants.
void share_u8_asym_vocabulary(const std::shared_ptr<ov::Model>& model,
                              const std::string& embedding_weight_name,
                              const std::string& head_name) {
    std::shared_ptr<ov::Node> embedding_weight;
    std::shared_ptr<ov::Node> head;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name() == embedding_weight_name) {
            embedding_weight = node;
        } else if (ov::is_type<ov::op::v0::MatMul>(node) && node->get_friendly_name() == head_name + "/MatMul") {
            head = node;
        }
    }
    ASSERT_NE(embedding_weight, nullptr);
    ASSERT_NE(head, nullptr);
    const auto vocab_shape = embedding_weight->get_output_shape(0);
    ASSERT_EQ(head->get_input_shape(1), vocab_shape);

    const ov::Shape channel_shape{vocab_shape[0], 1};
    auto weight = ov::op::v0::Constant::create(ov::element::u8,
                                               vocab_shape,
                                               std::vector<uint8_t>(ov::shape_size(vocab_shape), 200));
    auto zero_point =
        ov::op::v0::Constant::create(ov::element::u8, channel_shape, std::vector<uint8_t>(vocab_shape[0], 128));
    auto scale =
        ov::op::v0::Constant::create(ov::element::f32, channel_shape, std::vector<float>(vocab_shape[0], 0.01f));
    auto dequantize = [&]() -> ov::Output<ov::Node> {
        auto weight_f32 = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32);
        auto zero_point_f32 = std::make_shared<ov::op::v0::Convert>(zero_point, ov::element::f32);
        ov::mark_as_decompression(weight_f32);
        ov::mark_as_decompression(zero_point_f32);
        auto shifted = std::make_shared<ov::op::v1::Subtract>(weight_f32, zero_point_f32);
        return std::make_shared<ov::op::v1::Multiply>(shifted, scale);
    };
    for (const auto& reader : embedding_weight->output(0).get_target_inputs()) {
        reader.replace_source_output(dequantize());
    }
    head->input(1).replace_source_output(dequantize());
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

TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedIfOneStageHasNoFunctions) {
    const auto shifts = compile_llm({{"++NPUW_LLM_GENERATE_CONFIG", ov::AnyMap{{"NPUW_FUNCALL_FOR_ALL", "NO"}}}});
    EXPECT_EQ(shifts.lm_head, 0u);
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

TEST_F(LLMCompiledModelSharedVocabularyTest, ExplicitSharedVocabularyIsUsedWithOldCompiler) {
    m_plugin = std::make_shared<ArchAwarePlugin>("5020", 1, ONEAPI_MAKE_VERSION(8, 2));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({{"NPUW_LLM_VOCAB_ASYM_SHARED", "YES"}});
    EXPECT_EQ(shifts.lm_head, 2u);
}

// NPU37XX (MTL) lowers the asymmetric weights-as-inputs LM head to SHAVE-only DynamicDequantize even with a
// new compiler, so the shared vocabulary is off there by default. An explicit YES is kept.
TEST_F(LLMCompiledModelSharedVocabularyTest, SharedVocabularyIsNotUsedOnNpu37xxEvenWithNewCompiler) {
    m_plugin = std::make_shared<ArchAwarePlugin>("3720", 1, ONEAPI_MAKE_VERSION(8, 6));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({});
    EXPECT_EQ(shifts.lm_head, 0u);
    EXPECT_EQ(shifts.prefill, 0u);
    EXPECT_EQ(shifts.generate, 0u);
}

TEST_F(LLMCompiledModelSharedVocabularyTest, ExplicitSharedVocabularyIsUsedOnNpu37xx) {
    m_plugin = std::make_shared<ArchAwarePlugin>("3720", 1, ONEAPI_MAKE_VERSION(8, 6));
    const auto core = attach_mock_core_with_npu_device(m_plugin);
    const auto shifts = compile_llm({{"NPUW_LLM_VOCAB_ASYM_SHARED", "YES"}});
    EXPECT_EQ(shifts.lm_head, 2u);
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
// of every stage, also with an explicit NPUW_LLM_VOCAB_ASYM_SHARED=YES. Otherwise all three stages are
// shifted: the LM head alone would keep the u8 embedding table next to the i8 one and save no memory.
TEST_P(LLMCompiledModelVocabGateOptionsTest, ShiftsAllStagesOrNone) {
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
    if (opts.shared_head && opts.fold && opts.funcall_for_all && opts.host_gather) {
        EXPECT_EQ(shifts.lm_head, 2u);
        EXPECT_EQ(shifts.prefill, 2u);
        EXPECT_EQ(shifts.generate, 2u * shifts.generate_models);
    } else {
        EXPECT_EQ(shifts.lm_head, 0u);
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
