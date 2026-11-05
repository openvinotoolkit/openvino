// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <map>

#include "npuw/test_engine/models/model_builder.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

using ov::test::npuw::LLMConfig;
using ov::test::npuw::ModelBuilder;

namespace {

LLMConfig make_llm_config() {
    LLMConfig cfg;
    cfg.num_layers = 2;
    cfg.hidden_size = 64;
    cfg.num_heads = 4;
    cfg.head_dim = 16;
    cfg.num_kv_heads = 4;
    cfg.vocab_size = 256;
    return cfg;
}

std::shared_ptr<ov::Model> build_chunked_prefill_model() {
    auto cfg = make_llm_config();
    cfg.num_kv_heads = 2;
    cfg.force_gqa_broadcast = true;

    ModelBuilder mb;
    auto model = mb.build_llm(cfg);
    ov::pass::StatefulToStateless().run_on_model(model);
    model = model->clone();

    constexpr std::size_t kSeq = 8;
    constexpr std::size_t kPast = 8;

    std::map<std::string, ov::PartialShape> new_shapes;
    for (const auto& input : model->inputs()) {
        const auto& name = input.get_any_name();
        auto pshape = input.get_partial_shape();
        const auto rank = pshape.rank();

        if (name.find("input_ids") != std::string::npos || name.find("token_type_ids") != std::string::npos) {
            new_shapes[name] = ov::PartialShape{1, kSeq};
        } else if (name.find("inputs_embeds") != std::string::npos && rank.is_static() && rank.get_length() == 3) {
            new_shapes[name] = ov::PartialShape{1, kSeq, pshape[2]};
        } else if (name.find("attention_mask") != std::string::npos) {
            new_shapes[name] = ov::PartialShape{1, kSeq + kPast};
        } else if (name.find("position_ids") != std::string::npos) {
            new_shapes[name] =
                rank.get_length() == 3 ? ov::PartialShape{3, 1, kSeq} : ov::PartialShape{1, kSeq};
        } else if (name.find("beam_idx") != std::string::npos) {
            new_shapes[name] = ov::PartialShape{1};
        } else if (rank.is_static() && rank.get_length() > 2) {
            pshape[0] = 1;
            pshape[2] = kPast;
            new_shapes[name] = pshape;
        } else {
            new_shapes[name] = pshape;
        }
    }

    model->reshape(new_shapes);
    model->validate_nodes_and_infer_types();
    return model;
}

ov::AnyMap make_phase0_decode_npu_opts() {
    return {
        {"NPU_USE_NPUW", "YES"},
        {"NPUW_DEVICES", "NPU"},
        {"NPUW_WEIGHTS_BANK", "shared"},
        {"NPUW_FUNCALL_FOR_ALL", "YES"},
        {"NPUW_CWAI", "YES"},
        {"NPUW_ONLINE_PIPELINE", "NONE"},
        {"NPU_COMPILER_DYNAMIC_QUANTIZATION", "YES"},
    };
}

ov::AnyMap make_phase0_base_config() {
    auto config = make_phase0_decode_npu_opts();
    config["NPUW_ENSURE_COMPATIBILITY"] = "YES";
    return config;
}

ov::AnyMap make_phase0_cpu_subgraph_config() {
    auto config = make_phase0_base_config();
    config["NPUW_DEVICES"] = "NPU,CPU";
    config["NPUW_SUBMODEL_DEVICE"] = "0:CPU";
    return config;
}

void skip_if_no_npu(ov::Core& core) {
    const auto devices = core.get_available_devices();
    if (std::find(devices.begin(), devices.end(), "NPU") == devices.end()) {
        GTEST_SKIP() << "No available devices.";
    }
}

}  // namespace

// FIXME: parametrize all the tests below

TEST(SerializationTestNPUW, Stress_ParallelImport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    // Only run this test on NPU device
    ov::Core ov_core;
    auto core_devices = ov_core.get_available_devices();
    if (std::find(core_devices.begin(), core_devices.end(), "NPU") == core_devices.end()) {
        GTEST_SKIP() << "No available devices.";
    }

    // Device
    const std::string device = "NPU";

    // Create model
    ModelBuilder mb;
    auto model1 = mb.get_model_with_repeated_blocks();
    auto model2 = mb.get_model_with_repeated_blocks();
    auto model3 = mb.get_model_with_repeated_blocks();
    auto model4 = mb.get_model_with_repeated_blocks();

    // NPUW config
    ov::AnyMap config = {{"NPU_USE_NPUW", "YES"},
                         {"NPUW_FUNCALL_FOR_ALL", "YES"},
                         {"NPUW_DEVICES", "NPU"},
                         {"NPUW_FOLD", "YES"},
                         // FIXME: enable once proper model for weights sharing is available
                         // (go through LLMCompiledModel). Otherwise we hit a case
                         // where bank reads same weights several times, in which
                         // case an assert is triggered.
                         // {"NPUW_WEIGHTS_BANK", "shared"},

                         // FIXME: test weightless mode once proper model with actual weights
                         // is available in tests.
                         {"CACHE_MODE", "OPTIMIZE_SPEED"}};

    // Run stress test to check for data race
    for (size_t i = 0; i < 10; ++i) {
        // Compile NPUW
        auto compiled1 = ov_core.compile_model(model1, device, config);
        auto compiled2 = ov_core.compile_model(model2, device, config);
        auto compiled3 = ov_core.compile_model(model3, device, config);
        auto compiled4 = ov_core.compile_model(model4, device, config);

        // Create infer request and infer
        auto request1 = compiled1.create_infer_request();
        request1.infer();
        auto request2 = compiled2.create_infer_request();
        request2.infer();
        auto request3 = compiled3.create_infer_request();
        request3.infer();
        auto request4 = compiled4.create_infer_request();
        request4.infer();

        std::vector<std::stringstream> ss(4);
        compiled1.export_model(ss[0]);
        compiled2.export_model(ss[1]);
        compiled3.export_model(ss[2]);
        compiled4.export_model(ss[3]);

        std::vector<ov::CompiledModel> imported(4);
        ov::parallel_for(4, [&](size_t idx) {
            imported[idx] = ov_core.import_model(ss[idx], "NPU");
        });

        for (auto& m : imported) {
            auto r = m.create_infer_request();
            r.infer();
        }
    }
}

namespace {
// Offline compilation for the installed platform: NPU_PLATFORM (which has priority over DEVICE_ID when the plugin
// picks the compilation target) pins the blob to the installed NPU, while a DEVICE_ID that matches no physical
// device makes getDeviceById() return null, so the compiled submodels report no execution device. A platform
// other than the installed one can't be used: its blob would not import on the real NPU (different ELF ABI).
// OV_NPU_NPUW_OFFLINE_DEVICE_ID overrides the non-existing device id.
std::string nonexistent_device_id() {
    if (const char* forced = std::getenv("OV_NPU_NPUW_OFFLINE_DEVICE_ID")) {
        return forced;
    }
    return "99";
}
}  // namespace

// Offline compilation (no NPU selected for the compilation: the compiled submodels report no execution device and
// keep their weights in the host bank) followed by export and import on the real NPU, where the weights bank
// device becomes "NPU.0": the serialized host bank must be resolved on import.
// NPUW does not expose per-submodel execution devices, so the offline precondition can't be asserted here: check
// that the export side logs the host ("CPU") weights bank (needs a developer build and OPENVINO_NPUW_LOG_LEVEL=INFO).
TEST(SerializationTestNPUW, OfflineExportOnDeviceImport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);
    if (::testing::Test::IsSkipped()) {
        return;  // skip_if_no_npu() only skips its own scope
    }

    ModelBuilder mb;
    auto model = mb.get_model_with_repeated_blocks();

    ov::AnyMap config = {{"NPU_USE_NPUW", "YES"},
                         {"NPUW_DEVICES", "NPU"},
                         {"NPUW_FUNCALL_FOR_ALL", "YES"},
                         {"NPUW_FOLD", "YES"},
                         {"CACHE_MODE", "OPTIMIZE_SPEED"},
                         {"NPU_COMPILER_TYPE", "PLUGIN"},  // as a string: NPUW can only serialize plain types
                         {"NPU_PLATFORM", ov_core.get_property("NPU", ov::device::architecture)},
                         ov::device::id(nonexistent_device_id())};

    std::stringstream blob;
    {
        auto offline = ov_core.compile_model(model, "NPU", config);
        ASSERT_NO_THROW(offline.export_model(blob));
    }

    ov::CompiledModel imported;
    ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU"));
    auto request = imported.create_infer_request();
    ASSERT_NO_THROW(request.infer());

    // The imported model must match an ordinary on-device compile of the same model
    ov::AnyMap online_config = {{"NPU_USE_NPUW", "YES"},
                                {"NPUW_DEVICES", "NPU"},
                                {"NPUW_FUNCALL_FOR_ALL", "YES"},
                                {"NPUW_FOLD", "YES"},
                                {"CACHE_MODE", "OPTIMIZE_SPEED"}};
    auto online = ov_core.compile_model(model, "NPU", online_config);
    auto online_request = online.create_infer_request();
    for (std::size_t i = 0; i < imported.inputs().size(); ++i) {
        auto tensor = request.get_tensor(imported.input(i));
        if (tensor.get_element_type() == ov::element::f32) {
            std::fill_n(tensor.data<float>(), tensor.get_size(), 0.5f);
            online_request.set_tensor(online.input(i), tensor);
        }
    }
    ASSERT_NO_THROW(request.infer());
    ASSERT_NO_THROW(online_request.infer());
    for (std::size_t i = 0; i < imported.outputs().size(); ++i) {
        auto actual = request.get_tensor(imported.output(i));
        auto expected = online_request.get_tensor(online.output(i));
        ASSERT_EQ(expected.get_shape(), actual.get_shape());
        if (actual.get_element_type() == ov::element::f32) {
            for (std::size_t j = 0; j < actual.get_size(); ++j) {
                EXPECT_NEAR(expected.data<float>()[j], actual.data<float>()[j], 1e-3f) << "at " << j;
            }
        }
    }
}

TEST(SerializationTestNPUW, CompiledModelPhase0CompatibilityExportSucceedsWithStaticAttention) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    auto compiled = ov_core.compile_model(build_chunked_prefill_model(), "NPU", make_phase0_base_config());
    std::stringstream blob;
    EXPECT_NO_THROW(compiled.export_model(blob));
}

TEST(SerializationTestNPUW, CompiledModelPhase0CompatibilityRejectsCpuPinnedSubgraphExport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    auto compiled = ov_core.compile_model(build_chunked_prefill_model(), "NPU", make_phase0_cpu_subgraph_config());
    std::stringstream blob;

    try {
        compiled.export_model(blob);
        FAIL() << "Expected phase-0 compatibility export to reject a CPU-pinned subgraph";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("device \"CPU\""), std::string::npos) << ex.what();
    }
}

