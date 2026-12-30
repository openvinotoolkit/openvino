// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <sstream>

#include "npuw/test_engine/models/model_builder.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/tanh.hpp"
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

namespace {

// f32 chain of MatMul+Add+Tanh blocks with distinct, non-zero weights that all reach the output (an all-zero or
// integer model would hide wrong weights after import)
std::shared_ptr<ov::Model> make_offline_test_model() {
    constexpr size_t kN = 64;
    constexpr size_t kBlocks = 6;
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, kN});
    std::shared_ptr<ov::Node> cur = param;
    for (size_t b = 0; b < kBlocks; ++b) {
        std::vector<float> w(kN * kN), bias(kN);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = 0.01f * static_cast<float>(((i * 7 + b * 13) % 17) + 1) / 8.f;
        }
        for (size_t i = 0; i < kN; ++i) {
            bias[i] = 0.05f * static_cast<float>((i + b) % 5);
        }
        auto mm =
            std::make_shared<ov::op::v0::MatMul>(cur,
                                                 ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, kN}, w));
        auto add =
            std::make_shared<ov::op::v1::Add>(mm,
                                              ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, kN}, bias));
        cur = std::make_shared<ov::op::v0::Tanh>(add);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{cur}, ov::ParameterVector{param}, "offline_test_model");
}

std::vector<float> infer_deterministic(ov::CompiledModel& compiled) {
    auto request = compiled.create_infer_request();
    auto in = request.get_input_tensor();
    for (size_t i = 0; i < in.get_size(); ++i) {
        in.data<float>()[i] = 0.1f * static_cast<float>((i % 9) + 1) - 0.4f;
    }
    request.infer();
    auto out = request.get_output_tensor();
    return {out.data<float>(), out.data<float>() + out.get_size()};
}

// Compile WITHOUT a selectable physical NPU: NPU_PLATFORM pins the compilation target to the installed
// architecture, and a DEVICE_ID that matches no physical device makes the plugin pick no device object, so the
// submodels report no execution device. A platform other than the installed one can't be used here: its blob would
// not import on the real NPU.
ov::CompiledModel compile_offline(ov::Core& core,
                                  const std::string& npuw_devices,
                                  const std::string& device_id,
                                  const std::string& compiler_type) {
    ov::AnyMap config = {{"NPU_USE_NPUW", "YES"},
                         {"NPUW_DEVICES", npuw_devices},
                         {"NPUW_FUNCALL_FOR_ALL", "YES"},
                         {"NPUW_FOLD", "YES"},
                         {"CACHE_MODE", "OPTIMIZE_SPEED"},
                         {"NPU_COMPILER_TYPE", compiler_type},  // as a string: NPUW can only serialize plain types
                         {"NPU_PLATFORM", core.get_property("NPU", ov::device::architecture)},
                         ov::device::id(device_id)};
    return core.compile_model(make_offline_test_model(), "NPU", config);
}

// The plugin resolves DEVICE_ID as a device key, an index into the available devices, or an architecture name (see
// ZeroEngineBackend::getDevice). The compile below is offline only if none of those matches a physical device.
bool device_id_selects_no_physical_device(ov::Core& core, const std::string& id) {
    const auto available = core.get_property("NPU", ov::available_devices);
    if (std::find(available.begin(), available.end(), id) != available.end()) {
        return false;
    }
    const bool numeric = !id.empty() && std::all_of(id.begin(), id.end(), [](unsigned char c) {
        return std::isdigit(c) != 0;
    });
    if (numeric && std::stoul(id) < available.size()) {
        return false;
    }
    for (const auto& dev : available) {
        if (core.get_property("NPU." + dev, ov::device::architecture) == id) {
            return false;
        }
    }
    return true;
}

ov::CompiledModel compile_on_device(ov::Core& core, const std::string& compiler_type) {
    ov::AnyMap config = {{"NPU_USE_NPUW", "YES"},
                         {"NPUW_DEVICES", "NPU"},
                         {"NPUW_FUNCALL_FOR_ALL", "YES"},
                         {"NPUW_FOLD", "YES"},
                         {"CACHE_MODE", "OPTIMIZE_SPEED"},
                         {"NPU_COMPILER_TYPE", compiler_type}};
    return core.compile_model(make_offline_test_model(), "NPU", config);
}

// Imports the blob, exports the imported model again and checks both against an ordinary on-device compile
void expect_import_matches_online(ov::Core& core, std::stringstream& blob, const std::string& compiler_type) {
    // The exported weights bank is written under the un-indexed "NPU" name, never under the in-memory key
    EXPECT_EQ(std::string::npos, blob.str().find("OFF_DEVICE"));

    ov::CompiledModel imported;
    ASSERT_NO_THROW(imported = core.import_model(blob, "NPU"));
    const auto actual = infer_deterministic(imported);

    // An imported model reports its physical device (NPU.0), not the selector it was imported on. It can be exported
    // again, and the second blob must import and give the same result.
    // The exception: on some devices and drivers (seen on NPU3720) the plugin releases an imported blob once the graph
    // is initialized, and such a model cannot be exported. Only that error skips the round trip.
    std::stringstream reexported;
    bool blob_was_released = false;
    try {
        imported.export_model(reexported);
    } catch (const ov::Exception& ex) {
        ASSERT_NE(std::string(ex.what()).find("already released as an optimization"), std::string::npos) << ex.what();
        blob_was_released = true;
        std::cout << "The imported blob was released: skipping the re-export round trip" << std::endl;
    }
    if (!blob_was_released) {
        // Both blobs name the same weights bank. A live bank cannot take its weights twice, so release the first model
        // before the second import.
        imported = {};
        ov::CompiledModel reimported;
        ASSERT_NO_THROW(reimported = core.import_model(reexported, "NPU"));
        const auto reimported_result = infer_deterministic(reimported);
        ASSERT_EQ(actual.size(), reimported_result.size());
        EXPECT_EQ(0, std::memcmp(actual.data(), reimported_result.data(), actual.size() * sizeof(float)));
    }

    auto online = compile_on_device(core, compiler_type);  // same compiler for the reference
    const auto expected = infer_deterministic(online);

    ASSERT_EQ(expected.size(), actual.size());
    // Guard: an all-zero reference would make the comparison meaningless
    EXPECT_TRUE(std::any_of(expected.begin(), expected.end(), [](float v) {
        return v != 0.f;
    }));
    EXPECT_EQ(0, std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)));
}

}  // namespace

// Offline compile, export, import on the real NPU: the result must be identical to an ordinary on-device compile. Only
// the compiler-in-plugin compiles off-device, the driver compiler needs the device it compiles for.
TEST(SerializationTestNPUW, OfflineExportOnDeviceImport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    skip_if_no_npu(core);
    if (::testing::Test::IsSkipped()) {
        return;
    }
    const std::string device_id = "99";
    // Precondition of the whole test: the compile must really be offline
    ASSERT_TRUE(device_id_selects_no_physical_device(core, device_id))
        << "DEVICE_ID " << device_id << " selects a physical NPU, so this would not be an offline compile";
    std::stringstream blob;
    {
        auto offline = compile_offline(core, "NPU", device_id, "PLUGIN");
        ASSERT_NO_THROW(offline.export_model(blob));
    }
    expect_import_matches_online(core, blob, "PLUGIN");
}

// The same round trip with the driver compiler, compiled on the device
TEST(SerializationTestNPUW, DriverCompilerExportImport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    skip_if_no_npu(core);
    if (::testing::Test::IsSkipped()) {
        return;
    }
    std::stringstream blob;
    {
        auto compiled = compile_on_device(core, "DRIVER");
        ASSERT_NO_THROW(compiled.export_model(blob));
    }
    expect_import_matches_online(core, blob, "DRIVER");
}
