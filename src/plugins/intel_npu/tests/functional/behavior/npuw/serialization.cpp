// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <memory>
#include <sstream>
#include <string>

#include "intel_npu/npuw_private_properties.hpp"
#include "npuw/test_engine/models/model_builder.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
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

bool has_cpu(ov::Core& core) {
    const auto devices = core.get_available_devices();
    return std::any_of(devices.begin(), devices.end(), [](const std::string& dev) {
        return dev.rfind("CPU", 0) == 0;
    });
}

// The blob must be compiled with profiling, otherwise infer() throws
ov::AnyMap make_profiled_npu_config(const std::string& devices) {
    return {{"NPU_USE_NPUW", "YES"},
            {"NPUW_DEVICES", devices},
            {"NPUW_FUNCALL_FOR_ALL", "YES"},
            {"NPUW_FOLD", "YES"},
            {"CACHE_MODE", "OPTIMIZE_SPEED"},
            ov::enable_profiling(true)};
}

std::stringstream compile_and_export(ov::Core& core,
                                     const std::shared_ptr<ov::Model>& model,
                                     const ov::AnyMap& config) {
    std::stringstream blob;
    auto compiled = core.compile_model(model, "NPU", config);
    compiled.export_model(blob);
    return blob;
}

// Checks that the model infers and reports non-empty profiling info
void expect_infers_with_profiling(ov::CompiledModel& compiled) {
    auto request = compiled.create_infer_request();
    ASSERT_NO_THROW(request.infer());
    EXPECT_FALSE(request.get_profiling_info().empty());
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

// Runtime properties given to import_model() must reach the submodels and be reported by the
// compiled model, while NPUW options, compile-time-only options and top-level-only ones are not
// forwarded (and must not fail the import).
// The blob is compiled with profiling, as the runtime option needs it. Without the propagation
// the submodels are imported without PERF_COUNT and the profiling info stays empty.
TEST(SerializationTestNPUW, ImportAppliesRuntimeProperties) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    ModelBuilder mb;
    auto model = mb.get_model_with_repeated_blocks();

    const ov::AnyMap config = {{"NPU_USE_NPUW", "YES"},
                               {"NPUW_DEVICES", "NPU"},
                               {"NPUW_FUNCALL_FOR_ALL", "YES"},
                               {"NPUW_FOLD", "YES"},
                               {"CACHE_MODE", "OPTIMIZE_SPEED"},
                               ov::enable_profiling(true)};

    std::stringstream blob;
    {
        auto compiled = ov_core.compile_model(model, "NPU", config);
        ASSERT_NO_THROW(compiled.export_model(blob));
    }

    ov::CompiledModel imported;
    const ov::AnyMap import_config = {ov::enable_profiling(true),
                                      ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                                      ov::hint::num_requests(2),
                                      {"NPUW_FOLD", "NO"},
                                      {"NPU_TILES", "1"}};
    ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU", import_config));
    EXPECT_TRUE(imported.get_property(ov::enable_profiling));
    EXPECT_EQ(imported.get_property(ov::hint::performance_mode), ov::hint::PerformanceMode::LATENCY);
    EXPECT_EQ(imported.get_property(ov::hint::num_requests), 2u);
    // NPUW options are baked into the blob: the import-time override must not be applied
    EXPECT_TRUE(imported.get_property(ov::intel_npu::npuw::partitioning::fold));

    auto request = imported.create_infer_request();
    ASSERT_NO_THROW(request.infer());
    EXPECT_FALSE(request.get_profiling_info().empty());
}

// A model exported after an import keeps the import-time properties as its defaults,
// in the same way as the properties given at compile time. The blob is compiled with profiling and
// imported with it disabled, so the re-exported blob must report profiling as disabled.
TEST(SerializationTestNPUW, ReExportKeepsImportProperties) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    ModelBuilder mb;
    auto model = mb.get_model_with_repeated_blocks();

    const ov::AnyMap config = {{"NPU_USE_NPUW", "YES"},
                               {"NPUW_DEVICES", "NPU"},
                               {"NPUW_FUNCALL_FOR_ALL", "YES"},
                               {"NPUW_FOLD", "YES"},
                               {"CACHE_MODE", "OPTIMIZE_SPEED"},
                               ov::enable_profiling(true)};

    std::stringstream blob;
    {
        auto compiled = ov_core.compile_model(model, "NPU", config);
        EXPECT_TRUE(compiled.get_property(ov::enable_profiling));
        ASSERT_NO_THROW(compiled.export_model(blob));
    }

    std::stringstream reexported;
    {
        ov::CompiledModel imported;
        ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU", {ov::enable_profiling(false)}));
        EXPECT_FALSE(imported.get_property(ov::enable_profiling));
        ASSERT_NO_THROW(imported.export_model(reexported));
    }

    ov::CompiledModel reimported;
    ASSERT_NO_THROW(reimported = ov_core.import_model(reexported, "NPU"));
    EXPECT_FALSE(reimported.get_property(ov::enable_profiling));

    auto request = reimported.create_infer_request();
    ASSERT_NO_THROW(request.infer());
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

// Saved runtime properties (no import-time override) must be applied to the submodels,
// not just reported: the profiling info is empty if the children lose PERF_COUNT on import.
TEST(SerializationTestNPUW, ImportAppliesSavedRuntimeProperties) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    ModelBuilder mb;
    auto model = mb.get_model_with_repeated_blocks();

    auto blob = compile_and_export(ov_core, model, make_profiled_npu_config("NPU"));

    std::stringstream reexported;
    {
        ov::CompiledModel imported;
        ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU"));
        EXPECT_TRUE(imported.get_property(ov::enable_profiling));
        expect_infers_with_profiling(imported);
        ASSERT_NO_THROW(imported.export_model(reexported));
    }

    ov::CompiledModel reimported;
    ASSERT_NO_THROW(reimported = ov_core.import_model(reexported, "NPU"));
    EXPECT_TRUE(reimported.get_property(ov::enable_profiling));
    expect_infers_with_profiling(reimported);
}

// A typed ov::hint::Priority (given at import or set on the compiled model) is written as a string
// on export, so re-export must not throw. The priority saved in a blob is not restored on import (see
// deserialize_orc_container), so a re-imported model reports the plugin default.
TEST(SerializationTestNPUW, ReExportWithTypedPriorityOverride) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    ModelBuilder mb;
    auto model = mb.get_model_with_repeated_blocks();

    auto blob = compile_and_export(ov_core, model, make_profiled_npu_config("NPU"));
    const auto blob_str = blob.str();

    // The imported model is released before the re-export is imported: the weights bank name is
    // saved in the blob and banks are shared by name, so two live models from the same blob
    // lineage would see duplicated weights bank uids.
    {
        std::stringstream reexported;
        {
            std::stringstream in(blob_str);
            ov::CompiledModel imported;
            const ov::AnyMap import_config = {ov::hint::model_priority(ov::hint::Priority::HIGH)};
            ASSERT_NO_THROW(imported = ov_core.import_model(in, "NPU", import_config));
            EXPECT_EQ(imported.get_property(ov::hint::model_priority), ov::hint::Priority::HIGH);
            ASSERT_NO_THROW(imported.export_model(reexported));
        }

        ov::CompiledModel reimported;
        ASSERT_NO_THROW(reimported = ov_core.import_model(reexported, "NPU"));
        EXPECT_EQ(reimported.get_property(ov::hint::model_priority),
                  ov_core.get_property("NPU", ov::hint::model_priority));
    }

    {
        // set_property() on an imported model stores the typed value as well
        std::stringstream reexported;
        {
            std::stringstream in(blob_str);
            ov::CompiledModel imported;
            ASSERT_NO_THROW(imported = ov_core.import_model(in, "NPU"));
            ASSERT_NO_THROW(imported.set_property(ov::hint::model_priority(ov::hint::Priority::LOW)));
            ASSERT_NO_THROW(imported.export_model(reexported));
        }

        ov::CompiledModel reimported;
        ASSERT_NO_THROW(reimported = ov_core.import_model(reexported, "NPU"));
        auto request = reimported.create_infer_request();
        ASSERT_NO_THROW(request.infer());
    }
}

// The NPUW_DEVICES import property is ignored (NPUW options are baked into the blob) and the
// submodels keep following the device list saved in the blob. Neither a device which no child uses,
// nor an invalid one, may fail the import or move the children.
struct ImportDevicesCase {
    std::string name;
    bool mixed_blob;               // saved NPU,CPU with a CPU-pinned submodel, instead of NPU only
    std::string imported_devices;  // NPUW_DEVICES given to import_model()
    bool expect_profiling_info;
};

static void PrintTo(const ImportDevicesCase& param, std::ostream* os) {
    *os << param.name;
}

class SerializationImportDevicesTestNPUW : public ::testing::TestWithParam<ImportDevicesCase> {};

TEST_P(SerializationImportDevicesTestNPUW, ImportIgnoresDevicesProperty) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    const auto& param = GetParam();
    ov::Core ov_core;
    skip_if_no_npu(ov_core);
    if (!has_cpu(ov_core)) {
        GTEST_SKIP() << "CPU plugin is not available";
    }

    std::stringstream blob;
    if (param.mixed_blob) {
        // Same setup as the CPU-pinned phase-0 test, but the export compatibility check is off
        auto config = make_phase0_decode_npu_opts();
        config["NPUW_DEVICES"] = "NPU,CPU";
        config["NPUW_SUBMODEL_DEVICE"] = "0:CPU";
        config[ov::enable_profiling.name()] = true;
        blob = compile_and_export(ov_core, build_chunked_prefill_model(), config);
    } else {
        ModelBuilder mb;
        blob = compile_and_export(ov_core, mb.get_model_with_repeated_blocks(), make_profiled_npu_config("NPU"));
    }

    const ov::AnyMap import_config = {ov::enable_profiling(true), {"NPUW_DEVICES", param.imported_devices}};
    ov::CompiledModel imported;
    ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU", import_config));
    if (param.expect_profiling_info) {
        expect_infers_with_profiling(imported);
    } else {
        auto request = imported.create_infer_request();
        ASSERT_NO_THROW(request.infer());
    }
}

INSTANTIATE_TEST_SUITE_P(SerializationTestNPUW,
                         SerializationImportDevicesTestNPUW,
                         ::testing::Values(ImportDevicesCase{"KeepsChildDeviceOfMixedBlob", true, "NPU", false},
                                           ImportDevicesCase{"InvalidDevice", false, "FOO", true},
                                           ImportDevicesCase{"DeviceNoChildUses", false, "CPU", true}),
                         [](const ::testing::TestParamInfo<ImportDevicesCase>& info) {
                             return info.param.name;
                         });

// The saved PERF_COUNT is replayed together with the profiling mode it was compiled for. With
// NPU_PROFILING_TYPE=INFER the graph is compiled without layer instrumentation, so replaying
// PERF_COUNT on a fresh Core (default MODEL mode) must not make the submodels reject their graph.
// A fresh Core has profiling off, so the check must see that both keys were replayed: the reported
// values and non-empty profiling info.
TEST(SerializationTestNPUW, SavedProfilingFollowsTheCompileTimeProfilingType) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core compile_core;
    skip_if_no_npu(compile_core);
    ASSERT_NO_THROW(
        compile_core.set_property("NPU", ov::intel_npu::profiling_type(ov::intel_npu::ProfilingType::INFER)));

    ModelBuilder mb;
    auto blob = compile_and_export(compile_core, mb.get_model_with_repeated_blocks(), make_profiled_npu_config("NPU"));

    ov::Core import_core;
    ov::CompiledModel imported;
    ASSERT_NO_THROW(imported = import_core.import_model(blob, "NPU"));
    EXPECT_TRUE(imported.get_property(ov::enable_profiling));
    EXPECT_EQ(imported.get_property(ov::intel_npu::profiling_type), ov::intel_npu::ProfilingType::INFER);
    expect_infers_with_profiling(imported);
}

// The profiling mode saved by the export is the one the submodels were compiled with, not the
// Core's current default, which may have changed since the compilation.
TEST(SerializationTestNPUW, ExportSavesTheProfilingTypeOfTheCompiledSubmodels) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core compile_core;
    skip_if_no_npu(compile_core);
    ASSERT_NO_THROW(
        compile_core.set_property("NPU", ov::intel_npu::profiling_type(ov::intel_npu::ProfilingType::INFER)));

    ModelBuilder mb;
    auto compiled =
        compile_core.compile_model(mb.get_model_with_repeated_blocks(), "NPU", make_profiled_npu_config("NPU"));
    ASSERT_NO_THROW(
        compile_core.set_property("NPU", ov::intel_npu::profiling_type(ov::intel_npu::ProfilingType::MODEL)));
    std::stringstream blob;
    ASSERT_NO_THROW(compiled.export_model(blob));

    ov::Core import_core;
    ov::CompiledModel imported;
    ASSERT_NO_THROW(imported = import_core.import_model(blob, "NPU"));
    EXPECT_EQ(imported.get_property(ov::intel_npu::profiling_type), ov::intel_npu::ProfilingType::INFER);
    expect_infers_with_profiling(imported);
}

// A blob which saved no profiling (PERF_COUNT=NO, or a blob exported before the profiling type was
// saved) imports with the Core's profiling settings, as it did before the saved PERF_COUNT was replayed.
TEST(SerializationTestNPUW, ImportWithoutSavedProfilingFollowsTheCoreDefaults) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core compile_core;
    skip_if_no_npu(compile_core);

    ModelBuilder mb;
    auto config = make_profiled_npu_config("NPU");
    config[ov::enable_profiling.name()] = false;
    auto blob = compile_and_export(compile_core, mb.get_model_with_repeated_blocks(), config);

    ov::Core import_core;
    ASSERT_NO_THROW(import_core.set_property(
        "NPU",
        {ov::enable_profiling(true), ov::intel_npu::profiling_type(ov::intel_npu::ProfilingType::INFER)}));
    ov::CompiledModel imported;
    ASSERT_NO_THROW(imported = import_core.import_model(blob, "NPU"));
    EXPECT_TRUE(imported.get_property(ov::enable_profiling));
    expect_infers_with_profiling(imported);
}

// NPU_EXPORT_RAW_BLOB selects the format of a child's exported blob. It must not reach the
// submodels on import, otherwise the next export is unreadable by a default import.
TEST(SerializationTestNPUW, ReExportAfterRawBlobImportOptionStaysReadable) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    ModelBuilder mb;
    auto blob = compile_and_export(ov_core, mb.get_model_with_repeated_blocks(), make_profiled_npu_config("NPU"));

    std::stringstream reexported;
    {
        ov::CompiledModel imported;
        ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU", {ov::intel_npu::export_raw_blob(true)}));
        ASSERT_NO_THROW(imported.export_model(reexported));
    }

    ov::CompiledModel reimported;
    ASSERT_NO_THROW(reimported = ov_core.import_model(reexported, "NPU"));
    auto request = reimported.create_infer_request();
    ASSERT_NO_THROW(request.infer());
}

// A priority which no submodel received (the CPU plugin has no such property) must not be reported.
TEST(SerializationTestNPUW, CpuBackedImportDoesNotReportUnusedPriority) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);
    if (!has_cpu(ov_core)) {
        GTEST_SKIP() << "CPU plugin is not available";
    }

    ModelBuilder mb;
    auto blob = compile_and_export(ov_core, mb.get_model_with_repeated_blocks(), make_profiled_npu_config("CPU"));

    const auto default_priority = ov_core.get_property("NPU", ov::hint::model_priority);
    const auto requested =
        default_priority == ov::hint::Priority::HIGH ? ov::hint::Priority::LOW : ov::hint::Priority::HIGH;
    ov::CompiledModel imported;
    ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU", {ov::hint::model_priority(requested)}));
    EXPECT_EQ(imported.get_property(ov::hint::model_priority), default_priority);
}

// A compile-time-only option given on import must neither be applied nor saved: the blob keeps the
// value it was compiled with, also after a re-export.
TEST(SerializationTestNPUW, ImportKeepsCompiledValueOfCompileTimeOption) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    ModelBuilder mb;
    auto config = make_profiled_npu_config("NPU");
    config["NPU_TILES"] = 1;
    auto blob = compile_and_export(ov_core, mb.get_model_with_repeated_blocks(), config);
    const auto blob_str = blob.str();

    std::stringstream reexported;
    {
        std::stringstream in(blob_str);
        ov::CompiledModel imported;
        ASSERT_NO_THROW(imported = ov_core.import_model(in, "NPU", {{"NPU_TILES", 2}}));
        EXPECT_EQ(imported.get_property("NPU_TILES").as<int64_t>(), 1);
        ASSERT_NO_THROW(imported.export_model(reexported));
    }

    ov::CompiledModel reimported;
    ASSERT_NO_THROW(reimported = ov_core.import_model(reexported, "NPU"));
    EXPECT_EQ(reimported.get_property("NPU_TILES").as<int64_t>(), 1);
}

// A typed priority set at compile time is written in its string form (the blob has no serializer tag
// of its own for it), so the export works and the blob stays readable, also in the compatibility mode.
// The saved priority itself is not restored on import (the submodels use the default one).
TEST(SerializationTestNPUW, TypedPriorityAtCompileTimeExportsAndStaysReadable) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    auto config = make_phase0_decode_npu_opts();
    config["NPUW_ENSURE_COMPATIBILITY"] = "YES";
    config[ov::hint::model_priority.name()] = ov::hint::Priority::HIGH;
    auto blob = compile_and_export(ov_core, build_chunked_prefill_model(), config);

    // The imported model is released before the re-export is imported: weights banks are shared by
    // name, so two live models from the same blob lineage would see duplicated weights bank uids.
    std::stringstream reexported;
    {
        ov::CompiledModel imported;
        ASSERT_NO_THROW(imported = ov_core.import_model(blob, "NPU"));
        EXPECT_EQ(imported.get_property(ov::hint::model_priority), ov::hint::Priority::MEDIUM);
        ASSERT_NO_THROW(imported.export_model(reexported));
    }
    ASSERT_NO_THROW(ov_core.import_model(reexported, "NPU"));
}

// NPU_TURBO and WORKLOAD_TYPE are runtime options which the wrapper reports and the submodels
// use. They must survive a re-export, and the plugin's value is reported when nothing was given.
TEST(SerializationTestNPUW, ImportAppliesTurboAndWorkloadType) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();

    ov::Core ov_core;
    skip_if_no_npu(ov_core);

    const auto supported = ov_core.get_property("NPU", ov::supported_properties);
    const auto is_supported = [&](const std::string& name) {
        return std::any_of(supported.begin(), supported.end(), [&](const ov::PropertyName& p) {
            return p == name;
        });
    };
    if (!is_supported(ov::intel_npu::turbo.name()) || !is_supported(ov::workload_type.name())) {
        GTEST_SKIP() << "NPU_TURBO or WORKLOAD_TYPE is not supported on this platform";
    }

    ModelBuilder mb;
    auto blob = compile_and_export(ov_core, mb.get_model_with_repeated_blocks(), make_profiled_npu_config("NPU"));
    const auto blob_str = blob.str();

    {
        // nothing given: the plugin's values are reported
        std::stringstream in(blob_str);
        ov::CompiledModel imported;
        ASSERT_NO_THROW(imported = ov_core.import_model(in, "NPU"));
        EXPECT_EQ(imported.get_property(ov::intel_npu::turbo), ov_core.get_property("NPU", ov::intel_npu::turbo));
        EXPECT_EQ(imported.get_property(ov::workload_type), ov_core.get_property("NPU", ov::workload_type));
    }

    std::stringstream reexported;
    {
        std::stringstream in(blob_str);
        ov::CompiledModel imported;
        const ov::AnyMap import_config = {ov::intel_npu::turbo(true), ov::workload_type(ov::WorkloadType::EFFICIENT)};
        ASSERT_NO_THROW(imported = ov_core.import_model(in, "NPU", import_config));
        EXPECT_TRUE(imported.get_property(ov::intel_npu::turbo));
        EXPECT_EQ(imported.get_property(ov::workload_type), ov::WorkloadType::EFFICIENT);
        expect_infers_with_profiling(imported);
        ASSERT_NO_THROW(imported.export_model(reexported));
    }

    ov::CompiledModel reimported;
    ASSERT_NO_THROW(reimported = ov_core.import_model(reexported, "NPU"));
    EXPECT_TRUE(reimported.get_property(ov::intel_npu::turbo));
    EXPECT_EQ(reimported.get_property(ov::workload_type), ov::WorkloadType::EFFICIENT);
    expect_infers_with_profiling(reimported);
}
