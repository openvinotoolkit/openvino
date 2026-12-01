// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Export/import regression tests: the NPUW options a compiled LLM was built with must be restored from the blob,
// without being passed to import_model again.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>

#include "llm_test_helpers.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

using ov::test::npuw::build_llm_test_model;
using ov::test::npuw::build_whisper_decoder_test_model;

class LLMImportConfigTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_dir = std::filesystem::temp_directory_path() / "npuw_llm_import_config";
        std::filesystem::create_directories(m_dir);
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(m_dir, ec);
    }

    // Compiles the model with the given properties, exports it, and imports it back passing only what import
    // needs (NPUW and the weights location), so every other option has to come from the blob.
    std::pair<ov::CompiledModel, ov::CompiledModel> compile_and_reimport(const std::shared_ptr<ov::Model>& model,
                                                                         const ov::AnyMap& props) {
        const auto xml = m_dir / "model.xml";
        const auto bin = m_dir / "model.bin";
        ov::serialize(model, xml.string(), bin.string());

        auto compiled = m_core.compile_model(m_core.read_model(xml.string(), bin.string()), "NPU", props);

        std::stringstream blob;
        compiled.export_model(blob);
        const ov::AnyMap import_props{{"NPU_USE_NPUW", "YES"}, {ov::weights_path.name(), bin.string()}};
        auto imported = m_core.import_model(blob, "NPU", import_props);
        return {compiled, imported};
    }

    ov::Core m_core;
    std::filesystem::path m_dir;
};

// Base properties for the synthetic models. NPUW_ONLINE_PIPELINE=NONE because of the synthetic model.
ov::AnyMap make_props(const ov::AnyMap& extra) {
    ov::AnyMap props{{"NPU_USE_NPUW", "YES"},
                     {"NPUW_LLM", "YES"},
                     {"NPUW_DEVICES", "CPU"},
                     {"NPUW_ONLINE_PIPELINE", "NONE"}};
    for (const auto& [key, value] : extra) {
        props[key] = value;
    }
    return props;
}

// CACHED options, including string-enum ones, keep their compile-time values after import.
// All values below differ from the option defaults.
TEST_F(LLMImportConfigTest, ImportedModelReportsCompiledOptions) {
    const ov::AnyMap checked{{"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                             {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                             {"NPUW_LLM_PREFILL_HINT", "STATIC"},
                             {"NPUW_LLM_GENERATE_HINT", "BEST_PERF"}};
    auto [compiled, imported] = compile_and_reimport(build_llm_test_model(), make_props(checked));

    for (const auto& [key, value] : checked) {
        SCOPED_TRACE(key);
        EXPECT_EQ(compiled.get_property(key).as<std::string>(), value.as<std::string>());
        EXPECT_EQ(imported.get_property(key).as<std::string>(), value.as<std::string>());
    }
}

// The EOS token is baked into the compiled Whisper model. After import, the reported property must still match
// the one inference uses.
TEST_F(LLMImportConfigTest, ImportedWhisperModelReportsCompiledEosToken) {
    constexpr uint64_t kCustomEosToken = 42;  // differs from the option default
    static_assert(kCustomEosToken != 50257, "the test needs a non-default EOS token");

    const auto props = make_props({{"NPUW_WHISPER", "YES"},
                                   {"NPUW_WHISPER_EOS_TOKEN", std::to_string(kCustomEosToken)},
                                   {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                                   {"NPUW_LLM_MIN_RESPONSE_LEN", "64"}});
    auto [compiled, imported] = compile_and_reimport(build_whisper_decoder_test_model(), props);

    ASSERT_EQ(compiled.get_property("NPUW_WHISPER_EOS_TOKEN").as<uint64_t>(), kCustomEosToken);
    EXPECT_EQ(imported.get_property("NPUW_WHISPER_EOS_TOKEN").as<uint64_t>(), kCustomEosToken);
}

}  // namespace
