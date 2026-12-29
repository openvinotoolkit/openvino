// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <vector>

#include "llm_test_helpers.hpp"
#include "openvino/runtime/properties.hpp"

namespace {
using ov::test::npuw::MockSubCompiledModel;
using ov::test::npuw::NullPlugin;

// Stage that records the full-weight export report of a stage that may have failed over after an offline compile
class ExportCheckSubCompiledModel final : public MockSubCompiledModel {
public:
    using MockSubCompiledModel::MockSubCompiledModel;

    void warn_offline_weights_unimportable() const override {
        ++check_calls;
    }

    std::shared_ptr<ov::npuw::weights::Bank> get_weights_bank() const override {
        return m_bank;
    }

    // all stages of a model share one (empty) bank, which the wrapper needs to export
    std::shared_ptr<ov::npuw::weights::Bank> m_bank;

    mutable std::size_t check_calls = 0;
};

class LLMCompiledModelExportTest : public ::testing::Test {
protected:
    // Prefill, two generate variants (pyramid) and the shared LM head: every kind of stage LLMCompiledModel writes
    std::unique_ptr<ov::npuw::LLMCompiledModel> create_compiled_model(bool with_weights) {
        ov::AnyMap props = {{"NPUW_LLM", "YES"},
                            {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                            {"NPUW_LLM_MIN_RESPONSE_LEN", "128"},
                            {"NPUW_LLM_GENERATE_PYRAMID", "YES"},
                            {"NPUW_LLM_SHARED_HEAD", "YES"}};
        if (with_weights) {
            props[ov::cache_mode.name()] = ov::CacheMode::OPTIMIZE_SPEED;
        }
        auto factory = [this](const std::shared_ptr<ov::Model>& model,
                              const std::shared_ptr<const ov::IPlugin>& plugin,
                              const ov::AnyMap& props) -> std::shared_ptr<ov::npuw::ICompiledModel_v0> {
            auto stage = std::make_shared<ExportCheckSubCompiledModel>(model, plugin, props);
            stage->m_bank = m_bank;
            m_stages.push_back(stage);
            return stage;
        };
        return std::make_unique<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_llm_test_model(),
                                                            std::make_shared<NullPlugin>(),
                                                            props,
                                                            factory);
    }

    std::shared_ptr<ov::npuw::weights::Bank> m_bank =
        std::make_shared<ov::npuw::weights::Bank>(nullptr, "CPU", "export-test-bank");
    std::vector<std::shared_ptr<ExportCheckSubCompiledModel>> m_stages;
};

// The wrapper writes the shared weights bank, so every stage reports on it before the full-weight export
TEST_F(LLMCompiledModelExportTest, FullWeightExportChecksEveryStage) {
    constexpr std::size_t kStages = 4u;  // prefill + 2 generate variants + lm head
    auto compiled = create_compiled_model(true);
    ASSERT_EQ(m_stages.size(), kStages);

    std::stringstream blob;
    ASSERT_NO_THROW(compiled->export_model(blob));
    for (const auto& stage : m_stages) {
        EXPECT_EQ(stage->check_calls, 1u);
    }
}

// Weightless export writes no bank, so nothing has to be checked
TEST_F(LLMCompiledModelExportTest, WeightlessExportDoesNotCheckStages) {
    auto compiled = create_compiled_model(false);
    ASSERT_EQ(m_stages.size(), 4u);
    std::stringstream blob;
    ASSERT_NO_THROW(compiled->export_model(blob));
    for (const auto& stage : m_stages) {
        EXPECT_EQ(stage->check_calls, 0u);
    }
}

}  // namespace
