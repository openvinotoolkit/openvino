// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npuw_private_properties.hpp"

namespace {

struct ConfigAssertionCase {
    std::string test_name;
    ::intel_npu::Config::ConfigMap options;
    std::function<void(const ::intel_npu::Config&)> verify;
};

using Case = ConfigAssertionCase;

std::shared_ptr<const ::intel_npu::OptionsDesc> make_options_desc() {
    auto desc = std::make_shared<::intel_npu::OptionsDesc>();
    ::intel_npu::registerNPUWOptions(*desc);
    ::intel_npu::registerNPUWLLMOptions(*desc);
    ::intel_npu::registerNPUWKokoroOptions(*desc);
    ::intel_npu::registerNPUWBagelOptions(*desc);
    return desc;
}

::intel_npu::Config make_config(const ::intel_npu::Config::ConfigMap& options = {}) {
    ::intel_npu::Config cfg(make_options_desc());
    cfg.update(options);
    return cfg;
}

template <class Opt>
Case bool_case(std::string test_name, std::string value, bool expected) {
    return {std::move(test_name),
            {{std::string(Opt::key()), std::move(value)}},
            [expected](const ::intel_npu::Config& cfg) {
                EXPECT_EQ(cfg.get<Opt>(), expected);
            }};
}

template <class Opt>
Case string_case(std::string test_name, std::string value, std::string expected) {
    return {std::move(test_name),
            {{std::string(Opt::key()), std::move(value)}},
            [expected = std::move(expected)](const ::intel_npu::Config& cfg) {
                EXPECT_EQ(cfg.get<Opt>(), expected);
            }};
}

template <class Opt, class ValueT>
Case numeric_case(std::string test_name, std::string value, ValueT expected) {
    return {std::move(test_name),
            {{std::string(Opt::key()), std::move(value)}},
            [expected](const ::intel_npu::Config& cfg) {
                EXPECT_EQ(cfg.get<Opt>(), expected);
            }};
}

template <class Opt>
Case double_case(std::string test_name, std::string value, double expected) {
    return {std::move(test_name),
            {{std::string(Opt::key()), std::move(value)}},
            [expected](const ::intel_npu::Config& cfg) {
                EXPECT_DOUBLE_EQ(cfg.get<Opt>(), expected);
            }};
}

template <class Opt>
Case enum_case(std::string test_name, std::string value, std::string expected) {
    return {std::move(test_name),
            {{std::string(Opt::key()), std::move(value)}},
            [expected = std::move(expected)](const ::intel_npu::Config& cfg) {
                EXPECT_EQ(cfg.getString<Opt>(), expected);
            }};
}

std::vector<Case> make_cases() {
    std::vector<Case> cases = {
        bool_case<::intel_npu::NPU_USE_NPUW>("NPU_USE_NPUW", "YES", true),
        string_case<::intel_npu::NPUW_DEVICES>("NPUW_DEVICES", "CPU,NPU", "CPU,NPU"),
        string_case<::intel_npu::NPUW_SUBMODEL_DEVICE>("NPUW_SUBMODEL_DEVICE", "0:CPU,last:NPU", "0:CPU,last:NPU"),
        string_case<::intel_npu::NPUW_WEIGHTS_BANK>("NPUW_WEIGHTS_BANK", "shared-bank", "shared-bank"),
        string_case<::intel_npu::NPUW_WEIGHTS_BANK_ALLOC>("NPUW_WEIGHTS_BANK_ALLOC", "CPU", "CPU"),
        string_case<::intel_npu::NPUW_CACHE_DIR>("NPUW_CACHE_DIR", "/tmp/npuw-cache", "/tmp/npuw-cache"),
        string_case<::intel_npu::NPUW_ONLINE_PIPELINE>("NPUW_ONLINE_PIPELINE", "SPATIAL", "SPATIAL"),
        string_case<::intel_npu::NPUW_ONLINE_AVOID>("NPUW_ONLINE_AVOID", "Op:Select/NPU", "Op:Select/NPU"),
        string_case<::intel_npu::NPUW_ONLINE_ISOLATE>("NPUW_ONLINE_ISOLATE", "Op:Select/compute", "Op:Select/compute"),
        string_case<::intel_npu::NPUW_ONLINE_NO_FOLD>("NPUW_ONLINE_NO_FOLD", "compute", "compute"),
        numeric_case<::intel_npu::NPUW_ONLINE_MIN_SIZE>("NPUW_ONLINE_MIN_SIZE", "12", std::size_t{12}),
        numeric_case<::intel_npu::NPUW_ONLINE_KEEP_BLOCKS>("NPUW_ONLINE_KEEP_BLOCKS", "2", std::size_t{2}),
        numeric_case<::intel_npu::NPUW_ONLINE_KEEP_BLOCK_SIZE>("NPUW_ONLINE_KEEP_BLOCK_SIZE", "4", std::size_t{4}),
        string_case<::intel_npu::NPUW_ONLINE_DUMP_PLAN>("NPUW_ONLINE_DUMP_PLAN", "/tmp/plan.xml", "/tmp/plan.xml"),
        string_case<::intel_npu::NPUW_PLAN>("NPUW_PLAN", "/tmp/plan.xml", "/tmp/plan.xml"),
        bool_case<::intel_npu::NPUW_FOLD>("NPUW_FOLD", "YES", true),
        string_case<::intel_npu::NPUW_FOLD_ONLY>("NPUW_FOLD_ONLY", "attn,compute", "attn,compute"),
        bool_case<::intel_npu::NPUW_CWAI>("NPUW_CWAI", "YES", true),
        bool_case<::intel_npu::NPUW_DQ>("NPUW_DQ", "YES", true),
        bool_case<::intel_npu::NPUW_DQ_FULL>("NPUW_DQ_FULL", "NO", false),
        string_case<::intel_npu::NPUW_PMM>("NPUW_PMM", "0,2", "0,2"),
        bool_case<::intel_npu::NPUW_MM_GATED>("NPUW_MM_GATED", "NO", false),
        bool_case<::intel_npu::NPUW_SLICE_OUT>("NPUW_SLICE_OUT", "YES", true),
        bool_case<::intel_npu::NPUW_F16IC>("NPUW_F16IC", "NO", false),
        string_case<::intel_npu::NPUW_DCOFF_TYPE>("NPUW_DCOFF_TYPE", "f16", "f16"),
        bool_case<::intel_npu::NPUW_DCOFF_SCALE>("NPUW_DCOFF_SCALE", "YES", true),
        bool_case<::intel_npu::NPUW_FUNCALL_FOR_ALL>("NPUW_FUNCALL_FOR_ALL", "YES", true),
        bool_case<::intel_npu::NPUW_HOST_GATHER>("NPUW_HOST_GATHER", "NO", false),
        bool_case<::intel_npu::NPUW_SPATIAL>("NPUW_SPATIAL", "YES", true),
        numeric_case<::intel_npu::NPUW_SPATIAL_NWAY>("NPUW_SPATIAL_NWAY", "16", std::size_t{16}),
        bool_case<::intel_npu::NPUW_SPATIAL_DYN>("NPUW_SPATIAL_DYN", "NO", false),
        numeric_case<::intel_npu::NPUW_MOE_TOKEN_CHUNK_SIZE>("NPUW_MOE_TOKEN_CHUNK_SIZE", "32", uint64_t{32}),
        numeric_case<::intel_npu::NPUW_MOE_POOL_SIZE>("NPUW_MOE_POOL_SIZE", "4", std::size_t{4}),
        string_case<::intel_npu::NPUW_ATTN>("NPUW_ATTN", "HFA", "HFA"),
        bool_case<::intel_npu::NPUW_ATTN_DYN>("NPUW_ATTN_DYN", "NO", false),
        bool_case<::intel_npu::NPUW_ATTN_NO_COPY>("NPUW_ATTN_NO_COPY", "YES", true),
        bool_case<::intel_npu::NPUW_ATTN_HFA_FUSED>("NPUW_ATTN_HFA_FUSED", "YES", true),
        bool_case<::intel_npu::NPUW_PARALLEL_COMPILE>("NPUW_PARALLEL_COMPILE", "YES", true),
        bool_case<::intel_npu::NPUW_ENSURE_COMPATIBILITY>("NPUW_ENSURE_COMPATIBILITY", "YES", true),
        bool_case<::intel_npu::NPUW_FUNCALL_ASYNC>("NPUW_FUNCALL_ASYNC", "YES", true),
        bool_case<::intel_npu::NPUW_UNFOLD_IREQS>("NPUW_UNFOLD_IREQS", "YES", true),
        bool_case<::intel_npu::NPUW_WEIGHTS_BANK_NONCOHERENT>("NPUW_WEIGHTS_BANK_NONCOHERENT", "NO", false),
        bool_case<::intel_npu::NPUW_WEIGHTS_BANK_NONCOHERENT>("NPUW_WEIGHTS_BANK_NONCOHERENT_yes", "YES", true),
        Case{"NPUW_WEIGHTS_BANK_NONCOHERENT_default_on", {}, [](const ::intel_npu::Config& cfg) {
                 EXPECT_TRUE(cfg.get<::intel_npu::NPUW_WEIGHTS_BANK_NONCOHERENT>());
             }},
        bool_case<::intel_npu::NPUW_FALLBACK_EXEC>("NPUW_FALLBACK_EXEC", "NO", false),
        bool_case<::intel_npu::NPUW_ACC_CHECK>("NPUW_ACC_CHECK", "YES", true),
        double_case<::intel_npu::NPUW_ACC_THRESH>("NPUW_ACC_THRESH", "0.25", 0.25),
        string_case<::intel_npu::NPUW_ACC_DEVICE>("NPUW_ACC_DEVICE", "CPU", "CPU"),
        bool_case<::intel_npu::NPUW_GQA>("NPUW_GQA", "YES", true),
        bool_case<::intel_npu::NPUW_PA>("NPUW_PA", "YES", true),
        bool_case<::intel_npu::NPUW_UNQDQ>("NPUW_UNQDQ", "YES", true),
        bool_case<::intel_npu::NPUW_LLM>("NPUW_LLM", "YES", true),
        numeric_case<::intel_npu::NPUW_LLM_BATCH_DIM>("NPUW_LLM_BATCH_DIM", "1", uint32_t{1}),
        numeric_case<::intel_npu::NPUW_LLM_SEQ_LEN_DIM>("NPUW_LLM_SEQ_LEN_DIM", "3", uint32_t{3}),
        numeric_case<::intel_npu::NPUW_LLM_MAX_PROMPT_LEN>("NPUW_LLM_MAX_PROMPT_LEN", "2048", uint32_t{2048}),
        numeric_case<::intel_npu::NPUW_LLM_MAX_GENERATION_TOKEN_LEN>("NPUW_LLM_MAX_GENERATION_TOKEN_LEN",
                                                                     "8",
                                                                     uint32_t{8}),
        numeric_case<::intel_npu::NPUW_LLM_MIN_RESPONSE_LEN>("NPUW_LLM_MIN_RESPONSE_LEN", "192", uint32_t{192}),
        numeric_case<::intel_npu::NPUW_LLM_MAX_LORA_RANK>("NPUW_LLM_MAX_LORA_RANK", "64", uint32_t{64}),
        bool_case<::intel_npu::NPUW_LLM_OPTIMIZE_V_TENSORS>("NPUW_LLM_OPTIMIZE_V_TENSORS", "NO", false),
        bool_case<::intel_npu::NPUW_LLM_OPTIMIZE_LINCACHE_LAYOUT>("NPUW_LLM_OPTIMIZE_LINCACHE_LAYOUT", "NO", false),
        bool_case<::intel_npu::NPUW_LLM_OPTIMIZE_FP8>("NPUW_LLM_OPTIMIZE_FP8", "YES", true),
        bool_case<::intel_npu::NPUW_LLM_CACHE_ROPE>("NPUW_LLM_CACHE_ROPE", "NO", false),
        enum_case<::intel_npu::NPUW_LLM_PREFILL_MOE_HINT>("NPUW_LLM_PREFILL_MOE_HINT", "HOST_ROUTED", "HOST_ROUTED"),
        enum_case<::intel_npu::NPUW_LLM_GENERATE_MOE_HINT>("NPUW_LLM_GENERATE_MOE_HINT",
                                                           "DEVICE_ROUTED",
                                                           "DEVICE_ROUTED"),
        enum_case<::intel_npu::NPUW_LLM_PREFILL_MOE_HINT>("NPUW_LLM_PREFILL_MOE_HINT_FUSED", "FUSED", "FUSED"),
        enum_case<::intel_npu::NPUW_LLM_GENERATE_MOE_HINT>("NPUW_LLM_GENERATE_MOE_HINT_FUSED", "FUSED", "FUSED"),
        bool_case<::intel_npu::NPUW_LLM_GENERATE_PYRAMID>("NPUW_LLM_GENERATE_PYRAMID", "YES", true),
        numeric_case<::intel_npu::NPUW_LLM_PREFILL_CHUNK_SIZE>("NPUW_LLM_PREFILL_CHUNK_SIZE", "256", uint64_t{256}),
        bool_case<::intel_npu::NPUW_LLM_ENABLE_PREFIX_CACHING>("NPUW_LLM_ENABLE_PREFIX_CACHING", "YES", true),
        numeric_case<::intel_npu::NPUW_LLM_PREFIX_CACHING_BLOCK_SIZE>("NPUW_LLM_PREFIX_CACHING_BLOCK_SIZE",
                                                                      "128",
                                                                      uint64_t{128}),
        numeric_case<::intel_npu::NPUW_LLM_PREFIX_CACHING_MAX_NUM_BLOCKS>(
            "NPUW_LLM_PREFIX_CACHING_MAX_NUM_BLOCKS",
            "32",
            uint64_t{32}),
        bool_case<::intel_npu::NPUW_LLM_ENABLE_CONTINUOUS_PREFILL>("NPUW_LLM_ENABLE_CONTINUOUS_PREFILL", "NO", false),
        enum_case<::intel_npu::NPUW_LLM_PREFILL_HINT>("NPUW_LLM_PREFILL_HINT", "STATIC", "STATIC"),
        enum_case<::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT>("NPUW_LLM_PREFILL_ATTENTION_HINT",
                                                                "DYNAMIC",
                                                                "DYNAMIC"),
        enum_case<::intel_npu::NPUW_LLM_GENERATE_HINT>("NPUW_LLM_GENERATE_HINT", "BEST_PERF", "BEST_PERF"),
        enum_case<::intel_npu::NPUW_LLM_GENERATE_ATTENTION_HINT>("NPUW_LLM_GENERATE_ATTENTION_HINT",
                                                                 "PYRAMID",
                                                                 "PYRAMID"),
        bool_case<::intel_npu::NPUW_LLM_SHARED_HEAD>("NPUW_LLM_SHARED_HEAD", "NO", false),
        bool_case<::intel_npu::NPUW_WHISPER>("NPUW_WHISPER", "YES", true),
        numeric_case<::intel_npu::NPUW_WHISPER_EOS_TOKEN>("NPUW_WHISPER_EOS_TOKEN", "42", uint64_t{42}),
        bool_case<::intel_npu::NPUW_EAGLE>("NPUW_EAGLE", "YES", true),
        bool_case<::intel_npu::NPUW_TEXT_EMBED>("NPUW_TEXT_EMBED", "YES", true),
        bool_case<::intel_npu::NPUW_KOKORO>("NPUW_KOKORO", "YES", true),
        numeric_case<::intel_npu::NPUW_KOKORO_BLOCK_SIZE>("NPUW_KOKORO_BLOCK_SIZE", "256", uint64_t{256}),
        numeric_case<::intel_npu::NPUW_KOKORO_OVERLAP_SIZE>("NPUW_KOKORO_OVERLAP_SIZE", "32", uint64_t{32}),
        bool_case<::intel_npu::NPUW_BAGEL>("NPUW_BAGEL", "YES", true),
        string_case<::intel_npu::NPUW_BAGEL_SEQ_BUCKETS>("NPUW_BAGEL_SEQ_BUCKETS", "2,512", "2,512"),
        string_case<::intel_npu::NPUW_BAGEL_KV_BUCKETS>("NPUW_BAGEL_KV_BUCKETS", "1024,4096", "1024,4096"),
        bool_case<::intel_npu::NPUW_BAGEL_FOLD_MASK>("NPUW_BAGEL_FOLD_MASK", "NO", false),
        numeric_case<::intel_npu::NPUW_BAGEL_MAX_LM_VARIANTS>("NPUW_BAGEL_MAX_LM_VARIANTS", "2", uint64_t{2}),
        {"NPUW_WEIGHTS_HANDLE_PROVIDER",
         {},
         [](const ::intel_npu::Config&) {
             EXPECT_EQ(std::string(ov::intel_npu::npuw::weights_handle_provider.name()),
                       "NPUW_WEIGHTS_HANDLE_PROVIDER");
         }},
    };

#ifdef NPU_PLUGIN_DEVELOPER_BUILD
    cases.push_back(bool_case<::intel_npu::NPUW_DUMP_FULL>("NPUW_DUMP_FULL", "YES", true));
    cases.push_back(string_case<::intel_npu::NPUW_DUMP_SUBS>("NPUW_DUMP_SUBS", "YES", "YES"));
    cases.push_back(string_case<::intel_npu::NPUW_DUMP_SUBS_DIR>("NPUW_DUMP_SUBS_DIR", "/tmp/dumps", "/tmp/dumps"));
    cases.push_back(string_case<::intel_npu::NPUW_DUMP_SUBS_ON_FAIL>("NPUW_DUMP_SUBS_ON_FAIL", "last", "last"));
    cases.push_back(string_case<::intel_npu::NPUW_DUMP_IO>("NPUW_DUMP_IO", "0,last", "0,last"));
    cases.push_back(bool_case<::intel_npu::NPUW_DUMP_IO_ITERS>("NPUW_DUMP_IO_ITERS", "YES", true));
#endif

    return cases;
}

class SmokeTest : public ::testing::TestWithParam<Case> {};

TEST_P(SmokeTest, ParsesDocumentedOption) {
    auto cfg = make_config(GetParam().options);
    GetParam().verify(cfg);
}

std::string case_name(const testing::TestParamInfo<Case>& info) {
    return info.param.test_name;
}

INSTANTIATE_TEST_SUITE_P(NPUWOptions, SmokeTest, ::testing::ValuesIn(make_cases()), case_name);

TEST(NPUWConfigOptionsSmokeTest, AttentionHintDefaultsCanDifferPerOption) {
    const auto cfg = make_config();

    EXPECT_EQ(cfg.getString<::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT>(), "PYRAMID");
    EXPECT_EQ(cfg.getString<::intel_npu::NPUW_LLM_GENERATE_ATTENTION_HINT>(), "STATIC");
}

// The scoring tags are ordinary exposed options and must parse and survive a
// config string round trip like any other.
TEST(NPUWConfigOptionsSmokeTest, ScoringTagsSurviveConfigStringRoundTrip) {
    const auto cfg = make_config({{"NPUW_TEXT_RERANK", "YES"}, {"NPUW_TEXT_EMBED", "YES"}});

    ::intel_npu::Config restored(make_options_desc());
    restored.fromString(cfg.toString());

    EXPECT_TRUE(restored.get<::intel_npu::NPUW_TEXT_RERANK>());
    EXPECT_TRUE(restored.get<::intel_npu::NPUW_TEXT_EMBED>());
}

TEST(NPUWConfigOptionsSmokeTest, BagelEnableOptionIsCached) {
    bool found = false;
    ::intel_npu::for_each_cached_npuw_option([&](auto tag) {
        using Opt = typename decltype(tag)::type;
        if (std::string(Opt::key()) == "NPUW_BAGEL") {
            found = true;
        }
    });
    EXPECT_TRUE(found);
}

// OPENVINO_NPUW_WC_WEIGHTS mirrors NPUW_WEIGHTS_BANK_NONCOHERENT: an explicitly set property wins over the
// environment variable, which wins over the default (YES).
class NoncoherentEnvTest : public ::testing::Test {
protected:
    static constexpr const char* kEnv = "OPENVINO_NPUW_WC_WEIGHTS";

    static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
        ASSERT_EQ(0, _putenv_s(name, value)) << "failed to set " << name;
#else
        ASSERT_EQ(0, setenv(name, value, 1)) << "failed to set " << name;
#endif
    }

    static void unsetEnv(const char* name) {
#ifdef _WIN32
        ASSERT_EQ(0, _putenv_s(name, "")) << "failed to unset " << name;  // an empty value removes the variable
#else
        ASSERT_EQ(0, unsetenv(name)) << "failed to unset " << name;
#endif
    }

    // Keep a value inherited from the process environment, so these tests neither depend on nor destroy it
    void SetUp() override {
        if (const char* inherited = std::getenv(kEnv)) {
            m_inherited = inherited;
        }
        unsetEnv(kEnv);
    }

    void TearDown() override {
        if (m_inherited.has_value()) {
            setEnv(kEnv, m_inherited->c_str());
        } else {
            unsetEnv(kEnv);
        }
    }

    std::optional<std::string> m_inherited;

    static bool resolve(const ::intel_npu::Config::ConfigMap& props) {
        ::intel_npu::Config cfg(make_options_desc());
        cfg.parseEnvVars();
        cfg.update(props);
        return cfg.get<::intel_npu::NPUW_WEIGHTS_BANK_NONCOHERENT>();
    }
};

TEST_F(NoncoherentEnvTest, DefaultWithoutEnvOrProperty) {
    unsetEnv(kEnv);
    EXPECT_TRUE(resolve({}));
}

TEST_F(NoncoherentEnvTest, EnvOnly) {
    setEnv(kEnv, "0");
    EXPECT_FALSE(resolve({}));
    setEnv(kEnv, "1");
    EXPECT_TRUE(resolve({}));
}

TEST_F(NoncoherentEnvTest, PropertyOnly) {
    unsetEnv(kEnv);
    EXPECT_FALSE(resolve({{"NPUW_WEIGHTS_BANK_NONCOHERENT", "NO"}}));
}

TEST_F(NoncoherentEnvTest, PropertyOverridesEnv) {
    setEnv(kEnv, "0");
    EXPECT_TRUE(resolve({{"NPUW_WEIGHTS_BANK_NONCOHERENT", "YES"}}));
    setEnv(kEnv, "1");
    EXPECT_FALSE(resolve({{"NPUW_WEIGHTS_BANK_NONCOHERENT", "NO"}}));
}

TEST_F(NoncoherentEnvTest, InvalidEnvIsIgnored) {
    // Not a boolean: ignored with a warning, the default (YES) stays. The previous parser treated it as "off".
    setEnv(kEnv, "maybe");
    EXPECT_TRUE(resolve({}));
}

// Spellings of the common bool parser (case-insensitive). "on" used to count as off in the previous parser.
TEST_F(NoncoherentEnvTest, CommonBoolSpellings) {
    for (const char* on : {"YES", "yes", "TRUE", "true", "ON", "on", "1"}) {
        SCOPED_TRACE(on);
        setEnv(kEnv, on);
        EXPECT_TRUE(resolve({{"NPUW_WEIGHTS_BANK_NONCOHERENT", "YES"}}));
        EXPECT_TRUE(resolve({}));
    }
    for (const char* off : {"NO", "no", "FALSE", "false", "OFF", "off", "0"}) {
        SCOPED_TRACE(off);
        setEnv(kEnv, off);
        EXPECT_FALSE(resolve({}));
    }
}

// An inherited process setting survives the fixture: TearDown() puts back what SetUp() found
TEST_F(NoncoherentEnvTest, TearDownRestoresInheritedValue) {
    setEnv(kEnv, "0");
    TearDown();
    const char* after = std::getenv(kEnv);
    ASSERT_EQ(m_inherited.has_value(), after != nullptr);
    if (m_inherited.has_value()) {
        EXPECT_EQ(*m_inherited, std::string(after));
    }
}

// All combinations of the environment variable (unset / 0 / 1) and the property (unset / NO / YES).
// Expected: property if set, else environment variable if set, else the default (YES).
TEST_F(NoncoherentEnvTest, AllEnvAndPropertyCombinations) {
    struct Combo {
        const char* env;       // nullptr = unset
        const char* property;  // nullptr = unset
        bool expected;
    };
    const Combo combos[] = {
        {nullptr, nullptr, true},  // neither -> default
        {nullptr, "NO", false},    // property only
        {nullptr, "YES", true},    // property only
        {"0", nullptr, false},     // env only
        {"1", nullptr, true},      // env only
        {"0", "NO", false},        // both, same value
        {"0", "YES", true},        // both, property wins
        {"1", "NO", false},        // both, property wins
        {"1", "YES", true},        // both, same value
    };
    for (const auto& c : combos) {
        SCOPED_TRACE(std::string("env=") + (c.env ? c.env : "<unset>") +
                     " property=" + (c.property ? c.property : "<unset>"));
        if (c.env) {
            setEnv(kEnv, c.env);
        } else {
            unsetEnv(kEnv);
        }
        ::intel_npu::Config::ConfigMap props;
        if (c.property) {
            props["NPUW_WEIGHTS_BANK_NONCOHERENT"] = c.property;
        }
        EXPECT_EQ(resolve(props), c.expected);
    }
}

}  // namespace
