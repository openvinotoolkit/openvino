// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pipelines/bagel/bagel_compiled_model.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "llm_test_helpers.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

using ov::test::npuw::MockSubCompiledModel;
using ov::test::npuw::NullPlugin;
using Mode = ov::npuw::BagelCompiledModel::Mode;
using LMKey = ov::npuw::BagelCompiledModel::LMKey;
namespace bagel = ov::npuw::bagel;

// Key strings the inner compile call is expected to carry. Kept as literals so the
// test breaks loudly if an option's public name ever changes.
constexpr const char* kDevices = "NPUW_DEVICES";
constexpr const char* kFold = "NPUW_FOLD";
constexpr const char* kWeightsBank = "NPUW_WEIGHTS_BANK";
constexpr const char* kOnlinePipeline = "NPUW_ONLINE_PIPELINE";
constexpr const char* kSeqBuckets = "NPUW_BAGEL_SEQ_BUCKETS";
constexpr const char* kKvBuckets = "NPUW_BAGEL_KV_BUCKETS";

std::shared_ptr<ov::op::v0::Parameter> make_param(const std::string& name,
                                                  const ov::element::Type& type,
                                                  const ov::PartialShape& shape) {
    auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
    param->output(0).set_names({name});
    return param;
}

// A model with the inputs the BAGEL language model is recognised and reshaped by, and a logits output
std::shared_ptr<ov::Model> make_lm_model() {
    const auto dyn = ov::Dimension::dynamic();
    ov::ParameterVector params{make_param("inputs_embeds", ov::element::f32, {dyn, 8}),
                               make_param("und_index", ov::element::i64, {dyn}),
                               make_param("gen_index", ov::element::i64, {dyn}),
                               make_param("position_ids", ov::element::i64, {dyn}),
                               make_param("timestep", ov::element::f32, {1}),
                               make_param("x_t", ov::element::f32, {dyn, 4}),
                               make_param("vae_position_ids", ov::element::i64, {dyn}),
                               make_param("attention_mask", ov::element::f32, {1, 1, dyn, dyn}),
                               make_param("past_key_values.0.key", ov::element::f32, {1, 2, dyn, 4})};
    auto zero = ov::op::v0::Constant::create(ov::element::f32, {1}, {0.f});
    auto logits = std::make_shared<ov::op::v1::Add>(params[0], zero);
    logits->output(0).set_names({"logits"});
    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(logits), std::make_shared<ov::op::v0::Result>(params[4])},
        params,
        "bagel_language_model");
}

// Language model whose only computation is one attention with the mask input, so the folded and unfolded
// variants can be compared numerically
std::shared_ptr<ov::Model> make_attention_model() {
    const auto dyn = ov::Dimension::dynamic();
    ov::ParameterVector params{make_param("und_index", ov::element::i64, {dyn}),
                               make_param("gen_index", ov::element::i64, {dyn}),
                               make_param("attention_mask", ov::element::f32, {1, 1, dyn, dyn}),
                               make_param("q", ov::element::f32, {1, 2, 4, 4}),
                               make_param("k", ov::element::f32, {1, 2, 8, 4}),
                               make_param("v", ov::element::f32, {1, 2, 8, 4})};
    auto sdpa =
        std::make_shared<ov::op::v13::ScaledDotProductAttention>(params[3], params[4], params[5], params[2], false);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                       params,
                                       "bagel_attention");
}

// q, k and v values for run_attention(): the flat index of the element in the input of that name
using AttentionFill = std::function<float(const std::string&, std::size_t)>;

// Runs a static variant on the CPU plugin with a mask whose rows all equal `mask_row`
std::vector<float> run_attention(const std::shared_ptr<ov::Model>& model,
                                 const std::vector<float>& mask_row,
                                 const AttentionFill& fill = nullptr) {
    ov::Core core;
    auto request =
        core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    for (const auto& input : request.get_compiled_model().inputs()) {
        auto tensor = request.get_tensor(input);
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        const auto name = input.get_any_name();
        if (name == "attention_mask") {
            for (std::size_t i = 0; i < tensor.get_size(); ++i) {
                tensor.data<float>()[i] = mask_row[i % mask_row.size()];
            }
        } else if (name == "q" || name == "k" || name == "v") {
            for (std::size_t i = 0; i < tensor.get_size(); ++i) {
                tensor.data<float>()[i] =
                    fill ? fill(name, i) : std::sin(0.37f * static_cast<float>(i) + (name == "v" ? 1.f : 0.f));
            }
        }
    }
    request.infer();
    const auto out = request.get_output_tensor();
    return std::vector<float>(out.data<float>(), out.data<float>() + out.get_size());
}

std::vector<float> repeat_rows(const std::vector<float>& row, std::size_t rows) {
    std::vector<float> mask;
    for (std::size_t r = 0; r < rows; ++r) {
        mask.insert(mask.end(), row.begin(), row.end());
    }
    return mask;
}

// Without und_index and gen_index the model is compiled once per input shape
std::shared_ptr<ov::Model> make_plain_model() {
    auto param = make_param("pixels", ov::element::f32, {1, 3, ov::Dimension::dynamic(), ov::Dimension::dynamic()});
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(param)},
                                       ov::ParameterVector{param},
                                       "bagel_vision");
}

struct CompileCall {
    ov::AnyMap props;
    std::shared_ptr<ov::Model> model;
};

class RecordingFactory {
public:
    ov::npuw::BagelCompiledModel::CompiledModelFactory make_factory() {
        return [this](const std::shared_ptr<ov::Model>& model,
                      const std::shared_ptr<const ov::IPlugin>& plugin,
                      const ov::AnyMap& props) -> std::shared_ptr<ov::ICompiledModel> {
            m_calls.push_back({props, model});
            return std::make_shared<MockSubCompiledModel>(model, plugin, props);
        };
    }

    const std::vector<CompileCall>& calls() const {
        return m_calls;
    }

    const CompileCall& only_call() const {
        OPENVINO_ASSERT(m_calls.size() == 1u, "Expected a single compile call");
        return m_calls.front();
    }

private:
    std::vector<CompileCall> m_calls;
};

class BagelCompiledModelTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_plugin = std::make_shared<NullPlugin>();
    }

    static ov::AnyMap base_props() {
        return {{kSeqBuckets, "4,8"}, {kKvBuckets, "4,8"}};
    }

    std::unique_ptr<ov::npuw::BagelCompiledModel> create_compiled_model(const std::shared_ptr<ov::Model>& model,
                                                                        const ov::AnyMap& extra_props,
                                                                        RecordingFactory& recorder) const {
        auto props = base_props();
        for (const auto& [key, value] : extra_props) {
            props[key] = value;
        }
        return std::make_unique<ov::npuw::BagelCompiledModel>(model, m_plugin, props, recorder.make_factory());
    }

    std::shared_ptr<ov::IPlugin> m_plugin;
};

// --- Mode detection ---------------------------------------------------------

TEST_F(BagelCompiledModelTest, LanguageModelIsDetectedFromUndAndGenIndexInputs) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {}, recorder);

    EXPECT_EQ(compiled->mode(), Mode::LANGUAGE_MODEL);
    EXPECT_TRUE(recorder.calls().empty()) << "variants are compiled on first use";
}

TEST_F(BagelCompiledModelTest, ModelWithoutIndexInputsRunsPerShape) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_plain_model(), {}, recorder);

    EXPECT_EQ(compiled->mode(), Mode::PER_SHAPE);
    EXPECT_TRUE(recorder.calls().empty());
}

TEST_F(BagelCompiledModelTest, ReportsOptimalNumberOfInferRequestsWithoutCompilingAVariant) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {}, recorder);

    // AsyncInferQueue reads the value after checking that the property is listed
    const auto supported = compiled->get_property(ov::supported_properties.name()).as<std::vector<ov::PropertyName>>();
    EXPECT_NE(std::find(supported.begin(), supported.end(), ov::optimal_number_of_infer_requests), supported.end());
    EXPECT_EQ(compiled->get_property(ov::optimal_number_of_infer_requests.name()).as<uint32_t>(), 1u);
    EXPECT_TRUE(recorder.calls().empty());
}

// --- Language-model variants ------------------------------------------------

TEST_F(BagelCompiledModelTest, LanguageModelVariantGetsSharedBankAndFoldedLayersByDefault) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {}, recorder);

    ASSERT_NO_THROW(compiled->lm_variant({4, 1, 4}));

    const auto& props = recorder.only_call().props;
    EXPECT_EQ(props.at(kDevices).as<std::string>(), "NPU");
    EXPECT_EQ(props.at(kFold).as<std::string>(), "YES");
    EXPECT_EQ(props.at("NPUW_FUNCALL_FOR_ALL").as<std::string>(), "YES");
    EXPECT_FALSE(props.at(kWeightsBank).as<std::string>().empty());
    // The BAGEL options configure the wrapper only
    EXPECT_EQ(props.count(kSeqBuckets), 0u);
    EXPECT_EQ(props.count(kKvBuckets), 0u);
}

TEST_F(BagelCompiledModelTest, UserPropertiesOverrideDefaults) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {{kDevices, "CPU"}}, recorder);

    compiled->lm_variant({4, 1, 4});

    EXPECT_EQ(recorder.only_call().props.at(kDevices).as<std::string>(), "CPU");
}

TEST_F(BagelCompiledModelTest, LanguageModelVariantIsReshapedToItsBucketShapes) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {}, recorder);

    compiled->lm_variant({4, 1, 8});  // S=4 rows, 1 generation token, 8 KV rows

    const auto& model = recorder.only_call().model;
    EXPECT_EQ(model->input("inputs_embeds").get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(model->input("und_index").get_shape(), (ov::Shape{3}));
    EXPECT_EQ(model->input("gen_index").get_shape(), (ov::Shape{1}));
    EXPECT_EQ(model->input("position_ids").get_shape(), (ov::Shape{4}));
    EXPECT_EQ(model->input("x_t").get_shape(), (ov::Shape{1, 4}));
    EXPECT_EQ(model->input("vae_position_ids").get_shape(), (ov::Shape{1}));
    EXPECT_EQ(model->input("attention_mask").get_shape(), (ov::Shape{1, 1, 4, 12}));
    EXPECT_EQ(model->input("past_key_values.0.key").get_shape(), (ov::Shape{1, 2, 8, 4}));
}

TEST_F(BagelCompiledModelTest, LogitsAreKeptOnlyInTheDecodeSequenceBucket) {
    const auto has_logits = [](const std::shared_ptr<ov::Model>& model) {
        const auto outputs = model->outputs();
        return std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
            return output.get_names().count("logits") > 0;
        });
    };
    struct Case {
        const char* seq_buckets;
        std::size_t decode_bucket;  // one decode token plus the dummy generation token
        std::size_t larger_bucket;
    };
    // With "1,2,64" the smallest bucket cannot hold a decode call, the second one does
    for (const auto& c : {Case{"4,8", 4, 8}, Case{"1,2,64", 2, 64}}) {
        RecordingFactory recorder;
        const auto compiled = create_compiled_model(make_lm_model(), {{kSeqBuckets, c.seq_buckets}}, recorder);
        ASSERT_EQ(compiled->seq_bucket(2), c.decode_bucket) << c.seq_buckets;

        compiled->lm_variant({c.decode_bucket, 1, 4});
        compiled->lm_variant({c.larger_bucket, 1, 4});

        ASSERT_EQ(recorder.calls().size(), 2u);
        EXPECT_TRUE(has_logits(recorder.calls()[0].model)) << c.seq_buckets;
        EXPECT_FALSE(has_logits(recorder.calls()[1].model)) << "only decode-sized calls read logits, " << c.seq_buckets;
    }
}

TEST_F(BagelCompiledModelTest, VariantsAreCompiledOncePerKey) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {}, recorder);

    const auto first = compiled->lm_variant({4, 1, 4});
    EXPECT_EQ(compiled->lm_variant({4, 1, 4})._ptr, first._ptr);
    EXPECT_EQ(recorder.calls().size(), 1u);

    compiled->lm_variant({4, 2, 4});  // another number of generation tokens is another variant
    EXPECT_EQ(recorder.calls().size(), 2u);
    compiled->lm_variant({4, 2, 4, true});  // so is the same call with the mask folded
    EXPECT_EQ(recorder.calls().size(), 3u);
}

// --- Properties -------------------------------------------------------------

TEST_F(BagelCompiledModelTest, PropertiesThatCannotChangeAfterCompilationAreRejectedAndForgotten) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {}, recorder);

    EXPECT_ANY_THROW(compiled->set_property({{kDevices, "CPU"}}));  // no variant exists yet
    compiled->lm_variant({4, 1, 4});
    EXPECT_ANY_THROW(compiled->set_property({{kDevices, "CPU"}}));  // a variant exists
    compiled->lm_variant({8, 1, 4});

    ASSERT_EQ(recorder.calls().size(), 2u);
    EXPECT_EQ(recorder.calls()[0].props.at(kDevices).as<std::string>(), "NPU");
    EXPECT_EQ(recorder.calls()[1].props.at(kDevices).as<std::string>(), "NPU");
    EXPECT_EQ(compiled->get_property(kDevices).as<std::string>(), "NPU");
}

TEST_F(BagelCompiledModelTest, ModelPriorityCanChangeAndReachesVariantsCompiledLater) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {}, recorder);
    const auto priority = ov::hint::model_priority.name();

    compiled->lm_variant({4, 1, 4});
    ASSERT_NO_THROW(compiled->set_property({{priority, ov::hint::Priority::LOW}}));
    compiled->lm_variant({8, 1, 4});

    ASSERT_EQ(recorder.calls().size(), 2u);
    EXPECT_EQ(recorder.calls()[0].props.count(priority), 0u);
    EXPECT_EQ(recorder.calls()[1].props.at(priority).as<ov::hint::Priority>(), ov::hint::Priority::LOW);
}

// --- Buckets ----------------------------------------------------------------

TEST_F(BagelCompiledModelTest, LengthsAreRoundedUpToTheConfiguredBuckets) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {{kSeqBuckets, "8,2"}, {kKvBuckets, "16"}}, recorder);

    EXPECT_EQ(compiled->seq_bucket(1), 2u);
    EXPECT_EQ(compiled->seq_bucket(3), 8u);
    EXPECT_EQ(compiled->kv_bucket(16), 16u);
    EXPECT_ANY_THROW(compiled->seq_bucket(9));
    EXPECT_ANY_THROW(compiled->kv_bucket(17));
}

TEST_F(BagelCompiledModelTest, MaskFoldingNeedsSeveralGenerationTokens) {
    RecordingFactory recorder;
    const auto enabled = create_compiled_model(make_lm_model(), {{"NPUW_BAGEL_FOLD_MASK", "YES"}}, recorder);
    EXPECT_FALSE(enabled->folds_mask(1));
    EXPECT_TRUE(enabled->folds_mask(2));

    const auto disabled = create_compiled_model(make_lm_model(), {{"NPUW_BAGEL_FOLD_MASK", "NO"}}, recorder);
    EXPECT_FALSE(disabled->folds_mask(2));
}

// The attention model compiled twice: with the mask as an SDPA input, and with the mask folded into Q.K^T
class BagelMaskFoldingTest : public BagelCompiledModelTest {
protected:
    void SetUp() override {
        BagelCompiledModelTest::SetUp();
        const auto devices = ov::Core().get_available_devices();
        if (std::find(devices.begin(), devices.end(), "CPU") == devices.end()) {
            GTEST_SKIP() << "the CPU plugin is needed to evaluate the variants";
        }
        m_compiled = create_compiled_model(make_attention_model(), {}, m_recorder);
        m_compiled->lm_variant({4, 2, 4});
        m_compiled->lm_variant({4, 2, 4, true});
        ASSERT_EQ(m_recorder.calls().size(), 2u);
    }

    std::vector<float> run_with_mask_input(const std::vector<float>& mask_row, const AttentionFill& fill = nullptr) {
        return run_attention(m_recorder.calls()[0].model, mask_row, fill);
    }

    std::vector<float> run_folded(const std::vector<float>& mask_row, const AttentionFill& fill = nullptr) {
        return run_attention(m_recorder.calls()[1].model, mask_row, fill);
    }

    RecordingFactory m_recorder;
    std::unique_ptr<ov::npuw::BagelCompiledModel> m_compiled;
};

TEST_F(BagelMaskFoldingTest, FoldedMaskGivesTheSameAttentionAsTheMaskInput) {
    const auto sdpa_inputs = [](const std::shared_ptr<ov::Model>& model) {
        for (const auto& op : model->get_ordered_ops()) {
            if (const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
                return sdpa->get_input_size();
            }
        }
        return std::size_t{0};
    };
    ASSERT_EQ(sdpa_inputs(m_recorder.calls()[0].model), 4u);
    ASSERT_EQ(sdpa_inputs(m_recorder.calls()[1].model), 3u);

    // Finite biases of either sign act as additive biases, not only 0 and "masked out"
    const std::vector<float> mask_row{0.f, -1.5f, 2.f, 300.f, -400.f, 0.f, -3.f, 0.5f};
    ASSERT_TRUE(bagel::mask_can_be_folded(repeat_rows(mask_row, 4).data(), 4, mask_row.size()));

    const auto expected = run_with_mask_input(mask_row);
    const auto folded = run_folded(mask_row);
    ASSERT_EQ(folded.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(folded[i], expected[i], 1e-4f) << "element " << i;
    }
}

// Folding clamps the biases, which is only exact if no bias is clamped. These masks would change the attention
// probabilities when folded, so they are not folded
TEST_F(BagelMaskFoldingTest, MasksThatNeedClampingKeepTheirProbabilities) {
    const auto share_of_attention_not_on_the_first_key = [](const std::string& name, std::size_t i) {
        return name == "v" && (i / 4) % 8 != 0 ? 1.f : 0.f;  // q = k = 0, so only the mask decides
    };

    // Key 0 wins by 10000 over the others and takes all of the attention, but both biases would clamp to one value
    const std::vector<float>
        large_biases{-20000.f, -30000.f, -30000.f, -30000.f, -30000.f, -30000.f, -30000.f, -30000.f};
    EXPECT_FALSE(bagel::mask_can_be_folded(repeat_rows(large_biases, 4).data(), 4, large_biases.size()));
    for (const auto value : run_with_mask_input(large_biases, share_of_attention_not_on_the_first_key)) {
        EXPECT_NEAR(value, 0.f, 1e-4f);
    }
    for (const auto value : run_folded(large_biases, share_of_attention_not_on_the_first_key)) {
        EXPECT_NEAR(value, 7.f / 8.f, 1e-3f);
    }

    // The scores are added before the softmax: here key 1 scores 600 and its bias is -600, so both keys get half of
    // the attention (the others are masked out); clamping -600 to -512 gives key 1 all of it
    const std::vector<float>
        bias_against_a_high_score{0.f, -600.f, -65504.f, -65504.f, -65504.f, -65504.f, -65504.f, -65504.f};
    const auto score_of_key_1_is_600 = [](const std::string& name, std::size_t i) {
        const auto key = (i / 4) % 8;
        if (name == "q") {
            return i % 4 == 0 ? 1.f : 0.f;
        }
        if (name == "k") {
            return key == 1 && i % 4 == 0 ? 1200.f : 0.f;  // q.k / sqrt(4) = 600
        }
        return key == 1 ? 1.f : 0.f;  // v
    };
    EXPECT_FALSE(bagel::mask_can_be_folded(repeat_rows(bias_against_a_high_score, 4).data(),
                                           4,
                                           bias_against_a_high_score.size()));
    for (const auto value : run_with_mask_input(bias_against_a_high_score, score_of_key_1_is_600)) {
        EXPECT_NEAR(value, 0.5f, 1e-3f);
    }
    for (const auto value : run_folded(bias_against_a_high_score, score_of_key_1_is_600)) {
        EXPECT_NEAR(value, 1.f, 1e-3f);
    }
}

// The mask a variant with the mask input gets must keep the probabilities of the original one, also for biases
// beyond the fp16 range: the second key has to get exp(-1) / (1 + exp(-1)) = 0.2689 of the attention
TEST_F(BagelMaskFoldingTest, LargeFiniteBiasesKeepTheirDifferencesInTheMaskInput) {
    const auto second_key_only = [](const std::string& name, std::size_t i) {
        return name == "v" && (i / 4) % 8 == 1 ? 1.f : 0.f;  // q = k = 0, so only the mask decides
    };
    const std::vector<float> row{-70000.f, -70001.f, -80000.f, -80000.f, -80000.f, -80000.f, -80000.f, -80000.f};
    const auto variant_row = [&](const std::function<float(float)>& bias) {
        std::vector<float> result;
        for (const auto value : row) {
            result.push_back(bias(value));
        }
        return result;
    };

    const auto shift = bagel::mask_row_shift(row.data(), row.size());
    EXPECT_EQ(shift, -70000.f);
    const auto shifted = variant_row([&](float v) {
        return bagel::to_variant_bias(v, shift);
    });
    EXPECT_EQ(shifted[0], 0.f);
    EXPECT_EQ(shifted[1], -1.f);
    for (const auto value : run_with_mask_input(shifted, second_key_only)) {
        EXPECT_NEAR(value, 0.2689f, 1e-3f);
    }

    // Clamping each entry on its own makes all keys equal
    const auto clamped = variant_row([](float v) {
        return std::max(v, bagel::kMaskedOut);
    });
    for (const auto value : run_with_mask_input(clamped, second_key_only)) {
        EXPECT_NEAR(value, 0.125f, 1e-3f);
    }
}

TEST(BagelMaskFolding, ShiftsRowsToAMaximumOfZeroWithoutMovingMaskedOutEntries) {
    const auto inf = std::numeric_limits<float>::infinity();
    const std::vector<float> row{-5.f, 3.f, -inf, 1.f};
    const auto shift = bagel::mask_row_shift(row.data(), row.size());

    EXPECT_EQ(shift, 3.f);
    EXPECT_EQ(bagel::to_variant_bias(row[0], shift), -8.f);
    EXPECT_EQ(bagel::to_variant_bias(row[1], shift), 0.f);
    EXPECT_EQ(bagel::to_variant_bias(row[2], shift), bagel::kMaskedOut);  // masked out stays masked out
    EXPECT_EQ(bagel::to_variant_bias(row[3], shift), -2.f);

    const std::vector<float> all_masked_out{-inf, -inf};
    EXPECT_EQ(bagel::mask_row_shift(all_masked_out.data(), all_masked_out.size()), 0.f);
}

TEST(BagelMaskFolding, OnlyAdmitsEqualRowsOfBiasesThatNeedNoClamping) {
    const auto foldable = [](const std::vector<float>& row, std::size_t rows = 4) {
        return bagel::mask_can_be_folded(repeat_rows(row, rows).data(), rows, row.size());
    };
    const auto inf = std::numeric_limits<float>::infinity();
    const auto limit = bagel::kFoldedMaskBiasLimit;

    EXPECT_TRUE(foldable({0.f, 0.f, 0.f, 0.f}));
    EXPECT_TRUE(foldable({0.f, -1.5f, 2.f, 300.f, -400.f}));
    EXPECT_TRUE(foldable({limit, -limit}));
    EXPECT_FALSE(foldable({0.f, -65504.f}));  // the padding of the KV slots
    EXPECT_FALSE(foldable({0.f, -inf}));
    EXPECT_FALSE(foldable({0.f, limit + 1.f}));
    EXPECT_FALSE(foldable({-600.f, 0.f}));
    EXPECT_FALSE(foldable({0.f, std::nanf("")}));
    EXPECT_FALSE(foldable({0.f, 1.f}, 0));

    const std::vector<float> unequal_rows{0.f, 0.f, 0.f, 1.f};
    EXPECT_FALSE(bagel::mask_can_be_folded(unequal_rows.data(), 2, 2));
}

// --- Per-shape variants -----------------------------------------------------

TEST_F(BagelCompiledModelTest, PerShapeVariantDisablesTheOnlinePipelineAndFixesTheShape) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_plain_model(), {}, recorder);

    compiled->shape_variant({ov::Shape{1, 3, 16, 16}});
    compiled->shape_variant({ov::Shape{1, 3, 16, 16}});

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at(kOnlinePipeline).as<std::string>(), "NONE");
    EXPECT_EQ(call.model->input("pixels").get_shape(), (ov::Shape{1, 3, 16, 16}));

    compiled->shape_variant({ov::Shape{1, 3, 32, 32}});
    EXPECT_EQ(recorder.calls().size(), 2u);
}

}  // namespace
