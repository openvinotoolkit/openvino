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

// Runs a static variant on the CPU plugin with a mask whose rows all equal `mask_row`. q, k and v are fixed values,
// or with `mask_decides` q = k = 0 and v is 0 for the first key and 1 for the others, so the output is the share of
// attention that does not go to the first key
std::vector<float> run_attention(const std::shared_ptr<ov::Model>& model,
                                 const std::vector<float>& mask_row,
                                 bool mask_decides = false) {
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
                const bool first_key = (i / 4) % 8 == 0;
                tensor.data<float>()[i] = mask_decides
                                              ? (name == "v" && !first_key ? 1.f : 0.f)
                                              : std::sin(0.37f * static_cast<float>(i) + (name == "v" ? 1.f : 0.f));
            }
        }
    }
    request.infer();
    const auto out = request.get_output_tensor();
    return std::vector<float>(out.data<float>(), out.data<float>() + out.get_size());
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

TEST_F(BagelCompiledModelTest, FoldedMaskGivesTheSameAttentionAsTheMaskInput) {
    const auto devices = ov::Core().get_available_devices();
    if (std::find(devices.begin(), devices.end(), "CPU") == devices.end()) {
        GTEST_SKIP() << "the CPU plugin is needed to evaluate the variants";
    }
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_attention_model(), {}, recorder);

    compiled->lm_variant({4, 1, 4});        // one generation token: the mask stays an SDPA input
    compiled->lm_variant({4, 2, 4, true});  // several generation tokens: the mask is folded into Q.K^T
    ASSERT_EQ(recorder.calls().size(), 2u);
    const auto count_sdpa_inputs = [](const std::shared_ptr<ov::Model>& model) {
        for (const auto& op : model->get_ordered_ops()) {
            if (const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
                return sdpa->get_input_size();
            }
        }
        return std::size_t{0};
    };
    ASSERT_EQ(count_sdpa_inputs(recorder.calls()[0].model), 4u);
    ASSERT_EQ(count_sdpa_inputs(recorder.calls()[1].model), 3u);

    // Finite non-zero values must act as additive biases, not only 0 and "masked out"
    const std::vector<float> mask_row{0.f, -1.5f, 2.f, 300.f, -400.f, -20000.f, -65504.f, 0.f};
    std::vector<float> rows;
    for (int r = 0; r < 4; ++r) {
        rows.insert(rows.end(), mask_row.begin(), mask_row.end());
    }
    ASSERT_TRUE(bagel::mask_can_be_folded(rows.data(), 4, mask_row.size()));
    const auto expected = run_attention(recorder.calls()[0].model, mask_row);
    const auto folded = run_attention(recorder.calls()[1].model, mask_row);

    ASSERT_EQ(folded.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(folded[i], expected[i], 1e-4f) << "element " << i;
    }
}

// A bias below the clamp is only safe when the row has an entry far above it: -20000 and -30000 differ by 10000,
// but both would be clamped to the same value
TEST(BagelMaskFolding, DecidesFromTheMaskValues) {
    const auto foldable = [](const std::vector<float>& row, std::size_t rows = 4) {
        std::vector<float> mask;
        for (std::size_t r = 0; r < rows; ++r) {
            mask.insert(mask.end(), row.begin(), row.end());
        }
        return bagel::mask_can_be_folded(mask.data(), rows, row.size());
    };
    const auto inf = std::numeric_limits<float>::infinity();

    EXPECT_TRUE(foldable({0.f, 0.f, -65504.f, -65504.f}));  // the usual padding mask
    EXPECT_TRUE(foldable({0.f, -inf, 2.f, -300.f}));        // biases within the limit, a masked-out entry
    EXPECT_TRUE(foldable({0.f, -20000.f, -30000.f}));       // far below the best entry: weight is zero anyway
    EXPECT_TRUE(foldable({-100.f, -65504.f}));              // best entry is within the limit's half
    EXPECT_FALSE(foldable({-20000.f, -30000.f}));           // the difference between them matters
    EXPECT_FALSE(foldable({-600.f, -65504.f}));             // best entry is clamped itself
    EXPECT_FALSE(foldable({-inf, -inf}));                   // nothing to attend to
    EXPECT_FALSE(foldable({0.f, 600.f}));                   // a large positive bias is clamped
    EXPECT_FALSE(foldable({0.f, std::nanf("")}));
    EXPECT_FALSE(foldable({0.f, 1.f}, 0));  // no rows

    std::vector<float> unequal_rows{0.f, 0.f, 0.f, -65504.f};
    EXPECT_FALSE(bagel::mask_can_be_folded(unequal_rows.data(), 2, 2));
}

TEST_F(BagelCompiledModelTest, LargeFiniteBiasesAreNotFoldedAndKeepTheirProbabilities) {
    const auto devices = ov::Core().get_available_devices();
    if (std::find(devices.begin(), devices.end(), "CPU") == devices.end()) {
        GTEST_SKIP() << "the CPU plugin is needed to evaluate the variants";
    }
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_attention_model(), {}, recorder);
    compiled->lm_variant({4, 2, 4});
    compiled->lm_variant({4, 2, 4, true});
    ASSERT_EQ(recorder.calls().size(), 2u);

    // q = k = 0, so only the mask decides: the first key wins by 10000 and takes all of the attention
    const std::vector<float> mask_row{-20000.f, -30000.f, -30000.f, -30000.f, -30000.f, -30000.f, -30000.f, -30000.f};
    std::vector<float> rows;
    for (int r = 0; r < 4; ++r) {
        rows.insert(rows.end(), mask_row.begin(), mask_row.end());
    }
    EXPECT_FALSE(bagel::mask_can_be_folded(rows.data(), 4, mask_row.size()));

    for (const auto value : run_attention(recorder.calls()[0].model, mask_row, true)) {
        EXPECT_NEAR(value, 0.f, 1e-4f);
    }
    // Folding would clamp every bias to the same value and spread the attention evenly over the 8 keys
    for (const auto value : run_attention(recorder.calls()[1].model, mask_row, true)) {
        EXPECT_NEAR(value, 7.f / 8.f, 1e-3f);
    }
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
