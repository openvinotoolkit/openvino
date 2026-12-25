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

#include "compiled_model.hpp"
#include "intel_npu/npuw_private_properties.hpp"
#include "lazy_tensor.hpp"
#include "llm_test_helpers.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "pipelines/bagel/bagel_utils.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "weights_bank.hpp"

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

// Language model with an exported index_copy: ScatterElementsUpdate(data[4, 8], Broadcast(index, ShapeOf(x_t),
// axes_mapping = {0}), x_t, axis = 0). The index is gen_index (one entry per x_t row) or a singleton [1] constant
// the Broadcast expands to every row
std::shared_ptr<ov::Model> make_index_copy_model(bool singleton_index) {
    const auto dyn = ov::Dimension::dynamic();
    ov::ParameterVector params{make_param("und_index", ov::element::i64, {dyn}),
                               make_param("gen_index", ov::element::i64, {dyn}),
                               make_param("x_t", ov::element::f32, {dyn, 8})};
    const auto data = ov::op::v0::Constant::create(ov::element::f32, {4, 8}, std::vector<float>(32, 0.f));
    const ov::Output<ov::Node> index =
        singleton_index ? ov::op::v0::Constant::create(ov::element::i64, {1}, {3})->output(0) : params[1]->output(0);
    const auto bcast =
        std::make_shared<ov::op::v1::Broadcast>(index,
                                                std::make_shared<ov::op::v3::ShapeOf>(params[2]),
                                                ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    const auto seu =
        std::make_shared<ov::op::v12::ScatterElementsUpdate>(data,
                                                             bcast,
                                                             params[2],
                                                             ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(seu)},
                                       params,
                                       "bagel_index_copy");
}

template <typename Op>
std::size_t count_ops(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    return std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<Op>(op);
    });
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

TEST_F(BagelCompiledModelTest, IndexCopyBecomesARowScatter) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_index_copy_model(false), {}, recorder);

    compiled->lm_variant({4, 2, 4});

    const auto& model = recorder.only_call().model;
    EXPECT_EQ(count_ops<ov::op::v12::ScatterElementsUpdate>(model), 0u);
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model), 1u);
}

// A singleton index broadcast to two update rows is valid index_copy input, but ScatterUpdate would get one index
// for two rows
TEST_F(BagelCompiledModelTest, IndexCopyOfASingletonIndexIsKept) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_index_copy_model(true), {}, recorder);

    compiled->lm_variant({4, 2, 4});

    const auto& model = recorder.only_call().model;
    EXPECT_EQ(count_ops<ov::op::v12::ScatterElementsUpdate>(model), 1u);
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model), 0u);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
}

// With a single update row the singleton index is exactly one entry per row
TEST_F(BagelCompiledModelTest, IndexCopyOfASingletonIndexForOneRowBecomesARowScatter) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_index_copy_model(true), {}, recorder);

    compiled->lm_variant({4, 1, 4});

    const auto& model = recorder.only_call().model;
    EXPECT_EQ(count_ops<ov::op::v12::ScatterElementsUpdate>(model), 0u);
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model), 1u);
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

    const auto gen2 = compiled->lm_variant({4, 2, 4});  // another number of generation tokens is another variant
    EXPECT_EQ(recorder.calls().size(), 2u);
    // Without any foldable SDPA node, fold=true reuses the unfolded variant instead of recompiling
    EXPECT_EQ(compiled->lm_variant({4, 2, 4, true})._ptr, gen2._ptr);
    EXPECT_EQ(recorder.calls().size(), 2u);

    // With a foldable f32 SDPA node, fold=true compiles a distinct folded variant
    RecordingFactory attn_recorder;
    const auto attn = create_compiled_model(make_attention_model(), {}, attn_recorder);
    const auto unfolded = attn->lm_variant({4, 2, 4, false});
    const auto folded = attn->lm_variant({4, 2, 4, true});
    EXPECT_NE(folded._ptr, unfolded._ptr);
    EXPECT_EQ(attn_recorder.calls().size(), 2u);
    EXPECT_EQ(attn->lm_variant({4, 2, 4, true})._ptr, folded._ptr);
    EXPECT_EQ(attn_recorder.calls().size(), 2u);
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
    struct PriorityPlugin final : NullPlugin {
        ov::Any get_property(const std::string& name, const ov::AnyMap&) const override {
            if (name == ov::hint::model_priority.name()) {
                return ov::hint::Priority::MEDIUM;
            }
            return {};
        }
    };
    RecordingFactory recorder;
    const auto compiled = std::make_unique<ov::npuw::BagelCompiledModel>(make_lm_model(),
                                                                         std::make_shared<PriorityPlugin>(),
                                                                         base_props(),
                                                                         recorder.make_factory());
    const auto priority = ov::hint::model_priority.name();

    const auto supported = compiled->get_property(ov::supported_properties.name()).as<std::vector<ov::PropertyName>>();
    const auto it = std::find(supported.begin(), supported.end(), priority);
    ASSERT_NE(it, supported.end());
    EXPECT_TRUE(it->is_mutable());
    EXPECT_EQ(compiled->get_property(priority).as<ov::hint::Priority>(), ov::hint::Priority::MEDIUM);

    compiled->lm_variant({4, 1, 4});
    ASSERT_NO_THROW(compiled->set_property({{priority, ov::hint::Priority::LOW}}));
    EXPECT_EQ(compiled->get_property(priority).as<ov::hint::Priority>(), ov::hint::Priority::LOW);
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

TEST_F(BagelCompiledModelTest, EmptySeqBucketsAutoAlignToShape) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {{kSeqBuckets, ""}}, recorder);

    EXPECT_EQ(compiled->seq_bucket(1), 2u);
    EXPECT_EQ(compiled->seq_bucket(2), 2u);
    EXPECT_EQ(compiled->seq_bucket(9), 256u);
    EXPECT_EQ(compiled->seq_bucket(256), 256u);
    EXPECT_EQ(compiled->seq_bucket(1027), 1152u);  // 448x448 ViT
    EXPECT_EQ(compiled->seq_bucket(1370), 1408u);  // 512x512 ViT
}

TEST_F(BagelCompiledModelTest, KvBucketsCanBeUpdatedAtRuntime) {
    RecordingFactory recorder;
    const auto compiled = create_compiled_model(make_lm_model(), {{kKvBuckets, "4,8"}}, recorder);

    const auto supported = compiled->get_property(ov::supported_properties.name()).as<std::vector<ov::PropertyName>>();
    const auto it = std::find(supported.begin(), supported.end(), kKvBuckets);
    ASSERT_NE(it, supported.end());
    EXPECT_TRUE(it->is_mutable());
    EXPECT_EQ(compiled->get_property(kKvBuckets).as<std::string>(), "4,8");

    ASSERT_NO_THROW(compiled->set_property({{kKvBuckets, "32,16,32,16"}}));
    EXPECT_EQ(compiled->get_property(kKvBuckets).as<std::string>(), "16,32");
    EXPECT_EQ(compiled->kv_bucket(12), 16u);
    EXPECT_EQ(compiled->kv_bucket(20), 32u);
    EXPECT_ANY_THROW(compiled->kv_bucket(33));
}

TEST_F(BagelCompiledModelTest, MaxLmVariantsEvictsLeastRecentlyUsed) {
    RecordingFactory recorder;
    const auto compiled =
        create_compiled_model(make_lm_model(),
                              {{kSeqBuckets, "2,4"}, {kKvBuckets, "4,8"}, {"NPUW_BAGEL_MAX_LM_VARIANTS", "2"}},
                              recorder);

    const ov::npuw::BagelCompiledModel::LMKey k1{2, 1, 4, false};
    const ov::npuw::BagelCompiledModel::LMKey k2{4, 1, 4, false};
    const ov::npuw::BagelCompiledModel::LMKey k3{4, 1, 8, false};

    auto m1 = compiled->lm_variant(k1);
    auto m2 = compiled->lm_variant(k2);
    EXPECT_EQ(recorder.calls().size(), 2u);
    // Touch k1 so k2 becomes the least recently used variant
    EXPECT_EQ(compiled->lm_variant(k1)._ptr, m1._ptr);
    EXPECT_EQ(recorder.calls().size(), 2u);

    auto m3 = compiled->lm_variant(k3);
    EXPECT_EQ(recorder.calls().size(), 3u);
    EXPECT_TRUE(compiled->has_lm_variant(k1));
    EXPECT_FALSE(compiled->has_lm_variant(k2));
    EXPECT_TRUE(compiled->has_lm_variant(k3));
    EXPECT_EQ(compiled->lm_variant(k1)._ptr, m1._ptr);
    EXPECT_EQ(compiled->lm_variant(k3)._ptr, m3._ptr);
    EXPECT_EQ(recorder.calls().size(), 3u);
}

TEST_F(BagelCompiledModelTest, MaskFoldingNeedsSeveralGenerationTokens) {
    RecordingFactory recorder;
    const auto enabled = create_compiled_model(make_lm_model(), {{"NPUW_BAGEL_FOLD_MASK", true}}, recorder);
    EXPECT_FALSE(enabled->folds_mask(1));
    EXPECT_TRUE(enabled->folds_mask(2));

    const auto disabled =
        create_compiled_model(make_lm_model(),
                              {{"NPUW_BAGEL_FOLD_MASK", false}, {"NPUW_BAGEL_MAX_LM_VARIANTS", uint64_t{4}}},
                              recorder);
    EXPECT_FALSE(disabled->folds_mask(2));
    EXPECT_EQ(disabled->max_lm_variants(), 4u);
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
    ASSERT_EQ(sdpa_inputs(m_recorder.calls()[1].model), 5u);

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

// Regression: with E=4, finite f32 Q[0]=3.3e38 and K[0]=1e-30 produce a finite original score,
// while scaling Q by sqrt(5/4) would overflow to +inf and yield NaN against zero keys. Using the
// original 1/sqrt(E) scale explicitly leaves Q unscaled so the folded attention stays finite and exact.
TEST_F(BagelMaskFoldingTest, F32LargeQueryDoesNotOverflowWhenFolded) {
    const std::vector<float> zero_mask(8, 0.f);
    ASSERT_TRUE(bagel::mask_can_be_folded(repeat_rows(zero_mask, 4).data(), 4, zero_mask.size()));

    const auto fill = [](const std::string& name, std::size_t i) -> float {
        const auto head_col = i % 4;
        const auto key_idx = (i / 4) % 8;
        if (name == "q") {
            return head_col == 0 ? 3.3e38f : 0.f;
        }
        if (name == "k") {
            return key_idx == 0 && head_col == 0 ? 1e-30f : 0.f;
        }
        return key_idx == 0 ? 1.f : 0.f;
    };

    const auto expected = run_with_mask_input(zero_mask, fill);
    const auto folded = run_folded(zero_mask, fill);
    ASSERT_EQ(folded.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        ASSERT_TRUE(std::isfinite(folded[i])) << "element " << i;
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

// Score/bias-cancellation regression: when finite biases in a row span more than 65504, shifting to a maximum
// of 0 and clamping to kMaskedOut (-65504) would silently alter the probabilities against a large attention score.
// With mask [-70000, -135505], scores [0, 65504], and values [0, 1], the true output is ~0.26894, whereas clamping
// produces 0.5; the unsupported range must be rejected rather than clamped.
TEST_F(BagelMaskFoldingTest, RejectsFiniteBiasSpreadExceedingFp16Range) {
    const auto inf = std::numeric_limits<float>::infinity();
    const auto score_of_key_1_is_65504 = [](const std::string& name, std::size_t i) {
        const auto key = (i / 4) % 8;
        if (name == "q") {
            return i % 4 == 0 ? 1.f : 0.f;
        }
        if (name == "k") {
            return key == 1 && i % 4 == 0 ? 131008.f : 0.f;  // q.k / sqrt(4) = 65504
        }
        return key == 1 ? 1.f : 0.f;  // v
    };

    const std::vector<float> mask_row{-70000.f, -135505.f, -inf, -inf, -inf, -inf, -inf, -inf};
    const auto mask = repeat_rows(mask_row, 4);
    EXPECT_FALSE(bagel::mask_can_be_folded(mask.data(), 4, mask_row.size()));
    EXPECT_FALSE(bagel::mask_in_range(mask.data(), 4, mask_row.size()));

    const auto shift = bagel::mask_row_shift(mask_row.data(), mask_row.size());
    EXPECT_EQ(shift, -70000.f);
    EXPECT_THROW(bagel::to_variant_bias(mask_row[1], shift), ov::Exception);

    // Reference f32 attention output is exp(-1) / (1 + exp(-1)) ~= 0.26894
    for (const auto value : run_with_mask_input(mask_row, score_of_key_1_is_65504)) {
        EXPECT_NEAR(value, 0.26894f, 1e-3f);
    }
    // Clamping the shifted bias to kMaskedOut (-65504) would cancel the 65504 score and turn the output into 0.5
    std::vector<float> clamped_row;
    clamped_row.reserve(mask_row.size());
    for (const auto v : mask_row) {
        clamped_row.push_back(std::max(v - shift, bagel::kMaskedOut));
    }
    for (const auto value : run_with_mask_input(clamped_row, score_of_key_1_is_65504)) {
        EXPECT_NEAR(value, 0.5f, 1e-3f);
    }

    // Spread of exactly 65504 fits without clamping and preserves the exact output
    const std::vector<float> boundary_row{-70000.f, -135504.f, -inf, -inf, -inf, -inf, -inf, -inf};
    const auto boundary_mask = repeat_rows(boundary_row, 4);
    EXPECT_TRUE(bagel::mask_in_range(boundary_mask.data(), 4, boundary_row.size()));
    std::vector<float> shifted_boundary;
    shifted_boundary.reserve(boundary_row.size());
    for (const auto v : boundary_row) {
        shifted_boundary.push_back(bagel::to_variant_bias(v, shift));
    }
    EXPECT_EQ(shifted_boundary[0], 0.f);
    EXPECT_EQ(shifted_boundary[1], bagel::kMaskedOut);
    for (const auto value : run_with_mask_input(shifted_boundary, score_of_key_1_is_65504)) {
        EXPECT_NEAR(value, 0.5f, 1e-3f);
    }
}

// Regression: hard-masked (-inf) keys must stay excluded even when their raw attention score is as large as 65504.
// Replacing -inf with -65504 would cancel the 65504 score and change the attention output from 0 to 0.5.
TEST_F(BagelMaskFoldingTest, HardMaskedKeyWithLargeScoreStaysExcluded) {
    const auto inf = std::numeric_limits<float>::infinity();
    const auto score_of_key_1_is_65504 = [](const std::string& name, std::size_t i) {
        const auto key = (i / 4) % 8;
        if (name == "q") {
            return i % 4 == 0 ? 1.f : 0.f;
        }
        if (name == "k") {
            return key == 1 && i % 4 == 0 ? 131008.f : 0.f;  // q.k / sqrt(4) = 65504
        }
        return key == 1 ? 1.f : 0.f;  // v
    };

    const std::vector<float> mask_row{0.f, -inf, bagel::kMaskedOut, -inf, -inf, -inf, -inf, -inf};
    const auto mask = repeat_rows(mask_row, 4);
    EXPECT_TRUE(bagel::mask_in_range(mask.data(), 4, mask_row.size()));
    EXPECT_FALSE(bagel::mask_can_be_folded(mask.data(), 4, mask_row.size()));

    const auto shift = bagel::mask_row_shift(mask_row.data(), mask_row.size());
    EXPECT_EQ(shift, 0.f);
    std::vector<float> variant_row;
    variant_row.reserve(mask_row.size());
    for (const auto v : mask_row) {
        variant_row.push_back(bagel::to_variant_bias(v, shift));
    }
    EXPECT_EQ(variant_row[1], -inf);
    for (const auto value : run_with_mask_input(variant_row, score_of_key_1_is_65504)) {
        EXPECT_NEAR(value, 0.f, 1e-4f);
    }

    // Substituting kMaskedOut (-65504) for -inf would cancel the 65504 score and give key 1 half of the attention
    auto finite_masked = variant_row;
    finite_masked[1] = bagel::kMaskedOut;
    for (const auto value : run_with_mask_input(finite_masked, score_of_key_1_is_65504)) {
        EXPECT_NEAR(value, 0.5f, 1e-3f);
    }
}

// For fp16 Q with E = 128 and Q[0] = 65504, multiplying Q by sqrt(129 / 128) (rounded to 1.00390625 in fp16)
// overflows to +inf and yields NaN against a zero key, even though Q[0] * K[0] / sqrt(128) is only ~5.654.
// Folding must retain the unfolded 4-input SDPA for fp16 Q/K so the output stays finite and exact.
TEST_F(BagelMaskFoldingTest, Fp16AttentionRetainsUnfoldedVariantWithoutOverflow) {
    const auto dyn = ov::Dimension::dynamic();
    constexpr std::size_t kHeadDim = 128;
    ov::ParameterVector params{make_param("und_index", ov::element::i64, {dyn}),
                               make_param("gen_index", ov::element::i64, {dyn}),
                               make_param("attention_mask", ov::element::f16, {1, 1, dyn, dyn}),
                               make_param("q", ov::element::f16, {1, 1, 4, kHeadDim}),
                               make_param("k", ov::element::f16, {1, 1, 8, kHeadDim}),
                               make_param("v", ov::element::f16, {1, 1, 8, kHeadDim})};
    auto sdpa =
        std::make_shared<ov::op::v13::ScaledDotProductAttention>(params[3], params[4], params[5], params[2], false);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                             params,
                                             "bagel_fp16_attention");

    RecordingFactory recorder;
    const auto compiled = create_compiled_model(model, {}, recorder);
    const auto unfolded = compiled->lm_variant({4, 2, 4, false});
    const auto folded = compiled->lm_variant({4, 2, 4, true});
    // FoldKeyPaddingMask skips fp16 SDPA, so fold=true reuses the unfolded variant without recompiling
    ASSERT_EQ(recorder.calls().size(), 1u);
    EXPECT_EQ(folded._ptr, unfolded._ptr);

    const auto sdpa_inputs = [](const std::shared_ptr<ov::Model>& m) {
        for (const auto& op : m->get_ordered_ops()) {
            if (const auto s = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
                return s->get_input_size();
            }
        }
        return std::size_t{0};
    };
    EXPECT_EQ(sdpa_inputs(recorder.calls()[0].model), 4u);

    const std::vector<float> zero_mask(8, 0.f);
    ASSERT_TRUE(bagel::mask_can_be_folded(repeat_rows(zero_mask, 4).data(), 4, zero_mask.size()));

    const auto run_fp16 = [&](const std::shared_ptr<ov::Model>& variant) {
        ov::Core core;
        auto req = core.compile_model(variant, "CPU").create_infer_request();
        for (const auto& in : req.get_compiled_model().inputs()) {
            auto t = req.get_tensor(in);
            std::memset(t.data(), 0, t.get_byte_size());
            const auto name = in.get_any_name();
            if (name == "q") {
                auto* d = t.data<ov::float16>();
                for (std::size_t r = 0; r < 4; ++r) {
                    d[r * kHeadDim] = ov::float16(65504.f);
                }
            } else if (name == "k") {
                auto* d = t.data<ov::float16>();
                // Key 0 scores 65504 * (1 / 1024) / sqrt(128) ~= 5.654; keys 1..7 are all zeros
                d[0] = ov::float16(1.f / 1024.f);
            } else if (name == "v") {
                auto* d = t.data<ov::float16>();
                std::fill_n(d, kHeadDim, ov::float16(1.f));
            }
        }
        req.infer();
        const auto out = req.get_output_tensor();
        const auto* d = out.data<const ov::float16>();
        std::vector<float> result(out.get_size());
        for (std::size_t i = 0; i < out.get_size(); ++i) {
            result[i] = static_cast<float>(d[i]);
        }
        return result;
    };

    const auto actual = run_fp16(recorder.calls()[0].model);
    ASSERT_FALSE(actual.empty());
    // exp(5.654) / (exp(5.654) + 7) ~= 0.976
    const float expected = std::exp(5.654f) / (std::exp(5.654f) + 7.f);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        ASSERT_TRUE(std::isfinite(actual[i])) << "element " << i;
        EXPECT_NEAR(actual[i], expected, 1e-2f) << "element " << i;
    }
}

TEST(BagelMaskFolding, ShiftsRowsToAMaximumOfZeroWithoutMovingMaskedOutEntries) {
    const auto inf = std::numeric_limits<float>::infinity();
    const std::vector<float> row{-5.f, 3.f, -inf, 1.f};
    const auto shift = bagel::mask_row_shift(row.data(), row.size());

    EXPECT_EQ(shift, 3.f);
    EXPECT_EQ(bagel::to_variant_bias(row[0], shift), -8.f);
    EXPECT_EQ(bagel::to_variant_bias(row[1], shift), 0.f);
    EXPECT_EQ(bagel::to_variant_bias(row[2], shift), -inf);  // hard-masked stays -inf
    EXPECT_EQ(bagel::to_variant_bias(row[3], shift), -2.f);
    EXPECT_THROW(bagel::to_variant_bias(-70000.f, shift), ov::Exception);
    EXPECT_THROW(bagel::to_variant_bias(inf, shift), ov::Exception);
    EXPECT_THROW(bagel::to_variant_bias(std::nanf(""), shift), ov::Exception);

    const std::vector<float> all_masked_out{-inf, -inf};
    EXPECT_EQ(bagel::mask_row_shift(all_masked_out.data(), all_masked_out.size()), 0.f);
    EXPECT_TRUE(bagel::mask_in_range(all_masked_out.data(), 1, all_masked_out.size()));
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

TEST_F(BagelCompiledModelTest, PerShapeVariantCacheEvictsLeastRecentlyUsedAndReleasesUnusedModels) {
    std::vector<std::weak_ptr<ov::ICompiledModel>> created;
    const auto compiled = std::make_unique<ov::npuw::BagelCompiledModel>(
        make_plain_model(),
        m_plugin,
        ov::AnyMap{{"NPUW_BAGEL_MAX_LM_VARIANTS", "2"}},
        [&created](const std::shared_ptr<ov::Model>& model,
                   const std::shared_ptr<const ov::IPlugin>& plugin,
                   const ov::AnyMap& props) -> std::shared_ptr<ov::ICompiledModel> {
            auto sub = std::make_shared<MockSubCompiledModel>(model, plugin, props);
            created.emplace_back(sub);
            return sub;
        });
    ASSERT_EQ(compiled->max_shape_variants(), 2u);

    const ov::npuw::BagelCompiledModel::ShapeKey k1{ov::Shape{1, 3, 16, 16}};
    const ov::npuw::BagelCompiledModel::ShapeKey k2{ov::Shape{1, 3, 32, 32}};
    const ov::npuw::BagelCompiledModel::ShapeKey k3{ov::Shape{1, 3, 48, 48}};

    {
        auto m1 = compiled->shape_variant(k1);
        auto m2 = compiled->shape_variant(k2);
        EXPECT_EQ(created.size(), 2u);
        // Touch k1 so k2 becomes the least recently used variant
        EXPECT_EQ(compiled->shape_variant(k1)._ptr, m1._ptr);
        EXPECT_EQ(created.size(), 2u);
        (void)m2;
    }

    // Compiling k3 evicts k2; with no external handle held, k2's compiled child is destroyed
    auto m3 = compiled->shape_variant(k3);
    EXPECT_EQ(created.size(), 3u);
    EXPECT_TRUE(compiled->has_shape_variant(k1));
    EXPECT_FALSE(compiled->has_shape_variant(k2));
    EXPECT_TRUE(compiled->has_shape_variant(k3));
    EXPECT_FALSE(created[0].expired());
    EXPECT_TRUE(created[1].expired());
    EXPECT_FALSE(created[2].expired());
    EXPECT_EQ(compiled->shape_variant(k3)._ptr, m3._ptr);
    EXPECT_EQ(created.size(), 3u);
}

TEST_F(BagelCompiledModelTest, TwoVariantsShareConvertedBf16ClosureIdentityInWeightsBank) {
    const auto dyn = ov::Dimension::dynamic();
    ov::ParameterVector params{make_param("inputs_embeds", ov::element::bf16, {dyn, 8}),
                               make_param("und_index", ov::element::i64, {dyn}),
                               make_param("gen_index", ov::element::i64, {dyn})};
    auto weight = ov::op::v0::Constant::create(ov::element::bf16, ov::Shape{8, 8}, std::vector<float>(64, 1.5f));
    weight->set_friendly_name("bf16_weight");
    weight->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(weight->get_byte_size(), 128, ov::element::bf16);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(params[0], weight);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(matmul)},
                                             params,
                                             "bagel_bf16");

    RecordingFactory recorder;
    const auto compiled = create_compiled_model(model, {}, recorder);

    compiled->lm_variant({4, 1, 4});
    compiled->lm_variant({8, 1, 4});
    ASSERT_EQ(recorder.calls().size(), 2u);

    const auto find_weight = [](const std::shared_ptr<ov::Model>& m) -> std::shared_ptr<ov::op::v0::Constant> {
        for (const auto& op : m->get_ordered_ops()) {
            if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
                c && c->get_friendly_name() == "bf16_weight") {
                return c;
            }
        }
        return nullptr;
    };

    const auto c1 = find_weight(recorder.calls()[0].model);
    const auto c2 = find_weight(recorder.calls()[1].model);
    ASSERT_NE(c1, nullptr);
    ASSERT_NE(c2, nullptr);
    EXPECT_EQ(c1->get_element_type(), ov::element::f16);
    EXPECT_EQ(c2->get_element_type(), ov::element::f16);
    EXPECT_EQ(c1->get_data_ptr(), c2->get_data_ptr());
    // Boundary input/output precision stays BF16 to match the outer wrapper ports
    EXPECT_EQ(recorder.calls()[0].model->input("inputs_embeds").get_element_type(), ov::element::bf16);
    EXPECT_EQ(recorder.calls()[0].model->output(0).get_element_type(), ov::element::bf16);
    EXPECT_EQ(recorder.calls()[1].model->input("inputs_embeds").get_element_type(), ov::element::bf16);
    EXPECT_EQ(recorder.calls()[1].model->output(0).get_element_type(), ov::element::bf16);

    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    ov::npuw::weights::Bank bank(core, "CPU", "bagel-bf16-bank");
    const auto uid1 = bank.registerLT(ov::npuw::weights::LazyTensor(c1), "CPU");
    const auto uid2 = bank.registerLT(ov::npuw::weights::LazyTensor(c2), "CPU");
    EXPECT_EQ(uid1, uid2);
}

// --- Dispatch ---------------------------------------------------------------

// The regular dispatch asks each submodel for its execution devices.
class CpuSubCompiledModel final : public MockSubCompiledModel {
public:
    using MockSubCompiledModel::MockSubCompiledModel;

    ov::Any get_property(const std::string& name) const override {
        return name == ov::execution_devices.name() ? ov::Any(std::vector<std::string>{"CPU"})
                                                    : MockSubCompiledModel::get_property(name);
    }
};

// The plain CompiledModel does not register the BAGEL options, so NPUW_BAGEL=NO (alone or with the
// other BAGEL options) must compile exactly like the omitted option (the first, empty case).
TEST(BagelDispatchTest, DisabledOptionsDoNotReachTheRegularCompiledModel) {
    const std::vector<ov::AnyMap> extra_options = {{},
                                                   {{"NPUW_BAGEL", "NO"}},
                                                   {{"NPUW_BAGEL", "NO"},
                                                    {kSeqBuckets, "4,8"},
                                                    {kKvBuckets, "4,8"},
                                                    {"NPUW_BAGEL_FOLD_MASK", "NO"},
                                                    {"NPUW_BAGEL_MAX_LM_VARIANTS", "2"}}};
    for (const auto& extra : extra_options) {
        auto plugin = std::make_shared<NullPlugin>();
        auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
        plugin->set_core(core);
        ON_CALL(*core, get_supported_property(testing::_, testing::_, testing::_))
            .WillByDefault([](const std::string&, const ov::AnyMap& properties, const bool) {
                return properties;
            });
        ON_CALL(*core, get_property(testing::_, testing::_, testing::_))
            .WillByDefault([](const std::string&, const std::string& name, const ov::AnyMap&) -> ov::Any {
                if (name == ov::available_devices.name()) {
                    return std::vector<std::string>{};
                }
                if (name == ov::intel_npu::compiler_version.name()) {
                    return int64_t{0};
                }
                if (name == ov::device::architecture.name()) {
                    return std::string{};
                }
                if (name == ov::supported_properties.name() || name == ov::internal::supported_properties.name()) {
                    return std::vector<ov::PropertyName>{};
                }
                return {};
            });
        ON_CALL(*core,
                compile_model(testing::Matcher<const std::shared_ptr<const ov::Model>&>(testing::_),
                              testing::Matcher<const std::string&>(testing::StrEq("CPU")),
                              testing::Matcher<const ov::AnyMap&>(testing::_)))
            .WillByDefault([plugin](const std::shared_ptr<const ov::Model>& submodel,
                                    const std::string&,
                                    const ov::AnyMap& props) {
                return ov::SoPtr<ov::ICompiledModel>{
                    std::make_shared<CpuSubCompiledModel>(std::const_pointer_cast<ov::Model>(submodel), plugin, props)};
            });

        ov::AnyMap props = {{"NPU_USE_NPUW", "YES"},
                            {kDevices, "CPU"},
                            {"NPUW_UNFOLD_IREQS", "NO"},
                            {"NPUW_ATTN", "DYNAMIC"},
                            {kFold, "YES"},
                            {kOnlinePipeline, "REP"},
                            {"NPUW_ONLINE_ISOLATE", "ATTN"},
                            {"NPUW_ONLINE_KEEP_BLOCKS", "2"},
                            {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "1"}};
        props.insert(extra.begin(), extra.end());
        std::shared_ptr<ov::npuw::ICompiledModel> compiled;
        ASSERT_NO_THROW(
            compiled =
                ov::npuw::ICompiledModel::create(ov::test::npuw::build_dynamic_attention_llm_model(), plugin, props))
            << "extra options: " << extra.size();
        ASSERT_NE(compiled, nullptr);
        EXPECT_EQ(std::dynamic_pointer_cast<ov::npuw::BagelCompiledModel>(compiled), nullptr);
    }
}

TEST_F(BagelCompiledModelTest, CallLocalCacheDirMapsToNpuwCacheDirForVariants) {
    {
        RecordingFactory recorder;
        const auto compiled =
            create_compiled_model(make_plain_model(), {{ov::cache_dir.name(), "/tmp/bagel_cache"}}, recorder);
        compiled->shape_variant({ov::Shape{1, 3, 16, 16}});

        const auto& props = recorder.only_call().props;
        EXPECT_EQ(props.count(ov::cache_dir.name()), 0u);
        ASSERT_EQ(props.count("NPUW_CACHE_DIR"), 1u);
        EXPECT_EQ(props.at("NPUW_CACHE_DIR").as<std::string>(), "/tmp/bagel_cache");
    }
    {
        RecordingFactory recorder;
        const auto compiled =
            create_compiled_model(make_plain_model(),
                                  {{ov::cache_dir.name(), "/tmp/call_cache"}, {"NPUW_CACHE_DIR", "/tmp/explicit"}},
                                  recorder);
        compiled->shape_variant({ov::Shape{1, 3, 16, 16}});

        const auto& props = recorder.only_call().props;
        EXPECT_EQ(props.count(ov::cache_dir.name()), 0u);
        ASSERT_EQ(props.count("NPUW_CACHE_DIR"), 1u);
        EXPECT_EQ(props.at("NPUW_CACHE_DIR").as<std::string>(), "/tmp/explicit");
    }
}

TEST(BagelDispatchTest, CallLocalCacheDirSurvivesDispatchToBagelCompiledModel) {
    auto plugin = std::make_shared<NullPlugin>();
    auto compiled = ov::npuw::ICompiledModel::create(
        make_plain_model(),
        plugin,
        {{"NPU_USE_NPUW", "YES"}, {"NPUW_BAGEL", "YES"}, {ov::cache_dir.name(), "/tmp/bagel_dispatch_cache"}});
    auto bagel = std::dynamic_pointer_cast<ov::npuw::BagelCompiledModel>(compiled);
    ASSERT_NE(bagel, nullptr);
    EXPECT_EQ(bagel->get_property("NPUW_CACHE_DIR").as<std::string>(), "/tmp/bagel_dispatch_cache");

    auto overridden = ov::npuw::ICompiledModel::create(make_plain_model(),
                                                       plugin,
                                                       {{"NPU_USE_NPUW", "YES"},
                                                        {"NPUW_BAGEL", "YES"},
                                                        {ov::cache_dir.name(), "/tmp/bagel_dispatch_cache"},
                                                        {"NPUW_CACHE_DIR", "/tmp/bagel_explicit_cache"}});
    auto bagel_overridden = std::dynamic_pointer_cast<ov::npuw::BagelCompiledModel>(overridden);
    ASSERT_NE(bagel_overridden, nullptr);
    EXPECT_EQ(bagel_overridden->get_property("NPUW_CACHE_DIR").as<std::string>(), "/tmp/bagel_explicit_cache");
}

// Regression: the default factory (ov::npuw::CompiledModel) runs pre_load_transform() on each
// variant. That BF16->FP16 pass must preserve BF16 boundary types so child subgraph ports match
// the BF16 ports advertised by BagelCompiledModel and CompiledModel.
TEST(BagelDispatchTest, DefaultFactoryPreservesBf16BoundaryTypesThroughCompiledModel) {
    auto plugin = std::make_shared<NullPlugin>();
    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    plugin->set_core(core);
    ON_CALL(*core, get_supported_property(testing::_, testing::_, testing::_))
        .WillByDefault([](const std::string&, const ov::AnyMap& properties, const bool) {
            return properties;
        });
    ON_CALL(*core, get_property(testing::_, testing::_, testing::_))
        .WillByDefault([](const std::string&, const std::string& name, const ov::AnyMap&) -> ov::Any {
            if (name == ov::available_devices.name()) {
                return std::vector<std::string>{};
            }
            if (name == ov::intel_npu::compiler_version.name()) {
                return int64_t{0};
            }
            if (name == ov::device::architecture.name()) {
                return std::string{};
            }
            if (name == ov::supported_properties.name() || name == ov::internal::supported_properties.name()) {
                return std::vector<ov::PropertyName>{};
            }
            return {};
        });

    std::vector<std::shared_ptr<ov::Model>> compiled_submodels;
    ON_CALL(*core,
            compile_model(testing::Matcher<const std::shared_ptr<const ov::Model>&>(testing::_),
                          testing::Matcher<const std::string&>(testing::StrEq("CPU")),
                          testing::Matcher<const ov::AnyMap&>(testing::_)))
        .WillByDefault([plugin, &compiled_submodels](const std::shared_ptr<const ov::Model>& submodel,
                                                     const std::string&,
                                                     const ov::AnyMap& props) {
            auto m = std::const_pointer_cast<ov::Model>(submodel);
            compiled_submodels.push_back(m);
            return ov::SoPtr<ov::ICompiledModel>{std::make_shared<CpuSubCompiledModel>(m, plugin, props)};
        });

    const auto dyn = ov::Dimension::dynamic();
    auto param = make_param("pixels", ov::element::bf16, {1, 3, dyn, dyn});
    auto bias = ov::op::v0::Constant::create(ov::element::bf16, {1}, {1.0f});
    auto out_op = std::make_shared<ov::op::v1::Add>(param, bias);
    out_op->output(0).set_names({"features"});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(out_op)},
                                             ov::ParameterVector{param},
                                             "bagel_bf16_default_factory");

    auto compiled = ov::npuw::ICompiledModel::create(
        model,
        plugin,
        {{"NPU_USE_NPUW", "YES"}, {"NPUW_BAGEL", "YES"}, {kDevices, "CPU"}, {"NPUW_UNFOLD_IREQS", "NO"}});
    ASSERT_NE(std::dynamic_pointer_cast<ov::npuw::BagelCompiledModel>(compiled), nullptr);

    auto request = compiled->create_infer_request();
    auto in_tensor = ov::make_tensor(ov::element::bf16, {1, 3, 4, 4});
    std::fill_n(in_tensor->data<ov::bfloat16>(), in_tensor->get_size(), ov::bfloat16(2.f));
    request->set_tensor(compiled->inputs().front(), in_tensor);
    ASSERT_NO_THROW(request->infer());

    ASSERT_FALSE(compiled_submodels.empty());
    EXPECT_EQ(compiled_submodels.front()->input(0).get_element_type(), ov::element::bf16);
    EXPECT_EQ(compiled_submodels.front()->output(0).get_element_type(), ov::element::bf16);
    const auto out_tensor = request->get_tensor(compiled->outputs().front());
    EXPECT_EQ(out_tensor->get_element_type(), ov::element::bf16);
    EXPECT_EQ(out_tensor->get_shape(), (ov::Shape{1, 3, 4, 4}));
}

}  // namespace
