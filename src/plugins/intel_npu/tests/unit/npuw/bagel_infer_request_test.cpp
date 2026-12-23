// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>

#include "llm_test_helpers.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "pipelines/bagel/bagel_compiled_model.hpp"
#include "pipelines/bagel/bagel_utils.hpp"

namespace {

using ov::test::npuw::MockSubCompiledModel;
using ov::test::npuw::NullPlugin;
using Tensor = ov::SoPtr<ov::ITensor>;
using Inputs = std::map<std::string, Tensor>;
using ov::npuw::bagel::kMaskedOut;

constexpr int64_t kHidden = 8, kHeads = 2, kHeadDim = 4, kVocab = 3;

std::shared_ptr<ov::op::v0::Parameter> make_param(const std::string& name,
                                                  ov::element::Type type,
                                                  const ov::PartialShape& shape) {
    auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
    param->output(0).set_names({name});
    return param;
}

std::shared_ptr<ov::op::v0::Result> make_result(const std::shared_ptr<ov::Node>& node, const std::string& name) {
    node->output(0).set_names({name});
    return std::make_shared<ov::op::v0::Result>(node->output(0));
}

template <class T>
std::shared_ptr<ov::Node> make_constant(ov::element::Type type, const ov::Shape& shape, const std::vector<T>& values) {
    return ov::op::v0::Constant::create(type, shape, values);
}

// BAGEL language model reduced to its shape behaviour, with the real port names: logits per und row,
// v_t per gen row and present = past + new rows
std::shared_ptr<ov::Model> build_bagel_lm_model(bool with_sdpa = false) {
    const auto dyn = ov::Dimension::dynamic();
    ov::ParameterVector params{make_param("inputs_embeds", ov::element::f32, {dyn, kHidden}),
                               make_param("und_index", ov::element::i64, {dyn}),
                               make_param("gen_index", ov::element::i64, {dyn}),
                               make_param("position_ids", ov::element::i64, {dyn}),
                               make_param("timestep", ov::element::f32, {1}),
                               make_param("x_t", ov::element::f32, {dyn, kHeadDim}),
                               make_param("vae_position_ids", ov::element::i64, {dyn}),
                               make_param("attention_mask", ov::element::f32, {1, 1, dyn, dyn}),
                               make_param("past_key_values.0.key", ov::element::f32, {1, kHeads, dyn, kHeadDim}),
                               make_param("past_key_values.0.value", ov::element::f32, {1, kHeads, dyn, kHeadDim})};
    const auto axis0 = make_constant<int64_t>(ov::element::i64, {}, {0});
    const auto weights = make_constant(ov::element::f32, {kHidden, kVocab}, std::vector<float>(kHidden * kVocab, 0.5f));
    const auto split = make_constant<int64_t>(ov::element::i64, {3}, {0, kHeads, kHeadDim});
    const auto perm = make_constant<int64_t>(ov::element::i64, {3}, {1, 0, 2});

    auto heads = std::make_shared<ov::op::v1::Reshape>(params[0], split, true);
    auto new_k = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v1::Transpose>(heads, perm), axis0);
    auto new_v = std::make_shared<ov::op::v1::Add>(new_k, make_constant<float>(ov::element::f32, {1}, {0.0f}));
    auto present_key = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{params[8], new_k}, 2);
    auto present_value = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{params[9], new_v}, 2);

    std::shared_ptr<ov::Node> hidden = params[0];
    if (with_sdpa) {
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(new_k,
                                                                             present_key,
                                                                             present_value,
                                                                             params[7],
                                                                             false);
        auto unperm = std::make_shared<ov::op::v1::Transpose>(
            std::make_shared<ov::op::v1::Reshape>(sdpa,
                                                  make_constant<int64_t>(ov::element::i64, {3}, {kHeads, -1, kHeadDim}),
                                                  false),
            perm);
        auto flat = std::make_shared<ov::op::v1::Reshape>(unperm,
                                                          make_constant<int64_t>(ov::element::i64, {2}, {-1, kHidden}),
                                                          false);
        hidden = std::make_shared<ov::op::v1::Add>(params[0], flat);
    }

    auto und_rows = std::make_shared<ov::op::v8::Gather>(hidden, params[1], axis0);
    auto logits = std::make_shared<ov::op::v0::MatMul>(und_rows, weights);
    auto v_t = std::make_shared<ov::op::v1::Add>(params[5], make_constant<float>(ov::element::f32, {1}, {0.0f}));
    return std::make_shared<ov::Model>(ov::ResultVector{make_result(logits, "logits"),
                                                        make_result(v_t, "v_t"),
                                                        make_result(present_key, "present.0.key"),
                                                        make_result(present_value, "present.0.value")},
                                       params,
                                       "bagel_lm");
}

// What every stubbed variant received. Each infer() stamps its outputs with 1000 * (earlier infers) + the
// flat element index, so a test knows what an output must contain.
struct VariantCalls {
    struct Call {
        std::size_t variant;
        Inputs inputs;
    };
    std::vector<std::shared_ptr<ov::Model>> compiled;
    std::vector<Call> calls;
    // Variant outputs read through the request: one per output the BAGEL request crops
    std::size_t output_reads = 0;
};

class FakeSubInferRequest final : public ov::ISyncInferRequest {
public:
    FakeSubInferRequest(const std::shared_ptr<const ov::ICompiledModel>& compiled,
                        std::shared_ptr<VariantCalls> record,
                        std::size_t variant)
        : ov::ISyncInferRequest(compiled),
          m_record(std::move(record)),
          m_variant(variant) {
        for (const auto* ports : {&compiled->inputs(), &compiled->outputs()}) {
            for (const auto& port : *ports) {
                ov::ISyncInferRequest::set_tensor(port, ov::make_tensor(port.get_element_type(), port.get_shape()));
            }
        }
    }

    void infer() override {
        VariantCalls::Call call{m_variant, {}};
        for (const auto& port : get_compiled_model()->inputs()) {
            const auto tensor = ov::ISyncInferRequest::get_tensor(port);
            auto copy = ov::make_tensor(tensor->get_element_type(), tensor->get_shape());
            std::memcpy(copy->data(), tensor->data(), tensor->get_byte_size());
            call.inputs.emplace(port.get_any_name(), copy);
        }
        const auto stamp = static_cast<float>(1000 * m_record->calls.size());
        for (const auto& port : get_compiled_model()->outputs()) {
            const auto tensor = ov::ISyncInferRequest::get_tensor(port);
            if (tensor->get_element_type() == ov::element::bf16) {
                auto* out = tensor->data<ov::bfloat16>();
                for (std::size_t i = 0; i < tensor->get_size(); ++i) {
                    out[i] = ov::bfloat16(stamp + static_cast<float>(i));
                }
            } else {
                std::iota(tensor->data<float>(), tensor->data<float>() + tensor->get_size(), stamp);
            }
        }
        m_record->calls.push_back(std::move(call));
    }
    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override {
        if (find_port(port).is_output()) {
            ++m_record->output_reads;
        }
        return ov::ISyncInferRequest::get_tensor(port);
    }
    void check_tensors() const override {}
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        ov::ProfilingInfo info;
        info.status = ov::ProfilingInfo::Status::EXECUTED;
        info.node_name = "variant_" + std::to_string(m_variant);
        return {info};
    }

private:
    std::shared_ptr<VariantCalls> m_record;
    std::size_t m_variant;
};

class FakeSubCompiledModel final : public MockSubCompiledModel {
public:
    FakeSubCompiledModel(const std::shared_ptr<ov::Model>& model,
                         const std::shared_ptr<const ov::IPlugin>& plugin,
                         std::shared_ptr<VariantCalls> record)
        : MockSubCompiledModel(model, plugin, {}),
          m_record(std::move(record)),
          m_variant(m_record->compiled.size()) {
        m_record->compiled.push_back(model);
    }

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return std::make_shared<FakeSubInferRequest>(shared_from_this(), m_record, m_variant);
    }

private:
    std::shared_ptr<VariantCalls> m_record;
    std::size_t m_variant;
};

template <class T>
Tensor make_tensor_of(const ov::Shape& shape, const std::vector<T>& values) {
    auto tensor = ov::make_tensor(ov::element::from<T>(), shape);
    OPENVINO_ASSERT(tensor->get_size() == values.size());
    if (!values.empty()) {
        std::memcpy(tensor->data(), values.data(), values.size() * sizeof(T));
    }
    return tensor;
}

template <class T>
std::vector<T> read(const Tensor& tensor) {
    return std::vector<T>(tensor->data<const T>(), tensor->data<const T>() + tensor->get_size());
}

template <class T>
std::vector<T> ramp(std::size_t count, T first) {
    std::vector<T> result(count);
    std::iota(result.begin(), result.end(), first);
    return result;
}

template <class Ports>
ov::Output<const ov::Node> find_port(const Ports& ports, const std::string& name) {
    const auto it = std::find_if(ports.begin(), ports.end(), [&](const auto& port) {
        return port.get_names().count(name) > 0;
    });
    OPENVINO_ASSERT(it != ports.end(), "no port ", name);
    return *it;
}

// Inputs of a call with `seq` rows, the last `gen` of them generation tokens, and `kv` past rows
Inputs make_lm_inputs(std::size_t seq, std::size_t kv, std::size_t gen) {
    const std::size_t und = seq - gen, hidden = kHidden, heads = kHeads, head_dim = kHeadDim;
    std::vector<float> mask;
    for (std::size_t r = 0; r < seq; ++r) {
        for (std::size_t c = 0; c < kv + seq; ++c) {
            // Variants with several generation tokens only get masks whose rows are all equal
            mask.push_back(static_cast<float>((gen > 1 ? 0 : r * 100) + c));
        }
    }
    const auto past = ramp<float>(heads * kv * head_dim, 3000);
    return {{"inputs_embeds", make_tensor_of<float>({seq, hidden}, ramp<float>(seq * hidden, 1))},
            {"und_index", make_tensor_of<int64_t>({und}, ramp<int64_t>(und, 0))},
            {"gen_index", make_tensor_of<int64_t>({gen}, ramp<int64_t>(gen, und))},
            {"position_ids", make_tensor_of<int64_t>({seq}, ramp<int64_t>(seq, 100))},
            {"timestep", make_tensor_of<float>({1}, {0.5f})},
            {"x_t", make_tensor_of<float>({gen, head_dim}, ramp<float>(gen * head_dim, 500))},
            {"vae_position_ids", make_tensor_of<int64_t>({gen}, ramp<int64_t>(gen, 700))},
            {"attention_mask", make_tensor_of<float>({1, 1, seq, kv + seq}, mask)},
            {"past_key_values.0.key", make_tensor_of<float>({1, heads, kv, head_dim}, past)},
            {"past_key_values.0.value", make_tensor_of<float>({1, heads, kv, head_dim}, past)}};
}

// The mask a variant with `Sb` rows and `Pb` KV slots must get: every real row shifted to a maximum of 0
// (unless the variant folds the mask, which gets it as it is) with the padded KV columns masked out, and
// padded rows that repeat the last real row and see only themselves among the new columns
std::vector<float> expected_mask(const Tensor& src,
                                 std::size_t S,
                                 std::size_t P,
                                 std::size_t Sb,
                                 std::size_t Pb,
                                 bool fold) {
    const auto in = read<float>(src);
    const auto cols = Pb + Sb;
    const float pad_bias = fold ? -ov::npuw::bagel::kFoldedMaskBiasLimit : -std::numeric_limits<float>::infinity();
    std::vector<float> dst(Sb * cols, pad_bias);
    for (std::size_t r = 0; r < S; ++r) {
        const auto* row = in.data() + r * (P + S);
        const auto shift = fold ? 0.0f : ov::npuw::bagel::mask_row_shift(row, P + S);
        for (std::size_t c = 0; c < P + S; ++c) {
            dst[r * cols + (c < P ? c : Pb + c - P)] = ov::npuw::bagel::to_variant_bias(row[c], shift);
        }
    }
    for (std::size_t r = S; r < Sb; ++r) {
        std::copy_n(dst.begin() + (S - 1) * cols, cols, dst.begin() + r * cols);
        dst[r * cols + Pb + r] = 0.0f;
    }
    return dst;
}

// present.* as reported: the real past rows from past_key_values.* (ramped from 3000), then the real new rows
// out of the trimmed variant output of Sb rows per head that was stamped `stamp + flat index`
std::vector<float> expected_present(float stamp, std::size_t P, std::size_t S, std::size_t Sb) {
    std::vector<float> expected;
    for (std::size_t h = 0; h < kHeads; ++h) {
        for (std::size_t t = 0; t < P + S; ++t) {
            for (std::size_t d = 0; d < kHeadDim; ++d) {
                if (t < P) {
                    expected.push_back(3000.0f + static_cast<float>((h * P + t) * kHeadDim + d));
                } else {
                    const auto row = h * Sb + (t - P);
                    expected.push_back(stamp + static_cast<float>(row * kHeadDim + d));
                }
            }
        }
    }
    return expected;
}

class BagelInferRequestTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_model = build_bagel_lm_model(true);
        m_record = std::make_shared<VariantCalls>();
        auto record = m_record;
        m_compiled = std::make_shared<ov::npuw::BagelCompiledModel>(
            m_model,
            std::make_shared<NullPlugin>(),
            ov::AnyMap{{"NPUW_BAGEL_SEQ_BUCKETS", "4,8"}, {"NPUW_BAGEL_KV_BUCKETS", "4,8"}},
            [record](const std::shared_ptr<ov::Model>& model,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     const ov::AnyMap&) -> std::shared_ptr<ov::ICompiledModel> {
                return std::make_shared<FakeSubCompiledModel>(model, plugin, record);
            });
        m_request = m_compiled->create_infer_request();
    }

    void run(const Inputs& inputs) {
        for (const auto& [name, tensor] : inputs) {
            m_request->set_tensor(find_port(m_compiled->inputs(), name), tensor);
        }
        m_request->infer();
    }

    Tensor output(const std::string& name) {
        return m_request->get_tensor(find_port(m_compiled->outputs(), name));
    }

    // An input of the variant that served the last call
    template <class T>
    std::vector<T> variant_input(const std::string& name) const {
        return read<T>(m_record->calls.back().inputs.at(name));
    }

    std::shared_ptr<ov::Model> m_model;
    std::shared_ptr<VariantCalls> m_record;
    std::shared_ptr<ov::npuw::BagelCompiledModel> m_compiled;
    std::shared_ptr<ov::IAsyncInferRequest> m_request;
};

// --- Padding ----------------------------------------------------------------

TEST_F(BagelInferRequestTest, CallWithoutGenerationTokensGetsADummyOne) {
    const auto inputs = make_lm_inputs(2, 3, 0);
    run(inputs);

    // The 2 real rows are padded to the 4-row bucket: one padded understanding row, then the dummy token
    ASSERT_EQ(m_record->compiled.size(), 1u);
    EXPECT_EQ(m_record->compiled.front()->input("inputs_embeds").get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(variant_input<int64_t>("und_index"), (std::vector<int64_t>{0, 1, 2}));
    EXPECT_EQ(variant_input<int64_t>("gen_index"), (std::vector<int64_t>{3}));
    EXPECT_EQ(variant_input<float>("x_t"), std::vector<float>(4, 0.0f));
    // Padded rows are zero and repeat the last real position
    auto embeds = read<float>(inputs.at("inputs_embeds"));
    embeds.resize(4 * 8, 0.0f);
    EXPECT_EQ(variant_input<float>("inputs_embeds"), embeds);
    EXPECT_EQ(variant_input<int64_t>("position_ids"), (std::vector<int64_t>{100, 101, 101, 101}));
}

// --- Attention mask ---------------------------------------------------------

TEST_F(BagelInferRequestTest, AttentionMaskIsRemappedToThePaddedLayout) {
    struct Case {
        std::size_t seq, kv, gen, padded_seq, padded_kv;
        bool fold;
    };
    // Several generation tokens get the mask folded only when KV fills its bucket (P == Pb); calls with KV
    // padding or a dummy token keep the variant with the mask input
    for (const auto& c : {Case{2, 3, 0, 4, 4, false}, Case{3, 6, 2, 3, 8, false}, Case{4, 4, 2, 4, 4, true}}) {
        const auto inputs = make_lm_inputs(c.seq, c.kv, c.gen);
        run(inputs);
        EXPECT_EQ(variant_input<float>("attention_mask"),
                  expected_mask(inputs.at("attention_mask"), c.seq, c.kv, c.padded_seq, c.padded_kv, c.fold))
            << "S=" << c.seq << " P=" << c.kv << " n_gen=" << c.gen;
    }
}

TEST_F(BagelInferRequestTest, LargeFiniteBiasesKeepTheirDifferences) {
    auto inputs = make_lm_inputs(2, 3, 0);
    auto* mask = inputs.at("attention_mask")->data<float>();
    const std::vector<float> row{-70000.f, -70001.f, -80000.f, -std::numeric_limits<float>::infinity(), -135504.f};
    for (std::size_t r = 0; r < 2; ++r) {
        std::copy(row.begin(), row.end(), mask + r * row.size());
    }
    run(inputs);

    // Rows are shifted to a maximum of 0 without clamping finite entries, so -70000 and -70001 stay one apart,
    // an exact 65504 spread hits kMaskedOut, and -inf stays -inf
    const auto inner = variant_input<float>("attention_mask");  // 4 rows of 3 past slots, 1 padded, 4 new
    EXPECT_EQ(inner[0], 0.f);
    EXPECT_EQ(inner[1], -1.f);
    EXPECT_EQ(inner[2], -10000.f);
    EXPECT_EQ(inner[3], -std::numeric_limits<float>::infinity());  // padded KV slot
    EXPECT_EQ(inner[4], -std::numeric_limits<float>::infinity());  // first new column holds -inf
    EXPECT_EQ(inner[5], kMaskedOut);                               // -135504 - (-70000) == -65504
    EXPECT_EQ(inner, expected_mask(inputs.at("attention_mask"), 2, 3, 4, 4, false));
}

TEST_F(BagelInferRequestTest, UnsupportedAttentionMaskRangesAreRejectedBeforeAnyVariantRuns) {
    const auto inf = std::numeric_limits<float>::infinity();
    for (const auto& bad_row : {std::vector<float>{-70000.f, -135505.f, -inf, -inf, -inf},
                                std::vector<float>{0.f, -1e30f, -inf, -inf, -inf},
                                std::vector<float>{0.f, inf, -inf, -inf, -inf},
                                std::vector<float>{0.f, std::nanf(""), -inf, -inf, -inf}}) {
        auto inputs = make_lm_inputs(2, 3, 0);
        auto* mask = inputs.at("attention_mask")->data<float>();
        for (std::size_t r = 0; r < 2; ++r) {
            std::copy(bad_row.begin(), bad_row.end(), mask + r * bad_row.size());
        }
        EXPECT_THROW(run(inputs), ov::Exception);
    }
    EXPECT_TRUE(m_record->compiled.empty());
    EXPECT_TRUE(m_record->calls.empty());
}

TEST_F(BagelInferRequestTest, MaskIsFoldedOnlyWhenThatKeepsItsMeaning) {
    run(make_lm_inputs(4, 4, 2));
    EXPECT_EQ(m_record->compiled.size(), 1u);  // equal rows within the limit, no KV padding: folded variant

    auto biased = make_lm_inputs(4, 4, 2);
    for (std::size_t r = 0; r < 4; ++r) {
        biased.at("attention_mask")->data<float>()[r * 8 + 2] = 600.f;  // equal rows, but beyond the folded limit
    }
    run(biased);
    EXPECT_EQ(m_record->compiled.size(), 2u);  // another variant: the one with the mask input

    auto different_rows = make_lm_inputs(4, 4, 2);
    different_rows.at("attention_mask")->data<float>()[9] += 1.f;
    run(different_rows);
    EXPECT_EQ(m_record->compiled.size(), 2u);  // the same variant as before

    run(make_lm_inputs(3, 6, 2));  // KV padding (P=6 < Pb=8): keeps the variant with the mask input
    EXPECT_EQ(m_record->compiled.size(), 3u);
    EXPECT_EQ(variant_input<float>("attention_mask"),
              expected_mask(make_lm_inputs(3, 6, 2).at("attention_mask"), 3, 6, 3, 8, false));

    // The call that folds is given the mask unchanged, the others the shifted one
    run(make_lm_inputs(4, 4, 2));
    EXPECT_EQ(m_record->calls.back().variant, 0u);
    EXPECT_EQ(variant_input<float>("attention_mask"),
              expected_mask(make_lm_inputs(4, 4, 2).at("attention_mask"), 4, 4, 4, 4, true));
}

// When FoldKeyPaddingMask changes no SDPA nodes (e.g. a graph with no foldable SDPA), requests with
// foldable and non-foldable masks must share the unfolded variant rather than recompiling under a
// one-entry cap.
TEST_F(BagelInferRequestTest, FoldMaskNoOpReusesUnfoldedVariantWithOneEntryCap) {
    for (bool start_with_foldable : {true, false}) {
        m_record = std::make_shared<VariantCalls>();
        m_compiled = std::make_shared<ov::npuw::BagelCompiledModel>(
            build_bagel_lm_model(false),
            std::make_shared<NullPlugin>(),
            ov::AnyMap{{"NPUW_BAGEL_SEQ_BUCKETS", "4,8"},
                       {"NPUW_BAGEL_KV_BUCKETS", "4,8"},
                       {"NPUW_BAGEL_MAX_LM_VARIANTS", "1"}},
            [record = m_record](const std::shared_ptr<ov::Model>& model,
                                const std::shared_ptr<const ov::IPlugin>& plugin,
                                const ov::AnyMap&) -> std::shared_ptr<ov::ICompiledModel> {
                return std::make_shared<FakeSubCompiledModel>(model, plugin, record);
            });
        m_request = m_compiled->create_infer_request();

        auto foldable = make_lm_inputs(4, 4, 2);
        auto non_foldable = make_lm_inputs(4, 4, 2);
        for (std::size_t r = 0; r < 4; ++r) {
            non_foldable.at("attention_mask")->data<float>()[r * 8 + 2] = 600.f;
        }

        const auto& first = start_with_foldable ? foldable : non_foldable;
        const auto& second = start_with_foldable ? non_foldable : foldable;
        for (int iter = 0; iter < 3; ++iter) {
            run(first);
            EXPECT_EQ(m_record->compiled.size(), 1u)
                << "start_with_foldable=" << start_with_foldable << " iter=" << iter;
            run(second);
            EXPECT_EQ(m_record->compiled.size(), 1u)
                << "start_with_foldable=" << start_with_foldable << " iter=" << iter;
        }
    }
}

// --- Past KV ----------------------------------------------------------------

// Only the padded KV rows are cleared, so a shorter context on the same variant must not see rows left
// behind by a longer one
TEST_F(BagelInferRequestTest, PaddedPastRowsAreClearedWhenTheContextShrinks) {
    // The past of `P` rows per head as the variant must get it: the real rows, then zeros up to 8
    const auto expected_past = [](std::size_t P) {
        std::vector<float> expected;
        for (std::size_t h = 0; h < kHeads; ++h) {
            for (std::size_t t = 0; t < 8; ++t) {
                for (std::size_t d = 0; d < kHeadDim; ++d) {
                    expected.push_back(t < P ? 3000.f + static_cast<float>((h * P + t) * kHeadDim + d) : 0.f);
                }
            }
        }
        return expected;
    };

    run(make_lm_inputs(2, 8, 0));  // fills the KV bucket of 8: nothing to clear
    EXPECT_EQ(variant_input<float>("past_key_values.0.key"), expected_past(8));

    run(make_lm_inputs(2, 6, 0));  // the same variant, with 2 padded rows per head
    ASSERT_EQ(m_record->compiled.size(), 1u);
    EXPECT_EQ(variant_input<float>("past_key_values.0.key"), expected_past(6));
    EXPECT_EQ(variant_input<float>("past_key_values.0.value"), expected_past(6));
}

TEST_F(BagelInferRequestTest, PaddedEmbedsRowsAreClearedWhenTheSequenceShrinks) {
    const auto expected_embeds = [](std::size_t S, std::size_t Sb) {
        auto expected = ramp<float>(S * kHidden, 1.f);
        expected.resize(Sb * kHidden, 0.f);
        return expected;
    };

    run(make_lm_inputs(3, 4, 0));  // bucket Sb=4: 3 real rows + 1 padded row
    EXPECT_EQ(variant_input<float>("inputs_embeds"), expected_embeds(3, 4));

    run(make_lm_inputs(1, 4, 0));  // reuses the same Sb=4 variant: rows 1..3 must be cleared
    ASSERT_EQ(m_record->compiled.size(), 1u);
    EXPECT_EQ(variant_input<float>("inputs_embeds"), expected_embeds(1, 4));

    run(make_lm_inputs(4, 4, 2));  // real generation tokens: Sb == S == 4, all rows copied with no padding
    EXPECT_EQ(variant_input<float>("inputs_embeds"), expected_embeds(4, 4));
}

// --- Output cropping --------------------------------------------------------

TEST_F(BagelInferRequestTest, OutputsAreCroppedToTheRealShapes) {
    run(make_lm_inputs(2, 3, 0));

    // The variant computed 3 logits rows, 1 v_t row and 4 trimmed present rows; 2, 0 and 3 + 2 of them are real
    EXPECT_EQ(output("logits")->get_shape(), (ov::Shape{2, 3}));
    EXPECT_EQ(read<float>(output("logits")), ramp<float>(6, 0));
    EXPECT_EQ(output("v_t")->get_shape(), (ov::Shape{0, 4}));
    EXPECT_EQ(output("present.0.key")->get_shape(), (ov::Shape{1, 2, 5, 4}));
    EXPECT_EQ(read<float>(output("present.0.key")), expected_present(0.0f, 3, 2, 4));
    EXPECT_EQ(read<float>(output("present.0.value")), expected_present(0.0f, 3, 2, 4));

    // Outside decode the variant has no logits output at all, so they are reported with zero rows
    run(make_lm_inputs(5, 3, 0));
    EXPECT_EQ(output("logits")->get_shape(), (ov::Shape{0, 3}));
    EXPECT_EQ(read<float>(output("present.0.key")), expected_present(1000.0f, 3, 5, 8));
}

// --- Caller-held outputs ----------------------------------------------------

TEST_F(BagelInferRequestTest, OutputTensorsHeldByTheCallerAreFilledInPlace) {
    auto bound = make_tensor_of<float>({2, 3}, std::vector<float>(6, -1.0f));
    m_request->set_tensor(find_port(m_compiled->outputs(), "logits"), bound);
    run(make_lm_inputs(2, 3, 0));
    EXPECT_EQ(read<float>(bound), ramp<float>(6, 0));  // nothing was read back through the request

    const auto handle = output("present.0.key");
    run(make_lm_inputs(3, 1, 0));
    EXPECT_EQ(handle->get_shape(), (ov::Shape{1, 2, 4, 4}));
    EXPECT_EQ(read<float>(handle), expected_present(1000.0f, 1, 3, 4));

    // The compiled model has ports of its own, but callers may still pass the ones of the original model
    EXPECT_EQ(read<float>(m_request->get_tensor(find_port(m_model->outputs(), "logits"))), ramp<float>(9, 1000));
}

// The GenAI pipeline copies the KV cache after prefill and then reuses the request for the denoising steps,
// reading only v_t: outputs read once but no longer held must not be cropped on every later call
TEST_F(BagelInferRequestTest, OutputsReadAndReleasedAreCroppedOnlyWhenReadAgain) {
    run(make_lm_inputs(2, 3, 0));
    for (const auto* name : {"logits", "present.0.key", "present.0.value"}) {
        EXPECT_FALSE(read<float>(output(name)).empty()) << name;  // the handle is dropped right away
    }

    const auto reads = m_record->output_reads;
    run(make_lm_inputs(4, 4, 2));
    EXPECT_EQ(output("v_t")->get_shape(), (ov::Shape{2, 4}));
    EXPECT_EQ(m_record->output_reads - reads, 1u);  // v_t only

    // Rebinding past_key_values.* for the next step must not trigger eager cropping of unread present.* outputs,
    // and reading present.* before the next infer() must still see the previous call's past rows
    const auto replacement_past = make_tensor_of<float>({1, kHeads, 2, kHeadDim}, std::vector<float>(16, -99.0f));
    m_request->set_tensor(find_port(m_compiled->inputs(), "past_key_values.0.key"), replacement_past);
    EXPECT_EQ(m_record->output_reads - reads, 1u);

    // Read again, a released output is cropped from the latest call with its captured past rows
    EXPECT_EQ(read<float>(output("present.0.key")), expected_present(1000.0f, 4, 4, 4));
}

TEST_F(BagelInferRequestTest, StridedOutputTensorIsFilledRespectingItsStrides) {
    ov::Tensor backing(ov::element::f32, ov::Shape{2, 5});  // rows of 5 elements, the view takes 3 of them
    std::fill_n(backing.data<float>(), 10, -1.0f);
    ov::Tensor view(backing, ov::Coordinate{0, 0}, ov::Coordinate{2, 3});
    ASSERT_FALSE(view.is_continuous());
    m_request->set_tensor(find_port(m_compiled->outputs(), "logits"), ov::get_tensor_impl(view));

    run(make_lm_inputs(2, 3, 0));

    // Raw copies would write the two rows back to back; the two columns outside of the view stay untouched
    const std::vector<float> expected{0.f, 1.f, 2.f, -1.f, -1.f, 3.f, 4.f, 5.f, -1.f, -1.f};
    EXPECT_EQ(std::vector<float>(backing.data<float>(), backing.data<float>() + 10), expected);

    // Resizing the ROI to one row makes it continuous; a subsequent two-row call makes it strided again after
    // set_shape() and must still use the stride-aware copy_to() fallback without touching padding columns
    run(make_lm_inputs(1, 3, 0));
    ASSERT_TRUE(view.is_continuous());
    EXPECT_EQ(view.get_shape(), (ov::Shape{1, 3}));

    std::fill_n(backing.data<float>(), 10, -1.0f);
    run(make_lm_inputs(2, 3, 0));
    EXPECT_FALSE(view.is_continuous());
    EXPECT_EQ(view.get_shape(), (ov::Shape{2, 3}));
    const std::vector<float>
        expected_after_regrow{2000.f, 2001.f, 2002.f, -1.f, -1.f, 2003.f, 2004.f, 2005.f, -1.f, -1.f};
    EXPECT_EQ(std::vector<float>(backing.data<float>(), backing.data<float>() + 10), expected_after_regrow);
}

// --- Variants ---------------------------------------------------------------

TEST_F(BagelInferRequestTest, VariantsAreCachedPerBucket) {
    const auto decode = make_lm_inputs(2, 3, 0);   // S=4 n_gen=1 P=4
    const auto prefill = make_lm_inputs(5, 3, 0);  // S=8 n_gen=1 P=4
    const auto wide = make_lm_inputs(3, 6, 2);     // S=3 n_gen=2 P=8

    for (const auto* call : {&decode, &prefill, &wide, &decode, &prefill, &wide}) {
        run(*call);
    }
    // Only two inner requests stay alive, but a variant that was dropped is not compiled again
    EXPECT_EQ(m_record->compiled.size(), 3u);
    std::vector<std::size_t> served_by;
    for (const auto& call : m_record->calls) {
        served_by.push_back(call.variant);
    }
    EXPECT_EQ(served_by, (std::vector<std::size_t>{0, 1, 2, 0, 1, 2}));
}

// --- Input validation -------------------------------------------------------

TEST_F(BagelInferRequestTest, MalformedInputsAreRejectedBeforeAnyVariantRuns) {
    auto wrong_hidden_size = make_lm_inputs(2, 3, 0);
    wrong_hidden_size["inputs_embeds"] = make_tensor_of<float>({2, 9}, ramp<float>(18, 1));
    EXPECT_ANY_THROW(run(wrong_hidden_size));

    auto index_outside_sequence = make_lm_inputs(2, 3, 0);
    index_outside_sequence["und_index"] = make_tensor_of<int64_t>({2}, {0, 5});
    EXPECT_ANY_THROW(run(index_outside_sequence));

    // Duplicates within und_index, within gen_index, or across both leave sequence rows uncovered
    auto duplicate_in_und = make_lm_inputs(3, 3, 1);
    duplicate_in_und["und_index"] = make_tensor_of<int64_t>({2}, {0, 0});
    duplicate_in_und["gen_index"] = make_tensor_of<int64_t>({1}, {1});
    EXPECT_THROW(run(duplicate_in_und), ov::Exception);

    auto duplicate_in_gen = make_lm_inputs(3, 3, 2);
    duplicate_in_gen["und_index"] = make_tensor_of<int64_t>({1}, {0});
    duplicate_in_gen["gen_index"] = make_tensor_of<int64_t>({2}, {1, 1});
    EXPECT_THROW(run(duplicate_in_gen), ov::Exception);

    auto duplicate_across_lists = make_lm_inputs(3, 3, 1);
    duplicate_across_lists["und_index"] = make_tensor_of<int64_t>({2}, {0, 1});
    duplicate_across_lists["gen_index"] = make_tensor_of<int64_t>({1}, {1});
    EXPECT_THROW(run(duplicate_across_lists), ov::Exception);

    EXPECT_TRUE(m_record->calls.empty());
}

TEST_F(BagelInferRequestTest, BindingNewOutputTensorDoesNotOverwriteItWithStaleResults) {
    // First call leaves logits pending (unread)
    run(make_lm_inputs(2, 3, 0));

    // Binding a fresh buffer for the next call must leave it untouched until the next infer()
    auto fresh = make_tensor_of<float>({1, 3}, std::vector<float>{-7.f, -8.f, -9.f});
    m_request->set_tensor(find_port(m_compiled->outputs(), "logits"), fresh);
    EXPECT_EQ(fresh->get_shape(), (ov::Shape{1, 3}));
    EXPECT_EQ(read<float>(fresh), (std::vector<float>{-7.f, -8.f, -9.f}));

    run(make_lm_inputs(1, 3, 0));
    EXPECT_EQ(fresh->get_shape(), (ov::Shape{1, 3}));
    EXPECT_EQ(read<float>(fresh), ramp<float>(3, 1000.f));
}

TEST_F(BagelInferRequestTest, MismatchedPresentOutputElementTypeIsRejectedWithoutOverflow) {
    auto narrow = ov::make_tensor(ov::element::f16, ov::Shape{1, kHeads, 5, kHeadDim});
    EXPECT_THROW(m_request->set_tensor(find_port(m_compiled->outputs(), "present.0.key"), narrow), ov::Exception);
}

// --- Per-shape inference mode -----------------------------------------------

TEST(BagelPerShapeInferRequestTest, ReusesSwitchesVariantsAndPopulatesPreboundOutputs) {
    const auto dyn = ov::Dimension::dynamic();
    auto param = make_param("pixels", ov::element::f32, {1, 3, dyn, dyn});
    auto out_op = std::make_shared<ov::op::v1::Add>(param, make_constant<float>(ov::element::f32, {1}, {0.0f}));
    auto model = std::make_shared<ov::Model>(ov::ResultVector{make_result(out_op, "features")},
                                             ov::ParameterVector{param},
                                             "bagel_vision");

    auto record = std::make_shared<VariantCalls>();
    auto compiled = std::make_shared<ov::npuw::BagelCompiledModel>(
        model,
        std::make_shared<NullPlugin>(),
        ov::AnyMap{},
        [record](const std::shared_ptr<ov::Model>& m,
                 const std::shared_ptr<const ov::IPlugin>& plugin,
                 const ov::AnyMap&) -> std::shared_ptr<ov::ICompiledModel> {
            return std::make_shared<FakeSubCompiledModel>(m, plugin, record);
        });
    ASSERT_EQ(compiled->mode(), ov::npuw::BagelCompiledModel::Mode::PER_SHAPE);

    auto request = compiled->create_infer_request();
    const auto in_port = compiled->inputs().front();
    const auto out_port = compiled->outputs().front();

    // Incompatible rank/channel count and element type are rejected before compiling any variant
    request->set_tensor(in_port, make_tensor_of<float>({1, 4, 2, 2}, std::vector<float>(16, 1.f)));
    EXPECT_THROW(request->infer(), ov::Exception);
    EXPECT_THROW(request->set_tensor(in_port, make_tensor_of<int32_t>({1, 3, 2, 2}, std::vector<int32_t>(12, 1))),
                 ov::Exception);
    EXPECT_TRUE(record->compiled.empty());

    // Prebound output is populated in place and resized when switching to another input shape
    auto bound = make_tensor_of<float>({1, 3, 2, 2}, std::vector<float>(12, -1.f));
    request->set_tensor(out_port, bound);

    const auto small_in = make_tensor_of<float>({1, 3, 2, 2}, ramp<float>(12, 1.f));
    request->set_tensor(in_port, small_in);
    request->infer();
    EXPECT_EQ(record->compiled.size(), 1u);
    EXPECT_EQ(read<float>(bound), ramp<float>(12, 0.f));

    // Different spatial shape compiles a second variant and updates the prebound output
    const auto large_in = make_tensor_of<float>({1, 3, 2, 3}, ramp<float>(18, 10.f));
    request->set_tensor(in_port, large_in);
    request->infer();
    EXPECT_EQ(record->compiled.size(), 2u);
    EXPECT_EQ(bound->get_shape(), (ov::Shape{1, 3, 2, 3}));
    EXPECT_EQ(read<float>(bound), ramp<float>(18, 1000.f));

    // Switching back to the first shape reuses variant 0 without recompiling
    request->set_tensor(in_port, small_in);
    request->infer();
    EXPECT_EQ(record->compiled.size(), 2u);
    EXPECT_EQ(record->calls.back().variant, 0u);
    EXPECT_EQ(bound->get_shape(), (ov::Shape{1, 3, 2, 2}));
    EXPECT_EQ(read<float>(bound), ramp<float>(12, 2000.f));
}

TEST(BagelPerShapeInferRequestTest, ResolutionSweepReleasesUnusedVariants) {
    const auto dyn = ov::Dimension::dynamic();
    auto param = make_param("pixels", ov::element::f32, {1, 3, dyn, dyn});
    auto out_op = std::make_shared<ov::op::v1::Add>(param, make_constant<float>(ov::element::f32, {1}, {0.0f}));
    auto model = std::make_shared<ov::Model>(ov::ResultVector{make_result(out_op, "features")},
                                             ov::ParameterVector{param},
                                             "bagel_vision");

    auto record = std::make_shared<VariantCalls>();
    std::vector<std::weak_ptr<ov::ICompiledModel>> created;
    auto compiled = std::make_shared<ov::npuw::BagelCompiledModel>(
        model,
        std::make_shared<NullPlugin>(),
        ov::AnyMap{},
        [record, &created](const std::shared_ptr<ov::Model>& m,
                           const std::shared_ptr<const ov::IPlugin>& plugin,
                           const ov::AnyMap&) -> std::shared_ptr<ov::ICompiledModel> {
            auto sub = std::make_shared<FakeSubCompiledModel>(m, plugin, record);
            created.emplace_back(sub);
            return sub;
        });
    ASSERT_EQ(compiled->mode(), ov::npuw::BagelCompiledModel::Mode::PER_SHAPE);
    const auto max_retained = compiled->max_shape_variants();
    ASSERT_GT(max_retained, 0u);

    auto request = compiled->create_infer_request();
    const auto in_port = compiled->inputs().front();
    const auto out_port = compiled->outputs().front();

    const std::vector<std::pair<std::size_t, std::size_t>> resolutions{
        {8, 8},
        {8, 12},
        {12, 8},
        {12, 12},
        {16, 16},
        {16, 24},
        {24, 16},
        {24, 24},
    };
    ASSERT_GT(resolutions.size(), max_retained);

    const auto live_count = [&]() {
        return static_cast<std::size_t>(std::count_if(created.begin(), created.end(), [](const auto& wp) {
            return !wp.expired();
        }));
    };

    for (std::size_t i = 0; i < resolutions.size(); ++i) {
        const auto [h, w] = resolutions[i];
        const ov::Shape shape{1, 3, h, w};
        request->set_tensor(in_port, make_tensor_of<float>(shape, ramp<float>(3 * h * w, 1.f)));
        request->infer();
        EXPECT_EQ(request->get_tensor(out_port)->get_shape(), shape);
        EXPECT_LE(live_count(), max_retained) << "after resolution index " << i;
    }

    EXPECT_EQ(created.size(), resolutions.size());
    EXPECT_EQ(live_count(), max_retained);

    // Earlier resolutions outside the retention window must be evicted and destroyed
    const auto evicted_count = resolutions.size() - max_retained;
    for (std::size_t i = 0; i < evicted_count; ++i) {
        const auto [h, w] = resolutions[i];
        EXPECT_FALSE(compiled->has_shape_variant({ov::Shape{1, 3, h, w}})) << "index " << i;
        EXPECT_TRUE(created[i].expired()) << "evicted variant " << i << " still alive";
    }
    for (std::size_t i = evicted_count; i < resolutions.size(); ++i) {
        const auto [h, w] = resolutions[i];
        EXPECT_TRUE(compiled->has_shape_variant({ov::Shape{1, 3, h, w}})) << "index " << i;
        EXPECT_FALSE(created[i].expired()) << "retained variant " << i << " unexpectedly expired";
    }

    // Re-running a retained resolution reuses its cached compiled child without recompiling
    const auto [retained_h, retained_w] = resolutions[evicted_count];
    const ov::Shape retained_shape{1, 3, retained_h, retained_w};
    request->set_tensor(in_port, make_tensor_of<float>(retained_shape, ramp<float>(3 * retained_h * retained_w, 1.f)));
    request->infer();
    EXPECT_EQ(created.size(), resolutions.size());
    EXPECT_EQ(live_count(), max_retained);
}

TEST_F(BagelInferRequestTest, ForwardsProfilingInfoFromMostRecentVariant) {
    EXPECT_TRUE(m_request->get_profiling_info().empty());

    run(make_lm_inputs(2, 3, 0));
    auto prof = m_request->get_profiling_info();
    ASSERT_EQ(prof.size(), 1u);
    EXPECT_EQ(prof[0].node_name, "variant_0");

    run(make_lm_inputs(5, 3, 0));
    prof = m_request->get_profiling_info();
    ASSERT_EQ(prof.size(), 1u);
    EXPECT_EQ(prof[0].node_name, "variant_1");
}

TEST(BagelPerShapeInferRequestTest, ForwardsProfilingInfoFromMostRecentVariant) {
    const auto dyn = ov::Dimension::dynamic();
    auto param = make_param("pixels", ov::element::f32, {1, 3, dyn, dyn});
    auto out_op = std::make_shared<ov::op::v1::Add>(param, make_constant<float>(ov::element::f32, {1}, {0.0f}));
    auto model = std::make_shared<ov::Model>(ov::ResultVector{make_result(out_op, "features")},
                                             ov::ParameterVector{param},
                                             "bagel_vision");

    auto record = std::make_shared<VariantCalls>();
    auto compiled = std::make_shared<ov::npuw::BagelCompiledModel>(
        model,
        std::make_shared<NullPlugin>(),
        ov::AnyMap{},
        [record](const std::shared_ptr<ov::Model>& m,
                 const std::shared_ptr<const ov::IPlugin>& plugin,
                 const ov::AnyMap&) -> std::shared_ptr<ov::ICompiledModel> {
            return std::make_shared<FakeSubCompiledModel>(m, plugin, record);
        });
    auto request = compiled->create_infer_request();
    EXPECT_TRUE(request->get_profiling_info().empty());

    const auto in_port = compiled->inputs().front();
    request->set_tensor(in_port, make_tensor_of<float>({1, 3, 2, 2}, ramp<float>(12, 1.f)));
    request->infer();
    auto prof = request->get_profiling_info();
    ASSERT_EQ(prof.size(), 1u);
    EXPECT_EQ(prof[0].node_name, "variant_0");

    request->set_tensor(in_port, make_tensor_of<float>({1, 3, 2, 3}, ramp<float>(18, 1.f)));
    request->infer();
    prof = request->get_profiling_info();
    ASSERT_EQ(prof.size(), 1u);
    EXPECT_EQ(prof[0].node_name, "variant_1");
}

TEST(BagelBf16InferRequestTest, LanguageModelAndPerShapeModesPreserveBf16BoundaryTypes) {
    // 1. LANGUAGE_MODEL mode with BF16 activations/KV/weights and f32 attention_mask
    {
        const auto dyn = ov::Dimension::dynamic();
        ov::ParameterVector params{
            make_param("inputs_embeds", ov::element::bf16, {dyn, kHidden}),
            make_param("und_index", ov::element::i64, {dyn}),
            make_param("gen_index", ov::element::i64, {dyn}),
            make_param("position_ids", ov::element::i64, {dyn}),
            make_param("timestep", ov::element::bf16, {1}),
            make_param("x_t", ov::element::bf16, {dyn, kHeadDim}),
            make_param("vae_position_ids", ov::element::i64, {dyn}),
            make_param("attention_mask", ov::element::f32, {1, 1, dyn, dyn}),
            make_param("past_key_values.0.key", ov::element::bf16, {1, kHeads, dyn, kHeadDim}),
            make_param("past_key_values.0.value", ov::element::bf16, {1, kHeads, dyn, kHeadDim})};
        const auto axis0 = make_constant<int64_t>(ov::element::i64, {}, {0});
        const auto weights = ov::op::v0::Constant::create(ov::element::bf16,
                                                          {kHidden, kVocab},
                                                          std::vector<float>(kHidden * kVocab, 0.5f));
        const auto split = make_constant<int64_t>(ov::element::i64, {3}, {0, kHeads, kHeadDim});
        const auto perm = make_constant<int64_t>(ov::element::i64, {3}, {1, 0, 2});

        auto und_rows = std::make_shared<ov::op::v8::Gather>(params[0], params[1], axis0);
        auto logits = std::make_shared<ov::op::v0::MatMul>(und_rows, weights);
        auto v_t =
            std::make_shared<ov::op::v1::Add>(params[5], ov::op::v0::Constant::create(ov::element::bf16, {1}, {0.f}));
        auto heads = std::make_shared<ov::op::v1::Reshape>(params[0], split, true);
        auto new_k =
            std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v1::Transpose>(heads, perm), axis0);
        auto new_v =
            std::make_shared<ov::op::v1::Add>(new_k, ov::op::v0::Constant::create(ov::element::bf16, {1}, {0.f}));
        auto present_key = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{params[8], new_k}, 2);
        auto present_value = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{params[9], new_v}, 2);
        auto model = std::make_shared<ov::Model>(ov::ResultVector{make_result(logits, "logits"),
                                                                  make_result(v_t, "v_t"),
                                                                  make_result(present_key, "present.0.key"),
                                                                  make_result(present_value, "present.0.value")},
                                                 params,
                                                 "bagel_lm_bf16");

        auto record = std::make_shared<VariantCalls>();
        auto compiled = std::make_shared<ov::npuw::BagelCompiledModel>(
            model,
            std::make_shared<NullPlugin>(),
            ov::AnyMap{{"NPUW_BAGEL_SEQ_BUCKETS", "4,8"}, {"NPUW_BAGEL_KV_BUCKETS", "4,8"}},
            [record](const std::shared_ptr<ov::Model>& m,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     const ov::AnyMap&) -> std::shared_ptr<ov::ICompiledModel> {
                return std::make_shared<FakeSubCompiledModel>(m, plugin, record);
            });
        ASSERT_EQ(compiled->mode(), ov::npuw::BagelCompiledModel::Mode::LANGUAGE_MODEL);

        auto request = compiled->create_infer_request();
        const auto bf16_tensor = [](const ov::Shape& shape, float start) {
            auto t = ov::make_tensor(ov::element::bf16, shape);
            auto* d = t->data<ov::bfloat16>();
            for (std::size_t i = 0; i < t->get_size(); ++i) {
                d[i] = ov::bfloat16(start + static_cast<float>(i));
            }
            return t;
        };
        const Inputs inputs{
            {"inputs_embeds", bf16_tensor({2, kHidden}, 1.f)},
            {"und_index", make_tensor_of<int64_t>({2}, {0, 1})},
            {"gen_index", make_tensor_of<int64_t>({0}, {})},
            {"position_ids", make_tensor_of<int64_t>({2}, {0, 1})},
            {"timestep", bf16_tensor({1}, 0.5f)},
            {"x_t", bf16_tensor({0, kHeadDim}, 0.f)},
            {"vae_position_ids", make_tensor_of<int64_t>({0}, {})},
            {"attention_mask", make_tensor_of<float>({1, 1, 2, 5}, std::vector<float>(10, 0.f))},
            {"past_key_values.0.key", bf16_tensor({1, kHeads, 3, kHeadDim}, 10.f)},
            {"past_key_values.0.value", bf16_tensor({1, kHeads, 3, kHeadDim}, 20.f)},
        };
        for (const auto& [name, tensor] : inputs) {
            request->set_tensor(find_port(compiled->inputs(), name), tensor);
        }
        ASSERT_NO_THROW(request->infer());
        ASSERT_EQ(record->compiled.size(), 1u);
        EXPECT_EQ(record->compiled[0]->input("inputs_embeds").get_element_type(), ov::element::bf16);
        EXPECT_EQ(record->compiled[0]->output("logits").get_element_type(), ov::element::bf16);

        const auto out_logits = request->get_tensor(find_port(compiled->outputs(), "logits"));
        EXPECT_EQ(out_logits->get_element_type(), ov::element::bf16);
        EXPECT_EQ(out_logits->get_shape(), (ov::Shape{2, kVocab}));
        const auto out_present = request->get_tensor(find_port(compiled->outputs(), "present.0.key"));
        EXPECT_EQ(out_present->get_element_type(), ov::element::bf16);
        EXPECT_EQ(out_present->get_shape(), (ov::Shape{1, kHeads, 5, kHeadDim}));
    }

    // 2. PER_SHAPE mode with BF16 inputs, weights, and outputs
    {
        const auto dyn = ov::Dimension::dynamic();
        auto param = make_param("pixels", ov::element::bf16, {1, 3, dyn, dyn});
        auto bias = ov::op::v0::Constant::create(ov::element::bf16, {1}, {1.0f});
        auto out_op = std::make_shared<ov::op::v1::Add>(param, bias);
        auto model = std::make_shared<ov::Model>(ov::ResultVector{make_result(out_op, "features")},
                                                 ov::ParameterVector{param},
                                                 "bagel_vision_bf16");

        auto record = std::make_shared<VariantCalls>();
        auto compiled = std::make_shared<ov::npuw::BagelCompiledModel>(
            model,
            std::make_shared<NullPlugin>(),
            ov::AnyMap{},
            [record](const std::shared_ptr<ov::Model>& m,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     const ov::AnyMap&) -> std::shared_ptr<ov::ICompiledModel> {
                return std::make_shared<FakeSubCompiledModel>(m, plugin, record);
            });
        ASSERT_EQ(compiled->mode(), ov::npuw::BagelCompiledModel::Mode::PER_SHAPE);

        auto request = compiled->create_infer_request();
        auto in = ov::make_tensor(ov::element::bf16, {1, 3, 2, 2});
        std::fill_n(in->data<ov::bfloat16>(), in->get_size(), ov::bfloat16(2.f));
        request->set_tensor(compiled->inputs().front(), in);
        ASSERT_NO_THROW(request->infer());
        ASSERT_EQ(record->compiled.size(), 1u);
        EXPECT_EQ(record->compiled[0]->input("pixels").get_element_type(), ov::element::bf16);
        EXPECT_EQ(record->compiled[0]->output("features").get_element_type(), ov::element::bf16);

        const auto out = request->get_tensor(compiled->outputs().front());
        EXPECT_EQ(out->get_element_type(), ov::element::bf16);
        EXPECT_EQ(out->get_shape(), (ov::Shape{1, 3, 2, 2}));
    }
}

}  // namespace
