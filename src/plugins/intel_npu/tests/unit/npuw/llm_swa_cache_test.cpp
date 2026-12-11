// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Request-level regression tests for SwaKVCacheHelper: classifying SWA-managed
// KV names, sharing SWA tensors across generate variants, and handing SWA past
// KV off between prefill and generate. Submodels are compiled through a factory
// that returns fake sub-requests whose infer() stamps every "present" output
// with a call-local, increasing byte value ("color") and zeroes everything
// else, so every byte observed in an SWA KV tensor was moved there by the
// plugin's own SWA plumbing, not the fake compute.
//
// The low-level write algorithms are already covered by
// sliding_window_manager_update_kv_cache_test.cpp; these tests stay within the
// SWA window to exercise the wiring only, not that math.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "executor.hpp"
#include "infer_request_utils.hpp"
#include "llm_compiled_model.hpp"
#include "llm_infer_request.hpp"
#include "llm_test_helpers.hpp"
#include "openvino/openvino.hpp"
#include "util.hpp"

namespace ov::test::npuw {

struct LLMSwaCacheTestAccess {
    using Request = ov::npuw::LLMInferRequest;

    static const ov::npuw::LLMCompiledModel::KVCacheDesc& desc(Request& req) {
        return req.m_npuw_llm_compiled_model->m_kvcache_desc;
    }

    static const std::vector<std::string>& swa_past_names(const Request& req) {
        return req.m_swa_past_names;
    }

    static const std::vector<std::string>& kvcache_past_names(const Request& req) {
        return req.m_kvcache_past_names;
    }

    static const std::vector<std::string>& lincache_past_names(const Request& req) {
        return req.m_lincache_past_names;
    }

    static ov::SoPtr<ov::ITensor> prefill_past(Request& req, const std::string& name) {
        return req.m_prefill_request->get_tensor(req.m_prefill_in_ports.at(name));
    }

    static ov::SoPtr<ov::ITensor> generate_past(Request& req, const std::string& name) {
        return req.m_kvcache_request->get_tensor(req.m_kvcache_in_ports.at(name));
    }

    static std::size_t generate_variant_count(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_generate_compiled_variants.size();
    }

    static ov::SoPtr<ov::ITensor> generate_variant_past(Request& req,
                                                        std::size_t variant_idx,
                                                        const std::string& name) {
        const auto& request = req.m_generate_requests.at(variant_idx);
        const auto& ports = req.m_generate_variant_in_ports.at(request);
        return request->get_tensor(ports.at(name));
    }

    static uint32_t kv_dim(const Request& req, const std::string& name, bool v_transposed) {
        const auto& desc = req.m_npuw_llm_compiled_model->m_kvcache_desc;
        return (ov::npuw::util::isPastValueParam(name) && v_transposed) ? 3u : desc.dim;
    }
};

}  // namespace ov::test::npuw

namespace {

using ov::test::npuw::build_sliding_window_test_model;
using ov::test::npuw::LLMSwaCacheTestAccess;
using ov::test::npuw::NullPlugin;
class FakeSubCompiledModel;

// Stamps "present" outputs with a per-instance call counter ("color") on each
// infer(); everything else is zeroed.
class FakeSubInferRequest final : public ov::ISyncInferRequest {
public:
    explicit FakeSubInferRequest(std::shared_ptr<const FakeSubCompiledModel> compiled_model);

    void infer() override;
    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override {
        return ov::ISyncInferRequest::get_tensor(port);
    }
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override {
        ov::ISyncInferRequest::set_tensor(port, tensor);
    }
    void check_tensors() const override {}
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

private:
    uint8_t m_calls = 0u;
};

class FakeSubCompiledModel final : public ov::npuw::ICompiledModel_v0 {
public:
    FakeSubCompiledModel(const std::shared_ptr<ov::Model>& model,
                         const std::shared_ptr<const ov::IPlugin>& plugin,
                         const ov::AnyMap&)
        : ov::npuw::ICompiledModel_v0(model, plugin),
          m_model(model) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&) const override {
        return {};
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        auto self = std::static_pointer_cast<const FakeSubCompiledModel>(shared_from_this());
        return std::make_shared<FakeSubInferRequest>(std::move(self));
    }
    std::shared_ptr<ov::npuw::IBaseInferRequest> create_base_infer_request() const override {
        return {};
    }
    std::shared_ptr<ov::IAsyncInferRequest> wrap_async_infer_request(
        std::shared_ptr<ov::npuw::IBaseInferRequest>) const override {
        return std::make_shared<ov::IAsyncInferRequest>(create_sync_infer_request(),
                                                        intel_npu::make_executor("swa_cache_task", 1),
                                                        intel_npu::make_executor("swa_cache_callback", 1));
    }
    std::string submodel_device(std::size_t) const override {
        return "CPU";
    }
    std::size_t num_submodels() const override {
        return 1;  // keeps init_pre_alloc_device() on CPU staging, not NPU remote tensors
    }
    std::shared_ptr<ov::npuw::weights::Bank> get_weights_bank() const override {
        return {};
    }
    void set_weights_bank(std::shared_ptr<ov::npuw::weights::Bank>) override {}
    void finalize_weights_bank() override {}
    void reconstruct_closure() override {}
    void serialize(std::ostream&, const ov::npuw::s11n::CompiledContext&) const override {}

private:
    std::shared_ptr<ov::Model> m_model;
};

FakeSubInferRequest::FakeSubInferRequest(std::shared_ptr<const FakeSubCompiledModel> compiled_model)
    : ov::ISyncInferRequest(std::move(compiled_model)) {
    for (const auto& input : get_compiled_model()->inputs()) {
        ov::ISyncInferRequest::set_tensor(input,
                                          ov::get_tensor_impl(ov::Tensor(input.get_element_type(), input.get_shape())));
    }
    for (const auto& output : get_compiled_model()->outputs()) {
        ov::ISyncInferRequest::set_tensor(
            output,
            ov::get_tensor_impl(ov::Tensor(output.get_element_type(), output.get_shape())));
    }
}

void FakeSubInferRequest::infer() {
    ++m_calls;
    for (const auto& output : get_compiled_model()->outputs()) {
        auto tensor = ov::ISyncInferRequest::get_tensor(output);
        const auto& name = output.get_any_name();
        const uint8_t value = (name.find("present") != std::string::npos) ? m_calls : 0u;
        std::memset(tensor->data(), value, tensor->get_byte_size());
    }
}

class SwaCacheFactory {
public:
    ov::npuw::LLMCompiledModel::CompiledModelFactory make_factory() {
        return [](const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const ov::AnyMap& props) -> std::shared_ptr<ov::npuw::ICompiledModel_v0> {
            return std::make_shared<FakeSubCompiledModel>(model, plugin, props);
        };
    }
};

std::vector<uint8_t> materialize_bytes(const ov::SoPtr<ov::ITensor>& tensor) {
    ov::Tensor copy(tensor->get_element_type(), tensor->get_shape());
    tensor->copy_to(ov::get_tensor_impl(copy)._ptr);
    auto* data = static_cast<uint8_t*>(copy.data());
    return std::vector<uint8_t>(data, data + copy.get_byte_size());
}

ov::Tensor make_i64(std::initializer_list<size_t> shape, int64_t fill_value) {
    ov::Tensor tensor(ov::element::i64, ov::Shape(shape));
    std::fill_n(tensor.data<int64_t>(), tensor.get_size(), fill_value);
    return tensor;
}

constexpr size_t kWindowSize = 32;  // << kv_cache_size (192), so shrinkage is visible
constexpr size_t kNumLayers = 4;    // layers 0,2 sliding; layers 1,3 full-attention
constexpr size_t kChunkSize = 8;

class LLMSwaCacheTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_plugin = std::make_shared<NullPlugin>();
    }

    void init(const ov::AnyMap& extra_props, size_t window_size = kWindowSize, bool add_conv_state = false) {
        SwaCacheFactory factory;
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_DEVICES", "CPU"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK", "YES"}};
        for (const auto& [key, value] : extra_props) {
            props[key] = value;
        }
        auto model = build_sliding_window_test_model(window_size, /*sliding_to_full_ratio=*/1, {}, kNumLayers);
        if (add_conv_state) {
            auto var_info = ov::op::util::VariableInfo{ov::PartialShape{1, 16, 3}, ov::element::f32, "conv_state_l0"};
            auto var = std::make_shared<ov::op::util::Variable>(var_info);
            auto init_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 16, 3}, {0.0f});
            auto read = std::make_shared<ov::op::v6::ReadValue>(init_const, var);
            auto updated = std::make_shared<ov::op::v1::Add>(read, init_const);
            auto assign = std::make_shared<ov::op::v6::Assign>(updated, var);
            model->add_sinks({assign});
            model->add_variables({var});
        }
        m_compiled = std::make_shared<ov::npuw::LLMCompiledModel>(model, m_plugin, props, factory.make_factory());
        ASSERT_NE(m_compiled, nullptr);
        m_request = std::make_unique<ov::npuw::LLMInferRequest>(m_compiled);
    }

    void set_inputs(const ov::Tensor& input_ids, const ov::Tensor& attention_mask, const ov::Tensor& position_ids) {
        const auto& inputs = m_request->get_inputs();
        m_request->set_tensor(ov::npuw::util::find_port_by_name(inputs, "input_ids").value(),
                              ov::get_tensor_impl(input_ids));
        m_request->set_tensor(ov::npuw::util::find_port_by_name(inputs, "attention_mask").value(),
                              ov::get_tensor_impl(attention_mask));
        m_request->set_tensor(ov::npuw::util::find_port_by_name(inputs, "position_ids").value(),
                              ov::get_tensor_impl(position_ids));
    }

    void run_prefill(size_t prompt_len) {
        set_inputs(make_i64({1, prompt_len}, 1), make_i64({1, prompt_len}, 1), make_i64({1, prompt_len}, 0));
        m_request->infer();
    }

    void run_generate_step(size_t live_tokens) {
        set_inputs(make_i64({1, 1}, 1),
                   make_i64({1, live_tokens + 1}, 1),
                   make_i64({1, 1}, static_cast<int64_t>(live_tokens)));
        m_request->infer();
    }

    std::shared_ptr<ov::IPlugin> m_plugin;
    std::shared_ptr<ov::npuw::LLMCompiledModel> m_compiled;
    std::unique_ptr<ov::npuw::LLMInferRequest> m_request;
};

// Only the sliding layers (0, 2) should be classified as SWA-managed; the
// full-attention layers (1, 3) must stay on the regular contiguous-KV path.
TEST_F(LLMSwaCacheTest, OnlySlidingLayersAreClassifiedAsSwaManaged) {
    init({});
    const auto& swa_names = LLMSwaCacheTestAccess::swa_past_names(*m_request);
    const auto& kv_names = LLMSwaCacheTestAccess::kvcache_past_names(*m_request);

    ASSERT_EQ(swa_names.size(), 4u);  // 2 sliding layers * (key + value)
    for (const auto& name : swa_names) {
        EXPECT_TRUE(ov::npuw::util::is_swa_kv_cache_name(name)) << name;
    }
    for (const auto& name : kv_names) {
        EXPECT_FALSE(ov::npuw::util::is_swa_kv_cache_name(name)) << name;
    }
    for (const auto& name : swa_names) {
        EXPECT_EQ(std::find(kv_names.begin(), kv_names.end(), name), kv_names.end()) << name;
    }
}

// Two-chunk prefill (16 tokens, well inside the 32-token window) followed by
// one generate step: checks that every byte lands where the prefill<->generate
// handoff claims (update_prefill(), copy_prefill_to_generate(), update_generate()).
TEST_F(LLMSwaCacheTest, ChunkedPrefillUpdatesWindowAndHandsOffToGenerate) {
    init({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", std::to_string(kChunkSize)}});
    const auto& swa_names = LLMSwaCacheTestAccess::swa_past_names(*m_request);
    ASSERT_FALSE(swa_names.empty());

    // Chunk 1 (intermediate) is merged into the prefill past tensor (color 1);
    // chunk 2 (final) is left unmerged until the generate handoff.
    run_prefill(2 * kChunkSize);

    const auto& desc = LLMSwaCacheTestAccess::desc(*m_request);
    for (const auto& name : swa_names) {
        const auto dim = LLMSwaCacheTestAccess::kv_dim(*m_request, name, desc.v_tensors_transposed_pre);
        auto past = LLMSwaCacheTestAccess::prefill_past(*m_request, name);

        auto chunk0 = ov::npuw::util::make_tensor_slice(past, dim, 0u, static_cast<uint32_t>(kChunkSize));
        auto expected0 = std::vector<uint8_t>(chunk0->get_byte_size(), 1u);
        EXPECT_EQ(materialize_bytes(chunk0), expected0) << name << " (chunk 1, merged via update_prefill)";

        auto chunk1 = ov::npuw::util::make_tensor_slice(past,
                                                        dim,
                                                        static_cast<uint32_t>(kChunkSize),
                                                        static_cast<uint32_t>(2 * kChunkSize));
        auto expected_zero = std::vector<uint8_t>(chunk1->get_byte_size(), 0u);
        EXPECT_EQ(materialize_bytes(chunk1), expected_zero) << name << " (chunk 2, not yet merged)";
    }

    run_generate_step(2 * kChunkSize);

    for (const auto& name : swa_names) {
        const auto dim = LLMSwaCacheTestAccess::kv_dim(*m_request, name, desc.v_tensors_transposed_gen);
        auto generate_past = LLMSwaCacheTestAccess::generate_past(*m_request, name);

        auto history = ov::npuw::util::make_tensor_slice(generate_past, dim, 0u, static_cast<uint32_t>(kChunkSize));
        auto expected_chunk0 = std::vector<uint8_t>(history->get_byte_size(), 1u);
        EXPECT_EQ(materialize_bytes(history), expected_chunk0) << name << " (handed off chunk 1)";

        auto tail = ov::npuw::util::make_tensor_slice(generate_past,
                                                      dim,
                                                      static_cast<uint32_t>(kChunkSize),
                                                      static_cast<uint32_t>(2 * kChunkSize));
        auto expected_chunk1 = std::vector<uint8_t>(tail->get_byte_size(), 2u);
        EXPECT_EQ(materialize_bytes(tail), expected_chunk1) << name
                                                            << " (handed off chunk 2, color from its own "
                                                               "present output)";

        auto new_token = ov::npuw::util::make_tensor_slice(generate_past,
                                                           dim,
                                                           static_cast<uint32_t>(2 * kChunkSize),
                                                           static_cast<uint32_t>(2 * kChunkSize + 1));
        auto expected_new_token = std::vector<uint8_t>(new_token->get_byte_size(), 1u);
        EXPECT_EQ(materialize_bytes(new_token), expected_new_token)
            << name << " (appended by update_generate from the generate model's own first call)";
    }
}

// With a window that is not a multiple of the KV alignment (16), the shrunk generate SWA past
// (align(40 + 1) - 1 = 47) is one token smaller than the shrunk prefill SWA past
// (align(40 + 32) - 32 = 48). bind_past_kv() must not re-create the prefill tensor over the
// smaller generate buffer, otherwise zeroing / writing the prefill past overflows the heap.
TEST_F(LLMSwaCacheTest, PrefillSwaPastIsNotBoundToSmallerGeneratePast) {
    constexpr size_t kLargeChunk = 32;
    constexpr size_t kNonAlignedWindow = 40;
    init({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", std::to_string(kLargeChunk)}},
         kNonAlignedWindow);
    const auto& swa_names = LLMSwaCacheTestAccess::swa_past_names(*m_request);
    ASSERT_FALSE(swa_names.empty());

    for (const auto& name : swa_names) {
        auto prefill_past = LLMSwaCacheTestAccess::prefill_past(*m_request, name);
        auto generate_past = LLMSwaCacheTestAccess::generate_past(*m_request, name);
        ASSERT_GT(prefill_past->get_byte_size(), generate_past->get_byte_size()) << name;
        EXPECT_NE(prefill_past->data(), generate_past->data()) << name;
    }

    // Chunk 1 (intermediate) is merged into the prefill past (color 1); chunk 2 (final) is not.
    run_prefill(2 * kLargeChunk);

    const auto& desc = LLMSwaCacheTestAccess::desc(*m_request);
    for (const auto& name : swa_names) {
        const auto dim = LLMSwaCacheTestAccess::kv_dim(*m_request, name, desc.v_tensors_transposed_pre);
        auto past = LLMSwaCacheTestAccess::prefill_past(*m_request, name);
        const auto capacity = static_cast<uint32_t>(past->get_shape()[dim]);

        auto merged = ov::npuw::util::make_tensor_slice(past, dim, 0u, static_cast<uint32_t>(kLargeChunk));
        EXPECT_EQ(materialize_bytes(merged), std::vector<uint8_t>(merged->get_byte_size(), 1u)) << name;

        auto unwritten = ov::npuw::util::make_tensor_slice(past, dim, static_cast<uint32_t>(kLargeChunk), capacity);
        EXPECT_EQ(materialize_bytes(unwritten), std::vector<uint8_t>(unwritten->get_byte_size(), 0u)) << name;
    }

    run_generate_step(2 * kLargeChunk);
}

// share_across_generate_variants() should alias every SWA past tensor from the
// largest generate variant onto the smaller ones, not just shape-match them.
TEST_F(LLMSwaCacheTest, SharesSwaPastTensorsAcrossGenerateVariants) {
    init({{"NPUW_LLM_GENERATE_PYRAMID", "YES"}, {"NPUW_LLM_MAX_PROMPT_LEN", "2048"}});
    ASSERT_GE(LLMSwaCacheTestAccess::generate_variant_count(m_compiled), 2u);

    const auto& swa_names = LLMSwaCacheTestAccess::swa_past_names(*m_request);
    ASSERT_FALSE(swa_names.empty());

    const auto last_variant = LLMSwaCacheTestAccess::generate_variant_count(m_compiled) - 1u;
    for (const auto& name : swa_names) {
        auto largest = LLMSwaCacheTestAccess::generate_variant_past(*m_request, last_variant, name);
        for (std::size_t i = 0; i < last_variant; ++i) {
            auto smaller = LLMSwaCacheTestAccess::generate_variant_past(*m_request, i, name);
            EXPECT_EQ(smaller->data(), largest->data()) << name << " variant " << i;
        }
    }
}

// Enabling both NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK and NPUW_LLM_ENABLE_PREFIX_CACHING:
// when a prefix hit restores more tokens than kWindowSize, full-attention layers must
// receive all restored blocks while SWA layers receive only the newest kWindowSize
// tokens left-aligned in their shrunk past buffer.
TEST_F(LLMSwaCacheTest, PrefixCachingCoexistsWithSwaShrinkAndRestoresWindowTail) {
    init({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
          {"NPUW_LLM_PREFILL_CHUNK_SIZE", std::to_string(kChunkSize)},
          {"NPUW_LLM_ENABLE_PREFIX_CACHING", "YES"},
          {"NPUW_LLM_PREFIX_CACHING_BLOCK_SIZE", std::to_string(kChunkSize)}});

    const auto& swa_names = LLMSwaCacheTestAccess::swa_past_names(*m_request);
    const auto& kv_names = LLMSwaCacheTestAccess::kvcache_past_names(*m_request);
    ASSERT_FALSE(swa_names.empty());
    ASSERT_FALSE(kv_names.empty());

    // Prompt 1: 56 tokens (7 full chunks of 8 -> colors 1..7), all stored in prefix cache.
    constexpr size_t kPrompt1Len = 7 * kChunkSize;
    ov::Tensor p1_ids(ov::element::i64, {1, kPrompt1Len});
    for (size_t i = 0; i < kPrompt1Len; ++i) {
        p1_ids.data<int64_t>()[i] = static_cast<int64_t>(100 + i);
    }
    set_inputs(p1_ids, make_i64({1, kPrompt1Len}, 1), make_i64({1, kPrompt1Len}, 0));
    m_request->infer();

    // Prompt 2: shares first 48 tokens (6 chunks > shrunk SWA past capacity) + 4 new tokens (partial final chunk).
    for (auto&& state : m_request->query_state()) {
        state->reset();
    }
    constexpr size_t kSharedChunks = 6;
    constexpr size_t kSharedLen = kSharedChunks * kChunkSize;  // 48 tokens
    constexpr size_t kPrompt2Len = kSharedLen + 4;
    ov::Tensor p2_ids(ov::element::i64, {1, kPrompt2Len});
    for (size_t i = 0; i < kSharedLen; ++i) {
        p2_ids.data<int64_t>()[i] = static_cast<int64_t>(100 + i);
    }
    for (size_t i = kSharedLen; i < kPrompt2Len; ++i) {
        p2_ids.data<int64_t>()[i] = static_cast<int64_t>(900 + i);
    }
    set_inputs(p2_ids, make_i64({1, kPrompt2Len}, 1), make_i64({1, kPrompt2Len}, 0));
    m_request->infer();

    const auto& desc = LLMSwaCacheTestAccess::desc(*m_request);

    // Full-attention layers must have all 6 restored chunks (colors 1..6) at [0..48).
    for (const auto& name : kv_names) {
        const auto dim = LLMSwaCacheTestAccess::kv_dim(*m_request, name, desc.v_tensors_transposed_pre);
        auto past = LLMSwaCacheTestAccess::prefill_past(*m_request, name);
        for (uint32_t c = 0; c < static_cast<uint32_t>(kSharedChunks); ++c) {
            auto slice = ov::npuw::util::make_tensor_slice(past,
                                                           dim,
                                                           c * static_cast<uint32_t>(kChunkSize),
                                                           (c + 1u) * static_cast<uint32_t>(kChunkSize));
            auto expected = std::vector<uint8_t>(slice->get_byte_size(), static_cast<uint8_t>(c + 1u));
            EXPECT_EQ(materialize_bytes(slice), expected) << name << " chunk " << c;
        }
    }

    // SWA layers must have only the newest `swa_capacity` restored tokens left-aligned at [0..swa_capacity).
    for (const auto& name : swa_names) {
        const auto dim = LLMSwaCacheTestAccess::kv_dim(*m_request, name, desc.v_tensors_transposed_pre);
        auto past = LLMSwaCacheTestAccess::prefill_past(*m_request, name);
        const size_t swa_capacity = past->get_shape()[dim];
        ASSERT_LT(swa_capacity, kSharedLen) << name;
        ASSERT_EQ(swa_capacity % kChunkSize, 0u) << name;
        const uint32_t kept_chunks = static_cast<uint32_t>(swa_capacity / kChunkSize);
        const uint32_t first_kept_chunk = static_cast<uint32_t>(kSharedChunks) - kept_chunks;
        for (uint32_t slot = 0; slot < kept_chunks; ++slot) {
            auto slice = ov::npuw::util::make_tensor_slice(past,
                                                           dim,
                                                           slot * static_cast<uint32_t>(kChunkSize),
                                                           (slot + 1u) * static_cast<uint32_t>(kChunkSize));
            auto expected =
                std::vector<uint8_t>(slice->get_byte_size(), static_cast<uint8_t>(first_kept_chunk + slot + 1u));
            EXPECT_EQ(materialize_bytes(slice), expected) << name << " window slot " << slot;
        }
    }
}

// Exercises the full PrefixCachingHelper store -> restore pipeline with a 3D conv
// lincache state (cache_params.{past,present}.conv.0), sub-chunk block_size, and
// exact-length cache hit (restored_token_num == actual_token_num).
TEST_F(LLMSwaCacheTest, PrefixCachingWithLincacheStoresAndRestoresConvStateAndExactHit) {
    constexpr size_t kBlockSize = 4;  // < kChunkSize (8)
    init({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
          {"NPUW_LLM_PREFILL_CHUNK_SIZE", std::to_string(kChunkSize)},
          {"NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK", "NO"},
          {"NPUW_LLM_ENABLE_PREFIX_CACHING", "YES"},
          {"NPUW_LLM_PREFIX_CACHING_BLOCK_SIZE", std::to_string(kBlockSize)}},
         kWindowSize,
         /*add_conv_state=*/true);

    const auto& lincache_names = LLMSwaCacheTestAccess::lincache_past_names(*m_request);
    ASSERT_EQ(lincache_names.size(), 1u);
    const std::string& conv_past_name = lincache_names.front();
    EXPECT_EQ(conv_past_name, "cache_params.past.conv.0");

    // Prompt 1: 24 tokens (3 full chunks of 8 -> colors 1, 2, 3), stored without crashing on 3D conv tensor.
    constexpr size_t kPrompt1Len = 3 * kChunkSize;
    ov::Tensor p1_ids(ov::element::i64, {1, kPrompt1Len});
    for (size_t i = 0; i < kPrompt1Len; ++i) {
        p1_ids.data<int64_t>()[i] = static_cast<int64_t>(200 + i);
    }
    set_inputs(p1_ids, make_i64({1, kPrompt1Len}, 1), make_i64({1, kPrompt1Len}, 0));
    ASSERT_NO_THROW(m_request->infer());

    // Prompt 2: shares first 16 tokens (2 full chunks) + 4 new tokens -> restores conv snapshot from chunk 2 (color 2).
    for (auto&& state : m_request->query_state()) {
        state->reset();
    }
    constexpr size_t kPrompt2Len = 2 * kChunkSize + 4;
    ov::Tensor p2_ids(ov::element::i64, {1, kPrompt2Len});
    for (size_t i = 0; i < 2 * kChunkSize; ++i) {
        p2_ids.data<int64_t>()[i] = static_cast<int64_t>(200 + i);
    }
    for (size_t i = 2 * kChunkSize; i < kPrompt2Len; ++i) {
        p2_ids.data<int64_t>()[i] = static_cast<int64_t>(800 + i);
    }
    set_inputs(p2_ids, make_i64({1, kPrompt2Len}, 1), make_i64({1, kPrompt2Len}, 0));
    ASSERT_NO_THROW(m_request->infer());

    auto conv_past = LLMSwaCacheTestAccess::prefill_past(*m_request, conv_past_name);
    EXPECT_EQ(materialize_bytes(conv_past), std::vector<uint8_t>(conv_past->get_byte_size(), 2u));

    // Prompt 3: exact same 24 tokens as Prompt 1 -> exercises restored_token_num == actual_token_num
    // pop_back() + chunk-boundary alignment (24 -> 20 -> 16), restoring chunk 2's conv snapshot (color 2).
    for (auto&& state : m_request->query_state()) {
        state->reset();
    }
    set_inputs(p1_ids, make_i64({1, kPrompt1Len}, 1), make_i64({1, kPrompt1Len}, 0));
    ASSERT_NO_THROW(m_request->infer());

    EXPECT_EQ(materialize_bytes(conv_past), std::vector<uint8_t>(conv_past->get_byte_size(), 2u));
}

// When SWA past capacity is not a multiple of block_size, a cached block straddles
// keep_start = restored_token_num - swa_capacity and must be partially sliced into
// the front of the shrunk SWA buffer.
TEST_F(LLMSwaCacheTest, PrefixCachingWithSwaShrinkPartialBlockOverlap) {
    // chunk_size=32, window_size=40 => unaligned_total=72 -> aligned to 16 => 80 => swa_capacity=48,
    // which is not a multiple of block_size=32 (48 % 32 == 16).
    constexpr size_t kLargeChunk = 32;
    constexpr size_t kNonAlignedWindow = 40;
    init({{"NPUW_LLM_MAX_PROMPT_LEN", "256"},
          {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
          {"NPUW_LLM_PREFILL_CHUNK_SIZE", std::to_string(kLargeChunk)},
          {"NPUW_LLM_ENABLE_PREFIX_CACHING", "YES"},
          {"NPUW_LLM_PREFIX_CACHING_BLOCK_SIZE", std::to_string(kLargeChunk)}},
         kNonAlignedWindow);

    const auto& swa_names = LLMSwaCacheTestAccess::swa_past_names(*m_request);
    ASSERT_FALSE(swa_names.empty());

    // Prompt 1: 128 tokens (4 full chunks of 32 -> colors 1..4).
    constexpr size_t kPrompt1Len = 4 * kLargeChunk;
    ov::Tensor p1_ids(ov::element::i64, {1, kPrompt1Len});
    for (size_t i = 0; i < kPrompt1Len; ++i) {
        p1_ids.data<int64_t>()[i] = static_cast<int64_t>(300 + i);
    }
    set_inputs(p1_ids, make_i64({1, kPrompt1Len}, 1), make_i64({1, kPrompt1Len}, 0));
    m_request->infer();

    // Prompt 2: shares first 96 tokens (3 chunks, colors 1..3) + 4 new tokens.
    // keep_start = 96 - 48 = 48 splits chunk 1 [32, 64) in half: [48, 64) -> dst [0, 16) (color 2),
    // and chunk 2 [64, 96) -> dst [16, 48) (color 3).
    for (auto&& state : m_request->query_state()) {
        state->reset();
    }
    constexpr size_t kSharedLen = 3 * kLargeChunk;  // 96 tokens
    constexpr size_t kPrompt2Len = kSharedLen + 4;
    ov::Tensor p2_ids(ov::element::i64, {1, kPrompt2Len});
    for (size_t i = 0; i < kSharedLen; ++i) {
        p2_ids.data<int64_t>()[i] = static_cast<int64_t>(300 + i);
    }
    for (size_t i = kSharedLen; i < kPrompt2Len; ++i) {
        p2_ids.data<int64_t>()[i] = static_cast<int64_t>(700 + i);
    }
    set_inputs(p2_ids, make_i64({1, kPrompt2Len}, 1), make_i64({1, kPrompt2Len}, 0));
    m_request->infer();

    const auto& desc = LLMSwaCacheTestAccess::desc(*m_request);
    for (const auto& name : swa_names) {
        const auto dim = LLMSwaCacheTestAccess::kv_dim(*m_request, name, desc.v_tensors_transposed_pre);
        auto past = LLMSwaCacheTestAccess::prefill_past(*m_request, name);
        const uint32_t swa_capacity = static_cast<uint32_t>(past->get_shape()[dim]);
        ASSERT_LT(swa_capacity, static_cast<uint32_t>(kSharedLen)) << name;
        ASSERT_NE(swa_capacity % static_cast<uint32_t>(kLargeChunk), 0u) << name;

        const uint32_t keep_start = static_cast<uint32_t>(kSharedLen) - swa_capacity;
        for (uint32_t pos = 0; pos < swa_capacity; ++pos) {
            const uint8_t expected_color = static_cast<uint8_t>((keep_start + pos) / kLargeChunk + 1u);
            auto slice = ov::npuw::util::make_tensor_slice(past, dim, pos, pos + 1u);
            EXPECT_EQ(materialize_bytes(slice), std::vector<uint8_t>(slice->get_byte_size(), expected_color))
                << name << " slot " << pos;
        }
    }
}

}  // namespace
