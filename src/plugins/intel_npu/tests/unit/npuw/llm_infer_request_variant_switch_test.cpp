// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "executor.hpp"
#include "llm_block_kvcache_strategy.hpp"
#include "llm_compiled_model.hpp"
#include "llm_infer_request.hpp"
#include "llm_test_helpers.hpp"
#include "openvino/openvino.hpp"
#include "serialization.hpp"
#include "util.hpp"

namespace ov::test::npuw {

struct LLMVariantSwitchTestAccess {
    static std::size_t generate_variant_count(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_generate_compiled_variants.size();
    }

    static std::shared_ptr<ov::npuw::ICompiledModel_v0> generate_variant(
        const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
        std::size_t idx) {
        return compiled->m_generate_compiled_variants.at(idx);
    }

    static bool is_block_kv_cache(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_is_block_kv_cache;
    }

    static uint32_t max_generation_token_len(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_kvcache_desc.max_generation_token_len;
    }

    static void set_num_stored_tokens(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled, uint32_t num_tokens) {
        compiled->m_kvcache_desc.num_stored_tokens = num_tokens;
    }

    static void set_num_stored_tokens(ov::npuw::LLMInferRequest& req, uint32_t num_tokens) {
        req.m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens = num_tokens;
    }

    static void set_total_size(ov::npuw::LLMInferRequest& req, uint32_t total_size) {
        req.m_npuw_llm_compiled_model->m_kvcache_desc.total_size = total_size;
    }

    static void set_kv_dim(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled, uint32_t dim) {
        compiled->m_kvcache_desc.dim = dim;
    }

    static void validate_imported_kvcache_dim(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        compiled->validate_imported_kvcache_dim();
    }

    static void set_prefill_compiled(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                     std::shared_ptr<ov::npuw::ICompiledModel_v0> prefill) {
        compiled->m_prefill_compiled = std::move(prefill);
    }

    // Mirrors the production name-matching in validate_imported_kvcache_dim(): a port may carry
    // several names, so match against all of them rather than get_any_name()'s single alias.
    static uint32_t past_key_tensor_rank(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        for (const auto& port : compiled->m_generate_compiled_variants.back()->inputs()) {
            const auto& names = port.get_names();
            const bool is_past_key = std::any_of(names.begin(), names.end(), [](const std::string& name) {
                return ov::npuw::util::isPastKeyParam(name);
            });
            if (is_past_key) {
                return static_cast<uint32_t>(port.get_partial_shape().rank().get_length());
            }
        }
        return 0u;
    }

    static uint32_t kv_dim_for_name(const ov::npuw::LLMInferRequest& req, const std::string& name) {
        const auto& desc = req.m_npuw_llm_compiled_model->m_kvcache_desc;
        // Mirror copy_kvcache()/on_generate_variant_switch(): classify via the present name so
        // quantized aux inputs (e.g. DynamicQuantize/0/past_key_values/value/scale) resolve too.
        const auto present = ov::npuw::util::past_key_values_to_present_name(name);
        return (present.find("value") != std::string::npos && desc.v_tensors_transposed_gen) ? 3u : desc.dim;
    }

    static void select_smallest_generate_variant(ov::npuw::LLMInferRequest& req) {
        ASSERT_GE(req.m_generate_requests.size(), 2u);
        req.m_kvcache_variant_idx = 0u;
        req.m_kvcache_request = req.m_generate_requests.front();
        req.m_kvcache_in_ports = req.m_generate_variant_in_ports.at(req.m_kvcache_request);
        req.m_kvcache_out_ports = req.m_generate_variant_out_ports.at(req.m_kvcache_request);
    }

    static uint32_t current_variant_capacity(ov::npuw::LLMInferRequest& req) {
        return req.get_current_variant_capacity();
    }

    static bool try_switch_to_larger_variant(ov::npuw::LLMInferRequest& req) {
        return req.try_switch_to_larger_variant();
    }

    static std::size_t current_variant_index(const ov::npuw::LLMInferRequest& req) {
        return req.m_kvcache_variant_idx;
    }

    static const std::vector<std::string>& kvcache_past_names(const ov::npuw::LLMInferRequest& req) {
        return req.m_kvcache_past_names;
    }

    static const auto& kvcache_in_ports(const ov::npuw::LLMInferRequest& req) {
        return req.m_kvcache_in_ports;
    }

    static const auto& kvcache_request(const ov::npuw::LLMInferRequest& req) {
        return req.m_kvcache_request;
    }

    static ov::SoPtr<ov::ITensor> largest_variant_tensor(const ov::npuw::LLMInferRequest& req,
                                                         const std::string& name) {
        const auto& largest = req.m_generate_requests.back();
        return largest->get_tensor(req.m_generate_variant_in_ports.at(largest).at(name));
    }

    static void generate(ov::npuw::LLMInferRequest& req,
                         ov::SoPtr<ov::ITensor> input_ids,
                         ov::SoPtr<ov::ITensor> attention_mask,
                         ov::SoPtr<ov::ITensor> position_ids) {
        req.m_generate_initialized = true;
        req.infer_generate(std::move(input_ids), std::move(attention_mask), std::move(position_ids), {});
    }

    static ov::SoPtr<ov::ITensor> generate_attention_mask(const ov::npuw::LLMInferRequest& req) {
        return req.m_kvcache_request->get_tensor(req.m_kvcache_in_ports.at("attention_mask"));
    }

    static void set_kvcache_sizes(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                  std::vector<uint32_t> sizes) {
        compiled->m_kvcache_sizes = std::move(sizes);
    }

    static const std::vector<uint32_t>& kvcache_sizes(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_kvcache_sizes;
    }

    static void set_is_encoder_embedding(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled, bool value) {
        compiled->m_is_encoder_embedding = value;
    }

    static std::size_t generate_request_count(const ov::npuw::LLMInferRequest& req) {
        return req.m_generate_requests.size();
    }

    static std::shared_ptr<ov::IAsyncInferRequest> select_generate_request(ov::npuw::LLMInferRequest& req,
                                                                           int64_t prompt_length) {
        return req.select_generate_request(prompt_length);
    }

    static void bind_generate_variant(ov::npuw::LLMInferRequest& req, int64_t prompt_length) {
        req.bind_generate_variant(prompt_length);
    }

    static bool is_known_generate_request(const ov::npuw::LLMInferRequest& req,
                                          const std::shared_ptr<ov::IAsyncInferRequest>& request) {
        return std::find(req.m_generate_requests.begin(), req.m_generate_requests.end(), request) !=
               req.m_generate_requests.end();
    }

    static void set_current_variant_index(ov::npuw::LLMInferRequest& req, std::size_t idx) {
        req.m_kvcache_variant_idx = idx;
    }

    static std::shared_ptr<ov::npuw::ICompiledModel_v0> prefill_compiled(
        const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_prefill_compiled;
    }

    static void set_prefill_other_outs_to_seqdims(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                                  std::map<ov::Output<const ov::Node>, std::size_t> table) {
        compiled->m_prefill_other_outs_seqdims = std::move(table);
    }

    static const std::map<ov::Output<const ov::Node>, std::size_t>& prefill_other_outs_to_seqdims(
        const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_prefill_other_outs_seqdims;
    }

    static std::map<std::string, std::size_t> serialize_prefill_other_outs_seqdims(
        const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->serialize_prefill_other_outs_seqdims();
    }

    static void deserialize_prefill_other_outs_seqdims(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                                       const std::map<std::string, std::size_t>& by_name) {
        compiled->deserialize_prefill_other_outs_seqdims(by_name);
    }

    // Re-serialize the model's metadata in the exact field order LLMCompiledModel::serialize() uses
    // (write_model_meta), but write a forged trailing variant count instead of the real one. All
    // fields except that count come straight from the real, valid compiled model, so the blob
    // deserializes successfully right up to the size-table/variant-count invariant check.
    static std::string serialize_meta_with_variant_count(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                                         uint32_t forged_variant_count) {
        return serialize_meta_with_sizes_and_variant_count(compiled, compiled->m_kvcache_sizes, forged_variant_count);
    }

    static std::string serialize_meta_with_sizes_and_variant_count(
        const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
        const std::vector<uint32_t>& forged_kvcache_sizes,
        uint32_t forged_variant_count) {
        namespace s = ov::npuw::s11n;
        std::ostringstream os;
        s::write(os, compiled->m_name);
        s::write(os, compiled->inputs());
        s::write(os, compiled->outputs());
        auto& d = compiled->m_kvcache_desc;
        s::write(os, d.max_prompt_size);
        s::write(os, d.total_size);
        s::write(os, d.num_stored_tokens);
        s::write(os, d.dim);
        s::write(os, d.max_generation_token_len);
        s::write(os, d.v_tensors_transposed_pre);
        s::write(os, d.v_tensors_transposed_gen);
        s::write(os, compiled->m_prefill_chunk_size);
        s::write(os, compiled->m_use_chunk_prefill);
        s::write(os, compiled->m_max_lora_rank);
        s::write(os, compiled->m_enable_prefix_caching);
        s::write(os, compiled->m_prefix_caching_block_size);
        s::write(os, compiled->m_prefix_caching_max_num_blocks);
        s::write(os, compiled->m_longrope_context_limit);
        s::write(os, compiled->m_is_whisper);
        s::write(os, compiled->m_eos_token_id);
        s::write(os, compiled->m_decomposed_sdpa_size);
        s::write(os, compiled->m_is_eagle);
        s::write(os, compiled->m_is_embedding);
        s::write(os, compiled->m_is_block_kv_cache);
        s::write(os, compiled->m_is_encoder_embedding);
        s::write(os, compiled->m_swa_window_size);
        s::write(os, compiled->m_longrope_tables);
        s::write(os, compiled->m_cfg);
        s::write(os, forged_kvcache_sizes);
        s::write(os, forged_variant_count);
        return os.str();
    }

    static std::shared_ptr<ov::npuw::LLMCompiledModel> deserialize(std::istream& stream,
                                                                   const std::shared_ptr<const ov::IPlugin>& plugin) {
        ov::npuw::s11n::CompiledContext ctx(false, nullptr, nullptr);
        return ov::npuw::LLMCompiledModel::deserialize(stream, plugin, {}, ctx);
    }
};

}  // namespace ov::test::npuw

namespace {

using ov::test::npuw::build_eagle3_target_test_model;
using ov::test::npuw::build_llm_test_model;
using ov::test::npuw::LLMVariantSwitchTestAccess;
using ov::test::npuw::NullPlugin;
class FakeSubCompiledModel;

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
                                                        intel_npu::make_executor("variant_switch_task", 1),
                                                        intel_npu::make_executor("variant_switch_callback", 1));
    }
    std::string submodel_device(std::size_t) const override {
        return "CPU";
    }
    std::size_t num_submodels() const override {
        return 0;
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
    for (const auto& output : get_compiled_model()->outputs()) {
        auto tensor = ov::ISyncInferRequest::get_tensor(output);
        std::memset(tensor->data(), 0, tensor->get_byte_size());
    }
}

class VariantSwitchFactory {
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

void fill_tensor_pattern(const ov::SoPtr<ov::ITensor>& tensor, uint8_t seed) {
    ov::Tensor dense(tensor->get_element_type(), tensor->get_shape());
    auto* data = static_cast<uint8_t*>(dense.data());
    for (size_t i = 0; i < dense.get_byte_size(); ++i) {
        data[i] = static_cast<uint8_t>(seed + (i % 251));
    }
    ov::get_tensor_impl(dense)->copy_to(tensor._ptr);
}

class LLMInferRequestVariantSwitchTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_plugin = std::make_shared<NullPlugin>();
    }

    static ov::AnyMap base_props() {
        return {{"NPUW_LLM", "YES"},
                {"NPUW_DEVICES", "CPU"},
                {"NPUW_LLM_MAX_PROMPT_LEN", "2048"},
                {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                {"NPUW_LLM_GENERATE_PYRAMID", "YES"}};
    }

    static void merge_props(ov::AnyMap& dst, const ov::AnyMap& src) {
        for (const auto& [key, value] : src) {
            dst[key] = value;
        }
    }

    std::shared_ptr<ov::npuw::LLMCompiledModel> create_compiled_model(const ov::AnyMap& extra_props,
                                                                      VariantSwitchFactory& factory) const {
        auto props = base_props();
        merge_props(props, extra_props);
        return std::make_shared<ov::npuw::LLMCompiledModel>(build_llm_test_model(),
                                                            m_plugin,
                                                            props,
                                                            factory.make_factory());
    }

    // Eagle3 Target-shaped model (last_hidden_state output, no hidden_states input) with
    // NPUW_EAGLE enabled, so m_eagle3_ext.is_eagle3_model() is true on the resulting request.
    std::shared_ptr<ov::npuw::LLMCompiledModel> create_eagle3_compiled_model(const ov::AnyMap& extra_props,
                                                                            VariantSwitchFactory& factory) const {
        auto props = base_props();
        props["NPUW_EAGLE"] = "TRUE";
        merge_props(props, extra_props);
        return std::make_shared<ov::npuw::LLMCompiledModel>(build_eagle3_target_test_model(),
                                                            m_plugin,
                                                            props,
                                                            factory.make_factory());
    }

    std::shared_ptr<ov::IPlugin> m_plugin;

    // Fills stored KV of the smallest variant, switches to the next variant, and verifies the
    // migrated bytes match. When expect_aux is set, at least one quantized aux (scale/zp) past
    // input must participate, so the check exercises the aux name mapping too.
    void check_continuous_switch_migration(const ov::AnyMap& extra_props, bool expect_aux) {
        VariantSwitchFactory factory;
        auto compiled = create_compiled_model(extra_props, factory);
        ASSERT_NE(compiled, nullptr);
        ASSERT_EQ(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 2u);

        ov::npuw::LLMInferRequest req(compiled);
        LLMVariantSwitchTestAccess::select_smallest_generate_variant(req);

        const uint32_t stored_tokens = LLMVariantSwitchTestAccess::current_variant_capacity(req);
        LLMVariantSwitchTestAccess::set_num_stored_tokens(compiled, stored_tokens);

        bool saw_aux = false;
        std::unordered_map<std::string, std::vector<uint8_t>> expected_kv_bytes;
        uint8_t seed = 17u;
        for (const auto& name : LLMVariantSwitchTestAccess::kvcache_past_names(req)) {
            saw_aux = saw_aux || name.find("scale") != std::string::npos || name.find("zp") != std::string::npos;
            auto src = LLMVariantSwitchTestAccess::kvcache_request(req)->get_tensor(
                LLMVariantSwitchTestAccess::kvcache_in_ports(req).at(name));
            auto src_slice = ov::npuw::util::make_tensor_slice(src,
                                                               LLMVariantSwitchTestAccess::kv_dim_for_name(req, name),
                                                               0u,
                                                               stored_tokens);
            fill_tensor_pattern(src_slice, seed);
            expected_kv_bytes.emplace(name, materialize_bytes(src_slice));
            seed = static_cast<uint8_t>(seed + 37u);
        }
        if (expect_aux) {
            ASSERT_TRUE(saw_aux) << "Quantized model must expose scale/zero-point past inputs";
        }

        ASSERT_TRUE(LLMVariantSwitchTestAccess::try_switch_to_larger_variant(req));
        EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 1u);

        for (const auto& name : LLMVariantSwitchTestAccess::kvcache_past_names(req)) {
            auto dst = LLMVariantSwitchTestAccess::kvcache_request(req)->get_tensor(
                LLMVariantSwitchTestAccess::kvcache_in_ports(req).at(name));
            auto dst_slice = ov::npuw::util::make_tensor_slice(dst,
                                                               LLMVariantSwitchTestAccess::kv_dim_for_name(req, name),
                                                               0u,
                                                               stored_tokens);
            EXPECT_EQ(materialize_bytes(dst_slice), expected_kv_bytes.at(name)) << name;
        }
    }
};

TEST_F(LLMInferRequestVariantSwitchTest, ContinuousKvSwitchMigratesStoredTokensToLargerVariant) {
    check_continuous_switch_migration({}, /*expect_aux=*/false);
}

// Same migration path, but for an i8-quantized KV cache: on_generate_variant_switch() must also
// migrate the quantized aux (scale/zero-point) past tensors to the larger variant.
TEST_F(LLMInferRequestVariantSwitchTest, ContinuousKvSwitchMigratesQuantizedAuxTensors) {
    check_continuous_switch_migration({{ov::hint::kv_cache_precision.name(), ov::element::i8}}, /*expect_aux=*/true);
}

// Smaller continuous variants must alias every past input of the largest one, including the
// i8 scale/zero-point inputs: the CPU zero-fill on request creation clears only the largest.
TEST_F(LLMInferRequestVariantSwitchTest, ContinuousKvVariantsShareQuantizedAuxPastTensors) {
    VariantSwitchFactory factory;
    // Asymmetric K/V so both scale and zero-point past inputs exist.
    auto compiled = create_compiled_model({{ov::hint::kv_cache_precision.name(), ov::element::i8},
                                           {"NPUW_LLM_KV_CACHE_COMPRESSION", "KEY:ASYM:BY_TOKEN,VALUE:ASYM:BY_TOKEN"}},
                                          factory);
    ASSERT_EQ(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 2u);

    ov::npuw::LLMInferRequest req(compiled);
    LLMVariantSwitchTestAccess::select_smallest_generate_variant(req);

    bool saw_scale = false, saw_key_zp = false, saw_value_zp = false;
    for (const auto& name : LLMVariantSwitchTestAccess::kvcache_past_names(req)) {
        const bool is_zp = name.find("zp") != std::string::npos;
        saw_scale = saw_scale || name.find("scale") != std::string::npos;
        saw_key_zp = saw_key_zp || (is_zp && ov::npuw::util::isDQScaleOrZPKey(name));
        saw_value_zp = saw_value_zp || (is_zp && ov::npuw::util::isDQScaleOrZPValue(name));
        auto small = LLMVariantSwitchTestAccess::kvcache_request(req)->get_tensor(
            LLMVariantSwitchTestAccess::kvcache_in_ports(req).at(name));
        EXPECT_EQ(small->data(), LLMVariantSwitchTestAccess::largest_variant_tensor(req, name)->data()) << name;
    }
    ASSERT_TRUE(saw_scale) << "Quantized model must expose scale past inputs";
    ASSERT_TRUE(saw_key_zp) << "Asymmetric key compression must expose a zero-point past input";
    ASSERT_TRUE(saw_value_zp) << "Asymmetric value compression must expose a zero-point past input";
}

TEST_F(LLMInferRequestVariantSwitchTest, BlockKvVariantsExposeCompatibleBindingsAcrossSwitchBoundary) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                                           {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"},
                                           {"NPUW_LLM_PREFILL_ATTENTION_HINT", "PYRAMID"},
                                           {"NPUW_LLM_GENERATE_ATTENTION_HINT", "PYRAMID"},
                                           {"NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE", "YES"}},
                                          factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 2u);
    ASSERT_TRUE(LLMVariantSwitchTestAccess::is_block_kv_cache(compiled));
    auto small_variant =
        std::dynamic_pointer_cast<FakeSubCompiledModel>(LLMVariantSwitchTestAccess::generate_variant(compiled, 0u));
    auto large_variant = std::dynamic_pointer_cast<FakeSubCompiledModel>(LLMVariantSwitchTestAccess::generate_variant(
        compiled,
        LLMVariantSwitchTestAccess::generate_variant_count(compiled) - 1u));
    ASSERT_NE(small_variant, nullptr);
    ASSERT_NE(large_variant, nullptr);

    const auto collect_block0_inputs = [](const std::shared_ptr<const ov::Model>& model, const std::string& suffix) {
        std::vector<std::string> names;
        for (const auto& input : model->inputs()) {
            const auto& name = input.get_any_name();
            if (name.find("past_key_values.") == 0 && name.find(suffix) != std::string::npos) {
                names.push_back(name);
            }
        }
        std::sort(names.begin(), names.end());
        return names;
    };

    const auto small_model = small_variant->get_runtime_model();
    const auto large_model = large_variant->get_runtime_model();
    ASSERT_NE(small_model, nullptr);
    ASSERT_NE(large_model, nullptr);

    const auto small_key_block0 = collect_block0_inputs(small_model, ".key_block_0");
    const auto small_value_block0 = collect_block0_inputs(small_model, ".value_block_0");
    const auto large_key_block0 = collect_block0_inputs(large_model, ".key_block_0");
    const auto large_value_block0 = collect_block0_inputs(large_model, ".value_block_0");

    ASSERT_FALSE(small_key_block0.empty());
    ASSERT_FALSE(small_value_block0.empty());
    EXPECT_EQ(small_key_block0, large_key_block0);
    EXPECT_EQ(small_value_block0, large_value_block0);
}

// Block-based KV cache relies on SplitKVCacheIntoBlocks, whose pattern no longer matches once the
// KV cache is precision-converted to i8. The two features are mutually exclusive, so enabling both
// must be rejected at compile time (guards against silently producing an unblocked / unquantized
// model). This is why the block strategy never has to handle quantized aux tensors.
TEST_F(LLMInferRequestVariantSwitchTest, BlockKvCacheRejectsQuantizedKvCache) {
    VariantSwitchFactory factory;
    try {
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                               {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"},
                               {"NPUW_LLM_PREFILL_ATTENTION_HINT", "PYRAMID"},
                               {"NPUW_LLM_GENERATE_ATTENTION_HINT", "PYRAMID"},
                               {"NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE", "YES"},
                               {ov::hint::kv_cache_precision.name(), ov::element::i8}},
                              factory);
        FAIL() << "Expected block-based KV cache with integer KV-cache precision to be rejected";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("cannot be combined with integer KV-cache precision"), std::string::npos)
            << ex.what();
    }
}

// The deserializer restores m_kvcache_sizes and the generate-variant count as two independent blob
// fields. A corrupted blob can therefore declare a size table that disagrees with the variant count,
// which downstream turns into an out-of-bounds read. LLMCompiledModel::deserialize() now rejects the
// mismatch at restore time. This exercises the real import path: it re-serializes a valid model's
// metadata but forges the trailing variant count so it no longer matches the 2-entry size table.
TEST_F(LLMInferRequestVariantSwitchTest, ImportRejectsSizeTableThatDisagreesWithVariantCount) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 2u);

    const std::string blob = LLMVariantSwitchTestAccess::serialize_meta_with_variant_count(compiled, /*forged=*/3u);
    std::istringstream in(blob);

    try {
        LLMVariantSwitchTestAccess::deserialize(in, m_plugin);
        FAIL() << "Expected import to reject a kvcache size table that disagrees with the variant count";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("does not match generate variant count"), std::string::npos) << ex.what();
    }
}

// Exact shape from the security report: two capacities {1, UINT32_MAX} but only one variant.
TEST_F(LLMInferRequestVariantSwitchTest, ImportRejectsSizeTableLongerThanVariantCount) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    const std::string blob = LLMVariantSwitchTestAccess::serialize_meta_with_sizes_and_variant_count(
        compiled,
        {1u, std::numeric_limits<uint32_t>::max()},
        /*forged=*/1u);
    std::istringstream in(blob);

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::deserialize(in, m_plugin),
                                  ov::Exception,
                                  "kvcache size table (2) does not match generate variant count (1)");
}

// A non-encoder model with no generate variants would make select_generate_request() call back() on an
// empty vector, so an empty size table + zero variants must be rejected too.
TEST_F(LLMInferRequestVariantSwitchTest, ImportRejectsEmptyVariantListForGenerativeModel) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    const std::string blob =
        LLMVariantSwitchTestAccess::serialize_meta_with_sizes_and_variant_count(compiled, {}, /*forged=*/0u);
    std::istringstream in(blob);

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::deserialize(in, m_plugin),
                                  ov::Exception,
                                  "no generate variants for a model that requires them");
}

// m_is_encoder_embedding is blob-controlled: setting it without m_is_embedding still routes to
// LLMInferRequest, so it must not exempt the blob from having generate variants.
TEST_F(LLMInferRequestVariantSwitchTest, ImportRejectsEmptyVariantListWithForgedEncoderEmbeddingFlag) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);
    LLMVariantSwitchTestAccess::set_is_encoder_embedding(compiled, true);

    const std::string blob =
        LLMVariantSwitchTestAccess::serialize_meta_with_sizes_and_variant_count(compiled, {}, /*forged=*/0u);
    std::istringstream in(blob);

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::deserialize(in, m_plugin),
                                  ov::Exception,
                                  "no generate variants for a model that requires them");
}

// The loader now enforces the invariant, and this test pins the defence-in-depth guard in the consumer:
// even if a mismatched size table reaches it, the walk is bounded to the shorter container.
TEST_F(LLMInferRequestVariantSwitchTest, SelectGenerateRequestStaysInBoundsWhenSizeTableExceedsVariants) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 2u);

    ov::npuw::LLMInferRequest req(compiled);
    ASSERT_EQ(LLMVariantSwitchTestAccess::generate_request_count(req), 2u);

    LLMVariantSwitchTestAccess::set_kvcache_sizes(
        compiled,
        {0u, 0u, std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()});

    auto selected = LLMVariantSwitchTestAccess::select_generate_request(req, /*prompt_length=*/16);

    EXPECT_TRUE(LLMVariantSwitchTestAccess::is_known_generate_request(req, selected));
}

// m_kvcache_variant_idx is derived from a std::find over m_generate_requests and then used to index
// the independently sized m_kvcache_sizes. An out-of-range index must fault loudly via .at() instead
// of reading past the size table.
TEST_F(LLMInferRequestVariantSwitchTest, CurrentVariantCapacityRejectsOutOfRangeVariantIndex) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);

    LLMVariantSwitchTestAccess::set_kvcache_sizes(compiled, {128u});
    LLMVariantSwitchTestAccess::set_current_variant_index(req, 1u);

    EXPECT_THROW(LLMVariantSwitchTestAccess::current_variant_capacity(req), std::out_of_range);
}

// KVCacheDesc::dim is read verbatim from an imported blob and is later used to subscript shape
// vectors in the KV-slice helpers, so a malformed value is a heap out-of-bounds write. deserialize()
// runs validate_imported_kvcache_dim() at the trust boundary to reject such blobs.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedKvcacheDimOutOfTensorRank) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    const uint32_t rank = LLMVariantSwitchTestAccess::past_key_tensor_rank(compiled);
    ASSERT_GT(rank, 0u) << "test model is expected to expose past-key KV tensors";

    for (uint32_t dim = 0; dim < rank; ++dim) {
        LLMVariantSwitchTestAccess::set_kv_dim(compiled, dim);
        EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_kvcache_dim(compiled)) << "dim=" << dim;
    }

    LLMVariantSwitchTestAccess::set_kv_dim(compiled, rank);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_kvcache_dim(compiled), ov::Exception);

    LLMVariantSwitchTestAccess::set_kv_dim(compiled, 0xFFFFFFFFu);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_kvcache_dim(compiled), ov::Exception);
}

// A dim valid for the rank-4 generate KV tensors must still be rejected when a restored prefill KV
// tensor has a smaller rank, since prefill SWA updates slice along it too.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedKvcacheDimOutOfPrefillTensorRank) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(LLMVariantSwitchTestAccess::past_key_tensor_rank(compiled), 4u);

    auto past = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 8});
    past->output(0).set_names({"past_key_values.0.swa.key"});
    auto present = std::make_shared<ov::op::v0::Result>(past);
    present->output(0).set_names({"present.0.swa.key"});
    auto prefill_model = std::make_shared<ov::Model>(ov::ResultVector{present}, ov::ParameterVector{past});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(prefill_model, m_plugin, ov::AnyMap{}));

    LLMVariantSwitchTestAccess::set_kv_dim(compiled, 1u);
    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_kvcache_dim(compiled));

    LLMVariantSwitchTestAccess::set_kv_dim(compiled, 2u);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_kvcache_dim(compiled), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, GenerateBuildsInternalMaskFromStaticCallerMaskAndClearsTrimmedPast) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);
    auto internal_mask = LLMVariantSwitchTestAccess::generate_attention_mask(req);
    const auto max_generation_len = LLMVariantSwitchTestAccess::max_generation_token_len(compiled);
    ASSERT_GE(internal_mask->get_size(), max_generation_len);
    const size_t dest_past_capacity = internal_mask->get_size() - max_generation_len;
    ASSERT_GT(dest_past_capacity, 3u);

    auto input_ids = ov::make_tensor(ov::element::i64, ov::Shape{1, 1});
    input_ids->data<int64_t>()[0] = 42;
    auto position_ids = ov::make_tensor(ov::element::i64, ov::Shape{1, 1});
    position_ids->data<int64_t>()[0] = 3;
    auto static_attention_mask = ov::make_tensor(ov::element::i64, ov::Shape{1, 64});
    ASSERT_GT(static_attention_mask->get_size(), 4u);
    std::fill_n(static_attention_mask->data<int64_t>(), static_attention_mask->get_size(), 0);
    std::fill_n(static_attention_mask->data<int64_t>(), 4u, 1);
    static_attention_mask->data<int64_t>()[1] = 0;

    LLMVariantSwitchTestAccess::set_num_stored_tokens(req, 3u);
    LLMVariantSwitchTestAccess::set_total_size(req, 4u);
    LLMVariantSwitchTestAccess::generate(req, input_ids, static_attention_mask, position_ids);

    EXPECT_EQ(internal_mask->data<int64_t>()[0], 1);
    EXPECT_EQ(internal_mask->data<int64_t>()[1], 0);
    EXPECT_EQ(internal_mask->data<int64_t>()[2], 1);
    for (size_t i = 3u; i < dest_past_capacity; ++i) {
        EXPECT_EQ(internal_mask->data<int64_t>()[i], 0);
    }
    for (size_t i = internal_mask->get_size() - max_generation_len; i < internal_mask->get_size() - 1u; ++i) {
        EXPECT_EQ(internal_mask->data<int64_t>()[i], 0);
    }
    EXPECT_EQ(internal_mask->data<int64_t>()[internal_mask->get_size() - 1u], 1);

    LLMVariantSwitchTestAccess::set_num_stored_tokens(req, 1u);
    LLMVariantSwitchTestAccess::set_total_size(req, 2u);
    std::fill_n(static_attention_mask->data<int64_t>() + 2u, static_attention_mask->get_size() - 2u, 0);
    LLMVariantSwitchTestAccess::generate(req, input_ids, static_attention_mask, position_ids);

    EXPECT_EQ(internal_mask->data<int64_t>()[0], 1);
    for (size_t i = 1u; i < dest_past_capacity; ++i) {
        EXPECT_EQ(internal_mask->data<int64_t>()[i], 0);
    }
}

// m_prefill_other_outs_seqdims is keyed by prefill output ports, which can't be serialized
// directly. serialize() exports the table by tensor name and deserialize() rebuilds the port keys
// against the restored prefill model. This pins that name<->port round-trip through the real
// production helpers.
TEST_F(LLMInferRequestVariantSwitchTest, PrefillOtherOutsSeqDimTableRebuildsAgainstPrefillModel) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    auto prefill = LLMVariantSwitchTestAccess::prefill_compiled(compiled);
    ASSERT_NE(prefill, nullptr);
    const auto& prefill_outs = prefill->outputs();
    ASSERT_FALSE(prefill_outs.empty());

    std::map<ov::Output<const ov::Node>, std::size_t> original;
    std::size_t seqdim = 1u;
    for (const auto& out : prefill_outs) {
        original.emplace(out, seqdim++);
    }
    LLMVariantSwitchTestAccess::set_prefill_other_outs_to_seqdims(compiled, original);

    // serialize side: the table is reduced to tensor names.
    const auto by_name = LLMVariantSwitchTestAccess::serialize_prefill_other_outs_seqdims(compiled);
    ASSERT_EQ(by_name.size(), original.size());

    // deserialize side: rebuild the port keys from the restored prefill model.
    LLMVariantSwitchTestAccess::set_prefill_other_outs_to_seqdims(compiled, {});
    LLMVariantSwitchTestAccess::deserialize_prefill_other_outs_seqdims(compiled, by_name);

    const auto& restored = LLMVariantSwitchTestAccess::prefill_other_outs_to_seqdims(compiled);
    ASSERT_EQ(restored.size(), original.size());
    for (const auto& [port, dim] : original) {
        auto it = restored.find(port);
        ASSERT_NE(it, restored.end()) << "Missing port " << port.get_any_name() << " after round-trip";
        EXPECT_EQ(it->second, dim) << port.get_any_name();
    }
}

// A seq-dim table entry naming a tensor absent from the prefill model must fault loudly instead of
// silently dropping the output.
TEST_F(LLMInferRequestVariantSwitchTest, PrefillOtherOutsSeqDimRejectsUnknownTensorName) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_THROW(
        LLMVariantSwitchTestAccess::deserialize_prefill_other_outs_seqdims(compiled,
                                                                           {{"does_not_exist_in_prefill", 2u}}),
        ov::Exception);
}

// Speculative decoding (max_generation_token_len > 1): a step writes the whole candidate batch into
// past, so only the largest variant is padded (by 2 * G) to keep total_size tokens usable.
class LLMInferRequestSpeculativeCapacityTest : public LLMInferRequestVariantSwitchTest {
protected:
    static constexpr uint32_t kGenLen = 8u;
    static constexpr uint32_t kTotalSize = 2048u + 64u;

    std::shared_ptr<ov::npuw::LLMCompiledModel> create_speculative_model(VariantSwitchFactory& factory) const {
        return create_compiled_model({{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", std::to_string(kGenLen)}}, factory);
    }

    static void run_generate(ov::npuw::LLMInferRequest& req, uint32_t stored, uint32_t input_len) {
        LLMVariantSwitchTestAccess::set_num_stored_tokens(req, stored);
        auto input_ids = ov::make_tensor(ov::element::i64, ov::Shape{1, input_len});
        auto position_ids = ov::make_tensor(ov::element::i64, ov::Shape{1, input_len});
        std::iota(position_ids->data<int64_t>(), position_ids->data<int64_t>() + input_len, int64_t{stored});
        auto attention_mask = ov::make_tensor(ov::element::i64, ov::Shape{1, stored + input_len});
        std::fill_n(attention_mask->data<int64_t>(), attention_mask->get_size(), int64_t{1});
        LLMVariantSwitchTestAccess::generate(req, input_ids, attention_mask, position_ids);
    }
};

TEST_F(LLMInferRequestSpeculativeCapacityTest, OnlyLargestVariantIsPaddedAndCapacityIsPastLength) {
    VariantSwitchFactory factory;
    auto compiled = create_speculative_model(factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_EQ(LLMVariantSwitchTestAccess::kvcache_sizes(compiled),
              (std::vector<uint32_t>{1024u + 64u, kTotalSize + 2u * kGenLen - 1u}));

    ov::npuw::LLMInferRequest req(compiled);
    LLMVariantSwitchTestAccess::select_smallest_generate_variant(req);
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_capacity(req), 1024u + 64u - kGenLen);
    LLMVariantSwitchTestAccess::set_current_variant_index(req, 1u);
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_capacity(req), kTotalSize + kGenLen - 1u);
}

// With total_size - 1 tokens stored, a full candidate batch must still fit in the largest variant.
TEST_F(LLMInferRequestSpeculativeCapacityTest, LargestVariantAcceptsFullBatchAtTotalSizeBoundary) {
    VariantSwitchFactory factory;
    auto compiled = create_speculative_model(factory);
    ASSERT_NE(compiled, nullptr);
    ov::npuw::LLMInferRequest req(compiled);
    // The constructor binds m_kvcache_request to the largest variant but leaves
    // m_kvcache_variant_idx at 0; align it so this test exercises being already on the
    // largest variant, not a switch into it.
    LLMVariantSwitchTestAccess::set_current_variant_index(req, 1u);

    EXPECT_NO_THROW(run_generate(req, kTotalSize - 1u, kGenLen));
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 1u);
}

// Past the physical capacity there is no larger variant: the step must fail loudly, not write out of range.
TEST_F(LLMInferRequestSpeculativeCapacityTest, LargestVariantRejectsBatchBeyondPhysicalPast) {
    VariantSwitchFactory factory;
    auto compiled = create_speculative_model(factory);
    ASSERT_NE(compiled, nullptr);
    ov::npuw::LLMInferRequest req(compiled);
    // Same alignment: without it, try_switch_to_larger_variant()'s "no larger variant
    // exists" branch (next_idx >= kvcache_sizes.size()) is never actually exercised.
    LLMVariantSwitchTestAccess::set_current_variant_index(req, 1u);

    EXPECT_THROW(run_generate(req, kTotalSize + 1u, kGenLen), ov::Exception);
}

// A smaller variant switches exactly when the batch no longer fits its past buffer.
TEST_F(LLMInferRequestSpeculativeCapacityTest, SmallerVariantSwitchesWhenBatchExceedsItsPast) {
    VariantSwitchFactory factory;
    auto compiled = create_speculative_model(factory);
    ASSERT_NE(compiled, nullptr);
    ov::npuw::LLMInferRequest req(compiled);
    LLMVariantSwitchTestAccess::select_smallest_generate_variant(req);

    const uint32_t capacity = LLMVariantSwitchTestAccess::current_variant_capacity(req);
    ASSERT_NO_THROW(run_generate(req, capacity - kGenLen, kGenLen));
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 0u);

    ASSERT_NO_THROW(run_generate(req, capacity - kGenLen + 1u, kGenLen));
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 1u);
}

TEST_F(LLMInferRequestSpeculativeCapacityTest, InitialVariantReservesFirstGenerationBatch) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", "64"}}, factory);
    ASSERT_EQ(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 2u);
    ov::npuw::LLMInferRequest req(compiled);

    LLMVariantSwitchTestAccess::bind_generate_variant(req, 960);
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 0u);

    LLMVariantSwitchTestAccess::bind_generate_variant(req, 1024);
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 1u);
}

TEST_F(LLMInferRequestSpeculativeCapacityTest, BatchSwitchesAcrossMultipleVariants) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_MAX_PROMPT_LEN", "8192"},
                                           {"NPUW_LLM_MIN_RESPONSE_LEN", "2048"},
                                           {"NPUW_LLM_SHARED_HEAD", "NO"},
                                           {"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", "1032"}},
                                          factory);
    ASSERT_GE(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 3u);
    ov::npuw::LLMInferRequest req(compiled);
    LLMVariantSwitchTestAccess::select_smallest_generate_variant(req);
    ASSERT_EQ(LLMVariantSwitchTestAccess::current_variant_capacity(req), 2040u);

    ASSERT_NO_THROW(run_generate(req, 2035u, 1032u));
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 2u);
}

// Writes an Eagle3 sampling result (num_total_generated, num_accepted_tokens, accepted_token_mask)
// into the request's Eagle3SamplingState VariableState, the same way an external pipeline does
// via query_state(), ahead of the next infer_generate() call.
void set_eagle3_sampling_result(ov::npuw::LLMInferRequest& req,
                                uint32_t num_total_generated,
                                uint32_t num_accepted_tokens,
                                const std::vector<bool>& accepted_token_mask) {
    ASSERT_EQ(accepted_token_mask.size(), num_total_generated);
    ov::SoPtr<ov::IVariableState> eagle_state;
    for (const auto& state : req.query_state()) {
        if (state->get_name() == "npuw_eagle3_sampling_result") {
            eagle_state = state;
            break;
        }
    }
    ASSERT_TRUE(eagle_state._ptr) << "Request must expose the Eagle3 sampling-result VariableState";

    ov::Tensor tensor(ov::element::i64, ov::Shape{2u + num_total_generated});
    auto* data = tensor.data<int64_t>();
    data[0] = static_cast<int64_t>(num_total_generated);
    data[1] = static_cast<int64_t>(num_accepted_tokens);
    for (uint32_t i = 0; i < num_total_generated; ++i) {
        data[2 + i] = accepted_token_mask[i] ? 1 : 0;
    }
    eagle_state->set_state(ov::get_tensor_impl(tensor));
}

// Eagle3 variant switching: a non-contiguous acceptance must be compacted in place *before* a
// required variant switch migrates [0, num_stored_tokens) to the new variant's buffer. If the
// ordering were reversed, the migration would copy the stale, uncompacted speculative batch.
class LLMInferRequestEagle3SwitchTest : public LLMInferRequestVariantSwitchTest {
protected:
    static constexpr uint32_t kGenLen = 8u;

    std::shared_ptr<ov::npuw::LLMCompiledModel> create_eagle3_speculative_model(VariantSwitchFactory& factory) const {
        return create_eagle3_compiled_model({{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", std::to_string(kGenLen)}},
                                            factory);
    }
};

TEST_F(LLMInferRequestEagle3SwitchTest, NonContiguousAcceptanceIsCompactedBeforeMigration) {
    VariantSwitchFactory factory;
    auto compiled = create_eagle3_speculative_model(factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 2u);

    ov::npuw::LLMInferRequest req(compiled);
    LLMVariantSwitchTestAccess::select_smallest_generate_variant(req);
    const uint32_t capacity0 = LLMVariantSwitchTestAccess::current_variant_capacity(req);

    // Previous round proposed a 3-token draft batch starting at gen_start_pos, filling
    // the smallest variant's past right up to its capacity.
    const uint32_t num_total_generated = 3u;
    const uint32_t gen_start_pos = capacity0 - num_total_generated;

    // Fill the 3 draft-batch slots with distinct, known byte patterns.
    std::unordered_map<std::string, std::array<std::vector<uint8_t>, 3>> segment_bytes;
    for (const auto& name : LLMVariantSwitchTestAccess::kvcache_past_names(req)) {
        auto tensor = LLMVariantSwitchTestAccess::kvcache_request(req)->get_tensor(
            LLMVariantSwitchTestAccess::kvcache_in_ports(req).at(name));
        const auto kv_dim = LLMVariantSwitchTestAccess::kv_dim_for_name(req, name);
        std::array<std::vector<uint8_t>, 3> seeds;
        for (uint32_t i = 0; i < num_total_generated; ++i) {
            auto slice = ov::npuw::util::make_tensor_slice(tensor, kv_dim, gen_start_pos + i, gen_start_pos + i + 1u);
            fill_tensor_pattern(slice, static_cast<uint8_t>(101u + i * 37u));
            seeds[i] = materialize_bytes(slice);
        }
        segment_bytes.emplace(name, std::move(seeds));
    }

    // Middle candidate (index 1) is rejected; candidates 0 and 2 are accepted (non-contiguous).
    const std::vector<bool> accepted_mask{true, false, true};
    const uint32_t num_accepted = 2u;
    set_eagle3_sampling_result(req, num_total_generated, num_accepted, accepted_mask);

    // The pipeline has already advanced num_stored_tokens to (gen_start_pos + num_accepted); the
    // KV tensor itself still holds the stale, uncompacted 3-wide block until this call compacts it.
    LLMVariantSwitchTestAccess::set_num_stored_tokens(req, gen_start_pos + num_accepted);

    // This round's new draft batch (kGenLen wide) no longer fits the smallest variant once combined
    // with the (post-compaction) stored count, forcing a switch.
    auto input_ids = ov::make_tensor(ov::element::i64, ov::Shape{1, kGenLen});
    auto position_ids = ov::make_tensor(ov::element::i64, ov::Shape{1, kGenLen});
    std::iota(position_ids->data<int64_t>(),
             position_ids->data<int64_t>() + kGenLen,
             int64_t{gen_start_pos + num_accepted});
    auto attention_mask =
        ov::make_tensor(ov::element::i64, ov::Shape{1, gen_start_pos + num_accepted + kGenLen});
    std::fill_n(attention_mask->data<int64_t>(), attention_mask->get_size(), int64_t{1});

    ASSERT_NO_THROW(LLMVariantSwitchTestAccess::generate(req, input_ids, attention_mask, position_ids));
    EXPECT_EQ(LLMVariantSwitchTestAccess::current_variant_index(req), 1u);

    // After compaction + migration: position gen_start_pos keeps candidate 0's bytes, and
    // candidate 2's bytes move down to gen_start_pos+1 (candidate 1's slot is gone).
    for (const auto& name : LLMVariantSwitchTestAccess::kvcache_past_names(req)) {
        auto dst = LLMVariantSwitchTestAccess::kvcache_request(req)->get_tensor(
            LLMVariantSwitchTestAccess::kvcache_in_ports(req).at(name));
        const auto kv_dim = LLMVariantSwitchTestAccess::kv_dim_for_name(req, name);
        auto dst0 = ov::npuw::util::make_tensor_slice(dst, kv_dim, gen_start_pos, gen_start_pos + 1u);
        auto dst1 = ov::npuw::util::make_tensor_slice(dst, kv_dim, gen_start_pos + 1u, gen_start_pos + 2u);
        EXPECT_EQ(materialize_bytes(dst0), segment_bytes.at(name)[0]) << name << " (candidate 0)";
        EXPECT_EQ(materialize_bytes(dst1), segment_bytes.at(name)[2]) << name << " (candidate 2, compacted)";
    }
}

}  // namespace
