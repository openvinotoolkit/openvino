// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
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
#include "infer_request_utils.hpp"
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

    static void set_generate_variant(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                     std::size_t idx,
                                     std::shared_ptr<ov::npuw::ICompiledModel_v0> variant) {
        compiled->m_generate_compiled_variants.at(idx) = std::move(variant);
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

    static void validate_imported_sequence_extents(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        compiled->validate_imported_sequence_extents();
    }

    static void validate_imported_required_ports(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        compiled->validate_imported_required_ports();
    }

    static void set_prefill_chunk_size(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled, uint64_t size) {
        compiled->m_prefill_chunk_size = size;
    }

    static void set_max_generation_token_len(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                             uint32_t len) {
        compiled->m_kvcache_desc.max_generation_token_len = len;
    }

    static uint32_t max_prompt_size(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_kvcache_desc.max_prompt_size;
    }

    static void set_max_prompt_size(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled, uint32_t size) {
        compiled->m_kvcache_desc.max_prompt_size = size;
    }

    static void set_is_whisper(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled, bool is_whisper) {
        compiled->m_is_whisper = is_whisper;
    }

    static void set_use_chunk_prefill(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled,
                                      bool use_chunk_prefill) {
        compiled->m_use_chunk_prefill = use_chunk_prefill;
    }

    static void set_total_size(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled, uint32_t total_size) {
        compiled->m_kvcache_desc.total_size = total_size;
    }

    static uint32_t total_size(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        return compiled->m_kvcache_desc.total_size;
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

// Rebuilds a stage with every input of `source` except the one named `missing`.
std::shared_ptr<FakeSubCompiledModel> make_stage_without_input(
    const std::shared_ptr<ov::npuw::ICompiledModel_v0>& source,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const std::string& missing) {
    ov::ParameterVector params;
    ov::ResultVector results;
    for (const auto& port : source->inputs()) {
        if (port.get_names().count(missing) != 0) {
            continue;
        }
        auto param = std::make_shared<ov::op::v0::Parameter>(port.get_element_type(), port.get_partial_shape());
        param->output(0).set_names(port.get_names());
        params.push_back(param);
        results.push_back(std::make_shared<ov::op::v0::Result>(param));
    }
    return std::make_shared<FakeSubCompiledModel>(std::make_shared<ov::Model>(results, params), plugin, ov::AnyMap{});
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

// m_prefill_chunk_size is read verbatim from an imported blob and the chunked-prefill staging
// copies trust it to be no larger than the restored prefill model's sequence-length ports
// (ReshapeToStatic makes that true on the compile path). A blob that declares a bigger chunk than
// its own prefill ports turns `tensor->get_size() - count` into a size_t underflow at runtime -
// deserialize() runs validate_imported_sequence_extents() at the trust boundary to reject it.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedPrefillChunkSizeLargerThanPrefillPort) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, 1024u);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Same trust boundary, but for the non-chunked (whole) prefill path, where the staging copies
// trust m_kvcache_desc.max_prompt_size to fit the restored prefill ports instead.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedMaxPromptSizeLargerThanPrefillPort) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    auto past = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    past->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(past);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{past});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// m_kvcache_desc.max_generation_token_len is read verbatim from an imported blob and the
// infer_generate() staging copies trust it to be no larger than the restored generate variants'
// sequence-length ports. A blob declaring a bigger limit than its own generate ports turns the
// same right-aligned `get_byte_size() - count` subtraction into a size_t underflow.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedMaxGenerationTokenLenLargerThanGeneratePort) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", "8"}}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    LLMVariantSwitchTestAccess::set_max_generation_token_len(compiled, 16u);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// VLM prefill's `inputs_embeds` is [BATCH, SEQ_LEN, EMB_SIZE]: the sequence extent is axis 1,
// not the trailing axis (the embedding width). A port restored as [1, 8, 4096] must still be
// rejected against a declared chunk size of 16, even though 16 <= 4096 (the embedding width)
// would wrongly pass a check that read the last axis instead of axis 1.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedInputsEmbedsSeqAxisSmallerThanPrefillChunkSize) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, 16u);

    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 4096});
    embeds->output(0).set_names({"inputs_embeds"});
    auto result = std::make_shared<ov::op::v0::Result>(embeds);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{embeds});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Negative control for the above: a port whose axis-1 (sequence) extent actually meets the
// declared chunk size must be accepted, proving axis 1 (not just "reject inputs_embeds always")
// is what gets checked.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedInputsEmbedsWhenSeqAxisMeetsPrefillChunkSize) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, 16u);

    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, 4096});
    embeds->output(0).set_names({"inputs_embeds"});
    auto result = std::make_shared<ov::op::v0::Result>(embeds);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{embeds});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// The non-sequence-dimension floor must hold even when there is no top-level port to compare
// against: a dynamic embedding width leaves the destination tensor's real storage unknown at
// import time, even though its own sequence axis (axis 1) still satisfies the declared limit.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedInputsEmbedsWithDynamicEmbSizeAndNoTopLevelPort) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, 16u);

    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, -1});
    embeds->output(0).set_names({"inputs_embeds"});
    auto result = std::make_shared<ov::op::v0::Result>(embeds);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{embeds});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// The sequence axis alone isn't enough: infer_chunked_prefill()'s VLM `inputs_embeds` byte-count
// scaling multiplies by the *top-level* port's embedding width (see llm_infer_request.cpp). A
// prefill child whose embedding width disagrees with the top-level model's must be rejected even
// though its sequence axis alone satisfies the declared limit.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedInputsEmbedsEmbSizeDisagreeingWithTopLevel) {
    VariantSwitchFactory factory;
    auto props = base_props();
    merge_props(props, {{"NPUW_LLM_PREFILL_HINT", "STATIC"}});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_token_type_ids_test_model(),
                                                                 m_plugin,
                                                                 props,
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    // Top-level `inputs_embeds` has EMB_SIZE=64 (see make_test_model_config()); this restored
    // prefill child disagrees (EMB_SIZE=1) while its sequence axis (2048) still fits.
    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2048, 1});
    embeds->output(0).set_names({"inputs_embeds"});
    auto result = std::make_shared<ov::op::v0::Result>(embeds);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{embeds});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Negative control for the above: a port whose embedding width actually matches the top-level
// model's must be accepted.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedInputsEmbedsWhenEmbSizeMatchesTopLevel) {
    VariantSwitchFactory factory;
    auto props = base_props();
    merge_props(props, {{"NPUW_LLM_PREFILL_HINT", "STATIC"}});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_token_type_ids_test_model(),
                                                                 m_plugin,
                                                                 props,
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2048, 64});
    embeds->output(0).set_names({"inputs_embeds"});
    auto result = std::make_shared<ov::op::v0::Result>(embeds);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{embeds});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// pad_position_ids() indexes the destination using the *source* (top-level) port's rank, so a
// rank-1 position_ids child - whose own sequence axis still satisfies the declared limit -
// silently reads/writes out of bounds against an actually rank-2 (or rank-3, VLM) top-level port.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedPositionIdsRankDisagreeingWithTopLevel) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    // Rank 3 is a valid position_ids rank on its own (VLM), so the fixed-rank contract passes and
    // only the comparison with the rank-2 top-level port can reject it.
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{3, 1, 2048});
    position_ids->output(0).set_names({"position_ids"});
    auto result = std::make_shared<ov::op::v0::Result>(position_ids);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled),
                                  ov::Exception,
                                  "input 'position_ids' rank (3) disagrees with the top-level model's");
}

// Same trust boundary as the rank/embedding-width checks above, but for element type: a child
// port restored with a different element type than the top-level model's disagrees with what the
// runtime copies (which size their byte counts off the top-level tensor's element type) expect.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedAttentionMaskElementTypeDisagreeingWithTopLevel) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2048});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// A blob can set m_use_chunk_prefill=true with m_prefill_chunk_size=0: infer_chunked_prefill()'s
// `current_prompts_len = min(remaining_prompts, chunk_prompt_len)` is then always 0, so
// `remaining_prompts` never reaches 0 and the chunk loop never terminates. Reject it at import.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsZeroPrefillChunkSizeWhenChunkedPrefillEnabled) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, 0u);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// AddPositionIdsParam() synthesizes a `position_ids` child port even when the top-level model has
// none of its own (the LFM-2 case); LLMInferRequest::infer() then synthesizes its own rank-2 i64
// source tensor at runtime. A rank-1 child must still be rejected even though no top-level port
// exists to cross-check it against, since pad_position_ids() would index it using that
// synthesized source's rank.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsSynthesizedPositionIdsRankMismatchWithNoTopLevelPort) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    input_ids->output(0).set_names({"input_ids"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids)},
                                    ov::ParameterVector{input_ids});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);

    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{2048});
    position_ids->output(0).set_names({"position_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(position_ids)},
                                    ov::ParameterVector{position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Same no-top-level-port trust boundary, but for element type: the synthesized source is always
// i64.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsSynthesizedPositionIdsElementTypeMismatchWithNoTopLevelPort) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    input_ids->output(0).set_names({"input_ids"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids)},
                                    ov::ParameterVector{input_ids});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);

    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2048});
    position_ids->output(0).set_names({"position_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(position_ids)},
                                    ov::ParameterVector{position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsSynthesizedPositionIdsRankThreeWithNoTopLevelPort) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    input_ids->output(0).set_names({"input_ids"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids)},
                                    ov::ParameterVector{input_ids});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_max_prompt_size(compiled, 2048u);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 2048u);

    auto child_input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 2048});
    child_input_ids->output(0).set_names({"input_ids"});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1, 2048});
    position_ids->output(0).set_names({"position_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_input_ids),
                                                     std::make_shared<ov::op::v0::Result>(position_ids)},
                                    ov::ParameterVector{child_input_ids, position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsSynthesizedPositionIdsBatchMismatchWithNoTopLevelPort) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    input_ids->output(0).set_names({"input_ids"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids)},
                                    ov::ParameterVector{input_ids});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_max_prompt_size(compiled, 2048u);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 2048u);

    auto child_input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 2048});
    child_input_ids->output(0).set_names({"input_ids"});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{2, 2048});
    position_ids->output(0).set_names({"position_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_input_ids),
                                                     std::make_shared<ov::op::v0::Result>(position_ids)},
                                    ov::ParameterVector{child_input_ids, position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Negative control for the two tests above: a child honoring the synthesized-position contract
// (i64, rank 2, non-zero batch) must be accepted even with no top-level port to compare against.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsSynthesizedPositionIdsMatchingContractWithNoTopLevelPort) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    input_ids->output(0).set_names({"input_ids"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids)},
                                    ov::ParameterVector{input_ids});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_max_prompt_size(compiled, 2048u);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 2048u);

    auto child_input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 2048});
    child_input_ids->output(0).set_names({"input_ids"});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 2048});
    position_ids->output(0).set_names({"position_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_input_ids),
                                                     std::make_shared<ov::op::v0::Result>(position_ids)},
                                    ov::ParameterVector{child_input_ids, position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsScalarPositionIdsInPadHelper) {
    auto position_ids = ov::get_tensor_impl(ov::Tensor(ov::element::i64, ov::Shape{}));
    auto padded_position_ids = ov::get_tensor_impl(ov::Tensor(ov::element::i64, ov::Shape{1, 2048}));

    EXPECT_THROW(ov::npuw::util::pad_position_ids(padded_position_ids, position_ids), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsRankMismatchedPositionIdsInPadHelper) {
    auto position_ids = ov::get_tensor_impl(ov::Tensor(ov::element::i64, ov::Shape{1}));
    auto padded_position_ids = ov::get_tensor_impl(ov::Tensor(ov::element::i64, ov::Shape{1, 2048}));

    EXPECT_THROW(ov::npuw::util::pad_position_ids(padded_position_ids, position_ids), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, AcceptsSynthesizedPositionIdsWithInputsEmbedsAndNoInputIds) {
    auto top_inputs_embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 64});
    top_inputs_embeds->output(0).set_names({"inputs_embeds"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(top_inputs_embeds)},
                                    ov::ParameterVector{top_inputs_embeds});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_max_prompt_size(compiled, 2048u);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 2048u);

    auto child_inputs_embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2048, 64});
    child_inputs_embeds->output(0).set_names({"inputs_embeds"});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 2048});
    position_ids->output(0).set_names({"position_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_inputs_embeds),
                                                     std::make_shared<ov::op::v0::Result>(position_ids)},
                                    ov::ParameterVector{child_inputs_embeds, position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsSynthesizedPositionIdsBatchMismatchWithInputsEmbeds) {
    auto top_inputs_embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 64});
    top_inputs_embeds->output(0).set_names({"inputs_embeds"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(top_inputs_embeds)},
                                    ov::ParameterVector{top_inputs_embeds});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_max_prompt_size(compiled, 2048u);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 2048u);

    auto child_inputs_embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2048, 64});
    child_inputs_embeds->output(0).set_names({"inputs_embeds"});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{2, 2048});
    position_ids->output(0).set_names({"position_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_inputs_embeds),
                                                     std::make_shared<ov::op::v0::Result>(position_ids)},
                                    ov::ParameterVector{child_inputs_embeds, position_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Matching the top-level dimensions does not prove the destination tensor has storage: a [0,
// chunk_size] child agrees with the (dynamic) top-level batch dimension and still satisfies the
// sequence-extent check, yet get_size() == 0 for the whole tensor - infer_chunked_prefill()'s
// right-aligned staging copy then underflows subtracting chunk_prompt_len from it.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedAttentionMaskWithZeroBatchDimension) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{0, 512});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// ReshapeToStatic sizes attention_mask to max_prompt_size - the full KV window - never to the
// chunk size (see reshape_to_static.cpp), since infer_chunked_prefill() copies each completed
// chunk's mask forward to an absolute offset of num_stored_tokens, which grows up to
// max_prompt_size across chunks. A port sized to only one chunk must still be rejected, even
// though it would satisfy a (wrong) chunk-size-only check.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedChunkedPrefillAttentionMaskSizedToChunkInsteadOfMaxPromptSize) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 512});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// ReshapeToStatic sizes each generate variant's attention_mask to that variant's own KV window
// (m_kvcache_sizes[i]), not to max_generation_token_len - infer_generate() copies the full
// stored-token history into it starting at offset 0, so a port sized to only the (generally much
// smaller) per-step generation limit must still be rejected.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedGenerateAttentionMaskSizedToMaxGenerationLenInsteadOfKvSize) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", "8"}}, factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_GE(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 1u);

    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 8});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_generate_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        0u,
        std::make_shared<FakeSubCompiledModel>(tiny_generate_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// infer_chunked_prefill() also computes attn_mask_in_tensor->get_size() - m_prefill_chunk_size
// every chunk iteration (llm_infer_request.cpp). Both scalars are independently deserialized, so
// a blob can declare a chunk size larger than max_prompt_size (the real compile path's "chunk
// covers the whole prompt" guard only runs for a fresh compile, never for an imported blob) while
// still providing a mask sized to just max_prompt_size - that alone must still be rejected.
TEST_F(LLMInferRequestVariantSwitchTest,
       RejectsImportedChunkedPrefillAttentionMaskSizedToMaxPromptSizeSmallerThanChunk) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, max_prompt_size + 1u);

    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, max_prompt_size});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Disabling chunked prefill (prefill_hint=STATIC) leaves m_prefill_chunk_size at its unrelated,
// compile-time config value - the chunk-size floor must not apply when chunking isn't actually
// selected at runtime, or a legitimate whole-prefill blob with a stale/larger chunk size config
// would be wrongly rejected even though ReshapeToStatic only ever sized attention_mask to
// max_prompt_size and infer_whole_prefill() never reads m_prefill_chunk_size at all.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedWholePrefillAttentionMaskWhenChunkSizeExceedsMaxPromptSize) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, max_prompt_size + 1u);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// get_current_variant_capacity() computes m_kvcache_sizes[i] - max_generation_token_len and
// rejects a negative result at decode time. The ports are left exactly as compiled (so their
// extents satisfy any floor derived from the generation limit): only the table entry is invalid,
// and import must reject it directly rather than let decode fail later.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedKvCacheSizeSmallerThanMaxGenerationTokenLen) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", "16"}}, factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_GE(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 1u);
    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    auto sizes = LLMVariantSwitchTestAccess::kvcache_sizes(compiled);
    ASSERT_GT(sizes.at(0), 8u);
    sizes.at(0) = 8u;
    LLMVariantSwitchTestAccess::set_kvcache_sizes(compiled, sizes);

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled),
                                  ov::Exception,
                                  "KV cache size of generate variant 0 (8) is smaller than the declared max "
                                  "generation token length (16)");
}

// The request classes index these ports with .at(), so a stage restored without one would import
// fine and then fail on the first inference.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsCompiledModelWithAllRequiredPorts) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_required_ports(compiled));
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedPrefillWithoutAttentionMask) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        make_stage_without_input(LLMVariantSwitchTestAccess::prefill_compiled(compiled), m_plugin, "attention_mask"));

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_required_ports(compiled),
                                  ov::Exception,
                                  "prefill model is missing required input 'attention_mask'");
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedPrefillWithoutTokenInput) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        make_stage_without_input(LLMVariantSwitchTestAccess::prefill_compiled(compiled), m_plugin, "input_ids"));

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_required_ports(compiled),
                                  ov::Exception,
                                  "prefill model has neither 'input_ids' nor 'inputs_embeds' input");
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedGenerateVariantWithoutAttentionMask) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_GE(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 1u);

    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        0u,
        make_stage_without_input(LLMVariantSwitchTestAccess::generate_variant(compiled, 0u),
                                 m_plugin,
                                 "attention_mask"));

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_required_ports(compiled),
                                  ov::Exception,
                                  "generate variant 0 model is missing required input 'attention_mask'");
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedWhisperStagesWithoutEncoderHiddenStatesOrCachePosition) {
    VariantSwitchFactory factory;
    const ov::AnyMap props{{"NPUW_LLM", "YES"},
                           {"NPUW_WHISPER", "YES"},
                           {"NPUW_WHISPER_EOS_TOKEN", "42"},
                           {"NPUW_DEVICES", "CPU"}};
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_whisper_decoder_test_model(),
                                                                 m_plugin,
                                                                 props,
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);
    const auto variant_count = LLMVariantSwitchTestAccess::generate_variant_count(compiled);
    ASSERT_GE(variant_count, 1u);
    ASSERT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_required_ports(compiled));

    const auto original_prefill = LLMVariantSwitchTestAccess::prefill_compiled(compiled);
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        make_stage_without_input(original_prefill, m_plugin, "encoder_hidden_states"));
    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_required_ports(compiled),
                                  ov::Exception,
                                  "prefill model is missing required input 'encoder_hidden_states'");
    LLMVariantSwitchTestAccess::set_prefill_compiled(compiled, original_prefill);

    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        variant_count - 1,
        make_stage_without_input(LLMVariantSwitchTestAccess::generate_variant(compiled, variant_count - 1),
                                 m_plugin,
                                 "cache_position"));
    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_required_ports(compiled),
                                  ov::Exception,
                                  "last generate variant model is missing required input 'cache_position'");
}

// PrefixCachingHelper::find_cached_blocks() computes max_prompt_size - m_prefill_chunk_size
// unconditionally whenever prefix caching is enabled (llm_prefix_caching.cpp). Both scalars are
// independently deserialized, and nothing but the compile path's own "chunk covers the whole
// prompt" fallback normally keeps chunk size <= max prompt size. Oversizing every restored port
// can't mask this - the scalar relationship must be validated directly.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedPrefillChunkSizeLargerThanMaxPromptSize) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    const uint32_t oversized_chunk = max_prompt_size + 1u;
    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, oversized_chunk);

    // The prefill attention_mask must match max_prompt_size exactly (chunked or not), so this
    // satisfies that check and only the chunk-size-vs-max-prompt-size scalar check can fire.
    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, max_prompt_size});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled),
                                  ov::Exception,
                                  "chunked prefill is enabled with an invalid prefill chunk size");
}

// The constructor forces chunking off for Whisper (chunk size is reset to 0 before
// m_use_chunk_prefill is even computed), so this combination is unreachable on the compile
// path - but import restores both flags independently. WhisperInferRequest::infer_prefill()
// always copy_n()s the WHOLE declared prompt regardless of m_use_chunk_prefill, so a forged
// blob can satisfy the (smaller) chunk-sized port checks while the real runtime copy still
// writes up to max_prompt_size tokens into that chunk-sized buffer.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedChunkedPrefillWithWhisper) {
    VariantSwitchFactory factory;
    ov::AnyMap props{{"NPUW_LLM", "YES"},
                     {"NPUW_DEVICES", "CPU"},
                     {"NPUW_WHISPER", "YES"},
                     {"NPUW_WHISPER_EOS_TOKEN", "42"}};
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_whisper_decoder_test_model(),
                                                                 m_plugin,
                                                                 props,
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);
    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    const uint32_t chunk_size = max_prompt_size / 2;
    LLMVariantSwitchTestAccess::set_prefill_chunk_size(compiled, chunk_size);
    LLMVariantSwitchTestAccess::set_use_chunk_prefill(compiled, true);

    // Swap in a chunk-sized prefill submodel so every OTHER check (the exact-extent match in
    // particular) passes trivially too - isolating this scenario to the new Whisper/chunking
    // scalar check alone, the only one left that can still catch it.
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, chunk_size});
    input_ids->output(0).set_names({"input_ids"});
    auto result = std::make_shared<ov::op::v0::Result>(input_ids);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Same hazard, for the other request type the constructor forces chunking off for: a
// bidirectional encoder-embedding model attends over the whole sequence at once and has no
// KV cache to chunk against, so its prefill also always copies the whole declared prompt.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedChunkedPrefillWithEncoderEmbedding) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "512"}}, factory);
    ASSERT_NE(compiled, nullptr);
    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    LLMVariantSwitchTestAccess::set_is_encoder_embedding(compiled, true);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// infer_chunked_prefill()/infer_whole_prefill() multiply or size their copy byte counts off
// inputs_embeds' CONCRETE runtime tensor width (input_ids->get_shape().back()), not off anything
// declared at import time. A dynamic top-level embedding-width dimension can't be cross-checked
// against the restored child port, since a future inference call could supply any width - reject
// the blob outright rather than let an unboundable future call underflow the staging copy.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedTopLevelInputsEmbedsWithDynamicEmbSize) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    input_ids->output(0).set_names({"input_ids"});
    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1});
    embeds->output(0).set_names({"inputs_embeds"});
    auto top_level_model = std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids), std::make_shared<ov::op::v0::Result>(embeds)},
        ov::ParameterVector{input_ids, embeds});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);

    auto child_embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, 4096});
    child_embeds->output(0).set_names({"inputs_embeds"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_embeds)},
                                    ov::ParameterVector{child_embeds});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    OV_EXPECT_THROW_HAS_SUBSTRING(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled),
                                  ov::Exception,
                                  "embedding-width dimension is dynamic in the top-level model");
}

// Negative control for the above: a dynamic top-level BATCH dimension must still be tolerated
// (the pre-existing, intentional policy) - only the embedding-width axis is rejected when
// dynamic, proving the new check is scoped to that one axis.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedTopLevelInputsEmbedsWithDynamicBatchButStaticEmbSize) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    input_ids->output(0).set_names({"input_ids"});
    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, 4096});
    embeds->output(0).set_names({"inputs_embeds"});
    auto top_level_model = std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids), std::make_shared<ov::op::v0::Result>(embeds)},
        ov::ParameterVector{input_ids, embeds});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_max_prompt_size(compiled, 16u);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 16u);

    auto child_embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, 4096});
    child_embeds->output(0).set_names({"inputs_embeds"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_embeds)},
                                    ov::ParameterVector{child_embeds});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// ReshapeToStatic gives Whisper's generate attention_mask one extra slot (kvcache_size + 1,
// reshape_to_static.cpp's whisper-only branch), and WhisperInferRequest never switches variants -
// it always runs on the LAST one (m_kvcache_request defaults to m_generate_requests.back() and
// nothing in whisper_infer_request.cpp ever changes it). infer_generate() computes
// attention_mask_size - 2, bounded only by kvcache_desc.total_size - a blob can force
// m_kvcache_sizes down without changing total_size, so the mask must be validated against
// total_size directly rather than the independently-forgeable m_kvcache_sizes[i] entry.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedWhisperGenerateAttentionMaskSmallerThanTotalSizePlusOne) {
    VariantSwitchFactory factory;
    // STATIC: Whisper never does chunked prefill - isolates this scenario to the attention_mask
    // check under test, rather than also tripping the new chunking/request-type scalar check.
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);
    const auto variant_count = LLMVariantSwitchTestAccess::generate_variant_count(compiled);
    ASSERT_GE(variant_count, 1u);

    LLMVariantSwitchTestAccess::set_is_whisper(compiled, true);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 4096u);

    auto sizes = LLMVariantSwitchTestAccess::kvcache_sizes(compiled);
    sizes.back() = 8u;
    LLMVariantSwitchTestAccess::set_kvcache_sizes(compiled, sizes);

    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 8});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_generate_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        variant_count - 1,
        std::make_shared<FakeSubCompiledModel>(tiny_generate_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Negative control for the above: a port sized to exactly total_size + 1 (the real compile-path
// Whisper shape) must be accepted.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedWhisperGenerateAttentionMaskSizedToTotalSizePlusOne) {
    VariantSwitchFactory factory;
    // STATIC: Whisper never does chunked prefill - the new chunking/request-type scalar check
    // would otherwise reject this fixture for a reason unrelated to what this test covers.
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);
    const auto variant_count = LLMVariantSwitchTestAccess::generate_variant_count(compiled);
    ASSERT_GE(variant_count, 1u);

    LLMVariantSwitchTestAccess::set_is_whisper(compiled, true);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 4096u);

    auto sizes = LLMVariantSwitchTestAccess::kvcache_sizes(compiled);
    sizes.back() = 4096u;
    LLMVariantSwitchTestAccess::set_kvcache_sizes(compiled, sizes);

    auto attn_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4097});
    attn_mask->output(0).set_names({"attention_mask"});
    auto result = std::make_shared<ov::op::v0::Result>(attn_mask);
    auto tiny_generate_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{attn_mask});
    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        variant_count - 1,
        std::make_shared<FakeSubCompiledModel>(tiny_generate_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// The constructor always derives total_size as max_prompt_size + min_response_len and asserts
// total_size >= max_prompt_size before building any generate variant - import restores both
// scalars independently with no such relation enforced. Whisper's infer_generate() only checks
// `num_stored_tokens == total_size` (not >=), so a forged max_prompt_size larger than total_size
// lets a single prefill skip straight past that equality check.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedTotalSizeSmallerThanMaxPromptSize) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    LLMVariantSwitchTestAccess::set_total_size(compiled, 1u);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// A declared limit of 0 (itself independently deserialized, e.g. max_generation_token_len and
// every m_kvcache_sizes[i] entry) makes `required <= extent` pass trivially even for a
// zero-length port. Whisper's raw one-token copies never re-check the caller's token count
// against anything else, so a zero-sized restored input_ids port alone is enough to write out of
// bounds - the extent itself must be required to be non-zero, independent of the declared limit.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedGenerateInputIdsWithZeroExtentWhenRequiredIsZero) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);
    ASSERT_GE(LLMVariantSwitchTestAccess::generate_variant_count(compiled), 1u);

    LLMVariantSwitchTestAccess::set_max_generation_token_len(compiled, 0u);
    auto sizes = LLMVariantSwitchTestAccess::kvcache_sizes(compiled);
    sizes.at(0) = 0u;
    LLMVariantSwitchTestAccess::set_kvcache_sizes(compiled, sizes);

    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 0});
    input_ids->output(0).set_names({"input_ids"});
    auto result = std::make_shared<ov::op::v0::Result>(input_ids);
    auto tiny_generate_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});
    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        0u,
        std::make_shared<FakeSubCompiledModel>(tiny_generate_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// ReshapeToStatic always sizes every prefill sequence-length port to EXACTLY max_prompt_size (or
// the chunk size when chunking) - never larger (reshape_to_static.cpp). An oversized restored
// port used to pass the old `required <= extent` floor check, defeating the
// total_size >= max_prompt_size relationship this validator also enforces: Whisper's
// infer_prefill() trusts the compiled prefill port's capacity to reflect max_prompt_size when it
// increments num_stored_tokens by the caller's own (separately bounded) token count, so an
// oversized port must be rejected, not merely accepted as "big enough".
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedPrefillInputIdsLargerThanMaxPromptSize) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, max_prompt_size + 1u});
    input_ids->output(0).set_names({"input_ids"});
    auto result = std::make_shared<ov::op::v0::Result>(input_ids);
    auto tiny_prefill_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// num_stored_tokens is restored from the blob too, with no bound against total_size. A fresh
// request never resets it before its first inference (prepare_for_new_conversation() only runs
// once infer_prefill() is actually invoked), so WhisperInferRequest::infer() can route a single-
// token call straight to infer_generate() whenever the forged value is nonzero - and that
// equality-only "cache full" guard never fires for a value that merely avoids equaling
// total_size, letting it be used as a raw attention-mask/KV-cache index instead.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedNumStoredTokensLargerThanTotalSize) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({}, factory);
    ASSERT_NE(compiled, nullptr);

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));

    const uint32_t total_size = LLMVariantSwitchTestAccess::total_size(compiled);
    LLMVariantSwitchTestAccess::set_num_stored_tokens(compiled, total_size + 1u);
    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Matching the top-level model's rank does not establish the runtime contract by itself: the
// top-level shape is just as blob-controlled as the child's, so a forged blob can make both agree
// on the same wrong rank. Every infer_prefill()/infer_generate() path indexes
// input_ids->get_shape()[1], assuming rank 2 regardless of what either declared shape says.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedInputIdsRankOneEvenWhenTopLevelAgrees) {
    auto top_input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1});
    top_input_ids->output(0).set_names({"input_ids"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(top_input_ids)},
                                    ov::ParameterVector{top_input_ids});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_max_prompt_size(compiled, 1u);
    LLMVariantSwitchTestAccess::set_total_size(compiled, 1u);

    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1});
    input_ids->output(0).set_names({"input_ids"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids)},
                                    ov::ParameterVector{input_ids});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// infer_prefill() copies the top-level 'encoder_hidden_states' tensor's full byte size into the
// compiled prefill port with no destination-capacity check - both ports are independently
// restored, so a smaller restored child port still passes import and then overflows on the
// first real inference.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedWhisperEncoderHiddenStatesSmallerThanTopLevel) {
    auto top_encoder_hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1500, 512});
    top_encoder_hidden_states->output(0).set_names({"encoder_hidden_states"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(top_encoder_hidden_states)},
                                    ov::ParameterVector{top_encoder_hidden_states});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_is_whisper(compiled, true);

    auto child_encoder_hidden_states =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 100, 512});
    child_encoder_hidden_states->output(0).set_names({"encoder_hidden_states"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_encoder_hidden_states)},
                                    ov::ParameterVector{child_encoder_hidden_states});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Negative control: a child port at least as large as the top-level model's must be accepted.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedWhisperEncoderHiddenStatesAtLeastTopLevelSize) {
    auto top_encoder_hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1500, 512});
    top_encoder_hidden_states->output(0).set_names({"encoder_hidden_states"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(top_encoder_hidden_states)},
                                    ov::ParameterVector{top_encoder_hidden_states});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_is_whisper(compiled, true);

    auto child_encoder_hidden_states =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1500, 512});
    child_encoder_hidden_states->output(0).set_names({"encoder_hidden_states"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_encoder_hidden_states)},
                                    ov::ParameterVector{child_encoder_hidden_states});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// infer_generate() writes cache_position->data<int64_t>()[0] unconditionally on the only
// reachable Whisper generate variant - ReshapeToStatic always sizes this port to exactly {1}
// (see reshape_to_static.cpp), but it is restored independently and a zero-length restored port
// writes past its allocation.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsImportedWhisperCachePositionWithZeroLengthShape) {
    VariantSwitchFactory factory;
    // STATIC: Whisper never does chunked prefill - isolates this scenario to the cache_position
    // check under test, rather than also tripping the new chunking/request-type scalar check.
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);
    const auto variant_count = LLMVariantSwitchTestAccess::generate_variant_count(compiled);
    ASSERT_GE(variant_count, 1u);

    LLMVariantSwitchTestAccess::set_is_whisper(compiled, true);

    auto cache_position = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{0});
    cache_position->output(0).set_names({"cache_position"});
    auto tiny_generate_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(cache_position)},
                                    ov::ParameterVector{cache_position});
    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        variant_count - 1,
        std::make_shared<FakeSubCompiledModel>(tiny_generate_model, m_plugin, ov::AnyMap{}));

    EXPECT_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled), ov::Exception);
}

// Negative control: the real compile-path shape {1} must be accepted.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedWhisperCachePositionShapedOne) {
    VariantSwitchFactory factory;
    // STATIC: Whisper never does chunked prefill - the new chunking/request-type scalar check
    // would otherwise reject this fixture for a reason unrelated to what this test covers.
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);
    const auto variant_count = LLMVariantSwitchTestAccess::generate_variant_count(compiled);
    ASSERT_GE(variant_count, 1u);

    LLMVariantSwitchTestAccess::set_is_whisper(compiled, true);

    auto cache_position = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1});
    cache_position->output(0).set_names({"cache_position"});
    auto tiny_generate_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(cache_position)},
                                    ov::ParameterVector{cache_position});
    LLMVariantSwitchTestAccess::set_generate_variant(
        compiled,
        variant_count - 1,
        std::make_shared<FakeSubCompiledModel>(tiny_generate_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// The top-level encoder_hidden_states batch is legitimately dynamic
// (ModelBuilder::build_whisper_decoder() declares it [-1, encoder_seq_len, hidden_size]), while
// ReshapeToStatic fixes only the child's batch to 1 - requiring the top-level shape to be fully
// static would reject every real Whisper export.
TEST_F(LLMInferRequestVariantSwitchTest, AcceptsImportedWhisperEncoderHiddenStatesWithDynamicTopLevelBatch) {
    auto top_encoder_hidden_states =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1500, 512});
    top_encoder_hidden_states->output(0).set_names({"encoder_hidden_states"});
    auto top_level_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(top_encoder_hidden_states)},
                                    ov::ParameterVector{top_encoder_hidden_states});
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(top_level_model, m_plugin, /*serialized=*/true);
    LLMVariantSwitchTestAccess::set_is_whisper(compiled, true);

    auto child_encoder_hidden_states =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1500, 512});
    child_encoder_hidden_states->output(0).set_names({"encoder_hidden_states"});
    auto tiny_prefill_model =
        std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(child_encoder_hidden_states)},
                                    ov::ParameterVector{child_encoder_hidden_states});
    LLMVariantSwitchTestAccess::set_prefill_compiled(
        compiled,
        std::make_shared<FakeSubCompiledModel>(tiny_prefill_model, m_plugin, ov::AnyMap{}));

    EXPECT_NO_THROW(LLMVariantSwitchTestAccess::validate_imported_sequence_extents(compiled));
}

// infer_whole_prefill()'s attention_mask copy derives both its count and its destination
// offset from attention_mask->get_size() directly, with no bound against the compiled prefill
// port's capacity - nothing earlier in infer_prefill() checks it (only input_ids's own length
// is checked against max_prompt_size). A mask longer than max_prompt_size would write starting
// before the destination allocation (a negative offset).
TEST_F(LLMInferRequestVariantSwitchTest, RejectsOversizedAttentionMaskDuringWholePrefill) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);
    const auto& inputs = req.get_inputs();

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    const size_t prompt_len = 2u;

    ov::Tensor input_ids(ov::element::i64, ov::Shape{1, prompt_len});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    // Oversized: exceeds the compiled prefill port's max_prompt_size capacity.
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, static_cast<size_t>(max_prompt_size) + 1u});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    ov::Tensor position_ids(ov::element::i64, ov::Shape{1, prompt_len});
    std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);

    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "input_ids").value(), ov::get_tensor_impl(input_ids));
    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "attention_mask").value(),
                   ov::get_tensor_impl(attention_mask));
    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "position_ids").value(),
                   ov::get_tensor_impl(position_ids));

    EXPECT_THROW(req.infer(), ov::Exception);
}

// infer_generate() also derives its history-copy count directly from the caller's own
// attention_mask (attention_mask->get_size() - input_tokens_len), with no bound against the
// active generate variant's kv_attn_mask capacity - and the subtraction itself would underflow
// (wrapping to a huge copy count) if the mask were shorter than the input token count. Neither
// is checked anywhere else before this copy.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsOversizedAttentionMaskHistoryDuringGenerate) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);
    const auto& inputs = req.get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();
    auto position_ids_port = ov::npuw::util::find_port_by_name(inputs, "position_ids").value();

    // A valid whole prefill first, so the request is past the prefill stage.
    {
        const size_t prompt_len = 2u;
        ov::Tensor input_ids(ov::element::i64, ov::Shape{1, prompt_len});
        std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
        ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, prompt_len});
        std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
        ov::Tensor position_ids(ov::element::i64, ov::Shape{1, prompt_len});
        std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);
        req.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        req.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
        req.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));
        ASSERT_NO_THROW(req.infer());
    }

    // A generate step with a wildly oversized attention mask: input_tokens_len=1, but the mask
    // claims far more history than the active generate variant's capacity holds.
    {
        ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 1});
        input_ids.data<int64_t>()[0] = 1;
        ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 100000});
        std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
        ov::Tensor position_ids(ov::element::i64, ov::Shape{1, 1});
        position_ids.data<int64_t>()[0] = 2;
        req.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        req.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
        req.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));
        EXPECT_THROW(req.infer(), ov::Exception);
    }
}

// pad_position_ids() skips the sequence axis for the same reason attention_mask's copies do
// (the real prompt length legitimately varies), but it never bounds the actual source length
// against the destination before subtracting - a source longer than the compiled prefill
// port's position_ids capacity underflows `padded_shape[diff_dim] - position_shape[diff_dim]`
// into a huge offset.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsOversizedPositionIdsDuringWholePrefill) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);
    const auto& inputs = req.get_inputs();

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    const size_t prompt_len = 2u;

    ov::Tensor input_ids(ov::element::i64, ov::Shape{1, prompt_len});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, max_prompt_size});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    // Oversized: exceeds the compiled prefill port's position_ids capacity (max_prompt_size).
    ov::Tensor position_ids(ov::element::i64, ov::Shape{1, static_cast<size_t>(max_prompt_size) + 1u});
    std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);

    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "input_ids").value(), ov::get_tensor_impl(input_ids));
    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "attention_mask").value(),
                   ov::get_tensor_impl(attention_mask));
    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "position_ids").value(),
                   ov::get_tensor_impl(position_ids));

    EXPECT_THROW(req.infer(), ov::Exception);
}

// Same gap as above, reached via infer_generate()'s call to pad_position_ids() instead.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsOversizedPositionIdsDuringGenerate) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);
    const auto& inputs = req.get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();
    auto position_ids_port = ov::npuw::util::find_port_by_name(inputs, "position_ids").value();

    // A valid whole prefill first, so the request is past the prefill stage.
    {
        const size_t prompt_len = 2u;
        ov::Tensor input_ids(ov::element::i64, ov::Shape{1, prompt_len});
        std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
        ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, prompt_len});
        std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
        ov::Tensor position_ids(ov::element::i64, ov::Shape{1, prompt_len});
        std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);
        req.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        req.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
        req.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));
        ASSERT_NO_THROW(req.infer());
    }

    // A generate step with a wildly oversized position_ids tensor: input_ids is a single token,
    // but position_ids claims far more than the generate variant's capacity holds.
    {
        ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 1});
        input_ids.data<int64_t>()[0] = 1;
        ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 3});
        std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
        ov::Tensor position_ids(ov::element::i64, ov::Shape{1, 100000});
        std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);
        req.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        req.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
        req.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));
        EXPECT_THROW(req.infer(), ov::Exception);
    }
}

// infer_whole_prefill()'s input_ids copy uses the caller's raw byte count directly, with no
// bound against the compiled prefill port's capacity - the batch dimension is never checked
// (only the sequence axis is, against max_prompt_size), so an oversized batch overflows
// padded_input the same way an oversized attention_mask does.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsOversizedInputIdsBatchDuringWholePrefill) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);
    const auto& inputs = req.get_inputs();

    // A batch of 2 at this length doubles the total element count past max_prompt_size,
    // while the sequence axis alone (checked elsewhere) stays comfortably within it.
    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    const size_t prompt_len = static_cast<size_t>(max_prompt_size) / 2u + 1u;

    // Invalid: batch 2 instead of the required 1.
    ov::Tensor input_ids(ov::element::i64, ov::Shape{2, prompt_len});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, prompt_len});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    ov::Tensor position_ids(ov::element::i64, ov::Shape{1, prompt_len});
    std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);

    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "input_ids").value(), ov::get_tensor_impl(input_ids));
    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "attention_mask").value(),
                   ov::get_tensor_impl(attention_mask));
    req.set_tensor(ov::npuw::util::find_port_by_name(inputs, "position_ids").value(),
                   ov::get_tensor_impl(position_ids));

    EXPECT_THROW(req.infer(), ov::Exception);
}

// Same gap as above, reached via infer_generate()'s input_ids copy instead.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsOversizedInputIdsBatchDuringGenerate) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest req(compiled);
    const auto& inputs = req.get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();
    auto position_ids_port = ov::npuw::util::find_port_by_name(inputs, "position_ids").value();

    // A valid whole prefill first, so the request is past the prefill stage.
    {
        const size_t prompt_len = 2u;
        ov::Tensor input_ids(ov::element::i64, ov::Shape{1, prompt_len});
        std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
        ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, prompt_len});
        std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
        ov::Tensor position_ids(ov::element::i64, ov::Shape{1, prompt_len});
        std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);
        req.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        req.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
        req.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));
        ASSERT_NO_THROW(req.infer());
    }

    // A generate step with batch 2 instead of 1: the sequence axis alone (1 token) satisfies
    // input_tokens_len <= max_generation_token_len, but the batch dimension is never checked.
    {
        ov::Tensor input_ids(ov::element::i64, ov::Shape{2, 1});
        std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
        ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 3});
        std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
        ov::Tensor position_ids(ov::element::i64, ov::Shape{1, 1});
        position_ids.data<int64_t>()[0] = 2;
        req.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        req.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
        req.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));
        EXPECT_THROW(req.infer(), ov::Exception);
    }
}

// infer_prefill()'s staging copies use input_ids's raw element/byte count directly: a batch
// other than 1 (the top-level declaration's batch dimension is dynamic, so nothing earlier
// bounds it) would copy more elements than the compiled [1, max_prompt_size] ports actually
// hold, overflowing both the input_ids and attention_mask staging tensors.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsWhisperPrefillInputIdsWithBatchTwo) {
    VariantSwitchFactory factory;
    ov::AnyMap props{{"NPUW_LLM", "YES"},
                     {"NPUW_DEVICES", "CPU"},
                     {"NPUW_WHISPER", "YES"},
                     {"NPUW_WHISPER_EOS_TOKEN", "42"}};
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_whisper_decoder_test_model(),
                                                                 m_plugin,
                                                                 props,
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    const auto& inputs = request->get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto encoder_port = ov::npuw::util::find_port_by_name(inputs, "encoder_hidden_states").value();

    for (const auto& input : inputs) {
        if (input == input_ids_port || input == encoder_port) {
            continue;
        }
        const auto& partial_shape = input.get_partial_shape();
        ov::Shape concrete_shape;
        for (size_t i = 0; i < partial_shape.size(); ++i) {
            concrete_shape.push_back(partial_shape[i].is_static() ? static_cast<size_t>(partial_shape[i].get_length())
                                                                  : 1u);
        }
        ov::Tensor filler(input.get_element_type(), concrete_shape);
        std::memset(filler.data(), 0, filler.get_byte_size());
        request->set_tensor(input, ov::get_tensor_impl(filler));
    }

    const auto& encoder_partial_shape = encoder_port.get_partial_shape();
    ov::Shape encoder_shape;
    for (size_t i = 0; i < encoder_partial_shape.size(); ++i) {
        encoder_shape.push_back(
            encoder_partial_shape[i].is_static() ? static_cast<size_t>(encoder_partial_shape[i].get_length()) : 1u);
    }
    ov::Tensor encoder_hidden_states(ov::element::f32, encoder_shape);
    std::memset(encoder_hidden_states.data(), 0, encoder_hidden_states.get_byte_size());
    request->set_tensor(encoder_port, ov::get_tensor_impl(encoder_hidden_states));

    // Invalid: batch 2 instead of the required 1.
    ov::Tensor input_ids(ov::element::i64, ov::Shape{2, 4});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    request->set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));

    EXPECT_THROW(request->infer(), ov::Exception);
}

// EmbeddingInferRequest::infer_prefill()'s staging copies use input_ids's/attention_mask's raw
// element/byte counts directly, same as the generic LLM path - the batch dimension is never
// checked (only the sequence axis is, against max_prompt_size).
TEST_F(LLMInferRequestVariantSwitchTest, RejectsEmbeddingPrefillInputIdsWithBatchTwo) {
    VariantSwitchFactory factory;
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_embedding_decoder_test_model(),
                                                                 m_plugin,
                                                                 ov::AnyMap{{"NPUW_TEXT_EMBED", "YES"}},
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    const auto& inputs = request->get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();

    // Invalid: batch 2 instead of the required 1.
    ov::Tensor input_ids(ov::element::i64, ov::Shape{2, 2});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 2});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    request->set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
    request->set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));

    EXPECT_THROW(request->infer(), ov::Exception);
}

// attention_mask's length is caller-controlled and independent of input_ids's own (already
// bounded) prompt length - a mask longer than the compiled prefill port's capacity would
// otherwise write starting before m_attn_mask_in_tensor's allocation. In infer_whole_prefill()
// this is caught transitively via pad_position_ids() (position_ids is built from
// attention_mask's own shape there) ahead of the dedicated guard in infer_prefill() - this test
// exercises the scenario end-to-end rather than one specific check.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsEmbeddingPrefillOversizedAttentionMask) {
    VariantSwitchFactory factory;
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(
        ov::test::npuw::build_embedding_decoder_test_model(),
        m_plugin,
        ov::AnyMap{{"NPUW_TEXT_EMBED", "YES"}, {"NPUW_LLM_PREFILL_HINT", "STATIC"}},
        factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    const auto& inputs = request->get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);

    ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 2});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    // Oversized: exceeds the compiled prefill port's max_prompt_size capacity.
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, static_cast<size_t>(max_prompt_size) + 1u});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    request->set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
    request->set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));

    EXPECT_THROW(request->infer(), ov::Exception);
}

// The batch/rank guard above lived only inside infer_prefill() - WhisperInferRequest::infer()
// itself indexes input_ids's axis-1 extent directly to decide prefill vs. generate dispatch,
// so once a valid prefill has run (num_stored_tokens != 0), a [2, 1]-shaped input_ids is routed
// straight to infer_generate() without ever going through infer_prefill()'s check, and
// infer_generate()'s own copy_n(input_ids->get_size()) would write 2 elements into the
// compiled [1, 1] generate staging buffer.
TEST_F(LLMInferRequestVariantSwitchTest, RejectsWhisperGenerateInputIdsWithBatchTwo) {
    VariantSwitchFactory factory;
    ov::AnyMap props{{"NPUW_LLM", "YES"},
                     {"NPUW_DEVICES", "CPU"},
                     {"NPUW_WHISPER", "YES"},
                     {"NPUW_WHISPER_EOS_TOKEN", "42"}};
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_whisper_decoder_test_model(),
                                                                 m_plugin,
                                                                 props,
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    const auto& inputs = request->get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto encoder_port = ov::npuw::util::find_port_by_name(inputs, "encoder_hidden_states").value();

    for (const auto& input : inputs) {
        if (input == input_ids_port || input == encoder_port) {
            continue;
        }
        const auto& partial_shape = input.get_partial_shape();
        ov::Shape concrete_shape;
        for (size_t i = 0; i < partial_shape.size(); ++i) {
            concrete_shape.push_back(partial_shape[i].is_static() ? static_cast<size_t>(partial_shape[i].get_length())
                                                                  : 1u);
        }
        ov::Tensor filler(input.get_element_type(), concrete_shape);
        std::memset(filler.data(), 0, filler.get_byte_size());
        request->set_tensor(input, ov::get_tensor_impl(filler));
    }

    const auto& encoder_partial_shape = encoder_port.get_partial_shape();
    ov::Shape encoder_shape;
    for (size_t i = 0; i < encoder_partial_shape.size(); ++i) {
        encoder_shape.push_back(
            encoder_partial_shape[i].is_static() ? static_cast<size_t>(encoder_partial_shape[i].get_length()) : 1u);
    }
    ov::Tensor encoder_hidden_states(ov::element::f32, encoder_shape);
    std::memset(encoder_hidden_states.data(), 0, encoder_hidden_states.get_byte_size());
    request->set_tensor(encoder_port, ov::get_tensor_impl(encoder_hidden_states));

    // A valid batch-1 prefill first, so the request is past the prefill stage.
    {
        ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 4});
        std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
        request->set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        ASSERT_NO_THROW(request->infer());
    }

    // Invalid: a post-prefill single-token step with batch 2 instead of the required 1 -
    // input_ids->get_shape()[1] == 1 here, so the old prefill-only guard never ran at all.
    {
        ov::Tensor input_ids(ov::element::i64, ov::Shape{2, 1});
        std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
        request->set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
        EXPECT_THROW(request->infer(), ov::Exception);
    }
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsChunkedPrefillAttentionMaskShorterThanPrompt) {
    VariantSwitchFactory factory;
    auto compiled =
        create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "2"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest request(compiled);
    const auto& inputs = request.get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();
    auto position_ids_port = ov::npuw::util::find_port_by_name(inputs, "position_ids").value();

    ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 4});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 2});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    ov::Tensor position_ids(ov::element::i64, ov::Shape{1, 4});
    std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);
    request.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
    request.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
    request.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));

    EXPECT_THROW(request.infer(), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsEmbeddingAttentionMaskShorterThanPrompt) {
    VariantSwitchFactory factory;
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_embedding_decoder_test_model(),
                                                                 m_plugin,
                                                                 ov::AnyMap{{"NPUW_TEXT_EMBED", "YES"},
                                                                            {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                                                                            {"NPUW_LLM_PREFILL_CHUNK_SIZE", "2"}},
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    const auto& inputs = request->get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();

    ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 4});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 2});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    request->set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
    request->set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));

    EXPECT_THROW(request->infer(), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsWholePrefillTokenTypeIdsLargerThanCapacity) {
    VariantSwitchFactory factory;
    auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov::test::npuw::build_token_type_ids_test_model(),
                                                                 m_plugin,
                                                                 ov::AnyMap{{"NPUW_LLM_PREFILL_HINT", "STATIC"}},
                                                                 factory.make_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    const auto& inputs = request->get_inputs();
    auto embeds_port = ov::npuw::util::find_port_by_name(inputs, "inputs_embeds").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();
    auto position_ids_port = ov::npuw::util::find_port_by_name(inputs, "position_ids").value();
    auto token_type_ids_port = ov::npuw::util::find_port_by_name(inputs, "token_type_ids").value();

    const uint32_t max_prompt_size = LLMVariantSwitchTestAccess::max_prompt_size(compiled);
    ov::Tensor inputs_embeds(ov::element::f32, ov::Shape{1, 2, 64});
    std::memset(inputs_embeds.data(), 0, inputs_embeds.get_byte_size());
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 2});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    ov::Tensor position_ids(ov::element::i64, ov::Shape{1, 2});
    std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + position_ids.get_size(), 0);
    ov::Tensor token_type_ids(ov::element::i64, ov::Shape{1, static_cast<size_t>(max_prompt_size) + 1u});
    std::fill_n(token_type_ids.data<int64_t>(), token_type_ids.get_size(), 0);
    request->set_tensor(embeds_port, ov::get_tensor_impl(inputs_embeds));
    request->set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
    request->set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));
    request->set_tensor(token_type_ids_port, ov::get_tensor_impl(token_type_ids));

    EXPECT_THROW(request->infer(), ov::Exception);
}

TEST_F(LLMInferRequestVariantSwitchTest, RejectsEmptyPositionIdsBeforeStageDispatch) {
    VariantSwitchFactory factory;
    auto compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "STATIC"}}, factory);
    ASSERT_NE(compiled, nullptr);

    ov::npuw::LLMInferRequest request(compiled);
    const auto& inputs = request.get_inputs();
    auto input_ids_port = ov::npuw::util::find_port_by_name(inputs, "input_ids").value();
    auto attention_mask_port = ov::npuw::util::find_port_by_name(inputs, "attention_mask").value();
    auto position_ids_port = ov::npuw::util::find_port_by_name(inputs, "position_ids").value();

    ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 2});
    std::fill_n(input_ids.data<int64_t>(), input_ids.get_size(), 1);
    ov::Tensor attention_mask(ov::element::i64, ov::Shape{1, 2});
    std::fill_n(attention_mask.data<int64_t>(), attention_mask.get_size(), 1);
    ov::Tensor position_ids(ov::element::i64, ov::Shape{1, 0});
    request.set_tensor(input_ids_port, ov::get_tensor_impl(input_ids));
    request.set_tensor(attention_mask_port, ov::get_tensor_impl(attention_mask));
    request.set_tensor(position_ids_port, ov::get_tensor_impl(position_ids));

    EXPECT_THROW(request.infer(), ov::Exception);
}

}  // namespace
