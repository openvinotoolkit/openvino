// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/convert_kvcache_to_precision.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <cstring>
#include <regex>
#include <set>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "../util.hpp"
#include "infer_request_utils.hpp"
#include "llm_test_helpers.hpp"
#include "llm_infer_request.hpp"
#include "llm_pass_test_fixture.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"
#include "openvino/runtime/properties.hpp"
#include "whisper/prepare_whisper_model.hpp"

// --- Design note -------------------------------------------------------------------------
// The model builder creates KV cache state with ov::element::f32 (the default
// BaseModelConfig::precision).  ConvertKVCacheToPrecision is therefore doing *real*
// work on the test model: it lowers f32 past_key inputs and present outputs to
// the requested storage type (f16 by default, or whatever
// ov::hint::kv_cache_precision selects).
// -----------------------------------------------------------------------------------------

namespace {

using ov::test::npuw::RecordingFactory;

bool any_name_contains(const ov::Output<const ov::Node>& port, std::string_view needle) {
    for (const auto& name : port.get_names()) {
        if (name.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::optional<std::string> resolve_kv_input_name_for_test(const std::string& output_name,
                                                           const std::unordered_set<std::string>& input_names) {
    auto input_name = ov::npuw::util::present_to_past_key_values_name(output_name);
    if (input_names.find(input_name) != input_names.end()) {
        return input_name;
    }

    const auto marker = std::string(ov::npuw::util::constants::past_key_values);
    const auto marker_pos = input_name.find(marker);
    if (marker_pos == std::string::npos) {
        return std::nullopt;
    }

    auto canonical_name = input_name.substr(marker_pos);
    if (input_names.find(canonical_name) != input_names.end()) {
        return canonical_name;
    }

    return std::nullopt;
}

class TestableLLMCompiledModel : public ov::npuw::LLMCompiledModel {
public:
    using ov::npuw::LLMCompiledModel::LLMCompiledModel;

    ov::npuw::LLMCompiledModel::KVCacheDesc& kvcache_desc() {
        return m_kvcache_desc;
    }

    const ov::npuw::LLMCompiledModel::KVCacheDesc& kvcache_desc() const {
        return m_kvcache_desc;
    }

    bool use_chunk_prefill() const {
        return m_use_chunk_prefill;
    }

    uint64_t prefill_chunk_size() const {
        return m_prefill_chunk_size;
    }
};

class TestableLLMInferRequest final : public ov::npuw::LLMInferRequest {
public:
    explicit TestableLLMInferRequest(const std::shared_ptr<TestableLLMCompiledModel>& compiled_model)
        : ov::npuw::LLMInferRequest(compiled_model), m_testable_model(compiled_model) {}

    using ov::npuw::LLMInferRequest::copy_kvcache;
    using ov::npuw::LLMInferRequest::update_kvcache_for;
    using ov::npuw::LLMInferRequest::clear_chunk_prefill_kv_cache;

    const std::vector<std::string>& kvcache_past_names() const {
        return m_kvcache_past_names;
    }

    void prepare_non_chunked_copy() {
        auto& desc = m_testable_model->kvcache_desc();
        ASSERT_FALSE(m_testable_model->use_chunk_prefill());
        ASSERT_GT(desc.max_prompt_size, 0u);
        desc.num_stored_tokens = desc.max_prompt_size;
    }

    std::pair<ov::SoPtr<ov::ITensor>, ov::SoPtr<ov::ITensor>> make_non_chunked_copy_views(
        const std::string& output_name,
        const ov::SoPtr<ov::ITensor>& src_tensor,
        const ov::SoPtr<ov::ITensor>& dst_tensor) const {
        const auto& desc = m_testable_model->kvcache_desc();
        const auto is_value_tensor = output_name.find("value") != std::string::npos;
        const auto kv_dim = [&](bool v_transposed) {
            return (is_value_tensor && v_transposed) ? 3u : desc.dim;
        };

        const auto pre_kv_dim = kv_dim(desc.v_tensors_transposed_pre);
        const auto gen_kv_dim = kv_dim(desc.v_tensors_transposed_gen);

        auto src_view = ov::npuw::util::make_tensor_slice(src_tensor,
                                                          pre_kv_dim,
                                                          desc.max_prompt_size - desc.num_stored_tokens,
                                                          desc.max_prompt_size);
        auto dst_view = ov::npuw::util::make_tensor_slice(dst_tensor, gen_kv_dim, 0u, desc.num_stored_tokens);
        return {src_view, dst_view};
    }

    void prepare_chunked_copy(uint32_t num_stored_tokens, uint64_t tokens_in_present_chunk) {
        auto& desc = m_testable_model->kvcache_desc();
        ASSERT_TRUE(m_testable_model->use_chunk_prefill());
        ASSERT_GT(m_testable_model->prefill_chunk_size(), 0u);
        ASSERT_GT(desc.max_prompt_size, 0u);
        desc.num_stored_tokens = num_stored_tokens;
        m_tokens_in_present_chunk = tokens_in_present_chunk;
    }

    uint64_t prefill_chunk_size() const {
        return m_testable_model->prefill_chunk_size();
    }

    bool past_kv_bound() const {
        return m_past_kv_bound;
    }

    // The unit-test harness has no NPU core, so the temp buffer allocated by the chunked
    // copy_kvcache() backup path (m_past_kv_bound) must live on CPU.
    void use_cpu_pre_alloc() {
        m_pre_alloc_device = "CPU";
    }

    // Returns {pre_kv_dim, gen_kv_dim} used by copy_kvcache() for the given output name.
    std::pair<uint32_t, uint32_t> kv_dims(const std::string& output_name) const {
        const auto& desc = m_testable_model->kvcache_desc();
        const auto is_value_tensor = output_name.find("value") != std::string::npos;
        const auto is_quant_aux_tensor = output_name.find("/scale") != std::string::npos ||
                                         output_name.find("/zp") != std::string::npos;
        if (is_value_tensor && is_quant_aux_tensor) {
            // Mirror the runtime shape-based detection: embedding is collapsed to 1 by DQ.
            const auto input_name =
                std::regex_replace(output_name, std::regex("present"), "past_key_values");
            auto detect = [&](bool v_trans) -> uint32_t {
                if (m_kvcache_in_ports.count(input_name)) {
                    const auto& sh =
                        m_kvcache_request->get_tensor(m_kvcache_in_ports.at(input_name))->get_shape();
                    if (sh.size() == 4u && sh[3] == 1u && sh[2] > 1u) return 2u;
                    if (sh.size() == 4u && sh[2] == 1u && sh[3] > 1u) return 3u;
                }
                return v_trans ? 3u : desc.dim;
            };
            return {detect(desc.v_tensors_transposed_pre), detect(desc.v_tensors_transposed_gen)};
        }
        const auto kv_dim = [&](bool v_transposed) {
            return (is_value_tensor && v_transposed) ? 3u : desc.dim;
        };
        return {kv_dim(desc.v_tensors_transposed_pre), kv_dim(desc.v_tensors_transposed_gen)};
    }

    const ov::npuw::LLMInferBaseRequest::PortsMap& prefill_in_ports() const {
        return m_prefill_in_ports;
    }

    const ov::npuw::LLMInferBaseRequest::PortsMap& prefill_out_ports() const {
        return m_prefill_out_ports;
    }

    const ov::npuw::LLMInferBaseRequest::PortsMap& kvcache_in_ports() const {
        return m_kvcache_in_ports;
    }

    const ov::npuw::LLMInferBaseRequest::PortsMap& kvcache_out_ports() const {
        return m_kvcache_out_ports;
    }

    std::shared_ptr<ov::IAsyncInferRequest> prefill_request() const {
        return m_prefill_request;
    }

    std::shared_ptr<ov::IAsyncInferRequest> kvcache_request() const {
        return m_kvcache_request;
    }

private:
    std::shared_ptr<TestableLLMCompiledModel> m_testable_model;
};

bool is_kv_name(std::string_view name) {
    return ov::npuw::util::isKVCacheName(std::string(name));
}

ov::Tensor slice_to_host(const ov::SoPtr<ov::ITensor>& view) {
    ov::Tensor host(view->get_element_type(), view->get_shape());
    view->copy_to(ov::get_tensor_impl(host)._ptr);
    return host;
}

bool is_aux_kv_name(const std::string& name) {
    return name.find("scale") != std::string::npos || name.find("zp") != std::string::npos;
}

const std::map<ov::element::Type, std::map<std::string, ov::element::Type>>& precision_key_input_matrix() {
    static const std::map<ov::element::Type, std::map<std::string, ov::element::Type>> matrix = {
        {ov::element::u8, {{"value", ov::element::u8}, {"scale", ov::element::f32}, {"zero_point", ov::element::u8}}},
        {ov::element::i8, {{"value", ov::element::i8}, {"scale", ov::element::f32}, {"zero_point", ov::element::i8}}}};
    return matrix;
}

const std::map<ov::element::Type, std::map<std::string, ov::element::Type>>& precision_key_output_matrix() {
    static const std::map<ov::element::Type, std::map<std::string, ov::element::Type>> matrix = {
        {ov::element::u8, {{"value", ov::element::u8}, {"scale", ov::element::f32}, {"zero_point", ov::element::u8}}},
        {ov::element::i8, {{"value", ov::element::i8}, {"scale", ov::element::f32}, {"zero_point", ov::element::i8}}}};
    return matrix;
}

const std::map<ov::element::Type, std::map<std::string, ov::element::Type>>& precision_value_matrix() {
    static const std::map<ov::element::Type, std::map<std::string, ov::element::Type>> matrix = {
        {ov::element::u8, {{"value", ov::element::i8}, {"scale", ov::element::f32}}},
        {ov::element::i8, {{"value", ov::element::i8}, {"scale", ov::element::f32}}}};
    return matrix;
}

bool is_quantized_kv_type(const ov::element::Type kv_type) {
    return precision_key_input_matrix().count(kv_type) > 0;
}

bool is_fp8_kv_type(const ov::element::Type kv_type) {
    return kv_type == ov::element::f8e4m3 || kv_type == ov::element::f8e5m2 || kv_type == ov::element::f8e8m0;
}

ov::AnyMap make_kv_precision_props(const ov::element::Type kv_type) {
    ov::AnyMap props = {{ov::hint::kv_cache_precision.name(), kv_type}};
    if (is_fp8_kv_type(kv_type)) {
        props["NPUW_LLM_OPTIMIZE_FP8"] = "YES";
    }
    return props;
}

void expect_kv_cache_input_types(const std::shared_ptr<ov::Model>& model,
                                 const ov::element::Type kv_type,
                                 const bool ignore_quant_aux_ports = false,
                                 const bool asymmetric_key = false) {
    // Key cache: symmetric by default -> value tensor + scale (f32); asymmetric_key adds zero_point.
    // A u8 key is always asymmetric (there is no symmetric u8 decomposition).
    // Value cache: symmetric quantization -> value tensor (i4) + scale (f32), no zero_point.
    const bool is_quantized = is_quantized_kv_type(kv_type);
    const bool key_has_zp = asymmetric_key || kv_type == ov::element::u8;

    const std::string past_key_scale_name =
        std::string("/") + ov::npuw::util::constants::past_key_values + "/key/scale";
    const std::string past_key_zp_name =
        std::string("/") + ov::npuw::util::constants::past_key_values + "/key/zp";
    const std::string past_value_scale_name =
        std::string("/") + ov::npuw::util::constants::past_key_values + "/value/scale";
    const std::string past_value_zp_name =
        std::string("/") + ov::npuw::util::constants::past_key_values + "/value/zp";
    const std::string past_key_label = std::string(ov::npuw::util::constants::past_key_values) + ".<N>.key";
    const std::string past_value_label = std::string(ov::npuw::util::constants::past_key_values) + ".<N>.value";

    bool found_key_cache_input = false;
    bool found_value_cache_input = false;
    bool found_key_scale_input = false;
    bool found_key_zp_input = false;
    bool found_value_scale_input = false;
    bool found_value_zp_input = false;

    for (const auto& input : model->inputs()) {
        if (ignore_quant_aux_ports &&
            (any_name_contains(input, "/scale") || any_name_contains(input, "/zp"))) {
            continue;
        }

        // Check if any name on this input matches past_key_values pattern
        bool is_past_key = false;
        bool is_past_value = false;
        for (const auto& name : input.get_names()) {
            if (!is_past_key && ov::npuw::util::isPastKeyValuesKey(name).has_value()) {
                is_past_key = true;
            }
            if (!is_past_value && ov::npuw::util::isPastKeyValuesValue(name).has_value()) {
                is_past_value = true;
            }
        }

        if (is_past_key) {
            found_key_cache_input = true;
            const auto expected = is_quantized ? precision_key_input_matrix().at(kv_type).at("value") : kv_type;
            EXPECT_EQ(input.get_element_type(), expected)
                << past_key_label << " input must have type " << expected;
        }

        if (is_past_value) {
            found_value_cache_input = true;
            const auto expected = is_quantized ? precision_value_matrix().at(kv_type).at("value") : kv_type;
            EXPECT_EQ(input.get_element_type(), expected)
                << past_value_label << " input must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(input, past_key_scale_name)) {
            found_key_scale_input = true;
            const auto expected = precision_key_input_matrix().at(kv_type).at("scale");
            EXPECT_EQ(input.get_element_type(), expected) << "past_key scale input must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(input, past_key_zp_name)) {
            found_key_zp_input = true;
            const auto expected = precision_key_input_matrix().at(kv_type).at("zero_point");
            EXPECT_EQ(input.get_element_type(), expected) << "past_key zero-point input must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(input, past_value_scale_name)) {
            found_value_scale_input = true;
            const auto expected = precision_value_matrix().at(kv_type).at("scale");
            EXPECT_EQ(input.get_element_type(), expected) << "past_value scale input must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(input, past_value_zp_name)) {
            found_value_zp_input = true;
        }
    }

    EXPECT_TRUE(found_key_cache_input) << "No " << past_key_label << " input found in model";
    EXPECT_TRUE(found_value_cache_input) << "No " << past_value_label << " input found in model";

    if (ignore_quant_aux_ports) {
        return;
    }

    if (is_quantized) {
        EXPECT_TRUE(found_key_scale_input) << "Quantized KV key-cache must expose scale input";
        EXPECT_EQ(found_key_zp_input, key_has_zp)
            << "Quantized KV key-cache zero-point input presence must match key quantization type";
        EXPECT_TRUE(found_value_scale_input) << "Symmetric quantized KV value-cache must expose scale input";
        EXPECT_FALSE(found_value_zp_input) << "Symmetric quantized KV value-cache must not expose zero-point input";
    } else if (!is_quantized) {
        EXPECT_FALSE(found_key_scale_input) << "Non-quantized KV-cache must not expose key scale input";
        EXPECT_FALSE(found_key_zp_input) << "Non-quantized KV-cache must not expose key zero-point input";
        EXPECT_FALSE(found_value_scale_input) << "Non-quantized KV-cache must not expose value scale input";
        EXPECT_FALSE(found_value_zp_input) << "Non-quantized KV-cache must not expose value zero-point input";
    }
}

void expect_kv_cache_present_output_types(const std::shared_ptr<ov::Model>& model,
                                          const ov::element::Type kv_type,
                                          const bool ignore_quant_aux_ports = false) {
    const bool is_quantized = is_quantized_kv_type(kv_type);

    const std::string present_key_scale_name =
        std::string("/") + ov::npuw::util::constants::present + "/key/scale";
    const std::string present_key_zp_name =
        std::string("/") + ov::npuw::util::constants::present + "/key/zp";
    const std::string present_value_scale_name =
        std::string("/") + ov::npuw::util::constants::present + "/value/scale";
    const std::string present_value_zp_name =
        std::string("/") + ov::npuw::util::constants::present + "/value/zp";
    const std::string present_key_label = std::string(ov::npuw::util::constants::present) + ".<N>.key";
    const std::string present_value_label = std::string(ov::npuw::util::constants::present) + ".<N>.value";

    bool found_present_key = false;
    bool found_present_value = false;
    bool found_present_key_scale = false;
    bool found_present_key_zp = false;
    bool found_present_value_scale = false;
    bool found_present_value_zp = false;

    for (const auto& output : model->outputs()) {
        if (ignore_quant_aux_ports &&
            (any_name_contains(output, "/scale") || any_name_contains(output, "/zp"))) {
            continue;
        }

        // Check if any name on this output matches present pattern
        bool is_present_key = false;
        bool is_present_value = false;
        for (const auto& name : output.get_names()) {
            if (!is_present_key && ov::npuw::util::isPresentKeyValuesKey(name).has_value()) {
                is_present_key = true;
            }
            if (!is_present_value && ov::npuw::util::isPresentKeyValuesValue(name).has_value()) {
                is_present_value = true;
            }
        }

        if (is_present_key) {
            found_present_key = true;
            const auto expected = is_quantized ? precision_key_output_matrix().at(kv_type).at("value") : kv_type;
            EXPECT_EQ(output.get_element_type(), expected)
                << present_key_label << " output must have type " << expected;
        }

        if (is_present_value) {
            found_present_value = true;
            const auto expected = is_quantized ? precision_value_matrix().at(kv_type).at("value") : kv_type;
            EXPECT_EQ(output.get_element_type(), expected)
                << present_value_label << " output must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(output, present_key_scale_name)) {
            found_present_key_scale = true;
            const auto expected = precision_key_output_matrix().at(kv_type).at("scale");
            EXPECT_EQ(output.get_element_type(), expected) << "present key scale output must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(output, present_key_zp_name)) {
            found_present_key_zp = true;
            const auto expected = precision_key_output_matrix().at(kv_type).at("zero_point");
            EXPECT_EQ(output.get_element_type(), expected)
                << "present key zero-point output must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(output, present_value_scale_name)) {
            found_present_value_scale = true;
            const auto expected = precision_value_matrix().at(kv_type).at("scale");
            EXPECT_EQ(output.get_element_type(), expected) << "present value scale output must have type " << expected;
        }

        if (!ignore_quant_aux_ports && any_name_contains(output, present_value_zp_name)) {
            found_present_value_zp = true;
        }
    }

    EXPECT_TRUE(found_present_key) << "No " << present_key_label << " output found in model";
    EXPECT_TRUE(found_present_value) << "No " << present_value_label << " output found in model";

    if (ignore_quant_aux_ports) {
        return;
    }

    if (is_quantized) {
        // The default key is symmetric, except for u8 which is always asymmetric.
        const bool key_has_zp = kv_type == ov::element::u8;
        EXPECT_TRUE(found_present_key_scale) << "Quantized KV key-cache must expose present scale output";
        EXPECT_EQ(found_present_key_zp, key_has_zp)
            << "Quantized KV key-cache present zero-point output presence must match key quantization type";
        EXPECT_TRUE(found_present_value_scale) << "Symmetric quantized KV value-cache must expose present scale output";
        EXPECT_FALSE(found_present_value_zp)
            << "Symmetric quantized KV value-cache must not expose present zero-point output";
    } else if (!is_quantized) {
        EXPECT_FALSE(found_present_key_scale) << "Non-quantized KV-cache must not expose present key scale output";
        EXPECT_FALSE(found_present_key_zp) << "Non-quantized KV-cache must not expose present key zero-point output";
        EXPECT_FALSE(found_present_value_scale) << "Non-quantized KV-cache must not expose present value scale output";
        EXPECT_FALSE(found_present_value_zp)
            << "Non-quantized KV-cache must not expose present value zero-point output";
    }
}

// --- Parametrized fixture -------------------------------------------------------------------------
// Parametrized over ov::element::Type so that f16, f8e4m3, f8e5m2, i8, and u8 are each
// exercised in exactly the same test bodies.

class ConvertKVCacheHintPrecisionTest : public ov::test::npuw::LLMPassTestFixture,
                                        public ::testing::WithParamInterface<ov::element::Type> {};

INSTANTIATE_TEST_SUITE_P(
    KVCachePrecisions,
    ConvertKVCacheHintPrecisionTest,
    ::testing::Values(ov::element::f16, ov::element::f8e4m3, ov::element::f8e5m2, ov::element::i8, ov::element::u8),
    [](const ::testing::TestParamInfo<ov::element::Type>& info) -> std::string {
        std::ostringstream ss;
        ss << info.param;
        return ss.str();
    });

// past_key inputs of the generate model have the requested precision.
TEST_P(ConvertKVCacheHintPrecisionTest, GenerateModelPastKeyInputsHaveExpectedPrecision) {
    const auto kv_type = GetParam();
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(make_kv_precision_props(kv_type), recorder));
    ASSERT_NE(compiled, nullptr);
    const auto& generate = require_sub_model_containing(recorder, "_kv");

    expect_kv_cache_input_types(generate.model, kv_type);
}

// present outputs of the generate model have the requested precision.
TEST_P(ConvertKVCacheHintPrecisionTest, GenerateModelPresentOutputsHaveExpectedPrecision) {
    const auto kv_type = GetParam();
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(make_kv_precision_props(kv_type), recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& generate = require_sub_model_containing(recorder, "_kv");

    expect_kv_cache_present_output_types(generate.model, kv_type);
}

// update_kvcache/copy_kvcache map output names to past-key input names. This must
// also work for quantized aux outputs (scale/zero-point) when graph rewrites add
// prefixes (e.g. DynamicDequantize/.../present...).
TEST_P(ConvertKVCacheHintPrecisionTest, GenerateModelKvOutputsResolveToPastInputsForKvUpdate) {
    const auto kv_type = GetParam();
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(make_kv_precision_props(kv_type), recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& generate = require_sub_model_containing(recorder, "_kv");

    std::unordered_set<std::string> input_names;
    for (const auto& input : generate.model->inputs()) {
        input_names.insert(input.get_any_name());
    }

    bool checked_any_kv_output = false;
    for (const auto& output : generate.model->outputs()) {
        const auto& output_name = output.get_any_name();
        const bool is_kv_output = ov::npuw::util::isKVCacheName(output_name);
        if (!is_kv_output) {
            continue;
        }

        checked_any_kv_output = true;
        const auto resolved_input = resolve_kv_input_name_for_test(output_name, input_names);
        ASSERT_TRUE(resolved_input.has_value())
            << "No matching past-key input for KV output name used by update flow: " << output_name;
    }
    ASSERT_TRUE(checked_any_kv_output) << "No KV-related outputs found in generate model";
}

// present outputs of the prefill model have the requested precision.
TEST_P(ConvertKVCacheHintPrecisionTest, PrefillModelPresentOutputsHaveExpectedPrecision) {
    const auto kv_type = GetParam();
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(make_kv_precision_props(kv_type), recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_sub_model(recorder, "_prefill");

    expect_kv_cache_present_output_types(prefill.model, kv_type);
}

// Whisper decoder_with_past model uses names like:
//   past_key_values.<idx>.decoder.key / present.<idx>.decoder.key
//   past_key_values.<idx>.encoder.key / present.<idx>.encoder.key
// Ensure KV-cache precision conversion handles those variants too.
TEST_P(ConvertKVCacheHintPrecisionTest, WhisperKVCacheModelPastKeyInputsHaveExpectedPrecision) {
    const auto kv_type = GetParam();
    auto model = ov::test::npuw::build_whisper_decoder_test_model();
    ov::pass::StatefulToStateless().run_on_model(model);
    model = model->clone();
    ASSERT_TRUE(ov::npuw::util::PrepareWhisperKVCacheModel().run_on_model(model));
    ASSERT_TRUE(ov::npuw::ConvertKVCacheToPrecision(kv_type).run_on_model(model));

    expect_kv_cache_input_types(model, kv_type, true);
}

TEST_P(ConvertKVCacheHintPrecisionTest, WhisperKVCacheModelPresentOutputsHaveExpectedPrecision) {
    const auto kv_type = GetParam();
    auto model = ov::test::npuw::build_whisper_decoder_test_model();
    ov::pass::StatefulToStateless().run_on_model(model);
    model = model->clone();
    ASSERT_TRUE(ov::npuw::util::PrepareWhisperKVCacheModel().run_on_model(model));
    ASSERT_TRUE(ov::npuw::ConvertKVCacheToPrecision(kv_type).run_on_model(model));

    expect_kv_cache_present_output_types(model, kv_type, true);
}

// --- Non-parametric tests -------------------------------------------------------------------------

class ConvertKVCacheToPrecisionPassTest : public ov::test::npuw::LLMPassTestFixture {
protected:
    std::shared_ptr<TestableLLMCompiledModel> create_testable_model(const ov::AnyMap& extra_props,
                                                                    RecordingFactory& recorder) const {
        auto props = base_props();
        merge_props(props, extra_props);
        std::unique_ptr<TestableLLMCompiledModel> model(new TestableLLMCompiledModel(
            ov::test::npuw::build_llm_test_model(), m_plugin, props, recorder.make_factory()));
        return std::shared_ptr<TestableLLMCompiledModel>(model.release());
    }
};

// NPUW_LLM_OPTIMIZE_FP8: model with two consecutive FakeConvert nodes per K/V path.
// optimize_kv_cache_storage detects the FakeConvert destination type and sets KV storage to FP8.
// Uses non chunked prefill so the pipeline also tests the RedirectNewKvToOutput path (no down-up-proj needed).
TEST_F(ConvertKVCacheToPrecisionPassTest, OptimizeFp8ConsecutiveFakeConvertsKvCacheToFp8) {
    for (const auto fp8_type : {ov::element::f8e4m3, ov::element::f8e5m2}) {
        SCOPED_TRACE(std::string("optimize_fp8 type=") + fp8_type.get_type_name());

        RecordingFactory recorder;
        auto model = ov::test::npuw::build_llm_test_model_with_kv_fake_convert(fp8_type);
        std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
        try {
            compiled = create_compiled_model(model,
                                             {{"NPUW_LLM_OPTIMIZE_FP8", "YES"},
                                              {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                                              {"NPUW_LLM_PREFILL_CHUNK_SIZE", "32"}},
                                             recorder);
        } catch (const std::exception& ex) {
            FAIL() << "create_compiled_model failed with exception: " << ex.what();
        } catch (...) {
            FAIL() << "create_compiled_model failed with a non-std exception";
        }
        ASSERT_NE(compiled, nullptr);

        const auto& generate = require_sub_model_containing(recorder, "_kv");
        const auto& prefill = require_sub_model(recorder, "_prefill");

        expect_kv_cache_input_types(generate.model, fp8_type);
        expect_kv_cache_present_output_types(generate.model, fp8_type);
        expect_kv_cache_present_output_types(prefill.model, fp8_type);
    }
}

// NPUW_LLM_OPTIMIZE_FP8 should leave KV cache in f16 when the model has no suitable FakeConvert pattern.
TEST_F(ConvertKVCacheToPrecisionPassTest, OptimizeFp8WithPlainModelKeepsF16KvCache) {
    RecordingFactory recorder;
    ASSERT_NO_THROW(create_compiled_model({{"NPUW_LLM_OPTIMIZE_FP8", "YES"}}, recorder));

    const auto& generate = require_sub_model_containing(recorder, "_kv");
    const auto& prefill = require_sub_model(recorder, "_prefill");

    expect_kv_cache_input_types(generate.model, ov::element::f16);
    expect_kv_cache_present_output_types(generate.model, ov::element::f16);
    expect_kv_cache_present_output_types(prefill.model, ov::element::f16);
}

// Chunked-prefill: past_key inputs of the prefill model are converted to f16.
TEST_F(ConvertKVCacheToPrecisionPassTest, ChunkedPrefillModelPastKeyInputsAreF16) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(
        compiled = create_compiled_model({{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "32"}},
                                         recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_sub_model(recorder, "_prefill");

    EXPECT_TRUE(all_inputs_with_name_have_type(prefill.model, "past_key", ov::element::f16))
        << "past_key inputs in chunked prefill must be f16 after ConvertKVCacheToPrecision";
}

// Non-KV inputs (input_ids) must not be touched by ConvertKVCacheToPrecision.
TEST_F(ConvertKVCacheToPrecisionPassTest, NonKVInputsAreNotConverted) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model({}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& generate = require_sub_model_containing(recorder, "_kv");

    EXPECT_TRUE(no_inputs_with_name_have_type(generate.model, "input_ids", ov::element::f16))
        << "input_ids must NOT be f16 -- ConvertKVCacheToPrecision must not touch it";
}

TEST_F(ConvertKVCacheToPrecisionPassTest, CopyKvCacheSimpleSmoke) {
    RecordingFactory recorder;
    auto compiled = create_testable_model(make_kv_precision_props(ov::element::i8), recorder);
    ASSERT_NE(compiled, nullptr);
    ASSERT_GT(compiled->kvcache_desc().max_prompt_size, 0u) << "model kvcache_desc not initialized after construction";
    TestableLLMInferRequest request(compiled);
    request.prepare_non_chunked_copy();
    ASSERT_NO_THROW(request.copy_kvcache());
}

TEST_F(ConvertKVCacheToPrecisionPassTest, CopyKvCacheWithPyramidAttentionUsesPyramidKvNames) {
    RecordingFactory recorder;
    auto props = make_kv_precision_props(ov::element::i8);
    props["NPUW_LLM_PREFILL_ATTENTION_HINT"] = "PYRAMID";
    props["NPUW_LLM_GENERATE_ATTENTION_HINT"] = "PYRAMID";
    auto compiled = create_testable_model(props, recorder);
    ASSERT_NE(compiled, nullptr);

    TestableLLMInferRequest request(compiled);
    request.prepare_non_chunked_copy();

    ASSERT_FALSE(request.kvcache_past_names().empty());
    bool found_key_name = false;
    bool found_value_name = false;
    for (const auto& name : request.kvcache_past_names()) {
        EXPECT_TRUE(is_kv_name(name)) << "Unexpected Pyramid KV-cache input name: " << name;
        EXPECT_NE(name.find("past_key_values"), std::string::npos)
            << "Pyramid KV-cache input is missing the past_key_values marker: " << name;
        found_key_name |= name.find(".key") != std::string::npos;
        found_value_name |= name.find(".value") != std::string::npos;
    }
    EXPECT_TRUE(found_key_name) << "Pyramid KV-cache key input name was not discovered";
    EXPECT_TRUE(found_value_name) << "Pyramid KV-cache value input name was not discovered";

    ASSERT_NO_THROW(request.copy_kvcache());
}

// Regression for kv-cache runtime copy path: execute real copy_kvcache() and verify
// that all KV outputs (including quantized aux tensors) are copied to matching past inputs.
TEST_F(ConvertKVCacheToPrecisionPassTest, CopyKvCacheCopiesQuantizedAuxTensorsByNameMapping) {
    RecordingFactory recorder;
    auto compiled = create_testable_model(make_kv_precision_props(ov::element::i8), recorder);
    ASSERT_NE(compiled, nullptr);
    TestableLLMInferRequest request(compiled);
    request.prepare_non_chunked_copy();

    std::unordered_set<std::string> input_names;
    for (const auto& [name, _] : request.kvcache_in_ports()) {
        input_names.insert(name);
    }
    struct CopyPair {
        std::string output_name;
        std::string input_name;
    };
    std::vector<CopyPair> copied_pairs;

    uint8_t pattern_seed = 7u;
    for (const auto& [output_name, _] : request.kvcache_out_ports()) {
        if (!is_kv_name(output_name)) {
            continue;
        }
        const auto resolved_input = resolve_kv_input_name_for_test(output_name, input_names);
        ASSERT_TRUE(resolved_input.has_value())
            << "No past KV input mapped for output: " << output_name;

        const auto& prefill_out_port = request.prefill_out_ports().at(output_name);
        auto src_tensor = request.prefill_request()->get_tensor(prefill_out_port);
        auto dst_tensor = request.kvcache_request()->get_tensor(request.kvcache_in_ports().at(resolved_input.value()));

        if (src_tensor->get_byte_size() == 0 || dst_tensor->get_byte_size() == 0) {
            continue;
        }

        ov::Tensor src_host(src_tensor->get_element_type(), src_tensor->get_shape());
        ov::Tensor dst_host(dst_tensor->get_element_type(), dst_tensor->get_shape());
        std::memset(src_host.data(), pattern_seed, src_host.get_byte_size());
        std::memset(dst_host.data(), static_cast<int>(pattern_seed + 1), dst_host.get_byte_size());
        ov::get_tensor_impl(src_host)->copy_to(src_tensor._ptr);
        ov::get_tensor_impl(dst_host)->copy_to(dst_tensor._ptr);
        pattern_seed = static_cast<uint8_t>(pattern_seed + 13);
        copied_pairs.push_back({output_name, resolved_input.value()});
    }

    ASSERT_FALSE(copied_pairs.empty()) << "No KV output/input pairs found for copy_kvcache test";

    ASSERT_NO_THROW(request.copy_kvcache());

    for (const auto& pair : copied_pairs) {
        auto src_tensor = request.prefill_request()->get_tensor(request.prefill_out_ports().at(pair.output_name));
        auto dst_tensor = request.kvcache_request()->get_tensor(request.kvcache_in_ports().at(pair.input_name));
        auto [src_view, dst_view] = request.make_non_chunked_copy_views(pair.output_name, src_tensor, dst_tensor);

        ASSERT_EQ(src_view->get_byte_size(), dst_view->get_byte_size())
            << "Byte-size mismatch for output/input pair: " << pair.output_name << " -> " << pair.input_name;

        ov::Tensor src_host(src_view->get_element_type(), src_view->get_shape());
        ov::Tensor dst_host(dst_view->get_element_type(), dst_view->get_shape());
        src_view->copy_to(ov::get_tensor_impl(src_host)._ptr);
        dst_view->copy_to(ov::get_tensor_impl(dst_host)._ptr);

        EXPECT_EQ(std::memcmp(src_host.data(), dst_host.data(), src_host.get_byte_size()), 0)
            << "copy_kvcache did not copy bytes for pair: " << pair.output_name << " -> " << pair.input_name;
    }
}

TEST_F(ConvertKVCacheToPrecisionPassTest, CopyKvCacheUsesSequenceDimensionForValueAuxRoi) {
    RecordingFactory recorder;
    auto compiled = create_testable_model(make_kv_precision_props(ov::element::i8), recorder);
    ASSERT_NE(compiled, nullptr);
    TestableLLMInferRequest request(compiled);
    request.prepare_non_chunked_copy();

    bool found_value_aux = false;
    for (const auto& [output_name, output_port] : request.prefill_out_ports()) {
        if (output_name.find("/present/value/scale") == std::string::npos &&
            output_name.find("/present/value/zp") == std::string::npos) {
            continue;
        }

        const auto& tensor = request.prefill_request()->get_tensor(output_port);
        ASSERT_EQ(tensor->get_shape().size(), 4u);
        ASSERT_EQ(tensor->get_shape()[2], 1u);
        ASSERT_GE(tensor->get_shape()[3], compiled->kvcache_desc().max_prompt_size);

        const auto [pre_kv_dim, gen_kv_dim] = request.kv_dims(output_name);
        EXPECT_EQ(pre_kv_dim, 3u);
        EXPECT_EQ(gen_kv_dim, 3u);
        found_value_aux = true;
        break;
    }

    ASSERT_TRUE(found_value_aux) << "No quantized value scale/zp output with [B,H,1,S] layout found";
    ASSERT_NO_THROW(request.copy_kvcache());
}

// Chunked-prefill counterpart of the test above. Exercises the two-part chunked copy_kvcache()
// path (past chunks + last present chunk, incl. the m_past_kv_bound backup) for quantized aux
// tensors (scale/zero-point), verifying that every KV output is mapped to its past input by name.
TEST_F(ConvertKVCacheToPrecisionPassTest, ChunkedCopyKvCacheCopiesQuantizedAuxTensorsByNameMapping) {
    RecordingFactory recorder;
    ov::AnyMap props = make_kv_precision_props(ov::element::i8);
    props["NPUW_LLM_PREFILL_HINT"] = "DYNAMIC";
    props["NPUW_LLM_PREFILL_CHUNK_SIZE"] = "32";
    auto compiled = create_testable_model(props, recorder);
    ASSERT_NE(compiled, nullptr);
    ASSERT_TRUE(compiled->use_chunk_prefill());

    TestableLLMInferRequest request(compiled);
    // No NPU core in the unit-test harness; keep the chunked backup buffer on CPU.
    request.use_cpu_pre_alloc();

    const auto chunk_size = static_cast<uint32_t>(request.prefill_chunk_size());
    ASSERT_GT(chunk_size, 0u);
    const auto max_prompt = compiled->kvcache_desc().max_prompt_size;
    ASSERT_GT(max_prompt, 1u);

    // Model the tail of a chunked prefill: the last chunk holds a single token, and at least
    // one full prior chunk already sits in the past buffer (tokens_in_past > 0 exercises part 1).
    const uint32_t tokens_in_present = 1u;
    const uint32_t tokens_in_past = std::min(chunk_size, max_prompt - tokens_in_present);
    ASSERT_GT(tokens_in_past, 0u);
    const uint32_t num_stored = tokens_in_past + tokens_in_present;
    request.prepare_chunked_copy(num_stored, tokens_in_present);

    std::unordered_set<std::string> input_names;
    for (const auto& [name, _] : request.kvcache_in_ports()) {
        input_names.insert(name);
    }

    auto to_host = [](const ov::SoPtr<ov::ITensor>& view) {
        ov::Tensor host(view->get_element_type(), view->get_shape());
        view->copy_to(ov::get_tensor_impl(host)._ptr);
        return host;
    };

    struct ChunkPair {
        std::string output_name;
        std::string input_name;
        ov::Tensor expected_past;     // prefill past [0, tokens_in_past)  -> gen past head
        ov::Tensor expected_present;  // prefill present [C - M, C)        -> gen past tail
    };
    std::vector<ChunkPair> pairs;

    uint8_t pattern_seed = 11u;
    for (const auto& [output_name, _] : request.kvcache_out_ports()) {
        if (!is_kv_name(output_name)) {
            continue;
        }
        const auto resolved_input = resolve_kv_input_name_for_test(output_name, input_names);
        ASSERT_TRUE(resolved_input.has_value()) << "No past KV input mapped for output: " << output_name;
        const auto& input_name = resolved_input.value();
        if (request.prefill_in_ports().find(input_name) == request.prefill_in_ports().end()) {
            continue;
        }

        auto present_tensor = request.prefill_request()->get_tensor(request.prefill_out_ports().at(output_name));
        auto gen_past_tensor = request.kvcache_request()->get_tensor(request.kvcache_in_ports().at(input_name));
        auto prefill_past_tensor = request.prefill_request()->get_tensor(request.prefill_in_ports().at(input_name));
        if (present_tensor->get_byte_size() == 0 || gen_past_tensor->get_byte_size() == 0) {
            continue;
        }

        const auto [pre_kv_dim, gen_kv_dim] = request.kv_dims(output_name);

        // Distinct patterns: A fills gen past (and, when m_past_kv_bound, the aliased prefill past),
        // B fills prefill present, so the part-2 assertion below can't pass by coincidence.
        ov::Tensor gen_fill(gen_past_tensor->get_element_type(), gen_past_tensor->get_shape());
        std::memset(gen_fill.data(), pattern_seed, gen_fill.get_byte_size());
        ov::get_tensor_impl(gen_fill)->copy_to(gen_past_tensor._ptr);

        ov::Tensor present_fill(present_tensor->get_element_type(), present_tensor->get_shape());
        std::memset(present_fill.data(), static_cast<int>(pattern_seed + 5), present_fill.get_byte_size());
        ov::get_tensor_impl(present_fill)->copy_to(present_tensor._ptr);
        pattern_seed = static_cast<uint8_t>(pattern_seed + 13);

        auto past_src = ov::npuw::util::make_tensor_slice(prefill_past_tensor, pre_kv_dim, 0u, tokens_in_past);
        auto present_src =
            ov::npuw::util::make_tensor_slice(present_tensor, pre_kv_dim, chunk_size - tokens_in_present, chunk_size);
        pairs.push_back({output_name, input_name, to_host(past_src), to_host(present_src)});
    }

    ASSERT_FALSE(pairs.empty()) << "No KV output/input pairs found for chunked copy_kvcache test";

    ASSERT_NO_THROW(request.copy_kvcache());

    for (const auto& pair : pairs) {
        auto gen_past_tensor = request.kvcache_request()->get_tensor(request.kvcache_in_ports().at(pair.input_name));
        const auto gen_kv_dim = request.kv_dims(pair.output_name).second;
        auto past_dst = ov::npuw::util::make_tensor_slice(gen_past_tensor, gen_kv_dim, 0u, tokens_in_past);
        auto present_dst =
            ov::npuw::util::make_tensor_slice(gen_past_tensor, gen_kv_dim, tokens_in_past, num_stored);

        ov::Tensor past_host(past_dst->get_element_type(), past_dst->get_shape());
        ov::Tensor present_host(present_dst->get_element_type(), present_dst->get_shape());
        past_dst->copy_to(ov::get_tensor_impl(past_host)._ptr);
        present_dst->copy_to(ov::get_tensor_impl(present_host)._ptr);

        ASSERT_EQ(past_host.get_byte_size(), pair.expected_past.get_byte_size())
            << "Past-chunk byte-size mismatch for pair: " << pair.output_name << " -> " << pair.input_name;
        ASSERT_EQ(present_host.get_byte_size(), pair.expected_present.get_byte_size())
            << "Present-chunk byte-size mismatch for pair: " << pair.output_name << " -> " << pair.input_name;

        EXPECT_EQ(std::memcmp(past_host.data(), pair.expected_past.data(), past_host.get_byte_size()), 0)
            << "chunked copy_kvcache corrupted past chunk for pair: " << pair.output_name << " -> " << pair.input_name;
        EXPECT_EQ(std::memcmp(present_host.data(), pair.expected_present.data(), present_host.get_byte_size()), 0)
            << "chunked copy_kvcache did not copy present chunk for pair: " << pair.output_name << " -> "
            << pair.input_name;
    }
}

// Per generate-step KV update: update_kvcache_for() appends the newly produced token's KV from the
// generate present outputs into the past inputs, including quantized aux (scale/zero-point) tensors.
TEST_F(ConvertKVCacheToPrecisionPassTest, UpdateKvCacheForCopiesQuantizedAuxTensorsByNameMapping) {
    RecordingFactory recorder;
    auto compiled = create_testable_model(make_kv_precision_props(ov::element::i8), recorder);
    ASSERT_NE(compiled, nullptr);
    TestableLLMInferRequest request(compiled);

    auto& desc = compiled->kvcache_desc();
    ASSERT_GT(desc.max_prompt_size, 0u);
    const uint32_t num_tokens = 1u;
    const uint32_t num_stored = desc.max_prompt_size;
    desc.num_stored_tokens = num_stored;

    struct UpdatePair {
        std::string output_name;
        std::string input_name;
        ov::Tensor expected_tail;  // generate present [src_seq - num_tokens, src_seq)
    };
    std::vector<UpdatePair> pairs;
    bool saw_aux = false;
    bool saw_dynamic_quantize_aux = false;

    uint8_t seed = 23u;
    for (const auto& input_name : request.kvcache_past_names()) {
        const auto output_name = ov::npuw::util::past_key_values_to_present_name(input_name);
        if (request.kvcache_out_ports().find(output_name) == request.kvcache_out_ports().end() ||
            request.kvcache_in_ports().find(input_name) == request.kvcache_in_ports().end()) {
            continue;
        }
        auto present = request.kvcache_request()->get_tensor(request.kvcache_out_ports().at(output_name));
        auto past = request.kvcache_request()->get_tensor(request.kvcache_in_ports().at(input_name));
        if (present->get_byte_size() == 0 || past->get_byte_size() == 0) {
            continue;
        }
        if (is_aux_kv_name(input_name)) {
            saw_aux = true;
            saw_dynamic_quantize_aux = saw_dynamic_quantize_aux ||
                                       input_name.rfind("DynamicQuantize/", 0) == 0;
        }

        ov::Tensor present_fill(present->get_element_type(), present->get_shape());
        std::memset(present_fill.data(), seed, present_fill.get_byte_size());
        ov::get_tensor_impl(present_fill)->copy_to(present._ptr);
        ov::Tensor past_fill(past->get_element_type(), past->get_shape());
        std::memset(past_fill.data(), static_cast<int>(seed + 7), past_fill.get_byte_size());
        ov::get_tensor_impl(past_fill)->copy_to(past._ptr);
        seed = static_cast<uint8_t>(seed + 13);

        const auto gen_kv_dim = request.kv_dims(output_name).second;
        const auto src_seq = static_cast<uint32_t>(present->get_shape()[gen_kv_dim]);
        auto present_tail = ov::npuw::util::make_tensor_slice(present, gen_kv_dim, src_seq - num_tokens, src_seq);
        pairs.push_back({output_name, input_name, slice_to_host(present_tail)});
    }
    ASSERT_FALSE(pairs.empty()) << "No KV output/input pairs found for update_kvcache_for test";
    ASSERT_TRUE(saw_aux) << "i8 KV cache must expose scale/zero-point past inputs";
    ASSERT_TRUE(saw_dynamic_quantize_aux)
        << "i8 KV cache update test must exercise DynamicQuantize auxiliary names";

    ASSERT_NO_THROW(request.update_kvcache_for(request.kvcache_request(),
                                               request.kvcache_in_ports(),
                                               request.kvcache_out_ports(),
                                               num_tokens,
                                               desc.v_tensors_transposed_gen));

    for (const auto& pair : pairs) {
        auto past = request.kvcache_request()->get_tensor(request.kvcache_in_ports().at(pair.input_name));
        const auto gen_kv_dim = request.kv_dims(pair.output_name).second;
        auto dst_tail = ov::npuw::util::make_tensor_slice(past, gen_kv_dim, num_stored - num_tokens, num_stored);
        auto actual = slice_to_host(dst_tail);
        ASSERT_EQ(actual.get_byte_size(), pair.expected_tail.get_byte_size()) << pair.input_name;
        EXPECT_EQ(std::memcmp(actual.data(), pair.expected_tail.data(), actual.get_byte_size()), 0)
            << "update_kvcache_for did not append new-token KV for: " << pair.output_name << " -> " << pair.input_name;
    }
}

// on_reset()/clear_chunk_prefill_kv_cache() zero-fill the prefill past KV inputs; the broadened
// past-name set means quantized aux (scale/zero-point) inputs must be cleared as well.
TEST_F(ConvertKVCacheToPrecisionPassTest, ClearChunkPrefillZeroFillsQuantizedAuxPastTensors) {
    RecordingFactory recorder;
    ov::AnyMap props = make_kv_precision_props(ov::element::i8);
    props["NPUW_LLM_PREFILL_HINT"] = "DYNAMIC";
    props["NPUW_LLM_PREFILL_CHUNK_SIZE"] = "32";
    auto compiled = create_testable_model(props, recorder);
    ASSERT_NE(compiled, nullptr);
    TestableLLMInferRequest request(compiled);

    std::vector<std::string> filled;
    bool saw_aux = false;
    for (const auto& input_name : request.kvcache_past_names()) {
        if (request.prefill_in_ports().find(input_name) == request.prefill_in_ports().end()) {
            continue;
        }
        auto past = request.prefill_request()->get_tensor(request.prefill_in_ports().at(input_name));
        if (past->get_byte_size() == 0) {
            continue;
        }
        saw_aux = saw_aux || is_aux_kv_name(input_name);
        ov::Tensor fill(past->get_element_type(), past->get_shape());
        std::memset(fill.data(), 0xAB, fill.get_byte_size());
        ov::get_tensor_impl(fill)->copy_to(past._ptr);
        filled.push_back(input_name);
    }
    ASSERT_FALSE(filled.empty()) << "No prefill past KV inputs found to clear";
    ASSERT_TRUE(saw_aux) << "i8 KV cache must expose scale/zero-point past inputs";

    ASSERT_NO_THROW(request.clear_chunk_prefill_kv_cache());

    for (const auto& input_name : filled) {
        auto past = request.prefill_request()->get_tensor(request.prefill_in_ports().at(input_name));
        auto host = slice_to_host(past);
        const auto* bytes = static_cast<const uint8_t*>(host.data());
        const bool all_zero = std::all_of(bytes, bytes + host.get_byte_size(), [](uint8_t b) {
            return b == 0u;
        });
        EXPECT_TRUE(all_zero) << "clear_chunk_prefill_kv_cache left non-zero bytes in: " << input_name;
    }
}

// Test KV-cache compression configuration string parsing
TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_DefaultConfig) {
    // Default configuration should use symmetric for both key and value with BY_TOKEN granularity
    RecordingFactory recorder;
    ov::AnyMap props = {{ov::hint::kv_cache_precision.name(), ov::element::i8}};
    ASSERT_NO_THROW(create_compiled_model(props, recorder));

    const auto& generate = require_sub_model_containing(recorder, "_kv");
    expect_kv_cache_input_types(generate.model, ov::element::i8);
}

TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_SymmetricKeyValue) {
    // Explicitly set symmetric key and value
    RecordingFactory recorder;
    ov::AnyMap props = {{"NPUW_LLM_KV_CACHE_COMPRESSION", "KEY:SYM:BY_TOKEN,VALUE:SYM:BY_TOKEN"}};
    props.emplace(ov::hint::kv_cache_precision.name(), ov::element::i8);
    ASSERT_NO_THROW(create_compiled_model(props, recorder));

    const auto& generate = require_sub_model_containing(recorder, "_kv");
    // Symmetric key should have scale but NO zero-point
    expect_kv_cache_input_types(generate.model, ov::element::i8);
}

TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_AsymmetricKey) {
    // Set asymmetric key quantization (the failing case from EISW-237450)
    // Note: This is for testing the configuration parsing; the NPU still has the underlying
    // asymmetric quantization issue, but we verify the config is correctly parsed.
    RecordingFactory recorder;
    ov::AnyMap props = {{"NPUW_LLM_KV_CACHE_COMPRESSION", "KEY:ASYM:BY_TOKEN,VALUE:SYM:BY_TOKEN"}};
    props.emplace(ov::hint::kv_cache_precision.name(), ov::element::i8);
    ASSERT_NO_THROW(create_compiled_model(props, recorder));

    const auto& generate = require_sub_model_containing(recorder, "_kv");
    // Asymmetric key should have scale AND zero-point
    expect_kv_cache_input_types(generate.model, ov::element::i8, false, true);
}

// Integer KV-cache compression needs the unrolled (decomposed) SDPA, which a DYNAMIC attention hint
// leaves fused. The combination must be rejected up front with a message that names the option,
// instead of compiling a prefill model with undequantized integer past KV inputs.
// The prefill model reads the past KV only with chunked prefill (chunk size below the max prompt length).
TEST_F(ConvertKVCacheToPrecisionPassTest, IntegerKVCacheWithDynamicPrefillAttentionIsRejected) {
    for (const auto kv_type : {ov::element::i8, ov::element::u8}) {
        RecordingFactory recorder;
        ov::AnyMap props = make_kv_precision_props(kv_type);
        props["NPUW_LLM_PREFILL_HINT"] = "DYNAMIC";
        props["NPUW_LLM_PREFILL_CHUNK_SIZE"] = "32";
        props["NPUW_LLM_PREFILL_ATTENTION_HINT"] = "DYNAMIC";
        try {
            create_compiled_model(props, recorder);
            FAIL() << "Expected an exception for " << kv_type << " KV-cache with dynamic prefill attention";
        } catch (const ov::Exception& ex) {
            const std::string msg = ex.what();
            EXPECT_NE(msg.find("NPUW_LLM_PREFILL_ATTENTION_HINT"), std::string::npos) << msg;
            EXPECT_NE(msg.find("DYNAMIC"), std::string::npos) << msg;
        }
    }
}

// Without chunking the prefill model has no past KV inputs and the prefill attention hint is not applied:
// only the present KV is quantized, which needs no SDPA pattern, so the combination is accepted.
TEST_F(ConvertKVCacheToPrecisionPassTest, IntegerKVCacheWithDynamicPrefillAttentionWithoutChunkingIsAccepted) {
    for (const auto* prefill_hint : {"STATIC", "DYNAMIC"}) {  // DYNAMIC: the default chunk covers the prompt
        for (const auto kv_type : {ov::element::i8, ov::element::u8}) {
            RecordingFactory recorder;
            ov::AnyMap props = make_kv_precision_props(kv_type);
            props["NPUW_LLM_PREFILL_HINT"] = prefill_hint;
            props["NPUW_LLM_PREFILL_ATTENTION_HINT"] = "DYNAMIC";
            std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
            ASSERT_NO_THROW(compiled = create_compiled_model(props, recorder)) << prefill_hint << " " << kv_type;
            ASSERT_NE(compiled, nullptr);
            const auto& prefill = require_sub_model(recorder, "_prefill");
            expect_kv_cache_present_output_types(prefill.model, kv_type);
        }
    }
}

TEST_F(ConvertKVCacheToPrecisionPassTest, IntegerKVCacheWithDynamicGenerateAttentionIsRejected) {
    RecordingFactory recorder;
    ov::AnyMap props = make_kv_precision_props(ov::element::i8);
    props["NPUW_LLM_GENERATE_ATTENTION_HINT"] = "DYNAMIC";
    try {
        create_compiled_model(props, recorder);
        FAIL() << "Expected an exception for i8 KV-cache with dynamic generate attention";
    } catch (const ov::Exception& ex) {
        const std::string msg = ex.what();
        EXPECT_NE(msg.find("NPUW_LLM_GENERATE_ATTENTION_HINT"), std::string::npos) << msg;
    }
}

// The check is specific to integer storage: an f16 KV-cache keeps working with dynamic attention.
TEST_F(ConvertKVCacheToPrecisionPassTest, Fp16KVCacheWithDynamicPrefillAttentionIsAccepted) {
    RecordingFactory recorder;
    ov::AnyMap props = make_kv_precision_props(ov::element::f16);
    props["NPUW_LLM_PREFILL_HINT"] = "DYNAMIC";
    props["NPUW_LLM_PREFILL_ATTENTION_HINT"] = "DYNAMIC";
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
    ASSERT_NO_THROW(compiled = create_compiled_model(props, recorder));
    ASSERT_NE(compiled, nullptr);
}

// Every DynamicQuantize inserted by the compression must be decomposed by one of the decomposition passes;
// one left in the model cannot be compiled. Regression: with the symmetric key default a u8 key had no
// decomposition pass (DecomposeDynamicQuantize2 handles only asymmetric u8).
TEST_F(ConvertKVCacheToPrecisionPassTest, IntegerKVCacheLeavesNoDynamicQuantize) {
    auto count_dynamic_quantize = [](const std::shared_ptr<ov::Model>& model) {
        const auto ops = model->get_ops();
        return std::count_if(ops.begin(), ops.end(), [](const auto& op) {
            return std::string(op->get_type_name()) == "DynamicQuantize";
        });
    };
    for (const auto kv_type : {ov::element::i8, ov::element::u8}) {
        RecordingFactory recorder;
        ASSERT_NO_THROW(create_compiled_model(make_kv_precision_props(kv_type), recorder)) << kv_type;
        const auto& generate = require_sub_model_containing(recorder, "_kv");
        const auto& prefill = require_sub_model(recorder, "_prefill");
        EXPECT_EQ(count_dynamic_quantize(generate.model), 0) << kv_type << " generate model";
        EXPECT_EQ(count_dynamic_quantize(prefill.model), 0) << kv_type << " prefill model";
    }
}

// The KEY quantization type applies to an i8 key only: an explicit KEY:SYM still gives an asymmetric u8 key.
TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_U8KeyIsAsymmetric) {
    RecordingFactory recorder;
    ov::AnyMap props = {{"NPUW_LLM_KV_CACHE_COMPRESSION", "KEY:SYM:BY_TOKEN,VALUE:SYM:BY_TOKEN"}};
    props.emplace(ov::hint::kv_cache_precision.name(), ov::element::u8);
    ASSERT_NO_THROW(create_compiled_model(props, recorder));

    const auto& generate = require_sub_model_containing(recorder, "_kv");
    expect_kv_cache_input_types(generate.model, ov::element::u8, false, true);
}

// Only per-token quantization is implemented: BY_CHANNEL must be rejected rather than silently applied as
// BY_TOKEN.
TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_ByChannelIsRejected) {
    for (const auto* config : {"KEY:SYM:BY_CHANNEL,VALUE:SYM:BY_TOKEN", "KEY:SYM:BY_TOKEN,VALUE:SYM:BY_CHANNEL"}) {
        RecordingFactory recorder;
        ov::AnyMap props = {{"NPUW_LLM_KV_CACHE_COMPRESSION", config}};
        props.emplace(ov::hint::kv_cache_precision.name(), ov::element::i8);
        try {
            create_compiled_model(props, recorder);
            FAIL() << "Expected an exception for " << config;
        } catch (const ov::Exception& ex) {
            const std::string msg = ex.what();
            EXPECT_NE(msg.find("BY_CHANNEL"), std::string::npos) << msg;
        }
    }
}

TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_InvalidFormat) {
    // Invalid configuration format should throw
    RecordingFactory recorder;
    ov::AnyMap props = {{"NPUW_LLM_KV_CACHE_COMPRESSION", "INVALID_FORMAT"}};
    props.emplace(ov::hint::kv_cache_precision.name(), ov::element::i8);
    EXPECT_THROW(create_compiled_model(props, recorder), ov::Exception);
}

TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_UnknownQuantizationType) {
    // Unknown quantization type should throw
    RecordingFactory recorder;
    ov::AnyMap props = {{"NPUW_LLM_KV_CACHE_COMPRESSION", "KEY:UNKNOWN:BY_TOKEN,VALUE:SYM:BY_TOKEN"}};
    props.emplace(ov::hint::kv_cache_precision.name(), ov::element::i8);
    EXPECT_THROW(create_compiled_model(props, recorder), ov::Exception);
}

TEST_F(ConvertKVCacheToPrecisionPassTest, KVCacheCompressionConfigParsing_UnknownGranularity) {
    // Unknown granularity should throw
    RecordingFactory recorder;
    ov::AnyMap props = {{"NPUW_LLM_KV_CACHE_COMPRESSION", "KEY:SYM:BY_UNKNOWN,VALUE:SYM:BY_TOKEN"}};
    props.emplace(ov::hint::kv_cache_precision.name(), ov::element::i8);
    EXPECT_THROW(create_compiled_model(props, recorder), ov::Exception);
}

// ---------------------------------------------------------------------------
// NPUW_LLM_KV_CACHE_COMPRESSION attributes and INT4 KV-cache precision
// ---------------------------------------------------------------------------

using QuantizationType = ov::npuw::KVCacheCompressionConfig::QuantizationType;

// Attributes are plain strings matched by name, so their order within a part and the order of the parts
// do not matter.
TEST(KVCacheCompressionConfigParserTest, AttributeAndPartOrderDoesNotMatter) {
    for (const auto* config : {"KEY:ASYM:BY_TOKEN:INT4,VALUE:SYM:BY_TOKEN",
                               "INT4:BY_TOKEN:ASYM:KEY,BY_TOKEN:SYM:VALUE",
                               "VALUE:SYM, ASYM:INT4:KEY",
                               "key:asym:int4,value"}) {
        const auto setting = ov::npuw::parse_kv_cache_compression_config(config);
        EXPECT_EQ(setting.key.type, QuantizationType::Asymmetric) << config;
        ASSERT_TRUE(setting.key.precision.has_value()) << config;
        EXPECT_EQ(*setting.key.precision, ov::element::i4) << config;
        EXPECT_EQ(setting.value.type, QuantizationType::Symmetric) << config;
        EXPECT_FALSE(setting.value.precision.has_value()) << config;
        EXPECT_EQ(setting.key.granularity, "BY_TOKEN") << config;
        EXPECT_EQ(setting.value.granularity, "BY_TOKEN") << config;
    }
}

TEST(KVCacheCompressionConfigParserTest, OmittedAttributesKeepTheirDefaults) {
    const auto setting = ov::npuw::parse_kv_cache_compression_config("VALUE:INT4");
    EXPECT_EQ(setting.key.type, QuantizationType::Symmetric);
    EXPECT_FALSE(setting.key.precision.has_value());
    EXPECT_EQ(setting.value.type, QuantizationType::Symmetric);
    ASSERT_TRUE(setting.value.precision.has_value());
    EXPECT_EQ(*setting.value.precision, ov::element::i4);
}

TEST(KVCacheCompressionConfigParserTest, InvalidConfigsAreRejected) {
    for (const auto* config : {"KEY:SYM:ASYM",          // two quantization types
                               "KEY:INT4:INT8",         // two precisions
                               "KEY:BY_TOKEN:BY_TOKEN", // two granularities
                               "KEY:VALUE:SYM",         // two labels
                               "SYM:BY_TOKEN",          // no label
                               "KEY:SYM,KEY:ASYM",      // same cache twice
                               "KEY:SYM,",              // empty part
                               "KEY:INT2",              // unknown attribute
                               "KEY:SYM:BY_CHANNEL"}) { // not supported
        EXPECT_THROW(ov::npuw::parse_kv_cache_compression_config(config), ov::Exception) << config;
    }
}

TEST(KVCacheCompressionConfigParserTest, StoragePrecisionIsResolvedFromTheHintAndTheAttributes) {
    auto resolve = [](ov::element::Type hint, const std::string& config) {
        return ov::npuw::resolve_kv_cache_compression(hint, ov::npuw::parse_kv_cache_compression_config(config));
    };
    // Without a precision attribute: the hint for the key, i8 for the value (the behaviour before INT4)
    auto params = resolve(ov::element::i8, "KEY:ASYM,VALUE:SYM");
    EXPECT_EQ(params.key.quantization_dt, ov::element::i8);
    EXPECT_EQ(params.value.quantization_dt, ov::element::i8);
    params = resolve(ov::element::u8, "KEY:SYM,VALUE:SYM");
    EXPECT_EQ(params.key.quantization_dt, ov::element::u8);
    EXPECT_EQ(params.key.quantization_type, QuantizationType::Asymmetric);  // u8 key is asymmetric only
    EXPECT_EQ(params.value.quantization_dt, ov::element::i8);

    params = resolve(ov::element::u8, "KEY:SYM:INT4,VALUE:ASYM:INT4");
    EXPECT_EQ(params.key.quantization_dt, ov::element::i4);
    EXPECT_EQ(params.key.quantization_type, QuantizationType::Symmetric);
    EXPECT_EQ(params.value.quantization_dt, ov::element::i4);
    EXPECT_EQ(params.value.quantization_type, QuantizationType::Asymmetric);

    params = resolve(ov::element::u8, "KEY:INT8");
    EXPECT_EQ(params.key.quantization_dt, ov::element::i8);
}

TEST(KVCacheCompressionConfigParserTest, FusedOpIsPerCacheAndNeedsAsym8BitOrSymI8) {
    auto resolve = [](ov::element::Type hint, const std::string& config) {
        return ov::npuw::resolve_kv_cache_compression(hint, ov::npuw::parse_kv_cache_compression_config(config));
    };
    auto params = resolve(ov::element::i8, "KEY:ASYM:fused_op,VALUE:SYM");
    EXPECT_TRUE(params.key.fused_op);
    EXPECT_FALSE(params.value.fused_op);

    // A u8 key is asymmetric already
    params = resolve(ov::element::u8, "KEY:FUSED_OP,VALUE:ASYM:FUSED_OP");
    EXPECT_TRUE(params.key.fused_op);
    EXPECT_TRUE(params.value.fused_op);

    // Symmetric i8, also the default for an i8 key and for the value
    params = resolve(ov::element::i8, "KEY:SYM:FUSED_OP,VALUE:FUSED_OP");
    EXPECT_TRUE(params.key.fused_op);
    EXPECT_EQ(params.key.quantization_type, QuantizationType::Symmetric);
    EXPECT_TRUE(params.value.fused_op);
    EXPECT_EQ(params.value.quantization_type, QuantizationType::Symmetric);

    EXPECT_FALSE(resolve(ov::element::i8, "KEY:ASYM,VALUE:ASYM").key.fused_op);

    for (const auto* config : {"KEY:ASYM:INT4:FUSED_OP",            // not 8-bit
                               "KEY:SYM:INT4:FUSED_OP",             // symmetric i4
                               "KEY:ASYM,VALUE:SYM:INT4:FUSED_OP"}) {
        EXPECT_THROW(resolve(ov::element::i8, config), ov::Exception) << config;
    }
    EXPECT_THROW(ov::npuw::parse_kv_cache_compression_config("KEY:ASYM:FUSED_OP:FUSED_OP"), ov::Exception);
}

namespace {
// Element type of every past / present KV data port and of their zero-points, by cache
struct KVPortTypes {
    std::set<ov::element::Type> key, value, key_zp, value_zp;
};

KVPortTypes collect_kv_port_types(const std::shared_ptr<ov::Model>& model, bool past) {
    KVPortTypes types;
    auto visit = [&](const std::string& name, const ov::element::Type& type) {
        const std::string zp_marker =
            std::string("/") + (past ? ov::npuw::util::constants::past_key_values : "present") + "/";
        if (name.find(zp_marker + "key/zp") != std::string::npos) {
            types.key_zp.insert(type);
        } else if (name.find(zp_marker + "value/zp") != std::string::npos) {
            types.value_zp.insert(type);
        } else if (past ? ov::npuw::util::isPastKeyValuesKey(name).has_value()
                        : ov::npuw::util::isPresentKeyValuesKey(name).has_value()) {
            types.key.insert(type);
        } else if (past ? ov::npuw::util::isPastKeyValuesValue(name).has_value()
                        : ov::npuw::util::isPresentKeyValuesValue(name).has_value()) {
            types.value.insert(type);
        }
    };
    if (past) {
        for (const auto& input : model->inputs()) {
            for (const auto& name : input.get_names()) {
                visit(name, input.get_element_type());
            }
        }
    } else {
        for (const auto& output : model->outputs()) {
            for (const auto& name : output.get_names()) {
                visit(name, output.get_element_type());
            }
        }
    }
    return types;
}

ov::AnyMap make_int4_props(const std::string& compression) {
    return {{ov::hint::kv_cache_precision.name(), ov::element::i8},
            {"NPUW_LLM_KV_CACHE_COMPRESSION", compression},
            {"NPUW_LLM_PREFILL_HINT", "STATIC"}};
}
}  // namespace

TEST_F(ConvertKVCacheToPrecisionPassTest, Int4KVCacheStoresTheSelectedCachesInI4) {
    struct Case {
        const char* config;
        ov::element::Type key, value;
    };
    for (const auto& c : {Case{"KEY:ASYM:INT4,VALUE:SYM", ov::element::i4, ov::element::i8},
                          Case{"KEY:ASYM,VALUE:SYM:INT4", ov::element::i8, ov::element::i4},
                          Case{"KEY:ASYM:INT4,VALUE:ASYM:INT4", ov::element::i4, ov::element::i4}}) {
        RecordingFactory recorder;
        std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
        ASSERT_NO_THROW(compiled = create_compiled_model(make_int4_props(c.config), recorder)) << c.config;
        const auto& generate = require_sub_model_containing(recorder, "_kv");
        const auto& prefill = require_sub_model(recorder, "_prefill");

        for (const auto& [model, past] : {std::make_pair(generate.model, true),
                                          std::make_pair(generate.model, false),
                                          std::make_pair(prefill.model, false)}) {
            const auto types = collect_kv_port_types(model, past);
            EXPECT_EQ(types.key, std::set<ov::element::Type>{c.key}) << c.config << " past=" << past;
            EXPECT_EQ(types.value, std::set<ov::element::Type>{c.value}) << c.config << " past=" << past;
            // The zero-point stays i8 for an i4 cache: past inputs and present outputs have to match
            EXPECT_EQ(types.key_zp, std::set<ov::element::Type>{ov::element::i8}) << c.config << " past=" << past;
        }
        const auto ops = generate.model->get_ops();
        EXPECT_EQ(std::count_if(ops.begin(),
                                ops.end(),
                                [](const auto& op) {
                                    return std::string(op->get_type_name()) == "DynamicQuantize";
                                }),
                  0)
            << c.config;
    }
}

// The transposed value layout puts the sequence innermost, where an i4 tensor cannot be sliced: an INT4
// value cache keeps the [.., seq, head_size] layout of the key, an INT4 key alone does not change the layout.
TEST_F(ConvertKVCacheToPrecisionPassTest, Int4ValueCacheIsNotTransposed) {
    for (const auto& [config, transposed] : {std::make_pair("KEY:ASYM,VALUE:SYM:INT4", false),
                                             std::make_pair("KEY:ASYM:INT4,VALUE:SYM", true)}) {
        RecordingFactory recorder;
        auto props = make_int4_props(config);
        props["NPUW_LLM_OPTIMIZE_V_TENSORS"] = "YES";
        ASSERT_NO_THROW(create_compiled_model(props, recorder)) << config;
        const auto& generate = require_sub_model_containing(recorder, "_kv");
        std::map<std::string, ov::PartialShape> key_shapes, value_shapes;  // by layer index
        for (const auto& input : generate.model->inputs()) {
            for (const auto& name : input.get_names()) {
                if (ov::npuw::util::isDQScaleOrZPValue(name)) {
                    continue;
                }
                if (const auto layer = ov::npuw::util::isPastKeyValuesKey(name)) {
                    key_shapes[std::to_string(*layer)] = input.get_partial_shape();
                } else if (const auto layer = ov::npuw::util::isPastKeyValuesValue(name)) {
                    value_shapes[std::to_string(*layer)] = input.get_partial_shape();
                }
            }
        }
        ASSERT_FALSE(value_shapes.empty()) << config;
        for (const auto& [layer, value_shape] : value_shapes) {
            ASSERT_EQ(key_shapes.count(layer), 1u) << config << " layer " << layer;
            EXPECT_EQ(value_shape != key_shapes.at(layer), transposed)
                << config << " layer " << layer << ": key " << key_shapes.at(layer) << ", value " << value_shape;
        }
    }
}

// Sub-byte tensor views and KV copies are supported, so an INT4 cache works with the generate pyramid,
// other generate attention hints and chunked prefill as well.
TEST_F(ConvertKVCacheToPrecisionPassTest, Int4KVCacheSupportsChunkedPrefillAndGenerateAttentionHints) {
    struct Case {
        const char* config;
        std::map<std::string, std::string> extra;
        ov::element::Type key, value;
    };
    for (const auto& c :
         {Case{"KEY:ASYM:INT4,VALUE:SYM", {{"NPUW_LLM_GENERATE_ATTENTION_HINT", "PYRAMID"}}, ov::element::i4, ov::element::i8},
          Case{"KEY:ASYM:INT4,VALUE:ASYM:INT4", {{"NPUW_LLM_GENERATE_ATTENTION_HINT", "HFA"}}, ov::element::i4, ov::element::i4},
          Case{"KEY:SYM,VALUE:SYM:INT4",
               {{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"}, {"NPUW_LLM_PREFILL_CHUNK_SIZE", "32"}},
               ov::element::i8,
               ov::element::i4}}) {
        RecordingFactory recorder;
        auto props = make_int4_props(c.config);
        for (const auto& [key, value] : c.extra) {
            props[key] = value;
        }
        ASSERT_NO_THROW(create_compiled_model(props, recorder)) << c.config;
        const auto& generate = require_sub_model_containing(recorder, "_kv");
        const auto types = collect_kv_port_types(generate.model, true);
        EXPECT_EQ(types.key, std::set<ov::element::Type>{c.key}) << c.config;
        EXPECT_EQ(types.value, std::set<ov::element::Type>{c.value}) << c.config;
    }
}

}  // namespace
