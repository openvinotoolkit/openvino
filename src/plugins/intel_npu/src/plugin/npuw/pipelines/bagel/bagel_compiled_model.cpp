// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bagel_compiled_model.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <unordered_set>

#include "bagel_infer_request.hpp"
#include "intel_npu/config/npuw.hpp"
#include "npuw/llm_compiled_model_utils.hpp"
#include "npuw/logging.hpp"
#include "npuw/util.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

bool is_bagel_key(const std::string& key) {
    return key.rfind("NPUW_BAGEL", 0) == 0;
}

std::map<std::string, std::string> to_string_map(const ov::AnyMap& params) {
    std::map<std::string, std::string> result;
    for (const auto& [key, value] : params) {
        if (value.is<bool>()) {
            result.emplace(key, value.as<bool>() ? "YES" : "NO");
        } else if (value.is<uint64_t>()) {
            result.emplace(key, std::to_string(value.as<uint64_t>()));
        } else if (value.is<int64_t>()) {
            result.emplace(key, std::to_string(value.as<int64_t>()));
        } else if (value.is<uint32_t>()) {
            result.emplace(key, std::to_string(value.as<uint32_t>()));
        } else if (value.is<int32_t>()) {
            result.emplace(key, std::to_string(value.as<int32_t>()));
        } else {
            result.emplace(key, value.as<std::string>());
        }
    }
    return result;
}

std::vector<std::size_t> parse_buckets(const std::string& csv, const char* option, bool allow_empty = false) {
    std::vector<std::size_t> buckets;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto first = item.find_first_not_of(' ');
        if (first == std::string::npos) {
            continue;
        }
        const auto last = item.find_last_not_of(' ');
        // Each size must be a whole positive number that the int64 variant shapes can hold
        std::uint64_t value = 0;
        const auto* begin = item.data() + first;
        const auto* end = item.data() + last + 1;
        const auto [ptr, ec] = std::from_chars(begin, end, value);
        OPENVINO_ASSERT(ec == std::errc() && ptr == end && value > 0 &&
                            value <= static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max()),
                        option,
                        " sizes must be positive integers, got '",
                        item,
                        "' in '",
                        csv,
                        "'");
        buckets.push_back(static_cast<std::size_t>(value));
    }
    OPENVINO_ASSERT(allow_empty || !buckets.empty(), option, " must list at least one size, got '", csv, "'");
    std::sort(buckets.begin(), buckets.end());
    buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
    return buckets;
}

// index_copy is exported as ScatterElementsUpdate(data, Broadcast(index[K], axes_mapping = {0}), updates, axis = 0):
// a copy of whole rows, which ScatterUpdate does row-wise instead of element-wise. Returns the rewritten count
std::size_t convert_index_copy_to_scatter_update(const std::shared_ptr<ov::Model>& model) {
    std::size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        const auto seu = ov::as_type_ptr<ov::op::v12::ScatterElementsUpdate>(node);
        if (!seu || seu->get_reduction() != ov::op::v12::ScatterElementsUpdate::Reduction::NONE) {
            continue;
        }
        const auto axis = ov::as_type_ptr<ov::op::v0::Constant>(seu->get_input_node_shared_ptr(3));
        const auto bcast = ov::as_type_ptr<ov::op::v1::Broadcast>(seu->get_input_node_shared_ptr(1));
        if (!axis || axis->cast_vector<int64_t>() != std::vector<int64_t>{0} || !bcast ||
            bcast->get_broadcast_spec().m_type != ov::op::AutoBroadcastType::NONE) {
            continue;
        }
        const auto axes = ov::as_type_ptr<ov::op::v0::Constant>(bcast->get_input_node_shared_ptr(2));
        const auto index = bcast->input_value(0);
        const auto& data_shape = seu->get_input_partial_shape(0);
        if (!axes || axes->cast_vector<int64_t>() != std::vector<int64_t>{0} || index.get_partial_shape().rank() != 1 ||
            data_shape.rank().is_dynamic() || data_shape.size() < 2) {
            continue;
        }
        // Explicit Broadcast may expand a singleton index to several rows, which ScatterUpdate can't express:
        // only rewrite once the index provably holds one entry per update row
        const auto& updates_shape = seu->get_input_partial_shape(2);
        const auto& index_len = index.get_partial_shape()[0];
        if (updates_shape.rank() != data_shape.rank() || index_len.is_dynamic() || updates_shape[0].is_dynamic() ||
            index_len != updates_shape[0] ||
            !std::equal(data_shape.begin() + 1, data_shape.end(), updates_shape.begin() + 1)) {
            continue;
        }

        // Rows are flattened to 2D so every rank maps to the same [N, M] row scatter
        std::vector<int64_t> row_shape{0};
        std::vector<int64_t> full_shape{0};
        int64_t row = 1;
        for (std::size_t d = 1; d < data_shape.size(); ++d) {
            if (data_shape[d].is_dynamic()) {
                row = -1;
                break;
            }
            row *= data_shape[d].get_length();
            full_shape.push_back(data_shape[d].get_length());
        }
        if (row < 0) {
            continue;
        }
        row_shape.push_back(row);
        const auto flat = [&](const ov::Output<ov::Node>& value, const std::vector<int64_t>& shape) {
            const auto target = ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape);
            return std::make_shared<ov::op::v1::Reshape>(value, target, true)->output(0);
        };
        const auto zero = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
        const auto scatter = std::make_shared<ov::op::v3::ScatterUpdate>(flat(seu->input_value(0), row_shape),
                                                                         index,
                                                                         flat(seu->input_value(2), row_shape),
                                                                         zero);
        const auto result = flat(scatter, full_shape).get_node_shared_ptr();
        result->set_friendly_name(seu->get_friendly_name());
        ov::copy_runtime_info(
            seu,
            {scatter->get_input_node_shared_ptr(0), scatter->get_input_node_shared_ptr(2), scatter, result});
        ov::replace_node(seu, result);
        ++count;
    }
    return count;
}

// Half of the fp16 maximum: the largest magnitude of the mask term added to Q.K^T inside the folded attention
constexpr double kMaxFoldedTerm = 32752.0;

// Q' = [Q * sqrt((E+1)/E) | 1], K' = [K | clamp(mask row) * sqrt(E+1)] adds the mask inside Q.K^T: SDPA without a scale
// input divides by sqrt(E+1), which turns the Q scale into the original 1 / sqrt(E) and the mask column into the
// original additive mask. Exact for masks accepted by mask_can_be_folded(), which the request checks per call
std::size_t fold_key_padding_mask(const std::shared_ptr<ov::Model>& model) {
    if (!ov::npuw::util::has_input(model, "attention_mask")) {
        return 0;
    }
    const auto attn_mask = model->input("attention_mask");
    std::size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node);
        if (!sdpa || sdpa->get_input_size() != 4 || sdpa->get_causal()) {
            continue;
        }
        const auto q = sdpa->input_value(0);
        const auto k = sdpa->input_value(1);
        const auto mask = sdpa->input_value(3);
        // Runtime checks apply only to the external attention mask.
        if (mask != attn_mask) {
            continue;
        }
        const auto& qps = q.get_partial_shape();
        const auto& kps = k.get_partial_shape();
        const auto& mps = mask.get_partial_shape();
        if (!qps.is_static() || !kps.is_static() || !mps.is_static() || qps.size() != 4 || kps.size() != 4 ||
            mps.size() != 4 || !mask.get_element_type().is_real()) {
            continue;
        }
        const auto qs = qps.to_shape();
        const auto ks = kps.to_shape();
        const auto ms = mps.to_shape();
        if (ms[0] != 1 || ms[1] != 1 || ms[3] != ks[2] || qs[3] == 0) {
            continue;
        }

        const auto i64_const = [](const std::vector<std::size_t>& v) {
            return ov::op::v0::Constant::create(ov::element::i64, {v.size()}, v);
        };
        const auto E = qs[3];
        const auto S = ks[2];
        const auto sdpa_scale = std::sqrt(double(E + 1));
        if (ov::npuw::bagel::kFoldedMaskBiasLimit * sdpa_scale > kMaxFoldedTerm) {
            continue;  // the scaled bias column would not fit fp16, the attention keeps its mask input
        }
        const auto q_type = q.get_element_type();
        const auto k_type = k.get_element_type();
        // Enlarging narrow floats such as fp16 Q by sqrt((E + 1) / E) > 1 can overflow finite values near the
        // type maximum to infinity (e.g. 65504 * 1.00390625), turning zero keys into NaN in Q.K^T. Keep the
        // unfolded SDPA when Q or K is narrower than f32.
        if (!q_type.is_real() || !k_type.is_real() || q_type.bitwidth() < 32 || k_type.bitwidth() < 32) {
            continue;
        }

        const auto q_scale = ov::op::v0::Constant::create(q_type, {}, {sdpa_scale / std::sqrt(double(E))});
        const auto q_scaled = std::make_shared<ov::op::v1::Multiply>(q, q_scale);
        const auto ones = ov::op::v0::Constant::create(q_type, {qs[0], qs[1], qs[2], 1}, {1});
        const auto q_new = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{q_scaled, ones}, 3);

        const auto row = std::make_shared<ov::op::v8::Slice>(mask,
                                                             i64_const({0, 0, 0, 0}),
                                                             i64_const({1, 1, 1, S}),
                                                             i64_const({1, 1, 1, 1}));
        ov::Output<ov::Node> column = std::make_shared<ov::op::v1::Reshape>(row, i64_const({1, 1, S, 1}), false);
        ov::copy_runtime_info(sdpa, column.get_node_shared_ptr());
        if (mask.get_element_type() != k_type) {
            column = std::make_shared<ov::op::v0::Convert>(column, k_type);
            ov::copy_runtime_info(sdpa, column.get_node_shared_ptr());
        }
        // The column is multiplied by sqrt(E + 1) to undo SDPA's scale. It is clamped first so that the product stays
        // within fp16 range; mask_can_be_folded() only admits masks the clamp leaves unchanged
        const auto limit = ov::npuw::bagel::kFoldedMaskBiasLimit;
        column = std::make_shared<ov::op::v0::Clamp>(column, -limit, limit);
        ov::copy_runtime_info(sdpa, column.get_node_shared_ptr());
        column = std::make_shared<ov::op::v1::Multiply>(column, ov::op::v0::Constant::create(k_type, {}, {sdpa_scale}));
        const auto column_b = std::make_shared<ov::op::v3::Broadcast>(column, i64_const({ks[0], ks[1], S, 1}));
        const auto k_new = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{k, column_b}, 3);

        const auto folded =
            std::make_shared<ov::op::v13::ScaledDotProductAttention>(q_new, k_new, sdpa->input_value(2), false);
        folded->set_friendly_name(sdpa->get_friendly_name());
        ov::copy_runtime_info(sdpa,
                              {q_scaled, ones, q_new, row, column.get_node_shared_ptr(), column_b, k_new, folded});
        ov::replace_node(sdpa, folded);
        ++count;
    }
    return count;
}

std::size_t output_new_kv_only(const std::shared_ptr<ov::Model>& model) {
    std::size_t count = 0;
    for (const auto& result : model->get_results()) {
        auto out = result->input_value(0);
        if (!ov::npuw::bagel::port_has_prefix(out, "present.")) {
            continue;
        }
        const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(out.get_node_shared_ptr());
        if (!concat || concat->get_input_size() != 2) {
            continue;
        }
        const auto& rank = concat->get_output_partial_shape(0).rank();
        if (rank.is_dynamic() || rank.get_length() != 4) {
            continue;
        }
        const auto axis = concat->get_axis() < 0 ? concat->get_axis() + 4 : concat->get_axis();
        if (axis != 2) {
            continue;
        }
        const auto past = concat->input_value(0);
        if (!ov::as_type_ptr<ov::op::v0::Parameter>(past.get_node_shared_ptr()) ||
            !ov::npuw::bagel::port_has_prefix(past, "past_key_values.")) {
            continue;
        }
        auto new_kv = concat->input_value(1);
        if (ov::npuw::bagel::port_has_prefix(new_kv, "present.")) {
            continue;
        }
        std::unordered_set<std::string> moved_names;
        std::unordered_set<std::string> kept_names;
        bool suffix_matches = true;
        for (const auto& name : out.get_names()) {
            if (name.rfind("present.", 0) == 0) {
                if (!ov::npuw::bagel::port_has_name(past, "past_key_values." + name.substr(8))) {
                    suffix_matches = false;
                    break;
                }
                moved_names.insert(name);
            } else {
                kept_names.insert(name);
            }
        }
        if (!suffix_matches || moved_names.empty()) {
            continue;
        }
        out.get_tensor().set_names(kept_names);
        new_kv.get_tensor().add_names(moved_names);
        result->input(0).replace_source_output(new_kv);
        result->validate_and_infer_types();
        ++count;
    }
    return count;
}

std::size_t pick_bucket(const std::vector<std::size_t>& buckets, std::size_t n, const char* what) {
    const auto it = std::lower_bound(buckets.begin(), buckets.end(), n);
    OPENVINO_ASSERT(it != buckets.end(), "NPUW_BAGEL: ", what, " ", n, " exceeds the largest bucket ", buckets.back());
    return *it;
}

bool npu_supports_compiler_dq(const std::shared_ptr<const ov::IPlugin>& plugin) {
    if (!plugin->get_core()) {
        return false;
    }
    try {
        if (plugin->get_core()->get_property("NPU", ov::available_devices).empty()) {
            return false;
        }
    } catch (const ov::Exception& ex) {
        LOG_WARN("BagelCompiledModel: failed to query NPU devices: " << ex.what());
        return false;
    }
    const auto supported =
        plugin->get_property(ov::supported_properties.name(), ov::AnyMap{}).as<std::vector<ov::PropertyName>>();
    return std::find(supported.begin(), supported.end(), "NPU_COMPILER_DYNAMIC_QUANTIZATION") != supported.end();
}

}  // namespace

std::shared_ptr<ov::ICompiledModel> ov::npuw::BagelCompiledModel::make_compiled_model(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    return std::make_shared<ov::npuw::CompiledModel>(model, plugin, properties);
}

ov::npuw::BagelCompiledModel::BagelCompiledModel(const std::shared_ptr<ov::Model>& model,
                                                 const std::shared_ptr<const ov::IPlugin>& plugin,
                                                 const ov::AnyMap& properties,
                                                 CompiledModelFactory factory)
    : ov::npuw::ICompiledModel(model, plugin),
      m_compiled_model_factory(std::move(factory)),
      m_model(model),
      m_core(plugin->get_core()),
      m_mode(util::has_input(model, "und_index") && util::has_input(model, "gen_index") ? Mode::LANGUAGE_MODEL
                                                                                        : Mode::PER_SHAPE),
      m_options_desc(std::make_shared<::intel_npu::OptionsDesc>()),
      m_cfg(m_options_desc) {
    ::intel_npu::registerNPUWBagelOptions(*m_options_desc);

    ov::AnyMap bagel_props;
    for (const auto& [key, value] : properties) {
        (is_bagel_key(key) ? bagel_props : m_inner_props).emplace(key, value);
    }
    // Variants share one weights bank so the language-model weights are kept once; caller properties win
    ov::AnyMap defaults = m_mode == Mode::LANGUAGE_MODEL
                              ? ov::AnyMap{{"NPUW_DEVICES", "NPU"},
                                           {"NPUW_FOLD", "YES"},
                                           {"NPUW_FUNCALL_FOR_ALL", "YES"},
                                           {"NPUW_FUNCALL_ASYNC", "YES"},
                                           {"NPUW_WEIGHTS_BANK", ov::npuw::util::generate_random_string()}}
                              : ov::AnyMap{{"NPUW_ONLINE_PIPELINE", "NONE"},
                                           {"NPUW_WEIGHTS_BANK", ov::npuw::util::generate_random_string()}};
    if (m_mode == Mode::LANGUAGE_MODEL) {
        // Same choice as NPUW_LLM: with compiler DQ the i4 weights stay in the graph. DCOFF moves the
        // scale to the host and unpacks every folded layer's weights to f16 on each function call.
        if (npu_supports_compiler_dq(plugin)) {
            defaults.emplace("NPUW_DQ", "YES");
            defaults.emplace("NPUW_DQ_FULL", "NO");
            defaults.emplace("NPU_COMPILER_DYNAMIC_QUANTIZATION", "YES");
        } else {
            defaults.emplace("NPUW_DCOFF_TYPE", "f16");
            defaults.emplace("NPUW_DCOFF_SCALE", "YES");
        }
    }
    m_inner_props.insert(defaults.begin(), defaults.end());
    m_cfg.parseEnvVars();
    m_cfg.update(to_string_map(bagel_props));
    m_seq_buckets = parse_buckets(m_cfg.get<::intel_npu::NPUW_BAGEL_SEQ_BUCKETS>(), "NPUW_BAGEL_SEQ_BUCKETS", true);
    if (m_seq_buckets.empty()) {
        m_decode_seq_bucket = 2;
    } else {
        const auto decode_bucket = std::lower_bound(m_seq_buckets.begin(), m_seq_buckets.end(), 2);
        m_decode_seq_bucket = decode_bucket == m_seq_buckets.end() ? m_seq_buckets.back() : *decode_bucket;
    }
    m_kv_buckets = parse_buckets(m_cfg.get<::intel_npu::NPUW_BAGEL_KV_BUCKETS>(), "NPUW_BAGEL_KV_BUCKETS");
    m_fold_mask = m_cfg.get<::intel_npu::NPUW_BAGEL_FOLD_MASK>();
    m_max_lm_variants = static_cast<std::size_t>(m_cfg.get<::intel_npu::NPUW_BAGEL_MAX_LM_VARIANTS>());
    LOG_INFO("BagelCompiledModel: " << model->get_friendly_name() << " in "
                                    << (m_mode == Mode::LANGUAGE_MODEL ? "language-model" : "per-shape")
                                    << " mode; variants are compiled on first use.");
}

std::size_t ov::npuw::BagelCompiledModel::seq_bucket(std::size_t n) const {
    if (m_seq_buckets.empty()) {
        // Shape-agnostic auto-alignment: keep decode at 2 (with logits), coalesce short text prefills
        // into 256, and align larger bidirectional blocks (ViT) to 128 so any image resolution fits tightly
        if (n <= 2) {
            return 2;
        }
        if (n <= 256) {
            return 256;
        }
        constexpr std::size_t kAlign = 128;
        return ((n + kAlign - 1) / kAlign) * kAlign;
    }
    return pick_bucket(m_seq_buckets, n, "sequence length");
}

std::size_t ov::npuw::BagelCompiledModel::kv_bucket(std::size_t n) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return pick_bucket(m_kv_buckets, n, "KV length");
}

ov::SoPtr<ov::ICompiledModel> ov::npuw::BagelCompiledModel::compile_variant(
    const std::map<std::size_t, ov::PartialShape>& shapes,
    const std::string& tag,
    bool drop_logits,
    bool fold_mask) const {
    auto model = m_model->clone();
    model->reshape(shapes);
    if (m_mode == Mode::LANGUAGE_MODEL) {
        // Done on the static variant: only there can the index length be matched against the update rows
        const auto converted = convert_index_copy_to_scatter_update(model);
        LOG_INFO("BagelCompiledModel: converted " << converted << " index_copy ScatterElementsUpdate ops of variant "
                                                  << tag << " to ScatterUpdate");
        const auto trimmed = output_new_kv_only(model);
        LOG_INFO("BagelCompiledModel: trimmed " << trimmed << " present KV outputs of variant " << tag
                                                << " to new tokens only");
    }
    if (fold_mask) {
        const auto folded = fold_key_padding_mask(model);
        LOG_INFO("BagelCompiledModel: folded the attention mask into " << folded << " SDPA ops of variant " << tag);
    }
    if (drop_logits) {
        const auto results = model->get_results();
        const auto logits = std::find_if(results.begin(), results.end(), [](const auto& result) {
            return result->input_value(0).get_names().count("logits") > 0;
        });
        if (logits != results.end()) {
            model->remove_result(*logits);
        }
    }
    LOG_INFO("BagelCompiledModel: compiling " << m_model->get_friendly_name() << " variant " << tag);
    return ov::SoPtr<ov::ICompiledModel>(m_compiled_model_factory(model, get_plugin(), m_inner_props), nullptr);
}

bool ov::npuw::BagelCompiledModel::has_lm_variant(const LMKey& key) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_lm_variants.find(key) != m_lm_variants.end();
}

ov::SoPtr<ov::ICompiledModel> ov::npuw::BagelCompiledModel::lm_variant(const LMKey& key) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (auto it = m_lm_variants.find(key); it != m_lm_variants.end()) {
        it->second.last_use = ++m_lm_use_count;
        return it->second.model;
    }
    if (m_max_lm_variants > 0) {
        // Evict the least recently used variants before compiling the next one to bound peak memory
        while (m_lm_variants.size() >= m_max_lm_variants) {
            const auto oldest =
                std::min_element(m_lm_variants.begin(), m_lm_variants.end(), [](const auto& a, const auto& b) {
                    return a.second.last_use < b.second.last_use;
                });
            m_lm_variants.erase(oldest);
        }
    }
    const auto S = static_cast<int64_t>(key.seq);
    const auto G = static_cast<int64_t>(key.gen);
    const auto P = static_cast<int64_t>(key.kv);

    std::map<std::size_t, ov::PartialShape> shapes;
    const auto& inputs = m_model->inputs();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& in = inputs[i];
        const auto& name = in.get_any_name();
        const auto is = [&](const char* n) {
            return bagel::port_has_name(in, n);
        };
        auto shape = in.get_partial_shape();
        if (is("inputs_embeds")) {
            shape[0] = S;
        } else if (is("und_index")) {
            shape[0] = S - G;
        } else if (is("gen_index") || is("x_t") || is("vae_position_ids")) {
            shape[0] = G;
        } else if (is("position_ids")) {
            shape[0] = S;
        } else if (is("attention_mask")) {
            shape[2] = S;
            OPENVINO_ASSERT(S >= 0 && P >= 0 && P <= std::numeric_limits<int64_t>::max() - S,
                            "NPUW_BAGEL: combined KV and sequence buckets exceed the int64 shape range");
            shape[3] = P + S;
        } else if (bagel::port_has_prefix(in, "past_key_values.")) {
            shape[2] = P;
        }
        OPENVINO_ASSERT(shape.is_static(), "NPUW_BAGEL: no static shape rule for input ", name, " ", shape);
        shapes.emplace(i, shape);
    }

    std::stringstream tag;
    tag << "S=" << S << " n_gen=" << G << " P=" << P << (key.fold ? " folded mask" : "");
    // Only decode-sized calls read logits; for longer sequences the LM head output costs gigabytes
    auto compiled = compile_variant(shapes, tag.str(), key.seq > m_decode_seq_bucket, key.fold);
    m_lm_variants.emplace(key, CachedLMVariant{compiled, ++m_lm_use_count});
    return compiled;
}

ov::SoPtr<ov::ICompiledModel> ov::npuw::BagelCompiledModel::shape_variant(const ShapeKey& key) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (auto it = m_shape_variants.find(key); it != m_shape_variants.end()) {
        return it->second;
    }
    const auto& inputs = m_model->inputs();
    OPENVINO_ASSERT(key.size() == inputs.size(), "NPUW_BAGEL: expected ", inputs.size(), " input shapes");

    std::map<std::size_t, ov::PartialShape> shapes;
    std::stringstream tag;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        shapes.emplace(i, ov::PartialShape(key[i]));
        tag << (i ? " " : "") << key[i];
    }
    auto compiled = compile_variant(shapes, tag.str(), false, false);
    m_shape_variants.emplace(key, compiled);
    return compiled;
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::BagelCompiledModel::create_sync_infer_request() const {
    auto self = std::static_pointer_cast<const BagelCompiledModel>(shared_from_this());
    return std::make_shared<ov::npuw::BagelInferRequest>(std::move(self));
}

void ov::npuw::BagelCompiledModel::export_model(std::ostream&) const {
    OPENVINO_NOT_IMPLEMENTED;
}

std::shared_ptr<const ov::Model> ov::npuw::BagelCompiledModel::get_runtime_model() const {
    return m_model;
}

void ov::npuw::BagelCompiledModel::set_property(const ov::AnyMap& properties) {
    // Variants are NPUW compiled models, which accept only a few properties after compilation. The check comes
    // first and works the same before and after a variant exists, so a rejected value never changes the
    // properties later variants are compiled with
    std::optional<std::vector<std::size_t>> new_kv_buckets;
    ov::AnyMap inner_updates;
    const auto kv_buckets_key = ov::intel_npu::npuw::bagel::kv_buckets.name();
    for (const auto& item : properties) {
        if (item.first == kv_buckets_key) {
            new_kv_buckets = parse_buckets(item.second.as<std::string>(), kv_buckets_key);
            continue;
        }
        OPENVINO_ASSERT(ov::npuw::CompiledModel::is_runtime_mutable_property(item.first),
                        "NPUW_BAGEL: '",
                        item.first,
                        "' cannot be changed after the model is compiled");
        if (item.first == ov::hint::model_priority.name()) {
            static_cast<void>(item.second.as<ov::hint::Priority>());
        }
        inner_updates.emplace(item.first, item.second);
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (new_kv_buckets) {
        m_kv_buckets = std::move(*new_kv_buckets);
    }
    if (!inner_updates.empty()) {
        for (auto& item : m_lm_variants) {
            item.second.model->set_property(inner_updates);
        }
        for (auto& item : m_shape_variants) {
            item.second->set_property(inner_updates);
        }
        for (const auto& [key, value] : inner_updates) {
            m_inner_props[key] = value;
        }
    }
}

ov::Any ov::npuw::BagelCompiledModel::get_property(const std::string& name) const {
    if (name == ov::model_name.name()) {
        return m_model->get_friendly_name();
    }
    if (name == ov::optimal_number_of_infer_requests.name()) {
        // Same as the NPUW compiled model; variants are compiled on first use, so nothing is queried from them
        return 1u;
    }
    if (name == ov::supported_properties.name()) {
        return std::vector<ov::PropertyName>{
            ov::model_name,
            ov::optimal_number_of_infer_requests,
            ov::supported_properties,
            ov::PropertyName(ov::hint::model_priority.name(), ov::PropertyMutability::RW),
            ov::PropertyName(ov::intel_npu::npuw::bagel::kv_buckets.name(), ov::PropertyMutability::RW)};
    }
    if (name == ov::hint::model_priority.name()) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (auto it = m_inner_props.find(name); it != m_inner_props.end()) {
                return it->second.as<ov::hint::Priority>();
            }
        }
        return get_plugin()->get_property(name, ov::AnyMap{});
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (name == ov::intel_npu::npuw::bagel::kv_buckets.name()) {
        std::stringstream ss;
        for (std::size_t i = 0; i < m_kv_buckets.size(); ++i) {
            if (i > 0) {
                ss << ',';
            }
            ss << m_kv_buckets[i];
        }
        return ss.str();
    }
    if (auto it = m_inner_props.find(name); it != m_inner_props.end()) {
        return it->second;
    }
    OPENVINO_THROW("NPUW_BAGEL: unsupported property ", name);
}
