// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bagel_compiled_model.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>

#include "bagel_infer_request.hpp"
#include "bagel_utils.hpp"
#include "intel_npu/config/npuw.hpp"
#include "npuw/llm_compiled_model_utils.hpp"
#include "npuw/logging.hpp"
#include "npuw/util.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/properties.hpp"
#include "transformations/convert_index_copy_to_scatter_update.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/fold_key_padding_mask.hpp"
#include "transformations/output_new_kv_only.hpp"
#include "transformations/remove_result_by_name.hpp"

namespace {

bool is_bagel_key(const std::string& key) {
    return ov::npuw::util::starts_with(key, "NPUW_BAGEL");
}

std::vector<std::size_t> parse_buckets(const std::string& buckets_str, const char* option, bool allow_empty = false) {
    std::vector<std::size_t> buckets;
    std::stringstream ss(buckets_str);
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
                        buckets_str,
                        "'");
        buckets.push_back(static_cast<std::size_t>(value));
    }
    OPENVINO_ASSERT(allow_empty || !buckets.empty(), option, " must list at least one size, got '", buckets_str, "'");
    std::sort(buckets.begin(), buckets.end());
    buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
    return buckets;
}

std::size_t pick_bucket(const std::vector<std::size_t>& buckets, std::size_t n, const char* what) {
    const auto it = std::lower_bound(buckets.begin(), buckets.end(), n);
    OPENVINO_ASSERT(it != buckets.end(), "NPUW_BAGEL: ", what, " ", n, " exceeds the largest bucket ", buckets.back());
    return *it;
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
      m_model(model->clone()),
      m_core(plugin->get_core()),
      m_mode(util::has_input(model, "und_index") && util::has_input(model, "gen_index") ? Mode::LANGUAGE_MODEL
                                                                                        : Mode::PER_SHAPE),
      m_options_desc(std::make_shared<::intel_npu::OptionsDesc>()),
      m_cfg(m_options_desc) {
    // Convert BF16 constants to FP16 once on the shared template model while preserving BF16 input/output
    // boundary types, so every compiled variant cloned from m_model keeps matching ports and shares the
    // same converted FP16 Constant buffers in NPUW_WEIGHTS_BANK.
    ov::pass::ConvertPrecision(ov::element::bf16, ov::element::f16, type_to_fuse_map{}, false, false)
        .run_on_model(m_model);
    ::intel_npu::registerNPUWBagelOptions(*m_options_desc);

    ov::AnyMap bagel_props;
    for (const auto& [key, value] : properties) {
        (is_bagel_key(key) ? bagel_props : m_inner_props).emplace(key, value);
    }
    if (const auto it = m_inner_props.find(ov::cache_dir.name()); it != m_inner_props.end()) {
        const auto cache_dir = it->second.as<std::string>();
        m_inner_props.erase(it);
        if (!cache_dir.empty() && m_inner_props.count(ov::intel_npu::npuw::cache_dir.name()) == 0) {
            m_inner_props.emplace(ov::intel_npu::npuw::cache_dir.name(), cache_dir);
        }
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
        const auto npudesc = util::extract_npu_descriptor(plugin, m_inner_props);
        if (npudesc && npudesc->compiler_dq) {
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
    for (const auto& [key, value] : bagel_props) {
        m_cfg.update(key, value);
    }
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
    m_max_shape_variants = m_max_lm_variants > 0 ? m_max_lm_variants : kDefaultMaxShapeVariants;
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

std::shared_ptr<ov::Model> ov::npuw::BagelCompiledModel::prepare_variant(
    const std::map<std::size_t, ov::PartialShape>& shapes,
    const std::string& tag,
    bool drop_logits,
    bool fold_mask,
    bool* folded) const {
    auto model = m_model->clone();
    model->reshape(shapes);

    ov::pass::Manager manager("NPUW:Bagel:" + tag);
    if (m_mode == Mode::LANGUAGE_MODEL) {
        // Done on the static variant: only there can the index length be matched against the update rows
        manager.register_pass<bagel::ConvertIndexCopyToScatterUpdate>();
        manager.register_pass<bagel::OutputNewKVOnly>();
    }
    if (drop_logits) {
        manager.register_pass<bagel::RemoveResultByName>("logits");
    }
    manager.run_passes(model);

    bool mask_folded = false;
    if (fold_mask) {
        ov::pass::Manager fold_manager("NPUW:Bagel:FoldKeyPaddingMask:" + tag);
        fold_manager.register_pass<bagel::FoldKeyPaddingMask>();
        mask_folded = fold_manager.run_passes(model);
    }
    if (folded != nullptr) {
        *folded = mask_folded;
    }
    return model;
}

ov::SoPtr<ov::ICompiledModel> ov::npuw::BagelCompiledModel::compile_variant(const std::shared_ptr<ov::Model>& model,
                                                                            const std::string& tag) const {
    LOG_INFO("BagelCompiledModel: compiling " << m_model->get_friendly_name() << " variant " << tag);
    return ov::SoPtr<ov::ICompiledModel>(m_compiled_model_factory(model, get_plugin(), m_inner_props), nullptr);
}

bool ov::npuw::BagelCompiledModel::has_lm_variant(const LMKey& key) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    const LMKey unfolded_key{key.seq, key.gen, key.kv, false};
    const LMKey effective_key = key.fold && m_unfoldable_lm_keys.count(unfolded_key) > 0 ? unfolded_key : key;
    return m_lm_variants.find(effective_key) != m_lm_variants.end();
}

bool ov::npuw::BagelCompiledModel::is_folded_lm_variant(const LMKey& key) const {
    if (!key.fold) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_unfoldable_lm_keys.count(LMKey{key.seq, key.gen, key.kv, false}) == 0;
}

bool ov::npuw::BagelCompiledModel::has_shape_variant(const ShapeKey& key) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_shape_variants.find(key) != m_shape_variants.end();
}

ov::SoPtr<ov::ICompiledModel> ov::npuw::BagelCompiledModel::lm_variant(const LMKey& key) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    const LMKey unfolded_key{key.seq, key.gen, key.kv, false};
    const LMKey lookup_key = key.fold && m_unfoldable_lm_keys.count(unfolded_key) > 0 ? unfolded_key : key;
    if (auto it = m_lm_variants.find(lookup_key); it != m_lm_variants.end()) {
        it->second.last_use = ++m_lm_use_count;
        return it->second.model;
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
    tag << "S=" << S << " n_gen=" << G << " P=" << P << (lookup_key.fold ? " folded mask" : "");
    // Only decode-sized calls read logits; for longer sequences the LM head output costs gigabytes
    bool folded = false;
    auto prepared = prepare_variant(shapes, tag.str(), key.seq > m_decode_seq_bucket, lookup_key.fold, &folded);

    LMKey store_key = lookup_key;
    if (lookup_key.fold && !folded) {
        // Folding changed no SDPA nodes, so the graph is identical to the unfolded variant
        m_unfoldable_lm_keys.insert(unfolded_key);
        store_key = unfolded_key;
        if (auto it = m_lm_variants.find(store_key); it != m_lm_variants.end()) {
            it->second.last_use = ++m_lm_use_count;
            return it->second.model;
        }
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

    std::stringstream compile_tag;
    compile_tag << "S=" << S << " n_gen=" << G << " P=" << P << (store_key.fold ? " folded mask" : "");
    auto compiled = compile_variant(prepared, compile_tag.str());
    m_lm_variants.emplace(store_key, CachedVariant{compiled, ++m_lm_use_count});
    return compiled;
}

ov::SoPtr<ov::ICompiledModel> ov::npuw::BagelCompiledModel::shape_variant(const ShapeKey& key) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (auto it = m_shape_variants.find(key); it != m_shape_variants.end()) {
        it->second.last_use = ++m_shape_use_count;
        return it->second.model;
    }
    const auto& inputs = m_model->inputs();
    OPENVINO_ASSERT(key.size() == inputs.size(), "NPUW_BAGEL: expected ", inputs.size(), " input shapes");

    // Evict the least recently used variants before compiling the next one to bound retention across resolution sweeps
    while (m_shape_variants.size() >= m_max_shape_variants) {
        const auto oldest =
            std::min_element(m_shape_variants.begin(), m_shape_variants.end(), [](const auto& a, const auto& b) {
                return a.second.last_use < b.second.last_use;
            });
        m_shape_variants.erase(oldest);
    }

    std::map<std::size_t, ov::PartialShape> shapes;
    std::stringstream tag;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        shapes.emplace(i, ov::PartialShape(key[i]));
        tag << (i ? " " : "") << key[i];
    }
    auto prepared = prepare_variant(shapes, tag.str(), false, false);
    auto compiled = compile_variant(prepared, tag.str());
    m_shape_variants.emplace(key, CachedVariant{compiled, ++m_shape_use_count});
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
            item.second.model->set_property(inner_updates);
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
