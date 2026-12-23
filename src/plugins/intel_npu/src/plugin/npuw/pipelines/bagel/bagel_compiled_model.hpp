// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "intel_npu/config/config.hpp"
#include "npuw/compiled_model.hpp"
#include "openvino/runtime/icore.hpp"

namespace ov {
namespace npuw {

// Runs a dynamic-shape BAGEL submodel through static NPUW variants compiled on first use.
//
// The MoT language model (detected by its und_index/gen_index inputs) is padded to sequence and
// KV-length buckets: padded KV slots and rows are masked, calls without generation tokens get one
// masked dummy generation token, and outputs are cropped back to the real shapes. Any other model
// (vision encoder, VAE) gets one static variant per distinct input-shape signature.
class BagelCompiledModel : public ov::npuw::ICompiledModel {
public:
    enum class Mode { LANGUAGE_MODEL, PER_SHAPE };

    // Language model variant: padded sequence length, generation token count, padded KV length
    struct LMKey {
        std::size_t seq;
        std::size_t gen;
        std::size_t kv;
        // The attention mask is folded into Q.K^T (see folds_mask() and mask_can_be_folded())
        bool fold = false;
        bool operator<(const LMKey& other) const {
            return std::tie(seq, gen, kv, fold) < std::tie(other.seq, other.gen, other.kv, other.fold);
        }
    };
    using ShapeKey = std::vector<ov::Shape>;

    // Factory type for compiling the static variants. The default builds a plain NPUW CompiledModel;
    // tests may inject a factory to stub the compilation stage.
    using CompiledModelFactory =
        std::function<std::shared_ptr<ov::ICompiledModel>(const std::shared_ptr<ov::Model>&,
                                                          const std::shared_ptr<const ov::IPlugin>&,
                                                          const ov::AnyMap&)>;

    static std::shared_ptr<ov::ICompiledModel> make_compiled_model(const std::shared_ptr<ov::Model>& model,
                                                                   const std::shared_ptr<const ov::IPlugin>& plugin,
                                                                   const ov::AnyMap& properties);

    BagelCompiledModel(const std::shared_ptr<ov::Model>& model,
                       const std::shared_ptr<const ov::IPlugin>& plugin,
                       const ov::AnyMap& properties,
                       CompiledModelFactory factory = make_compiled_model);

    void export_model(std::ostream& model) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;
    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;

    Mode mode() const noexcept {
        return m_mode;
    }
    std::size_t seq_bucket(std::size_t n) const;
    std::size_t kv_bucket(std::size_t n) const;
    // Variants with several generation tokens only see full-attention masks, whose rows are all equal
    bool folds_mask(std::size_t n_gen) const noexcept {
        return m_fold_mask && n_gen > 1;
    }
    static constexpr std::size_t kDefaultMaxShapeVariants = 4;

    std::size_t max_lm_variants() const noexcept {
        return m_max_lm_variants;
    }
    std::size_t max_shape_variants() const noexcept {
        return m_max_shape_variants;
    }
    bool has_lm_variant(const LMKey& key) const;
    bool is_folded_lm_variant(const LMKey& key) const;
    bool has_shape_variant(const ShapeKey& key) const;

    ov::SoPtr<ov::ICompiledModel> lm_variant(const LMKey& key) const;
    ov::SoPtr<ov::ICompiledModel> shape_variant(const ShapeKey& key) const;

private:
    struct CachedVariant {
        ov::SoPtr<ov::ICompiledModel> model;
        std::uint64_t last_use = 0;
    };

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;
    std::shared_ptr<ov::Model> prepare_variant(const std::map<std::size_t, ov::PartialShape>& shapes,
                                               const std::string& tag,
                                               bool drop_logits,
                                               bool fold_mask,
                                               bool* folded = nullptr) const;
    ov::SoPtr<ov::ICompiledModel> compile_variant(const std::shared_ptr<ov::Model>& model,
                                                  const std::string& tag) const;

    CompiledModelFactory m_compiled_model_factory;
    std::shared_ptr<ov::Model> m_model;
    // Variants are compiled after compile_model() returns, when the user may have released the Core
    std::shared_ptr<ov::ICore> m_core;
    Mode m_mode;
    ov::AnyMap m_inner_props;
    std::vector<std::size_t> m_seq_buckets;
    // The sequence bucket of a decode call (one token plus the dummy generation token); variants of larger
    // sequences do not compute logits
    std::size_t m_decode_seq_bucket = 0;
    std::vector<std::size_t> m_kv_buckets;
    bool m_fold_mask = false;
    std::size_t m_max_lm_variants = 0;
    std::size_t m_max_shape_variants = kDefaultMaxShapeVariants;

    std::shared_ptr<::intel_npu::OptionsDesc> m_options_desc;
    ::intel_npu::Config m_cfg;

    mutable std::mutex m_mutex;
    mutable std::map<LMKey, CachedVariant> m_lm_variants;
    mutable std::set<LMKey> m_unfoldable_lm_keys;
    mutable std::uint64_t m_lm_use_count = 0;
    mutable std::map<ShapeKey, CachedVariant> m_shape_variants;
    mutable std::uint64_t m_shape_use_count = 0;
};

}  // namespace npuw
}  // namespace ov
