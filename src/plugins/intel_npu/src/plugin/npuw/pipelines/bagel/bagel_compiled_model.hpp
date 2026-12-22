// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "intel_npu/config/config.hpp"
#include "npuw/compiled_model.hpp"
#include "npuw/util.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/icore.hpp"

namespace ov {
namespace npuw {
namespace bagel {

// A tensor can carry several names, so the BAGEL shape and crop rules match against all of them
inline bool port_has_name(const ov::Output<const ov::Node>& port, const std::string& name) {
    return port.get_names().count(name) > 0;
}

inline bool port_has_prefix(const ov::Output<const ov::Node>& port, const std::string& prefix) {
    const auto& names = port.get_names();
    return std::any_of(names.begin(), names.end(), [&](const std::string& n) {
        return ov::npuw::util::starts_with(n, prefix);
    });
}

// fp16 lowest: the lower bound of supported finite shifted biases in variant masks
constexpr float kMaskedOut = -65504.0f;

// The softmax does not change when a constant is added to a whole row of the mask, so variants get rows shifted
// to a maximum of 0. Clamping to the fp16 lowest alone would erase the differences between large finite biases
// such as -70000 and -70001. The shift is the largest finite value of the row, or 0 if it has none
inline float mask_row_shift(const float* row, std::size_t cols) {
    float shift = -std::numeric_limits<float>::infinity();
    for (std::size_t c = 0; c < cols; ++c) {
        if (std::isfinite(row[c]) && row[c] > shift) {
            shift = row[c];
        }
    }
    return std::isfinite(shift) ? shift : 0.0f;
}

// True when `value` (after subtracting `shift`) fits in the fp16 mask range without clamping, or is -inf
// (hard-masked out). Finite biases whose per-row spread exceeds 65504 would be silently altered by clamping
// when cancelled against large attention scores, so they are rejected instead
inline bool variant_bias_in_range(float value, float shift) {
    if (value == -std::numeric_limits<float>::infinity()) {
        return true;
    }
    if (!std::isfinite(value) || !std::isfinite(shift)) {
        return false;
    }
    const double shifted = static_cast<double>(value) - static_cast<double>(shift);
    return shifted >= static_cast<double>(kMaskedOut) && shifted <= -static_cast<double>(kMaskedOut);
}

// A mask value as a variant sees it: -inf is preserved verbatim so hard-masked keys stay excluded even against
// large attention scores, and finite values are shifted by the row shift without clamping. Throws if the shifted
// value is outside the fp16 range (or is NaN / +inf)
inline float to_variant_bias(float value, float shift) {
    if (value == -std::numeric_limits<float>::infinity()) {
        return -std::numeric_limits<float>::infinity();
    }
    OPENVINO_ASSERT(variant_bias_in_range(value, shift),
                    "NPUW_BAGEL: attention_mask bias ",
                    value,
                    " (shifted by ",
                    shift,
                    ") exceeds the supported fp16 range [",
                    kMaskedOut,
                    ", ",
                    -kMaskedOut,
                    "]");
    return static_cast<float>(static_cast<double>(value) - static_cast<double>(shift));
}

// True when every row of `mask` can be represented in the fp16 variant mask without clamping any finite bias
inline bool mask_in_range(const float* mask, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        const auto* row = mask + r * cols;
        const auto shift = mask_row_shift(row, cols);
        for (std::size_t c = 0; c < cols; ++c) {
            if (!variant_bias_in_range(row[c], shift)) {
                return false;
            }
        }
    }
    return true;
}

// A folded variant adds one mask row to every score row, as a column of K scaled by sqrt(E + 1). The bias is
// clamped to +-kFoldedMaskBiasLimit there, which keeps that column within fp16 range for E up to ~4000
constexpr float kFoldedMaskBiasLimit = 512.0f;

// Folding is exact only if nothing is clamped: the attention scores are added to the biases before the softmax and
// are not bounded, so a clamped bias can change the probabilities. Masks with such entries, including the -inf
// like padding of KV slots, keep the variant with the mask input. All rows must also be equal
inline bool mask_can_be_folded(const float* mask, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) {
        return false;
    }
    for (std::size_t r = 1; r < rows; ++r) {
        if (std::memcmp(mask, mask + r * cols, cols * sizeof(float)) != 0) {
            return false;
        }
    }
    for (std::size_t c = 0; c < cols; ++c) {
        if (!(std::fabs(mask[c]) <= kFoldedMaskBiasLimit)) {  // also rejects NaN and infinities
            return false;
        }
    }
    return true;
}

}  // namespace bagel
}  // namespace npuw
}  // namespace ov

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
    std::size_t max_lm_variants() const noexcept {
        return m_max_lm_variants;
    }
    bool has_lm_variant(const LMKey& key) const;

    ov::SoPtr<ov::ICompiledModel> lm_variant(const LMKey& key) const;
    ov::SoPtr<ov::ICompiledModel> shape_variant(const ShapeKey& key) const;

private:
    struct CachedLMVariant {
        ov::SoPtr<ov::ICompiledModel> model;
        std::uint64_t last_use = 0;
    };

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;
    ov::SoPtr<ov::ICompiledModel> compile_variant(const std::map<std::size_t, ov::PartialShape>& shapes,
                                                  const std::string& tag,
                                                  bool drop_logits,
                                                  bool fold_mask) const;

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

    std::shared_ptr<::intel_npu::OptionsDesc> m_options_desc;
    ::intel_npu::Config m_cfg;

    mutable std::mutex m_mutex;
    mutable std::map<LMKey, CachedLMVariant> m_lm_variants;
    mutable std::uint64_t m_lm_use_count = 0;
    mutable std::map<ShapeKey, ov::SoPtr<ov::ICompiledModel>> m_shape_variants;
};

}  // namespace npuw
}  // namespace ov
