// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../llm_rope_rows.hpp"
#include "openvino/pass/pattern/multi_matcher.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov ::npuw ::patterns ::pre_compute {

class RopePatternDesc {
protected:
    std::function<void(const ov::pass::pattern::PatternValueMap& map_sin,
                       const ov::pass::pattern::PatternValueMap& map_cos)>
        bind_match;

public:
    std::shared_ptr<ov::Node> matched_inv_freq;
    std::shared_ptr<ov::Node> matched_position_ids;
    std::shared_ptr<ov::Node> matched_sin;
    std::shared_ptr<ov::Node> matched_cos;
    std::shared_ptr<ov::Node> matched_concat;
    bool duplicate_freqs = false;
    // bind_match can set this to false to veto a structurally-matched but semantically
    // invalid subgraph (e.g. a non-duplicating Concat) - MultiMatcher::Callback
    // returns void, so this is the only way to stop transform_cb from running.
    bool accept_match = true;

    std::function<void()> transform_cb;

    // Support models with multiple independent RoPE blocks (e.g. hybrid/sliding window
    // attention): binds and transforms every match found for (output_sin, output_cos).
    ov::pass::MultiMatcher::Callback make_matcher_callback(const std::shared_ptr<ov::Node>& output_sin,
                                                           const std::shared_ptr<ov::Node>& output_cos) {
        return [this, output_sin, output_cos](const auto& matches) {
            // MultiMatcher reports only the roots that matched: a model can have only Sin or only Cos matches.
            const auto sin_it = matches.find(output_sin);
            const auto cos_it = matches.find(output_cos);
            if (sin_it == matches.end() || cos_it == matches.end()) {
                return;
            }
            const auto& sin_matches = sin_it->second;
            const auto& cos_matches = cos_it->second;

            std::unordered_map<ov::Node*, const ov::pass::pattern::PatternValueMap*> cos_by_shared_input;
            for (const auto& cos_match : cos_matches) {
                cos_by_shared_input[cos_match.at(output_cos).get_node()->input_value(0).get_node()] = &cos_match;
            }

            for (const auto& sin_match : sin_matches) {
                auto* shared_input = sin_match.at(output_sin).get_node()->input_value(0).get_node();
                auto it = cos_by_shared_input.find(shared_input);
                if (it == cos_by_shared_input.end()) {
                    continue;  // no matching Cos for this Sin - leave it untouched
                }
                accept_match = true;
                bind_match(sin_match, *it->second);
                if (accept_match) {
                    transform_cb();
                }
            }
        };
    }
};

class LongRopePatternDesc : public RopePatternDesc {
public:
    std::shared_ptr<ov::Node> matched_inv_freq_long;
    std::shared_ptr<ov::Node> matched_context_limit;
    // The constant added to max(position_ids) before comparing against the context limit.
    std::shared_ptr<ov::Node> matched_cond_offset;
    std::shared_ptr<ov::Node> matched_cond;
    std::shared_ptr<ov::Node> max_pos_id;
};

class LongRopev5PatternDesc : public RopePatternDesc {
public:
    std::shared_ptr<ov::Node> matched_short_factor;
    std::shared_ptr<ov::Node> matched_long_factor;
    std::shared_ptr<ov::Node> matched_context_limit;
    // The constant added to max(position_ids) before comparing against the context limit.
    std::shared_ptr<ov::Node> matched_cond_offset;
    std::shared_ptr<ov::Node> matched_cond;
    std::shared_ptr<ov::Node> max_pos_id;
    std::shared_ptr<ov::Node> matched_multiply_const;
    std::shared_ptr<ov::Node> matched_power_const;
};

class RopePatternLLama2 : public RopePatternDesc {
    ov::pass::MultiMatcher matcher;

public:
    using RopePatternDesc::transform_cb;
    // host_rows: match only Sin/Cos with a static [1, S, D] output, which RopeCache can feed from the host.
    explicit RopePatternLLama2(bool host_rows = false);
    bool run_on_model(const std::shared_ptr<ov::Model>& m) {
        return matcher.run_on_model(m);
    }
};

class LongRopePatternPhi : public LongRopePatternDesc {
    ov::pass::MultiMatcher matcher;

public:
    using LongRopePatternDesc::transform_cb;
    explicit LongRopePatternPhi(bool host_rows = false);
    bool run_on_model(const std::shared_ptr<ov::Model>& m) {
        return matcher.run_on_model(m);
    }
};

class LongRopePatternPhi_v5 : public LongRopev5PatternDesc {
    ov::pass::MultiMatcher matcher;

public:
    using LongRopev5PatternDesc::transform_cb;
    explicit LongRopePatternPhi_v5(bool host_rows = false);
    bool run_on_model(const std::shared_ptr<ov::Model>& m) {
        return matcher.run_on_model(m);
    }
};

// Runs the LongRoPE patterns (LongRopePatternPhi_v5, then LongRopePatternPhi) on the
// model and, if one matches, extracts the original_max_position_embeddings context
// limit constant it captures. Returns std::nullopt if neither pattern matches.
std::optional<uint64_t> extract_longrope_context_limit(const std::shared_ptr<ov::Model>& model);

constexpr const char* rope_input_prefix = "npuw_rope_";
constexpr const char* rope_cos_prefix = "npuw_rope_cos_";
constexpr const char* rope_sin_prefix = "npuw_rope_sin_";

class RopeCacheMatcher {
public:
    RopeCacheMatcher(const std::shared_ptr<ov::Model>& m, std::vector<rope::BlockDesc>& blocks);
};

// TODO: not used - only in tests
// matches inverse freq tensor
class RopeInverseFreq {
public:
    using CPtr = std::shared_ptr<ov::op::v0::Constant>;
    using Results = std::reference_wrapper<std::vector<CPtr>>;

    RopeInverseFreq(Results need_freq_consts, const std::shared_ptr<ov::Model>& m);
};

class RopeCache : public ov::pass::ModelPass {
    std::vector<rope::BlockDesc> m_blocks;

public:
    OPENVINO_MODEL_PASS_RTTI("npuw::patterns::precompute::Rope");
    /*
     * Replaces position_ids -> Sin/Cos with host-fed f16 Parameters -> Convert.
     * Host f32 position arithmetic avoids fp16 position rounding above 2048.
     */
    bool run_on_model(const std::shared_ptr<ov::Model>& m) override;

    const std::vector<rope::BlockDesc>& blocks() const {
        return m_blocks;
    }
};
// NOLINTNEXTLINE(readability/namespace)
}  // namespace ov::npuw::patterns::pre_compute
