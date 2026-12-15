// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/paged_attention/paged_qsa_indexer_fusion.hpp"

#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/paged_qsa_indexer.hpp"
#include "openvino/op/qsa_indexer.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/pass/node_registry.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::pass {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace op_internal = ov::op::internal;
using QSAIndexerInputIdx = op_internal::QSAIndexer::InputIdx;
using QSAIndexerOutputIdx = op_internal::QSAIndexer::OutputIdx;
using PagedQSAIndexerInputIdx = op_internal::PagedQSAIndexer::InputIdx;

namespace {

constexpr size_t heads_axis = 2;

op_internal::PagedQSAIndexer::Config paged_config_from(const op_internal::QSAIndexer::Config& config) {
    op_internal::PagedQSAIndexer::Config result;
    result.key_block_size = config.key_block_size;
    result.block_topk = config.block_topk;
    result.num_selection_heads = config.num_selection_heads;
    result.dsa_kpool = config.dsa_kpool;
    result.indexer_rotary_dim = config.indexer_rotary_dim;
    result.indexer_head_dim = config.indexer_head_dim;
    result.epsilon = config.epsilon;
    result.scale = op_internal::QSAIndexer::effective_scale(config);
    result.query_norm = config.query_norm;
    result.query_rope = config.query_rope;
    return result;
}

// The dense states are read from variables, directly or through the beam Gather, in the FuseQSAIndexer layout.
std::shared_ptr<ov::Node> read_state(const std::shared_ptr<ov::Node>& p_read_value) {
    using namespace ov::pass::pattern;
    return optional<ov::op::v8::Gather>({p_read_value, any_input(), any_input()});
}

// The [-1, width] adapters of the query and the raw keys require static nonzero head counts whose flattened
// widths fit in int64_t. A row of one head is at most `row_scale` * indexer_head_dim wide.
bool has_flattenable_heads(const ov::Output<ov::Node>& output, size_t row_scale) {
    const auto indexer = ov::as_type_ptr<op_internal::QSAIndexer>(output.get_node_shared_ptr());
    OPENVINO_ASSERT(indexer, "PagedQSAIndexerFusion: matched node is expected to be QSAIndexer");
    const auto max_heads =
        static_cast<size_t>(std::numeric_limits<int64_t>::max()) / (row_scale * indexer->get_config().indexer_head_dim);
    for (const auto input : {QSAIndexerInputIdx::INDEX_QUERY, QSAIndexerInputIdx::RAW_INDEX_KEYS}) {
        const auto& shape = indexer->get_input_partial_shape(input);
        if (shape.rank().is_dynamic() || shape[heads_axis].is_dynamic()) {
            return false;
        }
        const auto heads = shape[heads_axis].get_length();
        if (heads == 0 || static_cast<size_t>(heads) > max_heads) {
            return false;
        }
    }
    return true;
}

// The conversion shared by PagedQSAIndexerFusion and PagedDSAIndexerFusion. A mode chooses the raw key row width
// and fills the remaining PagedQSAIndexer inputs in mode_inputs.
class PagedIndexerFusion {
public:
    /// \param raw_head_dim Width of a raw key row of one index key head.
    PagedIndexerFusion(const std::shared_ptr<op_internal::QSAIndexer>& indexer,
                       paged_attention::PaParams& pa_params,
                       size_t layer,
                       int64_t raw_head_dim)
        : m_indexer(indexer),
          m_pa_params(pa_params),
          m_layer(std::to_string(layer)),
          m_raw_head_dim(raw_head_dim),
          m_query(indexer->input_value(QSAIndexerInputIdx::INDEX_QUERY)),
          m_raw_keys(indexer->input_value(QSAIndexerInputIdx::RAW_INDEX_KEYS)) {}

    /// [B, L, ...] to [B * L, width], for a nonzero width.
    ov::Output<ov::Node> flatten(const ov::Output<ov::Node>& data, int64_t width) {
        return m_rg.make<v1::Reshape>(data,
                                      v0::Constant::create(ov::element::i64, ov::Shape{2}, {int64_t{-1}, width}),
                                      false);
    }

    /// [B, L, ...] to [B * L, width] with B * L taken from the query shape, so it also works for a zero width.
    ov::Output<ov::Node> flatten_tokens(const ov::Output<ov::Node>& data, int64_t width) {
        const auto bl = m_rg.make<ov::op::v8::Gather>(m_rg.make<ov::op::v3::ShapeOf>(m_query, ov::element::i64),
                                                      v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1}),
                                                      v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        const auto tokens =
            m_rg.make<v1::ReduceProd>(bl, v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}), true);
        const auto shape = m_rg.make<v0::Concat>(
            ov::OutputVector{tokens, v0::Constant::create(ov::element::i64, ov::Shape{1}, {width})},
            0);
        return m_rg.make<v1::Reshape>(data, shape, false);
    }

    /// Builds PagedQSAIndexer, restores its selections to the dense layout and passes the dense states through.
    /// `mode_inputs` holds every PagedQSAIndexer input; the shared ones are filled here.
    std::shared_ptr<op_internal::PagedQSAIndexer> fuse(ov::OutputVector mode_inputs) {
        const auto& config = m_indexer->get_config();
        const auto query_heads = m_query.get_partial_shape()[heads_axis].get_length();
        const auto key_heads = m_raw_keys.get_partial_shape()[heads_axis].get_length();
        const auto head_dim = static_cast<int64_t>(config.indexer_head_dim);
        const auto rotary_dim = static_cast<int64_t>(config.indexer_rotary_dim);

        m_pa_params.add("past_lens", ov::element::i32, ov::PartialShape{-1});
        m_pa_params.add("subsequence_begins", ov::element::i32, ov::PartialShape{-1});
        m_pa_params.add("block_indices", ov::element::i32, ov::PartialShape{-1});
        m_pa_params.add("block_indices_begins", ov::element::i32, ov::PartialShape{-1});

        // The caches use the main KV page table, so the page dimensions are dynamic. Keep cache precision dynamic;
        // PagedQSAIndexer accepts cache precision independently of the floating-point activation precision.
        const auto add_cache = [&](const std::string& name, const ov::PartialShape& shape) {
            const auto cache = m_pa_params.add(name + "." + m_layer, ov::element::dynamic, shape);
            enable_keep_const_precision(cache);
            return cache;
        };
        const auto index_key_cache = add_cache("index_key_cache", {-1, key_heads, -1, m_raw_head_dim});
        const auto index_block_rope_cache = add_cache("index_block_rope_cache", {-1, -1, 2 * rotary_dim});
        const auto block_index_keys_cache = add_cache("block_index_keys_cache", {-1, key_heads, -1, head_dim});

        mode_inputs[PagedQSAIndexerInputIdx::INDEX_QUERY] = flatten(m_query, query_heads * head_dim);
        mode_inputs[PagedQSAIndexerInputIdx::RAW_INDEX_KEYS] = flatten(m_raw_keys, key_heads * m_raw_head_dim);
        mode_inputs[PagedQSAIndexerInputIdx::Q_NORM_WEIGHT] = m_indexer->input_value(QSAIndexerInputIdx::Q_NORM_WEIGHT);
        mode_inputs[PagedQSAIndexerInputIdx::K_NORM_WEIGHT] = m_indexer->input_value(QSAIndexerInputIdx::K_NORM_WEIGHT);
        mode_inputs[PagedQSAIndexerInputIdx::PAST_LENS] = m_pa_params["past_lens"];
        mode_inputs[PagedQSAIndexerInputIdx::SUBSEQUENCE_BEGINS] = m_pa_params["subsequence_begins"];
        mode_inputs[PagedQSAIndexerInputIdx::BLOCK_INDICES] = m_pa_params["block_indices"];
        mode_inputs[PagedQSAIndexerInputIdx::BLOCK_INDICES_BEGINS] = m_pa_params["block_indices_begins"];
        mode_inputs[PagedQSAIndexerInputIdx::INDEX_KEY_CACHE] = index_key_cache;
        mode_inputs[PagedQSAIndexerInputIdx::INDEX_BLOCK_ROPE_CACHE] = index_block_rope_cache;
        mode_inputs[PagedQSAIndexerInputIdx::BLOCK_INDEX_KEYS_CACHE] = block_index_keys_cache;

        const auto paged = m_rg.make<op_internal::PagedQSAIndexer>(mode_inputs, paged_config_from(config));
        paged->set_friendly_name(m_indexer->get_friendly_name());

        // The token-major selections [B * L, S, ...] are restored to the QSAIndexer layout [B, S, L, ...].
        const auto batch_and_length =
            ov::op::util::node_to_get_shape_value_of_indices_from_shape_source(m_query, {0, 1});
        const auto selection_heads = static_cast<int64_t>(config.num_selection_heads);
        const auto restore = [&](size_t output, const std::vector<int64_t>& tail, const std::vector<int64_t>& order) {
            const auto shape = m_rg.make<v0::Concat>(
                ov::OutputVector{batch_and_length,
                                 v0::Constant::create(ov::element::i64, ov::Shape{tail.size()}, tail)},
                0);
            const auto token_major = m_rg.make<v1::Reshape>(paged->output(output), shape, false);
            return m_rg.make<v1::Transpose>(token_major,
                                            v0::Constant::create(ov::element::i64, ov::Shape{order.size()}, order));
        };
        const auto indices = restore(0, {selection_heads, static_cast<int64_t>(config.block_topk)}, {0, 2, 1, 3});
        const auto count = restore(1, {selection_heads}, {0, 2, 1});
        m_rg.add(batch_and_length);
        ov::copy_runtime_info(m_indexer, m_rg.get());

        m_indexer->output(QSAIndexerOutputIdx::SELECTED_BLOCK_INDICES).replace(indices);
        m_indexer->output(QSAIndexerOutputIdx::SELECTED_BLOCK_COUNT).replace(count);
        // The dense states pass through unchanged; the caller must retire their variable sinks.
        const std::vector<std::pair<size_t, size_t>> states{
            {QSAIndexerOutputIdx::BLOCK_INDEX_KEYS_CACHE, QSAIndexerInputIdx::BLOCK_INDEX_KEYS_CACHE},
            {QSAIndexerOutputIdx::PAST_INCOMPLETE_RAW_K, QSAIndexerInputIdx::PAST_INCOMPLETE_RAW_K},
            {QSAIndexerOutputIdx::PAST_INCOMPLETE_ROPE, QSAIndexerInputIdx::PAST_INCOMPLETE_ROPE}};
        for (const auto& [output, input] : states) {
            for (const auto& consumer : m_indexer->output(output).get_target_inputs()) {
                consumer.replace_source_output(m_indexer->input_value(input));
            }
        }
        return paged;
    }

private:
    std::shared_ptr<op_internal::QSAIndexer> m_indexer;
    paged_attention::PaParams& m_pa_params;
    std::string m_layer;
    int64_t m_raw_head_dim;
    ov::Output<ov::Node> m_query;
    ov::Output<ov::Node> m_raw_keys;
    ov::pass::NodeRegistry m_rg;
};

void retire_variable(const ov::Output<ov::Node>& read_value, std::unordered_set<std::string>& var_ids_to_remove) {
    const auto read = ov::as_type_ptr<ov::op::util::ReadValueBase>(read_value.get_node_shared_ptr());
    var_ids_to_remove.insert(read->get_variable_id());
}

}  // namespace

PagedQSAIndexerFusion::PagedQSAIndexerFusion(paged_attention::PaParams& pa_params,
                                             std::unordered_set<std::string>& var_ids_to_remove) {
    MATCHER_SCOPE(PagedQSAIndexerFusion);
    using namespace ov::pass::pattern;

    // QSAIndexer activations are [B, L, H, D], cos / sin are [B, L, rotary_dim].
    const auto p_rope_cos = any_input();
    const auto p_rope_sin = any_input();
    const auto p_block_keys_read = wrap_type<ov::op::util::ReadValueBase>();
    const auto p_raw_keys_read = wrap_type<ov::op::util::ReadValueBase>();
    const auto p_rope_read = wrap_type<ov::op::util::ReadValueBase>();
    // With FuseQSAIndexer padding, the block-key cache is grown by a Concat.
    const auto p_block_keys_cache =
        optional<v0::Concat>({wrap_type<v0::Unsqueeze>({read_state(p_block_keys_read), any_input()}), any_input()});
    const auto p_incomplete_raw_keys = wrap_type<v0::Unsqueeze>({read_state(p_raw_keys_read), any_input()});

    // The [-1, width] adapter of cos / sin also requires a nonzero rotary dimension.
    const auto flattenable_inputs = [](const ov::Output<ov::Node>& output) {
        const auto indexer = ov::as_type_ptr<op_internal::QSAIndexer>(output.get_node_shared_ptr());
        return indexer && indexer->get_config().indexer_rotary_dim != 0 && has_flattenable_heads(output, 1);
    };
    const auto p_indexer = wrap_type<op_internal::QSAIndexer>({any_input(),
                                                               any_input(),
                                                               p_rope_cos,
                                                               p_rope_sin,
                                                               any_input(),
                                                               any_input(),
                                                               any_input(),
                                                               p_block_keys_cache,
                                                               p_incomplete_raw_keys,
                                                               read_state(p_rope_read)},
                                                              flattenable_inputs);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS, &pa_params, &var_ids_to_remove](Matcher& m) {
        const auto indexer = ov::as_type_ptr<op_internal::QSAIndexer>(m.get_match_root());
        OPENVINO_ASSERT(indexer, "PagedQSAIndexerFusion: matched node is expected to be QSAIndexer");
        if (transformation_callback(indexer)) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();
        const auto head_dim = static_cast<int64_t>(indexer->get_config().indexer_head_dim);
        const auto rotary_dim = static_cast<int64_t>(indexer->get_config().indexer_rotary_dim);
        PagedIndexerFusion fusion(indexer, pa_params, m_layer_index++, head_dim);
        for (const auto& p_read_value : {p_block_keys_read, p_raw_keys_read, p_rope_read}) {
            retire_variable(pattern_map.at(p_read_value), var_ids_to_remove);
        }
        ov::OutputVector inputs(PagedQSAIndexerInputIdx::COUNT);
        inputs[PagedQSAIndexerInputIdx::ROPE_COS] = fusion.flatten(pattern_map.at(p_rope_cos), rotary_dim);
        inputs[PagedQSAIndexerInputIdx::ROPE_SIN] = fusion.flatten(pattern_map.at(p_rope_sin), rotary_dim);
        register_new_node(fusion.fuse(std::move(inputs)));
        return true;
    };

    register_matcher(std::make_shared<Matcher>(p_indexer, matcher_name), callback);
}

PagedDSAIndexerFusion::PagedDSAIndexerFusion(paged_attention::PaParams& pa_params,
                                             std::unordered_set<std::string>& var_ids_to_remove) {
    MATCHER_SCOPE(PagedDSAIndexerFusion);
    using namespace ov::pass::pattern;

    // QSAIndexer in DSA k-pool mode, as FuseDSAIndexer leaves it: zero-width cos / sin [B, L, 0], an empty
    // incomplete RoPE row that is not a state, and the pool_ape and head_weights inputs.
    const auto p_rope_cos = any_input();
    const auto p_rope_sin = any_input();
    const auto p_block_keys_read = wrap_type<ov::op::util::ReadValueBase>();
    const auto p_raw_keys_read = wrap_type<ov::op::util::ReadValueBase>();
    const auto p_block_keys_cache =
        optional<v0::Concat>({wrap_type<v0::Unsqueeze>({read_state(p_block_keys_read), any_input()}), any_input()});
    const auto p_incomplete_raw_keys = wrap_type<v0::Unsqueeze>({read_state(p_raw_keys_read), any_input()});
    const auto p_pool_ape = any_input();
    const auto p_head_weights = any_input();
    const auto p_indexer = wrap_type<op_internal::QSAIndexer>({any_input(),
                                                               any_input(),
                                                               p_rope_cos,
                                                               p_rope_sin,
                                                               any_input(),
                                                               any_input(),
                                                               any_input(),
                                                               p_block_keys_cache,
                                                               p_incomplete_raw_keys,
                                                               any_input(),
                                                               p_pool_ape,
                                                               p_head_weights},
                                                              [](const ov::Output<ov::Node>& output) {
                                                                  // A raw key row of one head is [key | gate].
                                                                  return has_flattenable_heads(output, 2);
                                                              });

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS, &pa_params, &var_ids_to_remove](Matcher& m) {
        const auto indexer = ov::as_type_ptr<op_internal::QSAIndexer>(m.get_match_root());
        OPENVINO_ASSERT(indexer, "PagedDSAIndexerFusion: matched node is expected to be QSAIndexer");
        if (transformation_callback(indexer)) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();
        const auto head_dim = static_cast<int64_t>(indexer->get_config().indexer_head_dim);
        const auto query_heads =
            indexer->get_input_partial_shape(QSAIndexerInputIdx::INDEX_QUERY)[heads_axis].get_length();
        // PagedQSAIndexerFusion numbers its caches with its own counter, so skip the layers it has taken.
        while (pa_params.exists("index_key_cache." + std::to_string(m_layer_index))) {
            ++m_layer_index;
        }
        // A raw key row of one index key head is [key | gate].
        PagedIndexerFusion fusion(indexer, pa_params, m_layer_index++, 2 * head_dim);
        for (const auto& p_read_value : {p_block_keys_read, p_raw_keys_read}) {
            retire_variable(pattern_map.at(p_read_value), var_ids_to_remove);
        }
        ov::OutputVector inputs(PagedQSAIndexerInputIdx::COUNT_DSA);
        inputs[PagedQSAIndexerInputIdx::ROPE_COS] = fusion.flatten_tokens(pattern_map.at(p_rope_cos), 0);
        inputs[PagedQSAIndexerInputIdx::ROPE_SIN] = fusion.flatten_tokens(pattern_map.at(p_rope_sin), 0);
        inputs[PagedQSAIndexerInputIdx::POOL_APE] = pattern_map.at(p_pool_ape);
        inputs[PagedQSAIndexerInputIdx::HEAD_WEIGHTS] = fusion.flatten(pattern_map.at(p_head_weights), query_heads);
        register_new_node(fusion.fuse(std::move(inputs)));
        return true;
    };

    register_matcher(std::make_shared<Matcher>(p_indexer, matcher_name), callback);
}

}  // namespace ov::pass
