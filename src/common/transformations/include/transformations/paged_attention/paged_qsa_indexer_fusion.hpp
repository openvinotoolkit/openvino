// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <unordered_set>

#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief Converts a stateful internal QSAIndexer, as created by FuseQSAIndexer, to internal PagedQSAIndexer.
 *
 *   query, raw keys, cos / sin ──────────────────────────► Reshape [B * L, width] ─┐
 *   q / k norm weights ────────────────────────────────────────────────────────────┤
 *   past_lens, subsequence_begins,                                                 ├─► PagedQSAIndexer
 *   block_indices, block_indices_begins ───────────────────────────────────────────┤      │      │
 *   index_key_cache.N, index_block_rope_cache.N, block_index_keys_cache.N ─────────┘   indices count
 *                                                                                         │      │
 *                                                              Reshape [B, L, S, ...], Transpose to [B, S, L, ...]
 *
 * The selections of PagedQSAIndexer are token-major, so they are restored to the dense [B, S, L, ...] layout of
 * QSAIndexer for the existing consumers.
 * The paging inputs are shared with PagedAttention, block_indices included, and are added to pa_params if missing.
 * The caller must add the new parameters from pa_params.items() to the model. Each converted indexer gets its own
 * three caches with dynamic precision, which share the main KV page table, so their page size is the PagedAttention
 * block size. The cache precision may differ from the floating-point activation precision; backend passes select it.
 * The dense states must be read from variables, directly or through the beam Gather, in the layout created by
 * FuseQSAIndexer. Their variable ids are added to var_ids_to_remove; the caller must remove the associated
 * Assign sinks.
 * The effective score scale is stored explicitly as a positive value in the paged op.
 *
 * Query normalization/rotation flags are preserved. FuseQSAIndexerQuery must absorb any remaining query
 * preprocessing and enable both flags before the paged indexer is executed.
 * The query and raw keys must have static head counts to construct the flattened inputs and cache shapes.
 * The pattern requires nonzero flattened widths that fit in int64_t and a nonzero rotary dimension.
 * The conversion relies on the QSAIndexer input [B, L] contract; after flattening, PagedQSAIndexer can validate only
 * the token count.
 * Supported data types are checked by the target plugin.
 */
class TRANSFORMATIONS_API PagedQSAIndexerFusion : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PagedQSAIndexerFusion");

    PagedQSAIndexerFusion(paged_attention::PaParams& pa_params, std::unordered_set<std::string>& var_ids_to_remove);

private:
    size_t m_layer_index = 0;
};

/**
 * @ingroup ov_transformation_common_api
 * @brief Converts the dense QSAIndexer in DSA k-pool mode (Config::dsa_kpool), as FuseDSAIndexer leaves it, into
 * PagedQSAIndexer.
 *
 * The conversion is that of PagedQSAIndexerFusion, with these differences:
 *  - a raw key row of one index key head is [key | gate], so index_key_cache.N is [-1, H_ik, -1, 2 * D_idx];
 *  - cos / sin are zero-width, so they are flattened to [B * L, 0] with the token count of the query;
 *  - the incomplete RoPE row is empty and is not a state: only the block-key and raw-key variables are retired;
 *  - pool_ape is passed as is and head_weights [B, L, H_iq] is flattened to [B * L, H_iq].
 * Cache numbers continue after the caches PagedQSAIndexerFusion has added to pa_params, so register it first.
 */
class TRANSFORMATIONS_API PagedDSAIndexerFusion : public MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("PagedDSAIndexerFusion");

    PagedDSAIndexerFusion(paged_attention::PaParams& pa_params, std::unordered_set<std::string>& var_ids_to_remove);

private:
    size_t m_layer_index = 0;
};

}  // namespace ov::pass
