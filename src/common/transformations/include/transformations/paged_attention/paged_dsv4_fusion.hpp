// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <unordered_set>

#include "openvino/pass/pass.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief Converts the stateful DSV4Compressor, DSV4Indexer and DSV4Attention to their paged forms.
 *
 * - The carry of DSV4Compressor becomes dsv4_compress_cache.N.
 * - The raw key state of DSV4Attention becomes dsv4_raw_cache.N.
 * - A compressed-row state grown by Concat(state, rows) and read by indexers and attentions becomes
 *   dsv4_comp_cache.N. In model order, the readers up to and including the first attention get the
 *   rows of the call as new_rows, and that attention writes them; later readers get none.
 * Caches are [N_phys, 1, page, width] with a dynamic page; ConvertPagedAttnInputs sets the page from
 * the KV cache block size (page / ratio rows for compressed caches). The states must be read from
 * variables, directly or through the beam Gather; their ids are added to var_ids_to_remove.
 */
class TRANSFORMATIONS_API PagedDSV4Fusion : public ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("PagedDSV4Fusion");
    PagedDSV4Fusion(paged_attention::PaParams& pa_params, std::unordered_set<std::string>& var_ids_to_remove);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    paged_attention::PaParams& m_params;
    std::unordered_set<std::string>& m_var_ids_to_remove;
};

}  // namespace ov::pass
