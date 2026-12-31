// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "cudnn_common.hpp"

namespace cldnn {
namespace cudnn {

/// @brief Causal mask alignment of the cuDNN SDPA graph.
enum class causal_mask : uint8_t {
    none,
    top_left,
    bottom_right,
};

/// @brief Paged (block table) description of the K/V inputs.
struct paged_kv_desc {
    int64_t num_blocks = 0;
    int64_t block_size = 0;
    int64_t table_size = 0;  // page table entries per sequence
    int64_t max_seq_len_kv = 0;

    bool operator==(const paged_kv_desc& o) const {
        return num_blocks == o.num_blocks && block_size == o.block_size && table_size == o.table_size && max_seq_len_kv == o.max_seq_len_kv;
    }
};

/// @brief Everything that determines a cuDNN SDPA graph. The graph cache is keyed by this struct, so
/// every value that changes the graph must be a member and must take part in == and hash().
struct sdpa_graph_desc {
    bhsd_desc q;
    bhsd_desc k;
    bhsd_desc v;
    bhsd_desc o;
    ov::element::Type io_type = ov::element::f16;
    float scale = 1.0f;
    causal_mask mask = causal_mask::none;
    int64_t sliding_window = 0;
    bool padding_mask = false;  // seq_len_q / seq_len_kv inputs are bound and used
    std::optional<paged_kv_desc> paged;

    bool operator==(const sdpa_graph_desc& o) const;
    size_t hash() const;
};

struct sdpa_graph_desc_hash {
    size_t operator()(const sdpa_graph_desc& d) const {
        return d.hash();
    }
};

struct cached_graph {
    std::shared_ptr<cudnn_frontend::graph::Graph> graph;
    int64_t workspace_bytes = 0;
};

/// @brief Builds the cuDNN graph and its execution plans, and returns it with the required workspace
/// size. Throws on failure: the caller runs this in the host-side prepare stage, where an unsupported
/// configuration must surface as an exception and never as an abort inside a device callable.
std::shared_ptr<const cached_graph> build_sdpa_graph(const sdpa_graph_desc& desc, cudnnHandle_t handle);

}  // namespace cudnn
}  // namespace cldnn
