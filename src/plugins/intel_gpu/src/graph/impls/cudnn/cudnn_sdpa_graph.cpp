// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "cudnn_sdpa_graph.hpp"

namespace cldnn {
namespace cudnn {

namespace fe = cudnn_frontend;

bool sdpa_graph_desc::operator==(const sdpa_graph_desc& other) const {
    auto same = [](const bhsd_desc& l, const bhsd_desc& r) {
        return l.b == r.b && l.h == r.h && l.s == r.s && l.d == r.d && l.stride == r.stride;
    };
    return same(q, other.q) && same(k, other.k) && same(v, other.v) && same(o, other.o) && io_type == other.io_type && scale == other.scale &&
           mask == other.mask && sliding_window == other.sliding_window && padding_mask == other.padding_mask && paged == other.paged;
}

size_t sdpa_graph_desc::hash() const {
    size_t h = 0;
    auto combine = [&h](size_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    auto combine_desc = [&combine](const bhsd_desc& d) {
        combine(std::hash<int64_t>{}(d.b));
        combine(std::hash<int64_t>{}(d.h));
        combine(std::hash<int64_t>{}(d.s));
        combine(std::hash<int64_t>{}(d.d));
        for (auto s : d.stride) {
            combine(std::hash<int64_t>{}(s));
        }
    };
    combine_desc(q);
    combine_desc(k);
    combine_desc(v);
    combine_desc(o);
    combine(io_type.hash());
    combine(std::hash<float>{}(scale));
    combine(std::hash<uint8_t>{}(static_cast<uint8_t>(mask)));
    combine(std::hash<int64_t>{}(sliding_window));
    combine(std::hash<bool>{}(padding_mask));
    if (paged.has_value()) {
        combine(std::hash<int64_t>{}(paged->num_blocks));
        combine(std::hash<int64_t>{}(paged->block_size));
        combine(std::hash<int64_t>{}(paged->table_size));
        combine(std::hash<int64_t>{}(paged->max_seq_len_kv));
    }
    return h;
}

namespace {

std::shared_ptr<fe::graph::Tensor_attributes> make_tensor(fe::graph::Graph& graph,
                                                          const char* name,
                                                          sdpa_uid uid,
                                                          const bhsd_desc& d,
                                                          fe::DataType_t dt = fe::DataType_t::HALF) {
    return graph.tensor(fe::graph::Tensor_attributes()
                            .set_name(name)
                            .set_uid(uid_value(uid))
                            .set_dim({d.b, d.h, d.s, d.d})
                            .set_stride({d.stride[0], d.stride[1], d.stride[2], d.stride[3]})
                            .set_data_type(dt));
}

}  // namespace

std::shared_ptr<const cached_graph> build_sdpa_graph(const sdpa_graph_desc& desc, cudnnHandle_t handle) {
    OPENVINO_ASSERT(handle != nullptr, "[GPU] cuDNN handle is not created");

    const auto io_dt = to_fe_data_type(desc.io_type);
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(io_dt).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);

    auto q = make_tensor(*graph, "Q", sdpa_uid::q, desc.q, io_dt);
    auto k = make_tensor(*graph, "K", sdpa_uid::k, desc.k, io_dt);
    auto v = make_tensor(*graph, "V", sdpa_uid::v, desc.v, io_dt);

    auto sdpa_options = fe::graph::SDPA_attributes().set_name("sdpa").set_attn_scale(desc.scale);

    if (desc.mask == causal_mask::bottom_right) {
        // Bottom-right alignment: with seq_q < seq_kv (a prefix-cache hit) query i attends to
        // K[0 .. seq_kv - seq_q + i], which is the causal window when past_len > 0. For a pure
        // prefill (seq_q == seq_kv) both alignments give the same result.
        sdpa_options.set_diagonal_alignment(fe::DiagonalAlignment_t::BOTTOM_RIGHT).set_diagonal_band_right_bound(0);
    } else if (desc.mask == causal_mask::top_left) {
        sdpa_options.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0);
    }

    if (desc.sliding_window > 0) {
        sdpa_options.set_sliding_window_length(static_cast<int>(desc.sliding_window));
    }

    if (desc.padding_mask) {
        bhsd_desc seq_desc{};
        seq_desc.b = desc.q.b;
        seq_desc.h = 1;
        seq_desc.s = 1;
        seq_desc.d = 1;
        seq_desc.stride = {1, 1, 1, 1};
        auto seq_q = make_tensor(*graph, "seq_len_q", sdpa_uid::seq_len_q, seq_desc, fe::DataType_t::INT32);
        auto seq_kv = make_tensor(*graph, "seq_len_kv", sdpa_uid::seq_len_kv, seq_desc, fe::DataType_t::INT32);
        sdpa_options.set_padding_mask(true).set_seq_len_q(seq_q).set_seq_len_kv(seq_kv);
    }

    if (desc.paged.has_value()) {
        const auto& paged = *desc.paged;
        bhsd_desc table_desc{};
        table_desc.b = desc.q.b;
        table_desc.h = 1;
        table_desc.s = paged.table_size;
        table_desc.d = 1;
        table_desc.stride = {paged.table_size, paged.table_size, 1, 1};
        auto page_table_k = make_tensor(*graph, "page_table_k", sdpa_uid::page_table_k, table_desc, fe::DataType_t::INT32);
        auto page_table_v = make_tensor(*graph, "page_table_v", sdpa_uid::page_table_v, table_desc, fe::DataType_t::INT32);
        sdpa_options.set_paged_attention_k_table(page_table_k)
            .set_paged_attention_v_table(page_table_v)
            .set_paged_attention_max_seq_len_kv(paged.max_seq_len_kv);
    }

    auto [o, stats] = graph->sdpa(q, k, v, sdpa_options);
    (void)stats;

    o->set_output(true)
        .set_uid(uid_value(sdpa_uid::o))
        .set_dim({desc.o.b, desc.o.h, desc.o.s, desc.o.d})
        .set_stride({desc.o.stride[0], desc.o.stride[1], desc.o.stride[2], desc.o.stride[3]});

    auto result = std::make_shared<cached_graph>();
    result->graph = graph;

    OV_CUDNN_FE_CHECK(graph->build(handle, {fe::HeurMode_t::A}));
    OV_CUDNN_FE_CHECK(graph->get_workspace_size(result->workspace_bytes));

    return result;
}

}  // namespace cudnn
}  // namespace cldnn
