// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <sstream>
#include <string>
#include <vector>

#include "json_object.h"
#include "kv_cache_inst.h"
#include "primitive_type_base.h"
#include "qsa_indexer_inst.h"
#include "to_string_utils.h"

namespace cldnn {

GPU_DEFINE_PRIMITIVE_TYPE_ID(qsa_indexer)

layout qsa_indexer_inst::calc_output_layout(const qsa_indexer_node& node, const kernel_impl_params& impl_param) {
    return calc_output_layouts<ov::PartialShape>(node, impl_param)[0];
}

template <typename ShapeType>
std::vector<layout> qsa_indexer_inst::calc_output_layouts(const qsa_indexer_node& node, const kernel_impl_params& impl_param) {
    const auto& desc = impl_param.typed_desc<qsa_indexer>();
    const auto index_query_shape = impl_param.get_input_layout(qsa_indexer::InputIdx::INDEX_QUERY).get<ShapeType>();
    OPENVINO_ASSERT(index_query_shape.rank().is_static() && index_query_shape.size() == 4,
                    "[GPU] qsa_indexer expects a rank-4 [B, L, H_iq, D_idx] index_query input");
    // The kernels take the number of new keys from the query. The fusions accept dynamic lengths, so an unequal pair is
    // found only here.
    const auto raw_keys_shape = impl_param.get_input_layout(qsa_indexer::InputIdx::RAW_INDEX_KEYS).get<ShapeType>();
    OPENVINO_ASSERT(raw_keys_shape.rank().is_dynamic() || raw_keys_shape[1].compatible(index_query_shape[1]),
                    "[GPU] qsa_indexer expects index_query and raw_index_keys of one length, got ",
                    index_query_shape,
                    " and ",
                    raw_keys_shape);

    const auto num_selection_heads_dim = ov::Dimension(static_cast<int64_t>(desc->num_selection_heads));
    ShapeType selected_block_indices_shape{index_query_shape[0],
                                           num_selection_heads_dim,
                                           index_query_shape[1],
                                           ov::Dimension(static_cast<int64_t>(desc->block_topk))};
    ShapeType selected_block_count_shape{index_query_shape[0], num_selection_heads_dim, index_query_shape[1]};

    std::vector<layout> layouts = {
        layout{selected_block_indices_shape, ov::element::i32, cldnn::format::get_default_format(selected_block_indices_shape.size())},
        layout{selected_block_count_shape, ov::element::i32, cldnn::format::get_default_format(selected_block_count_shape.size())}};
    // The updated state has the shape and type of the corresponding state input; a block cache updated in place has no
    // output.
    for (size_t in :
         {qsa_indexer::InputIdx::BLOCK_INDEX_KEYS_CACHE, qsa_indexer::InputIdx::PAST_INCOMPLETE_RAW_K, qsa_indexer::InputIdx::PAST_INCOMPLETE_ROPE}) {
        const auto& in_layout = impl_param.get_input_layout(in);
        const auto shape = in == qsa_indexer::InputIdx::BLOCK_INDEX_KEYS_CACHE && desc->in_place_block_cache ? ShapeType{0} : in_layout.get<ShapeType>();
        layouts.emplace_back(shape, in_layout.data_type, cldnn::format::get_default_format(shape.size()));
    }
    return layouts;
}

template std::vector<layout> qsa_indexer_inst::calc_output_layouts<ov::PartialShape>(const qsa_indexer_node& node, const kernel_impl_params& impl_param);

std::string qsa_indexer_inst::to_string(const qsa_indexer_node& node) {
    auto node_info = node.desc_to_json();
    auto desc = node.get_primitive();

    std::stringstream primitive_description;
    json_composite info;
    info.add("key_block_size", desc->key_block_size);
    info.add("block_topk", desc->block_topk);
    info.add("num_selection_heads", desc->num_selection_heads);
    info.add("indexer_head_dim", desc->indexer_head_dim);
    info.add("indexer_rotary_dim", desc->indexer_rotary_dim);
    info.add("scale", desc->scale);
    info.add("in_place_block_cache", desc->in_place_block_cache);
    node_info->add("qsa_indexer_info", info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

qsa_indexer_inst::typed_primitive_inst(network& network, const qsa_indexer_node& node) : parent(network, node) {
    std::string reason;
    OPENVINO_ASSERT(ov::op::internal::QSAIndexer::validate_config(node.get_primitive()->get_config(), reason), "[GPU] Invalid qsa_indexer primitive: ", reason);
    if (node.get_primitive()->in_place_block_cache) {
        // The kernel writes the completed blocks into this input: it must be the variable memory of the kv_cache, not a
        // copy (e.g. a reorder inserted by a graph pass), whose updates would be lost.
        const auto [cache, port] = node.get_dependency_with_port(qsa_indexer::InputIdx::BLOCK_INDEX_KEYS_CACHE);
        OPENVINO_ASSERT(cache->is_type<kv_cache>() && port == 0,
                        "[GPU] qsa_indexer '",
                        node.id(),
                        "': the in-place block cache must be output 0 of a kv_cache, got ",
                        cache->id(),
                        ":",
                        port);
    }
}

}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::qsa_indexer)
