// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/paged_attention/convert_pagedattn_inputs.hpp"

#include <cstdint>
#include <memory>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_compressor.hpp"
#include "openvino/op/dsv4_indexer.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_qsa_indexer.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/paged_sparse_attention.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/log.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov::pass;

namespace v0 = ov::op::v0;

namespace ov::pass {

ConvertPagedAttnInputs::ConvertPagedAttnInputs(const KVCacheConfig& config,
                                               UpdateShapeFunc func,
                                               UpdatePrecisionFunc update_precision_func)
    : m_config(config),
      m_update_shape_func(std::move(func)),
      m_update_precision_func(std::move(update_precision_func)) {
    MATCHER_SCOPE(ConvertPagedAttnInputs);

    auto paged_op = pattern::wrap_type<ov::op::PagedAttentionExtension,
                                       ov::op::internal::PagedSparseAttention,
                                       ov::op::internal::PagedCausalConv1D,
                                       ov::op::internal::PagedGatedDeltaNet,
                                       ov::op::internal::PagedSelectiveSSM,
                                       ov::op::internal::PagedQSAIndexer,
                                       ov::op::internal::PagedDSV4Compressor,
                                       ov::op::internal::PagedDSV4Indexer,
                                       ov::op::internal::PagedDSV4Attention>();
    ov::matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto root = m.get_match_root();
        // A backend can lay out the caches of some paged ops itself.
        if (transformation_callback(root)) {
            return false;
        }
        bool status = false;

        // PagedAttentionExtension and PagedSparseAttention share the key/value cache inputs (3, 4) and the
        // `num_k_heads`/`k_head_size`/`num_v_heads`/`v_head_size` runtime info that defines the cache shape.
        const auto pa_op =
            ov::is_type_any_of<ov::op::PagedAttentionExtension, ov::op::internal::PagedSparseAttention>(root) ? root
                                                                                                              : nullptr;
        if (pa_op) {
            auto key_cache = ov::as_type_ptr<v0::Parameter>(pa_op->get_input_node_shared_ptr(3));
            auto value_cache = ov::as_type_ptr<v0::Parameter>(pa_op->get_input_node_shared_ptr(4));
            if (!key_cache || !value_cache) {
                return false;
            }
            auto format_cache_precision = [](ov::element::Type cache_precision, ov::element::Type infer_precision) {
                return cache_precision == ov::element::f16 && infer_precision == ov::element::bf16 ? infer_precision
                                                                                                   : cache_precision;
            };

            auto init_cache_shape = [&](const size_t head_nums,
                                        const size_t head_size,
                                        const size_t block_size,
                                        const ov::element::Type precision,
                                        const size_t group_size,
                                        const bool bychannel,
                                        const std::vector<size_t>& orders) {
                ov::Dimension::value_type _block_size = block_size;
                ov::Dimension::value_type _head_nums = head_nums;
                ov::Dimension::value_type _head_size = head_size;
                ov::Dimension::value_type _group_size = group_size;
                _group_size = _group_size ? _group_size : _head_size;
                if (!bychannel) {
                    if (_head_size % _group_size != 0) {
                        OPENVINO_THROW("cache head_size ", head_size, "cannot be divided by group_size ", group_size);
                    }
                }
                size_t group_num = _head_size / _group_size;
                // Update head_size and block_size by precision and quantizing channel mode
                m_update_shape_func(precision, bychannel, group_num, _head_size, _block_size);

                auto block_shape = ov::PartialShape::dynamic(4);
                block_shape[orders[0]] = -1;
                block_shape[orders[1]] = _head_nums;
                block_shape[orders[2]] = _block_size;
                block_shape[orders[3]] = _head_size;

                return block_shape;
            };
            auto key_cache_precision = format_cache_precision(m_config.keyCachePrecision, m_config.inferencePrecision);
            auto value_cache_precision =
                format_cache_precision(m_config.valueCachePrecision, m_config.inferencePrecision);
            key_cache->set_element_type(key_cache_precision);
            value_cache->set_element_type(value_cache_precision);
            enable_keep_const_precision(key_cache);
            enable_keep_const_precision(value_cache);
            if (pa_op->get_rt_info().count("num_k_heads") && pa_op->get_rt_info().count("k_head_size") &&
                pa_op->get_rt_info().count("num_v_heads") && pa_op->get_rt_info().count("v_head_size")) {
                const auto key_cache_shape = init_cache_shape(pa_op->get_rt_info()["num_k_heads"].as<size_t>(),
                                                              pa_op->get_rt_info()["k_head_size"].as<size_t>(),
                                                              m_config.keyCacheBlockSize,
                                                              key_cache_precision,
                                                              m_config.keyCacheGroupSize,
                                                              m_config.keyCacheQuantBychannel,
                                                              m_config.keyCacheDimOrder);
                const auto value_cache_shape = init_cache_shape(pa_op->get_rt_info()["num_v_heads"].as<size_t>(),
                                                                pa_op->get_rt_info()["v_head_size"].as<size_t>(),
                                                                m_config.valueCacheBlockSize,
                                                                value_cache_precision,
                                                                m_config.valueCacheGroupSize,
                                                                m_config.valueCacheQuantBychannel,
                                                                m_config.valueCacheDimOrder);

                key_cache->set_partial_shape(key_cache_shape);
                value_cache->set_partial_shape(value_cache_shape);
                status = true;
            } else {
                OPENVINO_DEBUG("PagedAttn ",
                               pa_op->get_friendly_name(),
                               " doesn't have rtinfo for num_k_heads/k_head_size/num_v_heads/v_head_size");
                status = false;
            }

            if (m_update_precision_func) {
                m_update_precision_func(key_cache_precision);
                m_update_precision_func(value_cache_precision);
                key_cache->set_element_type(key_cache_precision);
                value_cache->set_element_type(value_cache_precision);
                enable_keep_const_precision(key_cache);
                enable_keep_const_precision(value_cache);
            }

            // Prevent the ConvertPrecision pass from converting sub-byte cache
            // precisions (e.g. u4→u8). The PA executor handles quantized caches natively.
            if (key_cache_precision.bitwidth() < 8) {
                enable_keep_const_precision(key_cache);
            }
            if (value_cache_precision.bitwidth() < 8) {
                enable_keep_const_precision(value_cache);
            }

            key_cache->validate_and_infer_types();
            value_cache->validate_and_infer_types();
        }

        if (const auto paged_conv = ov::as_type_ptr<ov::op::internal::PagedCausalConv1D>(root)) {
            auto conv_state_table = ov::as_type_ptr<v0::Parameter>(paged_conv->get_input_node_shared_ptr(1));
            if (!conv_state_table) {
                return false;
            }

            auto conv_cache_precision = m_config.inferencePrecision;
            if (m_update_precision_func) {
                m_update_precision_func(conv_cache_precision);
            }

            conv_state_table->set_element_type(conv_cache_precision);
            enable_keep_const_precision(conv_state_table);
            conv_state_table->validate_and_infer_types();
            return true;
        }

        if (const auto paged_gdn = ov::as_type_ptr<ov::op::internal::PagedGatedDeltaNet>(root)) {
            auto gated_delta_state_table = ov::as_type_ptr<v0::Parameter>(paged_gdn->get_input_node_shared_ptr(3));
            if (!gated_delta_state_table) {
                return false;
            }

            auto gated_delta_cache_precision = m_config.inferencePrecision;
            if (m_update_precision_func) {
                m_update_precision_func(gated_delta_cache_precision);
            }

            gated_delta_state_table->set_element_type(gated_delta_cache_precision);
            enable_keep_const_precision(gated_delta_state_table);
            gated_delta_state_table->validate_and_infer_types();
            return true;
        }

        if (const auto paged_ssm = ov::as_type_ptr<ov::op::internal::PagedSelectiveSSM>(root)) {
            auto ssm_state_table = ov::as_type_ptr<v0::Parameter>(paged_ssm->get_input_node_shared_ptr(5));
            if (!ssm_state_table) {
                return false;
            }

            auto ssm_cache_precision = m_config.inferencePrecision;
            if (m_update_precision_func) {
                m_update_precision_func(ssm_cache_precision);
            }

            ssm_state_table->set_element_type(ssm_cache_precision);
            enable_keep_const_precision(ssm_state_table);
            ssm_state_table->validate_and_infer_types();
            return true;
        }

        // DeepSeek-V4 caches [N_phys, 1, page, width] share the main KV page table: raw and compressor caches hold
        // a row per token, compressed-row caches a row per `ratio` tokens.
        if (ov::is_type_any_of<ov::op::internal::PagedDSV4Compressor,
                               ov::op::internal::PagedDSV4Indexer,
                               ov::op::internal::PagedDSV4Attention>(root)) {
            const size_t page_size = m_config.keyCacheBlockSize;
            std::vector<std::pair<size_t, int64_t>> caches;
            if (const auto op = ov::as_type_ptr<ov::op::internal::PagedDSV4Compressor>(root)) {
                caches = {{6, 1}};
            } else if (const auto op = ov::as_type_ptr<ov::op::internal::PagedDSV4Indexer>(root)) {
                caches = {{6, op->get_config().ratio}};
            } else if (const auto op = ov::as_type_ptr<ov::op::internal::PagedDSV4Attention>(root)) {
                caches = {{6, 1}, {7, std::max<int64_t>(op->get_config().ratio, 1)}};
            }
            bool changed = false;
            for (const auto& [idx, ratio] : caches) {
                auto source = root->get_input_node_shared_ptr(idx);
                const auto convert = ov::as_type_ptr<v0::Convert>(source);
                const auto cache =
                    ov::as_type_ptr<v0::Parameter>(convert ? convert->get_input_node_shared_ptr(0) : source);
                if (!cache) {
                    continue;
                }
                OPENVINO_ASSERT(page_size % static_cast<size_t>(ratio) == 0,
                                root->get_friendly_name(),
                                ": the KV cache block size ",
                                page_size,
                                " must be a multiple of the compression ratio ",
                                ratio);
                auto cache_shape = cache->get_partial_shape();
                if (cache_shape.rank().is_static() && cache_shape.size() == 4) {
                    cache_shape[2] = static_cast<ov::Dimension::value_type>(page_size / static_cast<size_t>(ratio));
                    cache->set_partial_shape(cache_shape);
                    // The op updates the cache in place, so it must read the Parameter, not a converted copy.
                    if (convert) {
                        cache->set_element_type(convert->get_destination_type());
                        convert->output(0).replace(cache->output(0));
                    }
                    cache->validate_and_infer_types();
                    changed = true;
                }
            }
            return changed;
        }

        if (const auto paged_qsa = ov::as_type_ptr<ov::op::internal::PagedQSAIndexer>(root)) {
            using InputIdx = ov::op::internal::PagedQSAIndexer::InputIdx;
            auto cache_precision = paged_qsa->get_input_element_type(InputIdx::INDEX_QUERY);
            if (!cache_precision.is_static()) {
                cache_precision = m_config.inferencePrecision;
                if (m_update_precision_func) {
                    m_update_precision_func(cache_precision);
                }
            }
            // The caches share the page table of the main KV cache, so the page size is its block size. The cache
            // layouts (see PagedQSAIndexer::InputIdx) are
            //   index_key_cache        [N_phys, H_ik, page_size,     D_idx]
            //   index_block_rope_cache [N_phys,       page_size / r, 2 * rotary_dim]
            //   block_index_keys_cache [N_phys, H_ik, page_size / r, D_idx]
            const size_t page_size = m_config.keyCacheBlockSize;
            const size_t key_block_size = paged_qsa->get_config().key_block_size;
            OPENVINO_ASSERT(key_block_size != 0 && page_size % key_block_size == 0,
                            "PagedQSAIndexer ",
                            paged_qsa->get_friendly_name(),
                            ": the KV cache block size ",
                            page_size,
                            " must be a multiple of the indexer key block size ",
                            key_block_size);
            const auto slots_per_page = static_cast<ov::Dimension::value_type>(page_size / key_block_size);
            bool changed = false;
            for (const auto idx :
                 {InputIdx::INDEX_KEY_CACHE, InputIdx::INDEX_BLOCK_ROPE_CACHE, InputIdx::BLOCK_INDEX_KEYS_CACHE}) {
                if (const auto cache = ov::as_type_ptr<v0::Parameter>(paged_qsa->get_input_node_shared_ptr(idx))) {
                    auto cache_shape = cache->get_partial_shape();
                    if (cache_shape.rank().is_static()) {
                        // The page (slot) axis is the second from the end in all three layouts; the block-count
                        // (first) dimension stays dynamic.
                        cache_shape[cache_shape.size() - 2] = idx == InputIdx::INDEX_KEY_CACHE
                                                                  ? static_cast<ov::Dimension::value_type>(page_size)
                                                                  : slots_per_page;
                        cache->set_partial_shape(cache_shape);
                    }
                    cache->set_element_type(cache_precision);
                    enable_keep_const_precision(cache);
                    cache->validate_and_infer_types();
                    changed = true;
                }
            }
            return changed;
        }

        return status;
    };

    auto m = std::make_shared<pattern::Matcher>(paged_op, matcher_name);
    this->register_matcher(m, callback);
}

void ConvertPagedAttnInputs::setKVCacheConfig(const KVCacheConfig& config) {
    m_config = config;
}

const ConvertPagedAttnInputs::KVCacheConfig& ConvertPagedAttnInputs::getKVCacheConfig() const {
    return m_config;
}

}  // namespace ov::pass
