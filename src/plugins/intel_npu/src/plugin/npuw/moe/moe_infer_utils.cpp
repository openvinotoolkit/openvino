// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_infer_utils.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>

#include "../logging.hpp"
#include "../util.hpp"
#include "../weight_sharing_tensor_view.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/make_tensor.hpp"

namespace ov {
namespace npuw {
namespace moe {

// MoEProfile constructor - uses existing profiling infrastructure
MoEProfile::MoEProfile() {
    iterative.area = "MoE Expert Iterative";  // EXPERT_ITERATIVE mode profiling
    batch.area = "MoE Expert Batch";          // EXPERT_BATCH mode profiling
    iterative.report_on_die = ov::npuw::profiling_enabled();
    batch.report_on_die = ov::npuw::profiling_enabled();
}

void MoEChunkStats::init(bool active) {
    enabled = active;
}

void MoEChunkStats::record_chunk(size_t chunk_size, uint64_t actual_tokens) {
    if (!enabled) {
        return;
    }
    auto& c = per_chunk_size[chunk_size];
    c.chunks++;
    c.tokens += actual_tokens;
}

void MoEChunkStats::report() const {
    if (per_chunk_size.empty()) {
        return;
    }

    std::cout << "MoE Chunk Efficiency:" << std::endl;

    std::cout << "  Per chunk size (padding = capacity - real tokens):" << std::endl;
    for (auto&& kv : per_chunk_size) {
        const size_t cs = kv.first;
        const auto& s = kv.second;
        const uint64_t capacity = cs * s.chunks;
        const uint64_t padding = capacity - s.tokens;
        const double padding_pct =
            capacity ? (100.0 * static_cast<double>(padding) / static_cast<double>(capacity)) : 0.0;
        std::cout << "    cs=" << cs << " [ chunks=" << s.chunks << ", tokens=" << s.tokens << ", capacity=" << capacity
                  << ", padding=" << padding << " (" << padding_pct << "%) ]" << std::endl;
    }
}

ov::Tensor slice_expert_weight(const ov::Tensor& batched_weight, size_t expert_id, size_t num_experts) {
    // Slice weight tensor from batched (num_experts, ...) to single expert (1, ...)
    auto shape = batched_weight.get_shape();
    OPENVINO_ASSERT(num_experts > 0 && !shape.empty() && shape[0] == num_experts && expert_id < num_experts,
                    "MoE: invalid expert weight shape or expert index");

    // Calculate new shape: replace first dimension with 1
    ov::Shape view_shape = shape;
    view_shape[0] = 1;

    // Check if element type is sub-byte (4-bit types)
    // For sub-byte types, we can't use strides, but we can create a zero-copy view
    // by wrapping the data pointer at the correct byte offset
    auto elem_type = batched_weight.get_element_type();
    if (elem_type == ov::element::nf4 || elem_type == ov::element::u4 || elem_type == ov::element::i4) {
        OPENVINO_ASSERT(ov::shape_size(view_shape) % 2 == 0,
                        "MoE: sub-byte expert weights must have byte-aligned expert boundaries");
        // Calculate byte-level offset for this expert
        size_t total_byte_size = batched_weight.get_byte_size();
        size_t expert_byte_size = total_byte_size / num_experts;

        // Get pointer to this expert's data
        const uint8_t* base_ptr = static_cast<const uint8_t*>(batched_weight.data());
        void* expert_ptr = const_cast<uint8_t*>(base_ptr + expert_id * expert_byte_size);

        // Create zero-copy tensor wrapping the expert's data slice
        ov::Tensor expert_tensor(elem_type, view_shape, expert_ptr);

        LOG_DEBUG("Sliced expert " << expert_id << " weight (4-bit, zero-copy): " << shape << " -> " << view_shape);
        return expert_tensor;
    }

    // For >= 8-bit types, use util::view to create zero-copy strided view
    auto view_impl = ov::npuw::util::view(ov::get_tensor_impl(batched_weight), 0, expert_id, 1);

    // A shared weight: the slice is a WeightSharingTensorView too, so that set_tensor() gets the slice of the remote
    // tensor (a zero-copy RoiRemoteTensor over the imported memory) and the host readers the slice of the shared view
    if (const auto shared = ov::npuw::weights::as_weight_sharing_tensor_view(ov::get_tensor_impl(batched_weight));
        shared && shared->has_remote_tensor()) {
        ov::Coordinate begin(shape.size(), 0);
        ov::Coordinate end(shape.begin(), shape.end());
        begin[0] = expert_id;
        end[0] = expert_id + 1;
        // The host slice does not own the memory: the shared weight does
        ov::SoPtr<ov::ITensor> host_slice{view_impl._ptr, shared};
        // The remote slice keeps the owner of the remote tensor (the source of the imported memory)
        const auto& remote = shared->get_remote_tensor();
        ov::SoPtr<ov::ITensor> remote_slice{ov::make_tensor(remote._ptr, begin, end), remote._so};
        LOG_DEBUG("Sliced expert " << expert_id << " shared weight (host and remote views): " << shape << " -> "
                                   << host_slice->get_shape());
        return ov::make_tensor(ov::SoPtr<ov::ITensor>{
            std::make_shared<ov::npuw::weights::WeightSharingTensorView>(host_slice,
                                                                         shared->get_shared_view_params(),
                                                                         remote_slice,
                                                                         shared->get_remote_tensor_params()),
            nullptr});
    }

    ov::Tensor view_tensor = ov::make_tensor(view_impl);

    LOG_DEBUG("Sliced expert " << expert_id << " weight using util::view: " << shape << " -> "
                               << view_tensor.get_shape());

    return view_tensor;
}

bool requires_expert_slice(const ov::Tensor& source, const ov::Shape& target_shape, size_t num_experts) {
    const auto& source_shape = source.get_shape();
    if (source_shape == target_shape)
        return false;
    OPENVINO_ASSERT(!source_shape.empty() && source_shape.size() == target_shape.size() &&
                        source_shape[0] == num_experts && target_shape[0] == 1 &&
                        std::equal(source_shape.begin() + 1, source_shape.end(), target_shape.begin() + 1),
                    "MoE: closure shape does not match its transformed input");
    return true;
}

namespace {
// Returns the token-count dimension from a router output shape.
// All supported layouts have a trailing singleton dim:
//   [N, token, 1]     (3-D)          → token at dim 1
//   [N, 1, token, 1]  (4-D, dim1=1)  → token at dim 2
//   [N, token, 1, 1]  (4-D, dim1≠1)  → token at dim 1
// ASSERTs if rank ∉ {3, 4} or trailing dim ≠ 1.
static size_t get_router_token_count(const ov::Shape& router_shape) {
    const auto rank = router_shape.size();
    NPUW_ASSERT((rank == 3 || rank == 4) && router_shape.back() == 1 &&
                "Router shape must be 3-D or 4-D with trailing singleton");
    // [N, 1, token, 1] is the only layout where dim 1 is a singleton rather than the token dim.
    if (rank == 4 && router_shape[1] == 1)
        return router_shape[2];  // [N, 1, token, 1]
    return router_shape[1];      // [N, token, 1, 1] or [N, token, 1]
}
}  // namespace

std::vector<size_t> parse_selected_experts_from_router(const ov::SoPtr<ov::ITensor>& router_output,
                                                       size_t num_experts,
                                                       std::map<size_t, std::vector<size_t>>& token_to_experts,
                                                       std::map<size_t, std::vector<size_t>>& expert_to_tokens) {
    if (!router_output) {
        NPUW_ASSERT(false && "Router output tensor is null");
    }

    // Clear input maps
    token_to_experts.clear();
    expert_to_tokens.clear();

    auto shape = router_output->get_shape();
    if ((shape.size() != 4 && shape.size() != 3) || shape[0] != num_experts) {
        NPUW_ASSERT(false && "Unexpected router output shape!");
    }

    size_t num_tokens = get_router_token_count(shape);

    // Parse which expert each token selects based on non-zero weights
    auto parse_experts = [&](auto* data) {
        // Iterate expert-major: each expert's row is contiguous in memory.
        for (size_t expert_id = 0; expert_id < num_experts; ++expert_id) {
            const auto* row = data + expert_id * num_tokens;
            for (size_t token_id = 0; token_id < num_tokens; ++token_id) {
                if (is_nonzero(row[token_id])) {
                    token_to_experts[token_id].push_back(expert_id);
                    expert_to_tokens[expert_id].push_back(token_id);
                }
            }
        }
    };

    auto elem_type = router_output->get_element_type();
    if (elem_type == ov::element::f32) {
        parse_experts(router_output->data<float>());
    } else if (elem_type == ov::element::f16) {
        parse_experts(router_output->data<ov::float16>());
    } else {
        NPUW_ASSERT(false && "Unsupported element type in router output tensor");
    }

    // Convert expert_to_tokens keys to vector
    std::vector<size_t> selected_experts;
    selected_experts.reserve(expert_to_tokens.size());
    for (const auto& [expert_id, tokens] : expert_to_tokens) {
        selected_experts.push_back(expert_id);
    }

    return selected_experts;
}

void set_tensor_optimized(ov::SoPtr<ov::IAsyncInferRequest> request,
                          const ov::Output<const ov::Node>& iport,
                          const ov::SoPtr<ov::ITensor>& tensor_impl) {
    // Optimization: For small tensors, use copy instead of set_tensor to avoid overhead
    // Threshold: 11520 bytes (~11.25KB, typically 5760 f16 elements or 2880 f32 elements)
    // Empirically verified to have performance benefit for small tensors
    // Typical shapes: 1x2880x1 (f16: 5760 bytes), 1x5760x1 (f16: 11520 bytes)
    constexpr size_t SMALL_TENSOR_THRESHOLD_BYTES = 11520;

    size_t tensor_bytes = tensor_impl->get_byte_size();

    if (tensor_bytes <= SMALL_TENSOR_THRESHOLD_BYTES) {
        // Small tensor: direct copy to avoid set_tensor overhead (~0.65ms per call)
        // Copy is faster for small tensors due to avoiding NPU plugin overhead
        auto clparam = request->get_tensor(iport);
        NPUW_ASSERT(clparam._ptr &&
                    "request returned null tensor for input port — request may be uninitialized or port is invalid");
        tensor_impl->copy_to(clparam._ptr);
        LOG_DEBUG("Using copy for small tensor (" << tensor_bytes << " bytes)");
    } else {
        // Large tensor: use set_tensor (zero-copy). A shared weight is given as its remote tensor
        request->set_tensor(iport, ov::npuw::weights::select_tensor_for_device(tensor_impl));
    }
}

void gather_router_scores(const ov::SoPtr<ov::ITensor>& router_source,
                          const ov::SoPtr<ov::ITensor>& router_dest,
                          size_t expert_id,
                          const std::vector<size_t>& token_ids,
                          size_t chunk_start,
                          size_t chunk_size) {
    const auto router_source_shape = router_source->get_shape();
    const size_t expert_offset = expert_id * get_router_token_count(router_source_shape);

    auto gather = [&](const auto* src_base, auto* dst_base) {
        const size_t* ids = token_ids.data() + chunk_start;
        for (size_t i = 0; i < chunk_size; ++i) {
            dst_base[i] = src_base[ids[i]];
        }
    };

    const auto elem_type = router_source->get_element_type();
    if (elem_type == ov::element::f16) {
        gather(router_source->data<ov::float16>() + expert_offset, router_dest->data<ov::float16>());
    } else if (elem_type == ov::element::f32) {
        gather(router_source->data<float>() + expert_offset, router_dest->data<float>());
    } else {
        NPUW_ASSERT(false && "Unsupported router element type for gathering");
    }
}

void gather_expert_inputs(const ov::SoPtr<ov::ITensor>& input_source,
                          const ov::SoPtr<ov::ITensor>& input_dest,
                          const std::vector<size_t>& token_ids,
                          size_t chunk_start,
                          size_t chunk_size) {
    const auto input_shape = input_source->get_shape();
    NPUW_ASSERT((input_shape.size() == 2 || input_shape.size() == 4) && "Unexpected expert input tensor shape");
    // hidden_dim is always the last dimension for both supported layouts.
    const size_t hidden_dim = input_shape.back();

    auto gather = [&](const auto* src_base, auto* dst_base) {
        const size_t elem_bytes = hidden_dim * sizeof(*src_base);
        const size_t* ids = token_ids.data() + chunk_start;
        for (size_t i = 0; i < chunk_size; ++i, dst_base += hidden_dim) {
            std::memcpy(dst_base, src_base + ids[i] * hidden_dim, elem_bytes);
        }
    };

    const auto elem_type = input_source->get_element_type();
    if (elem_type == ov::element::f16) {
        gather(input_source->data<ov::float16>(), input_dest->data<ov::float16>());
    } else if (elem_type == ov::element::f32) {
        gather(input_source->data<float>(), input_dest->data<float>());
    } else {
        NPUW_ASSERT(false && "Unsupported expert input element type for gathering");
    }
}

void scatter_expert_outputs(const ov::SoPtr<ov::ITensor>& expert_output,
                            const ov::SoPtr<ov::ITensor>& global_output_buffer,
                            const std::vector<size_t>& token_ids,
                            size_t chunk_start,
                            size_t chunk_size,
                            size_t embed_dim,
                            size_t input_token_count,
                            const std::vector<size_t>& expert_slots_for_tokens) {
    OPENVINO_ASSERT(expert_output && global_output_buffer, "MoE: Missing scatter tensor");
    const auto elem_type = global_output_buffer->get_element_type();
    OPENVINO_ASSERT((elem_type == ov::element::f32 || elem_type == ov::element::f16) &&
                        expert_output->get_element_type() == elem_type,
                    "MoE: Scatter tensor element types must match and be f32 or f16");
    OPENVINO_ASSERT(expert_output->is_continuous() && global_output_buffer->is_continuous(),
                    "MoE: Scatter tensors must be contiguous");
    OPENVINO_ASSERT(
        embed_dim > 0 && input_token_count > 0 && embed_dim <= std::numeric_limits<size_t>::max() / elem_type.size(),
        "MoE: Invalid scatter dimensions");
    OPENVINO_ASSERT(chunk_start <= token_ids.size() && chunk_size <= token_ids.size() - chunk_start &&
                        chunk_start <= expert_slots_for_tokens.size() &&
                        chunk_size <= expert_slots_for_tokens.size() - chunk_start,
                    "MoE: Scatter indices do not cover the chunk");
    const size_t row_bytes = embed_dim * elem_type.size();
    OPENVINO_ASSERT(chunk_size <= expert_output->get_byte_size() / row_bytes,
                    "MoE: Expert output is too small for scatter");
    const size_t accumulator_rows = global_output_buffer->get_byte_size() / row_bytes;
    const size_t accumulator_slots = accumulator_rows / input_token_count;
    for (size_t i = 0; i < chunk_size; ++i) {
        OPENVINO_ASSERT(token_ids[chunk_start + i] < input_token_count &&
                            expert_slots_for_tokens[chunk_start + i] < accumulator_slots,
                        "MoE: Scatter index exceeds accumulator capacity");
    }
    OPENVINO_ASSERT(input_token_count <= std::numeric_limits<size_t>::max() / embed_dim,
                    "MoE: Scatter stride overflows");
    // Hoist type dispatch and pointer acquisition outside the loop.
    // slot_stride = number of elements between consecutive expert slots in the output buffer.
    const size_t slot_stride = input_token_count * embed_dim;

    auto scatter = [&](const auto* src_base, auto* dst_base) {
        const size_t elem_bytes = embed_dim * sizeof(*src_base);
        const size_t* ids = token_ids.data() + chunk_start;
        const size_t* slots = expert_slots_for_tokens.data() + chunk_start;
        for (size_t i = 0; i < chunk_size; ++i) {
            std::memcpy(dst_base + slots[i] * slot_stride + ids[i] * embed_dim, src_base + i * embed_dim, elem_bytes);
        }
    };

    if (elem_type == ov::element::f32) {
        scatter(expert_output->data<float>(), global_output_buffer->data<float>());
    } else if (elem_type == ov::element::f16) {
        scatter(expert_output->data<ov::float16>(), global_output_buffer->data<ov::float16>());
    } else {
        OPENVINO_THROW("MoE: Unsupported element type for chunk output relayout: ", elem_type);
    }
}

void clear_unfilled_accumulator_slots(const ov::SoPtr<ov::ITensor>& global_output_buffer,
                                      const std::vector<size_t>& token_slot_count,
                                      size_t num_active_experts,
                                      size_t embed_dim,
                                      size_t input_token_count) {
    OPENVINO_ASSERT(global_output_buffer && global_output_buffer->is_continuous(),
                    "MoE: Invalid accumulator for clearing");
    const auto elem_type = global_output_buffer->get_element_type();
    OPENVINO_ASSERT(elem_type == ov::element::f32 || elem_type == ov::element::f16,
                    "MoE: Unsupported accumulator element type");
    OPENVINO_ASSERT(embed_dim > 0 && input_token_count > 0 &&
                        embed_dim <= std::numeric_limits<size_t>::max() / elem_type.size() &&
                        input_token_count <= std::numeric_limits<size_t>::max() / embed_dim,
                    "MoE: Invalid accumulator dimensions");
    const size_t row_bytes = embed_dim * elem_type.size();
    OPENVINO_ASSERT(num_active_experts <= global_output_buffer->get_byte_size() / row_bytes / input_token_count &&
                        token_slot_count.size() <= input_token_count,
                    "MoE: Accumulator is too small for clearing");
    const size_t slot_stride = input_token_count * embed_dim;

    auto clear = [&](auto* base) {
        const size_t elem_bytes = embed_dim * sizeof(*base);
        for (size_t token_id = 0; token_id < token_slot_count.size(); ++token_id) {
            for (size_t slot = token_slot_count[token_id]; slot < num_active_experts; ++slot) {
                std::memset(base + slot * slot_stride + token_id * embed_dim, 0, elem_bytes);
            }
        }
    };

    if (elem_type == ov::element::f32) {
        clear(global_output_buffer->data<float>());
    } else if (elem_type == ov::element::f16) {
        clear(global_output_buffer->data<ov::float16>());
    } else {
        OPENVINO_THROW("MoE: Unsupported element type for accumulator clear: ", elem_type);
    }
}

// ====================================================================================================
// MoE Request Cache Implementation
// ====================================================================================================

RequestCache::RequestCache(size_t num_layers, size_t pool_size_per_layer) : m_pool_size_per_layer(pool_size_per_layer) {
    m_pool.resize(num_layers);
    m_cache_lookup.resize(num_layers);
    m_free_list.resize(num_layers);
    m_lru_index.resize(num_layers);

    m_report_on_die = ov::npuw::profiling_enabled();
}

RequestCache::~RequestCache() {
    print_statistics();
}

void RequestCache::initialize_layer(size_t sublayer_idx, std::vector<RqPtr>&& requests) {
    NPUW_ASSERT(requests.size() == m_pool_size_per_layer && "Request count must match pool size");
    NPUW_ASSERT(sublayer_idx < m_pool.size() && "Invalid sublayer index");

    auto& pool = m_pool[sublayer_idx];
    auto& free_list = m_free_list[sublayer_idx];

    pool.reserve(m_pool_size_per_layer);
    free_list.reserve(m_pool_size_per_layer);

    for (size_t i = 0; i < m_pool_size_per_layer; ++i) {
        PoolEntry entry;
        entry.request = std::move(requests[i]);
        entry.is_configured = false;
        entry.last_use_iter = 0;
        pool.push_back(std::move(entry));
        free_list.push_back(i);  // All entries start as free
    }

    LOG_DEBUG("MoE Cache: Initialized layer " << sublayer_idx << " with " << m_pool_size_per_layer << " pool entries");
}

RequestCache::RqPtr RequestCache::find(size_t sublayer_idx, const std::vector<size_t>& expert_ids) {
    NPUW_ASSERT(sublayer_idx < m_cache_lookup.size() && "Invalid sublayer index");

    m_total_queries++;

    auto& lookup = m_cache_lookup[sublayer_idx];
    std::string cache_key = make_cache_key(expert_ids);

    auto it = lookup.find(cache_key);
    if (it != lookup.end()) {
        // Cache HIT
        m_cache_hits++;
        size_t pool_idx = it->second;
        auto& pool = m_pool[sublayer_idx];
        auto& entry = pool[pool_idx];

        LOG_VERB("MoE Cache HIT for sublayer[" << sublayer_idx << "] experts: " << cache_key);

        // Update LRU timestamp using m_total_queries (monotonically increasing)
        auto& lru_index = m_lru_index[sublayer_idx];
        lru_index.erase({entry.last_use_iter, pool_idx});
        entry.last_use_iter = m_total_queries;
        lru_index.insert({entry.last_use_iter, pool_idx});

        return entry.request;
    }

    // Cache MISS
    LOG_VERB("MoE Cache MISS for sublayer[" << sublayer_idx << "] experts: " << cache_key);
    return {};
}

std::pair<RequestCache::RqPtr, size_t> RequestCache::get_idle_or_lru(size_t sublayer_idx) {
    NPUW_ASSERT(sublayer_idx < m_pool.size() && "Invalid sublayer index");

    auto& pool = m_pool[sublayer_idx];
    auto& free_list = m_free_list[sublayer_idx];
    auto& lru_index = m_lru_index[sublayer_idx];
    auto& lookup = m_cache_lookup[sublayer_idx];

    // Priority 1: Use free (unconfigured) request if available
    if (!free_list.empty()) {
        size_t pool_idx = free_list.back();
        free_list.pop_back();
        LOG_VERB("MoE Cache: Allocated free pool entry " << pool_idx << " for sublayer " << sublayer_idx);
        return {pool[pool_idx].request, pool_idx};
    }

    // Priority 2: Evict LRU entry
    NPUW_ASSERT(!lru_index.empty() && "LRU index should not be empty when free list is empty");

    auto lru_it = lru_index.begin();  // Oldest entry (smallest timestamp)
    size_t pool_idx = lru_it->second;
    auto& entry = pool[pool_idx];

    // Remove old cache entry
    std::string old_key = make_cache_key(entry.expert_ids);
    lookup.erase(old_key);
    lru_index.erase(lru_it);

    // Mark as unconfigured (will be reconfigured by caller)
    entry.is_configured = false;
    entry.expert_ids.clear();

    LOG_VERB("MoE Cache: Evicted LRU pool entry " << pool_idx << " (old key: " << old_key << ")");
    return {entry.request, pool_idx};
}

void RequestCache::register_request(size_t sublayer_idx, size_t pool_idx, const std::vector<size_t>& expert_ids) {
    NPUW_ASSERT(sublayer_idx < m_pool.size() && "Invalid sublayer index");
    NPUW_ASSERT(pool_idx < m_pool[sublayer_idx].size() && "Invalid pool index");

    auto& pool = m_pool[sublayer_idx];
    auto& lookup = m_cache_lookup[sublayer_idx];
    auto& lru_index = m_lru_index[sublayer_idx];

    auto& entry = pool[pool_idx];

    // Update entry state
    entry.expert_ids = expert_ids;
    entry.is_configured = true;
    // last_use_iter will be set by next find() call

    // Register in cache lookup
    std::string cache_key = make_cache_key(expert_ids);
    lookup[cache_key] = pool_idx;

    // Add to LRU index (with timestamp 0, will be updated on first use)
    lru_index.insert({entry.last_use_iter, pool_idx});

    LOG_VERB("MoE Cache: Registered pool entry " << pool_idx << " with key: " << cache_key);
}

std::pair<uint64_t, uint64_t> RequestCache::get_statistics() const {
    return {m_total_queries, m_cache_hits};
}

void RequestCache::print_statistics() const {
    if (m_total_queries > 0 && m_report_on_die) {
        double hit_rate = static_cast<double>(m_cache_hits) / m_total_queries * 100.0;
        std::cout << "[MoE Cache Statistics]" << std::endl;
        std::cout << "  Total Queries: " << m_total_queries << std::endl;
        std::cout << "  Cache Hits:    " << m_cache_hits << std::endl;
        std::cout << "  Cache Misses:  " << (m_total_queries - m_cache_hits) << std::endl;
        std::cout << "  Hit Rate:      " << std::fixed << std::setprecision(2) << hit_rate << "%" << std::endl;
    }
}

std::string RequestCache::make_cache_key(const std::vector<size_t>& expert_ids) const {
    std::string key;
    key.reserve(expert_ids.size() * 4);
    for (size_t i = 0; i < expert_ids.size(); ++i) {
        if (i > 0)
            key += ",";
        key += std::to_string(expert_ids[i]);
    }
    return key;
}

}  // namespace moe
}  // namespace npuw
}  // namespace ov
