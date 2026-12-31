// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "paged_attention_cudnn.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <sycl/sycl.hpp>
#include <unordered_map>
#include <vector>

#include "cudnn_common.hpp"
#include "cudnn_sdpa_graph.hpp"
#include "intel_gpu/graph/serialization/bind.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "primitive_cudnn_base.hpp"
#include "registry/implementation_map.hpp"
#include "sycl/sycl_memory.hpp"
#include "sycl/sycl_stream.hpp"

namespace cldnn {
namespace cudnn {

namespace {

/// @brief Number of device buffers requested through get_internal_buffer_descs.
/// The staging slots hold the scheduling metadata when the model binds it as a SYCL buffer rather than USM
/// memory, because the table and scatter kernels read it through plain pointers.
enum class pa_buffer : size_t {
    seq_len_q = 0,
    seq_len_kv,
    page_table_k,
    page_table_v,
    q_stage,
    o_stage,
    past_lens_stage,
    subseq_begins_stage,
    block_indices_stage,
    block_indices_begins_stage,
    workspace,
    count
};

constexpr size_t pa_buffer_count = static_cast<size_t>(pa_buffer::count);

size_t zero_if_empty(size_t bytes) {
    // A zero-element layout is not allocatable; one byte keeps every slot present.
    return std::max<size_t>(bytes, 4);
}

/// @brief KV bucket alignment: the decode KV length is rounded up to this size so that the cuDNN graph
/// is reused across steps instead of being rebuilt for every token.
int64_t kv_bucket_size(size_t block_size) {
    static const int64_t env_size = []() -> int64_t {
        if (const char* env = std::getenv("OV_GPU_KV_BUCKET_SIZE")) {
            const long value = std::strtol(env, nullptr, 10);
            if (value > 0) {
                return static_cast<int64_t>(value);
            }
        }
        return 0;
    }();
    return env_size > 0 ? env_size : static_cast<int64_t>(block_size);
}

/// @brief Fused KV-cache scatter.
///
/// One work-group handles one new token: it locates the sequence from the token range, maps the token
/// position to (physical block, slot) and copies adjacent 16-byte chunks, or f16 elements for
/// unaligned shapes. Both SYCL-buffer-backed and USM-backed K/V memory is supported.
///
/// The K cache page is token-major, [block, head, slot, dim], which is also the order the cuDNN
/// graph reads (D stride 1): the copy below writes element (head, dim) of a token to
/// cache[block, head, slot, dim]. The V cache has the same page order, so its copy is a straight
/// block of contiguous elements.
::sycl::event submit_kv_cache_scatter(::sycl::queue& q,
                                      const std::vector<::sycl::event>& deps,
                                      const std::shared_ptr<cldnn::sycl::gpu_buffer>& kc_buf,
                                      std::byte* kc_usm,
                                      const std::shared_ptr<cldnn::sycl::gpu_buffer>& vc_buf,
                                      std::byte* vc_usm,
                                      const std::shared_ptr<cldnn::sycl::gpu_buffer>& kn_buf,
                                      const std::byte* kn_usm,
                                      const std::shared_ptr<cldnn::sycl::gpu_buffer>& vn_buf,
                                      const std::byte* vn_usm,
                                      const int32_t* past_lens,
                                      const int32_t* subseq_begins,
                                      const int32_t* block_indices,
                                      const int32_t* block_indices_begins,
                                      int64_t total_tokens,
                                      int64_t batch,
                                      int64_t kv_heads,
                                      int64_t k_head_size,
                                      int64_t v_head_size,
                                      int32_t block_size,
                                      int64_t num_blocks,
                                      int64_t block_indices_count,
                                      int64_t block_indices_begins_count,
                                      bool use_vector_chunks) {
    return q.submit([&](::sycl::handler& cgh) {
        cgh.depends_on(deps);

        ::sycl::accessor<std::byte, 1, ::sycl::access::mode::read_write> kc_acc;
        ::sycl::accessor<std::byte, 1, ::sycl::access::mode::read_write> vc_acc;
        ::sycl::accessor<std::byte, 1, ::sycl::access::mode::read> kn_acc;
        ::sycl::accessor<std::byte, 1, ::sycl::access::mode::read> vn_acc;
        const bool has_kc_acc = static_cast<bool>(kc_buf);
        const bool has_vc_acc = static_cast<bool>(vc_buf);
        const bool has_kn_acc = static_cast<bool>(kn_buf);
        const bool has_vn_acc = static_cast<bool>(vn_buf);
        if (has_kc_acc) {
            kc_acc = kc_buf->get_buffer().get_access<::sycl::access::mode::read_write>(cgh);
        }
        if (has_vc_acc) {
            vc_acc = vc_buf->get_buffer().get_access<::sycl::access::mode::read_write>(cgh);
        }
        if (has_kn_acc) {
            kn_acc = kn_buf->get_buffer().get_access<::sycl::access::mode::read>(cgh);
        }
        if (has_vn_acc) {
            vn_acc = vn_buf->get_buffer().get_access<::sycl::access::mode::read>(cgh);
        }

        constexpr int32_t work_group_size = 128;
        auto launch = [&](auto chunk_value) {
            using chunk_t = decltype(chunk_value);
            constexpr int32_t chunk_bytes = sizeof(chunk_t);
            const int32_t k_chunks_per_head = static_cast<int32_t>(k_head_size * 2 / chunk_bytes);
            const int32_t v_chunks_per_head = static_cast<int32_t>(v_head_size * 2 / chunk_bytes);
            const int32_t k_chunks = static_cast<int32_t>(kv_heads) * k_chunks_per_head;
            const int32_t v_chunks = static_cast<int32_t>(kv_heads) * v_chunks_per_head;
            const int32_t k_head_stride = static_cast<int32_t>(k_head_size * block_size * 2 / chunk_bytes);
            const int32_t v_head_stride = static_cast<int32_t>(v_head_size * block_size * 2 / chunk_bytes);

            cgh.parallel_for(::sycl::nd_range<1>(static_cast<size_t>(total_tokens) * work_group_size, work_group_size), [=](::sycl::nd_item<1> item) {
                const int64_t token = static_cast<int64_t>(item.get_group(0));
                const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
                if (token >= static_cast<int64_t>(subseq_begins[batch])) {
                    return;
                }

                int64_t bi = 0;
                int64_t upper_bound = batch;
                while (bi + 1 < upper_bound) {
                    const int64_t mid = bi + (upper_bound - bi) / 2;
                    if (static_cast<int64_t>(subseq_begins[mid]) <= token) {
                        bi = mid;
                    } else {
                        upper_bound = mid;
                    }
                }

                const int64_t local_token = token - static_cast<int64_t>(subseq_begins[bi]);
                const int64_t past_len = static_cast<int64_t>(past_lens[bi]);
                const int64_t block_begin = static_cast<int64_t>(block_indices_begins[bi]);
                if (local_token < 0 || past_len < 0 || block_begin < 0) {
                    return;
                }
                const int64_t cache_pos = past_len + local_token;
                const int64_t block_logical = cache_pos / block_size;
                const int64_t slot = cache_pos % block_size;
                const int64_t block_end = bi + 1 < block_indices_begins_count ? static_cast<int64_t>(block_indices_begins[bi + 1]) : block_indices_count;
                const int64_t block_index = block_begin + block_logical;
                if (block_end < block_begin || block_index < block_begin || block_index >= block_end || block_index >= block_indices_count) {
                    return;
                }
                const int64_t block_phys = static_cast<int64_t>(block_indices[block_index]);
                if (block_phys < 0 || block_phys >= num_blocks) {
                    return;
                }

                auto* key_cache = has_kc_acc ? kc_acc.template get_multi_ptr<::sycl::access::decorated::no>().get() : kc_usm;
                auto* value_cache = has_vc_acc ? vc_acc.template get_multi_ptr<::sycl::access::decorated::no>().get() : vc_usm;
                const auto* key_new = has_kn_acc ? kn_acc.template get_multi_ptr<::sycl::access::decorated::no>().get() : kn_usm;
                const auto* value_new = has_vn_acc ? vn_acc.template get_multi_ptr<::sycl::access::decorated::no>().get() : vn_usm;

                const int64_t k_src_offset = token * kv_heads * k_head_size * 2;
                const int64_t v_src_offset = token * kv_heads * v_head_size * 2;
                const int64_t k_dst_offset = (block_phys * kv_heads * k_head_size * block_size + slot * k_head_size) * 2;
                const int64_t v_dst_offset = (block_phys * kv_heads * v_head_size * block_size + slot * v_head_size) * 2;
                const auto* k_src = reinterpret_cast<const chunk_t*>(key_new + k_src_offset);
                const auto* v_src = reinterpret_cast<const chunk_t*>(value_new + v_src_offset);
                auto* k_dst = reinterpret_cast<chunk_t*>(key_cache + k_dst_offset);
                auto* v_dst = reinterpret_cast<chunk_t*>(value_cache + v_dst_offset);

                for (int32_t i = local_id; i < k_chunks; i += work_group_size) {
                    k_dst[(i / k_chunks_per_head) * k_head_stride + i % k_chunks_per_head] = k_src[i];
                }
                for (int32_t i = local_id; i < v_chunks; i += work_group_size) {
                    v_dst[(i / v_chunks_per_head) * v_head_stride + i % v_chunks_per_head] = v_src[i];
                }
            });
        };

        if (use_vector_chunks) {
            launch(::sycl::vec<uint32_t, 4>{});
        } else {
            launch(uint16_t{});
        }
    });
}

/// @brief Fills seq_len_q, seq_len_kv and the K/V page tables on the device.
///
/// Block indices are not shape-infer dependencies, so the host cannot read them. One work-group per
/// sequence writes its lengths and its page table row; the sliding-window shift of the decode path is
/// a shifted read of the same row, so no host copy of the table is ever needed.
::sycl::event submit_prepare_tables(::sycl::queue& q,
                                    const std::vector<::sycl::event>& deps,
                                    int32_t* seq_len_q,
                                    int32_t* seq_len_kv,
                                    int32_t* page_table_k,
                                    int32_t* page_table_v,
                                    const int32_t* past_lens,
                                    const int32_t* subseq_begins,
                                    const int32_t* block_indices,
                                    const int32_t* block_indices_begins,
                                    int64_t batch,
                                    int64_t table_size,
                                    int64_t block_indices_count,
                                    int64_t block_indices_begins_count,
                                    int32_t block_size,
                                    int64_t sliding_window,
                                    bool shift_for_sliding_window) {
    constexpr int32_t work_group_size = 128;
    return q.submit([&](::sycl::handler& cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for(::sycl::nd_range<1>(static_cast<size_t>(batch) * work_group_size, work_group_size), [=](::sycl::nd_item<1> item) {
            const int64_t i = static_cast<int64_t>(item.get_group(0));
            const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));

            const int32_t seq_q = subseq_begins[i + 1] - subseq_begins[i];
            const int32_t seq_kv = past_lens[i] + seq_q;

            // Block-aligned pre-filter of the sliding window of the decode graph: skip whole blocks
            // that lie entirely before the window, so at most sliding_window + block_size - 1 tokens
            // remain. The window itself is enforced exactly by the graph, which is why the skipped
            // length does not have to be a multiple of the window size.
            int64_t skip_blocks = 0;
            if (shift_for_sliding_window && sliding_window > 0 && seq_kv > sliding_window) {
                skip_blocks = (static_cast<int64_t>(seq_kv) - sliding_window) / block_size;
            }
            const int32_t effective_seq_kv = static_cast<int32_t>(static_cast<int64_t>(seq_kv) - skip_blocks * block_size);

            if (local_id == 0) {
                seq_len_q[i] = seq_q;
                seq_len_kv[i] = effective_seq_kv;
            }

            const int64_t block_begin = block_indices_begins[i];
            const int64_t block_end = i + 1 < block_indices_begins_count ? static_cast<int64_t>(block_indices_begins[i + 1]) : block_indices_count;
            const int64_t row_blocks = std::max<int64_t>(block_end - block_begin, 0);
            for (int64_t j = local_id; j < table_size; j += work_group_size) {
                const int64_t src = j + skip_blocks;
                // Entries past the sequence's blocks are never read (seq_len_kv bounds the attention),
                // so 0 keeps the table defined without a bounds check in the graph.
                const int32_t block = (block_begin >= 0 && src < row_blocks && block_begin + src < block_indices_count) ? block_indices[block_begin + src] : 0;
                page_table_k[i * table_size + j] = block;
                page_table_v[i * table_size + j] = block;
            }
        });
    });
}

/// @brief Copies scheduling metadata into the staging buffer when the model binds it as a SYCL buffer.
///
/// The table and the scatter kernels read this metadata through plain pointers, which a SYCL buffer
/// cannot provide without an accessor, so a buffer-backed input is copied into the USM staging buffer
/// first. The copies are tiny (a few int32 per sequence) and only run for such inputs.
::sycl::event submit_metadata_copy(::sycl::queue& q,
                                   const std::vector<::sycl::event>& deps,
                                   const std::shared_ptr<cldnn::sycl::gpu_buffer>& buf,
                                   void* dst,
                                   size_t bytes) {
    return q.submit([&](::sycl::handler& cgh) {
        cgh.depends_on(deps);
        auto src = buf->get_buffer().template get_access<::sycl::access::mode::read>(cgh);
        auto* out = static_cast<std::byte*>(dst);
        cgh.parallel_for(::sycl::range<1>(bytes), [=](::sycl::id<1> i) {
            out[i] = src[i];
        });
    });
}

}  // namespace

namespace {

/// @brief Host-side description of one execution of the cuDNN paged attention.
///
/// Everything the device body needs is decided in the prepare stage, where the plugin guarantees that
/// the shape-infer metadata has been produced: the body only enqueues stream-ordered CUDA calls.
struct pa_plan {
    int64_t batch = 0;
    int64_t hq = 0;
    int64_t hk = 0;
    int64_t dqk = 0;
    int64_t dv = 0;
    int64_t total_tokens = 0;
    int64_t q_rows = 0;  // staged query rows per sequence (1 when the packed layout is used directly)
    bool direct_io = false;
    bool causal = false;
    bool write_kv_cache = false;
    int32_t block_size = 0;
    int64_t num_blocks = 0;
    int64_t table_size = 0;
    int64_t sliding_window = 0;
    float scale = 1.0f;
    size_t elem_size = 2;

    std::vector<int32_t> seq_q;          // per sequence
    std::vector<int32_t> subseq_begins;  // batch + 1

    size_t seq_len_bytes = 0;
    size_t page_table_bytes = 0;
    size_t q_stage_bytes = 0;
    size_t o_stage_bytes = 0;
    size_t past_lens_bytes = 0;
    size_t subseq_begins_bytes = 0;
    size_t block_indices_bytes = 0;
    size_t block_indices_begins_bytes = 0;
    size_t workspace_bytes = 0;

    bool use_scatter = false;

    std::shared_ptr<const cached_graph> graph;
};

}  // namespace

struct paged_attention_cudnn : typed_primitive_cudnn_impl<paged_attention> {
    using parent = typed_primitive_cudnn_impl<paged_attention>;
    using parent::parent;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::cudnn::paged_attention_cudnn)

    // A clone is another instance of the same node: it starts without a prepared plan (the next update
    // computes one for its own parameters) and without the fallback workspace, which belongs to the
    // instance that allocated it.
    paged_attention_cudnn(const paged_attention_cudnn& other) : parent(other) {}

    paged_attention_cudnn& operator=(const paged_attention_cudnn&) = delete;

    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<paged_attention_cudnn>(*this);
    }

    // The internal buffers request a workspace whose size follows the KV bucket, so they have to be
    // refreshed every step; the plan is recomputed here from the current metadata.
    bool requires_update(primitive_inst&, const kernel_impl_params&) const override {
        return true;
    }

    void update(primitive_inst& inst, const kernel_impl_params& params) override {
        // Every update may carry different runtime shapes, and the internal buffer sizes follow them.
        invalidate_plan();
        (void)prepare(params);
        inst.update_shape_info_tensor(this->canonicalize_shapes(params));
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& params) const override {
        // The network allocates internal buffers before the first execution. Constant inputs already
        // sit in memory_deps at that point, so the presence of one metadata input does not mean the
        // step can be prepared: the other dependency can still be produced at runtime, and prepare()
        // reads the query, the caches, the new K/V, the block indices and the output as static layouts.
        // Keep a minimal set until all of them are concrete; update() then sizes the buffers and
        // realloc_intermediates() grows them.
        const bool metadata_ready =
            params.memory_deps.count(paged_attention::PAST_LENS) > 0 && params.memory_deps.count(paged_attention::SUBSEQUENCE_BEGINS) > 0;
        auto input_is_static = [&params](size_t idx) {
            return params.input_layouts.size() > idx && !params.input_layouts[idx].is_dynamic();
        };
        // The new-token K/V are read by the scatter kernel, whose extents prepare() derives from their
        // element count, so they must be concrete too whenever the primitive writes the cache.
        const bool kv_new_ready =
            !params.typed_desc<paged_attention>()->write_kv_cache || (input_is_static(paged_attention::KEY) && input_is_static(paged_attention::VALUE));
        const bool layouts_ready = input_is_static(paged_attention::QUERY) && input_is_static(paged_attention::KEY_CACHE) &&
                                   input_is_static(paged_attention::VALUE_CACHE) && input_is_static(paged_attention::BLOCK_INDICES) &&
                                   input_is_static(paged_attention::BLOCK_INDICES_BEGINS) && !params.get_output_layout(0).is_dynamic() && kv_new_ready;
        if (!metadata_ready || !layouts_ready) {
            return std::vector<BufferDescriptor>(pa_buffer_count, BufferDescriptor(static_cast<size_t>(4), ov::element::u8));
        }
        auto plan = prepare(params);
        std::vector<BufferDescriptor> descs;
        descs.reserve(pa_buffer_count);
        descs.emplace_back(zero_if_empty(plan->seq_len_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->seq_len_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->page_table_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->page_table_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->q_stage_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->o_stage_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->past_lens_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->subseq_begins_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->block_indices_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->block_indices_begins_bytes), ov::element::u8);
        descs.emplace_back(zero_if_empty(plan->workspace_bytes), ov::element::u8);
        return descs;
    }

    event::ptr execute_impl(const std::vector<event::ptr>& events, typed_primitive_inst<paged_attention>& instance) override {
        auto& network = instance.get_network();
        auto& stream = downcast<sycl::sycl_stream>(network.get_stream());
        if (instance.can_be_optimized()) {
            return stream.aggregate_events(events, false, instance.is_output());
        }

        auto& ctx = this->context(network.get_engine());

        const auto& params = *instance.get_impl_params();
        auto plan = get_plan(params);
        OPENVINO_ASSERT(plan->graph != nullptr, "[GPU] cuDNN paged attention has no prepared graph");

        ::sycl::queue& q = stream.get_sycl_queue();
        OPENVINO_ASSERT(q.get_backend() == ::sycl::backend::ext_oneapi_cuda, "[GPU] The cuDNN paged attention implementation requires the SYCL CUDA backend");

        auto require_usm = [](const memory::ptr& mem, const char* name) -> void* {
            auto usm = std::dynamic_pointer_cast<cldnn::sycl::gpu_usm>(mem);
            OPENVINO_ASSERT(usm != nullptr, "[GPU] The cuDNN paged attention implementation requires USM memory for ", name);
            return usm->buffer_ptr();
        };

        auto query_mem = instance.query_memory_ptr();
        auto output_mem = instance.output_memory_ptr(0);

        auto k_cache_mem = instance.key_cache_memory_ptr();
        auto v_cache_mem = instance.value_cache_memory_ptr();
        auto k_new_mem = instance.key_memory_ptr();
        auto v_new_mem = instance.value_memory_ptr();

        const auto& internals = instance.get_intermediates_memories();
        OPENVINO_ASSERT(internals.size() >= pa_buffer_count,
                        "[GPU] cuDNN paged attention expects ",
                        pa_buffer_count,
                        " internal buffers, got ",
                        internals.size());
        auto* seq_len_q_dev = static_cast<int32_t*>(require_usm(internals[static_cast<size_t>(pa_buffer::seq_len_q)], "seq_len_q"));
        auto* seq_len_kv_dev = static_cast<int32_t*>(require_usm(internals[static_cast<size_t>(pa_buffer::seq_len_kv)], "seq_len_kv"));
        auto* page_table_k = static_cast<int32_t*>(require_usm(internals[static_cast<size_t>(pa_buffer::page_table_k)], "page_table_k"));
        auto* page_table_v = static_cast<int32_t*>(require_usm(internals[static_cast<size_t>(pa_buffer::page_table_v)], "page_table_v"));
        auto* q_stage = static_cast<std::byte*>(require_usm(internals[static_cast<size_t>(pa_buffer::q_stage)], "query_stage"));
        auto* o_stage = static_cast<std::byte*>(require_usm(internals[static_cast<size_t>(pa_buffer::o_stage)], "output_stage"));
        auto stage_ptr = [&internals, &require_usm](pa_buffer slot, const char* name) {
            return require_usm(internals[static_cast<size_t>(slot)], name);
        };
        auto* past_lens_stage = static_cast<int32_t*>(stage_ptr(pa_buffer::past_lens_stage, "past_lens_stage"));
        auto* subseq_begins_stage = static_cast<int32_t*>(stage_ptr(pa_buffer::subseq_begins_stage, "subseq_begins_stage"));
        auto* block_indices_stage = static_cast<int32_t*>(stage_ptr(pa_buffer::block_indices_stage, "block_indices_stage"));
        auto* block_indices_begins_stage = static_cast<int32_t*>(stage_ptr(pa_buffer::block_indices_begins_stage, "block_indices_begins_stage"));

        void* workspace = nullptr;
        if (plan->workspace_bytes > 0) {
            auto workspace_usm = std::dynamic_pointer_cast<cldnn::sycl::gpu_usm>(internals[static_cast<size_t>(pa_buffer::workspace)]);
            void* candidate = workspace_usm ? workspace_usm->buffer_ptr() : nullptr;
            // cuDNN requires the workspace to be 256-byte aligned; a pooled buffer can start at any
            // offset, in which case an implementation-owned allocation is used instead.
            if (candidate != nullptr && reinterpret_cast<uintptr_t>(candidate) % 256 == 0) {
                workspace = candidate;
                GPU_DEBUG_LOG << "[cudnn pa] workspace from internal buffer" << std::endl;
            } else {
                workspace = fallback_workspace(plan->workspace_bytes, ctx);
                GPU_DEBUG_LOG << "[cudnn pa] workspace from cudaMalloc (internal buffer not usable)" << std::endl;
            }
        }

        const int64_t block_indices_count = static_cast<int64_t>(instance.input_memory_ptr(paged_attention::BLOCK_INDICES)->count());
        const int64_t block_indices_begins_count = static_cast<int64_t>(instance.input_memory_ptr(paged_attention::BLOCK_INDICES_BEGINS)->count());
        // Both kernels index block_indices_begins by sequence, so a shorter input would be read past its end.
        OPENVINO_ASSERT(block_indices_begins_count >= plan->batch,
                        "[GPU] cuDNN paged attention requires one block_indices_begins entry per subsequence, got ",
                        block_indices_begins_count,
                        " for ",
                        plan->batch,
                        " subsequences");

        std::vector<::sycl::event> deps = to_sycl_events(events);

        // The scheduling metadata is read on the device through plain pointers, so a buffer-backed input is
        // copied into its staging buffer first and the copy is added to the dependencies of the kernels.
        // Returns the device pointer of a metadata input, staging it first when it is a SYCL buffer.
        auto metadata_ptr = [&](const memory::ptr& mem, int32_t* stage, size_t capacity_bytes, const char* name) {
            if (auto usm = std::dynamic_pointer_cast<cldnn::sycl::gpu_usm>(mem)) {
                return static_cast<const int32_t*>(usm->buffer_ptr());
            }
            auto buf = std::dynamic_pointer_cast<cldnn::sycl::gpu_buffer>(mem);
            OPENVINO_ASSERT(buf != nullptr, "[GPU] The cuDNN paged attention requires USM or SYCL-buffer memory for ", name);
            const size_t bytes = mem->size();
            OPENVINO_ASSERT(bytes <= capacity_bytes,
                            "[GPU] cuDNN paged attention got ",
                            bytes,
                            " bytes of ",
                            name,
                            ", more than the ",
                            capacity_bytes,
                            " staged for it");
            deps.push_back(submit_metadata_copy(q, deps, buf, stage, bytes));
            return static_cast<const int32_t*>(stage);
        };
        const int32_t* past_lens = metadata_ptr(instance.past_lens_memory_ptr(), past_lens_stage, plan->past_lens_bytes, "past_lens");
        const int32_t* subseq_begins =
            metadata_ptr(instance.subsequence_begins_memory_ptr(), subseq_begins_stage, plan->subseq_begins_bytes, "subsequence_begins");
        const int32_t* block_indices = metadata_ptr(instance.block_indices_memory_ptr(), block_indices_stage, plan->block_indices_bytes, "block_indices");
        const int32_t* block_indices_begins =
            metadata_ptr(instance.block_indices_begins_memory_ptr(), block_indices_begins_stage, plan->block_indices_begins_bytes, "block_indices_begins");

        deps.push_back(submit_prepare_tables(q,
                                             deps,
                                             seq_len_q_dev,
                                             seq_len_kv_dev,
                                             page_table_k,
                                             page_table_v,
                                             past_lens,
                                             subseq_begins,
                                             block_indices,
                                             block_indices_begins,
                                             plan->batch,
                                             plan->table_size,
                                             block_indices_count,
                                             block_indices_begins_count,
                                             plan->block_size,
                                             plan->sliding_window,
                                             !plan->causal));

        auto aligned_for_16b = [](const memory::ptr& mem) {
            if (!mem) {
                return true;
            }
            auto usm = std::dynamic_pointer_cast<cldnn::sycl::gpu_usm>(mem);
            return usm == nullptr || reinterpret_cast<uintptr_t>(usm->buffer_ptr()) % 16 == 0;
        };
        const bool use_vector_chunks = plan->dqk % 8 == 0 && plan->dv % 8 == 0 && aligned_for_16b(k_cache_mem) && aligned_for_16b(v_cache_mem) &&
                                       aligned_for_16b(k_new_mem) && aligned_for_16b(v_new_mem);

        if (plan->write_kv_cache && plan->use_scatter) {
            auto k_cache_buf = std::dynamic_pointer_cast<cldnn::sycl::gpu_buffer>(k_cache_mem);
            auto v_cache_buf = std::dynamic_pointer_cast<cldnn::sycl::gpu_buffer>(v_cache_mem);
            auto k_new_buf = std::dynamic_pointer_cast<cldnn::sycl::gpu_buffer>(k_new_mem);
            auto v_new_buf = std::dynamic_pointer_cast<cldnn::sycl::gpu_buffer>(v_new_mem);
            deps.push_back(submit_kv_cache_scatter(q,
                                                   deps,
                                                   k_cache_buf,
                                                   k_cache_buf ? nullptr : static_cast<std::byte*>(require_usm(k_cache_mem, "key_cache")),
                                                   v_cache_buf,
                                                   v_cache_buf ? nullptr : static_cast<std::byte*>(require_usm(v_cache_mem, "value_cache")),
                                                   k_new_buf,
                                                   k_new_buf ? nullptr : static_cast<const std::byte*>(require_usm(k_new_mem, "key")),
                                                   v_new_buf,
                                                   v_new_buf ? nullptr : static_cast<const std::byte*>(require_usm(v_new_mem, "value")),
                                                   past_lens,
                                                   subseq_begins,
                                                   block_indices,
                                                   block_indices_begins,
                                                   plan->total_tokens,
                                                   plan->batch,
                                                   plan->hk,
                                                   plan->dqk,
                                                   plan->dv,
                                                   plan->block_size,
                                                   plan->num_blocks,
                                                   block_indices_count,
                                                   block_indices_begins_count,
                                                   use_vector_chunks));
        }

        // The device body only enqueues stream-ordered work; every value it uses was decided above.
        // The native command reads the caches and the new K/V, reads or writes the query and the output,
        // and reads the query and the output through accessors when they are buffer-backed.
        std::vector<native_mem> mems = {
            {k_cache_mem, false},
            {v_cache_mem, false},
            {k_new_mem, false},
            {v_new_mem, false},
            {query_mem, false},
            {output_mem, true},
        };

        auto cudnn_ctx = this->m_ctx;
        auto ev = submit_native(stream,
                                deps,
                                mems,
                                [plan, cudnn_ctx, q_stage, o_stage, workspace, seq_len_q_dev, seq_len_kv_dev, page_table_k, page_table_v](
                                    cudaStream_t native_stream,
                                    const std::array<void*, kMaxNativeMems>& ptrs) {
                                    if (!plan->direct_io) {
                                        const size_t hidden_q_bytes = static_cast<size_t>(plan->hq * plan->dqk) * plan->elem_size;
                                        // Padding rows must not contribute to the attention, so the staging buffers start zeroed.
                                        OV_CUDA_CHECK(cudaMemsetAsync(q_stage, 0, plan->q_stage_bytes, native_stream));
                                        OV_CUDA_CHECK(cudaMemsetAsync(o_stage, 0, plan->o_stage_bytes, native_stream));
                                        for (int64_t i = 0; i < plan->batch; ++i) {
                                            const size_t tokens = static_cast<size_t>(plan->seq_q[static_cast<size_t>(i)]);
                                            if (tokens == 0) {
                                                continue;
                                            }
                                            const size_t src = static_cast<size_t>(plan->subseq_begins[static_cast<size_t>(i)]) * hidden_q_bytes;
                                            const size_t dst = static_cast<size_t>(i * plan->q_rows) * hidden_q_bytes;
                                            OV_CUDA_CHECK(cudaMemcpyAsync(q_stage + dst,
                                                                          static_cast<char*>(ptrs[4]) + src,
                                                                          tokens * hidden_q_bytes,
                                                                          cudaMemcpyDeviceToDevice,
                                                                          native_stream));
                                        }
                                    }

                                    std::unordered_map<int64_t, void*> variant_pack = {
                                        {uid_value(sdpa_uid::q), plan->direct_io ? ptrs[4] : static_cast<void*>(q_stage)},
                                        {uid_value(sdpa_uid::k), ptrs[0]},
                                        {uid_value(sdpa_uid::v), ptrs[1]},
                                        {uid_value(sdpa_uid::o), plan->direct_io ? ptrs[5] : static_cast<void*>(o_stage)},
                                        {uid_value(sdpa_uid::page_table_k), page_table_k},
                                        {uid_value(sdpa_uid::page_table_v), page_table_v},
                                        {uid_value(sdpa_uid::seq_len_q), seq_len_q_dev},
                                        {uid_value(sdpa_uid::seq_len_kv), seq_len_kv_dev},
                                    };

                                    cudnn_ctx->execute(native_stream, *plan->graph, variant_pack, workspace);

                                    if (!plan->direct_io) {
                                        const size_t hidden_v_bytes = static_cast<size_t>(plan->hq * plan->dv) * plan->elem_size;
                                        for (int64_t i = 0; i < plan->batch; ++i) {
                                            const size_t tokens = static_cast<size_t>(plan->seq_q[static_cast<size_t>(i)]);
                                            if (tokens == 0) {
                                                continue;
                                            }
                                            const size_t src = static_cast<size_t>(i * plan->q_rows) * hidden_v_bytes;
                                            const size_t dst = static_cast<size_t>(plan->subseq_begins[static_cast<size_t>(i)]) * hidden_v_bytes;
                                            OV_CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(ptrs[5]) + dst,
                                                                          o_stage + src,
                                                                          tokens * hidden_v_bytes,
                                                                          cudaMemcpyDeviceToDevice,
                                                                          native_stream));
                                        }
                                    }
                                });

        invalidate_plan();
        return ev;
    }

    static std::unique_ptr<primitive_impl> create(const paged_attention_node&, const kernel_impl_params& impl_params) {
        auto& engine = impl_params.prog->get_engine();
        auto& config = impl_params.prog->get_config();
        auto impl = std::make_unique<paged_attention_cudnn>(engine, config, nullptr);
        impl->m_ctx = cudnn_context::get(engine);
        return impl;
    }

private:
    /// @brief Host-side prepare stage.
    ///
    /// Reads the shape-infer metadata (past_lens, subsequence_begins, max_context_len), which the plugin
    /// has already waited for, decides every value of the execution, builds or looks up the cuDNN graph
    /// and computes the device buffer sizes. Runs once per step.
    std::shared_ptr<pa_plan> prepare(const kernel_impl_params& params) const {
        std::lock_guard<std::mutex> lock(m_plan_mutex);
        if (m_plan != nullptr) {
            return m_plan;
        }

        auto& eng = params.prog->get_engine();
        // A restored implementation starts without a context, so this call is the only owner of it: take the
        // strong reference through context() instead of dereferencing a temporary that the weak registry drops.
        auto& ctx = this->context(eng);
        auto plan = std::make_shared<pa_plan>();

        const auto& prim = params.typed_desc<paged_attention>();
        const auto& q_layout = params.input_layouts.at(paged_attention::QUERY);
        const auto& k_cache_layout = params.input_layouts.at(paged_attention::KEY_CACHE);
        const auto& v_cache_layout = params.input_layouts.at(paged_attention::VALUE_CACHE);
        const auto& o_layout = params.output_layouts.at(0);

        auto read_i32 = [&params](size_t idx, const char* name) {
            auto it = params.memory_deps.find(idx);
            OPENVINO_ASSERT(it != params.memory_deps.end(), "[GPU] cuDNN paged attention requires ", name, " as a shape inference dependency");
            mem_lock<int32_t, mem_lock_type::read> lock(it->second, *params.strm);
            return std::vector<int32_t>(lock.begin(), lock.end());
        };

        const auto past_lens = read_i32(paged_attention::PAST_LENS, "past_lens");
        const auto subseq_begins = read_i32(paged_attention::SUBSEQUENCE_BEGINS, "subsequence_begins");
        int32_t max_context_len = 0;
        if (params.memory_deps.count(paged_attention::MAX_CONTEXT_LEN) > 0) {
            const auto max_context = read_i32(paged_attention::MAX_CONTEXT_LEN, "max_context_len");
            if (!max_context.empty()) {
                max_context_len = std::max<int32_t>(max_context[0], 0);
            }
        }

        OPENVINO_ASSERT(subseq_begins.size() >= 2, "[GPU] cuDNN paged attention requires at least one subsequence");
        plan->batch = static_cast<int64_t>(subseq_begins.size()) - 1;
        OPENVINO_ASSERT(subseq_begins.front() == 0, "[GPU] cuDNN paged attention requires subsequence_begins to start at 0");
        OPENVINO_ASSERT(static_cast<int64_t>(past_lens.size()) >= plan->batch,
                        "[GPU] cuDNN paged attention got ",
                        past_lens.size(),
                        " past_lens for ",
                        plan->batch,
                        " subsequences");

        plan->hq = static_cast<int64_t>(prim->heads_num);
        plan->hk = static_cast<int64_t>(prim->kv_heads_num);
        plan->dqk = static_cast<int64_t>(prim->k_head_size);
        plan->dv = static_cast<int64_t>(prim->v_head_size);
        plan->block_size = static_cast<int32_t>(prim->get_block_size());
        plan->elem_size = 2;  // f16 only, enforced by validate_impl
        plan->write_kv_cache = prim->write_kv_cache;
        plan->scale = prim->scale_val.value_or(1.0f / std::sqrt(static_cast<float>(plan->dqk)));
        plan->subseq_begins = subseq_begins;

        plan->seq_q.resize(static_cast<size_t>(plan->batch));
        int64_t max_seq_q = 0;
        int64_t max_seq_kv = 0;
        plan->total_tokens = 0;
        for (int64_t i = 0; i < plan->batch; ++i) {
            const int32_t seq_q = subseq_begins[static_cast<size_t>(i) + 1] - subseq_begins[static_cast<size_t>(i)];
            OPENVINO_ASSERT(seq_q > 0, "[GPU] cuDNN paged attention does not support empty subsequences");
            const int32_t seq_kv = past_lens[static_cast<size_t>(i)] + seq_q;
            OPENVINO_ASSERT(past_lens[static_cast<size_t>(i)] >= 0, "[GPU] cuDNN paged attention got a negative past_len");
            plan->seq_q[static_cast<size_t>(i)] = seq_q;
            plan->total_tokens += seq_q;
            max_seq_q = std::max<int64_t>(max_seq_q, seq_q);
            max_seq_kv = std::max<int64_t>(max_seq_kv, seq_kv);
        }
        OPENVINO_ASSERT(static_cast<int64_t>(q_layout.count()) == plan->total_tokens * plan->hq * plan->dqk,
                        "[GPU] cuDNN paged attention got an unexpected packed query size");
        OPENVINO_ASSERT(static_cast<int64_t>(o_layout.count()) == plan->total_tokens * plan->hq * plan->dv,
                        "[GPU] cuDNN paged attention got an unexpected packed output size");
        if (plan->write_kv_cache) {
            // The scatter kernel launches one work-group per new token and reads a whole token from each
            // input, so a shorter K or V would be read past its end.
            const int64_t k_new_count = static_cast<int64_t>(params.input_layouts.at(paged_attention::KEY).count());
            const int64_t v_new_count = static_cast<int64_t>(params.input_layouts.at(paged_attention::VALUE).count());
            OPENVINO_ASSERT(k_new_count == plan->total_tokens * plan->hk * plan->dqk,
                            "[GPU] cuDNN paged attention got ",
                            k_new_count,
                            " key elements for ",
                            plan->total_tokens,
                            " new tokens");
            OPENVINO_ASSERT(v_new_count == plan->total_tokens * plan->hk * plan->dv,
                            "[GPU] cuDNN paged attention got ",
                            v_new_count,
                            " value elements for ",
                            plan->total_tokens,
                            " new tokens");
        }

        plan->causal = max_seq_q > 1;
        plan->direct_io = !plan->causal;
        plan->q_rows = plan->direct_io ? 1 : round_up(max_seq_q, 256);
        // The window keeps both meanings: the page table kernel skips whole blocks for it in decode,
        // and the graph carries it so that the remaining tokens outside the window are masked exactly.
        plan->sliding_window = static_cast<int64_t>(prim->sliding_window);

        const int64_t max_seq_len_kv = max_context_len > 0 ? static_cast<int64_t>(max_context_len) : max_seq_kv;
        const int64_t bucket = kv_bucket_size(prim->get_block_size());
        int64_t max_seq_kv_build = round_up(std::max<int64_t>(max_seq_len_kv, 1), bucket);
        // With a sliding window a decode step never attends more than window + block_size - 1 tokens:
        // the page table kernel drops every block before the window. Sizing the table and the graph from
        // that bound keeps the per-sequence table small and the graph key constant once the window is
        // saturated, instead of one descriptor per KV bucket of the whole context. Prefill keeps the
        // full context because every query can attend the whole prefix.
        if (!plan->causal && plan->sliding_window > 0) {
            const int64_t window_bound = round_up(plan->sliding_window + plan->block_size - 1, bucket);
            max_seq_kv_build = std::min(max_seq_kv_build, window_bound);
        }
        plan->table_size = (max_seq_kv_build + plan->block_size - 1) / plan->block_size;

        const int64_t k_block_elems = plan->hk * plan->dqk * plan->block_size;
        const int64_t v_block_elems = plan->hk * plan->dv * plan->block_size;
        OPENVINO_ASSERT(static_cast<int64_t>(k_cache_layout.count()) % k_block_elems == 0 && static_cast<int64_t>(v_cache_layout.count()) % v_block_elems == 0,
                        "[GPU] cuDNN paged attention got a KV cache that is not a whole number of blocks");
        const int64_t k_blocks = static_cast<int64_t>(k_cache_layout.count()) / k_block_elems;
        const int64_t v_blocks = static_cast<int64_t>(v_cache_layout.count()) / v_block_elems;
        OPENVINO_ASSERT(k_blocks == v_blocks, "[GPU] cuDNN paged attention requires the K and V caches to have the same number of blocks");
        plan->num_blocks = k_blocks;

        auto to_cache_container_desc = [&](const layout& l, int64_t head_size, const char* name) {
            OPENVINO_ASSERT(!l.is_dynamic() && l.get_rank() == 4, "[GPU] cuDNN paged attention requires a static rank-4 ", name);
            const auto sizes = l.get_tensor().sizes(format::bfyx);
            OPENVINO_ASSERT(sizes[1] == plan->hk, "[GPU] cuDNN paged attention got an unexpected number of KV heads in ", name);
            bhsd_desc desc{};
            desc.b = plan->num_blocks;
            desc.h = plan->hk;
            desc.s = plan->block_size;
            desc.d = head_size;
            // Both pages are token-major, [block, head, slot, dim], so they are contiguous in the BHSD strides
            // below. Shape inference already requires the block size at dim[2] of a static K cache.
            OPENVINO_ASSERT(sizes[2] == plan->block_size && sizes[3] == head_size,
                            "[GPU] cuDNN paged attention requires a token-major ",
                            name,
                            " page [block, head, slot, dim]");
            desc.stride = {plan->hk * plan->block_size * head_size, plan->block_size * head_size, head_size, 1};
            return desc;
        };

        bhsd_desc k_desc = to_cache_container_desc(k_cache_layout, plan->dqk, "K cache");
        bhsd_desc v_desc = to_cache_container_desc(v_cache_layout, plan->dv, "V cache");

        bhsd_desc q_desc{};
        q_desc.b = plan->batch;
        q_desc.h = plan->hq;
        q_desc.s = plan->q_rows;
        q_desc.d = plan->dqk;
        q_desc.stride = {plan->hq * plan->q_rows * plan->dqk, plan->dqk, plan->hq * plan->dqk, 1};
        bhsd_desc o_desc = q_desc;
        o_desc.d = plan->dv;
        o_desc.stride = {plan->hq * plan->q_rows * plan->dv, plan->dv, plan->hq * plan->dv, 1};

        paged_kv_desc paged{};
        paged.num_blocks = plan->num_blocks;
        paged.block_size = plan->block_size;
        paged.table_size = plan->table_size;
        paged.max_seq_len_kv = max_seq_kv_build;

        sdpa_graph_desc desc{};
        desc.q = q_desc;
        desc.k = k_desc;
        desc.v = v_desc;
        desc.o = o_desc;
        desc.io_type = ov::element::f16;
        desc.scale = plan->scale;
        // Decode needs the bottom-right diagonal too when a sliding window is set: cuDNN aligns the
        // window to the end of the KV range through it, and with a single query the causal part of
        // the mask allows every valid key. Without a window the decode mask would only be overhead.
        desc.mask = (plan->causal || plan->sliding_window > 0) ? causal_mask::bottom_right : causal_mask::none;
        desc.sliding_window = plan->sliding_window;
        desc.padding_mask = true;
        desc.paged = paged;

        plan->graph = ctx.get_or_build(desc);

        // After a prefill the next step is a single-token decode. Build that graph now, in the same host-side
        // stage, so the decode step starts with a cache hit instead of a build. It is auxiliary: a failure here
        // must not fail the current step, and decode rebuilds the graph on its first call if it is missing.
        if (plan->causal) {
            auto decode_desc = desc;
            decode_desc.q.s = 1;
            decode_desc.q.stride = {plan->hq * plan->dqk, plan->dqk, plan->hq * plan->dqk, 1};
            decode_desc.o.s = 1;
            decode_desc.o.stride = {plan->hq * plan->dv, plan->dv, plan->hq * plan->dv, 1};
            decode_desc.mask = plan->sliding_window > 0 ? causal_mask::bottom_right : causal_mask::none;
            // Same bound as the decode step itself, so the prewarm builds the descriptor the next
            // step looks up.
            int64_t next_seq_kv = round_up(max_seq_kv + 1, bucket);
            if (plan->sliding_window > 0) {
                next_seq_kv = std::min(next_seq_kv, round_up(plan->sliding_window + plan->block_size - 1, bucket));
            }
            decode_desc.paged->max_seq_len_kv = next_seq_kv;
            decode_desc.paged->table_size = (next_seq_kv + plan->block_size - 1) / plan->block_size;
            try {
                (void)ctx.get_or_build(decode_desc);
            } catch (const std::exception& e) {
                GPU_DEBUG_LOG << "[cudnn pa] decode graph prewarm failed: " << e.what() << std::endl;
            }
        }

        auto input_count = [&params](size_t idx) {
            return static_cast<size_t>(params.input_layouts.at(idx).count());
        };
        plan->seq_len_bytes = static_cast<size_t>(plan->batch) * sizeof(int32_t);
        plan->past_lens_bytes = plan->seq_len_bytes;
        plan->subseq_begins_bytes = input_count(paged_attention::SUBSEQUENCE_BEGINS) * sizeof(int32_t);
        // A shared prefix lets several sequences reference the same physical block, so block_indices can be
        // longer than the cache block count and its size comes from the input itself.
        plan->block_indices_bytes = input_count(paged_attention::BLOCK_INDICES) * sizeof(int32_t);
        plan->block_indices_begins_bytes = input_count(paged_attention::BLOCK_INDICES_BEGINS) * sizeof(int32_t);
        plan->page_table_bytes = static_cast<size_t>(plan->batch * plan->table_size) * sizeof(int32_t);
        plan->q_stage_bytes = plan->direct_io ? 0 : static_cast<size_t>(plan->batch * plan->q_rows * plan->hq * plan->dqk) * plan->elem_size;
        plan->o_stage_bytes = plan->direct_io ? 0 : static_cast<size_t>(plan->batch * plan->q_rows * plan->hq * plan->dv) * plan->elem_size;
        plan->workspace_bytes = static_cast<size_t>(std::max<int64_t>(plan->graph->workspace_bytes, 0));

        const bool scatter_sizes_ok = plan->total_tokens > 0 && plan->hq > 0 && plan->hk > 0 && plan->dqk > 0 && plan->dv > 0 && plan->num_blocks > 0 &&
                                      plan->hk * std::max(plan->dqk, plan->dv) * plan->block_size < std::numeric_limits<int32_t>::max();
        plan->use_scatter = plan->write_kv_cache && scatter_sizes_ok;

        GPU_DEBUG_LOG << "[cudnn pa] prepare batch=" << plan->batch << " total_tokens=" << plan->total_tokens << " hq=" << plan->hq << " hk=" << plan->hk
                      << " dqk=" << plan->dqk << " dv=" << plan->dv << " causal=" << plan->causal << " q_rows=" << plan->q_rows
                      << " table_size=" << plan->table_size << " max_seq_kv=" << max_seq_kv_build << " sliding_window=" << plan->sliding_window
                      << " workspace=" << plan->workspace_bytes << " scale=" << plan->scale << std::endl;
        GPU_DEBUG_TRACE_DETAIL << "[cudnn pa] q=" << desc.q << " k=" << desc.k << " v=" << desc.v << " o=" << desc.o << std::endl;

        m_plan = plan;
        return plan;
    }

    std::shared_ptr<pa_plan> get_plan(const kernel_impl_params& params) const {
        {
            std::lock_guard<std::mutex> lock(m_plan_mutex);
            if (m_plan != nullptr) {
                return m_plan;
            }
        }
        return prepare(params);
    }

    void invalidate_plan() const {
        std::lock_guard<std::mutex> lock(m_plan_mutex);
        m_plan.reset();
    }

    /// @brief Implementation-owned workspace, used only when the internal buffer cannot be handed to
    /// cuDNN (for example an unaligned pooled buffer). Grows and is never freed before the context goes.
    void* fallback_workspace(size_t bytes, cudnn_context& ctx) {
        if (m_fallback_workspace == nullptr || m_fallback_workspace_bytes < bytes) {
            cu_context_guard guard(ctx.cu_context());
            if (m_fallback_workspace != nullptr) {
                OV_CUDA_CHECK(cudaFree(m_fallback_workspace));
                m_fallback_workspace = nullptr;
                m_fallback_workspace_bytes = 0;
            }
            OV_CUDA_CHECK(cudaMalloc(&m_fallback_workspace, bytes));
            m_fallback_workspace_bytes = bytes;
        }
        return m_fallback_workspace;
    }

public:
    ~paged_attention_cudnn() override {
        if (m_fallback_workspace != nullptr) {
            try {
                if (m_ctx) {
                    cu_context_guard guard(m_ctx->cu_context());
                    (void)cudaFree(m_fallback_workspace);
                }
            } catch (...) {
                GPU_DEBUG_LOG << "[cudnn pa] workspace release failed" << std::endl;
            }
            m_fallback_workspace = nullptr;
        }
    }

private:
    mutable std::mutex m_plan_mutex;
    mutable std::shared_ptr<pa_plan> m_plan;
    void* m_fallback_workspace = nullptr;
    size_t m_fallback_workspace_bytes = 0;
};

std::unique_ptr<primitive_impl> PagedAttentionImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<paged_attention>());
    return paged_attention_cudnn::create(static_cast<const paged_attention_node&>(node), params);
}

bool PagedAttentionImplementationManager::validate_impl(const program_node& node) const {
    assert(node.is_type<paged_attention>());
    const auto& pa_node = node.as<paged_attention>();
    const auto& prim = pa_node.get_primitive();

    // Outputs and inputs this implementation has no code path for.
    if (prim->has_scores_output() || prim->has_alibi || prim->has_rotated_blocks || prim->has_xattention || prim->has_score_aggregation ||
        prim->has_sink_input || prim->has_adaptive_rkv || prim->has_token_type_ids || prim->has_qq_bias) {
        return false;
    }

    // Without an explicit scale the graph would use 1/sqrt(head_size) while the model may pass another
    // value through the scale input, so such a node is left to the OCL implementation.
    if (!prim->scale_val.has_value()) {
        return false;
    }

    if (!validate::head_dim_supported(prim->k_head_size) || !validate::head_dim_supported(prim->v_head_size)) {
        return false;
    }

    const std::vector<const layout*> inputs = {
        &pa_node.get_input_layout(paged_attention::QUERY),
        &pa_node.get_input_layout(paged_attention::KEY),
        &pa_node.get_input_layout(paged_attention::VALUE),
        &pa_node.get_input_layout(paged_attention::KEY_CACHE),
        &pa_node.get_input_layout(paged_attention::VALUE_CACHE),
    };

    static const std::vector<format::type> supported_formats = {format::any, format::bfyx};
    for (const auto* l : inputs) {
        if (!one_of(l->format.value, supported_formats)) {
            return false;
        }
        if (validate::has_any_padding(*l) || validate::has_static_zero_dim(*l)) {
            return false;
        }
    }
    const auto& out_layout = pa_node.get_output_layout(0);
    if (!one_of(out_layout.format.value, supported_formats) || validate::has_any_padding(out_layout) || validate::has_static_zero_dim(out_layout)) {
        return false;
    }

    // f16 only: cuDNN SDPA takes fp16/bf16 inputs, and the cache copy path is written for 2-byte elements.
    const auto io_type = pa_node.get_output_layout(0).data_type;
    if (io_type != ov::element::f16) {
        return false;
    }
    for (const auto* l : inputs) {
        if (l->data_type != io_type) {
            return false;
        }
    }

    if (pa_node.get_input_layout(paged_attention::KEY_CACHE).get_rank() != 4 || pa_node.get_input_layout(paged_attention::VALUE_CACHE).get_rank() != 4) {
        return false;
    }

    return true;
}

}  // namespace cudnn
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::cudnn::paged_attention_cudnn)
