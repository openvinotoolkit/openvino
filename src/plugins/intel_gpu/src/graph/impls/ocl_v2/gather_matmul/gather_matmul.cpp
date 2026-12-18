// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
#include <algorithm>
#include <map>
#include <mutex>

#include "gather_matmul_gen_micro.hpp"
#include "gathermatmul_sort_gen.hpp"
#include "gathermatmul_gather_gen.hpp"
#include "gathermatmul_batched_gemm_gen.hpp"
#include "gathermatmul_scatter_gen.hpp"
// clang-format on

#include <array>

#include "../moe/lru_cache.hpp"
#include "../moe/moe_otd_runtime.hpp"
#include "../primitive_ocl_base.hpp"
#include "../utils/jitter.hpp"
#include "../utils/kernel_generator.hpp"
#include "common_utils/dispatch_utils.hpp"
#include "common_utils/jitter.hpp"
#include "gather_matmul_impl.hpp"
#include "gather_matmul_inst.h"
#include "gathermatmul_t1_dpas_gen.hpp"
#include "gathermatmul_t1_gen.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "ocl_v2/utils/fused_ops_jitter.hpp"

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
#    include <cstdlib>
#    include <memory>
#    include <oneapi/dnnl/dnnl.hpp>
#    include <unordered_map>

#    include "intel_gpu/primitives/swiglu.hpp"
#    include "intel_gpu/runtime/lru_cache.hpp"
#endif

namespace ov::intel_gpu::ocl {
namespace {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
inline bool is_prefill_stage(const RuntimeParams& params) {
    const auto& input_shape = params.input_layouts[0].get_partial_shape();
    const auto n_tokens = input_shape[1];
    if (n_tokens.is_dynamic()) {
        return false;
    }
    return n_tokens.get_length() > 1;
}

constexpr int32_t BATCHED_PREFILL_THRESHOLD = 16;

inline bool use_batched_prefill(const GatherMatmulRuntimeParams* rtp) {
    return rtp->n_tokens > BATCHED_PREFILL_THRESHOLD;
}

inline bool has_fused_swiglu(const kernel_impl_params& params) {
    return std::any_of(params.fused_desc.begin(), params.fused_desc.end(), [](const auto& fd) {
        return fd.template is_type<swiglu>();
    });
}

// Local to avoid an ocl_v2 → onednn link dependency.
inline dnnl::memory::data_type convert_data_type(cldnn::data_types dt) {
    switch (dt) {
    case cldnn::data_types::f32:
        return dnnl::memory::data_type::f32;
    case cldnn::data_types::f16:
        return dnnl::memory::data_type::f16;
    case cldnn::data_types::i8:
        return dnnl::memory::data_type::s8;
    case cldnn::data_types::u8:
        return dnnl::memory::data_type::u8;
    case cldnn::data_types::i32:
        return dnnl::memory::data_type::s32;
    case cldnn::data_types::i4:
        return dnnl::memory::data_type::s4;
    case cldnn::data_types::u4:
        return dnnl::memory::data_type::u4;
    case cldnn::data_types::u2:
        return dnnl::memory::data_type::u2;
    case cldnn::data_types::u3:
        return dnnl::memory::data_type::u3;
    default:
        throw std::invalid_argument("[GPU] gather_matmul: unsupported cldnn->onednn type conversion");
    }
}

// OCL micro + batched_gemm kernels are u4/i4-only; everything else must take the onednn-grouped path.
inline bool weights_need_onednn_grouped(const kernel_impl_params& params) {
    const auto& weights_layout = params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT];
    const auto dt = weights_layout.data_type;
    return dt != cldnn::data_types::u4 && dt != cldnn::data_types::i4;
}
#endif

enum GatherMatmulInternalBufferIdx {
    GATHERED_A = 0,        // f16, n_tokens * top_k * K
    GROUP_EXPERT_IDS = 1,  // i32, n_all_experts * top_k
    GROUP_SLOT_IDS = 2,    // i32, n_all_experts * top_k
    GROUP_OFFSETS = 3,     // i32, n_all_experts * top_k
    GROUP_SIZES = 4,       // i32, n_all_experts * top_k
    TOKEN_MAP = 5,         // i32, n_tokens * top_k
    NUM_GROUPS = 6,        // i32, 1
    // Cumulative per-expert end-offsets consumed by dnnl::memory::desc::grouped().
    EXPERT_OFFSETS = 7,  // i32, n_all_experts
    // Conditionally allocated: dominates internal memory at typical MoE shapes.
    PACKED_OUT = 8,  // f16, n_tokens * top_k * N
};

class GatherMatmulOCLImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GatherMatmulOCLImpl)

    // OFFLOAD_RATIO (desc.lru_expert_num > 0): WEIGHT holds lru_expert_num expert slots (the constant is partially uploaded)
    // and the experts a call routes to are loaded into them on demand, from the weights file. The kernels address slots:
    // INDICES is replaced by a remapped copy, and per-expert bias / scales / zero points by slot copies of them. A call
    // that routes to more experts than there are slots runs in passes; entries of the other passes carry expert id -1,
    // which every kernel skips, so each output row is written by one pass.
    struct ExpertOffload {
        std::shared_ptr<moe::LRUCache> lru;
        std::unique_ptr<moe_otd::ParallelWeightReader> reader;
        // per input index: the slot copy (BIAS, WEIGHT_SCALE, WEIGHT_ZP) or the remapped INDICES, null where unused
        std::array<memory::ptr, 6> substitutes{};
        const void* weight_handle = nullptr;         // the WEIGHT allocation the LRU describes
        std::vector<std::vector<uint8_t>> host_ids;  // remapped INDICES per pass, kept until the upload has run
    };
    std::shared_ptr<ExpertOffload> m_offload;

    // The host copy of the routing produced by one primitive, shared by the offloaded expert layers that consume it
    struct SharedRouting {
        const primitive_inst* leader = nullptr;  // the consumer that runs first and reads it
        std::vector<int64_t> ids;
    };
    static SharedRouting& shared_routing(const primitive_inst& instance) {
        static std::mutex mutex;
        static std::map<std::pair<uint32_t, const primitive_inst*>, SharedRouting> table;  // (network, producer)
        const auto* producer = instance.dependencies()[gather_matmul::BGMInputIdx::INDICES].first;
        std::lock_guard<std::mutex> lock(mutex);
        return table[{instance.get_network().get_id(), producer}];  // std::map nodes are stable
    }

    [[nodiscard]] cldnn::kernel_arguments_data get_arguments(const primitive_inst& instance) const override {
        auto args = PrimitiveImplOCL::get_arguments(instance);
        if (m_offload) {
            for (size_t i = 0; i < m_offload->substitutes.size() && i < args.inputs.size(); ++i) {
                if (m_offload->substitutes[i]) {
                    args.inputs[i] = m_offload->substitutes[i];
                }
            }
        }
        return args;
    }

    // The memory a kernel reads for input `idx`: the slot-side substitute when offloading
    [[nodiscard]] memory::ptr input_memory(const primitive_inst& instance, size_t idx) const {
        if (m_offload && idx < m_offload->substitutes.size() && m_offload->substitutes[idx]) {
            return m_offload->substitutes[idx];
        }
        return instance.input_memory_ptr(idx);
    }
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    static constexpr bool prefill = true;

    // Per-token stages
    Stage::Ptr regular_micro_single_token = make_stage<GatherMatmulMicroGenerator>(!prefill);
    Stage::Ptr regular_micro_multi_tokens = make_stage<GatherMatmulMicroGenerator>(prefill);

    // Batched OCL prefill stages
    Stage::Ptr batched_sort = make_stage<GatherMatmulSortGenerator>();
    Stage::Ptr batched_gather = make_stage<GatherMatmulGatherGenerator>();
    Stage::Ptr batched_gemm = make_stage<GatherMatmulBatchedGemmGenerator>();

    // Onednn-grouped prefill stages (sort packs expert-major; scatter unpacks).
    Stage::Ptr onednn_sort = make_stage<GatherMatmulOnednnSortGenerator>();
    Stage::Ptr onednn_scatter = make_stage<GatherMatmulScatterGenerator>();
#endif
    // Base-3 ternary (t1) and binary (u1) weights: dp4a GEMV per (column, token, slot); from
    // gathermatmul_t1_dpas_min_tokens() tokens the expert-major int8 DPAS prefill (gathermatmul_t1_dpas.cl, 7 stages).
    Stage::Ptr t1_gemv = make_stage<GatherMatmulT1Generator>();
    Stage::Ptr t1_quant = make_stage<GatherMatmulT1Generator>(true);
    std::array<Stage::Ptr, 7> t1d = {make_stage<GatherMatmulT1DpasGenerator>(1),
                                     make_stage<GatherMatmulT1DpasGenerator>(2),
                                     make_stage<GatherMatmulT1DpasGenerator>(3),
                                     make_stage<GatherMatmulT1DpasGenerator>(4),
                                     make_stage<GatherMatmulT1DpasGenerator>(5),
                                     make_stage<GatherMatmulT1DpasGenerator>(6),
                                     make_stage<GatherMatmulT1DpasGenerator>(7)};

    explicit GatherMatmulOCLImpl() : PrimitiveImplOCL(GatherMatmulImpl::get_type_info_static()) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // GATHER_MATMUL_USE_ONEDNN_PREFILL gates the dnnl-grouped large-prefill path (default off).
        _use_onednn_grouped = std::getenv("GATHER_MATMUL_USE_ONEDNN_PREFILL") != nullptr;
#endif
    }
    explicit GatherMatmulOCLImpl(const RuntimeParams& impl_param) : GatherMatmulOCLImpl() {
        auto params = impl_param;
        GPU_DEBUG_TRACE_DETAIL << "GatherMatmul create stages for dynamic = " << params.is_dynamic() << "\n";
        if (params.typed_desc<gather_matmul>()->weights_t1 || params.typed_desc<gather_matmul>()->weights_u1) {
            if (gathermatmul_t1_shared_quant(params)) {
                add_stage(t1_quant, params);
            }
            add_stage(t1_gemv, params);
            if (gathermatmul_t1_dpas_supported(params)) {
                for (auto& st : t1d) {
                    add_stage(st, params);
                }
            }
            return;
        }

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // Non-u4/i4 weights have no functional OCL path; force onednn-grouped.
        const bool need_onednn_for_weights = weights_need_onednn_grouped(params);
        if (need_onednn_for_weights) {
            _use_onednn_grouped = true;
        }

        GPU_DEBUG_TRACE_DETAIL << "GatherMatmul :: use_onednn_grouped=" << _use_onednn_grouped << " need_onednn_for_weights=" << need_onednn_for_weights
                               << std::endl;

        add_stage(regular_micro_multi_tokens, params);
        add_stage(regular_micro_single_token, params);

        // Always registered: serve as fallback when onednn declines (e.g. fused swiglu).
        add_stage(batched_sort, params);
        add_stage(batched_gather, params);
        add_stage(batched_gemm, params);

        if (_use_onednn_grouped) {
            add_stage(onednn_sort, params);
            add_stage(onednn_scatter, params);
        }
#endif
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        auto copy = make_deep_copy<GatherMatmulOCLImpl>(this);
        // the slots belong to one instance's WEIGHT: a clone starts with none loaded
        static_cast<GatherMatmulOCLImpl*>(copy.get())->m_offload.reset();
        return copy;
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        std::vector<BufferDescriptor> descs;

        const auto& input_shape = params.input_layouts[gather_matmul::BGMInputIdx::INPUT].get_shape();
        const auto& weight_shape = params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT].get_shape();
        const auto& indices_shape = params.input_layouts[gather_matmul::BGMInputIdx::INDICES].get_shape();

        size_t n_tokens = input_shape[1];
        size_t top_k = indices_shape[1];
        const auto desc = params.typed_desc<gather_matmul>();
        const bool packed_lowbit = desc->weights_t1 || desc->weights_u1;  // packed bytes; K is t1_k
        size_t k = weight_shape.size() == 4 ? weight_shape[2] * weight_shape[3] : weight_shape[2];
        if (packed_lowbit) {
            k = static_cast<size_t>(desc->t1_k);
        }
        size_t n_all_experts = weight_shape[0];
        size_t max_groups = n_all_experts * top_k;

        if (packed_lowbit) {
            // t1 / u1: buffers 0..8 of the f16 paths are unused (placeholders keep the indices); 9.. for the DPAS prefill
            for (int i = 0; i <= 8; ++i) {
                descs.emplace_back(static_cast<size_t>(1), ov::element::i32);
            }
            if (gathermatmul_t1_dpas_supported(params)) {
                const size_t rows = n_tokens * top_k;
                const size_t ng = k / 128;
                const size_t max_sub = gathermatmul_t1_dpas_max_subtiles(rows, n_all_experts);
                descs.emplace_back((rows + 8) * ng, ov::element::f32);                                 // 9: XS
                descs.emplace_back((rows + 8) * ng, ov::element::i32);                                 // 10: XSUM
                descs.emplace_back(gathermatmul_t1_dpas_xd_elems(params, max_sub), ov::element::u16);  // 11: XD
                descs.emplace_back(2 * max_sub, ov::element::i32);                                     // 12: subtiles
                descs.emplace_back(3 * max_sub, ov::element::i32);                                     // 13: tiles
                descs.emplace_back(static_cast<size_t>(3), ov::element::i32);                          // 14: meta (subtiles, tiles, rows)
                descs.emplace_back(n_all_experts, ov::element::i32);                                   // 15: counts
                descs.emplace_back(n_all_experts, ov::element::i32);                                   // 16: offsets
                descs.emplace_back(rows, ov::element::i32);                                            // 17: pos
                descs.emplace_back(rows, ov::element::i32);                                            // 18: row_token
                descs.emplace_back(rows, ov::element::i32);                                            // 19: row_slot
            }
            if (gathermatmul_t1_shared_quant(params)) {
                while (descs.size() < 20) {
                    descs.emplace_back(static_cast<size_t>(1), ov::element::i32);  // DPAS buffers absent: placeholders
                }
                const size_t xrows = std::max<size_t>(n_tokens * top_k, 1);
                descs.emplace_back(xrows * gathermatmul_t1_shared_xq_uints(params), ov::element::u32);  // 20: XQ (int8 permuted)
                descs.emplace_back(xrows * gathermatmul_t1_shared_groups(params), ov::element::f32);    // 21: XS
                descs.emplace_back(xrows * gathermatmul_t1_shared_groups(params), ov::element::i32);    // 22: XSUM
            }
            return descs;
        }

        // 0: gathered_A — f16, n_tokens * top_k * K
        descs.emplace_back(n_tokens * top_k * k, ov::element::f16);
        // 1: group_expert_ids — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 2: group_slot_ids — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 3: group_offsets — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 4: group_sizes — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 5: token_map — i32, n_tokens * top_k
        // Also used as scratch during sort (needs max_groups entries), ensure it's large enough
        descs.emplace_back(std::max(n_tokens * top_k, max_groups), ov::element::i32);
        // 6: num_groups — i32, 1
        descs.emplace_back(static_cast<size_t>(1), ov::element::i32);
        // 7: expert_offsets — cumulative exclusive ends per expert.
        descs.emplace_back(n_all_experts, ov::element::i32);

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // OR: env-var doesn't survive clone(), but execute() dispatches on dtype directly.
        if (_use_onednn_grouped || weights_need_onednn_grouped(params)) {
            // 8: packed dnnl::matmul output [total_tokens, N], unfused N.
            size_t n_val = weight_shape[1];
            descs.emplace_back(n_tokens * top_k * n_val, ov::element::f16);
        }
#endif

        return descs;
    }

    void update_rt_params(const primitive_inst& instance) override {
        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<GatherMatmulRuntimeParams>();
        }
        update_stages_flags(instance);
        auto* rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());
        const auto& input_shape = instance.get_input_layout(gather_matmul::BGMInputIdx::INPUT).get_shape();
        const auto& indices_shape = instance.get_input_layout(gather_matmul::BGMInputIdx::INDICES).get_shape();
        rtp->n_activated_experts = static_cast<int32_t>(input_shape[0]);
        rtp->n_tokens = static_cast<int32_t>(input_shape[1]);
        rtp->top_k = static_cast<int32_t>(indices_shape[1]);
        GPU_DEBUG_TRACE_DETAIL << "GatherMatmul :: n_activated_experts=" << rtp->n_activated_experts << " n_tokens=" << rtp->n_tokens << " top_k=" << rtp->top_k
                               << "\n";
    }

    void update(primitive_inst& inst, const kernel_impl_params& impl_params) override {
        PrimitiveImplOCL::update(inst, impl_params);
        inst.update_shape_info_tensor(impl_params);
        update_rt_params(inst);
    }

    [[nodiscard]] event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        if (instance.get_impl_params()->typed_desc<gather_matmul>()->lru_expert_num > 0) {
            return execute_offloaded(events, instance);
        }
        return execute_resident(events, instance);
    }

    // Prepares the slot-side buffers of an offloaded layer (allocated once, or again when a shape grows)
    ExpertOffload& prepare_offload(primitive_inst& instance) {
        const auto& desc = *instance.get_impl_params()->typed_desc<gather_matmul>();
        if (!m_offload) {
            m_offload = std::make_shared<ExpertOffload>();
            m_offload->reader = std::make_unique<moe_otd::ParallelWeightReader>(desc.weights_path);
        }
        auto& o = *m_offload;
        auto& engine = instance.get_network().get_engine();
        bool changed = false;
        const auto weight_mem = instance.input_memory_ptr(gather_matmul::BGMInputIdx::WEIGHT);
        if (o.weight_handle != weight_mem->get_internal_params().mem) {
            // a new WEIGHT allocation holds none of the experts the LRU remembers
            o.weight_handle = weight_mem->get_internal_params().mem;
            o.lru = std::make_shared<moe::LRUCache>(desc.lru_expert_num);
            for (auto& m : o.substitutes) {
                m.reset();
            }
            changed = true;
        }
        const size_t num_expert = weight_mem->get_layout().get_shape()[0];
        for (const size_t idx : {gather_matmul::BGMInputIdx::BIAS, gather_matmul::BGMInputIdx::WEIGHT_SCALE, gather_matmul::BGMInputIdx::WEIGHT_ZP}) {
            if (idx >= instance.inputs_memory_count() || o.substitutes[idx]) {
                continue;
            }
            const auto& layout = instance.input_memory_ptr(idx)->get_layout();
            // a placeholder or a value shared by all the experts is read as is
            if (layout.count() <= 1 || layout.get_shape().empty() || layout.get_shape()[0] != num_expert) {
                continue;
            }
            auto slot_shape = layout.get_shape();
            slot_shape[0] = desc.lru_expert_num;
            o.substitutes[idx] = engine.allocate_memory(layout.clone_with_other_shape(ov::PartialShape(slot_shape)), false);
            changed = true;
        }
        const auto& ids_layout = instance.input_memory_ptr(gather_matmul::BGMInputIdx::INDICES)->get_layout();
        auto& ids = o.substitutes[gather_matmul::BGMInputIdx::INDICES];
        if (!ids || ids->get_layout() != ids_layout) {
            ids = engine.allocate_memory(ids_layout, false);
            changed = true;
        }
        if (changed) {
            for (auto* stage : _stages) {
                stage->kd.need_args_update = true;
            }
        }
        return o;
    }

    [[nodiscard]] event::ptr execute_offloaded(const std::vector<event::ptr>& events, primitive_inst& instance) {
        const auto& desc = *instance.get_impl_params()->typed_desc<gather_matmul>();
        auto& stream = instance.get_network().get_stream();
        auto& o = prepare_offload(instance);
        const auto weight_mem = instance.input_memory_ptr(gather_matmul::BGMInputIdx::WEIGHT);
        const size_t num_expert = weight_mem->get_layout().get_shape()[0];

        // The routing, on the host. The expert layers routed by one indices producer (e.g. gate, up and down of a MoE
        // layer) run in a fixed order on the single offload stream: the first of them reads the routing, which waits for
        // the device, and the others reuse it.
        const auto indices_mem = instance.input_memory_ptr(gather_matmul::BGMInputIdx::INDICES);
        const auto ids_type = indices_mem->get_layout().data_type;
        OPENVINO_ASSERT(ids_type == data_types::i32 || ids_type == data_types::i64, "[GPU] GatherMatmul offload: unexpected indices type ", ids_type);
        auto& routing = shared_routing(instance);
        if (!routing.leader) {
            routing.leader = &instance;
        }
        std::vector<int64_t> ids;
        if (routing.leader == &instance || routing.ids.size() != indices_mem->get_layout().count()) {
            for (const auto& ev : events) {
                ev->wait();
            }
            ids.resize(indices_mem->get_layout().count());
            if (ids_type == data_types::i32) {
                mem_lock<int32_t, mem_lock_type::read> lock(indices_mem, stream);
                std::copy(lock.data(), lock.data() + ids.size(), ids.begin());
            } else {
                mem_lock<int64_t, mem_lock_type::read> lock(indices_mem, stream);
                std::copy(lock.data(), lock.data() + ids.size(), ids.begin());
            }
            if (routing.leader == &instance) {
                routing.ids = ids;
            }
        } else {
            ids = routing.ids;
        }
        std::vector<int64_t> experts;  // distinct, in order of first use
        std::vector<char> seen(num_expert, 0);
        for (const auto e : ids) {
            OPENVINO_ASSERT(e >= 0 && static_cast<size_t>(e) < num_expert, "[GPU] GatherMatmul offload: expert id ", e, " out of range");
            if (!seen[e]) {
                seen[e] = 1;
                experts.push_back(e);
            }
        }

        // What a slot holds: the expert's weights, read from the file, and its slices of the per-expert inputs
        std::vector<moe_otd::SlicedTensor> tensors{{weight_mem, weight_mem->get_layout().bytes_count() / num_expert, nullptr, desc.weight_bin_offset}};
        for (const size_t idx : {gather_matmul::BGMInputIdx::BIAS, gather_matmul::BGMInputIdx::WEIGHT_SCALE, gather_matmul::BGMInputIdx::WEIGHT_ZP}) {
            if (o.substitutes[idx]) {
                const auto source = instance.input_memory_ptr(idx);
                tensors.push_back({o.substitutes[idx], source->get_layout().bytes_count() / num_expert, source});
            }
        }

        const size_t capacity = desc.lru_expert_num;
        std::vector<int64_t> slot_of(num_expert, -1);
        std::vector<event::ptr> deps = events;
        event::ptr ev;
        for (size_t first = 0; first < experts.size(); first += capacity) {
            if (ev && stream.get_queue_type() != QueueTypes::in_order) {
                ev->wait();  // the previous pass still reads the slots and ids about to change
            }
            const size_t last = std::min(experts.size(), first + capacity);
            std::fill(slot_of.begin(), slot_of.end(), -1);
            for (size_t i = first; i < last; ++i) {
                const auto [slot, hit] = o.lru->get_lru_item(static_cast<size_t>(experts[i]));
                if (!hit) {
                    moe_otd::fill_weights_memory(stream, *o.reader, tensors, static_cast<size_t>(experts[i]), slot);
                    o.lru->set_filled(slot);
                }
                slot_of[experts[i]] = static_cast<int64_t>(slot);
            }
            // The upload is not waited for: on the in-order queue the kernels of this pass run after it. Its host data
            // stays in the instance (one buffer per pass) until a later call, by which time the copy has completed.
            auto& remapped = o.substitutes[gather_matmul::BGMInputIdx::INDICES];
            const size_t pass = first / capacity;
            if (o.host_ids.size() <= pass) {
                o.host_ids.resize(pass + 1);
            }
            auto& host = o.host_ids[pass];
            const size_t elem = ids_type == data_types::i32 ? sizeof(int32_t) : sizeof(int64_t);
            host.resize(ids.size() * elem);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (ids_type == data_types::i32) {
                    reinterpret_cast<int32_t*>(host.data())[i] = static_cast<int32_t>(slot_of[ids[i]]);
                } else {
                    reinterpret_cast<int64_t*>(host.data())[i] = slot_of[ids[i]];
                }
            }
            const bool in_order = stream.get_queue_type() == QueueTypes::in_order;
            remapped->copy_from(stream, host.data(), 0, 0, host.size(), !in_order);
            ev = execute_resident(deps, instance);
            deps = {ev};
        }
        return ev ? ev : execute_resident(events, instance);
    }

    [[nodiscard]] event::ptr execute_resident(const std::vector<event::ptr>& events, primitive_inst& instance) {
        const auto& t1_desc = *instance.get_impl_params()->typed_desc<gather_matmul>();
        if (t1_desc.weights_t1 || t1_desc.weights_u1) {
            update_rt_params(instance);
            auto* t1_rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());
            if (has_stage(t1d[6]) && static_cast<size_t>(t1_rtp->n_tokens) >= gathermatmul_t1_dpas_min_tokens()) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute t1/u1 DPAS prefill (n_tokens=" << t1_rtp->n_tokens << ")" << std::endl;
                auto ev = execute_stage(events, instance, t1d[0]);
                for (size_t st = 1; st < t1d.size(); ++st) {
                    ev = execute_stage({ev}, instance, t1d[st]);
                }
                return ev;
            }
            if (has_stage(t1_quant)) {
                auto ev = execute_stage(events, instance, t1_quant);
                return execute_stage({ev}, instance, t1_gemv);
            }
            return execute_stage(events, instance, t1_gemv);
        }
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        const auto& params = *instance.get_impl_params();
        bool is_prefill = is_prefill_stage(params);
        update_rt_params(instance);
        auto* rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());

        // Non-u4/i4 weights: dnnl is the only correctness-preserving path; route everything here.
        if (weights_need_onednn_grouped(params) && !has_fused_swiglu(params) && has_stage(onednn_sort) && has_stage(onednn_scatter) &&
            has_stage(batched_gather)) {
            GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute onednn-grouped (non-u4/i4 weights, n_tokens=" << rtp->n_tokens << ")" << std::endl;
            return execute_onednn_grouped(events, instance);
        }

        if (is_prefill) {
            // Onednn-grouped large-prefill for u4/i4 — fused-swiglu still falls back to OCL batched_gemm.
            if (_use_onednn_grouped && rtp->n_tokens > BATCHED_PREFILL_THRESHOLD && !has_fused_swiglu(params) && has_stage(onednn_sort) &&
                has_stage(onednn_scatter) && has_stage(batched_gather)) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute onednn-grouped prefill (n_tokens=" << rtp->n_tokens << ")" << std::endl;
                return execute_onednn_grouped(events, instance);
            }

            if (use_batched_prefill(rtp) && has_stage(batched_sort) && has_stage(batched_gather) && has_stage(batched_gemm)) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute batched prefill pipeline (n_tokens=" << rtp->n_tokens << ")" << std::endl;
                auto sort_event = execute_stage(events, instance, batched_sort);
                auto gather_event = execute_stage({sort_event}, instance, batched_gather);
                return execute_stage({gather_event}, instance, batched_gemm);
            }
            if (has_stage(regular_micro_multi_tokens)) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute prefill micro_multi_tokens stage (n_tokens=" << rtp->n_tokens << ")" << std::endl;
                return execute_stage(events, instance, regular_micro_multi_tokens);
            }
            OPENVINO_THROW("GatherMatmul Prefill stage is not available");

        } else {
            return execute_stage(events, instance, regular_micro_single_token);
        }
#else
        OPENVINO_THROW("gather_matmul is only supported on systolic platforms.");
#endif
        return nullptr;
    }

private:
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    // One entry per total_tokens; carries the wrappers we need at execute() time.
    struct OnednnGroupedKernel {
        dnnl::matmul::primitive_desc pd;
        dnnl::matmul prim;
        dnnl::memory::desc scale_md;  // valid iff is_quantized
        dnnl::memory::desc zp_md;     // valid iff is_quantized && has_zp
        dnnl::memory::desc bias_md;   // valid iff has_bias
        bool is_quantized = false;
        bool has_zp = false;
        bool has_bias = false;
        int32_t weight_group_size = -1;  // -1 ⇒ per-OC
    };

    bool _use_onednn_grouped = false;
    cldnn::LruCache<int, std::shared_ptr<OnednnGroupedKernel>> _grouped_kernels{32};

    OnednnGroupedKernel& get_grouped_kernel(int total_tokens, primitive_inst& instance) {
        if (_grouped_kernels.has(total_tokens)) {
            return *_grouped_kernels.get(total_tokens);
        }

        const auto& impl_params = *instance.get_impl_params();
        auto desc = impl_params.typed_desc<gather_matmul>();
        auto& engine = instance.get_network().get_engine();
        auto& dnnl_engine = engine.get_onednn_engine();

        const auto& input_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::INPUT];
        const auto& weights_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT];
        const auto& output_layout = impl_params.output_layouts[0];
        const auto& wshape = weights_layout.get_shape();

        auto a_dt = convert_data_type(input_layout.data_type);
        auto out_dt = convert_data_type(output_layout.data_type);
        auto w_dt = convert_data_type(weights_layout.data_type);
        // Zero points can be wider than the weights (e.g. u4 weights with u8 zero points).
        auto zp_dt = desc->has_zp ? convert_data_type(impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT_ZP].data_type) : w_dt;
        const bool scalar_zp = desc->has_zp && ov::shape_size(impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT_ZP].get_shape()) == 1;

        const dnnl::memory::dim num_experts = static_cast<dnnl::memory::dim>(wshape[0]);
        const dnnl::memory::dim N = static_cast<dnnl::memory::dim>(wshape[1]);
        const dnnl::memory::dim K = wshape.size() == 4 ? static_cast<dnnl::memory::dim>(wshape[2] * wshape[3]) : static_cast<dnnl::memory::dim>(wshape[2]);

        static const std::vector<cldnn::data_types> quantized_types = {cldnn::data_types::u3,
                                                                       cldnn::data_types::u4,
                                                                       cldnn::data_types::i4,
                                                                       cldnn::data_types::u8,
                                                                       cldnn::data_types::i8,
                                                                       cldnn::data_types::u2};
        bool is_quantized = std::any_of(quantized_types.begin(), quantized_types.end(), [&](cldnn::data_types t) {
            return t == weights_layout.data_type;
        });

        int32_t weight_group_size = -1;
        if (is_quantized) {
            const auto& scale_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT_SCALE];
            const auto& sshape = scale_layout.get_shape();
            // Scales: [E, N, G] (rank-3) or [E, N] (rank-2).
            size_t num_groups = (sshape.size() >= 3) ? sshape[2] : 1;
            OPENVINO_ASSERT(num_groups > 0 && (static_cast<size_t>(K) % num_groups) == 0,
                            "[GPU] gather_matmul: scale num_groups=",
                            num_groups,
                            " does not divide K=",
                            K);
            weight_group_size = (num_groups == 1) ? -1 : static_cast<int32_t>(K / num_groups);
            constexpr int32_t dnnl_decompression_group_alignment = 32;
            const bool symmetric_i8_group16 = weight_group_size == 16 && weights_layout.data_type == cldnn::data_types::i8 &&
                                              scale_layout.data_type == cldnn::data_types::f16 && !desc->has_zp;
            OPENVINO_ASSERT(weight_group_size <= 0 || (weight_group_size % dnnl_decompression_group_alignment) == 0 || symmetric_i8_group16,
                            "[GPU] gather_matmul: weight_group_size must be a multiple of ",
                            dnnl_decompression_group_alignment,
                            ", got ",
                            weight_group_size);
        }

        dnnl::primitive_attr attr;
        attr.set_fpmath_mode(dnnl::fpmath_mode::f16, true);

        if (is_quantized) {
            const bool has_groups = (weight_group_size > 0);
            if (has_groups) {
                // per-expert(0) × per-K-group(1) × per-N-channel(2)
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1) | (1 << 2), {weight_group_size, 1}, dnnl::memory::data_type::f16);
                if (desc->has_zp && scalar_zp) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, 0, {}, zp_dt);
                } else if (desc->has_zp) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1) | (1 << 2), {weight_group_size, 1}, zp_dt);
                }
            } else {
                // per-expert(0) × per-N-channel(2), no K-grouping
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2), {}, dnnl::memory::data_type::f16);
                if (desc->has_zp && scalar_zp) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, 0, {}, zp_dt);
                } else if (desc->has_zp) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2), {}, zp_dt);
                }
            }
        }

        // Grouped src/dst: rows grouped by expert along axis-0 (s32 end-offsets).
        auto src_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, K}, a_dt, 0, num_experts, dnnl::memory::data_type::s32);
        auto dst_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, N}, out_dt, 0, num_experts, dnnl::memory::data_type::s32);
        // Logical [E, K, N], physical layout acb ⇒ stored as [E, N, K].
        auto w_md = dnnl::memory::desc(dnnl::memory::dims{num_experts, K, N}, w_dt, dnnl::memory::format_tag::acb);

        auto gk = std::make_shared<OnednnGroupedKernel>();
        gk->is_quantized = is_quantized;
        gk->has_zp = is_quantized && desc->has_zp;
        gk->has_bias = desc->has_bias;
        gk->weight_group_size = weight_group_size;

        if (desc->has_bias) {
            const auto& bias_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::BIAS];
            auto b_dt = convert_data_type(bias_layout.data_type);
            // Logical [E, 1, N] flattens to dnnl {E, N}.
            gk->bias_md = dnnl::memory::desc(dnnl::memory::dims{num_experts, N}, b_dt, dnnl::memory::format_tag::ab);
            gk->pd = dnnl::matmul::primitive_desc(dnnl_engine, src_md, w_md, gk->bias_md, dst_md, attr);
        } else {
            gk->pd = dnnl::matmul::primitive_desc(dnnl_engine, src_md, w_md, dst_md, attr);
        }

        if (is_quantized) {
            const auto& scale_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT_SCALE];
            auto s_dt = convert_data_type(scale_layout.data_type);
            const bool has_groups = (weight_group_size > 0);
            if (has_groups) {
                const dnnl::memory::dim num_k_groups = K / weight_group_size;
                gk->scale_md = dnnl::memory::desc({num_experts, num_k_groups, N}, s_dt, dnnl::memory::format_tag::abc);
                if (gk->has_zp) {
                    gk->zp_md = scalar_zp ? dnnl::memory::desc({1}, zp_dt, dnnl::memory::format_tag::a)
                                          : dnnl::memory::desc({num_experts, num_k_groups, N}, zp_dt, dnnl::memory::format_tag::abc);
                }
            } else {
                gk->scale_md = dnnl::memory::desc({num_experts, N}, s_dt, dnnl::memory::format_tag::ab);
                if (gk->has_zp) {
                    gk->zp_md = scalar_zp ? dnnl::memory::desc({1}, zp_dt, dnnl::memory::format_tag::a)
                                          : dnnl::memory::desc({num_experts, N}, zp_dt, dnnl::memory::format_tag::ab);
                }
            }
        }

        gk->prim = dnnl::matmul(gk->pd);

        _grouped_kernels.add(total_tokens, gk);
        return *_grouped_kernels.get(total_tokens);
    }

    // Pipeline: onednn_sort → batched_gather → dnnl::matmul → onednn_scatter (in-order queue serializes).
    event::ptr execute_onednn_grouped(const std::vector<event::ptr>& events, primitive_inst& instance) {
        auto* rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());
        const int total_tokens = rtp->n_tokens * rtp->top_k;

        auto sort_event = execute_stage(events, instance, onednn_sort);
        auto gather_event = execute_stage({sort_event}, instance, batched_gather);

        auto& net = instance.get_network();
        auto& stream = net.get_stream();
        auto& dnn_stream = stream.get_onednn_stream();

        auto& gk = get_grouped_kernel(total_tokens, instance);
        const auto& impl_params = *instance.get_impl_params();
        auto desc = impl_params.typed_desc<gather_matmul>();

        const auto& intermediates = instance.get_intermediates_memories();
        OPENVINO_ASSERT(intermediates.size() > PACKED_OUT,
                        "[GPU] gather_matmul: onednn-grouped path requires internal buffer ",
                        PACKED_OUT,
                        " but only ",
                        intermediates.size(),
                        " buffers are allocated");

        auto& gathered_a_mem = *intermediates[GATHERED_A];
        auto& packed_out_mem = *intermediates[PACKED_OUT];
        auto& expert_offsets_mem = *intermediates[EXPERT_OFFSETS];

        auto src_dnn = gathered_a_mem.get_onednn_grouped_memory(gk.pd.src_desc(), expert_offsets_mem);
        auto dst_dnn = packed_out_mem.get_onednn_grouped_memory(gk.pd.dst_desc(), expert_offsets_mem);
        auto& weights_mem = *input_memory(instance, gather_matmul::BGMInputIdx::WEIGHT);
        auto w_dnn = weights_mem.get_onednn_memory(gk.pd.weights_desc());

        std::unordered_map<int, dnnl::memory> args{
            {DNNL_ARG_SRC, src_dnn},
            {DNNL_ARG_WEIGHTS, w_dnn},
            {DNNL_ARG_DST, dst_dnn},
        };

        if (gk.is_quantized) {
            auto& scale_mem = *input_memory(instance, gather_matmul::BGMInputIdx::WEIGHT_SCALE);
            args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scale_mem.get_onednn_memory(gk.scale_md)});
            if (gk.has_zp) {
                auto& zp_mem = *input_memory(instance, gather_matmul::BGMInputIdx::WEIGHT_ZP);
                args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, zp_mem.get_onednn_memory(gk.zp_md)});
            }
        }

        if (gk.has_bias) {
            auto& bias_mem = *input_memory(instance, gather_matmul::BGMInputIdx::BIAS);
            // Use the saved bias_md: pd.weights_desc() no-arg form shadows the base bias variant.
            args.insert({DNNL_ARG_BIAS, bias_mem.get_onednn_memory(gk.bias_md)});
        }

        gk.prim.execute(dnn_stream, args);

        return execute_stage({gather_event}, instance, onednn_scatter);
    }
#endif
};
}  // namespace

std::unique_ptr<primitive_impl> GatherMatmulImpl::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<gather_matmul>());
    return std::make_unique<GatherMatmulOCLImpl>(params);
}
}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::gather_matmul)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GatherMatmulOCLImpl)
