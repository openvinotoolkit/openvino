// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "grouped_gemm_onednn.hpp"
#include "impls/ocl_v2/moe/expert_weight_providers.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "primitive_onednn_base.h"
#include "utils.hpp"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>

namespace cldnn {
namespace onednn {

// The rows of the experts of one chunk, in slot order. The calls of a stream run one after another, so its instances share the buffers.
struct gmm_rows_scratch {
    memory::ptr src, dst;
};


// OFFLOAD_RATIO state of an instance, shared by the impls of its shapes: the weights hold `lru_expert_num` expert slots only
struct grouped_gemm_otd_state {
    ov::intel_gpu::ocl::moe::OffloadExpertWeightProvider provider;
    memory::ptr offsets;                  // end of the rows of each slot
    memory::ptr scale_slots, zp_slots;    // scale / zero point of the experts in the slots
    std::shared_ptr<gmm_rows_scratch> rows;
    std::vector<int32_t> group_ends;      // host source of the upload to `offsets`

    grouped_gemm_otd_state(const moe_otd_descriptor& desc, size_t num_expert)
        : provider(desc.lru_expert_num,
                   [num_expert] {
                       MOECompressed::Config config{};
                       config.num_expert = num_expert;
                       return config;
                   }(),
                   desc.weight_bin_offsets,
                   desc.weights_path) {}
};

// The rows of each expert read by the last GMM of the thread. The next GMM with the same routing (the down projection after the gate-up
// projection of an MoE layer) takes it instead of waiting for the device to finish its input.
struct gmm_routing {
    const primitive_inst* owner = nullptr;
    const void* offsets = nullptr;
    const primitive_inst* producer = nullptr;
    std::vector<int32_t> ends;
};
thread_local gmm_routing last_routing;

// Executes the GroupedMatMul-17 2D x 3D case via dnnl::matmul with grouped
// memory encoding. Layout:
//   mat_a   : [total_tokens, K]     -> dnnl grouped src, variable dim = 0
//   mat_b   : [G, N, K]             -> dnnl weights, format_tag::acb  (logical [G, K, N])
//   offsets : [G] s32               -> attached to src/dst as buffer 1
//   out     : [total_tokens, N]     -> dnnl grouped dst, variable dim = 0
struct grouped_gemm_onednn : typed_primitive_onednn_impl<grouped_matmul> {
    using parent = typed_primitive_onednn_impl<grouped_matmul>;
    using parent::parent;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::onednn::grouped_gemm_onednn)

    // Weights-quantization mask bits for oneDNN grouped matmul weights logical layout [G, K, N]:
    //   bit 0 -> G (expert / batch), bit 1 -> K (reduction), bit 2 -> N (output channels).
    // Weights zero-points/scales masks accepted by grouped_micro_gemm: only PER_OC or GROUPED.
    static constexpr int WEI_MASK_G       = 1 << 0;
    static constexpr int WEI_MASK_K       = 1 << 1;
    static constexpr int WEI_MASK_N       = 1 << 2;
    static constexpr int WEI_MASK_PER_OC  = WEI_MASK_G | WEI_MASK_N;              // mask 5
    static constexpr int WEI_MASK_GROUPED = WEI_MASK_G | WEI_MASK_K | WEI_MASK_N; // mask 7
    // One zero point for the whole weights tensor. oneDNN accepts it only for u3 weights.
    static constexpr int WEI_MASK_PER_TENSOR = 0;

protected:
    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<grouped_gemm_onednn>(*this);
    }

    // The state is created with the first impl of the instance; its buffers are sized for the shape of the current impl
    grouped_gemm_otd_state& get_otd_state(grouped_matmul_inst& instance) const {
        auto& engine = instance.get_network().get_engine();
        const auto& prim = *instance.get_impl_params()->typed_desc<grouped_matmul>();
        const size_t num_expert = instance.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::WEIGHT).get_shape()[0];
        if (!instance.otd_state) {
            auto state = std::make_shared<grouped_gemm_otd_state>(prim._otd, num_expert);
            state->offsets = engine.allocate_memory(layout{ov::Shape{prim._otd.lru_expert_num}, data_types::i32, format::bfyx});
            size_t idx = grouped_matmul::GroupedMatmulInputIdx::OFFSETS + 1;
            const auto slots_layout = [&](size_t dep) {
                return ov::intel_gpu::ocl::moe::get_slot_layout(instance.dep_memory(dep).get_layout(), prim._otd.lru_expert_num, num_expert);
            };
            state->scale_slots = engine.allocate_memory(slots_layout(idx++));
            if (prim.decompression_zero_point.is_valid()) {
                state->zp_slots = engine.allocate_memory(slots_layout(idx++));
            }
            static std::mutex scratch_mutex;
            static std::map<const stream*, std::weak_ptr<gmm_rows_scratch>> scratches;
            std::lock_guard<std::mutex> lock(scratch_mutex);
            auto& scratch = scratches[&instance.get_network().get_stream()];
            if (!(state->rows = scratch.lock())) {
                state->rows = std::make_shared<gmm_rows_scratch>();
                scratch = state->rows;
            }
            instance.otd_state = state;
        }
        auto& state = *std::static_pointer_cast<grouped_gemm_otd_state>(instance.otd_state);
        for (const auto& [buffer, rows_layout] : {std::pair{&state.rows->src, instance.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::INPUT)},
                                                  std::pair{&state.rows->dst, instance.get_output_layout()}}) {
            if (!*buffer || (*buffer)->size() < rows_layout.bytes_count()) {
                if (*buffer) {
                    instance.get_network().get_stream().finish();  // the calls of the other instances may still use the buffer
                }
                *buffer = engine.allocate_memory(layout{ov::Shape{rows_layout.bytes_count()}, data_types::u8, format::bfyx});
            }
        }
        return state;
    }

    // OFFLOAD_RATIO: the experts with rows are leased into the weight slots in chunks of at most `lru_expert_num`. The rows of an
    // expert are contiguous in the input, but oneDNN needs the rows of the expert in slot `s` as group `s`: they are copied in slot order.
    event::ptr execute_impl(const std::vector<event::ptr>& events, grouped_matmul_inst& instance) override {
        const size_t otd_slots = instance.get_impl_params()->typed_desc<grouped_matmul>()->_otd.lru_expert_num;
        if (otd_slots == 0) {
            return parent::execute_impl(events, instance);
        }
        auto& stream = instance.get_network().get_stream();
        auto* perf = ov::intel_gpu::ocl::moe_otd::get_perf_counters();
        const auto call_start = std::chrono::steady_clock::now();
        const uint64_t misses_before = perf ? perf->gpu_misses.load() : 0;
        std::chrono::nanoseconds lease_time{0};
        auto& state = get_otd_state(instance);
        const bool in_order = stream.get_queue_type() == QueueTypes::in_order;
        const auto& input = instance.input_memory(grouped_matmul::GroupedMatmulInputIdx::INPUT);
        auto& output = instance.output_memory(0);
        const size_t num_expert = instance.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::WEIGHT).get_shape()[0];
        const auto in_layout = instance.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::INPUT);
        const size_t in_row = in_layout.get_shape()[1] * data_type_traits::size_of(in_layout.data_type);
        const auto out_layout = instance.get_output_layout();
        const size_t out_row = out_layout.get_shape()[1] * data_type_traits::size_of(out_layout.data_type);

        // The end of the rows of each expert is on the device
        std::vector<int32_t> ends;
        const void* offsets = instance.input_memory_ptr(grouped_matmul::GroupedMatmulInputIdx::OFFSETS).get();
        const auto* producer = instance.dependencies().at(grouped_matmul::GroupedMatmulInputIdx::OFFSETS).first;
        if (in_order && last_routing.owner && last_routing.owner != &instance && last_routing.offsets == offsets && last_routing.producer == producer &&
            last_routing.ends.size() == num_expert) {
            ends = std::move(last_routing.ends);
            last_routing.owner = nullptr;
        } else {
            ends.resize(num_expert);
            if (!in_order) {
                stream.finish();
            }
            instance.input_memory(grouped_matmul::GroupedMatmulInputIdx::OFFSETS).copy_to(stream, ends.data(), 0, 0, ends.size() * sizeof(int32_t), true);
            last_routing = {&instance, offsets, producer, ends};
        }
        std::vector<uint32_t> active;
        for (size_t e = 0; e < num_expert; e++) {
            if (ends[e] > (e > 0 ? ends[e - 1] : 0)) {
                active.push_back(static_cast<uint32_t>(e));
            }
        }

        ov::intel_gpu::ocl::moe::RoutedWeightViews inputs;
        ov::intel_gpu::ocl::moe::RoutedWeightViews slots;
        slots.weight[0] = instance.input_memory_ptr(grouped_matmul::GroupedMatmulInputIdx::WEIGHT);  // holds the slots
        inputs.scale[0] = instance.dep_memory_ptr(grouped_matmul::GroupedMatmulInputIdx::OFFSETS + 1);
        slots.scale[0] = state.scale_slots;
        if (state.zp_slots) {
            inputs.zp[0] = instance.dep_memory_ptr(grouped_matmul::GroupedMatmulInputIdx::OFFSETS + 2);
            slots.zp[0] = state.zp_slots;
        }

        for (size_t first = 0; first < active.size(); first += otd_slots) {
            const std::vector<uint32_t> chunk(active.begin() + first, active.begin() + std::min(first + otd_slots, active.size()));
            const auto lease_start = std::chrono::steady_clock::now();
            const auto lease = state.provider.try_acquire_simultaneous(chunk, inputs, slots, stream);
            lease_time += std::chrono::steady_clock::now() - lease_start;
            OPENVINO_ASSERT(lease.has_value(), "[", instance.id(), "] a chunk has more experts than slots");
            std::vector<size_t> by_slot(chunk.size());
            std::iota(by_slot.begin(), by_slot.end(), 0);
            std::sort(by_slot.begin(), by_slot.end(), [&](size_t a, size_t b) {
                return (*lease)[a] < (*lease)[b];
            });

            auto& group_ends = state.group_ends;
            group_ends.assign(otd_slots, 0);
            std::vector<std::array<size_t, 3>> moves;  // first row in the input, first row in slot order, rows
            size_t row = 0;
            for (const auto i : by_slot) {
                const size_t begin = chunk[i] > 0 ? ends[chunk[i] - 1] : 0;
                const size_t count = ends[chunk[i]] - begin;
                group_ends[(*lease)[i]] = static_cast<int32_t>(count);
                moves.push_back({begin, row, count});
                state.rows->src->copy_from(stream, input, begin * in_row, row * in_row, count * in_row, false);
                row += count;
            }
            std::partial_sum(group_ends.begin(), group_ends.end(), group_ends.begin());
            // With one chunk the upload is not waited for: the kernels that read the offsets are enqueued after it
            state.offsets->copy_from(stream, group_ends.data(), 0, 0, group_ends.size() * sizeof(int32_t), !in_order || active.size() > otd_slots);

            _args[instance.get_network().get_id()] = get_arguments(instance);
            if (!in_order) {
                stream.finish();  // the copies of the rows are OCL commands, oneDNN reads them
            }
            parent::execute_impl(events, instance);
            if (!in_order) {
                stream.get_onednn_stream().wait();
            }
            for (const auto& [begin, first_row, count] : moves) {
                output.copy_from(stream, *state.rows->dst, first_row * out_row, begin * out_row, count * out_row, false);
            }
        }
        if (!in_order) {
            stream.finish();
        }
        if (perf) {
            constexpr int32_t prefill_rows = 64;
            perf->record_call(false,
                              ends.back() > prefill_rows,
                              active.size(),
                              perf->gpu_misses.load() - misses_before,
                              static_cast<uint64_t>(lease_time.count()),
                              static_cast<uint64_t>((std::chrono::steady_clock::now() - call_start).count()));
        }
        return instance.needs_completion_event() ? stream.create_user_event(true) : nullptr;
    }

    std::unordered_map<int, dnnl::memory> get_arguments(grouped_matmul_inst& instance) const override {
        std::unordered_map<int, dnnl::memory> args;

        const size_t otd_slots = instance.get_impl_params()->typed_desc<grouped_matmul>()->_otd.lru_expert_num;
        auto* otd = otd_slots > 0 ? &get_otd_state(instance) : nullptr;
        auto& input = otd ? *otd->rows->src : instance.input_memory(grouped_matmul::GroupedMatmulInputIdx::INPUT);
        auto& weights = instance.input_memory(grouped_matmul::GroupedMatmulInputIdx::WEIGHT);
        auto& offsets = otd ? *otd->offsets : instance.input_memory(grouped_matmul::GroupedMatmulInputIdx::OFFSETS);
        auto& output = otd ? *otd->rows->dst : instance.output_memory(0);

        args.insert({DNNL_ARG_SRC, input.get_onednn_grouped_memory(_pd.src_desc(0), offsets)});
        args.insert({DNNL_ARG_WEIGHTS, weights.get_onednn_memory(_pd.weights_desc(0), 0)});
        args.insert({DNNL_ARG_DST, output.get_onednn_grouped_memory(_pd.dst_desc(0), offsets)});

        const auto& prim = instance.get_impl_params()->typed_desc<grouped_matmul>();
        if (prim->compressed_weights) {
            // scale/zp are attached as extra dependencies after the 3 regular inputs.
            size_t idx = grouped_matmul::GroupedMatmulInputIdx::OFFSETS + 1;

            OPENVINO_ASSERT(prim->decompression_scale.is_valid(),
                            "[GPU] Compressed grouped_matmul requires a decompression scale");
            auto scale_mem = instance.dep_memory_ptr(idx++);
            if (otd) {
                scale_mem = otd->scale_slots;
            }
            const auto& scale_shape = scale_mem->get_layout().get_shape();
            const auto& wei_shape = instance.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::WEIGHT).get_shape();
            OPENVINO_ASSERT(wei_shape.size() == 3, "[GPU] grouped_matmul weights must be rank 3");
            const dnnl::memory::dim G = static_cast<dnnl::memory::dim>(otd ? otd_slots : wei_shape[0]);
            const dnnl::memory::dim N = static_cast<dnnl::memory::dim>(wei_shape[1]);
            const dnnl::memory::dim K = static_cast<dnnl::memory::dim>(wei_shape[2]);

            dnnl::memory::dims scale_dims;
            dnnl::memory::format_tag scale_fmt;
            if (scale_shape.size() == 2) {
                // Per-OC: scale is [G, N]. oneDNN weights are [G, K, N]
                scale_dims = dnnl::memory::dims{G, N};
                scale_fmt = dnnl::memory::format_tag::ab;
            } else if (scale_shape.size() == 3) {
                // Grouped: scale physical is [G, N, K/gs]; onednn expects logical [G, K/gs, N] fmt abc.
                const dnnl::memory::dim num_groups = static_cast<dnnl::memory::dim>(scale_shape[2]);
                OPENVINO_ASSERT(num_groups > 0 && K % num_groups == 0,
                                "[GPU] grouped_matmul scale groups (", num_groups,
                                ") must evenly divide K (", K, ")");
                scale_dims = dnnl::memory::dims{G, num_groups, N};
                scale_fmt = dnnl::memory::format_tag::abc;
            } else {
                OPENVINO_THROW("[GPU] grouped_matmul scale must be rank 2 or 3, got ", scale_shape.size());
            }
            dnnl::memory::desc scale_md(scale_dims, convert_data_type(scale_mem->get_layout().data_type), scale_fmt);
            args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scale_mem->get_onednn_memory(scale_md, 0)});

            if (prim->decompression_zero_point.is_valid()) {
                auto zp_mem = instance.dep_memory_ptr(idx++);
                if (otd) {
                    zp_mem = otd->zp_slots;
                }
                const auto& zp_layout = zp_mem->get_layout();
                const auto zp_dt = convert_data_type(zp_layout.data_type);
                const auto& zp_shape = zp_layout.get_shape();
                const bool scalar_zp = zp_layout.count() == 1;
                OPENVINO_ASSERT(scalar_zp || zp_shape == scale_shape,
                                "[GPU] OneDNN requires that grouped_matmul zero-point shape ", zp_shape,
                                " must match scale shape ", scale_shape);
                const auto zp_md = scalar_zp ? dnnl::memory::desc({1}, zp_dt, dnnl::memory::format_tag::a) : dnnl::memory::desc(scale_dims, zp_dt, scale_fmt);
                args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, zp_mem->get_onednn_memory(zp_md, 0)});
            }
        }

        return args;
    }

    static std::shared_ptr<dnnl::matmul::primitive_desc> get_primitive_descriptor(
        const kernel_impl_params& impl_params,
        const dnnl::primitive_attr& attr = dnnl::primitive_attr()) {
        auto& engine = impl_params.prog->get_engine();

        const auto& in_layout = impl_params.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::INPUT);
        const auto& wei_layout = impl_params.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::WEIGHT);
        const auto& out_layout = impl_params.get_output_layout();

        const auto& in_shape = in_layout.get_shape();
        const auto& wei_shape = wei_layout.get_shape();

        OPENVINO_ASSERT(in_shape.size() == 2,
                        "grouped_gemm_onednn expects mat_a rank 2, got ", in_shape.size());
        OPENVINO_ASSERT(wei_shape.size() == 3,
                        "grouped_gemm_onednn expects mat_b rank 3, got ", wei_shape.size());

        const dnnl::memory::dim total_tokens = static_cast<dnnl::memory::dim>(in_shape[0]);
        const dnnl::memory::dim K = static_cast<dnnl::memory::dim>(in_shape[1]);
        // OFFLOAD_RATIO: the weights hold the slots of the resident experts only
        const size_t otd_slots = impl_params.typed_desc<grouped_matmul>()->_otd.lru_expert_num;
        const dnnl::memory::dim num_experts = static_cast<dnnl::memory::dim>(otd_slots > 0 ? otd_slots : wei_shape[0]);
        const dnnl::memory::dim N = static_cast<dnnl::memory::dim>(wei_shape[1]);
        OPENVINO_ASSERT(static_cast<dnnl::memory::dim>(wei_shape[2]) == K,
                        "K must match between weight and input: ", wei_shape[2], " - ", K);

        // dnnl grouped matmul: src=[T,K] with variable dim 0, weights logical=[G,K,N] stored acb (=> physical [G,N,K]).
        auto src_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, K},
                                                  convert_data_type(in_layout.data_type),
                                                  /*variable_dim_idx=*/0,
                                                  num_experts);
        auto dst_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, N},
                                                  convert_data_type(out_layout.data_type),
                                                  /*variable_dim_idx=*/0,
                                                  num_experts);
        auto wei_md = dnnl::memory::desc(dnnl::memory::dims{num_experts, K, N},
                                         convert_data_type(wei_layout.data_type),
                                         dnnl::memory::format_tag::acb);

        return std::make_shared<dnnl::matmul::primitive_desc>(engine.get_onednn_engine(),
                                                              src_md,
                                                              wei_md,
                                                              dst_md,
                                                              attr);
    }

public:

    static std::unique_ptr<primitive_impl> create(const grouped_matmul_node& arg,
                                                  const kernel_impl_params& impl_params) {
        auto& engine = impl_params.prog->get_engine();
        const auto& config = impl_params.prog->get_config();
        auto attr = impl_params.attrs_onednn;

        const auto& prim = impl_params.typed_desc<grouped_matmul>();
        if (prim->compressed_weights) {
            // The micro-gemm grouped matmul kernel requires fpmath_mode with apply_to_int
            // enabled whenever the activations are floating point but the weights use a
            // narrower integer type (weights-only compression / WOQ). Without this, the
            // oneDNN GPU implementations reject the problem as an unsupported
            // src/weights datatype combination.
            const auto input_dt = impl_params.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::INPUT).data_type;
            const auto weights_dt = impl_params.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::WEIGHT).data_type;
            const bool src_is_integral = cldnn::one_of(input_dt, {data_types::i8, data_types::u8});
            const bool weights_is_integral = cldnn::one_of(weights_dt, {data_types::i8, data_types::u8, data_types::i4, data_types::u4, data_types::u3});
            if (!src_is_integral && weights_is_integral) {
                attr->set_fpmath_mode(dnnl::fpmath_mode::f16, true);
            }

            size_t idx = grouped_matmul::GroupedMatmulInputIdx::OFFSETS + 1;

            const auto& scale_layout = arg.get_dependency(idx++).get_output_layout();
            const auto scale_dt = convert_data_type(scale_layout.data_type);
            const auto& scale_shape = scale_layout.get_shape();
            const auto& wei_shape = impl_params.get_input_layout(grouped_matmul::GroupedMatmulInputIdx::WEIGHT).get_shape();
            OPENVINO_ASSERT(wei_shape.size() == 3, "[GPU] grouped_matmul weights must be rank 3");
            const int64_t K = static_cast<int64_t>(wei_shape[2]);

            // Mask 5 = bit0(G) | bit2(N) for per-OC. Mask 7 adds bit1(K) for grouped-K.
            if (scale_shape.size() == 2) {
                attr->set_scales(DNNL_ARG_WEIGHTS, WEI_MASK_PER_OC, {}, scale_dt);
            } else if (scale_shape.size() == 3) {
                const int64_t num_groups = static_cast<int64_t>(scale_shape[2]);
                OPENVINO_ASSERT(num_groups > 0 && K % num_groups == 0,
                                "[GPU] grouped_matmul scale groups (", num_groups,
                                ") must evenly divide K (", K, ")");
                const dnnl::memory::dim group_size = K / num_groups;
                attr->set_scales(DNNL_ARG_WEIGHTS, WEI_MASK_GROUPED, {group_size, 1}, scale_dt);
            } else {
                OPENVINO_THROW("[GPU] Unexpected decompression scale rank ", scale_shape.size());
            }

            if (prim->decompression_zero_point.is_valid()) {
                const auto& zp_layout = arg.get_dependency(idx++).get_output_layout();
                const auto zp_dt = convert_data_type(zp_layout.data_type);
                const auto& zp_shape = zp_layout.get_shape();
                OPENVINO_ASSERT(zp_layout.count() > 1 || weights_dt == data_types::u3,
                                "[GPU] grouped_matmul supports a per-tensor zero point only for u3 weights, got ",
                                weights_dt);
                if (zp_layout.count() == 1) {
                    attr->set_zero_points(DNNL_ARG_WEIGHTS, WEI_MASK_PER_TENSOR, {}, zp_dt);
                } else if (zp_shape.size() == 2) {
                    attr->set_zero_points(DNNL_ARG_WEIGHTS, WEI_MASK_PER_OC, {}, zp_dt);
                } else if (zp_shape.size() == 3) {
                    const int64_t num_groups = static_cast<int64_t>(zp_shape[2]);
                    OPENVINO_ASSERT(num_groups > 0 && K % num_groups == 0,
                                    "[GPU] grouped_matmul zp groups (", num_groups,
                                    ") must evenly divide K (", K, ")");
                    const dnnl::memory::dim group_size = K / num_groups;
                    attr->set_zero_points(DNNL_ARG_WEIGHTS,
                                          WEI_MASK_GROUPED,
                                          {group_size, 1},
                                          zp_dt);
                } else {
                    OPENVINO_THROW("[GPU] Unexpected decompression zero-point rank ", zp_shape.size());
                }
            }
        }

        auto prim_desc = get_primitive_descriptor(impl_params, *attr);
        return std::make_unique<grouped_gemm_onednn>(engine, config, attr, *prim_desc);
    }
};

std::unique_ptr<primitive_impl> GroupedMatmulImplementationManager::create_impl(const program_node& node,
                                                                                const kernel_impl_params& params) const {
    OPENVINO_ASSERT(node.is_type<grouped_matmul>());
    return onednn::grouped_gemm_onednn::create(static_cast<const grouped_matmul_node&>(node), params);
}

}  // namespace onednn
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::grouped_matmul)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::onednn::grouped_gemm_onednn)
