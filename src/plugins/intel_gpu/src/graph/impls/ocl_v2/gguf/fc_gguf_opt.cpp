// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "openvino/core/type/element_type_info.hpp"
#include "fc_gguf_opt.hpp"

#include <algorithm>
#include <limits>

#include "../primitive_ocl_base.hpp"
#include "../utils/jitter.hpp"
#include "../utils/kernel_generator.hpp"
#include "fc_gguf_shuffle_gen.hpp"
#include "fully_connected_inst.h"
#include "gguf_activation_quantize.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "runtime/ocl/ocl_device.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#    include <optional>
#    include <oneapi/dnnl/dnnl.hpp>

#    include "gguf_weight_transcode.hpp"
#    include "intel_gpu/runtime/device.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t subgroup_size = 16;

struct PrefillTile {
    size_t row_groups;
    size_t token_groups;
    size_t token_local;
    size_t row_blocks;
    bool large_grf;

    constexpr size_t rows() const { return 8 * token_groups * token_local / row_blocks; }
    constexpr size_t channels() const { return subgroup_size * row_groups * row_blocks; }
};

constexpr PrefillTile prefill_tile{4, 4, 16, 2, true};
constexpr PrefillTile narrow_prefill_tile{4, 4, 8, 1, true};
constexpr PrefillTile xe2_prefill_tile{2, 4, 8, 1, false};
constexpr PrefillTile small_m_tile{2, 1, 4, 1, false};
constexpr size_t small_m_threshold = 64;

const PrefillTile* get_regular_prefill_tile(const cldnn::device_info& info, element::Type weight_type, size_t channels) {
    if (info.gfx_ver.major == 20 &&
        (weight_type == element::ggufq4k || weight_type == element::ggufq5k || weight_type == element::ggufq6k ||
         weight_type == element::ggufq80))
        return &xe2_prefill_tile;
    if (info.gfx_ver.major != 30)
        return nullptr;
    return weight_type == element::ggufq4k && channels % prefill_tile.channels() == 0
               ? &prefill_tile
               : &narrow_prefill_tile;
}

const PrefillTile& get_prefill_tile(const RuntimeParams& params, bool small_m) {
    if (small_m)
        return small_m_tile;
    const auto& weights = params.get_input_layout(1);
    const auto* tile = get_regular_prefill_tile(params.get_device_info(), weights.data_type, weights.get_shape()[0]);
    OPENVINO_ASSERT(tile, "[GPU] No GGUF prefill tile for the selected device and weight type");
    return *tile;
}

bool use_prefill_tail(size_t rows) {
    const auto tail = rows % prefill_tile.rows();
    return rows > prefill_tile.rows() && rows <= 1024 && tail > 0 && tail <= 32;
}

const char* gguf_format_flag(element::Type type) {
    if (type == element::ggufq80)
        return "GGUF_IS_Q8_0";
    if (type == element::ggufq4k)
        return "GGUF_IS_Q4_K";
    if (type == element::ggufq5k)
        return "GGUF_IS_Q5_K";
    if (type == element::ggufq6k)
        return "GGUF_IS_Q6_K";
    return nullptr;
}

class FCGGUFOptGenerator : public KernelGenerator {
public:
    FCGGUFOptGenerator() : KernelGenerator("fc_gguf_opt") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto weights = params.get_input_layout(1).get_shape();
        const auto input_type = params.get_input_layout(0).data_type;
        const auto output_type = params.get_output_layout(0).data_type;
        const element::Type weight_type(params.get_input_layout(1).data_type);
        jit.make("OPTIONAL_SHAPE_INFO_ARG", "");
        jit.make("OPTIONAL_SHAPE_INFO_TENSOR", "");
        jit.add(make_type_jit_constants("INPUT0", input_type));
        jit.add(make_type_jit_constants("OUTPUT", output_type));
        jit.make("INPUT0_GET_INDEX(b,f,y,x)", "((b) * K_SIZE + (f))");
        jit.make("OUTPUT_GET_INDEX(b,f,y,x)", "((b) * N_SIZE + (f))");
        jit.make("K_SIZE", weights[1]);
        jit.make("N_SIZE", weights[0]);
        jit.make("OUTPUT_FEATURE_NUM", weights[0]);
        jit.make("FC_INPUT_RANK", 2);
        jit.make("FC_OUTPUT_RANK", 2);
        jit.make("GGUF_BLOCK_ELEM", ov::element::gguf_block_elem_count(weight_type));
        jit.make("GGUF_BLOCK_BYTES", ov::element::gguf_block_byte_size(weight_type));
        jit.make("SG_SIZE", subgroup_size);
        jit.make("NROW", 1);
        const auto* format_flag = gguf_format_flag(weight_type);
        OPENVINO_ASSERT(format_flag, "[GPU] fc_gguf_opt: unsupported weight type ", weight_type);
        jit.make(format_flag, 1);
        jit.make("HAS_FUSED_OPS", 0);
        jit.make("HAS_FUSED_OPS_DECLS", 0);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {{ArgumentDescriptor::Types::INPUT, 0},
                {ArgumentDescriptor::Types::INPUT, 1},
                {ArgumentDescriptor::Types::OUTPUT, 0}};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto output = params.get_output_layout(0).get_shape();
            const auto width = params.get_input_layout(1).get_shape()[1];
            OPENVINO_ASSERT(output[0] > 0 &&
                                output[0] <= std::numeric_limits<int>::max() / std::max(width, output[1]),
                            "[GPU] fc_gguf_opt: unsupported row count for 32-bit addressing");
            kd.params.workGroups.global = {output[1] * subgroup_size, output[0], 1};
            kd.params.workGroups.local = {subgroup_size, 1, 1};
        }};
    }
};

const char* shuffled_format_define(element::Type type) {
    if (type == element::ggufq80)
        return "GG_FMT_Q8_0";
    if (type == element::ggufq6k)
        return "GG_FMT_Q6_K";
    if (type == element::ggufq5k)
        return "GG_FMT_Q5_K";
    return "GG_FMT_Q4_K";
}

class FCGGUFDecodeGenerator : public FCGGUFShuffleGenerator {
public:
    FCGGUFDecodeGenerator(const char* entry, element::Type type)
        : FCGGUFShuffleGenerator(entry, shuffled_format_define(type)) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto weights = params.get_input_layout(1).get_shape();
        jit.add(make_type_jit_constants("INPUT0", params.get_input_layout(0).data_type));
        jit.add(make_type_jit_constants("OUTPUT", params.get_output_layout(0).data_type));
        jit.make("OPTIONAL_SHAPE_INFO_ARG", "");
        jit.make("OPTIONAL_SHAPE_INFO_TENSOR", "");
        jit.make("OUTPUT_FEATURE_NUM", weights[0]);
        jit.make("K_SIZE", weights[1]);
        jit.make("N_SIZE", weights[0]);
        jit.make("SG_SIZE", subgroup_size);
        jit.make("OPG", subgroup_size);
        jit.make("KSPLIT", gguf_shuffle_choose_ksplit(weights[0], weights[1]));
        jit.make(shuffled_format_define(params.get_input_layout(1).data_type), 1);
        jit.make("HAS_FUSED_OPS", 0);
        jit.make("HAS_FUSED_OPS_DECLS", 0);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {{ArgumentDescriptor::Types::INPUT, 0},
                {ArgumentDescriptor::Types::INPUT, 1},
                {ArgumentDescriptor::Types::OUTPUT, 0}};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            const auto weights = params.get_input_layout(1).get_shape();
            const auto split = static_cast<size_t>(gguf_shuffle_choose_ksplit(weights[0], weights[1]));
            const auto& input = params.get_input_layout(0);
            const auto rows = input.is_dynamic() ? size_t{1} : input.get_shape()[0];
            kd.params.workGroups.global = {weights[0], rows, split};
            kd.params.workGroups.local = {subgroup_size, 1, split};
        }};
    }
};

enum class Q4kStage { decode, regular, small_m, tail };

Q4kStage pick_q4k_stage(size_t rows) {
    if (rows == 1)
        return Q4kStage::decode;
    if (rows <= small_m_threshold)
        return Q4kStage::small_m;
    return use_prefill_tail(rows) ? Q4kStage::tail : Q4kStage::regular;
}

class FCGGUFQ4kPrefillGenerator : public KernelGenerator {
public:
    explicit FCGGUFQ4kPrefillGenerator(Q4kStage stage)
        : KernelGenerator("fc_gguf_gemm_opt", stage == Q4kStage::small_m ? "small_m" : stage == Q4kStage::tail ? "tail" : ""),
          m_stage(stage) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        jit.add(make_type_jit_constants("INPUT0", params.get_input_layout(0).data_type));
        jit.add(make_type_jit_constants("OUTPUT", params.get_output_layout(0).data_type));
        jit.make("OPTIONAL_SHAPE_INFO_ARG", "");
        const auto& tile = get_prefill_tile(params, m_stage == Q4kStage::small_m);
        jit.make("ROW_GROUPS", tile.row_groups);
        jit.make("TOKEN_GROUPS", tile.token_groups);
        jit.make("TOKEN_LOCAL", tile.token_local);
        jit.make("ROW_BLOCKS", tile.row_blocks);
        jit.make("SLM_JBLK", 4);
        jit.make("PF_A", 1);
        jit.make("GG_N_BAND", 0);
        jit.make("GG_SKIP_INACTIVE", m_stage == Q4kStage::tail ? 1 : 0);
        jit.make("GG_A_F32", params.get_input_layout(0).data_type == element::f32 ? 1 : 0);
        jit.make("GG_OUT_F32", params.get_output_layout(0).data_type == element::f32 ? 1 : 0);
        jit.make(shuffled_format_define(params.get_input_layout(1).data_type), 1);
        if (params.has_fused_primitives()) {
            jit.make("OUTPUT_FEATURE_NUM", params.get_output_layout(0).get_shape()[1]);
            FusedOpsConfiguration config{"", {"bm", "n", "0", "0"}, "dequantized", element::f16};
            jit.add(make_fused_ops_jit_constants(params, {config}));
        } else {
            jit.make("HAS_FUSED_OPS", 0);
            jit.make("HAS_FUSED_OPS_DECLS", 0);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args{{ArgumentDescriptor::Types::INPUT, 0},
                       {ArgumentDescriptor::Types::INPUT, 1},
                       {ArgumentDescriptor::Types::OUTPUT, 0},
                       {ArgumentDescriptor::Types::SCALAR, 0},
                       {ArgumentDescriptor::Types::SCALAR, 1},
                       {ArgumentDescriptor::Types::SCALAR, 2}};
        add_fused_ops_arguments(args, params);
        return args;
    }

    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        auto options = KernelGenerator::get_build_options(params);
        if (get_prefill_tile(params, m_stage == Q4kStage::small_m).large_grf) {
            options += " -cl-intel-256-GRF-per-thread";
        }
        return options;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[small_m = m_stage == Q4kStage::small_m](
                                    const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.get_input_layout(0).is_dynamic()) {
                return;
            }
            const auto activation = params.get_input_layout(0).get_shape();
            const auto weights = params.get_input_layout(1).get_shape();
            const auto& tile = get_prefill_tile(params, small_m);
            OPENVINO_ASSERT(activation[0] <= static_cast<size_t>(std::numeric_limits<int>::max()) /
                                                 std::max(weights[0], weights[1]),
                            "[GPU] GGUF prefill exceeds the kernel index range");
            kd.params.workGroups.global = {weights[0] / tile.channels() * subgroup_size,
                                           ((activation[0] + tile.rows() - 1) / tile.rows()) * tile.token_local,
                                           1};
            kd.params.workGroups.local = {subgroup_size, tile.token_local, 1};
            kd.params.scalars.clear();
            for (const auto value : {activation[0], weights[1], weights[0]}) {
                cldnn::scalar_desc scalar{};
                scalar.t = cldnn::scalar_desc::Types::UINT32;
                scalar.v.u32 = static_cast<uint32_t>(value);
                kd.params.scalars.push_back(scalar);
            }
        }};
    }

private:
    Q4kStage m_stage;
};

constexpr size_t compact_dq_group = 128;
constexpr size_t compact_full_rows = 1024;

class FCGGUFCompactGemmGenerator : public KernelGenerator {
public:
    explicit FCGGUFCompactGemmGenerator(bool full)
        : KernelGenerator("fc_gguf_gemm_opt", full ? "compact_s8_m1024" : "compact_s8"), m_full(full) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto& weights = params.get_input_layout(1);
        const auto shape = weights.get_shape();
        jit.add(make_type_jit_constants("INPUT0", params.get_input_layout(0).data_type));
        jit.add(make_type_jit_constants("OUTPUT", params.get_output_layout(0).data_type));
        jit.make(shuffled_format_define(weights.data_type), 1);
        jit.make("GG_K", shape[1]);
        jit.make("GG_N", shape[0]);
        jit.make("GG_COMPACT_S8_GEMM", 1);
        jit.make("GG_COMPACT_FULL_ROWS", m_full ? compact_full_rows : 0);
        return jit;
    }

    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        return KernelGenerator::get_build_options(params) + " -cl-intel-256-GRF-per-thread";
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        using Arg = ArgumentDescriptor::Types;
        return {{Arg::INTERNAL_BUFFER, 0}, {Arg::INTERNAL_BUFFER, 1}, {Arg::INPUT, 1}, {Arg::OUTPUT, 0}, {Arg::SCALAR, 0}};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic())
                return;
            const auto rows = params.get_input_layout(0).get_shape()[0];
            const auto channels = params.get_input_layout(1).get_shape()[0];
            kd.params.workGroups.global = {((channels + 127) / 128) * 16, ((rows + 255) / 256) * 16, 1};
            kd.params.workGroups.local = {16, 16, 1};
            cldnn::scalar_desc row_count{};
            row_count.t = cldnn::scalar_desc::Types::UINT32;
            row_count.v.u32 = static_cast<uint32_t>(rows);
            kd.params.scalars = {row_count};
        }};
    }

private:
    bool m_full;
};

class FCGGUFOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::FCGGUFOptImpl)

    Stage::Ptr fc = make_stage<FCGGUFOptGenerator>();
    Stage::Ptr q4k_decode = make_stage<FCGGUFDecodeGenerator>("fc_gguf_q4k_sg", element::ggufq4k);
    Stage::Ptr q4k_prefill = make_stage<FCGGUFQ4kPrefillGenerator>(Q4kStage::regular);
    Stage::Ptr q4k_small_m = make_stage<FCGGUFQ4kPrefillGenerator>(Q4kStage::small_m);
    Stage::Ptr q4k_tail = make_stage<FCGGUFQ4kPrefillGenerator>(Q4kStage::tail);
    Stage::Ptr q5k_decode = make_stage<FCGGUFDecodeGenerator>("fc_gguf_q5k_sg", element::ggufq5k);
    Stage::Ptr q6k_decode = make_stage<FCGGUFDecodeGenerator>("fc_gguf_q6k_sg", element::ggufq6k);
    Stage::Ptr q8_0_decode = make_stage<FCGGUFDecodeGenerator>("fc_gguf_q8_0_sg", element::ggufq80);
    Stage::Ptr compact_gemm = make_stage<FCGGUFCompactGemmGenerator>(false);
    Stage::Ptr compact_full_gemm = make_stage<FCGGUFCompactGemmGenerator>(true);

    FCGGUFOptImpl() : PrimitiveImplOCL(FCGGUFOpt::get_type_info_static()) {}
    FCGGUFOptImpl(const cldnn::engine& engine, const RuntimeParams& params) : FCGGUFOptImpl() {
        if (params.typed_desc<cldnn::fully_connected>()->gguf_weights_shuffled) {
            const auto weight_type = params.get_input_layout(1).data_type;
            const bool q5k = weight_type == element::ggufq5k;
            const bool q6k = weight_type == element::ggufq6k;
            const bool q8_0 = weight_type == element::ggufq80;
            auto& decode = q8_0 ? q8_0_decode : (q6k ? q6k_decode : (q5k ? q5k_decode : q4k_decode));
            const std::string format = q8_0 ? "q8_0" : (q6k ? "q6k" : (q5k ? "q5k" : "q4k"));
            if (params.get_input_layout(0).is_dynamic()) {
                add_stage(decode, params);
                const auto weights = params.get_input_layout(1).get_shape();
                const auto max_rows = params.get_input_layout(0).get_partial_shape()[0].get_max_length();
                if (can_execute_gguf_prefill(engine, max_rows == -1 ? 2 : max_rows, weights[0], weights[1], weight_type)) {
                    add_stage(q4k_prefill, params);
                    add_stage(q4k_small_m, params);
                    add_stage(q4k_tail, params);
                    OPENVINO_ASSERT(_order.size() == 4, "[GPU] fc_gguf_opt: missing dynamic GGUF stage");
                    _kernel_name = "fc_gguf_" + format + "_dynamic";
                } else {
                    _kernel_name = "fc_gguf_" + format + "_sg";
                }
            } else {
                const auto rows = params.get_input_layout(0).get_shape()[0];
                const auto weights = params.get_input_layout(1).get_shape();
                const auto stage = rows > 1 &&
                                           !can_execute_gguf_prefill(engine, rows, weights[0], weights[1], weight_type)
                                       ? Q4kStage::decode
                                       : pick_q4k_stage(rows);
                switch (stage) {
                case Q4kStage::decode:
                    add_stage(decode, params);
                    _kernel_name = "fc_gguf_" + format + "_sg";
                    break;
                case Q4kStage::regular:
                    add_stage(q4k_prefill, params);
                    _kernel_name = "fc_gguf_gemm_" + format;
                    break;
                case Q4kStage::small_m:
                    add_stage(q4k_small_m, params);
                    _kernel_name = "fc_gguf_gemm_" + format + "_small_m";
                    break;
                case Q4kStage::tail:
                    add_stage(q4k_tail, params);
                    _kernel_name = "fc_gguf_gemm_" + format + "_tail";
                    break;
                }
            }
        } else {
            add_stage(fc, params);
        }
        if (can_compile_compact(engine, params)) {
            add_stage(compact_gemm, params);
            add_stage(compact_full_gemm, params);
        }
        OPENVINO_ASSERT(!_order.empty(), "[GPU] fc_gguf_opt: no kernel stage was added");
    }

    [[nodiscard]] std::unique_ptr<cldnn::primitive_impl> clone() const override {
        auto copy = make_deep_copy<FCGGUFOptImpl>(this);
        copy->m_activation_quantize.reset();
    #ifdef ENABLE_ONEDNN_FOR_GPU
        copy->m_transcode.reset();
    #endif
        return copy;
    }

    [[nodiscard]] std::vector<cldnn::BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (use_compact(params)) {
            const auto elements = params.get_input_layout(0).count();
            return {{elements, element::i8}, {elements / compact_dq_group, element::f16}};
        }
        return {};
    }

    [[nodiscard]] cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& deps,
                                            cldnn::primitive_inst& instance) override {
        const auto& params = *instance.get_impl_params();
        auto& stream = instance.get_network().get_stream();
        auto& engine = instance.get_network().get_engine();
        if (use_compact(params)) {
            const auto activation = params.get_input_layout(0).get_shape();
            const auto& buffers = instance.get_intermediates_memories();
            OPENVINO_ASSERT(buffers.size() == 2, "Missing GGUF Compact S8 activation scratch buffers");
            if (!m_activation_quantize) {
                m_activation_quantize = std::make_shared<GgufActivationQuantizeKernel>(engine, activation[1], compact_dq_group);
            }
            const auto quantized = engine.reinterpret_buffer(*buffers[0], {activation, element::i8, cldnn::format::bfyx});
            const auto scales = engine.reinterpret_buffer(
                *buffers[1], {Shape{activation[0], activation[1] / compact_dq_group}, element::f16, cldnn::format::bfyx});
            const auto event = m_activation_quantize->enqueue(stream, instance.dep_memory_ptr(0), quantized, scales, deps);
            return PrimitiveImplOCL::execute({event}, instance);
        }
#ifdef ENABLE_ONEDNN_FOR_GPU
        if (!can_try_onednn(params) || stream.get_queue_type() != cldnn::QueueTypes::in_order) {
            return PrimitiveImplOCL::execute(deps, instance);
        }
        const auto matrix = params.get_input_layout(1).get_shape();
        const auto rows = static_cast<dnnl::memory::dim>(params.get_input_layout(0).get_shape()[0]);
        if (!m_onednn_desc || m_onednn_rows != rows) {
            const auto channels = static_cast<dnnl::memory::dim>(matrix[0]);
            const auto width = static_cast<dnnl::memory::dim>(matrix[1]);
            using memory = dnnl::memory;
            const memory::desc src({rows, width}, memory::data_type::f16, memory::format_tag::ab);
            const memory::desc weights({width, channels}, memory::data_type::f16, memory::format_tag::ba);
            const memory::desc dst({rows, channels}, memory::data_type::f16, memory::format_tag::ab);
            m_onednn_desc = dnnl::matmul::primitive_desc(engine.get_onednn_engine(), src, weights, dst, {}, true);
            if (*m_onednn_desc) {
                m_onednn = dnnl::matmul(*m_onednn_desc);
            }
            m_onednn_rows = rows;
        }
        if (!*m_onednn_desc) {
            return PrimitiveImplOCL::execute(deps, instance);
        }
        if (!m_transcode) {
            m_transcode = std::make_shared<GgufFp16TranscodeKernel>(
                engine,
                params.get_input_layout(1).data_type,
                params.typed_desc<cldnn::fully_connected>()->gguf_weights_shuffled);
        }
        auto& queue = static_cast<cldnn::ocl::ocl_stream&>(stream);
        const auto scratch = queue.get_gguf_transcode_scratch({matrix, element::f16, cldnn::format::bfyx});
        const auto& fc_inst = static_cast<const cldnn::fully_connected_inst&>(instance);
        auto src = instance.dep_memory_ptr(0)->get_onednn_memory(m_onednn_desc->src_desc());
        auto weights = scratch->get_onednn_memory(m_onednn_desc->weights_desc());
        auto dst = instance.output_memory_ptr()->get_onednn_memory(m_onednn_desc->dst_desc());
        m_transcode->enqueue(stream, fc_inst.weights_memory(), scratch, deps);
        m_onednn.execute(stream.get_onednn_stream(), {{DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, weights}, {DNNL_ARG_DST, dst}});
        return stream.enqueue_marker({});
#else
        return PrimitiveImplOCL::execute(deps, instance);
#endif
    }

    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const RuntimeParams& params) const override {
        if (use_compact(params)) {
            const bool full = params.get_input_layout(0).get_shape()[0] == compact_full_rows;
            return {_order[_order.size() - (full ? 1 : 2)]};
        }
        if (_order.size() == (has_stage(compact_gemm) ? 3 : 1)) {
            return {_order.front()};
        }
        return {_order[static_cast<size_t>(pick_q4k_stage(params.get_input_layout(0).get_shape()[0]))]};
    }

    [[nodiscard]] cldnn::kernel_arguments_data get_arguments(const cldnn::primitive_inst& instance) const override {
        const auto& fc_inst = static_cast<const cldnn::fully_connected_inst&>(instance);
        cldnn::kernel_arguments_data args;
        args.inputs = {instance.dep_memory_ptr(0), fc_inst.weights_memory()};
        args.outputs = {instance.output_memory_ptr()};
        for (size_t index = 0; index < instance.get_fused_mem_count(); ++index) {
            args.fused_op_inputs.push_back(instance.fused_memory(index));
        }
        const auto& intermediates = instance.get_intermediates_memories();
        args.intermediates.assign(intermediates.begin(), intermediates.end());
        return args;
    }

private:
    static bool can_compile_compact(const cldnn::engine& engine, const RuntimeParams& params) {
        const auto& config = params.get_program().get_config();
        if (!params.typed_desc<cldnn::fully_connected>()->gguf_weights_shuffled || params.has_fused_primitives() ||
            config.get_dynamic_quantization_group_size() != compact_dq_group ||
            config.get_dynamic_quantization_group_size_max() < compact_dq_group ||
            config.get_execution_mode() == ov::hint::ExecutionMode::ACCURACY ||
            params.get_input_layout(0).data_type != element::f16 || params.get_output_layout(0).data_type != element::f16) {
            return false;
        }
        const auto& weights = params.get_input_layout(1);
        const auto shape = weights.get_shape();
        const auto& device = engine.get_device_info();
        const bool q6k = weights.data_type == element::ggufq6k;
        const bool q80 = weights.data_type == element::ggufq80;
        const auto max_rows = params.get_input_layout(0).get_partial_shape()[0].get_max_length();
        return (max_rows == -1 || max_rows > static_cast<int64_t>(small_m_threshold)) &&
               device.max_work_group_size >= 256 && device.max_local_mem_size >= (q6k ? 40960 : q80 ? 36864 : 33792) &&
               std::find(device.supported_simd_sizes.begin(), device.supported_simd_sizes.end(), 16) !=
                   device.supported_simd_sizes.end() &&
               shape[0] < 50000 && (shape[0] % 128 == 0 || (q80 && shape[0] == 64)) &&
               can_execute_gguf_prefill(engine, small_m_threshold + 1, shape[0], shape[1], weights.data_type);
    }

    bool use_compact(const RuntimeParams& params) const {
        if (!has_stage(compact_gemm) || params.is_dynamic())
            return false;
        const auto rows = params.get_input_layout(0).get_shape()[0];
        const auto weights = params.get_input_layout(1).get_shape();
        return rows > small_m_threshold && rows <= std::numeric_limits<uint32_t>::max() / std::max(weights[0], weights[1]);
    }

    std::shared_ptr<GgufActivationQuantizeKernel> m_activation_quantize;

#ifdef ENABLE_ONEDNN_FOR_GPU
    static bool can_try_onednn(const RuntimeParams& params) {
        const auto& in = params.get_input_layout(0);
        const auto& weights = params.get_input_layout(1);
        const auto& out = params.get_output_layout(0);
        const auto& program = params.get_program();
        const auto& engine = program.get_engine();
        const auto& device = engine.get_device_info();
        const auto is_contiguous_matrix = [](const cldnn::layout& layout) {
            return layout.is_static() && layout.get_partial_shape().rank() == 2 && !layout.data_padding &&
                   layout.format == cldnn::format::bfyx;
        };
        if (engine.runtime_type() != cldnn::runtime_types::ocl || device.vendor_id != cldnn::INTEL_VENDOR_ID ||
            !device.supports_fp16 || !device.supports_immad || !is_contiguous_matrix(in) ||
            !is_contiguous_matrix(weights) || !is_contiguous_matrix(out) ||
            !program.get_config().get_use_onednn() || params.is_dynamic() || params.has_fused_primitives() ||
            in.data_type != element::f16 || out.data_type != element::f16 || !gguf_format_flag(weights.data_type)) {
            return false;
        }
        const auto rows = in.get_shape()[0];
        const auto matrix = weights.get_shape();
        if (params.typed_desc<cldnn::fully_connected>()->gguf_weights_shuffled &&
            (matrix[0] == 0 || matrix[0] % 16 != 0 || matrix[1] == 0 || matrix[1] % 256 != 0)) {
            return false;
        }
        return rows > 1 && !can_execute_gguf_prefill(engine, rows, matrix[0], matrix[1], weights.data_type);
    }

    std::optional<dnnl::matmul::primitive_desc> m_onednn_desc;
    dnnl::memory::dim m_onednn_rows = 0;
    dnnl::matmul m_onednn;
    std::shared_ptr<GgufFp16TranscodeKernel> m_transcode;
#endif
};

}  // namespace

bool can_execute_gguf_prefill(const cldnn::engine& engine,
                              size_t rows,
                              size_t channels,
                              size_t width,
                              element::Type weight_type) {
    constexpr auto max_index = static_cast<size_t>(std::numeric_limits<int>::max());
    const auto& info = engine.get_device_info();
    const auto* tile = get_regular_prefill_tile(info, weight_type, channels);
    if (!tile || rows <= 1 || channels == 0 || channels % tile->channels() != 0 ||
        width == 0 || width % ov::element::gguf_block_elem_count(element::ggufq4k) != 0 ||
        channels > max_index / width || rows > max_index / std::max(width, channels)) {
        return false;
    }

    if (!info.supports_fp16 || !info.supports_immad ||
        !info.supports_intel_required_subgroup_size || !info.supports_intel_subgroups ||
        !info.supports_intel_subgroups_short || !info.supports_intel_subgroups_char ||
        info.max_work_group_size < subgroup_size * (info.gfx_ver.major == 30 ? prefill_tile : *tile).token_local) {
        return false;
    }
    const auto device = std::dynamic_pointer_cast<cldnn::ocl::ocl_device>(engine.get_device());
    if (!device) {
        return false;
    }
    const auto extensions = " " + device->get_device().getInfo<CL_DEVICE_EXTENSIONS>() + " ";
    return extensions.find(" cl_intel_subgroup_2d_block_io ") != std::string::npos &&
           extensions.find(" cl_intel_subgroup_matrix_multiply_accumulate ") != std::string::npos;
}

bool FCGGUFOpt::supports_binary_epilogue(const cldnn::program_node& node) {
    const auto& input = node.get_input_layout(0);
    const auto& weights = node.get_input_layout(1);
    const auto& output = node.get_output_layout();
    const auto is_matrix = [](const cldnn::layout& layout) {
        return layout.is_static() && layout.get_partial_shape().rank() == 2 && !layout.data_padding &&
               layout.format == cldnn::format::bfyx;
    };
    const auto& fc = node.as<cldnn::fully_connected>();
    const auto& config = node.get_program().get_config();
    if (!fc.get_primitive()->gguf_weights_shuffled || weights.data_type != element::ggufq4k ||
        input.data_type != element::f16 || output.data_type != element::f16 || !is_matrix(input) ||
        !is_matrix(output) || !is_matrix(weights) || config.get_dynamic_quantization_group_size() == compact_dq_group) {
        return false;
    }
    const auto activation = input.get_shape();
    const auto matrix = weights.get_shape();
    return can_execute_gguf_prefill(node.get_program().get_engine(), activation[0], matrix[0], matrix[1]);
}

bool FCGGUFOpt::validate_impl(const cldnn::program_node& node) const {
    const auto& input = node.get_input_layout(0);
    const auto& weights = node.get_input_layout(1);
    const auto& output = node.get_output_layout(0);
    const auto is_contiguous = [](const cldnn::layout& value) {
        return value.get_partial_shape().rank() == 2 && !value.data_padding &&
               value.format == cldnn::format::bfyx;
    };
    const auto is_float = [](element::Type type) { return type == element::f16 || type == element::f32; };
    const element::Type weight_type(weights.data_type);
    if (!gguf_format_flag(weight_type) || !is_float(input.data_type) || !is_float(output.data_type) ||
        !is_contiguous(input) || !weights.is_static() || !is_contiguous(weights) || !is_contiguous(output)) {
        return false;
    }

    const auto prim = node.as<cldnn::fully_connected>().get_primitive();
        const auto& activation_shape = input.get_partial_shape();
    const auto weight_shape = weights.get_shape();
        const auto& output_shape = output.get_partial_shape();
    if (prim->gguf_weights_shuffled) {
        if (weight_shape[0] % subgroup_size != 0 || weight_shape[1] % 256 != 0 ||
            weights.bytes_count() > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        const auto& rows = activation_shape[0];
        const auto max_rows = rows.get_max_length() == -1 ? 2 : rows.get_max_length();
        const auto& engine = node.get_program().get_engine();
        const bool fp16_io = input.data_type == element::f16 && output.data_type == element::f16;
        const bool mixed_prefill = rows.is_static() && weight_type == element::ggufq4k &&
                                   engine.get_device_info().gfx_ver.major == 30 &&
                                   (input.data_type == element::f16 || output.data_type == element::f16);
        if (rows != ov::Dimension(1) &&
            (max_rows <= 1 || (!fp16_io && !mixed_prefill) ||
             (!fp16_io && !can_execute_gguf_prefill(engine, max_rows, weight_shape[0], weight_shape[1], weight_type)))) {
            return false;
        }
    }
    const auto& fused = node.get_fused_primitives();
    if (!fused.empty()) {
        if (fused.size() != 1 || !fused.front().is_type<cldnn::eltwise>() || !supports_binary_epilogue(node)) {
            return false;
        }
        const auto binary = fused.front().typed_desc<cldnn::eltwise>();
        if (!binary->coefficients.empty() || (binary->mode != cldnn::eltwise_mode::sum && binary->mode != cldnn::eltwise_mode::prod)) {
            return false;
        }
    }
    return prim->weights_transposed && prim->weights_layout == op::FcWeightsLayout::NK && !prim->bias.is_valid() &&
           !prim->decompression_zero_point.is_valid() && prim->hadamard_block == 0 &&
           activation_shape[0] != ov::Dimension(0) &&
           weight_shape[0] > 0 &&
           weight_shape[1] > 0 &&
           weight_shape[1] % ov::element::gguf_block_elem_count(weight_type) == 0 &&
            activation_shape[1] == ov::Dimension(weight_shape[1]) && output_shape[0] == activation_shape[0] &&
            output_shape[1] == ov::Dimension(weight_shape[0]) && weights.count() <= std::numeric_limits<int>::max() &&
            (!input.is_static() || input.count() <= std::numeric_limits<int>::max()) &&
            (!output.is_static() || output.count() <= std::numeric_limits<int>::max());
}

std::unique_ptr<cldnn::primitive_impl> FCGGUFOpt::create_impl(const cldnn::program_node& node, const RuntimeParams& params) const {
    return std::make_unique<FCGGUFOptImpl>(node.get_program().get_engine(), params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::FCGGUFOptImpl)