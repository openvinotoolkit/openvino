// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_gemv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common_utils/jitter.hpp"
#include "dynamic_quantize_inst.h"
#include "fully_connected_inst.h"
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "impls/ocl_v2/utils/jitter.hpp"
#include "impls/ocl_v2/utils/kernel_generator.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "primitive_inst.h"

#define FC_GEMV_REJECT(node, reason)                                                                    \
    do {                                                                                                \
        GPU_DEBUG_TRACE_DETAIL << (node).id() << " : Do not select ocl::fc::gemv (" << reason << ")\n"; \
        return false;                                                                                   \
    } while (0)

namespace ov::intel_gpu::ocl {

namespace {

// Rows of activations (the product of all input dims but the last) the GEMV kernels run: up to 16, in five classes.
constexpr size_t fc_gemv_rows_limit = 16;
// The impl's name (get_kernel_name()); primitive_inst::use_async_compilation compares the kernel name with the same string.
constexpr std::string_view fc_gemv_impl_name = "fully_connected_gemv";

// The zero point the kernels read (JIT ZP_MODE).
enum class FcGemvZp : uint8_t {
    none = 0,    // symmetric weights
    tensor = 1,  // laid out like the scales
    scalar = 2,  // decompression_zero_point_scalar, a JIT constant
    single = 3,  // a one-element tensor
};

// Weights, scale and zero point of an FC the GEMV kernels can run, as validate_impl derives them.
struct FcGemvWeights {
    int64_t N = 0;
    int64_t K = 0;
    int64_t group_size = 0;  // K for per-channel scales
    bool weights_i8 = false;
    FcGemvZp zp_mode = FcGemvZp::none;
    bool zp_i8 = false;
    float zp_scalar = 0.0F;
};

// Dependencies of a compressed FC: 0 input, 1 weights, [2 bias], then decompression scale, [zero point], [activation
// scale, zero point, precomputed reduction of dynamically quantized activations].
size_t fc_gemv_scale_idx(const fully_connected& prim) {
    return prim.bias.is_valid() ? 3 : 2;
}

// Rows of the activations per launch class: one DPAS of MT rows, or two of 8 rows for up to 16.
enum class GemvClass : uint8_t { m1, m2, m4, m8, m16 };
constexpr size_t gemv_classes = 5;

GemvClass gemv_class(size_t M) {
    if (M <= 1) {
        return GemvClass::m1;
    }
    if (M == 2) {
        return GemvClass::m2;
    }
    if (M <= 4) {
        return GemvClass::m4;
    }
    return M <= 8 ? GemvClass::m8 : GemvClass::m16;
}

size_t class_rows(GemvClass cls) {
    static constexpr std::array<size_t, gemv_classes> rows = {1, 2, 4, 8, 16};
    return rows[static_cast<size_t>(cls)];
}

// DPAS rows (MT) and DPAS tiles per sub-group (MTILES) of a class.
size_t class_mt(GemvClass cls) {
    return std::min<size_t>(class_rows(cls), 8);
}
size_t class_mtiles(GemvClass cls) {
    return class_rows(cls) / class_mt(cls);
}

// The rows limit of the program: at most fc_gemv_rows_limit, 0 when the GEMV is disabled.
size_t max_rows(const RuntimeParams& params) {
    return std::min<size_t>(params.get_program().get_config().get_fc_gemv_max_rows(), fc_gemv_rows_limit);
}

// Work split: a work-group owns 16 output columns, its KS sub-groups split K; KU 32-k steps per weight load.
struct GemvTile {
    size_t ks;
    size_t ku;
};

// A K segment must be a multiple of the step (32 * KU) and, for grouped scales, of the group.
bool valid_tile(const GemvTile& t, const FcGemvWeights& w) {
    const auto K = static_cast<size_t>(w.K);
    if (K % t.ks != 0) {
        return false;
    }
    const size_t seg = K / t.ks;
    const bool per_channel = w.group_size == w.K;
    return seg % (32 * t.ku) == 0 && (per_channel || seg % static_cast<size_t>(w.group_size) == 0);
}

// Tuned with cold weights and f16 activations on N x K = 256..248320 x 2048 and 2048 x 4096 (checked in a model for
// K = 4096): a work-group reading a 16-row block of the weights with one 64 B piece of every row per sub-group keeps
// the most bytes in flight. Very wide outputs do better with 128 B pieces, and 8+ rows of narrow outputs or of K >= 4096
// with 64 B per load; 8+ rows of K >= 4096 also with fewer, longer segments.
GemvTile select_tile(const FcGemvWeights& w, GemvClass cls) {
    const auto K = static_cast<size_t>(w.K);
    const bool many_rows = cls == GemvClass::m8 || cls == GemvClass::m16;
    GemvTile t{std::min<size_t>(32, std::max<size_t>(1, K / 64)), 1};
    if (K >= 4096) {
        t = many_rows ? GemvTile{4, 2} : GemvTile{32, 2};
    } else if (many_rows && w.N <= 2048) {
        t.ku = 2;
    }
    if (w.N >= 65536) {
        t.ks = std::min<size_t>(t.ks, 16);
    }
    // Shrink the split until the segments fit the step and the groups.
    while (t.ks > 1 && !valid_tile(t, w)) {
        t.ks /= 2;
    }
    if (!valid_tile(t, w)) {
        t.ku = 1;
    }
    return t;
}

// Dimensions of the [N, K] weights ([N, K] or [N, K, 1, 1]).
bool weights_dims(const cldnn::layout& weights, int64_t& N, int64_t& K) {
    const auto& ps = weights.get_partial_shape();
    if (ps.is_dynamic() || ps.size() < 2) {
        return false;
    }
    for (size_t i = 2; i < ps.size(); ++i) {
        if (ps[i].get_length() != 1) {
            return false;
        }
    }
    N = ps[0].get_length();
    K = ps[1].get_length();
    return N > 0 && K > 0;
}

// Physically [groups, N]: per-channel (groups == 1, N elements), [groups, N] in bfyx, or [N, groups] in fbyx (n_major).
bool group_major(const cldnn::layout& l, bool n_major, int64_t N, int64_t G) {
    if (l.is_dynamic() || l.data_padding) {
        return false;
    }
    if (G == 1) {
        return static_cast<int64_t>(l.count()) == N && (l.format == format::bfyx || l.format == format::fbyx);
    }
    const auto& ps = l.get_partial_shape();
    if (ps.size() < 2) {
        return false;
    }
    for (size_t i = 2; i < ps.size(); ++i) {
        if (ps[i].get_length() != 1) {
            return false;
        }
    }
    if (n_major) {
        return ps[0].get_length() == N && ps[1].get_length() == G && l.format == format::fbyx;
    }
    return ps[0].get_length() == G && ps[1].get_length() == N && l.format == format::bfyx;
}

// The weights / scale / zero point description if the kernels support them, nullopt otherwise. Scales and zero points must
// be physically [groups, N] (N innermost): per-channel [N, 1], [groups, N] in bfyx, or [N, groups] that
// prepare_quantization reordered to fbyx. A scalar zero point (decompression_zero_point_scalar) is supported too.
std::optional<FcGemvWeights> fc_gemv_weights(const fully_connected& prim,
                                             const cldnn::layout& weights,
                                             const cldnn::layout& scale,
                                             const std::optional<cldnn::layout>& zero_point) {
    FcGemvWeights w;
    if (!one_of(weights.data_type, {data_types::u8, data_types::i8}) || weights.format != format::bfyx || weights.data_padding ||
        !weights_dims(weights, w.N, w.K)) {
        return std::nullopt;
    }
    w.weights_i8 = weights.data_type == data_types::i8;
    if (w.K % 32 != 0 || scale.data_type != data_types::f16 || scale.is_dynamic() || scale.count() == 0 || scale.count() % static_cast<size_t>(w.N) != 0) {
        return std::nullopt;
    }
    const auto G = static_cast<int64_t>(scale.count()) / w.N;
    if (w.K % G != 0) {
        return std::nullopt;
    }
    w.group_size = w.K / G;
    if (G != 1 && w.group_size != 64 && w.group_size != 128) {
        return std::nullopt;
    }
    if (!group_major(scale, prim.transpose_b_scale, w.N, G)) {
        return std::nullopt;
    }
    // A scalar zero point is decompression_zero_point_scalar, which the plugin also passes as a one-element tensor on
    // devices with DPAS (fc_has_scalar_zero_point); a one-element tensor without the scalar is read by the kernel.
    const bool scalar = prim.decompression_zero_point_scalar.has_value() && (!zero_point.has_value() || fc_has_scalar_zero_point(prim, *zero_point));
    if (scalar) {
        // ZP_SCALAR is an integer JIT constant, and the kernel takes 1024 + bias + zp off as an f16: exact while it stays
        // below 2048, so |zp| <= 512 (bias <= 128).
        const float zp = prim.decompression_zero_point_scalar.value();
        if (zp != std::floor(zp) || std::fabs(zp) > 512.0F) {
            return std::nullopt;
        }
        w.zp_mode = FcGemvZp::scalar;
        w.zp_scalar = zp;
    } else if (zero_point.has_value()) {
        const auto& zp = *zero_point;
        if (!one_of(zp.data_type, {data_types::u8, data_types::i8}) || zp.is_dynamic() || zp.data_padding) {
            return std::nullopt;
        }
        w.zp_i8 = zp.data_type == data_types::i8;
        if (zp.count() == 1) {
            w.zp_mode = FcGemvZp::single;
        } else if (static_cast<int64_t>(zp.count()) == G * w.N && group_major(zp, prim.transpose_b_zp, w.N, G)) {
            w.zp_mode = FcGemvZp::tensor;
        } else {
            return std::nullopt;
        }
    }
    return w;
}

// The f16 activations: the FC input, or the input of the dynamic quantization in front of it (skipped for few rows).
data_types activation_type(const fully_connected_node& fc_node) {
    const auto& in = fc_node.get_dependency(0);
    if (fc_node.get_primitive()->dynamic_quantized_activation && in.is_type<dynamic_quantize>()) {
        return in.get_input_layout(0).data_type;
    }
    return fc_node.get_input_layout(0).data_type;
}

FcGemvWeights weights_of(const RuntimeParams& params) {
    const auto& desc = *params.typed_desc<fully_connected>();
    const size_t scale_idx = fc_gemv_scale_idx(desc);
    std::optional<cldnn::layout> zp;
    if (desc.decompression_zero_point.is_valid()) {
        zp = params.get_input_layout(scale_idx + 1);
    }
    const auto w = fc_gemv_weights(desc, params.get_input_layout(1), params.get_input_layout(scale_idx), zp);
    OPENVINO_ASSERT(w.has_value(), "[GPU] fc gemv: unsupported weights of ", desc.id);
    return *w;
}

size_t rows_of(const RuntimeParams& params, int64_t N) {
    const auto& out = params.get_output_layout(0);
    return out.is_dynamic() ? 0 : out.count() / static_cast<size_t>(N);
}

// Rows of activations: the output elements over N, with N taken from the weights (cheap: runs on every execution).
size_t rows_of(const RuntimeParams& params) {
    return rows_of(params, params.get_input_layout(1).get_partial_shape()[0].get_length());
}

class FcGemvGenerator : public KernelGenerator {
public:
    explicit FcGemvGenerator(GemvClass cls) : KernelGenerator("fully_connected_gemv", "m" + std::to_string(class_rows(cls))), m_cls(cls) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto& desc = *params.typed_desc<fully_connected>();
        const auto w = weights_of(params);
        const auto t = select_tile(w, m_cls);
        jit.make("K_SIZE", w.K);
        jit.make("N_SIZE", w.N);
        jit.make("GROUP_SIZE", w.group_size);
        jit.make("W_I8", w.weights_i8 ? 1 : 0);
        jit.make("ZP_MODE", static_cast<int>(w.zp_mode));
        jit.make("ZP_I8", w.zp_i8 ? 1 : 0);
        jit.make("ZP_SCALAR", static_cast<int>(std::lround(w.zp_scalar)));
        jit.make("OUT_F32", params.get_output_layout(0).data_type == data_types::f32 ? 1 : 0);
        jit.make("HAS_BIAS", desc.bias.is_valid() ? 1 : 0);
        jit.make("BIAS_F32", desc.bias.is_valid() && params.get_input_layout(2).data_type == data_types::f32 ? 1 : 0);
        jit.make("KS", t.ks);
        jit.make("KU", t.ku);
        jit.make("MT", class_mt(m_cls));
        jit.make("MTILES", class_mtiles(m_cls));
        return jit;
    }

    // x, w, scale, [zp], [bias], y, M. get_arguments() passes x, w, scale, then the zero point and the bias when the FC has
    // them; the kernel reads the zero point as a tensor only (not the scalar, a JIT constant).
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using T = ArgumentDescriptor::Types;
        const auto& desc = *params.typed_desc<fully_connected>();
        const auto zp_mode = weights_of(params).zp_mode;
        Arguments args = {{T::INPUT, 0}, {T::INPUT, 1}, {T::INPUT, 2}};
        if (zp_mode == FcGemvZp::tensor || zp_mode == FcGemvZp::single) {
            args.push_back({T::INPUT, 3});
        }
        if (desc.bias.is_valid()) {
            args.push_back({T::INPUT, desc.decompression_zero_point.is_valid() ? 4U : 3U});
        }
        args.push_back({T::OUTPUT, 0});
        args.push_back({T::SCALAR, 0});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[cls = m_cls](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            const auto w = weights_of(params);
            const auto t = select_tile(w, cls);
            const size_t M = rows_of(params, w.N);
            auto& wgs = kd.params.workGroups;
            wgs.local = {t.ks * 16, 1, 1};
            wgs.global = {(static_cast<size_t>(w.N) + 15) / 16 * wgs.local[0], std::max<size_t>(1, (M + class_rows(cls) - 1) / class_rows(cls)), 1};
            kd.params.scalars.clear();
            scalar_desc s;
            s.t = scalar_desc::Types::UINT32;
            s.v.u32 = static_cast<uint32_t>(M);
            kd.params.scalars.push_back(s);
        }};
    }

private:
    GemvClass m_cls;
};

class FullyConnectedGemvImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::FullyConnectedGemvImpl)

    std::array<Stage::Ptr, gemv_classes> stages = {make_stage<FcGemvGenerator>(GemvClass::m1),
                                                   make_stage<FcGemvGenerator>(GemvClass::m2),
                                                   make_stage<FcGemvGenerator>(GemvClass::m4),
                                                   make_stage<FcGemvGenerator>(GemvClass::m8),
                                                   make_stage<FcGemvGenerator>(GemvClass::m16)};

    FullyConnectedGemvImpl() : PrimitiveImplOCL(std::string(fc_gemv_impl_name)) {}
    FullyConnectedGemvImpl(const program_node& node, const RuntimeParams& params) : FullyConnectedGemvImpl() {
        const size_t limit = max_rows(params);
        if (params.is_dynamic()) {
            // A shape-agnostic impl builds the classes up to the rows limit and picks one per execution.
            for (size_t i = 0; i < gemv_classes; ++i) {
                if (i == 0 || class_rows(static_cast<GemvClass>(i - 1)) < limit) {
                    add_stage(stages[i], params);
                }
            }
        } else {
            add_stage(stages[static_cast<size_t>(gemv_class(rows_of(params)))], params);
        }
        OPENVINO_ASSERT(!_order.empty(), "[GPU] fc gemv: no kernel generated for ", node.id());
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<FullyConnectedGemvImpl>(this);
    }

    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const kernel_impl_params& params) const override {
        if (!is_dynamic()) {
            return _order;
        }
        const auto cls = static_cast<size_t>(gemv_class(rows_of(params)));
        for (const auto i : _order) {
            if (_stages[i] == stages[cls].get()) {
                return {i};
            }
        }
        OPENVINO_THROW("[GPU] fc gemv: ", params.desc->id, " has no kernel for ", rows_of(params), " rows");
    }

    // x, weights, scale, [zero point], [bias]: get_arguments_desc() picks the ones the kernel reads. The dynamic quantization
    // outputs that follow are empty when it is skipped.
    [[nodiscard]] kernel_arguments_data get_arguments(const primitive_inst& instance) const override {
        const auto& fc = static_cast<const fully_connected_inst&>(instance);
        const auto& desc = *instance.get_impl_params()->typed_desc<fully_connected>();
        const size_t scale_idx = fc_gemv_scale_idx(desc);
        kernel_arguments_data args;
        args.inputs = {instance.input_memory_ptr(0), fc.weights_memory(), instance.dep_memory_ptr(scale_idx)};
        if (desc.decompression_zero_point.is_valid()) {
            args.inputs.push_back(instance.dep_memory_ptr(scale_idx + 1));
        }
        if (desc.bias.is_valid()) {
            args.inputs.push_back(fc.bias_memory());
        }
        args.outputs = {instance.output_memory_ptr(0)};
        return args;
    }
};

}  // namespace

bool FullyConnectedGemv::validate_impl(const program_node& node) const {
    assert(node.is_type<fully_connected>());
    const auto& fc_node = node.as<fully_connected>();
    const auto& prim = *fc_node.get_primitive();
    const auto& program = node.get_program();
    if (program.get_config().get_fc_gemv_max_rows() == 0) {
        FC_GEMV_REJECT(node, "disabled");
    }
    // The kernels need DPAS with SIMD16 sub-groups, which the architecture check guarantees; validated on the OpenCL and
    // Level Zero runtimes.
    const auto& engine = program.get_engine();
    const auto& info = engine.get_device_info();
    if (info.vendor_id != INTEL_VENDOR_ID || info.arch < gpu_arch::xe2 || !info.supports_immad ||
        (engine.runtime_type() != runtime_types::ocl && engine.runtime_type() != runtime_types::ze)) {
        FC_GEMV_REJECT(node, "device");
    }
    // The largest work-group: 32 sub-groups of 16 lanes splitting K, reduced through a 32 x 16 x 16 float array in SLM.
    if (info.max_work_group_size < 512 || info.max_local_mem_size < 32 * 1024) {
        FC_GEMV_REJECT(node, "work-group or local memory size");
    }
    if (!prim.compressed_weights || prim.weights_layout != ov::intel_gpu::op::FcWeightsLayout::NK || !prim.weights_transposed || prim.hadamard_block != 0 ||
        prim.decompression_zero_point_after_scale || !prim.decompression_scale.is_valid()) {
        FC_GEMV_REJECT(node, "weights compression");
    }
    if (!fc_node.get_fused_primitives().empty()) {
        FC_GEMV_REJECT(node, "fused primitives");
    }
    if (!fc_node.weights().is_type<data>()) {
        FC_GEMV_REJECT(node, "weights are not a constant");
    }
    if (activation_type(fc_node) != data_types::f16 || fc_node.get_input_layout(0).format != format::bfyx) {
        FC_GEMV_REJECT(node, "activations");
    }
    const auto& out = fc_node.get_output_layout(0);
    if (!one_of(out.data_type, {data_types::f16, data_types::f32}) || out.format != format::bfyx) {
        FC_GEMV_REJECT(node, "output");
    }

    const size_t scale_idx = fc_gemv_scale_idx(prim);
    std::optional<cldnn::layout> zp;
    if (prim.decompression_zero_point.is_valid()) {
        zp = fc_node.get_input_layout(scale_idx + 1);
    }
    const auto w = fc_gemv_weights(prim, fc_node.weights().get_output_layout(false), fc_node.get_input_layout(scale_idx), zp);
    if (!w.has_value()) {
        FC_GEMV_REJECT(node, "weights, scale or zero point layout");
    }
    // K of the activations may be dynamic in the graph (e.g. behind a reshape); support_shapes checks it per execution.
    const auto& in_ps = fc_node.get_input_layout(0).get_partial_shape();
    if (in_ps.rank().is_dynamic() || in_ps.size() < 2 || (in_ps[in_ps.size() - 1].is_static() && in_ps[in_ps.size() - 1].get_length() != w->K)) {
        FC_GEMV_REJECT(node, "activations are not [.., K]");
    }
    if (prim.bias.is_valid()) {
        const auto& bias = fc_node.get_input_layout(2);
        if (!one_of(bias.data_type, {data_types::f16, data_types::f32}) || bias.is_dynamic() || bias.data_padding ||
            static_cast<int64_t>(bias.count()) != w->N) {
            FC_GEMV_REJECT(node, "bias");
        }
    }
    return true;
}

bool FullyConnectedGemv::support_shapes(const RuntimeParams& params) const {
    const size_t limit = max_rows(params);
    const auto& in = params.get_input_layout(0);
    const auto& out = params.get_output_layout(0);
    if (limit == 0 || in.is_dynamic() || out.is_dynamic()) {
        return false;
    }
    // The dynamic quantization in front is skipped for few rows: its output is then the f16 input.
    if (in.data_type != data_types::f16 || in.data_padding || out.data_padding) {
        return false;
    }
    const auto& ps = out.get_partial_shape();
    const auto N = ps[ps.size() - 1].get_length();
    const size_t M = N > 0 ? out.count() / static_cast<size_t>(N) : 0;
    // [.., K] activations with the rows of the output
    const auto& in_ps = in.get_partial_shape();
    const auto K = params.get_input_layout(1).get_partial_shape()[1].get_length();
    return M >= 1 && M <= limit && in_ps[in_ps.size() - 1].get_length() == K && in.count() == M * static_cast<size_t>(K);
}

std::unique_ptr<primitive_impl> FullyConnectedGemv::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<fully_connected>());
    return std::make_unique<FullyConnectedGemvImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::FullyConnectedGemvImpl)
