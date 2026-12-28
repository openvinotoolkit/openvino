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

#include "activation_inst.h"
#include "common_utils/jitter.hpp"
#include "dynamic_quantize_inst.h"
#include "eltwise_inst.h"
#include "fully_connected_inst.h"
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "impls/ocl_v2/utils/fused_ops_jitter.hpp"
#include "impls/ocl_v2/utils/jitter.hpp"
#include "impls/ocl_v2/utils/kernel_generator.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "primitive_inst.h"
#include "quantize_inst.h"
#include "registry/registry.hpp"
#include "reorder_inst.h"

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

// Intel discrete GPUs of Xe2 or later with DPAS, on the OpenCL or Level Zero runtime.
bool fc_gemv_device(const cldnn::engine& engine) {
    const auto& info = engine.get_device_info();
    return info.vendor_id == INTEL_VENDOR_ID && info.dev_type == device_type::discrete_gpu && info.arch >= gpu_arch::xe2 && info.supports_immad &&
           (engine.runtime_type() == runtime_types::ocl || engine.runtime_type() == runtime_types::ze);
}

// A forced impl type (unit tests) skips validate(): the node goes to the first OCL manager of its shape type (TernOCL, which
// falls back to the next OCL FC manager, this one, for FCs it rejects). FCs the GEMV rejects, and FCs forced to another OCL
// kernel by name, are handed on to the next OCL FC manager (the stock OCL FC).
bool forced_to_other_kernel(const program_node& node) {
    const auto& forcing = node.get_program().get_config().get_force_implementations();
    const auto it = forcing.find(node.id());
    return it != forcing.end() && !it->second.kernel_name.empty() && it->second.kernel_name != fc_gemv_impl_name;
}

const ImplementationManager& next_ocl_manager(const ImplementationManager& self, shape_types shape_type) {
    const auto& impls = ov::intel_gpu::Registry<fully_connected>::get_implementations();
    auto it = std::find_if(impls.begin(), impls.end(), [&self](const auto& m) {
        return m->get_type_info() == self.get_type_info();
    });
    OPENVINO_ASSERT(it != impls.end(), "[GPU] fc gemv: the manager is not registered");
    for (++it; it != impls.end(); ++it) {
        if ((*it)->get_impl_type() == impl_types::ocl && ((*it)->get_shape_type() & shape_type) == shape_type) {
            return **it;
        }
    }
    OPENVINO_THROW("[GPU] fc gemv: no OCL FullyConnected implementation to fall back to");
}

// The zero point the kernels read (JIT ZP_MODE).
enum class FcGemvZp : uint8_t {
    none = 0,    // symmetric weights
    tensor = 1,  // laid out like the scales
    scalar = 2,  // decompression_zero_point_scalar, a JIT constant
    single = 3,  // a one-element tensor
};

// Element type of a zero point tensor (JIT ZP_KIND); u4 / i4 are packed like the weights.
enum class FcGemvZpType : uint8_t { u8 = 0, i8 = 1, u4 = 2, i4 = 3, f16 = 4 };

// Weights, scale and zero point of an FC the GEMV kernels can run, as validate_impl derives them.
struct FcGemvWeights {
    int64_t N = 0;
    int64_t K = 0;
    int64_t group_size = 0;  // K for per-channel scales
    int w_bits = 8;          // 8: u8 / i8, 4: u4 / i4 (two per byte, element 2i in the low nibble)
    bool w_signed = false;
    bool scale_f32 = false;
    FcGemvZp zp_mode = FcGemvZp::none;
    FcGemvZpType zp_type = FcGemvZpType::u8;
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

// A K segment must be a multiple of the step (32 * KU) and, for grouped scales, of the group; a step must hold whole groups
// or a part of one.
bool valid_tile(const GemvTile& t, const FcGemvWeights& w) {
    const auto K = static_cast<size_t>(w.K);
    const size_t step = 32 * t.ku;
    if (K % t.ks != 0 || (K / t.ks) % step != 0) {
        return false;
    }
    if (w.group_size == w.K) {
        return true;
    }
    const auto group = static_cast<size_t>(w.group_size);
    return (K / t.ks) % group == 0 && (group % step == 0 || step % group == 0);
}

// Tuned with cold weights and f16 activations on N x K = 256..248320 x 2048, 2048 x 4096 (checked in a model for
// K = 4096) and, for 4-bit weights, up to 14336 x 4096 / 4096 x 14336: a work-group reading a 16-row block of the
// weights with one 64 B piece of every row per sub-group keeps the most bytes in flight. 8-bit: very wide outputs do
// better with 128 B pieces, and 8+ rows of narrow outputs or of K >= 4096 with 64 B per load; 8+ rows of K >= 4096 also
// with fewer, longer segments. 4-bit: a 64 B piece (128 k) in one load for every number of rows.
GemvTile select_tile(const FcGemvWeights& w, GemvClass cls) {
    const auto K = static_cast<size_t>(w.K);
    GemvTile t{1, 1};
    if (w.w_bits == 4) {
        t = GemvTile{std::min<size_t>(32, std::max<size_t>(1, K / 128)), 4};
    } else {
        const bool many_rows = cls == GemvClass::m8 || cls == GemvClass::m16;
        t = GemvTile{std::min<size_t>(32, std::max<size_t>(1, K / 64)), 1};
        if (K >= 4096) {
            t = many_rows ? GemvTile{4, 2} : GemvTile{32, 2};
        } else if (many_rows && w.N <= 2048) {
            t.ku = 2;
        }
    }
    if (w.N >= 65536) {
        t.ks = std::min<size_t>(t.ks, 16);
    }
    // Shrink the split, then the step, until the segments fit the step and the groups (KS = KU = 1 always does: K and
    // the groups are multiples of 32).
    for (const size_t ks0 = t.ks; !valid_tile(t, w);) {
        if (t.ks > 1) {
            t.ks /= 2;
        } else {
            t.ku /= 2;
            t.ks = ks0;
        }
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

// An outer input of a fused primitive is indexed with the output coordinates: each of its dims must be 1 or the output's (a
// single element always lines up). Its dynamic dims are checked per execution by primitive_inst::is_valid_fusion.
bool lines_up_with_output(const cldnn::layout& in, const ov::PartialShape& out) {
    const auto& ps = in.get_partial_shape();
    if (in.format != format::bfyx || ps.rank().is_dynamic()) {
        return false;
    }
    if (in.is_static() && in.count() == 1) {
        return true;
    }
    if (ps.size() != out.size()) {
        return false;
    }
    for (size_t i = 0; i < ps.size(); ++i) {
        const bool fits = ps[i].is_dynamic() || ps[i].get_length() == 1 || (out[i].is_static() && out[i].get_length() == ps[i].get_length());
        if (!fits) {
            return false;
        }
    }
    return true;
}

// Fused primitives the epilogue runs through the fused ops jit: activations, eltwise sum / prod / sub / div, quantize, and a
// reorder of the precision only, on a 2D / 3D output, with outer inputs that line up with the output. No f32 constant
// inputs: for an FC with oneDNN impls, create_onednn_primitive_attributes() runs on every impl update and may fold a fused
// eltwise into such a buffer in place (program_node::try_optimize_post_ops), which the fused ops jit would apply again.
bool supported_fused_ops(const fully_connected_node& fc_node) {
    const auto& out = fc_node.get_output_layout(0).get_partial_shape();
    if (fc_node.has_fused_primitives() && out.size() > 3) {
        return false;
    }
    for (const auto& fd : fc_node.get_fused_primitives()) {
        if (fd.is_type<eltwise>()) {
            // the modes the fused ops jit generates code for (prepare_primitive_fusing fuses no others into an FC today)
            const auto mode = fd.typed_desc<eltwise>()->mode;
            if (!one_of(mode, {eltwise_mode::sum, eltwise_mode::prod, eltwise_mode::sub, eltwise_mode::div})) {
                return false;
            }
        } else if (!fd.is_type<activation>() && !fd.is_type<quantize>() && !fd.is_type<reorder>()) {
            return false;
        }
        for (const auto& in : fd.inputs) {
            if (in.m_type != FusedInputType::EXTERNAL) {
                continue;
            }
            const auto& l = fc_node.get_input_layout(in.m_idx);
            if (!lines_up_with_output(l, out) || (fc_node.get_dependency(in.m_idx).is_type<data>() && l.data_type == data_types::f32)) {
                return false;
            }
        }
    }
    return true;
}

// The zero point tensor types the kernels read.
std::optional<FcGemvZpType> zp_type_of(data_types dt) {
    switch (dt) {
    case data_types::u8:
        return FcGemvZpType::u8;
    case data_types::i8:
        return FcGemvZpType::i8;
    case data_types::u4:
        return FcGemvZpType::u4;
    case data_types::i4:
        return FcGemvZpType::i4;
    case data_types::f16:
        return FcGemvZpType::f16;
    default:
        return std::nullopt;
    }
}

// The weights / scale / zero point description if the kernels support them, nullopt otherwise. Scales and zero points must
// be physically [groups, N] (N innermost): per-channel [N, 1], [groups, N] in bfyx, or [N, groups] that
// prepare_quantization reordered to fbyx (not for packed 4-bit zero points). Groups are multiples of 32 along K. A scalar
// zero point (decompression_zero_point_scalar) is supported too.
std::optional<FcGemvWeights> fc_gemv_weights(const fully_connected& prim,
                                             const cldnn::layout& weights,
                                             const cldnn::layout& scale,
                                             const std::optional<cldnn::layout>& zero_point) {
    FcGemvWeights w;
    if (!one_of(weights.data_type, {data_types::u8, data_types::i8, data_types::u4, data_types::i4}) || weights.format != format::bfyx ||
        weights.data_padding || !weights_dims(weights, w.N, w.K)) {
        return std::nullopt;
    }
    w.w_bits = static_cast<int>(ov::element::Type(weights.data_type).bitwidth());
    w.w_signed = ov::element::Type(weights.data_type).is_signed();
    if (w.K % 32 != 0 || !one_of(scale.data_type, {data_types::f16, data_types::f32}) || scale.is_dynamic() || scale.count() == 0 ||
        scale.count() % static_cast<size_t>(w.N) != 0) {
        return std::nullopt;
    }
    w.scale_f32 = scale.data_type == data_types::f32;
    const auto G = static_cast<int64_t>(scale.count()) / w.N;
    if (w.K % G != 0) {
        return std::nullopt;
    }
    w.group_size = w.K / G;
    if (G != 1 && w.group_size % 32 != 0) {
        return std::nullopt;
    }
    if (!group_major(scale, prim.transpose_b_scale, w.N, G)) {
        return std::nullopt;
    }
    // A scalar zero point is decompression_zero_point_scalar, which the plugin also passes as a one-element tensor on
    // devices with DPAS (fc_has_scalar_zero_point); a one-element tensor without the scalar is read by the kernel.
    const bool scalar = prim.decompression_zero_point_scalar.has_value() && (!zero_point.has_value() || fc_has_scalar_zero_point(prim, *zero_point));
    // ZP_SCALAR is an integer JIT constant, and the f16 values the kernel derives from it (1024 + bias + zp, for 4-bit
    // weights also 1024 + 16 (bias + zp)) are exact for |zp| <= 512. Other scalars are read from the one-element tensor.
    const float zp_scalar = scalar ? prim.decompression_zero_point_scalar.value() : 0.0F;
    if (scalar && zp_scalar == std::floor(zp_scalar) && std::fabs(zp_scalar) <= 512.0F) {
        w.zp_mode = FcGemvZp::scalar;
        w.zp_scalar = zp_scalar;
    } else if (zero_point.has_value()) {
        const auto& zp = *zero_point;
        const auto type = zp_type_of(zp.data_type);
        if (!type.has_value() || zp.is_dynamic() || zp.data_padding) {
            return std::nullopt;
        }
        w.zp_type = *type;
        const bool packed = ov::element::Type(zp.data_type).bitwidth() == 4;
        if (zp.count() == 1) {
            w.zp_mode = FcGemvZp::single;
        } else if (static_cast<int64_t>(zp.count()) == G * w.N && group_major(zp, prim.transpose_b_zp, w.N, G) &&
                   // packed zero points only in their original order (a reorder to fbyx is not meant for 4-bit data)
                   (!packed || G == 1 || zp.format == format::bfyx)) {
            w.zp_mode = FcGemvZp::tensor;
        } else {
            return std::nullopt;
        }
    } else if (scalar) {
        return std::nullopt;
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
        jit.make("W_BITS", w.w_bits);
        jit.make("W_SIGNED", w.w_signed ? 1 : 0);
        jit.make("SCALE_F32", w.scale_f32 ? 1 : 0);
        jit.make("ZP_MODE", static_cast<int>(w.zp_mode));
        jit.make("ZP_KIND", static_cast<int>(w.zp_type));
        jit.make("ZP_SCALAR", static_cast<int>(std::lround(w.zp_scalar)));
        jit.make("HAS_BIAS", desc.bias.is_valid() ? 1 : 0);
        jit.make("BIAS_F32", desc.bias.is_valid() && params.get_input_layout(2).data_type == data_types::f32 ? 1 : 0);
        jit.make("KS", t.ks);
        jit.make("KU", t.ku);
        jit.make("MT", class_mt(m_cls));
        jit.make("MTILES", class_mtiles(m_cls));
        const auto& out = params.get_output_layout(0);
        if (params.has_fused_primitives()) {
            // The fused ops take the f32 result `s` of row m and column n at the output coordinates (ob, of, oy, ox) of
            // the [rows, N] / [B, F, N] output (FC_COORDS); dims of a dynamic output come from shape_info.
            jit.add(make_layout_jit_constants("OUTPUT", out, params.out_port_to_shape_info_offset.at(0)));
            jit.make("FC_OUT_RANK", out.get_partial_shape().size());
            const FusedOpsConfiguration conf{"", {"ob", "of", "oy", "ox"}, "s", data_types::f32};
            jit.add(make_fused_ops_jit_constants(params, {conf}));
        } else {
            jit.add(make_type_jit_constants("OUTPUT", out.data_type));
        }
        return jit;
    }

    // [shape info], x, w, scale, [zp], [bias], y, M, [fused op inputs]. get_arguments() passes x, w, scale, then the zero point
    // and the bias when the FC has them; the kernel reads the zero point as a tensor only (not the scalar, a JIT constant).
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using T = ArgumentDescriptor::Types;
        const auto& desc = *params.typed_desc<fully_connected>();
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({T::SHAPE_INFO, 0});
        }
        args.push_back({T::INPUT, 0});
        args.push_back({T::INPUT, 1});
        args.push_back({T::INPUT, 2});
        const auto zp_mode = weights_of(params).zp_mode;
        if (zp_mode == FcGemvZp::tensor || zp_mode == FcGemvZp::single) {
            args.push_back({T::INPUT, 3});
        }
        if (desc.bias.is_valid()) {
            args.push_back({T::INPUT, desc.decompression_zero_point.is_valid() ? 4U : 3U});
        }
        args.push_back({T::OUTPUT, 0});
        args.push_back({T::SCALAR, 0});
        add_fused_ops_arguments(args, params);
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
    // outputs that follow are empty when it is skipped. Then the inputs of the fused primitives and the shape info.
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
        for (size_t i = 0; i < instance.get_fused_mem_count(); ++i) {
            args.fused_op_inputs.push_back(instance.fused_memory(i));
        }
        args.shape_info = instance.shape_info_memory_ptr();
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
    // The kernels need DPAS with SIMD16 sub-groups (Xe2 and later) and are tuned for the memory bandwidth of discrete GPUs;
    // validated on the OpenCL and Level Zero runtimes.
    const auto& engine = program.get_engine();
    if (!fc_gemv_device(engine)) {
        FC_GEMV_REJECT(node, "device");
    }
    // The largest work-group: 32 sub-groups of 16 lanes splitting K, reduced through a 32 x 16 x 16 float array in SLM.
    const auto& info = engine.get_device_info();
    if (info.max_work_group_size < 512 || info.max_local_mem_size < 32 * 1024) {
        FC_GEMV_REJECT(node, "work-group or local memory size");
    }
    if (!prim.compressed_weights || prim.weights_layout != ov::intel_gpu::op::FcWeightsLayout::NK || !prim.weights_transposed || prim.hadamard_block != 0 ||
        prim.decompression_zero_point_after_scale || !prim.decompression_scale.is_valid()) {
        FC_GEMV_REJECT(node, "weights compression");
    }
    if (!supported_fused_ops(fc_node)) {
        FC_GEMV_REJECT(node, "fused primitives");
    }
    if (!fc_node.weights().is_type<data>()) {
        FC_GEMV_REJECT(node, "weights are not a constant");
    }
    if (activation_type(fc_node) != data_types::f16 || fc_node.get_input_layout(0).format != format::bfyx) {
        FC_GEMV_REJECT(node, "activations");
    }
    // f16 / f32, or what the fused primitives make of it (e.g. a quantize to i8 / u8)
    const auto& out = fc_node.get_output_layout(0);
    const bool float_out = one_of(out.data_type, {data_types::f16, data_types::f32});
    const bool quantized_out = fc_node.has_fused_primitives() && one_of(out.data_type, {data_types::i8, data_types::u8});
    if (!float_out && !quantized_out) {
        FC_GEMV_REJECT(node, "output");
    }
    if (out.format != format::bfyx || out.get_partial_shape().rank().is_dynamic() || out.get_partial_shape().size() > 4) {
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
    if (forced_to_other_kernel(node) || !validate_impl(node)) {
        return next_ocl_manager(*this, get_shape_type(node)).create_impl(node, params);
    }
    return std::make_unique<FullyConnectedGemvImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::FullyConnectedGemvImpl)
