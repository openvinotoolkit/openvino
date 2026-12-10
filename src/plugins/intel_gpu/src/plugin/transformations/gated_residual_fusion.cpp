// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gated_residual_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compressed_weights_pattern.hpp"
#include "intel_gpu/op/gated_residual.hpp"
#include "intel_gpu/primitives/gated_residual_caps.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/rms.hpp"

namespace ov::intel_gpu {

namespace {

namespace caps = cldnn::gated_residual_caps;

/// Compressed-weight checkpoints store scalars as `Convert(f16-Constant)`; peel the Convert to find the underlying constant.
ov::Output<ov::Node> resolve_constant_source(ov::Output<ov::Node> out) {
    while (auto convert = ov::as_type_ptr<ov::op::v0::Convert>(out.get_node_shared_ptr())) {
        out = convert->input_value(0);
    }
    return out;
}

/// Reads a constant that must hold exactly one value.
bool get_scalar_f32(const ov::Output<ov::Node>& out, float& value) {
    auto c = ov::as_type_ptr<ov::op::v0::Constant>(resolve_constant_source(out).get_node_shared_ptr());
    if (!c) {
        return false;
    }
    const auto v = c->cast_vector<float>();
    if (v.size() != 1) {
        return false;
    }
    value = v[0];
    return true;
}

bool close(float a, float b) {
    return std::fabs(a - b) <= 1e-5F * std::max(1.0F, std::fabs(b));
}

bool get_i64_vector(const ov::Output<ov::Node>& out, std::vector<int64_t>& value) {
    auto c = ov::as_type_ptr<ov::op::v0::Constant>(resolve_constant_source(out).get_node_shared_ptr());
    if (!c) {
        return false;
    }
    value = c->cast_vector<int64_t>();
    return true;
}

/// Reshapes a constant-like output to a flat [count] tensor when it is not already flat.
ov::Output<ov::Node> flatten_to(const ov::Output<ov::Node>& src, size_t count, ov::NodeVector& new_ops) {
    const auto& ps = src.get_partial_shape();
    if (ps.is_static() && ps.size() == 1 && static_cast<size_t>(ps[0].get_length()) == count) {
        return src;
    }
    auto target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {static_cast<int64_t>(count)});
    auto reshape = std::make_shared<ov::op::v1::Reshape>(src, target, false);
    new_ops.push_back(target);
    new_ops.push_back(reshape);
    return reshape->output(0);
}

/// The kernels always read a gain; a normalization whose gain of ones was folded away gets an explicit one.
ov::Output<ov::Node> make_unit_gain(size_t count, ov::NodeVector& new_ops) {
    auto gain = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{count}, std::vector<ov::float16>(count, ov::float16(1.0F)));
    new_ops.push_back(gain);
    return gain->output(0);
}

bool has_element_count(const ov::PartialShape& ps, size_t count) {
    return ps.is_static() && ov::shape_size(ps.to_shape()) == count;
}

/// A [*, C, 1] view of the write gate with a static C. Matching-time predicate (not just a callback check) so that the
/// commutative Multiply binds the gate and Y views the right way round instead of accepting the first swapped binding.
bool is_gate_view(const ov::Output<ov::Node>& out) {
    const auto& ps = out.get_partial_shape();
    return ps.rank().is_static() && ps.size() >= 2 && ps[ps.size() - 1].is_static() && ps[ps.size() - 1].get_length() == 1 && ps[ps.size() - 2].is_static();
}

/// A [*, 1, D] view of the sub-layer output with a static D.
bool is_y_view(const ov::Output<ov::Node>& out) {
    const auto& ps = out.get_partial_shape();
    return ps.rank().is_static() && ps.size() >= 2 && ps[ps.size() - 2].is_static() && ps[ps.size() - 2].get_length() == 1 && ps[ps.size() - 1].is_static();
}

/// MatMul with the weights stored as [out, in] (transpose_b), as the kernels read them.
bool is_weight_matmul(const ov::Output<ov::Node>& out) {
    const auto mm = ov::as_type_ptr<ov::op::v0::MatMul>(out.get_node_shared_ptr());
    return mm && !mm->get_transpose_a() && mm->get_transpose_b();
}

/// `ps` has the rank of `ref` and equal static or both dynamic leading dimensions. A static 1 against a dynamic dimension may be a
/// broadcast, which the row-wise WRITE kernel does not model.
bool has_same_leading_dims(const ov::PartialShape& ps, const ov::PartialShape& ref) {
    if (ps.rank().is_dynamic() || ref.rank().is_dynamic() || ps.size() != ref.size()) {
        return false;
    }
    for (size_t i = 0; i + 1 < ps.size(); ++i) {
        const bool both_static = ps[i].is_static() && ref[i].is_static();
        if (both_static ? ps[i] != ref[i] : (ps[i].is_static() || ref[i].is_static())) {
            return false;
        }
    }
    return true;
}

/// Shape of the [*, D] (or [*, C]) input the WRITE kernel reads for a broadcast view [*, 1, D] (or [*, C, 1]): the source if it has
/// the residual's rank, else the view without its singleton axis. Ranks of `src` and `residual_ps` must be static.
ov::PartialShape write_source_shape(const ov::Output<ov::Node>& src,
                                    const ov::Output<ov::Node>& view,
                                    int64_t singleton_axis,
                                    const ov::PartialShape& residual_ps) {
    const auto& src_ps = src.get_partial_shape();
    if (src_ps.size() == residual_ps.size()) {
        return src_ps;
    }
    std::vector<ov::Dimension> dims(view.get_partial_shape().begin(), view.get_partial_shape().end());
    dims.erase(dims.begin() + (static_cast<std::ptrdiff_t>(dims.size()) + singleton_axis));
    return ov::PartialShape(dims);
}

/// The input described by write_source_shape(): the source itself, or a Squeeze of the view (the same rows).
ov::Output<ov::Node> write_source(const ov::Output<ov::Node>& src,
                                  const ov::Output<ov::Node>& view,
                                  int64_t singleton_axis,
                                  const ov::PartialShape& residual_ps) {
    if (src.get_partial_shape().size() == residual_ps.size()) {
        return src;
    }
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {singleton_axis});
    auto squeeze = std::make_shared<ov::op::v0::Squeeze>(view, axis);
    squeeze->set_friendly_name(view.get_node()->get_friendly_name() + "/gr_write_source");
    ov::copy_runtime_info(view.get_node_shared_ptr(), squeeze);
    return squeeze;
}

/// The kernels are f16-only; fusing an f32 (or other) subgraph would produce a node with
/// no available GPU implementation at all, turning a working decomposed graph into a hard
/// compile failure.
bool is_f16(const ov::Output<ov::Node>& out) {
    return out.get_element_type() == ov::element::f16;
}

/// The input of a binary node that is not `x`, when `x` is one of its two inputs.
std::optional<ov::Output<ov::Node>> other_operand(const std::shared_ptr<ov::Node>& node, const ov::Output<ov::Node>& x) {
    if (node->input_value(0) == x) {
        return node->input_value(1);
    }
    if (node->input_value(1) == x) {
        return node->input_value(0);
    }
    return std::nullopt;
}

/// Reads the [..., C, D] branch split from a Reshape's inferred output shape, so rank-4
/// [B, L, C, D] splits and ShapeOf-built (non-Constant) targets of dynamic models qualify.
bool get_branch_split(const ov::Output<ov::Node>& split, size_t& C, size_t& D) {
    const auto& ps = split.get_partial_shape();
    if (ps.rank().is_dynamic() || ps.size() < 3 || ps[ps.size() - 2].is_dynamic() || ps[ps.size() - 1].is_dynamic()) {
        return false;
    }
    C = static_cast<size_t>(ps[ps.size() - 2].get_length());
    D = static_cast<size_t>(ps[ps.size() - 1].get_length());
    return true;
}

/// A W_down / W_up decompression subgraph (NNCF INT4 / INT8, symmetric or asymmetric) split into its parts: the weights as [N, K]
/// and the scale / zero point in the layout of the GatedResidual operation.
struct CompressedWeight {
    ov::Output<ov::Node> weights;  // Constant i4/u4/i8/u8 [N, K], K contiguous (a metadata-only reshape of the checkpoint constant)
    ov::Output<ov::Node> scale;    // Constant f16 [N, G]
    ov::Output<ov::Node> zp;       // Constant of the weight type (4-bit packed) [N, G]; empty without zero points
    ov::element::Type type;        // weight element type
    size_t bits = 0;               // 4 or 8
    size_t groups = 0;             // group count G (scale / zp columns), the group size is K / G

    bool has_zp() const {
        return zp.get_node() != nullptr;
    }
};

/// Parses `w` as Constant(i4/u4/i8/u8) -> Convert [-> Subtract(zp)] -> Multiply(scale) [-> Reshape] of an [N, K] weight. Anything
/// else returns nullopt and the caller keeps feeding the decompressed f16 tensor (then a plain f16 GatedResidual).
/// A scalar zero point of 0, or of 2^(bits - 1) on unsigned weights (older NNCF symmetric u4 / u8), is the symmetric form: the
/// latter is converted to the equivalent signed weights without zero point by flipping the sign bit of every element.
/// Rejected: transposed [K, N] weights, an extra scale multiply, non-Constant weights / scale / zp, a scalar scale, other scalar
/// zero points and group sizes that caps::is_group_size_supported() refuses.
std::optional<CompressedWeight> match_compressed_weight(const ov::Output<ov::Node>& w, size_t N, size_t K) {
    using namespace ov::pass::pattern;
    FC_COMPRESSED_WEIGHT_PATTERN
    ov::pass::pattern::Matcher matcher(compressed_weights_input_m);
    if (!matcher.match(w)) {
        return std::nullopt;
    }
    const auto& pm = matcher.get_pattern_value_map();
    bool has_zp = pm.count(sub_const_m) != 0;
    if (pm.count(transpose_m) != 0 || pm.count(mul2_m) != 0 || pm.count(weights_const_m) == 0 || pm.count(mul_const_m) == 0) {
        return std::nullopt;
    }
    auto weights = ov::as_type_ptr<ov::op::v0::Constant>(pm.at(weights_const_m).get_node_shared_ptr());
    auto zp = has_zp ? ov::as_type_ptr<ov::op::v0::Constant>(pm.at(sub_const_m).get_node_shared_ptr()) : nullptr;
    auto scale = ov::as_type_ptr<ov::op::v0::Constant>(pm.at(mul_const_m).get_node_shared_ptr());
    if (!weights || !scale || (has_zp && !zp)) {
        return std::nullopt;
    }
    auto wt = weights->get_element_type();
    if (!op::GatedResidual::is_compressed_weight_type(wt)) {
        return std::nullopt;
    }
    if (has_zp && !op::GatedResidual::is_compressed_weight_type(zp->get_element_type())) {
        return std::nullopt;
    }
    const size_t bits = wt.bitwidth();
    bool flip_to_signed = false;
    if (has_zp && ov::shape_size(zp->get_shape()) == 1) {
        const int32_t v = zp->cast_vector<int32_t>()[0];
        flip_to_signed = !wt.is_signed() && v == (1 << (bits - 1));
        if (v == 0 || flip_to_signed) {
            has_zp = false;
        }
    }
    const auto& ws = weights->get_shape();
    const auto& ss = scale->get_shape();
    size_t G = 0;
    if (ws.size() == 3) {
        G = ws[1];
        if (ws[0] != N || G == 0 || ws[2] * G != K || ss != ov::Shape{N, G, 1}) {
            return std::nullopt;
        }
    } else if (ws.size() == 2) {
        G = 1;
        if (ws[0] != N || ws[1] != K || ss != ov::Shape{N, 1}) {
            return std::nullopt;
        }
    } else {
        return std::nullopt;
    }
    if ((has_zp && zp->get_shape() != ss) || !caps::is_group_size_supported(K, caps::derive_group_size(K, G))) {
        return std::nullopt;
    }

    // scale / zp stay [N, G] as in the checkpoint (the operation layout); ConvertGatedResidualScaleLayout turns them into the
    // kernels' [G, N] later. The zero point must be representable in the weight type.
    const auto scale_ng_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{N, G}, scale->cast_vector<ov::float16>());
    ov::Output<ov::Node> zp_ng_const;
    if (has_zp) {
        const int32_t zp_min = wt.is_signed() ? -(1 << (bits - 1)) : 0;
        const int32_t zp_max = wt.is_signed() ? (1 << (bits - 1)) - 1 : (1 << bits) - 1;
        const auto zp_ng = zp->cast_vector<int32_t>();
        for (const int32_t v : zp_ng) {
            if (v < zp_min || v > zp_max) {
                return std::nullopt;
            }
        }
        zp_ng_const = ov::op::v0::Constant::create(wt, ov::Shape{N, G}, zp_ng)->output(0);
    }

    std::shared_ptr<ov::op::v0::Constant> weights_2d;
    if (flip_to_signed) {
        // q - 2^(bits - 1) is the sign-bit flip of every element, so the weights keep their bytes up to that bit
        const auto* src = static_cast<const uint8_t*>(weights->get_data_ptr());
        std::vector<uint8_t> flipped(weights->get_byte_size());
        const uint8_t mask = bits == 4 ? 0x88 : 0x80;
        for (size_t i = 0; i < flipped.size(); ++i) {
            flipped[i] = src[i] ^ mask;
        }
        wt = bits == 4 ? ov::element::i4 : ov::element::i8;
        // No weightless cache attribute: the flipped bytes differ from the ones in the weights file.
        weights_2d = std::make_shared<ov::op::v0::Constant>(wt, ov::Shape{N, K}, flipped.data());
    } else {
        weights_2d = std::make_shared<ov::op::v0::Constant>(*weights, ov::Shape{N, K});
        ov::copy_weightless_cache_attr(weights, weights_2d);
    }
    CompressedWeight result;
    result.weights = weights_2d->output(0);
    result.scale = scale_ng_const->output(0);
    result.zp = zp_ng_const;
    result.type = wt;
    result.bits = bits;
    result.groups = G;
    return result;
}

/// The write-gate branch that hangs off the same Rbar as the READ: S = 2 * sigmoid(MatMul(Rbar, W_inject, transpose_b) / C).
struct WriteGateBranch {
    ov::Output<ov::Node> w_inject;  // [C, C*D] with the 1/C scale taken out of the weights
    ov::Output<ov::Node> gate;      // S, [.., C]
    ov::NodeVector nodes;           // the matched MatMul / scale / Sigmoid / Multiply(2)
};

/// Finds the write-gate branch among the consumers of `rbar`. Every node of the chain except the last must have a single
/// consumer, otherwise removing the chain would change what other nodes see. The 1/C scale is either an explicit
/// Multiply(1/C) / Divide(C) after the MatMul or folded into W_inject.
std::optional<WriteGateBranch> match_write_gate_branch(const ov::Output<ov::Node>& rbar, const std::shared_ptr<ov::Node>& read_matmul, size_t C, size_t D) {
    const float inv_c = 1.0F / static_cast<float>(C);
    auto single_consumer = [](const ov::Output<ov::Node>& out) -> std::shared_ptr<ov::Node> {
        const auto targets = out.get_target_inputs();
        return targets.size() == 1 ? targets.begin()->get_node()->shared_from_this() : nullptr;
    };

    for (const auto& target : rbar.get_target_inputs()) {
        auto mm = ov::as_type_ptr<ov::op::v0::MatMul>(target.get_node()->shared_from_this());
        if (!mm || mm == read_matmul || target.get_index() != 0 || !is_weight_matmul(mm->output(0))) {
            continue;
        }
        const auto& w_ps = mm->input_value(1).get_partial_shape();
        if (w_ps.is_dynamic() || w_ps.size() != 2 || static_cast<size_t>(w_ps[0].get_length()) != C || static_cast<size_t>(w_ps[1].get_length()) != C * D) {
            continue;
        }

        WriteGateBranch branch;
        branch.w_inject = mm->input_value(1);
        branch.nodes.push_back(mm);
        ov::Output<ov::Node> x = mm->output(0);
        auto next = single_consumer(x);
        if (!next) {
            continue;
        }

        float scale = 0.0F;
        bool scaled = false;
        if (auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(next)) {
            const auto other = other_operand(mul, x);
            scaled = other && get_scalar_f32(*other, scale) && close(scale, inv_c);
        } else if (auto div = ov::as_type_ptr<ov::op::v1::Divide>(next)) {
            scaled = div->input_value(0) == x && get_scalar_f32(div->input_value(1), scale) && close(scale, static_cast<float>(C));
        }
        if (scaled) {
            branch.nodes.push_back(next);
            x = next->output(0);
            next = single_consumer(x);
        } else if (auto folded = ov::as_type_ptr<ov::op::v1::Multiply>(branch.w_inject.get_node_shared_ptr())) {
            for (size_t i = 0; i < 2 && !scaled; ++i) {
                if (get_scalar_f32(folded->input_value(1 - i), scale) && close(scale, inv_c)) {
                    branch.w_inject = folded->input_value(i);
                    scaled = true;
                }
            }
        }
        if (!scaled || !next) {
            continue;
        }

        auto sigmoid = ov::as_type_ptr<ov::op::v0::Sigmoid>(next);
        if (!sigmoid) {
            continue;
        }
        branch.nodes.push_back(sigmoid);
        x = sigmoid->output(0);
        auto times_two = ov::as_type_ptr<ov::op::v1::Multiply>(single_consumer(x));
        if (!times_two) {
            continue;
        }
        float two = 0.0F;
        const auto other = other_operand(times_two, x);
        if (!other || !get_scalar_f32(*other, two) || !close(two, 2.0F)) {
            continue;
        }
        branch.nodes.push_back(times_two);
        branch.gate = times_two->output(0);
        return branch;
    }
    return std::nullopt;
}

}  // namespace

// ===========================================================================
// GR READ / MIX
// ===========================================================================
GatedResidualReadFusion::GatedResidualReadFusion(bool systolic) {
    using namespace ov::pass;
    using namespace ov::pass::pattern;

    auto residual = any_input();
    auto residual_3d = wrap_type<ov::op::v1::Reshape>({residual, any_input()});

    // normalization: a fused RMS op, or the decomposed RMSNorm form
    // (Power -> ReduceMean -> Add(eps) -> Sqrt -> Divide -> Multiply) that some
    // checkpoints still export the gain as a separate `1 + w` fold on top of.
    auto norm_fused = wrap_type<ov::op::internal::RMS>({residual_3d, any_input()});
    auto rbar_fused = wrap_type<ov::op::v1::Reshape>({norm_fused, any_input()});

    auto sq = wrap_type<ov::op::v1::Power>({residual_3d, any_input()});
    auto mean = wrap_type<ov::op::v1::ReduceMean>({sq, any_input()});
    auto biased = wrap_type<ov::op::v1::Add>({mean, any_input()});
    auto rms_val = wrap_type<ov::op::v0::Sqrt>({biased});
    // 1 / sqrt(.): Divide(1, sqrt) as exported, or Power(sqrt, -1) once Divide has been converted.
    auto inv_rms_div = wrap_type<ov::op::v1::Divide>({any_input(), rms_val});
    auto inv_rms_pow = wrap_type<ov::op::v1::Power>({rms_val, any_input()});
    auto inv_rms = inv_rms_div | inv_rms_pow;
    auto normalized = wrap_type<ov::op::v1::Multiply>({residual_3d, inv_rms});
    auto normalized_flat = wrap_type<ov::op::v1::Reshape>({normalized, any_input()});
    // The gain is whatever multiplies the flattened normalized value: an explicit `1 + w` Add
    // or, once constants are folded, a plain Constant. Its size is verified in the callback.
    auto decomposed_gain = any_input();
    auto rbar_decomposed = wrap_type<ov::op::v1::Multiply>({normalized_flat, decomposed_gain});

    // RMSFusion (earlier in the GPU pipeline) turns the gain-less normalization into a
    // single-input RMS; the `1 + w` gain is then applied after the flattening Reshape.
    auto norm_nogamma = wrap_type<ov::op::internal::RMS>({residual_3d});
    auto nogamma_flat = wrap_type<ov::op::v1::Reshape>({norm_nogamma, any_input()});
    auto gain_nogamma = any_input();
    auto rbar_nogamma = wrap_type<ov::op::v1::Multiply>({nogamma_flat, gain_nogamma});

    // A gain of ones is folded away by the exporter, so the flattened normalization feeds the GEMM directly.
    auto rbar = rbar_fused | rbar_decomposed | rbar_nogamma | nogamma_flat | normalized_flat;

    auto low = wrap_type<ov::op::v0::MatMul>({rbar, any_input()}, is_weight_matmul);
    // The 1/C scale sits after the down projection as exported, or on W_down itself once an
    // earlier pass has pushed the scalar into the weights; the callback proves either form.
    auto low_scaled = optional<ov::op::v1::Multiply>({low, any_input()});
    auto activation = wrap_type<ov::op::v4::Swish>({low_scaled});
    auto up = wrap_type<ov::op::v0::MatMul>({activation, any_input()}, is_weight_matmul);
    auto read_gate = wrap_type<ov::op::v0::Sigmoid>({up});

    // Canonical form: both flat, reshaped to [*, C, D] only afterwards.
    auto weighted = wrap_type<ov::op::v1::Multiply>({read_gate, rbar});

    // branch reduction: ReduceSum + an explicit 1/C Multiply (root), or a
    // ReduceMean that already folds the 1/C scaling into the reduction itself. In the
    // ReduceMean form both operands are reshaped to [*, C, D] *before* multiplying.
    auto weighted_3d = wrap_type<ov::op::v1::Reshape>({weighted, any_input()});
    auto reduced_sum = wrap_type<ov::op::v1::ReduceSum>({weighted_3d, any_input()});
    // The kernels are f16-only, see is_f16().
    auto mixed = wrap_type<ov::op::v1::Multiply>({reduced_sum, any_input()}, type_matches(ov::element::f16));

    auto gate_split = wrap_type<ov::op::v1::Reshape>({read_gate, any_input()});
    auto rbar_split = wrap_type<ov::op::v1::Reshape>({rbar, any_input()});
    auto weighted_split = wrap_type<ov::op::v1::Multiply>({gate_split, rbar_split});
    auto reduced_mean = wrap_type<ov::op::v1::ReduceMean>({weighted_split, any_input()}, type_matches(ov::element::f16));

    auto root_pattern = mixed | reduced_mean;

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        auto root = m.get_match_root();
        if (transformation_callback(root)) {
            return false;
        }

        const bool is_fused_norm = pm.count(norm_fused) > 0;
        const bool is_nogamma_norm = pm.count(norm_nogamma) > 0;
        const bool is_decomposed_norm = pm.count(normalized_flat) > 0;
        if (!is_fused_norm && !is_decomposed_norm && !is_nogamma_norm) {
            return false;
        }
        const bool root_is_mixed = pm.count(mixed) > 0;

        auto residual_out = pm.at(residual);
        auto low_mm = ov::as_type_ptr<ov::op::v0::MatMul>(pm.at(low).get_node_shared_ptr());
        auto up_mm = ov::as_type_ptr<ov::op::v0::MatMul>(pm.at(up).get_node_shared_ptr());
        if (!low_mm || !up_mm) {
            return false;
        }

        // branch geometry must be static and provable
        size_t C = 0;
        size_t D = 0;
        if (!get_branch_split(pm.at(residual_3d), C, D)) {
            // The paged attention transformation leaves the first residual without a static width, so the split has no
            // static C either; W_down [L, C*D] proves it.
            const auto& split_ps = pm.at(residual_3d).get_partial_shape();
            const auto& w_down_shape = low_mm->get_input_partial_shape(1);
            if (split_ps.rank().is_dynamic() || split_ps.size() < 3 || split_ps[split_ps.size() - 1].is_dynamic() || w_down_shape.rank().is_dynamic() ||
                w_down_shape.size() != 2 || w_down_shape[1].is_dynamic()) {
                return false;
            }
            D = static_cast<size_t>(split_ps[split_ps.size() - 1].get_length());
            if (D == 0 || static_cast<size_t>(w_down_shape[1].get_length()) % D != 0) {
                return false;
            }
            C = static_cast<size_t>(w_down_shape[1].get_length()) / D;
        }
        if (C != caps::supported_hc_count || D == 0) {
            return false;
        }

        const auto& residual_ps = residual_out.get_partial_shape();
        if (residual_ps.rank().is_dynamic() || !residual_ps[residual_ps.size() - 1].compatible(static_cast<int64_t>(C * D))) {
            return false;
        }

        // the reduction must run over the branch axis
        auto reduce_node = root_is_mixed ? pm.at(reduced_sum).get_node_shared_ptr() : root;
        std::vector<int64_t> reduce_axes;
        if (!get_i64_vector(reduce_node->input_value(1), reduce_axes) || reduce_axes.size() != 1) {
            return false;
        }
        const auto& reduce_ps = reduce_node->input_value(0).get_partial_shape();
        if (reduce_ps.rank().is_dynamic()) {
            return false;
        }
        const auto reduce_input_rank = static_cast<int64_t>(reduce_ps.size());
        const int64_t branch_axis = reduce_axes[0] < 0 ? reduce_axes[0] + reduce_input_rank : reduce_axes[0];
        if (branch_axis != reduce_input_rank - 2) {
            return false;
        }

        // both 1/C scalings are model semantics; the branch-mix one is either an
        // explicit Multiply (ReduceSum form) or implicit in a ReduceMean (root).
        const float inv_c = 1.0F / static_cast<float>(C);
        // The kernel applies 1/C itself, so it needs the unscaled W_down.
        auto w_down = low_mm->input_value(1);
        if (pm.count(low_scaled) != 0) {
            float low_scale = 0.0F;
            const auto scale = other_operand(pm.at(low_scaled).get_node_shared_ptr(), pm.at(low));
            if (!scale || !get_scalar_f32(*scale, low_scale) || !close(low_scale, inv_c)) {
                return false;
            }
        } else {
            auto scaled_weight = ov::as_type_ptr<ov::op::v1::Multiply>(w_down.get_node_shared_ptr());
            bool unscaled = false;
            for (size_t i = 0; scaled_weight && i < 2 && !unscaled; ++i) {
                float weight_scale = 0.0F;
                if (get_scalar_f32(scaled_weight->input_value(1 - i), weight_scale) && close(weight_scale, inv_c)) {
                    w_down = scaled_weight->input_value(i);
                    unscaled = true;
                }
            }
            if (!unscaled) {
                return false;
            }
        }
        if (root_is_mixed) {
            float mix_scale = 0.0F;
            const auto scale = other_operand(root, pm.at(reduced_sum));
            if (!scale || !get_scalar_f32(*scale, mix_scale) || !close(mix_scale, inv_c)) {
                return false;
            }
        }

        const auto w_up = up_mm->input_value(1);
        const auto& w_down_ps = w_down.get_partial_shape();
        const auto& w_up_ps = w_up.get_partial_shape();
        if (w_down_ps.is_dynamic() || w_up_ps.is_dynamic() || w_down_ps.size() != 2 || w_up_ps.size() != 2) {
            return false;
        }
        const auto L = static_cast<size_t>(w_down_ps[0].get_length());
        if (static_cast<size_t>(w_down_ps[1].get_length()) != C * D || static_cast<size_t>(w_up_ps[0].get_length()) != C * D ||
            static_cast<size_t>(w_up_ps[1].get_length()) != L) {
            return false;
        }
        if (!caps::is_geometry_supported(op::GatedResidual::Mode::READ, C, D, L, systolic)) {
            return false;
        }

        // i4 / u4 and i8 / u8 weights with a supported group size, with or without zero points, are fed to the kernels as they are;
        // W_down and W_up must be compressed the same way, otherwise the decompressed f16 tensors are used.
        ov::OutputVector weight_inputs = {w_down, w_up};
        std::optional<CompressedWeight> compressed_down;
        const auto cd = match_compressed_weight(w_down, L, C * D);
        const auto cu = match_compressed_weight(w_up, C * D, L);
        if (cd && cu && cd->type == cu->type && cd->has_zp() == cu->has_zp() && caps::is_matrix_compression_supported(cd->bits, L, C * D, cd->groups) &&
            caps::is_matrix_compression_supported(cu->bits, C * D, L, cu->groups)) {
            weight_inputs = {cd->weights, cu->weights, cd->scale, cu->scale};
            if (cd->has_zp()) {
                weight_inputs.push_back(cd->zp);
                weight_inputs.push_back(cu->zp);
            }
            compressed_down = cd;
        }

        ov::NodeVector new_ops;
        ov::Output<ov::Node> gain_flat;
        float epsilon = 0.0F;

        if (is_fused_norm) {
            auto rms_node = ov::as_type_ptr<ov::op::internal::RMS>(pm.at(norm_fused).get_node_shared_ptr());
            if (!rms_node) {
                return false;
            }
            // the grouped norm must be per branch (gain width C*D or D)
            const auto gain = rms_node->input_value(1);
            if (!has_element_count(gain.get_partial_shape(), C * D)) {
                // A [D]-wide gain would be a valid branch-shared gain, but the kernels
                // expects the expanded [C*D] form; leave such graphs untouched.
                return false;
            }
            gain_flat = flatten_to(gain, C * D, new_ops);
            epsilon = static_cast<float>(rms_node->get_epsilon());
        } else if (is_nogamma_norm) {
            auto rms_node = ov::as_type_ptr<ov::op::internal::RMS>(pm.at(norm_nogamma).get_node_shared_ptr());
            if (!rms_node) {
                return false;
            }
            if (pm.count(gain_nogamma) > 0) {
                const auto gain = pm.at(gain_nogamma);
                if (!has_element_count(gain.get_partial_shape(), C * D)) {
                    return false;
                }
                gain_flat = flatten_to(gain, C * D, new_ops);
            } else {
                gain_flat = make_unit_gain(C * D, new_ops);
            }
            epsilon = static_cast<float>(rms_node->get_epsilon());
        } else {
            // Decomposed RMSNorm: Power(2) -> ReduceMean -> Add(eps) -> Sqrt -> Divide(1,.) -> Multiply.
            // The mean must be the per-branch mean over the last (D) axis with keep_dims, otherwise
            // the grouped norm is not what the fused kernel computes.
            auto mean_node = ov::as_type_ptr<ov::op::v1::ReduceMean>(pm.at(mean).get_node_shared_ptr());
            std::vector<int64_t> mean_axes;
            const auto& sq_ps = pm.at(sq).get_partial_shape();
            if (sq_ps.rank().is_dynamic()) {
                return false;
            }
            const auto sq_rank = static_cast<int64_t>(sq_ps.size());
            if (!mean_node || !mean_node->get_keep_dims() || !get_i64_vector(mean_node->input_value(1), mean_axes) || mean_axes.size() != 1 ||
                (mean_axes[0] != -1 && mean_axes[0] != sq_rank - 1)) {
                return false;
            }
            float exponent = 0.0F;
            if (!get_scalar_f32(pm.at(sq).get_node_shared_ptr()->input_value(1), exponent) || !close(exponent, 2.0F)) {
                return false;
            }
            float numerator = 0.0F;
            if (pm.count(inv_rms_div) != 0) {
                if (!get_scalar_f32(pm.at(inv_rms_div).get_node_shared_ptr()->input_value(0), numerator) || !close(numerator, 1.0F)) {
                    return false;
                }
            } else if (!get_scalar_f32(pm.at(inv_rms_pow).get_node_shared_ptr()->input_value(1), numerator) || !close(numerator, -1.0F)) {
                return false;
            }
            const auto eps_input = other_operand(pm.at(biased).get_node_shared_ptr(), pm.at(mean));
            if (!eps_input || !get_scalar_f32(*eps_input, epsilon)) {
                return false;
            }
            // The gain operand already includes any `1 + w` fold; the op takes it as is.
            if (pm.count(decomposed_gain) > 0) {
                const auto gain = pm.at(decomposed_gain);
                if (!has_element_count(gain.get_partial_shape(), C * D)) {
                    return false;
                }
                gain_flat = flatten_to(gain, C * D, new_ops);
            } else {
                gain_flat = make_unit_gain(C * D, new_ops);
            }
        }

        // The op reads the gain and floating-point weights as the residual's type, and the kernels are f16-only.
        if (!is_f16(residual_out) || !is_f16(gain_flat) || (!compressed_down && (!is_f16(w_down) || !is_f16(w_up)))) {
            return false;
        }

        ov::OutputVector gr_inputs{residual_out, gain_flat};
        gr_inputs.insert(gr_inputs.end(), weight_inputs.begin(), weight_inputs.end());

        // The write gate hangs off the same Rbar. It is fused only when its weights have the same form as W_down / W_up (f16,
        // or compressed the same way); otherwise the branch stays in the graph and only the READ is fused.
        auto gate_branch = match_write_gate_branch(low_mm->input_value(0), low_mm, C, D);
        ov::OutputVector gate_inputs;
        if (gate_branch && is_f16(gate_branch->gate)) {
            if (compressed_down) {
                const auto ci = match_compressed_weight(gate_branch->w_inject, C, C * D);
                if (ci && ci->type == compressed_down->type && ci->has_zp() == compressed_down->has_zp() &&
                    caps::is_row_compression_supported(ci->bits, C * D, ci->groups)) {
                    gate_inputs = {ci->weights, ci->scale};
                    if (ci->has_zp()) {
                        gate_inputs.push_back(ci->zp);
                    }
                }
            } else if (is_f16(gate_branch->w_inject)) {
                gate_inputs = {gate_branch->w_inject};
            }
        }

        auto make_gr = [&](bool with_gate) {
            ov::OutputVector inputs = gr_inputs;
            if (with_gate) {
                inputs.insert(inputs.end(), gate_inputs.begin(), gate_inputs.end());
            }
            return std::make_shared<op::GatedResidual>(inputs,
                                                       op::GatedResidual::Mode::READ,
                                                       C,
                                                       D,
                                                       L,
                                                       epsilon,
                                                       /*produce_write_gate=*/with_gate);
        };
        bool with_gate = !gate_inputs.empty();
        auto gr = make_gr(with_gate);
        if (with_gate && !gr->get_output_partial_shape(1).compatible(gate_branch->gate.get_partial_shape())) {
            with_gate = false;
            gr = make_gr(false);
        }
        // A split that also flattens leading axes (e.g. [B, L, C*D] -> [-1, C, D]) would
        // change the output rank, which the fused op cannot reproduce.
        if (!gr->get_output_partial_shape(0).compatible(root->get_output_partial_shape(0))) {
            return false;
        }
        gr->set_friendly_name(root->get_friendly_name());
        new_ops.push_back(gr);
        if (compressed_down) {
            // The repacked constants may carry a weightless cache attribute, so copy_runtime_info would not pick them up as inputs.
            for (size_t i = op::GatedResidual::ReadInputIdx::W_DOWN; i < gr->get_input_size(); ++i) {
                new_ops.push_back(gr->get_input_node_shared_ptr(i));
            }
        }

        // One call: a second one would overwrite the fused names merged onto `gr` by the first.
        auto fused_nodes = m.get_matched_nodes();
        if (with_gate) {
            fused_nodes.insert(fused_nodes.end(), gate_branch->nodes.begin(), gate_branch->nodes.end());
        }
        ov::copy_runtime_info(fused_nodes, new_ops);
        if (with_gate) {
            gate_branch->gate.replace(gr->output(1));
        }
        ov::replace_node(root, ov::OutputVector{gr->output(0)});
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(root_pattern, "GatedResidualReadFusion");
    this->register_matcher(matcher, callback);
}

// ===========================================================================
// GR WRITE / COMBINE
// ===========================================================================
GatedResidualWriteFusion::GatedResidualWriteFusion() {
    using namespace ov::pass;
    using namespace ov::pass::pattern;

    auto write_gate = any_input();  // S: [T, C], produced by 2 * sigmoid(W_inject * Rbar / C)
    // The gate broadcasts as [*, C, 1] and Y as [*, 1, D]; both wrappers are structurally identical (Reshape-or-Unsqueeze
    // of a generic input), so the shape predicates are what lets the commutative Multiply bind the operands the right way round.
    auto gate_3d = wrap_type<ov::op::v1::Reshape, ov::op::v0::Unsqueeze>({write_gate, any_input()}, is_gate_view);

    auto y_src = any_input();
    auto y_3d = wrap_type<ov::op::v1::Reshape, ov::op::v0::Unsqueeze>({y_src, any_input()}, is_y_view);

    auto scaled = wrap_type<ov::op::v1::Multiply>({gate_3d, y_3d});

    // Case A (canonical): Add happens in the split [*, C, D] domain and a single
    // trailing reshape flattens the result back to [*, C*D] (this is the root).
    auto residual_3d = wrap_type<ov::op::v1::Reshape>({any_input(), any_input()});
    auto updated_a = wrap_type<ov::op::v1::Add>({residual_3d, scaled});
    // The kernels are f16-only, see is_f16().
    auto result_a = wrap_type<ov::op::v1::Reshape>({updated_a, any_input()}, type_matches(ov::element::f16));

    // Case B: `scaled` is flattened first and added directly to an already-flat
    // residual stream; any reshape back to split form happens *after* the Add and is
    // left untouched by this pass (the fused op's WRITE output is always flat).
    auto scaled_flat = wrap_type<ov::op::v1::Reshape>({scaled, any_input()});
    auto residual_flat = any_input();
    auto updated_b = wrap_type<ov::op::v1::Add>({residual_flat, scaled_flat}, type_matches(ov::element::f16));

    auto root_pattern = result_a | updated_b;

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        auto root = m.get_match_root();
        if (transformation_callback(root)) {
            return false;
        }

        // Branch geometry from how the gate [*, C, 1] and Y [*, 1, D] views broadcast; the view predicates proved their shapes.
        const auto& gate_ps = pm.at(gate_3d).get_partial_shape();
        const auto& y_ps = pm.at(y_3d).get_partial_shape();
        const auto C = static_cast<size_t>(gate_ps[gate_ps.size() - 2].get_length());
        const auto D = static_cast<size_t>(y_ps[y_ps.size() - 1].get_length());
        if (!caps::is_geometry_supported(op::GatedResidual::Mode::WRITE, C, D, 0, false)) {
            return false;
        }

        // The kernel reads Y as [*, D] and the gate as [*, C]; the 3D views above only
        // prove a broadcast, not that the sources are not themselves already split.
        const auto& y_src_ps = pm.at(y_src).get_partial_shape();
        const auto& gate_src_ps = pm.at(write_gate).get_partial_shape();
        if (y_src_ps.rank().is_dynamic() || gate_src_ps.rank().is_dynamic() || y_src_ps.size() < 1 || gate_src_ps.size() < 1 ||
            y_src_ps[y_src_ps.size() - 1] != static_cast<int64_t>(D) || gate_src_ps[gate_src_ps.size() - 1] != static_cast<int64_t>(C)) {
            return false;
        }

        ov::Output<ov::Node> residual_out;

        if (pm.count(result_a) != 0) {
            // Case A: residual_3d's own split additionally proves the geometry matches
            // the one derived from gate/y above.
            size_t split_c = 0;
            size_t split_d = 0;
            if (!get_branch_split(pm.at(residual_3d), split_c, split_d) || split_c != C || split_d != D) {
                return false;
            }
            residual_out = pm.at(residual_3d).get_node_shared_ptr()->input_value(0);
        } else if (pm.count(updated_b) != 0) {
            residual_out = pm.at(residual_flat);
        } else {
            return false;
        }

        // See GatedResidualReadFusion: a residual without a static width is proven by Y and the gate here.
        const auto& residual_ps = residual_out.get_partial_shape();
        if (residual_ps.rank().is_dynamic() || !residual_ps[residual_ps.size() - 1].compatible(static_cast<int64_t>(C * D))) {
            return false;
        }

        // The kernel walks the residual's rows, so Y and the gate must share its leading dimensions.
        if (!has_same_leading_dims(write_source_shape(pm.at(y_src), pm.at(y_3d), -2, residual_ps), residual_ps) ||
            !has_same_leading_dims(write_source_shape(pm.at(write_gate), pm.at(gate_3d), -1, residual_ps), residual_ps)) {
            return false;
        }
        const auto y_out = write_source(pm.at(y_src), pm.at(y_3d), -2, residual_ps);
        const auto gate_out = write_source(pm.at(write_gate), pm.at(gate_3d), -1, residual_ps);

        auto gr = std::make_shared<op::GatedResidual>(ov::OutputVector{residual_out, y_out, gate_out},
                                                      op::GatedResidual::Mode::WRITE,
                                                      C,
                                                      D,
                                                      /*lowrank=*/0,
                                                      /*epsilon=*/0.0F,
                                                      /*produce_write_gate=*/false);
        if (!gr->get_output_partial_shape(0).compatible(root->get_output_partial_shape(0))) {
            return false;
        }
        gr->set_friendly_name(root->get_friendly_name());

        ov::copy_runtime_info(m.get_matched_nodes(), gr);
        ov::replace_node(root, gr);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(root_pattern, "GatedResidualWriteFusion");
    this->register_matcher(matcher, callback);
}

// ===========================================================================
// GR WRITE + READ
// ===========================================================================
namespace {

// True if `node` is `target` or consumes it through any path. `order` maps the nodes of the model to their topological
// position: a node placed before `target` cannot consume it, which bounds the walk.
bool depends_on(const std::shared_ptr<ov::Node>& node,
                const ov::Node* target,
                const std::unordered_map<const ov::Node*, size_t>& order,
                std::unordered_set<const ov::Node*>& visited) {
    if (node.get() == target) {
        return true;
    }
    const auto node_pos = order.find(node.get());
    const auto target_pos = order.find(target);
    if (node_pos == order.end() || target_pos == order.end() || node_pos->second < target_pos->second || !visited.insert(node.get()).second) {
        return false;
    }
    for (const auto& input : node->input_values()) {
        if (depends_on(input.get_node_shared_ptr(), target, order, visited)) {
            return true;
        }
    }
    return false;
}

}  // namespace

bool GatedResidualWriteReadFusion::run_on_model(const std::shared_ptr<ov::Model>& model) {
    using Mode = op::GatedResidual::Mode;
    constexpr size_t RESIDUAL_IDX = op::GatedResidual::ReadInputIdx::RESIDUAL;

    const auto ordered_ops = model->get_ordered_ops();
    std::unordered_map<const ov::Node*, size_t> order;
    for (size_t i = 0; i < ordered_ops.size(); ++i) {
        order.emplace(ordered_ops[i].get(), i);
    }

    bool changed = false;
    for (const auto& node : ordered_ops) {
        const auto read_node = ov::as_type_ptr<op::GatedResidual>(node);
        if (!read_node || read_node->get_mode() != Mode::READ || transformation_callback(read_node)) {
            continue;
        }
        // A READ has several input forms, so its WRITE producer is found by the residual input.
        const auto residual = read_node->input_value(RESIDUAL_IDX);
        const auto write_node = ov::as_type_ptr<op::GatedResidual>(residual.get_node_shared_ptr());
        if (!write_node || write_node->get_mode() != Mode::WRITE || residual.get_index() != 0 || write_node->get_hc_count() != read_node->get_hc_count() ||
            write_node->get_hidden_size() != read_node->get_hidden_size()) {
            continue;
        }

        // The merged node takes over the consumers of the WRITE, so a READ input computed from R' (e.g. a reshaped gain)
        // would make the merged node its own producer.
        bool cyclic = false;
        for (size_t i = 0; i < read_node->get_input_size() && !cyclic; ++i) {
            std::unordered_set<const ov::Node*> visited;
            cyclic = i != RESIDUAL_IDX && depends_on(read_node->input_value(i).get_node_shared_ptr(), write_node.get(), order, visited);
        }
        if (cyclic) {
            continue;
        }

        ov::OutputVector inputs = read_node->input_values();
        inputs[RESIDUAL_IDX] = write_node->input_value(op::GatedResidual::WriteInputIdx::RESIDUAL);
        inputs.push_back(write_node->input_value(op::GatedResidual::WriteInputIdx::SUBLAYER_Y));
        inputs.push_back(write_node->input_value(op::GatedResidual::WriteInputIdx::WRITE_GATE));

        auto fused = std::make_shared<op::GatedResidual>(inputs,
                                                         Mode::WRITE_READ,
                                                         read_node->get_hc_count(),
                                                         read_node->get_hidden_size(),
                                                         read_node->get_lowrank(),
                                                         read_node->get_epsilon(),
                                                         read_node->get_produce_write_gate(),
                                                         read_node->get_scale_gn());
        const auto residual_idx = op::GatedResidual::residual_output_idx(read_node->get_produce_write_gate());
        if (!fused->get_output_partial_shape(0).compatible(read_node->get_output_partial_shape(0)) ||
            !fused->get_output_partial_shape(residual_idx).compatible(write_node->get_output_partial_shape(0))) {
            continue;
        }
        fused->set_friendly_name(read_node->get_friendly_name());
        ov::copy_runtime_info({read_node, write_node}, fused);

        ov::OutputVector read_outputs;
        for (size_t i = 0; i < read_node->get_output_size(); ++i) {
            read_outputs.push_back(fused->output(i));
        }
        ov::replace_node(read_node, read_outputs);
        // The other consumers of the WRITE's result (e.g. the next WRITE) read R' from the merged node.
        write_node->output(0).replace(fused->output(residual_idx));
        changed = true;
    }
    return changed;
}

}  // namespace ov::intel_gpu
