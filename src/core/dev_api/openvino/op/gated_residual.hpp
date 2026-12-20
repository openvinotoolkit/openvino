// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstddef>
#include <optional>
#include <ostream>

#include "openvino/core/attribute_adapter.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::internal {

/// \brief Gated Residual (hyper connection) operation. The residual is [B,T,C*D], i.e. [B,T,C,D] flattened.
///
/// Kind GATED (the default):
///   READ / FINAL_MIX (branch merge):
///     Rbar_c = rms_norm(R_c) * gain_c           (per-branch RMSNorm over D)
///     G      = sigmoid(W_up * SiLU(W_down * Rbar / C))
///     mixed  = (1/C) * sum_c G_c (*) Rbar_c
///     S      = 2 * sigmoid(W_inject * Rbar / C) (optional, only with produce_write_gate)
///   WRITE (branch update): R'_c = R_c + S_c * Y
///   The 1/C factors are model semantics. The norm gain is used as it is: a `1 + w` is folded into it by the exporter.
///
/// Kind MANIFOLD (manifold-constrained hyper-connections, mHC): the WRITE mixes the branches with a C x C matrix
/// comb laid out [src][dst], which READ derives per token:
///   READ (branch merge), with x = R as one C*D vector:
///     xbar   = x / sqrt(mean(x^2) + epsilon) * gain   (one RMSNorm over all C*D channels)
///     logits = fn * xbar                              (fn [(2+C)*C, C*D])
///     pre    = sigmoid(logits[0:C] * scale[0] + base[0:C]) + mix_eps
///     post   = 2 * sigmoid(logits[C:2C] * scale[1] + base[C:2C])
///     comb   = sinkhorn(logits[2C:] * scale[2] + base[2C:])   viewed as [src][dst]
///     mixed  = sum_c pre_c * R_c                      (the branches as they are, not normalized)
///     sinkhorn: softmax over dst, + mix_eps, then divide every column by (its sum + mix_eps); then
///     (sinkhorn_iterations - 1) times: the same for every row, then for every column.
///     Inputs: residual [.., C*D], gain [C*D], fn, scale [3], base [(2+C)*C].
///     Outputs: mixed [.., D], post [.., C], comb [.., C, C]. produce_write_gate must be true: post and comb are the
///     write gate of this kind.
///   WRITE (branch update): R'_d = post_d * Y + sum_s comb[s][d] * R_s
///     Inputs: residual [.., C*D], Y [.., D], post [.., C], comb [.., C, C].
///   FINAL_MIX is not defined for this kind.
///
/// Internal operator: it is not part of any public opset, is not registered for IR deserialization and has no
/// compatibility guarantee. Its attributes are visited only for plugin-internal uses such as the model cache.
class OPENVINO_API GatedResidual : public ov::op::Op {
public:
    OPENVINO_OP("GatedResidual");

    enum class Mode {
        READ = 0,       ///< branch merge, optionally also produces the write gate
        WRITE = 1,      ///< branch update using a precomputed write gate
        FINAL_MIX = 2,  ///< model-tail mixer: READ without write-gate generation
    };

    /// How the branches are gated and mixed.
    enum class Kind {
        GATED = 0,     ///< low-rank channel-wise read gate, per-branch scalar write gate, no cross-branch mixing
        MANIFOLD = 1,  ///< mHC: the write mixes the branches with a Sinkhorn-normalized C x C matrix
    };

    /// Input indices of a MANIFOLD READ node.
    struct ManifoldReadInput {
        static constexpr size_t RESIDUAL = 0;     ///< [.., C*D]
        static constexpr size_t NORM_WEIGHT = 1;  ///< [C*D]
        static constexpr size_t FN = 2;           ///< [(2+C)*C, C*D]
        static constexpr size_t SCALE = 3;        ///< [3]
        static constexpr size_t BASE = 4;         ///< [(2+C)*C]
    };

    /// Input indices of a MANIFOLD WRITE node.
    struct ManifoldWriteInput {
        static constexpr size_t RESIDUAL = 0;    ///< [.., C*D]
        static constexpr size_t SUBLAYER_Y = 1;  ///< [.., D]
        static constexpr size_t POST = 2;        ///< [.., C]
        static constexpr size_t COMB = 3;        ///< [.., C, C], [src][dst]
    };

    /// @brief Input form of a READ / FINAL_MIX node; the write-gate inputs come last, so their positions depend on it:
    ///   floating-point weights:        residual, norm, w_down, w_up [, w_inject]
    ///   compressed, no zero points:    residual, norm, w_down, w_up, scale_down, scale_up [, w_inject, scale_inject]
    ///   compressed with zero points:   ... scale_up, zp_down, zp_up [, w_inject, scale_inject, zp_inject]
    /// Compressed weights are i4/u4/i8/u8; scale and zero point are [N, G] (G groups along K) or one element. Zero
    /// points are all-or-nothing.
    struct ReadLayout {
        bool compressed = false;
        bool has_zp = false;
        bool write_gate = false;
        size_t input_count = 4;
        size_t residual = 0;      ///< [B,T,C*D]
        size_t norm_weight = 1;   ///< [C*D]
        size_t w_down = 2;        ///< [L, C*D]
        size_t w_up = 3;          ///< [C*D, L]
        size_t scale_down = 4;    ///< valid when compressed: floating-point (f16 / bf16 / f32) [L, G_d]
        size_t scale_up = 5;      ///< valid when compressed: floating-point [C*D, G_u]
        size_t zp_down = 6;       ///< valid when has_zp: weight type [L, G_d]
        size_t zp_up = 7;         ///< valid when has_zp: weight type [C*D, G_u]
        size_t w_inject = 0;      ///< valid when write_gate
        size_t scale_inject = 0;  ///< valid when write_gate and compressed
        size_t zp_inject = 0;     ///< valid when write_gate, compressed and has_zp
    };

    /// The input form of a GATED READ / FINAL_MIX node selected by the input count; empty when no form has that many
    /// inputs, and for the MANIFOLD kind, whose inputs are fixed.
    std::optional<ReadLayout> get_read_layout() const;

    /// \brief Attributes of the operation.
    struct Config {
        Mode mode{Mode::READ};
        size_t hc_count{4};              ///< C: number of residual branches
        size_t hidden_size{0};           ///< D: per-branch hidden size
        size_t lowrank{0};               ///< L: low rank of the gate (GATED READ / FINAL_MIX only, 0 for MANIFOLD)
        float epsilon{1e-6F};            ///< RMSNorm epsilon
        bool produce_write_gate{false};  ///< READ also outputs the write gate S
        Kind kind{Kind::GATED};          ///< gating and mixing scheme
        size_t sinkhorn_iterations{20};  ///< MANIFOLD: Sinkhorn iterations of comb (the first column pass counts)
        float mix_eps{1e-6F};            ///< MANIFOLD (attribute manifold_mix_eps): epsilon of the pre weights and the
                                         ///< Sinkhorn normalization, separate from the RMSNorm epsilon
    };

    GatedResidual() = default;

    /// \brief Constructs a GatedResidual operation.
    /// \param args The input tensors; their layout depends on the mode and weight form, see ReadLayout and the
    ///        WRITE mode inputs: residual [B,T,C*D], sublayer output Y [B,T,D], write gate [B,T,C].
    /// \param config Attributes of the operation
    GatedResidual(const ov::OutputVector& args, const Config& config);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    const Config& get_config() const;
    /// \brief Sets the attributes, for example on a default-constructed op used only for shape inference.
    void set_config(const Config& config);

private:
    void validate_manifold();

    Config m_config;
};

}  // namespace ov::op::internal

namespace ov {
std::ostream& operator<<(std::ostream& s, const ov::op::internal::GatedResidual::Mode& mode);
std::ostream& operator<<(std::ostream& s, const ov::op::internal::GatedResidual::Kind& kind);

template <>
class AttributeAdapter<ov::op::internal::GatedResidual::Mode>
    : public EnumAttributeAdapterBase<ov::op::internal::GatedResidual::Mode> {
public:
    AttributeAdapter(ov::op::internal::GatedResidual::Mode& value)
        : EnumAttributeAdapterBase<ov::op::internal::GatedResidual::Mode>(value) {}

    OPENVINO_RTTI("AttributeAdapter<ov::op::internal::GatedResidual::Mode>");
    ~AttributeAdapter() override = default;
};

template <>
class AttributeAdapter<ov::op::internal::GatedResidual::Kind>
    : public EnumAttributeAdapterBase<ov::op::internal::GatedResidual::Kind> {
public:
    AttributeAdapter(ov::op::internal::GatedResidual::Kind& value)
        : EnumAttributeAdapterBase<ov::op::internal::GatedResidual::Kind>(value) {}

    OPENVINO_RTTI("AttributeAdapter<ov::op::internal::GatedResidual::Kind>");
    ~AttributeAdapter() override = default;
};
}  // namespace ov
