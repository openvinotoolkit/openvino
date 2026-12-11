// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "openvino/core/node.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

/// @brief GPU-internal Gated Residual (Hyper Connection) operation.
///
/// The op models the two halves of the gated-residual mechanism used by
/// Qwen4-Exp / Qwen3.8-Flash-Next style models, where the residual stream is widened
/// from [B,T,D] to [B,T,C,D] (physically stored as [B,T,C*D]).
///
/// READ (branch merge, executed *before* a sub-layer):
///   Rbar_c = rms_norm(R_c) * gain_c                (branch-wise grouped RMSNorm, group width D)
///   G      = sigmoid(W_up * SiLU(W_down * Rbar / C))
///   mixed  = (1/C) * sum_c G_c (*) Rbar_c
///   S      = 2 * sigmoid(W_inject * Rbar / C)      (optional, only when produce_write_gate)
///
/// WRITE (branch update, executed *after* a sub-layer):
///   R'_c = R_c + S_c * Y
///
/// Notes on semantics that must not be "optimized away":
///  - the normalization is per-branch over D channels, *not* a single RMSNorm over C*D;
///  - all three 1/C factors are part of the model semantics;
///  - the read gate is per-(branch, channel), the write gate is a per-branch scalar in (0,2);
///  - the norm weight is the gain as is; a `1 + w` fold of the checkpoint is the producer's job.
class GatedResidual : public ov::op::Op {
public:
    OPENVINO_OP("GatedResidual", "gpu_opset");

    enum class Mode : int32_t {
        READ = 0,        ///< branch merge, optionally also produces the write gate
        WRITE = 1,       ///< branch update using a precomputed write gate
        WRITE_READ = 2,  ///< WRITE of the previous sub-layer and the READ of the next one in one node, see below
    };

    /// @brief WRITE_READ computes R' = R + S_prev * Y and then the READ of R'. Its inputs are those of a READ (the residual
    /// input is R), followed by Y [B,T,D] and the previous write gate S_prev [B,T,C]. Its outputs are those of the READ, followed by
    /// R' [B,T,C*D].
    static constexpr size_t write_read_extra_inputs = 2;

    /// Number of inputs of the READ part of a node.
    static constexpr size_t read_input_count(Mode mode, size_t input_count) {
        return mode == Mode::WRITE_READ ? input_count - write_read_extra_inputs : input_count;
    }

    /// @brief Input indices for Mode::READ that do not depend on the input form
    struct ReadInputIdx {
        static constexpr size_t RESIDUAL = 0;     ///< [B,T,C*D]
        static constexpr size_t NORM_WEIGHT = 1;  ///< [C*D]
        static constexpr size_t W_DOWN = 2;       ///< [L, C*D]
        static constexpr size_t W_UP = 3;         ///< [C*D, L]

        // Compressed weights (W_DOWN / W_UP are i4, u4, i8 or u8). scale/zp are [N, G] as in the operation specification, or
        // [G, N] (N contiguous) when the op's `scale_gn` flag is set. The kernels read [G, N]: one sub-group block read gives
        // every lane the scale of its own output channel; ConvertGatedResidualScaleLayout converts the former into the latter.
        static constexpr size_t SCALE_DOWN = 4;  ///< f16 [L, G_d] ([G_d, L] with scale_gn)
        static constexpr size_t SCALE_UP = 5;    ///< f16 [C*D, G_u] ([G_u, C*D] with scale_gn)
        static constexpr size_t ZP_DOWN = 6;     ///< same type as the weights (4-bit packed), shape of SCALE_DOWN, only with zero points
        static constexpr size_t ZP_UP = 7;       ///< same type as the weights (4-bit packed), shape of SCALE_UP, only with zero points
    };

    /// @brief Input form of a READ node. The write-gate inputs are always the last inputs, so their indices depend on
    /// the form:
    ///   floating-point weights:        residual, norm, w_down, w_up [, w_inject]
    ///   compressed, no zero points:    residual, norm, w_down, w_up, scale_down, scale_up [, w_inject, scale_inject]
    ///   compressed with zero points:   ... scale_up, zp_down, zp_up [, w_inject, scale_inject, zp_inject]
    /// Zero points are all-or-nothing; without them they are 0.
    struct ReadLayout {
        bool compressed = false;
        bool has_zp = false;
        bool write_gate = false;
        size_t input_count = 4;
        size_t w_inject = 0;      ///< valid when write_gate
        size_t scale_inject = 0;  ///< valid when write_gate and compressed
        size_t zp_inject = 0;     ///< valid when write_gate, compressed and has_zp
    };

    static constexpr ReadLayout make_read_layout(bool compressed, bool has_zp, bool write_gate) {
        ReadLayout l;
        l.compressed = compressed;
        l.has_zp = compressed && has_zp;
        l.write_gate = write_gate;
        size_t base = 4;
        if (compressed) {
            base = l.has_zp ? 8 : 6;
        }
        l.w_inject = base;
        l.scale_inject = base + 1;
        l.zp_inject = base + 2;
        size_t gate_inputs = 0;
        if (write_gate) {
            gate_inputs = 1;
            if (compressed) {
                gate_inputs = l.has_zp ? 3 : 2;
            }
        }
        l.input_count = base + gate_inputs;
        return l;
    }

    /// The form selected by the input count; empty when no form has that many inputs.
    static std::optional<ReadLayout> read_layout(size_t input_count, bool write_gate) {
        for (const bool compressed : {false, true}) {
            for (const bool has_zp : {false, true}) {
                const auto l = make_read_layout(compressed, has_zp, write_gate);
                if (l.has_zp == has_zp && l.input_count == input_count) {
                    return l;
                }
            }
        }
        return std::nullopt;
    }

    std::optional<ReadLayout> get_read_layout() const {
        if (m_mode == Mode::WRITE_READ && get_input_size() < write_read_extra_inputs) {
            return std::nullopt;
        }
        return read_layout(read_input_count(m_mode, get_input_size()), m_produce_write_gate);
    }

    static bool is_compressed_weight_type(const ov::element::Type& t) {
        return t == ov::element::i4 || t == ov::element::u4 || t == ov::element::i8 || t == ov::element::u8;
    }

    /// Output shapes derived from the residual shape; shared by validate_and_infer_types() and the primitive's shape inference.
    static std::vector<ov::PartialShape> infer_output_shapes(Mode mode,
                                                             size_t hc_count,
                                                             size_t hidden_size,
                                                             bool produce_write_gate,
                                                             const ov::PartialShape& residual_ps);

    /// @brief Input indices for Mode::WRITE
    struct WriteInputIdx {
        static constexpr size_t RESIDUAL = 0;    ///< [B,T,C*D]
        static constexpr size_t SUBLAYER_Y = 1;  ///< [B,T,D]
        static constexpr size_t WRITE_GATE = 2;  ///< [B,T,C]
    };

    /// Input indices of Y and the write gate of a WRITE or WRITE_READ node with `input_count` inputs.
    static constexpr size_t sublayer_y_idx(Mode mode, size_t input_count) {
        return mode == Mode::WRITE_READ ? input_count - write_read_extra_inputs : WriteInputIdx::SUBLAYER_Y;
    }
    static constexpr size_t write_gate_idx(Mode mode, size_t input_count) {
        return mode == Mode::WRITE_READ ? input_count - 1 : WriteInputIdx::WRITE_GATE;
    }

    /// Output index of R' of a WRITE_READ node (it follows the READ outputs).
    static constexpr size_t residual_output_idx(bool produce_write_gate) {
        return produce_write_gate ? 2 : 1;
    }

    /// Number of outputs of a node.
    static constexpr size_t output_count(Mode mode, bool produce_write_gate) {
        if (mode == Mode::WRITE) {
            return 1;
        }
        return (produce_write_gate ? 2 : 1) + (mode == Mode::WRITE_READ ? 1 : 0);
    }

    GatedResidual() = default;

    GatedResidual(const ov::OutputVector& args,
                  Mode mode,
                  size_t hc_count,
                  size_t hidden_size,
                  size_t lowrank,
                  float epsilon,
                  bool produce_write_gate,
                  bool scale_gn = false);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    Mode get_mode() const {
        return m_mode;
    }
    size_t get_hc_count() const {
        return m_hc_count;
    }
    size_t get_hidden_size() const {
        return m_hidden_size;
    }
    size_t get_lowrank() const {
        return m_lowrank;
    }
    float get_epsilon() const {
        return m_epsilon;
    }
    bool get_produce_write_gate() const {
        return m_produce_write_gate;
    }
    /// True when the compressed scales / zero points are laid out [G, N] (the kernel layout) instead of [N, G].
    bool get_scale_gn() const {
        return m_scale_gn;
    }

private:
    Mode m_mode = Mode::READ;
    size_t m_hc_count = 4;
    size_t m_hidden_size = 0;
    size_t m_lowrank = 0;
    float m_epsilon = 1e-6F;
    bool m_produce_write_gate = false;
    bool m_scale_gn = false;
};

}  // namespace ov::intel_gpu::op
