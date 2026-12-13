// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/gated_residual.hpp"

namespace ov::intel_gpu::op {

namespace {

/// Rank is dynamic, or last dimension is dynamic, or it equals `expected`.
bool last_dim_matches(const ov::PartialShape& ps, size_t expected) {
    return ps.rank().is_dynamic() || (ps.rank().get_length() > 0 && ps[ps.rank().get_length() - 1].compatible(static_cast<int64_t>(expected)));
}

/// Rank-2 weight [rows, cols] where each static dimension must match.
bool matrix_matches(const ov::PartialShape& ps, size_t rows, size_t cols) {
    return ps.rank().is_dynamic() ||
           (ps.rank().get_length() == 2 && ps[0].compatible(static_cast<int64_t>(rows)) && ps[1].compatible(static_cast<int64_t>(cols)));
}

/// Same rank as `ref` and compatible leading (all but the last) dimensions.
bool leading_dims_match(const ov::PartialShape& ps, const ov::PartialShape& ref) {
    if (ps.rank().is_dynamic() || ref.rank().is_dynamic()) {
        return true;
    }
    if (ps.size() != ref.size()) {
        return false;
    }
    for (size_t i = 0; i + 1 < ps.size(); ++i) {
        if (!ps[i].compatible(ref[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

GatedResidual::GatedResidual(const ov::OutputVector& args,
                             Mode mode,
                             size_t hc_count,
                             size_t hidden_size,
                             size_t lowrank,
                             float epsilon,
                             bool produce_write_gate,
                             bool scale_gn)
    : Op(args),
      m_mode(mode),
      m_hc_count(hc_count),
      m_hidden_size(hidden_size),
      m_lowrank(lowrank),
      m_epsilon(epsilon),
      m_produce_write_gate(produce_write_gate),
      m_scale_gn(scale_gn) {
    constructor_validate_and_infer_types();
}

bool GatedResidual::visit_attributes(ov::AttributeVisitor& visitor) {
    auto mode = static_cast<int64_t>(m_mode);
    visitor.on_attribute("mode", mode);
    m_mode = static_cast<Mode>(mode);
    visitor.on_attribute("hc_count", m_hc_count);
    visitor.on_attribute("hidden_size", m_hidden_size);
    visitor.on_attribute("lowrank", m_lowrank);
    visitor.on_attribute("epsilon", m_epsilon);
    visitor.on_attribute("produce_write_gate", m_produce_write_gate);
    visitor.on_attribute("scale_gn", m_scale_gn);
    return true;
}

void GatedResidual::validate_and_infer_types() {
    const auto input_size = get_input_size();
    const auto out_et = get_input_element_type(0);

    NODE_VALIDATION_CHECK(this,
                          m_mode == Mode::READ || m_mode == Mode::WRITE || m_mode == Mode::WRITE_READ,
                          "GatedResidual mode must be READ (0), WRITE (1) or WRITE_READ (2), got ",
                          static_cast<int32_t>(m_mode));
    NODE_VALIDATION_CHECK(this, m_hc_count > 0, "GatedResidual requires a positive branch count C.");
    NODE_VALIDATION_CHECK(this, m_hidden_size > 0, "GatedResidual requires a positive hidden size D.");
    NODE_VALIDATION_CHECK(this, out_et.is_dynamic() || out_et.is_real(), "GatedResidual residual must have a floating-point element type, got ", out_et);

    const auto& residual_ps = get_input_partial_shape(0);
    NODE_VALIDATION_CHECK(this,
                          residual_ps.rank().is_dynamic() || residual_ps.rank().get_length() >= 2,
                          "GatedResidual requires the residual input rank to be at least 2.");
    NODE_VALIDATION_CHECK(this,
                          last_dim_matches(residual_ps, m_hc_count * m_hidden_size),
                          "GatedResidual residual last dimension must be C*D = ",
                          m_hc_count * m_hidden_size,
                          ", got ",
                          residual_ps);

    if (m_mode == Mode::WRITE) {
        NODE_VALIDATION_CHECK(this, input_size == 3, "GatedResidual (WRITE) expects 3 inputs, got ", input_size);
        NODE_VALIDATION_CHECK(this,
                              last_dim_matches(get_input_partial_shape(WriteInputIdx::SUBLAYER_Y), m_hidden_size),
                              "GatedResidual (WRITE) sub-layer output last dimension must be D = ",
                              m_hidden_size);
        NODE_VALIDATION_CHECK(this,
                              last_dim_matches(get_input_partial_shape(WriteInputIdx::WRITE_GATE), m_hc_count),
                              "GatedResidual (WRITE) write gate last dimension must be C = ",
                              m_hc_count);
        // The kernel walks the residual's rows only.
        NODE_VALIDATION_CHECK(this,
                              leading_dims_match(get_input_partial_shape(WriteInputIdx::SUBLAYER_Y), residual_ps),
                              "GatedResidual (WRITE) sub-layer output must have the residual's rank and leading dimensions, got ",
                              get_input_partial_shape(WriteInputIdx::SUBLAYER_Y),
                              " for residual ",
                              residual_ps);
        NODE_VALIDATION_CHECK(this,
                              leading_dims_match(get_input_partial_shape(WriteInputIdx::WRITE_GATE), residual_ps),
                              "GatedResidual (WRITE) write gate must have the residual's rank and leading dimensions, got ",
                              get_input_partial_shape(WriteInputIdx::WRITE_GATE),
                              " for residual ",
                              residual_ps);
        auto merged_et = out_et;
        for (size_t i = 1; i < input_size; ++i) {
            NODE_VALIDATION_CHECK(this,
                                  ov::element::Type::merge(merged_et, merged_et, get_input_element_type(i)),
                                  "GatedResidual (WRITE) inputs must share the residual element type.");
        }
        // R' has exactly the residual layout, its width is known even when the residual's is not.
        set_output_type(0, merged_et, infer_output_shapes(m_mode, m_hc_count, m_hidden_size, m_produce_write_gate, residual_ps)[0]);
        return;
    }

    // READ (WRITE_READ: the READ inputs, then Y and S of the WRITE)
    const size_t fused_write = fused_write_input_count(m_mode);
    NODE_VALIDATION_CHECK(this, input_size > fused_write, "GatedResidual (WRITE_READ) expects the READ inputs plus Y and S, got ", input_size);
    const auto layout = read_layout(input_size - fused_write, m_produce_write_gate);
    NODE_VALIDATION_CHECK(this,
                          layout.has_value(),
                          "GatedResidual (READ) expects 4 inputs (5 with W_inject), 6 / 8 with compressed weights (without / with zero "
                          "points), or 8 / 11 with compressed weights and W_inject (+ 2 for WRITE_READ), got ",
                          input_size);
    if (fused_write != 0) {
        const size_t y_idx = input_size - 2;
        const size_t s_idx = input_size - 1;
        NODE_VALIDATION_CHECK(
            this,
            last_dim_matches(get_input_partial_shape(y_idx), m_hidden_size) && leading_dims_match(get_input_partial_shape(y_idx), residual_ps),
            "GatedResidual (WRITE_READ) sub-layer output must be [..., D] with the residual's leading dimensions, got ",
            get_input_partial_shape(y_idx));
        NODE_VALIDATION_CHECK(this,
                              last_dim_matches(get_input_partial_shape(s_idx), m_hc_count) && leading_dims_match(get_input_partial_shape(s_idx), residual_ps),
                              "GatedResidual (WRITE_READ) write gate must be [..., C] with the residual's leading dimensions, got ",
                              get_input_partial_shape(s_idx));
        for (const size_t idx : {y_idx, s_idx}) {
            auto et = out_et;
            NODE_VALIDATION_CHECK(this,
                                  ov::element::Type::merge(et, et, get_input_element_type(idx)),
                                  "GatedResidual (WRITE_READ) Y and S must have the residual element type.");
        }
    }
    const bool compressed = layout->compressed;
    const bool has_zp = layout->has_zp;
    NODE_VALIDATION_CHECK(this, m_lowrank > 0, "GatedResidual (READ) requires a positive low rank L.");

    const size_t cd = m_hc_count * m_hidden_size;
    // Norm weight and floating-point weights are read as the residual's element type.
    const auto check_residual_type = [&](size_t idx, const char* name) {
        auto et = out_et;
        NODE_VALIDATION_CHECK(this,
                              ov::element::Type::merge(et, et, get_input_element_type(idx)),
                              "GatedResidual ",
                              name,
                              " must have the residual element type ",
                              out_et,
                              ", got ",
                              get_input_element_type(idx));
    };
    check_residual_type(ReadInputIdx::NORM_WEIGHT, "norm weight");
    const auto& gain_ps = get_input_partial_shape(ReadInputIdx::NORM_WEIGHT);
    NODE_VALIDATION_CHECK(this,
                          gain_ps.rank().is_dynamic() || (gain_ps.rank().get_length() == 1 && gain_ps[0].compatible(static_cast<int64_t>(cd))),
                          "GatedResidual norm weight must have shape [C*D] = [",
                          cd,
                          "], got ",
                          gain_ps);
    NODE_VALIDATION_CHECK(this,
                          matrix_matches(get_input_partial_shape(ReadInputIdx::W_DOWN), m_lowrank, cd),
                          "GatedResidual W_down must have shape [L, C*D] = [",
                          m_lowrank,
                          ", ",
                          cd,
                          "], got ",
                          get_input_partial_shape(ReadInputIdx::W_DOWN));
    NODE_VALIDATION_CHECK(this,
                          matrix_matches(get_input_partial_shape(ReadInputIdx::W_UP), cd, m_lowrank),
                          "GatedResidual W_up must have shape [C*D, L] = [",
                          cd,
                          ", ",
                          m_lowrank,
                          "], got ",
                          get_input_partial_shape(ReadInputIdx::W_UP));

    const auto wd_et = get_input_element_type(ReadInputIdx::W_DOWN);
    const auto wu_et = get_input_element_type(ReadInputIdx::W_UP);
    NODE_VALIDATION_CHECK(this,
                          wd_et.is_dynamic() || wu_et.is_dynamic() || wd_et == wu_et,
                          "GatedResidual W_down and W_up must share one element type, got ",
                          wd_et,
                          " and ",
                          wu_et);
    const bool wd_quant = is_compressed_weight_type(wd_et);
    NODE_VALIDATION_CHECK(this,
                          wd_et.is_dynamic() || (compressed == wd_quant),
                          "GatedResidual takes i4/u4/i8/u8 weights exactly with the compressed input forms.");
    if (!compressed) {
        check_residual_type(ReadInputIdx::W_DOWN, "W_down");
        check_residual_type(ReadInputIdx::W_UP, "W_up");
    } else {
        // scale/zp are [N, G] (or [G, N] with scale_gn); the group size along K is K / G (not an attribute).
        const size_t n_axis = m_scale_gn ? 1 : 0;
        const size_t g_axis = m_scale_gn ? 0 : 1;
        auto check_group = [&](size_t scale_idx, size_t zp_idx, size_t n, size_t k, const char* name) {
            const auto& sps = get_input_partial_shape(scale_idx);
            NODE_VALIDATION_CHECK(this,
                                  sps.rank().is_dynamic() || (sps.rank().get_length() == 2 && sps[n_axis].compatible(static_cast<int64_t>(n))),
                                  "GatedResidual ",
                                  name,
                                  " scale must have shape ",
                                  m_scale_gn ? "[G, " : "[",
                                  n,
                                  m_scale_gn ? "]" : ", G]",
                                  ", got ",
                                  sps);
            NODE_VALIDATION_CHECK(this,
                                  get_input_element_type(scale_idx).is_dynamic() || get_input_element_type(scale_idx) == ov::element::f16,
                                  "GatedResidual ",
                                  name,
                                  " scale must be f16.");
            if (has_zp) {
                const auto& zps = get_input_partial_shape(zp_idx);
                NODE_VALIDATION_CHECK(this,
                                      zps.rank().is_dynamic() || sps.rank().is_dynamic() || zps == sps,
                                      "GatedResidual ",
                                      name,
                                      " zero point must match the scale shape, got ",
                                      zps);
                NODE_VALIDATION_CHECK(this,
                                      get_input_element_type(zp_idx).is_dynamic() || get_input_element_type(zp_idx) == wd_et,
                                      "GatedResidual ",
                                      name,
                                      " zero point must have the weight element type ",
                                      wd_et);
            }
            if (sps.rank().is_static() && sps[g_axis].is_static()) {
                const auto g = static_cast<size_t>(sps[g_axis].get_length());
                NODE_VALIDATION_CHECK(this, g != 0 && k % g == 0, "GatedResidual ", name, ": K = ", k, " is not divisible by the scale group count G = ", g);
            }
        };
        check_group(ReadInputIdx::SCALE_DOWN, ReadInputIdx::ZP_DOWN, m_lowrank, cd, "W_down");
        check_group(ReadInputIdx::SCALE_UP, ReadInputIdx::ZP_UP, cd, m_lowrank, "W_up");
        if (m_produce_write_gate) {
            NODE_VALIDATION_CHECK(this,
                                  get_input_element_type(layout->w_inject).is_dynamic() || get_input_element_type(layout->w_inject) == wd_et,
                                  "GatedResidual W_inject must have the weight element type ",
                                  wd_et);
            check_group(layout->scale_inject, layout->zp_inject, m_hc_count, cd, "W_inject");
        }
    }
    if (m_produce_write_gate) {
        const size_t inject_idx = layout->w_inject;
        if (!compressed) {
            const auto inject_et = get_input_element_type(inject_idx);
            NODE_VALIDATION_CHECK(this,
                                  inject_et.is_dynamic() || !is_compressed_weight_type(inject_et),
                                  "GatedResidual takes an i4/u4/i8/u8 W_inject exactly with the compressed input forms.");
            check_residual_type(inject_idx, "W_inject");
        }
        NODE_VALIDATION_CHECK(this,
                              matrix_matches(get_input_partial_shape(inject_idx), m_hc_count, cd),
                              "GatedResidual W_inject must have shape [C, C*D] = [",
                              m_hc_count,
                              ", ",
                              cd,
                              "], got ",
                              get_input_partial_shape(inject_idx));
    }

    const auto output_shapes = infer_output_shapes(m_mode, m_hc_count, m_hidden_size, m_produce_write_gate, residual_ps);
    set_output_size(output_shapes.size());
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        set_output_type(i, out_et, output_shapes[i]);
    }
}

std::vector<ov::PartialShape> GatedResidual::infer_output_shapes(Mode mode,
                                                                 size_t hc_count,
                                                                 size_t hidden_size,
                                                                 bool produce_write_gate,
                                                                 const ov::PartialShape& residual_ps) {
    const auto with_last_dim = [&](size_t dim) {
        auto ps = residual_ps;
        if (ps.rank().is_static() && ps.size() > 0) {
            ps[ps.size() - 1] = ov::Dimension(static_cast<int64_t>(dim));
        }
        return ps;
    };
    if (mode == Mode::WRITE) {
        return {with_last_dim(hc_count * hidden_size)};
    }
    std::vector<ov::PartialShape> shapes{with_last_dim(hidden_size)};
    if (produce_write_gate) {
        shapes.push_back(with_last_dim(hc_count));
    }
    if (mode == Mode::WRITE_READ) {
        shapes.push_back(with_last_dim(hc_count * hidden_size));
    }
    return shapes;
}

std::shared_ptr<Node> GatedResidual::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<GatedResidual>(new_args, m_mode, m_hc_count, m_hidden_size, m_lowrank, m_epsilon, m_produce_write_gate, m_scale_gn);
}

}  // namespace ov::intel_gpu::op
