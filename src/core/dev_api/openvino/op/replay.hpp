// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::internal {

/// \brief Gated delta net with per-sequence replay of an accepted pending prefix.
/// Inputs are normalized Q, normalized K, V, state, gate, beta, pending K, pending V, pending gate, pending beta,
/// replay counts, and commit_live. Token inputs are [B,T,H,D] and state is [B,Hv,Dv,Dk]. The caller aligns state and
/// pending inputs to the active batch. With grouped_heads, each Q/K head serves a contiguous group of V heads.
/// Otherwise V head h reads Q/K head h modulo its head count. Outputs are current-token attention and state after the
/// current tokens if commit_live is true, or after the replayed prefix otherwise.
class GatedDeltaNetReplay : public ov::op::Op {
public:
    OPENVINO_OP("GatedDeltaNetReplay");
    GatedDeltaNetReplay() = default;
    explicit GatedDeltaNetReplay(const OutputVector& inputs, bool grouped_heads = true)
        : Op(inputs),
          m_grouped_heads(grouped_heads) {
        constructor_validate_and_infer_types();
    }

    bool get_grouped_heads() const {
        return m_grouped_heads;
    }

    bool visit_attributes(AttributeVisitor& visitor) override {
        visitor.on_attribute("grouped_heads", m_grouped_heads);
        return true;
    }

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 12, "GDN replay expects twelve inputs");
        for (size_t port = 0; port < 10; ++port) {
            const auto type = get_input_element_type(port);
            NODE_VALIDATION_CHECK(this,
                                  type == element::f16 || type == element::f32,
                                  "GDN replay data requires f16 or f32");
            NODE_VALIDATION_CHECK(this,
                                  get_input_partial_shape(port).rank() == 4,
                                  "GDN replay data requires rank four");
        }
        const auto count_type = get_input_element_type(10);
        NODE_VALIDATION_CHECK(this,
                              count_type == element::i32 || count_type == element::i64,
                              "Replay counts require signed integers");
        NODE_VALIDATION_CHECK(this,
                              get_input_partial_shape(10).rank() == 1,
                              "Replay counts require one entry per sequence");
        const auto commit_type = get_input_element_type(11);
        NODE_VALIDATION_CHECK(
            this,
            (commit_type == element::boolean || commit_type == element::u8) && get_input_partial_shape(11).rank() == 0,
            "Commit flag requires a boolean scalar");
        const auto q = get_input_partial_shape(0);
        const auto k = get_input_partial_shape(1);
        const auto v = get_input_partial_shape(2);
        const auto state = get_input_partial_shape(3);
        const auto gate = get_input_partial_shape(4);
        const auto pk = get_input_partial_shape(6);
        const auto beta_shape = PartialShape{v[0], v[1], v[2], 1};
        NODE_VALIDATION_CHECK(this,
                              q[0].compatible(v[0]) && q[1].compatible(v[1]) && k[0].compatible(v[0]) &&
                                  k[1].compatible(v[1]) && q[3].compatible(k[3]),
                              "Q, K and V sequence dimensions must agree");
        NODE_VALIDATION_CHECK(this,
                              state.compatible(PartialShape{v[0], v[2], v[3], k[3]}),
                              "Invalid committed state shape");
        NODE_VALIDATION_CHECK(this,
                              gate.compatible(PartialShape{v[0], v[1], v[2], gate[3]}) &&
                                  (gate[3].compatible(1) || gate[3].compatible(k[3])),
                              "Invalid gate dimensions");
        NODE_VALIDATION_CHECK(this, get_input_partial_shape(5).compatible(beta_shape), "Invalid beta dimensions");
        NODE_VALIDATION_CHECK(this,
                              pk.compatible(PartialShape{v[0], pk[1], k[2], k[3]}) &&
                                  get_input_partial_shape(7).compatible(PartialShape{v[0], pk[1], v[2], v[3]}) &&
                                  get_input_partial_shape(8).compatible(PartialShape{v[0], pk[1], v[2], gate[3]}) &&
                                  get_input_partial_shape(9).compatible(PartialShape{v[0], pk[1], v[2], 1}) &&
                                  get_input_partial_shape(10)[0].compatible(v[0]),
                              "Invalid pending input shapes");
        for (const auto& heads : {q[2], k[2]}) {
            if (heads.is_static() && v[2].is_static()) {
                NODE_VALIDATION_CHECK(this,
                                      heads.get_length() > 0 && v[2].get_length() % heads.get_length() == 0,
                                      "Value heads must be divisible by Q/K heads");
            }
        }
        set_output_type(0, get_input_element_type(0), v);
        set_output_type(1, get_input_element_type(3), state);
    }

    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& inputs) const override {
        check_new_args_count(this, inputs);
        return std::make_shared<GatedDeltaNetReplay>(inputs, m_grouped_heads);
    }

private:
    bool m_grouped_heads = true;
};

/// \brief Causal depthwise convolution with per-sequence replay of an accepted pending prefix.
/// Inputs are current tokens [1,B,T,C], weights [1,1,C,H+1], history followed by pending tokens [1,B,H+P,C], replay
/// counts, and commit_live. Outputs are the convolution of the current tokens and an H-token history window selected by
/// commit_live.
class CausalConv1DReplay : public ov::op::Op {
public:
    OPENVINO_OP("CausalConv1DReplay");
    CausalConv1DReplay() = default;
    explicit CausalConv1DReplay(const OutputVector& inputs) : Op(inputs) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 5, "Convolution replay expects five inputs");
        for (size_t port = 0; port < 3; ++port) {
            const auto type = get_input_element_type(port);
            NODE_VALIDATION_CHECK(this,
                                  type == element::f16 || type == element::f32,
                                  "Convolution replay data requires f16 or f32");
            NODE_VALIDATION_CHECK(this,
                                  get_input_partial_shape(port).rank() == 4,
                                  "Convolution replay data requires rank four");
        }
        const auto count_type = get_input_element_type(3);
        NODE_VALIDATION_CHECK(this,
                              count_type == element::i32 || count_type == element::i64,
                              "Replay counts require signed integers");
        NODE_VALIDATION_CHECK(this,
                              get_input_partial_shape(3).rank() == 1,
                              "Replay counts require one entry per sequence");
        const auto commit_type = get_input_element_type(4);
        NODE_VALIDATION_CHECK(
            this,
            (commit_type == element::boolean || commit_type == element::u8) && get_input_partial_shape(4).rank() == 0,
            "Commit flag requires a boolean scalar");
        const auto x = get_input_partial_shape(0);
        const auto weights = get_input_partial_shape(1);
        const auto history = get_input_partial_shape(2);
        NODE_VALIDATION_CHECK(this,
                              x[0].compatible(1) && weights[0].compatible(1) && weights[1].compatible(1) &&
                                  weights[2].compatible(x[3]) &&
                                  history.compatible(PartialShape{1, x[1], history[2], x[3]}) &&
                                  get_input_partial_shape(3)[0].compatible(x[1]),
                              "Invalid convolution replay dimensions");
        NODE_VALIDATION_CHECK(this,
                              weights[3].is_static() && weights[3].get_length() > 1,
                              "Replay requires a fixed history length");
        const auto window = weights[3].get_length() - 1;
        NODE_VALIDATION_CHECK(this,
                              history[2].get_min_length() >= window,
                              "Replay history is shorter than the convolution window");
        set_output_type(0, get_input_element_type(0), x);
        set_output_type(1, get_input_element_type(2), PartialShape{1, x[1], window, x[3]});
    }

    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& inputs) const override {
        check_new_args_count(this, inputs);
        return std::make_shared<CausalConv1DReplay>(inputs);
    }
};

}  // namespace ov::op::internal
