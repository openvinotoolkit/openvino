// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

// GPU lowering of accepted-prefix replay followed by live GDN. State uses [B, H, Dv, Dk].
class GatedDeltaNetReplay : public ov::op::Op {
public:
    OPENVINO_OP("GatedDeltaNetReplay", "gpu_opset");

    GatedDeltaNetReplay(const OutputVector& inputs, bool grouped_heads) : ov::op::Op(inputs), m_grouped_heads(grouped_heads) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 12);
        const auto type = get_input_element_type(0);
        NODE_VALIDATION_CHECK(this, type == element::f32 || type == element::f16, "Replay requires FP32 or FP16 tensors");
        for (size_t i = 0; i < 10; ++i) {
            NODE_VALIDATION_CHECK(this, get_input_partial_shape(i).rank() == 4, "Expected rank 4 at input ", i);
            NODE_VALIDATION_CHECK(this, get_input_element_type(i) == type, "Expected ", type, " at input ", i);
        }

        const auto& value = get_input_partial_shape(2);
        const auto& key = get_input_partial_shape(1);
        const auto& query = get_input_partial_shape(0);
        const auto& counts = get_input_partial_shape(10);
        NODE_VALIDATION_CHECK(this, get_input_element_type(10) == element::i32 && counts.rank() == 1 && counts[0].compatible(value[0]),
                              "Expected one i32 replay count per sequence");
        NODE_VALIDATION_CHECK(this, get_input_element_type(11) == element::i32 && get_input_partial_shape(11).rank() == 0,
                              "Expected an i32 commit scalar");
        NODE_VALIDATION_CHECK(this, query[2].is_static() && key[2].is_static() && value[2].is_static() && query[2].get_length() > 0 &&
                                      key[2].get_length() > 0 && value[2].get_length() > 0 && value[2].get_length() % query[2].get_length() == 0 &&
                                      value[2].get_length() % key[2].get_length() == 0,
                              "The value head count must be a multiple of both the query and key head counts");
        const auto& dk = key[3];
        const auto& dv = value[3];
        const auto& gate_width = get_input_partial_shape(4)[3];
        NODE_VALIDATION_CHECK(this, dk.is_static() && dk.get_length() > 0 && dv.is_static() && dv.get_length() > 0,
                              "Expected positive static key and value widths");
        NODE_VALIDATION_CHECK(this, gate_width == 1 || gate_width == dk, "The gate width must be 1 or the key width");

        const auto& batch = value[0];
        const auto& live = value[1];
        const auto& pending = get_input_partial_shape(6)[1];
        const auto& hv = value[2];
        const auto& state = get_input_partial_shape(3);
        const auto check_shape = [this](size_t i, const PartialShape& expected) {
            NODE_VALIDATION_CHECK(this, get_input_partial_shape(i).compatible(expected),
                                  "Expected a shape compatible with ", expected, " at input ", i, ", got ", get_input_partial_shape(i));
        };
        check_shape(0, {batch, live, query[2], dk});
        check_shape(1, {batch, live, key[2], dk});
        check_shape(3, {batch, hv, dv, dk});
        check_shape(4, {batch, live, hv, gate_width});
        check_shape(5, {batch, live, hv, 1});
        check_shape(6, {batch, pending, key[2], dk});
        check_shape(7, {batch, pending, hv, dv});
        check_shape(8, {batch, pending, hv, gate_width});
        check_shape(9, {batch, pending, hv, 1});
        set_output_type(0, type, value);
        set_output_type(1, type, state);
    }

    bool visit_attributes(AttributeVisitor& visitor) override {
        visitor.on_attribute("grouped_heads", m_grouped_heads);
        return true;
    }

    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& inputs) const override {
        return std::make_shared<GatedDeltaNetReplay>(inputs, m_grouped_heads);
    }

    bool get_grouped_heads() const {
        return m_grouped_heads;
    }

private:
    bool m_grouped_heads;
};

}  // namespace ov::intel_gpu::op
