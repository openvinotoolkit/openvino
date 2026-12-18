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
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(2));
        set_output_type(1, get_input_element_type(3), get_input_partial_shape(3));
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
