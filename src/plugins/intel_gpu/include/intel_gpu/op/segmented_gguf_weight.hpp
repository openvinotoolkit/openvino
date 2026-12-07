#pragma once

#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

class SegmentedGGUFWeight : public ov::op::Op {
public:
    OPENVINO_OP("SegmentedGGUFWeight", "gpu_opset");

    explicit SegmentedGGUFWeight(const ov::OutputVector& segments) : Op(segments) {
        constructor_validate_and_infer_types();
        get_rt_info()["intel_gpu_gguf_weights_shuffled"] = true;
    }

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 3, "Expected three GGUF weight segments");
        const auto columns = get_input_shape(0).at(1);
        ov::Dimension rows(0);
        for (size_t index = 0; index < get_input_size(); ++index) {
            const auto& shape = get_input_shape(index);
            NODE_VALIDATION_CHECK(this,
                                  get_input_element_type(index) == ov::element::gguf_q4_k && shape.size() == 2 &&
                                      shape[1] == columns && shape[0] > 0,
                                  "Expected Q4_K weight segments with the same column count");
            rows += ov::Dimension(shape[0]);
        }
        set_output_type(0, ov::element::gguf_q4_k, {rows, ov::Dimension(columns)});
    }

    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<SegmentedGGUFWeight>(inputs);
    }
};

}  // namespace ov::intel_gpu::op