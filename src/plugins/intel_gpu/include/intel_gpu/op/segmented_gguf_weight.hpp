#pragma once

#include "openvino/core/type/element_type_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

class SegmentedGGUFWeight : public ov::op::Op {
public:
    OPENVINO_OP("SegmentedGGUFWeight", "gpu_opset");

    explicit SegmentedGGUFWeight(const ov::OutputVector& segments) : Op(segments) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 3, "Expected three Q4_K weight segments");
        Dimension rows(0);
        Dimension columns;
        for (size_t index = 0; index < get_input_size(); ++index) {
            const auto shape = get_input_partial_shape(index);
            NODE_VALIDATION_CHECK(this,
                                  ov::is_type<ov::op::v0::Constant>(get_input_node_ptr(index)) &&
                                      get_input_element_type(index) == element::ggufq4k && shape.is_static() &&
                                      shape.rank() == 2 && shape[0].get_length() > 0 && shape[1].get_length() > 0 &&
                                      shape[1].get_length() % element::gguf_block_elem_count(element::ggufq4k) == 0 &&
                                      Dimension::merge(columns, columns, shape[1]),
                                  "Expected static Q4_K constants with matching complete rows");
            rows += shape[0];
        }
        NODE_VALIDATION_CHECK(this, rows.get_length() % 16 == 0, "Expected 16-channel aligned Q4_K segments");
        set_output_type(0, element::ggufq4k, {rows, columns});
    }

    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<SegmentedGGUFWeight>(inputs);
    }
};

}  // namespace ov::intel_gpu::op