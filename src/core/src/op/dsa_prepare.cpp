// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/dsa_prepare.hpp"

#include "dsa_prepare_shape_inference.hpp"
#include "itt.hpp"

namespace ov::op::internal {

DSAPrepare::DSAPrepare(const ov::OutputVector& args, int64_t key_block_size)
    : Op(args),
      m_key_block_size(key_block_size) {
    constructor_validate_and_infer_types();
}

bool DSAPrepare::visit_attributes(ov::AttributeVisitor& visitor) {
    OV_OP_SCOPE(internal_DSAPrepare_visit_attributes);
    visitor.on_attribute("key_block_size", m_key_block_size);
    return true;
}

std::shared_ptr<Node> DSAPrepare::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(internal_DSAPrepare_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<DSAPrepare>(new_args, m_key_block_size);
}

void DSAPrepare::validate_and_infer_types() {
    OV_OP_SCOPE(internal_DSAPrepare_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this,
                          get_input_size() == InputIdx::COUNT,
                          "DSAPrepare expects ",
                          InputIdx::COUNT,
                          " inputs, got ",
                          get_input_size());
    NODE_VALIDATION_CHECK(this,
                          m_key_block_size > 1,
                          "DSAPrepare expects key_block_size greater than 1, got ",
                          m_key_block_size);

    // All floating-point inputs share one element type: the kernels read every one of them at that precision.
    element::Type data_et = element::dynamic;
    for (const auto idx : {InputIdx::RAW_INDEX_KEYS,
                           InputIdx::PAST_BLOCK_INDEX_KEYS,
                           InputIdx::PAST_INCOMPLETE_RAW_KEYS,
                           InputIdx::POOL_BIAS}) {
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(data_et, data_et, get_input_element_type(idx)),
                              "DSAPrepare expects all floating-point inputs to share one element type; input ",
                              idx,
                              " is ",
                              get_input_element_type(idx));
    }
    NODE_VALIDATION_CHECK(this,
                          data_et.is_dynamic() || data_et.is_real(),
                          "DSAPrepare expects floating-point inputs, got ",
                          data_et);
    const auto& key_length_et = get_input_element_type(InputIdx::KEY_LENGTH);
    NODE_VALIDATION_CHECK(this,
                          key_length_et.is_dynamic() || key_length_et == element::i32 || key_length_et == element::i64,
                          "DSAPrepare expects an i32 or i64 key_length input, got ",
                          key_length_et);

    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    set_output_type(OutputIdx::BLOCK_INDEX_KEYS, data_et, output_shapes[OutputIdx::BLOCK_INDEX_KEYS]);
    set_output_type(OutputIdx::INCOMPLETE_RAW_KEYS, data_et, output_shapes[OutputIdx::INCOMPLETE_RAW_KEYS]);
}

}  // namespace ov::op::internal
