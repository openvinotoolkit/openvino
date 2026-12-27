// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/dsv4_compressor.hpp"

#include "dsv4_validation.hpp"
#include "itt.hpp"

namespace ov::op::internal {

DSV4Compressor::DSV4Compressor(const OutputVector& inputs, int64_t ratio) : Op(inputs), m_ratio(ratio) {
    constructor_validate_and_infer_types();
}

void DSV4Compressor::validate_and_infer_types() {
    OV_OP_SCOPE(DSV4Compressor_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this, m_ratio >= 2, "ratio must be at least 2, got ", m_ratio);
    NODE_VALIDATION_CHECK(this, get_input_size() == 4, "DSV4Compressor expects 4 inputs, got ", get_input_size());
    const auto type = dsv4::merged_real_type(this, {0, 1});
    dsv4::check_index_type(this, 2);
    const auto carry_type = dsv4::check_real_type(this, 3);

    const auto kv = dsv4::ranked(this, 0, 3);
    const auto score = dsv4::ranked(this, 1, 3);
    dsv4::ranked(this, 2, 2);
    const auto carry = dsv4::ranked(this, 3, 3);
    NODE_VALIDATION_CHECK(this, score.compatible(kv), "score shape ", score, " does not match kv shape ", kv);
    const auto batch = kv[0];
    const auto width = kv[2];
    auto rows = Dimension::dynamic();
    auto rest = Dimension::dynamic();
    if (kv[1].is_static() && carry[1].is_static()) {
        const auto total = kv[1].get_length() + carry[1].get_length();
        rows = total / m_ratio;
        rest = total % m_ratio;
    }
    const auto carry_width = width.is_static() ? Dimension(width.get_length() * 2) : Dimension::dynamic();
    NODE_VALIDATION_CHECK(this, carry[2].compatible(carry_width), "carry width must be twice the kv width");
    set_output_type(0, type, {batch, rows, width});
    set_output_type(1, element::i32, {batch, rows});
    set_output_type(2, carry_type, {batch, rest, carry_width});
}

bool DSV4Compressor::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(DSV4Compressor_visit_attributes);
    visitor.on_attribute("ratio", m_ratio);
    return true;
}

std::shared_ptr<Node> DSV4Compressor::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(DSV4Compressor_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<DSV4Compressor>(new_args, m_ratio);
}

PagedDSV4Compressor::PagedDSV4Compressor(const OutputVector& inputs, int64_t ratio) : Op(inputs), m_ratio(ratio) {
    constructor_validate_and_infer_types();
}

void PagedDSV4Compressor::validate_and_infer_types() {
    OV_OP_SCOPE(PagedDSV4Compressor_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this, m_ratio >= 2, "ratio must be at least 2, got ", m_ratio);
    NODE_VALIDATION_CHECK(this, get_input_size() == 7, "PagedDSV4Compressor expects 7 inputs, got ", get_input_size());
    const auto type = dsv4::merged_real_type(this, {0, 1});
    for (size_t i = 2; i <= 5; ++i)
        dsv4::check_index_type(this, i);
    const auto kv = dsv4::ranked(this, 0, 2);
    dsv4::ranked(this, 1, 2);
    set_output_type(0, type, {Dimension::dynamic(), kv[1]});
    set_output_type(1, element::i32, {Dimension::dynamic()});
}

bool PagedDSV4Compressor::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(PagedDSV4Compressor_visit_attributes);
    visitor.on_attribute("ratio", m_ratio);
    return true;
}

std::shared_ptr<Node> PagedDSV4Compressor::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(PagedDSV4Compressor_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<PagedDSV4Compressor>(new_args, m_ratio);
}

}  // namespace ov::op::internal
