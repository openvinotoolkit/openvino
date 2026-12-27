// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/dsv4_attention.hpp"

#include "dsv4_validation.hpp"
#include "itt.hpp"

namespace ov::op::internal {
namespace {

void visit_config(AttributeVisitor& visitor, DSV4AttentionConfig& config) {
    visitor.on_attribute("scale", config.scale);
    visitor.on_attribute("window", config.window);
    visitor.on_attribute("ratio", config.ratio);
}

void check_config(const Node* node, const DSV4AttentionConfig& c) {
    NODE_VALIDATION_CHECK(node, c.scale > 0.f, "scale must be positive");
    NODE_VALIDATION_CHECK(node, c.window >= 1, "window must be positive");
    NODE_VALIDATION_CHECK(node, c.ratio >= 0, "ratio must not be negative");
}

}  // namespace

DSV4Attention::DSV4Attention(const OutputVector& inputs, const DSV4AttentionConfig& config)
    : Op(inputs),
      m_config(config) {
    constructor_validate_and_infer_types();
}

void DSV4Attention::validate_and_infer_types() {
    OV_OP_SCOPE(DSV4Attention_validate_and_infer_types);
    check_config(this, m_config);
    NODE_VALIDATION_CHECK(this, get_input_size() == 7, "DSV4Attention expects 7 inputs, got ", get_input_size());
    const auto type = dsv4::merged_real_type(this, {0, 1});
    for (const size_t i : {2, 3, 5})
        dsv4::check_real_type(this, i);
    dsv4::check_index_type(this, 4);
    dsv4::check_index_type(this, 6);
    const auto q = dsv4::ranked(this, 0, 4);
    const auto kv = dsv4::ranked(this, 1, 3);
    const auto cache = dsv4::ranked(this, 2, 3);
    const auto comp = dsv4::ranked(this, 3, 3);
    dsv4::ranked(this, 4, 3);
    dsv4::ranked(this, 5, 1);
    dsv4::ranked(this, 6, 2);
    NODE_VALIDATION_CHECK(this, q[3].compatible(kv[2]) && kv[2].compatible(cache[2]), "head sizes do not match");
    NODE_VALIDATION_CHECK(this,
                          comp[2].is_dynamic() || q[3].is_dynamic() || comp[2].get_length() >= q[3].get_length(),
                          "compressed rows are narrower than the head size");
    set_output_type(0, type, q);
    auto total = Dimension::dynamic();
    if (cache[1].is_static() && kv[1].is_static())
        total = cache[1].get_length() + kv[1].get_length();
    set_output_type(1, get_input_element_type(2), {cache[0], total, cache[2]});
}

bool DSV4Attention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(DSV4Attention_visit_attributes);
    visit_config(visitor, m_config);
    return true;
}

std::shared_ptr<Node> DSV4Attention::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(DSV4Attention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<DSV4Attention>(new_args, m_config);
}

PagedDSV4Attention::PagedDSV4Attention(const OutputVector& inputs, const DSV4AttentionConfig& config)
    : Op(inputs),
      m_config(config) {
    constructor_validate_and_infer_types();
}

void PagedDSV4Attention::validate_and_infer_types() {
    OV_OP_SCOPE(PagedDSV4Attention_validate_and_infer_types);
    check_config(this, m_config);
    NODE_VALIDATION_CHECK(this, get_input_size() == 11, "PagedDSV4Attention expects 11 inputs, got ", get_input_size());
    const auto type = dsv4::merged_real_type(this, {0, 1});
    for (size_t i = 2; i <= 5; ++i)
        dsv4::check_index_type(this, i);
    dsv4::check_index_type(this, 9);
    const auto q = dsv4::ranked(this, 0, 3);
    const auto kv = dsv4::ranked(this, 1, 2);
    dsv4::ranked(this, 8, 2);
    dsv4::ranked(this, 9, 2);
    dsv4::ranked(this, 10, 1);
    NODE_VALIDATION_CHECK(this, q[2].compatible(kv[1]), "head sizes do not match");
    set_output_type(0, type, q);
}

bool PagedDSV4Attention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(PagedDSV4Attention_visit_attributes);
    visit_config(visitor, m_config);
    return true;
}

std::shared_ptr<Node> PagedDSV4Attention::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(PagedDSV4Attention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<PagedDSV4Attention>(new_args, m_config);
}

}  // namespace ov::op::internal
