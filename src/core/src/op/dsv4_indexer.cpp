// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/dsv4_indexer.hpp"

#include "dsv4_validation.hpp"
#include "itt.hpp"

namespace ov::op::internal {
namespace {

using Mode = DSV4IndexerConfig::CandidateMode;

void visit_config(AttributeVisitor& visitor, DSV4IndexerConfig& config) {
    std::string mode = config.candidate_mode == Mode::select     ? "select"
                       : config.candidate_mode == Mode::restrict ? "restrict"
                                                                 : "none";
    visitor.on_attribute("key_offset", config.key_offset);
    visitor.on_attribute("ratio", config.ratio);
    visitor.on_attribute("top_k", config.top_k);
    visitor.on_attribute("candidate_mode", mode);
    visitor.on_attribute("candidate_block", config.candidate_block);
    visitor.on_attribute("candidate_top_k", config.candidate_top_k);
    config.candidate_mode = mode == "select" ? Mode::select : mode == "restrict" ? Mode::restrict : Mode::none;
}

PartialShape validate(Node* node,
                      const DSV4IndexerConfig& c,
                      size_t base_inputs,
                      size_t token_rank,
                      size_t comp_input,
                      int64_t comp_rank) {
    NODE_VALIDATION_CHECK(node, c.ratio >= 1 && c.top_k >= 1 && c.key_offset >= 0, "invalid DSV4Indexer config");
    if (c.candidate_mode != Mode::none)
        NODE_VALIDATION_CHECK(node,
                              c.candidate_block >= 1 && c.candidate_top_k >= 1,
                              "candidate modes require a positive candidate_block and candidate_top_k");
    const size_t expected = base_inputs + (c.candidate_mode == Mode::restrict ? 1 : 0);
    NODE_VALIDATION_CHECK(node,
                          node->get_input_size() == expected,
                          "expected ",
                          expected,
                          " inputs, got ",
                          node->get_input_size());
    dsv4::merged_real_type(node, {0, 1});
    dsv4::check_real_type(node, comp_input);
    const auto q = dsv4::ranked(node, 0, token_rank + 2);
    dsv4::ranked(node, 1, token_rank + 1);
    const auto comp = dsv4::ranked(node, comp_input, comp_rank);
    if (q[q.size() - 1].is_static() && comp[comp.size() - 1].is_static())
        NODE_VALIDATION_CHECK(node,
                              c.key_offset + q[q.size() - 1].get_length() <= comp[comp.size() - 1].get_length(),
                              "index keys exceed the compressed row width");
    if (c.candidate_mode == Mode::restrict) {
        dsv4::check_index_type(node, expected - 1);
        dsv4::ranked(node, expected - 1, token_rank + 1);
    }
    return q;
}

void set_outputs(Node* node, const DSV4IndexerConfig& c, const std::vector<Dimension>& tokens) {
    node->set_output_size(c.candidate_mode == Mode::select ? 2 : 1);
    auto selected = tokens;
    selected.emplace_back(c.top_k);
    node->set_output_type(0, element::i32, PartialShape(selected));
    if (c.candidate_mode == Mode::select) {
        auto candidates = tokens;
        candidates.emplace_back(c.candidate_top_k);
        node->set_output_type(1, element::i32, PartialShape(candidates));
    }
}

}  // namespace

DSV4Indexer::DSV4Indexer(const OutputVector& inputs, const DSV4IndexerConfig& config) : Op(inputs), m_config(config) {
    constructor_validate_and_infer_types();
}

void DSV4Indexer::validate_and_infer_types() {
    OV_OP_SCOPE(DSV4Indexer_validate_and_infer_types);
    const auto q = validate(this, m_config, 4, 2, 2, 3);
    dsv4::check_index_type(this, 3);
    dsv4::ranked(this, 3, 2);
    set_outputs(this, m_config, {q[0], q[1]});
}

bool DSV4Indexer::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(DSV4Indexer_visit_attributes);
    visit_config(visitor, m_config);
    return true;
}

std::shared_ptr<Node> DSV4Indexer::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(DSV4Indexer_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<DSV4Indexer>(new_args, m_config);
}

PagedDSV4Indexer::PagedDSV4Indexer(const OutputVector& inputs, const DSV4IndexerConfig& config)
    : Op(inputs),
      m_config(config) {
    constructor_validate_and_infer_types();
}

void PagedDSV4Indexer::validate_and_infer_types() {
    OV_OP_SCOPE(PagedDSV4Indexer_validate_and_infer_types);
    const auto q = validate(this, m_config, 8, 1, 7, 2);
    for (size_t i = 2; i <= 5; ++i)
        dsv4::check_index_type(this, i);
    set_outputs(this, m_config, {q[0]});
}

bool PagedDSV4Indexer::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(PagedDSV4Indexer_visit_attributes);
    visit_config(visitor, m_config);
    return true;
}

std::shared_ptr<Node> PagedDSV4Indexer::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(PagedDSV4Indexer_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<PagedDSV4Indexer>(new_args, m_config);
}

}  // namespace ov::op::internal
