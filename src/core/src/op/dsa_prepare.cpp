// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/dsa_prepare.hpp"

#include <algorithm>

#include "itt.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"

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

    std::vector<PartialShape> shapes;
    for (size_t i = 0; i < InputIdx::COUNT; ++i)
        shapes.push_back(get_input_partial_shape(i));
    std::optional<std::vector<int64_t>> lengths;
    if (const auto key_length = ov::as_type_ptr<v0::Constant>(get_input_node_shared_ptr(InputIdx::KEY_LENGTH)))
        lengths = key_length->cast_vector<int64_t>();
    const auto outputs = infer_output_shapes(shapes, lengths);
    for (size_t i = 0; i < outputs.size(); ++i)
        set_output_type(i, data_et, outputs[i]);
}

std::vector<PartialShape> DSAPrepare::infer_output_shapes(const std::vector<PartialShape>& shapes,
                                                          const std::optional<std::vector<int64_t>>& lengths) const {
    NODE_VALIDATION_CHECK(this, shapes.size() == InputIdx::COUNT, "Expected five DSAPrepare input shapes");
    const auto& raw_ps = shapes.at(InputIdx::RAW_INDEX_KEYS);
    const auto& past_blocks_ps = shapes.at(InputIdx::PAST_BLOCK_INDEX_KEYS);
    const auto& key_length_ps = shapes.at(InputIdx::KEY_LENGTH);
    const auto& past_raw_ps = shapes.at(InputIdx::PAST_INCOMPLETE_RAW_KEYS);
    const auto& bias_ps = shapes.at(InputIdx::POOL_BIAS);
    NODE_VALIDATION_CHECK(this,
                          raw_ps.rank().compatible(3),
                          "DSAPrepare expects raw_index_keys shaped [N, L, 2*Di], got ",
                          raw_ps);
    NODE_VALIDATION_CHECK(this,
                          past_blocks_ps.rank().compatible(3),
                          "DSAPrepare expects past_block_index_keys shaped [N, Bp, Di], got ",
                          past_blocks_ps);
    NODE_VALIDATION_CHECK(this,
                          key_length_ps.rank().compatible(1),
                          "DSAPrepare expects key_length shaped [N] or [1], got ",
                          key_length_ps);
    NODE_VALIDATION_CHECK(this,
                          past_raw_ps.compatible(ov::PartialShape{-1, m_key_block_size - 1, -1}),
                          "DSAPrepare expects past_incomplete_raw_keys shaped [N, key_block_size-1, 2*Di], got ",
                          past_raw_ps);
    NODE_VALIDATION_CHECK(this,
                          bias_ps.compatible(ov::PartialShape{-1, m_key_block_size}),
                          "DSAPrepare expects pool_bias shaped [Di, key_block_size], got ",
                          bias_ps);

    // The batch, the row width 2*Di and the head size Di are each merged over every input that carries them, and
    // the two widths are reconciled only afterwards: either one may be known from a state or the bias alone.
    ov::Dimension batch, raw_width, head_size;
    const auto merge = [this](ov::Dimension& dst, const ov::PartialShape& ps, size_t axis, const char* what) {
        if (ps.rank().is_static()) {
            NODE_VALIDATION_CHECK(this,
                                  ov::Dimension::merge(dst, dst, ps[axis]),
                                  "DSAPrepare: the inputs disagree on ",
                                  what,
                                  ", got ",
                                  ps[axis],
                                  " after ",
                                  dst);
        }
    };
    merge(batch, raw_ps, 0, "the batch");
    merge(batch, past_blocks_ps, 0, "the batch");
    merge(batch, past_raw_ps, 0, "the batch");
    merge(raw_width, raw_ps, 2, "the [key | gate] row width");
    merge(raw_width, past_raw_ps, 2, "the [key | gate] row width");
    merge(head_size, past_blocks_ps, 2, "the head size");
    merge(head_size, bias_ps, 0, "the head size");
    if (raw_width.is_static()) {
        NODE_VALIDATION_CHECK(this,
                              raw_width.get_length() % 2 == 0,
                              "DSAPrepare expects [key | gate] rows of an even width, got ",
                              raw_width);
        NODE_VALIDATION_CHECK(this,
                              ov::Dimension::merge(head_size, head_size, ov::Dimension(raw_width.get_length() / 2)),
                              "DSAPrepare expects rows of width 2*Di, got a row width of ",
                              raw_width,
                              " for the head size ",
                              head_size);
    } else {
        NODE_VALIDATION_CHECK(this,
                              ov::Dimension::merge(head_size, head_size, raw_width / 2) &&
                                  ov::Dimension::merge(raw_width, raw_width, head_size * 2),
                              "DSAPrepare expects rows of width 2*Di, got a row width of ",
                              raw_width,
                              " for the head size ",
                              head_size);
    }
    NODE_VALIDATION_CHECK(
        this,
        key_length_ps.rank().is_dynamic() || key_length_ps[0].compatible(1) || key_length_ps[0].compatible(batch),
        "DSAPrepare expects key_length of size 1 or the batch, got ",
        key_length_ps);

    // The number of complete blocks of the longest sequence is known only from the key_length values.
    ov::Dimension num_blocks = ov::Dimension::dynamic();
    if (lengths) {
        int64_t longest = 0;
        int64_t cached = 0;
        const bool new_tokens_known = raw_ps.rank().is_static() && raw_ps[1].is_static();
        for (const auto length : *lengths) {
            NODE_VALIDATION_CHECK(this, length >= 0, "DSAPrepare expects non-negative key_length values, got ", length);
            NODE_VALIDATION_CHECK(this,
                                  raw_ps.rank().is_dynamic() || length >= raw_ps[1].get_min_length(),
                                  "DSAPrepare expects key_length at least the number of new rows");
            longest = std::max(longest, length / m_key_block_size);
            if (new_tokens_known) {
                const auto past = length - raw_ps[1].get_length();
                cached = std::max(cached, past > 0 ? past / m_key_block_size : 0);
            }
        }
        num_blocks = ov::Dimension(longest);
        if (new_tokens_known && past_blocks_ps.rank().is_static() && past_blocks_ps[1].is_static()) {
            NODE_VALIDATION_CHECK(this,
                                  past_blocks_ps[1].get_length() >= cached,
                                  "DSAPrepare expects past_block_index_keys to cover the complete blocks of the "
                                  "past tokens, at least ",
                                  cached,
                                  ", got ",
                                  past_blocks_ps[1]);
        }
    }

    return {{batch, num_blocks, head_size}, {batch, m_key_block_size - 1, raw_width}};
}

}  // namespace ov::op::internal
