// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/stateless_kv.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/validation_util.hpp"

#include <algorithm>

namespace ov::intel_gpu::op {

StatelessKV::StatelessKV(const OutputVector& inputs,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         int64_t window_size,
                         bool has_pos_idx,
                         bool sliding_window_cache,
                         bool has_min_present_len)
    : Op(inputs),
      m_concat_axis(concat_axis),
      m_is_seq_len_present_len(is_seq_len_present_len),
      m_window_size(window_size),
      m_has_pos_idx(has_pos_idx),
      m_sliding_window_cache(sliding_window_cache),
      m_has_min_present_len(has_min_present_len) {}

StatelessKV::StatelessKV(const Output<Node>& past,
                         const Output<Node>& new_token_data,
                         const Output<Node>& seq_len,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         int64_t window_size,
                         bool sliding_window_cache)
    : StatelessKV({past, new_token_data, seq_len}, concat_axis, is_seq_len_present_len, window_size, false, sliding_window_cache) {
    validate_and_infer_types();
}

StatelessKV::StatelessKV(const Output<Node>& past,
                         const Output<Node>& new_token_data,
                         const Output<Node>& seq_len,
                         const Output<Node>& cur_len,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         int64_t window_size,
                         bool sliding_window_cache)
    : StatelessKV({past, new_token_data, seq_len, cur_len}, concat_axis, is_seq_len_present_len, window_size, false, sliding_window_cache) {
    validate_and_infer_types();
}

StatelessKV::StatelessKV(const Output<Node>& past,
                         const Output<Node>& new_token_data,
                         const Output<Node>& seq_len,
                         const Output<Node>& pos_idx,
                         int64_t concat_axis,
                         bool is_seq_len_present_len)
    : StatelessKV({past, new_token_data, seq_len, pos_idx}, concat_axis, is_seq_len_present_len, -1, true) {
    validate_and_infer_types();
}

StatelessKV::StatelessKV(const Output<Node>& past,
                         const Output<Node>& new_token_data,
                         const Output<Node>& seq_len,
                         const Output<Node>& min_present_len,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         MinPresentLenTag /*tag*/)
    : StatelessKV({past, new_token_data, seq_len, min_present_len}, concat_axis, is_seq_len_present_len, -1, false, false, true) {
    validate_and_infer_types();
}

bool StatelessKV::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("concat_axis", m_concat_axis);
    visitor.on_attribute("is_seq_len_present_len", m_is_seq_len_present_len);
    visitor.on_attribute("window_size", m_window_size);
    visitor.on_attribute("has_pos_idx", m_has_pos_idx);
    visitor.on_attribute("sliding_window_cache", m_sliding_window_cache);
    visitor.on_attribute("has_min_present_len", m_has_min_present_len);
    return true;
}

void StatelessKV::validate_and_infer_types() {
    const auto input_type = get_input_element_type(0);
    const auto& input_shape = get_input_partial_shape(0);
    const auto& append_shape = get_input_partial_shape(1);
    const auto& seq_len_shape = get_input_partial_shape(2);
    const auto& seq_len_dtype = get_input_element_type(2);

    OPENVINO_ASSERT(m_window_size > 0 || m_window_size == -1, "[GPU] stateless_kv window_size is invaliad:", m_window_size);
    OPENVINO_ASSERT(m_window_size == -1 || !m_has_pos_idx,
                    "[GPU] stateless_kv doesn't support window_size together with pos_idx");
    OPENVINO_ASSERT(!m_sliding_window_cache || m_window_size > 0, "[GPU] stateless_kv sliding_window_cache requires window_size > 0");
    OPENVINO_ASSERT(!m_has_min_present_len || (!m_has_pos_idx && m_window_size == -1 && !m_sliding_window_cache),
                    "[GPU] stateless_kv min_present_len cannot be combined with pos_idx, window_size, or sliding_window_cache");
    if (m_has_min_present_len) {
        OPENVINO_ASSERT(get_input_size() == 4, "[GPU] stateless_kv with min_present_len requires 4 inputs");
        const auto& min_present_len_shape = get_input_partial_shape(3);
        const auto& min_present_len_dtype = get_input_element_type(3);
        OPENVINO_ASSERT(min_present_len_dtype.is_integral_number() && min_present_len_dtype != element::Type_t::u64,
                        "[GPU] stateless_kv requires min_present_len to be an integer number");
        OPENVINO_ASSERT(min_present_len_shape.is_static() && shape_size(min_present_len_shape.get_shape()) == 1,
                        "[GPU] stateless_kv requires min_present_len to be static shape with single element");
    }
    OPENVINO_ASSERT(input_shape.rank().is_static() && append_shape.rank().is_static(), "[GPU] stateless_kv requires static input rank");
    OPENVINO_ASSERT(input_shape.rank() == append_shape.rank(), "[GPU] stateless_kv requires input and new_token being the same rank");
    OPENVINO_ASSERT(seq_len_dtype.is_integral_number() && seq_len_dtype != element::Type_t::u64, "[GPU] stateless_kv requires seq_len to be an integer number");
    OPENVINO_ASSERT(seq_len_shape.is_static() && shape_size(seq_len_shape.get_shape()) == 1,
                    "[GPU] stateless_kv requires seq_len to be static shape with single element");
    const auto concat_axis = ov::util::normalize(m_concat_axis, append_shape.rank().get_length());
    OPENVINO_ASSERT(concat_axis >= 0 && static_cast<size_t>(concat_axis) < static_cast<size_t>(input_shape.rank().get_length()),
                    "[GPU] stateless_kv concat_axis exceeds input rank");
    OPENVINO_ASSERT(!m_sliding_window_cache || input_shape[concat_axis].is_dynamic() || m_window_size <= input_shape[concat_axis].get_length(),
                    "[GPU] stateless_kv window_size exceeds cache capacity");
    m_concat_axis = concat_axis;  // pre-compute normalized axis for later use

    std::vector<ov::PartialShape> input_shapes = {input_shape, append_shape};

    auto shapes = shape_infer(this, input_shapes);

    set_output_type(0, input_type, shapes[0]);
    set_output_type(1, input_type, shapes[1]);
}

std::shared_ptr<Node> StatelessKV::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    if (m_has_pos_idx) {
        return std::make_shared<StatelessKV>(new_args.at(0), new_args.at(1), new_args.at(2), new_args.at(3), m_concat_axis, m_is_seq_len_present_len);
    }
    if (m_has_min_present_len) {
        return std::make_shared<StatelessKV>(new_args.at(0),
                                             new_args.at(1),
                                             new_args.at(2),
                                             new_args.at(3),
                                             m_concat_axis,
                                             m_is_seq_len_present_len,
                                             MinPresentLenTag{});
    }
    if (new_args.size() == 4) {
        return std::make_shared<StatelessKV>(new_args.at(0),
                                             new_args.at(1),
                                             new_args.at(2),
                                             new_args.at(3),
                                             m_concat_axis,
                                             m_is_seq_len_present_len,
                                             m_window_size,
                                             m_sliding_window_cache);
    }
    return std::make_shared<StatelessKV>(new_args.at(0),
                                         new_args.at(1),
                                         new_args.at(2),
                                         m_concat_axis,
                                         m_is_seq_len_present_len,
                                         m_window_size,
                                         m_sliding_window_cache);
}

std::vector<ov::PartialShape> shape_infer(const StatelessKV* op, const std::vector<ov::PartialShape>& input_shapes) {
    const auto concat_axis = op->get_concat_axis();
    OPENVINO_ASSERT(concat_axis >= 0);
    std::vector<ov::PartialShape> out_shapes(2, input_shapes[0]);
    auto& full_shape = out_shapes[0];
    auto& trim_shape = out_shapes[1];
    trim_shape[concat_axis] = Dimension{};
    const auto update_offset = op->get_update_offset();

    if (update_offset && input_shapes[0][concat_axis].is_static() && input_shapes[1][concat_axis].is_static()) {
        const auto updated_len = input_shapes[1][concat_axis].get_length() + *update_offset;
        OPENVINO_ASSERT(updated_len >= 0, "[GPU] stateless_kv update offset produces a negative output length");
        const auto windowed_len = input_shapes[1][concat_axis].get_length() + op->get_window_size() - 1;
        if (op->get_sliding_window_cache()) {
            if (op->get_is_capacity_overflow()) {
                OPENVINO_ASSERT(op->get_past_seq_len().has_value(), "[GPU] stateless_kv capacity overflow SWA shape inference requires past_seq_len");
                const auto present_len = *op->get_past_seq_len() + input_shapes[1][concat_axis].get_length();
                trim_shape[concat_axis] = std::min(windowed_len, present_len);
            } else {
                trim_shape[concat_axis] = std::min(windowed_len, updated_len);
            }
        } else {
            const Dimension updated_dim{updated_len};
            if (op->get_window_size() > 0) {
                trim_shape[concat_axis] = Dimension{std::min(windowed_len, updated_len)};
            } else {
                trim_shape[concat_axis] = updated_dim;
            }
            auto full_len = std::max(full_shape[concat_axis].get_length(), updated_len);
            if (const auto min_present_len = op->get_min_present_len()) {
                OPENVINO_ASSERT(*min_present_len >= 0, "[GPU] stateless_kv min_present_len must be non-negative");
                full_len = std::max(full_len, *min_present_len);
            }
            full_shape[concat_axis] = Dimension{full_len};
        }
    } else if (op->get_has_min_present_len()) {
        const auto& past = input_shapes[0][concat_axis];
        full_shape[concat_axis] = Dimension(past.get_min_length(), (past + input_shapes[1][concat_axis]).get_max_length());
    }

    return out_shapes;
}

}  // namespace ov::intel_gpu::op
