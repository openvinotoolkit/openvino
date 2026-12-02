// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/stateless_kv.hpp"

#include <algorithm>

#include "openvino/core/partial_shape.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"

namespace ov::intel_gpu::op {

StatelessKV::StatelessKV(const OutputVector& inputs,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         int64_t window_size,
                         bool has_pos_idx,
                         bool sliding_window_cache,
                         std::optional<bool> force_no_growth)
    : Op(inputs),
      m_concat_axis(concat_axis),
      m_is_seq_len_present_len(is_seq_len_present_len),
      m_window_size(window_size),
      m_has_pos_idx(has_pos_idx),
      m_sliding_window_cache(sliding_window_cache),
      m_force_no_growth(force_no_growth) {}

StatelessKV::StatelessKV(const Output<Node>& past,
                         const Output<Node>& new_token_data,
                         const Output<Node>& seq_len,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         int64_t window_size,
                         bool sliding_window_cache,
                         std::optional<bool> force_no_growth)
    : StatelessKV({past, new_token_data, seq_len}, concat_axis, is_seq_len_present_len, window_size, false, sliding_window_cache, force_no_growth) {
    validate_and_infer_types();
}

StatelessKV::StatelessKV(const Output<Node>& past,
                         const Output<Node>& new_token_data,
                         const Output<Node>& seq_len,
                         const Output<Node>& cur_len,
                         const Output<Node>& total_seq_len,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         int64_t window_size,
                         bool sliding_window_cache,
                         std::optional<bool> force_no_growth)
    : StatelessKV({past, new_token_data, seq_len, cur_len, total_seq_len},
                  concat_axis,
                  is_seq_len_present_len,
                  window_size,
                  false,
                  sliding_window_cache,
                  force_no_growth) {
    validate_and_infer_types();
}

StatelessKV::StatelessKV(const Output<Node>& past,
                         const Output<Node>& new_token_data,
                         const Output<Node>& seq_len,
                         const Output<Node>& pos_idx,
                         int64_t concat_axis,
                         bool is_seq_len_present_len,
                         std::optional<bool> force_no_growth)
    : StatelessKV({past, new_token_data, seq_len, pos_idx}, concat_axis, is_seq_len_present_len, -1, true, false, force_no_growth) {
    validate_and_infer_types();
}

bool StatelessKV::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("concat_axis", m_concat_axis);
    visitor.on_attribute("is_seq_len_present_len", m_is_seq_len_present_len);
    visitor.on_attribute("window_size", m_window_size);
    visitor.on_attribute("has_pos_idx", m_has_pos_idx);
    visitor.on_attribute("sliding_window_cache", m_sliding_window_cache);
    return true;
}

static std::optional<int64_t> get_constant_length(const Output<Node>& input) {
    const auto constant = ov::util::get_constant_from_source(input);
    if (!constant) {
        return std::nullopt;
    }
    const auto element_count = shape_size(constant->get_output_shape(0));
    if (element_count == 0) {
        return std::nullopt;
    }
    OPENVINO_ASSERT(element_count == 1, "[GPU] stateless_kv length input must have a single element");
    return constant->cast_vector<int64_t>().front();
}

void StatelessKV::validate_and_infer_types() {
    const auto input_count = get_input_size();
    if (m_has_pos_idx) {
        OPENVINO_ASSERT(input_count == 4, "[GPU] stateless_kv with pos_idx requires 4 inputs");
    } else {
        OPENVINO_ASSERT(input_count == 3 || input_count == 5,
                        "[GPU] stateless_kv without pos_idx requires 3 inputs or 5 inputs with both cur_len and total_seq_len");
    }
    const auto input_type = get_input_element_type(0);
    const auto& input_shape = get_input_partial_shape(0);
    const auto& append_shape = get_input_partial_shape(1);
    const auto& seq_len_shape = get_input_partial_shape(2);
    const auto& seq_len_dtype = get_input_element_type(2);

    OPENVINO_ASSERT(m_window_size > 0 || m_window_size == -1, "[GPU] stateless_kv window_size is invaliad:", m_window_size);
    OPENVINO_ASSERT(m_window_size == -1 || !m_has_pos_idx, "[GPU] stateless_kv doesn't support window_size together with pos_idx");
    OPENVINO_ASSERT(!m_sliding_window_cache || m_window_size > 0, "[GPU] stateless_kv sliding_window_cache requires window_size > 0");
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

    m_has_query_seqlens = input_count == 5;
    const bool can_force_no_growth = !m_has_query_seqlens && input_shape.is_static() && append_shape.is_static() && input_shape[concat_axis].get_length() > 0;
    if (!m_force_no_growth.has_value()) {
        m_force_no_growth = can_force_no_growth;
    } else if (*m_force_no_growth) {
        OPENVINO_ASSERT(can_force_no_growth,
                        "[GPU] stateless_kv force_no_growth on incompatible inputs: query_Seqlens=",
                        m_has_query_seqlens,
                        " past_shape=",
                        input_shape,
                        " new_token_shape=",
                        append_shape);
    }
    m_past_seq_len.reset();
    m_total_seq_len.reset();
    if (m_has_query_seqlens && !m_sliding_window_cache) {
        const auto total_len_input = input_value(4);
        m_total_seq_len = get_constant_length(total_len_input);
        /*
        if (!m_total_seq_len && ov::util::is_empty_constant_tensor(total_len_input)) {
            m_past_seq_len = get_constant_length(input_value(2));
            if (m_is_seq_len_present_len && m_past_seq_len) {
                const auto new_seq_len = get_constant_length(input_value(3));
                OPENVINO_ASSERT(!new_seq_len || *new_seq_len >= 0, "[GPU] stateless_kv new sequence length must be non-negative");
                m_past_seq_len = new_seq_len ? std::optional<int64_t>{*m_past_seq_len - *new_seq_len} : std::nullopt;
            }
            const auto& append_dim = append_shape[concat_axis];
            if (m_past_seq_len && append_dim.is_static()) {
                m_total_seq_len = *m_past_seq_len + append_dim.get_length();
            }
        }
        */
    }

    std::vector<ov::PartialShape> input_shapes = {input_shape, append_shape};

    auto shapes = shape_infer(this, input_shapes);
    OPENVINO_ASSERT(!get_force_no_growth() || shapes[0].is_static(), "[GPU] stateless_kv force_no_growth requires a static present shape");

    set_output_type(0, input_type, shapes[0]);
    set_output_type(1, input_type, shapes[1]);
}

std::shared_ptr<Node> StatelessKV::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    if (m_has_pos_idx) {
        return std::make_shared<StatelessKV>(new_args.at(0),
                                             new_args.at(1),
                                             new_args.at(2),
                                             new_args.at(3),
                                             m_concat_axis,
                                             m_is_seq_len_present_len,
                                             m_force_no_growth);
    }
    if (new_args.size() == 5) {
        return std::make_shared<StatelessKV>(new_args.at(0),
                                             new_args.at(1),
                                             new_args.at(2),
                                             new_args.at(3),
                                             new_args.at(4),
                                             m_concat_axis,
                                             m_is_seq_len_present_len,
                                             m_window_size,
                                             m_sliding_window_cache,
                                             m_force_no_growth);
    }
    return std::make_shared<StatelessKV>(new_args.at(0),
                                         new_args.at(1),
                                         new_args.at(2),
                                         m_concat_axis,
                                         m_is_seq_len_present_len,
                                         m_window_size,
                                         m_sliding_window_cache,
                                         m_force_no_growth);
}

std::vector<ov::PartialShape> shape_infer(const StatelessKV* op, const std::vector<ov::PartialShape>& input_shapes) {
    const auto concat_axis = op->get_concat_axis();
    OPENVINO_ASSERT(concat_axis >= 0);
    std::vector<ov::PartialShape> out_shapes(2, input_shapes[0]);
    const auto& past_dim = input_shapes[0][concat_axis];
    const auto& append_dim = input_shapes[1][concat_axis];
    auto& present_dim = out_shapes[0][concat_axis];
    auto& sdpa_dim = out_shapes[1][concat_axis];
    const auto past_seq_len = op->get_past_seq_len();
    const auto total_seq_len = op->get_total_seq_len();
    const auto append_len = append_dim.is_static() ? std::optional<int64_t>{append_dim.get_length()} : std::nullopt;

    OPENVINO_ASSERT(!past_seq_len || *past_seq_len >= 0, "[GPU] stateless_kv past_seq_len must be non-negative");
    OPENVINO_ASSERT(!total_seq_len || *total_seq_len > 0, "[GPU] stateless_kv total_seq_len must be positive");
    const auto padded_seq_len = past_seq_len && append_len ? std::optional<int64_t>{*past_seq_len + *append_len} : std::nullopt;

    if (!op->get_sliding_window_cache()) {
        const auto capacity_target = op->has_query_seqlens() ? total_seq_len : padded_seq_len;
        if (op->get_force_no_growth()) {
            OPENVINO_ASSERT(!capacity_target || (past_dim.is_static() && *capacity_target <= past_dim.get_length()),
                            "[GPU] stateless_kv force_no_growth: present actually grows: ",
                            *capacity_target,
                            " over ",
                            past_dim);
        } else if (past_dim.is_static() && capacity_target) {
            const auto capacity = std::max(past_dim.get_length(), *capacity_target);
            OPENVINO_ASSERT(!padded_seq_len || *padded_seq_len <= capacity,
                            "[GPU] stateless_kv present cache cannot hold the padded chunk: need ",
                            *padded_seq_len,
                            " but capacity ",
                            capacity);
            present_dim = Dimension{capacity};
        } else {
            present_dim = Dimension::dynamic();
        }
    }

    sdpa_dim = Dimension::dynamic();
    if (padded_seq_len) {
        const auto window_size = op->get_window_size();
        sdpa_dim = Dimension{window_size > 0 ? std::min(*padded_seq_len, *append_len + window_size - 1) : *padded_seq_len};
    }

    return out_shapes;
}

}  // namespace ov::intel_gpu::op
