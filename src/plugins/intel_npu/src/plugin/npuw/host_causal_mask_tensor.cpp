// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "host_causal_mask_tensor.hpp"

#include <algorithm>
#include <vector>

#include "openvino/core/except.hpp"

namespace ov {
namespace npuw {
namespace runtime {
namespace host_flash_attention {
namespace {

constexpr float host_mask_hidden_value = -65504.0f;

template <typename T>
bool host_column_visible_typed(const ov::ITensor& row, size_t column) {
    const auto value = row.data<const T>()[column];
    OPENVINO_ASSERT(value == T(0) || value == T(1),
                    "NPUW_ATTN_HFA_HOST_MASK requires a binary attention_mask row; disable the option with "
                    "NPUW_ATTN_HFA_HOST_MASK=NO");
    return value == T(1);
}

bool host_column_visible(const ov::ITensor& row, size_t column) {
    const auto dtype = row.get_element_type();
    if (dtype == ov::element::i64)
        return host_column_visible_typed<int64_t>(row, column);
    if (dtype == ov::element::i32)
        return host_column_visible_typed<int32_t>(row, column);
    if (dtype == ov::element::f16)
        return host_column_visible_typed<ov::float16>(row, column);
    if (dtype == ov::element::bf16)
        return host_column_visible_typed<ov::bfloat16>(row, column);
    if (dtype == ov::element::f32)
        return host_column_visible_typed<float>(row, column);
    if (dtype == ov::element::f64)
        return host_column_visible_typed<double>(row, column);
    OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: unsupported row dtype ",
                   dtype,
                   "; disable the option with NPUW_ATTN_HFA_HOST_MASK=NO");
}

void validate_host_row_shape(const ov::ITensor& row) {
    const auto& shape = row.get_shape();
    OPENVINO_ASSERT(row.is_continuous() && (shape.size() == 2 || shape.size() == 4) && shape.back() == row.get_size(),
                    "NPUW_ATTN_HFA_HOST_MASK requires a single contiguous attention_mask row; disable the option with "
                    "NPUW_ATTN_HFA_HOST_MASK=NO");
}

}  // namespace

HostCausalMaskTensor::HostCausalMaskTensor(const ov::element::Type& dtype,
                                           const ov::Shape& shape,
                                           size_t chunk_length,
                                           RowProvider row,
                                           HistoryProvider history)
    : m_dtype(dtype),
      m_shape(shape),
      m_chunk_length(chunk_length),
      m_strides(shape.size() == 4 ? ov::Strides{shape[2] * shape[3] * dtype.size(),
                                                shape[2] * shape[3] * dtype.size(),
                                                shape[3] * dtype.size(),
                                                dtype.size()}
                                  : ov::Strides{}),
      m_row(std::move(row)),
      m_history(std::move(history)) {
    OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] > 0 && shape[2] <= chunk_length &&
                        chunk_length < shape[3] && m_row && m_history,
                    "NPUW_ATTN_HFA_HOST_MASK: invalid tensor shape or providers");
}

void HostCausalMaskTensor::set_shape(ov::Shape) {
    OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: the host mask shape is fixed");
}

const ov::element::Type& HostCausalMaskTensor::get_element_type() const {
    return m_dtype;
}

const ov::Shape& HostCausalMaskTensor::get_shape() const {
    return m_shape;
}

const ov::Strides& HostCausalMaskTensor::get_strides() const {
    return m_strides;
}

const ov::AnyMap& HostCausalMaskTensor::get_properties() const {
    static const ov::AnyMap properties;
    return properties;
}

const std::string& HostCausalMaskTensor::get_device_name() const {
    static const std::string device = "NPUW_HOST_MASK";
    return device;
}

ov::SoPtr<ov::ITensor> HostCausalMaskTensor::current_row() const {
    auto row = m_row();
    OPENVINO_ASSERT(row, "NPUW_ATTN_HFA_HOST_MASK: missing attention_mask row");
    validate_host_row_shape(*row);
    OPENVINO_ASSERT(row->get_size() == m_shape[3], "NPUW_ATTN_HFA_HOST_MASK: attention_mask row size changed");
    return row;
}

size_t HostCausalMaskTensor::history_length() const {
    const auto history = m_history();
    OPENVINO_ASSERT(history >= 0, "NPUW_ATTN_HFA_HOST_MASK: invalid history size");
    return static_cast<size_t>(history);
}

template <typename T>
void HostCausalMaskTensor::fill_region(T* data,
                                       size_t r0,
                                       size_t c0,
                                       size_t rows,
                                       size_t columns,
                                       const std::vector<bool>& visible,
                                       size_t first_visible,
                                       bool past_visible) const {
    const auto past = m_shape[3] - m_chunk_length;
    const auto end = c0 + columns;
    std::vector<T> base(columns);
    for (size_t c = 0; c < columns; ++c) {
        base[c] = visible[c] ? T(0) : T(host_mask_hidden_value);
    }
    const auto past_end = std::clamp(past, c0, end);
    for (size_t r = 0; r < rows; ++r) {
        const auto position = m_chunk_length - m_shape[2] + r0 + r;
        auto* row = data + r * columns;
        if (!past_visible && first_visible > position) {
            // A query row must not be fully masked: it sees the whole current chunk.
            std::copy(base.begin(), base.begin() + (past_end - c0), row);
            std::fill(row + (past_end - c0), row + columns, T(0));
            continue;
        }
        const auto causal_end = std::clamp(past + position + 1, c0, end);
        std::copy(base.begin(), base.begin() + (causal_end - c0), row);
        std::fill(row + (causal_end - c0), row + columns, T(host_mask_hidden_value));
    }
}

void HostCausalMaskTensor::copy_to(const std::shared_ptr<ov::ITensor>& dst) const {
    copy_to(dst, 0, 0, m_shape);
}

void HostCausalMaskTensor::copy_to(const std::shared_ptr<ov::ITensor>& dst,
                                   size_t src_offset,
                                   size_t dst_offset,
                                   const ov::Shape& roi_shape) const {
    const auto& region = roi_shape.empty() ? m_shape : roi_shape;
    OPENVINO_ASSERT(dst && dst_offset == 0 && dst->is_continuous() && dst->get_element_type() == m_dtype &&
                        src_offset % m_dtype.size() == 0 && region.size() == 4 && region[0] == 1 && region[1] == 1 &&
                        region[2] > 0 && region[3] > 0,
                    "NPUW_ATTN_HFA_HOST_MASK: invalid mask region");
    const auto elem = src_offset / m_dtype.size();
    const auto r0 = elem / m_shape[3];
    const auto c0 = elem % m_shape[3];
    const auto rows = region[2];
    const auto columns = region[3];
    OPENVINO_ASSERT(
        r0 < m_shape[2] && rows <= m_shape[2] - r0 && columns <= m_shape[3] - c0 && dst->get_size() == rows * columns,
        "NPUW_ATTN_HFA_HOST_MASK: invalid mask region coordinates");
    const auto past = m_shape[3] - m_chunk_length;
    const auto history = std::min(history_length(), past);
    const auto row = current_row();
    const auto column_visible = [&](size_t c) {
        return (c >= past || c < history) && host_column_visible(*row, c);
    };
    std::vector<bool> visible(columns);
    for (size_t c = 0; c < columns; ++c) {
        visible[c] = column_visible(c0 + c);
    }
    // The fallback for a fully hidden query row changes only chunk columns.
    size_t first_visible = 0;
    if (c0 + columns > past) {
        first_visible = m_chunk_length;
        for (size_t j = 0; j < m_chunk_length; ++j) {
            if (column_visible(past + j)) {
                first_visible = j;
                break;
            }
        }
    }
    bool past_visible = false;
    if (first_visible > m_chunk_length - m_shape[2] + r0) {
        for (size_t c = 0; c < history && !past_visible; ++c) {
            past_visible = column_visible(c);
        }
    }
    if (m_dtype == ov::element::f16)
        fill_region(dst->data<ov::float16>(), r0, c0, rows, columns, visible, first_visible, past_visible);
    else if (m_dtype == ov::element::f32)
        fill_region(dst->data<float>(), r0, c0, rows, columns, visible, first_visible, past_visible);
    else if (m_dtype == ov::element::bf16)
        fill_region(dst->data<ov::bfloat16>(), r0, c0, rows, columns, visible, first_visible, past_visible);
    else if (m_dtype == ov::element::f64)
        fill_region(dst->data<double>(), r0, c0, rows, columns, visible, first_visible, past_visible);
    else
        OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: unsupported tile dtype ", m_dtype);
}

}  // namespace host_flash_attention
}  // namespace runtime
}  // namespace npuw
}  // namespace ov
