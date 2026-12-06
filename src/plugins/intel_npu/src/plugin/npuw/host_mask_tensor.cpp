// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "host_mask_tensor.hpp"

#include <algorithm>

#include "openvino/core/except.hpp"
#include "openvino/runtime/make_tensor.hpp"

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

HostMaskTensor::HostMaskTensor(const ov::element::Type& dtype, size_t columns, RowProvider row, HistoryProvider history)
    : m_row_buffer(ov::make_tensor(dtype, ov::Shape{1, 1, 1, columns})),
      m_row(std::move(row)),
      m_history(std::move(history)) {
    OPENVINO_ASSERT(columns > 0 && m_row && m_history, "NPUW_ATTN_HFA_HOST_MASK: invalid tensor providers");
    update_tile({1, 1, columns, false, 0, 0, false}, m_row_buffer, nullptr);
}

void HostMaskTensor::set_shape(ov::Shape) {
    OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: the host mask shape is fixed");
}

const ov::element::Type& HostMaskTensor::get_element_type() const {
    return m_row_buffer->get_element_type();
}

const ov::Shape& HostMaskTensor::get_shape() const {
    return m_row_buffer->get_shape();
}

const ov::Strides& HostMaskTensor::get_strides() const {
    return m_row_buffer->get_strides();
}

ov::SoPtr<ov::ITensor> HostMaskTensor::current_row() const {
    auto row = m_row();
    OPENVINO_ASSERT(row, "NPUW_ATTN_HFA_HOST_MASK: missing attention_mask row");
    validate_host_row_shape(*row);
    OPENVINO_ASSERT(row->get_size() == get_size(), "NPUW_ATTN_HFA_HOST_MASK: attention_mask row size changed");
    return row;
}

template <typename T>
void HostMaskTensor::refresh_row(const ov::ITensor& row) const {
    auto* buffer = m_row_buffer->data<T>();
    for (size_t c = 0; c < get_size(); ++c) {
        const T value = host_column_visible(row, c) ? T(0) : T(host_mask_hidden_value);
        if (buffer[c] != value) {
            buffer[c] = value;
        }
    }
}

const void* HostMaskTensor::data() const {
    const auto row = current_row();
    const auto dtype = get_element_type();
    if (dtype == ov::element::f16)
        refresh_row<ov::float16>(*row);
    else if (dtype == ov::element::f32)
        refresh_row<float>(*row);
    else if (dtype == ov::element::bf16)
        refresh_row<ov::bfloat16>(*row);
    else if (dtype == ov::element::f64)
        refresh_row<double>(*row);
    return m_row_buffer->data();
}

void* HostMaskTensor::data() {
    return const_cast<void*>(static_cast<const HostMaskTensor&>(*this).data());
}

void* HostMaskTensor::data_rw() {
    return data();
}

const void* HostMaskTensor::data(const ov::element::Type& type) const {
    data();
    return static_cast<const ov::ITensor&>(*m_row_buffer).data(type);
}

void* HostMaskTensor::data(const ov::element::Type& type) {
    return const_cast<void*>(static_cast<const HostMaskTensor&>(*this).data(type));
}

void* HostMaskTensor::data_rw(const ov::element::Type& type) {
    return data(type);
}

size_t HostMaskTensor::history_length() const {
    const auto history = m_history();
    OPENVINO_ASSERT(history >= 0, "NPUW_ATTN_HFA_HOST_MASK: invalid history size");
    return static_cast<size_t>(history);
}

HostMaskTensor::PastTileClass HostMaskTensor::past_tile_class(size_t offset,
                                                              size_t length,
                                                              size_t past_total_length) const {
    OPENVINO_ASSERT(length > 0 && offset <= past_total_length && length <= past_total_length - offset,
                    "NPUW_ATTN_HFA_HOST_MASK: invalid past tile coordinates");
    const auto history = std::min(history_length(), past_total_length);
    return offset >= history            ? PastTileClass::Masked
           : length <= history - offset ? PastTileClass::Visible
                                        : PastTileClass::Mixed;
}

bool HostMaskTensor::TileKey::operator==(const TileKey& other) const {
    return query_size == other.query_size && rows == other.rows && columns == other.columns && final == other.final &&
           begin == other.begin && end == other.end && past_has_visible_column == other.past_has_visible_column;
}

std::pair<size_t, size_t> HostMaskTensor::visible_columns(const TileKey& key, size_t row) {
    const auto position = key.query_size - key.rows + row;
    if (key.final && !key.past_has_visible_column && key.begin > position) {
        return {0, key.columns};
    }
    return {key.begin, key.final ? std::max(key.begin, std::min(key.end, position + 1)) : key.end};
}

template <typename T>
void HostMaskTensor::fill_tile(const TileKey& key, T* data, const TileKey* previous) {
    for (size_t r = 0; r < key.rows; ++r) {
        const auto visible = visible_columns(key, r);
        auto* row = data + r * key.columns;
        if (!previous) {
            std::fill(row, row + visible.first, T(host_mask_hidden_value));
            std::fill(row + visible.first, row + visible.second, T(0));
            std::fill(row + visible.second, row + key.columns, T(host_mask_hidden_value));
            continue;
        }
        const auto old_visible = visible_columns(*previous, r);
        auto fill_difference = [&](const auto& range, const auto& other, T value) {
            std::fill(row + range.first, row + std::clamp(other.first, range.first, range.second), value);
            std::fill(row + std::clamp(other.second, range.first, range.second), row + range.second, value);
        };
        fill_difference(old_visible, visible, T(host_mask_hidden_value));
        fill_difference(visible, old_visible, T(0));
    }
}

void HostMaskTensor::update_tile(const TileKey& key, const ov::SoPtr<ov::ITensor>& tile, const TileKey* previous) {
    OPENVINO_ASSERT(key.rows > 0 && key.rows <= key.query_size && key.begin <= key.end && key.end <= key.columns &&
                        (!key.final || key.columns == key.query_size) && tile && tile->is_continuous() &&
                        tile->get_element_type() == get_element_type() &&
                        tile->get_shape() == ov::Shape({1, 1, key.rows, key.columns}),
                    "NPUW_ATTN_HFA_HOST_MASK: invalid mask tile");
    const auto dtype = get_element_type();
    if (dtype == ov::element::f16)
        fill_tile(key, tile->data<ov::float16>(), previous);
    else if (dtype == ov::element::f32)
        fill_tile(key, tile->data<float>(), previous);
    else if (dtype == ov::element::bf16)
        fill_tile(key, tile->data<ov::bfloat16>(), previous);
    else if (dtype == ov::element::f64)
        fill_tile(key, tile->data<double>(), previous);
    else
        OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: unsupported tile dtype ", dtype);
}

ov::SoPtr<ov::ITensor> HostMaskTensor::tile(size_t offset,
                                            size_t length,
                                            size_t rows,
                                            size_t query_size,
                                            size_t past_total_length,
                                            bool final,
                                            const AllocatorFn& allocator,
                                            const std::string& device) {
    OPENVINO_ASSERT(length > 0 && rows > 0 && rows <= query_size && query_size <= get_size() &&
                        past_total_length <= get_size() - query_size,
                    "NPUW_ATTN_HFA_HOST_MASK: invalid tile coordinates");
    const auto history = std::min(history_length(), past_total_length);
    TileKey key{query_size, rows, length, final, 0, 0, history > 0};
    if (final) {
        OPENVINO_ASSERT(length == query_size, "NPUW_ATTN_HFA_HOST_MASK: invalid final tile coordinates");
        const auto row = current_row();
        bool seen_visible = false;
        for (size_t c = get_size() - query_size; c < get_size(); ++c) {
            const bool visible = host_column_visible(*row, c);
            OPENVINO_ASSERT(
                !seen_visible || visible,
                "NPUW_ATTN_HFA_HOST_MASK requires left padding in the current chunk; disable the option with "
                "NPUW_ATTN_HFA_HOST_MASK=NO");
            seen_visible |= visible;
            key.begin += !visible;
        }
        key.end = query_size;
    } else {
        OPENVINO_ASSERT(offset <= past_total_length && length <= past_total_length - offset,
                        "NPUW_ATTN_HFA_HOST_MASK: invalid past tile coordinates");
        key.end = offset < history ? std::min(length, history - offset) : 0;
    }
    auto& buffer = (final ? m_final_tiles : m_past_tiles)[{device, rows, length}];
    if (!buffer.tensor) {
        buffer.tensor = allocator(get_element_type(), {1, 1, rows, length}, device);
    }
    if (!buffer.key || !(*buffer.key == key)) {
        update_tile(key, buffer.tensor, buffer.key ? &*buffer.key : nullptr);
        buffer.key = key;
    }
    return buffer.tensor;
}

}  // namespace host_flash_attention
}  // namespace runtime
}  // namespace npuw
}  // namespace ov
