// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "openvino/runtime/itensor.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov {
namespace npuw {
namespace runtime {
namespace host_flash_attention {

// One instance per infer request and mask dtype. Not thread-safe.
class HostMaskTensor final : public ov::ITensor {
public:
    using RowProvider = std::function<ov::SoPtr<ov::ITensor>()>;
    using HistoryProvider = std::function<int64_t()>;
    using AllocatorFn =
        std::function<ov::SoPtr<ov::ITensor>(const ov::element::Type&, const ov::Shape&, const std::string&)>;

    enum class PastTileClass { Masked, Visible, Mixed };

    HostMaskTensor(const ov::element::Type& dtype, size_t columns, RowProvider row, HistoryProvider history);

    void set_shape(ov::Shape shape) override;
    const ov::element::Type& get_element_type() const override;
    const ov::Shape& get_shape() const override;
    const ov::Strides& get_strides() const override;
    using ov::ITensor::data;
    void* data() override;
    const void* data() const override;
    void* data_rw() override;
    void* data(const ov::element::Type& type) override;
    const void* data(const ov::element::Type& type) const override;
    void* data_rw(const ov::element::Type& type) override;

    PastTileClass past_tile_class(size_t offset, size_t length, size_t past_total_length) const;
    ov::SoPtr<ov::ITensor> tile(size_t offset,
                                size_t length,
                                size_t rows,
                                size_t query_size,
                                size_t past_total_length,
                                bool final,
                                const AllocatorFn& allocator,
                                const std::string& device);

private:
    struct TileKey {
        size_t query_size;
        size_t rows;
        size_t columns;
        bool final;
        size_t begin;
        size_t end;
        bool past_has_visible_column;

        bool operator==(const TileKey& other) const;
    };
    struct TileBuffer {
        ov::SoPtr<ov::ITensor> tensor;
        std::optional<TileKey> key;
    };

    static std::pair<size_t, size_t> visible_columns(const TileKey& key, size_t row);
    template <typename T>
    static void fill_tile(const TileKey& key, T* data, const TileKey* previous);
    void update_tile(const TileKey& key, const ov::SoPtr<ov::ITensor>& tile, const TileKey* previous);
    template <typename T>
    void refresh_row(const ov::ITensor& row) const;
    ov::SoPtr<ov::ITensor> current_row() const;
    size_t history_length() const;

    const ov::SoPtr<ov::ITensor> m_row_buffer;
    RowProvider m_row;
    HistoryProvider m_history;
    // Keyed by device, rows and columns.
    using TilePool = std::map<std::tuple<std::string, size_t, size_t>, TileBuffer>;
    TilePool m_final_tiles;
    TilePool m_past_tiles;
};

}  // namespace host_flash_attention
}  // namespace runtime
}  // namespace npuw
}  // namespace ov
