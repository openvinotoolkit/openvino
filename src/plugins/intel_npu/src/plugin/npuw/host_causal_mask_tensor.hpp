// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov {
namespace npuw {
namespace runtime {
namespace host_flash_attention {

// One instance per infer request and mask shape/dtype. Not thread-safe.
class HostCausalMaskTensor final : public ov::IRemoteTensor {
public:
    using RowProvider = std::function<ov::SoPtr<ov::ITensor>()>;
    using HistoryProvider = std::function<int64_t()>;

    HostCausalMaskTensor(const ov::element::Type& dtype,
                         const ov::Shape& shape,
                         size_t chunk_length,
                         RowProvider row,
                         HistoryProvider history);

    void set_shape(ov::Shape shape) override;
    const ov::element::Type& get_element_type() const override;
    const ov::Shape& get_shape() const override;
    const ov::Strides& get_strides() const override;
    const ov::AnyMap& get_properties() const override;
    const std::string& get_device_name() const override;
    void copy_to(const std::shared_ptr<ov::ITensor>& dst) const override;
    void copy_to(const std::shared_ptr<ov::ITensor>& dst,
                 size_t src_offset,
                 size_t dst_offset,
                 const ov::Shape& roi_shape) const override;

private:
    template <typename T>
    void fill_region(T* data,
                     size_t r0,
                     size_t c0,
                     size_t rows,
                     size_t columns,
                     const std::vector<bool>& visible,
                     size_t first_visible,
                     bool past_visible) const;
    ov::SoPtr<ov::ITensor> current_row() const;
    size_t history_length() const;

    const ov::element::Type m_dtype;
    const ov::Shape m_shape;
    const size_t m_chunk_length;
    const ov::Strides m_strides;
    RowProvider m_row;
    HistoryProvider m_history;
};

}  // namespace host_flash_attention
}  // namespace runtime
}  // namespace npuw
}  // namespace ov
