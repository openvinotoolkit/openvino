// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_mem.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/iremote_tensor.hpp"

namespace intel_npu {

class ZeroRemoteTensor final : public ov::IRemoteTensor {
public:
    ZeroRemoteTensor(const std::shared_ptr<ov::IRemoteContext>& context,
                     const std::shared_ptr<ZeroContext>& init_structs,
                     const ov::element::Type& element_type,
                     const ov::Shape& shape,
                     ov::intel_npu::TensorType zero_tensor_type = ov::intel_npu::TensorType::BINDED,
                     ov::intel_npu::MemType memory_type = ov::intel_npu::MemType::L0_INTERNAL_BUF,
                     const void* memory = nullptr,
                     const std::optional<ov::intel_npu::FileDescriptor>& file_desc = std::nullopt,
                     std::optional<size_t> import_size = std::nullopt);

    /**
     * @brief Returns additional information associated with tensor
     * @return Map of property names to properties
     */
    const ov::AnyMap& get_properties() const override;

    /**
     * @brief Returns device name
     * @return Device name
     */
    const std::string& get_device_name() const override;

    /**
     * @brief Set new shape for tensor
     * @note Allocation of a bigger tensor is not possible
     * @param shape A new shape
     */
    void set_shape(ov::Shape shape) override;

    /**
     * @return A tensor element type
     */
    const ov::element::Type& get_element_type() const override;

    /**
     * @return A tensor shape
     */
    const ov::Shape& get_shape() const override;

    /**
     * @return Tensor's strides in bytes
     */
    const ov::Strides& get_strides() const override;

    void copy_to(const std::shared_ptr<ov::ITensor>& dst,
                 size_t src_offset,
                 size_t dst_offset,
                 const ov::Shape& roi_shape) const override;

    void copy_from(const std::shared_ptr<const ov::ITensor>& src,
                   size_t src_offset,
                   size_t dst_offset,
                   const ov::Shape& roi_shape) override;

    /**
     * @return The remote context
     */
    std::shared_ptr<ov::IRemoteContext> get_context() const;

    void* get_original_memory() const;
    ze_context_handle_t get_zero_context_handle() const;

    ~ZeroRemoteTensor() override;

private:
    void allocate(const size_t bytes);
    bool is_allocated() const noexcept;
    void update_strides();
    void update_properties();
    void copy_file_data_to_level_zero_memory(const size_t size_to_read);

    std::shared_ptr<ov::IRemoteContext> _context;
    std::shared_ptr<ZeroContext> _init_structs;

    ov::element::Type _element_type;
    ov::Shape _shape;
    ov::Shape _capacity;
    ov::Strides _strides{};
    ov::AnyMap _properties;

    Logger _logger;

    ov::intel_npu::TensorType _tensor_type;
    ov::intel_npu::MemType _mem_type;
    std::optional<ov::intel_npu::FileDescriptor> _file_descriptor;
    const void* _mem = nullptr;
    void* _data = nullptr;

    ov::Tensor _mmap_tensor;
    std::shared_ptr<ZeroMem> _host_memory;
};

/**
 * @brief The address of the data of a tensor in the memory the driver sees. The memory handle for the remote tensors
 * that are not level zero ones, the data pointer for the others.
 */
void* get_tensor_data_ptr(const std::shared_ptr<ov::ITensor>& tensor);

inline bool is_remote_tensor(const std::shared_ptr<ov::ITensor>& tensor) {
    return std::dynamic_pointer_cast<ZeroRemoteTensor>(tensor) != nullptr;
}

}  // namespace intel_npu
