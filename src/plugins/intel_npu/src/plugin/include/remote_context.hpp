// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <string>

#include "intel_npu/common/npu.hpp"
#include "intel_npu/utils/zero/zero_host_tensor.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_remote_tensor.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"

namespace intel_npu {

class RemoteContextImpl : public ov::IRemoteContext {
public:
    RemoteContextImpl(const ov::SoPtr<IEngineBackend>& engineBackend, const ov::AnyMap& remote_properties = {});

    ~RemoteContextImpl() override = default;

    /**
     * @brief Returns name of a device on which underlying object is allocated.
     * @return A device name string in fully specified format `<device_name>[.<device_id>[.<tile_id>]]` (e.g. GPU.0.1).
     */
    const std::string& get_device_name() const override;

    /**
     * @brief Returns a map of device-specific parameters
     * @return A map of name/Any elements.
     */
    const ov::AnyMap& get_property() const override;

    /**
     * @brief Allocates memory tensor in device memory or wraps user-supplied memory handle
     * using the specified tensor description and low-level device-specific parameters.
     * Returns a pointer to the object that implements the RemoteTensor interface.
     * @param type Defines the element type of the tensor.
     * @param shape Defines the shape of the tensor.
     * @param params Map of the low-level tensor object parameters.
     * @return Pointer to a plugin object that implements the RemoteTensor interface.
     */
    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type,
                                               const ov::Shape& shape,
                                               const ov::AnyMap& params) override;

    /**
     * @brief This method is used to create a host tensor object friendly for the device in current context.
     * @param type Tensor element type.
     * @param shape Tensor shape.
     * @return A tensor instance with device friendly memory.
     */
    ov::SoPtr<ov::ITensor> create_host_tensor(const ov::element::Type type, const ov::Shape& shape) override;

    /**
     * @brief This method is used to create a host tensor object friendly for the device in current context on top of
     * the memory of the given buffer. The memory is imported into the level zero context, it is not copied.
     * The buffer can be an ov::AlignedBuffer or any derived class, e.g. ov::SharedBuffer<T> wrapping memory allocated
     * elsewhere. The returned tensor (ZeroHostTensor) stores the buffer, so the memory stays valid while the tensor
     * exists.
     * @note Limitations:
     *  - Importing user memory requires driver support of the external memory standard allocation import
     *    (see ZeroInitStructsHolder::isExternalMemoryStandardAllocationSupported()), otherwise an exception is thrown.
     *  - The buffer data() must be aligned to the standard page size (4096 bytes) and the buffer size() must be a
     *    multiple of the standard page size, otherwise an exception is thrown. An ov::AlignedBuffer allocated with
     *    the default alignment (64 bytes) or an ov::SharedBuffer over arbitrary memory may not satisfy it: e.g. use
     *    ov::AlignedBuffer(size, 4096) with size multiple of 4096.
     *  - The memory range must not be part of an allocation which already exists in the level zero context (e.g. a
     *    part of a ZeroHostTensor/ZeroRemoteTensor memory) unless it is fully contained in a previously imported
     *    range, otherwise an exception is thrown.
     *  - The buffer memory must not be modified by the user while an inference which uses the tensor is running.
     *  - Tensors with zero elements are not supported.
     *  - The tensor shape cannot be enlarged beyond the shape the tensor was created with.
     *  - ov::element::string tensors are not imported: the buffer memory (which must contain constructed std::string
     *    objects) is only wrapped into a regular host tensor (see ov::IRemoteContext default implementation).
     * @param type Tensor element type.
     * @param shape Tensor shape.
     * @param buffer Buffer with the host memory: ov::AlignedBuffer or a derived class like ov::SharedBuffer<T>.
     * Its size() must not be smaller than the tensor byte size.
     * @return A tensor instance with device friendly memory.
     */
    ov::SoPtr<ov::ITensor> create_host_tensor_from_buffer(const ov::element::Type type,
                                                          const ov::Shape& shape,
                                                          const std::shared_ptr<ov::AlignedBuffer>& buffer) override;

private:
    std::shared_ptr<ov::IRemoteContext> get_this_shared_ptr();

    std::shared_ptr<ZeroInitStructsHolder> _init_structs;

    ov::AnyMap _properties;
    std::string _device_name;

    std::optional<ov::intel_npu::MemType> _mem_type_object = std::nullopt;
    std::optional<ov::intel_npu::TensorType> _tensor_type_object = std::nullopt;
    std::optional<void*> _mem_handle_object = std::nullopt;
    std::optional<ov::intel_npu::FileDescriptor> _file_descriptor_object = std::nullopt;
};

}  // namespace intel_npu
