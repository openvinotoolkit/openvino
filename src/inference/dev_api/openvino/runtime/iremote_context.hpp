// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief OpenVINO Runtime Remote Context interface
 * @file openvino/runtime/iremote_context.hpp
 */

#pragma once

#include <memory>

#include "openvino/core/any.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/common.hpp"
#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov {

class OPENVINO_RUNTIME_API IRemoteContext : public std::enable_shared_from_this<IRemoteContext> {
public:
    virtual ~IRemoteContext() = default;

    /**
     * @brief Returns name of a device on which underlying object is allocated.
     * Abstract method.
     * @return A device name string in fully specified format `<device_name>[.<device_id>[.<tile_id>]]` (e.g. GPU.0.1).
     */
    virtual const std::string& get_device_name() const = 0;

    /**
     * @brief Returns a map of device-specific parameters required for low-level
     * operations with underlying object.
     * Parameters include device/context handles, access flags,
     * etc. Contents of the map returned depend on remote execution context that is
     * currently set on the device (working scenario).
     * Abstract method.
     * @return A map of name/Any elements.
     */
    virtual const ov::AnyMap& get_property() const = 0;

    /**
     * @brief Allocates memory tensor in device memory or wraps user-supplied memory handle
     * using the specified tensor description and low-level device-specific parameters.
     * Returns a pointer to the object that implements the RemoteTensor interface.
     * @param type Defines the element type of the tensor.
     * @param shape Defines the shape of the tensor.
     * @param params Map of the low-level tensor object parameters.
     * @return Pointer to a plugin object that implements the RemoteTensor interface.
     */
    virtual ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type,
                                                       const ov::Shape& shape,
                                                       const ov::AnyMap& params = {}) = 0;

    /**
     * @brief This method is used to create a host tensor object friendly for the device in current context.
     * For example, GPU context may allocate USM host memory (if corresponding extension is available),
     * which could be more efficient than regular host memory.
     * @param type Tensor element type.
     * @param shape Tensor shape.
     * @return A tensor instance with device friendly memory.
     */
    virtual ov::SoPtr<ov::ITensor> create_host_tensor(const ov::element::Type type, const ov::Shape& shape);

    /**
     * @brief This method is used to create a host tensor object friendly for the device in current context
     * on top of an already allocated host memory buffer. The memory is not copied: the device plugin may import it
     * into the device context (e.g. so the device can access it directly), which allows avoiding extra copies.
     * The default implementation only wraps the buffer memory into a regular host tensor.
     *
     * The buffer can be an ov::AlignedBuffer or any class derived from it. In particular, it can be an
     * ov::SharedBuffer<T>, which wraps memory allocated elsewhere (user memory, memory of a memory-mapped file,
     * a part of another ov::AlignedBuffer, etc.) without copying it and keeps the owner of that memory (the shared
     * object of type T) alive.
     *
     * The returned tensor stores the buffer, so the buffer memory stays valid while the tensor exists (and while it
     * is used by inference requests).
     *
     * @note Limitations:
     *  - Despite the name of the base class, the memory of an ov::SharedBuffer is not necessarily aligned: its data()
     *    is the pointer it was created with. Device plugins may have additional requirements for the memory address
     *    alignment and size, and throw if the memory cannot be imported into the device context.
     *    See the documentation of the plugin overrides.
     *  - The buffer size (ov::AlignedBuffer::size()) must not be smaller than the tensor byte size.
     *  - The buffer memory must not be modified by the user while an inference which uses the tensor is running.
     *  - The tensor shape cannot be enlarged beyond the shape the tensor was created with via set_shape().
     *  - Remote context implementations which do not override this method (e.g. the proxy plugin context, which
     *    doesn't forward the call to the hardware plugin) use the default implementation, so the memory is only
     *    wrapped and not imported into the device context.
     * @note Binary compatibility: the method is intentionally not an overload of create_host_tensor() and is declared
     * as the last virtual method of the class. So the vtable slots of the existing virtual methods are not changed on
     * any compiler (MSVC groups overloaded virtual methods together in the vtable, so adding an overload would shift
     * the slot of the existing create_host_tensor()). Nevertheless the method must not be called on a remote context
     * of a plugin built against an OpenVINO version without this method: such a plugin doesn't have the vtable slot.
     * New virtual methods must be added after this one.
     * @param type Tensor element type.
     * @param shape Tensor shape.
     * @param buffer Buffer with the host memory: ov::AlignedBuffer or a derived class like ov::SharedBuffer<T>.
     * @return A tensor instance with device friendly memory.
     */
    virtual ov::SoPtr<ov::ITensor> create_host_tensor_from_buffer(const ov::element::Type type,
                                                                  const ov::Shape& shape,
                                                                  const std::shared_ptr<ov::AlignedBuffer>& buffer);
};

}  // namespace ov
