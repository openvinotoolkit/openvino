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
     * on top of user-allocated host memory. The memory is not copied: the device plugin may import it into the
     * device context (e.g. so the device can access it directly), which allows avoiding extra copies.
     * The default implementation only wraps the provided memory into a regular host tensor.
     * @note Limitations:
     *  - The memory is neither copied nor owned by the tensor: it must stay valid for the whole lifetime of the
     *    returned tensor (and of any inference request it is set to), and it is never freed by OpenVINO.
     *  - Device plugins may have additional requirements for the memory pointer alignment and size, and may throw
     *    if the memory cannot be imported into the device context. See the documentation of the plugin overrides.
     *  - The tensor shape cannot be enlarged beyond the shape the tensor was created with via set_shape().
     *  - Remote context implementations which do not override this method (e.g. the proxy plugin context, which
     *    doesn't forward the call to the hardware plugin) use the default implementation, so the memory is only
     *    wrapped and not imported into the device context.
     * @param type Tensor element type.
     * @param shape Tensor shape.
     * @param host_ptr Pointer to the user-allocated host memory.
     * @param size Size of the user-allocated host memory in bytes. Must not be smaller than the tensor byte size.
     * @return A tensor instance with device friendly memory.
     */
    virtual ov::SoPtr<ov::ITensor> create_host_tensor(const ov::element::Type type,
                                                      const ov::Shape& shape,
                                                      void* host_ptr,
                                                      const size_t size);
};

}  // namespace ov
