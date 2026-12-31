// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/itensor.hpp"

#include <memory>

namespace ov::intel_gpu {

class RemoteContextImpl;
class RemoteTensorImpl;

class USMHostTensor : public ov::ITensor {
public:
    USMHostTensor(std::shared_ptr<RemoteContextImpl> context, element::Type element_type, const Shape& shape);
    explicit USMHostTensor(std::shared_ptr<RemoteTensorImpl> tensor);

    ~USMHostTensor() override = default;

    void* data() override;
    void* data(const element::Type& element_type) override;
    void* data_rw() override;
    void* data_rw(const element::Type& element_type) override;
    const void* data() const override;
    const void* data(const element::Type& element_type) const override;

    const element::Type& get_element_type() const override;

    const Shape& get_shape() const override;

    const Strides& get_strides() const override;

    void set_shape(ov::Shape new_shape) override;

    void set_memory(std::shared_ptr<RemoteTensorImpl> tensor);

    std::shared_ptr<RemoteTensorImpl> get_impl() const;

private:
    std::shared_ptr<RemoteTensorImpl> m_impl;
};

namespace detail {
// Holds the host memory buffer of UserMemoryHostTensor. It is the first base class of UserMemoryHostTensor, so it is
// destroyed after the USMHostTensor base, i.e. the memory outlives the device buffer which imports it.
struct HostBufferHolder {
    explicit HostBufferHolder(std::shared_ptr<ov::AlignedBuffer> buffer) : m_buffer(std::move(buffer)) {}
    std::shared_ptr<ov::AlignedBuffer> m_buffer;
};
}  // namespace detail

/**
 * @brief Host tensor created on top of the memory of a host buffer (ov::AlignedBuffer or a derived class, e.g.
 * ov::SharedBuffer). The memory is imported into the device context (see TensorType::BT_CPU_VA), so the device can
 * access it without extra copies. The tensor stores the buffer, so the memory stays valid while the tensor exists.
 * Since the imported device buffer is not necessarily a USM allocation, data() returns the buffer memory pointer
 * instead of the device buffer pointer.
 */
class UserMemoryHostTensor : private detail::HostBufferHolder, public USMHostTensor {
public:
    UserMemoryHostTensor(std::shared_ptr<RemoteTensorImpl> tensor, std::shared_ptr<ov::AlignedBuffer> buffer);

    ~UserMemoryHostTensor() override = default;

    void* data() override;
    void* data(const element::Type& element_type) override;
    void* data_rw() override;
    void* data_rw(const element::Type& element_type) override;
    const void* data() const override;
    const void* data(const element::Type& element_type) const override;

    const std::shared_ptr<ov::AlignedBuffer>& get_buffer() const;
};

}  // namespace ov::intel_gpu
