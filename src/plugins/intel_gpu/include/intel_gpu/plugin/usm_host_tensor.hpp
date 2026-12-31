// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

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

/**
 * @brief Host tensor created on top of the user-allocated host memory.
 * The memory is imported into the device context (see TensorType::BT_CPU_VA), so the device can access it
 * without extra copies. Since the imported device buffer is not necessarily a USM allocation, data() returns
 * the original user pointer instead of the device buffer pointer.
 */
class UserMemoryHostTensor : public USMHostTensor {
public:
    UserMemoryHostTensor(std::shared_ptr<RemoteTensorImpl> tensor, void* host_ptr);

    ~UserMemoryHostTensor() override = default;

    void* data() override;
    void* data(const element::Type& element_type) override;
    void* data_rw() override;
    void* data_rw(const element::Type& element_type) override;
    const void* data() const override;
    const void* data(const element::Type& element_type) const override;

private:
    void* m_host_ptr = nullptr;
};

}  // namespace ov::intel_gpu
